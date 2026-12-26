import json
import os
import re
import struct
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from functools import cache
from os.path import commonpath
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref as weakref

import pytest
import torch
from safetensors.torch import load_file, save_file
from tessera.activation_operators import require_full_activation_k

from prismaquant.commingling_receipt import ComminglingScope
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, canonical_json_sha256, file_sha256hex
from prismaquant.lane_eligibility import ServingContext
from prismaquant.model_profiles import profile_from_config
from prismaquant.pact_campaign import main as campaign_main
from prismaquant.pact_campaign_gold import run_workload, score_window, workload_launches
from prismaquant.pact_campaign_io import campaign_json, captured_trace, qualified_image, read_pin, require_campaign_runtime, role_digest, wire_roles, write
from prismaquant.rust_engines import DEFAULT_MANIFESTS_PATH
from prismaquant.pact_campaign_jobs import jobs, shard_rows
from prismaquant.pact_campaign_offload import arm_view, bind_export, body_source, body_view
from prismaquant.pact_campaign_plan import build_campaign_plan, export_plan, shared_files
from prismaquant.pact_campaign_prices import assemble_prices, cost_table
from prismaquant.pact_campaign_probe import source_activation_scales
from tests.pact_campaign_checkout import campaign_checkout, put  # noqa: F401
from tests.full_model_b2 import full_model_windows, measure_full_model
from prismaquant.pact_campaign_select import select, verify_workload_dispatch
from prismaquant.tessera_runtime_contract import installed_runtime_snapshot
from tests.pact_v2_fixtures import BF16_LAUNCH, QKVZ, QKVZ_UNITS, QWEN4_ARCH, QWEN4_CODE, QWEN4_IMAGE
from tests.pact_v2_fixtures import BF, FP4, FP8, op_row, receipt_fixture
from tools.pact_runtime_live import LiveProbe, TraceIndex


def _on_policy_stage_fixture(tmp_path):
    """Build a self-contained disjoint on-policy trace pair using only pure verification leaves."""
    from safetensors.torch import save as save_tensors
    from prismaquant.digests import bytes_sha256hex
    from prismaquant.on_policy_prompts import NGRAM_N, PACK_VERSION, prompt_bank, prompt_pack_sha256
    from prismaquant.on_policy_verify import SCHEMA as TRACE_SCHEMA, _spans
    from prismaquant.tensor_digests import token_ids_int32_sha256
    from prismaquant.tokenizer_files import build_tokenizer_identity

    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    cfg = b'{"model_type": "qwen3"}'
    tok = b'{"model": {"vocab": {"a": 0}}}'
    weights = b"weights"
    (model / "config.json").write_bytes(cfg)
    (model / "tokenizer.json").write_bytes(tok)
    (model / "model.safetensors").write_bytes(weights)
    files = {"config.json": bytes_sha256hex(cfg), "model.safetensors": bytes_sha256hex(weights)}
    checkpoint = {"files": files, "sha256": codec.sha256(files)}
    tok_sha = build_tokenizer_identity(model)["content_sha256"]
    out = tmp_path / "pair"
    out.mkdir(exist_ok=True)
    pins = {}
    for split, rows_data in (("calibration", [[1, 2, 3, 4], [5, 6, 7, 8]]),
                             ("held_out_eval", [[11, 12, 13, 14], [15, 16, 17, 18]])):
        split_dir = out / split
        split_dir.mkdir(exist_ok=True)
        ids = torch.tensor(rows_data, dtype=torch.int64)
        bank = prompt_bank(split)
        pack = {"id": f"on_policy_v{PACK_VERSION}/{split}", "prompts": bank,
                "sha256": prompt_pack_sha256(bank), "ngram_n": NGRAM_N}
        manifest_stub = {"split_role": split, "rows": int(ids.shape[0]), "seq_len": int(ids.shape[1]), "prompt_pack": pack}
        raw_ids = save_tensors({"input_ids": ids}, metadata={"source_token_spans": codec.text(_spans(manifest_stub))})
        ids_pin = write(split_dir, "ids.safetensors", raw_ids)
        packed = token_ids_int32_sha256(ids)
        text_sha = bytes_sha256hex(f"trace-{split}".encode())
        manifest = {
            "schema": TRACE_SCHEMA, "split_role": split, "model_id": "model",
            "tokenizer_sha256": tok_sha, "checkpoint": checkpoint, "serving": {"backend": "hf"}, "backend": "hf",
            "prompt_pack": pack, "used_prompt_ids": [bank[0]["prompt_id"]],
            "rows": int(ids.shape[0]), "seq_len": int(ids.shape[1]),
            "row_sha256": [token_ids_int32_sha256([row]) for row in ids],
            "packed_ids_sha256": packed, "ids_file_sha256": ids_pin["sha256"], "text_sha256": text_sha,
        }
        man_pin = write(split_dir, "manifest.json", codec.encoded(manifest))
        cal_pin = write(split_dir, "calibration.json", codec.encoded({
            "dataset": pack["id"], "text_sha256": text_sha, "fit_ids_sha256": packed,
            "fit_tokens": int(ids.numel()), "tokenizer_sha256": tok_sha,
            "seq_len": int(ids.shape[1]), "n_seqs": int(ids.shape[0]),
        }))
        pins[split] = {"ids": ids_pin, "manifest": man_pin, "calibration": cal_pin}
    src_pin = write(out, "source_files.json", codec.encoded({"model.safetensors": files["model.safetensors"]}))
    rel = lambda rec, s: {"path": f"pair/{s}/{rec['path']}", "sha256": rec["sha256"]}
    spec = dict(
        fit_ids=rel(pins["calibration"]["ids"], "calibration"),
        gate_ids=rel(pins["held_out_eval"]["ids"], "held_out_eval"),
        calibration=rel(pins["calibration"]["calibration"], "calibration"),
        fit_trace=rel(pins["calibration"]["manifest"], "calibration"),
        gate_trace=rel(pins["held_out_eval"]["manifest"], "held_out_eval"),
        source_files={"path": f"pair/{src_pin['path']}", "sha256": src_pin["sha256"]},
    )
    plan = dict(config_sha256=files["config.json"], index_sha256=None, stacks={}, model=str(model))
    return spec, plan
from tools.pact_runtime_measure import launch_agreement

GLM_IMAGE = ("localhost/prismaquant/spark-vllm-nccl230@sha256:"
             "5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a")
LFM_IMAGE = ("localhost/prismaquant/spark-vllm-nccl230@sha256:"
             "f8dbe1a02e33ccb7416ab40b72a83e8c725dcb6fed3e90bae4a658cce5e1b7f5")
QWEN3_IMAGE = ("vllm/vllm-openai@sha256:"
               "61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14")
GLM_ARCH = "Glm5NextForConditionalGeneration"
STATIC_NVFP4 = "TESSERA_E2M1_K2_R896"
REFUSED_DENSE_FP8 = ("tessera::fused_window_dense", "native_fused_window_dense_e4m3mma")
REFUSED_ROUTED_FP8 = ("tessera.routed_fused.FusedRoutedWindowMoE.__call__", "native_routed_window_classes_e4m3mma")
EMB, EMB_RT, MTP = "model.language_model.embed_tokens", "language_model.model.embed_tokens", "mtp.layers.0.self_attn.o_proj"
SIDECAR_FORMATS = {EMB: STATIC_NVFP4, MTP: FP8 + "_R1024"}
EMB_SHAPE, EMB_ENTRY = (96, 64), {"grid": "E2M1x2", "q256": 896}
QWEN4_PLAN_IMAGE = QWEN4_IMAGE.rpartition("@")[0] + "@sha256:8bcb14650818f5daccea56b97d8d25193f1d7ecd2d4acbd3b79fb9be39ae5799"


def pin_contract(monkeypatch, raw, **split):
    """Make ``raw`` the pinned contract. ``split`` gives the fields of a v3 pin whose serving commit is not its producer."""
    from prismaquant import tessera_serving_runtime_pin as pins
    from prismaquant.digests import bytes_sha256hex

    pin = replace(pins.load_tessera_serving_runtime_pin(), contract_sha256=bytes_sha256hex(raw), **split)
    for name in ("commit", "contract_sha256", "serving_source_sha256"):
        monkeypatch.setattr(pins, f"TESSERA_SERVING_RUNTIME_PINNED_{name.upper()}", getattr(pin, name))
    monkeypatch.setattr(pins, "load_tessera_serving_runtime_pin", lambda path=None: pin)
    return pin


@cache
def sidecar_wires(degree=1, mcw1=None):
    """Encode an NVFP4 input embedding with the Tessera exporter, and one FP8 MTP module (#6077).

    The result has the frames, the manifest modules of an export fitted at this TP degree, and the evidence
    that Stage 2, the prices and a served arm record for those frames. ``mcw1`` names an MCW1 format for the
    embedding instead: a real v1.4 unit with carries in rows 0, 1 and 64 (16 and 8 bytes at TP2).
    """
    from tessera.alphabet import grid_for_name
    from tessera.embedding_export import EmbeddingPlan, encode_embedding
    from tessera.export import encode_linear_planes
    from tessera.fused_frame import pack_fused
    from tessera.wire_recipes import served_recipe
    from prismaquant.digests import bytes_sha256hex
    from prismaquant.tessera_formats import get_tessera_family

    def draw(*shape):
        return torch.randn(*shape, generator=torch.Generator().manual_seed(6077))
    grid = grid_for_name(EMB_ENTRY["grid"])
    export = EmbeddingPlan(grid, EMB_ENTRY["q256"], served_recipe(grid, EMB_ENTRY["q256"]), "embedding_gather", None, "cuda",
                           weight_name=EMB + ".weight", owner=EMB)
    wire, _, record, _ = encode_embedding(draw(*EMB_SHAPE).bfloat16(), export, verify=False, fit_tp=degree, stock_twin=False)
    blob = encode_linear_planes(draw(32, 256), grid=get_tessera_family(FP8).payload_grid(), q256=1024, name="o_proj",
                                scale_refit=1)[0].blob
    frames = {EMB: wire.numpy().tobytes(), MTP: pack_fused([("o_proj", 32, blob)])}
    # The exporter encodes the embedding frame, so its role records a size and no cached digest.
    modules = campaign_json(codec.encoded({EMB: record, MTP: dict(family="TESSERA_FP8", container_bytes=len(frames[MTP]), roles=[
        dict(tensor=MTP + ".weight", role="o_proj", q256=1024, rows=32, cols=256, cached_blob_sha256=bytes_sha256hex(blob))])}))
    assert "cached_blob_sha256" not in modules[EMB]["roles"][0] and modules[EMB]["container_bytes"] == len(frames[EMB])
    formats = dict(SIDECAR_FORMATS)
    if mcw1:
        from prismaquant.pact_embedding import mcw1_unit_rank_bytes, parse_mcw1_format
        from tests.pact_v2_fixtures import mcw1_unit
        spec = parse_mcw1_format(mcw1)
        unit = mcw1_unit(*EMB_SHAPE, spec.kind, spec.k_hot, spec.k_cold, spec.split_row, carried_rows=(0, 1, 64))
        frames[EMB], _, modules[EMB] = _mcw1_frame(mcw1, list(EMB_SHAPE), degree, mcw1_unit_rank_bytes(unit, degree)[1], unit)
        formats[EMB] = mcw1
    sizes = {name: len(frame) for name, frame in frames.items()}
    digests = {name + ".wire_bytes": bytes_sha256hex(frame) for name, frame in frames.items()}
    identities = {name: dict(roles_sha256=codec.sha256(info["roles"]), operative_scales=None) for name, info in modules.items()}
    prices = {f"{formats[name]}/{name}": identity | dict(
        container_bytes=sizes[name], wire_digests={name + ".wire_bytes": digests[name + ".wire_bytes"]})
        for name, identity in identities.items()}
    if mcw1:  # an MCW1 frame also binds its encoded carries and rank bytes
        from prismaquant.pact_checkpoint_files import frame_identity, sidecar_frame_identity
        identities[EMB] = frame_identity(modules[EMB], None)
        prices[f"{mcw1}/{EMB}"] = sidecar_frame_identity(modules[EMB] | dict(source_module=EMB), digests)
    return SimpleNamespace(frames=frames, modules=modules, bytes=sizes, digests=digests, identities=identities, prices=prices,
                           resident=modules[EMB]["resident_bytes_by_rank"], formats=formats)


NO_SIDECARS = SimpleNamespace(frames={}, modules={}, bytes={}, digests={}, identities={}, prices={})


def sidecar_tensors(frames):
    return {name + ".wire_bytes": torch.frombuffer(bytearray(frame), dtype=torch.uint8) for name, frame in frames.items()}


def flipped(frame):
    """Change one payload byte of a one-role frame. The size of the blob and of the frame stays the same."""
    from tessera.fused_frame import pack_fused, parse_fused

    member, = parse_fused(frame)
    return pack_fused([(member.name, member.rows, member.blob[:-1] + bytes([member.blob[-1] ^ 1]))])


def sidecar_plan(monkeypatch, degree=1, mcw1=None):
    """Return the plan rows of an NVFP4 input embedding and one FP8 MTP module on Qwen4 (#6077). An ``mcw1``
    embedding states its Stage 0 bytes: the rate target of kind 1, not the carries that Stage 1 encodes."""
    from prismaquant.pact_embedding import lookup_bytes, mcw1_plan_entry

    monkeypatch.setattr("prismaquant.pact_campaign_roles._selective_embedding_owners", lambda: {QWEN4_ARCH: EMB_RT})
    runtime = profile_from_config(dict(architectures=[QWEN4_ARCH])).to_vllm_internal_name(MTP)
    lookup = (dict(format=mcw1, entry=mcw1_plan_entry(mcw1), resident_bytes_by_rank=lookup_bytes(mcw1, EMB_SHAPE, degree))
              if mcw1 else dict(format=SIDECAR_FORMATS[EMB], entry=EMB_ENTRY, resident_bytes_by_rank=sidecar_wires(degree).resident))
    return dict(embedding=dict(tensor=EMB + ".weight", owner=EMB, runtime_module=EMB_RT, shape=list(EMB_SHAPE), **lookup),
                mtp_plan=dict(formats={MTP: SIDECAR_FORMATS[MTP]}, members={MTP: [MTP]}, source_keys={MTP: MTP + ".weight"},
                              expert_units={}, runtime_modules={MTP: runtime}))


def qkvz_roles():
    qkv, z = QKVZ_UNITS
    return [dict(tensor=k + ".weight", role=name, rows=rows, row_offset=offset, source_rows=total,
                 cols=2048, padding_rows=0, q256=1024, cached_blob_sha256=seal*64)
            for k, name, rows, offset, total, seal in (
                (qkv, "in_proj_qkv.0", 2048, 0, 8192, "a"),
                (qkv, "in_proj_qkv.1", 2048, 2048, 8192, "b"),
                (qkv, "in_proj_qkv.2", 4096, 4096, 8192, "c"),
                (z, "in_proj_z", 4096, 0, 4096, "d"),
            )]


def test_qwen4_plan_serves_bf16_and_dense_e4m3_on_its_qualified_upgrade():
    path = Path(__file__).resolve().parents[1] / "configs/pact/qwen4-35b-a3b.json"
    plan = campaign_json(path.read_bytes())
    pinned = plan["environment"]["serving"]["image"]
    assert pinned == QWEN4_PLAN_IMAGE
    image = QWEN4_IMAGE
    capture = plan["environment"]["capture"]["image"]
    assert capture.endswith("@sha256:9ac6aa7cf7b7e49de82b1f36ab5e432cdc084b6f2625fc01c449bbeaab29eab7")
    assert plan["tensor_parallel"] == 1
    # #5774 captured its routes and Hessians with the eager experts, one sequence per forward.
    assert plan["experts"] == {"implementation": "eager", "sequence_batch": 1}
    assert {structure: len(set(formats)) for structure, formats in plan["candidate_formats"].items()} == {
        "dense": 4, "routed_moe": 3, "lm_head": 4,
    }
    assert plan["candidate_formats"]["lm_head"] == plan["candidate_formats"]["dense"]
    assert "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2" in plan["candidate_formats"]["dense"]
    qwen4 = {"architectures": [QWEN4_ARCH]}
    glm = "localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a"
    unknown_image = image.split("@")[0] + "@sha256:" + "0" * 64
    assert len(qualified_image(qwen4, image, pinned=pinned)) == 8
    with pytest.raises(ValueError, match="serving image differs from the construction census"):
        qualified_image(qwen4, pinned, pinned=pinned)
    with pytest.raises(ValueError, match="serving image differs from the construction census"):
        qualified_image(qwen4, glm)
    with pytest.raises(ValueError, match="serving image has no qualified Tessera cell"):
        qualified_image(qwen4, unknown_image)
    snapshot = installed_runtime_snapshot()
    snapshot.require_exact_pin()
    # The census image serves BF16 and dense E4M3. E2M1 and routed E4M3 have cells on 008bfe7b only.
    for structure, formats in plan["candidate_formats"].items():
        context = ServingContext(
            platform="sm_121", structure="dense" if structure == "lm_head" else structure, residency="resident",
            runtime_image=image, execution_mode="eager",
            kernel_build="legacy-toolchain/0.1.dev1+gdae9b505a/2.14.0+cu130")
        for fmt in formats:
            verdict = snapshot.native_rung_verdict(fmt, serving_context=context)
            if fmt.startswith("TESSERA_E2M1_K2") or (structure == "routed_moe" and fmt.startswith("TESSERA_E4M3_K1")):
                assert not verdict.admitted and not verdict.cells
                continue
            assert verdict.admitted, verdict.reason
            assert sorted(cell.regime for cell in verdict.cells) == ["batch", "decode"]
            assert all(cell.qualification == "device_qualified" and cell.runtime_exact_image_only
                       for cell in verdict.cells)
            for foreign in (unknown_image, capture):
                refused = snapshot.native_rung_verdict(
                    fmt, serving_context=replace(context, runtime_image=foreign))
                assert refused.kind == "regime_population" and not refused.cells


def test_qwen4_image_binds_admitted_cells_and_construction_census():
    contract = campaign_json(installed_runtime_snapshot().raw)
    lane = contract["lane_eligibility"]
    qwen4 = {"architectures": [QWEN4_ARCH]}
    qwen4_cells = [c for c in lane["cells"] if c["runtime"]["image"] == QWEN4_IMAGE]
    refused = [c for c in lane["cells"] if c["runtime"]["image"] == QWEN4_PLAN_IMAGE
               and c["evidence"]["smoke"]["status"] == "repetitive"]
    assert len(refused) == 4
    with pytest.raises(ValueError, match="no qualified Tessera cell"):
        qualified_image(qwen4, QWEN4_PLAN_IMAGE, contract=contract | {"lane_eligibility": lane | {"cells": refused}})
    mirror = "registry.example/unrelated-model@sha256:" + "5"*64
    duplicates = []
    for cell in qwen4_cells:
        runtime = cell["runtime"] | {"image": mirror}
        scope = {key: runtime[key] for key in ("image", "execution_modes")}
        cell_id = cell["id"].split("_runtime_")[0] + "_runtime_" + canonical_json_sha256(scope, where="runtime")
        duplicates.append(cell | {"id": cell_id, "runtime": runtime})
    variant = contract | {"lane_eligibility": lane | {"cells": lane["cells"] + duplicates}}
    assert len(variant["lane_eligibility"]["cells"]) == 114
    with pytest.raises(ValueError, match="differs from the construction census"):
        qualified_image(qwen4, mirror, contract=variant)

    admitted = qualified_image(qwen4, QWEN4_IMAGE, contract=contract)
    cell = next(c for c in admitted if c["structure"] == "dense"
                and c["activation_contract"] == "e4m3_per_row_unfloored_t2")
    cell["runtime"]["kernel_build"] = "different-toolchain"
    assert len(lane["cells"]) == 106
    with pytest.raises(ValueError, match="differs from the campaign plan"):
        qualified_image(qwen4, QWEN4_IMAGE, contract=contract, pinned=QWEN4_PLAN_IMAGE)


def test_construction_census_requires_one_entry_and_accepts_aliases():
    contract = campaign_json(installed_runtime_snapshot().raw)
    entries = contract["construction"]["architectures"]
    glm = next(entry for entry in entries if entry["architecture"] == GLM_ARCH)
    entries.append(glm | {"architecture": "GlmConstructionAlias"})
    cells = qualified_image({"architectures": [GLM_ARCH, "GlmConstructionAlias"]}, GLM_IMAGE, contract=contract)
    assert len(cells) == 8 and all(cell["runtime"]["image"] == GLM_IMAGE for cell in cells)
    for image in (GLM_IMAGE, QWEN4_IMAGE):
        with pytest.raises(ValueError, match="differs from the construction census"):
            qualified_image({"architectures": [QWEN4_ARCH, GLM_ARCH]}, image, contract=contract)


@pytest.mark.parametrize("flags, expected", [("resident|streamed", True), ("streamed", False)])
def test_strict_price_match_checks_parsed_residency(flags, expected):
    contract = campaign_json(installed_runtime_snapshot().raw)
    image = "vllm/vllm-openai@sha256:61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14"
    cell = next(c for c in contract["lane_eligibility"]["cells"] if c["runtime"]["image"] == image and c["regime"] == "decode")
    pair = ("tessera::window_gemm_dense", "native_window_gemm")
    scope = SimpleNamespace(phases={"decode": SimpleNamespace(M=1)}, execution_mode="eager")
    op = SimpleNamespace(family=FP8, structure="dense", reference_rungs=(1024,), activation_contract="fp8_per_token_dynamic",
                         launches={"decode": pair})
    record = dict(symbol=pair[0], decoder=pair[1], platform="sm_121", state="served", reason=None)
    cells = [cell | {"requires_serve_flags": [f"TESSERA_SERVE_MODE={flags}"]}]
    result = launch_agreement(contract, scope, op, "decode", FP8 + "_R1024", record, image, cells=cells)
    assert result["strict_qualified_cell_match"] is expected


@pytest.mark.parametrize("structure, phase", [(s, p) for s in ("dense", "routed_moe") for p in ("decode", "prefill")])
def test_saved_qwen4_launch_needs_admitted_smoke_evidence(structure, phase):
    snapshot = installed_runtime_snapshot()
    scope = SimpleNamespace(execution_mode="eager", tessera_serve_mode="resident",
                            serving_source_sha256="b2be94c8c10a677d4e87a600f0b220d271a36a8fdb8fca4b5b768b6f45594f41",
                            phases={phase: SimpleNamespace(M=1 if phase == "decode" else 16)})
    checks = {"q": {phase: dict(agreement={"agrees": True}, problems=[], platform="sm_121")}}
    pair = REFUSED_DENSE_FP8 if structure == "dense" else REFUSED_ROUTED_FP8
    scope.operators = {"q": SimpleNamespace(family=FP8, modules=("q",), structure=structure,
        reference_rungs=(1024,), activation_contract="fp8_per_token_dynamic", launches={phase: pair})}
    with pytest.raises(ValueError, match=f"unqualified workload launch for q/{phase}"):
        workload_launches(scope, checks, snapshot.eligibility, QWEN4_PLAN_IMAGE, head=None)


def test_workload_launch_accepts_only_the_modular_moe_backend_alias():
    table = installed_runtime_snapshot().eligibility
    cell = next(c for c in table.cells if c.runtime_image == QWEN4_IMAGE and c.structure == "routed_moe"
                and c.family == BF and c.regime == "decode")
    symbol = "vllm.fused_moe.modular_kernel"
    decoder = "native_routed_window_classes_bf16"
    table = replace(table, cells=(replace(cell, executes=((symbol, decoder),)),))
    op = SimpleNamespace(family=BF, modules=("q",), structure="routed_moe", reference_rungs=(1024,),
                         activation_contract="bf16_unquantized", launches={"decode": (symbol + ":backend", decoder)})
    scope = SimpleNamespace(operators={"q": op}, execution_mode="eager", tessera_serve_mode="resident",
                            serving_source_sha256=QWEN4_CODE["serving_source_sha256"],
                            phases={"decode": SimpleNamespace(M=1)})
    checks = {"q": {"decode": dict(agreement={"agrees": True}, problems=[], platform="sm_121")}}
    assert workload_launches(scope, checks, table, QWEN4_IMAGE, head=None)["q", "decode"] == [
        symbol + ":backend", decoder, "bf16_unquantized", "sm_121"]
    op.launches["decode"] = (symbol + "::backend", decoder)
    with pytest.raises(ValueError, match="unqualified workload launch"):
        workload_launches(scope, checks, table, QWEN4_IMAGE, head=None)


@pytest.mark.parametrize("case", [
    "installed_contract", "supplied_contract", "legacy_commit", "foreign_image",
    "pinned_plan", "unpinned_plan", "missing_plan", "absent_architecture",
])
def test_pricing_refuses_runtime_identity_before_pricing_blocks(tmp_path, monkeypatch, put, case):
    from prismaquant import pact_campaign_prices
    from prismaquant.tessera_serving_runtime_pin import TesseraServingRuntimePinError

    snapshot = installed_runtime_snapshot()
    contract = write(tmp_path, "contract", snapshot.raw)
    old_contract = write(tmp_path, "old-contract", b'{"contract_version":80}')
    image = GLM_IMAGE
    commit = snapshot.require_exact_pin().commit
    if case == "installed_contract":
        monkeypatch.setattr("prismaquant.tessera_serving_runtime_pin.installed_tessera_contract_sha256",
                            lambda: old_contract["sha256"])
        contract = old_contract
    elif case == "supplied_contract":
        contract = old_contract
    elif case == "legacy_commit":
        commit = "4"*40
    elif case == "foreign_image":
        image = "unrelated.example/image@" + image.rpartition("@")[2]
    plan_doc = {"architectures": [QWEN4_ARCH]}
    if case == "absent_architecture":
        plan_doc.pop("architectures")
    if case == "pinned_plan":
        plan_doc["environment"] = {"serving": {"image": QWEN4_IMAGE}}
    plan = put("plan", plan_doc)
    scope = receipt_fixture(tmp_path)["scope"] | {
        "runtime_image_digest": image.rpartition("@")[2], "contract_sha256": contract["sha256"],
        "tessera_commit": commit, "operators": {"body": op_row(BF, "q", ["q"], [1024])},
        "profile_sha256": plan["sha256"],
    }
    verified = SimpleNamespace(scope=ComminglingScope.parse(scope), inventory_basis="resident_tensors", evidence={})
    monkeypatch.setattr(pact_campaign_prices, "load_commingling_penalties", lambda *a, **k: verified)
    spec = dict(image=image, runtime_contract=contract, receipt=put("receipt", {}), scope=put("scope", scope),
                plan_inputs=plan)
    if case == "missing_plan":
        del spec["plan_inputs"]
    if case.endswith("_contract"):
        error, message = TesseraServingRuntimePinError, "not the pinned Tessera"
    else:
        error = ValueError
        message = {"legacy_commit": "serving code differs", "foreign_image": "no qualified Tessera cell",
                   "pinned_plan": "serving image differs from the campaign plan",
                   "unpinned_plan": "serving image differs from the construction census",
                   "absent_architecture": "requires a non-empty architectures list",
                   "missing_plan": "current prices require the Stage 2 plan"}[case]
    with pytest.raises(error, match=message):
        assemble_prices(spec, tmp_path, tmp_path/"prices", None, None)
    assert not (tmp_path/"prices").exists()


@pytest.mark.parametrize(("architecture", "image", "count"), [
    ("Glm5NextForConditionalGeneration", GLM_IMAGE, 8),
    ("Lfm2MoeForCausalLM", LFM_IMAGE, 8),
    ("Qwen3ForCausalLM", QWEN3_IMAGE, 2),
])
def test_campaign_accepts_the_qualified_image_for_its_construction_census(architecture, image, count):
    from prismaquant.pact_campaign_io import serving_cell_code

    cells = qualified_image({"architectures": [architecture]}, image)
    assert len(cells) == count
    assert serving_cell_code(cells) == ("", "")


@pytest.mark.parametrize("absent", [False, True])
def test_legacy_construction_census_requires_one_kernel_build(absent):
    contract = campaign_json(installed_runtime_snapshot().raw)
    plan = {"architectures": ["Lfm2MoeForCausalLM"]}
    cells = qualified_image(plan, LFM_IMAGE, contract=contract)
    assert len(cells) == 8 and len(contract["lane_eligibility"]["cells"]) == 106
    if absent:
        for cell in cells:
            del cell["runtime"]["kernel_build"]
    else:
        cells[0]["runtime"]["kernel_build"] = "different-toolchain"
    with pytest.raises(ValueError, match="serving image differs from the construction census"):
        qualified_image(plan, LFM_IMAGE, contract=contract)


@pytest.mark.parametrize(("change", "refusal"), [
    ("none", None), ("vllm", "campaign plan"), ("torch", "campaign plan"), ("kernel_build", "campaign plan"),
    ("no_code", "campaign plan"), ("no_plan_cells", "campaign plan"), ("other_image", "no qualified Tessera cell"),
    ("census_vllm", "campaign plan"),
    ("old_census", "construction census"), ("old_census_no_plan_image", "construction census"),
])
def test_serving_image_upgrade_is_the_plan_runtime_with_other_tessera_code(change, refusal):
    from prismaquant.pact_campaign_io import require_plan_serving_image, serving_cell_code

    contract = campaign_json(installed_runtime_snapshot().raw)
    if change.startswith("old_census"):
        census = next(row for row in contract["construction"]["architectures"] if row["architecture"] == QWEN4_ARCH)
        census["runtime"].update(image="localhost/prismaquant/spark-vllm-nccl230@sha256:9034d06dee1e809df19df88bfaa1ade5442bde01dbeb87907aa10e7fc9aae52d",
                                 image_id="94c90f57a60dd5070c728a0ceaec5ee69cb327a375abb3a06e9415064b585f33")
    cells = contract["lane_eligibility"]["cells"]
    new = [cell for cell in cells if cell["runtime"]["image"] == QWEN4_IMAGE]
    assert len(new) == 8 and len(cells) == 106
    if change in ("vllm", "torch", "kernel_build"):  # one cell of the upgraded image was measured on another base
        new[0]["runtime"][change] += ".post1"
    elif change == "no_code":
        for key in QWEN4_CODE:
            del new[0]["runtime"][key]
    elif change == "no_plan_cells":
        cells[:] = [cell for cell in cells if cell["runtime"]["image"] != QWEN4_PLAN_IMAGE]
    elif change == "census_vllm":  # the construction census of the new image was made on another vLLM
        next(row for row in contract["construction"]["architectures"] if row["architecture"] == QWEN4_ARCH)["runtime"]["vllm"] += ".post1"
    plan = {"architectures": [QWEN4_ARCH], "environment": {"serving": {"image": QWEN4_PLAN_IMAGE}}}
    image = QWEN4_IMAGE
    if change == "other_image":
        image = image[:-64] + "0" * 64
    if change == "old_census_no_plan_image":  # two images have the build of the census, so the plan image is refused also
        del plan["environment"]
        image = QWEN4_PLAN_IMAGE
    if refusal:
        with pytest.raises(ValueError, match=refusal):
            require_plan_serving_image(plan, image, contract=contract)
        return
    admitted = require_plan_serving_image(plan, image, contract=contract)
    assert len(admitted) == 8
    assert {cell["runtime"]["image"] for cell in admitted} == {QWEN4_IMAGE}
    assert serving_cell_code(admitted) == tuple(QWEN4_CODE.values())
    with pytest.raises(ValueError, match="construction census"):  # the census moved, so the plan image is not served again
        require_plan_serving_image(plan, QWEN4_PLAN_IMAGE, contract=contract)


@pytest.mark.parametrize("split", [False, True])
def test_jobs_serve_an_audited_upgrade_of_the_plan_serving_image(tmp_path, monkeypatch, campaign_checkout, put, split):
    from prismaquant import campaign_container_spec, tessera_serving_runtime_pin as pins
    from prismaquant.pact_campaign_io import at_plan_serving_image, measured_environment
    from prismaquant.pact_campaign_offload import export_arm
    from prismaquant.tessera_producer_tree import write_source_manifest

    raw, code = installed_runtime_snapshot().raw, QWEN4_CODE
    producer = pins.load_tessera_serving_runtime_pin().producer_commit
    pin = pin_contract(monkeypatch, raw, **(dict(schema=pins.TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3, commit=code["tessera_commit"],
                                                 serving_source_sha256=code["serving_source_sha256"]) if split else {}))
    assert (pin.producer_commit, pin.serving_commit != producer) == (producer, split)
    # jobs audits the upgrade against the provisioned tree. The Tessera that this process installs is not read.
    monkeypatch.setattr("prismaquant.tessera_contract_resource.contract_resource_path", Mock(side_effect=ModuleNotFoundError("tessera")))
    model, fmt = tmp_path / "model", BF + "_R1024"
    config = put("model/config.json", dict(architectures=[QWEN4_ARCH]))
    topo = put("topo", {"blocks": [{"module": "q", "members": ["q"], "candidate_formats": [[fmt, fmt]]}]})
    planned = {"capture": {"image": GLM_IMAGE, "packages": {"torch": "2.14.0+cu130"}},
               "serving": {"image": QWEN4_PLAN_IMAGE, "packages": {}}}
    plan = put("plan", dict(model=str(model), topology_sha256=topo["sha256"], tensor_parallel=1, stacks={}, fixed_members={},
                            shared_files={}, architectures=[QWEN4_ARCH], config_sha256=config["sha256"], environment=planned))
    upgrade = {"serving": {"image": QWEN4_IMAGE}}

    def environment(lanes):
        return {lane: planned[lane] | lanes.get(lane, {}) for lane in planned}

    def run(stage, name, lanes, measurement={}):
        arm = {"checkpoint": str(model)}
        if stage == "stage2":
            arm.update(placement={"layout": "uniform"}, assignment=put(f"assignment-{name}", {"q": fmt}))
        out = tmp_path / f"jobs-{name}"
        jobs(dict(stage=stage, plan_inputs=plan, topology=topo, environment=put(f"environment-{name}", environment(lanes)),
                  measurement=measurement, work_dir=str(tmp_path / f"work-{name}"), experts_per_shard=1, arms={"arm": arm}),
             tmp_path, out, out)
        return out

    tree = campaign_container_spec.TESSERA_PINS_ROOT / producer
    contract_file = tree / "src/tessera/serving/runtime_contract.json"
    contract_file.write_bytes(raw + b"\n")
    write_source_manifest(tree, producer)
    with pytest.raises(ValueError, match="not the pinned Tessera contract"):
        run("stage2", "old-tree", upgrade)
    contract_file.write_bytes(raw)
    write_source_manifest(tree, producer)
    for stage in ("stage2", "stage4", "export-arm"):
        out = run(stage, stage, upgrade)
        row, = campaign_json((out / "jobs.json").read_bytes())
        job = campaign_json((out / f"{stage}-arm.json").read_bytes())
        assert job["image"] == QWEN4_IMAGE and job["environment"] == environment(upgrade)
        # A host export-arm row has no container. A Stage 2 or Stage 4 row launches the upgraded image.
        assert stage == "export-arm" or campaign_json(row["argv"][4].encode())["container"]["image"] == QWEN4_IMAGE
    for stage, name, lanes, refusal in (
            ("wire-shard", "wire", upgrade, "different campaign environment"),  # an earlier stage keeps the plan image
            ("stage1", "stage1", upgrade, "different campaign environment"),
            ("stage2", "capture-image", {"capture": {"image": QWEN4_IMAGE}}, "different campaign environment"),
            ("stage2", "capture-packages", upgrade | {"capture": {"packages": {"torch": "2.15.0"}}}, "different campaign environment"),
            ("stage4", "serving-packages", {"serving": {"image": QWEN4_IMAGE, "packages": {"vllm": "1"}}}, "different campaign environment"),
            # An upgrade changes the image only. It cannot add a bank that the plan does not name.
            ("stage4", "serving-bank", {"serving": {"image": QWEN4_IMAGE, "built_extensions": {"path": "/bank", "build_json_sha256": "0" * 64}}},
             "different campaign environment"),
            ("stage4", "other-runtime", {"serving": {"image": LFM_IMAGE}}, "serving image differs from the campaign plan")):
        with pytest.raises(ValueError, match=refusal):
            run(stage, name, lanes)
    for key, value in (("image", QWEN4_PLAN_IMAGE), ("environment", planned), ("built_extensions", {}), ("cached_producer_commit", "1" * 40)):
        with pytest.raises(ValueError, match="measurement overrides campaign or topology pins"):
            run("export-arm", f"measurement-{key}", upgrade, {key: value})
    monkeypatch.setattr("prismaquant.tessera_contract_resource.contract_resource_path", lambda: contract_file)
    plan_doc, contract = read_pin(tmp_path, plan), campaign_json(raw)
    spec = dict(image=QWEN4_IMAGE, environment=environment(upgrade))
    measured_environment(plan_doc, spec, "serving", launcher=False, upgrade=True, contract=contract)
    mixed = {"producers": {"x86_64-rocm": GLM_IMAGE}}
    with pytest.raises(ValueError, match="pinned serving image"):
        measured_environment(dict(plan_doc, environment=planned | mixed),
                             dict(spec, environment=spec["environment"] | mixed), "serving",
                             launcher=False, upgrade=True, contract=contract)
    assert at_plan_serving_image(plan_doc, spec["environment"]) == planned  # what the wires of an earlier stage record
    with pytest.raises(ValueError, match="unbound serving environment"):  # wire-shard, wire-mtp and Stage 1
        measured_environment(plan_doc, spec, "serving", launcher=False)
    moved = dict(spec, environment=environment(upgrade | {"capture": {"image": QWEN4_IMAGE}}))
    with pytest.raises(ValueError, match="unbound capture environment"):
        measured_environment(plan_doc, moved, "serving", launcher=False, upgrade=True, contract=contract)
    assert at_plan_serving_image(plan_doc, moved["environment"]) != planned
    # export-arm passes the same gate, then refuses at its first check after it: the catalog of a different plan.
    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    export = dict(spec, plan_inputs=plan, catalog=put("catalog", {"plan_inputs": {"sha256": "0" * 64}}))
    other = dict(image=LFM_IMAGE, environment=environment({"serving": {"image": LFM_IMAGE}}))
    for changed, refusal in ((export, "different shared wire catalog"), (export | moved, "unbound capture environment"),
                             (export | other, "serving image differs from the campaign plan")):
        with pytest.raises(ValueError, match=refusal):
            export_arm(changed, tmp_path, tmp_path / "export")
    # No stage compares the producer commit with the serving commit: the cells of the image name the serving code.
    digest = QWEN4_IMAGE.rpartition("@")[2]
    assert require_campaign_runtime(code["tessera_commit"], pin.contract_sha256, code["serving_source_sha256"], digest,
                                    image=QWEN4_IMAGE, contract_raw=raw)[3] == QWEN4_IMAGE
    with pytest.raises(ValueError, match="serving code differs"):
        require_campaign_runtime(producer, pin.contract_sha256, code["serving_source_sha256"], digest,
                                 image=QWEN4_IMAGE, contract_raw=raw)


@pytest.mark.parametrize("architectures", [None, [], "Qwen3ForCausalLM", [" "], [False]])
def test_current_plan_requires_architecture_names(architectures):
    from prismaquant.pact_campaign_io import require_plan_serving_image

    with pytest.raises(ValueError, match="requires a non-empty architectures list"):
        require_plan_serving_image({"architectures": architectures}, QWEN3_IMAGE)


def test_legacy_construction_requires_one_recorded_build():
    contract = campaign_json(installed_runtime_snapshot().raw)
    lfm = {"architectures": ["Lfm2MoeForCausalLM"]}
    cell, *_ = qualified_image(lfm, LFM_IMAGE, contract=contract)
    cell["runtime"].pop("kernel_build")
    with pytest.raises(ValueError, match="differs from the construction census"):
        qualified_image(lfm, LFM_IMAGE, contract=contract)
    cell["runtime"]["kernel_build"] = "different-toolchain"
    with pytest.raises(ValueError, match="differs from the construction census"):
        qualified_image(lfm, LFM_IMAGE, contract=contract)


@pytest.mark.parametrize(("change", "refusal"), [
    ({"runtime": QWEN4_CODE | {"tessera_commit": "0"*40}}, "disagree"),
    ({"requires_serve_flags": ["TESSERA_SERVE_MODE=streamed"]}, "different serving flags"),
])
def test_matched_cells_must_agree_on_code_and_resident_mode(change, refusal):
    from prismaquant.pact_campaign_io import serving_cell_code

    cells = qualified_image({"architectures": ["Qwen4MoeForConditionalGeneration"]}, QWEN4_IMAGE)
    assert len(cells) == 8
    assert serving_cell_code(cells) == tuple(QWEN4_CODE.values())
    with pytest.raises(ValueError, match=refusal):
        serving_cell_code([cells[0] | change, *cells[1:]])


def test_frozen_independent_projection_b2_and_missing_cotangent():
    from prismaquant.kl_fisher import fisher_probe_scalar

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding.from_pretrained(torch.eye(3))
            self.ple = torch.nn.Linear(3, 3, bias=False)
            with torch.no_grad():
                self.ple.weight.copy_(torch.eye(3))
            self.ple.requires_grad_(False)

        def forward(self, input_ids, use_cache):
            rows = self.emb(input_ids)
            ple = self.ple(rows)
            return SimpleNamespace(logits=rows + (ple.detach() if disconnect else ple))

    model = Teacher()
    fmt = "TESSERA_BF16_K1_R1024"
    fit = torch.tensor([[0, 1], [1, 2]])
    renders = {("ple", fmt): torch.zeros(3, 3)}
    disconnect = False
    values, seen = measure_full_model(model, fit, {"ple": model.ple}, None, None, renders, (fmt,), {}, 2, 5774)
    expected = 0.
    for i, ids in enumerate(fit):
        rows = model.emb(ids).unsqueeze(0)
        output = rows.clone().requires_grad_()
        for seed in (5774, 5775):
            scalar = fisher_probe_scalar(rows + output, seed=seed, token_scope="all", distribution="rademacher",
                                        global_row_offset=i, token_count_override=fit.numel())
            g, = torch.autograd.grad(scalar, output)
            expected += float((g * rows).sum().square()) / 4
    assert expected > 0 and values["ple", fmt] == pytest.approx(expected)
    assert seen == {"ple": 2}
    disconnect = True
    with pytest.raises(ValueError, match="no gradient"):
        measure_full_model(model, fit, {"ple": model.ple}, None, None, renders, (fmt,), {}, 2, 5774)


def file_pin(path, *, base=None):
    return dict(path=str(path if base is None else path.relative_to(base)), sha256=file_sha256hex(path))


@pytest.mark.parametrize("kind", ["teacher", "uniform"])
def test_on_policy_gold_mounts_source_checkpoint_and_manifests(tmp_path, campaign_checkout, put, kind):
    model = tmp_path / "model"
    checkpoint = model if kind == "teacher" else tmp_path / "export"
    checkpoint.mkdir(exist_ok=True)
    config = put("model/config.json", dict(architectures=[QWEN4_ARCH]))
    topo = put("topo", {"blocks": []})
    plan = put("plan", dict(model=str(model), topology_sha256=topo["sha256"], tensor_parallel=1,
                            shared_files={}, architectures=[QWEN4_ARCH], config_sha256=config["sha256"]))
    traces = {key: put(key + "/manifest.json", {"split": key}) for key in ("fit_trace", "gate_trace")}
    request = dict(stage="stage4", image=QWEN4_IMAGE, plan_inputs=plan, topology=topo, measurement=traces,
                   work_dir=str(tmp_path / "work"), arms={"arm": dict(kind=kind, checkpoint=str(checkpoint))})
    out = tmp_path / "jobs"
    jobs(request, tmp_path, out, out)
    row, = campaign_json((out / "jobs.json").read_bytes())
    payload = read_pin(out, row["spec"])
    mounts = campaign_json(row["argv"][4].encode())["container"]["mounts"]
    accessible = {Path(m["source"]) for m in mounts if m["readonly"] and m["source"] == m["target"]}
    assert {model, checkpoint, tmp_path / "fit_trace", tmp_path / "gate_trace"} <= accessible
    assert all(read_pin(out, payload[key]) == {"split": key} for key in traces)
    del traces["gate_trace"]
    with pytest.raises(ValueError, match="gate_trace"):
        jobs(request, tmp_path, out, out)


@pytest.mark.parametrize("tp,ep", [(1, 2), (2, 1)])
def test_distributed_job_matches_container_network_contract(tmp_path, campaign_checkout, put, monkeypatch, tp, ep):
    """One CPU, 8 MiB. Feed the generated serving job to the container adapter."""
    from tests.container_admission import ADMISSION
    from tools.tessera_campaign_container import podman_command

    model = tmp_path / "model"
    put("model/config.json", {})
    topo = put("topo", dict(blocks=[]))
    plan = dict(model=str(model), topology_sha256=topo["sha256"], tensor_parallel=tp, expert_parallel=ep,
                stacks={"router": {}} if ep > 1 else {}, shared_files={}, architectures=[QWEN4_ARCH])
    spec = dict(stage="stage4", image=QWEN4_IMAGE, plan_inputs=put("ep", plan), topology=topo, measurement={},
                work_dir=str(tmp_path / "work"), arms=dict(gold=dict(kind="teacher", checkpoint=str(model))))
    config = dict(ep_size=ep, nodes=2, hosts=["worker-b", "worker-a"], master_addr="worker-b", master_port=31234,
                  rank=1, world_size=2, local_rank=0, env=dict(NCCL_IB_DISABLE="0"))
    monkeypatch.setattr("socket.gethostname", lambda: "worker-a.cluster")
    cwd, commit = campaign_checkout
    admitted = ADMISSION | dict(source=dict(checkout=str(cwd), commit=commit), gpus=1, hosts=tuple(config["hosts"]))
    env = dict(FLUX_JOB_NNODES="2", FLUX_TASK_RANK="1", FLUX_TASK_LOCAL_ID="0", CUDA_VISIBLE_DEVICES="0",
               NCCL_SOCKET_IFNAME="ambient")
    out = tmp_path / "jobs"
    jobs(spec, tmp_path, out, out, distributed=config)
    row, = campaign_json((out / "jobs.json").read_bytes())
    argv = row["argv"]
    command = podman_command(campaign_json(argv[4].encode()), argv[6:], cwd=str(cwd), image_id="sha256:" + "a"*64,
                             admission=admitted, cidfile=tmp_path / "cid", environ=env)
    assert {"--network=host", "RANK=1", "WORLD_SIZE=2", "LOCAL_RANK=0", "MASTER_ADDR=worker-b",
            "MASTER_PORT=31234", "NCCL_IB_DISABLE=0"} <= set(command)
    assert all("NCCL_SOCKET_IFNAME" not in arg for arg in command)
    if ep > 1:
        with pytest.raises(ValueError, match="routed stack"):
            jobs(dict(spec, plan_inputs=put("dense", dict(plan, stacks={}))), tmp_path, out, out, distributed=config)
    else:
        local = tmp_path / "local"
        jobs(spec, tmp_path, local, local)
        row, = campaign_json((local / "jobs.json").read_bytes())
        assert (row["hosts"], row["tensor_parallel"]) == (1, 2) and "distributed" not in json.loads(row["argv"][4])
    single = put("single", plan | dict(tensor_parallel=1, expert_parallel=1))
    for change, invalid in ((dict(stage="capture-routes"), config), (dict(plan_inputs=single), config),
                            ({}, config | dict(nodes=1)), ({}, config | dict(ep_size=3-ep)), ({}, config | dict(world_size=4))):
        with pytest.raises(ValueError, match="distributed"):
            jobs(spec | change, tmp_path, out, out, distributed=invalid)


@pytest.mark.parametrize("stage", ["capture-hessians", "wire-shard", "stage2", "stage4"])
def test_pact_job_binds_only_its_declared_tessera_input(stage, tmp_path, tmp_path_factory, campaign_checkout, put):
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin
    from tests.container_admission import ADMISSION
    from tools.tessera_campaign_container import podman_command

    model = tmp_path / "model"
    config = put("model/config.json", dict(architectures=[QWEN4_ARCH]))
    fmt = BF + "_R1024"
    topo = put("topo", {"blocks": [{"module": "q", "members": ["q"], "candidate_formats": [[fmt, fmt]]}]})
    plan = put("plan", dict(model=str(model), topology_sha256=topo["sha256"], tensor_parallel=1,
                            stacks={}, fixed_members={}, shared_files={}, architectures=[QWEN4_ARCH],
                            config_sha256=config["sha256"]))
    out = tmp_path / "jobs"
    arm = {"checkpoint": str(model)}
    if stage == "stage2":
        arm.update(placement={"layout": "uniform"}, assignment=put("assignment", {"q": fmt}))
    scratch = {}
    if stage == "capture-hessians":
        scratch["scratch_tiers"] = [dict(path=str(tmp_path_factory.mktemp("fisher")), max_bytes=1 << 30)]
    jobs(dict(**scratch, stage=stage, image=QWEN4_IMAGE, plan_inputs=plan, topology=topo, measurement={},
              work_dir=str(tmp_path/"work"), experts_per_shard=1, arms={"arm": arm}),
         tmp_path, out, out)
    row, = campaign_json((out/"jobs.json").read_bytes())
    assert row.get("cores") == (5 if stage == "stage2" else None)
    launch = campaign_json(row["argv"][4].encode())
    cwd, commit = campaign_checkout
    def command(data, argv=None):
        return podman_command(data, row["argv"][6:] if argv is None else argv, cwd=str(cwd), image_id="sha256:"+"a"*64,
                              admission=ADMISSION | {"source": {"checkout": str(cwd), "commit": commit}},
                              cidfile=tmp_path/"cid")
    producer = stage in ("capture-hessians", "wire-shard")
    root = tmp_path / "pins" / load_tessera_serving_runtime_pin().producer_commit / "src"
    contract = root / "tessera/serving/runtime_contract.json"
    source, target = (root, "/tessera-producer") if producer else (contract, "/run/prismaquant/tessera_runtime_contract.json")
    argv = command(launch)
    assert "--network=none" in argv and "distributed" not in launch
    assert argv[argv.index("--cpuset-cpus") + 1] == ",".join(map(str, ADMISSION["affinity"]))
    assert launch["pact_stage"] == stage
    with pytest.raises(RuntimeError, match="declared PACT container stage"):
        command(launch | {"pact_stage": "capture-routes"})
    with pytest.raises(RuntimeError, match="declared PACT container stage"):
        command(launch, ["python3", "-m", "other.module", *row["argv"][9:]])
    unlabelled = {key: value for key, value in launch.items() if key != "pact_stage"}
    for invocation in (row["argv"][6:], ["python3", "-B", "-m", "tools.pact_runtime_measure", "stage2"]):
        with pytest.raises(RuntimeError, match="declared PACT container stage"):
            command(unlabelled, invocation)
    for index in (4, 5):
        for value in ("--help", "-h", "-", "", " \t", "name\x00", 1, None):
            argv_with_bad_path = row["argv"][6:]
            argv_with_bad_path[index] = value
            with pytest.raises(RuntimeError):
                command(launch, argv_with_bad_path)
    assert f"type=bind,src={source},dst={target},readonly" in argv
    assert ("PYTHONPATH=/workspace:/tessera-producer" if producer else "PYTHONPATH=/workspace") in argv
    assert ("TESSERA_SERVE_MODE=resident" in argv) == (not producer)
    assert ("FLA_CACHE_MODE=strict" in argv) == (stage == "capture-hessians")
    assert any("dst=/tessera-producer" in arg for arg in argv) == producer
    with pytest.raises(RuntimeError, match="PYTHONPATH"):
        command(launch | {"env": launch["env"] | {"PYTHONPATH": launch["env"]["PYTHONPATH"] + ":/other"}})
    for change in ({"source": str(model)}, {"readonly": False}):
        refused = deepcopy(launch)
        next(m for m in refused["container"]["mounts"] if m["target"] == target).update(change)
        with pytest.raises(RuntimeError, match="pinned Tessera mount"):
            command(refused)
    refused = deepcopy(launch)
    refused["container"]["mounts"].append(dict(source=str(model), target=target+"/extra", readonly=True))
    with pytest.raises(RuntimeError, match="overlaps"):
        command(refused)
    refused_cache = deepcopy(launch)
    refused_cache["container"]["mounts"].append(dict(source=str(model), target="/run/prismaquant/kernel-cache/x", readonly=True))
    with pytest.raises(RuntimeError, match="overlaps"):
        command(refused_cache)
    cache_host = tmp_path / "host-kcache"
    cache_host.mkdir()
    argv_with_cache = podman_command(
        launch, row["argv"][6:], cwd=str(cwd), image_id="sha256:"+"a"*64,
        admission=ADMISSION | {"source": {"checkout": str(cwd), "commit": commit}},
        cidfile=tmp_path/"cid", pact_kernel_cache_dir=cache_host,
    )
    if scratch:
        path = scratch["scratch_tiers"][0]["path"]
        assert f"type=bind,src={path},dst={path}" in argv_with_cache
        assert campaign_json(launch["env"]["PRISMAQUANT_SCRATCH_TIERS"].encode()) == scratch["scratch_tiers"]
        assert "TMPDIR=/run/prismaquant/kernel-cache" in argv_with_cache
    assert f"type=bind,src={cache_host},dst=/run/prismaquant/kernel-cache" in argv_with_cache
    assert "TRITON_CACHE_DIR=/run/prismaquant/kernel-cache/triton" in argv_with_cache
    assert "TORCHINDUCTOR_CACHE_DIR=/run/prismaquant/kernel-cache/inductor" in argv_with_cache
    assert "FLASHINFER_WORKSPACE_BASE=/run/prismaquant/kernel-cache/flashinfer" in argv_with_cache
    from tools.tessera_campaign_container import _cleanup_pact_kernel_cache, _container_never_created
    for rc in (0, -15, None):
        rec = {"removed": False, "cleanup_errors": [], "creation_returncode": rc, "cid": None}
        assert not _container_never_created(True, rec, tmp_path / "missing.cid")
    _cleanup_pact_kernel_cache(cache_host, rec)
    assert cache_host.exists() and any("removal was not confirmed" in e for e in rec["cleanup_errors"])
    if producer:
        exporter = root / "tessera/export.py"
        original = exporter.read_bytes()
        cached = exporter.parent / "__pycache__/export.cpython-312.pyc"
        cached.parent.mkdir()
        for path, contents in ((exporter, b"def encode():\n    return 2\n"), (root/"extra.py", b"extra = 1\n"),
                               (cached, b"cached bytecode")):
            path.write_bytes(contents)
            with pytest.raises(ValueError, match="differs from its provisioned manifest"):
                command(launch)
            path.unlink()
            exporter.write_bytes(original)
        assert command(launch) == argv
        exporter.unlink()
        with pytest.raises(ValueError, match="differs from its provisioned manifest"):
            command(launch)
    contract.write_bytes(b"{}")
    with pytest.raises(ValueError, match="not the pinned Tessera"):
        command(launch)


@pytest.mark.parametrize("stage", ["wire-shard", "export-arm"])
def test_pact_producer_refuses_stale_installed_contract(tmp_path, monkeypatch, put, stage):
    from prismaquant import pact_campaign_offload, pact_campaign_wire, tessera_serving_runtime_pin

    monkeypatch.setattr(pact_campaign_wire, "require_spark_host", lambda: None)
    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())  # a host export-arm, in any runner
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    monkeypatch.setattr(tessera_serving_runtime_pin, "installed_tessera_contract_sha256", lambda: "bb0bda34" + "0"*56)
    run = pact_campaign_wire.wire_shard if stage == "wire-shard" else pact_campaign_offload.export_arm
    with pytest.raises(ValueError, match="not the pinned Tessera"):
        run({"plan_inputs": put("plan", {})}, tmp_path, tmp_path/"out")


def cached_head_input(root, monkeypatch, *, arch, image, model_type, formats, legacy=False, offload=False):
    from safetensors.torch import save
    from tessera.export import ActivationSource
    from prismaquant import pact_campaign_offload, pact_campaign_wire
    from prismaquant.pact_campaign_plan import format_entry

    def put(name, doc):
        return write(root, name, codec.encoded(doc))

    head, unit = "lm_head.weight", "lm_head"
    source = root / "model"
    config = put("model/config.json", dict(architectures=[arch], model_type=model_type, vocab_size=64,
                 hidden_size=256, num_hidden_layers=1, tie_word_embeddings=False))
    weights = torch.arange(64*256, dtype=torch.float32).sin().reshape(64, 256).bfloat16()
    shard = write(source, "model.safetensors", save({head: weights}))
    block = dict(module=unit, members=[unit], candidate_formats=[[fmt, fmt] for fmt in formats])
    topology = put("topology.json", dict(blocks=[block], fixed_wire_manifest={}))
    plan = dict(model=str(source), architectures=[arch], tensor_parallel=1, source_keys={unit: head},
                stacks={}, expert_units={}, shared_files={}, passthrough={}, fixed_members={}, fixed_entries={},
                fixed_source_bytes={}, rank_shapes={}, config_sha256=config["sha256"], index_sha256=None,
                topology_sha256=topology["sha256"], format_entries={fmt: format_entry(fmt) for fmt in formats},
                producer_modules={unit: unit}, runtime_modules={unit: unit if image == LFM_IMAGE else "language_model.lm_head"})
    files = {shard["path"]: shard["sha256"]}
    if offload:
        FIXED = "model.embed_tokens.weight"
        PLE = "model.layers.0.ple.ngram_embedding.shard_0.weight"
        lookup = write(source, "lookup.safetensors", save({FIXED: weights.flip(0)}))
        rows = write(source, "rows.safetensors", save({PLE: torch.tensor([7, 8], dtype=torch.bfloat16)}))
        files.update({r["path"]: r["sha256"] for r in (lookup, rows)})
        mapping = {head: shard["path"], FIXED: lookup["path"], PLE: rows["path"]}
        index = put("model/model.safetensors.index.json", dict(weight_map=mapping))
        shared = dict(weight_map={PLE: rows["path"]}, payload_bytes=4,
                      files={rows["path"]: dict(source=str(source / rows["path"]), sha256=rows["sha256"])})
        plan.update(shared_files=shared, index_sha256=index["sha256"], passthrough={FIXED: "BF16"},
                    fixed_source_bytes={FIXED: weights.nbytes, PLE: 4}, quantizable_params=weights.numel(),
                    total_unique_params=2 * weights.numel() + 2, engine_options=dict(language_model_only=True))
    if not legacy:
        plan["output_head_tensor"] = head
    fit = root / "fit.pt"
    torch.save(dict(H={unit: torch.eye(256)},
                    provenance=dict(text_sha256="a"*64, fit_tokens=256, fit_ids_sha256="b"*64)), fit)
    scales = write(root, "scales.safetensors", save({unit + ".input_global_scale": torch.tensor(2.5)}))
    spec = dict(image=image, plan_inputs=put("plan_inputs.json", plan), topology=topology,
                source_files=put("source_files.json", files),
                hessian_reference=file_pin(fit, base=root), source_digest_cache=str(root / "digests"),
                input_scales=scales if STATIC_NVFP4 in formats else None)
    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    monkeypatch.setattr("prismaquant.pact_campaign_io.readonly_files", lambda paths: all(p.is_file() for p in paths))
    wires = root / "wires"
    pact_campaign_wire._encode_wire_shard(plan, spec, root, wires, "cpu", block, [unit], formats,
                                         ActivationSource.from_capture(fit))
    catalog = campaign_json((wires / "wire-shard.json").read_bytes())["catalog"]
    for units in catalog.values():
        units[unit]["rel_path"] = str(wires / units[unit]["file"])
    spec["catalog"] = put("catalog.json", {k: spec[k] for k in ("plan_inputs", "source_files", "hessian_reference",
                                                               "input_scales")} | {"catalog": catalog})
    return spec


def test_cached_qwen4_head_refuses_foreign_image_without_environment(tmp_path, monkeypatch, put):
    from prismaquant.pact_campaign_offload import export_arm

    formats = ("TESSERA_BF16_K1_R1024", "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2", STATIC_NVFP4)
    spec = cached_head_input(tmp_path, monkeypatch, arch=QWEN4_ARCH, model_type="qwen4_moe",
                             image=QWEN4_IMAGE, formats=formats)
    for i, fmt in enumerate(formats):
        arm = tmp_path / f"foreign-{i}"
        inputs = spec | {"assignment": put(f"assignment-{i}", {"lm_head": fmt})}
        export_plan(inputs, tmp_path, arm)
        for image, refusal in ((GLM_IMAGE, "differs from the construction census"),
                               ("foreign@sha256:" + "0"*64, "no qualified Tessera cell")):
            with pytest.raises(ValueError, match=refusal):
                export_arm(inputs | {"image": image}, tmp_path, arm)
            assert sorted(p.name for p in arm.iterdir()) == ["plan.json"]


def checkpoint_unit(checkpoint, index, key):
    from tessera.fused_frame import parse_fused
    from tessera.shared_alphabet import SIDECAR_NAME, hydrate_shared_alphabet, read_shared_tables
    from tessera.unit_codec import window_table_bytes

    member, = parse_fused(load_file(checkpoint / index[key])[key].numpy().tobytes())
    return hydrate_shared_alphabet(member.blob, read_shared_tables(checkpoint / SIDECAR_NAME), window_table_bytes)


def test_cached_qwen4_head_exports_the_selected_activation_over_one_wire(tmp_path, monkeypatch, put):
    from prismaquant.pact_campaign_offload import export_arm

    # The census image serves E4M3 heads, not E2M1 ones.
    formats = ("TESSERA_E4M3_K1_R1024", "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2")
    spec = cached_head_input(tmp_path, monkeypatch, arch=QWEN4_ARCH, model_type="qwen4_moe",
                             image=QWEN4_IMAGE, formats=formats)
    catalog = read_pin(tmp_path, spec["catalog"])["catalog"]
    physical = Path(catalog[formats[0]]["lm_head"]["rel_path"])
    assert catalog[formats[1]]["lm_head"]["rel_path"] == str(physical)
    for fmt, method in zip(formats, ("tessera", "tessera_activation_v1"), strict=True):
        arm = tmp_path / fmt
        inputs = spec | {"assignment": put("pick-" + fmt, {"lm_head": fmt})}
        export_plan(inputs, tmp_path, arm)
        export_arm(inputs, tmp_path, arm)
        checkpoint = arm / "checkpoint"
        config = campaign_json((checkpoint / "config.json").read_bytes())
        assert config["quantization_config"]["quant_method"] == method
        manifest = checkpoint / "tessera_serving_manifest.json"
        assert campaign_json((arm / "export_binding.json").read_bytes())["manifest_sha256"] == file_sha256hex(manifest)
        index = campaign_json((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
        key, = (k for k in index if k.endswith(".wire_bytes"))
        assert checkpoint_unit(checkpoint, index, key) == physical.read_bytes()
        assert not [k for k in index if k.endswith(".trellis_input_global_scale")]


def test_cached_legacy_glm_head_binds_the_image(tmp_path, monkeypatch, put):
    from prismaquant.pact_campaign_offload import export_arm
    from prismaquant.pact_campaign_plan import is_output_head

    fmt, tensor = "TESSERA_E4M3_K1_R1024", "lm_head.weight"
    spec = cached_head_input(tmp_path, monkeypatch, arch="Glm5NextForConditionalGeneration", model_type="glm5_next",
                             image=GLM_IMAGE, formats=(fmt,), legacy=True)
    plan = read_pin(tmp_path, spec["plan_inputs"])
    info = {"source_roles": [{"tensor": tensor}]}
    assert is_output_head(info, plan) and not is_output_head(info, plan | {"output_head_tensor": None})
    spec["assignment"] = put("assignment.json", {"lm_head": fmt})
    export_plan(spec, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="differs from the construction census"):
        export_arm(spec | {"image": QWEN4_IMAGE}, tmp_path, tmp_path)
    null_plan = put("null_head.json", plan | {"output_head_tensor": None})
    with pytest.raises(ValueError, match="different shared wire catalog"):
        export_arm(spec | {"image": QWEN4_IMAGE, "plan_inputs": null_plan}, tmp_path, tmp_path)
    # These cached records are valid unweighted wires. Both missing pins must still refuse a weighted capture.
    table = read_pin(tmp_path, spec["catalog"])
    assert "hout_diag" not in table["catalog"][fmt]["lm_head"]["identity"]["calibration"]
    weighted = put("weighted-manifest.json", {"identity": {"hout_diag_sha256": "a" * 64}})
    reference = put("weighted.references.json", {"canonical_capture": weighted})
    wrong_catalog = put("weighted-catalog.json", table | {"hessian_reference": reference})
    with pytest.raises(ValueError, match="hout_diags presence differs"):
        export_arm(spec | {"hessian_reference": reference, "catalog": wrong_catalog}, tmp_path, tmp_path)
    export_arm(spec, tmp_path, tmp_path)
    checkpoint = tmp_path / "checkpoint"
    manifest = campaign_json((checkpoint / "tessera_serving_manifest.json").read_bytes())
    assert manifest["export_identity"]["runtime_image"] == GLM_IMAGE
    assert manifest["export_identity"]["options"]["fit_tp_size"] == 1
    binding = campaign_json((tmp_path / "export_binding.json").read_bytes())
    index = campaign_json((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
    key, = (name for name in index if name.endswith(".wire_bytes"))
    assert checkpoint_unit(checkpoint, index, key) == Path(table["catalog"][fmt]["lm_head"]["rel_path"]).read_bytes()
    assert binding["manifest_sha256"] == file_sha256hex(checkpoint / "tessera_serving_manifest.json")


def test_host_stage_checks_the_provisioned_producer_tree_before_tessera_loads(tmp_path, campaign_checkout, monkeypatch,
                                                                            capsys, put):
    import runpy
    from prismaquant import campaign_container_spec
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin

    tool = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/pact_host_stage.py"))
    monkeypatch.setitem(tool["_spec"]["pact_tessera_mount"].__globals__, "TESSERA_PINS_ROOT",
                        campaign_container_spec.TESSERA_PINS_ROOT)
    tree = campaign_container_spec.TESSERA_PINS_ROOT / load_tessera_serving_runtime_pin().producer_commit / "src"
    command = tool["host_stage_command"]
    argv, env = command("export-arm", ["arm.json", "out"], environ={"PATH": "/bin", "PYTHONPATH": "/other"},
                        executable="/venv/bin/python")
    assert argv == ["/venv/bin/python", "-B", "-m", "prismaquant.pact_campaign", "export-arm", "arm.json", "out"]
    assert command("wire-embedding", ["wire.json", "out"], environ={"PATH": "/bin"}, executable=argv[0]) == (
        [*argv[:4], "wire-embedding", "wire.json", "out"], env)
    threads = str(len(os.sched_getaffinity(0)))
    assert env == {"PATH": "/bin", "PYTHONPATH": f"{tool['CHECKOUT']}{os.pathsep}{tree}",
                   "PYTHONDONTWRITEBYTECODE": "1", "PYTHONSAFEPATH": "1",
                   "PACT_SOLVE_THREADS": threads, "RAYON_NUM_THREADS": threads}
    # The admitted CPUs size native threads only when the caller does not.
    _, pinned = command("export-arm", ["arm.json", "out"], environ={"RAYON_NUM_THREADS": "3"}, executable=argv[0])
    assert (pinned["RAYON_NUM_THREADS"], pinned["PACT_SOLVE_THREADS"]) == ("3", threads)
    for stage, environ, refusal in (("stage2", {}, "usage"), ("export-arm", {"PACT_IMAGE_DIGEST": "sha256:" + "0"*64},
                                                                "container stage")):
        with pytest.raises(SystemExit, match=refusal):
            command(stage, ["arm.json", "out"], environ=environ, executable="/venv/bin/python")
    # Tessera from anywhere else (here, the test interpreter's install) is refused by the stage itself.
    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    put("arm.json", {})
    with pytest.raises(SystemExit) as refused:
        campaign_main(["export-arm", str(tmp_path / "arm.json"), str(tmp_path / "out")])
    assert refused.value.code == 2 and "outside its provisioned producer tree" in capsys.readouterr().err
    stale = tree / "tessera/__pycache__/export.cpython-312.pyc"
    stale.parent.mkdir()
    stale.write_bytes(b"bytecode")
    with pytest.raises(ValueError, match="differs from its provisioned manifest"):
        command("export-arm", ["arm.json", "out"], environ={}, executable="/venv/bin/python")
    with pytest.raises(SystemExit) as refused:
        campaign_main(["export-arm", str(tmp_path / "arm.json"), str(tmp_path / "out")])
    assert refused.value.code == 2 and "differs from its provisioned manifest" in capsys.readouterr().err


def test_host_stage_ignores_inherited_python_paths_and_refuses_a_changed_tree(tmp_path, campaign_checkout):
    from shutil import copyfile
    from prismaquant import campaign_container_spec

    root, checkout = Path(__file__).resolve().parents[1], tmp_path / "launcher"
    for name in ("tools/pact_host_stage.py", "prismaquant/campaign_container_spec.py",
                 "prismaquant/wire_producer_contract.py", "prismaquant/tessera_producer_tree.py",
                 "prismaquant/digests.py", "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json"):
        (checkout / name).parent.mkdir(parents=True, exist_ok=True)
        copyfile(root / name, checkout / name)
    spec = checkout / "prismaquant/campaign_container_spec.py"
    pins = campaign_container_spec.TESSERA_PINS_ROOT
    spec.write_text(spec.read_text().replace('TESSERA_PINS_ROOT = Path("/mnt/shared/tessera-pins")',
                                             f"TESSERA_PINS_ROOT = Path({str(pins)!r})"))
    hostile = tmp_path / "hostile"
    for module in ("json", "runpy", "pathlib"):
        write(hostile, f"{module}.py", b"raise RuntimeError('hostile import')\n")

    def launch():
        return subprocess.run([sys.executable, "-I", "-B", str(checkout / "tools/pact_host_stage.py"), "export-arm",
                               str(tmp_path / "arm.json"), str(tmp_path / "out")], capture_output=True, text=True,
                              env={"PATH": os.environ["PATH"], "PYTHONPATH": str(hostile), "HOME": str(tmp_path)})

    passed = launch()  # the tree holds, so the stage runs; it then fails on the missing spec or module
    assert passed.returncode != 0 and "hostile" not in passed.stderr and "pact_campaign" in passed.stderr
    assert "provisioned manifest" not in passed.stderr
    stale = next(pins.iterdir()) / "src/tessera/__pycache__/export.cpython-312.pyc"
    stale.parent.mkdir()
    stale.write_bytes(b"bytecode")
    refused = launch()
    assert refused.returncode != 0 and "hostile" not in refused.stderr
    assert "differs from its provisioned manifest" in refused.stderr


@pytest.mark.parametrize("marker", [False, True])
def test_container_export_arm_keeps_its_read_only_mount_check(tmp_path, monkeypatch, put, marker):
    from prismaquant.pact_campaign_io import readonly_files
    from prismaquant.pact_campaign_offload import export_arm

    # A marker alone or a launcher digest alone selects the container checks. A marker with read-only
    # mounts and no launcher digest is still refused, also for a plan with no environment pins.

    fmt = "TESSERA_E4M3_K1_R1024"
    spec = cached_head_input(tmp_path, monkeypatch, arch="Glm5NextForConditionalGeneration", model_type="glm5_next",
                             image=GLM_IMAGE, formats=(fmt,), legacy=True)
    spec["assignment"] = put("assignment.json", {"lm_head": fmt})
    export_plan(spec, tmp_path, tmp_path)
    assert read_pin(tmp_path, spec["plan_inputs"]).get("environment") is None
    if marker:
        monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", (tmp_path / "assignment.json",))
    else:
        monkeypatch.setenv("PACT_IMAGE_DIGEST", GLM_IMAGE.rpartition("@")[2])
        monkeypatch.setattr("prismaquant.pact_campaign_io.readonly_files", readonly_files)
    with pytest.raises(ValueError, match="launcher image differs" if marker else "read-only mount"):
        export_arm(spec, tmp_path, tmp_path)
    assert not (tmp_path / "export_binding.json").exists()


def test_host_export_binds_the_serving_image_without_its_launcher(tmp_path, monkeypatch):
    from prismaquant.pact_campaign_io import SPARK_STAGES, measured_environment

    image = QWEN4_IMAGE
    pins = dict(serving=dict(image=image, packages={"no-such-package": "1"}))
    plan, spec = dict(environment=pins), dict(image=image, environment=pins)
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    measured_environment(plan, spec, "serving", launcher=False)
    for changed, launcher in ((dict(spec, image="other@sha256:" + "0"*64), False), (spec, True)):
        with pytest.raises(ValueError, match="launcher image differs"):
            measured_environment(plan, changed, "serving", launcher=launcher)
    monkeypatch.setenv("PACT_IMAGE_DIGEST", image.rpartition("@")[2])
    with pytest.raises(Exception, match="no-such-package"):
        measured_environment(plan, spec, "serving")
    assert "export-arm" not in SPARK_STAGES


@pytest.mark.parametrize(("rows", "cols", "fp8"), [(64, 128, True), (128, 129, False), (64, 256, True)])
def test_qwen4_public_head_menu_checks_producer_shape(tmp_path, put, rows, cols, fp8):
    from prismaquant.model_profiles import detect_profile
    from prismaquant.tessera_menu import tessera_output_head_formats

    config = dict(architectures=[QWEN4_ARCH], model_type="qwen4_moe", vocab_size=rows,
                  hidden_size=cols, num_hidden_layers=1, tie_word_embeddings=False)
    put("config.json", config)
    save_file({"lm_head.weight": torch.zeros(rows, cols, dtype=torch.bfloat16)}, tmp_path / "model.safetensors")
    context = ServingContext("sm_121", "dense", "resident", QWEN4_IMAGE, "eager")
    menu = tessera_output_head_formats(tmp_path, detect_profile(str(tmp_path), config=config), context)
    assert "TESSERA_BF16_K1_R1024" in menu
    assert STATIC_NVFP4 not in menu
    assert "TESSERA_E2M1_K2_R896@e2m1_group16_ue4m3_dynamic_t2" not in menu  # The census image has no E2M1 cell.
    assert ("TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2" in menu) is fp8
    assert ("TESSERA_E4M3_K1_R1024" in menu) is fp8


@pytest.mark.parametrize(("model_type", "architectures", "image", "admitted"), [
    pytest.param("qwen4_moe", [QWEN4_ARCH], QWEN4_PLAN_IMAGE, (), id="qwen4-on-old-image"),
    pytest.param("qwen4_moe", [QWEN4_ARCH], GLM_IMAGE, (), id="qwen4-on-glm"),
    pytest.param("qwen4_moe", [QWEN4_ARCH], QWEN4_IMAGE, (
        "TESSERA_E4M3_K1_R1024",
        "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2",
        "TESSERA_E4M3_K1_R1088@e4m3_per_row_unfloored_t2",
        "TESSERA_BF16_K1_R1024",
    ), id="qwen4-on-qwen4"),
    pytest.param("glm5_next", ["Glm5NextForConditionalGeneration"], GLM_IMAGE,
                 ("TESSERA_E4M3_K1_R1024",), id="glm-on-glm"),
    pytest.param("qwen4_moe", [QWEN4_ARCH], "none@sha256:" + "0" * 64, (), id="unknown-image"),
    pytest.param("qwen4_moe", [QWEN4_ARCH, "Glm5NextForConditionalGeneration"], QWEN4_IMAGE, (),
                 id="conflicting-architectures"),
])
@pytest.mark.parametrize("endpoint", ["menu", "export"])
def test_standalone_head_binds_construction_image(tmp_path, put, model_type, architectures, image, admitted, endpoint):
    from prismaquant.activation_operators import candidate_activation
    from prismaquant.model_profiles import detect_profile
    from prismaquant.tessera_export_lane import TesseraExportLaneError, require_assignment_scope
    from prismaquant.tessera_lane import allocation_head_formats
    from prismaquant.tessera_serving_scope import ServingTarget, scope_provenance

    rows, cols = (248320, 2048) if model_type == "qwen4_moe" else (154880, 4096)
    config = dict(architectures=architectures, model_type=model_type, vocab_size=rows, hidden_size=cols,
                  num_hidden_layers=1, num_nextn_predict_layers=0, tie_word_embeddings=False)
    put("config.json", config)
    # The admission paths read only the header. Give the real shape a sparse payload.
    size = rows * cols * 2
    header = codec.encoded({"lm_head.weight": dict(dtype="BF16", shape=[rows, cols], data_offsets=[0, size])})
    with (tmp_path / "model.safetensors").open("wb") as shard:
        shard.write(struct.pack("<Q", len(header)) + header)
        shard.truncate(shard.tell() + size)
    target = ServingTarget(platform="sm_121", execution_mode="eager", residency="resident", runtime_image=image)
    context = target.context("dense")
    fp8 = "TESSERA_E4M3_K1_R1024"
    if endpoint == "menu":
        menu = allocation_head_formats(tmp_path, detect_profile(str(tmp_path), config=config), context)
        assert set(admitted) <= menu
        assert (fp8 in menu) == (fp8 in admitted)
        if not admitted:
            assert not menu
        return

    for fmt in sorted(set(admitted) | {fp8, STATIC_NVFP4, "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2"}):
        scope = scope_provenance(target, {"lm_head": replace(context, activation_contract=candidate_activation(fmt))})
        assignment = put(f"{fmt}.json", {"lm_head": fmt, "__prismaquant__": {
            "export_container": "tessera", "tessera_serving_scope": scope,
        }})
        path = tmp_path / assignment["path"]
        if fmt not in admitted:
            with pytest.raises(TesseraExportLaneError, match="output head refused"):
                require_assignment_scope(tmp_path, path, target=target)
        else:
            route = require_assignment_scope(tmp_path, path, target=target)["by_unit"]["lm_head"]
            assert route["in_scope"] and route["qualifications"] == ["device_qualified"]
            assert (route["out_features"], route["in_features"]) == (rows, cols)
            assert {cell["runtime_image"] for cell in route["regime_routes"]} == {image}


@pytest.mark.parametrize(("stage", "change", "refusal"), [
    ("stage2", "", None), ("stage2", "sidecars", None), ("stage4", "", None), ("stage4", "commit fallback", "serving commit"),
    ("stage4", "tp2", None),
    ("stage2", "source", "serving source digest"), ("stage4", "commit", "serving commit"),
    ("stage2", "missing commit", "serving commit"), ("stage4", "contract", "not the pinned Tessera"),
    ("stage2", "mode", "TESSERA_SERVE_MODE"), ("stage4", "missing image", "different serving image"),
    ("stage4", "dangling commit", "serving commit"),
    ("stage2", "legacy contract", "not the pinned Tessera"), ("stage4", "legacy commit", "serving commit"),
    ("stage2", "upgrade", None), ("stage4", "upgrade", None), ("stage4", "upgrade capture", "unbound capture environment"),
])
def test_measure_arm_uses_pinned_metadata_with_the_baked_code(tmp_path, monkeypatch, put, stage, change, refusal):
    import sys
    from importlib import metadata
    from safetensors.torch import save
    from prismaquant.pact_campaign_io import runtime_reply
    from prismaquant.tessera_contract_resource import contract_resource_path
    from prismaquant.tessera_serving_runtime_pin import installed_tessera_contract_sha256
    from tools import pact_runtime_measure as measure

    original = contract_resource_path()
    upgrade = change.startswith("upgrade")  # #6184: the plan pins one image, and the job serves its audited upgrade
    code = QWEN4_CODE
    mounted = tmp_path / "mounted.json"
    mounted.write_bytes(original.read_bytes() if change != "contract" else b"{}")
    baked = tmp_path / "baked.json"
    baked.write_bytes(mounted.read_bytes() if change == "legacy commit" else codec.encoded({"contract_version": 80}))
    monkeypatch.setattr("prismaquant.tessera_contract_resource.contract_resource_path", lambda: baked)
    assert (installed_tessera_contract_sha256() == file_sha256hex(mounted)) == (change == "legacy commit")
    monkeypatch.setattr(measure, "TESSERA_CONTRACT_TARGET", mounted)
    marker = tmp_path / "commit"
    monkeypatch.setattr(measure, "TESSERA_IMAGE_COMMIT", marker)
    monkeypatch.delenv("TESSERA_GIT", raising=False)
    if change in ("commit fallback", "commit", "dangling commit"):
        monkeypatch.setenv("TESSERA_GIT", QWEN4_CODE["tessera_commit"])
    if change == "dangling commit":
        marker.symlink_to(tmp_path / "absent")
    elif change not in ("commit fallback", "missing commit"):
        marker.write_text(("0"*40 if change == "commit" else code["tessera_commit"]) + "\n")
    monkeypatch.setitem(sys.modules, "tessera.serving.source_identity", SimpleNamespace(
        serving_source_sha256=lambda: "0"*64 if change == "source" else code["serving_source_sha256"]))
    monkeypatch.setattr(measure, "require_spark_host", lambda: None)
    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    monkeypatch.setenv("TESSERA_SERVE_MODE", "streamed" if change == "mode" else "resident")
    legacy = change.startswith("legacy")
    image = GLM_IMAGE if legacy else QWEN4_IMAGE
    digest = image.split("@")[1]
    if change == "missing image":
        monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    else:
        monkeypatch.setenv("PACT_IMAGE_DIGEST", digest)
    checkpoint = tmp_path / "model"
    architectures = ["Glm5NextForConditionalGeneration" if legacy else "Qwen4MoeForConditionalGeneration"]
    source_config = dict(architectures=architectures)
    original_model = tmp_path / "source-model" if stage == "stage2" else checkpoint
    config = write(original_model, "config.json", codec.encoded(source_config))
    side = sidecar_wires() if change == "sidecars" else NO_SIDECARS
    body = sidecar_wires()
    frames = {"q": body.frames[MTP]} if stage == "stage2" else {}
    shard = write(checkpoint, "model.safetensors", save({"embed": torch.zeros(1)} | sidecar_tensors(frames | side.frames)))
    fmt = BF + "_R1024"
    assignment = {"q": fmt} if stage == "stage2" else {}
    blocks = [dict(module="q", members=["q"], candidate_formats=[[fmt, fmt]])] if assignment else []
    topo = put("topology", {"blocks": blocks, "fixed_wire_manifest": {}})
    plan = dict(architectures=architectures,
                stacks={}, shared_files={},
                topology_sha256=topo["sha256"], tensor_parallel=1, fixed_members={}, expert_units={},
                source_keys=dict.fromkeys(assignment, "q.weight"),
                producer_modules=dict.fromkeys(assignment, "q"), runtime_modules=dict.fromkeys(assignment, "q"),
                model=str(original_model), config_sha256=config["sha256"], index_sha256=None)
    if change == "sidecars":
        plan.update(sidecar_plan(monkeypatch))
    if change == "tp2":
        plan["tensor_parallel"] = 2
        monkeypatch.setenv("WORLD_SIZE", "2")
    if upgrade:
        plan["environment"] = {"capture": {"image": GLM_IMAGE}, "serving": {"image": QWEN4_PLAN_IMAGE}}
    plan_pin = put("plan", plan)
    source = put("source", {"model.safetensors": shard["sha256"]})
    ids = write(tmp_path, "ids", save({"input_ids": torch.tensor([[1, 2], [3, 4]])}))
    spec = dict(plan_inputs=plan_pin, topology=topo, image=image, checkpoint=str(checkpoint), arm="test-arm",
                source_files=source, fit_ids=ids, gate_ids=ids)
    if upgrade:
        spec["environment"] = {"capture": {"image": image if change == "upgrade capture" else GLM_IMAGE}, "serving": {"image": image}}
    if refusal:
        with pytest.raises(ValueError, match=refusal):
            measure.measure_arm(stage, spec, tmp_path, tmp_path/"out")
        return

    opened, begins = {}, []
    logits = torch.arange(6, dtype=torch.float32)
    group = SimpleNamespace(rank=0, world_size=2, cpu_group=object())

    class Engine:
        def __init__(self, **options):
            assert options["model"] == str(checkpoint)
            if change == "tp2":
                assert (options["distributed_executor_backend"], options["tensor_parallel_size"]) == ("external_launcher", 2)
            assert os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION") == "1"

        def apply_model(self, worker):
            assert os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION") == "1"
            request = worker.keywords["request"]
            if change == "tp2":
                current.update(request)
                if group.rank:
                    return [peer_reply(request)]
            if request["action"] == "open":
                opened.update(request["args"])
            if request["action"] == "begin":  # Stage 2 sends the routes of a phase with its capture forward only.
                begins.append((request["args"]["mode"], request["args"]["routes"]))
            if request["action"] == "logits":
                probe = SimpleNamespace(rank=0, hidden=logits.expand(2, -1), score_logits=lambda x: (x, {}))
                return [runtime_reply(dict(request, rank=0), lambda: score_window(probe, **request["args"]))]
            launches = {"q": dict(shape="M2:N32:K256", contract="bf16_unquantized", policy="TESSERA_BF16:resident",
                                  symbol=BF16_LAUNCH[0], decoder=BF16_LAUNCH[1])} if assignment else {}
            result = {"open": 0, "finish": dict(records=launches, order=list(assignment), joined=0., whole=0.),
                      "extensions": {"tessera.so": "a"*64}, "inventory": {"rank": 0}}
            if request["action"] == "isolate":
                return [runtime_reply(dict(request, rank=0), lambda: dict.fromkeys(request["args"]["order"], 1.))]
            return [runtime_reply(dict(request, rank=0), lambda: result.get(request["action"], {}))]

        def generate(self, *args, **kwargs):
            sample = SimpleNamespace(logprob=logits.log_softmax(-1)[5].item())
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[5], logprobs=[{5: sample}])])]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=lambda **kw: kw))
    version = metadata.version
    monkeypatch.setattr(metadata, "version", lambda name: "test" if name == "vllm" else version(name))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    out = tmp_path / "out"
    out.mkdir()
    identity = code | {"contract_sha256": file_sha256hex(mounted)}
    if change == "tp2":
        # Run both drivers in order. Replay rank zero's real replies against rank one's private paths.
        import torch.distributed as dist
        spec["kind"] = "teacher"
        name = "arm.json"
        other = tmp_path / "peer"
        other.mkdir()
        current, recorded = {}, []
        def peer_reply(request):
            args = dict(request["args"])
            if request["action"] == "open":
                args["scratch"] = str(other)
            if request["action"] == "logits":
                args["destination"] = str(other / Path(args["destination"]).name)
            return runtime_reply(dict(request, rank=1, args=args), lambda: 1 if request["action"] == "open" else dict(rank=1, records={}))
        def gather(rows, local, **kwargs):
            assert kwargs["group"] is group.cpu_group
            if isinstance(local, tuple):
                rows[:] = [(str(tmp_path), str(root)) for root in (out, other)]
            elif group.rank:
                rows[:] = [recorded.pop(0), local]
            else:
                recorded.append(local)
                rows[:] = [local, peer_reply(current)]
        monkeypatch.setattr(dist, "all_gather_object", gather)
        monkeypatch.setattr(dist, "barrier", lambda group: None)
        monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(get_world_group=lambda: group))
    elif stage == "stage4":
        scope = receipt_fixture(tmp_path)["scope"]
        scope["operators"] = {BF + "_R1024/q": op_row(BF, "q", ["q"], [1024])}
        spec["kind"] = "teacher"
        flags = {k: os.environ.get(k, "unset") for k in ("TESSERA_DENSE_FUSED", "TESSERA_FUSED_E4M3_MMA",
                                                        "VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_PLUGINS")}
        flags["engine_options"] = codec.text({k: v for k, v in measure.serving_options(plan, spec).items() if k != "model"})
        protocol = put("protocol", {})
        scope.update(identity, runtime_image_digest=digest, profile_sha256=plan_pin["sha256"],
                     checkpoint_sha256=shard["sha256"], runtime_flags=flags, protocol_sha256=protocol["sha256"],
                     tessera_e4m3_decode_once=os.environ.get("TESSERA_E4M3_DECODE_ONCE", "unset"))
        spec.update(scope=put("scope", scope),
                    receipt=put("stage2", {"scope": scope, "evidence": {"gate_ids": ids, "protocol": protocol}}))
        name = "arm.json"
    else:
        monkeypatch.setattr("prismaquant.pact_campaign_offload.bind_export", lambda *a, **kw: [])
        modules = {"q": dict(family="TESSERA_BF16", container_bytes=body.bytes[MTP], roles=[
            dict(body.modules[MTP]["roles"][0], tensor="q.weight")])} | side.modules
        config = write(checkpoint, "config.json", codec.encoded(source_config | {
            "quantization_config": {"config_groups": {name: {"targets": [name]} for name in modules}},
        }))
        manifest = write(checkpoint, "tessera_serving_manifest.json", codec.encoded(dict(
            modules=modules, totals=dict(on_disk_bytes=body.bytes[MTP] + sum(side.bytes.values())))))
        binding = put("binding", dict(plan_inputs_sha256=plan_pin["sha256"], source_files_sha256=source["sha256"],
                                      manifest_sha256=manifest["sha256"], config_sha256=config["sha256"],
                                      files={"model.safetensors": shard["sha256"]}))
        spec.update(manifest_sha256=manifest["sha256"], export_binding=binding, assignment=put("assignment", assignment),
                    placement={"layout": "uniform"}, reps=8, isolated_stream_prime_cycles=2000, seed=0,
                    phases={"prefill": {"windows": [0], "context_length": 2}})
        name = "census-rank-0.json"
        if upgrade:  # an export that names no image was made for the plan image, and the upgrade does not serve it
            with pytest.raises(ValueError, match="export-arm used a different serving image"):
                measure.measure_arm(stage, spec, tmp_path, out)
            spec["export_binding"] = put("upgraded-binding", read_pin(tmp_path, binding) | {"image": image})
    monkeypatch.delenv("VLLM_ALLOW_INSECURE_SERIALIZATION", raising=False)
    measure.measure_arm(stage, spec, tmp_path, out)
    assert "VLLM_ALLOW_INSECURE_SERIALIZATION" not in os.environ
    census = campaign_json((out/name).read_bytes())
    runtime = census["runtime"]
    if change == "tp2":
        assert runtime["tp"] == 2 and "ep_size" not in runtime
        assert len(read_pin(out, census["teacher_logits"])["windows"]) == 2
        group.rank = 1
        measure.measure_arm(stage, spec, tmp_path, other)
        assert not recorded and not list(other.iterdir())
    assert {key: runtime[key] for key in identity} == identity and runtime["image_digest"] == digest
    # The embedding and MTP sidecars have no block operator. The probe gets the censused embedding owner (#6077).
    assert opened["names"] == dict.fromkeys(assignment, "q") and opened["manifests"].keys() == assignment.keys()
    assert opened["embedding"] == (EMB_RT if change == "sidecars" else None)
    if change == "sidecars":
        assert census["operators"].keys() == {fmt + "/q"}
        assert census["wire_container_bytes"] == {"q": body.bytes[MTP]} | side.bytes
    if stage == "stage2":
        assert census["wire_digests"] == {"q.wire_bytes": body.digests[MTP + ".wire_bytes"]} | side.digests
        assert begins[0] == ("capture", {}) and len(begins) > 8 and {r for _, r in begins[1:]} == {None}


def test_vllm_apply_model_serialization_restores_previous_env_on_error(monkeypatch):
    from tools import pact_runtime_measure as measure

    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "0")
    with pytest.raises(RuntimeError, match="boom"):
        with measure._vllm_apply_model_serialization():
            assert os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION") == "1"
            raise RuntimeError("boom")
    assert os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION") == "0"


def test_offload_validates_native_scale_in_a_separate_shard(tmp_path):
    weight, scale = "layers.14.lookup.weight", "layers.14.lookup.scale"
    mapping = {weight: "47.safetensors", scale: "48.safetensors"}
    save_file({weight: torch.ones(2, 256).to(torch.float8_e4m3fn)}, tmp_path / mapping[weight])
    path = tmp_path / mapping[scale]
    save_file({scale: torch.full((2, 8), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)}, path)
    hashes = {name: file_sha256hex(tmp_path / name) for name in mapping.values()}
    spec = dict(index=write(tmp_path, "index", codec.encoded(dict(weight_map=mapping))),
                sha256sums=write(tmp_path, "sums", codec.encoded(hashes)))
    expected = {weight: dict(shape=[2, 256], dtype="F8_E4M3"), scale: dict(shape=[2, 8], dtype="F8_E8M0")}
    names, files = shared_files(spec, tmp_path, expected)
    assert names == mapping and {k: v["sha256"] for k, v in files.items()} == hashes
    save_file({scale: torch.zeros(2, 8, dtype=torch.uint8)}, path)
    with pytest.raises(ValueError, match="wrong shared shard roster"):
        shared_files(spec, tmp_path, expected)


def test_offload_split_source_and_arm_view(tmp_path, campaign_checkout):
    src, shared, body, view = [tmp_path / k for k in ("src", "shared", "body", "view")]
    for d in (src, shared, body, view):
        d.mkdir()
    ngram = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    x = torch.tensor([17., 19.], dtype=torch.bfloat16)
    save_file(dict(ngram=ngram, weight=x), src / "mixed.safetensors")
    write(src, "model.safetensors.index.json", codec.encoded(dict(weight_map=dict.fromkeys(("ngram", "weight"), "mixed.safetensors"))))
    shard = shared / "rows.safetensors"
    save_file(dict(ngram=ngram), shard)
    index = write(shared, "ngram.index.json", codec.encoded(dict(weight_map=dict(ngram=shard.name))))
    sums = write(shared, "sums.json", codec.encoded({shard.name: file_sha256hex(shard)}))
    mapping, files = shared_files(dict(index=index, sha256sums=sums), shared, dict(ngram=dict(shape=[3, 4])))
    plan = dict(model=str(src), shared_files=dict(files=files, weight_map=mapping, payload_bytes=24))
    write(src, "config.json", b'{"model_type":"fixture"}')
    plan.update(index_sha256=file_sha256hex(src/"model.safetensors.index.json"), fixed_source_bytes={"weight":4, "ngram":24}, config_sha256=file_sha256hex(src/"config.json"))
    spec = dict(plan_inputs=write(tmp_path, "plan.json", codec.encoded(plan)), source_files=write(
        tmp_path, "source-files.json", codec.encoded({"mixed.safetensors":file_sha256hex(src/"mixed.safetensors")})))
    body_source(spec, tmp_path, body)
    os.link(src/"config.json",body/"config.json")
    idx = "model.safetensors.index.json"
    body_index = campaign_json((body / idx).read_bytes())
    assert body_index == dict(metadata=dict(total_size=4), weight_map=dict(weight="mixed.safetensors"))
    view_spec = dict(spec, body=str(body), shared_proof=file_pin(body/"shared_proof.json"),
                     body_index=file_pin(body/idx, base=body))
    arm_view(view_spec, tmp_path, view)
    assert campaign_json((view / idx).read_bytes()) == dict(metadata=dict(total_size=28),
        weight_map=dict(weight="mixed.safetensors",ngram="rows.safetensors"))
    assert Path(campaign_json((view / "mounts.json").read_bytes())[shard.name]["source"]).samefile(shard)
    rows = shard.read_bytes()
    shard.write_bytes(rows[:-1] + bytes([rows[-1] ^ 1]))
    arm_view(view_spec, tmp_path, tmp_path/"same-size")
    shard.write_bytes(rows[:-1])
    with pytest.raises(ValueError, match="size"):
        arm_view(view_spec, tmp_path, tmp_path/"truncated")
    shard.write_bytes(rows)
    assert read_pin(tmp_path, view_spec["shared_proof"])["files"] == {
        "mixed.safetensors": file_sha256hex(body / "mixed.safetensors")}
    block = dict(module="weight", members=["weight"], candidate_formats=[[BF + "_R1024", BF + "_R1024"]])
    topo = write(tmp_path, "inputs/topology.json", codec.encoded({"blocks": [block]}))
    job_plan = write(tmp_path, "inputs/job-plan.json", codec.encoded(plan | dict(
        tensor_parallel=1, topology_sha256=topo["sha256"], architectures=["Qwen4MoeForConditionalGeneration"])))
    request = dict(stage="stage2", plan_inputs=job_plan, topology=topo, work_dir=str(tmp_path/"work"),
        measurement={"checkpoint_mounts":file_pin(view/"mounts.json")}, image=QWEN4_IMAGE,
        arms={"baseline": dict(checkpoint="/checkpoint", placement={"layout": "uniform"},
                               assignment=write(tmp_path, "inputs/assignment.json", codec.encoded({"weight": BF + "_R1024"})))})
    jobs(request, tmp_path, tmp_path/"jobs", tmp_path/"jobs")
    job, = campaign_json((tmp_path/"jobs/jobs.json").read_bytes())
    assert job["name"] == "stage2-baseline" and job["argv"][-1] == str(tmp_path/"work/stage2-baseline")
    launch = campaign_json(job["argv"][4].encode())
    assert launch["env"]["TESSERA_SERVE_MODE"] == "resident"
    assert launch["env"]["PYTHONPATH"] == "/workspace"
    mounts = {m["target"]: (m["source"], m["readonly"]) for m in launch["container"]["mounts"]}
    for name, path in [(idx,view/idx), ("config.json",body/"config.json"),
                       ("mixed.safetensors",body/"mixed.safetensors"), (shard.name,shard)]:
        assert mounts["/checkpoint/"+name] == (str(path), True)
    assert mounts[str(src/"config.json")] == (str(src/"config.json"), True)
    assert mounts[str(shared)] == (str(shared), True)
    assert mounts["/run/prismaquant/flux-hostname"] == ("/etc/hostname", True)
    assert all(any(Path(crate["path"]).is_relative_to(target) and source == target and readonly
                   for target, (source, readonly) in mounts.items())  # a Spark container sees every aarch64 engine
               for crate in campaign_json(DEFAULT_MANIFESTS_PATH.read_bytes())["architectures"]["aarch64"]["crates"].values())
    for target in ("relative", "/safe/../usr", "/workspace", "/run/prismaquant/view", "/opt", "/bad,target",
                   src / "unused", body, shared, view, tmp_path / "work/subdir", tmp_path / "jobs"):
        request["arms"]["baseline"]["checkpoint"] = str(target)
        with pytest.raises(ValueError, match="checkpoint mount target"):
            jobs(request, tmp_path, tmp_path/"jobs", tmp_path/"jobs")
    env = dict(capture=dict(image="capture@sha256:"+"d"*64), serving=dict(image=None))
    hplan = write(tmp_path, "capture-plan.json", codec.encoded(plan | dict(environment=env, architectures=[], topology_sha256=topo["sha256"])))
    digest_cache, work = tmp_path/"digests", tmp_path/"work"
    jobs(dict(stage="capture-hessians", plan_inputs=hplan, topology=topo, work_dir=str(work),
              measurement=dict(source_digest_cache=str(digest_cache))), tmp_path, tmp_path/"hj", tmp_path/"hj")
    row, = campaign_json((tmp_path/"hj/jobs.json").read_bytes())
    launch = campaign_json(row["argv"][4].encode())["container"]
    assert row["name"] == "capture-hessians" and row["tensor_parallel"] == 1 and launch["image"] == env["capture"]["image"]
    mounts = {m["target"]: (m["source"], m["readonly"]) for m in launch["mounts"]}
    for path in (src, shared, digest_cache, work):
        assert mounts[str(path)] == (str(path), path in (src, shared))
    assert all(any(Path(crate["path"]).is_relative_to(target) and source == target and readonly
                   for target, (source, readonly) in mounts.items())  # a Spark container sees every aarch64 engine
               for crate in campaign_json(DEFAULT_MANIFESTS_PATH.read_bytes())["architectures"]["aarch64"]["crates"].values())
    env["serving"]["image"] = GLM_IMAGE
    pins = write(tmp_path, "pins.json", codec.encoded(env))
    serving = dict(stage="stage2", plan_inputs=hplan, topology=topo, work_dir=str(work), environment=pins)
    with pytest.raises(ValueError, match="requires a non-empty architectures list"):
        jobs(serving, tmp_path, work, work)
    serving_plan = dict(read_pin(tmp_path, hplan), architectures=[QWEN4_ARCH])
    serving["plan_inputs"] = write(tmp_path, "serving-plan.json", codec.encoded(serving_plan))
    with pytest.raises(ValueError, match="serving image differs from the construction census"):
        jobs(serving, tmp_path, work, work)
    save_file(dict(weight=x.view(torch.float16)), body/"mixed.safetensors")
    with pytest.raises(ValueError, match="layout"):
        arm_view(view_spec, tmp_path, tmp_path/"changed")
    save_file(dict(ngram=ngram.T.contiguous(), weight=x), src / "mixed.safetensors")
    with pytest.raises(ValueError, match="shared table layout"):
        body_source(spec, tmp_path, body)


@pytest.mark.parametrize("change", ["none", "rank", "arm", "overlap", "measured_overlap", "coordinates", "crossed", "wire",
                                    "span_overlap", "span_touch", "span_missing", "valid_capture", "foreign_capture", "on_policy", "swapped_trace", "fused_trace",
                                    "singleton", "singleton_omitted", "singleton_wrong", "pricing", "stamped", "upgraded",
                                    "singleton_sidecars", "singleton_sidecars_producer", "singleton_sidecars_fit1",
                                    "singleton_sidecars_unfitted", "singleton_sidecars_mcw1", "singleton_sidecars_mcw1_estimate",
                                    "stamped_missing", "stamped_source", "stamped_commit", "stamped_contract",
                                    "arm_image", "foreign_plan_image", "explicit_plan_image", "matching_plan_image",
                                    "foreign_architecture",
                                    "absent_architecture", "mixed_architecture", "rank_valid-1", "rank_rows-1",
                                    "rank_columns-1", "rank_missing-1", "slices-1",
                                    "static-1", "static_b2-1", "static_census-1", "static_groups-1", "mx_groups-1",
                                    "unplanned-1", "later_bad-1", "wrong_shape-1", "streamed-1", "wrong_contract-1", "sampled-1",
                                    *(f"{case}-{batch}" for case in ("pricing", "body", "head") for batch in (1, 2))])
def test_two_rank_campaign_receipt_uses_measured_backings_and_pairs(tmp_path, change, monkeypatch, put):
    from safetensors.torch import save
    from prismaquant.pact_campaign_receipt import assemble_stage2
    from prismaquant.tessera_runtime_contract import contract_path
    case, _, batch = change.partition("-")
    sliced = case == "slices"
    static = case.startswith("static")
    rank_geometry = case.startswith("rank_")
    left = QKVZ if sliced else "qkv"
    right = "lm_head" if case == "sampled" else "out"
    order = [left, right]
    unplanned_fault = case in ("later_bad", "wrong_shape", "streamed", "wrong_contract")
    launch_test = bool(batch)
    # #6077: an input embedding and one MTP module at TP2, beside a pinned frame that has fixed_wire > 0.
    sidecars = change.startswith("singleton_sidecars")
    stamped = change.startswith("stamped") or change == "upgraded" or case == "unplanned" or sliced or sidecars
    code = QWEN4_CODE
    batch, width = (int(batch), 16) if launch_test else (1, 1)
    family, route, activation, launch = (
        (FP8, "TESSERA_FP8", "fp8_per_token_dynamic", ["tessera::window_gemm_dense", "native_window_gemm"])
        if launch_test else (BF, "TESSERA_BF16", "bf16_unquantized", ["bf16.kernel", "resident"]))
    if case == "unplanned":
        # Legacy window_gemm_dense (QWEN3_IMAGE) is unqualified on QWEN4_IMAGE.
        launch = ["tessera::window_gemm_dense", "native_window_gemm"]
    if sliced:
        activation = "e4m3_per_row_unfloored_t2"
        launch = ["tessera::fused_window_dense_t2", "native_fused_window_dense_e4m3mma_t2"]
    if static:
        family, route, activation = FP4, "TESSERA_NVFP4", "e2m1_group16_ue4m3_static"
        launch = ["tessera.routed_fused_e2m1.dense_forward_quantized", "native_fused_window_dense_e2m1"]
    image = QWEN3_IMAGE if unplanned_fault or rank_geometry else LFM_IMAGE if static else QWEN4_IMAGE if stamped else GLM_IMAGE
    rung = 896 if static else 1024
    fmt = f"{family}_R{rung}" + ("@" + activation if sliced else "")
    sampled_head = launch_test and image == GLM_IMAGE
    members = {left: list(QKVZ_UNITS) if sliced else [left], right: [right]}
    wrap = lambda name: name.replace("model.layers.", "model.language_model.layers.") if sliced else name
    producers = {left: wrap(left), right: "lm_head" if sampled_head else right}
    source_keys = {unit: wrap(unit) + ".weight" for unit in members[left]}
    source_keys[right] = "lm_head.weight" if sampled_head else right + ".weight"
    fixed = {"qkv": fmt} if change.startswith("singleton") else {}
    variable = [n for n in order if n not in fixed]
    def alias(name):
        return name if case == "sampled" or unplanned_fault or rank_geometry or sliced or static else "input"
    topo = put("topology.json", dict(blocks=[dict(layer_index=0, input_alias=alias(n), module=n, members=members[n],
        operator_suffix=n, group_name=n, candidate_formats=[[fmt, fmt]]) for n in variable], edges=[],
        fixed_wire_manifest=fixed, fixed_wire={"singleton": 81, "singleton_omitted": None}.get(change, 81 if sidecars else 0)))
    routed = change.endswith("_capture")
    stacks = {"experts": {"layer": 0, "experts": 2}} if routed else {}
    plan_image = {"foreign_plan_image": QWEN4_IMAGE, "explicit_plan_image": QWEN4_IMAGE, "upgraded": QWEN4_PLAN_IMAGE,
                  "matching_plan_image": GLM_IMAGE}.get(change)
    rank_shapes = {unit: [1024, 1024] for unit in source_keys}
    if sliced:
        rank_shapes.update(zip(QKVZ_UNITS, ([8192, 2048], [4096, 2048]), strict=True))
    if rank_geometry:
        rank_shapes[left] = [512, 1024]
    if case == "rank_missing":
        del rank_shapes[left]
    plan_doc = dict(tensor_parallel=2, topology_sha256=topo["sha256"], stacks=stacks,
                    source_keys=source_keys, output_head_tensor=source_keys[right] if sampled_head else None,
                    expert_units={}, fixed_members={n:[n] for n in fixed},
                    producer_modules=producers,
                    runtime_modules={name: name for name in order}, rank_shapes=rank_shapes)
    if plan_image:
        plan_doc["environment"] = {"serving": {"image": plan_image}}
    wires, emb_resident = NO_SIDECARS, [0, 0]
    if sidecars:
        from prismaquant.pact_campaign_plan import _embedding_resident_bytes

        # An export with an output head fits the manifest at the TP degree. An export without one fits it at TP1.
        fitted = 1 if change.endswith("_fit1") else 2
        # #6458: a fixed MCW1 kind 1 lookup; Stage 2 prices its encoded carries, not the Stage 0 rate target.
        mcw1 = "TESSERA_MCW1_K7_R1024" if "_mcw1" in change else None
        wires, emb_resident = sidecar_wires(fitted, mcw1), sidecar_wires(2, mcw1).resident
        # The encoder is deterministic: the two exports have the same frames. The plan and Tessera price each rank the same.
        assert wires.frames == sidecar_wires(2, mcw1).frames and wires.digests == sidecar_wires(2, mcw1).digests
        plan_doc.update(sidecar_plan(monkeypatch, 2, mcw1))
        if mcw1:
            from prismaquant.pact_embedding import lookup_bytes
            assert emb_resident == lookup_bytes(mcw1, EMB_SHAPE, 2, carry_blob_bytes_by_rank=[16, 8])
            assert emb_resident != plan_doc["embedding"]["resident_bytes_by_rank"] == lookup_bytes(mcw1, EMB_SHAPE, 2)
            if change.endswith("_estimate"):  # a census at the Stage 0 estimate is not the encoded lookup
                emb_resident = plan_doc["embedding"]["resident_bytes_by_rank"]
        else:
            assert emb_resident == _embedding_resident_bytes(*EMB_ENTRY.values(), *EMB_SHAPE, 2) and len(set(emb_resident)) == 2
        rank_shapes[MTP] = [16, 256]
    if change != "absent_architecture":
        plan_doc["architectures"] = [{QWEN3_IMAGE: "Qwen3ForCausalLM",
            GLM_IMAGE: GLM_ARCH, LFM_IMAGE: "Lfm2MoeForCausalLM", QWEN4_IMAGE: QWEN4_ARCH}[
                QWEN4_IMAGE if change == "foreign_architecture" else image]]
    if change == "mixed_architecture":
        plan_doc["architectures"].insert(0, QWEN4_ARCH)
    profile = profile_from_config(plan_doc)
    plan_doc["runtime_modules"] = {name: profile.to_vllm_internal_name(name) for name in order}
    if sampled_head:
        plan_doc["runtime_modules"][right] = "language_model.lm_head"
    on_policy = change in ("on_policy", "swapped_trace")
    if on_policy:
        pair, trace_plan = _on_policy_stage_fixture(tmp_path)
        plan_doc.update(trace_plan)
    plan = put("plan.json", plan_doc)
    def tokens(name, rows):
        metadata = {}
        if change.startswith("span_"):
            rows = [[17, 18, 19, 20], [25, 26, 27, 28]] if name == "fit" else [[18, 19], [30, 31]]
            start = 0 if name == "fit" else 4 if change == "span_touch" else 1
            if name == "fit" or change != "span_missing":
                metadata["source_token_spans"] = codec.text([
                    dict(corpus="books", document=str(i), start=start, end=start + len(row)) for i, row in enumerate(rows)])
        return write(tmp_path, name, save({"input_ids": torch.tensor(rows)}, metadata=metadata))
    if change == "measured_overlap":
        fit = tokens("fit", [[17, 18], [25, 26]])
        gate = tokens("gate", [[17], [23]])
    else:
        fit = tokens("fit", [[17]*width, [18]*width])
        gate = tokens("gate", [[18], [17]] if change == "overlap" else [[23]*width, [24]*width])
    source_files = put("files", {"model.safetensors":"1"*64})
    if on_policy:
        fit, gate, source_files = (pair[key] for key in ("fit_ids", "gate_ids", "source_files"))
    modules = {n: dict(family=route, activation_contract=activation, container_bytes=81+2*i, roles=[dict(
        tensor=source_keys[members[n][0]], rows=1024, cols=1024, q256=rung, cached_blob_sha256="a"*64)])
        for i,n in enumerate(order)}
    if sliced:
        modules[left]["roles"] = qkvz_roles()
        for role in modules[left]["roles"]:
            role["tensor"] = wrap(role["tensor"])
    if static:
        for info in modules.values():
            info["input_global_scale"] = 2.
    exported = producers | ({right: "language_model.lm_head"} if sampled_head else {})
    totals = {"per_rank": {"tp_size": 1 if change.endswith("_unfitted") else fitted}} if sidecars else {}
    manifest_doc = dict(modules={exported[n]: v for n, v in modules.items()} | wires.modules,
                        totals=totals | {"on_disk_bytes": 164 + sum(wires.bytes.values())})
    manifest = put("manifest", manifest_doc)
    contract = write(tmp_path, "contract", contract_path().read_bytes())
    legacy_commit = installed_runtime_snapshot().require_exact_pin().commit
    refs = dict(manifest=manifest, census=[], trials=[])
    frames = [{n:{exported[n]+".wire_bytes":dict(bytes=40+r+i)} for i,n in enumerate(order)} for r in range(2)]
    if sidecars:
        from tessera.fused_frame import parse_fused
        from tessera.vocab_geometry import embedding_partition
        from prismaquant.digests import bytes_sha256hex
        from prismaquant.pact_campaign_plan import deployed
        from tools.pact_runtime_rank_frames import producer_rank_frames

        served = tmp_path / "served"
        write(served, "config.json", b"{}")
        save_file(sidecar_tensors(wires.frames), served / "model.safetensors")
        infos, _ = deployed(plan_doc, read_pin(tmp_path, topo), manifest_doc)
        # Each rank reads the whole embedding frame and gathers its vocabulary partition: 64 and 32 of the 96 rows.
        key, (member,) = EMB + ".wire_bytes", parse_fused(wires.frames[EMB])
        sidecar_frames = producer_rank_frames(plan_doc, {MTP: infos[MTP]}, served)
        for rank, rows in enumerate(sidecar_frames):
            _, start, stop = embedding_partition(EMB_SHAPE[0], 2, rank)
            rows[EMB] = {key: dict(bytes=wires.bytes[EMB], sha256=wires.digests[key], parent_sha256=wires.digests[key],
                                   roles=[[member.name, stop - start, bytes_sha256hex(member.blob)]])}
            frames[rank].update(rows)
        assert [rows[EMB][key]["roles"][0][1] for rows in sidecar_frames] == [64, 32]
        mtp_frames = [rows[MTP][MTP + ".wire_bytes"] for rows in sidecar_frames]
        assert mtp_frames[0]["sha256"] != mtp_frames[1]["sha256"] and mtp_frames[0]["parent_sha256"] == wires.digests[MTP + ".wire_bytes"]
        if change.endswith("_producer"):
            # The rank-frame tool cuts the two sidecars of the mounted checkpoint with the rules of the serving loader.
            assert producer_rank_frames(plan_doc, {name: infos[name] for name in wires.modules}, served) == sidecar_frames
    refs["export_binding"] = put("export", dict(manifest_sha256=manifest["sha256"],
        source_files_sha256=source_files["sha256"], plan_inputs_sha256=plan["sha256"], rank_frames=frames))
    inputs = dict(source_files_sha256=source_files["sha256"], split="fit", ids_sha256=fit["sha256"],routing_sha256=None,
        plan_inputs_sha256=plan["sha256"],phases={"decode":dict(windows=list(range(batch)),context_length=width)},reps=8)
    route_spec = {}
    if on_policy:
        route_spec.update({key: pair[key] for key in ("fit_trace", "gate_trace")})
        inputs.update({key + "_sha256": ref["sha256"] for key, ref in route_spec.items()})
        if change == "swapped_trace":
            inputs["gate_trace_sha256"] = inputs["fit_trace_sha256"]
    if routed:
        capture_image = "capture@sha256:"+"a"*64
        capture_inputs = dict(plan_inputs=plan, topology=topo, source_files=source_files, fit_ids=fit, gate_ids=gate, image=capture_image)
        if change == "foreign_capture":
            capture_inputs["topology"] = put("other-topology", {"blocks": list(reversed(order))})
        trace = write(tmp_path, "trace", save({"fit.layers.0.topk_ids": torch.zeros(2,1,1,dtype=torch.long),
                          "gate.layers.0.topk_ids": torch.full((2,1,1), int(change=="valid_capture"))}))
        receipt = put("routes.json", dict(inputs=capture_inputs, routing_traces=trace))
        route_spec = dict(route_capture=receipt, routing_traces=trace, capture_image=capture_image)
        inputs.update(routing_sha256=trace["sha256"], route_capture_sha256=receipt["sha256"])
    for rank in range(2):
        ops, backings, records = {}, [], {}
        prefix = f"rank{rank}/" if rank else ""
        for n,size in [(left,100+rank),(right,121+rank),("norm",8)]:
            key = prefix + (f"{fmt}/{n}" if n != "norm" else "stock")
            if n != "norm":
                rows, cols = [1024], 1024
                if n == left and rank_geometry:
                    rows, cols = [1024 if case in ("rank_rows", "rank_missing") else 512], 4096 if case == "rank_columns" else 1024
                if n == left and sliced:
                    rows, cols = [8192, 4096], 2048
                ops[key] = op_row(family,n,members[n],[rung]*len(rows),rank=rank,alias=alias(n)) | dict(
                    role_rows=rows, columns=cols, activation_contract=activation, launches={"decode":launch})
                if case in ("static_groups", "mx_groups"):
                    ops[key]["reference_scale_group_k"] = [256 if rank else (128 if case == "mx_groups" else 16)]
                head = n == right and sampled_head
                m = batch if head else batch*width
                if rank == 1 and case == ("head" if head else "body"):
                    m = 8
                records[n] = dict(zip(("symbol", "decoder"), launch), kind="dense", platform="sm_121",
                                  contract=activation, policy=route+":resident", shape=f"M{m}:N{sum(rows)}:K{cols}",
                                  state="served", reason=None)
            backings.append(dict(rank=rank,backing=n,byte_count=size,owners=[dict(operator=key,module=n,tensor="weight")]))
        gather = [EMB_RT + ".gather"] if sidecars else []
        backings.extend(dict(rank=rank, backing="emb", byte_count=emb_resident[rank],
                             owners=[dict(operator=prefix + "stock", module=m, tensor="weight")]) for m in gather)
        if case == "wrong_shape":
            records["qkv"]["shape"] = "M256:N4096:K4096"
        if case == "streamed":
            records["qkv"]["policy"] = route + ":streamed"
        if case == "wrong_contract":
            records["qkv"]["contract"] = "bf16_unquantized"
        census = dict(arm="uniform",rank=rank,native_extensions={"fixture.so":"6"*64},runtime=dict(packages={"vllm":"fixture"},image_digest=image.split("@")[1],tp=2,flags={},
            tessera_commit=legacy_commit,contract_sha256=contract["sha256"],decode_once="0",execution_mode="eager"),
            placement=dict(layout="uniform"),isolated_stream_prime_cycles=2000,measurement=inputs,
            checkpoint_manifest_sha256=manifest["sha256"],resident_cuda_bytes=229+2*rank+emb_resident[rank],
            backings=backings,operators=ops,fixed_modules=["norm", *gather], rank_frames_sha256=codec.sha256(frames[rank]), export_binding_sha256=refs["export_binding"]["sha256"],
            rank_wire_bytes={n:40+i+(1-rank if change=="wire" else rank) for i,n in enumerate(order)}
                            | {n: sum(row["bytes"] for row in frames[rank][n].values()) for n in wires.modules},
            launch_records={"decode":records},
            wire_container_bytes={n:m["container_bytes"] for n,m in modules.items()} | wires.bytes)
        if sidecars:
            census["wire_digests"] = wires.digests
        if static:
            census["operative_scales"] = {n: {"dense": 8. if case == "static_census" and n == left else 2.}
                                          for n in order}
        if stamped:
            runtime = census["runtime"]
            runtime.update(code)
            if change == "stamped_missing":
                del runtime["serving_source_sha256"]
            elif field := {"stamped_source": "serving_source_sha256", "stamped_commit": "tessera_commit",
                          "stamped_contract": "contract_sha256"}.get(change):
                runtime[field] = "1" * len(runtime[field])
        refs["census"].append(put(f"c{rank}",census))
        samples = []
        for i in range(8):
            # The two joined draws have a mean residual of 0.625 ms on rank 0 and 0.750 ms on rank 1.
            sample = dict(phase="decode",rep=i,order=variable)
            for side,delta in (("A",-0.01),("B",0.01)):
                x = 1.0+i/100
                sample[side] = dict(left={left: x},right={right: .875},isolated={left: x, right: 1.},
                                    joined={right: x+1.5+rank/8+delta},whole=x+1.75+rank/4+delta)
                if fixed:
                    sample[side].update(left={}, right={}, joined={}, isolated={"out": 1.})
                if change == "crossed":
                    sample[side]["isolated"]["qkv"] = 9 if i % 2 == rank else 1
            samples.append(sample)
        refs["trials"].append(put(f"t{rank}",dict(census_sha256=refs["census"][-1]["sha256"], prime_cycles=2000,measurement=inputs,rows=samples)))
    spec = dict(plan_inputs=plan, topology=topo, fit_ids=fit, gate_ids=gate, source_files=source_files,
                scope={"checkpoint_kind":"operator_fixture"}, arms=dict(uniform=refs), **route_spec)
    if change in ("explicit_plan_image", "matching_plan_image"):
        spec["image"] = GLM_IMAGE
    out = tmp_path/"result"
    if change == "rank":
        refs["trials"][0] = refs["trials"][1]
    if change in ("arm", "arm_image", "coordinates") or case == "later_bad":
        other = deepcopy(refs)
        second = "z-second" if case == "later_bad" else "second"
        for r in range(2):
            census = campaign_json((tmp_path/f"c{r}").read_bytes())
            census["arm"] = second
            if change == "coordinates":
                census["measurement"]["phases"]["decode"]["windows"] = [1]
            if case == "later_bad":
                census["launch_records"]["decode"]["qkv"]["platform"] = "sm_90"
            if change == "arm_image":  # #6184: one arm on the plan image and one arm on its upgrade
                census["runtime"]["image_digest"] = QWEN4_PLAN_IMAGE.split("@")[1]
            ref = other["census"][r] = put(f"d{r}", census)
            if change in ("coordinates", "arm_image") or case == "later_bad":
                trial = campaign_json((tmp_path/f"t{r}").read_bytes())
                if case == "later_bad":
                    for row in trial["rows"]:
                        for side in ("A", "B"):
                            row[side]["isolated"]["qkv"] += 8
                            row[side]["whole"] += 8
                other["trials"][r] = put(f"u{r}", trial | dict(census_sha256=ref["sha256"], measurement=census["measurement"]))
        spec["arms"][second] = other
    if change == "fused_trace":
        spec["fused_evidence"] = {"gate_trace": gate}
    refusal = {"fused_trace": "duplicate fused model evidence", "swapped_trace": "Stage 2 arm differs on trace pair", "rank":"trial census", "arm":"trial census", "arm_image":"different arm runtime",
               "overlap":"fit and gate token windows overlap", "coordinates":"coordinates",
               "measured_overlap": r"fit and gate measured token windows overlap.*decode.*window 0.*context_length=1",
               "static_groups-1":"different native launches across ranks", "mx_groups-1":"different native launches across ranks",
               "wire":"rank wire", "span_overlap":"source token spans overlap", "span_missing":"missing source token spans",
               "foreign_capture":"capture.*topology",
               "foreign_plan_image":"image differs from the campaign plan",
               "explicit_plan_image":"image differs from the campaign plan",
               "absent_architecture":"requires a non-empty architectures list",
               "foreign_architecture":"image differs from the construction census",
               "mixed_architecture":"image differs from the construction census"}.get(change)
    if change.startswith("stamped_"):
        refusal = "runtime contract differs" if change == "stamped_contract" else "serving code differs"
    with pytest.raises(ValueError, match=refusal) if refusal else nullcontext():
        assemble_stage2(spec, tmp_path, out)
    if refusal:
        assert not (out/"receipt.pin.json").exists()
        return
    receipt = campaign_json((out/"commingling_penalties.json").read_bytes())
    if on_policy:
        for key in ("fit_trace", "gate_trace", "fit_ids", "gate_ids"):
            copied = receipt["evidence"][key]
            assert file_sha256hex(out / copied["path"]) == pair[key]["sha256"] == copied["sha256"]
    if change == "crossed":
        times = read_pin(out, receipt["evidence"]["synchronous_isolated"])
        assert times["uniform"]["decode"]["qkv"] == 9
        return
    assert [row["price"]["admitted_ticks"] for row in receipt["boundary_rows"]] == ([] if fixed else [750_000])
    if not fixed:
        assert [row["price"]["admitted_ticks"] for row in receipt["checkpoint_rows"]] == [250_000]
    assert sorted((b["rank"],b["byte_count"]) for b in receipt["resident_inventory"]) == sorted([
        (0,8),(0,100),(0,121),(1,8),(1,101),(1,122), *(enumerate(emb_resident) if sidecars else ())])
    if launch_test or fixed or change in ("pricing", "stamped", "upgraded"):
        catalog_units = {n:dict(blob_sha256="a"*64, source_wire_sha256="a"*64, blob_bytes=1) for n in order}
        b2_units = {n:{fmt:dict(b2=i, shape=[1024,1024], wire_sha256="a"*64)} for i,n in enumerate(variable)}
        if sliced:
            del catalog_units[left], b2_units[left]
            for unit, rows, seals in zip(QKVZ_UNITS, (8192, 4096), ("abc", "d"), strict=True):
                digests = [seal*64 for seal in seals]
                records = [dict(blob_sha256=d, source_wire_sha256=d, blob_bytes=1) for d in digests]
                catalog_units[unit] = records if len(records) > 1 else records[0]
                b2_units[unit] = {fmt: dict(b2=1, shape=[rows, 2048], wire_sha256=role_digest(digests))}
        catalog_doc = {"catalog": {fmt: catalog_units}}
        b2_doc = dict(plan_inputs_sha256=plan["sha256"], weights_sha256="1"*64, routing_traces_sha256=None,
            fit_ids_sha256=fit["sha256"], total_seqs=2, k_probes=1, seed_base=42, seq_len=width,
            token_scope="fixture", gate_estimator="swiglu_finite_delta_v1", probe_distribution="fixture", temperature=1, components=["W", "A", "WA"], per_unit=b2_units)
        if static:
            scale_ref = catalog_doc["input_scales"] = put("input_scales", {n: 2. for n in order})
            b2_doc["served_quantizer"] = registered_quantizer()
            for n, choices in b2_units.items():
                choices[fmt].update(input_scales_sha256=scale_ref["sha256"],
                                    input_global_scale=8. if case == "static_b2" and n == left else 2.)
        from tools.pact_runtime_scales import operative_scales
        catalog, b2 = put("catalog", catalog_doc), put("b2", b2_doc)
        price_spec = dict(plan_inputs=plan, topology=topo, receipt=file_pin(out/"commingling_penalties.json"),
            scope=put("scope", receipt["scope"]), catalog=catalog, sensitivity=[b2], runtime_contract=contract,
            image=image, trial_evidence="trace")
        refusal = "fixed_wire 0 differs from fixed_wire_manifest total 81" if change == "singleton_wrong" else None
        if case in ("head", "body"):
            refusal = "wrong native launch geometry.*" + ("out" if case == "head" else "qkv")
        if case == "unplanned" or unplanned_fault:
            price_spec.pop("topology")
            price_spec["candidate_formats"] = {"dense": [fmt]}
            refusal = ("wrong native launch geometry or contract"
                       if case in ("wrong_shape", "streamed", "wrong_contract") else "unqualified measured launch")
        qualify = launch_agreement if launch_test else lambda *a, **k: {"agreement": {"agrees": True}, "problems": []}
        if rank_geometry and case != "rank_valid":
            refusal = "missing rank shape for qkv" if case == "rank_missing" else "rank geometry differs"
        refusal = {"static_b2": "B2 activation scale differs", "static_census": "physical activation scales differ"}.get(case, refusal)
        if change.endswith("_unfitted"):
            refusal = "embedding resident bytes differ from plan"
        if change.endswith("_estimate"):
            refusal = "census embedding resident bytes .* differ from EmbeddingShard"
        if rank_geometry or sliced or static or case == "sampled":
            unplanned = {k:v for k,v in price_spec.items() if k != "topology"} | {"candidate_formats": {"dense": [fmt]}}
            with pytest.raises(ValueError, match=refusal) if refusal else nullcontext():
                assemble_prices(unplanned, tmp_path, tmp_path/"unplanned", qualify, operative_scales)
            assert (tmp_path/"unplanned/schedule.json").is_file() == (refusal is None)
        with pytest.raises(ValueError, match=refusal) if refusal else nullcontext():
            assemble_prices(price_spec, tmp_path, tmp_path/"prices", qualify, operative_scales)
        if refusal:
            assert not (tmp_path/"prices/schedule.json").exists()
            return
        priced = campaign_json((tmp_path/"prices/prices.json").read_bytes())
        if stamped:
            assert {key: receipt["scope"][key] for key in code} == code
            assert (receipt["scope"]["runtime_image_digest"], priced["inputs"]["image"]) == (image.split("@")[1], image)
            assert priced["scope_digest"] == ComminglingScope.parse(receipt["scope"]).digest()
        if launch_test:
            assert (tmp_path/"prices/schedule.json").is_file()
            assert all(check["decode"]["agreement"]["agrees"] is True
                       for check in priced["cell_launch_agreement"].values())
        if rank_geometry or sliced or static or case == "sampled":
            result = campaign_json((tmp_path/"unplanned/prices.json").read_bytes())
            assert result["members"][left] == members[left]
            assert result["uniform_endpoints"] == priced["uniform_endpoints"]
            assert result["frames"] == priced["frames"]
        if static:
            assert priced["frames"][f"{fmt}/{left}"]["operative_scales"] == {"dense": 2.0}
        if case == "sampled":
            checks = result["cell_launch_agreement"]
            for key in (f"{fmt}/lm_head", f"rank1/{fmt}/lm_head"):
                assert checks[key]["decode"]["agreement"]["phases"]["decode"]["regime"] == "decode"
        assert priced["uniform_endpoints"]["uniform"] == dict(
            wire_bytes=164, resident_by_rank=[229 + emb_resident[0], 231 + emb_resident[1]],
            format_by_block=dict.fromkeys(variable, fmt))
        if sidecars:
            from prismaquant.pact_campaign_gold import payload_accounting
            from prismaquant.pact_v2_binder import PinnedFile, WorkloadCaps, decode_workload, solve_and_publish_v2

            def file_pinned(path):
                return PinnedFile(path, file_sha256hex(path))
            assert {label: priced["frames"][label] for label in wires.prices} == wires.prices
            assert {label: priced["rank_wire_bytes"][label] for label in wires.prices} == {
                f"{wires.formats[n]}/{n}": {str(r): sum(row["bytes"] for row in frames[r][n].values()) for r in range(2)}
                for n in wires.modules}
            schedule = campaign_json((tmp_path/"prices/schedule.json").read_bytes())
            solved = solve_and_publish_v2(
                receipt=file_pinned(out/"commingling_penalties.json"), expected_scope=receipt["scope"],
                schedule=file_pinned(tmp_path/"prices/schedule.json"), workload=decode_workload(batch * width),
                caps=WorkloadCaps(None, None, None, None), objective="decode_ms", goal="frontier")
            point, = solved["points"]
            wire, bpp = payload_accounting(plan_doc, priced, {n: m["container_bytes"] for n, m in modules.items()} | wires.bytes)
            # 0 B: the pinned frame and the block frame are the wire basis of each count. No count has the sidecar bytes.
            assert (wire == schedule["fixed_wire"] + modules[right]["container_bytes"] == point["wire_bytes"]
                    == priced["uniform_endpoints"]["uniform"]["wire_bytes"] == manifest_doc["totals"]["on_disk_bytes"] - sum(wires.bytes.values()))
            assert schedule["fixed_wire"] == sum(priced["fixed_frames"].values()) == 81
            assert bpp == 8 * (wire - 81) / priced["quantizable_params"]
        if fixed:
            assert read_pin(out, receipt["evidence"]["trace"]) == {"edges": [], "order": ["out"]}
            assert priced["fixed_frames"] == {"qkv": 81}
    with pytest.raises(ValueError, match="runtime_image_digest differs"):
        assemble_stage2(spec | {"scope": spec["scope"] | {"runtime_image_digest": "sha256:"+"f"*64}},
                        tmp_path, tmp_path/"wrong-image")
    damaged = campaign_json((tmp_path/"t1").read_bytes()) | {"prime_cycles":0}
    refs["trials"][1] = put("unprimed",damaged)
    with pytest.raises(ValueError, match="stream prime"):
        assemble_stage2(spec,tmp_path,tmp_path/"refused")


def test_export_plan_uses_checkpoint_passthrough_and_contract_suffix(tmp_path):
    fmt = "TESSERA_E4M3_K1_R832@e4m3_per_row_unfloored_t2"
    entry = dict(grid="E4M3",q256=832,activation_contract="e4m3_per_row_unfloored_t2")
    topology = write(tmp_path,"topology.json",codec.encoded(dict(blocks=[
        dict(module="ple.kv_proj", members=["k","v"],candidate_formats=[[fmt,fmt]])])))
    inputs = dict(passthrough={"model.indexer.weight":"PASSTHROUGH"}, fixed_entries={}, format_entries={fmt:entry},
        source_keys=dict(k="model.ple.key_proj.weight",v="model.ple.value_proj.weight"),stacks={}, shared_files={},
        topology_sha256=topology["sha256"])
    assignment=write(tmp_path,"a.json",codec.encoded(dict(k=fmt,v=fmt)))
    spec=dict(plan_inputs=write(tmp_path,"inputs.json",codec.encoded(inputs)),topology=topology,assignment=assignment)
    write(tmp_path,"spec.json",codec.encoded(spec))
    campaign_main(["export-plan",str(tmp_path/"spec.json"),str(tmp_path/"export")])
    assert campaign_json((tmp_path/"export/plan.json").read_bytes()) == {
        "model.ple.key_proj.weight":entry, "model.ple.value_proj.weight":entry, "model.indexer.weight":"PASSTHROUGH"}


@pytest.fixture
def head_campaign(tmp_path):
    config = dict(model_type="glm5_next", architectures=["Glm5NextForConditionalGeneration"],
                  num_hidden_layers=1, hidden_size=2048, vocab_size=512, tie_word_embeddings=False)
    body = "model.language_model.layers.0.mlp.down_proj.weight"
    tensors = {name: torch.zeros(rows, 2048, dtype=torch.bfloat16) for name, rows in (
        (body, 256), ("lm_head.weight", 512), ("model.language_model.embed_tokens.weight", 512))}
    fmt = "TESSERA_E4M3_K1_R1024"
    spec = dict(model="model", lane="tessera", tensor_parallel=1,
                candidate_formats={"dense": [fmt], "language_model.lm_head.weight": [fmt]})

    def save_source():
        write(tmp_path / "model", "config.json", codec.encoded(config))
        save_file(tensors, tmp_path / "model/model.safetensors")

    return config, body, tensors, spec, save_source


def test_campaign_wire_scale_options(tmp_path):
    """One CPU, 256 MiB. Plan the decoder and its untied input vocabulary."""
    from prismaquant.pact_campaign_plan import campaign_plan_documents

    model = tmp_path / "model"
    write(model, "config.json", codec.encoded(dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"],
        num_hidden_layers=1, hidden_size=256, vocab_size=64, tie_word_embeddings=False)))
    save_file({n: torch.zeros(64, 256, dtype=torch.bfloat16) for n in
               ("model.layers.0.self_attn.o_proj.weight", "model.embed_tokens.weight", "lm_head.weight")},
              model / "model.safetensors")
    spec = dict(model=str(model), lane="tessera", tensor_parallel=1,
                candidate_formats={"dense": ["TESSERA_E4M3_K1_R1024"]})
    policy = dict(scale_refit=3, scale_grid="ue4m3", scale_group_k=64)

    def build(options):
        plan, topology = campaign_plan_documents(spec | options, tmp_path)
        return codec.encoded(plan), codec.encoded(topology)

    for key in ("scale_grid", "scale_group_k"):
        with pytest.raises(ValueError, match="require an E2M1x2 format"):
            build({key: policy[key]})
    spec["candidate_formats"]["dense"].append(STATIC_NVFP4)
    original, topology = build({})
    assert not policy.keys() & campaign_json(original).keys()
    assert build(dict.fromkeys(policy)) == (original, topology)
    assert build(policy) == (codec.encoded(campaign_json(original) | policy), topology)
    for k in (128, 256):
        planned = policy | dict(scale_group_k=k)
        assert build(planned) == (codec.encoded(campaign_json(original) | planned), topology)
    for key, bad in (("scale_refit", True), ("scale_refit", 1), ("scale_refit", 3.0), ("scale_grid", "other"),
                     ("scale_group_k", False), ("scale_group_k", True), ("scale_group_k", 512),
                     ("scale_group_k", 0), ("scale_group_k", 24), ("scale_group_k", 128.0)):
        with pytest.raises(ValueError, match=key):
            build({key: bad})

    spec["embedding_format"] = STATIC_NVFP4
    lookup, _ = build(dict(scale_group_k=16))
    spec["embedding_format"] = STATIC_NVFP4 + "_S16"
    emb_entry = campaign_json(build(dict(scale_group_k=64))[0])["embedding"]["".join(("ent", "ry"))]
    assert emb_entry["scale_group_k"] == 16
    spec["embedding_format"] = STATIC_NVFP4 + "_S32"
    with pytest.raises(ValueError, match="E2M1x2 embedding requires scale_group_k=16"):
        build({})
    spec["embedding_format"] = STATIC_NVFP4
    assert campaign_json(lookup)["embedding"]["format"] == STATIC_NVFP4
    for k in (32, 64, 128, 256):
        with pytest.raises(ValueError, match="E2M1x2 embedding requires scale_group_k=16"):
            build(dict(scale_group_k=k))


def test_campaign_projects_routed_sources_before_selecting_scale_groups(tmp_path):
    """One CPU, 256 MiB. A TP1 down projection has three groups of 256 columns."""
    from prismaquant.pact_campaign_plan import campaign_plan_documents

    model = tmp_path / "model"
    write(model, "config.json", codec.encoded(dict(architectures=[QWEN4_ARCH], model_type="qwen4_moe",
        text_config=dict(model_type="qwen4_moe_text", num_hidden_layers=1, hidden_size=256, num_experts=2,
                         moe_intermediate_size=768, mtp_num_hidden_layers=1, tie_word_embeddings=False))))
    dense = "model.layers.0.self_attn.o_proj"
    tensors = {"model.language_model.layers.0.self_attn.o_proj.weight": torch.zeros(256, 256, dtype=torch.bfloat16)}
    for prefix in ("model.language_model", "mtp"):
        stack = prefix + ".layers.0.mlp.experts"
        tensors[stack + ".gate_up_proj"] = torch.zeros(2, 1536, 256, dtype=torch.bfloat16)
        tensors[stack + ".down_proj"] = torch.zeros(2, 256, 768, dtype=torch.bfloat16)
    save_file(tensors, model / "model.safetensors")
    menu = [FP4 + "_R256_S256", FP4 + "_R768_S16"]
    fixed = FP4 + "_R512_S64"
    spec = dict(model="model", lane="tessera", tensor_parallel=1, packed_source_layout="out_first_chunked",
                candidate_formats=dict(dense=[fixed], routed_moe=menu), mtp_formats=dict(routed_moe=menu[0]),
                fixed_wire_manifest={dense: fixed + "@e2m1_group16_ue4m3_static"})
    plan, topology = campaign_plan_documents(spec, tmp_path)
    block, = topology["blocks"]
    assert [f for _, f in block["candidate_formats"]] == menu
    assert topology["fixed_wire_manifest"] == {dense: fixed}
    assert plan["mtp_plan"]["entries"]["mtp.layers.0.mlp.experts"]["scale_group_k"] == 256
    for owner in (plan, plan["mtp_plan"]):
        units = owner["expert_units"]
        assert len(units) == 6 and all("scale_group_k" not in u for u in units.values())
        assert [u["cols"] for u in units.values() if u["projection"] == "down_proj"] == [768, 768]
    with pytest.raises(ValueError, match="invalid scale_group_k suffix"):
        campaign_plan_documents(spec | dict(candidate_formats=dict(dense=[STATIC_NVFP4], routed_moe=[STATIC_NVFP4]),
                                             fixed_wire_manifest={dense: FP4 + "_R512_S24"}), tmp_path)


def test_campaign_lut_scale_checks_rank_shape(tmp_path, monkeypatch):
    """One CPU, 256 MiB. Check the scale policy on both sides of a TP cut."""
    from prismaquant import pact_campaign_plan as planner
    from prismaquant.tessera_menu import shard_shape

    model = tmp_path / "model"
    unit = "model.layers.0.self_attn.o_proj"
    write(model, "config.json", codec.encoded(dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"],
        num_hidden_layers=1, hidden_size=2304)))
    save_file({unit + ".weight": torch.zeros(64, 2304, dtype=torch.bfloat16)}, model / "model.safetensors")
    spec = dict(model="model", lane="tessera", tensor_parallel=1, scale_group_k=256,
                candidate_formats={"dense": [STATIC_NVFP4]})
    plan, _ = planner.campaign_plan_documents(spec, tmp_path)
    assert plan["scale_group_k"] == 256
    menu = [f"TESSERA_E2M1_K2_R{q}_S{k}" for q,k in zip((256,384,512,640,768), (256,128,64,32,16))]
    plan, topology = planner.campaign_plan_documents(spec | dict(candidate_formats={"dense":menu}), tmp_path)
    assert [plan["format_entries"][f]["scale_group_k"] for f in menu] == [256,128,64,32,16]
    assert [fmt for _,fmt in topology["blocks"][0]["candidate_formats"]] == menu
    fp8 = "TESSERA_E4M3_K1_R1024"
    mx = dict(spec, platform_tier="fp8", candidate_formats={"dense": [fp8, fp8+"_S32", fp8+"_S128", fp8+"_S256"]})
    del mx["scale_group_k"]
    plan, topology = planner.campaign_plan_documents(mx, tmp_path)
    assert [fmt for _,fmt in topology["blocks"][0]["candidate_formats"]] == [fp8, fp8+"_S128", fp8+"_S256"]
    assert "scale_group_k" not in plan["format_entries"][fp8]

    placement = SimpleNamespace(world_size=2, kind_for=lambda _: "row")
    monkeypatch.setattr("prismaquant.serving_profile_data.load_serving_profile_metadata",
                        lambda _: SimpleNamespace(tensor_parallel=placement))
    monkeypatch.setattr(planner, "legal_rank_shape", lambda fmt, shape, degree, axis, structure:
                        shard_shape(shape, degree, axis))
    monkeypatch.setattr(planner, "activation_k_verdicts",
                        lambda formats, _: dict.fromkeys(formats, dict(full_k=None, sharded_k=None)))
    spec.update(tensor_parallel=2, serving_profile="fixture",
                fixed_resident_by_rank=write(tmp_path, "resident.json", b"[0,0]"))
    plan, _ = planner.campaign_plan_documents(spec | dict(scale_group_k=128), tmp_path)
    assert plan["rank_shapes"][unit] == (64, 1152)
    assert plan["scale_group_k"] == 128
    mx.update({key:spec[key] for key in ("tensor_parallel", "serving_profile", "fixed_resident_by_rank")})
    with pytest.raises(ValueError, match=r"scale_group_k=256 does not divide columns \(1152\)"):
        planner.campaign_plan_documents(mx, tmp_path)
    mx["candidate_formats"]["dense"].pop()
    planner.campaign_plan_documents(mx, tmp_path)
    with pytest.raises(ValueError, match=r"scale_group_k=256 does not divide columns \(1152\) for .*o_proj"):
        planner.campaign_plan_documents(spec, tmp_path)
    spec["candidate_formats"]["dense"] = menu[1:]
    planner.campaign_plan_documents(spec, tmp_path)
    spec["candidate_formats"]["dense"] = menu
    with pytest.raises(ValueError, match="scale_group_k=256 does not divide columns"):
        planner.campaign_plan_documents(spec | dict(scale_group_k=16), tmp_path)


def test_campaign_lut_role_geometry_and_digest():
    from prismaquant.pact_checkpoint_files import frame_identity, verify_manifest_formats

    role = dict(tensor="down.weight", role="down_proj", rows=5120, cols=2304, q256=896)
    module = dict(family="TESSERA_NVFP4", roles=[role])

    def verify(info):
        return verify_manifest_formats("down", dict(modules={"down": info}), STATIC_NVFP4, {}, {})

    legacy = frame_identity(module, None, modeled=True)["roles_sha256"]
    assert legacy == codec.sha256([role])
    assert verify(module) == {}
    for k in (16, 32, 64, 128, 256):
        rated = role | dict(scale_group_k=k)
        with_role = module | dict(roles=[rated])
        assert frame_identity(with_role, None, modeled=True)["roles_sha256"] == codec.sha256([rated]) != legacy
        assert verify(with_role) == {}
        assert verify(module | dict(scale_group_k=k)) == {}
    for k in (512, True):
        with pytest.raises(ValueError, match="unsupported LUT scale_group_k"):
            verify(module | dict(scale_group_k=k))
        with pytest.raises(ValueError, match="unsupported LUT scale_group_k"):
            verify(module | dict(roles=[role | dict(scale_group_k=k)]))
    for dims, refusal in ((dict(cols=1152), "does not divide columns"), (dict(rows=5119), "rows must be even")):
        with pytest.raises(ValueError, match=refusal):
            verify(module | dict(roles=[role | dims], scale_group_k=256))
    with pytest.raises(ValueError, match="changes scale_group_k"):
        verify(module | dict(roles=[role | dict(scale_group_k=128)], scale_group_k=256))


@pytest.mark.parametrize("key,value,override", [
    ("scale_refit", 3, 4), ("scale_grid", "po2", "ue4m3"), ("scale_group_k", 32, 16),
    ("scale_group_k", 128, 256), ("scale_group_k", 256, 128),
])
def test_wire_request_can_only_echo_the_planned_scale_policy(key, value, override):
    from prismaquant.pact_campaign_plan import wire_scale_policy

    planned = {key: value}
    assert wire_scale_policy(planned, {}) == planned
    assert wire_scale_policy(planned, {}, planned) == planned
    for plan, request in [({}, planned), ({}, {key: None}), (planned, {key: override}), (planned, {key: None})]:
        with pytest.raises(ValueError, match=f"{key} differs from plan_inputs"):
            wire_scale_policy(plan, {}, request)


@pytest.mark.parametrize(("mode", "refusal"), [
    *((mode, None) for mode in ("selected", "fixed", "auto", "tp", "default_activation", "fixed_default_activation")),
    *((mode, None) for mode in ("qwen_bf16", "qwen_fp8", "qwen_fp8_evidence", "qwen_prefixed")),
    ("qwen_nvfp4", "no producer-supported head candidate"),  # The census image has no E2M1 cell.
    ("auto_tied", "must be untied"), ("unplaced", "needs TP column placement"),
    ("unsupported_tp", "TESSERA_BF16_K1_R1024: matched cells do not attest TP2"), ("padded_tp", "only unpadded"),
    ("tied", "must be untied"), ("live_tied", "shares the input embeddings"),
    ("missing", "exactly one checkpoint tensor"), ("ambiguous", "exactly one checkpoint tensor"),
    ("pinned", "is pinned"), ("fixed_bf16", "is in fixed_bf16"),
    ("uncensused", "Tessera refused output head.*no offered ParallelLMHead"),
    ("not_admitted", "did not admit the exact output head"),
    ("body_gap", "block roster differs"), ("body_at_head", "block roster differs"),
    ("family", "unknown Tessera catalog format"), ("fixed_family", "unknown Tessera catalog format"),
    ("padding", "only unpadded"), ("fixed_padding", "only unpadded"),
    *((mode, "uniform bootstrap family") for mode in ("mixed", "mixed_variable_head", "mixed_bootstrap")),
    ("mixed_two_body", "alternating held-out placement"),
    *((mode, "one exact format") for mode in ("rung", "fixed_rung", "other_activation")),
    ("conflict", "conflicting output head declarations"), ("unknown_alias", "unknown output head alias"),
])
def test_campaign_head_topology_and_export(tmp_path, monkeypatch, head_campaign, mode, refusal):
    from prismaquant import pact_campaign_plan as planner
    from prismaquant.model_profiles.glm5_next import Glm5NextProfile
    from prismaquant.pact_campaign_wire import _dense_partitions
    from prismaquant.pact_v2_schedule_builder import ModelTopology
    from prismaquant.serving_profile_data import TensorParallelSpec

    config, body, tensors, spec, save_source = head_campaign
    head, recipe, alias = "lm_head.weight", "lm_head", "language_model.lm_head.weight"
    body_recipe, menus = "model.layers.0.mlp.down_proj", spec["candidate_formats"]
    body_fmt, head_fmt, bf16 = menus["dense"][0], menus[alias][0], "TESSERA_BF16_K1_R1024"
    if mode in ("tied", "auto_tied"):
        config["tie_word_embeddings"] = True
    if mode == "live_tied":
        monkeypatch.setattr(planner, "_registered_model_buffers", lambda *_: (set(), set(), True))
    if mode == "missing":
        del tensors[head]
    if mode == "ambiguous":
        tensors[alias] = tensors[head].clone()
    if mode == "not_admitted":
        surface = planner.tessera_surface()
        quantizable = surface.quantizable

        def omit_head(model, **_):
            return quantizable(model)

        surface.quantizable = omit_head
        monkeypatch.setattr(planner, "tessera_surface", lambda: surface)
    if mode == "pinned":
        monkeypatch.setattr(Glm5NextProfile, "pinned_names", lambda _: (recipe,))
    spec.update({
        "fixed_bf16": {"fixed_bf16": ["lm_head.*"]},
        "conflict": {"fixed_wire_manifest": {recipe: "TESSERA_E4M3_K1_R1088"}},
        "mixed_variable_head": {"fixed_wire": 81, "fixed_wire_manifest": {body_recipe: bf16}},
    }.get(mode, {}))
    if mode == "uncensused":
        config.update(model_type="qwen4_exp", architectures=["Qwen4ExpForConditionalGeneration"])
        menus[recipe] = menus.pop(alias)
    head_entry = dict(grid="E4M3", q256=1024)
    if mode.startswith("qwen_") or mode == "other_activation":
        config.update(model_type="qwen4_moe", architectures=[QWEN4_ARCH])
        spec["environment"] = dict(serving=dict(image=QWEN4_IMAGE))
    if mode.startswith("qwen_"):
        head_fmt, head_entry = {
            "qwen_bf16": (bf16, dict(grid="BF16", q256=1024)),
            "qwen_fp8": ("TESSERA_E4M3_K1_R1088@e4m3_per_row_unfloored_t2",
                         dict(grid="E4M3", q256=1088, activation_contract="e4m3_per_row_unfloored_t2")),
            "qwen_fp8_evidence": ("TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2",
                                  dict(grid="E4M3", q256=1024, activation_contract="e4m3_per_row_unfloored_t2")),
            "qwen_nvfp4": ("TESSERA_E2M1_K2_R896@e2m1_group16_ue4m3_dynamic_t2",
                           dict(grid="E2M1x2", q256=896, activation_contract="e2m1_group16_ue4m3_dynamic_t2")),
        }["qwen_fp8" if mode == "qwen_prefixed" else mode]
        if mode == "qwen_prefixed":
            tensors[alias] = tensors.pop(head)
            head = alias
        body_fmt = head_fmt
        menus.update(dense=[body_fmt], lm_head=[head_fmt])
        if mode == "qwen_fp8_evidence":
            menus["lm_head"].append(STATIC_NVFP4)
        del menus[alias]
    if mode == "unknown_alias":
        config.update(model_type="qwen3", architectures=["Qwen3ForCausalLM"])
    if mode in ("body_gap", "mixed_two_body", "mixed_bootstrap"):
        config["num_hidden_layers"] = 2
    if mode in ("body_at_head", "mixed_two_body", "mixed_bootstrap"):
        tensors[body.replace(".0.", ".1.")] = tensors[body].clone()
    if alternative := {
        "family": "TESSERA_E2M1_K1_R768", "fixed_family": "TESSERA_E2M1_K1_R768", "unsupported_tp": bf16,
        "rung": "TESSERA_E4M3_K1_R1088", "fixed_rung": "TESSERA_E4M3_K1_R1088",
        "default_activation": head_fmt + "@fp8_per_token_dynamic",
        "fixed_default_activation": head_fmt + "@fp8_per_token_dynamic",
        "other_activation": head_fmt + "@e4m3_per_row_unfloored_t2",
    }.get(mode):
        menus[alias] = [alternative]
    if "padding" in mode or mode == "padded_tp":
        config["vocab_size"] = 510 if mode == "padded_tp" else 480
        tensors[head] = tensors[head][:config["vocab_size"]]
    fixed = mode.startswith("fixed") and mode != "fixed_bf16" or mode in ("mixed", "mixed_two_body")
    if fixed:
        spec["fixed_wire_manifest"] = {alias: menus.pop(alias)[0]}
    if mode.startswith("mixed"):
        menus["dense"] = [bf16, head_fmt] if mode in ("mixed_bootstrap", "mixed_two_body") else [bf16]
    if mode == "mixed_bootstrap":
        tensors[body.replace("down_proj", "gate_up_proj")] = tensors[body].clone()
        menus[body_recipe] = [bf16]
    if mode in ("auto", "auto_tied"):
        del menus[alias]
        head_fmt = body_fmt
        surface = planner.tessera_surface()
        quantizable = surface.quantizable
        def classify(model):
            shards, dense, packed, routed = quantizable(model)
            return shards, dense | {head: (512, 2048)}, packed, routed
        surface.quantizable = classify
        monkeypatch.setattr(planner, "tessera_surface", lambda: surface)
    if mode in ("tp", "unplaced", "unsupported_tp", "padded_tp"):
        rules = [dict(kind="row", when={"prefix": body_recipe})]
        if mode != "unplaced":
            rules.append(dict(kind="column", when={"prefix": recipe}))
        placement = TensorParallelSpec.from_dict(dict(world_size=2, rules=rules))
        monkeypatch.setattr("prismaquant.serving_profile_data.load_serving_profile_metadata",
                            lambda _: SimpleNamespace(tensor_parallel=placement))
        spec.update(tensor_parallel=2, serving_profile="fixture",
                    fixed_resident_by_rank=write(tmp_path, "resident.json", b"[0,0]"))
    save_source()
    with pytest.raises(ValueError, match=refusal) if refusal else nullcontext():
        planner.build_campaign_plan(spec, tmp_path, tmp_path)
    if refusal:
        assert not any((tmp_path / f"{name}.json").exists() for name in ("topology", "plan_inputs"))
        return
    refs = {key: file_pin(tmp_path/f"{key}.json", base=tmp_path) for key in ("plan_inputs", "topology")}
    plan, topology = (read_pin(tmp_path, ref) for ref in refs.values())
    parsed = ModelTopology.from_json(topology)
    runtime = "language_model.lm_head"
    assert plan["source_keys"] == {body_recipe: body, recipe: head}
    assert plan["output_head_tensor"] == head
    producer = head.removesuffix(".weight")
    assert (plan["producer_modules"][recipe], plan["runtime_modules"][recipe]) == (producer, runtime)
    assert plan["fixed_source_bytes"] == {"model.language_model.embed_tokens.weight": 2_097_152}
    quantizable = 524_288 if fixed else 1_572_864
    assert (plan["total_unique_params"], plan["quantizable_params"], plan["unquantizable_unique_params"]) == (
        2_621_440, quantizable, 2_621_440 - quantizable)
    assignment = {body_recipe: body_fmt}
    if fixed:
        assert [b.module for b in parsed.blocks] == [body_recipe] and parsed.fixed_wire is None
        assert (topology["fixed_wire_manifest"], plan["fixed_members"], plan["fixed_entries"]) == (
            {recipe: head_fmt}, {recipe: [recipe]}, {head: head_entry})
    else:
        assignment[recipe] = head_fmt
        block = parsed.blocks[-1]
        assert block.layer_index == 1 and block.group_name == block.module == block.input_alias == block.operator_suffix == recipe
        assert tuple(block.members) == (recipe,) and block.candidate_formats == ((head_fmt, head_fmt),)
        assert parsed.trace_edges() == [dict(edge_id="mlp.down_proj->lm_head", left=0, right=1, multiplicity=1)]
    if mode == "tp":
        assert plan["rank_shapes"] == {body_recipe: [256, 1024], recipe: [256, 2048]}
    part, = _dense_partitions(config, producer, runtime, {head: 512}, head_tensor=head)
    assert (part.tensor, part.row_offset, part.source_rows, part.padding_rows) == (head, 0, 512, 0)
    with pytest.raises(ValueError, match="lacks output partitions"):
        owner = "model.language_model.layers.0.mlp.unsurveyed"
        _dense_partitions(config, owner, runtime, {owner + ".weight": 63}, head_tensor=head)
    refs["assignment"] = write(tmp_path, "assignment.json", codec.encoded(assignment))
    planner.export_plan(refs, tmp_path, tmp_path)
    assert campaign_json((tmp_path / "plan.json").read_bytes()) == {
        body: head_entry if mode.startswith("qwen_") else dict(grid="E4M3", q256=1024), head: head_entry,
    }


@pytest.mark.parametrize("declaration", ["default", "role", "fixed"])
def test_tied_main_head_leaves_independent_decoder_linear(tmp_path, head_campaign, declaration):
    config, body, tensors, spec, save_source = head_campaign
    config.update(model_type="qwen3", architectures=["Qwen3ForCausalLM"], tie_word_embeddings=True)
    aux, menus = "model.layers.0.aux.lm_head", spec["candidate_formats"]
    tensors[aux + ".weight"] = tensors.pop(body)
    tensors["model.layers.0.mlp.down_proj.weight"] = tensors[aux + ".weight"].clone()
    fmt, = menus.pop("language_model.lm_head.weight")
    if declaration == "role":
        menus["aux.lm_head"] = [fmt]
    if declaration == "fixed":
        spec["fixed_wire_manifest"] = {aux: menus["dense"][0]}
    save_source()
    build_campaign_plan(spec, tmp_path, tmp_path)
    plan = campaign_json((tmp_path / "plan_inputs.json").read_bytes())
    topo = campaign_json((tmp_path / "topology.json").read_bytes())
    assert plan["source_keys"][aux] == aux + ".weight"
    assert plan["quantizable_params"] == (524_288 if declaration == "fixed" else 1_048_576)
    if declaration == "fixed":
        assert topo["fixed_wire"] is None and plan["fixed_members"] == {aux: [aux]}
    else:
        block = topo["blocks"][0]
        wanted = fmt if declaration == "role" else menus["dense"][0]
        assert block["module"] == aux and block["candidate_formats"] == [[wanted, wanted]]


@pytest.mark.parametrize("field", ["topology", "plan_inputs", "source_files", "fit_ids", "gate_ids", "image", "routing_traces"])
def test_capture_receipt_binds_each_identity(tmp_path, field):
    keys = ("plan_inputs", "topology", "source_files", "fit_ids", "gate_ids")
    pins = {k: write(tmp_path, k, k.encode()) for k in keys}
    image = "capture@sha256:"+"a"*64
    trace = write(tmp_path, "trace", b"observed expert IDs")
    capture = dict(inputs=dict(pins, image=image), routing_traces=trace)
    if field == "image":
        capture["inputs"][field] = "capture@sha256:"+"b"*64
    elif field == "routing_traces":
        capture[field] = pins["fit_ids"]
    else:
        capture["inputs"][field] = trace
    spec = dict(pins, routing_traces=trace, route_capture=write(tmp_path, "routes.json", codec.encoded(capture)))
    with pytest.raises(ValueError, match="route capture has different"):
        captured_trace({"environment":{"capture":{"image":image}}}, spec, tmp_path)


@pytest.fixture
def replanned_routes(tmp_path, put):
    fmt = BF + "_R1024"
    block = dict(module="moe", members=["gate", "up"], layer_index=0, candidate_formats=[[fmt, fmt]])
    old = put("receipt/plan/topology", dict(blocks=[dict(block, candidate_formats=[[fmt, fmt], ["BF16", "BF16"]])]))
    env = dict(capture=dict(image=GLM_IMAGE, packages={"torch": "2"}), serving=dict(image=QWEN4_PLAN_IMAGE))
    config = put("model/config.json", dict(architectures=[QWEN4_ARCH]))
    plan = dict(model=str(tmp_path / "model"), profile="qwen4", architectures=[QWEN4_ARCH], model_type="qwen4_moe",
                config_sha256=config["sha256"], index_sha256=None, shared_files={}, total_unique_params=1024,
                stacks={"moe": dict(layer=0)}, experts=dict(implementation="prismaquant_grouped", sequence_batch=1),
                environment=env, tokenizer_sha256="a"*64, topology_sha256=old["sha256"], tensor_parallel=1,
                fixed_members={}, mtp_plan={"mtp": {}},
                expert_units={n: dict(expert=0, rows=16, cols=16) for n in block["members"]})
    previous = put("receipt/plan/inputs", plan)
    ids = {}
    for split, start in (("fit", 1), ("gate", 3)):
        path = tmp_path / split
        save_file({"input_ids": torch.tensor([[start, start+1]])}, path)
        ids[split+"_ids"] = file_pin(path)
    pins = dict(**ids, source_files=put("source", {}), fit_trace=put("fit_trace", {}),
                gate_trace=put("gate_trace", dict(ids_file_sha256=ids["gate_ids"]["sha256"])))
    inputs = dict(pins, image=GLM_IMAGE, environment=env, route_gate_population="on_policy",
                  plan_inputs=dict(previous, path="plan/inputs"), topology=dict(old, path="plan/topology"))
    trace = write(tmp_path, "route_tensor", b"teacher routes")
    receipt = put("receipt/routes", dict(inputs=inputs, routing_traces=trace))
    topology = put("current/topology", dict(blocks=[block]))
    plan.update(topology_sha256=topology["sha256"], environment=dict(env, serving=dict(image=QWEN4_IMAGE)))
    return plan, dict(pins, plan_inputs=put("current/plan", plan), topology=topology, routing_traces=trace,
                      route_capture=receipt)


def test_matching_route_pins_need_no_prior_plan_files(tmp_path, put, replanned_routes):
    plan, spec = replanned_routes
    receipt = read_pin(tmp_path, spec["route_capture"])
    for key in ("plan_inputs", "topology"):
        receipt["inputs"][key] = dict(spec[key], path="unmounted/" + key)
    spec["route_capture"] = put("matching", receipt)
    assert captured_trace(plan, spec, tmp_path) == spec["routing_traces"]
    with pytest.raises(ValueError, match="missing route capture inputs"):
        captured_trace(plan, dict(spec, route_capture=put("empty", {})), tmp_path)


@pytest.mark.skipif(sys.platform != "linux", reason="/proc/self/maps")
@pytest.mark.parametrize("loader", ["stage1", "hessian"])
@pytest.mark.parametrize("interrupted", [False, True], ids=["complete", "interrupted"])
def test_route_loaders_release_snapshot_mapping_before_cleanup(
    tmp_path, monkeypatch, put, replanned_routes, loader, interrupted
):
    from safetensors import safe_open
    from prismaquant import pact_campaign_hessian as hessian, pact_campaign_probe as probe

    plan, spec = replanned_routes
    source = tmp_path / "routes.safetensors"
    ids = torch.tensor([[[1, 0]]], dtype=torch.int64)
    weights = torch.tensor([[[0.75, 0.25]]], dtype=torch.float32)
    save_file({"fit.layers.0.topk_ids": ids, "fit.layers.0.topk_weights": weights}, source)
    trace_ref = file_pin(source)
    receipt = read_pin(tmp_path, spec["route_capture"])
    spec = spec | dict(routing_traces=trace_ref,
                       route_capture=put("receipt/routes_receipt.json", receipt | dict(routing_traces=trace_ref)))

    def is_mapped(path):
        needle = str(path.resolve())
        return any(
            len(parts := line.split(None, 5)) == 6 and parts[5].removesuffix(" (deleted)") == needle
            for line in Path("/proc/self/maps").read_text().splitlines()
        )

    # Positive control: safe_open maps the file and an uncloned CPU view retains it past __exit__.
    with safe_open(source, framework="pt", device="cpu") as raw:
        assert is_mapped(source)
        retained = raw.get_tensor("fit.layers.0.topk_ids")
    assert is_mapped(source)
    del retained
    assert not is_mapped(source)

    owner = probe if loader == "stage1" else hessian
    snapshot = owner.pinned_snapshot
    checked = []

    @contextmanager
    def check_before_unlink(*args):
        with snapshot(*args) as path:
            try:
                yield path
            finally:
                assert path.is_file()
                assert not is_mapped(path)
                checked.append(path)

    monkeypatch.setattr(owner, "pinned_snapshot", check_before_unlink)
    output = tmp_path / "out"
    output.mkdir()
    fit = torch.zeros((2, 1) if interrupted else (1, 1), dtype=torch.long)
    module = object()
    call = (lambda: probe._stage1_routes(plan, spec, tmp_path, output, fit, [0])
            if loader == "stage1"
            else hessian._fit_route_tensors(plan, spec, tmp_path, output, fit, {"moe": module}))

    if interrupted:
        with pytest.raises(ValueError, match="routing trace shape differs"):
            call()
    else:
        result = call()
        got_ids, got_weights = ((result[0]["topk_ids"], result[0]["topk_weights"])
                                if loader == "stage1" else result[module])
        assert got_ids.device.type == "cpu" and got_weights.device.type == "cpu"
        assert torch.equal(got_ids, ids) and torch.equal(got_weights, weights)
        assert not is_mapped(checked[0])
    assert len(checked) == 1 and not checked[0].parent.exists()


@pytest.mark.parametrize("change", [
    dict(model="other"), dict(config_sha256="b"*64), dict(index_sha256="c"*64), dict(profile="other"),
    dict(architectures=[]), dict(model_type=None), dict(shared_files={"files": {}}), dict(total_unique_params=1025),
    dict(experts=dict(implementation="eager", sequence_batch=1)), dict(experts={}),
    dict(experts=dict(implementation="prismaquant_grouped", sequence_batch=2)),
    dict(stacks={"moe": dict(layer=False)}), dict(stacks={}), dict(tokenizer_sha256="b"*64), dict(tokenizer_sha256=None),
    dict(environment=dict(capture=dict(image=QWEN4_IMAGE, packages={"torch": "2"}))),
    dict(environment=dict(capture=dict(image=GLM_IMAGE, packages={"torch": "3"}))),
    dict(environment=[]), dict(environment=["capture"]),
])
def test_reused_routes_require_the_same_teacher(tmp_path, replanned_routes, change):
    plan, spec = replanned_routes
    with pytest.raises(ValueError, match="route capture has different plan_inputs"):
        captured_trace(plan | change, spec, tmp_path)


@pytest.mark.parametrize("case", ["members", "layer_index", "missing", "duplicate", "current_pin", "prior_pin",
                                  "same_plan", "missing_index", "receipt_packages", "environment_omitted",
                                  "environment_null", "environment_empty", "environment_list"])
def test_reused_routes_bind_both_topologies_and_capture(tmp_path, put, replanned_routes, case):
    plan, spec = replanned_routes
    receipt = read_pin(tmp_path, spec["route_capture"])
    inputs = receipt["inputs"]
    if case == "same_plan":
        inputs["plan_inputs"] = spec["plan_inputs"]
    elif case == "current_pin":
        plan["topology_sha256"] = "b"*64
    elif case == "prior_pin":
        previous = read_pin(tmp_path / "receipt", inputs["plan_inputs"])
        put("receipt/other", dict(previous, topology_sha256="b"*64))
        inputs["plan_inputs"] = file_pin(tmp_path / "receipt/other")
    elif case == "receipt_packages":
        inputs["environment"]["capture"]["packages"].clear()
    elif case == "environment_omitted":
        del inputs["environment"]
    elif case.startswith("environment_"):
        inputs["environment"] = {"environment_null": None, "environment_empty": {}, "environment_list": []}[case]
    elif case == "missing_index":
        del plan["index_sha256"]
    else:
        block, = read_pin(tmp_path, spec["topology"])["blocks"]
        blocks = {"members": [dict(block, members=["up", "gate"])], "layer_index": [dict(block, layer_index=False)],
                  "missing": [], "duplicate": [block, block]}[case]
        spec["topology"] = put("changed", dict(blocks=blocks))
        plan["topology_sha256"] = spec["topology"]["sha256"]
    spec["route_capture"] = put("receipt/replaced", receipt)
    field = "plan_inputs" if case.startswith("environment_") or case in ("missing_index", "receipt_packages") else "topology"
    with pytest.raises(ValueError, match=f"route capture has different {field}"):
        captured_trace(plan, spec, tmp_path)


def test_reused_routes_accept_legacy_capture_environment(tmp_path, put, replanned_routes):
    plan, spec = replanned_routes
    receipt = read_pin(tmp_path, spec["route_capture"])
    inputs = receipt["inputs"]
    previous = read_pin(tmp_path / "receipt", inputs["plan_inputs"])
    for doc in (plan, previous, inputs):
        del doc["environment"]
    inputs["plan_inputs"] = dict(put("receipt/legacy", previous), path="legacy")
    spec.update(plan_inputs=put("current/legacy", plan), capture_image=GLM_IMAGE,
                route_capture=put("receipt/routes-legacy", receipt))
    assert captured_trace(plan, spec, tmp_path) == spec["routing_traces"]


@pytest.mark.parametrize("key", ["plan_inputs", "topology"])
@pytest.mark.parametrize("damage", ["missing", "digest", "nonobject", "invalid"])
def test_reused_routes_authenticate_prior_files(tmp_path, put, replanned_routes, key, damage):
    plan, spec = replanned_routes
    receipt = read_pin(tmp_path, spec["route_capture"])
    ref = receipt["inputs"][key]
    path = tmp_path / "receipt" / ref["path"]
    if damage == "missing":
        path.unlink()
    elif damage == "digest":
        path.write_bytes(path.read_bytes() + b" ")
    else:
        path.write_bytes(b"[]" if damage == "nonobject" else b"{")
        ref["sha256"] = file_sha256hex(path)
        if key == "topology":
            old = tmp_path / "receipt/plan/inputs"
            old.write_bytes(codec.encoded(dict(campaign_json(old.read_bytes()), topology_sha256=ref["sha256"])))
            receipt["inputs"]["plan_inputs"] = file_pin(old)
        spec["route_capture"] = put("receipt/replaced", receipt)
    with pytest.raises(ValueError, match=f"route capture has different {key}"):
        captured_trace(plan, spec, tmp_path)


@pytest.mark.parametrize(("stage", "fit_only"), [
    ("capture-hessians", False), ("capture-mtp-hessians", False), ("stage1", False), ("stage2", False),
    ("wire-shard", False), ("wire-shard", True),
])
def test_reused_routes_mount_prior_plan_read_only(tmp_path, campaign_checkout, put, replanned_routes,
                                                stage, fit_only, monkeypatch):
    plan, spec = replanned_routes
    prior, out = tmp_path / "receipt/plan", tmp_path / "jobs"
    request = dict(stage=stage, work_dir=str(tmp_path / "work"), experts_per_shard=1,
                   plan_inputs=spec.pop("plan_inputs"), topology=spec.pop("topology"), measurement=spec)
    if stage == "stage1":
        request["layers_per_shard"] = 1
        wire = tmp_path / "work/wire-moe-0-2"
        ref = write(wire, "wire", codec.encoded(dict(inputs=dict(block="moe", start=0, end=2))))
        write(wire, "wire-shard.pin.json", codec.encoded(ref))
    elif stage == "stage2":
        spec.update(phases=dict(prompt=dict(windows=[0], context_length=2)))
        request.update(arms=dict(arm=dict(checkpoint=plan["model"], placement=dict(layout="uniform"),
                                          assignment=put("assignment", dict.fromkeys(("gate", "up"), BF + "_R1024")))))
    if fit_only:
        for key in ("gate_ids", "fit_trace", "gate_trace"):
            del spec[key]
        spec["route_gate_population"] = "standard_text"
    jobs(request, tmp_path, out, out)
    row, = campaign_json((out / "jobs.json").read_bytes())
    launch = campaign_json(row["argv"][4].encode())["container"]
    assert launch["image"] == (QWEN4_IMAGE if stage in ("stage2", "wire-shard") else GLM_IMAGE)
    if stage == "wire-shard":
        assert all(m["target"] != str(prior) for m in launch["mounts"])
        return
    assert dict(source=str(prior), target=str(prior), readonly=True) in launch["mounts"]
    payload = read_pin(out, row["spec"])
    if stage == "stage1":
        assert len(payload["shards"]) == 1
    trace = captured_trace(plan, payload, out)
    assert Path(trace["path"]).read_bytes() == b"teacher routes"
    spec["source_digest_cache"] = str(prior / "cache")
    with pytest.raises(ValueError, match="route capture overlaps"):
        jobs(request, tmp_path, out, out)
    del spec["source_digest_cache"]
    monkeypatch.setattr("prismaquant.pact_campaign_jobs.PACT_PROTECTED_TARGETS", (prior.parent,))
    with pytest.raises(ValueError, match="route capture overlaps"):
        jobs(request, tmp_path, out, out)


def test_tp2_menu_reads_the_pinned_contract():
    from prismaquant.pact_campaign_plan import rank_shape
    from tools.pact_runtime_rank_frames import measure_activation_k

    shape = (2048,2048)
    fmt = "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2"
    assert rank_shape(fmt,shape,2,"column","dense") == (1024,2048)
    with pytest.raises(ValueError) as runtime:
        require_full_activation_k(fmt, "e4m3_per_row_unfloored_t2", True)
    with pytest.raises(ValueError) as campaign:
        rank_shape(fmt,shape,2,"row","dense")
    assert str(campaign.value) == str(runtime.value)
    bf16 = "TESSERA_BF16_K1_R1024"
    assert rank_shape(f"{bf16}@bf16_unquantized", shape, 1, "column", "dense") == shape
    with pytest.raises(ValueError):
        rank_shape(bf16, shape, 2, "column", "dense")
    assert measure_activation_k({bf16: "bf16_unquantized"})[bf16] == {"full_k": None, "sharded_k": None}
    with pytest.raises(KeyError, match="unknown_operator"):
        measure_activation_k({bf16: "unknown_operator"})


@pytest.mark.parametrize("bf16", ["TESSERA_BF16_K1_R1024", "TESSERA_BF16_K1_R1024@bf16_unquantized"])
def test_tp_plan_records_the_plugin_verdict_and_removes_the_refused_rung(tmp_path, monkeypatch, bf16):

    model = tmp_path/"model"
    write(model, "config.json", codec.encoded(dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"],
                                                 num_hidden_layers=1, hidden_size=2048)))
    name = "model.layers.0.self_attn.o_proj"
    save_file({name+".weight":torch.zeros(2048,2048,dtype=torch.bfloat16)}, model/"model.safetensors")
    profile = SimpleNamespace(tensor_parallel=SimpleNamespace(world_size=2, kind_for=lambda unit: "row"))
    monkeypatch.setattr("prismaquant.serving_profile_data.load_serving_profile_metadata", lambda _: profile)
    base, operator = "TESSERA_E4M3_K1_R1024", "e4m3_per_row_unfloored_t2"
    t2 = f"{base}@{operator}"
    spec = dict(model=str(model), lane="tessera", tensor_parallel=2, serving_profile="fixture",
                fixed_resident_by_rank=write(tmp_path, "fixed.json", b"[0,0]"), candidate_formats={"dense":[bf16,base,t2]})
    build_campaign_plan(spec, tmp_path, tmp_path/"plan")
    plan = campaign_json((tmp_path/"plan/plan_inputs.json").read_bytes())
    topology = campaign_json((tmp_path/"plan/topology.json").read_bytes())
    with pytest.raises(ValueError) as refused:
        require_full_activation_k(t2, operator, True)
    assert plan["tp_activation_k"][bf16] == {"full_k": None, "sharded_k": None}
    assert plan["tp_activation_k"][t2] == {"full_k":None, "sharded_k":str(refused.value)}
    assert plan["rank_shapes"][name] == [2048,1024]
    assert topology["blocks"][0]["candidate_formats"] == [[base,base]]


def test_placement_and_job_specs_run_outside_spec_directory(tmp_path, campaign_checkout):

    dense, a, b = "dense", "moe.0", "moe.1"
    blocks = [{"module": dense, "members": [dense], "candidate_formats": [["a", "D_R832"]]},
              {"module": "moe", "members": [a, b], "candidate_formats": [["b", "D_R1024"]]}]
    topo = write(tmp_path, "topo.json", codec.encoded(dict(blocks=blocks)))
    plan = write(tmp_path, "plan.json", codec.encoded(dict(topology_sha256=topo["sha256"], tensor_parallel=1,
        model=str(tmp_path),shared_files={},fixed_members={}, stacks={"moe": {}}, expert_units={a: {"expert": 0}, b: {"expert": 1}})))
    recipe = dict(topology=topo, arms=dict(endpoint=dict(layout="uniform", pattern=[0], run_length=1)))
    write(tmp_path, "recipe.json", codec.encoded(recipe))
    campaign_main(["placements", str(tmp_path/"recipe.json"), str(tmp_path/"placements")])
    assert campaign_json((tmp_path/"placements/endpoint.json").read_bytes()) == {dense:"D_R832", a:"D_R1024", b:"D_R1024"}
    fit = write(tmp_path, "fit", b"draws")
    jobs = dict(stage="wire-shard", image="local/test@sha256:" + "2"*64, experts_per_shard=1,
                measurement=dict(fit_ids=fit), work_dir=str(tmp_path/"run"), topology=topo, plan_inputs=plan)
    write(tmp_path, "jobspec.json", codec.encoded(jobs))
    campaign_main(["jobs", str(tmp_path/"jobspec.json"), str(tmp_path/"jobs")])
    descriptors = campaign_json((tmp_path/"jobs/jobs.json").read_bytes())
    actual = []
    for descriptor in descriptors:
        launch = campaign_json(descriptor["argv"][4].encode())
        assert launch["env"]["PYTHONPATH"] == "/workspace:/tessera-producer"
        spec_path, output_path = map(Path, descriptor["argv"][-2:])
        assert spec_path.is_file() and output_path.parent == tmp_path/"run"
        job = campaign_json(spec_path.read_bytes())
        assert job["fit_ids"]["path"] == str(tmp_path/"fit")
        actual.append((job["block"], job["start"], job["end"]))
    assert actual == [(dense,0,1), ("moe",0,1), ("moe",1,2)]


def test_native_expert_routes_and_weights_retain_the_input_split():
    from prismaquant.pact_campaign_probe import capture_routes

    class Experts(torch.nn.Module):
        def forward(self, x, ids, weights):
            return x

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = Experts()

        def forward(self, input_ids, use_cache):
            ids = input_ids.flatten().unsqueeze(1)
            return self.experts(ids, ids % 3, ids.float() / 8)

    model = Teacher()
    traces = capture_routes(model, {7: model.experts},
                            {"fit": torch.tensor([[2, 3], [4, 5]]), "gate": torch.tensor([[1, 6]])})
    assert traces["fit.layers.7.topk_ids"].tolist() == [[[2], [0]], [[1], [2]]]
    assert traces["gate.layers.7.topk_weights"].tolist() == [[[.125], [.75]]]
    from prismaquant.pact_campaign_receipt import fit_histogram
    assert fit_histogram({"stacks": {"moe": {"layer": 7, "experts": 4}}}, traces, torch.tensor([[2,3],[4,5]])) == {
        "7/0": 1, "7/1": 1, "7/2": 2, "7/3": 0}


def test_teacher_mount_and_split_tensor_contents(tmp_path, monkeypatch):
    from prismaquant.pact_campaign_offload import bind_teacher_view
    src, shared, active = [tmp_path/k for k in ("src", "shared", "active")]
    for path in (src, shared, active):
        path.mkdir()
    config = b'{"model_type":"fixture"}'
    for path in (src, active):
        (path/"config.json").write_bytes(config)
    table = torch.arange(8, dtype=torch.bfloat16).reshape(4,2)
    body = torch.tensor([8,4], dtype=torch.bfloat16)
    save_file(dict(table=table, body=body), src/"mixed.safetensors")
    shard = shared/"rows.safetensors"
    save_file(dict(table=table), shard)
    os.link(shard, active/shard.name)
    save_file(dict(body=body), active/"body.safetensors")
    for path, mapping in ((src, dict.fromkeys(("body","table"),"mixed.safetensors")),
                          (active, dict(body="body.safetensors",table=shard.name))):
        write(path, "model.safetensors.index.json", codec.encoded(dict(weight_map=mapping)))
    plan = dict(model=str(src),shared_files=dict(weight_map=dict(table=shard.name),
                files={shard.name:dict(source=str(shard),sha256=file_sha256hex(shard))}))
    hashes = {"mixed.safetensors": file_sha256hex(src/"mixed.safetensors")}
    # File identity is exercised here. The writable-mount refusal has its own test.
    monkeypatch.setattr(os, "statvfs", lambda path: SimpleNamespace(f_flag=os.ST_RDONLY))
    bind_teacher_view(plan,active,hashes)
    save_file(dict(body=body.flip(0)),active/"body.safetensors")
    with pytest.raises(ValueError,match="teacher body differs"):
        bind_teacher_view(plan,active,hashes)


@pytest.mark.parametrize(("batch", "body_m", "regime"), [(1, 16, "decode"), (2, 32, "batch")])
def test_live_cell_requires_the_literal_qualified_image(batch, body_m, regime):
    from prismaquant.pact_campaign_io import pinned_campaign_contract
    from tools.pact_runtime_measure import require_forward_geometry
    phase = "prefill"
    launch = ("tessera::fused_window_dense", "native_fused_window_dense_bf16")
    record = dict(symbol=launch[0], decoder=launch[1], kind="dense", policy="TESSERA_BF16:resident",
                  shape=f"M{batch}:N14336:K2048", platform="sm_121", contract="bf16_unquantized", state="served", reason=None)
    geometry = dict(local_shape=(14336, 2048), family="TESSERA_BF16", contract=record["contract"])
    head = "model.language_model.lm_head.weight"
    plan = dict(output_head_tensor=head)
    modules = {n: dict(geometry, source_roles=[{"tensor": t}])
               for n, t in (("gate", head), ("body", "model.layers.0.aux.lm_head.weight"))}
    body, prompts = dict(record, shape=f"M{body_m}:N14336:K2048"), [list(range(16))] * batch
    require_forward_geometry([{"records": {"gate": record, "body": body}}], modules, prompts, plan)
    for name, wrong in (("gate", body), ("body", record)):
        with pytest.raises(ValueError, match=name):
            require_forward_geometry([{"records": {name: wrong}}], modules, prompts, plan)
    with pytest.raises(ValueError, match="wrong native launch kind for output head gate"):
        require_forward_geometry([{"records": {"gate": dict(record, kind="moe")}}], modules, prompts, plan)
    op = SimpleNamespace(modules=("gate",), family="TESSERA_BF16_K1", structure="dense",
                         reference_rungs=(1024,), launches={phase:launch}, activation_contract=record["contract"])
    scope = SimpleNamespace(phases={phase:SimpleNamespace(M=body_m, batch_size=batch)}, execution_mode="eager")
    contract = pinned_campaign_contract(installed_runtime_snapshot().raw)
    image = "localhost/prismaquant/spark-vllm-nccl230@sha256:"
    def observed(digest):
        return launch_agreement(contract, scope, op, phase, "TESSERA_BF16_K1_R1024", record,
                                image+digest, measured=True, m=batch)
    qualified = observed("5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a")
    assert qualified["agreement"]["agrees"] is True and qualified["raw_launch"] == launch
    assert qualified["agreement"]["phases"][phase]["regime"] == regime
    assert observed("0"*64)["agreement"]["agrees"] is None


def test_fresh_lfm_wave2c_export_plans(tmp_path):
    """The Wave 2C exporter omitted routers that Tessera passes through by default."""
    # Keep the complete checkpoint name population with small, shape-valid matrices.
    config = dict(model_type="lfm2_moe", architectures=["Lfm2MoeForCausalLM"], num_hidden_layers=24,
                  num_dense_layers=2, num_experts=32, num_experts_per_tok=4, hidden_size=256, moe_intermediate_size=256)
    write(tmp_path, "config.json", codec.encoded(config))
    names, routers = [], []
    for layer in range(24):
        prefix = f"model.layers.{layer}."
        if layer in (2, 6, 10, 14, 18, 21):
            names.extend(prefix + f"self_attn.{role}_proj.weight" for role in ("q", "k", "v", "out"))
        else:
            names.extend(prefix + f"conv.{role}_proj.weight" for role in ("in", "out"))
        if layer >= 2:
            routers.append(prefix + "feed_forward.gate.weight")
        owners = [f"experts.{i}." for i in range(32)] if layer >= 2 else [""]
        names.extend(prefix + f"feed_forward.{owner}{role}.weight" for owner in owners for role in ("w1", "w3", "w2"))
    # build_campaign_plan only reads the safetensors header; give real 256x256 shapes a sparse payload.
    size = 2 * 256 * 256  # Sparse BF16 payload. Unpaired U8 is not a weight format.
    offset, meta = 0, {}
    for n in names + routers:
        meta[n] = dict(dtype="BF16", shape=[256, 256], data_offsets=[offset, offset + size])
        offset += size
    header = codec.encoded(meta)
    with (tmp_path / "model.safetensors").open("wb") as shard:
        shard.write(struct.pack("<Q", len(header)) + header)
        shard.truncate(shard.tell() + offset)
    e2 = "TESSERA_E2M1_K2_R896@e2m1_group16_ue4m3_dynamic_t2"
    e4 = "TESSERA_E4M3_K1_R1088@e4m3_per_row_unfloored_t2"
    pilot = "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2"
    t1 = "TESSERA_E2M1_K2_R896"
    build_campaign_plan(dict(model=".", lane="tessera", tensor_parallel=1,
        candidate_formats=dict(dense=[e4, e2, pilot, t1], routed_moe=[e2, t1])), tmp_path, tmp_path)
    refs = {n: file_pin(tmp_path/f"{n}.json") for n in ("plan_inputs", "topology")}
    topo = campaign_json((tmp_path/"topology.json").read_bytes())
    for dense, routed, expected in (
        (e2, e2, "c8f52a6865b556b32a4367f134dc87cac2564fe807dc178554222ae91cf5b212"),
        (e4, e2, "c5e639ae727f60cd11ed0e9c1c3794f81dbff3e6db0aa68579d6b726513b41bb"),
        (pilot, e2, "f4cd80398b1ed6858dd81f80808c83902a3c6df631761ca612ddebfef79ad44e"),
        (t1, t1, "f5ba4f13a2e662a0bb8d69d0454eb535cea5babe4290222ff6dbcf60a2195e65"),
    ):
        assignment = {u: routed if b['group_name'].endswith('.experts') else dense
                      for b in topo['blocks'] for u in b['members']}
        pin = write(tmp_path, expected+'.json',codec.encoded(assignment))
        export_plan(dict(refs, assignment=pin), tmp_path, tmp_path/expected)
        assert file_sha256hex(tmp_path / expected / 'plan.json') == expected


def test_heldout_window_reads_full_teacher_vocabulary(tmp_path):
    from math import log
    def probe(probabilities):
        logits = torch.tensor(probabilities, dtype=torch.float64).log().expand(3, -1)
        return SimpleNamespace(rank=0, hidden=logits, score_logits=lambda x: (x, {}))

    tokens = [0, 1, 0]
    path = tmp_path / "teacher.npy"
    teacher = score_window(probe([0.25, 0.25, 0.5]), tokens, path, None)
    assert teacher["token"] == 2 and teacher["nll"] == pytest.approx(log(4))
    ref = file_pin(path)
    arm = score_window(probe([0.125, 0.125, 0.75]), tokens, tmp_path/"arm.npy", ref)
    assert arm["nll"] == pytest.approx(log(8))
    assert arm["kl"] == pytest.approx(0.5 * log(2) + 0.5 * log(2 / 3))
    with pytest.raises(ValueError, match="teacher window digest"):
        score_window(probe([0.125, 0.125, 0.75]), tokens, tmp_path/"arm.npy", dict(ref, sha256="0"*64))


def test_gold_audits_an_exported_embedding_frame_by_its_recorded_size(tmp_path):
    from prismaquant.pact_checkpoint_files import audit_wires

    side = sidecar_wires()
    save_file(sidecar_tensors(side.frames), tmp_path / "model.safetensors")
    modules = {k: dict(v, source_module=k) for k, v in side.modules.items()}
    assert audit_wires(tmp_path, modules) == side.digests
    role, = modules[EMB]["roles"]
    modules[EMB]["roles"] = [dict(role, blob_bytes=role["blob_bytes"] + 1)]
    with pytest.raises(ValueError, match="invalid exported frame"):
        audit_wires(tmp_path, modules)


@pytest.fixture
def capture_gold_teacher(tmp_path, put):
    from math import log

    import numpy as np
    from safetensors.torch import save

    from prismaquant.pact_campaign_gold import served_arm

    receipt = receipt_fixture(tmp_path)
    receipt["scope"]["operators"] = {BF + "_R1024/q": op_row(BF, "q", ["q"], [1024])}
    def capture(*, model="Qwen/Qwen4-35B-A3B", dtype="bfloat16", shape=(2, 3), stored_dtype="float64",
                gate_rows=((0, 1, 0), (1, 0, 2)), gate_dtype=torch.int64, built_sha=None, protocol_built_sha=None):
        gate = write(tmp_path, "gate.safetensors", save({"input_ids": torch.tensor(gate_rows, dtype=gate_dtype)}))
        spec = dict(kind="teacher", arm="teacher", gate_ids=gate,
                    source_files=put("source.json", {"model.safetensors": receipt["scope"]["checkpoint_sha256"]}))
        flags = {"engine_options": codec.text({"dtype": dtype})}
        proto_doc = {"built_extensions_sha256": protocol_built_sha} if protocol_built_sha is not None else {}
        protocol = put("protocol.json", proto_doc)
        receipt["evidence"]["protocol"] = protocol
        receipt["scope"]["protocol_sha256"] = protocol["sha256"]
        receipt["scope"]["runtime_flags"] = flags
        scope = ComminglingScope.parse(receipt["scope"])
        runtime = dict(contract_sha256=scope.contract_sha256, tp=scope.tensor_parallel,
                       image_digest=scope.runtime_image_digest, tessera_commit=scope.tessera_commit,
                       execution_mode=scope.execution_mode, decode_once=scope.tessera_e4m3_decode_once, flags=flags,
                       **({"built_extensions_sha256": built_sha} if built_sha is not None else {}))
        output = tmp_path / "gold"
        output.mkdir()

        def call(action, *, tokens, destination, teacher):
            assert action == "logits" and teacher is None
            logits = torch.tensor([0.25, 0.25, 0.5], dtype=torch.float64).log().expand(len(tokens), -1)
            probe = SimpleNamespace(rank=0, hidden=logits, score_logits=lambda x: (x, {}))
            score = score_window(probe, tokens, destination, teacher)
            if shape != (2, 3) or stored_dtype != "float64":
                np.save(destination, np.zeros(shape, dtype=stored_dtype))
            return [score]

        def forward(prompts, *, mode, routes):
            generated = SimpleNamespace(token_ids=[2], logprobs=[{2: SimpleNamespace(logprob=log(0.5))}])
            return [], [SimpleNamespace(outputs=[generated])]

        served_arm(dict(spec, receipt=put("receipt.json", receipt)), tmp_path, output,
                   dict(model=model, tensor_parallel=1), {}, {}, runtime,
                   call, forward, [], None, scope, {}, contract_raw=None)
        return output / "teacher_logits.json", tmp_path / gate["path"], scope

    return capture


def test_gold_teacher_manifest_has_served_kl_metadata(capture_gold_teacher):
    manifest_path, gate, scope = capture_gold_teacher(dtype="bf16")
    manifest = campaign_json(manifest_path.read_bytes())
    assert manifest == dict(shape=[2, 2, 3], vocab_size=3, stored_dtype="float64", model_dtype="bf16",
                           model="Qwen/Qwen4-35B-A3B", gate_ids_sha256=file_sha256hex(gate),
                           scope_digest=scope.digest(), model_sha256=scope.checkpoint_sha256,
                           windows=[dict(file_pin(path, base=manifest_path.parent), byte_count=path.stat().st_size,
                                         dtype="float64", shape=[2, 3])
                                    for path in (manifest_path.with_name(f"window-{i}.npy") for i in range(2))])


@pytest.mark.parametrize(("options", "error"), [
    ({"model": ""}, "teacher model"),
    ({"model": 1}, "teacher model"),
    ({"dtype": "float16"}, "BF16 teacher dtype"),
    ({"gate_dtype": torch.int16}, "teacher gate_ids dtype"),
    ({"gate_rows": ((-1, 1, 0), (1, 0, 2))}, "teacher gate_ids dtype or negative token"),
    ({"gate_rows": ((0, 1, 3), (1, 0, 2))}, "token outside vocabulary"),
    ({"gate_rows": ((3, 1, 0), (1, 0, 2))}, "token outside vocabulary"),
    ({"shape": (1, 3)}, "teacher window shape"),
    ({"shape": (2, 4)}, "teacher window shape"),
    ({"stored_dtype": "float32"}, "teacher window dtype"),
    ({"protocol_built_sha": "a" * 64, "built_sha": "b" * 64}, "built extension bank differs"),
])
def test_gold_teacher_refuses_invalid_metadata(tmp_path, capture_gold_teacher, options, error):
    with pytest.raises(ValueError, match=error):
        capture_gold_teacher(**options)
    assert not (tmp_path / "gold" / "teacher_logits.json").exists()
    assert not (tmp_path / "gold" / "arm.json").exists()


@pytest.mark.fleet_data
def test_pinned_served_kl_reads_gold_teacher(capture_gold_teacher):
    from importlib.util import module_from_spec, spec_from_file_location
    from math import log

    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin

    commit = load_tessera_serving_runtime_pin().commit
    source = Path("/mnt/shared/tessera-pins") / commit / "tools/served_kl.py"
    spec = spec_from_file_location("tessera_served_kl", source)
    loader = module_from_spec(spec)
    spec.loader.exec_module(loader)

    manifest_path, gate_path, scope = capture_gold_teacher(gate_dtype=torch.int32)
    ids, _, teacher, records = loader.load_corpus(manifest_path, gate_path)
    assert ids == [[0, 1, 0], [1, 0, 2]]
    assert (teacher["model"], teacher["dtype"], teacher["vocab_size"], teacher["model_sha256"]) == (
        "Qwen/Qwen4-35B-A3B", "bfloat16", 3, scope.checkpoint_sha256)
    for record in records:
        window, _ = loader.load_window(manifest_path.parent, record, (2, 3))
        torch.testing.assert_close(window, torch.tensor([[log(0.25), log(0.25), log(0.5)]] * 2,
                                                       dtype=torch.float64))
    manifest = campaign_json(manifest_path.read_bytes())
    for field, value, error in (("shape", [2, 1, 3], "gate_ids shape"),
                                ("model_dtype", "float16", "BF16 teacher model and dtype")):
        manifest_path.write_bytes(codec.encoded(manifest | {field: value}))
        with pytest.raises(ValueError, match=error):
            loader.load_corpus(manifest_path, gate_path)
    for field, value in (("shape", [1, 3]), ("byte_count", 0)):
        with pytest.raises(ValueError, match=field):
            loader.load_window(manifest_path.parent, records[0] | {field: value}, (2, 3))


@pytest.mark.parametrize("change", ["served", "fallback", "other_kernel", "other_qualified_kernel", "unqualified_image", "kind"])
def test_full_vocab_observes_head_dispatches_on_each_rank(tmp_path, change):
    from prismaquant.commingling_receipt import OperatorScope
    from prismaquant.pact_campaign_gold import dispatch_labels, kl_dispatch_counts, workload_evidence
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin

    name, family, activation = "head", "TESSERA_E4M3_K1", "fp8_per_token_dynamic"
    fmt, platform = family + "_R1024", "sm_121"
    launch = ("tessera::window_gemm_dense", "native_window_gemm")
    other = ("tessera::fused_window_dense", "native_fused_window_dense_e4m3mma")
    rows, ops = [], {}
    labels = dispatch_labels({name: fmt}, 2)
    for rank in range(2):
        probe = LiveProbe.__new__(LiveProbe)
        probe.rank, probe.head, probe.torch = rank, {name}, torch
        owner = object()
        probe.prefixes, probe.counts, probe.hidden = {id(owner): name}, Counter(), torch.zeros(18, 3)
        def apply(layer, x):
            bad = rank == 1 and len(x) == 16
            pair = other if len(x) == 1 and (rank == 0 or change == "other_qualified_kernel") else launch
            kind = "moe" if rank == 1 and len(x) == 1 and change == "kind" else "dense"
            probe.record_dispatch(layer, dict(shape=f"M{len(x)}:N3:K3", platform=platform, contract=activation, kind=kind,
                state="substituted" if bad and change == "fallback" else "served", reason=None,
                policy="TESSERA_FP8:resident", decoder=pair[1], symbol="other" if bad and change == "other_kernel" else pair[0]))
            return x
        run = probe.wrap(name, owner, apply)
        probe.model = SimpleNamespace(compute_logits=lambda x: run(owner, x))
        fallback = rank == 1 and change == "fallback"
        with pytest.raises(ValueError, match="native dispatch census") if fallback else nullcontext():
            rows.append(score_window(probe, [0]*18, tmp_path/"teacher.npy", None))
        if fallback:
            return
        ops[labels[rank][name]] = OperatorScope(rank, (name,), family, "dense", activation, (name,), (3,), 3,
                                               (1024,), name, {"prefill": launch if rank else other}, activation)
    head = (name, dict(local_shape=(3, 3), family="TESSERA_FP8", contract=activation, format=fmt,
                       roles=[dict(q256=1024)]))
    checks = {op: {"prefill": dict(agreement=dict(agrees=True), problems=[], platform=platform)} for op in ops}
    pin = load_tessera_serving_runtime_pin()
    digest = "sha256:" + ("0"*64 if change == "unqualified_image" else
                         "5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a")
    image = "localhost/prismaquant/spark-vllm-nccl230@" + digest
    scope = SimpleNamespace(tensor_parallel=2, rank_ownership=("rank0", "rank1"), operators=ops, execution_mode="eager",
        tessera_commit=pin.commit, tessera_serve_mode="resident",
        runtime_image_digest=digest, contract_sha256=pin.contract_sha256, serving_source_sha256=None,
        phases={"prefill": SimpleNamespace(M=16, batch_size=1, context_length=16)})
    def eligibility():
        return require_campaign_runtime(pin.commit, pin.contract_sha256, None, digest, image=image)[0]

    if change == "unqualified_image":
        with pytest.raises(ValueError, match="no qualified Tessera cell"):
            eligibility()
        return
    table = eligibility()
    launches = workload_launches(scope, checks, table, image, head=name)
    coords = {"prefill": dict(windows=[0], context_length=16)}
    expected = workload_evidence(["prefill"], coords, scope, {name: head[1]}, labels, launches, head=name)
    dispatch = dict(gate_ids_sha256="g", manifest_sha256="m", frames_sha256="f", phases=expected, kl_head=[rows])
    artifact, receipt = (dict(manifest=dict(sha256="m"), workload_dispatch=dispatch),
                         dict(native_dispatches=10, workload_dispatch_sha256=codec.sha256(dispatch)))
    refusal = {"kind": "unexpected KL head launch", "other_qualified_kernel": "qualified phase"}.get(change, "unqualified KL head launch")
    plan = dict(tensor_parallel=2)
    selection_args = dict(head=head, token_count=18, scope=scope, launches=launches, image=image, table=table,
                          frames_sha256="f", plan=plan)
    for verify, wanted in ((lambda: kl_dispatch_counts(rows, head, 18, scope, launches, plan=plan, image=image, table=table),
                            (6, 0)),
                           (lambda: verify_workload_dispatch(receipt, artifact, "g", expected, labels, 1, **selection_args), None)):
        with nullcontext() if change == "served" else pytest.raises(ValueError, match=refusal):
            assert verify() == wanted
    if change == "served":
        sampled = [dict(rank=row["rank"], records=deepcopy(row["dispatch"][-1]["records"])) for row in rows]
        def workload():
            return run_workload(["prefill"], coords, [[0]*18], scope, {name: head[1]}, labels, launches,
                                lambda *a, **kw: (sampled, None), plan=plan, head=name)[0]
        dispatch["phases"] = workload()
        assert dispatch["phases"] == expected and codec.sha256(dispatch) == receipt["workload_dispatch_sha256"]
        sampled[1]["records"][name]["kind"] = "moe"
        with pytest.raises(ValueError, match="served workload launch"):
            workload()
        dispatch["phases"]["prefill"]["ranks"][1][labels[1][name]][0] = "moe"
        assert receipt["workload_dispatch_sha256"] != codec.sha256(dispatch)
        receipt["workload_dispatch_sha256"] = codec.sha256(dispatch)
        with pytest.raises(ValueError, match="workload coverage"):
            verify_workload_dispatch(receipt, artifact, "g", expected, labels, 1, **selection_args)


@pytest.mark.parametrize("planned", [False, True])
def test_deployed_qkvz_keeps_physical_wires_and_prices_the_two_checkpoint_projections(planned):
    from prismaquant.pact_campaign_plan import deployed

    native = QKVZ.replace("model.layers", "model.language_model.layers")
    roles = qkvz_roles()
    source_keys = {unit: unit.replace("model.layers", "model.language_model.layers") + ".weight" for unit in QKVZ_UNITS}
    for role in roles:
        role["tensor"] = source_keys[role["tensor"].removesuffix(".weight")]
    plan = dict(source_keys=source_keys, expert_units={}, fixed_members={}, producer_modules={QKVZ: native},
                runtime_modules={QKVZ: QKVZ})
    topology = dict(blocks=[dict(module=QKVZ, members=list(QKVZ_UNITS))], fixed_wire_manifest={}) if planned else None
    manifest = dict(modules={native: dict(roles=roles, family="TESSERA_FP8", activation_contract="e4m3_per_row_unfloored_t2")})
    modules, assignment = deployed(plan, topology, manifest)
    assert set(assignment) == set(QKVZ_UNITS)
    assert [r["rows"] for r in modules[QKVZ]["roles"]] == [2048, 2048, 4096, 4096]
    assert [r["rows"] for r in modules[QKVZ]["source_roles"]] == [8192, 4096]
    roles[1]["row_offset"] = 0
    with pytest.raises(ValueError, match="invalid exported dense slices"):
        deployed(plan, topology, manifest)


def test_topology_free_deployment_uses_the_stack_source_and_refuses_ambiguous_owners():
    from prismaquant.pact_campaign_plan import deployed

    native, recipe = "model.language_model.layers.1.mlp.experts", "model.layers.1.mlp.experts"
    tensor = native + ".0.up_proj.weight"
    unit = recipe + ".0.up_proj"
    info = dict(family="TESSERA_BF16", source_layout="unpacked", roles=[dict(tensor=tensor, q256=1024)])
    plan = dict(source_keys={}, expert_units={unit: {"tensor": tensor}}, fixed_members={},
                stacks={recipe: {"source": native}})
    manifest = {"modules": {native: info}}
    modules, assignment = deployed(plan, None, manifest)
    assert modules[recipe]["member_order"] == [unit] and assignment == {unit: BF + "_R1024"}
    with pytest.raises(ValueError, match="ambiguous producer module mapping"):
        deployed(plan | {"producer_modules": {"dense": native}}, None, manifest)


def test_zero_cotangent_and_exact_render_have_different_evidence():
    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(3, 3, bias=False)
            self.proj.weight = torch.nn.Parameter(torch.eye(3), requires_grad=False)
            self.factor = 1.

        def forward(self, input_ids, use_cache):
            x = torch.nn.functional.one_hot(input_ids, 3).float()
            return SimpleNamespace(logits=self.factor * self.proj(x))

    model = Teacher()
    fmt = "TESSERA_BF16_K1_R1024"
    args = (model, torch.tensor([[0,1],[2,1]]), {"ple":model.proj}, None, None,
            {("ple",fmt):model.proj.weight}, [fmt], {}, 2, 5774)
    assert measure_full_model(*args)[0] == {("ple",fmt):0.}
    assert measure_full_model(*args[:7], {"ple":0.125}, *args[8:])[0] == {("ple",fmt):0.}
    with pytest.raises(ValueError, match="dense owner marked unrouted"):
        measure_full_model(*args, unrouted=frozenset({"ple"}))
    model.factor = 0.
    with pytest.raises(ValueError, match="nonzero cotangent"):
        measure_full_model(*args)


def test_serving_refuses_writable_shared_shard(tmp_path):
    from prismaquant.pact_campaign_offload import bind_shared_view
    original = tmp_path/"original"
    original.write_bytes(b"rows")
    os.link(original, tmp_path/"shard")
    shared = dict(files={"shard":dict(sha256=file_sha256hex(original), source=str(original))}, weight_map={"table":"shard"})
    with pytest.raises(ValueError, match="read-only"):
        bind_shared_view(shared, tmp_path, shared["weight_map"])


def test_teacher_window_reads_the_open_file_and_refuses_invalid_inputs(tmp_path):
    import numpy as np
    hidden = torch.tensor([[3., 1.], [4., 2.], [0., 1.]])
    path, other = tmp_path/"gold.npy", tmp_path/"other.npy"
    original = hidden[:-1].double().log_softmax(-1).numpy()
    np.save(path, original)
    np.save(other, original[:, ::-1])
    pin = file_pin(path)
    def replace(batch):
        if other.exists():
            other.replace(path)
        return batch, {}
    def run(ref):
        probe = SimpleNamespace(rank=0, hidden=hidden, score_logits=replace)
        return score_window(probe, [0, 1, 0], tmp_path/"arm.npy", ref)
    assert run(pin)["kl"] == 0. and not other.exists()
    with pytest.raises(ValueError, match="teacher window digest"):
        run(pin)
    other.symlink_to(path)
    with pytest.raises(OSError):
        run(dict(file_pin(path), path=other))
    other.unlink()
    with pytest.raises(ValueError, match="regular file"):
        run(dict(pin, path=os.devnull))
    with pytest.raises(ValueError, match="byte count"):
        run(dict(pin, byte_count=1))
    with pytest.raises(ValueError, match="dtype"):
        run(dict(pin, dtype="bfloat16"))
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="byte count"):
        run(file_pin(path))


def test_teacher_window_folds_dot_dot_through_directories_and_refuses_symlinks(tmp_path, monkeypatch):
    """#6186: a relative ``..`` path opens; a ``..`` after a symlink, or a symlink component, refuses."""
    from prismaquant.pact_campaign_gold import _open_window
    (tmp_path/"sub").mkdir()
    (tmp_path/"w.npy").write_bytes(b"x")
    (tmp_path/"sub"/"w.npy").write_bytes(b"y")
    (tmp_path/"link").symlink_to(tmp_path/"sub")
    monkeypatch.chdir(tmp_path)
    with _open_window("sub/../w.npy", "rb") as stream:
        assert stream.read() == b"x"
    with pytest.raises(ValueError, match="crosses a symlink"):
        _open_window("sub/../link/../w.npy", "rb")
    for refused in ("link/w.npy", "sub/../link/w.npy"):
        with pytest.raises(OSError):
            _open_window(refused, "rb")


_TEACHER_WINDOW = dict(path="window-0.npy", sha256="a"*64, byte_count=1, dtype="float64", shape=[2, 3])
_TEACHER_INDEX = dict(scope_digest="s", gate_ids_sha256="g", model_sha256="m", stored_dtype="float64",
                      shape=[2, 2, 3], vocab_size=3, windows=[_TEACHER_WINDOW] * 2)


@pytest.mark.parametrize("malformed", [
    *({k: v for k, v in _TEACHER_INDEX.items() if k != key} for key in _TEACHER_INDEX),
    _TEACHER_INDEX | {"vocab_size": "3"}, _TEACHER_INDEX | {"shape": None}, _TEACHER_INDEX | {"windows": [None] * 2},
    _TEACHER_INDEX | {"windows": [{k: v for k, v in _TEACHER_WINDOW.items() if k != "path"}] * 2}, [],
    *(_TEACHER_INDEX | {"windows": [_TEACHER_WINDOW | {"path": p}] * 2} for p in ("../window-0.npy", "..", 0)),
])
def test_teacher_index_refuses_malformed_metadata_as_value_error(malformed):
    """#6186: a missing or malformed key of ``teacher_logits.json`` refuses as ``ValueError``, never ``KeyError``."""
    from prismaquant.pact_campaign_gold import teacher_index
    scope, ids = SimpleNamespace(digest=lambda: "s", checkpoint_sha256="m"), [[0, 1, 2]] * 2
    teacher_index(_TEACHER_INDEX, scope, "g", ids)
    with pytest.raises(ValueError):  # ``KeyError`` is not a ``ValueError``
        teacher_index(malformed, scope, "g", ids)


@pytest.mark.parametrize("served", [False, True], ids=["teacher", "served"])
@pytest.mark.parametrize("interrupted", [False, True], ids=["complete", "interrupted"])
def test_score_window_closes_one_stream(tmp_path, monkeypatch, served, interrupted):
    import numpy as np
    from prismaquant import pact_campaign_gold as gold

    logits = torch.tensor([[2., 1.]], dtype=torch.float64).expand(18, -1)
    destination = tmp_path / "window.npy"
    teacher = None
    streams, chunks = [], []
    if served:
        source = tmp_path / "teacher.npy"
        np.save(source, logits[:-1].log_softmax(-1).numpy())
        teacher = file_pin(source)
    open_window = gold._open_window
    def track(*args):
        stream = open_window(*args)
        streams.append(stream)
        return stream
    monkeypatch.setattr(gold, "_open_window", track)

    def score(batch):
        assert not streams[0].closed
        if served and chunks:
            assert streams[0].tell() == source.stat().st_size - (17-sum(chunks))*16
        chunks.append(len(batch))
        if interrupted and len(chunks) == 3:
            raise RuntimeError("scoring interrupted")
        return batch, {}

    probe = SimpleNamespace(rank=0, hidden=logits, score_logits=score)
    if interrupted:
        with pytest.raises(RuntimeError, match="scoring interrupted"):
            score_window(probe, [0] * 18, destination, teacher)
    else:
        result = score_window(probe, [0] * 18, destination, teacher)
        assert result["vocab_size"] == 2 and result["token"] == 0
        if served:
            assert result["kl"] == pytest.approx(0., abs=1e-14)
        else:
            np.testing.assert_array_equal(np.load(destination), logits[:-1].log_softmax(-1).numpy())
    assert chunks == [16, 1, 1]
    assert len(streams) == 1 and streams[0].closed


def test_local_census_geometry_includes_each_rank_role():
    from prismaquant.pact_campaign_plan import local_geometry
    dense = dict(member_order=["q","k"], source_roles=[dict(rows=1024,cols=512),dict(rows=256,cols=512)])
    assert local_geometry(dense, dict(tensor_parallel=1)) == ([1024,256], (1280,512))
    for shapes, geometry in (({"q":[512,512], "k":[128,512]}, ([512,128], (640,512))),
                             ({"q":[1024,256], "k":[256,256]}, ([1024,256], (1280,256)))):
        assert local_geometry(dense, dict(tensor_parallel=2, rank_shapes=shapes)) == geometry
    with pytest.raises(ValueError, match="missing rank shape for k"):
        local_geometry(dense, dict(tensor_parallel=2, rank_shapes={"q": [512,512]}))


def test_packed_cotangent_is_checked_after_splitting():
    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up = torch.nn.Parameter(torch.eye(3).repeat(2,1).unsqueeze(0), requires_grad=False)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            gate, up = torch.nn.functional.linear(hidden_states, self.gate_up[0]).chunk(2,-1)
            return gate + 0*up

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = Experts()

        def forward(self,input_ids,use_cache):
            return SimpleNamespace(logits=self.experts(torch.nn.functional.one_hot(input_ids,3).float(),ids,weights))

    model = Teacher()
    ids, weights = torch.zeros(2,1,dtype=torch.long), torch.ones(2,1)
    fmt = "TESSERA_BF16_K1_R1024"
    args = (model, torch.tensor([[0,1]]), {}, (model.experts, {"gate_up":{0:("gate","up")}}),
            lambda _: (ids,weights), {(n,fmt):torch.eye(3) for n in ("gate","up")}, [fmt], {}, 2, 5774)
    with pytest.raises(ValueError, match="nonzero cotangent.*up"):
        measure_full_model(*args)
    with pytest.raises(ValueError, match="trace-unrouted owner received a gradient"):
        measure_full_model(*args, unrouted=frozenset({"up"}))
    with pytest.raises(ValueError, match="received no gradient"):
        measure_full_model(*args[:5], args[5] | {("absent", fmt):torch.eye(3)}, *args[6:])


def test_selector_reopening_comparison_row_refuses_before_publication(tmp_path):
    from frontier_receipt_fixtures import fixture_kl_receipt
    from prismaquant.pact_campaign_select import uniform_control_standing
    from prismaquant.select_validated_frontier import main
    from prismaquant.pact_v2_promotion import PACT_V2_PAYLOAD_BPP_SCOPE
    from prismaquant.footprint import assignment_serialization_sha256
    def assignment_ref(name, assignment):
        path = tmp_path / f"{name}.json"
        path.write_bytes(codec.encoded(assignment))
        return dict(path=str(path), assignment_sha256=assignment_serialization_sha256(assignment))

    full = "TESSERA_E2M1_K2_R1024@e2m1_group16_ue4m3_dynamic_t2"
    structures = {"q": "dense", "expert": "routed_moe"}
    assignment = dict.fromkeys(structures, full)
    served = set(assignment.values())
    assert uniform_control_standing(served, list(served), historical=False, name="reference") == {}
    with pytest.raises(ValueError, match="mixed reference requires served PACT promotion"):
        uniform_control_standing(served | {"NVFP4"}, None, historical=False, name="reference")
    standing = uniform_control_standing(served, ["TESSERA_E4M3_K1_R896"], historical=False, name="reference")
    reference = dict(label="reference", bpp=4.0, kl=.1, bpp_scope=PACT_V2_PAYLOAD_BPP_SCOPE,
                     **assignment_ref("reference", assignment),
                     mse={"predicted_dloss_sum":1}, **standing)
    validation = write(tmp_path, "validation", codec.encoded(fixture_kl_receipt({"results": [reference]})))
    args = ["--validation-json",str(tmp_path/validation["path"]),"--mode","best-kl",
            "--output-layer-config",str(tmp_path/"selected"),"--output-assignment",str(tmp_path/"assignment"),
            "--output-summary",str(tmp_path/"summary")]
    with pytest.raises(ValueError, match="mixed reference"):
        main(args)
    (tmp_path / "validation").write_bytes(codec.encoded({"results": [reference]}))
    with pytest.raises(ValueError, match="comparison-only control"):
        main(args, _campaign_controls=[reference])
    assert not (tmp_path/"selected").exists()
    eligible_row = dict(label="eligible", bpp=4.1, kl=.2, bpp_scope=PACT_V2_PAYLOAD_BPP_SCOPE,
                        mse={"predicted_dloss_sum":2}, **assignment_ref("eligible", assignment))
    (tmp_path/"validation").write_bytes(codec.encoded({"results":[reference, eligible_row]}))
    assert main(args, _campaign_controls=[reference, eligible_row], _campaign_structures=structures) == 0
    emitted = campaign_json((tmp_path/"selected").read_bytes())
    for unit in structures:
        assert emitted[unit]["tessera_body"] == "WINDOW"
        assert emitted[unit]["tessera_body_rate_q256"] == 1024
        assert emitted[unit]["activation_contract"] == full.split("@")[1]
    summary = campaign_json((tmp_path/"summary").read_bytes())
    assert summary["selected"]["label"] == "eligible" and summary["selected"]["kl"] == .2
    assert [p["label"] for p in summary["frontier"]] == ["eligible"]
    assert summary["surrogate_pairing"]["n_paired"] == 2
    assert [p["label"] for p in summary["comparison_only_rows"]] == ["reference"]
    mixed = {"q": "TESSERA_E4M3_K1_R1088", "k": "TESSERA_E4M3_K1_R1024"}
    mixed_row = eligible_row | assignment_ref("mixed", mixed)
    (tmp_path / "validation").write_bytes(codec.encoded({"results": [reference, mixed_row]}))
    assert main([*args, "--acknowledge-outstanding-uniform-control", "audit"],
                _campaign_controls=[reference, mixed_row]) == 0
    mixed_summary = campaign_json((tmp_path / "summary").read_bytes())
    assert "re-ranked 1 allocator Pareto rows" in mixed_summary["uniform_control"]["compared"]


def test_served_index_pins_metadata_and_tensor_mapping(tmp_path):
    file = tmp_path/"body.safetensors"
    save_file({"head":torch.tensor([7,11])},file)
    index = tmp_path/"model.safetensors.index.json"
    mapping = {"head":file.name}
    index.write_bytes(codec.encoded({"weight_map":mapping, "metadata":{"total_size":16}}))
    cfg = write(tmp_path,"config.json",b"{}")
    binding = dict(tensors=mapping, files={file.name:file_sha256hex(file)}, config_sha256=cfg["sha256"],
                   index_sha256=file_sha256hex(index))
    bind_export(tmp_path, {"shared_files":{}, "tensor_parallel":1}, binding)
    index.write_bytes(codec.encoded({"weight_map":mapping, "metadata":{"total_size":17}}))
    with pytest.raises(ValueError, match="served body"):
        bind_export(tmp_path, {"shared_files":{}, "tensor_parallel":1}, binding)


@pytest.mark.parametrize("eta", [True, False, -1, "inf", "nan", float("1e999")])
def test_campaign_rejects_invalid_eta_before_reading_inputs(tmp_path, eta):
    with pytest.raises(ValueError, match="tail.eta"):
        select({"tail_eta":eta}, tmp_path, tmp_path)


def test_rank_frames_bind_the_mounted_wire_and_role_order(tmp_path, monkeypatch):
    from tessera.export import encode_linear_planes
    from tessera.fused_frame import pack_fused
    from prismaquant.digests import bytes_sha256hex
    from prismaquant.tessera_formats import get_tessera_family

    module = "linear"
    key = module + ".wire_bytes"
    roles, wires = [], []
    grid = get_tessera_family("TESSERA_E4M3_K1").payload_grid()
    weights = torch.randn((2, 32, 256), generator=torch.Generator().manual_seed(5774))
    for role, weight in zip(("q", "k"), weights, strict=True):
        blob = encode_linear_planes(weight, grid=grid, q256=1024, name=role, scale_refit=1)[0].blob
        roles.append(dict(tensor=role, role=role, rows=32, cols=256, cached_blob_sha256=bytes_sha256hex(blob)))
        wires.append((role, 32, blob))
    file = tmp_path/"model.safetensors"
    save_file({key:torch.frombuffer(bytearray(pack_fused(wires)),dtype=torch.uint8)}, file)
    config = write(tmp_path, "config.json", b"{}")
    plan = dict(shared_files={}, tensor_parallel=2, rank_shapes={"q":[16,256], "k":[16,256]})
    modules = {module:dict(source_roles=roles, member_order=["q","k"], source_module=module, roles=roles)}
    from prismaquant.pact_campaign_offload import read_rank_frame_receipt
    campaign = {"image":"fixture@sha256:"+"a"*64, "plan_inputs":{"sha256": codec.sha256(plan)}}
    original, replies = subprocess.run, []
    def record(*args, **kwargs):
        reply = original(*args, **kwargs)
        replies.append(reply)
        return reply
    with monkeypatch.context() as patched:
        patched.setattr(subprocess, "run", record)
        frames = read_rank_frame_receipt(plan, modules, tmp_path, campaign)
        patched.setattr(subprocess, "run", lambda *a, **kw: replies[-1])
        with pytest.raises(ValueError, match="different runtime request"):
            read_rank_frame_receipt(plan, modules, tmp_path, campaign | {"image":"fixture@sha256:"+"b"*64})
    binding = dict(tensors={key:file.name}, index_sha256=None, config_sha256=config["sha256"],
                   files={file.name:file_sha256hex(file)}, rank_frames=frames)
    assert frames[0][module][key]["sha256"] != frames[1][module][key]["sha256"]
    assert bind_export(tmp_path, plan, binding, modules=modules, campaign=campaign) == frames
    forged = deepcopy(binding)
    forged["rank_frames"][0][module][key]["roles"].reverse()
    with pytest.raises(ValueError, match="served rank frames"):
        bind_export(tmp_path, plan, forged, modules=modules, campaign=campaign)


@pytest.mark.parametrize("loader", ["pt","auto"])
def test_serving_only_opens_authenticated_safetensors(loader):
    from tools.pact_runtime_measure import serving_options
    plan = dict(shared_files={}, tensor_parallel=1)
    with pytest.raises(ValueError, match="safetensors"):
        serving_options(plan, dict(checkpoint="/weights", engine_options=dict(load_format=loader)))
    assert serving_options(plan, dict(checkpoint="/weights"))["load_format"] == "safetensors"


@pytest.mark.parametrize("case", ["extra-shard", "unbound-shard"])
def test_export_binding_checks_every_shard(tmp_path, case, put):
    shard = tmp_path/"model.safetensors"
    save_file({"head": torch.ones(2)}, shard)
    plan, files = dict(tensor_parallel=1, shared_files={}), {shard.name: file_sha256hex(shard)}
    binding = dict(tensors={"head": shard.name}, files={}, config_sha256=put("config.json", {})["sha256"], index_sha256=None)
    if case == "extra-shard":
        save_file({"hidden": torch.zeros(2)}, tmp_path/"extra.safetensors")
        index = put("model.safetensors.index.json", {"weight_map": binding["tensors"]})
        binding.update(files=files, index_sha256=index["sha256"])
    with pytest.raises(ValueError, match="inventory" if case == "extra-shard" else "served body"):
        bind_export(tmp_path, plan, binding)
    if case == "unbound-shard":
        bind_export(tmp_path, plan, dict(binding, files=files))


@pytest.mark.parametrize("tampered", range(4))
def test_export_binding_checks_the_layout_of_each_shard(tmp_path, put, tampered):
    shards = [tmp_path/f"model-{i}.safetensors" for i in range(4)]
    for i, shard in enumerate(shards):
        save_file({f"w{i}": torch.full((64,), float(i))}, shard)
    tensors = {f"w{i}": shard.name for i, shard in enumerate(shards)}
    binding = dict(tensors=tensors, files={s.name: file_sha256hex(s) for s in shards},
                   config_sha256=put("config.json", {})["sha256"],
                   index_sha256=put("model.safetensors.index.json", {"weight_map": tensors})["sha256"])
    plan = dict(tensor_parallel=1, shared_files={})
    bind_export(tmp_path, plan, binding)  # Legacy digest-only binding.
    binding.update(file_sizes={s.name: s.stat().st_size for s in shards},
                   tensor_layout_sha256=codec.sha256(dict.fromkeys(tensors, ["F32", [64], 256])))
    data = bytearray(shards[tampered].read_bytes())
    data[-1] ^= 1
    shards[tampered].write_bytes(data)
    bind_export(tmp_path, plan, binding)
    shards[tampered].write_bytes(data.replace(b'"F32"', b'"I32"'))
    with pytest.raises(ValueError, match="layout"):
        bind_export(tmp_path, plan, binding)


def test_stage4_plan_precedes_model_load(tmp_path):
    from prismaquant.pact_campaign_gold import stage4_scope
    scope = receipt_fixture(tmp_path)["scope"]
    scope["operators"] = {"q":op_row(BF,"q",["q"],[1024])}
    spec = dict(scope=write(tmp_path, "measured.json", codec.encoded(scope)),plan_inputs={"sha256":"f"*64})
    with pytest.raises(ValueError, match="plan differs"):
        stage4_scope(spec,tmp_path)


def _world_scope(world, **fields):
    """A Stage 2 scope records its world, tp * ep, as tensor_parallel, with one operator for each world rank."""
    return SimpleNamespace(tensor_parallel=world, rank_ownership=tuple(f"rank{r}" for r in range(world)),
                           operators={f"op{r}": SimpleNamespace(rank=r) for r in range(world)}, **fields)


@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_stage4_export_metadata_passes_promotion_and_selection(tp, ep):
    """Gold and select write the physical TP x EP scope. Promotion and frontier selection read it."""
    from prismaquant.pact_campaign_gold import campaign_export_metadata
    from prismaquant.pact_v2_promotion import _validate_export_metadata
    from prismaquant.serving_scope_metadata import recipe_serving_metadata

    world, assignment = tp * ep, {"q": "TESSERA_E4M3_K1_R1024"}
    export = campaign_export_metadata(_world_scope(world, execution_mode="eager", tessera_serve_mode="resident"),
                                      plan=dict(tensor_parallel=tp, expert_parallel=ep),
                                      image="local/vllm@sha256:" + "a" * 64, platform="sm_121",
                                      modules={"q": {"member_order": ["q"]}}, assignment=assignment, manifest={})
    served = export["tessera_serving_scope"]
    assert (served.get("tp_degree", 1), served.get("ep_degree", 1), served.get("world_size", tp)) == (tp, ep, world)
    receipt = SimpleNamespace(live_resident_bytes=[64] * world, serve_mode="resident")

    def promote_and_select(scope):
        export["tessera_serving_scope"] = scope
        receipt.export_metadata_sha256 = codec.sha256(export)
        _validate_export_metadata(export, receipt, assignment)
        return recipe_serving_metadata({"tessera_serving_scope": scope})["tessera_serving_scope"]

    assert promote_and_select(served) == served
    bare = {k: v for k, v in served.items() if k not in ("ep_degree", "world_size")}  # a legacy TP-only scope
    for bad in (dict(bare, ep_degree=ep), dict(bare, world_size=world), dict(bare, ep_degree=True, world_size=tp),
                dict(bare, ep_degree=ep, world_size=world + 1), dict(bare, ep_degree=2 * ep, world_size=2 * world),
                *([bare] if ep > 1 else []), *([{k: v for k, v in served.items() if k != "tp_degree"}] if tp > 1 else [])):
        with pytest.raises(ValueError, match="ep_degree|differs from the served rank count"):
            promote_and_select(bad)


@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_ep_world_holds_one_tp_sharded_lookup_in_each_group(tp, ep):
    """One CPU. World rank r holds TP shard r % tp of the selected lookup, in the gold inventory and in select."""
    from prismaquant.pact_campaign_gold import _gold_inventory
    from prismaquant.pact_embedding import lookup_bytes, verify_lookup_storage

    world, fmt, runtime = tp * ep, "BF16", "model.embed_tokens"
    shards = lookup_bytes(fmt, [96, 64], tp)
    plan = dict(tensor_parallel=tp, expert_parallel=ep, embedding=dict(
        owner=EMB, runtime_module=runtime, shape=[96, 64], formats=[fmt], resident_bytes_by_rank={fmt: shards}))

    def rows(sizes):
        ranks = [dict(rank=r, tp_rank=r % tp, ep_rank=r // tp) for r in range(world)]
        return [dict(rank, resident_cuda_bytes=size, backings=[dict(rank, backing="lookup", byte_count=size, owners=[
            dict(operator=f"rank{rank['rank']}/stock" if rank["rank"] else "stock", module=runtime)])])
            for rank, size in zip(ranks, sizes, strict=True)]

    sizes = [shards[r % tp] for r in range(world)]
    resident, backings = _gold_inventory(rows(sizes), _world_scope(world), [{}] * world, plan, {EMB: fmt})
    census = [{k: row[k] for k in ("rank", "byte_count", "owners")} for row in backings]  # select reads the arm census
    assert resident == sizes and verify_lookup_storage(plan, {EMB: fmt}, census) is None
    wrong = [*sizes[:-1], sizes[-1] + 2]
    with pytest.raises(ValueError, match="resident bytes"):
        _gold_inventory(rows(wrong), _world_scope(world), [{}] * world, plan, {EMB: fmt})
    with pytest.raises(ValueError, match="resident bytes"):
        verify_lookup_storage(plan, {EMB: fmt}, [dict(row, byte_count=size) for row, size in zip(census, wrong)])


def test_workload_checks_batch_context_and_all_ranks():
    phase = "M4"
    labels = [{"module":"op0"}, {"module":"op1"}]
    modules = {"module": {"format": "TESSERA_BF16_K1_R1024", "contract": "BF16", "roles": [{"q256": 1024}]}}
    scope = SimpleNamespace(tensor_parallel=2, rank_ownership=("rank0", "rank1"), phases={phase:SimpleNamespace(M=4,batch_size=2,context_length=2)},
        operators={f"op{i}":SimpleNamespace(rank=i,modules=("module",), launches={phase:("kernel","native")},
                                           activation_contract="BF16", structure="dense", reference_rungs=(1024,),
                                           formats=("TESSERA_BF16_K1_R1024",)) for i in range(2)})
    windows = [[10,11,12,13],[20,21,22,23]]
    coords = {phase:dict(windows=[1,0],context_length=2)}
    record = dict(symbol="kernel",decoder="native",platform="chip",contract="BF16")
    def forward(prompts, **kwargs):
        assert prompts == [[20,21],[10,11]]
        return [dict(rank=i, records={"module":record}) for i in range(2)], None
    launch = ["kernel", "native", "BF16", "chip"]
    launches = {(op, phase): launch for op in scope.operators}
    plan = dict(tensor_parallel=2)
    assert run_workload([phase],coords,windows,scope,modules,labels,launches,forward,plan=plan)[0] == {
        phase:dict(coordinates=coords[phase], ranks=[{"op0":launch},{"op1":launch}])}
    with pytest.raises(ValueError, match="coordinates"):
        run_workload([phase], {phase:dict(windows=[0],context_length=4)}, windows,scope,modules,labels,launches,forward,plan=plan)
    with pytest.raises(ValueError, match="incomplete workload dispatch"):
        run_workload([phase],coords,windows,scope,modules,labels,launches,
            lambda *a,**k: ([dict(rank=0,records={"module":record}),dict(rank=1,records={})],None), plan=plan)
    scope.operators["op1"].reference_rungs = (1088,)
    with pytest.raises(ValueError, match="workload candidate differs for op1"):
        run_workload([phase], coords, windows, scope, modules, labels, launches, forward, plan=plan)
    scope.operators["op1"].reference_rungs = (1024,)
    scope.operators["op1"].structure = "routed_moe"
    with pytest.raises(ValueError, match="workload structure differs for op1"):
        run_workload([phase], coords, windows, scope, modules, labels, launches, forward, plan=plan)


def test_static_cost_uses_the_served_scale_and_calibration():
    from prismaquant.pact_campaign_prices import bind_static_costs
    fmt = "TESSERA_E2M1_K2_R896"
    info = dict(format=fmt,contract="e2m1_group16_ue4m3_static",input_global_scale=2.0)
    scales = {"sha256":"a"*64}
    entry = dict(b2=0.125,input_global_scale=2.,input_scales_sha256=scales["sha256"])
    bind_static_costs(info, ["up"], {"up":{fmt:entry}}, scales, {"dense":2.})
    for change in ({"input_global_scale":1.}, {"input_scales_sha256":"b"*64}):
        with pytest.raises(ValueError,match="B2 activation scale"):
            bind_static_costs(info, ["up"], {"up":{fmt:entry|change}}, scales, {"dense":2.})


def test_solver_and_native_capture_specs_require_the_sparks(tmp_path, campaign_checkout, put):
    source = tmp_path/"source"
    source.mkdir()
    evidence, topo = put("input.json", {}), put("topology.json", {"blocks": []})
    plan = put("plan.json", dict(model=str(source), shared_files={}, tensor_parallel=1, topology_sha256=topo["sha256"]))
    for stage, inputs in [("solve", {"receipt":evidence,"scope":evidence,"schedule":evidence,"cases":{"c":{}}}),
                          ("select", {"fill_control":{"shipcard":evidence}}),
                          ("capture-routes", {"fit_ids":evidence,"gate_ids":evidence})]:
        out = tmp_path/stage
        spec = dict(stage=stage,measurement=inputs,work_dir=str(tmp_path/"work"),plan_inputs=plan,topology=topo,
                    image="local/fixture@sha256:"+"a"*64)
        jobs(spec,tmp_path,out,out)
        row, = campaign_json((out/"jobs.json").read_bytes())
        assert (row["placement"], row["flux_submit_args"], row["allowed_hosts"]) == (
            "aarch64", ["--requires=aarch64"], ["sparky", "sparklina"])
        assert "#5489" in row["placement_reason"]
        argv = row["argv"]
        if stage == "capture-routes":
            from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin
            from tests.container_admission import ADMISSION
            from tools.tessera_campaign_container import podman_command

            checkout, commit = campaign_checkout
            assert argv[:4] == ["python3", "-m", "tools.tessera_campaign_container", "--spec"]
            launch = campaign_json(argv[4].encode())
            assert launch["checkout_mount"] == dict(source=str(checkout), target="/workspace", readonly=True, commit=commit)
            assert launch["env"]["PYTHONPATH"] == "/workspace:/tessera-producer" and argv[5] == "--"
            assert launch["env"]["FLA_CACHE_MODE"] == "strict"
            assert "FLA_CONFIG_DIR" not in launch["env"]
            expected_mount = dict(
                source=str(tmp_path / "pins" / load_tessera_serving_runtime_pin().producer_commit / "src"),
                target="/tessera-producer", readonly=True,
            )
            assert launch["container"]["mounts"].count(expected_mount) == 1
            admitted = ADMISSION | {"source": {"checkout": str(checkout), "commit": commit}}
            podman = podman_command(launch, argv[6:], cwd=str(checkout), image_id="sha256:" + "a" * 64,
                                    admission=admitted, cidfile=tmp_path / "cid")
            assert f"type=bind,src={expected_mount['source']},dst=/tessera-producer,readonly" in podman
            assert "PYTHONPATH=/workspace:/tessera-producer" in podman
            stripped = launch | {"container": launch["container"] | {
                "mounts": [m for m in launch["container"]["mounts"] if m["target"] != "/tessera-producer"]}}
            with pytest.raises(RuntimeError, match="missing read-only pinned Tessera mount"):
                podman_command(stripped, argv[6:], cwd=str(checkout), image_id="sha256:" + "a" * 64,
                               admission=admitted, cidfile=tmp_path / "cid")
            argv = argv[6:]
        else:
            assert row["gpus"] == 0
        spec_name = "solve-specs/c.json" if stage == "solve" else f"{stage}.json"  # one solve job per case (#5819)
        assert argv[:5] == ["python3", "-m", "prismaquant.pact_campaign", stage, str(out/spec_name)]


@pytest.mark.parametrize("stage", ["replay", "stage1", "stage2"])
def test_campaign_refuses_dl380_measurement_before_opening_inputs(tmp_path, monkeypatch, capsys, stage):
    monkeypatch.setattr("socket.gethostname", lambda: "dl380g10")
    with pytest.raises(SystemExit) as exc:
        campaign_main([stage, str(tmp_path/"unopened"), str(tmp_path/"out")])
    assert exc.value.code == 2 and "#5489" in capsys.readouterr().err
    assert not (tmp_path/"out").exists()


def test_campaign_solve_allowed_on_dl380(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("socket.gethostname", lambda: "dl380g10")
    with pytest.raises(SystemExit) as exc:
        campaign_main(["solve", str(tmp_path/"missing.json"), str(tmp_path/"out")])
    err = capsys.readouterr().err
    assert exc.value.code == 2 and "#5489" not in err and "missing.json" in err
    assert not (tmp_path/"out").exists()


def test_trace_index_finds_all_prefix_ends_with_linear_key_work():
    visits = Counter()
    class Name(int):
        def __hash__(self):
            visits["hash"] += 1
            return int.__hash__(self)

        def __eq__(self, other):
            visits["compare"] += 1
            return int.__eq__(self, other)

    names = list(map(Name, reversed(range(300))))
    trace = TraceIndex(iter(names))
    assert trace.prefix(None) == names
    for end, name in enumerate(names, 1):
        assert trace.prefix(int(name)) == names[:end]
    assert visits.total() <= 3 * len(names)
    with pytest.raises(ValueError, match="missing"):
        trace.prefix(301)
    with pytest.raises(ValueError, match="duplicate"):
        TraceIndex(["a", "b", "a"])


@pytest.mark.parametrize("with_head", [False, True])
def test_whole_forward_and_prefix_close_at_the_last_measured_owner(with_head):
    from tools.pact_runtime_live import PrefixComplete

    probe = LiveProbe.__new__(LiveProbe)
    terminal = "lm_head" if with_head else "second"
    names = ["body", terminal]
    clock, events = [0], []
    def event():
        t = clock[0]
        events.append(t)
        return SimpleNamespace(t=t, elapsed_time=lambda end: end.t - t)
    probe.event = event
    probe.torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None), is_tensor=torch.is_tensor)
    probe.rank, probe.position_channels = 0, 1
    probe.live, probe.variable = dict.fromkeys(names), set(names)
    probe.inputs, probe.outputs, probe.counts = {}, {}, Counter()
    ids, positions = torch.tensor([7]), torch.arange(1)
    def apply(layer, x):
        clock[0] += 2 if layer == "body" else 3
        probe.counts[layer] += int(bool(probe.mode) and not probe.cut)
        return x
    def run(mode, cut=None):
        events.clear()
        probe.begin(mode, [[7]], {}, cut)
        probe.before(None, ())
        body = probe.wrap("body", "body", apply)
        try:
            body("body", ids)
            if not with_head:
                probe.wrap(terminal, terminal, apply)(terminal, ids)
        except PrefixComplete:
            assert cut == "body"
        probe.after(None, (), dict(input_ids=ids, positions=positions), ids)
        if with_head:
            probe.wrap(terminal, terminal, apply)(terminal, ids)
        return probe.finish()
    run("capture")
    assert run("whole")["whole"] == 5 and len(events) == 2
    assert run("joined")["joined"] == {terminal: 5} and len(events) == (5 if with_head else 6)
    prefix = run("left", "body")
    assert prefix == dict(rank=0, order=["body"], whole=2, elapsed={"body": 2}, joined={}, records={})
    probe.variable = {terminal}
    assert run("capture")["order"] == [terminal]
    assert run("left", "body") == dict(rank=0, order=[], whole=2, elapsed={}, joined={}, records={})


def test_qwen_text_positions_check_each_channel_and_request():
    probe = LiveProbe.__new__(LiveProbe)
    probe.mode, probe.prompts, probe.position_channels = "whole", [[7, 8], [9]], 3
    probe.cut, probe.live, probe.handles = False, {}, {}
    probe.event = lambda: None
    pos = torch.tensor([[0, 1, 0]] * 3)
    def observe(positions):
        probe.hidden = None
        probe.after(None, (), dict(input_ids=torch.tensor([7, 8, 9]), positions=positions), None)
    observe(pos)
    for i in range(3):
        wrong = pos.clone()
        wrong[i, -1] = 2
        with pytest.raises(ValueError):
            observe(wrong)
    for wrong in (pos[0], pos[:2], pos.T.contiguous(), torch.cat([pos, pos[:1]])):
        with pytest.raises(ValueError):
            observe(wrong)


@pytest.mark.parametrize("other_plan", [None, "b"*64])
def test_cost_table_refuses_unbound_or_different_teacher_plan(tmp_path, other_plan):
    doc = dict(weights_sha256="c"*64, routing_traces_sha256=None, fit_ids_sha256="d"*64,
        total_seqs=2, k_probes=1, seed_base=42, seq_len=2, token_scope="all",
        gate_estimator="swiglu_finite_delta_v1", probe_distribution="rademacher", temperature=1., components=["W","A","WA"],
        per_unit={"q":{"bf16":{"b2":2.}}})
    if other_plan:
        doc["plan_inputs_sha256"] = other_plan
    scope = SimpleNamespace(profile_sha256="a"*64, checkpoint_sha256="c"*64, routing_trace_sha256=None)
    receipt = SimpleNamespace(scope=scope, evidence={"fit_ids":SimpleNamespace(sha256="d"*64)})
    with pytest.raises(ValueError, match="plan"):
        cost_table({"sensitivity":[write(tmp_path, "cost.json", codec.encoded(doc))]}, tmp_path, receipt)


@pytest.mark.parametrize(("case", "refusal"), [
    ("reversed", None), ("impossible", "equal family counts"), ("counts", "equal family counts"),
    ("wrong-pin", "different execution order census"), ("no-pin", "needs the measured execution order"),
    ("wrong-layout", "layout differs"), ("pair-mismatch", "held-out family counts differ"),
    ("pair-match", None), ("pair-fit", None), ("pair-held", None),
    ("pair-cut", "missing 1/2"), ("pair-cut-only", "missing 1/2"), ("pair-uniform", "missing 2/2"),
    ("pair-order", "different execution orders"), ("default-fp8", None),
    ("unknown-fp8", "placement choice outside model.layers.0.mlp.gate_up_proj"),])
def test_stage2_placements_follow_the_pinned_rank_trace(tmp_path, head_campaign, put, campaign_checkout, case, refusal):
    from prismaquant.pact_campaign_jobs import plan_placements
    config, body, tensors, spec, save_source = head_campaign
    menus = spec["candidate_formats"]
    fp8, bf16 = menus["dense"][0], "TESSERA_BF16_K1_R1024"
    fp8_default = fp8 + "@fp8_per_token_dynamic"
    paired = case.startswith("pair")
    layers, roles = (5, ("down",)) if paired else (2, ("gate_up", "down"))
    config["num_hidden_layers"] = layers
    order = [f"model.layers.{i}.mlp.{role}_proj" for i in range(layers) for role in roles]
    tensors.update({u.replace("model.layers", "model.language_model.layers")+".weight": tensors[body].clone() for u in order})
    if paired:
        spec["fixed_wire_manifest"] = {"lm_head": menus.pop("language_model.lm_head.weight")[0]}
    else:
        up0, down0, *_ = order
        menus[down0 if case == "impossible" else up0] = [fp8]
        order.append("lm_head")
    save_source()
    menus["dense"] = [fp8_default if case == "default-fp8" else fp8, bf16]
    if case == "default-fp8":
        menus["language_model.lm_head.weight"] = [fp8_default]
    build_campaign_plan(spec, tmp_path, tmp_path/"planned")
    topo, plan = (file_pin(tmp_path/f"planned/{n}.json") for n in ("topology", "plan_inputs"))
    measurement = dict(plan_inputs_sha256=plan["sha256"], split="fit", phases={"p":{"windows":[1],"context_length":4}}, reps=1)
    census = put("census", dict(measurement=measurement, rank=0, placement=dict(layout="uniform"), checkpoint_manifest_sha256="f"*64))
    def pin_order(name, seq):
        tr = put("trials-"+name, dict(census_sha256=census["sha256"], measurement=measurement, rows=[dict(order=seq, phase="p", rep=0)]))
        return put("order-"+name, dict(ranks=[dict(census=census, trials=tr)], manifest_sha256="f"*64))
    execution, alternating = pin_order("a", order), [fp8, bf16, fp8, bf16, fp8]
    pattern = {"impossible": [fp8, fp8, bf16, bf16, fp8], "counts": [fp8, fp8, fp8, bf16, fp8], "default-fp8": [fp8_default], "unknown-fp8": ["TESSERA_INVALID_K1@fp8_per_token_dynamic"]}.get(case, alternating)
    layout = "uniform" if case in ("default-fp8", "unknown-fp8") else ("blocked" if case in ("impossible", "counts", "wrong-layout") else "alternating")
    arms = {"arm": (layout, pattern)}
    if paired:
        cut = [fp8, fp8, fp8, bf16, bf16]
        held = {"pair-order": cut, "pair-mismatch": [bf16, fp8, bf16, fp8, bf16]}.get(case, alternating)
        fit = cut if case.startswith("pair-cut") else [fp8, fp8, bf16, fp8, bf16]
        arms = {"fit": ("blocked", fit), "held": ("alternating", held)}
        if case == "pair-uniform":
            arms["fit"] = "uniform", [fp8] * len(order)
        if case in ("pair-fit", "pair-held", "pair-cut-only"):
            arms.pop("fit" if case == "pair-held" else "held")
    request = dict(plan_inputs=plan, topology=topo, execution_order=execution,
                   arms={n: dict(layout=ly, run_length=1, pattern=pat) for n, (ly, pat) in arms.items()})
    if case == "wrong-pin":
        request["plan_inputs"] = put("other", dict(tensor_parallel=1, topology_sha256=topo["sha256"]))
    elif case == "no-pin":
        del request["execution_order"]
    out = tmp_path/"out"
    if case != "pair-order":
        with pytest.raises(ValueError, match=refusal) if refusal else nullcontext():
            plan_placements(request, tmp_path, out)
        assert (out/"placements.json").exists() == (refusal is None)
        if not refusal:
            for name, arm in campaign_json((out/"placements.json").read_bytes()).items():
                assert arm["placement"]["execution_order"]["sha256"] == execution["sha256"]
                assert [read_pin(out, arm["assignment"])[m] for m in order] == ([fp8]*len(order) if case == "default-fp8" else arms[name][1])
    if case not in ("wrong-pin", "no-pin", "default-fp8", "unknown-fp8"):
        alt = pin_order("b", [order[i] for i in (0, 3, 1, 4, 2)]) if case == "pair-order" else execution
        submitted = {n: dict(checkpoint=str(tmp_path/"model"), placement=dict(layout=ly, execution_order=alt if n == "held" else execution),
                             assignment=put(n+".json", dict(zip(order, pat, strict=True)))) for n, (ly, pat) in arms.items()}
        job_spec = dict(stage="stage2", topology=topo, plan_inputs=plan, work_dir=str(tmp_path/"work"), measurement={},
                        image=GLM_IMAGE)
        with pytest.raises(ValueError, match=refusal) if refusal else nullcontext():
            jobs(job_spec | dict(arms=submitted), tmp_path, out/"jobs", out/"jobs")
        assert (out/"jobs/jobs.json").exists() == (refusal is None)
        if case == "pair-cut-only":
            jobs(job_spec, tmp_path, out/"row", out/"row", stage2_arm=("fit", submitted["fit"]))
            row, = campaign_json((out/"row/jobs.json").read_bytes())
            assert row["name"] == "stage2-fit"
        if not refusal:
            assert {j["name"] for j in campaign_json((out/"jobs/jobs.json").read_bytes())} == {f"stage2-{a}" for a in arms}


def _placement_trace(put, blocks, fixed=None, **model):
    topology = put("topology", dict(blocks=blocks[::-1], fixed_wire_manifest=fixed or {}))
    plan = put("plan", dict(tensor_parallel=1, topology_sha256=topology["sha256"], **model))
    measurement = dict(plan_inputs_sha256=plan["sha256"], split="fit", phases={"decode": {}}, reps=1)
    census = put("census", dict(rank=0, measurement=measurement, placement=dict(layout="uniform"),
                                checkpoint_manifest_sha256="f"*64))
    trials = put("trials", dict(census_sha256=census["sha256"], measurement=measurement,
                                rows=[dict(phase="decode", rep=0, order=[b["module"] for b in blocks])]))
    execution = put("order", dict(ranks=[dict(census=census, trials=trials)], manifest_sha256="f"*64))
    return dict(topology=topology, plan_inputs=plan, execution_order=execution)


_STAGE2_OVERLAP = "fit and gate measured token windows overlap.*"


@pytest.mark.parametrize(("case", "error"), [
    ("minimal", None),
    ("prefix", _STAGE2_OVERLAP + "gate phase 'decode', window 0, context_length=1 matches fit phase 'decode', window 0"),
    ("override", None), ("gate-only", None), ("dag-gate-override", None),
    ("dag-fit", _STAGE2_OVERLAP + "gate phase 'decode', window 0, context_length=1"),
    ("dag-gate", _STAGE2_OVERLAP + "fit phase 'decode', window 0, context_length=1"),
    ("long-prefix", _STAGE2_OVERLAP + "window 0, context_length=4"),
    ("cross-phase", _STAGE2_OVERLAP + "gate phase 'other'.*matches fit phase 'decode'"),
    ("slice-vs-row", _STAGE2_OVERLAP + "fit phase 'decode', window 0, context_length=4 matches gate full row window 0"),
    ("unknown-opposite", None),
    ("full-row", "fit and gate token windows overlap"),
    ("window-oob", "invalid phase coordinates"),
    ("window-bool", "invalid phase coordinates"),
    ("length-oob", "invalid phase coordinates"),
    ("length-bool", "invalid phase coordinates"),
    ("empty-windows", "invalid phase coordinates"),
    ("within-split", "ordered phase coordinates differ"),
    ("shapes", "phase coordinates differ"),
    ("pins", "different fit_ids or gate_ids pins"),
    ("tampered", "SHA-256 mismatch"),
])
def test_stage2_jobs_check_token_windows_before_writing(tmp_path, campaign_checkout, put, case, error):
    bf, fp = BF + "_R1024", FP8 + "_R1024"
    order = "abcde"
    blocks = [dict(module=m, members=[m], group_name="dense", candidate_formats=[(bf, bf), (fp, fp)]) for m in order]
    config = put("config.json", dict(architectures=[QWEN4_ARCH]))
    pins = _placement_trace(put, blocks, model=str(tmp_path), shared_files={},
                            architectures=[QWEN4_ARCH], config_sha256=config["sha256"])

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()

    def arm(name, layout, formats):
        placement = dict(layout=layout)
        if layout != "uniform":
            placement["execution_order"] = pins["execution_order"]
        return dict(checkpoint=str(checkpoint), placement=placement,
                    assignment=put(name, dict(zip(order, formats, strict=True))))

    arms = dict(fit=arm("fit", "blocked", [fp, fp, bf, fp, bf]),
                gate=arm("gate", "alternating", [fp, bf, fp, bf, fp]))
    if case in ("dag-fit", "minimal"):
        arms = dict(fit=arm("uniform", "uniform", [bf] * len(order)))
    elif case in ("gate-only", "dag-gate-override", "dag-gate"):
        del arms["fit"]

    fit = [[248045, 19, 20, 21] + [30] * 61, [41] * 65]
    gate = [[248045, 19, 20, 21] + [31] * 61, [42] * 65, [1056] * 65]
    if case == "full-row":
        gate[0] = fit[0]
    if case == "slice-vs-row":
        gate = [row[:4] for row in gate]
    refs = {}
    for split, rows in (("fit", fit), ("gate", gate)):
        path = tmp_path / f"{split}.safetensors"
        save_file(dict(input_ids=torch.tensor(rows)), path)
        refs[f"{split}_ids"] = file_pin(path, base=tmp_path)

    def phases(window=0, length=1):
        return dict(decode=dict(windows=[window], context_length=length))

    common = {} if case == "minimal" else refs | dict(phases=phases())
    if case in ("override", "gate-only", "dag-gate-override", "shapes"):
        arms["gate"]["phases"] = phases(2, 2 if case == "shapes" else 1)
    if case == "long-prefix":
        common["phases"] = phases(length=4)
    if case == "cross-phase":
        common["phases"]["other"] = phases(1)["decode"]
        arms["gate"]["phases"] = phases(2) | dict(other=phases()["decode"])
    if case in ("slice-vs-row", "unknown-opposite"):
        del common["phases"], arms["gate"]
        arms = dict(fit=arm("uniform", "uniform", [bf] * len(order)) | dict(phases=phases(length=4)))
    if case in ("window-oob", "window-bool", "length-oob", "length-bool", "empty-windows"):
        arms["gate"]["phases"] = {
            "window-oob": phases(3), "window-bool": phases(True),
            "length-oob": phases(length=66), "length-bool": phases(length=True),
            "empty-windows": dict(decode=dict(windows=[], context_length=1)),
        }[case]
    if case == "within-split":
        arms["uniform"] = arm("uniform", "uniform", [bf] * len(order)) | dict(phases=phases(1))
        arms["gate"]["phases"] = phases(2)
    if case == "pins":
        arms["gate"]["fit_ids"] = refs["gate_ids"]
    if case == "tampered":
        common["gate_ids"] = dict(refs["gate_ids"], sha256="0" * 64)

    spec = dict(stage="stage2", topology=pins["topology"], plan_inputs=pins["plan_inputs"], image=QWEN4_IMAGE,
                work_dir=str(tmp_path / "work"), measurement=common)
    kwargs = {}
    if case.startswith("dag-"):
        kwargs["stage2_arm"], = arms.items()
    else:
        spec["arms"] = arms
    out = tmp_path / "jobs"
    if error:
        with pytest.raises(ValueError, match=error):
            jobs(spec, tmp_path, out, out, **kwargs)
        assert not list(out.glob("*.json"))
    else:
        jobs(spec, tmp_path, out, out, **kwargs)
        rows = campaign_json((out / "jobs.json").read_bytes())
        assert {row["name"] for row in rows} == {f"stage2-{name}" for name in arms}
        for row in rows:
            arm_doc = read_pin(out, row["spec"])
            if common:
                assert arm_doc["phases"] == arms[arm_doc["arm"]].get("phases", common.get("phases"))


def test_stage2_hybrid_coverage_in_measured_order(tmp_path, put):
    """One worker. The 232 blocks have 12 structural edges and three single occurrences."""
    from prismaquant.commingling_receipt import ComminglingReceipt, verify_coverage
    from prismaquant.pact_campaign_io import placement_feasible, placement_layout
    from prismaquant.pact_campaign_jobs import plan_placements
    from tests.pact_v2_fixtures import price, register

    experts, ple, linear = "mlp.experts", "ple.kv_proj", "linear_attn.in_proj_qkvz"
    groups = []
    for layer in range(46):
        if layer == 1:
            groups.append(ple)
        groups.extend(["self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj"] if layer % 4 == 3
                      else [linear, "linear_attn.out_proj", "mlp.shared_expert.gate_up_proj"])
        groups.extend(["mlp.shared_expert.down_proj", experts])
    groups.append("lm_head")
    order = [f"block.{i}" for i in range(len(groups))]
    formats = {f: f + "_R1024" for f in (BF, FP8, FP4)}
    blocks = [dict(module=m, members=[m], group_name=g, candidate_formats=[(v, v) for v in formats.values()])
              for m, g in zip(order, groups, strict=True)]
    spec = _placement_trace(put, blocks)
    edges = [f"{a}->{b}" for a, b in zip(groups, groups[1:])]
    rare = {f"{experts}->{ple}", f"{ple}->{linear}", f"{experts}->lm_head"}
    assert len(edges) == 231 and len(set(edges)) == 12
    assert {e for e, n in Counter(edges).items() if n == 1} == rare
    pair = [formats[BF], formats[FP8]]
    partial = dict(cut=dict(layout="blocked", pattern=pair, run_length=116),
                   gate=dict(layout="alternating", pattern=pair, run_length=1))
    with pytest.raises(ValueError, match="missing 23/24") as exc:
        plan_placements(spec | dict(arms=partial), tmp_path, tmp_path/"partial")
    assert all(str((edge, a, b)) in str(exc.value) for edge in rare for a, b in ((BF, FP8), (FP8, BF)))
    assert not (tmp_path/"partial").exists()

    out = tmp_path/"placements"
    plan_placements(spec | dict(synthesize=dict(
        fp8=dict(families=[FP8, BF], min_arms=5),
        blackwell=dict(families=list(formats), min_edge_arms=2))), tmp_path, out)
    arms = campaign_json((out/"placements.json").read_bytes())
    for name, active, size, minimum in (("fp8", [BF, FP8], 5, 1), ("blackwell", list(formats), 12, 2)):
        paths, covered = {}, Counter()
        for label, arm in arms.items():
            if label.startswith(name + "-"):
                assignment = read_pin(out, arm["assignment"])
                path = tuple(assignment[m].split("_R")[0] for m in order)
                paths[label] = path
                layout = "alternating" if label == name + "-gate" else "blocked"
                assert placement_layout(path) == arm["placement"]["layout"] == layout
                if layout == "blocked":
                    pairs = list(zip(edges, path, path[1:]))
                    repeat, = [e for e, a, b in pairs if a == b]
                    assert repeat not in rare
                    covered.update({(e, a, b) for e, a, b in pairs if a != b})
        assert len(set(paths.values())) == len(paths) == size + 1
        counts = Counter(paths[name + "-gate"])
        assert placement_feasible([set(active)] * len(order), counts=counts)
        assert all(Counter(path) == counts for path in paths.values())
        required = {(e, a, b) for e in set(edges) for a in active for b in active if a != b}
        assert covered.keys() == required and min(covered.values()) >= minimum
        if name == "blackwell":
            assert all(covered[key] == 2 for key in required if key[0] in rare)

        doc = receipt_fixture(tmp_path)
        for family in active:
            register(doc, family, op_row(family, "module", ["module"], [1024]))
        reachable = {}
        for phase in doc["scope"]["phases"]:
            lanes = {f: tuple(doc["scope"]["operators"][f]["launches"][phase]) for f in active}
            reachable[phase] = [(e, lanes[a], lanes[b]) for e, a, b in required]
            doc["boundary_rows"].extend(dict(phase=phase, edge=e, left=list(lanes[a]), right=list(lanes[b]),
                                              price=price(10)) for e, a, b in covered)
        receipt = ComminglingReceipt.parse(doc, directory=tmp_path, expected_scope=doc["scope"])
        assert verify_coverage(receipt, reachable_edges=reachable, reachable_sites=[], reachable_active_sets=[],
                               required_phases=reachable).status == "complete"


def test_stage2_cover_respects_shared_refinement_lanes_and_fixed_frames(tmp_path, put):
    from prismaquant.pact_campaign_jobs import plan_placements

    bf, fp = BF + "_R1024", FP8 + "_R768"
    blocks = [dict(module=m, group_name={"x": "start", "h": "head"}.get(m, "dense"),
                   members=list(m), candidate_formats=[(v, v) for v in ([bf] if m in ("x", "qk", "h") else [bf, fp])])
              for m in ("x", "qk", "a", "b", "d", "c", "h")]
    spec = _placement_trace(put, blocks, dict(fixed=FP4 + "_R896", norm="PASSTHROUGH"))
    domain = {u: [] for u in "xqkabdch"}
    domain.update(q=[fp], k=[FP8 + "_R1024"])
    spec["refinement_domain"] = put("domain", dict(schema="prismaquant.pact_continuous_proposals.v1",
        scope_sha256="a"*64, serving_image=QWEN4_IMAGE, contract_sha256=installed_runtime_snapshot().sha256,
        qualified_formats=domain, plan_inputs_sha256=spec["plan_inputs"]["sha256"], topology_sha256=spec["topology"]["sha256"]))
    for n in (0, True):
        with pytest.raises(ValueError, match="arm minimum"):
            plan_placements(spec | dict(synthesize={"mix": dict(families=[BF, FP8, FP4], min_edge_arms=n)}),
                            tmp_path, tmp_path/"bad")
    out = tmp_path/"complete"
    request = spec | dict(synthesize={"mix": dict(families=[BF, FP8, FP4])})
    plan_placements(request, tmp_path, out)
    plan_placements(request, tmp_path, tmp_path/"again")
    assert (out/"placements.json").read_bytes() == (tmp_path/"again/placements.json").read_bytes()
    arms = campaign_json((out/"placements.json").read_bytes())
    assert set(arms) == {"mix-fit-1", "mix-gate"}
    for arm in arms.values():
        assert arm["refinement_domain"]["sha256"] == spec["refinement_domain"]["sha256"]
        assigned = read_pin(out, arm["assignment"])
        assert assigned["x"] == assigned["h"] == bf
        assert assigned["q"] == fp and assigned["k"] == FP8 + "_R1024"
        assert assigned["c"] == fp
        assert sorted(assigned[m] for m in "abd") == sorted([bf, bf, fp])


def test_stage2_requires_a_single_matched_count_vector(tmp_path, put):
    from prismaquant.pact_campaign_jobs import plan_placements

    blocks = [dict(module=m, group_name=m, members=[m], candidate_formats=[(f, f) for f in (BF, FP8)])
              for m in "xyz"]
    spec = _placement_trace(put, blocks)
    # The two directions at x->y require ABB and BAA. They have different counts.
    with pytest.raises(ValueError, match="no matched blocked coverage.*x->y"):
        plan_placements(spec | dict(synthesize=dict(mix=dict(families=[BF, FP8]))), tmp_path, tmp_path/"out")
    assert not (tmp_path/"out").exists()


@pytest.mark.parametrize(("case", "error"), [
    ("valid", None),
    ("mixed-roles", "assignment outside qkv"),
    ("mixed-families", "layout differs from the selected families"),
    ("out-of-menu", "assignment outside qkv"),
    ("missing-placement", "missing Stage 2 placement"),
])
def test_stage2_uniform_jobs_require_valid_placement(tmp_path, campaign_checkout, put, case, error):
    from prismaquant.pact_campaign_jobs import jobs

    bf16, fp8 = BF + "_R1024", FP8 + "_R1024"
    menu = [(fmt, fmt) for fmt in (bf16, fp8)]
    topology = put("topology", dict(blocks=[
        dict(module="qkv", members=["q", "k"], candidate_formats=menu),
        dict(module="proj", members=["p"], candidate_formats=menu),
    ], fixed_wire_manifest={}))
    config = put("config.json", dict(architectures=[QWEN4_ARCH]))
    plan = put("plan", dict(model=str(tmp_path), topology_sha256=topology["sha256"], shared_files={},
                            tensor_parallel=1, architectures=[QWEN4_ARCH], config_sha256=config["sha256"]))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    formats = {
        "valid": [bf16] * 3, "mixed-roles": [bf16, fp8, bf16], "mixed-families": [bf16, bf16, fp8],
        "out-of-menu": [BF + "_R3072"] * 3, "missing-placement": [bf16] * 3,
    }[case]
    arm = dict(checkpoint=str(checkpoint), assignment=put("assignment", dict(zip(("q", "k", "p"), formats, strict=True))))
    if case != "missing-placement":
        arm["placement"] = {"layout": "uniform"}
    spec = dict(stage="stage2", topology=topology, plan_inputs=plan, measurement={}, image=QWEN4_IMAGE,
                arms={"arm": arm}, work_dir=str(tmp_path / "work"))
    out = tmp_path / "jobs"
    if error:
        with pytest.raises(ValueError, match=error):
            jobs(spec, tmp_path, out, out)
        assert not (out / "jobs.json").exists()
    else:
        jobs(spec, tmp_path, out, out)
        row, = campaign_json((out / "jobs.json").read_bytes())
        assert row["name"] == "stage2-arm"


def test_source_scales_use_qwen_donor_names_and_both_routed_groups():
    from tools.pact_runtime_scales import operative_scales
    prefix = "model.language_model.layers.2."
    units = {n:dict(tensor=prefix+n+".weight", group=g) for n,g in
             (("gate","w13"),("up","w13"),("down","w2"))}
    plan = dict(source_keys={"a":prefix+"a.weight"},expert_units=units,stacks={"experts":{}})
    donor = {prefix+n+".input_global_scale":torch.tensor(v) for n,v in zip(("a","gate","up","down"),(2.,4.,2.,8.))}
    for module, names, expected in (("gdn", ["a"], {"a":2.}), ("experts", list(units), {"up":2.,"gate":2.,"down":8.})):
        assert source_activation_scales(plan, dict(module=module,members=names), donor, "cpu", campaign={"image":"fixture"}) == expected
    static = dict(contract="e2m1_group16_ue4m3_static", roles=[{"wire":"unchanged"}])
    assert operative_scales(static | dict(input_global_scale=1.)) != operative_scales(static | dict(input_global_scale=2.))
    roles = [dict(group=g, input_global_scale=v) for g,v in (("w13",4.),("w13",2.),("w2",8.))]
    assert operative_scales(static | dict(source_layout="packed", source_roles=roles)) == {"w13":2., "w2":8.}


def test_readonly_inventory_precedes_first_header_read(tmp_path):
    from prismaquant.pact_campaign_io import loader_inventory
    (tmp_path/"model.safetensors").write_bytes(b"malformed writable weights")
    (tmp_path/"config.json").write_text("{}")
    with pytest.raises(ValueError, match="read-only mount"):
        loader_inventory(tmp_path, readonly=True)


def test_native_loader_scopes_unplanned_replica_on_failure(tmp_path, monkeypatch):
    import prismaquant.pact_campaign_wire as producer
    from prismaquant import memory_management, streaming_model
    from prismaquant.pact_campaign_probe import native_teacher

    model = tmp_path / "model"
    model.mkdir()
    save_file({"head":torch.ones(1)}, model/"model.safetensors")
    write(model, "config.json", codec.encoded(dict(model_type="lfm2_moe", architectures=["Lfm2MoeForCausalLM"])))
    cgroup = tmp_path / "cgroup"
    (cgroup / "job").mkdir(parents=True)
    (cgroup / "job" / "memory.max").write_text(str(64 * 1024**3))
    membership = tmp_path / "proc-cgroup"
    membership.write_text("0::/job\n")
    real_guard = memory_management.CaptureMemoryGuard
    monkeypatch.setattr(memory_management, "CaptureMemoryGuard",
                        lambda dev, *a, **kw: real_guard(dev, *a, cgroup_root=cgroup, membership=membership, **kw))
    monkeypatch.setenv("PRISMAQUANT_NGRAM_DIR", "/unplanned-replica")
    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    monkeypatch.setattr(producer, "campaign_source", lambda *args, **_: {"files":{}})
    class LoadStopped(Exception):
        pass
    def observe(*args, **kwargs):
        assert "PRISMAQUANT_NGRAM_DIR" not in os.environ
        assert callable(kwargs["resource_check"])
        raise LoadStopped
    monkeypatch.setattr(streaming_model, "load_resident_source_model", observe)
    with pytest.raises(LoadStopped):
        native_teacher(dict(model=str(model),shared_files={}), {}, tmp_path, tmp_path / "out", device="cpu")
    assert os.environ["PRISMAQUANT_NGRAM_DIR"] == "/unplanned-replica"


@pytest.mark.parametrize("change", ["omit", "coordinates", "rank", "launch", "receipt", "gate", "manifest", "count"])
def test_promotion_checks_the_measured_workload_even_with_kl_dispatches(change):
    ops = [{"dense":"op"}, {"dense":"rank1/op"}]
    expected = {"p":dict(coordinates=dict(windows=[1,0],context_length=2),
                         ranks=[{op["dense"]:["symbol","decoder","contract","chip"]} for op in ops])}
    dispatch = dict(gate_ids_sha256="g",manifest_sha256="m",frames_sha256="f",phases=deepcopy(expected))
    arm = dict(manifest={"sha256":"m"},workload_dispatch=dispatch)
    receipt = dict(native_dispatches=6, workload_dispatch_sha256=codec.sha256(dispatch))
    verify_workload_dispatch(receipt, arm, "g", expected, ops, 2, frames_sha256="f")
    sample = dispatch["phases"]["p"]
    dispatch.update({"omit": {"phases": {}}, "gate": {"gate_ids_sha256": "h"},
                     "manifest": {"manifest_sha256": "n"}}.get(change, {}))
    if change == "coordinates":
        sample["coordinates"]["windows"].reverse()
    elif change == "rank":
        sample["ranks"].reverse()
    elif change == "launch":
        sample["ranks"][1]["rank1/op"][0] = "other"
    receipt.update(native_dispatches=4 if change == "count" else 6,
                   workload_dispatch_sha256="wrong" if change == "receipt" else codec.sha256(dispatch))
    with pytest.raises(ValueError,match="workload coverage"):
        verify_workload_dispatch(receipt, arm, "g", expected, ops, 2, frames_sha256="f")


def test_mixed_b2_uses_only_the_static_candidate_maximum():
    from prismaquant.joint_served_activation import FORMAT_MAXIMA_KEY
    from tests.priced_model_screen import bind_priced_model_screen

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(16, 16, bias=False)
            self.proj.weight = torch.nn.Parameter(torch.eye(16), requires_grad=False)

        def forward(self, input_ids, use_cache):
            x = 4 * torch.nn.functional.one_hot(input_ids, 16) + torch.arange(16) / 17
            return SimpleNamespace(logits=self.proj(x))

    bind_priced_model_screen()
    model = Teacher()
    bf16 = "TESSERA_BF16_K1_R1024"
    dynamic = "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2"
    static = "TESSERA_E2M1_K2_R896"

    def prices(formats, maxima, structures=None):
        return measure_full_model(model, torch.tensor([[0, 1], [2, 3]]), {"proj": model.proj}, None, None,
                          {("proj", fmt): model.proj.weight for fmt in formats}, formats, maxima, 2, 5774,
                          structures=structures)[0]

    reference = prices([dynamic], {})
    mixed = prices([bf16, dynamic, static], {"proj": 2.})
    assert mixed["proj", bf16] == 0.
    assert mixed["proj", dynamic] == reference["proj", dynamic] > 0.
    assert mixed["proj", static] > 0.
    other = "TESSERA_E2M1_K2_R768"
    maxima = {FORMAT_MAXIMA_KEY: {static: {"proj": 2.}, other: {"proj": 5.}}}
    scoped = prices([static, other], maxima)
    assert scoped == prices([static], {"proj": 2.}) | prices([other], {"proj": 5.})
    assert scoped["proj", static] != scoped["proj", other]
    full = FP4 + "_R1024"
    t2 = "@e2m1_group16_ue4m3_dynamic_t2"
    for structure in ("dense", "routed_moe"):
        costs = prices([static, full, static + t2, full + t2], {"proj": 2.}, {"proj": structure})
        assert costs["proj", full] == costs["proj", static] > 0
        assert costs["proj", full + t2] == costs["proj", static + t2] > 0
        assert costs["proj", static] != costs["proj", static + t2]
        for fmt in (static, static + t2):
            assert costs["proj", fmt] == prices([fmt], {"proj": 2.}, {"proj": structure})["proj", fmt]


def test_b2_row_tiles_share_activation_matmuls(monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode
    from prismaquant import pact_campaign_probe as probe, perturbed_x_cache
    from prismaquant.format_registry import get_format
    from tests.priced_model_screen import bind_priced_model_screen

    bind_priced_model_screen()
    formats = [BF + "_R1024", FP8 + "_R1024@e4m3_per_row_unfloored_t2",
               FP8 + "_R1088@e4m3_per_row_unfloored_t2", FP4 + "_R896@e2m1_group16_ue4m3_dynamic_t2",
               STATIC_NVFP4]
    generator = torch.Generator().manual_seed(51)
    x = torch.randn(4, 16, generator=generator).bfloat16()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        proj = torch.nn.Linear(16, 11, bias=False, dtype=torch.bfloat16).requires_grad_(False)
    renders = {("p", fmt): torch.randn(11, 16, generator=generator).bfloat16() for fmt in formats}
    g = torch.randn(4, 11, generator=generator).bfloat16()
    def teacher(input_ids, **_):
        return SimpleNamespace(logits=proj(x[input_ids]))
    monkeypatch.setattr("prismaquant.kl_fisher.fisher_probe_logit_gradients",
                        lambda logits, *, seeds, **kw: (g.reshape(logits.shape).clone() for _ in seeds))
    maxima = {"p": 1.5}
    qdq = perturbed_x_cache._activation_qdq
    reference = {}
    for fmt in formats:
        spec, rendered = get_format(fmt), renders["p", fmt].float()
        delta = (rendered - proj.weight.float()).bfloat16().float()
        dx = qdq(x, spec, maxima if spec.static_activation_contract else {}, "p", fp32=True).float() - x.float()
        gw, ga = g.float().T @ x.float(), g.float().T @ dx
        reference["p", fmt] = float(((gw * delta).sum() + (ga * rendered).sum()).double().square() / 2)

    calls = Mock(wraps=qdq)
    monkeypatch.setattr(perturbed_x_cache, "_activation_qdq", calls)
    args = (teacher, torch.arange(4).reshape(1, 4), {"p": proj}, None, None, renders, formats, maxima, 1, 21)
    assert measure_full_model(*args)[0] == reference
    calls.reset_mock()
    monkeypatch.setattr(probe, "STAGE1_TILE_ELEMENTS", 48)
    matmuls = []
    class Matmuls(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.mm.default and args[1].shape == (4, 16):
                matmuls.append(args[0].shape[0])
            return func(*args, **(kwargs or {}))
    with Matmuls():
        values, counts = measure_full_model(*args)
    assert values == pytest.approx(reference, rel=1e-5) and counts == {"p": 1}
    assert [call.args[1].name for call in calls.call_args_list] == [formats[i] for i in (1, 3, 4)]
    assert Counter(matmuls) == {3: 12, 2: 4}  # One W and three distinct A products per tile.


def test_b2_logit_cotangents_equal_autograd_of_each_probe_scalar():
    from prismaquant.kl_fisher import fisher_probe_scalar

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5925)
        head = torch.nn.Linear(3, 5, bias=False).requires_grad_(False)
    ids = torch.tensor([[0, 1], [2, 0]])
    def teacher(input_ids, **_):
        return SimpleNamespace(logits=head(torch.nn.functional.one_hot(input_ids, 3).float()))

    windows = list(full_model_windows(teacher, ids, {"head": head}, [], 4, 7000))
    for row, [(names, x, _, g)] in enumerate(windows):
        logits = head(x).requires_grad_()
        expected = torch.stack([torch.autograd.grad(fisher_probe_scalar(
            logits, seed=seed, token_scope="all", distribution="rademacher", global_row_offset=row,
            token_count_override=ids.numel()), logits)[0] for seed in range(7000, 7004)])
        # The head's pullback is the identity, so a shared seed buffer would repeat one probe.
        assert names == ("head",) and torch.equal(g, expected.squeeze(1)) and not torch.equal(g[0], g[1])


def test_b2_source_dtype_delta_rounds_like_the_fp32_round_trip():
    finite = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    finite = finite[finite.isfinite()]  # Both signed zeros, subnormals and every exponent gap.
    generator = torch.Generator().manual_seed(5925)
    for _ in range(4):
        source = finite[torch.randperm(finite.numel(), generator=generator)]
        fused = torch.sub(finite, source, out=torch.empty(finite.shape))
        reference = (finite.float() - source.float()).to(torch.bfloat16).float()
        assert torch.equal(fused.view(torch.int32), reference.view(torch.int32))


@pytest.mark.parametrize("probes", [1, 3])
@pytest.mark.parametrize("tile", [None, 48, 16])
def test_b2_unit_scores_do_not_depend_on_wave_mates(monkeypatch, probes, tile):
    from torch.utils._python_dispatch import TorchDispatchMode
    from prismaquant import pact_campaign_probe as probe
    from tests.priced_model_screen import bind_priced_model_screen

    bind_priced_model_screen()
    if tile is not None:
        monkeypatch.setattr(probe, "STAGE1_TILE_ELEMENTS", tile)  # 16 also splits the probes.
    formats = [BF + "_R1024", FP8 + "_R1024@e4m3_per_row_unfloored_t2", FP8 + "_R1088@e4m3_per_row_unfloored_t2",
               FP4 + "_R896@e2m1_group16_ue4m3_dynamic_t2", STATIC_NVFP4]
    generator = torch.Generator().manual_seed(5925)
    x = torch.randn(12, 16, generator=generator).bfloat16()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5925)
        dense = {n: torch.nn.Linear(16, 11, bias=False, dtype=torch.bfloat16).requires_grad_(False) for n in "pq"}
    renders = {(n, f): torch.randn(11, 16, generator=generator).bfloat16() for n in dense for f in formats}
    def teacher(input_ids, **_):
        return SimpleNamespace(logits=sum(m(x[input_ids]) for m in dense.values()))

    def wave(menu):
        signatures = set()
        class Trace(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                signatures.add((func, tuple((a.dtype, tuple(a.shape), a.stride()) for a in args
                                            if isinstance(a, torch.Tensor))))
                return func(*args, **(kwargs or {}))
        with Trace():
            scores = measure_full_model(teacher, torch.arange(12).reshape(2, 6), dense, None, None,
                                {k: r for k, r in renders.items() if k[1] in menu}, menu,
                                {"p": 1.5, "q": 2.5}, probes, 21)[0]
        return scores, signatures

    wave(formats)  # Build one-time caches, such as a format's code table, before the traced waves.
    packed, packed_ops = wave(formats)
    alone = [wave([fmt]) for fmt in formats]
    assert packed == {k: v for scores, _ in alone for k, v in scores.items()}
    assert len(packed) == 10 and min(packed.values()) > 0
    for first, second in ((formats[:2], formats[2:]), (formats[::2], formats[1::2]), (formats[::-1], [])):
        assert packed == wave(first)[0] | (wave(second)[0] if second else {})
    # No operation in a packed wave has a shape that the formats alone lack.
    assert packed_ops == set().union(*(ops for _, ops in alone))


def test_b2_delta_tile_keeps_each_render_layout():
    from torch.utils._python_dispatch import TorchDispatchMode
    from prismaquant.pact_campaign_probe import _projection_scores

    generator = torch.Generator().manual_seed(5933)
    weight = torch.randn(11, 16, generator=generator).bfloat16()
    renders = {("p", f): torch.randn(16, 11, generator=generator).bfloat16().T for f in "wa"}  # Column-major.
    rows = torch.randn(5, 16, generator=generator).bfloat16().float()
    dx, g = torch.randn(5, 16, generator=generator), torch.randn(3, 5, 11, generator=generator)

    def products(score):
        layouts = []
        class Layouts(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is torch.ops.aten.mm.default:
                    layouts.append(args[1].stride())
                return func(*args, **(kwargs or {}))
        with Layouts():
            return score(), layouts

    def reference():  # The FP32 round trip at ab7348b7d8 keeps the render's layout.
        expected = {}
        for fmt in "wa":
            rendered = renders["p", fmt].float()
            dw = (rendered - weight.float()).to(weight.dtype).float()
            expected[fmt] = g.reshape(3, -1) @ (rows @ dw.T).reshape(-1)
            if fmt == "a":
                expected[fmt] = expected[fmt] + g.reshape(3, -1) @ (dx @ rendered.T).reshape(-1)
        return expected

    scores, layouts = products(lambda: _projection_scores("p", weight, g, rows, rows, renders,
                                                          {None: (None, ["w"]), "k": (None, ["a"])}, {},
                                                          deltas={"k": dx}))
    expected, reference_layouts = products(reference)
    assert layouts == reference_layouts == [(11, 1)] * 3
    assert all(torch.equal(scores[fmt], expected[fmt]) for fmt in "wa")


def test_b2_shares_only_identical_inputs_and_activation_scales(monkeypatch):
    from prismaquant import perturbed_x_cache
    from prismaquant.kl_fisher import fisher_probe_scalar
    from tests.priced_model_screen import bind_priced_model_screen

    bind_priced_model_screen()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5919)
        dense = {n: torch.nn.Linear(16, 16, bias=False).requires_grad_(False) for n in ("a", "b", "c")}
    ids = torch.tensor([[1, 2, 3]])
    x = torch.nn.functional.one_hot(ids, 16).float() + torch.arange(16) / 11
    dynamic = FP8 + "_R1024@e4m3_per_row_unfloored_t2"
    formats, maxima = (dynamic, STATIC_NVFP4), {"a": 2., "b": 2., "c": 5.}
    renders = {(n, f): mod.weight * 0.875 for n, mod in dense.items() for f in formats}
    def teacher(**_):
        return SimpleNamespace(logits=sum(mod(x) for mod in dense.values()))

    from prismaquant.format_registry import get_format
    qdq = perturbed_x_cache._activation_qdq
    logits = teacher().logits.requires_grad_()
    expected = {}
    for n, mod in dense.items():
        for fmt in formats:
            spec = get_format(fmt)
            dx = qdq(x, spec, maxima if spec.static_activation_contract else {}, n, fp32=True) - x
            perturbation = x @ (renders[n, fmt] - mod.weight).T + dx @ renders[n, fmt].T
            values = []
            for seed in range(9, 12):
                scalar = fisher_probe_scalar(logits, seed=seed, token_scope="all", distribution="rademacher",
                                             global_row_offset=0, token_count_override=ids.numel())
                grad, = torch.autograd.grad(scalar, logits)
                values.append((grad * perturbation).sum().item())
            expected[n, fmt] = sum(z * z for z in values) / 6
    calls = Mock(wraps=qdq)
    monkeypatch.setattr(perturbed_x_cache, "_activation_qdq", calls)
    scores, seen = measure_full_model(teacher, ids, dense, None, None, renders, formats, maxima, 3, 9)
    assert scores == pytest.approx(expected, rel=2e-5, abs=1e-12)
    assert seen == dict.fromkeys(dense, 1)
    assert [c.args[1].name for c in calls.call_args_list] == [dynamic, STATIC_NVFP4, STATIC_NVFP4]


def test_b2_tiles_reduce_weight_and_activation_separately_in_fp32(monkeypatch):
    from prismaquant import pact_campaign_probe as probe, perturbed_x_cache

    monkeypatch.setattr(probe, "STAGE1_TILE_ELEMENTS", 1)
    monkeypatch.setattr(perturbed_x_cache, "_activation_qdq", lambda x, *args, **kw: torch.zeros_like(x))
    rows = torch.ones(1, 1)
    grad = torch.tensor([[2**24, 1]], dtype=torch.float32)
    def score(source, rendered, key):
        return probe._projection_scores("p", torch.tensor(source).float().view(2, 1), grad, rows, rows,
            {("p", "fmt"): torch.tensor(rendered).float().view(2, 1)},
            {key: (SimpleNamespace(static_activation_contract=None), ["fmt"])}, {})["fmt"]
    weight = score([0, 0], [1, 1], None)
    assert weight.dtype == torch.float32 and weight.item() == 2**24
    # W rounds to 2**24. A is -2**24. Combining W+A within each tile would leave 1.
    assert score([0, -1], [1, 0], "dynamic").item() == 0


@pytest.mark.parametrize("case", ["static-unavailable", "static-registered", "dynamic"])
def test_stage1_binds_registered_quantizer_before_calibration(tmp_path, monkeypatch, case):
    from prismaquant import nvfp4_activation_contract as owner
    from prismaquant import pact_campaign_probe as probe

    static = "TESSERA_E2M1_K2_R1024"
    dynamic = static + "@e2m1_group16_ue4m3_dynamic_t2"
    fmt = dynamic if case == "dynamic" else static
    block = dict(module="q", members=["q"], candidate_formats=[["choice", fmt]])
    topo = write(tmp_path, "topo", codec.encoded(dict(blocks=[block])))
    plan = write(tmp_path, "plan", codec.encoded(dict(stacks={}, fixed_members={}, topology_sha256=topo["sha256"])))
    spec = dict(block="q", start=0, end=1, plan_inputs=plan, topology=topo, fit_ids={"path":"ids"})
    role = dict(identity={}, blob_sha256="a"*64, source_wire_sha256="a"*64, blob_bytes=1)
    spec["wire_shard"] = write(tmp_path, "wire", codec.encoded(dict(inputs=spec, catalog={fmt: {"q": role}})))
    calls = []
    def register(*, require, context):
        assert require
        calls.append(context)
        if case == "static-unavailable":
            raise owner.ServedQuantizerUnboundError("operator unavailable")
        return owner.ServedQuantizerIdentity(backend=owner.SERVED_QUANTIZER_BACKEND_REGISTERED_OP)

    class CalibrationOpened(Exception):
        pass

    def open_ids(*args):
        raise CalibrationOpened()

    monkeypatch.setattr(owner, "bind_served_quantizer_identity", register)
    monkeypatch.setattr(probe, "read_tensors", open_ids)
    with pytest.raises(owner.ServedQuantizerUnboundError if case == "static-unavailable" else CalibrationOpened):
        probe.stage1(spec, tmp_path, tmp_path)
    assert len(calls) == int(case != "dynamic")


def registered_quantizer():
    from prismaquant import nvfp4_activation_contract as owner
    from prismaquant.container_runtime_identity import image_content_sha256
    image_digest = image_content_sha256({"Os": "linux", "Architecture": "arm64", "Config": {},
                                         "RootFS": {"Type": "layers", "Layers": ["sha256:" + "c" * 64]}})
    return owner.ServedQuantizerIdentity(
        backend=owner.SERVED_QUANTIZER_BACKEND_REGISTERED_OP, op=owner.SERVED_QUANTIZER_OP,
        platform="gb10", torch="2.14", torch_git="1" * 40, vllm="test",
        image_content_sha256=image_digest, dequant_kernel=owner.SERVED_QUANTIZER_DEQUANT_KERNEL).as_record()


def test_static_cost_shards_require_one_registered_build(tmp_path):
    from prismaquant import nvfp4_activation_contract as owner
    static = "TESSERA_E2M1_K2_R896"
    dynamic = "TESSERA_E2M1_K2_R896@e2m1_group16_ue4m3_dynamic_t2"
    registered = registered_quantizer()
    receipt = SimpleNamespace(scope=SimpleNamespace(profile_sha256="a"*64, checkpoint_sha256="b"*64,
        routing_trace_sha256=None), evidence={"fit_ids":SimpleNamespace(sha256="d"*64)})

    def shard(label, fmt, record):
        doc = dict(plan_inputs_sha256="a"*64, weights_sha256="b"*64, routing_traces_sha256=None,
                   fit_ids_sha256="d"*64, total_seqs=2, k_probes=1, seed_base=42, seq_len=2,
                   token_scope="all", gate_estimator="swiglu_finite_delta_v1", probe_distribution="rademacher", temperature=1.,
                   components=["W","A","WA"], per_unit={label:{fmt:{"b2":2.}}}, served_quantizer=record)
        return write(tmp_path, label, codec.encoded(doc))

    inputs = [shard("attention", static, registered), shard("gate", dynamic, None)]
    costs = cost_table({"sensitivity":inputs}, tmp_path, receipt)
    assert costs["attention"][static]["b2"] == costs["gate"][dynamic]["b2"] == 2.
    for label, record, prior, refusal in (
        ("absent", None, inputs, "registered served quantizer"),
        ("screen", dict(registered, backend=owner.SERVED_QUANTIZER_BACKEND_MODEL), inputs, "registered served quantizer"),
        ("other_image", dict(registered, image_content_sha256="e"*64), inputs, "different served quantizers"),
        ("missing_kernel", {k: v for k, v in registered.items() if k != "dequant_kernel"}, [], "kernel"),
        ("other_kernel", dict(registered, dequant_kernel="a different kernel"), [], "kernel"),
        *((f"digest-{i}", dict(registered, image_content_sha256=value), [], "image_content_sha256")
          for i, value in enumerate(("not-a-digest", " ", "g"*64))),
    ):
        with pytest.raises(ValueError, match=refusal):
            cost_table({"sensitivity": prior + [shard(label, static, record)]}, tmp_path, receipt)


def test_served_manifest_outlives_the_container_path(tmp_path):
    from tools.pact_runtime_measure import measurement_manifest
    from prismaquant.pact_campaign_io import pinned_bytes
    raw = b'{ "modules": {} }\n'
    ref = write(tmp_path/"checkpoint", "tessera_serving_manifest.json", raw)
    with pytest.raises(ValueError, match="SHA-256"):
        measurement_manifest(tmp_path/"checkpoint", "0"*64, tmp_path/"wrong")
    manifest, archived = measurement_manifest(tmp_path/"checkpoint", ref["sha256"], tmp_path/"arm")
    (tmp_path/"checkpoint"/ref["path"]).unlink()
    assert archived == ref and manifest == {"modules": {}}
    assert pinned_bytes(tmp_path/"arm", archived) == raw


@pytest.mark.parametrize("keyword", [False, True])
def test_moe_capture_and_isolation_preserve_bound_arguments(keyword):
    owner, shared = object(), object()
    ids, weights = torch.tensor([[1, 0]]), torch.tensor([[.75, .25]])
    x, shared_input = torch.tensor([1.]), torch.tensor([2.])
    probe = LiveProbe.__new__(LiveProbe)
    probe.torch, probe.mode, probe.stop_after = torch, "capture", None
    probe.cut, probe.hidden = False, None
    probe.inputs, probe.outputs, probe.handles = {}, {}, {}
    probe.routes = {"moe": (ids, weights)}

    def apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        assert layer is owner and shared_experts is shared
        return x + (topk_ids * topk_weights).sum() + shared_experts_input

    run = probe.wrap("moe", owner, apply)
    args = dict(topk_weights=1 - weights, topk_ids=1 - ids, shared_experts=shared, shared_experts_input=shared_input)
    result = run(owner, x, **args) if keyword else run(owner, x, *args.values())
    assert result.item() == 3.75
    shared_input.zero_()
    x.zero_()
    method, saved, kwargs = probe.inputs["moe"]
    assert torch.equal(method(*saved, **kwargs), result)


def test_physical_checkpoint_scales_match_dense_and_routed_groups(tmp_path):
    from tools.pact_runtime_scales import checkpoint_scales
    from tessera.serving_parts import wire_input_scale_key

    static = "e2m1_group16_ue4m3_static"
    roles = [dict(wire=name+".wire", group=g, input_global_scale=v) for name, g, v in
             (("gate", "w13", 4.), ("up", "w13", 2.), ("down", "w2", 8.))]
    modules = dict(dense=dict(source_module="qkv",contract=static,input_global_scale=2.),
                   moe=dict(contract=static,source_layout="packed",source_roles=roles))
    source = {"qkv.wire_bytes":2., **{r["wire"]:r["input_global_scale"] for r in roles}}
    for changed in (None, *source):
        tensors = {wire_input_scale_key(w):torch.tensor([1. if w == changed else v]) for w,v in source.items()}
        path = tmp_path / (str(changed) + ".safetensors")
        save_file(tensors, path)
        mapping = dict.fromkeys(tensors, path.name)
        with nullcontext() if changed is None else pytest.raises(ValueError, match="physical activation scales"):
            assert checkpoint_scales(tmp_path, mapping, modules) == {"dense":{"dense":2.}, "moe":{"w13":2., "w2":8.}}


def test_restricted_entry_points_require_spark_even_with_private_uts(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_io as io
    from prismaquant.pact_campaign_control import fill_control, served_weight_digest
    host_file = tmp_path/"host"
    monkeypatch.setattr(io, "SPARK_HOST_FILE", host_file)
    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    monkeypatch.setattr("socket.gethostname", lambda: "oci-7909")
    for host in (None, "dl380g10", "sparklina"):
        if host:
            host_file.write_text(host + "\n")
        if host == "sparklina":
            io.require_spark_host()
            continue
        for function, args in ((select, ({"fill_control":{}},tmp_path,tmp_path)),
                               (fill_control, ({},tmp_path,tmp_path,"selected",{})), (served_weight_digest, (tmp_path,))):
            with pytest.raises(ValueError, match="#5489"):
                function(*args)


@pytest.mark.parametrize(("historical", "stamped", "scenario"), [
    (False, False, "body"), (True, False, "body"), (False, True, "body"), (False, False, "head"),
    (False, True, "dense"), (False, True, "routed_moe"), (False, False, "static_head"),
    (False, False, "pinned_plan"), (False, False, "unpinned_plan"), (False, False, "absent_architecture"),
    (False, False, "price_image"), (False, True, "upgraded"),
    (False, False, "mixed_architecture"), (False, False, "partial_architecture"),
    (False, True, "streamed_scope"), (False, True, "different_tp"), (False, True, "different_ep"),
    (False, True, "dense_structure"), (False, True, "routed_structure"), (False, True, "rung_structure"),
    (False, True, "mislabeled_rung"),
    (False, True, "target_decode"), (False, True, "target_prefill"), (False, True, "hessian"), (False, True, "sidecars"),
])
def test_campaign_uniform_control_binds_its_measured_population(tmp_path, monkeypatch, historical, stamped, scenario, put):
    import json
    from safetensors.torch import save

    from prismaquant import pact_campaign_io, pact_campaign_select as selection
    from prismaquant.pact_campaign_gold import served_arm
    receipt = receipt_fixture(tmp_path)
    scope = receipt["scope"]
    static = scenario == "static_head"
    head = scenario in ("head", "static_head")
    stale = scenario in ("dense", "routed_moe")
    wrong_structure = scenario.endswith("_structure")
    routed = scenario in ("target_prefill", "routed_structure", "mislabeled_rung")
    foreign_target = scenario.startswith("target_")
    family, route, activation, pair = (FP8, "TESSERA_FP8", "fp8_per_token_dynamic", REFUSED_DENSE_FP8) if head else (
        BF, "TESSERA_BF16", "bf16_unquantized", BF16_LAUNCH)
    if routed:  # The census image serves routed BF16, not routed E4M3.
        pair = ("tessera.routed_fused.FusedRoutedWindowMoE.__call__", "native_routed_window_classes_bf16")
        scope.update(structure="routed_moe", routing_trace_sha256="b"*64, routing_histogram={"0": 1})
    if scenario == "rung_structure":
        family, route, activation = FP8, "TESSERA_FP8", "e4m3_per_row_unfloored_t2"
        pair = ("tessera::fused_window_dense_t2", "native_fused_window_dense_e4m3mma_t2")
        scope["tessera_e4m3_decode_once"] = "unset"
    rung = {"rung_structure": 1088, "mislabeled_rung": 1152}.get(scenario, 1024)
    rows, cols, wire_bytes = 8, 8, 8
    if static:
        from prismaquant.pact_campaign_offload import export_arm

        root = tmp_path / "physical"
        inputs = cached_head_input(root, monkeypatch, arch="Lfm2MoeForCausalLM", model_type="lfm2_moe",
                                   image=LFM_IMAGE, formats=(STATIC_NVFP4,))
        inputs["assignment"] = write(root, "assignment.json", codec.encoded({"lm_head": STATIC_NVFP4}))
        export_plan(inputs, root, root)
        export_arm(inputs, root, root)
        checkpoint = root / "checkpoint"
        physical = campaign_json((checkpoint / "tessera_serving_manifest.json").read_bytes())
        physical_head, = physical["modules"].values()
        family, route, activation = "TESSERA_E2M1_K2", "TESSERA_NVFP4", "e2m1_group16_ue4m3_static"
        pair = ("tessera.routed_fused_e2m1.dense_forward_quantized", "native_fused_window_dense_e2m1")
        rows, cols, rung, wire_bytes = 64, 256, 896, physical_head["container_bytes"]
    params = rows * cols
    bpp = 8 * wire_bytes / params
    op_rung = 1024 if scenario == "mislabeled_rung" else rung
    assignment = {"q": f"{family}_R{rung}" + ("@" + activation if activation.endswith("_t2") else "")}
    operator = assignment["q"] + "/q"
    scope["phases"] = {"generation": dict(M=1, batch_size=1, context_length=1),
                      "prompt": dict(M=18, batch_size=1, context_length=18)}
    if foreign_target or wrong_structure or scenario == "mislabeled_rung":
        scope["phases"].pop("generation" if routed or rung == 1088 else "prompt")
        scope["fixed_launches"] = dict.fromkeys(scope["phases"], [])
    if scenario == "streamed_scope":
        scope["tessera_serve_mode"] = "streamed"
    scope["operators"] = {operator: op_row(family, "q", ["q"], [op_rung]) | dict(
        structure=scope["structure"], activation_contract=activation, role_rows=[rows], columns=cols,
        launches=dict.fromkeys(scope["phases"], pair))}
    if static:
        scope["operators"][operator]["quantizer"] = activation
    stale_mod = "e" if scenario == "routed_moe" else "q"
    stale_key = f"{FP4}_R896/{stale_mod}"
    if stale:
        stale_pair = (
            ("tessera.routed_fused_e2m1.dense_forward_quantized", "native_fused_window_dense_e2m1")
            if scenario == "dense"
            else ("tessera.routed_fused_e2m1.FusedRoutedE2M1MoE.__call__", "native_routed_fused_window_e2m1")
        )
        scope["operators"][stale_key] = op_row(FP4, stale_mod, [stale_mod], [896]) | {
            "structure": scenario, "activation_contract": "e2m1_group16_ue4m3_static",
            "launches": dict.fromkeys(scope["phases"], stale_pair)}
        if scenario == "routed_moe":
            scope.update(structure=scenario, routing_trace_sha256="b"*64, routing_histogram={"0": 1})
    coordinates = {p: {"windows": [0], "context_length": shape["M"]} for p, shape in scope["phases"].items()}
    topology = put("topology", {"blocks": [{"module": "q", "members": ["q"]}], "fixed_wire_manifest": {}})
    tensor = "lm_head.weight" if head else "q.weight"
    native = tensor.removesuffix(".weight")
    plan_doc = {"topology_sha256": topology["sha256"], "source_keys": {"q": tensor},
                "producer_modules": {"q": native}, "runtime_modules": {"q": "language_model.lm_head" if head and not static else native},
                "fixed_members": {}, "expert_units": {}, "rank_shapes": {},
                "output_head_tensor": tensor if head else None,
                "tensor_parallel": 2 if scenario == "different_tp" else 1}
    if scenario == "different_ep":  # TP1/EP2 against a one-owner Stage 2 world
        plan_doc["expert_parallel"] = 2
    foreign_plan = scenario in ("pinned_plan", "unpinned_plan", "absent_architecture")
    if scenario != "absent_architecture":
        plan_doc["architectures"] = ["Lfm2MoeForCausalLM" if static else QWEN4_ARCH if foreign_plan or stamped else GLM_ARCH]
    if scenario == "mixed_architecture":
        plan_doc["architectures"].insert(0, QWEN4_ARCH)
    if scenario == "partial_architecture":
        plan_doc["architectures"].insert(0, "Qwen3_5ForConditionalGeneration")
    if scenario in ("pinned_plan", "upgraded"):
        plan_doc["environment"] = {"serving": {"image": QWEN4_PLAN_IMAGE}}
    code = QWEN4_CODE
    side = NO_SIDECARS
    if scenario == "sidecars":
        plan_doc.update(sidecar_plan(monkeypatch))
        side = sidecar_wires()
    plan = put("plan", plan_doc)
    protocol = put("protocol", {"gate_phases": coordinates})
    gate = write(tmp_path, "gate", save({"input_ids": torch.tensor([[1]*18, [2]*18])}))
    scope.update(profile_sha256=plan["sha256"], protocol_sha256=protocol["sha256"])
    snapshot = installed_runtime_snapshot()
    legacy_commit = snapshot.require_exact_pin().commit
    image = LFM_IMAGE if static else QWEN4_IMAGE if stamped else GLM_IMAGE
    contract = write(tmp_path/legacy_commit/"src/tessera/serving", "runtime_contract.json", snapshot.raw)
    contract["path"] = f"{legacy_commit}/src/tessera/serving/runtime_contract.json"
    scope.update(runtime_image_digest=image.split("@")[1], contract_sha256=snapshot.sha256, tessera_commit=legacy_commit)
    if stamped:
        scope.update(code)
    receipt["evidence"].update(protocol=protocol, gate_ids=gate)
    digest = ComminglingScope.parse(scope).digest()
    runtime = dict(tp=1, image_digest=scope["runtime_image_digest"], execution_mode="eager", flags={},
                   tessera_commit=scope["tessera_commit"], decode_once=scope["tessera_e4m3_decode_once"],
                   contract_sha256=scope["contract_sha256"])
    if stamped:
        runtime.update(code)
    teacher_index = put("teacher_logits", dict(scope_digest=digest, gate_ids_sha256=gate["sha256"],
        model_sha256=scope["checkpoint_sha256"], stored_dtype="float64", shape=[2, 17, 3], vocab_size=3,
        windows=[dict(path="window.npy", sha256="a"*64, shape=[17, 3], dtype="float64", byte_count=536)] * 2))
    metrics = dict(eval_window_count=2, teacher_logits_sha256=teacher_index["sha256"], gate_ids_sha256=gate["sha256"],
                   nll_per_sample=[0., 0.], ppl=1.)
    common = dict(verdict="pass", runtime=runtime, stage2_scope_digest=digest)
    # Selection reads the pinned teacher_logits.json beside the teacher arm and checks the two together.
    teacher = put("teacher", common | dict(kind="teacher", model_sha256=scope["checkpoint_sha256"],
                  metrics=metrics, teacher_logits=teacher_index))
    info = physical_head if static else dict(family=route, activation_contract=activation,
        roles=[dict(q256=rung, rows=rows, cols=cols, tensor=tensor)])
    if routed != wrong_structure:
        info["source_layout"] = "expert_fixture"
    manifest_doc = physical if static else {"modules": {plan_doc["runtime_modules"]["q"]: info} | side.modules}
    hessian = {"supplied": False} if scenario == "hessian" else None
    if hessian:
        manifest_doc["tessera_hessian"] = hessian
    manifest = put("manifest", manifest_doc)
    frame = dict(roles_sha256=codec.sha256(info["roles"]), operative_scales={"dense": 2.5} if static else None)
    identity = (["dense"] if head else []) + [*pair, activation, "sm_121"]
    phases = {p: {"coordinates": coords,
                  "ranks": [{operator: identity}]}
              for p, coords in coordinates.items()}
    dispatch = dict(gate_ids_sha256=gate["sha256"], manifest_sha256=manifest["sha256"], phases=phases)
    if not historical:
        dispatch["frames_sha256"] = codec.sha256({"q": frame} | side.identities)
    if head:
        chunks = [dict(fallback_dispatches=0, records={"q": dict(kind="dense", symbol=pair[0], decoder=pair[1],
                   contract=activation, platform="sm_121", policy=route + ":resident", state="served", reason=None,
                   shape=f"M{m}:N{rows}:K{cols}")}) for m in (16, 1, 1)]
        dispatch["kl_head"] = [[dict(rank=0, dispatch=chunks)]] * 2
    if head and not static:
        v80 = tmp_path / "installed-v80.json"
        v80.write_bytes(codec.encoded(campaign_json(snapshot.raw) | {"contract_version": 80}))
        monkeypatch.setattr("prismaquant.tessera_runtime_contract.contract_path", lambda: v80)
        assert installed_runtime_snapshot().sha256 != snapshot.sha256
    shared = {}
    wire_digests = {"q":"c"*64} | side.digests
    if static:
        from prismaquant.pact_checkpoint_files import alphabet_record, wire_census
        from prismaquant.pact_campaign_plan import deployed
        from prismaquant.pact_campaign_prices import _capture_alphabets

        modules, _ = deployed(plan_doc, read_pin(tmp_path, topology), physical)
        census = wire_census(checkpoint, modules, physical, campaign_json((root / "export_binding.json").read_bytes()))
        _capture_alphabets(census, physical, modules, shared)
        wire_digests = census["wire_digests"]
    artifact = dict(manifest=manifest, container_bytes={"q":wire_bytes} | side.bytes, wire_bytes=wire_bytes, quantizable_params=params,
                    payload_bpp=bpp, assignment_sha256=codec.sha256(assignment), wire_digests=wire_digests,
                    exported_wire_sha256=codec.sha256(wire_digests), workload_dispatch=dispatch)
    if static:
        artifact.update(alphabet_record(physical))
    resident = put("resident", dict(resident_bytes=8, resident_delta_bytes=0,
                                    backings=[dict(rank=0, backing="q", byte_count=8)]))
    control = common | dict(kind="uniform", arm_name="control", artifact=artifact,
              assignment=put("assignment", assignment), native_dispatches=len(phases) + 2 + 6*head, fallback_dispatches=0,
              unmatched_or_missing_native_dispatches=0, resident_bytes=8, resident_delta_bytes=0, resident=resident,
              metrics=metrics | dict(nll_per_sample=[0.,0.], kl_per_sample=[0.,0.], kl_mean=0., kl_stderr=0.,
                                     kl_p95=0., kl_p99=0., kl_max=0., kl_tail_domain="sequence", ppl=1.))
    schedule = put("schedule", {})
    receipt_ref = put("receipt", receipt)
    priced = dict(scope_digest=digest, schedule=schedule, input_directory=str(tmp_path),
                 inputs={"receipt": receipt_ref, "plan_inputs": plan, "topology": topology,
                         "image": image, "runtime_contract": contract},
                 members={"q":["q"]}, fixed_frames={}, quantizable_params=params,
                 frames={} if historical else {operator: frame} | side.prices,
                 uniform_endpoints={"uniform": {"format_by_block": assignment, "wire_bytes": wire_bytes, "resident_by_rank": [8]}},
                 cell_launch_agreement={key: {p: {"agreement": {"agrees": True}, "problems": [], "platform": "sm_121"}
                                              for p in phases} for key in scope["operators"]})
    priced.update(shared)
    prices = put("prices", priced)
    spec = dict(scope=put("scope", scope), prices=prices, arms=[put("control", control)], teacher=teacher,
                frontier_summary=put("solved", dict(inputs={"schedule":schedule})), mode="best-kl")
    output = tmp_path / "selection"
    refusal = {"pinned_plan": "serving image differs from the campaign plan",
               "price_image": "serving image differs from prices",
               "absent_architecture": "requires a non-empty architectures list",
               "unpinned_plan": "serving image differs from the construction census",
               "mixed_architecture": "serving image differs from the construction census",
               "partial_architecture": "serving image differs from the construction census",
               "streamed_scope": "requires a resident Stage 2 scope",
               "different_tp": "parallel degrees differ from the Stage 2 world",
               "different_ep": "parallel degrees differ from the Stage 2 world",
               "mislabeled_rung": "workload candidate differs"}.get(scenario)
    if refusal or stale or wrong_structure:
        refusal = refusal or ("workload structure differs" if wrong_structure else "unqualified workload launch")
        gold_spec = dict(kind="uniform", image=QWEN4_PLAN_IMAGE if scenario == "price_image" else image, prices=prices,
                         gate_ids=gate, receipt=receipt_ref,
                         source_files=put("source_files", {"model.safetensors": scope["checkpoint_sha256"]}),
                         teacher_logits=teacher_index)
        gold_output = tmp_path / "gold-output"
        with pytest.raises(ValueError, match=refusal):
            served_arm(gold_spec, tmp_path, gold_output, plan_doc,
                       {"q": info | {"source_roles": info["roles"], "format": assignment["q"], "contract": activation}},
                       assignment, runtime, None, None, [{"q": operator}], manifest, ComminglingScope.parse(scope),
                       {}, contract_raw=snapshot.raw)
        if scenario == "price_image":  # select reads its image from the prices, so only Stage 4 can name another one
            return
        bound = put("stale-control", control | {"workload_dispatch_sha256": codec.sha256(dispatch)})
        with pytest.raises(ValueError, match=refusal):
            selection.select(spec | {"arms": [bound]}, tmp_path, output)
        assert not (gold_output / "arm.json").exists() and not (output / "selected_layer_config.json").exists()
        return
    if stamped:
        for i, fields in enumerate(({"fit_trace_sha256": "f"*64}, {"fit_trace_sha256": "f"*64, "gate_trace_sha256": "a"*64})):
            teacher_doc = read_pin(tmp_path, teacher)
            forged = put(f"forged-teacher-{i}", teacher_doc | {"metrics": teacher_doc["metrics"] | fields})
            forged_arm = put(f"forged-arm-{i}", control | {"metrics": control["metrics"] | fields})
            with pytest.raises(ValueError, match="teacher differs from the selected traces"):
                selection.select(spec | {"teacher": forged, "arms": [forged_arm]}, tmp_path, output)
            with pytest.raises(ValueError, match="runtime, dispatch"):
                selection.select(spec | {"arms": [forged_arm]}, tmp_path, output)
    if stamped:
        for i, (field, replacement) in enumerate((("serving_source_sha256", None), ("serving_source_sha256", "0"*64),
                                                 ("tessera_commit", "0"*40), ("contract_sha256", "0"*64))):
            wrong_scope = scope | {field: replacement}
            wrong_prices = priced | {"scope_digest": ComminglingScope.parse(wrong_scope).digest()}
            refusal = "runtime contract differs" if field == "contract_sha256" else "serving code differs"
            with pytest.raises(ValueError, match=refusal):
                selection.select(spec | {"scope": put(f"wrong-scope-{i}", wrong_scope),
                                         "prices": put(f"wrong-prices-{i}", wrong_prices)}, tmp_path, output)
        wrong_inputs = priced["inputs"] | {"image": "unrelated.example/image@" + scope["runtime_image_digest"]}
        with pytest.raises(ValueError, match="no qualified Tessera cell"):
            selection.select(spec | {"prices": put("wrong-prices", priced | {"inputs": wrong_inputs})}, tmp_path, output)
        assert not output.exists()
        wrong = put("wrong-code", control | {"runtime": runtime | {"serving_source_sha256": "0"*64}})
        with pytest.raises(ValueError, match="runtime, dispatch"):
            selection.select(spec | {"arms": [wrong]}, tmp_path, output)
    if not historical:
        with pytest.raises(ValueError, match="missing served workload coverage"):
            selection.select(spec, tmp_path, output)
    dispatch_sha = codec.sha256(dispatch)
    spec["arms"] = [put("bound-control", control | {"workload_dispatch_sha256": dispatch_sha})]
    target = dict(platform="sm_121", runtime_image=image, execution_mode="eager", residency="resident")
    export_scope = dict(target=target, by_unit={"q": target | {"structure": scope["structure"]}})
    served = dict(live_resident_bytes=[8], native_dispatches=control["native_dispatches"], workload_dispatch_sha256=dispatch_sha,
                  scope_digest=digest, assignment_sha256=artifact["assignment_sha256"])
    pact = control | dict(kind="pact", arm_name="pact", replay={"case": "fixture", "point_id": "point"},
                          tessera_serving_scope=export_scope, hessian=hessian)
    spec["arms"].append(put("pact", pact | {"promotion_receipt": put("served", served)}))
    frontier = put("frontier", dict(receipt_sha256=receipt_ref["sha256"], scope_digest=digest,
        phase_labels=list(phases), workload={"phases": [[shape["M"], 1] for shape in scope["phases"].values()]}))
    spec["frontier_summary"] = put("pact-solved", dict(inputs={"schedule": schedule}, cases={"fixture": {
        "points": {"point": {"proposal": control["assignment"]}}, "frontier": frontier}}))
    if foreign_target or hessian:
        wrong_target = target | {"runtime_image": GLM_IMAGE}
        wrong_scope = dict(target=wrong_target, by_unit={"q": wrong_target | {"structure": scope["structure"]}})
        export = {"tessera_serving_scope": wrong_scope if foreign_target else export_scope}
        wrong = pact | {"tessera_serving_scope": export["tessera_serving_scope"], "hessian": None}
        wrong["promotion_receipt"] = put("wrong-served", served | {"export_metadata_sha256": codec.sha256(export)})
        refusal = "serving scope differs from the verified workload" if foreign_target else "Hessian differs from the deployed manifest"
        with pytest.raises(ValueError, match=refusal):
            selection.select(spec | {"arms": [spec["arms"][0], put("wrong-pact", wrong)]}, tmp_path, output)
        assert not output.exists()
    if static:
        from prismaquant.pact_campaign_plan import deployed
        from tools.pact_runtime_scales import checkpoint_scales

        modules, _ = deployed(plan_doc, read_pin(tmp_path, topology), physical)
        mapping = campaign_json((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
        scales = checkpoint_scales(checkpoint, mapping, modules)
        assert scales == {"q": {"dense": 2.5}}
        wrong_prices = put("wrong-static-prices", priced | {
            "frames": {operator: frame | {"operative_scales": {"dense": 3.0}}}})
        gold = dict(image=image, prices=wrong_prices, gate_ids=gate, receipt=receipt_ref,
                    source_files=put("source_files", {"model.safetensors": scope["checkpoint_sha256"]}),
                    teacher_logits=teacher_index, frontier=frontier)
        for kind, arm in zip(("uniform", "pact"), spec["arms"], strict=True):
            with pytest.raises(ValueError, match="served roles or activation scales differ"):
                served_arm(gold | {"kind": kind}, tmp_path, output, plan_doc, modules, assignment, runtime,
                           None, None, [{"q": operator}], manifest, ComminglingScope.parse(scope), scales,
                           contract_raw=snapshot.raw)
            with pytest.raises(ValueError, match="served roles or activation scales differ"):
                selection.select(spec | {"prices": wrong_prices, "arms": [arm]}, tmp_path, output)
            assert not output.exists()
    if side.modules:
        from prismaquant.digests import bytes_sha256hex
        from prismaquant.pact_campaign_gold import payload_accounting
        from prismaquant.pact_campaign_plan import deployed

        # The sidecar frames are in neither wire_bytes nor quantizable_params. An arm on another basis is refused.
        assert payload_accounting(plan_doc, priced, artifact["container_bytes"]) == (wire_bytes, bpp)
        heavy = control | {"artifact": artifact | {"wire_bytes": wire_bytes + sum(side.bytes.values())},
                           "workload_dispatch_sha256": dispatch_sha}
        with pytest.raises(ValueError, match="resident or wire evidence differs"):
            selection.select(spec | {"arms": [put("heavy-control", heavy)]}, tmp_path, output)
        label, key = f"{SIDECAR_FORMATS[EMB]}/{EMB}", EMB + ".wire_bytes"
        modules, _ = deployed(plan_doc, read_pin(tmp_path, topology), manifest_doc)

        class Workload(Exception):
            """The served arm started its workload: each frame comparison that precedes the workload passed."""

        def workload(*args, **kwargs):
            raise Workload

        def checkpoint(name, frames):
            (tmp_path / name).mkdir()
            save_file(sidecar_tensors(frames), tmp_path / name / "model.safetensors")
            return str(tmp_path / name)

        gold = dict(kind="uniform", image=image, prices=prices, gate_ids=gate, receipt=receipt_ref,
                    checkpoint=checkpoint("served-sidecars", side.frames),
                    source_files=put("source_files", {"model.safetensors": scope["checkpoint_sha256"]}),
                    teacher_logits=teacher_index)

        def serve(**changed):
            served_arm(gold | changed, tmp_path, output, plan_doc, modules, assignment, runtime, None, workload,
                       [{"q": operator}], manifest, ComminglingScope.parse(scope), {}, contract_raw=snapshot.raw)

        def reprice(name, **changed):
            return put(name, priced | {"frames": priced["frames"] | {label: side.prices[label] | changed}})

        # The served sidecar frames agree with their Stage 2 prices, so the arm gets to its workload.
        with pytest.raises(Workload):
            serve()
        # P1-1: the embedding payload changes. Each blob size, the frame size and the role metadata stay the same.
        other = flipped(side.frames[EMB])
        assert len(other) == side.bytes[EMB] and other != side.frames[EMB]
        changed_digests = wire_digests | {key: bytes_sha256hex(other)}
        changed_arm = put("changed-sidecar-control", control | {"workload_dispatch_sha256": dispatch_sha, "artifact": artifact | dict(
            wire_digests=changed_digests, exported_wire_sha256=codec.sha256(changed_digests))})
        # A price that has a different container size or different roles for the sidecar frame is refused too.
        wrong_bytes = reprice("wrong-sidecar-bytes", container_bytes=side.bytes[EMB] + 1)
        wrong_roles = reprice("wrong-sidecar-roles", roles_sha256="0"*64)
        def outcome(call, **change):
            try:
                call(**change)
            except Workload:
                return "accepted"
            except Exception as refusal:
                return str(refusal)
            return "accepted"

        changed = checkpoint("changed-sidecars", side.frames | {EMB: other})
        outcomes = {
            "served arm, content": outcome(serve, checkpoint=changed),
            "served arm, container bytes": outcome(serve, prices=wrong_bytes),
            "served arm, roles": outcome(serve, prices=wrong_roles),
            "selection, content": outcome(lambda **c: selection.select(spec | c, tmp_path, output), arms=[changed_arm]),
            "selection, container bytes": outcome(lambda **c: selection.select(spec | c, tmp_path, output), prices=wrong_bytes),
            "selection, roles": outcome(lambda **c: selection.select(spec | c, tmp_path, output), prices=wrong_roles)}
        # Each case must be refused at the frame comparison. An accepted case, or another refusal, is a defect.
        assert {case: result for case, result in outcomes.items() if "from priced wires" not in result} == {}
        assert not output.exists()
    if not historical:
        # A plan-bound teacher ran before Stage 2. Selection binds its arm and its index to this scope, together.
        def early_logits(name, **changed):
            index = {k: v for k, v in read_pin(tmp_path, teacher_index).items() if k != "scope_digest"}
            return put(name, index | dict(plan_inputs_sha256=scope["profile_sha256"], runtime=runtime) | changed)

        def early_teacher(index, **changed):
            doc = {k: v for k, v in read_pin(tmp_path, teacher).items() if k != "stage2_scope_digest"}
            return doc | dict(plan_inputs_sha256=scope["profile_sha256"], teacher_logits=index,
                              metrics=metrics | {"teacher_logits_sha256": index["sha256"]}) | changed

        early_index = early_logits("early-logits")
        early = early_teacher(early_index)
        early_arms = [put(f"early-arm-{i}", doc | {"metrics": doc["metrics"] | {"teacher_logits_sha256": early_index["sha256"]}})
                      for i, doc in enumerate(read_pin(tmp_path, ref) for ref in spec["arms"])]
        built = runtime | {"built_extensions_sha256": "0"*64}  # The Stage 2 protocol names no bank.
        wrong_teachers = [early | wrong for wrong in (
            dict(plan_inputs_sha256="0"*64), dict(model_sha256="0"*64), dict(stage2_scope_digest=digest),
            dict(runtime=runtime | {"flags": {"x": "1"}}), dict(metrics=early["metrics"] | {"gate_ids_sha256": "0"*64}),
            dict(teacher_logits=teacher_index))]
        wrong_teachers += [early_teacher(early_logits("built-logits", runtime=built), runtime=built),
                           early_teacher(early_logits("foreign-logits", model_sha256="0"*64)),
                           early_teacher(early_logits("unbound-logits", plan_inputs_sha256="0"*64))]
        for i, wrong in enumerate(wrong_teachers):
            with pytest.raises(ValueError, match="teacher"):
                selection.select(spec | {"teacher": put(f"early-teacher-{i}", wrong), "arms": early_arms}, tmp_path, output)
        # An index whose bytes differ from the pinned digest is refused before any check reads it.
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            selection.select(spec | {"arms": early_arms, "teacher": put("swapped-teacher", early | {
                "teacher_logits": dict(early_index, sha256=teacher_index["sha256"])})}, tmp_path, output)
        assert not output.exists()
    replay = {"scope": spec["scope"], "select": {k: spec[k] for k in ("arms", "teacher", "mode")},
              "price": {"image": image, "runtime_contract": contract}}
    monkeypatch.setattr(pact_campaign_io, "recorded_wave2c", lambda value: value is replay)
    monkeypatch.setattr(selection, "admit_served_pact_v2_proposal", lambda *args, **kwargs: None)
    monkeypatch.setattr(selection, "build_validated_frontier_row", lambda *args, **kwargs: {
        "label": "pact", "bpp": bpp, "kl": 0., "kl_stderr": 0., "kl_max": 0.,
        "kl_p95": 0., "kl_p99": 0., "ppl": 1., **({} if historical else {"quantizable_params": params})})
    def publish_summary(argv, *, _campaign_controls, _recorded_wave2c, _campaign_structures):
        assert _recorded_wave2c is historical
        assert _campaign_structures == (None if historical else {"q": scope["structure"]})
        control, = _campaign_controls
        assert control["label"] == "control"
        row = {"label": "pact", "bpp": 1.0, "quantizable_bpp": 1.0}
        (output / "selection.json").write_text(json.dumps({"selected": row, "practical_knee": row, "frontier": [row]}))
        return 0

    monkeypatch.setattr(selection, "select_frontier", publish_summary)
    selection.select(spec, tmp_path, output, replay_recipe=replay if historical else None)
    uniform, pact = json.loads((output / "validation.json").read_text())["results"]
    assert uniform["label"] == "control"
    assert uniform.get("quantizable_params") == pact.get("quantizable_params") == (None if historical else params)
    report = json.loads((output / "selection.json").read_text())
    for point in (report["selected"], report["practical_knee"], *report["frontier"]):
        assert point.get("quantizable_bpp") == (None if historical else 1.0)
    assert "selected_tier" not in report
    if historical:
        return
    output = tmp_path / "selection-early"  # The coupled teacher above and the plan-bound teacher here both select.
    selection.select(spec | {"teacher": put("early-teacher", early), "arms": early_arms}, tmp_path, output)
    assert json.loads((output / "selection.json").read_text())["selected"]["label"] == "pact"

    # Tiers: the PACT point exists only in the fp8 frontier, so it validates only against its own tier.
    bw = dict(prices=put("bw-prices", priced), frontier_summary=put("bw-solved", dict(inputs={"schedule": schedule}, cases={})))
    tiered = spec | bw | dict(default_tier="bw", arm_tiers=dict(control="bw", pact="fp8"), tier_sources=dict(
        bw=bw, fp8=dict(prices=prices, frontier_summary=spec["frontier_summary"])))
    output = tmp_path / "selection-tiered"
    selection.select(tiered, tmp_path, output)
    report = json.loads((output / "selection.json").read_text())
    assert (report["selected_tier"], report["arm_tiers"]) == ("fp8", dict(control="bw", pact="fp8"))
    other_scope = put("other-tier-prices", priced | {"scope_digest": "0"*64})
    for wrong, error in ((dict(arm_tiers=dict(control="bw", pact="bw")), "case not in its tier"),
                         (dict(arm_tiers=dict(control="bw")), "untiered arm pact"),
                         (dict(arm_tiers=dict(control="bw", pact="absent")), "untiered arm pact"),
                         (dict(prices=prices), "selection prices differ from the default tier"),
                         (dict(tier_sources=tiered["tier_sources"] | dict(fp8=dict(
                             prices=other_scope, frontier_summary=spec["frontier_summary"]))), "different price schedule"),
                         (dict(tier_sources=tiered["tier_sources"] | dict(fp8=dict(
                             prices=put("other-receipt", priced | {"inputs": priced["inputs"] | {"receipt": schedule}}),
                             frontier_summary=spec["frontier_summary"]))), "tiers differ")):
        with pytest.raises(ValueError, match=error):
            selection.select(tiered | wrong, tmp_path, tmp_path / "selection-refused")

def test_routed_scale_refuses_another_campaign_reply(monkeypatch):
    run = subprocess.run
    replies = []
    def deliver_first(command, **kwargs):
        if not replies:
            replies.append(run(command, **kwargs))
        return replies[0]
    monkeypatch.setattr(subprocess, "run", deliver_first)
    def read(layer):
        members = {f"layers.{layer}.{group}": {"tensor":f"layers.{layer}.{group}.weight", "group":group}
                   for group in ("w13", "w2")}
        plan = dict(stacks={"experts":{}}, expert_units=members, source_keys={})
        scales = {name+".input_global_scale":torch.tensor(x) for name,x in zip(members,(2.,8.))}
        return source_activation_scales(plan, dict(module="experts", members=list(members)), scales, "cpu", campaign={"image":"fixture", "plan_inputs":{"sha256":codec.sha256(plan)}})
    assert read(2) == {"layers.2.w13":2., "layers.2.w2":8.}
    with pytest.raises(ValueError, match="different runtime request"):
        read(5)


@pytest.mark.parametrize("change", ["none", "buffer", "plan_count", "truncated", "failed", "mixing", "fixed_menu", "fixed_roster",
                                    "missing_manifest", "missing_topology", "wrong_manifest_format"])
def test_stage3_variant_frontiers_share_prices_and_compare_exact_budgets(tmp_path, monkeypatch, change, put):
    from dataclasses import asdict

    from prismaquant import pact_campaign
    from prismaquant.pact_campaign_prices import subset_priced_schedule
    from prismaquant.pact_campaign_report import compare_variant_frontiers, format_mixing_tier_breakdown, report_campaign
    from prismaquant.pact_v2_binder import BlockOption, OperatorUse, WorkloadCaps
    from prismaquant.pact_v2_cli import replay_proposal_bytes
    from tests.pact_v2_fixtures import D, FP4, P, census_row, one_block, price

    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    with pytest.raises(TypeError, match="required"):
        WorkloadCaps()
    model = tmp_path / "model"
    write(model, "config.json", codec.encoded(dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"],
                                                 num_hidden_layers=1, hidden_size=20, tie_word_embeddings=True)))
    tensors = {f"model.{name}.weight": torch.zeros(20, 20, dtype=torch.bfloat16)
               for name in ("embed_tokens", "layers.0.self_attn.o_proj")}
    f32 = torch.float32
    buffers = [
        ("model.rotary_emb.inv_freq", f32, (10,), 40),
        ("model.layers.0.feed_forward.expert_bias", f32, (32,), 128),
        ("model.layers.0.ple.ngram_heads_offsets", torch.int64, (16,), 128),
        # Tessera G2 reads o_proj.weight_scale_inv as a companion of the BF16 o_proj.weight and refuses the pair.
        ("model.layers.0.self_attn.k_proj.weight_scale_inv", f32, (1, 1), 4),
        ("model.embed_tokens.weight_scale", torch.bfloat16, (1,), 2),
        ("model.layers.0.mlp.experts.gate_up_proj_activation_scale", f32, (2,), 8),
        ("model.layers.0.mlp.experts.down_proj_activation_scale", f32, (2,), 8),
        ("model.layers.0.self_attn.o_proj.output_global_scale", f32, (1,), 4),
    ]
    if change == "buffer":
        tensors.update({name: torch.ones(shape, dtype=dtype) for name, dtype, shape, _ in buffers})
        tensors["lm_head.weight"] = torch.zeros(20, 20, dtype=torch.bfloat16)
    save_file(tensors, model / "model.safetensors")
    model_plan = tmp_path / "model-plan"
    plan_spec = dict(model="model", lane="tessera", tensor_parallel=1, candidate_formats={"dense": [BF + "_R1024"]})
    build_campaign_plan(plan_spec, tmp_path, model_plan)
    plan_pin = file_pin(model_plan/"plan_inputs.json")
    plan = read_pin(tmp_path, plan_pin)
    assert (plan["quantizable_params"], plan["unquantizable_unique_params"], plan["total_unique_params"]) == (400, 400, 800)
    if change == "buffer":
        assert {name: plan["fixed_source_bytes"][name] for name, *_ in buffers} == {
            name: size for name, _, _, size in buffers}
        from prismaquant import model_runtime

        monkeypatch.setattr(model_runtime, "initialize_model_runtime",
                            lambda: (_ for _ in ()).throw(ModuleNotFoundError("no triton")))
        with pytest.raises(ModuleNotFoundError, match="no triton"):
            build_campaign_plan(plan_spec, tmp_path, tmp_path/"fail-plan")
        assert not (tmp_path / "fail-plan" / "plan_inputs.json").exists()
        return
    if change == "plan_count":
        plan_pin = put("legacy-plan.json", plan | {"quantizable_params":399})
    topology = campaign_json((model_plan / "topology.json").read_bytes())
    fixed = put("fixed.json", topology | {"fixed_wire_manifest": {"y": BF + "_R1024"}})
    with pytest.raises(ValueError, match="fixed Tessera frame y uses excluded format"):
        assemble_prices(dict(topology=fixed, allowed_formats=[FP4 + "_R896"]), tmp_path, tmp_path / "prices", None, None)
    receipt = receipt_fixture(tmp_path)
    scope = receipt["scope"]
    scope["profile_sha256"] = plan_pin["sha256"]
    scope["phases"] = scope["phases"] | {P: scope["phases"][P] | {"batch_size": scope["phases"][P]["M"]}}
    scope["tessera_e4m3_decode_once"] = "0"
    menu, records, catalog, b2, frames = [], [], {}, {}, {}
    mixing = change == "mixing"
    if mixing:
        scope["fixed_launches"] = {p: [["stock", "head"]] for p in (D, P)}
    for family, rung, wire, resident, loss, times in (
        (FP4, 896, 100, 60, 3, (1, 4)), (FP8, 1088, 200, 110, 4, ("1/2", 2)), (BF, 1024, 400, 150, 1, (2, 5)),
    ):
        fmt = f"{family}_R{rung}"
        key = f"{fmt}/x"
        op = op_row(family, "x", ("x",), (rung,))
        scope["operators"][key] = op
        records.append(census_row(0, fmt, resident, [(key, "x", "weight")]))
        if mixing and family == BF:
            loss = 6
        for phase in scope["phases"]:
            checkpoint = 0
            if mixing:
                boundary, checkpoint = {BF: (300000, 60000), FP8: (90000, 120000), FP4: (30000, -30000)}[family]
                receipt["boundary_rows"].append(dict(phase=phase, edge="exit", left=op["launches"][phase],
                                                     right=["stock", "head"], price=price(boundary)))
            receipt["checkpoint_rows"].append(dict(phase=phase, active_set=[family], price=price(checkpoint)))
        menu.append(BlockOption({"x": fmt}, loss, wire, dict(zip((D, P), times)), (OperatorUse(key, "x", ("x",)),),
                                None, (0,), (0,)))
        catalog[fmt] = {"x": dict(blob_sha256="a" * 64, source_wire_sha256="a" * 64, blob_bytes=wire)}
        b2[fmt] = {"wire_sha256": "a" * 64, "b2": loss}
        frames[key] = dict(container_bytes=wire, projections={})

    two_fixed_frames = change in ("fixed_roster", "missing_manifest", "missing_topology", "wrong_manifest_format")
    fixed_owners, fixed_frames, fixed_formats = [], {}, {}
    fixed_modules = {"y": (BF, 3072, 30)} if change == "fixed_menu" else {}
    if two_fixed_frames:
        fixed_modules = {"y": (BF, 3072, 20), "z": (FP4, 896, 30)}
    for module, (family, rung, size) in fixed_modules.items():
        fixed_formats[module] = f"{family}_R{rung}"
        key = f"{fixed_formats[module]}/{module}"
        scope["operators"][key] = op_row(family, module, (module,), (rung,))
        fixed_owners.append((key, module))
        fixed_frames[module] = size
        records.append(census_row(0, module, 70, [(key, module, "weight")]))
    if fixed_modules:
        fixed_families = sorted({family for family, _, _ in fixed_modules.values()})
        for phase in (D, P):
            receipt["checkpoint_rows"].append(dict(phase=phase, active_set=sorted([*fixed_families, FP8]), price=price(0)))
        menu = [opt for opt in menu if opt.assignment["x"].startswith(FP8)]
    if change == "fixed_menu":
        # A topology-free receipt uses the producer's module names directly.
        plan_pin = put("legacy-wire-plan.json", {k: v for k, v in plan.items() if k != "topology_sha256"})
        scope["profile_sha256"] = plan_pin["sha256"]
        receipt["evidence"]["manifest/arm"] = put("arm.json", {"modules": {
            "y": dict(family="TESSERA_BF16", roles=[dict(q256=3072)], container_bytes=30)}})
    if two_fixed_frames:
        topo = dict(blocks=[dict(module="x", members=["x"])], fixed_wire_manifest=fixed_formats | {"norm": "PASSTHROUGH"})
        topo_pin = put("wire-topology.json", topo)
        producers = {m: f"producer.{m}" for m in "xyz"}
        plan_pin = put("wire-plan.json", plan | dict(topology_sha256=topo_pin["sha256"],
                       fixed_members={m: [m] for m in fixed_frames}, producer_modules=producers,
                       runtime_modules={m: m for m in "xyz"}, source_keys={m: native+".weight" for m, native in producers.items()}))
        scope["profile_sha256"] = plan_pin["sha256"]
        modules = {producers[m]: dict(family=route, container_bytes=size,
                   roles=[dict(tensor=producers[m]+".weight", q256=rung, rows=20)]) for m, route, size, rung in (
                       ("x", "TESSERA_FP8", 200, 1088), ("y", "TESSERA_BF16", 20, 3072), ("z", "TESSERA_NVFP4", 30, 896))}
        receipt["evidence"]["manifest/arm"] = put("arm.json", dict(modules=modules))
    scope_digest = ComminglingScope.parse(scope).digest()
    receipt["inventory_basis"] = "resident_tensors"
    receipt["evidence"]["resident_tensors"] = put("census.json", dict(
        scope_sha256=scope_digest, modules={k: op["modules"] for k, op in scope["operators"].items()},
        backings=[{k: v for k, v in row.items() if k != "evidence"} for row in records]))
    receipt["resident_inventory"] = [dict(row, evidence="resident_tensors") for row in records]
    schedule = asdict(one_block(tmp_path, receipt, menu[0], blocks=(tuple(menu),)).schedule)
    if fixed_frames:
        schedule.update(fixed_wire=sum(fixed_frames.values()), fixed_resident=[70 * len(fixed_frames)],
                        fixed_families=fixed_families, fixed_owners=fixed_owners if change == "fixed_menu" else None)
    if mixing:
        schedule["edges"] = {p: [dict(edge_id="exit", left=0, right="head")] for p in (D, P)}
        schedule["fixed_launches"] = {p: {"head": ["stock", "head"]} for p in (D, P)}
    shared = {k: put(f"{k}.json", data) for k, data in dict(receipt=receipt, scope=scope, catalog={"catalog": catalog}).items()}
    shared["sensitivity"] = [put("b2.json", {"per_unit": {"x": b2}})]
    if two_fixed_frames:
        shared["topology"] = topo_pin
    full = list(catalog)
    universal = full[1:]
    case = dict(workload=dict(unit="step", denominator=3, phases=[[1, 1], [2048, 2]], decode_only=True),
                caps=dict(wire=None, resident=None, placement=None, latency_ms=None),
                objective="workload_ms", max_loss_rel=2)

    def edition(name, allowed, settings, goal="frontier"):
        output = tmp_path / name
        priced_schedule = schedule if allowed is None else subset_priced_schedule(
            schedule, allowed, fixed_formats=fixed_formats.values())
        schedule_pin = write(output, "schedule.json", codec.encoded(priced_schedule))
        menu_input = {} if allowed is None else {"allowed_formats": allowed}
        inputs = shared | {"plan_inputs": plan_pin} | menu_input
        prices = dict(scope_digest=scope_digest, inputs=inputs, input_directory=str(tmp_path), schedule=schedule_pin,
                      stock=fixed_owners, fixed_frames=fixed_frames, shared_bf16_bytes=0, quantizable_params=400, uniform_endpoints={},
                      members={"x": ["x"]}, frames=frames, cell_launch_agreement={}, decode_once="0", **menu_input)
        price_pin = write(output, "prices.json", codec.encoded(prices))
        pact_campaign.solve_campaign(shared | dict(schedule=schedule_pin, cases={"decode": settings}, goal=goal, limits={}),
                                     tmp_path, output, schedule_base=output)
        solved = output / "stage3_frontier_summary.json"
        frontier = campaign_json((output / "decode/frontier.json").read_bytes())
        report_spec = dict(prices=price_pin, solved=file_pin(solved, base=output), track=name, summary_schema="test")
        report_campaign(report_spec, output, output / "staged-report")
        (output / "staged-report").rename(output / "report")
        assert (output / "report/solved.json").read_bytes() == solved.read_bytes()
        files = {"prices": output / "prices.json", "summary": output / "report/stage3_frontier_summary.json"}
        return {k: file_pin(p) for k, p in files.items()}, frontier, report_spec

    if fixed_frames:
        explicit, _, explicit_spec = edition("explicit", [full[1], *fixed_formats.values()], case)
        implicit, _, implicit_spec = edition("implicit", None, case)
        comparison = compare_variant_frontiers(dict(explicit=explicit, implicit=implicit), tmp_path)
        def rejects(spec, other, prices, report, filename, error):
            output = tmp_path / spec["track"]
            report_dir = output / "report"
            inputs = prices["inputs"]
            if inputs["receipt"] != shared["receipt"]:
                solve = read_pin(output, spec["solved"])["inputs"] | {"receipt": inputs["receipt"]}
                solve_dir = output / (filename + "-solve")
                pact_campaign.solve_campaign(solve, tmp_path, solve_dir, schedule_base=output)
                solved = file_pin(solve_dir / "stage3_frontier_summary.json")
                spec, report = spec | {"solved": solved}, report | {"solved": solved}
            price_pin = write(output, filename, codec.encoded(prices))
            with pytest.raises(ValueError, match=error):
                report_campaign(spec | {"prices": price_pin}, output, output/"rejected")
            assert not (output/"rejected").exists()
            write(report_dir, filename, codec.encoded(report | {"prices_sha256": price_pin["sha256"]}))
            forged = dict(prices=file_pin(output/filename), summary=file_pin(report_dir/filename))
            with pytest.raises(ValueError, match=error):
                compare_variant_frontiers({"other": other, "forged": forged}, tmp_path)

        if two_fixed_frames:
            assert [v["family_count"] for v in comparison["variants"].values()] == [3, 3]
            prices = read_pin(tmp_path, implicit["prices"])
            report = read_pin(tmp_path, implicit["summary"])
            if change == "fixed_roster":
                for filename, sizes, error in (("missing.json", {"y": 50}, "fixed frame roster"),
                                               ("swapped.json", {"y": 30, "z": 20}, "manifest.*bytes")):
                    rejects(implicit_spec, explicit, prices | {"fixed_frames": sizes}, report, filename, error)
                wrong = put("wrong-topology.json", topo | {"fixed_wire_manifest": {"y": fixed_formats["y"]}})
                inputs = prices["inputs"] | {"topology": wrong}
                rejects(implicit_spec, explicit, prices | {"inputs": inputs}, report | {"inputs": inputs},
                        "wrong-roster.json", "fixed frame formats differ from topology")
                return
            evidence = receipt["evidence"].copy()
            del evidence["manifest/arm"]
            if change == "missing_manifest":
                missing = put("missing-manifest.json", receipt | {"evidence": evidence})
                inputs = prices["inputs"] | {"receipt": missing}
                rejects(implicit_spec, explicit, prices | {"inputs": inputs, "fixed_frames": {"y": 30, "z": 20}},
                        report | {"inputs": inputs}, "unverified-sizes.json", "fixed frames require pinned producer manifest evidence")
                return

            native = {key.removeprefix("producer."): info for key, info in modules.items()}
            labeled = {m: {"format": fmt, "container_bytes": fixed_frames[m]} for m, fmt in fixed_formats.items()}
            evidence["manifest/arm"] = put("native.json", {"modules": native | labeled})
            bad = native | {"z": native["z"] | {"family": "TESSERA_FP8"}}
            evidence["manifest/other"] = put("wrong-family.json", {"modules": bad})
            conflict = put("conflicting-manifests.json", receipt | {"evidence": evidence})
            inputs = {k: v for k, v in prices["inputs"].items() if k != "topology"} | {"receipt": conflict}
            if change == "missing_topology":
                rejects(implicit_spec, explicit, prices | {"inputs": inputs}, report | {"inputs": inputs},
                        "omitted-topology.json", "fixed frames require pinned topology")
                return
            legacy = {k: v for k, v in inputs.items() if k != "plan_inputs"}
            rejects(implicit_spec, explicit, prices | {"inputs": legacy}, report | {"inputs": legacy},
                    "raw-manifest.json", "manifest/other: manifest format differs for z")
            return
        assert [v["family_count"] for v in comparison["variants"].values()] == [2, 2]
        row, = comparison["matched_resident_budgets"]["implicit"]["explicit"]["decode"]
        assert (row["tier_transition"], row["delta_workload_latency_ms"]) == ("2-family->2-family", "0")
        prices = read_pin(tmp_path, explicit["prices"])
        report = read_pin(tmp_path, explicit["summary"])
        phantom = [*prices["allowed_formats"], full[0]]
        report["tracks"]["explicit"]["allowed_formats"] = prices["allowed_formats"] = phantom
        rejects(explicit_spec, implicit, prices, report, "phantom-report.json", "allowed_formats differ")
        prices["inputs"]["allowed_formats"] = report["inputs"]["allowed_formats"] = phantom
        rejects(explicit_spec, implicit, prices, report, "phantom-inputs.json", "realized wire formats")
        return

    if mixing:
        settings = case | {"max_loss_rel": None, "balanced_selection": {"loss_weight": "1/3"}}
        reports = {name: edition(name, allowed, settings)[0] for name, allowed in (
            ("a16", full[-1:]), ("fp8", universal), ("blackwell", full))}
        pairs = format_mixing_tier_breakdown(reports, tmp_path)
        for source, target, width, loss, isolated, boundary, checkpoint, commingling, total in (
            ("a16", "fp8", "1-family->2-family", "-2", "-5/2", "-21/100", "3/50", "-3/20", "-53/20"),
            ("fp8", "blackwell", "2-family->3-family", "-1", "3/2", "-3/50", "-3/20", "-21/100", "129/100"),
            ("a16", "blackwell", "1-family->3-family", "-3", "-1", "-27/100", "-9/100", "-9/25", "-34/25"),
        ):
            row = pairs[source][target]["decode"][0]
            assert (row["tier_transition"], row["delta_surrogate_loss"], row["delta_isolated_latency_ms"],
                    row["delta_boundary_latency_ms"], row["delta_checkpoint_latency_ms"], row["delta_commingling_latency_ms"],
                    row["delta_workload_latency_ms"]) == (width, loss, isolated, boundary, checkpoint, commingling, total)
        assert pairs["a16"]["blackwell"]["decode"][0]["source_commingling_latency_ms"] == "9/25"
        assert pairs["a16"]["blackwell"]["decode"][0]["target_commingling_latency_ms"] == "0"
        with pytest.raises(ValueError, match="outside a16 tier"):
            format_mixing_tier_breakdown({"other": reports["fp8"], "blackwell": reports["blackwell"]},
                                        tmp_path, tier_by_variant={"other": "a16"})
        return

    variants = {}
    for name, allowed in (("blackwell", full), ("universal", universal)):
        variants[name], frontier, report_spec = edition(name, allowed, case)
        expected = [(100, 3, 3), (200, 4, 1.5), (400, 1, 4)] if name == "blackwell" else [(200, 4, 1.5), (400, 1, 4)]
        assert sorted((p["wire_bytes"], p["loss"] / frontier["loss_scale"], p["workload_ticks"] / frontier["ticks_per_ms"])
                      for p in frontier["points"]) == expected
        selected = next(p for p in frontier["points"] if p["point_id"] == frontier["selected_point_id"])
        assert selected["assignment"] == {"x": (full[0] if name == "blackwell" else full[-1])}

    comparison = compare_variant_frontiers(variants, tmp_path)
    put("variants.json", {"variants": variants})
    pact_campaign.main(["compare-variants", str(tmp_path/"variants.json"), str(tmp_path/"comparison")])
    assert (tmp_path / "comparison/variant_frontier_comparison.json").read_bytes() == codec.encoded(comparison)
    curve = comparison["variants"]["universal"]["cases"]["decode"]["pareto_curve"]
    if change == "plan_count":
        summary = read_pin(tmp_path, variants["universal"]["summary"])
        assert summary["tracks"]["universal"]["cases"]["decode"]["pareto_curve"] == curve
        for p in curve:
            assert p["whole_model_disk_bpp"] is p["whole_model_resident_bpp"] is None
            assert p["whole_model_disk_bpp_reason"] == p["whole_model_resident_bpp_reason"] == "inconsistent_model_accounting"
        assert [p["payload_bpp"] for p in curve] == [4, 8]
        return
    assert [(p["payload_bpp"], p["whole_model_disk_bpp"], p["whole_model_resident_bpp"]) for p in curve] == [
        (4, 10, 1.1), (8, 12, 1.5)]
    assert [p["marginal_loss_per_gb"] for p in curve] == [
        {"wire": None, "resident": None}, {"wire": 15_000_000, "resident": 75_000_000}]
    matched, _ = comparison["matched_resident_budgets"]["universal"]["blackwell"]["decode"]
    assert matched["resident_budget_bytes"] == 110
    assert (matched["delta_surrogate_loss"], matched["delta_workload_latency_ms"]) == ("-1", "3/2")
    assert comparison["matched_resident_budgets"]["blackwell"]["universal"]["decode"][0]["matched_point_id"] is None
    if change == "none":
        # Each edition gives one optimum under the same 110-byte resident cap. BF16 needs 150 bytes.
        capped = case | {"max_loss_rel": None, "caps": case["caps"] | {"resident": [110]}}
        optimum = compare_variant_frontiers({name: edition(name + "-optimum", allowed, capped, goal="optimum")[0]
                                             for name, allowed in (("blackwell", full), ("universal", universal))}, tmp_path)
        solved = {name: row["cases"]["decode"] for name, row in optimum["variants"].items()}
        assert all(row["goal"] == "optimum" and row["caps"]["resident"] == [110] for row in solved.values())
        assert {name: [(p["total_resident_bytes"], p["surrogate_loss"], p["marginal_loss_per_gb"]) for p in row["pareto_curve"]]
                for name, row in solved.items()} == {"blackwell": [(60, 3, {"wire": None, "resident": None})],
                                                     "universal": [(110, 4, {"wire": None, "resident": None})]}
        budgets = optimum["matched_resident_budgets"]
        row, = budgets["universal"]["blackwell"]["decode"]
        assert (row["resident_budget_bytes"], row["delta_surrogate_loss"], row["delta_workload_latency_ms"]) == (110, "-1", "3/2")
        row, = budgets["blackwell"]["universal"]["decode"]
        assert (row["resident_budget_bytes"], row["matched_point_id"]) == (60, None)

    def compare_one(name, refs):
        return compare_variant_frontiers({"blackwell": variants["blackwell"], name: refs}, tmp_path)

    zero, _, _ = edition("zero", universal, case | {"max_loss_rel": None, "caps": case["caps"] | {"max_loss_rel": 0}})
    absent, _, _ = edition("absent", universal, case | {"max_loss_rel": None})
    too_small, infeasible, _ = edition("small", universal, case | {"caps": case["caps"] | {"wire": 1}})
    assert infeasible["status"] == "infeasible" and infeasible["points"] == []
    with pytest.raises(ValueError, match="small/decode: requires a complete, nonempty frontier"):
        compare_one("small", too_small)
    with pytest.raises(TypeError, match="required"):
        edition("omitted", universal, case | {"caps": {}})
    for name, refs in (("blackwell", variants["blackwell"]), ("absent", absent)):
        with pytest.raises(ValueError, match="zero: solve cases differ"):
            compare_variant_frontiers({name: refs, "zero": zero}, tmp_path)

    prices, report = (read_pin(tmp_path, variants["universal"][key]) for key in ("prices", "summary"))
    report_dir = Path(variants["universal"]["summary"]["path"]).parent
    report_case = report["tracks"]["universal"]["cases"]["decode"]
    if change in ("truncated", "failed"):
        output = tmp_path / "universal"
        if change == "truncated":
            assert len(frontier["points"]) == 2
            frontier["points"] = [p for p in frontier["points"] if p["point_id"] == frontier["selected_point_id"]]
            point, = frontier["points"]
            point_id = point["point_id"]
            solve_doc = read_pin(output, report_spec["solved"])
            solve_case = solve_doc["cases"]["decode"]
            for directory, record in ((output, solve_case), (report_dir, report_case)):
                front = record["frontier"] = write(directory, "short-frontier.json", codec.encoded(frontier))
                replay = read_pin(directory, record["points"][point_id]) if directory == report_dir else record["points"][point_id]
                replay["proposal"] = write(directory, "short-proposal.json", replay_proposal_bytes(frontier, point, front["sha256"]))
                if directory == report_dir:
                    replay["frontier_sha256"] = front["sha256"]
                    replay = write(directory, "short-proof.json", codec.encoded(replay))
                record["points"] = {point_id:replay}
            solved = write(output, "short-solve.json", codec.encoded(solve_doc))
        else:
            point_id = frontier["points"][0]["point_id"]
            proof = read_pin(report_dir, report_case["points"][point_id])
            proof.update(verdict="fail", manifest_wire_delta_bytes=999, census_resident_delta_bytes=[999])
            report_case["points"][point_id] = write(report_dir, "failed-proof.json", codec.encoded(proof))
        summary = write(report_dir, f"{change}.json", codec.encoded(report)) | {"path":str(report_dir / f"{change}.json")}
        with pytest.raises(ValueError, match="frontier replay differs|replay proof differs"):
            compare_one("universal", variants["universal"] | {"summary": summary})
        if change == "truncated":
            with pytest.raises(ValueError, match="frontier replay differs"):
                report_campaign(report_spec | {"solved": solved}, output, output / "short-report")
        return
    report_case["pareto_curve"][0]["loss_ticks"] = -123
    edited = write(report_dir, "edited-summary.json", codec.encoded(report)) | {"path": str(report_dir / "edited-summary.json")}
    verified = compare_one("universal", variants["universal"] | {"summary": edited})
    assert verified["variants"]["universal"]["cases"]["decode"]["pareto_curve"] == curve
    output = tmp_path / "universal"
    solve_doc = read_pin(output, report_spec["solved"])
    frontier["points"][0]["loss"] = -123
    solve_doc["cases"]["decode"]["frontier"] = write(output, "changed-frontier.json", codec.encoded(frontier))
    changed = write(output, "changed-solve.json", codec.encoded(solve_doc))
    with pytest.raises(ValueError, match="frontier replay differs"):
        report_campaign(report_spec | {"solved": changed}, output, output / "changed-report")
    report_case["frontier"] = write(report_dir, "changed-frontier.json", codec.encoded(frontier))
    changed = write(report_dir, "changed-summary.json", codec.encoded(report)) | {"path": str(report_dir / "changed-summary.json")}
    with pytest.raises(ValueError, match="frontier replay differs"):
        compare_one("universal", variants["universal"] | {"summary": changed})

    for key in ("scope_digest", "receipt", "catalog", "sensitivity"):
        changed = {**shared, key: [{"sha256": "c" * 64}] if key == "sensitivity" else {"sha256": "c" * 64}}
        diff = ({"scope_digest": "c" * 64} if key == "scope_digest" else
                {"inputs": prices["inputs"] | {key: changed[key]}})
        price_pin = put(f"foreign-{key}.json", prices | diff)
        summary_pin = put(f"report-{key}.json", report | diff | {"prices_sha256": price_pin["sha256"]})
        with pytest.raises(ValueError, match="Stage 0-2 provenance differs"):
            compare_variant_frontiers(variants | {"universal": {"prices": price_pin, "summary": summary_pin}}, tmp_path)
    with (tmp_path/shared["receipt"]["path"]).open("ab") as receipt_file:
        receipt_file.write(b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch.*receipt"):
        compare_variant_frontiers(variants, tmp_path)

    for value, message in (([], "non-empty"), ([full[0], full[0]], "unique"), (["typo"], "unknown")):
        with pytest.raises(ValueError, match=message):
            subset_priced_schedule(schedule, value)
    with pytest.raises(ValueError, match="no allowed candidate"):
        subset_priced_schedule(schedule | {"blocks": [schedule["blocks"][0], [schedule["blocks"][0][0]]]}, universal)


@pytest.mark.parametrize("total,fixed", [(None, None), (401, 100), (399, 100)])
def test_stage3_bpp_requires_consistent_pinned_model_counts(total, fixed):
    from prismaquant.pact_campaign_report import _stage3_curve_point

    row = _stage3_curve_point(
        dict(point_id="x", loss=2, workload_ticks=3, wire_bytes=50, resident_by_rank=[50]),
        dict(loss_scale=2, ticks_per_ms=4), dict(total_unique_params=total, fixed_source_bytes_total=fixed,
            unquantizable_unique_params=fixed, quantizable_params=400, plan_quantizable_params=400), 0)
    assert (row["workload_latency_ms"], row["payload_bpp"]) == (.75, 1)
    assert row["whole_model_disk_bpp"] is row["whole_model_resident_bpp"] is None
    assert row["whole_model_disk_bpp_reason"] == ("inconsistent_model_accounting" if fixed else
                                                  "missing total_unique_params, total_disk_bytes")
    assert row["whole_model_resident_bpp_reason"] == ("inconsistent_model_accounting" if fixed else
                                                      "missing total_unique_params")


def test_stage3_marginal_loss_uses_best_loss_at_distinct_budget():
    from prismaquant.pact_campaign_report import _pareto_curve

    rows = [dict(point_id=name, wire_bytes=size, total_resident_bytes=size, loss_ticks=loss, workload_ticks=latency)
            for name, size, loss, latency in (("fast", 1, 9, 1), ("small", 1, 2, 2), ("large", 2, 1, 2))]
    assert [(p["point_id"], p["marginal_loss_per_gb"]) for p in _pareto_curve(rows, 1)] == [
        ("small", {"wire": None, "resident": None}), ("fast", {"wire": None, "resident": None}),
        ("large", {"wire": 10**9, "resident": 10**9})]


def test_stage3_budget_matches_each_rank():
    from prismaquant.pact_campaign_report import _matched_resident_budgets

    def frontier(*points):
        return dict(loss_scale=1, ticks_per_ms=1, pareto_curve=[
            dict(point_id=name, resident_by_rank=ranks, loss_ticks=loss, workload_ticks=1) for name, ranks, loss in points])

    source = frontier(("first", [50, 50], 4), ("second", [85, 20], 4))
    target = frontier(("balanced", [40, 40], 3), ("skewed", [80, 20], 1))
    assert [p["matched_point_id"] for p in _matched_resident_budgets(source, target)] == ["balanced", "skewed"]
    with pytest.raises(ValueError, match="rank counts differ"):
        _matched_resident_budgets(source, frontier(("single", [80], 1)))


def test_pact_campaign_main_binds_job_scratch_without_writing_cwd(tmp_path, monkeypatch, capsys):
    import os
    import socket
    import tempfile
    from prismaquant import pact_campaign
    from prismaquant.sensitivity_probe import _prismaquant_temp_parent

    readonly_cwd = tmp_path / "ro-workspace"
    readonly_cwd.mkdir()
    readonly_cwd.chmod(0o555)
    no_search_home = tmp_path / "home-0600"
    no_search_home.mkdir()
    no_search_home.chmod(0o600)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text("{}")
    deep_parent = tmp_path / ("campaign-long-prefix-" * 3)
    out_dir = deep_parent / "plan-stage"
    observed = {}
    scratch_keys = (
        "PRISMAQUANT_TMPDIR", "TMPDIR", "XDG_CACHE_HOME", "HF_HOME",
        "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "VLLM_CACHE_ROOT",
        "FLASHINFER_WORKSPACE_BASE",
    )
    primed_dir = tmp_path / "primed-before"
    primed_dir.mkdir()
    real_access = os.access
    try:
        monkeypatch.chdir(readonly_cwd)
        for key in (*scratch_keys, "VLLM_RPC_BASE_PATH"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("HOME", str(no_search_home))
        monkeypatch.setattr(tempfile, "tempdir", str(primed_dir))
        if os.geteuid() == 0:
            # Root ignores mode 0600 search bits; simulate an unprivileged write-only dir.
            monkeypatch.setattr(
                os,
                "access",
                lambda p, mode: (False if mode & os.X_OK else True)
                if Path(p) == no_search_home
                else real_access(p, mode),
            )

        def fake_plan(_spec, _base, staged):
            observed["temp_parent"] = _prismaquant_temp_parent()
            observed["gettempdir"] = Path(tempfile.gettempdir())
            with tempfile.NamedTemporaryFile() as handle:
                observed["named_temp"] = Path(handle.name)
            observed["env"] = {key: os.environ.get(key) for key in (*scratch_keys, "VLLM_RPC_BASE_PATH", "HOME")}
            (staged / "ok.txt").write_text("ok")

        monkeypatch.setattr(pact_campaign, "build_campaign_plan", fake_plan)
        pact_campaign.main(["plan", str(spec_path), str(out_dir)])

        assert (out_dir / "ok.txt").read_text() == "ok"
        assert list(readonly_cwd.iterdir()) == []
        assert list(out_dir.iterdir()) == [out_dir / "ok.txt"]
        assert observed["temp_parent"].is_relative_to(out_dir.parent)
        assert observed["gettempdir"] == observed["temp_parent"]
        assert observed["named_temp"].is_relative_to(out_dir.parent)
        assert observed["env"]["VLLM_RPC_BASE_PATH"] is None
        assert not observed["temp_parent"].exists()
        for key in (*scratch_keys, "HOME"):
            value = observed["env"][key]
            assert value is not None and Path(value).is_relative_to(out_dir.parent)
            assert not Path(value).exists()
        for key in (*scratch_keys, "VLLM_RPC_BASE_PATH"):
            assert key not in os.environ
        assert os.environ["HOME"] == str(no_search_home)
        assert tempfile.tempdir == str(primed_dir)
        with tempfile.NamedTemporaryFile() as after:
            assert Path(after.name).parent == primed_dir

        # vLLM serving stages (stage2/stage4) bind a short private AF_UNIX RPC dir under /tmp.
        rpc_observed = {}

        def fake_runtime(_argv, inputs):
            rpc_dir = Path(os.environ["VLLM_RPC_BASE_PATH"])
            rpc_path = rpc_dir / ("u" * 36)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.bind(str(rpc_path))
                rpc_observed["rpc_len"] = len(str(rpc_path).encode())
            rpc_path.unlink()
            rpc_observed["rpc_dir"] = rpc_dir
            (Path(inputs["output"]) / "served.txt").write_text("ok")

        monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
        monkeypatch.setattr(pact_campaign, "runtime_command", fake_runtime)
        pact_campaign.main(["stage2", str(spec_path), str(deep_parent / "stage2-uniform_bf16")])
        assert rpc_observed["rpc_len"] < 100
        assert not rpc_observed["rpc_dir"].exists()
        assert "VLLM_RPC_BASE_PATH" not in os.environ

        # Capture stages resolve runtime-scoped FLA_CONFIG_DIR under FLA_CACHE_MODE=strict without
        # masking stage errors on staging cleanup failures, while surfacing cleanup failures on success.
        import shutil as _shutil
        from prismaquant import fla_config_pin, pact_campaign_hessian
        fla_seen = {}
        leftovers = []

        def fake_capture_hessians(_spec, _base, _staged, *, final_output):
            fla_seen["dir"] = os.environ.get("FLA_CONFIG_DIR")
            raise ValueError("sentinel capture failure")

        monkeypatch.setenv("FLA_CACHE_MODE", "strict")
        monkeypatch.delenv("FLA_CONFIG_DIR", raising=False)
        monkeypatch.setattr(fla_config_pin, "installed_triton_version", lambda: "3.8.0")
        monkeypatch.setattr(pact_campaign_hessian, "capture_hessians", fake_capture_hessians)
        real_rmtree = _shutil.rmtree

        def failing_rmtree(path, *a, **kw):
            leftovers.append(Path(path))
            raise OSError(16, "Device or resource busy", str(path))

        monkeypatch.setattr(pact_campaign.shutil, "rmtree", failing_rmtree)
        with pytest.raises(SystemExit) as err:
            pact_campaign.main(["capture-hessians", str(spec_path), str(deep_parent / "ch-fail")])
        stderr = capsys.readouterr().err
        assert err.value.code == 2 and "sentinel capture failure" in stderr
        assert str(leftovers[-1]) in stderr
        assert Path(fla_seen["dir"]).name == "gb10-triton-3.8"
        assert "FLA_CONFIG_DIR" not in os.environ
        # Empty inherited FLA_CONFIG_DIR is restored verbatim; mismatched dir or unknown Triton minor fails closed.
        monkeypatch.setattr(pact_campaign.shutil, "rmtree", real_rmtree)
        monkeypatch.setenv("FLA_CONFIG_DIR", "")
        with pytest.raises(SystemExit) as err:
            pact_campaign.main(["capture-hessians", str(spec_path), str(deep_parent / "ch-empty-env")])
        assert err.value.code == 2 and os.environ.get("FLA_CONFIG_DIR") == ""
        monkeypatch.setenv("FLA_CONFIG_DIR", str(Path(fla_seen["dir"]).parent / "gb10"))
        with pytest.raises(SystemExit) as err:
            pact_campaign.main(["capture-hessians", str(spec_path), str(deep_parent / "ch-mismatch")])
        assert err.value.code == 2 and "does not match installed Triton" in capsys.readouterr().err
        monkeypatch.delenv("FLA_CONFIG_DIR")
        monkeypatch.setattr(fla_config_pin, "installed_triton_version", lambda: "3.9.0")
        with pytest.raises(SystemExit) as err:
            pact_campaign.main(["capture-hessians", str(spec_path), str(deep_parent / "ch-unknown")])
        assert err.value.code == 2 and "no pinned GB10 FLA config set" in capsys.readouterr().err
        monkeypatch.setattr(pact_campaign.shutil, "rmtree", failing_rmtree)

        # On a successful CPU plan, staging cleanup EBUSY surfaces loudly instead of returning 0 silently.
        with pytest.raises(SystemExit) as err:
            pact_campaign.main(["plan", str(spec_path), str(deep_parent / "plan-ebusy")])
        stderr = capsys.readouterr().err
        assert err.value.code == 2 and "Device or resource busy" in stderr and str(leftovers[-1]) in stderr
        monkeypatch.setattr(pact_campaign.shutil, "rmtree", real_rmtree)
        monkeypatch.delenv("FLA_CACHE_MODE", raising=False)
        for p in leftovers:
            real_rmtree(p, ignore_errors=True)

        # Caller-supplied TMPDIR alone is preserved for model staging without PRISMAQUANT_TMPDIR override.
        caller_tmp = tmp_path / "caller-tmp"
        caller_tmp.mkdir()
        writable_home = tmp_path / "caller-home"
        writable_home.mkdir()
        monkeypatch.setenv("TMPDIR", str(caller_tmp))
        monkeypatch.setenv("HOME", str(writable_home))
        monkeypatch.setattr(tempfile, "tempdir", None)
        observed.clear()
        pact_campaign.main(["plan", str(spec_path), str(deep_parent / "stage2-caller")])
        assert observed["temp_parent"] == caller_tmp
        assert observed["env"]["PRISMAQUANT_TMPDIR"] is None
        assert observed["env"]["TMPDIR"] == str(caller_tmp)
        assert observed["env"]["HOME"] == str(writable_home)
        with tempfile.NamedTemporaryFile() as after:
            assert Path(after.name).parent == caller_tmp
    finally:
        readonly_cwd.chmod(0o755)
        no_search_home.chmod(0o755)


def test_campaign_capture_guard_splits_cuda_device_from_cgroup_cap(tmp_path, monkeypatch):
    import math
    from prismaquant import memory_management
    from prismaquant.pact_campaign_probe import campaign_capture_guard
    from prismaquant.pact_campaign_workspace import stage1_space

    cgroup = tmp_path / "cgroup"
    (cgroup / "job").mkdir(parents=True)
    # Match Spark GB10 75% per-job cgroup cap (90.375 GiB) on a 120.5 GiB UMA box.
    gb10_total = 129_386_000_000
    (cgroup / "job" / "memory.max").write_text(str(97_039_495_168))
    (cgroup / "job" / "memory.current").write_text(str(2_740_363_264))
    (cgroup / "job" / "memory.stat").write_text(
        "anon 2342641664\nfile 397721600\nshmem 0\nfile_dirty 0\nfile_writeback 0\n"
    )
    membership = tmp_path / "proc-cgroup"
    membership.write_text("0::/job\n")

    real_guard = memory_management.CaptureMemoryGuard

    class _BoundGuard(real_guard):
        def __init__(self, dev, *a, **kw):
            super().__init__(dev, *a, cgroup_root=cgroup, membership=membership, **kw)

    monkeypatch.setattr(memory_management, "CaptureMemoryGuard", _BoundGuard)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _dev: SimpleNamespace(total_memory=gb10_total, is_integrated=True))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev: 2_100_000_000)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    allocator_state = {"fractions": {0: 1.0}, "set_calls": []}

    def get_fraction(device=None):
        if isinstance(device, bool) or not isinstance(device, int):
            raise ValueError(f"Expected integer device index, got {device!r}")
        return allocator_state["fractions"][device]

    def set_fraction(fraction, device=None):
        if isinstance(device, bool) or not isinstance(device, int):
            raise ValueError(f"Expected integer device index, got {device!r}")
        allocator_state["fractions"][device] = fraction
        allocator_state["set_calls"].append((device, fraction))

    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", get_fraction)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", set_fraction)

    avail = [118_000_000_000]
    monkeypatch.setattr(memory_management, "_host_memory_info", lambda: (avail[0], gb10_total))

    cpu_guard = campaign_capture_guard("cpu")
    assert not cpu_guard.separate_reservations and cpu_guard.device_bytes is None
    assert allocator_state["set_calls"] == []

    cuda_guard = campaign_capture_guard("cuda")
    expected_device = gb10_total - max(
        memory_management.DEFAULT_HOST_FLOOR_BYTES + real_guard.MARGIN_BYTES,
        gb10_total // 8,
    )
    assert cuda_guard.separate_reservations and cuda_guard.device_bytes == expected_device
    assert allocator_state["set_calls"] == [(0, pytest.approx(expected_device / gb10_total))]
    # Admits Qwen4-35B-A3B layer-0 split reservation (7.0 GB CPU + 80.2 GB GPU) cleanly.
    memory_management.reserve_allocation(
        cuda_guard.check, "resident_source:before_layer:0", cpu_bytes=7_000_000_000, device_bytes=80_200_000_000
    )
    cuda_guard_dev = campaign_capture_guard("cuda")
    with pytest.raises(RuntimeError, match="capture device memory refusal"):
        memory_management.reserve_allocation(
            cuda_guard_dev.check, "too-much-gpu", cpu_bytes=1_000_000, device_bytes=expected_device
        )
    avail[0] = 60_000_000_000
    cuda_guard_low = campaign_capture_guard("cuda")
    with pytest.raises(RuntimeError, match="capture physical memory refusal"):
        memory_management.reserve_allocation(
            cuda_guard_low.check, "too-low-host", cpu_bytes=7_000_000_000, device_bytes=80_200_000_000
        )
    # Preserves a tighter existing allocator fraction without widening it.
    avail[0] = 118_000_000_000
    allocator_state["fractions"][0] = 0.5
    allocator_state["set_calls"].clear()
    tighter_guard = campaign_capture_guard("cuda")
    assert tighter_guard.device_bytes == math.floor(0.5 * gb10_total)
    assert allocator_state["fractions"][0] == 0.5
    assert allocator_state["set_calls"] == []
    # Tightens a looser existing allocator fraction down to expected_device.
    allocator_state["fractions"][0] = 0.95
    looser_guard = campaign_capture_guard("cuda")
    assert looser_guard.device_bytes == expected_device
    assert allocator_state["set_calls"] == [(0, pytest.approx(expected_device / gb10_total))]
    weight = torch.empty((248320, 2048), device="meta", dtype=torch.bfloat16)
    record = dict(blob_bytes=512_000_000, identity=dict(recipe=dict(body="window", window_bits=14, q256=1024)))
    workspace = stage1_space({"lm_head": weight}, {"lm_head": record}, cuda=True, sigma_bytes=1 << 20, graph_bytes=0)
    workspace.check(looser_guard.check)
    assert looser_guard.last["future_allocation_bytes"] >= 1_017_118_720
    (cgroup / "job/memory.max").write_text(str(2_342_641_664 + real_guard.MARGIN_BYTES + (2 << 20)))
    with pytest.raises(RuntimeError, match="capture CPU memory refusal"):
        workspace.check(looser_guard.check)
    # A discrete 8 GiB card keeps an eighth back. The host floor lives in host RAM, not in VRAM.
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _dev: SimpleNamespace(total_memory=8 << 30, is_integrated=False))
    allocator_state["fractions"][0] = 1.0
    assert campaign_capture_guard("cuda").device_bytes == 7 << 30


@pytest.mark.parametrize("layers", [0, 1, 2, 3])
def test_qwen4_v83_wave_admission(tmp_path, monkeypatch, layers):
    from prismaquant import memory_management as memory
    from prismaquant.pact_campaign_probe import _stage1_layer_bytes, _SwiGLU
    from prismaquant.pact_campaign_workspace import stage1_space, stage1_waves, reserve_stage1_wave

    gib = 1 << 30
    reserved, device_limit = round(65.68 * gib), round(102.50 * gib)
    budget = device_limit - reserved
    (tmp_path / "membership").write_text("0::/\n")
    for name, value in {"memory.max": 90 * gib, "memory.current": 3 * gib,
                        "memory.stat": "anon 0\nfile 0\nshmem 0\nfile_dirty 0\nfile_writeback 0"}.items():
        (tmp_path / name).write_text(str(value))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: reserved)
    monkeypatch.setattr(memory, "_host_memory_info", lambda: (memory.DEFAULT_HOST_FLOOR_BYTES + budget, round(120.5*gib)))
    guard = memory.CaptureMemoryGuard("cuda", device_bytes=device_limit, cgroup_root=tmp_path, membership=tmp_path/"membership")
    config = SimpleNamespace(num_hidden_layers=40, hidden_size=2048, vocab_size=248320, head_dim=256,
        hc_count=4, hc_lowrank=256, num_attention_heads=16, num_experts=256, num_experts_per_tok=8,
        moe_intermediate_size=512, shared_expert_intermediate_size=512, linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_value_heads=32, layer_types=(["linear_attention"]*3 + ["full_attention"])*10)
    dense_rates = {"BF16": [512,768,1024,1280,1536,2048,2560,3072,3584], "E4M3": [512,768,1024,1088,1280,1536,2048],
                   "E2M1x2": [512,640,768,896,1024]}
    routed_rates = {"BF16": [512,640,768,896,1024,1280,1536,2048], "E4M3": [512,768,1024,1280],
                    "E2M1x2": [384,512,640,768,896,1024]}
    def weight(shape):
        return torch.empty(shape, device="meta", dtype=torch.bfloat16)
    dense, stacks, traces, rosters = {}, {}, {}, []
    if not layers:
        dense["head"] = SimpleNamespace(out_features=248320)
        rosters.append((40, {"head": weight((248320,2048))}, dense_rates))
    for layer in range(layers):
        shapes = [[(32,2048)]*2, [(8192,2048),(4096,2048)], [(2048,4096)], [(2048,512)], [(512,2048)]*2]
        if layer == 1:
            shapes.append([(8192,2048),(2048,2048)])
        for block, group in enumerate(shapes):
            weights = {(layer,block,i): weight(shape) for i,shape in enumerate(group)}
            dense.update({n: SimpleNamespace(out_features=w.shape[0]) for n,w in weights.items()})
            rosters.append((layer, weights, dense_rates))
        shapes = [(512,2048),(512,2048),(2048,512)]
        rosters.append((layer, {(e,i): weight(shape) for e in range(256) for i,shape in enumerate(shapes)}, routed_rates))
        module = SimpleNamespace(gate_up_proj=weight((256,1024,2048)), down_proj=weight((256,2048,512)))
        stacks[layer] = module, ("gate_up_proj","down_proj"), layer
        traces[layer] = {"topk_ids": torch.empty((256,512,8), device="meta")}
    boundary = 512 * 2048 * 4 * 2
    plans = []
    for at in sorted({layer for layer, _, _ in rosters}, reverse=True):
        graph = _stage1_layer_bytes(config, at, 512, 4096 if layers else 2048,
                                    {n: m for n, m in dense.items() if (40 if n == "head" else n[0]) == at},
                                    [stack for stack in stacks.values() if stack[2] == at], traces, 16, boundary,
                                    swiglu={(e, 0): _SwiGLU((e, 1), (e, 2), None) for e in range(256)} if layers else None)
        spaces = {}
        for i, (layer, weights, rates) in enumerate(rosters):
            for grid, rungs in rates.items():
                for rate in rungs if layer == at else ():
                    recipe = dict(grid=grid, q256=rate, body="window", window_bits=14)
                    # Body bytes plus an upper bound for row scales, tables and metadata.
                    records = {n: dict(blob_bytes=w.numel()*rate//2048 + 2*w.shape[0] + (1<<20),
                                       identity=dict(recipe=recipe)) for n,w in weights.items()}
                    spaces[i,grid,rate] = stage1_space(weights, records, cuda=True, sigma_bytes=1<<20, graph_bytes=graph,
                                                       entry_bytes=dict.fromkeys(weights, 4 * 4096**2 + 4096) if layers else None)
        waves = stage1_waves(spaces, guard)
        assert Counter(key for wave in waves for key in wave) == Counter(spaces.keys())
        requests = []
        def check(label, **kwargs):
            reading = guard.check(label, **kwargs)
            requests.append((reading["future_allocation_bytes"], reading["future_device_allocation_bytes"]))
            return reading
        check.separates_cpu_and_device_reservations = True
        peaks = []
        for wave in waves:
            requests.clear()
            assert reserve_stage1_wave(check, wave, spaces)
            peaks.append((max(device for _, device in requests), max(cpu+device for cpu,device in requests)))
        assert all(device <= budget and physical <= budget for device, physical in peaks)
        plans.append((at, len(waves), peaks))
    print(f"Qwen4 v83 layers={layers} (layer, waves, (device, physical) bytes)={plans}")
    # One layer's menu fits one wave on the GB10 budget.
    assert [(at, count) for at, count, _ in plans] == ([(at, 1) for at in reversed(range(layers))] or [(40, 1)])
    if not layers:
        assert 33*gib < plans[0][2][0][0] <= plans[0][2][0][1] < 34*gib
    else:
        assert all(physical < budget - 3*gib for _, _, peaks in plans for _, physical in peaks)


def test_stage1_packs_the_minimum_number_of_waves():
    from prismaquant.pact_campaign_workspace import Stage1Space, stage1_waves

    def fits(label, *, reserve_bytes):
        return reserve_bytes <= 11
    guard = SimpleNamespace(reservation_probe=lambda: fits, check=fits)
    spaces = dict(enumerate(Stage1Space(size, score=1) for size in (6, 5, 3, 2, 2, 2)))
    waves = stage1_waves(spaces, guard)
    assert sorted(sorted(spaces[key].renders for key in wave) for wave in waves) == [[2, 2, 6], [2, 3, 5]]

    # The small decode needs all the scratch. The large render fits after it.
    spaces = {"large": Stage1Space(7, score=1), "small": Stage1Space(2, decode=9, score=1)}
    assert stage1_waves(spaces, guard) == [["small", "large"]]
    # A source read holds 1 device byte and 2 host bytes during scoring. 4 + 4 + 1 + 1 + 2 exceeds 11.
    spaces = {k: Stage1Space(4, score=1).beside(1, 2) for k in range(2)}
    assert stage1_waves(spaces, guard) == [[0], [1]]


@pytest.mark.parametrize("family,rate", [(BF,3584), (FP8,1088), (FP4,896)])
def test_sliced_window_decode_matches_pinned_reader(monkeypatch, family, rate):
    from tessera.export import encode_linear_planes, served_recipe
    from tessera.fixture_build import fixture_build
    from tessera.unit_artifact import read_unit_artifact
    from prismaquant import pact_campaign_wire as wire
    from prismaquant.tessera_formats import get_tessera_family

    grid = get_tessera_family(family).payload_grid()
    recipe = served_recipe(grid, rate)
    w = torch.randn(32, 32, generator=torch.Generator().manual_seed(54)).bfloat16()
    with fixture_build():
        blob = encode_linear_planes(w.float(), grid=grid, q256=rate, name="proj", body=recipe.body,
            span=recipe.span, scale_plane=recipe.scale_plane, window_bits=recipe.window_bits,
            window_seed=recipe.window_seed, window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma)[0].blob
    monkeypatch.setattr(wire, "STAGE1_TILE_ELEMENTS", 192)
    assert torch.equal(wire._decode_role(blob, w, recipe.to_config()), read_unit_artifact(blob).bfloat16())


@pytest.mark.parametrize("width, wires", [(2, mode) for mode in ("local", "symlink", "absolute")]
                         + [(width, "local") for width in ("omitted", None, 0, -1, True, "2")])
def test_stage1_layer_jobs(tmp_path, tmp_path_factory, campaign_checkout, put, width, wires):
    model, outside = tmp_path / "model", tmp_path / "external"
    external, work = outside / "producer", (outside if wires == "symlink" else tmp_path) / "work"
    model.mkdir()
    work.mkdir(parents=True)
    dense, moe, fixed, head = "model.layers.0.dense", "model.layers.2.experts", "model.layers.1.fixed", "lm_head"
    expert_units = {f"{moe}.{i}.{role}": dict(expert=i) for i in range(2) for role in ("gate", "up")}
    blocks = [dict(module=dense, layer_index=0, members=[dense]), dict(module=moe, layer_index=2, members=list(expert_units))]
    topo = put("topo", dict(blocks=blocks, fixed_wire_manifest=dict.fromkeys((fixed, head), BF + "_R1024")))
    plan = put("plan", dict(model=str(model), topology_sha256=topo["sha256"], tensor_parallel=1, shared_files={},
                            stacks={moe: {}}, expert_units=expert_units, source_keys={head: "lm_head.weight"},
                            fixed_members={name: [name] for name in (fixed, head)}))
    bounds = [(dense, 0, 1), (moe, 0, 2), (moe, 2, 4), (head, 0, 1), (fixed, 0, 1)]
    parts = []
    for block, start, end in bounds:
        entry = work / f"wire-{block}-{start}-{end}"
        root = entry if wires == "local" else external / entry.name / "output"
        identity = dict(block=block, start=start, end=end)
        ref = write(root, "wire-shard.json", codec.encoded(dict(inputs=identity)))
        absolute = ref | dict(path=str(root / ref["path"]))
        write(entry if wires == "absolute" else root, "wire-shard.pin.json",
              codec.encoded(absolute if wires == "absolute" else ref))
        if wires == "symlink":
            entry.symlink_to(root, target_is_directory=True)
        parts.append(identity | dict(wire_shard=absolute))
    out = (tmp_path if wires == "local" else external) / "jobs"
    cache = {"source_digest_cache": str(outside / "cache")} if wires == "absolute" else {}
    spec = dict(stage="stage1", image=QWEN4_IMAGE, plan_inputs=plan, topology=topo, measurement=cache,
                work_dir=str(work), experts_per_shard=1)
    if width != "omitted":
        spec["layers_per_shard"] = width
    # A tier lies outside every read-only input mount, and the planner mounts the pinned inputs' base read only.
    tiers = ([dict(path=str(tmp_path_factory.mktemp("nvme")), bytes_per_second=1.5e9, max_bytes=1 << 30)]
             if width == 2 else None)
    if tiers:
        spec["scratch_tiers"] = tiers
    if width not in ("omitted", 2):
        with pytest.raises(ValueError, match="invalid layers_per_shard"):
            jobs(spec, tmp_path, out, out)
        assert not out.exists()
        return
    jobs(spec, tmp_path, out, out)
    rows = campaign_json((out / "jobs.json").read_bytes())
    payloads = [read_pin(out, row["spec"]) for row in rows]
    for row in rows:
        launch = campaign_json(row["argv"][4].encode())
        assert launch["env"]["PYTHONPATH"] == "/workspace:/tessera-producer"
        assert launch["env"]["FLA_CACHE_MODE"] == "strict"
        producer, = (mount for mount in launch["container"]["mounts"] if mount["target"] == "/tessera-producer")
        assert producer["readonly"] and Path(producer["source"]).is_relative_to(tmp_path / "pins")
        if tiers:
            # The tiers seal into the launch only: a writable identity mount each and the declared env.
            assert campaign_json(launch["env"]["PRISMAQUANT_SCRATCH_TIERS"].encode()) == tiers
            assert dict(source=tiers[0]["path"], target=tiers[0]["path"], readonly=False) in launch["container"]["mounts"]
            import json
            from prismaquant.campaign_container_spec import validate_pact_mounts
            link = tmp_path / "pinned-tier"
            link.is_symlink() or link.symlink_to(tmp_path / "pins", target_is_directory=True)
            # Refused: no ceiling, the pool, a symlink into the pins, the checkout, a read-only input.
            for bad in ([dict(tiers[0], max_bytes=0)], [dict(tiers[0], path="/mnt/shared/spill")],
                        [dict(tiers[0], path=str(link))], [dict(tiers[0], path=str(campaign_checkout[0] / "tier"))],
                        [dict(tiers[0], path=str(work / "tier"))]):
                forged = launch | dict(env=launch["env"] | dict(PRISMAQUANT_SCRATCH_TIERS=json.dumps(
                    bad, sort_keys=True, separators=(",", ":"))), container=launch["container"] | dict(
                        mounts=[*launch["container"]["mounts"],
                                dict(source=bad[0]["path"], target=bad[0]["path"], readonly=False)]))
                with pytest.raises(RuntimeError, match="scratch tier needs a writable identity mount"):
                    validate_pact_mounts(forged, "stage1", forged["container"]["mounts"], campaign_checkout[0])
    if width == "omitted":
        assert [row["name"] for row in rows] == [f"b2-{b}-{s}-{e}" for b, s, e in bounds]
        assert [{k: payload[k] for k in part} for payload, part in zip(payloads, parts, strict=True)] == parts
        return
    assert [p["shards"] for p in payloads] == [[parts[0], parts[4]], parts[1:4]]
    assert [row["name"] for row in rows] == ["b2-chunk-0-l0-1", "b2-chunk-1-l2-3"]
    expected = {work: True, work / "b2-bundles": False} | ({external: True} if wires != "local" else {})
    expected.update((Path(path), False) for path in cache.values())
    for row, payload in zip(rows, payloads, strict=True):
        assert not parts[0].keys() & payload.keys()
        mounts = campaign_json(row["argv"][4].encode())["container"]["mounts"]
        assert row["argv"][-1] == str(work / "b2-bundles" / row["name"])
        assert {Path(m["target"]): (m["source"], m["readonly"]) for m in mounts
                if Path(m["target"]).is_relative_to(work) or Path(m["target"]).is_relative_to(outside)} == {
                    path: (str(path), ro) for path, ro in expected.items()}


_STAGE1_BLOBS = {}  # Tessera blobs by (format, unit, packed, shape, weight bytes); encoding is deterministic


@pytest.fixture
def stage1_bundle(tmp_path, monkeypatch, put, request):
    from functools import partial
    from tessera.export import encode_linear_planes, served_recipe
    from tessera.fixture_build import fixture_build
    from tessera.tensor_digest import tensor_identity
    from prismaquant import memory_management as memory, pact_campaign_probe as probe
    from prismaquant.pact_campaign_wire import shard_roster
    from prismaquant.tensor_digests import token_ids_int32_sha256
    from prismaquant.tessera_formats import get_tessera_family

    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up = torch.nn.Parameter(torch.randn(2, 64, 32, dtype=torch.bfloat16) / 8)

        def forward(self, x, ids, weights):
            out = torch.zeros_like(x)
            for expert in range(2):
                mask = ids[:, 0] == expert
                if mask.any():
                    gate, up = torch.nn.functional.linear(x[mask], self.gate_up[expert]).chunk(2, -1)
                    out[mask] = gate + up
            return x + out * weights

    ids, forwards = torch.tensor([[0, 1, 0], [2, 4, 6]]), []
    pair, model_plan = {}, {}
    if getattr(request, "param", None) == "on_policy":
        pair, model_plan = _on_policy_stage_fixture(tmp_path)
        ids = probe.read_tensors(tmp_path, pair["fit_ids"])["input_ids"].long()
    class Layer(torch.nn.Module):
        def __init__(self, index, **modules):
            super().__init__()
            self.index = index
            for name, module in modules.items():
                self.add_module(name, module)

        def forward(self, x, input_ids):
            forwards.append((self.index, tuple(input_ids.flatten().tolist())))
            x = self.dense(x[0]) if self.index == 0 else x[0]
            route = input_ids[0, :, None] % 2 if self.index == 0 else torch.ones_like(input_ids[0, :, None])
            return self.experts(x, route, torch.full_like(route, 0.5, dtype=x.dtype)).unsqueeze(0)

    class Teacher(torch.nn.Module):
        config = SimpleNamespace(vocab_size=4096, hidden_size=32, num_hidden_layers=2)
        def __init__(self):
            super().__init__()
            linear = partial(torch.nn.Linear, 32, 32, bias=False, dtype=torch.bfloat16)
            self.model = torch.nn.Module()
            self.model.emb = torch.nn.Embedding(max(8, int(ids.max()) + 1), 32, dtype=torch.bfloat16)
            self.model.layers = torch.nn.ModuleList([Layer(0, dense=linear(), experts=Experts()),
                                                     Layer(1, experts=Experts())])
            self.model.head = linear()

        def get_input_embeddings(self):
            return self.model.emb

        def forward(self, input_ids, use_cache):
            x = self.model.emb(input_ids)
            for layer in self.model.layers:
                x = layer(x, input_ids=input_ids)
            logits = self.model.head(x)
            return SimpleNamespace(logits=logits.repeat(1, 1, self.config.vocab_size // logits.shape[-1]))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5774)
        model = Teacher().requires_grad_(False)
    profile = SimpleNamespace(live_to_recipe_name=lambda name: name.removeprefix("model."), hidden_streams=lambda _: 1,
                              packed_expert_parent_for_projection=lambda role: "gate_up",
                              packed_expert_projection_names=lambda parent: ("gate", "up"))
    menus = [BF + "_R2560", FP8 + "_R2048@e4m3_per_row_unfloored_t2",
             FP4 + "_R1024@e2m1_group16_ue4m3_dynamic_t2", FP4 + "_R384@e2m1_group16_ue4m3_dynamic_t2"]
    static = getattr(request, "param", None) == "static"
    if static:
        menus[2] = FP4 + "_R1024"
    dense, fixed = "layers.0.dense", "head"
    blocks = [dict(module=dense, layer_index=0, members=[dense], candidate_formats=[[f, f] for f in menus])]
    if getattr(request, "param", None) == "fp8_alias":
        base = menus[1].partition("@")[0]
        blocks[0]["candidate_formats"].append([base, base])
    stacks, units, bounds = {}, {}, [(dense, 0, 1)]
    for i, name in enumerate(("layers.0.experts", "layers.1.experts")):
        members = [f"{name}.{e}.{r}" for e in range(2) for r in ("gate", "up")]
        units.update({member: dict(expert=j // 2) for j, member in enumerate(members)})
        stacks[name] = dict(layer=i)
        blocks.append(dict(module=name, layer_index=i, members=members, candidate_formats=[[f, f] for f in menus[:3]]))
        if getattr(request, "param", None) == "whole":
            blocks[-1]["candidate_formats"] = [[menus[0], menus[0]]]
            bounds.append((name, 0, 4))
        else:
            bounds.extend([(name, 0, 2), (name, 2, 4)])
    topo = dict(blocks=blocks, fixed_wire_manifest={fixed: menus[0]})
    topo_ref = put("topology.json", topo)
    if static:
        for n, unit in units.items():
            unit.update(tensor=n+".weight", group="w13" if n.endswith(".gate") else "w2")
        save_file({n+".input_global_scale": torch.tensor(v) for n, v in
                   zip(units, (8., 4., 2., 16., 1., 32., 16., 8.), strict=True)}, tmp_path / "scales")
    plan = model_plan | dict(topology_sha256=topo_ref["sha256"], fixed_members={fixed: [fixed]}, stacks=stacks,
                expert_units=units, source_keys={n: n + ".weight" for n in (dense, fixed)})
    save_file(dict(input_ids=ids), tmp_path / "ids")
    save_file(probe.capture_routes(model, dict(enumerate(layer.experts for layer in model.model.layers)),
                                   {"fit": ids}), tmp_path / "routes")
    spec = dict(plan_inputs=put("plan.json", plan), topology=topo_ref, fit_ids=file_pin(tmp_path / "ids"),
                source_files=put("source.json", {"teacher": "a" * 64}), image=QWEN4_IMAGE, capture_image=QWEN4_IMAGE,
                hessian_reference=put("hessian.json", {}), k_probes=2, seed_base=5774,
                routing_traces=file_pin(tmp_path / "routes"), calibration=put("calibration.json",
                    dict(fit_ids_sha256=token_ids_int32_sha256(ids), fit_tokens=ids.numel())))
    spec["gate_ids"] = spec["fit_ids"]
    if static:
        spec["input_scales"] = file_pin(tmp_path / "scales")
    spec.update(pair)
    spec["route_capture"] = put("route_capture.json", dict(inputs=spec, routing_traces=spec["routing_traces"]))
    parts = []
    with fixture_build():
        if getattr(request, "param", None) in ("lookup", "lookup_host"):
            from prismaquant.pact_campaign_plan import _plan_embedding
            fmt, key = BF + "_R1024", EMB + ".weight"
            cfg = dict(architectures=[QWEN4_ARCH], tie_word_embeddings=False)
            weight = model.get_input_embeddings().weight
            header = {key: dict(shape=list(weight.shape), dtype="BF16")}
            plan["environment"] = dict(capture=dict(image=QWEN4_IMAGE), serving=dict(image=None))
            spec["environment"] = dict(plan["environment"], serving=dict(image=QWEN4_PLAN_IMAGE))
            monkeypatch.setenv("PACT_IMAGE_DIGEST", QWEN4_IMAGE.split("@")[1])
            plan.update(model=str(tmp_path), config_sha256=codec.sha256(cfg), index_sha256=None, shared_files={},
                        architectures=cfg["architectures"], profile="qwen4", model_type="qwen4_moe",
                        embedding=_plan_embedding(dict(embedding_format=fmt), cfg, header, [], 1),
                        quantizable_params=1000, total_unique_params=1300, unquantizable_unique_params=300)
            previous = put("v88.json", plan)
            spec["route_capture"] = put("reuse", dict(inputs=spec | dict(plan_inputs=previous), routing_traces=spec["routing_traces"]))
            host = dict(unified_memory=False) if request.param == "lookup_host" else {}
            menu = dict(candidate_formats=dict(embedding=[fmt, "BF16"] + ["BF16_HOST"] * bool(host)), **host)
            plan.update(embedding=_plan_embedding(menu, cfg, header, [], 1),
                        quantizable_params=1256, unquantizable_unique_params=44, **host)
            spec["plan_inputs"] = put("v89.json", plan)
            grid = get_tessera_family(BF).payload_grid()
            recipe = served_recipe(grid, 1024, "dense")
            blob = encode_linear_planes(weight.float(), name=key, grid=grid, q256=1024, **vars(recipe))[0].blob
            ref = write(tmp_path, "lookup.tessera", blob)
            record = dict(file=ref["path"], rel_path=ref["path"], blob_bytes=len(blob), blob_sha256=ref["sha256"],
                          source_wire_sha256=ref["sha256"], identity=dict(unit=EMB, source=tensor_identity(weight),
                          calibration=None, recipe=dict(grid="BF16", q256=1024)))
            spec["embedding_wire"] = put("lookup.json", dict(inputs=dict(spec, image=QWEN4_PLAN_IMAGE),
                                                             catalog={fmt: {EMB: record}}))
        for j, (name, start, end) in enumerate([*bounds, (fixed, 0, 1)]):
            item = dict(block=name, start=start, end=end)
            block, members, formats = shard_roster(plan, topo, spec | item)
            modules = {profile.live_to_recipe_name(k): v for k, v in model.named_modules()}
            weights, _, packed = probe.block_projections(plan, block, members, modules, profile)
            catalog = {}
            for fmt in formats:
                family, rung = fmt.split("@")[0].split("_R")
                grid, q256 = get_tessera_family(family).payload_grid(), int(rung)
                recipe = served_recipe(grid, q256, "routed_moe" if packed else "dense")
                catalog[fmt] = {}
                for k, (unit, w) in enumerate(weights.items()):
                    filename = f"wire-{j}/{k}-{fmt}"
                    key = fmt, unit, bool(packed), tuple(w.shape), w.float().numpy().tobytes()
                    if key not in _STAGE1_BLOBS:
                        _STAGE1_BLOBS[key] = encode_linear_planes(w.float(), grid=grid, q256=q256, name=unit,
                            body=recipe.body, span=recipe.span, scale_plane=recipe.scale_plane,
                            window_bits=recipe.window_bits, window_seed=recipe.window_seed,
                            window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma)[0].blob
                    blob = _STAGE1_BLOBS[key]
                    ref = write(tmp_path, filename, blob)
                    catalog[fmt][unit] = dict(file=Path(filename).name, blob_sha256=ref["sha256"],
                        source_wire_sha256=ref["sha256"], blob_bytes=ref["byte_count"], identity=dict(source=tensor_identity(w), recipe=dict(q256=q256, **recipe.to_config())))
            parts.append(item | dict(wire_shard=put(f"wire-{j}/manifest.json", dict(inputs=spec | item, catalog=catalog))))
    for name, value in {"memory.max": str(16 << 30), "memory.current": "0",
                        "memory.stat": "anon 0\nfile 0\nshmem 0\nfile_dirty 0\nfile_writeback 0\n",
                        "membership": "0::/\n"}.items():
        (tmp_path / name).write_text(value)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(memory, "_host_memory_info", lambda: (32 << 30, 32 << 30))
    def guard(budget):
        return memory.CaptureMemoryGuard("cpu", cgroup_root=tmp_path, membership=tmp_path / "membership", device_bytes=budget)
    # The fixture teacher stays resident: install and release keep every layer.
    teacher = Mock(return_value=(model, profile, read_pin(tmp_path, spec["source_files"]), lambda *_: None,
                                 lambda _: None, lambda: dict(status="completed"), (0, 0), lambda: (0, 0)))
    snapshot = Mock(wraps=probe.pinned_snapshot)
    monkeypatch.setattr(probe, "streamed_teacher", teacher)
    monkeypatch.setattr(probe, "campaign_capture_guard", lambda device: guard((64 if pair else 2) << 20))
    monkeypatch.setattr(probe, "pinned_snapshot", snapshot)
    return SimpleNamespace(spec=spec, parts=parts, guard=guard, teacher=teacher, snapshot=snapshot,
                           forwards=forwards, stage=probe.stage1, model=model)


@pytest.mark.parametrize("stage1_bundle", ["lookup", "lookup_host"], indirect=True)
def test_lookup_joins_the_decoder_draw_with_deferred_serving_image(tmp_path, stage1_bundle, put):
    from prismaquant.pact_campaign_jobs import join_stage1
    from prismaquant.pact_campaign_io import embedding_catalog

    run, out, joined = stage1_bundle, tmp_path / "bundle", tmp_path / "joined"
    out.mkdir()
    run.stage(run.spec | dict(shards=run.parts), tmp_path, out, device="cpu")
    shards = [dict(r, path=str(out / r["path"])) for r in campaign_json((out / "bundle.json").read_bytes())["shards"]]
    join_stage1(run.spec | dict(shards=shards), tmp_path, joined)
    catalog = campaign_json((joined / "catalog.json").read_bytes())["catalog"]
    costs = [read_pin(joined, ref)["per_unit"] for ref in campaign_json((joined / "sensitivity.json").read_bytes())]
    choices, = [row[EMB] for row in costs if EMB in row]
    fmt = BF + "_R1024"
    assert choices[fmt]["b2"] > 0 and choices[fmt]["wire_sha256"] == catalog[fmt][EMB]["blob_sha256"]
    assert choices["BF16"]["b2"] == 0 and choices["BF16"]["wire_sha256"] is None
    # An explicit host lookup scores the raw source bytes, with no wire.
    assert choices.get("BF16_HOST", choices["BF16"]) == choices["BF16"] and "BF16_HOST" not in catalog
    assert ("BF16_HOST" in choices) == ("BF16_HOST" in read_pin(tmp_path, run.spec["plan_inputs"])["embedding"]["formats"])
    previous = {k: file_pin(joined / (k + ".json")) for k in ("catalog", "sensitivity")}
    repeated = tmp_path / "incremental"
    first = run.parts[0]["block"]
    join_stage1(run.spec | dict(previous=previous, unit_formats={first: list(costs[0][first])},
                                shards=shards[:1]), tmp_path, repeated)
    assert (repeated / "sensitivity.json").read_bytes() == (joined / "sensitivity.json").read_bytes()
    plan = read_pin(tmp_path, run.spec["plan_inputs"])
    wire = read_pin(tmp_path, run.spec["embedding_wire"])
    _, exported = embedding_catalog(plan, dict(run.spec, image=QWEN4_PLAN_IMAGE), tmp_path)
    assert exported[fmt][EMB]["blob_sha256"] == catalog[fmt][EMB]["blob_sha256"]
    wrong = put("wrong-serving-image", dict(wire, inputs=dict(wire["inputs"], image=QWEN4_IMAGE)))
    with pytest.raises(ValueError, match="differ on environment"):
        embedding_catalog(plan, dict(run.spec, embedding_wire=wrong), tmp_path)
    with pytest.raises(ValueError, match="different plan_inputs"):
        captured_trace(dict(plan, experts={}), run.spec, tmp_path)


def assert_layer_major(forwards, reverse_passes):
    """One forward pass per layer, then whole passes over both sequences from the last layer down."""
    rows = [(0, 1, 0), (2, 4, 6)]
    passes = [layer for layer, count in zip((1, 0), reverse_passes) for _ in range(count)]
    assert forwards == [(layer, row) for layer in [0, 1, *passes] for row in rows]


def test_pinned_planning_assigns_the_host_to_each_job(campaign_checkout, put, tmp_path):
    from dataclasses import asdict
    from prismaquant.pact_shard_planner import HostEnvelope, LayerCostProfile

    numeric = dict(device_arch="sm_121", dtype_contract="bf16", grouped_backend="eager",
                   image_digest="sha256:" + "a" * 64)
    hosts = [HostEnvelope(name, 128_000_000_000) for name in ("sparklina", "sparky")]
    work, out = tmp_path / "work", tmp_path / "jobs"
    (tmp_path / "model").mkdir()
    blocks = [dict(module=f"layers.{i}.dense", members=[f"proj{i}"], layer_index=i) for i in (0, 4)]
    topology = put("topo", dict(blocks=blocks))
    plan = put("plan", dict(topology_sha256=topology["sha256"], model=str(tmp_path / "model"), shared_files={},
                            fixed_members={}, stacks={}))
    for block in blocks:
        root = work / f"wire-{block['module']}-0-1"
        ref = write(root, "wire-shard.json", codec.encoded(dict(inputs=dict(block=block["module"], start=0, end=1))))
        write(root, "wire-shard.pin.json", codec.encoded(ref))
    profile = dict(plan_inputs_sha256=plan["sha256"], layers=[asdict(LayerCostProfile(1, 2, 3))] * 5, boundary_slot_bytes=1,
                   hosts=list(map(asdict, hosts)))
    scope = dict(capture=numeric, serving=numeric | dict(image_digest="b" * 64))
    spec = dict(stage="stage1", image="capture@" + numeric["image_digest"], plan_inputs=plan, topology=topology,
                numeric_scope=scope, measurement={}, work_dir=str(work), experts_per_shard=1, stage1_planning=put("profile", profile))
    jobs(spec, tmp_path, out, out)
    rows = campaign_json((out / "jobs.json").read_bytes())
    assert [(row["name"], row["placement"], row["allowed_hosts"]) for row in rows] == [
        ("b2-chunk-0-l0-0", "host:sparklina", ["sparklina"]), ("b2-chunk-1-l4-4", "host:sparky", ["sparky"])]
    assert [read_pin(out, row["spec"])["shards"][0]["block"] for row in rows] == [b["module"] for b in blocks]
    assert all(read_pin(out, row["spec"])["expected_numeric_class"] == numeric for row in rows)
    with pytest.raises(ValueError, match="plan"):
        jobs(spec | dict(stage1_planning=put("wrong", dict(profile, plan_inputs_sha256="0" * 64))), tmp_path, out, out)
    with pytest.raises(ValueError, match="host"):
        jobs(spec | dict(stage1_planning=put("foreign", dict(profile, hosts=[dict(name="other", device_bytes=1)]))),
             tmp_path, out, out)


def test_worker_observes_the_runtime_on_every_shard(tmp_path, stage1_bundle, monkeypatch):
    from prismaquant.pact_campaign_jobs import join_stage1

    run = stage1_bundle
    digest = run.spec["image"].split("@")[1]
    monkeypatch.setenv("PACT_IMAGE_DIGEST", digest)
    out = tmp_path / "observed"
    out.mkdir()
    run.stage(run.spec | dict(shards=run.parts), tmp_path, out, device="cpu")
    refs = read_pin(out, campaign_json((out / "bundle.pin.json").read_bytes()))["shards"]
    observed = dict(device_arch="cpu", grouped_backend="eager", dtype_contract="bf16", image_digest=digest)
    assert [read_pin(out, ref)["numeric_class"] for ref in refs] == [observed] * len(run.parts)
    pins = [dict(ref, path=str(out / ref["path"])) for ref in refs]
    joined = tmp_path / "joined"
    join_stage1(run.spec | dict(shards=pins, expected_numeric_class=observed), tmp_path, joined)
    assert campaign_json((joined / "catalog.json").read_bytes())["stage1_inputs"]["numeric_class"] == observed
    (tmp_path / "wrong").mkdir()
    with pytest.raises(ValueError, match="device_arch"):
        run.stage(run.spec | run.parts[0] | dict(expected_numeric_class=observed | dict(device_arch="sm_121")),
                  tmp_path, tmp_path / "wrong", device="cpu")


@pytest.mark.parametrize("batch, stages", [(2, 4), (0, 3)])  # an empty fit draw gives a batch of zero
def test_stage1_planes_keep_a_staging_buffer_for_each_call_of_a_batched_sweep(tmp_path, monkeypatch, stage1_bundle,
                                                                              batch, stages):
    # #6312 item 6: the planes kept the default three buffers, so a group of reads ahead at a batch above one took
    # pageable buffers that no guard had admitted.
    from prismaquant import hardware_tiers, pact_campaign_io

    class Placed(Exception):
        pass

    def planes(tiers, scope, device, **settings):
        raise Placed(settings)

    monkeypatch.setattr(pact_campaign_io, "campaign_experts", lambda plan: ("eager", batch))
    monkeypatch.setattr(hardware_tiers, "planes", planes)
    run, out = stage1_bundle, tmp_path / "placed"
    out.mkdir()
    with pytest.raises(Placed) as placed:
        run.stage(run.spec | dict(shards=run.parts), tmp_path, out, device="cpu")
    assert placed.value.args == (dict(stages=stages),)  # the reads ahead, one direct read and one write


def _grouped_wire_campaign(wire_campaign, tmp_path):
    from prismaquant.pact_campaign_io import NEW_CAMPAIGN_EXPERTS, campaign_fit_draw

    plan, spec, blocks, formats, logical = wire_campaign
    plan = plan | dict(experts=NEW_CAMPAIGN_EXPERTS)
    plan_pin = write(tmp_path, "grouped-plan", codec.encoded(plan))
    rc = read_pin(tmp_path, spec["route_capture"])
    rc_pin = write(tmp_path, "grouped-routes", codec.encoded(rc | dict(inputs=rc["inputs"] | dict(plan_inputs=plan_pin))))
    spec = spec | dict(plan_inputs=plan_pin, route_capture=rc_pin)
    calibration = campaign_fit_draw(plan, spec, tmp_path)[1]
    ref_dir = tmp_path / "grouped-hessian"
    ref_dir.mkdir()
    ref = wire_reference(ref_dir, Path(plan["model"]), logical, calibration,
                         {n: torch.eye(w.shape[1]) for n, w in logical.items()})
    return plan, spec | dict(hessian_reference=file_pin(ref, base=tmp_path)), blocks, formats, logical


def test_stage1_sequence_batch_validation_propagation_and_admission(
    wire_campaign, campaign_checkout, tmp_path, monkeypatch
):
    from prismaquant import hardware_tiers, pact_campaign_probe as probe
    from prismaquant.pact_campaign_io import SPARK_PLACEMENT, stage1_sequence_batch
    from prismaquant.pact_campaign_jobs import shard_rows
    from prismaquant.pact_campaign_wire import campaign_rosters

    grouped = dict(experts=dict(implementation="prismaquant_grouped", sequence_batch=8))
    eager = dict(experts=dict(implementation="eager", sequence_batch=1))
    assert stage1_sequence_batch(grouped, {}) == 8
    assert stage1_sequence_batch(grouped, {"sequence_batch": 4}) == 4
    assert stage1_sequence_batch(grouped, {"sequence_batch": 8}) == 8
    assert stage1_sequence_batch(eager, {}) == 1
    assert stage1_sequence_batch(eager, {"sequence_batch": 1}) == 1
    for bad in (True, False, None, 0, -1, 1.0, "4", 9):
        with pytest.raises(ValueError, match="sequence_batch"):
            stage1_sequence_batch(grouped, {"sequence_batch": bad})
    with pytest.raises(ValueError, match="sequence_batch"):
        stage1_sequence_batch(eager, {"sequence_batch": 2})

    grouped_campaign = _grouped_wire_campaign(wire_campaign, tmp_path)
    fmt = BF + "_R768"
    spec, part, unit, _, _ = _measure_refinement(grouped_campaign, tmp_path, monkeypatch, [fmt])
    plan, _, _, _, _ = grouped_campaign
    topology = read_pin(tmp_path, spec["topology"])
    wire_ref = file_pin(tmp_path / "wire/wire-shard.json")
    work = tmp_path / "work"
    work.mkdir()
    base_job = dict(stage="stage1", plan_inputs=spec["plan_inputs"], topology=spec["topology"],
                    refinement_domain=spec["refinement_domain"], image=QWEN4_IMAGE, experts_per_shard=1,
                    work_dir=str(work), unit_formats=part["unit_formats"])
    for bad in (True, 0, 9):
        bad_out = tmp_path / f"bad-{bad}"
        with pytest.raises(ValueError, match="sequence_batch"):
            list(shard_rows(base_job | dict(measurement=dict(sequence_batch=bad)), tmp_path, plan, topology))
        with pytest.raises(ValueError, match="sequence_batch"):
            jobs(base_job | dict(measurement=dict(sequence_batch=bad)), tmp_path, bad_out, bad_out)
        assert not (bad_out / "jobs.json").exists()
    assert list(shard_rows(base_job | dict(measurement=dict(sequence_batch=4)), tmp_path, plan, topology))

    for label, job_extra, row_inputs in (
        ("single", {}, dict(part, wire_shard=dict(wire_ref))),
        ("bundled", {"layers_per_shard": 1}, dict(shards=[dict(part, wire_shard=dict(wire_ref))])),
    ):
        jout = tmp_path / f"jobs-{label}"
        row = dict(name=f"s0-{label}", inputs=row_inputs, platform="aarch64-cuda", placement=SPARK_PLACEMENT)
        jobs(base_job | job_extra | dict(measurement=dict(sequence_batch=4)), tmp_path, jout, jout, shard_row=row)
        job_entry, = campaign_json((jout / "jobs.json").read_bytes())
        assert (label == "bundled") == (str(work.resolve() / "b2-bundles") in job_entry["argv"][-1])
        payload = read_pin(jout, job_entry["spec"])
        assert payload["sequence_batch"] == 4 and (label == "bundled") == ("shards" in payload)
        assert all(sub["sequence_batch"] == 4 for sub, *_ in campaign_rosters(plan, topology, payload, "Stage 1", tmp_path))

    # Fail fast before loading the teacher when stage1 receives an invalid override.
    teacher_calls = []
    real_teacher = probe.streamed_teacher
    monkeypatch.setattr(probe, "streamed_teacher", lambda *a, **kw: (teacher_calls.append(1), real_teacher(*a, **kw))[1])
    for bad in (True, 0, 9):
        bad_s1 = tmp_path / f"s1-bad-{bad}"
        bad_s1.mkdir()
        with pytest.raises(ValueError, match="sequence_batch"):
            probe.stage1(spec | part | dict(wire_shard=wire_ref, sequence_batch=bad), tmp_path, bad_s1, device="cpu")
    assert teacher_calls == []

    # Reduced sequence_batch lowers _admit_stage1_window recompute charge, updates planes/LayerMajor/measure_b2, and keeps B2 consistent.
    monkeypatch.setattr(probe, "stage1_fit_draw",
                        lambda *a, **kw: (torch.arange(24, dtype=torch.long).reshape(8, 3) % 64, None))
    seen_admit, seen_stages, seen_lm, seen_b2_batches = {}, {}, {}, {}
    orig_admit, orig_planes, orig_lm, orig_b2 = probe._admit_stage1_window, hardware_tiers.planes, probe.LayerMajor, probe.measure_b2
    active = [None]
    monkeypatch.setattr(probe, "_admit_stage1_window",
                        lambda g, w, r, f: (seen_admit.setdefault(active[0], r), orig_admit(g, w, r, f))[1])
    monkeypatch.setattr(hardware_tiers, "planes",
                        lambda *a, **kw: (seen_stages.setdefault(active[0], kw["stages"]), orig_planes(*a, **kw))[1])
    monkeypatch.setattr(probe, "LayerMajor",
                        lambda *a, **kw: (seen_lm.setdefault(active[0], kw["batch"]), orig_lm(*a, **kw))[1])
    monkeypatch.setattr(probe, "measure_b2",
                        lambda *a, **kw: (seen_b2_batches.setdefault(active[0], []).append(kw["batch"]), orig_b2(*a, **kw))[1])

    b2 = {}
    for label, extra in ((None, {}), (8, {"sequence_batch": 8}), (4, {"sequence_batch": 4}),
                         (3, {"sequence_batch": 3}), (1, {"sequence_batch": 1})):
        active[0] = label
        dest = tmp_path / f"run-{label}"
        dest.mkdir()
        probe.stage1(spec | part | dict(wire_shard=wire_ref, **extra), tmp_path, dest, device="cpu")
        cost = read_pin(dest, read_pin(dest, file_pin(dest / "shard.json"))["sensitivity"])
        b2[label] = cost["per_unit"][unit][fmt]["b2"]
        assert ("sequence_batch" not in cost) if label in (None, 8) else (type(cost.get("sequence_batch")) is int and cost["sequence_batch"] == label)
    assert seen_admit[None] == seen_admit[8]
    assert seen_admit[1] < seen_admit[3] < seen_admit[4] < seen_admit[8]
    assert seen_admit[8] == 2 * seen_admit[4]
    assert seen_stages == {None: 10, 8: 10, 4: 6, 3: 5, 1: 3}
    assert seen_lm == {None: 8, 8: 8, 4: 4, 3: 3, 1: 1}
    assert all(bs == [seen_lm[k]] for k, bs in seen_b2_batches.items())
    assert b2[None] > 0
    for label in (8, 4, 3, 1):
        assert b2[label] == pytest.approx(b2[None], rel=1e-2)


def test_join_stage1_pins_sequence_batch_and_allows_wire_repair(
    wire_campaign, campaign_checkout, tmp_path, monkeypatch
):
    from prismaquant import pact_campaign_probe as probe, pact_campaign_wire as wire
    from prismaquant.pact_campaign_jobs import join_stage1
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin

    grouped_campaign = _grouped_wire_campaign(wire_campaign, tmp_path)
    grouped_plan = grouped_campaign[0]
    fmt1, fmt2 = BF + "_R768", BF + "_R640"
    spec, part, unit, _, _ = _measure_refinement(grouped_campaign, tmp_path, monkeypatch, [fmt1, fmt2])
    wire_ref = file_pin(tmp_path / "wire/wire-shard.json")
    both = {unit: [fmt1, fmt2]}

    def run_shard(label, fmt, extra):
        dest = tmp_path / f"shard-{label}"
        dest.mkdir()
        probe.stage1(spec | dict(block=part["block"], start=part["start"], end=part["end"],
                                 unit_formats={unit: [fmt]}, wire_shard=wire_ref, **extra),
                     tmp_path, dest, device="cpu")
        return dest, file_pin(dest / "shard.json")

    d1_omitted, s1_omitted = run_shard("1-omit", fmt1, {})
    _, s2_omitted = run_shard("2-omit", fmt2, {})
    _, s1_def = run_shard("1-def8", fmt1, {"sequence_batch": 8})
    _, s2_def = run_shard("2-def8", fmt2, {"sequence_batch": 8})
    d1_4, s1_4 = run_shard("1-b4", fmt1, {"sequence_batch": 4})
    _, s2_4 = run_shard("2-b4", fmt2, {"sequence_batch": 4})
    d1_1, s1_1 = run_shard("1-b1", fmt1, {"sequence_batch": 1})

    # Omitted and explicit default share the exact same draw digest and omit sequence_batch from stage1_inputs.
    j_omit, j_mixed_def = tmp_path / "j-omit", tmp_path / "j-mixed-def"
    join_stage1(spec | dict(unit_formats=both, shards=[s1_omitted, s2_omitted]), tmp_path, j_omit)
    join_stage1(spec | dict(unit_formats=both, shards=[s1_def, s2_omitted]), tmp_path, j_mixed_def)
    cat_omit = campaign_json((j_omit / "catalog.json").read_bytes())
    cat_def = campaign_json((j_mixed_def / "catalog.json").read_bytes())
    assert cat_omit["stage1_draw_sha256"] == cat_def["stage1_draw_sha256"]
    assert "sequence_batch" not in cat_omit["stage1_inputs"] and "sequence_batch" not in cat_def["stage1_inputs"]

    # Matching non-default 4 + 4 joins cleanly with a distinct draw digest and recorded stage1_inputs.
    j_4 = tmp_path / "j-4"
    join_stage1(spec | dict(unit_formats=both, shards=[s1_4, s2_4], sequence_batch=4), tmp_path, j_4)
    cat_4 = campaign_json((j_4 / "catalog.json").read_bytes())
    assert cat_4["stage1_inputs"]["sequence_batch"] == 4
    assert cat_4["stage1_draw_sha256"] != cat_omit["stage1_draw_sha256"]

    # Mismatched shard batches and join-spec batch fail closed.
    for pair in ([s1_4, s2_def], [s1_4, s2_omitted], [s1_def, s2_4], [s1_omitted, s2_4]):
        with pytest.raises(ValueError, match="shards used different Stage 1 sequence_batch"):
            join_stage1(spec | dict(unit_formats=both, shards=pair), tmp_path, tmp_path / "bad-pair")
    with pytest.raises(ValueError, match="join sequence_batch differs from Stage 1 draw"):
        join_stage1(spec | dict(unit_formats=both, shards=[s1_4, s2_4], sequence_batch=8), tmp_path, tmp_path / "bad-spec")

    # Tampered sensitivity.json sequence_batch (missing, bool True for 1, explicit null, or explicit default) fails closed.
    drop = object()
    for label, sdir, sref, fmt, replacement_val in (
        ("missing", d1_4, s1_4, fmt1, drop),
        ("bool", d1_1, s1_1, fmt1, True),
        ("null", d1_omitted, s1_omitted, fmt1, None),
        ("default", d1_omitted, s1_omitted, fmt1, 8),
    ):
        sdoc = read_pin(tmp_path, sref)
        cdoc = read_pin(sdir, sdoc["sensitivity"])
        cdoc = {k: v for k, v in cdoc.items() if k != "sequence_batch"} if replacement_val is drop else cdoc | {"sequence_batch": replacement_val}
        cref = write(sdir, f"sens-{label}.json", codec.encoded(cdoc))
        write(sdir, f"shard-{label}.json", codec.encoded(sdoc | dict(sensitivity=cref)))
        with pytest.raises(ValueError, match="wrong B2 measurement scope or protocol"):
            join_stage1(spec | dict(unit_formats={unit: [fmt]}, shards=[file_pin(sdir / f"shard-{label}.json")]),
                        tmp_path, tmp_path / f"bad-{label}")

    # Incremental join refuses mixing a prior default-8 draw with a batch-4 shard.
    prev_def = {k: file_pin(j_omit / f"{k}.json") for k in ("catalog", "sensitivity")}
    with pytest.raises(ValueError, match="shards used different calibration or source"):
        join_stage1(spec | dict(previous=prev_def, unit_formats={unit: [fmt1]}, shards=[s1_4]),
                    tmp_path, tmp_path / "bad-inc")

    # Replacement wire shard (no sequence_batch) joins cleanly onto a batch-4 catalog and preserves batch-4 metadata.
    prev_4 = {k: file_pin(j_4 / f"{k}.json") for k in ("catalog", "sensitivity")}
    repair = tmp_path / "repair-b4"
    runtime = load_tessera_serving_runtime_pin()
    producer = dict(platform="aarch64-cuda", image=QWEN4_IMAGE, gpu_arch="sm_121",
                    tessera_commit=runtime.producer_commit, contract_sha256=runtime.contract_sha256)
    monkeypatch.setattr(wire, "_wire_provenance", lambda *_: producer)
    wire.wire_shard(spec | dict(block=part["block"], start=part["start"], end=part["end"],
                                unit_formats={unit: [fmt1]}, prior_catalog=prev_4["catalog"]),
                    tmp_path, repair, device="cpu")
    rep_doc = campaign_json((repair / "wire-shard.json").read_bytes())
    assert "sequence_batch" not in rep_doc["inputs"]
    merged = tmp_path / "merged-b4"
    join_stage1(spec | dict(previous=prev_4, unit_formats={unit: [fmt1]},
                            wire_shards=[file_pin(repair / "wire-shard.json")]),
                tmp_path, merged)
    cat_merged = campaign_json((merged / "catalog.json").read_bytes())
    assert cat_merged["stage1_inputs"]["sequence_batch"] == 4
    assert cat_merged["stage1_draw_sha256"] == cat_4["stage1_draw_sha256"]

    # Direct cost_table pricing rejects mixed, null/bool/non-positive, and >= default sequence_batch records.
    base_cost = dict(plan_inputs_sha256="a"*64, weights_sha256="b"*64, routing_traces_sha256=None,
                     fit_ids_sha256="d"*64, total_seqs=2, k_probes=1, seed_base=42, seq_len=2,
                     token_scope="all", gate_estimator="swiglu_finite_delta_v1", probe_distribution="rademacher", temperature=1., components=["W", "A", "WA"])
    receipt = SimpleNamespace(scope=SimpleNamespace(profile_sha256="a"*64, checkpoint_sha256="b"*64,
                              routing_trace_sha256=None), evidence={"fit_ids": SimpleNamespace(sha256="d"*64)})
    def cpin(tag, u, extra):
        return write(tmp_path, f"ct-{tag}.json", codec.encoded(base_cost | dict(per_unit={u: {fmt1: {"b2": 1.}}}) | extra))
    assert set(cost_table({"sensitivity": [cpin("o1", "u1", {}), cpin("o2", "u2", {})]}, tmp_path, receipt)) == {"u1", "u2"}
    assert set(cost_table({"sensitivity": [cpin("b4a", "u1", {"sequence_batch": 4}), cpin("b4b", "u2", {"sequence_batch": 4})]},
                          tmp_path, receipt, plan=grouped_plan)) == {"u1", "u2"}
    for tag, extra in (("mix-omit", {}), ("mix-b2", {"sequence_batch": 2})):
        with pytest.raises(ValueError, match="different probes"):
            cost_table({"sensitivity": [cpin(f"{tag}-a", "u1", {"sequence_batch": 4}), cpin(f"{tag}-b", "u2", extra)]},
                       tmp_path, receipt, plan=grouped_plan)
    for tag, bad in (("null", None), ("bool", True), ("zero", 0), ("neg", -1), ("str", "4"), ("def", 8), ("hi", 9)):
        with pytest.raises(ValueError, match="invalid B2 sequence_batch"):
            cost_table({"sensitivity": [cpin(f"bad-{tag}", "u1", {"sequence_batch": bad})]},
                       tmp_path, receipt, plan=grouped_plan)


@pytest.mark.parametrize("stage1_bundle", ["static"], indirect=True)
def test_stage1_reduces_static_scales_once_per_stack(tmp_path, monkeypatch, stage1_bundle):
    from prismaquant import joint_served_activation, pact_campaign_probe, perturbed_x_cache

    reduce = Mock(wraps=source_activation_scales)
    monkeypatch.setattr(pact_campaign_probe, "source_activation_scales", reduce)
    monkeypatch.setattr(joint_served_activation, "bind_joint_served_quantizer", lambda *a, **kw: registered_quantizer())
    monkeypatch.setattr(perturbed_x_cache, "_activation_qdq", lambda x, *a, **kw: x)
    run, out = stage1_bundle, tmp_path / "scaled"
    out.mkdir()
    run.stage(run.spec | {"shards": [run.parts[i] for i in (1, 3, 2, 4)]}, tmp_path, out, device="cpu")
    refs = read_pin(out, read_pin(out, file_pin(out / "bundle.pin.json")))["shards"]
    actual = {}
    for ref in refs:
        cost = read_pin((out / ref["path"]).parent, read_pin(out, ref)["sensitivity"])
        actual.update({n: menu[FP4 + "_R1024"]["input_global_scale"] for n, menu in cost["per_unit"].items()})
    assert actual == {f"layers.{layer}.experts.{expert}.{role}": value
                      for layer, scales in enumerate(((2., 4.), (1., 8.))) for expert in range(2)
                      for role, value in zip(("gate", "up"), scales)}
    assert [c.args[1]["module"] for c in reduce.call_args_list] == ["layers.0.experts", "layers.1.experts"]


def test_stage1_bundle_matches_single_shards(tmp_path, monkeypatch, stage1_bundle):
    from prismaquant.pact_campaign_jobs import join_stage1

    run = stage1_bundle
    single, bundled = [], tmp_path / "bundled"
    for i, part in enumerate(run.parts):
        out = tmp_path / f"single-{i}"
        out.mkdir()
        run.stage(run.spec | part, tmp_path, out, device="cpu")
        single.append(file_pin(out / "shard.json"))
    for call in (run.teacher, run.snapshot):
        call.reset_mock()
    run.forwards.clear()
    prior, released = [], []
    grad = torch.autograd.grad
    def track_grads(*args, **kwargs):
        grads = grad(*args, **kwargs)
        prior.extend(weakref(g) for g in grads)
        return grads
    def check_prior(*_):
        if prior:
            released.append(all(g() is None for g in prior))
    monkeypatch.setattr(torch.autograd, "grad", track_grads)
    bundled.mkdir()
    with run.model.register_forward_pre_hook(check_prior):
        run.stage(run.spec | {"shards": run.parts}, tmp_path, bundled, device="cpu")
    assert released and all(released)
    assert run.teacher.call_count == run.snapshot.call_count == 1
    assert_layer_major(run.forwards, reverse_passes=[1, 1])
    refs = read_pin(bundled, read_pin(bundled, file_pin(bundled / "bundle.pin.json")))["shards"]
    assert [ref["sha256"] for ref in refs] == [ref["sha256"] for ref in single]
    expected_counts = [[2], [2, 2], [1, 1], [0, 0], [2, 2]]
    for i, ref in enumerate(refs):
        directory = (bundled / ref["path"]).parent
        manifest = read_pin(bundled, ref)
        assert read_pin(directory, file_pin(directory / "shard.pin.json"))["sha256"] == ref["sha256"]
        if i < len(expected_counts):
            cost = read_pin(directory, manifest["sensitivity"])
            assert list(cost["sequences_with_gradient"].values()) == expected_counts[i]
            costs = [cell["b2"] for menu in cost["per_unit"].values() for cell in menu.values()]
            if any(expected_counts[i]):
                assert max(costs) > 0
            else:
                assert set(costs) == {0.0}
        else:
            assert "sensitivity" not in manifest
    flat = [ref | {"path": str(bundled / ref["path"])} for ref in refs]
    for shards, name in ((single, "joined-single"), (flat, "joined-bundle")):
        join_stage1(run.spec | {"shards": shards}, tmp_path, tmp_path / name)
    assert (tmp_path / "joined-single/catalog.json").read_bytes() == (tmp_path / "joined-bundle/catalog.json").read_bytes()
    doc = read_pin(tmp_path, flat[0])
    partial_pair = dict(doc, inputs=dict(doc["inputs"], fit_trace=run.spec["fit_ids"]))
    with pytest.raises(ValueError, match="gate_trace"):
        join_stage1(run.spec | {"shards": [write(tmp_path, "partial.json", codec.encoded(partial_pair))]},
                    tmp_path, tmp_path / "partial-join")
    fixed, layer_calls = tmp_path / "fixed-only", len(run.forwards)
    run.stage(run.spec | {"shards": run.parts[-1:]}, tmp_path, fixed, device="cpu")
    assert run.teacher.call_count == 2 and len(run.forwards) == layer_calls
    assert read_pin(fixed, read_pin(fixed, file_pin(fixed / "bundle.pin.json")))["shards"][0]["sha256"] == single[-1]["sha256"]


@pytest.mark.parametrize("stage1_bundle", ["fp8_alias"], indirect=True)
def test_stage1_wave_prices_both_operators_on_one_physical_render(stage1_bundle, tmp_path, monkeypatch):
    from prismaquant import pact_campaign_wire as wire, pact_campaign_workspace as workspace

    run = stage1_bundle
    item = run.parts[0]
    unit = item["block"]
    spec = run.spec | item
    source = tmp_path / item["wire_shard"]["path"]
    shard = read_pin(tmp_path, item["wire_shard"])
    catalog = shard["catalog"]
    fmt = FP8 + "_R2048"
    alias = fmt + "@e4m3_per_row_unfloored_t2"
    assert catalog[fmt][unit]["blob_sha256"] == catalog[alias][unit]["blob_sha256"]
    decode, space = Mock(wraps=wire._decode_role), Mock(wraps=workspace.stage1_space)
    monkeypatch.setattr(wire, "_decode_role", decode)
    monkeypatch.setattr(workspace, "stage1_space", space)
    def measure(inputs, label):
        decode.reset_mock()
        space.reset_mock()
        dest = tmp_path / label
        dest.mkdir()
        run.stage(inputs, tmp_path, dest, device="cpu")
        return campaign_json((dest / "sensitivity.json").read_bytes())
    reference = measure(spec, "legacy")
    assert decode.call_count == space.call_count == len(catalog)
    cells = reference["per_unit"][unit]
    assert cells[fmt]["b2"] != cells[alias]["b2"]
    catalog[alias][unit]["file"] = catalog[fmt][unit]["file"]
    shared = write(source.parent, "shared.json", codec.encoded(shard))
    assert measure(spec | dict(wire_shard=shared | dict(path=str(source.parent / shared["path"]))), "shared") == reference
    assert decode.call_count == space.call_count == len(catalog) - 1


@pytest.mark.parametrize("stage1_bundle", ["fp8_alias"], indirect=True)
def test_join_stage1_binds_every_b2_candidate_to_its_wire(stage1_bundle, tmp_path):
    from prismaquant.pact_campaign_jobs import join_stage1

    run = stage1_bundle
    out = tmp_path / "bundle"
    out.mkdir()
    run.stage(run.spec | {"shards": run.parts}, tmp_path, out, device="cpu")
    refs = [file_pin(out / r["path"]) for r in read_pin(out, file_pin(out / "bundle.json"))["shards"]]
    join_stage1(run.spec | {"shards": refs}, tmp_path, tmp_path / "complete")
    root = Path(refs[0]["path"]).parent
    shard = read_pin(root, refs[0])
    fmt = FP8 + "_R2048@e4m3_per_row_unfloored_t2"
    for fault, reason in (("missing", "incomplete B2 format menu"), ("wrong", "B2 wire differs"),
                          ("legacy", "gate_estimator"), ("linear", "gate_estimator"),
                          ("scale", "scale_group_k differs from plan_inputs")):
        cost = read_pin(root, shard["sensitivity"])
        assert cost["gate_estimator"] == "swiglu_finite_delta_v1"
        if fault == "legacy":
            del cost["gate_estimator"]
        elif fault == "linear":
            cost["gate_estimator"] = "linear"
        rows = cost["per_unit"][run.parts[0]["block"]]
        if fault == "missing":
            del rows[fmt]
        elif fault == "wrong":
            rows[fmt]["wire_sha256"] = "f" * 64
        changed = shard | dict(sensitivity=write(root, fault + "-cost.json", codec.encoded(cost)))
        if fault == "scale":
            changed["inputs"] = shard["inputs"] | dict(scale_group_k=32)
        write(root, fault + ".json", codec.encoded(changed))
        dest = tmp_path / fault
        with pytest.raises(ValueError, match=reason):
            join_stage1(run.spec | {"shards": [file_pin(root / (fault + ".json")), *refs[1:]]}, tmp_path, dest)
        assert not (dest / "catalog.json").exists() and not (dest / "sensitivity.json").exists()


@pytest.mark.parametrize("stage1_bundle", ["on_policy"], indirect=True)
def test_stage1_publishes_verified_trace_pair_in_costs_and_catalog(tmp_path, stage1_bundle):
    from prismaquant.pact_campaign_jobs import join_stage1

    run = stage1_bundle
    binding = {key + "_sha256": file_sha256hex(tmp_path / run.spec[key]["path"]) for key in ("fit_trace", "gate_trace")}
    bundle = tmp_path / "bundled"
    bundle.mkdir()
    run.stage(run.spec | {"shards": run.parts}, tmp_path, bundle, device="cpu")
    refs = read_pin(bundle, read_pin(bundle, file_pin(bundle / "bundle.pin.json")))["shards"]
    shards = [ref | {"path": str(bundle / ref["path"])} for ref in refs]
    joined = tmp_path / "joined"
    join_stage1(run.spec | {"shards": shards}, tmp_path, joined)
    assert binding.items() <= campaign_json((joined / "catalog.json").read_bytes()).items()
    costs = [read_pin(joined, ref) for ref in campaign_json((joined / "sensitivity.json").read_bytes())]
    assert costs and all(binding.items() <= cost.items() for cost in costs)
    assert any(cell["b2"] > 0 for cost in costs for menu in cost["per_unit"].values() for cell in menu.values())


def test_stage1_prices_completion_logits_and_the_join_requires_the_same_scope(tmp_path, monkeypatch, stage1_bundle):
    """#6450: a fit file with ``completion_mask`` prices B2 over completion logits; ``token_scope: all`` opts out."""
    from prismaquant import pact_campaign_io as io, pact_campaign_probe as probe
    from prismaquant.pact_campaign_jobs import join_stage1

    run, reader = stage1_bundle, io.read_tensors
    completion = torch.tensor([[False, True, True], [False, False, True]])  # Logits [[0, 1], [1]] are priced.
    assert completion.shape == reader(tmp_path, run.spec["fit_ids"])["input_ids"].shape

    def masked(base, ref):  # The fit file of an on-policy trace carries its completion mask.
        tensors = reader(base, ref)
        return tensors | {"completion_mask": completion} if ref["sha256"] == run.spec["fit_ids"]["sha256"] else tensors

    def stage(name, **request):
        out = tmp_path / name
        out.mkdir()
        run.stage(run.spec | request | {"shards": run.parts}, tmp_path, out, device="cpu")
        refs = read_pin(out, campaign_json((out / "bundle.pin.json").read_bytes()))["shards"]
        costs = [read_pin(out / Path(ref["path"]).parent, shard["sensitivity"])
                 for ref in refs if "sensitivity" in (shard := read_pin(out, ref))]
        return costs, [ref | {"path": str(out / ref["path"])} for ref in refs]

    def mask_reads(on):
        for module in (probe, io):
            monkeypatch.setattr(module, "read_tensors", masked if on else reader)

    unmasked, plain_shards = stage("all")
    join_stage1(run.spec | {"shards": plain_shards}, tmp_path, tmp_path / "joined-plain")
    mask_reads(True)
    scored, shards = stage("completion")
    opted_out, opted_shards = stage("opt-out", token_scope="all")
    assert {c["token_scope"] for c in unmasked} == {c["token_scope"] for c in opted_out} == {"all"}
    assert {(c["token_scope"], c["completion_tokens"]) for c in scored} == {("completion", 3)}
    assert [c["per_unit"] for c in opted_out] == [c["per_unit"] for c in unmasked]
    assert [c["per_unit"] for c in scored] != [c["per_unit"] for c in unmasked]
    join_stage1(run.spec | {"shards": shards}, tmp_path, tmp_path / "joined")
    join_stage1(run.spec | {"shards": opted_shards}, tmp_path, tmp_path / "joined-all")
    # Each scope of a masked draw is a draw of its own; the explicit opt-out persists for incremental joins.
    joins = {name: campaign_json((tmp_path / name / "catalog.json").read_bytes()) for name in ("joined-plain", "joined", "joined-all")}
    assert len({doc["stage1_draw_sha256"] for doc in joins.values()}) == 3
    assert joins["joined-all"]["stage1_inputs"]["token_scope"] == "all" and "token_scope" not in joins["joined"]["stage1_inputs"]
    first = run.parts[0]["block"]
    menu = {first: list(scored[0]["per_unit"][first])}
    for previous, extra, refusal in (("joined", shards, None), ("joined-all", opted_shards, None),
                                     ("joined", opted_shards, "different calibration or source"),
                                     ("joined-all", shards, "different calibration or source")):
        request = run.spec | dict(previous={k: file_pin(tmp_path / previous / (k + ".json")) for k in ("catalog", "sensitivity")},
                                  unit_formats=menu, shards=extra[:1])
        output = tmp_path / f"incremental-{previous}-{len(extra)}-{refusal is None}"
        if refusal is None:
            join_stage1(request, tmp_path, output)
        else:
            with pytest.raises(ValueError, match=refusal):
                join_stage1(request, tmp_path, output)
    for i, (request, refusal) in enumerate((
            (dict(token_scope="completion", shards=opted_shards), "join token_scope differs"),
            (dict(shards=shards[:1] + opted_shards[1:]), "shards used different Stage 1 token_scope"))):
        with pytest.raises(ValueError, match=refusal):
            join_stage1(run.spec | request, tmp_path, tmp_path / f"scope-refused-{i}")
    completion = torch.tensor([[False, True, True], [False, True, True]])  # The fit file now prices four logits.
    with pytest.raises(ValueError, match="wrong B2 measurement scope or protocol"):
        join_stage1(run.spec | {"shards": shards}, tmp_path, tmp_path / "count-refused")
    mask_reads(False)
    with pytest.raises(ValueError, match="wrong B2 measurement scope or protocol"):  # The draw has no mask now.
        join_stage1(run.spec | {"shards": shards}, tmp_path, tmp_path / "joined-refused")
    for bad in ("completion", "last"):
        with pytest.raises(ValueError, match="invalid Stage 1 token_scope"):
            stage(f"refused-{bad}", token_scope=bad)


def test_stage1_reads_only_the_installed_layer(tmp_path, stage1_bundle):
    from itertools import chain

    run = stage1_bundle
    spec, out = run.spec | {"shards": run.parts}, tmp_path / "out"

    def documents():
        out.mkdir()
        run.stage(spec, tmp_path, out, device="cpu")
        found = {p.relative_to(out): p.read_bytes() for p in out.rglob("*.json")}
        out.rename(tmp_path / f"run-{len(list(tmp_path.glob('run-*')))}")
        return found

    expected = documents()
    layers = run.model.model.layers
    tensors = [[t for t in chain(layer.parameters(), layer.buffers()) if t.is_floating_point()] for layer in layers]
    kept = [[t.clone() for t in group] for group in tensors]
    resident, observed = set(), []

    def install(i, ahead=None):
        for t, source in zip(tensors[i], kept[i], strict=True):
            t.copy_(source)
        resident.add(i)

    def release(i):
        # A released layer holds NaN. Any read of it would change a document.
        for t in tensors[i]:
            t.fill_(float("nan"))
        resident.discard(i)

    for i, layer in enumerate(layers):
        release(i)
        layer.experts.register_forward_pre_hook(lambda *_, i=i: observed.append((i, sorted(resident))))
    model, profile, files, *_ = run.teacher.return_value
    run.teacher.return_value = (model, profile, files, install, release, lambda: dict(status="completed"), (0, 0),
                                lambda: (0, 0))
    assert documents() == expected
    assert observed and all(installed == [i] for i, installed in observed) and not resident


@pytest.mark.parametrize("pressure", ["capacity", "retired", "after-plan", "disk"])
def test_stage1_format_waves_preserve_every_pin(tmp_path, monkeypatch, capsys, stage1_bundle, pressure):
    from prismaquant import memory_management as memory, pact_campaign_probe as probe
    from prismaquant import pact_campaign_wire as wire, pact_campaign_workspace as workspace
    from prismaquant.pact_campaign_jobs import join_stage1

    run = stage1_bundle
    spec = run.spec | {"shards": run.parts}
    out = tmp_path / "bundle"
    joined = tmp_path / "join"
    waves, renders, releases, spaces = [], [], [], []
    decoded = Counter()
    plan, decode, space = workspace.stage1_waves, wire.scored_wires, workspace.stage1_space

    def record_space(*args, **kwargs):
        request = space(*args, **kwargs)
        spaces.append(request)
        return request

    def record_waves(*args, **kwargs):
        result = plan(*args, **kwargs)
        waves.append([len(wave) for wave in result])
        return result

    def observe(*args, **kwargs):
        result = decode(*args, **kwargs)
        decoded.update(result[0].keys())
        renders.extend(weakref(t) for t in result[0].values())
        return result

    def release(device):
        assert device.type == "cpu" and all(r() is None for r in renders)
        releases.append(len(renders))
        renders.clear()

    monkeypatch.setattr(workspace, "stage1_space", record_space)
    monkeypatch.setattr(workspace, "stage1_waves", record_waves)
    monkeypatch.setattr(wire, "scored_wires", observe)
    monkeypatch.setattr(memory, "release_streamed_anchor_allocator_cache", release)

    def documents():
        out.mkdir()
        run.stage(spec, tmp_path, out, device="cpu")
        refs = read_pin(out, read_pin(out, file_pin(out / "bundle.pin.json")))["shards"]
        join_stage1(run.spec | {"shards": [r | dict(path=str(out / r["path"])) for r in refs]}, tmp_path, joined)
        return {p.relative_to(tmp_path): p.read_bytes() for root in (out, joined) for p in root.rglob("*.json")}

    expected = documents()
    assert waves == [[6], [10]]
    expected_decodes = decoded.copy()
    decoded.clear()
    out.rename(tmp_path / "control")
    joined.rename(tmp_path / "control-join")
    renders.clear()
    releases.clear()
    run.forwards.clear()
    capsys.readouterr()
    budget = 2 << 20 if pressure == "disk" else max(s.renders + max(s.decode, s.score) for s in spaces)
    homes = []
    if pressure == "disk":
        # The device refuses the planes, so they go to the declared local disk.
        import json
        from prismaquant import hardware_tiers, perturbed_x_cache
        tiers, scratch = hardware_tiers.scratch_tiers, perturbed_x_cache.ExactCotangentScratch
        monkeypatch.setattr(hardware_tiers, "scratch_tiers",
                            lambda cap, declared, **kw: tiers(cap, declared, **kw | dict(
                                fits=lambda cpu_bytes, device_bytes: device_bytes <= kw.get("beside", (0, 0))[0])))
        monkeypatch.setattr(perturbed_x_cache, "ExactCotangentScratch",
                            lambda *a, **kw: homes.append(kw["directory"]) or scratch(*a, **kw))
        monkeypatch.setenv("PRISMAQUANT_SCRATCH_TIERS", json.dumps([dict(path=str(tmp_path), bytes_per_second=1)]))
    elif pressure != "capacity":
        mib = 1 << 20
        budget = (17 if pressure == "after-plan" else 9) * mib
        monkeypatch.setattr(workspace, "stage1_space", lambda *args, graph_bytes, **kw:
                            workspace.Stage1Space(mib, score=mib if graph_bytes else 0))
        # The first release retires the fixed wire. The second leaves 2 MiB of CUDA state.
        def reserved(_):
            retired = 2 * mib if len(releases) >= 2 else 0
            # After this run plans layer 0, 10 MiB more CUDA state forces a replan before its first wave.
            return retired + (10 * mib if pressure == "after-plan" and len(waves) >= 4 else 0)
        monkeypatch.setattr(torch.cuda, "memory_reserved", reserved)
    guard = run.guard(budget)
    monkeypatch.setattr(probe, "campaign_capture_guard", lambda _: guard)
    assert documents() == expected
    assert decoded == expected_decodes and set(decoded.values()) == {1}
    assert guard.failure is None
    # Per layer, last first: the planned waves, the renders each scored wave released, and the recomputes.
    plans, released, passes = {"capacity": ([[3, 3], [5, 5]], [6, 6, 8, 8], [2, 2]),
                               "retired": ([[6], [5, 5]], [12, 8, 8], [1, 2]),
                               "after-plan": ([[6], [10], [4, 3, 3]], [12, 6, 5, 5], [1, 3]),
                               "disk": ([[6], [10]], [12, 16], [1, 1])}[pressure]
    assert homes == ([str(tmp_path)] * 2 if pressure == "disk" else [])
    assert (pressure, waves[2:], releases, run.forwards) == (pressure, plans, [1, *released], run.forwards)
    assert_layer_major(run.forwards, reverse_passes=passes)
    # #6171: each scored wave logs its decode, the end of its decode and the end of its scoring, in that order.
    log = re.findall(r"layer \d+: (decode|decoded|scored wave,) (\d+)", capsys.readouterr().out)
    assert [step for step, _ in log] == ["decode", "decoded", "scored wave,"] * len(released)
    assert [int(n) for step, n in log if step == "decoded"] == released
    assert [int(n) for step, n in log if step == "scored wave,"] == [n for count in passes for n in reversed(range(count))]


@pytest.mark.parametrize("stage1_bundle", ["whole"], indirect=True)
def test_stage1_splits_one_physical_group_by_expert(tmp_path, monkeypatch, stage1_bundle):
    """One CPU, two layers and less than 2 MiB of tensor workspace."""
    from prismaquant import pact_campaign_probe as probe, pact_campaign_wire as wire, pact_campaign_workspace as workspace

    run = stage1_bundle
    monkeypatch.setattr(run.model.config, "vocab_size", 32)
    spec = run.spec | dict(shards=run.parts[1:3])
    spaces, singles, reservations, live, decoded = [], [], [], [], {}
    space, decode = workspace.stage1_space, wire.scored_wires

    def size(weights, records, **kwargs):
        item = space(weights, records, **kwargs)
        spaces.append(item)
        for expert in ("0", "1"):
            group = {n: w for n, w in weights.items() if n.split(".")[-2] == expert}
            if group:
                singles.append(space(group, records, **kwargs))
        return item

    def observe(*args, **kwargs):
        renders, cells = decode(*args, **kwargs)
        for key, value in renders.items():
            assert key not in decoded
            decoded[key] = value.clone()
            live.append(weakref(value))
        return renders, cells

    def measure(label):
        out = tmp_path / label
        out.mkdir()
        run.forwards.clear()
        run.stage(spec, tmp_path, out, device="cpu")
        assert all(r() is None for r in live)
        return {p.relative_to(out): p.read_bytes() for p in out.rglob("*.json")}

    monkeypatch.setattr(workspace, "stage1_space", size)
    monkeypatch.setattr(wire, "scored_wires", observe)
    expected = measure("wide")
    assert_layer_major(run.forwards, [1, 1])
    reference = decoded.copy()
    decoded.clear()
    assert len(spaces) == 2 and len(reference) == 8
    budget = max(s.renders + max(s.decode, s.score) for s in singles)
    guard = run.guard(budget)
    assert all(not s.check(guard.reservation_probe()) for s in spaces)
    check = guard._check
    def audited(label, **charge):
        if label == "Stage 1 renders and workspace":
            assert all(r() is None for r in live)
            reservations.append(charge["reserve_device_bytes"])
        return check(label, **charge)
    monkeypatch.setattr(guard, "_check", audited)
    monkeypatch.setattr(probe, "campaign_capture_guard", lambda _: guard)
    assert measure("tight") == expected
    assert_layer_major(run.forwards, [2, 2])
    assert len(reservations) == 4 and max(reservations) <= budget
    assert decoded.keys() == reference.keys() and all(torch.equal(v, decoded[k]) for k, v in reference.items())
    costs = [campaign_json(data) for path, data in expected.items() if path.name == "sensitivity.json"]
    assert sorted(sorted(c["sequences_with_gradient"].values()) for c in costs) == [[0, 0, 2, 2], [1, 1, 2, 2]]
    assert all(any(row["b2"] > 0 for menu in c["per_unit"].values() for row in menu.values()) for c in costs)


def test_stage1_bundle_refuses_invalid_rosters_and_device_budget(tmp_path, monkeypatch, stage1_bundle):
    from prismaquant import pact_campaign_probe, pact_campaign_wire

    run = stage1_bundle
    scored_wires = pact_campaign_wire.scored_wires
    spec = run.spec | {"shards": run.parts}
    out = tmp_path / "refused"
    out.mkdir()
    for change, message in ((dict(shards=[]), "empty or invalid Stage 1 shards"),
                            (dict(shards=[run.parts[0], run.parts[0]]), "overlapping Stage 1 shard members"),
                            (dict(block=run.parts[0]["block"]), "single shard fields")):
        with pytest.raises(ValueError, match=message):
            run.stage(spec | change, tmp_path, out, device="cpu")
    run.teacher.assert_not_called()
    monkeypatch.setattr(run.model.config, "vocab_size", 32768)
    monkeypatch.setattr(pact_campaign_probe, "campaign_capture_guard", lambda device: run.guard(1280 << 10))
    monkeypatch.setattr(pact_campaign_wire, "scored_wires", lambda *args: pytest.fail("decoded before admission"))
    with pytest.raises(RuntimeError, match="capture device memory refusal"):
        run.stage(spec, tmp_path, out, device="cpu")
    assert not list(out.iterdir())
    # Before any layer is installed, the guard sees the teacher's layer window.
    monkeypatch.setattr(run.model.config, "vocab_size", 4096)
    model, profile, files, install, release, attest, _, inflight = run.teacher.return_value
    run.teacher.return_value = (model, profile, files, install, release, attest, (1280 << 10, 0), inflight)
    with pytest.raises(RuntimeError, match="capture device memory refusal"):
        run.stage(spec, tmp_path, out, device="cpu")
    assert not list(out.iterdir())
    # A successor prefetch still in flight is charged to the reverse plan until it lands.
    monkeypatch.setattr(pact_campaign_wire, "scored_wires", scored_wires)
    run.teacher.return_value = (model, profile, files, install, release, attest, (0, 0), lambda: 1280 << 10)
    with pytest.raises(RuntimeError, match="capture device memory refusal"):
        run.stage(spec, tmp_path, out, device="cpu")


def test_signed_latency_decomposition_conserves_each_tick():
    from fractions import Fraction
    from prismaquant.pact_campaign_report import _point_latency_decomposition

    frontier = dict(workload=dict(unit="request", denominator=3, phases=[[4, 0], [512, 2], [1, 1]]), ticks_per_ms=7)
    point = dict(workload_ticks=12, breakdown=dict(
        blocks=[dict(isolated_ticks=[8, 5], site_ticks=[{"x": 1, "y": 3}, {"x": -2}])],
        edges=[dict(phase=1, ticks=7), dict(phase=0, ticks=-2)], checkpoint_ticks=[4, -2]))
    parts = _point_latency_decomposition(point, frontier)
    assert [parts[k + "_workload_ticks"] for k in ("isolated", "site", "boundary", "checkpoint", "commingling")] == [
        7, 2, 1, 2, 5]
    assert parts["commingling_latency_ms"] == Fraction(5, 7)
    with pytest.raises(ValueError, match="workload ticks"):
        _point_latency_decomposition(point | {"workload_ticks": 13}, frontier)


def test_balanced_decimal_cap_at_thirteen_ticks(tmp_path, put, monkeypatch):
    from prismaquant import pact_campaign, pact_v2_cli
    from tests.pact_v2_fixtures import D, historical_frontier_inputs

    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    original = historical_frontier_inputs(tmp_path)
    receipt = original["receipt"].read_json() | {"ticks_per_ms": 1}
    schedule = original["schedule"].read_json()
    for option in schedule["blocks"][0]:
        option["phase_ms"][D] = 13 if option["loss"] == 0 else 10
    pins = dict(receipt=put("receipt.json", receipt), scope=put("scope.json", receipt["scope"]),
                schedule=put("schedule.json", schedule))
    workload = dict(unit="step", phases=[[1, 1]], denominator=1)
    case = dict(objective="decode_ms", workload=workload, caps=dict(wire=1, latency_ms=20, placement=None, resident=None),
                balanced_selection=dict(loss_weight=2, max_latency_rel="CAP"))
    spec = pins | dict(limits={}, goal="frontier", cases={"case": case})

    def selected(path):
        frontier = campaign_json(path.read_bytes())
        assert sorted(p["workload_ticks"] for p in frontier["points"]) == [10, 13]
        return next(p for p in frontier["points"] if p["point_id"] == frontier["selected_point_id"])

    argv = ["--pact-goal", "frontier", "--pact-objective", "decode_ms", "--pact-wire-cap-bytes", "1",
            "--pact-latency-cap-ms", "20", "--pact-balanced-loss-weight", "2", "--pact-max-latency-rel", "0.3"]
    for flag, ref in (("commingling-receipt", pins["receipt"]), ("physical-schedule", pins["schedule"]),
                      ("expected-scope", pins["scope"]), ("workload", put("workload.json", workload))):
        argv.extend([f"--pact-{flag}", str(tmp_path/ref["path"]), f"--pact-{flag}-sha256", ref["sha256"]])
    assert pact_v2_cli.main([*argv, "--output", str(tmp_path/"cli.json")]) == 0
    expected = selected(tmp_path/"cli.json")
    assert (expected["workload_ticks"], expected["assignment"]) == (13, {"x": BF + "_R1024"})
    for name, token in (("number", b'0.3'), ("string", b'"0.3"'), ("below", b'0.29999999999999999999')):
        path = tmp_path / "solve.json"
        path.write_bytes(codec.encoded(spec).replace(b'"CAP"', token))
        campaign_main(["solve", str(path), str(tmp_path/name)])
        point = selected(tmp_path/name/"case/frontier.json")
        if name == "below":
            assert point["workload_ticks"] == 10
        else:
            assert point == expected
    case["balanced_selection"] = None
    put("null.json", spec)
    campaign_main(["solve", str(tmp_path/"null.json"), str(tmp_path/"null")])
    assert "latency_selection" not in campaign_json((tmp_path/"null/case/frontier.json").read_bytes())
    from prismaquant.pact_campaign_io import campaign_case_inputs

    with pytest.raises(ValueError, match="balanced_selection must be a mapping"):
        campaign_case_inputs(spec, case | {"balanced_selection": 2}, receipt=None, schedule=None, scope=receipt["scope"])


def test_variant_comparison_requires_tier_mapping(tmp_path):
    from prismaquant.pact_campaign_report import compare_variant_frontiers

    for invalid in ([], "fp8", {1: "fp8"}, {"a": 2}):
        with pytest.raises(ValueError, match="tier_by_variant must be a mapping"):
            compare_variant_frontiers({"a": {}, "b": {}}, tmp_path, tier_by_variant=invalid)


def test_legacy_case_named_balanced_selection(tmp_path, put, monkeypatch):
    from prismaquant import pact_campaign
    from tests.pact_v2_fixtures import historical_frontier_inputs

    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    inputs = historical_frontier_inputs(tmp_path)
    pins = {key: file_pin(inputs[key].path) for key in ("schedule", "receipt")}
    case = dict(objective="decode_ms", caps=dict(wire=1, latency_ms=0.3, placement=None, resident=None),
                workload=dict(unit="step", denominator=1, phases=[[1, 1]]))
    put("solve.json", pins | dict(scope=put("scope.json", inputs["expected_scope"]), limits={}, goal="frontier",
                                  cases={"ordinary": case, "balanced_selection": case}))
    output = tmp_path / "solve"
    campaign_main(["solve", str(tmp_path/"solve.json"), str(output)])
    ordinary = (output/"ordinary/frontier.json").read_bytes()
    assert campaign_json(ordinary)["caps"]["latency_ms"] == "5404319552844595/18014398509481984"
    assert ordinary == (output/"balanced_selection/frontier.json").read_bytes()


def _solve_job_set(tmp_path, put, monkeypatch, cases, *, work_dir=None):
    """Write a solve job set (cases in their declared order), run its case jobs in reverse, then the serial
    solve and join-solve of the same pinned spec. Returns the published jobs directory and its rows."""
    import json
    from prismaquant import pact_campaign
    from tests.pact_v2_fixtures import historical_frontier_inputs

    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    inputs = historical_frontier_inputs(tmp_path)
    pins = {key: file_pin(inputs[key].path) for key in ("schedule", "receipt")}
    case = dict(objective="decode_ms", caps=dict(wire=1, latency_ms=0.3, placement=None, resident=None),
                workload=dict(unit="step", denominator=1, phases=[[1, 1]]))
    published = tmp_path / "jobs"
    solve = pins | dict(scope=put("scope.json", inputs["expected_scope"]), limits={}, goal="frontier",
                        cases={name: case for name in cases})
    # Hand-written, so the declared case order survives; the codec would sort the keys.
    (tmp_path / "jobspec.json").write_text(json.dumps(
        dict(stage="solve", work_dir=str(work_dir or tmp_path / "work"), measurement=solve)))
    campaign_main(["jobs", str(tmp_path / "jobspec.json"), str(published)])
    rows = campaign_json((published / "jobs.json").read_bytes())
    for row in reversed(rows):  # the case jobs may finish in any order
        campaign_main(row["argv"][3:])
    campaign_main(["solve", str(published / "solve.json"), str(tmp_path / "serial")])
    campaign_main(["join-solve", str(published / "join-solve.json"), str(tmp_path / "joined")])
    return published, rows


def _tree(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def _drop_one_point(summary):
    """The summary with one of alpha's points left out, its files still on disk."""
    points = summary["cases"]["alpha"]["points"]
    points.pop(next(iter(points)))
    return summary


def test_case_labels_that_share_a_prefix_do_not_collide(tmp_path, put, monkeypatch):
    """Case specs and case results live apart, even when work_dir is the jobs directory (#5819)."""
    published, rows = _solve_job_set(tmp_path, put, monkeypatch, ("alpha", "alpha.json"), work_dir=tmp_path / "jobs")
    assert [row["name"] for row in rows] == ["solve-alpha", "solve-alpha.json"]
    assert _tree(tmp_path / "joined") == _tree(tmp_path / "serial")


def test_per_case_solve_jobs_join_to_the_serial_summary(tmp_path, put, monkeypatch):
    """One CPU solve job per case, joined in the declared order, writes the serial solve's bytes (#5819).

    The operator declares zeta before alpha, so the case jobs follow that order. The pinned solve.json,
    join-solve.json and every summary are canonical JSON, whose keys are sorted: the serial solve and the
    join both write the cases in that one canonical order.
    """
    from prismaquant import pact_campaign

    published, rows = _solve_job_set(tmp_path, put, monkeypatch, ("zeta", "alpha"))
    assert [(row["name"], row["gpus"]) for row in rows] == [("solve-zeta", 0), ("solve-alpha", 0)]
    assert _tree(tmp_path / "joined") == _tree(tmp_path / "serial")
    assert list(campaign_json((tmp_path / "joined/stage3_frontier_summary.json").read_bytes())["cases"]) == list(
        campaign_json((published / "solve.json").read_bytes())["cases"]) == ["alpha", "zeta"]
    join = campaign_json((published / "join-solve.json").read_bytes())
    roots = join["case_results"]
    empty = put("jobs/empty-solve.json", campaign_json((published / "solve.json").read_bytes()) | {"cases": {}})
    for index, (damaged, message) in enumerate((
        (dict(join, case_results=dict(reversed(roots.items()))), "in the declared order"),
        (dict(join, case_results={"zeta": roots["zeta"]}), "one case result per declared case"),
        (dict(join, case_results=roots | {"extra": roots["alpha"]}), "one case result per declared case"),
        (dict(solve={"path": "empty-solve.json", "sha256": empty["sha256"]}, case_results={}),
         "one case result per declared case"),
        (dict(join, case_results=roots | {"alpha": str(tmp_path / "serial")}), "belongs to another solve"),
        (dict(join, case_results=roots | {"alpha": "relative/dir"}), "normalized absolute directory"),
        (dict(join, extra=1), "invalid join-solve spec"),
    )):
        with pytest.raises(ValueError, match=message):
            pact_campaign.join_solve(damaged, published, tmp_path / f"join-{index}")

    alpha = Path(roots["alpha"])
    summary = alpha / "stage3_frontier_summary.json"
    original = summary.read_bytes()
    for index, (raw, message) in enumerate((
        (b"null", "must be a JSON object"), (b"[]", "must be a JSON object"),
        (codec.encoded(campaign_json(original) | {"inputs": None}), "cases are an object"),
        (codec.encoded(campaign_json(original) | {"extra": 1}), "belongs to another solve"),
        (original.replace(b'"alpha/frontier.json"', b'"alpha/./frontier.json"'), "at another path"),
        (codec.encoded(_drop_one_point(campaign_json(original))), "points differ from its frontier"),
    )):
        summary.write_bytes(raw)
        with pytest.raises(ValueError, match=message):
            pact_campaign.join_solve(join, published, tmp_path / f"join-summary-{index}")
    summary.write_bytes(original)

    frontier = alpha / "alpha" / "frontier.json"
    outside = tmp_path / "outside-frontier.json"
    outside.write_bytes(frontier.read_bytes())
    frontier.unlink()
    frontier.symlink_to(outside)  # identical bytes, but outside the case result
    with pytest.raises(OSError):
        pact_campaign.join_solve(join, published, tmp_path / "join-file-link")
    frontier.unlink()
    frontier.write_bytes(outside.read_bytes() + b" ")
    with pytest.raises(ValueError, match="differs from its pin"):
        pact_campaign.join_solve(join, published, tmp_path / "join-tampered")
    frontier.write_bytes(outside.read_bytes())
    moved = alpha.parent / "alpha-moved"
    (alpha / "alpha").rename(moved)
    (alpha / "alpha").symlink_to(moved, target_is_directory=True)
    with pytest.raises(OSError):
        pact_campaign.join_solve(join, published, tmp_path / "join-dir-link")


@pytest.mark.parametrize("stage,section", [("solve", None), ("jobs", "measurement"), ("replay", "solve"), ("solved", "inputs")])
def test_campaign_decimal_policy_slot(stage, section):
    from prismaquant.pact_campaign_io import campaign_solve_json

    cases = {"balanced_selection": {"caps": {"latency_ms": 0.3}, "balanced_selection": {"max_latency_rel": "TOKEN"}}}
    doc = {"cases": cases} if section is None else {section: {"cases": cases}}
    doc.update(stage="solve", metadata={"balanced_selection": {"max_latency_rel": 0.3}})
    parsed = campaign_solve_json(codec.encoded(doc).replace(b'"TOKEN"', b'0.30000000000000000001'), stage=stage)
    case = (parsed[section] if section else parsed)["cases"]["balanced_selection"]
    assert case["balanced_selection"] == {"max_latency_rel": "0.30000000000000000001"}
    assert case["caps"]["latency_ms"] == parsed["metadata"]["balanced_selection"]["max_latency_rel"] == 0.3


@pytest.mark.parametrize("mapped_ignore", [False, True])
def test_ple_export_arm_uses_mounted_source_config(tmp_path, monkeypatch, campaign_checkout, mapped_ignore):
    from shutil import copyfile, copytree
    from tessera import serving_parts
    from prismaquant.pact_campaign_offload import export_arm

    inputs = tmp_path / "inputs"
    fmt = BF + "_R1024"
    spec = cached_head_input(inputs, monkeypatch, arch=QWEN4_ARCH, model_type="qwen4_moe",
                             image=QWEN4_IMAGE, formats=(fmt,))
    source = tmp_path / "original"
    (inputs / "model").rename(source)
    ple = "model.ngram_embedding.weight"
    slab = source / "ple.safetensors"
    save_file({ple: torch.arange(8, dtype=torch.bfloat16)}, slab)
    replica = tmp_path / "replica" / slab.name
    replica.parent.mkdir()
    copyfile(slab, replica)
    digest = file_sha256hex(slab)
    index = write(source, "model.safetensors.index.json", codec.encoded(dict(
        weight_map={ple: slab.name, "lm_head.weight": "model.safetensors"})))
    plan = read_pin(inputs, spec["plan_inputs"]) | dict(
        model=str(source), index_sha256=index["sha256"], fixed_source_bytes={ple: 16},
        shared_files=dict(files={slab.name: dict(source=str(replica), sha256=digest)}, weight_map={ple: slab.name}, payload_bytes=16))
    source_files = read_pin(inputs, spec["source_files"]) | {slab.name: digest}
    spec["plan_inputs"] = write(inputs, "offloaded-plan.json", codec.encoded(plan))
    spec["source_files"] = write(inputs, "offloaded-source.json", codec.encoded(source_files))
    catalog = read_pin(inputs, spec["catalog"]) | {key: spec[key] for key in ("plan_inputs", "source_files")}
    spec["catalog"] = write(inputs, "offloaded-catalog.json", codec.encoded(catalog))
    spec["assignment"] = write(inputs, "selected.json", codec.encoded({"lm_head": fmt}))
    prepared = inputs / "prepared"
    body_source(spec, inputs, prepared)
    body = tmp_path / "body"
    body.mkdir()
    spec.update(shared_proof=file_pin(prepared / "shared_proof.json"), checkpoint_mounts=file_pin(prepared / "mounts.json"),
                body_source=str(body))
    body_view(spec, inputs, body)
    table = read_pin(inputs, spec["checkpoint_mounts"])
    assert {p.name for p in body.iterdir()} == table.keys() and (body / "config.json").samefile(source / "config.json")
    common = {key: spec[key] for key in ("image", "topology", "plan_inputs")}
    dest = inputs / "jobs"
    request = common | dict(stage="export-arm", work_dir=str(tmp_path / "jobs"), arms={"sample": {}},
                            measurement={k: v for k, v in spec.items() if k not in common})
    jobs(request, inputs, dest, dest)
    row, = campaign_json((dest / "jobs.json").read_bytes())
    assert (row["placement"], row["flux_submit_args"], row["gpus"]) == ("x86_64", ["--requires=x86_64"], 0)
    assert row["argv"] == ["python3", "-I", "-B", str(campaign_checkout[0] / "tools/pact_host_stage.py"), "export-arm",
                           str(dest / "export-arm-sample.json"), str(tmp_path / "jobs" / "export-arm-sample")]
    assert campaign_json((dest / "export-arm-sample.json").read_bytes())["body_source"] == str(body)
    stage1 = tmp_path / "stage1" / "bundle-0"  # Stage 1 wires, apart from the joined catalog and every pin
    catalog = read_pin(inputs, spec["catalog"])
    for units in catalog["catalog"].values():
        for record in units.values():
            for row in wire_roles(record):
                moved = stage1 / Path(row["rel_path"]).name
                moved.parent.mkdir(parents=True, exist_ok=True)
                copyfile(row["rel_path"], moved)
                row["rel_path"] = str(moved)
    scales = write(tmp_path / "scales", "input_scales.json", codec.encoded({}))
    catalog["input_scales"] = file_pin(tmp_path / "scales" / scales["path"])
    joined = write(tmp_path / "joined", "catalog.json", codec.encoded(catalog))
    cuda = request | dict(measurement=request["measurement"] | {"device": "cuda"},
                          arms={"sample": {"catalog": file_pin(tmp_path / "joined" / joined["path"])}})  # an arm's own catalog
    jobs(cuda, inputs, tmp_path / "jobs-cuda", tmp_path / "jobs-cuda")  # also runs validate_container and validate_pact_mounts
    row, = campaign_json((tmp_path / "jobs-cuda" / "jobs.json").read_bytes())
    assert (row["placement"], row["tensor_parallel"]) == ("aarch64", 1)
    assert row["argv"][:4] == ["python3", "-m", "tools.tessera_campaign_container", "--spec"]
    mounts = {m["target"]: (m["source"], m["readonly"]) for m in campaign_json(row["argv"][4].encode())["container"]["mounts"]}
    for name, entry in table.items():  # In the container, the body view is the pinned mounts at body_source.
        assert mounts[str(body / name)] == (str((prepared / entry["source"]).resolve()), True)
    assert campaign_json((tmp_path / "jobs-cuda" / "export-arm-sample.json").read_bytes())["device"] == "cuda"
    for directory in (stage1, tmp_path / "scales", tmp_path / "joined"):
        assert mounts[str(directory)] == (str(directory), True)
    # #6184: the Tessera that wrote the cached units is a declared, provisioned tree beside the pinned producer.
    from prismaquant import campaign_container_spec as container_spec
    from prismaquant.tessera_producer_tree import write_source_manifest
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin
    old = "1" * 40
    write(container_spec.TESSERA_PINS_ROOT / old / "src/tessera", "__init__.py", b"")
    cached = cuda | {"cached_producer_commit": old}
    with pytest.raises(ValueError, match="differs from its provisioned manifest"):
        jobs(cached, inputs, tmp_path / "jobs-unsealed", tmp_path / "jobs-unsealed")
    write_source_manifest(container_spec.TESSERA_PINS_ROOT / old, old)
    jobs(cached, inputs, tmp_path / "jobs-cached", tmp_path / "jobs-cached")
    assert campaign_json((tmp_path / "jobs-cached" / "export-arm-sample.json").read_bytes())["cached_producer_commit"] == old
    row, = campaign_json((tmp_path / "jobs-cached" / "jobs.json").read_bytes())
    launch = campaign_json(row["argv"][4].encode())
    cached_mount = dict(source=str(container_spec.TESSERA_PINS_ROOT / old / "src"), target="/tessera-cached-producer", readonly=True)
    assert launch["tessera_cached_producer"] == launch["env"]["PACT_CACHED_PRODUCER_COMMIT"] == old
    assert launch["container"]["mounts"].count(cached_mount) == 1
    unmounted = launch | {"container": launch["container"] | {"mounts": [m for m in launch["container"]["mounts"] if m != cached_mount]}}
    undeclared = {key: value for key, value in launch.items() if key != "tessera_cached_producer"}
    stripped = undeclared | {"env": {key: value for key, value in launch["env"].items() if key != "PACT_CACHED_PRODUCER_COMMIT"}}
    for forged, reason in ((unmounted, "missing read-only cached Tessera producer mount"),
                           (undeclared, "environment or PYTHONPATH differs"), (stripped, "overlaps the Tessera source")):
        with pytest.raises(RuntimeError, match=reason):
            container_spec.validate_pact_mounts(forged, "export-arm", forged["container"]["mounts"], campaign_checkout[0])
    from prismaquant import pact_campaign
    from tests.container_admission import ADMISSION
    from tools.tessera_campaign_container import podman_command
    checkout, commit = campaign_checkout
    argv = podman_command(launch, row["argv"][6:], cwd=str(checkout), image_id="sha256:" + "a" * 64, cidfile=tmp_path / "cid-cached",
                          admission=ADMISSION | {"source": {"checkout": str(checkout), "commit": commit}})
    assert f"type=bind,src={cached_mount['source']},dst=/tessera-cached-producer,readonly" in argv
    # The stage reads the checked tree on a host, and the mount of the launcher in a container.
    assert pact_campaign._cached_producer_tree({}) is None
    assert pact_campaign._cached_producer_tree({"cached_producer_commit": old}) == Path(cached_mount["source"])
    with pytest.raises(ValueError, match="cached_producer_commit must be a full Git SHA"):
        pact_campaign._cached_producer_tree({"cached_producer_commit": None})
    monkeypatch.setenv("PACT_IMAGE_DIGEST", "sha256:" + "0" * 64)
    assert pact_campaign._cached_producer_tree({}) is None
    for launcher, job in ((None, old), (old, None), (old, "2" * 40)):  # the job file names the launcher's commit, or none
        monkeypatch.delenv("PACT_CACHED_PRODUCER_COMMIT", raising=False)
        if launcher:
            monkeypatch.setenv("PACT_CACHED_PRODUCER_COMMIT", launcher)
        with pytest.raises(ValueError, match="cached producer commit differs from the launcher"):
            pact_campaign._cached_producer_tree({"cached_producer_commit": job} if job else {})
    assert pact_campaign._cached_producer_tree({"cached_producer_commit": old}) == container_spec.TESSERA_CACHED_PRODUCER_TARGET
    monkeypatch.delenv("PACT_IMAGE_DIGEST")
    monkeypatch.delenv("PACT_CACHED_PRODUCER_COMMIT")
    for refused, reason in ((cuda | dict(arms={"sample": {"device": "cpu"}}), "overrides campaign identity"),
                            (cuda | dict(arms={"sample": {"cached_producer_commit": old}}), "overrides campaign identity"),
                            (cuda | {"cached_producer_commit": load_tessera_serving_runtime_pin().producer_commit}, "other than the pinned producer"),
                            (cached | {"stage": "stage4"}, "only supported for export-arm"),
                            (cuda | {"cached_producer_commit": None}, "must be a full Git SHA"),
                            (request | dict(arms={"sample": {"device": "cuda"}}), "overrides campaign identity"),
                            (request | dict(measurement=request["measurement"] | {"device": "rocm"}), "cpu or cuda")):
        with pytest.raises(ValueError, match=reason):
            jobs(refused, inputs, tmp_path / "jobs-refused", tmp_path / "jobs-refused")
    with pytest.raises(ValueError, match="empty measurement job set"):
        jobs(request | dict(arms={}), inputs, tmp_path / "jobs-empty", tmp_path / "jobs-empty")
    assert not (tmp_path / "jobs-empty" / "jobs.json").exists()
    views = {}
    for alias in ("copy", "extra", "symlink", "fifo"):
        view = views[alias] = tmp_path / f"view-{alias}"
        view.mkdir()
        for name in table:
            os.link(body / name, view / name)
        if alias == "extra":
            (view / "extra.json").write_text("{}")
        else:
            (view / "config.json").unlink()
            if alias == "copy":
                copyfile(body / "config.json", view / "config.json")
            elif alias == "symlink":
                (view / "config.json").symlink_to(body / "config.json")
            else:
                os.mkfifo(view / "config.json")  # an open would block: the check must come before any read
        with pytest.raises(ValueError, match="not the body-view"):
            jobs(request | dict(measurement=request["measurement"] | {"body_source": str(view)}), inputs,
                 tmp_path / f"jobs-{alias}", tmp_path / f"jobs-{alias}")
    out = tmp_path / "export"
    export_plan(spec, inputs, out)
    with pytest.raises(ValueError, match="cpu or cuda"):
        export_arm(spec | {"device": "rocm"}, inputs, out)
    with pytest.raises(ValueError, match="require a Spark"):
        export_arm(spec | {"device": "cuda"}, inputs, out)
    for alias, view in views.items():
        with pytest.raises(ValueError, match="not the body-view"):
            export_arm(spec | {"body_source": str(view)}, inputs, out)
    mounted = body / "config.json"
    raw = mounted.read_bytes()
    mounted.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        export_arm(spec, inputs, out)
    assert not (out / "export_binding.json").exists()
    mounted.write_bytes(raw)

    if mapped_ignore:
        merge = serving_parts.merge_serving_parts

        def conflicting_checkpoint(parts, checkpoint, source, **options):
            merge(parts, checkpoint, source, **options)
            target = "model.language_model.layers.0.self_attn.qkv_proj"
            config = campaign_json((checkpoint / "config.json").read_bytes())
            quant = config["quantization_config"]
            quant["config_groups"][target] = dict(targets=[target], scheme=next(iter(quant["config_groups"].values()))["scheme"])
            quant["ignore"] = ["language_model.model.layers.0.self_attn.qkv_proj"]
            (checkpoint / "config.json").write_bytes(codec.encoded(config))
            manifest = campaign_json((checkpoint / "tessera_serving_manifest.json").read_bytes())
            manifest["modules"][target] = next(iter(manifest["modules"].values()))
            (checkpoint / "tessera_serving_manifest.json").write_bytes(codec.encoded(manifest))

        monkeypatch.setattr(serving_parts, "merge_serving_parts", conflicting_checkpoint)
        with pytest.raises(ValueError, match="both declared and ignored"):
            export_arm(spec, inputs, out)
        assert not (out / "export_binding.json").exists()
    else:
        import tessera
        exporter, run = [], subprocess.run
        monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: exporter.append((cmd, kw["env"])) or run(cmd, **kw))
        with pytest.raises(ValueError, match="needs the checked tree of its cached producer"):
            export_arm(spec | {"cached_producer_commit": old}, inputs, out)
        # #6184: a real export. A copy of the Tessera that wrote the units is their cached producer, and Tessera
        # hashes its package against the one seal of the units before it verifies them.
        copytree(Path(tessera.__file__).resolve().parent, tmp_path / "old-tree/tessera")
        export_arm(spec | {"cached_producer_commit": old}, inputs, out, cached_producer=tmp_path / "old-tree")
        (cmd, env), = exporter
        seal, = {row["identity"]["encoder_source_sha256"] for units in catalog["catalog"].values()
                 for record in units.values() for row in wire_roles(record)}
        at = cmd.index("--cached-producer-package")
        assert cmd[at:at + 4] == [cmd[at], str(tmp_path / "old-tree/tessera"), "--cached-producer-source-sha256", seal]
        assert cmd[:4] == [sys.executable, "-B", "-m", "tessera.export_serving"] and env["PYTHONDONTWRITEBYTECODE"] == "1"
        assert cmd[cmd.index("--device") + 1] == "cpu"
        assert env["PYTHONPATH"].split(os.pathsep) == [str(Path(m.__file__).resolve().parents[1])
                                                       for m in (sys.modules["prismaquant"], tessera)]
        binding = campaign_json((out / "export_binding.json").read_bytes())
        assert binding["image"] == QWEN4_IMAGE  # Stage 2 and Stage 4 serve this export on this image only (#6184)
        assert binding["manifest_sha256"] == file_sha256hex(out / "checkpoint" / "tessera_serving_manifest.json")
        assert binding["config_sha256"] == file_sha256hex(out / "checkpoint" / "config.json")


def test_an_export_serves_on_the_image_of_its_export_arm_only(tmp_path, put):
    from prismaquant.pact_campaign_io import priced_serving_image, require_export_image
    from prismaquant.pact_campaign_offload import require_wire_image

    plan, head = {"environment": {"serving": {"image": QWEN4_PLAN_IMAGE}}}, {"export_identity": {"runtime_image": QWEN4_PLAN_IMAGE}}
    new = {"image": QWEN4_IMAGE}
    for binding, planned, manifest, image, served in (
            (new, plan, {}, QWEN4_IMAGE, True), ({}, plan, head, QWEN4_PLAN_IMAGE, True),
            ({}, {}, {}, QWEN4_IMAGE, True),  # a body export of a plan with no pin: nothing names an image
            ({"image": None}, {}, {}, QWEN4_IMAGE, False),  # an explicit null is not an older binding
            (new, plan, head, QWEN4_IMAGE, False),  # the binding and the hashed manifest disagree
            ({}, {}, head, QWEN4_IMAGE, False),  # an older binding, no plan pin: the manifest names the image
            ({}, plan, {}, QWEN4_IMAGE, False), (new, plan, {}, QWEN4_PLAN_IMAGE, False)):
        with nullcontext() if served else pytest.raises(ValueError, match="export-arm used a different serving image"):
            require_export_image(binding, planned, image, manifest)
    # Prices that name no image used the one qualified image of the Stage 2 digest. package resolves that image.
    def priced(image, digest=QWEN4_PLAN_IMAGE.split("@")[1]):
        return dict(input_directory=str(tmp_path), inputs=dict(image=image, runtime_contract=contract,
                                                               scope=put(f"scope-{digest[-4:]}", {"runtime_image_digest": digest})))
    contract = write(tmp_path, "contract", installed_runtime_snapshot().raw)
    resolved = priced_serving_image(priced(None))
    assert resolved == QWEN4_PLAN_IMAGE and priced_serving_image(priced(QWEN4_IMAGE, "x")) == QWEN4_IMAGE
    with pytest.raises(ValueError, match="does not identify one qualified Tessera image"):
        priced_serving_image(priced(None, "sha256:" + "0" * 64))
    require_export_image({"image": QWEN4_PLAN_IMAGE}, {}, resolved, {})
    for binding, image in (({"image": None}, QWEN4_PLAN_IMAGE), (new, QWEN4_PLAN_IMAGE), ({"image": None}, None), ({}, None)):
        with pytest.raises(ValueError, match="export-arm used a different serving image"):
            require_export_image(binding, {}, image, {})
    # wire-mtp stays on the plan image, so its receipt names that image in the two places.
    old, upgraded = ({"capture": {"image": GLM_IMAGE}, "serving": {"image": image}} for image in (QWEN4_PLAN_IMAGE, QWEN4_IMAGE))
    plan, spec = {"environment": old}, {"image": QWEN4_IMAGE, "environment": upgraded}
    require_wire_image(plan, spec, {"image": QWEN4_PLAN_IMAGE, "environment": old})
    require_wire_image({}, {"image": QWEN4_PLAN_IMAGE}, {"image": QWEN4_PLAN_IMAGE})
    for wired in ({"image": QWEN4_IMAGE, "environment": old}, {"image": QWEN4_PLAN_IMAGE, "environment": upgraded}, {"environment": old}):
        with pytest.raises(ValueError, match="MTP wires and export-arm differ on environment"):
            require_wire_image(plan, spec, wired)
    with pytest.raises(ValueError, match="MTP wires and export-arm differ on environment"):
        require_wire_image({}, {}, {})  # no plan pin and no job image: an absent image is not an image


def test_cached_producer_flags_need_one_source_seal(tmp_path):
    from prismaquant.pact_campaign_offload import cached_producer_flags

    units = {name: {"identity": {"encoder_source_sha256": seal * 64}} for name, seal in (("q", "a"), ("k", "a"))}
    assert cached_producer_flags(units, tmp_path) == (
        "--cached-producer-package", str(tmp_path / "tessera"), "--cached-producer-source-sha256", "a" * 64)
    units["k"]["identity"]["encoder_source_sha256"] = "b" * 64  # a unit that a different Tessera wrote
    with pytest.raises(ValueError, match="more than one producer source seal"):
        cached_producer_flags(units, tmp_path)


def wire_reference(tmp_path, source, logical, calibration, h):
    from importlib.metadata import version
    from prismaquant import tessera_calibration_cache as cache

    counts, maxima = dict.fromkeys(logical, 2), dict.fromkeys(logical, 1.)
    init = dict(schema="prismaquant.pretrained_initialization.v1", scope="checkpoint_missing_state",
                status="completed", transformers_version=version("transformers"))
    census = dict(model=str(source), counts=counts, max_abs=maxima, layer_stride=1,
                  unit_shapes={n: list(w.shape) for n, w in logical.items()},
                  anchor_groups={n: [n] for n in logical}, model_load_contract=init, attention_implementation="eager",
                  capture_runtime=dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=version("transformers")))
    write(tmp_path, "census", codec.encoded(census))
    path = tmp_path / "census"
    capture = cache.capture_identity(path, calibration=calibration, max_act_rows=2,
                                     model_load_contract=init, attention_implementation="eager")
    record = cache.publish_capture(tmp_path / "capture", census_path=path, identity=capture,
        acts={n: torch.ones(2, w.shape[1]) for n, w in logical.items()}, hessians=h, counts=counts, maxima=maxima)
    policy = dict(schema="tessera.hessian_reference_load.v1", max_metadata_bytes=1 << 20,
                  max_file_bytes=1 << 20, max_hessian_bytes=1 << 20)
    ref = tmp_path / "hessian_capture.references.json"
    descriptor = cache.canonical_hessian_reference_descriptor(hessians=h, counts=counts,
        provenance=calibration | dict(hessian_role="fit"), canonical_capture=record, census_path=path, load_policy=policy)
    cache.write_hessian_reference(ref, descriptor)
    return ref


@pytest.fixture
def embedding_inputs(tmp_path, monkeypatch, put):
    from prismaquant.pact_campaign_plan import _plan_embedding, format_entry

    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    fmt, head, key = BF + "_R1024", "lm_head", EMB + ".weight"
    config = dict(architectures=[QWEN4_ARCH], model_type="qwen4_moe", vocab_size=64, hidden_size=256,
                  num_hidden_layers=1, tie_word_embeddings=False, mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)
    cfg = put("model/config.json", config)
    weights = torch.arange(64 * 256, dtype=torch.float32).sin().reshape(64, 256).bfloat16()
    source = tmp_path / "model"
    # The Qwen4ExpMTP census fixes the output projection at 2048 rows.
    save_file({key: weights.flip(0), head + ".weight": weights, MTP + ".weight": torch.eye(128).repeat(16, 1).bfloat16()},
              source / "model.safetensors")
    embedding = _plan_embedding(dict(embedding_format=fmt), config, {key: dict(dtype="BF16", shape=[64, 256])}, [], 1)
    block = dict(module=head, members=[head], candidate_formats=[[fmt, fmt]])
    topo = put("topology.json", dict(blocks=[block], fixed_wire_manifest={}))
    mtp = dict(formats={MTP: fmt}, members={MTP: [MTP]}, source_keys={MTP: MTP + ".weight"}, stacks={},
               runtime_modules={MTP: MTP}, expert_units={}, entries={MTP + ".weight": format_entry(fmt)})
    plan = dict(model=str(source), architectures=[QWEN4_ARCH], tensor_parallel=1, config_sha256=cfg["sha256"],
                index_sha256=None, topology_sha256=topo["sha256"], embedding=embedding, mtp_plan=mtp,
                source_keys={head: head + ".weight"}, producer_modules={head: head}, runtime_modules={head: "language_model.lm_head"},
                output_head_tensor=head + ".weight", format_entries={fmt: format_entry(fmt)}, stacks={}, expert_units={},
                shared_files={}, passthrough={}, fixed_members={}, fixed_entries={}, fixed_source_bytes={})
    return dict(plan_inputs=put("plan_inputs.json", plan), topology=topo, image=QWEN4_IMAGE, device="cpu",
                source_files=put("source_files.json", {"model.safetensors": file_sha256hex(source / "model.safetensors")}))


# One CPU, under 512 MiB. Check export admission with the small pinned source above.
AUTO = dict(window_source="auto_student_t5")
THRESHOLD = "window_source_kurtosis_threshold"
WINDOW = AUTO | {THRESHOLD: -2.5}
MOE = dict(stacks={"moe": {}}, expert_units={"moe.0.w1": dict(tensor="moe.0.w1.weight")})


def test_producer_evidence_preserves_nondefault_window_fields():
    from prismaquant.pact_campaign_package import _producer_evidence

    gate = dict.fromkeys(("allow_unserveable", "allow_unrouted", "unserveable_overrides", "unrouted",
                          "research_selected_decoder_only"), False)
    base = dict(serving_gate=gate, source={}, git="abc", requires_lanes=[], totals={}, vllm_fp4_predicate=dict(attested=True),
                routed_moe=dict(reason="", packed_source_tensors=[], unpacked_source_tensors=[], modules={}))
    args = (dict(tensor_parallel=1), {}, {})
    evidence = _producer_evidence(base, *args)
    assert not evidence.keys() & WINDOW.keys()
    assert _producer_evidence(base | WINDOW, *args) == evidence | WINDOW


@pytest.fixture
def policy_inputs(tmp_path, embedding_inputs):
    plan = read_pin(tmp_path, embedding_inputs["plan_inputs"])
    del plan["embedding"], plan["mtp_plan"]
    plan["output_head_tensor"] = None
    return plan, embedding_inputs | dict(source_digest_cache=str(tmp_path / "cache"))


def test_wire_embedding_stays_gaussian_on_an_auto_plan(tmp_path, put, embedding_inputs):
    from prismaquant.pact_campaign_wire import wire_embedding

    plan = read_pin(tmp_path, embedding_inputs["plan_inputs"])
    spec = embedding_inputs | dict(plan_inputs=put("plan", plan | WINDOW))
    with pytest.raises(ValueError, match="window_source"):
        wire_embedding(spec | dict(window_source="laplace"), tmp_path, tmp_path / "wrong")
    output = tmp_path / "wire"
    shard = read_pin(output, wire_embedding(spec | WINDOW, tmp_path, output))
    recipe = shard["catalog"][BF + "_R1024"][EMB]["identity"]["recipe"]
    assert recipe["body"] == "window" and not recipe.keys() & WINDOW.keys()


def test_wire_jobs_only_forward_window_options_to_mtp_and_body(tmp_path, put, campaign_checkout, embedding_inputs):
    plan = read_pin(tmp_path, embedding_inputs["plan_inputs"]) | WINDOW
    request = dict(plan_inputs=put("plan", plan), topology=embedding_inputs["topology"], image=QWEN4_IMAGE,
                   work_dir=str(tmp_path / "work"), measurement=dict(window_source="auto:gaussian,student_t:5"))
    for stage in ("wire-mtp", "wire-embedding"):
        dest = tmp_path / stage
        jobs(dict(request, stage=stage), tmp_path, dest, dest)
        row, = campaign_json((dest / "jobs.json").read_bytes())
        spec = read_pin(dest, row["spec"])
        assert {k: spec[k] for k in WINDOW if k in spec} == (WINDOW if stage == "wire-mtp" else {})


def _arm_inputs(put, plan, spec):
    capture = put("capture", dict(identity={}))
    pins = dict(plan_inputs=put("plan", plan), source_files=spec["source_files"],
                hessian_reference=put("body.references.json", dict(canonical_capture=capture)))
    return spec | pins | dict(assignment=put("assignment", {}), catalog=put("catalog", dict(
        **pins, catalog={}, input_scales=None)))


@pytest.mark.parametrize("policy,flags,manifest", [
    ({}, {}, {}),
    (dict(ldlq_sigma={"dense": 1.0}, window_source="gaussian"), {"--ldlq-sigma": "1.0"},
     dict(activation_aware=dict(ldlq_sigma=1))),
    (AUTO | {THRESHOLD: 0.5}, {"--window-source": "auto_student_t5"}, AUTO),
    (AUTO | {THRESHOLD: -1e-8}, {"--window-source": "auto_student_t5", "--window-source-kurtosis-threshold": "-1e-08"},
     AUTO | {THRESHOLD: -1e-8}),
    (WINDOW | dict(ldlq_sigma="role_aware"),
     {"--ldlq-sigma": "0.05", "--routed-ldlq-sigma": "1.0", "--window-source": "auto_student_t5",
      "--window-source-kurtosis-threshold": "-2.5"},
     WINDOW | dict(activation_aware=dict(ldlq_sigma=0.05, routed_ldlq_sigma=1.0))),
])
def test_export_arm_authenticates_capabilities_and_the_manifest(tmp_path, monkeypatch, put, policy_inputs,
                                                               policy, flags, manifest):
    import argparse
    from prismaquant.pact_campaign_offload import export_arm

    plan, spec = policy_inputs
    arm = _arm_inputs(put, plan | MOE | policy, spec)
    manifest = dict(manifest)
    probes = []
    required = set(flags) - {"--ldlq-sigma"}
    advertised = set(required)
    observed = []
    def exporter(cmd, **kw):
        assert "tessera.export_serving" in cmd
        if cmd[-1] == "--help":
            probes.append(cmd)
            return SimpleNamespace(stdout=" ".join(advertised))
        observed.append(cmd)
        dest = Path(cmd[cmd.index("--plan-json") - 1])
        config = campaign_json((tmp_path / "model/config.json").read_bytes())
        write(dest, "config.json", codec.encoded(config | dict(quantization_config=dict(config_groups={}))))
        write(dest, "model.safetensors", (tmp_path / "model/model.safetensors").read_bytes())
        write(dest, "tessera_serving_manifest.json", codec.encoded(manifest | dict(modules={})))
    monkeypatch.setattr("subprocess.run", exporter)
    export_arm(arm, tmp_path, tmp_path)
    cmd, = observed
    assert len(probes) == int(bool(required))
    parser = argparse.ArgumentParser(allow_abbrev=False, argument_default=argparse.SUPPRESS)
    for flag in ("--window-source", "--window-source-kurtosis-threshold", "--ldlq-sigma", "--routed-ldlq-sigma"):
        parser.add_argument(flag, dest=flag)
    parsed, rest = parser.parse_known_args(cmd)
    assert vars(parsed) == flags
    assert not any(arg.startswith("--window-source") or arg.endswith("ldlq-sigma") for arg in rest)
    binding = campaign_json((tmp_path / "export_binding.json").read_bytes())
    assert binding["manifest_sha256"] == codec.sha256(manifest | dict(modules={}))
    for missing in sorted(required):
        advertised.remove(missing)
        advertised.add(missing + "-other")
        with pytest.raises(ValueError, match=missing):
            export_arm(arm, tmp_path, tmp_path)
        advertised.add(missing)
    assert len(observed) == 1
    if "--routed-ldlq-sigma" in required:
        for key in (THRESHOLD, "activation_aware"):
            output = tmp_path / key
            output.mkdir()
            removed = manifest.pop(key)
            with pytest.raises(ValueError, match=THRESHOLD if key == THRESHOLD else "ldlq_sigma"):
                export_arm(arm, tmp_path, output)
            assert not (output / "export_binding.json").exists()
            manifest[key] = removed


def test_export_refuses_conflicting_mtp_inputs_and_wire_policy(tmp_path, put, policy_inputs):
    from prismaquant.pact_campaign_offload import export_arm

    plan, spec = policy_inputs
    plan = plan | WINDOW | dict(mtp_plan=MOE, ldlq_sigma="role_aware")
    arm = _arm_inputs(put, plan, spec) | dict(mtp_hessian_reference=put("mtp.references.json", {}))
    for i, (echo, sigma, window, reason) in enumerate((
        (dict(ldlq_sigma={"dense": 1}), 1, WINDOW, "ldlq_sigma differs"),
        ({THRESHOLD: 2}, 1, WINDOW, "window_source policy"),
        ({}, 0.05, WINDOW, "wire ldlq_sigma"),
        ({}, 1, AUTO, THRESHOLD),
    )):
        role = dict(identity=dict(calibration=dict(settings=dict(ldlq_sigma=sigma)),
                                  recipe=dict(body="window", plane="channel", sigma=None) | window))
        ref = put(f"mtp{i}", dict(inputs=arm | echo, catalog={"f": {"moe.0.w1": role}}))
        with pytest.raises(ValueError, match=reason):
            export_arm(arm | dict(mtp_wires=ref), tmp_path, tmp_path)


@pytest.mark.parametrize("damping", [dict(ldlq_sigma={"dense": 0.05}), {}])
def test_package_and_runtime_validate_request_echoes_before_loading_weights(tmp_path, put, monkeypatch, policy_inputs, damping):
    from prismaquant.pact_campaign_package import MANIFEST, _arm_variants
    from tools import pact_runtime_measure as measure

    plan, spec = policy_inputs
    plan = plan | WINDOW | damping
    spec["plan_inputs"] = put("plan", plan)
    doc = put(f"model/{MANIFEST}", WINDOW | dict(activation_aware=dict(ldlq_sigma=0.05 if damping else 1.0)))
    binding = put("binding", dict(plan_inputs_sha256=spec["plan_inputs"]["sha256"],
                                  source_files_sha256=spec["source_files"]["sha256"], manifest_sha256=doc["sha256"]))
    spec.update(exports=[dict(checkpoint="model", binding=binding)], checkpoint=plan["model"],
                export_binding=binding, manifest_sha256=doc["sha256"])
    priced = dict(inputs=spec, input_directory=str(tmp_path))
    monkeypatch.setattr(measure, "require_spark_host", lambda: None)
    monkeypatch.setattr(measure, "serving_identity", lambda *args: ({}, {}, b""))
    monkeypatch.setattr(measure, "readonly_files", lambda files: None)
    monkeypatch.setattr("prismaquant.pact_campaign_io.readonly_files", lambda files: None)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "test")
    for change, reason in ((dict(ldlq_sigma={"dense": 1.0}), "ldlq_sigma differs from plan_inputs"),
                           ({THRESHOLD: 1}, "window_source")):
        with pytest.raises(ValueError, match=reason):
            _arm_variants(spec | change, tmp_path, tmp_path, {}, priced, plan, {}, expected={}, pruned={},
                          fixed={}, extra_fixed=[], fixed_floor=0, residency={}, fixed_source={}, config={},
                          scratch=tmp_path, catalog=spec, stored_blobs={})
        with pytest.raises(ValueError, match=reason):
            measure._measure_arm("stage2", spec | change, tmp_path, tmp_path)


@pytest.fixture
def embedding_wire(tmp_path, put, embedding_inputs, monkeypatch):
    import tessera

    spec = put("encode.json", embedding_inputs)
    root = tmp_path / "embedding"
    with monkeypatch.context() as patch:
        patch.setattr("prismaquant.campaign_container_spec.pinned_tessera_mount",
                      lambda *a: dict(source=str(Path(tessera.__file__).resolve().parents[1])))
        campaign_main(["wire-embedding", str(tmp_path / spec["path"]), str(root)])
    pin = campaign_json((root / "wire-embedding.pin.json").read_bytes())
    assert pin["path"] == "wire-embedding.json"
    shard = read_pin(root, pin)
    assert shard["inputs"] == embedding_inputs
    row = shard["catalog"][BF + "_R1024"][EMB]
    assert row["identity"]["calibration"] is None and row["identity"]["unit"] == EMB
    blob, = root.glob("*.tessera")
    assert row["rel_path"] == row["file"] == blob.name
    assert row["blob_bytes"] == blob.stat().st_size
    assert row["blob_sha256"] == row["source_wire_sha256"] == file_sha256hex(blob)
    return dict(pin, path=str(root / pin["path"]))


def test_embedding_wire_requires_the_planned_source_and_rank_bytes(tmp_path, embedding_inputs, put):
    from prismaquant.pact_campaign_wire import wire_embedding

    spec = embedding_inputs
    plan = read_pin(tmp_path, spec["plan_inputs"])
    wrong = plan["embedding"] | dict(resident_bytes_by_rank=[1])
    for change, reason in ((dict(plan_inputs=put("no-emb", plan | dict(embedding=None))), "requires embedding"),
                           (dict(topology=put("foreign", {})), "topology"),
                           (dict(source_files=put("changed", {})), "source identity"),
                           (dict(plan_inputs=put("wrong-size", plan | dict(embedding=wrong))), "resident bytes")):
        with pytest.raises(ValueError, match=reason):
            wire_embedding(spec | change, tmp_path, tmp_path / "rejected")
        assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_embedding_wire_jobs(tmp_path, campaign_checkout, embedding_inputs, embedding_wire, device, put):
    pins = {key: embedding_inputs[key] for key in ("plan_inputs", "topology", "image")}
    measurement = dict(device=device, source_files=embedding_inputs["source_files"])
    for stage in ("wire-embedding", "export-arm"):
        dest = tmp_path / ("jobs-" + stage)
        request = dict(pins, stage=stage, work_dir=str(tmp_path / "work"), measurement=measurement)
        directory = tmp_path / "model"
        if stage == "export-arm":
            directory = Path(embedding_wire["path"]).parent
            catalog = put("joined/catalog.json", dict(catalog={}, input_scales=None))
            request.update(arms={"sample": {}}, measurement=dict(measurement, catalog=catalog, embedding_wire=embedding_wire))
        jobs(request, tmp_path, dest, dest)
        row, = campaign_json((dest / "jobs.json").read_bytes())
        spec = read_pin(dest, row["spec"])
        assert spec["device"] == device and row["argv"][-3] == stage
        if stage == "export-arm":
            assert spec["embedding_wire"] == embedding_wire
        else:
            assert not {"hessian_reference", "hout_diags"} & spec.keys()
        if device == "cpu":
            assert (row["gpus"], row["placement"]) == (0, "x86_64")
            assert row["argv"][1:4] == ["-I", "-B", str(campaign_checkout[0] / "tools/pact_host_stage.py")]
        else:
            launch = campaign_json(row["argv"][4].encode())
            assert row["placement"] == "aarch64" and launch["pact_stage"] == stage
            mounts = launch["container"]["mounts"]
            assert dict(source=str(directory), target=str(directory), readonly=True) in mounts
            assert any(m["target"] == "/tessera-producer" and m["readonly"] for m in mounts)


def embedding_arm(root, spec, monkeypatch):
    from safetensors.torch import save
    from prismaquant import pact_campaign_wire as wire
    from prismaquant.pact_campaign_io import campaign_fit_draw
    from prismaquant.tensor_digests import token_ids_int32_sha256

    monkeypatch.setattr(wire, "require_spark_host", lambda: None)
    monkeypatch.setattr("prismaquant.pact_campaign_io.readonly_files", lambda paths: all(p.is_file() for p in paths))
    plan, fit = read_pin(root, spec["plan_inputs"]), torch.tensor([[1, 2, 3]])
    model, fmt, head = Path(plan["model"]), BF + "_R1024", "lm_head"
    weights = load_file(model / "model.safetensors")
    inputs = spec | dict(source_digest_cache=str(root / "digests"), input_scales=None,
        assignment=write(root, "assignment.json", codec.encoded({head: fmt})),
        fit_ids=write(root, "fit", save(dict(input_ids=fit))),
        calibration=write(root, "cal", codec.encoded(dict(text_sha256="a"*64, fit_ids_sha256=token_ids_int32_sha256(fit), fit_tokens=3))))
    calibration = campaign_fit_draw(plan, inputs, root)[1]
    for unit, key in ((head, "hessian_reference"), (MTP, "mtp_hessian_reference")):
        weight = weights[unit + ".weight"]
        ref = wire_reference(root / unit, model, {unit: weight}, calibration, {unit: torch.eye(weight.shape[1])})
        inputs[key] = file_pin(ref)
    wires = root / "wires"
    block, = read_pin(root, spec["topology"])["blocks"]
    with wire._wire_activation(plan, inputs, root) as activation:
        receipt = wire._encode_wire_shard(plan, inputs, root, wires, "cpu", block, block["members"], [fmt], activation)
    catalog = read_pin(wires, receipt)["catalog"]
    row = catalog[fmt][head]
    row["rel_path"] = str(wires / row["file"])
    inputs["catalog"] = write(root, "catalog.json", codec.encoded(dict(inputs, catalog=catalog)))
    mtp = root / "mtp"
    pin = wire.wire_mtp(inputs, root, mtp, device="cpu")
    return inputs | dict(mtp_wires=dict(pin, path=str(mtp / pin["path"])))


def _assert_exporter_rejects_changed_wire(spec, base, output, capfd):
    from prismaquant.pact_campaign_offload import export_arm

    capfd.readouterr()
    with pytest.raises(subprocess.CalledProcessError):
        export_arm(spec, base, output)
    assert "cached unit blob size/sha256 mismatch" in capfd.readouterr().err
    assert not (output / "export_binding.json").exists()


def test_embedding_wire_refusals(tmp_path, monkeypatch, put, embedding_inputs, embedding_wire, capfd):
    from prismaquant.pact_campaign_offload import export_arm

    spec = embedding_arm(tmp_path, embedding_inputs, monkeypatch) | dict(embedding_wire=embedding_wire)
    output = tmp_path / "arm"
    export_plan(spec, tmp_path, output)
    root = Path(embedding_wire["path"]).parent
    shard = read_pin(tmp_path, embedding_wire)
    row = shard["catalog"][BF + "_R1024"][EMB]
    blob = root / row["rel_path"]
    (root / "alias.tessera").symlink_to(blob)

    def refuse(name, reason, **changes):
        pin = write(root, name, codec.encoded(shard))
        with pytest.raises(ValueError, match=reason):
            export_arm(spec | dict(embedding_wire=dict(pin, path=str(root / name))) | changes, tmp_path, output)
        assert not (output / "export_binding.json").exists()

    plan = read_pin(tmp_path, spec["plan_inputs"])
    refuse("absent", "without a planned embedding", plan_inputs=put("without", plan | dict(embedding=None)))
    refuse("wrong-pin", "SHA-256 mismatch", embedding_wire=dict(embedding_wire, sha256="0"*64))
    for field in ("plan_inputs", "topology", "source_files"):
        with monkeypatch.context() as patch:
            patch.setitem(shard["inputs"][field], "sha256", "0"*64)
            refuse(field, "differ on " + field)
    for i, path in enumerate(("../embedding/" + blob.name, str(blob), "alias.tessera")):
        with monkeypatch.context() as patch:
            patch.setitem(row, "file", path)
            patch.setitem(row, "rel_path", path)
            refuse(f"path-{i}", "regular file")
    for field, value, reason in (("blob_bytes", 1, "size or digest"), ("blob_sha256", "0"*64, "physical wire"),
                                 ("identity", row["identity"] | dict(unit="lm_head"), "identity"),
                                 ("identity", row["identity"] | dict(calibration={}), "identity")):
        with monkeypatch.context() as patch:
            patch.setitem(row, field, value)
            refuse(field + codec.sha256(value), reason)
    blob.write_bytes(bytes(blob.stat().st_size))
    _assert_exporter_rejects_changed_wire(spec, tmp_path, output, capfd)


@pytest.mark.parametrize("historical", [False, True])
def test_embedding_wire_export(tmp_path, monkeypatch, embedding_inputs, embedding_wire, historical):
    from shutil import copytree
    from tessera import cached_unit
    from tessera.source_profiles import ENCODER_SOURCE_V1
    from prismaquant.pact_campaign_offload import export_arm

    tree, current = None, Path(cached_unit.__file__).resolve().parent
    with monkeypatch.context() as patch:
        if historical:
            tree = tmp_path / "older"
            package = copytree(current, tree / "tessera")
            (package / "previous.py").write_bytes(b"")
            old = cached_unit._encoder_source_profiles(package)[ENCODER_SOURCE_V1]
            patch.setattr(cached_unit, "encoder_source_sha256", lambda: old)
        spec = embedding_arm(tmp_path, embedding_inputs, patch)
    if historical:
        spec["cached_producer_commit"] = "a" * 40
        forged = read_pin(tmp_path, embedding_wire)
        forged["catalog"][BF + "_R1024"][EMB]["identity"]["encoder_source_sha256"] = "0"*64
        root = Path(embedding_wire["path"]).parent
        pin = write(root, "third", codec.encoded(forged))
        with pytest.raises(ValueError, match="unknown embedding producer"):
            export_arm(spec | dict(embedding_wire=dict(pin, path=str(root / "third"))), tmp_path, tmp_path, cached_producer=tree)
    fresh, adopted = tmp_path / "fresh", tmp_path / "adopted"
    export_plan(spec, tmp_path, fresh)
    export_arm(spec, tmp_path, fresh, cached_producer=tree)
    run = subprocess.run

    def run_checked(cmd, **kwargs):
        assert cmd[2:4] == ["-m", "tessera.export_serving"]
        assert "--cached-producer-package" not in cmd and "--cached-producer-source-sha256" not in cmd
        cache = Path(cmd[cmd.index("--cached-units") + 1])
        manifest = read_pin(cache.parent, dict(path=cache.name, sha256=cmd[cmd.index("--cached-units-sha256") + 1]))
        if historical:
            assert manifest["schema"] == cached_unit.COMPOSED_CACHE_SCHEMA
            body, embedding = manifest["children"]
            assert body["producer_package"] == dict(path=str(package), sha256=old)
            assert embedding["producer_package"] == dict(path=str(current), sha256=cached_unit.encoder_source_sha256())
            assert set(read_pin(cache.parent, body["manifest"])["units"]) == {"lm_head", MTP}
            assert set(read_pin(cache.parent, embedding["manifest"])["units"]) == {EMB}
        else:
            assert manifest["schema"] == cached_unit.CACHE_SCHEMA and set(manifest["units"]) == {"lm_head", MTP, EMB}
        check = """
from tessera import embedding_export, export_serving, export
def refuse(*args, **kwargs):
    raise AssertionError("re-encoded the embedding")
embedding_export.encode_embedding = export_serving.encode_embedding = embedding_export.encode_linear = export.encode_linear = refuse
export_serving.main()
"""
        return run([*cmd[:2], "-c", check, *cmd[4:]], **kwargs)
    monkeypatch.setattr(subprocess, "run", run_checked)
    spec["embedding_wire"] = embedding_wire
    export_plan(spec, tmp_path, adopted)
    export_arm(spec, tmp_path, adopted, cached_producer=tree)
    for field in ("plan_inputs", "catalog"):
        read_pin(tmp_path, spec[field])
    files = {"config.json", "model.safetensors.index.json", *read_pin(tmp_path, file_pin(fresh / "export_binding.json"))["files"]}
    for name in files:
        assert (adopted / "checkpoint" / name).read_bytes() == (fresh / "checkpoint" / name).read_bytes()


@pytest.fixture
def wire_campaign(tmp_path, monkeypatch, put):
    from safetensors.torch import save
    from tessera.export_serving import partition_members
    from prismaquant import pact_campaign_wire as wire
    from prismaquant.pact_campaign_io import campaign_fit_draw
    from prismaquant.pact_campaign_plan import format_entry
    from prismaquant.tensor_digests import token_ids_int32_sha256

    gen = torch.Generator().manual_seed(5911)
    def weight(*shape):
        return torch.randn(shape, generator=gen).bfloat16()
    dense, head, stack = "model.layers.0.fused", "lm_head", "model.layers.1.experts"
    a, b = "model.layers.0.a", "model.layers.0.b"
    keys = {n: n + ".weight" for n in (a, b, head)}
    weights = {keys[a]: weight(64, 64), keys[b]: weight(32, 64), keys[head]: weight(32, 64)}
    units, logical = {}, dict(zip(keys, weights.values(), strict=True))
    packed = {role: stack + "." + role for role in ("gate_up_proj", "down_proj")}
    weights[packed["gate_up_proj"]] = weight(2, 64, 64)
    weights[packed["down_proj"]] = weight(2, 64, 32)
    for expert in range(2):
        for role, selector, group in (("gate_proj", "first_half", "w13"), ("up_proj", "second_half", "w13"),
                                      ("down_proj", "whole", "w2")):
            name = f"{stack}.{expert}.{role}"
            key = packed["down_proj" if group == "w2" else "gate_up_proj"]
            parent = weights[key][expert]
            w = parent if group == "w2" else parent.chunk(2)[int(role == "up_proj")]
            logical[name] = w
            units[name] = dict(tensor=name + ".weight", source_tensor=key, source_layout="packed",
                               source_slice=dict(expert=expert, selector=selector, transpose=False), expert=expert,
                               projection=role, group=group, rows=w.shape[0], cols=w.shape[1])
    source = tmp_path / "model"
    config = put("model/config.json", dict(architectures=[QWEN4_ARCH]))
    save_file(weights, source / "weights.safetensors")
    index = put("model/model.safetensors.index.json", dict(weight_map=dict.fromkeys(weights, "weights.safetensors")))
    formats = [BF + "_R1024", FP8 + "_R1024", FP4 + "_R896@e2m1_group16_ue4m3_dynamic_t2"]
    blocks = [dict(module=n, members=members, candidate_formats=[[f, f] for f in formats])
              for n, members in ((dense, [a, b]), (stack, list(units)))]
    topo = put("topo", dict(blocks=blocks, fixed_wire_manifest={head: formats[0]}))
    plan = dict(topology_sha256=topo["sha256"], model=str(source), stacks={stack: {"layer": 1}}, expert_units=units,
                source_keys=keys, fixed_members={head: [head]}, output_head_tensor=keys[head], shared_files={},
                producer_modules={dense: dense, head: head}, runtime_modules={dense: dense, head: head},
                tensor_parallel=2, rank_shapes={n: [len(w) // 2, w.shape[1]] for n, w in logical.items()},
                config_sha256=config["sha256"], index_sha256=index["sha256"],
                format_entries={f: format_entry(f) for f in formats})
    fit = torch.tensor([[1, 2, 3]])
    spec = dict(plan_inputs=put("plan", plan), topology=topo, source_digest_cache=str(tmp_path / "cache"),
                fit_ids=write(tmp_path, "fit", save(dict(input_ids=fit))), image=QWEN4_IMAGE,
                source_files=put("files", {"weights.safetensors": file_sha256hex(source / "weights.safetensors")}),
                routing_traces=put("traces", {}),
                calibration=put("cal", dict(text_sha256="a"*64, fit_ids_sha256=token_ids_int32_sha256(fit), fit_tokens=3)))
    gate = write(tmp_path, "gate", save(dict(input_ids=torch.tensor([[4, 5, 6]]))))
    spec["route_capture"] = put("routes", dict(inputs=dict(spec, gate_ids=gate), routing_traces=spec["routing_traces"]))
    calibration = campaign_fit_draw(plan, spec, tmp_path)[1]
    h = {n: torch.eye(w.shape[1]) for n, w in logical.items()}
    for n in (b, *[name for name, unit in units.items() if unit["expert"] == 1]):
        h[n][:16, 16:32].diagonal().fill_(.7)
        h[n][16:32, :16].diagonal().fill_(.7)
    ref = wire_reference(tmp_path, source, logical, calibration, h)
    spec["hessian_reference"] = file_pin(ref, base=tmp_path)
    def partitions(config, owner, runtime, rows, *, head_tensor):
        return partition_members(owner, list(rows), rows, [32] * (sum(rows.values()) // 32))
    monkeypatch.setattr(wire, "_dense_partitions", partitions)
    monkeypatch.setattr(wire, "require_spark_host", lambda: None)
    monkeypatch.setattr("prismaquant.pact_campaign_io.readonly_files", lambda paths: all(p.is_file() for p in paths))
    return plan, spec, blocks, formats, logical


def serial_wire_files(plan, spec, root, block, formats, weights, activation):
    from tessera.cached_unit import dense_role_input_identity, dense_role_name, encoding_input_identity, make_unit_record
    from tessera.export import encode_linear_planes
    from tessera.export_serving import cached_input_identity, grid_for, partition_members
    from tessera.wire_recipes import served_recipe
    from tools.pact_runtime_rank_frames import producer_role_rank_sizes

    catalog, rank_roles = {fmt: {} for fmt in formats}, []
    for i, name in enumerate(block["members"]):
        w = weights[name]
        routed = plan["expert_units"].get(name)
        tensor = name + ".weight"
        parts = [None] if routed else partition_members(name, [tensor], {tensor: len(w)}, [32] * (len(w) // 32))
        for fmt in formats:
            entry = plan["format_entries"][fmt]
            grid, rate = grid_for(entry["grid"]), entry["q256"]
            recipe = served_recipe(grid, rate, "routed_moe" if routed else "dense")
            extra = activation.for_unit(tensor, w.shape[1], "cpu", scale_plane=recipe.scale_plane)
            records = []
            for j, part in enumerate(parts):
                sliced = len(parts) > 1
                role = w[part.row_offset:part.row_offset + part.rows] if sliced else w
                wire_name = dense_role_name(part, len(w)) if sliced else tensor
                identity = (dense_role_input_identity(encoding_input_identity(role, tensor, grid, rate, activation=activation),
                                                      part, len(w), input_global_scale=None) if sliced else
                            cached_input_identity(None, role, tensor, routed, grid, rate, activation=activation))
                blob = encode_linear_planes(role.float(), name=wire_name, grid=grid, q256=rate,
                    body=recipe.body, span=recipe.span, scale_plane=recipe.scale_plane, window_bits=recipe.window_bits,
                    window_seed=recipe.window_seed, window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma,
                    verify=True, **extra)[0].blob
                filename = f"{i}-{j}-{fmt}.tessera"
                ref = write(root, filename, blob)
                record = make_unit_record(blob, identity, filename=filename)
                if recipe.body.name == "WINDOW":
                    from hashlib import sha256
                    from tessera.shared_alphabet import strip_shared_alphabet
                    stored, digest, _ = strip_shared_alphabet(blob)
                    record.update(stored_blob_bytes=len(stored), stored_blob_sha256=sha256(stored).hexdigest(),
                                  shared_alphabet_sha256=digest)
                rank = dict(role=routed["projection"] if routed else part.role, tensor=tensor, rows=len(role),
                            source_rows=len(w), cols=w.shape[1], cached_blob_sha256=ref["sha256"])
                sizes = producer_role_rank_sizes(plan, block["module"], name, rank, blob)
                records.append(record | dict(rel_path=filename, source_wire_sha256=ref["sha256"], rank_blob_bytes=sizes))
                rank_roles.append((name, rank, filename))
            catalog[fmt][name] = records if sliced else records[0]
    ref = write(root, "wire-shard.json", codec.encoded(dict(inputs=spec, catalog=catalog)))
    write(root, "wire-shard.pin.json", codec.encoded(ref))
    return rank_roles


@pytest.mark.parametrize("kind, cap", [("dense", None), ("routed", None), ("routed", 1)])
def test_wire_shard_serial_bytes_and_batch_schedule(wire_campaign, tmp_path, monkeypatch, kind, cap):
    from contextlib import contextmanager
    from tessera import compensate, export
    from prismaquant import pact_campaign_wire as wire
    from prismaquant.pact_campaign_io import runtime_command
    from prismaquant.tessera_reuse_authority import CANONICAL_CAPTURE
    import safetensors

    plan, spec, blocks, formats, weights = wire_campaign
    block = blocks[int(kind == "routed")]
    members = block["members"]
    spec = spec | dict(block=block["module"], start=0, end=len(members))
    if cap is not None:
        spec["moe_batch_cap"] = cap
    def source():
        return export.ActivationSource.from_capture(tmp_path / spec["hessian_reference"]["path"],
            canonical_capture=CANONICAL_CAPTURE, ldlq_block={"max_penalty": 1.01})
    expected, actual = tmp_path / "serial", tmp_path / "actual"
    reference = source()
    with reference.hessians:
        ranks = serial_wire_files(plan, spec, expected, block, formats, weights, reference)

    opens, loads, batches, factors, roles = [], [], [], [], []
    original_open, encode = safetensors.safe_open, export.encode_linears_planes
    factor, factor_chol = compensate.block_ldl, compensate._block_ldl
    @contextmanager
    def observe_open(path, **kwargs):
        with original_open(path, **kwargs) as handle:
            if kwargs.get("device") != "cpu" or Path(path).name != "weights.safetensors":
                yield handle
                return
            opens.append(path)
            def read(key):
                loads.append(key)
                weight = handle.get_tensor(key)
                if weight.ndim == 3:
                    assert all(ref() is None for ref in live_packed)
                    live_packed.append(weakref(weight))
                return weight
            yield SimpleNamespace(get_slice=handle.get_slice, get_tensor=read, keys=handle.keys)
    def batch(ws, **kw):
        metrics = [v for extra in kw["per_unit"] for v in extra.values() if isinstance(v, torch.Tensor)]
        before = [v.clone() for v in metrics]
        batches.append((tuple(kw["names"]), tuple(ws[0].shape), kw["per_unit"][0]["ldl_block"]))
        result = encode(ws, **kw)
        assert all(torch.equal(v, original) for v, original in zip(metrics, before, strict=True))
        return result
    def ldl(h, width):
        factors.append(width)
        return factor(h, width)
    def ldl_chol(c, width):
        factors.append(width)
        return factor_chol(c, width)
    def rank_sizes(argv, payload):
        roles.extend((row["unit"], row["role"], name) for name, row in payload["entries"].items())
        return runtime_command(argv, payload)
    monkeypatch.setattr(safetensors, "safe_open", observe_open)
    monkeypatch.setattr(export, "encode_linears_planes", batch)
    monkeypatch.setattr(compensate, "block_ldl", ldl)
    monkeypatch.setattr(compensate, "_block_ldl", ldl_chol)
    monkeypatch.setattr("prismaquant.pact_campaign_io.runtime_command", rank_sizes)
    sut = source()
    unit_reads, plane_calls, live_packed = Counter(), [], []
    original_read, for_unit = sut.hessians._read_and_verify, type(sut).for_unit
    def read_hessian(name):
        unit_reads[name] += 1
        return original_read(name)
    def observe_plane(self, tensor, cols, device, *, scale_plane):
        plane_calls.append((tensor, scale_plane))
        return for_unit(self, tensor, cols, device, scale_plane=scale_plane)
    monkeypatch.setattr(sut.hessians, "_read_and_verify", read_hessian)
    monkeypatch.setattr(type(sut), "for_unit", observe_plane)
    with sut.hessians:
        wire._encode_wire_shard(plan, spec, tmp_path, actual, "cpu", block, members, formats, sut)
        assert sut.hessians.receipt()["loaded_entries"] == len(members)  # Tessera D3 reuses sealed factors.
    assert [r[:2] for r in roles] == [r[:2] for r in ranks]
    def catalog(root):
        return read_pin(root, campaign_json((root / "wire-shard.pin.json").read_bytes()))
    got, serial = catalog(actual), catalog(expected)
    for fmt in formats:
        for unit in members:
            for record, old in zip(wire_roles(got["catalog"][fmt][unit]), wire_roles(serial["catalog"][fmt][unit]), strict=True):
                assert record["file"] == record["rel_path"] == record.pop("weight_wire_key") + ".tessera"
                assert (actual / record["file"]).read_bytes() == (expected / old["file"]).read_bytes()
                record.update(file=old["file"], rel_path=old["rel_path"])
    assert got == serial
    sources = {plan["expert_units"][n]["source_tensor"] if n in plan["expert_units"] else plan["source_keys"][n]
               for n in members}
    assert sorted(loads) == sorted(sources)
    assert len(opens) == (len(sources) if kind == "routed" else 1)
    assert unit_reads == dict.fromkeys(members, 1)
    assert len(set(plane_calls)) == len(plane_calls) == 2 * len(members)
    # Tessera D3 factors each Hessian once; the gate and up of one expert share their input Hessian.
    assert len(factors) == len({m.removesuffix("gate_proj").removesuffix("up_proj") for m in members})
    assert any(len(names) > 1 for names, _, _ in batches) == (cap is None)
    assert len({width for _, shape, width in batches if shape == (32, 64)}) == 2
    if cap is not None:
        for invalid in (0, True):
            with pytest.raises(ValueError, match="invalid MoE batch cap"):
                wire._encode_wire_shard(plan, spec | dict(moe_batch_cap=invalid), tmp_path, tmp_path / f"invalid-{invalid}",
                                        "cpu", block, members, formats, sut)


@pytest.mark.parametrize("kind, role_count", [("dense", 2), ("head", 1), ("routed", 1)])
def test_wire_aliases_share_encode_file_and_decode(wire_campaign, tmp_path, monkeypatch, kind, role_count):
    from safetensors.torch import save
    from tessera import export
    from prismaquant import pact_campaign_wire as wire
    from prismaquant.pact_campaign_offload import _stage_cached_units
    from prismaquant.pact_campaign_plan import format_entry

    plan, spec, blocks, _, weights = wire_campaign
    block = {"dense": blocks[0], "routed": blocks[1], "head": dict(module="lm_head", members=["lm_head"])}[kind]
    name = block["members"][0]
    base = FP4 + "_R896"
    dynamic = base + "@e2m1_group16_ue4m3_dynamic_t2"
    formats = [base, dynamic]
    plan["format_entries"].update({fmt: format_entry(fmt) for fmt in formats})
    spec = spec | dict(input_scales=write(tmp_path, "scales", save({name + ".input_global_scale": torch.tensor(2.5)})))
    encode, publish, decode, ranks = (Mock(wraps=fn) for fn in
        (export.encode_linears_planes, wire._write_role, wire._decode_role, wire._capture_rank_sizes))
    monkeypatch.setattr(export, "encode_linears_planes", encode)
    monkeypatch.setattr(wire, "_write_role", publish)
    monkeypatch.setattr(wire, "_decode_role", decode)
    monkeypatch.setattr(wire, "_capture_rank_sizes", ranks)
    directory = tmp_path / "wire"
    with wire._wire_activation(plan, spec, tmp_path) as activation:
        ref = wire._encode_wire_shard(plan, spec, tmp_path, directory, "cpu", block, [name], formats, activation)
    catalog = read_pin(directory, ref)["catalog"]
    assert encode.call_count == 1 and len(encode.call_args.args[0]) == role_count
    assert publish.call_count == len(list(directory.glob("*.tessera"))) == len(ranks.call_args.args[-1]) == role_count
    for static, other in zip(wire_roles(catalog[base][name]), wire_roles(catalog[dynamic][name]), strict=True):
        assert static["weight_wire_key"] + ".tessera" == static["file"] == other["file"]
        assert file_sha256hex(directory / static["file"]) == static["blob_sha256"] == other["blob_sha256"]
        assert static["rank_blob_bytes"] == other["rank_blob_bytes"]
    renders, cells = wire.scored_wires({name: weights[name]}, formats, directory, catalog, plan["source_keys"], {})
    assert decode.call_count == role_count and renders[name, base] is renders[name, dynamic]
    assert renders[name, base].dtype == weights[name].dtype and cells[name][base] == cells[name][dynamic]
    for fmt in formats:
        units, staged = _stage_cached_units(tmp_path / fmt, [(None, catalog, {name: fmt})])
        assert len(staged) == role_count
        for record in wire_roles(catalog[fmt][name]):
            unit = units[record["identity"]["unit"]]
            assert unit["identity"] == record["identity"] and (tmp_path / fmt / unit["file"]).read_bytes() == Path(record["file"]).read_bytes()
            if kind == "dense":
                assert unit["identity"].get("input_global_scale") == (2.5 if fmt == base else None)

    if kind == "routed":
        check_routed_alias_receipts(name, formats, catalog)


def test_stage1_refuses_sliced_static_wire_for_missing_dynamic_format(wire_campaign, tmp_path, put):
    from safetensors.torch import save
    from prismaquant.pact_campaign_plan import format_entry
    from prismaquant.pact_campaign_probe import stage1
    from prismaquant.pact_campaign_wire import wire_shard

    plan, spec, _, _, _ = wire_campaign
    topology = read_pin(tmp_path, spec["topology"])
    block = topology["blocks"][0]
    name = block["members"][0]
    static = FP4 + "_R896"
    dynamic = static + "@e2m1_group16_ue4m3_dynamic_t2"
    block["candidate_formats"] = [[fmt, fmt] for fmt in (static, dynamic)]
    spec["topology"] = put("alias-topology", topology)
    plan["format_entries"][static] = format_entry(static)
    spec.update(plan_inputs=put("alias-plan", plan | dict(topology_sha256=spec["topology"]["sha256"])),
                block=block["module"], start=0, end=1, input_scales=write(tmp_path, "scales",
                    save({name + ".input_global_scale": torch.tensor(2.5)})))
    root, dest = tmp_path / "wires", tmp_path / "stage1"
    wire_shard(spec, tmp_path, root, device="cpu")
    shard = read_pin(root, file_pin(root / "wire-shard.json"))
    del shard["catalog"][dynamic]
    slices = shard["catalog"][static][name]
    assert len(slices) == 2 and all(r["weight_wire_key"] and r["identity"]["input_global_scale"] == 2.5 for r in slices)
    missing = put("missing-dynamic", shard)
    sparse = spec | dict(unit_formats={name: [dynamic]})
    for request in (spec, sparse):
        with pytest.raises(ValueError, match="wire shard format roster differs"):
            stage1(request | dict(wire_shard=missing), tmp_path, dest, device="cpu")
    shard["catalog"][dynamic] = {}
    with pytest.raises(ValueError, match="wire shard member roster differs"):
        stage1(sparse | dict(wire_shard=put("missing-member", shard)), tmp_path, dest, device="cpu")
    assert not (dest / "cache.json").exists() and not (dest / "sensitivity.json").exists()


def check_routed_alias_receipts(name, formats, catalog):
    from prismaquant.pact_campaign_io import catalog_record
    from prismaquant.pact_campaign_receipt import combined_backings, _whole_tuple_observations

    table = installed_runtime_snapshot().eligibility
    lanes = {c.activation_contract: c.executes[0] for c in table.cells if c.family == FP4 and c.structure == "routed_moe"
             and c.regime == "decode" and c.runtime_image == QWEN4_PLAN_IMAGE and 896 in c.rungs_q256}
    static, dynamic = "e2m1_group16_ue4m3_static", "e2m1_group16_ue4m3_dynamic_t2"
    censuses, times = [], {}
    for fmt, operator, resident, ms in zip(formats, (static, dynamic), (50, 80), (3, 7), strict=True):
        key = fmt + "/" + name
        digest = catalog_record(catalog, fmt, name)["blob_sha256"]
        op = dict(modules=[name], reference_rungs=[896], activation_contract=operator, launches={"decode": lanes[operator]})
        memory = [dict(backing=digest, byte_count=resident, owners=[dict(operator=key, module=name, tensor="w")]),
                  dict(backing="norm", byte_count=2, owners=[dict(operator="stock", module="norm", tensor="w")])]
        censuses.append(dict(arm=fmt, operators={key: op}, fixed_modules=["norm"], backings=memory,
                             resident_cuda_bytes=resident + 2, placement={"layout": "uniform"}))
        times[fmt] = {"decode": {name: ms}}
    ops, memory = combined_backings(censuses, ["decode"], 0)
    trials = _whole_tuple_observations({0: censuses}, times, ops, 1000)
    sizes = {row["owners"][0]["operator"]: row["byte_count"] for row in memory}
    assert lanes[static] != lanes[dynamic]
    assert {r["operator"]: (r["lane"], trial["ticks"], sizes[r["operator"]])
            for trial in trials for r in trial["readers"]} == {
                formats[0] + "/" + name: (lanes[static], 3000, 50), formats[1] + "/" + name: (lanes[dynamic], 7000, 80)}


def test_wire_shard_write_fails_before_receipts(wire_campaign, tmp_path, monkeypatch):
    from threading import current_thread, main_thread
    from prismaquant import pact_campaign_wire as wire

    _, spec, blocks, _, _ = wire_campaign
    block = blocks[0]
    out = tmp_path / "failed"
    def fail(path, name, raw):
        if name.endswith(".tessera"):
            assert current_thread() is not main_thread(), "wire write ran on encoder thread"
            raise OSError("wire disk full")
        return write(path, name, raw)
    monkeypatch.setattr(wire, "write", fail)
    with pytest.raises(OSError, match="wire disk full"):
        wire.wire_shard(spec | dict(block=block["module"], start=0, end=2), tmp_path, out, device="cpu")
    assert not (out / "wire-shard.json").exists() and not (out / "wire-shard.pin.json").exists()


def test_wire_writer_cancels_queued_writes_and_waits_for_running_write(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor, wait
    from threading import Event
    from prismaquant import pact_campaign_wire as wire

    started, release = Event(), Event()
    def write_role(path, name, blob, identity):
        started.set()
        assert release.wait(30)
        write(path, name, blob)
        raise OSError("secondary write failure")

    def finish_running(futures, **kwargs):
        release.set()
        return wait(futures, **kwargs)

    with ThreadPoolExecutor(max_workers=1) as engine:
        monkeypatch.setattr(wire, "ENGINE", engine)
        monkeypatch.setattr(wire, "_write_role", write_role)
        monkeypatch.setattr(wire, "wait", finish_running)
        try:
            with pytest.raises(ValueError, match="encoding failed"), wire._wire_writer(tmp_path, {}) as submit:
                submit("active", b"active", {})
                assert started.wait(30)
                submit("queued", b"queued", {})
                raise ValueError("encoding failed")
            assert (tmp_path / "active.tessera").read_bytes() == b"active"
        finally:
            release.set()
    assert not (tmp_path / "queued.tessera").exists()


def test_wire_layer_bundle_matches_single_jobs(wire_campaign, campaign_checkout, tmp_path, monkeypatch):
    from prismaquant import pact_campaign_wire as wire
    from prismaquant.pact_campaign_jobs import join_wire_catalog
    from prismaquant.campaign_container_spec import validate_container, validate_pact_mounts
    from tessera.export import ActivationSource

    plan, common, blocks, _, _ = wire_campaign
    tmp = tmp_path
    work = tmp / "work"
    spec = dict(stage="wire-shard", image=common["image"], work_dir=str(work), experts_per_shard=1,
        plan_inputs=common["plan_inputs"], topology=common["topology"],
        measurement={k: v for k, v in common.items() if k not in ("image", "plan_inputs", "topology")})
    def plan_jobs(job_spec, target):
        out = tmp / target
        jobs(job_spec, tmp, out, out)
        return [(read_pin(out, row["spec"]), Path(row["argv"][-1]), campaign_json(row["argv"][4].encode()))
                for row in campaign_json((out / "jobs.json").read_bytes())]
    singles = plan_jobs(spec, "single-jobs")
    bundle_spec = spec | dict(layers_per_shard=3)
    planned = plan_jobs(bundle_spec, "bundle-jobs")
    bundle, = [row for row in planned if "shards" in row[0]]
    assert [s["block"] for s in bundle[0]["shards"]] == [blocks[0]["module"], "lm_head"]
    separate = [row for row in planned if "shards" not in row[0]]
    assert [(s["block"], s["start"], s["end"]) for s, _, _ in separate] == [
        (blocks[1]["module"], 0, 3), (blocks[1]["module"], 3, 6)]
    for s, out, launch in planned:
        validate_container(launch)
        validate_pact_mounts(launch, "wire-shard", launch["container"]["mounts"], campaign_checkout[0])
    published = campaign_json(DEFAULT_MANIFESTS_PATH.read_bytes())["architectures"]
    for arch in ("aarch64", "x86_64"):  # nothing may write beneath or over the engine root of any architecture
        root = Path(commonpath([str(Path(c["path"]).parent) for c in published[arch]["crates"].values()]))
        for writable in (dict(source=str(root / "x"), target="/scratch"), dict(source=str(tmp), target=str(root / "x")),
                         dict(source=str(tmp), target=str(root.parent))):
            with pytest.raises(RuntimeError, match="Rust engines"):
                validate_pact_mounts(launch, "wire-shard", [*launch["container"]["mounts"], dict(writable, readonly=False)],
                                     campaign_checkout[0])
        for doubled in (dict(source=str(tmp), target="/" + str(root / "x")), dict(source="/" + str(root / "x"), target="/scratch")):
            with pytest.raises(RuntimeError, match="canonical"):  # Linux reads //mnt as /mnt
                validate_pact_mounts(launch, "wire-shard", [*launch["container"]["mounts"], dict(doubled, readonly=False)],
                                     campaign_checkout[0])
            with pytest.raises(RuntimeError, match="canonical"):
                validate_container(launch | dict(container=launch["container"] | dict(
                    mounts=[*launch["container"]["mounts"], dict(doubled, readonly=True)])))
    for s, out, _ in singles:
        wire.wire_shard(s, tmp, (tmp / "serial-jobs" / out.name) if s["block"] not in plan["stacks"] else out, device="cpu")
    observed = {}
    with monkeypatch.context() as patch:
        for owner, name in ((ActivationSource, "from_capture"), (wire, "campaign_source"), (wire, "campaign_fit_draw")):
            observed[name] = Mock(wraps=getattr(owner, name))
            patch.setattr(owner, name, observed[name])
        wire.wire_shard(bundle[0], tmp, bundle[1], device="cpu")
    assert all(fn.call_count == 1 for fn in observed.values())
    pin = campaign_json((bundle[1] / "bundle.pin.json").read_bytes())
    pins = read_pin(bundle[1], pin)["shards"]
    assert len(pins) == 2
    for ref in pins:
        shard = read_pin(bundle[1], ref)
        directory = (bundle[1] / ref["path"]).parent
        original = tmp / "serial-jobs" / ("wire-" + directory.name)
        for filename in ["wire-shard.json", "wire-shard.pin.json", *(r["file"] for units in shard["catalog"].values()
                            for entry in units.values() for r in (entry if isinstance(entry, list) else [entry]))]:
            assert (directory / filename).read_bytes() == (original / filename).read_bytes()
    route = read_pin(tmp, common["route_capture"])["inputs"]
    stage1_spec = dict(spec, stage="stage1", measurement=dict(spec["measurement"], gate_ids=route["gate_ids"],
                                                             capture_image=route["image"]))
    for width in ({}, {"layers_per_shard": 1}):
        stage1 = plan_jobs(stage1_spec | width, f"stage1-{len(width)}")
        roots = [wire.stage1_wire_catalog({k: v for k, v in s.items() if k != "shards"} | sub, tmp, plan)[0]
                 for s, _, _ in stage1 for sub in s.get("shards", [{}])]
        assert set(roots) == {(bundle[1]/p["path"]).parent for p in pins} | {out for _, out, _ in separate}
    shards = {wire.shard_suffix(read_pin(root, file_pin(root / "wire-shard.json"))["inputs"]):
              file_pin(root / "wire-shard.json") for root in roots}
    join = dict(plan_inputs=bundle[0]["plan_inputs"], topology=bundle[0]["topology"], shards=shards)
    join_wire_catalog(join, tmp, tmp / "physical")
    catalog = campaign_json((tmp / "physical/catalog.json").read_bytes())
    assert catalog["hessian_reference"] == bundle[0]["hessian_reference"]
    assert catalog["source_files"] == bundle[0]["source_files"] and catalog["input_scales"] is None
    for root in roots:
        for fmt, group in read_pin(root, file_pin(root / "wire-shard.json"))["catalog"].items():
            for name, records in group.items():
                assert wire_roles(catalog["catalog"][fmt][name]) == [
                    dict(r, rel_path=str(root / r["file"])) for r in wire_roles(records)]
    with pytest.raises(ValueError, match="incomplete wire catalog"):
        join_wire_catalog(join | dict(shards=dict(list(shards.items())[:-1])), tmp, tmp / "incomplete")
    with pytest.raises(ValueError, match="single shard fields"):
        plan_jobs(bundle_spec | dict(measurement=spec["measurement"] | dict(start=0)), "bad")
    with pytest.raises(ValueError, match="single shard fields"):
        wire.wire_shard(bundle[0] | dict(block="bad"), tmp, tmp/"bad-result", device="cpu")
    first = pins[0]
    local_dir = (bundle[1] / first["path"]).parent
    duplicate = work / ("wire-" + local_dir.name)
    duplicate.symlink_to(local_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="ambiguous bundled wire"):
        plan_jobs(stage1_spec, "duplicate")
    duplicate.unlink()
    (local_dir / "wire-shard.pin.json").write_bytes(codec.encoded(first | dict(sha256="0"*64)))
    with pytest.raises(ValueError, match="differs from its bundle pin"):
        plan_jobs(stage1_spec, "corrupt")
    other = tmp / "redirected"
    other.mkdir()
    (other/"wire-bundles").symlink_to(work/"wire-bundles", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        plan_jobs(bundle_spec | dict(work_dir=str(other)), "bad-link")


def test_wire_chunks_bound_wide_hessians_and_large_heads():
    from prismaquant.pact_campaign_wire import _wire_chunks

    for shape, widths in (((512, 2048), [7, 7, 3]), ((2048, 512), [16, 1]), ((262144, 2048), [1]*17)):
        units = [(i, "weight", None) for i in range(17)]
        chunks = list(_wire_chunks(units, {"weight": shape}, plane_count=2))
        assert [len(chunk) for chunk in chunks] == widths
        assert [unit for chunk in chunks for unit in chunk] == units


def test_multiprobe_b2_scoring_stays_within_wave_tile_budget():
    from torch.utils._python_dispatch import TorchDispatchMode
    from prismaquant import pact_campaign_probe as probe
    from prismaquant.pact_campaign_workspace import stage1_space

    probes, tokens, out_dim, in_dim = 16, 256, 2048, 128
    gen = torch.Generator().manual_seed(5919)
    weight = torch.randn(out_dim, in_dim, generator=gen, dtype=torch.bfloat16)
    rendered = torch.randn(out_dim, in_dim, generator=gen, dtype=torch.bfloat16)
    rows = torch.randn(tokens, in_dim, generator=gen, dtype=torch.float32)
    grad = torch.randn(probes, tokens, out_dim, generator=gen, dtype=torch.bfloat16)
    cfg = SimpleNamespace(num_hidden_layers=1, hidden_size=in_dim, vocab_size=out_dim,
                          num_attention_heads=1, head_dim=in_dim, layer_types=())
    dense = {"head": SimpleNamespace(out_features=out_dim)}
    graph = probe._stage1_layer_bytes(cfg, 1, tokens, in_dim, dense, [], {}, probes, 0)
    rec = {"head": dict(blob_bytes=16, identity=dict(recipe=dict(body="window", window_bits=8, q256=512)))}
    space = stage1_space({"head": weight}, rec, cuda=False, sigma_bytes=0, graph_bytes=graph)
    max_temp_bytes = 0

    class PeakAlloc(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nonlocal max_temp_bytes
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor):
                max_temp_bytes = max(max_temp_bytes, out.numel() * out.element_size())
            return out

    contracts = {None: (SimpleNamespace(static_activation_contract=None), ["fmt"])}
    with PeakAlloc():
        scored = probe._projection_scores("head", weight, grad, rows, rows, {("head", "fmt"): rendered}, contracts, {})
    assert max_temp_bytes <= 4 * weight.numel()
    assert grad.nbytes + max_temp_bytes < space.renders + space.score
    dw = (rendered.float() - weight.float()).bfloat16().float()
    expected = torch.stack([((grad[p].float().T @ rows) * dw).sum() for p in range(probes)])
    assert torch.allclose(scored["fmt"], expected, rtol=1e-4, atol=1e-4)

    # Tiny weight with large K*T exercises probe chunking too.
    tiny_w = torch.randn(2, 16, generator=gen, dtype=torch.bfloat16)
    tiny_r = torch.randn(2, 16, generator=gen, dtype=torch.bfloat16)
    tiny_x = torch.randn(64, 16, generator=gen, dtype=torch.float32)
    tiny_g = torch.randn(16, 64, 2, generator=gen, dtype=torch.bfloat16)
    tiny_scored = probe._projection_scores("tiny", tiny_w, tiny_g, tiny_x, tiny_x,
                                           {("tiny", "fmt"): tiny_r}, contracts, {})
    tiny_dw = (tiny_r.float() - tiny_w.float()).bfloat16().float()
    tiny_expected = torch.stack([((tiny_g[p].float().T @ tiny_x) * tiny_dw).sum() for p in range(16)])
    assert torch.allclose(tiny_scored["fmt"], tiny_expected, rtol=1e-4, atol=1e-4)



def test_campaign_source_reload_binds_again_without_a_second_receipt(tmp_path, monkeypatch, put):
    import tessera.serving_parts
    import tessera.source_digest_cache
    from prismaquant.pact_campaign_wire import campaign_source

    plan = dict(model=str(tmp_path), config_sha256="c" * 64, index_sha256="i" * 64)
    files = {"model.safetensors": "a" * 64}
    spec = dict(source_digest_cache=str(tmp_path / "digests"), source_files=put("files.json", files))
    identity = dict(files=files, config_sha256=plan["config_sha256"],
                    auxiliary_sha256={"model.safetensors.index.json": plan["index_sha256"]})
    seen = Mock(side_effect=lambda *a, **kw: identity)
    monkeypatch.setattr(tessera.serving_parts, "source_identity", seen)
    monkeypatch.setattr(tessera.source_digest_cache, "SourceDigestCache",
                        lambda *a, **kw: SimpleNamespace(receipt=lambda: {"hits": 1}))
    out = tmp_path / "out"
    assert campaign_source(plan, spec, tmp_path, out) == identity
    assert campaign_source(plan, spec, tmp_path, out, receipt=False) == identity
    assert seen.call_count == 2 and [p.name for p in out.iterdir()] == ["source_digest_receipt.json"]
    # A tensor changed after the first load changes the identity, and the reload refuses.
    identity = dict(identity, files={"model.safetensors": "b" * 64})
    with pytest.raises(ValueError, match="original body source identity differs"):
        campaign_source(plan, spec, tmp_path, out, receipt=False)


def _score_row_fixture(root, monkeypatch, source, render, hessians):
    from prismaquant import pact_campaign_wire as wire

    raw = render.contiguous().numpy().tobytes()
    (root / "unit").write_bytes(raw)
    digest = file_sha256hex(root / "unit")
    role = dict(file="unit", blob_bytes=len(raw), blob_sha256=digest, source_wire_sha256=digest,
                identity=dict(source="pinned"))
    monkeypatch.setattr(wire, "_decode_role", lambda blob, w, _:
                        torch.frombuffer(bytearray(blob), dtype=w.dtype).view_as(w))
    _, cells = wire.scored_wires({"p": source}, ["R256"], root, {"R256": {"p": role}}, {}, {"p": "pinned"},
                                 hessians=hessians)
    return cells["p"]["R256"]


@pytest.mark.parametrize("bad,reason", [
    ([float("nan"), 1.], "non-finite"), ([float("inf"), 1.], "non-finite"),
    ([0., 0.], "row collapse"), ([1e-12, 0.], "row collapse"),
    ([-1., 0.], "sign-flip"), ([3.01, 0.], "rel_l2 blowup")])
def test_scored_wire_row_health(tmp_path, monkeypatch, bad, reason):
    from prismaquant import pact_campaign_wire as wire

    source = torch.eye(2).flip(0)
    rendered = source.clone()
    rendered[1] = torch.tensor(bad)
    monkeypatch.setattr(wire, "HEALTH_TILE_ELEMENTS", 2)
    cell = _score_row_fixture(tmp_path, monkeypatch, source, rendered, None)
    assert re.search(rf"p/R256 unweighted .*row=1 {reason}.*cos=.*rel_l2=.*unhealthy=1/2", cell["wire_health"])


def test_row_energy_separates_v88_damage_from_v89_low_rate_loss(tmp_path, monkeypatch):
    # L37/E102 ch131 has positive cosine and relative H error below one.
    source = torch.ones(512, 2)
    source[131] = torch.tensor([100., 0.])
    render = source.clone()
    render[0] *= -.005
    h = torch.eye(2)
    assert "wire_health" not in _score_row_fixture(tmp_path, monkeypatch, source, render, {"p": h})
    render[131] = torch.tensor([21., 41.])
    cell = _score_row_fixture(tmp_path, monkeypatch, source, render, {"p": h})
    assert re.search(r"H-weighted .*row=131 row energy.*cos=0\.4.*rel_l2=0\.8", cell["wire_health"])
    h[0, 0] = torch.nan
    with pytest.raises(ValueError, match="non-finite Stage 0 Hessian"):
        _score_row_fixture(tmp_path, monkeypatch, source, render, {"p": h})


def test_pqx_unweighted_energy_and_sign_checks():
    from prismaquant.pact_campaign_wire import _wire_health

    source = torch.ones(512, 1)
    source[0], source[1] = .2, 5.
    render = source.clone()
    render[0], render[1] = .67, .7  # A small row with high relative error and a large row with error near 18 means.
    assert _wire_health("p", "low", source, render, pqx=True) is None
    render[1] = .1
    assert "row=1 row energy" in _wire_health("p", "low", source, render, pqx=True)
    render[1], render[2] = 5., -1.
    assert "row=2 sign-flip" in _wire_health("p", "low", source, render, pqx=True)


def test_scored_wire_psd_null_rows_and_low_rate_noise(tmp_path, monkeypatch):
    source = torch.tensor([[1., 50.], [0., 1.], [0., 0.], [0., 1e-10]])
    rendered = source.clone()
    h = torch.diag(torch.tensor([1., 0.]))
    def check(metric=h):
        return _score_row_fixture(tmp_path, monkeypatch, source, rendered, lambda _: metric)
    rendered[3, 1] = -1e-10
    assert "wire_health" not in check()
    rendered[1, 0] = .1
    assert "wire_health" not in check()
    for row, col, value, mode, reason in (
            (0, 0, -1., "H-weighted", "sign-flip"), (0, 0, 4., "H-weighted", "rel_l2"),
            (1, 0, 4., "H-weighted", "row energy"), (1, 1, -1., "unweighted", "sign-flip"),
            (2, 0, .5, "unweighted", "dead-row leak"), (2, 1, .5, "unweighted", "dead-row leak")):
        rendered.copy_(source)
        rendered[row, col] = value
        if row == 0:
            assert "wire_health" not in check(None)
        assert re.search(rf"{mode} .*row={row} {reason}", check()["wire_health"])
    source = torch.randn(32, 256, generator=torch.Generator().manual_seed(6363))
    for rendered in (source.sign() * .8, source.round().clamp(-1, 1)):
        assert "wire_health" not in check(None)
        assert "wire_health" not in check(torch.eye(256))


def test_live_row_with_negative_fp32_energy(tmp_path, monkeypatch):
    # FP32 rounds the off-diagonal product up and both diagonal products down.
    v = 1 + torch.tensor([3., 2.]) / 8192
    h = torch.outer(v, v)
    w = torch.tensor([[1., -1.], [1., 1.], [0., 0.]])
    r = w.clone()
    r[0, 0] += .01
    assert (w * (w @ h)).sum(1)[0] < 0 < (r * (r @ h)).sum(1)[0]
    assert "wire_health" not in _score_row_fixture(tmp_path, monkeypatch, w, r, {"p": h})
    r[0, 0] += 100
    msg = _score_row_fixture(tmp_path, monkeypatch, w, r, {"p": h})["wire_health"]
    assert "H-weighted" in msg and "cos=undefined, rel_l2=undefined" in msg


def test_stage1_checks_all_routed_formats_once_per_gram_and_skips_head(tmp_path, put):
    from prismaquant.pact_campaign_probe import _stage1_hessians
    from prismaquant.pact_campaign_wire import _check_renders

    torch.save(dict(hessian=torch.diag(torch.tensor([1., 0.])), count=1), tmp_path / "gram")
    pin = file_pin(tmp_path / "gram", base=tmp_path)
    entries = dict(gate=pin, up=pin, lm_head=pin)
    ref = put("ref", dict(canonical_capture=put("capture", dict(entries=entries))))
    plan = dict(expert_units={f"{role}.0": dict(tensor=f"{role}.weight") for role in ("gate", "up")},
                source_keys={"lm_head": "lm_head.weight"})
    weights = dict.fromkeys(["gate.0", "up.0", "lm_head"], torch.tensor([[1., 10.]]))
    load, sizes, keys = _stage1_hessians(plan, dict(hessian_reference=ref), tmp_path, "all", weights)
    assert sizes.keys() == {"gate.0", "up.0"} and load("lm_head") is None
    renders = {(n, fmt): w.clone() for n, w in weights.items() for fmt in ("low", "high")}
    renders["lm_head", "low"][0, 0] = -4
    renders["up.0", "high"][0, 0] = -4
    calls = Mock(wraps=load)
    with pytest.raises(ValueError, match=r"up.0/high H-weighted .*sign-flip"):
        _check_renders(weights, renders, calls, gram_keys=keys)
    assert sum(call.args[0] in sizes for call in calls.call_args_list) == 1
    renders["up.0", "alias"] = renders["up.0", "high"]
    cells = {n: {f: {} for u, f in renders if u == n} for n in weights}
    _check_renders(weights, renders, load, gram_keys=keys, cells=cells)
    assert "sign-flip" in cells["up.0"]["high"]["wire_health"]
    assert cells["up.0"]["alias"] == cells["up.0"]["high"]
    assert "wire_health" not in cells["up.0"]["low"]


def test_stage1_checks_pinned_hessian_before_publication(stage1_bundle, tmp_path, monkeypatch, put):
    from prismaquant import pact_campaign_wire as wire

    run, dest = stage1_bundle, tmp_path / "bad"
    part = run.parts[0]
    name = part["block"]
    w = run.model.model.layers[0].dense.weight
    column = int(w[0].abs().float().argmax())
    h = torch.zeros(w.shape[1], w.shape[1])
    h[column, column] = 1
    torch.save(dict(hessian=h, count=1), tmp_path / "gram")
    manifest = put("capture", dict(entries={name: file_pin(tmp_path / "gram", base=tmp_path)}))
    reference = put("ref", dict(canonical_capture=manifest))
    shard = read_pin(tmp_path, part["wire_shard"])
    shard["inputs"]["hessian_reference"] = reference
    spec = run.spec | part | dict(hessian_reference=reference, wire_shard=put("wire-0/with-gram", shard))
    def flip(raw, weight, recipe):
        render = weight.clone()
        render[0, column].mul_(-4)
        assert torch.dot(render[0].float(), weight[0].float()) > 0
        return render
    monkeypatch.setattr(wire, "_decode_role", flip)
    dest.mkdir()
    run.stage(spec, tmp_path, dest, device="cpu")
    menu = campaign_json((dest / "sensitivity.json").read_bytes())["per_unit"][name]
    assert menu.keys() == shard["catalog"].keys()
    assert all(re.search("H-weighted .*row=0 sign-flip", row["wire_health"]) for row in menu.values())
    from prismaquant.pact_campaign_jobs import join_stage1
    join_stage1(spec | dict(shards=[file_pin(dest / "shard.json")], unit_formats={name: list(menu)}), tmp_path, tmp_path / "joined")
    ref, = campaign_json((tmp_path / "joined/sensitivity.json").read_bytes())
    assert read_pin(tmp_path, ref)["per_unit"][name] == menu
    failed = tmp_path / "failed"
    failed.mkdir()
    (tmp_path / "gram").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run.stage(spec, tmp_path, failed, device="cpu")
    monkeypatch.setattr(wire, "_decode_role", lambda raw, weight, recipe: -weight)
    with pytest.raises(ValueError, match="head/.*unweighted .*sign-flip"):
        run.stage(run.spec | run.parts[-1], tmp_path, failed, device="cpu")
    assert not list(failed.glob("*.json"))


@pytest.mark.parametrize("read_ahead", [256 << 20, 1])
def test_scored_wires_reads_ahead_and_refuses_tampered_or_foreign_wires(tmp_path, monkeypatch, read_ahead):
    import tessera.tensor_digest
    from prismaquant import pact_campaign_wire as wire
    from prismaquant.digests import bytes_sha256hex

    # A wire larger than the look-ahead (the Qwen4 head's 636 MB BF16 wire) is read when the decode asks.
    monkeypatch.setattr(wire, "STAGE1_WIRE_READ_AHEAD", read_ahead)

    monkeypatch.setattr(tessera.tensor_digest, "tensor_identity", lambda t: f"id-{t.shape[0]}-{t.float().sum().item()}")
    monkeypatch.setattr(wire, "_decode_role", lambda raw, weight, recipe: torch.frombuffer(
        bytearray(raw), dtype=torch.bfloat16).view(weight.shape).clone())
    weights = {"a": torch.arange(8, dtype=torch.bfloat16).view(2, 4), "b": torch.ones(4, 4, dtype=torch.bfloat16)}
    catalog = {}
    for fmt, scale in (("f1", 2), ("f2", 3)):
        rendered = {name: w * scale for name, w in weights.items()}
        records = {}
        for name, w in weights.items():
            parts = [rendered[name]] if name == "a" else list(rendered[name].split(2))
            roles = []
            for k, part in enumerate(parts):
                raw = part.contiguous().view(torch.uint8).numpy().tobytes()
                (tmp_path / f"{fmt}-{name}-{k}").write_bytes(raw)
                source = w if len(parts) == 1 else w.narrow(0, 2 * k, 2)
                identity = dict(source=tessera.tensor_digest.tensor_identity(source), recipe={})
                if len(parts) > 1:
                    identity["dense_slice"] = dict(source_rows=2, row_offset=2 * k, padding_rows=0, tensor="b.weight")
                digest = bytes_sha256hex(raw)
                roles.append(dict(file=f"{fmt}-{name}-{k}", blob_sha256=digest, source_wire_sha256=digest,
                                  blob_bytes=len(raw), identity=identity))
            records[name] = roles[0] if len(roles) == 1 else roles
        catalog[fmt] = records
    keys = {"a": "a.weight", "b": "b.weight"}
    renders, cells = wire.scored_wires(weights, ["f1", "f2"], tmp_path, deepcopy(catalog), keys, {})
    for fmt, scale in (("f1", 2), ("f2", 3)):
        for name, w in weights.items():
            assert torch.equal(renders[name, fmt], w * scale)
            digests = [r["blob_sha256"] for r in wire.wire_roles(catalog[fmt][name])]
            assert cells[name][fmt] == dict(shape=list(w.shape), wire_sha256=role_digest(digests))
    foreign = deepcopy(catalog)
    foreign["f2"]["b"][1]["identity"]["source"] = "id-of-another-tensor"
    with pytest.raises(ValueError, match="wire differs from native source"):
        wire.scored_wires(weights, ["f2"], tmp_path, foreign, keys, {})
    (tmp_path / "f2-b-1").write_bytes(b"\0" * catalog["f2"]["b"][1]["blob_bytes"])
    with pytest.raises(RuntimeError, match="checksum changed"):
        wire.scored_wires(weights, ["f2"], tmp_path, deepcopy(catalog), keys, {})


def test_join_stage1_hashes_wires_in_parallel_with_deterministic_errors(tmp_path, monkeypatch, stage1_bundle):
    import os
    import threading
    from prismaquant import digests, io_engine, pact_campaign_jobs as jobs

    run = stage1_bundle
    out = tmp_path / "bundle"
    out.mkdir()
    run.stage(run.spec | {"shards": run.parts}, tmp_path, out, device="cpu")
    refs = read_pin(out, read_pin(out, file_pin(out / "bundle.pin.json")))["shards"]
    shard_refs = [r | {"path": str(out / r["path"])} for r in refs]

    # 1. Bound pool size by CPU affinity and prove genuine concurrent wire hashing via a 2-thread Barrier.
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1})
    assert io_engine._digest_verify_workers() == 2

    real_hash = digests.file_sha256hex
    main_tid = threading.get_ident()
    barrier = threading.Barrier(2, timeout=5.0)
    gate_lock = threading.Lock()
    entered = 0
    worker_threads: set[int] = set()

    def barrier_hash(path):
        nonlocal entered
        tid = threading.get_ident()
        slot = None
        if tid != main_tid:
            with gate_lock:
                worker_threads.add(tid)
                slot = entered
                entered += 1
        if slot is not None and slot < 2:
            barrier.wait()
        return real_hash(path)

    monkeypatch.setattr(digests, "file_sha256hex", barrier_hash)
    joined_par = tmp_path / "joined-parallel"
    jobs.join_stage1(run.spec | {"shards": shard_refs}, tmp_path, joined_par)
    assert len(worker_threads) == 2

    # Serial (affinity=1) produces byte-identical catalog.json and sensitivity.json.
    monkeypatch.setattr(digests, "file_sha256hex", real_hash)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
    joined_ser = tmp_path / "joined-serial"
    jobs.join_stage1(run.spec | {"shards": shard_refs}, tmp_path, joined_ser)
    assert (joined_par / "catalog.json").read_bytes() == (joined_ser / "catalog.json").read_bytes()
    assert (joined_par / "sensitivity.json").read_bytes() == (joined_ser / "sensitivity.json").read_bytes()

    # 2. Deterministic error precedence + clean worker drain when multiple wires fail out of order.
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    w0 = tmp_path / "w0.tessera"
    w1 = tmp_path / "w1.tessera"
    w2 = tmp_path / "w2.tessera"
    w0.write_bytes(b"ok-zero")
    w1.write_bytes(b"tampered")
    w2.write_bytes(b"valid-two")
    missing = tmp_path / "missing.tessera"
    h0 = real_hash(w0)
    h2 = real_hash(w2)

    active = 0
    active_lock = threading.Lock()
    w2_started = threading.Event()

    def ordered_hash(path):
        nonlocal active
        with active_lock:
            active += 1
        try:
            if path == w1:
                w2_started.wait(timeout=5.0)
            elif path == w2:
                w2_started.set()
            return real_hash(path)
        finally:
            with active_lock:
                active -= 1

    monkeypatch.setattr(digests, "file_sha256hex", ordered_hash)
    checks_corrupt_first = [
        (w0, h0, h0, len(b"ok-zero")),
        (w1, "0" * 64, "0" * 64, len(b"tampered")),
        (missing, h2, h2, len(b"valid-two")),
        (w2, h2, h2, len(b"valid-two")),
    ]
    with io_engine.DigestVerifyPool(workers=4) as verifier:
        with pytest.raises(ValueError, match="corrupt Stage 1 wire"):
            verifier.verify(checks_corrupt_first, error_message="corrupt Stage 1 wire")
        assert active == 0

    monkeypatch.setattr(digests, "file_sha256hex", real_hash)
    checks_missing_first = [
        (w0, h0, h0, len(b"ok-zero")),
        (missing, h2, h2, len(b"valid-two")),
        (w1, real_hash(w1), real_hash(w1), len(b"tampered") + 1),
    ]
    with io_engine.DigestVerifyPool(workers=4) as verifier:
        with pytest.raises(FileNotFoundError):
            verifier.verify(checks_missing_first, error_message="corrupt Stage 1 wire")

    checks_bad_size = [
        (w0, h0, h0, len(b"ok-zero")),
        (w1, real_hash(w1), real_hash(w1), len(b"tampered") + 1),
    ]
    with io_engine.DigestVerifyPool(workers=2) as verifier:
        with pytest.raises(ValueError, match="corrupt Stage 1 wire"):
            verifier.verify(checks_bad_size, error_message="corrupt Stage 1 wire")

    # 3. Post-hash st_size check catches a wire that grows while being hashed.
    growing = tmp_path / "growing.tessera"
    growing.write_bytes(b"initial")
    growing_sha = real_hash(growing)
    growing_len = len(b"initial")

    def grow_during_hash(path):
        digest = real_hash(path)
        if path == growing:
            with path.open("ab") as fh:
                fh.write(b"X")
        return digest

    monkeypatch.setattr(digests, "file_sha256hex", grow_during_hash)
    with io_engine.DigestVerifyPool(workers=2) as verifier:
        with pytest.raises(ValueError, match="corrupt Stage 1 wire"):
            verifier.verify(
                [(w0, h0, h0, len(b"ok-zero")), (growing, growing_sha, growing_sha, growing_len)],
                error_message="corrupt Stage 1 wire",
            )
    monkeypatch.setattr(digests, "file_sha256hex", real_hash)

    # 4. Exact original precedence: missing file raises FileNotFoundError even when metadata digests disagree.
    with io_engine.DigestVerifyPool(workers=2) as verifier:
        with pytest.raises(FileNotFoundError):
            verifier.verify(
                [(w0, h0, h0, len(b"ok-zero")), (missing, "a" * 64, "b" * 64, 1)],
                error_message="corrupt Stage 1 wire",
            )

    # 5. Exact format-order precedence: corrupt wire in format 0 fails before invalid roster in format 1.
    multi_ref = next(
        ref for ref in shard_refs
        if len(read_pin(Path(ref["path"]).parent, read_pin(tmp_path, ref)["cache"])["catalog"]) >= 2
    )
    shard_dir = Path(multi_ref["path"]).parent
    shard_doc = read_pin(tmp_path, multi_ref)
    cache_doc = read_pin(shard_dir, shard_doc["cache"])
    fmts = list(cache_doc["catalog"])
    first_rec = next(iter(cache_doc["catalog"][fmts[0]].values()))
    first_role = jobs.wire_roles(first_rec)[0]
    first_role["blob_sha256"] = "0" * 64
    first_role["source_wire_sha256"] = "0" * 64
    cache_doc["catalog"][fmts[1]] = {}
    new_cache = shard_dir / "cache-prec.json"
    new_cache_bytes = digests.DIRECT_ASCII_STRICT.encoded(cache_doc)
    new_cache.write_bytes(new_cache_bytes)
    new_shard = shard_dir / "shard-prec.json"
    shard_doc["cache"] = {
        "path": new_cache.name,
        "sha256": digests.bytes_sha256hex(new_cache_bytes),
        "byte_count": len(new_cache_bytes),
    }
    new_shard_bytes = digests.DIRECT_ASCII_STRICT.encoded(shard_doc)
    new_shard.write_bytes(new_shard_bytes)
    prec_refs = [
        {
            "path": str(new_shard),
            "sha256": digests.bytes_sha256hex(new_shard_bytes),
            "byte_count": len(new_shard_bytes),
        }
        if r is multi_ref else r
        for r in shard_refs
    ]
    with pytest.raises(ValueError, match="corrupt Stage 1 wire"):
        jobs.join_stage1(run.spec | {"shards": prec_refs}, tmp_path, tmp_path / "joined-prec")


def test_campaign_replay_requires_rust_even_for_historical_frontiers(tmp_path, monkeypatch):
    from dataclasses import asdict
    from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex
    from prismaquant.pact_campaign_io import campaign_case_inputs
    from prismaquant.pact_v2_binder import replay_pareto_v2, solve_and_publish_v2
    from tests.pact_v2_fixtures import historical_frontier_inputs

    inputs = historical_frontier_inputs(tmp_path)
    doc = dict(solve_and_publish_v2(**inputs), solver_backend="python", solver_binary_sha256=None,
               replay_backend=None, independent_python_verified=False)
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    digest = bytes_sha256hex(raw)
    checks = replay_pareto_v2(doc, raw, digest, point_id=None, **inputs)
    assert [check.assignment_sha256 for check in checks] == [p["assignment_sha256"] for p in doc["points"]]
    monkeypatch.setenv("PACT_SOLVE_RS", "/nonexistent/pact-solve-rs")
    monkeypatch.setenv("PACT_SOLVE_RS_SHA256", "a" * 64)
    case_inputs = campaign_case_inputs(
        {"goal": "optimum", "limits": {}},
        {
            "workload": asdict(inputs["workload"]),
            "caps": asdict(inputs["caps"]),
            "objective": inputs["objective"],
        },
        receipt=inputs["receipt"],
        schedule=inputs["schedule"],
        scope={"execution_mode": "eager"},
    )
    assert "backend" not in case_inputs
    with pytest.raises(FileNotFoundError):
        replay_pareto_v2(doc, raw, digest, point_id=None, **inputs)

    # Also verify _replay_campaign_frontier honors a Rust frontier's recorded backend on a host with no engine.
    from prismaquant.pact_campaign_report import _replay_campaign_frontier
    monkeypatch.delenv("PACT_SOLVE_RS", raising=False)
    monkeypatch.delenv("PACT_SOLVE_RS_SHA256", raising=False)
    rust_doc = dict(doc, solver_backend="rust", solver_binary_sha256="b" * 64)
    rust_raw = DIRECT_ASCII_STRICT.encoded(rust_doc)
    rust_ref = write(tmp_path, "rust_frontier.json", rust_raw)
    monkeypatch.setattr("prismaquant.rust_engines._manifest_docs", lambda: ())
    monkeypatch.setattr("prismaquant.rust_engines._engines", {})
    with pytest.raises(ValueError, match="no pact-solve-rs engine"):
        _replay_campaign_frontier(
            tmp_path,
            {"frontier": rust_ref, "points": {p["point_id"]: {} for p in rust_doc["points"]}},
            {"goal": "optimum", "limits": {}, "cases": {"c": {
                "workload": asdict(inputs["workload"]),
                "caps": asdict(inputs["caps"]),
                "objective": inputs["objective"],
            }}},
            "c",
            {"receipt": inputs["receipt"], "schedule": inputs["schedule"], "scope": inputs["expected_scope"]},
        )


def test_stage2_join_native_extensions_immutable_runtime_and_refusals(tmp_path, put):
    from safetensors.torch import save
    from prismaquant.pact_campaign_receipt import assemble_stage2
    from prismaquant.tessera_runtime_contract import installed_runtime_snapshot

    snapshot = installed_runtime_snapshot()
    rungs = (512, 1024, 768, 896)
    fmts = [f"{BF}_R{r}" for r in rungs]
    topo = put("topology.json", dict(
        blocks=[dict(layer_index=0, input_alias="input", module="qkv", members=["qkv"],
                     operator_suffix="qkv", group_name="qkv", candidate_formats=[[f, f] for f in fmts])],
        edges=[], fixed_wire_manifest={}, fixed_wire=0,
    ))
    plan_doc = dict(
        tensor_parallel=1, topology_sha256=topo["sha256"], stacks={},
        source_keys={"qkv": "qkv.weight"}, output_head_tensor=None, expert_units={},
        fixed_members={}, producer_modules={"qkv": "qkv"}, runtime_modules={"qkv": "qkv"},
        rank_shapes={"qkv": [1024, 1024]}, architectures=[QWEN4_ARCH],
        environment={"serving": {"image": QWEN4_IMAGE}},
    )
    plan = put("plan.json", plan_doc)
    fit = write(tmp_path, "fit", save({"input_ids": torch.tensor([[17], [18]])}))
    gate = write(tmp_path, "gate", save({"input_ids": torch.tensor([[23], [24]])}))
    source_files = put("files", {"model.safetensors": "1" * 64})
    launch = ["tessera::fused_window_dense", "native_fused_window_dense_bf16"]
    protocol_meta = dict(
        source_files_sha256=source_files["sha256"], split="fit", ids_sha256=fit["sha256"],
        routing_sha256=None, plan_inputs_sha256=plan["sha256"],
        phases={"decode": dict(windows=[0], context_length=1)}, reps=8,
    )

    spec_seq = 0

    def make_spec(ext_a, ext_b, *, packages=None, omit_source=False, interior=()):
        nonlocal spec_seq
        spec_seq += 1
        rt = dict(
            **QWEN4_CODE,
            packages={"torch": "2.14.0+cu130"} if packages is None else packages,
            tp=1, flags={"engine_options": '{"dtype":"bfloat16"}'}, execution_mode="eager",
            decode_once="0", contract_sha256=snapshot.sha256, image_digest=QWEN4_IMAGE.split("@")[1],
        )
        if omit_source:
            rt.pop("serving_source_sha256", None)
        arms = {}
        measurements = [("lo",512,1.,ext_a),("hi",1024,2.,ext_b)]
        measurements.extend((str(r),r,ms,ext_a) for r,ms in interior)
        for idx, (arm, rung, ms, ext) in enumerate(measurements):
            fmt = f"{BF}_R{rung}"
            tag = f"{spec_seq}-{arm}"
            manifest = put(f"manifest-{tag}", dict(
                modules={"qkv": dict(
                    family="TESSERA_BF16", activation_contract="bf16_unquantized",
                    container_bytes=81 + idx,
                    roles=[dict(tensor="qkv.weight", rows=1024, cols=1024, q256=rung, cached_blob_sha256="a" * 64)],
                )}
            ))
            op_key = f"{fmt}/qkv"
            op = dict(
                rank=0, modules=["qkv"], family=BF, structure="dense", activation_contract="bf16_unquantized",
                quantizer="bf16_unquantized", role_order=["qkv"], role_rows=[1024], columns=1024,
                reference_rungs=[rung], alias="input", launches={"decode": launch},
            )
            backings = [
                dict(rank=0, backing="s0", byte_count=64, owners=[dict(operator="stock", module="norm", tensor="weight")]),
                dict(rank=0, backing="s1", byte_count=81 + idx, owners=[dict(operator=op_key, module="qkv", tensor="wire")]),
            ]
            census = put(f"census-{tag}", dict(
                arm=arm, rank=0, operators={op_key: op}, measurement=protocol_meta, fixed_modules=["norm"],
                native_extensions=ext, checkpoint_manifest_sha256=manifest["sha256"],
                placement=dict(layout="uniform"), isolated_stream_prime_cycles=2000,
                isolated_cpu_placement=[dict(cpus=list(range(5)),core_siblings=[[i] for i in range(5)],
                                             l3_shared=[list(range(5))]*5)],
                backings=backings, resident_cuda_bytes=145 + idx,
                launch_records={"decode": {"qkv": dict(
                    symbol=launch[0], decoder=launch[1], policy="TESSERA_BF16:resident",
                    platform="sm_121", shape="M1:N1024:K1024", contract="bf16_unquantized",
                    state="served", reason=None,
                )}},
                wire_container_bytes={"qkv": 81 + idx}, runtime=rt,
            ))
            draw = dict(isolated={"qkv": ms}, left={}, right={}, joined={}, whole=ms)
            trials = put(f"trials-{tag}", dict(
                census_sha256=census["sha256"], prime_cycles=2000, measurement=protocol_meta,
                rows=[dict(phase="decode", rep=i, order=["qkv"], A=draw, B=draw) for i in range(8)],
            ))
            arms[arm] = dict(census=[census], trials=[trials], manifest=manifest)
        return dict(
            plan_inputs=plan, topology=topo, source_files=source_files, fit_ids=fit, gate_ids=gate,
            image=QWEN4_IMAGE, scope=dict(checkpoint_kind="checkpoint"), arms=arms,
        )

    ext_name = "tessera_routed_fused_value.so"
    d1, d2 = "1" * 64, "2" * 64

    # 1. Single deterministic build keeps exact str schema (backward-compatible kernel_build_sha256).
    out_single = tmp_path / "single"
    assemble_stage2(make_spec({ext_name: d1}, {ext_name: d1}), tmp_path, out_single)
    proto_single = campaign_json((out_single / "protocol.json").read_bytes())
    assert proto_single["native_extensions"] == {"0": {ext_name: d1}}

    for ms in (1.75,3.534):
        spec = make_spec({ext_name:d1}, {ext_name:d1}, interior=[(768,1.5),(896,ms)])
        spec["affine_latency"] = [dict(module="qkv", phase="decode", family=BF, activation_contract="bf16_unquantized",
                                       arms=["lo","768","hi"], abs_tol_ms=.01, rel_tol=0., ci_scale=0.)]
        output = tmp_path / f"affine-{ms}"
        if ms == 1.75:
            assemble_stage2(spec, tmp_path, output)
            record, = campaign_json((output / "affine_latency.json").read_bytes())
            assert record["anchors"]["896"]["ms"] == ms
        else:
            with pytest.raises(ValueError, match="R896 held-out"):
                assemble_stage2(spec, tmp_path, output)

    for reserved in ("fit_trace","gate_trace"):
        spec = make_spec({ext_name:d1}, {ext_name:d1})
        spec["fused_evidence"] = {reserved: spec["fit_ids"]}
        with pytest.raises(ValueError, match="duplicate fused model evidence"):
            assemble_stage2(spec, tmp_path, tmp_path / reserved)

    # 2. Ephemeral JIT builds under bit-identical immutable runtime record sorted observed digest set.
    out_multi = tmp_path / "multi"
    assemble_stage2(make_spec({ext_name: d2}, {ext_name: d1}), tmp_path, out_multi)
    proto_multi = campaign_json((out_multi / "protocol.json").read_bytes())
    scope_multi = campaign_json((out_multi / "scope.json").read_bytes())
    assert proto_multi["native_extensions"] == {"0": {ext_name: [d1, d2]}}
    assert scope_multi["kernel_build_sha256"] == codec.sha256(dict(
        packages={"torch": "2.14.0+cu130"}, native_extensions={"0": {ext_name: [d1, d2]}},
    ))

    # 3. Fail closed when packages are empty (not fully immutable).
    with pytest.raises(ValueError, match="different mapped kernel build"):
        assemble_stage2(make_spec({ext_name: d1}, {ext_name: d2}, packages={}), tmp_path, tmp_path / "no-pkgs")

    # 4. Fail closed when serving_source_sha256 is absent.
    with pytest.raises(ValueError, match="different mapped kernel build"):
        assemble_stage2(make_spec({ext_name: d1}, {ext_name: d2}, omit_source=True), tmp_path, tmp_path / "no-src")

    # 5. Fail closed when an unlisted extension filename has multiple digests.
    with pytest.raises(ValueError, match="unlisted mapped native extension"):
        assemble_stage2(make_spec({"rogue.so": d1}, {"rogue.so": d2}), tmp_path, tmp_path / "rogue")

    # 6. Fail closed on empty or malformed native_extensions.
    with pytest.raises(ValueError, match="empty or invalid mapped native extensions"):
        assemble_stage2(make_spec({}, {ext_name: d1}), tmp_path, tmp_path / "empty-ext")
    with pytest.raises(ValueError, match="invalid mapped native extensions"):
        assemble_stage2(make_spec({ext_name: "not-a-sha"}, {ext_name: d1}), tmp_path, tmp_path / "bad-sha")


def test_verify_served_native_extensions_stage4_strict_and_observed_set():
    from prismaquant.pact_campaign_io import verify_served_native_extensions
    from prismaquant.tessera_runtime_contract import installed_runtime_snapshot

    snapshot = installed_runtime_snapshot()
    contract = campaign_json(snapshot.raw)
    ext_bf16 = "tessera_routed_fused_value.so"
    ext_fp4 = "tessera_routed_fused_e2m1.so"
    d1, d2, d_bank = "1" * 64, "2" * 64, "9" * 64
    runtime = dict(
        **QWEN4_CODE,
        packages={"torch": "2.14.0+cu130", "vllm": "0.1.dev1"},
        tp=1, flags={"engine_options": "{}"}, execution_mode="eager",
        decode_once="0", contract_sha256=snapshot.sha256, image_digest=QWEN4_IMAGE.split("@")[1],
    )
    scope = SimpleNamespace(serving_source_sha256=QWEN4_CODE["serving_source_sha256"])

    # Strict single-digest mode (pre-built bank or single-build Stage 2): exact digest required.
    verify_served_native_extensions([{ext_bf16: d1}], {"0": {ext_bf16: d1}}, runtime, scope, contract=contract)
    with pytest.raises(ValueError, match="served kernel differs from Stage 2"):
        verify_served_native_extensions([{ext_bf16: d_bank}], {"0": {ext_bf16: d1}}, runtime, scope, contract=contract)
    with pytest.raises(ValueError, match="served kernel differs from Stage 2"):
        verify_served_native_extensions([{ext_fp4: d1}], {"0": {ext_bf16: d1}}, runtime, scope, contract=contract)

    # Observed-digest-set mode (ephemeral JIT under identical immutable runtime):
    # Stage 4 serving on the same immutable runtime (e.g. via pre-built bank d_bank) passes
    # iff every loaded filename was observed on that rank in Stage 2 and declared by the contract.
    multi_bins = {"0": {ext_bf16: [d1, d2]}}
    verify_served_native_extensions([{ext_bf16: d_bank}], multi_bins, runtime, scope, contract=contract)
    with pytest.raises(ValueError, match="served kernel differs from Stage 2"):
        verify_served_native_extensions([{ext_fp4: d_bank}], multi_bins, runtime, scope, contract=contract)
    with pytest.raises(ValueError, match="empty or invalid served native extensions"):
        verify_served_native_extensions([{}], multi_bins, runtime, scope, contract=contract)
    with pytest.raises(ValueError, match="served kernel differs from Stage 2"):
        verify_served_native_extensions([{ext_bf16: d_bank}], {"0": {ext_bf16: [d1]}}, runtime, scope, contract=contract)
    with pytest.raises(ValueError, match="served kernel differs from Stage 2"):
        verify_served_native_extensions([{ext_bf16: d_bank}], {"0": {ext_bf16: [d2, d1]}}, runtime, scope, contract=contract)
    with pytest.raises(ValueError, match="served kernel differs from Stage 2"):
        verify_served_native_extensions(
            [{ext_bf16: d_bank}], multi_bins, runtime | {"packages": {}}, scope, contract=contract,
        )
    with pytest.raises(ValueError, match="unlisted mapped native extension"):
        verify_served_native_extensions(
            [{"rogue.so": d_bank}], {"0": {"rogue.so": [d1, d2]}}, runtime, scope, contract=contract,
        )


def test_stage2_structural_edge_class_pooling_and_refusals(tmp_path, put, monkeypatch):
    import shutil
    from safetensors.torch import save
    from tessera.fused_frame import pack_fused
    from prismaquant.digests import bytes_sha256hex
    from prismaquant.pact_campaign_plan import deployed
    from prismaquant.pact_campaign_prices import priced_frame_identities
    from prismaquant.pact_campaign_receipt import assemble_stage2, pool_boundary_observations
    from prismaquant.pact_v2_binder import PinnedFile, WorkloadCaps, prefill_workload, solve_and_publish_v2
    from prismaquant.tessera_runtime_contract import installed_runtime_snapshot

    # Occurrence-weighted pooling gives every physical edge occurrence equal weight across fit arms.
    assert pool_boundary_observations([[(1.20, 0.04, 2)], [(1.50, 0.02, 1)]]) == [pytest.approx((0.90, 0.02))]

    snapshot = installed_runtime_snapshot()
    fmt_lo, fmt_hi = f"{BF}_R512", f"{BF}_R1024"
    fmts = [fmt_lo, fmt_hi]
    modules = (
        ("model.layers.0.qkv", 0, "qkv"),
        ("model.layers.0.out", 0, "out"),
        ("model.layers.1.qkv", 1, "qkv"),
        ("model.layers.1.out", 1, "out"),
    )
    order = [m for m, _, _ in modules]
    launch = ["tessera::fused_window_dense", "native_fused_window_dense_bf16"]
    ext = {"tessera_routed_fused_value.so": "1" * 64}
    fit = write(tmp_path, "fit", save({"input_ids": torch.arange(1024, dtype=torch.int32).reshape(2, 512)}))
    gate = write(tmp_path, "gate", save({"input_ids": (torch.arange(1024, dtype=torch.int32) + 2048).reshape(2, 512)}))
    source_files = put("files", {"model.safetensors": "1" * 64})
    contract_ref = write(tmp_path, "contract.json", snapshot.raw)
    blob = write(tmp_path, "decoder-wire", b"w")
    digest = blob["sha256"]
    rt = dict(
        **QWEN4_CODE, packages={"torch": "2.14.0+cu130"}, tp=1,
        flags={"engine_options": '{"dtype":"bfloat16"}'}, execution_mode="eager",
        decode_once="0", contract_sha256=snapshot.sha256, image_digest=QWEN4_IMAGE.split("@")[1],
    )

    def build_inputs(tag, *, bad_group=None, hetero_rows=False, sidecars=False, digests=True):
        blocks = [
            dict(layer_index=layer, input_alias=f"in{mi}", module=mod, members=[mod],
                 operator_suffix=mod, group_name=(bad_group if bad_group is not None and mod == order[0] else grp),
                 candidate_formats=[[f, f] for f in fmts])
            for mi, (mod, layer, grp) in enumerate(modules)
        ]
        edges = [
            dict(edge_id=f"{blocks[i]['group_name']}->{blocks[i + 1]['group_name']}", left_block=i, right_block=i + 1)
            for i in range(len(blocks) - 1)
        ]
        topo = put(f"topo-{tag}.json", dict(blocks=blocks, edges=edges, fixed_wire_manifest={}, fixed_wire=0))
        plan_doc = dict(
            tensor_parallel=1, topology_sha256=topo["sha256"], stacks={},
            source_keys={m: f"{m}.weight" for m in order}, output_head_tensor=None, expert_units={},
            fixed_members={}, producer_modules={m: m for m in order}, runtime_modules={m: m for m in order},
            rank_shapes={m: [2048 if hetero_rows and m == order[2] else 1024, 1024] for m in order},
            architectures=[QWEN4_ARCH], environment={"serving": {"image": QWEN4_IMAGE}},
        )
        profile = profile_from_config(plan_doc)
        plan_doc["runtime_modules"] = {m: profile.to_vllm_internal_name(m) for m in order}
        if sidecars:
            plan_doc.update(sidecar_plan(monkeypatch))
        if sidecars == "lookup":
            from prismaquant.pact_campaign_plan import _plan_embedding
            plan_doc["embedding"] = _plan_embedding(dict(candidate_formats=dict(embedding=[STATIC_NVFP4, fmt_hi, "BF16"])),
                plan_doc | dict(tie_word_embeddings=False), {EMB + ".weight": dict(dtype="BF16", shape=list(EMB_SHAPE))}, [], 1)
        side, gather = (sidecar_wires(), [EMB_RT + ".gather"]) if sidecars else (NO_SIDECARS, [])
        extra, emb_resident = side.bytes, sum(side.resident) if sidecars else 0
        totals = {"per_rank": {"tp_size": 1}} if sidecars else {}
        content = {"wire_digests": side.digests} if sidecars and digests else {}
        plan = put(f"plan-{tag}.json", plan_doc)
        protocol_meta = dict(
            source_files_sha256=source_files["sha256"], split="fit", ids_sha256=fit["sha256"],
            routing_sha256=None, plan_inputs_sha256=plan["sha256"],
            phases={"prefill": dict(windows=[0], context_length=512)}, reps=8,
        )
        arms = {}
        for idx, (arm, rung, fmt) in enumerate((("lo", 512, fmt_lo), ("hi", 1024, fmt_hi))):
            mods_manifest, ops, backings, wire_bytes, launches = {}, {}, [], {}, {}
            backings.append(dict(rank=0, backing="s0", byte_count=64,
                                 owners=[dict(operator="stock", module="norm", tensor="weight")]))
            backings.extend(dict(rank=0, backing="emb", byte_count=emb_resident,
                                 owners=[dict(operator="stock", module=m, tensor="weight")]) for m in gather)
            mods_manifest.update(side.modules)
            total_wire = 0
            for mi, m in enumerate(order):
                rows = 2048 if hetero_rows and m == order[2] else 1024
                sz = 80 + idx * 10 + mi
                total_wire += sz
                wire_bytes[m] = sz
                mods_manifest[m] = dict(
                    family="TESSERA_BF16", activation_contract="bf16_unquantized", container_bytes=sz,
                    roles=[dict(tensor=f"{m}.weight", rows=rows, cols=1024, q256=rung, cached_blob_sha256=digest)],
                )
                op_key = f"{fmt}/{m}"
                ops[op_key] = dict(
                    rank=0, modules=[m], family=BF, structure="dense", activation_contract="bf16_unquantized",
                    quantizer="bf16_unquantized", role_order=[m], role_rows=[rows], columns=1024,
                    reference_rungs=[rung], alias=f"in{mi}", launches={"prefill": launch},
                )
                backings.append(dict(rank=0, backing=f"w{mi}", byte_count=sz,
                                     owners=[dict(operator=op_key, module=m, tensor="wire")]))
                launches[m] = dict(
                    kind="dense", symbol=launch[0], decoder=launch[1], policy="TESSERA_BF16:resident",
                    platform="sm_121", shape=f"M512:N{rows}:K1024", contract="bf16_unquantized",
                    state="served", reason=None,
                )
            manifest = put(f"manifest-{tag}-{arm}", dict(modules=mods_manifest,
                                                         totals=dict(totals, on_disk_bytes=total_wire + sum(extra.values()))))
            census = put(f"census-{tag}-{arm}", dict(
                arm=arm, rank=0, operators=ops, measurement=protocol_meta, fixed_modules=["norm", *gather],
                native_extensions=ext, checkpoint_manifest_sha256=manifest["sha256"],
                placement=dict(layout="uniform"), isolated_stream_prime_cycles=2000,
                backings=backings, resident_cuda_bytes=64 + total_wire + emb_resident,
                launch_records={"prefill": launches}, wire_container_bytes=wire_bytes | extra, runtime=rt, **content,
            ))
            # L0 qkv->out = 0.40ms, L1 qkv->out = 0.80ms => pooled qkv->out = 0.60ms (x2 = 1.20ms).
            # L0.out->L1.qkv = 0.30ms (x1). Whole residual above sum(iso)+1.50ms = 0.25ms.
            # Symmetric zero-mean rep jitter + non-zero A/A half-diff genuinely exercise CI & A/A bands.
            iso = {m: 2.0 + idx for m in order}
            left_t = {order[0]: 2.0, order[1]: 2.0, order[2]: 2.0}
            right_t = {order[1]: 2.0, order[2]: 2.0, order[3]: 2.0}
            rep_jitter = (-0.014, -0.010, -0.006, -0.002, 0.002, 0.006, 0.010, 0.014)
            aa_half = (idx + 1) / 2048
            trial_rows = []
            for r, dj in enumerate(rep_jitter):
                sign = 1.0 if r % 2 == 0 else -1.0
                draw_a = dict(
                    isolated=iso, left=left_t, right=right_t,
                    joined={order[1]: 4.40 + dj - sign * aa_half, order[2]: 4.30 + dj - sign * aa_half,
                            order[3]: 4.80 + dj - sign * aa_half},
                    whole=sum(iso.values()) + 1.75 + 3.5 * dj - sign * aa_half,
                )
                draw_b = dict(
                    isolated=iso, left=left_t, right=right_t,
                    joined={order[1]: 4.40 + dj + sign * aa_half, order[2]: 4.30 + dj + sign * aa_half,
                            order[3]: 4.80 + dj + sign * aa_half},
                    whole=sum(iso.values()) + 1.75 + 3.5 * dj + sign * aa_half,
                )
                trial_rows.append(dict(phase="prefill", rep=r, order=order, A=draw_a, B=draw_b))
            trials = put(f"trials-{tag}-{arm}", dict(
                census_sha256=census["sha256"], prime_cycles=2000, measurement=protocol_meta,
                rows=trial_rows,
            ))
            arms[arm] = dict(census=[census], trials=[trials], manifest=manifest)
        return topo, plan, dict(
            plan_inputs=plan, topology=topo, source_files=source_files, fit_ids=fit, gate_ids=gate,
            image=QWEN4_IMAGE, scope=dict(checkpoint_kind="checkpoint"), arms=arms,
        )

    # 1. Positive multi-layer pooling + multiplicity checkpoint residual + M=512 prefill Stage 3 solve.
    topo, plan, stage2_spec = build_inputs("ok")
    out = tmp_path / "stage2-ok"
    assemble_stage2(stage2_spec, tmp_path, out)
    receipt = campaign_json((out / "commingling_penalties.json").read_bytes())
    trace = read_pin(out, receipt["evidence"]["trace"])
    assert trace == {"edges": [
        ["qkv->out", order[0], order[1]],
        ["out->qkv", order[1], order[2]],
        ["qkv->out", order[2], order[3]],
    ]}
    by_edge = {r["edge"]: r["price"]["admitted_ticks"] for r in receipt["boundary_rows"]}
    assert by_edge == {"qkv->out": 600_000, "out->qkv": 300_000}
    assert [r["price"]["admitted_ticks"] for r in receipt["checkpoint_rows"]] == [250_000]
    # Eight paired means have a standard error of sqrt(147) microseconds and t(7) = 2.364624.
    # The two arm differences average to 3/2048 ms in absolute value for every repetition.
    checkpoint = receipt["checkpoint_rows"][0]["price"]
    assert checkpoint["interval_ticks"] == [221_330, 278_670]
    assert checkpoint["aa_band_ticks"] == 1_464
    for row in (*receipt["boundary_rows"], *receipt["checkpoint_rows"]):
        price = row["price"]
        lo, hi = price["interval_ticks"]
        assert lo < price["estimate_ticks"] < hi and price["aa_band_ticks"] > 0

    catalog = put("catalog.json", {"catalog": {
        fmt: {m: dict(blob_sha256=digest, source_wire_sha256=digest, blob_bytes=1, rel_path=blob["path"])
              for m in order} for fmt in fmts
    }})
    b2 = put("b2.json", dict(
        plan_inputs_sha256=plan["sha256"], weights_sha256="1" * 64, routing_traces_sha256=None,
        fit_ids_sha256=fit["sha256"], total_seqs=2, k_probes=1, seed_base=42, seq_len=512,
        token_scope="fixture", gate_estimator="swiglu_finite_delta_v1", probe_distribution="fixture", temperature=1, components=["W", "A", "WA"],
        per_unit={m: {fmt_lo: dict(b2=2.0, shape=[1024, 1024], wire_sha256=digest),
                      fmt_hi: dict(b2=1.0, shape=[1024, 1024], wire_sha256=digest)} for m in order},
    ))
    prices_dir = tmp_path / "prices-ok"
    price_spec = dict(
        plan_inputs=plan, topology=topo, receipt=file_pin(out / "commingling_penalties.json"),
        scope=file_pin(out / "scope.json"), catalog=catalog, sensitivity=[b2],
        runtime_contract=contract_ref, image=QWEN4_IMAGE, trial_evidence="trace",
    )
    assemble_prices(price_spec, tmp_path, prices_dir,
                    lambda *a, **k: {"agreement": {"agrees": True}, "problems": []}, lambda _info: None)
    def lo_uniform(stage2, prices):
        solved = solve_and_publish_v2(
            receipt=PinnedFile(stage2 / "commingling_penalties.json", file_sha256hex(stage2 / "commingling_penalties.json")),
            expected_scope=campaign_json((stage2 / "commingling_penalties.json").read_bytes())["scope"],
            schedule=PinnedFile(prices / "schedule.json", file_sha256hex(prices / "schedule.json")),
            workload=prefill_workload(512), caps=WorkloadCaps(None, None, None, None),
            objective="prefill_ms", goal="frontier",
        )
        assert solved["complete"] is True and solved["status"] == "complete"
        point, = [p for p in solved["points"] if set(p["assignment"].values()) == {fmt_lo}]
        return point

    # lo uniform point: 4*2.0ms + 2*0.60ms + 0.30ms + 0.25ms = 9.75ms = 9_750_000 ticks.
    assert lo_uniform(out, prices_dir)["workload_ticks"] == 9_750_000

    assert "wire_health_escapes" not in campaign_json((prices_dir / "schedule.json").read_bytes())
    damaged = read_pin(tmp_path, b2)
    def reprice(label, allowed=fmts):
        spec = price_spec | dict(sensitivity=[put(label + "-cost", damaged)], allowed_formats=allowed)
        assemble_prices(spec, tmp_path, tmp_path / label, agree, lambda _: None)
        return campaign_json((tmp_path / label / "schedule.json").read_bytes())

    def agree(*a, **k):
        return {"agreement": {"agrees": True}, "problems": [], "platform": "sm_121"}
    for m in order:
        damaged["per_unit"][m][fmt_hi]["wire_health"] = "damaged"
    filtered = reprice("filtered")
    assert filtered["wire_health_escapes"] == {m: {fmt_hi: "damaged"} for m in order}
    assert [[o["assignment"] for o in menu] for menu in filtered["blocks"]] == [[{m: fmt_lo}] for m in order]
    assert lo_uniform(out, tmp_path / "filtered")["workload_ticks"] == 9_750_000
    with pytest.raises(ValueError, match="unknown allowed_formats"):
        reprice("unknown", [fmt_lo, "unknown"])
    damaged["per_unit"][order[0]][fmt_lo]["wire_health"] = ""
    with pytest.raises(ValueError, match="invalid wire_health"):
        reprice("invalid")
    damaged["per_unit"][order[0]][fmt_lo]["wire_health"] = "lost"
    with pytest.raises(ValueError, match="every candidate format failed wire_health"):
        reprice("lost")

    # #6077: prices bind the embedding and MTP sidecar frames as identities, outside the wire basis.
    s_topo, s_plan, s_spec = build_inputs("sidecars", sidecars=True)
    s_out, s_prices, lo = tmp_path / "stage2-sidecars", tmp_path / "prices-sidecars", s_spec["arms"]["lo"]
    assemble_stage2(s_spec, tmp_path, s_out)
    s_b2 = put("b2-sidecars.json", read_pin(tmp_path, b2) | {"plan_inputs_sha256": s_plan["sha256"]})
    assemble_prices(price_spec | dict(plan_inputs=s_plan, topology=s_topo, sensitivity=[s_b2],
                                      receipt=file_pin(s_out / "commingling_penalties.json"),
                                      scope=file_pin(s_out / "scope.json")), tmp_path, s_prices,
                    lambda *a, **k: {"agreement": {"agrees": True}, "problems": []}, lambda _info: None)
    plain, priced = (campaign_json((d / "prices.json").read_bytes()) for d in (prices_dir, s_prices))
    # Each sidecar price row binds the roles, the container bytes and the content digest of its frame.
    side = sidecar_wires()
    assert {k: v for k, v in priced["frames"].items() if k not in plain["frames"]} == side.prices
    assert {k: v for k, v in priced["frames"].items() if k in plain["frames"]} == plain["frames"]
    assert priced["quantizable_params"] == plain["quantizable_params"] == 4 * 1024 * 1024
    plan_doc = read_pin(tmp_path, s_plan)
    served, _ = deployed(plan_doc, read_pin(tmp_path, s_topo), read_pin(tmp_path, lo["manifest"]))
    assert priced_frame_identities(priced, served).keys() == {*order, EMB, MTP}
    from prismaquant.pact_campaign_gold import payload_accounting
    containers = read_pin(tmp_path, lo["census"][0])["wire_container_bytes"]
    wire, bpp = payload_accounting(plan_doc, priced, containers)
    # The uniform endpoint, the solver point and the served arm agree to 0 B. No count has the sidecar bytes.
    assert (wire == sum(containers.values()) - sum(side.bytes.values()) == priced["uniform_endpoints"]["lo"]["wire_bytes"]
            == plain["uniform_endpoints"]["lo"]["wire_bytes"] == lo_uniform(s_out, s_prices)["wire_bytes"])
    assert bpp == 8 * wire / priced["quantizable_params"]
    # Reuse the measured gather as the reference and release its storage exactly once.
    d_topo, d_plan, d_spec = build_inputs("lookup", sidecars="lookup")
    stage, dest = tmp_path / "lookup-stage2", tmp_path / "lookup-prices"
    assemble_stage2(d_spec, tmp_path, stage)
    lookup_catalog = read_pin(tmp_path, catalog)
    shape = list(EMB_SHAPE)
    size = side.modules[EMB]["roles"][0]["blob_bytes"]
    lookup_catalog["catalog"][STATIC_NVFP4] = {EMB: dict(blob_sha256="b"*64, source_wire_sha256="b"*64,
        blob_bytes=size, stored_blob_bytes=size, frame=side.prices[f"{STATIC_NVFP4}/{EMB}"],
        identity=dict(unit=EMB, recipe=EMB_ENTRY, source=dict(shape=shape)))}
    from prismaquant.pact_embedding import lookup_wire_bytes
    from tests.pact_shared_fixtures import shared_unit

    full, stored, table_key, _ = shared_unit(fmt_hi, EMB + ".weight")
    window = write(tmp_path, "lookup-window.tessera", full)
    emb_plan = read_pin(tmp_path, d_plan)["embedding"]
    lookup_catalog["catalog"][fmt_hi][EMB] = dict(blob_sha256=window["sha256"], source_wire_sha256=window["sha256"],
        blob_bytes=len(full), rel_path=window["path"], stored_blob_bytes=len(stored), stored_blob_sha256=bytes_sha256hex(stored),
        shared_alphabet_sha256=table_key, identity=dict(unit=EMB, recipe=emb_plan["entries"][fmt_hi], source=dict(shape=shape)),
        frame=dict(container_bytes=lookup_wire_bytes(fmt_hi, shape, len(stored)),
                   wire_digests={EMB + ".wire_bytes": bytes_sha256hex(pack_fused([("embed_tokens", shape[0], stored)]))}))
    costs = read_pin(tmp_path, b2) | dict(plan_inputs_sha256=d_plan["sha256"])
    costs["per_unit"][EMB] = {STATIC_NVFP4: dict(b2=1., shape=shape, wire_sha256="b"*64),
                              fmt_hi: dict(b2=2., shape=shape, wire_sha256=window["sha256"]),
                              "BF16": dict(b2=0., shape=shape, wire_sha256=None)}
    cap = 64 + side.resident[0] + 90 + 91 + 92 + 93
    continuous = dict(adaptive={}, platform="sm_121", reference_formats=dict.fromkeys(order, fmt_lo),
                      budgets=[dict(resident_bytes=cap, fixed_bytes=64 + side.resident[0])])
    lookup_spec = price_spec | dict(plan_inputs=d_plan, topology=d_topo, sensitivity=[put("lookup-cost", costs)],
                                    catalog=put("lookup-catalog", lookup_catalog),
                                    receipt=file_pin(stage / "commingling_penalties.json"),
                                    scope=file_pin(stage / "scope.json"), continuous=continuous,
                                    allowed_formats=[*fmts, STATIC_NVFP4, "BF16"])
    assemble_prices(lookup_spec, tmp_path, dest, agree, lambda _info: None)
    costs["per_unit"][EMB][fmt_hi]["wire_health"] = "lookup"
    costs["per_unit"][order[0]][fmt_hi]["wire_health"] = "decoder"
    escaped = tmp_path / "lookup-escaped"
    assemble_prices(lookup_spec | dict(sensitivity=[put("escaped-cost", costs)]), tmp_path, escaped, agree, lambda _: None)
    result = campaign_json((escaped / "schedule.json").read_bytes())
    assert [row["assignment"][EMB] for row in result["blocks"][-1]] == [STATIC_NVFP4, "BF16"]
    report = campaign_json((escaped / "continuous_proposals.json").read_bytes())
    assert fmt_hi not in report["qualified_formats"][order[0]] and fmt_hi in report["qualified_formats"][order[1]]
    assert all(p["assignment"][order[0]] == fmt_lo for p in report["proposals"])
    costs["per_unit"][EMB][STATIC_NVFP4]["wire_health"] = "reference"
    with pytest.raises(ValueError, match="reference format failed wire_health"):
        assemble_prices(lookup_spec | dict(sensitivity=[put("bad-ref", costs)]), tmp_path, tmp_path / "lost-ref", agree, lambda _: None)
    schedule = campaign_json((dest / "schedule.json").read_bytes())
    dynamic = campaign_json((dest / "prices.json").read_bytes())
    assert f"{fmt_hi}/{EMB}" in dynamic["frames"]
    assert not {"alphabet_refs", "alphabet_tables"} & dynamic.keys()
    proposal, = read_pin(dest, dynamic["continuous_proposals"])["proposals"]
    assert proposal["assignment"] == dict.fromkeys(order, fmt_hi) and proposal["resident_bytes"] == cap
    assert schedule["embedding"]["owner"] == EMB and schedule["fixed_resident"] == [64]
    assert schedule["fixed_owners"] == [["stock", "norm"]]
    assert dynamic["quantizable_params"] == plain["quantizable_params"] + 96 * 64
    assert dynamic["uniform_endpoints"]["lo"]["wire_bytes"] == wire + side.bytes[EMB]
    assert [o["resident_bytes"] for o in schedule["blocks"][-1]] == [
        side.resident, emb_plan["resident_bytes_by_rank"][fmt_hi], [128 * 64 * 2]]
    assert "unified_memory" not in dynamic and "host_resident_bytes_by_rank" not in schedule["embedding"]
    # A discrete price adds the host lookup to this measured menu: 0 CUDA bytes, the raw B2 and the raw wire.
    assemble_prices(lookup_spec | dict(unified_memory=False, allowed_formats=[*fmts, STATIC_NVFP4, "BF16", "BF16_HOST"]),
                    tmp_path, tmp_path / "host-prices", agree, lambda _info: None)
    host_schedule = campaign_json((tmp_path / "host-prices/schedule.json").read_bytes())
    host_prices = campaign_json((tmp_path / "host-prices/prices.json").read_bytes())
    *measured, pinned = host_schedule["blocks"][-1]
    assert measured == schedule["blocks"][-1] and host_schedule["blocks"][:-1] == schedule["blocks"][:-1]
    assert (pinned["assignment"], pinned["resident_bytes"], pinned["loss"], pinned["wire_bytes"]) == (
        {EMB: "BF16_HOST"}, [0], "0", 96 * 64 * 2)  # schedules write exact losses as strings
    assert host_prices["unified_memory"] is False and host_prices["embed_host_bytes_by_rank"] == [96 * 64 * 2]
    solved = solve_and_publish_v2(receipt=PinnedFile(stage / "commingling_penalties.json", file_sha256hex(stage / "commingling_penalties.json")),
        expected_scope=campaign_json((stage / "scope.json").read_bytes()),
        schedule=PinnedFile(dest / "schedule.json", dynamic["schedule"]["sha256"]),
        workload=prefill_workload(512), caps=WorkloadCaps(None, None, None, None),
        objective="prefill_ms", goal="frontier", max_loss_rel=0)
    assert solved["independent_python_verified"] and solved["points"]
    # A Stage 2 census that has no content digest of the sidecar frames cannot price them.
    n_topo, n_plan, n_spec = build_inputs("no-digests", sidecars=True, digests=False)
    assemble_stage2(n_spec, tmp_path, tmp_path / "stage2-no-digests")
    n_b2 = put("b2-no-digests.json", read_pin(tmp_path, b2) | {"plan_inputs_sha256": n_plan["sha256"]})
    with pytest.raises(ValueError, match="sidecar frame differs for"):
        assemble_prices(price_spec | dict(plan_inputs=n_plan, topology=n_topo, sensitivity=[n_b2],
                                          receipt=file_pin(tmp_path / "stage2-no-digests/commingling_penalties.json"),
                                          scope=file_pin(tmp_path / "stage2-no-digests/scope.json")),
                        tmp_path, tmp_path / "prices-no-digests",
                        lambda *a, **k: {"agreement": {"agrees": True}, "problems": []}, lambda _info: None)

    # 2. Fail-closed refusals: missing or delimiter-bearing group_name, heterogeneous geometry,
    #    stale layer-unique trace edge IDs, and same-group swapped physical module order.
    with pytest.raises(ValueError, match="invalid or missing topology group_name"):
        assemble_stage2(build_inputs("nogrp", bad_group="")[2], tmp_path, tmp_path / "stage2-nogrp")
    with pytest.raises(ValueError, match="invalid or missing topology group_name"):
        assemble_stage2(build_inputs("delim", bad_group="qkv->bad")[2], tmp_path, tmp_path / "stage2-delim")
    with pytest.raises(ValueError, match="heterogeneous operator geometry"):
        assemble_stage2(build_inputs("hetero", hetero_rows=True)[2], tmp_path, tmp_path / "stage2-hetero")

    def re_pin_trace(label, trace_edges):
        copy_dir = tmp_path / f"stage2-{label}"
        shutil.copytree(out, copy_dir)
        raw_trace = codec.encoded({"edges": trace_edges})
        (copy_dir / "trace.json").write_bytes(raw_trace)
        repinned = campaign_json((copy_dir / "commingling_penalties.json").read_bytes())
        repinned["evidence"]["trace"]["sha256"] = file_sha256hex(copy_dir / "trace.json")
        repinned["evidence"]["trace"]["byte_count"] = len(raw_trace)
        (copy_dir / "commingling_penalties.json").write_bytes(codec.encoded(repinned))
        return copy_dir

    stale_out = re_pin_trace("stale", [[f"{a}->{b}", a, b] for a, b in zip(order, order[1:])])
    with pytest.raises(ValueError, match="measured trace edge classes differ from planned topology"):
        assemble_prices(price_spec | {"receipt": file_pin(stale_out / "commingling_penalties.json")},
                        tmp_path, tmp_path / "prices-stale",
                        lambda *a, **k: {"agreement": {"agrees": True}, "problems": []}, lambda _info: None)
    swapped = [order[0], order[3], order[2], order[1]]  # swap L0.out <-> L1.out preserving edge classes
    swapped_out = re_pin_trace("swapped", [
        ["qkv->out", swapped[0], swapped[1]],
        ["out->qkv", swapped[1], swapped[2]],
        ["qkv->out", swapped[2], swapped[3]],
    ])
    with pytest.raises(ValueError, match="measured trace order differs from Stage 2 trials"):
        assemble_prices(price_spec | {"receipt": file_pin(swapped_out / "commingling_penalties.json")},
                        tmp_path, tmp_path / "prices-swapped",
                        lambda *a, **k: {"agreement": {"agrees": True}, "problems": []}, lambda _info: None)
    proto_out = tmp_path / "stage2-forged-proto"
    shutil.copytree(swapped_out, proto_out)
    forged_proto = codec.encoded(campaign_json((proto_out / "protocol.json").read_bytes()) | {"forged": True})
    (proto_out / "protocol.json").write_bytes(forged_proto)
    forged_rec = campaign_json((proto_out / "commingling_penalties.json").read_bytes())
    forged_rec["evidence"]["protocol"].update(sha256=file_sha256hex(proto_out / "protocol.json"), byte_count=len(forged_proto))
    (proto_out / "commingling_penalties.json").write_bytes(codec.encoded(forged_rec))
    with pytest.raises(ValueError, match="Stage 2 protocol evidence differs from sealed scope"):
        assemble_prices(price_spec | {"receipt": file_pin(proto_out / "commingling_penalties.json")},
                        tmp_path, tmp_path / "prices-proto",
                        lambda *a, **k: {"agreement": {"agrees": True}, "problems": []}, lambda _info: None)


def test_pact_serving_built_extension_bank_mounts_and_refusals(tmp_path, campaign_checkout, put, monkeypatch):
    from tessera.load_built import ENV as TESSERA_LOAD_BUILT, RECORD_ENV as TESSERA_RECORD_ENV
    from prismaquant.campaign_container_spec import (
        NATIVE_LIBRARY_RECORD_ENV, TESSERA_BUILT_SHA256_ENV, TESSERA_LOAD_BUILT_ENV, TESSERA_LOAD_BUILT_TARGET,
        pact_built_extensions_mount, validate_pact_mounts,
    )
    from prismaquant.pact_campaign_io import (
        measured_environment, normalize_stage2_native_extensions, verify_served_native_extensions,
    )
    from prismaquant.tessera_contract_resource import contract_resource_path
    from tests.container_admission import ADMISSION
    from tools import tessera_campaign_container as runner
    from tools.pact_runtime_measure import _verify_loaded_bank_records

    assert TESSERA_LOAD_BUILT_ENV == TESSERA_LOAD_BUILT and NATIVE_LIBRARY_RECORD_ENV == TESSERA_RECORD_ENV
    contract_path = contract_resource_path()
    contract_doc = campaign_json(contract_path.read_bytes())
    contract_sha = file_sha256hex(contract_path)
    all_bare = tuple(sorted(
        row["module_name_prefix"] for row in contract_doc["native_extensions"]
        if not row["module_name_prefix"].endswith("_")
    ))
    image_digest = QWEN4_IMAGE.rpartition("@")[2]
    pkgs = {"python": "3.12.16", "torch": "2.14.0+cu130", "cuda": "13.0"}

    def make_bank(name_dir, *, mods=all_bare, doc_override=None, cflag_arch="sm_121", key_arch=None,
                  cflags_override=None, symlink_so=False, symlink_manifest=False):
        bank = tmp_path / name_dir
        rows, first_so = [], None
        for idx, mod in enumerate(mods):
            mod_dir = bank / mod
            mod_dir.mkdir(parents=True)
            so_path = mod_dir / f"{mod}.so"
            payload = f"\x7fELF-fake-{idx}".encode()
            if symlink_so and idx == 0:
                real_so = tmp_path / f"{name_dir}_real.so"
                real_so.write_bytes(payload)
                so_path.symlink_to(real_so)
            else:
                so_path.write_bytes(payload)
            if first_so is None:
                first_so = so_path
            rows.append({
                "key": f"{mod}:{key_arch or cflag_arch}", "name": mod,
                "cflags": list(cflags_override) if cflags_override is not None else ["-O3", "-gencode", f"arch=compute_121,code={cflag_arch}"],
                "library_so_sha256": file_sha256hex(so_path),
                "library_canonical_code_sha256": "1" * 64, "cubin_canonical_sha256s": ["2" * 64],
            })
        doc = {
            "schema": "prismaquant.tessera_extension_bank.v1", "image_digest": image_digest,
            "contract_sha256": contract_sha, "tessera_commit": QWEN4_CODE["tessera_commit"],
            "serving_source_sha256": QWEN4_CODE["serving_source_sha256"],
            "platform_token": "sm_121", "packages": dict(pkgs), "libraries": rows,
        }
        for k, v in (doc_override or {}).items():
            doc.pop(k, None) if v is None else doc.__setitem__(k, v)
        raw, manifest = codec.encoded(doc), bank / "build.json"
        if symlink_manifest:
            real_m = tmp_path / f"{name_dir}_build.json"
            real_m.write_bytes(raw)
            manifest.symlink_to(real_m)
        else:
            manifest.write_bytes(raw)
        return bank, file_sha256hex(manifest), first_so

    bank, bank_sha, so_path = make_bank("valid-bank")
    built_pin = {"path": str(bank), "build_json_sha256": bank_sha}
    model = tmp_path / "model"
    config = put("model/config.json", dict(architectures=[QWEN4_ARCH]))
    fmt = BF + "_R1024"
    topo = put("topo", {"blocks": [{"module": "q", "members": ["q"], "candidate_formats": [[fmt, fmt]]}]})
    plan_base = dict(model=str(model), topology_sha256=topo["sha256"], tensor_parallel=1,
                     stacks={}, fixed_members={}, shared_files={}, architectures=[QWEN4_ARCH],
                     config_sha256=config["sha256"])
    plan = put("plan", plan_base)
    env_plan = put("plan-env", plan_base | {
        "environment": {"capture": {"image": QWEN4_IMAGE, "packages": {}},
                        "serving": {"image": QWEN4_IMAGE, "packages": {}, "built_extensions": built_pin}}
    })
    cwd, commit = campaign_checkout
    cache_dir, stage_root = tmp_path / "pact-cache", tmp_path / "stage-root"
    cache_dir.mkdir(); stage_root.mkdir()
    monkeypatch.setattr(runner, "_select_pact_local_cache_parent", lambda: str(stage_root))

    # Positive path on stage2 (spec) and stage4 (environment.serving) + private sibling snapshot (TOCTOU-free).
    for stage in ("stage2", "stage4"):
        out = tmp_path / f"jobs-{stage}"
        arm = {"checkpoint": str(model)} | ({"placement": {"layout": "uniform"}, "assignment": put(f"asgn-{stage}", {"q": fmt})} if stage == "stage2" else {})
        job_spec = dict(stage=stage, image=QWEN4_IMAGE, plan_inputs=plan if stage == "stage2" else env_plan,
                        topology=topo, measurement={}, work_dir=str(tmp_path / f"work-{stage}"),
                        experts_per_shard=1, arms={"arm": arm})
        if stage == "stage2":
            job_spec["built_extensions"] = built_pin
        jobs(job_spec, tmp_path, out, out)
        row, = campaign_json((out / "jobs.json").read_bytes())
        launch = campaign_json(row["argv"][4].encode())
        assert launch["tessera_built"] == built_pin
        staged = runner._prepare_pact_built_bank(launch, row["argv"][6:], str(cwd))
        assert staged is not None and not staged.is_relative_to(cache_dir)
        argv = runner.podman_command(
            launch, row["argv"][6:], cwd=str(cwd), image_id="sha256:" + "a" * 64,
            admission=ADMISSION | {"source": {"checkout": str(cwd), "commit": commit}},
            cidfile=tmp_path / f"cid-{stage}", pact_kernel_cache_dir=cache_dir, pact_built_bank_dir=staged,
        )
        assert f"type=bind,src={staged},dst={TESSERA_LOAD_BUILT_TARGET},readonly" in argv
        assert f"type=bind,src={bank},dst={TESSERA_LOAD_BUILT_TARGET}" not in argv
        assert f"{TESSERA_LOAD_BUILT_ENV}={TESSERA_LOAD_BUILT_TARGET}" in argv and f"{TESSERA_BUILT_SHA256_ENV}={bank_sha}" in argv
        assert f"{NATIVE_LIBRARY_RECORD_ENV}=/run/prismaquant/kernel-cache/native-records" in argv
        bad_staged = launch | {"container": launch["container"] | {"mounts": [
            *launch["container"]["mounts"], {"source": str(staged.parent), "target": "/mnt/rw-staged", "readonly": False}]}}
        with pytest.raises(RuntimeError, match="overlaps"):
            runner.podman_command(bad_staged, row["argv"][6:], cwd=str(cwd), image_id="sha256:" + "a" * 64,
                                  admission=ADMISSION | {"source": {"checkout": str(cwd), "commit": commit}},
                                  cidfile=tmp_path / f"cid-bad-{stage}", pact_kernel_cache_dir=cache_dir, pact_built_bank_dir=staged)
        cleanup_rec = {"removed": True, "cleanup_errors": []}
        runner._cleanup_pact_built_bank(staged, cleanup_rec)
        assert not staged.exists() and not cleanup_rec["cleanup_errors"]

    # P1-2: environment override dropping or swapping plan built_extensions refuses in jobs & measured_environment.
    dropped_env = put("dropped-env", {"capture": {"image": QWEN4_IMAGE, "packages": {}}, "serving": {"image": QWEN4_IMAGE, "packages": {}}})
    with pytest.raises(ValueError, match="different campaign environment"):
        jobs(dict(stage="stage4", image=QWEN4_IMAGE, plan_inputs=env_plan, environment=dropped_env, topology=topo,
                  measurement={}, work_dir=str(tmp_path / "work-drop"), experts_per_shard=1, arms={"arm": {"checkpoint": str(model)}}),
             tmp_path, tmp_path / "jobs-drop", tmp_path / "jobs-drop")
    with pytest.raises(ValueError, match="unbound serving environment"):
        measured_environment(read_pin(tmp_path, env_plan), {"image": QWEN4_IMAGE, "environment": read_pin(tmp_path, dropped_env)}, "serving", launcher=False)

    # P1-4: missing/overlapping cache or missing staged bank refuses; writable bank overlap refuses.
    adm = ADMISSION | {"source": {"checkout": str(cwd), "commit": commit}}
    with pytest.raises(RuntimeError, match=NATIVE_LIBRARY_RECORD_ENV):
        runner.podman_command(launch, row["argv"][6:], cwd=str(cwd), image_id="sha256:" + "a" * 64, admission=adm, cidfile=tmp_path / "c1")
    with pytest.raises(RuntimeError, match="private staged"):
        runner.podman_command(launch, row["argv"][6:], cwd=str(cwd), image_id="sha256:" + "a" * 64, admission=adm, cidfile=tmp_path / "c2", pact_kernel_cache_dir=cache_dir)
    for bad_m in ({"source": str(bank), "target": "/mnt/rw", "readonly": False},
                  {"source": str(tmp_path), "target": f"{TESSERA_LOAD_BUILT_TARGET}/sub", "readonly": True}):
        bad = launch | {"container": launch["container"] | {"mounts": [*launch["container"]["mounts"], bad_m]}}
        with pytest.raises(RuntimeError, match="overlaps"):
            validate_pact_mounts(bad, "stage4", bad["container"]["mounts"], cwd)

    # P1-1, P1-3, P1-5: strict build.json, runtime identity, full-roster, symlink, and tamper refusals.
    kw = dict(image_digest=image_digest, contract_sha256=contract_sha, tessera_commit=QWEN4_CODE["tessera_commit"],
              serving_source_sha256=QWEN4_CODE["serving_source_sha256"], platform_token="sm_121",
              packages={"torch": "2.14.0+cu130"}, required_names=all_bare)
    with pytest.raises(ValueError, match="digest differs"):
        pact_built_extensions_mount("stage2", str(bank), "0" * 64, **kw)
    for tag, bkw, err in (
        ("wrong-img", dict(doc_override={"image_digest": "sha256:" + "f" * 64}), "image_digest differs"),
        ("wrong-contract", dict(doc_override={"contract_sha256": "f" * 64}), "contract_sha256 differs"),
        ("wrong-commit", dict(doc_override={"tessera_commit": "0" * 40}), "tessera_commit differs"),
        ("wrong-source", dict(doc_override={"serving_source_sha256": "0" * 64}), "serving_source_sha256 differs"),
        ("wrong-arch", dict(doc_override={"platform_token": "sm_86"}, cflag_arch="sm_86"), "platform_token differs"),
        ("bad-key", dict(key_arch="sm_86", cflag_arch="sm_121"), "key must equal"),
        ("bad-cflags", dict(key_arch="sm_121", cflags_override=["-O3", "-Dsm_121=1", "-gencode", "arch=compute_86,code=sm_86"]), "cflags must target"),
        ("wrong-torch", dict(doc_override={"packages": pkgs | {"torch": "2.9.0"}}), "package 'torch' differs"),
        ("partial-roster", dict(mods=all_bare[:-1]), "missing required pinned"),
        ("bad-mod", dict(mods=(*all_bare[:-1], "tessera_routed_fused_value_abc123")), "exact pinned bare"),
        ("sym-so", dict(symlink_so=True), "regular non-symlink"),
        ("sym-manifest", dict(symlink_manifest=True), "regular non-symlink"),
    ):
        b_dir, b_sha, _ = make_bank(f"bad-{tag}", **bkw)
        with pytest.raises(ValueError, match=err):
            pact_built_extensions_mount("stage2", str(b_dir), b_sha, **kw)
    fifo_bank = tmp_path / "fifo-bank"; fifo_bank.mkdir(); os.mkfifo(fifo_bank / "build.json")
    with pytest.raises(ValueError, match="regular non-symlink"):
        pact_built_extensions_mount("stage2", str(fifo_bank), bank_sha, **kw)
    so_path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256 does not match"):
        pact_built_extensions_mount("stage2", str(bank), bank_sha, **kw)

    # P1-6: banked runs refuse multi-digest JIT mode and enforce exact Stage 2 -> Stage 4 bank binding & audit records.
    ext_f, d1, d2 = f"{all_bare[0]}.so", "1" * 64, "2" * 64
    rt = dict(**QWEN4_CODE, packages={"torch": "2.14.0+cu130"}, tp=1, flags={}, execution_mode="eager",
              decode_once="0", contract_sha256=contract_sha, image_digest=image_digest, built_extensions_sha256=bank_sha)
    with pytest.raises(ValueError, match="one exact digest"):
        normalize_stage2_native_extensions({"0": {ext_f: {d1, d2}}}, rt)
    scope = SimpleNamespace(serving_source_sha256=QWEN4_CODE["serving_source_sha256"])
    verify_served_native_extensions([{ext_f: d1}], {"0": {ext_f: d1}}, rt, scope, contract=contract_doc, expected_bank_sha256=bank_sha)
    with pytest.raises(ValueError, match="built extension bank differs"):
        verify_served_native_extensions([{ext_f: d1}], {"0": {ext_f: d1}}, rt | {"built_extensions_sha256": "0" * 64}, scope, contract=contract_doc, expected_bank_sha256=bank_sha)
    with pytest.raises(ValueError, match="single-digest"):
        verify_served_native_extensions([{ext_f: d1}], {"0": {ext_f: [d1, d2]}}, rt, scope, contract=contract_doc, expected_bank_sha256=bank_sha)
    rec_dir = tmp_path / "rec"; rec_dir.mkdir()
    monkeypatch.setenv(NATIVE_LIBRARY_RECORD_ENV, str(rec_dir))
    (rec_dir / "pid-1.jsonl").write_text(codec.text({"name": all_bare[0], "sha256": d1, "identity_check": "PASS", "build_json_sha256": bank_sha}) + "\n")
    _verify_loaded_bank_records(bank_sha, {ext_f: d1}, [{ext_f: d1}])
    with pytest.raises(ValueError, match="differs from pinned built extension bank"):
        _verify_loaded_bank_records(bank_sha, {ext_f: d1}, [{ext_f: d2}])


def test_compiled_full_replay_scope_gold_and_runtime_options(tmp_path, monkeypatch):
    import argparse, copy
    from math import log
    from safetensors.torch import save
    from prismaquant.commingling_receipt import ComminglingScope
    from prismaquant.pact_campaign_gold import (
        campaign_export_metadata, kl_dispatch_counts, matches_serving_scope, score_window, served_arm,
    )
    from prismaquant.pact_campaign_io import cell_attests_launch
    from prismaquant.serving_scope_metadata import recipe_serving_metadata
    from prismaquant.tessera_runtime_contract import RuntimeContractSnapshot, installed_runtime_snapshot
    from prismaquant.tessera_serving_scope import ServingTarget, add_serving_scope_arguments, serving_target_from_args
    from tools import pact_runtime_measure as measure

    # 1. ComminglingScope + ServingTarget + serving_scope_metadata graph_mode wiring & eager digest invariance.
    raw = receipt_fixture(tmp_path)["scope"] | {"tessera_e4m3_decode_once": "0", "operators": {f"{BF}_R1024/q": op_row(BF, "q", ["q"], [1024])}}
    eager = ComminglingScope.parse(raw)
    assert eager.graph_mode == "none" and ComminglingScope.parse(raw | {"graph_mode": "none"}).digest() == eager.digest()
    compiled = ComminglingScope.parse(raw | {"execution_mode": "compiled", "graph_mode": "full_replay"})
    assert compiled.execution_mode == "compiled" and compiled.graph_mode == "full_replay" and compiled.digest() != eager.digest()
    for bad, err in ((raw | {"execution_mode": "eager", "graph_mode": "full_replay"}, "requires graph_mode='none'"),
                     (raw | {"execution_mode": "compiled", "graph_mode": "piecewise"}, "invalid graph_mode"),
                     (raw | {"execution_mode": "compiled", "tessera_e4m3_decode_once": "1"}, "conflicts with")):
        with pytest.raises(ValueError, match=err): ComminglingScope.parse(bad)
    t_eager = ServingTarget("sm_121", QWEN4_IMAGE, "eager", "resident")
    t_cg = ServingTarget("sm_121", QWEN4_IMAGE, "compiled", "resident", graph_mode="full_replay")
    assert "graph_mode" not in t_eager.as_dict() and t_cg.as_dict()["graph_mode"] == "full_replay"
    parser = argparse.ArgumentParser(); add_serving_scope_arguments(parser)
    assert serving_target_from_args(parser.parse_args([
        "--tessera-platform", "sm_121", "--tessera-runtime-image", QWEN4_IMAGE,
        "--tessera-execution-mode", "compiled", "--tessera-residency", "resident", "--tessera-graph-mode", "full_replay"])) == t_cg
    meta = campaign_export_metadata(compiled, plan=dict(tensor_parallel=1), image=QWEN4_IMAGE, platform="sm_121",
                                    modules={"q": {"member_order": ["q"]}}, assignment={"q": BF + "_R1024"}, manifest={})
    assert meta["tessera_serving_scope"]["target"]["graph_mode"] == "full_replay"
    assert recipe_serving_metadata({"tessera_serving_scope": meta["tessera_serving_scope"]})["tessera_serving_scope"]["target"]["graph_mode"] == "full_replay"

    # 2. cell_attests_launch + kl_dispatch_counts respect (execution_mode="compiled", graph_mode="full_replay").
    contract_doc = campaign_json(installed_runtime_snapshot().raw)
    src_cell = next(c for c in contract_doc["lane_eligibility"]["cells"]
                    if c["platform"] == "sm_121" and c["structure"] == "dense" and c["family"] == BF
                    and c["regime"] == "batch" and c.get("qualification") == "device_qualified"
                    and "resident" in c.get("requires_serve_flags", ("",))[0])
    cg_cell = copy.deepcopy(src_cell)
    cg_cell["id"] = "tessera_bf16_k1_dense_sm121_batch_resident_full_replay"
    cg_cell["runtime"]["execution_modes"] = ["compiled"]; cg_cell["runtime"]["graph_mode"] = "full_replay"
    for row in cg_cell["evidence"].get("kl", ()): row["execution_modes"] = ["compiled"]
    contract_cg = copy.deepcopy(contract_doc); contract_cg["lane_eligibility"]["cells"] = [cg_cell]
    table_cg = RuntimeContractSnapshot.from_bytes(codec.encoded(contract_cg), "compiled_test").eligibility
    launch_pair = (cg_cell["executes"][0]["symbol"], cg_cell["executes"][0]["decoder"])
    op_scope = ComminglingScope.parse(raw | {
        "execution_mode": "compiled", "graph_mode": "full_replay", "serving_source_sha256": cg_cell["runtime"].get("serving_source_sha256"),
        "operators": {f"{BF}_R1024/lm_head": op_row(BF, "lm_head", ["lm_head"], [1024]) | {"launches": {p: list(launch_pair) for p in raw["phases"]}}}})
    op = op_scope.operators[f"{BF}_R1024/lm_head"]
    assert cell_attests_launch(table_cg, op_scope, op, launch_pair, "sm_121", 16, cg_cell["runtime"]["image"])
    assert not cell_attests_launch(table_cg, replace(op_scope, graph_mode="none"), op, launch_pair, "sm_121", 16, cg_cell["runtime"]["image"])
    head = ("lm_head", {"format": f"{BF}_R1024", "family": BF, "contract": op.activation_contract, "local_shape": (1024, 1024)})
    rec = {"kind": "dense", "state": "served", "reason": None, "symbol": launch_pair[0], "decoder": launch_pair[1],
           "contract": op.activation_contract, "policy": f"{BF}:resident", "platform": "sm_121", "shape": "M16:N1024:K1024"}
    launches = {(f"{BF}_R1024/lm_head", p): [*launch_pair, op.activation_contract, "sm_121"] for p in op_scope.phases}
    ranks = [{"rank": 0, "dispatch": [{"records": {"lm_head": rec}, "fallback_dispatches": 0},
                                      {"records": {"lm_head": rec | {"shape": "M1:N1024:K1024"}}, "fallback_dispatches": 0}]}]
    assert kl_dispatch_counts(ranks, head, 17, op_scope, launches, plan=dict(tensor_parallel=1), image=cg_cell["runtime"]["image"],
                              table=table_cg) == (2, 0)
    with pytest.raises(ValueError, match="unqualified KL head launch"):
        kl_dispatch_counts(ranks, head, 17, replace(op_scope, graph_mode="none"), launches, plan=dict(tensor_parallel=1),
                           image=cg_cell["runtime"]["image"], table=table_cg)

    # 3. C11 serving_execution_scope + serving_options + matches_serving_scope.
    base_plan, base_spec = {"tensor_parallel": 1, "shared_files": {}, "engine_options": {"max_model_len": 2048}}, {"checkpoint": "/ckpt"}
    assert measure.serving_options(base_plan, base_spec)["enforce_eager"] is True
    with pytest.raises(ValueError, match="refuses compilation_config"):
        measure.serving_options(base_plan, base_spec | {"engine_options": {"compilation_config": {"mode": "NONE"}}})
    cg_plan = base_plan | {"execution_mode": "compiled", "graph_mode": "full_replay",
                           "engine_options": {"max_model_len": 2048, "compilation_config": {"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"}}}
    opts = measure.serving_options(cg_plan, base_spec)
    assert opts["enforce_eager"] is False and opts["compilation_config"]["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert measure.serving_execution_scope(cg_plan, base_spec)[:3] == ("compiled", "full_replay", False)
    for bad_opts, err in (({"compilation_config": {"mode": "NONE", "cudagraph_mode": "PIECEWISE"}}, "cudagraph_mode='FULL_DECODE_ONLY'"),
                          ({"compilation_config": {"mode": "NONE", "cudagraph_mode": "FULL"}}, "cudagraph_mode='FULL_DECODE_ONLY'"),
                          ({"compilation_config": {"mode": "VLLM_COMPILE", "cudagraph_mode": "FULL_DECODE_ONLY"}}, "mode='NONE'"),
                          ({"compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"}}, "mode='NONE'"),
                          ({"compilation_config": {"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"}, "enforce_eager": 0}, "enforce_eager=False")):
        with pytest.raises(ValueError, match=err): measure.serving_execution_scope(cg_plan | {"engine_options": bad_opts}, base_spec)
    with pytest.raises(ValueError, match="requires graph_mode='full_replay'"):
        measure.serving_execution_scope(cg_plan | {"graph_mode": "none"}, base_spec)
    assert measure.is_compiled_decode_phase("full_replay", batch_size=4, context_length=1)
    assert not measure.is_compiled_decode_phase("full_replay", batch_size=1, context_length=4)
    rt = dict(contract_sha256=compiled.contract_sha256, tp=1, image_digest=compiled.runtime_image_digest,
              tessera_commit=compiled.tessera_commit, execution_mode="compiled", graph_mode="full_replay", decode_once=compiled.tessera_e4m3_decode_once)
    assert matches_serving_scope(rt, compiled) and not matches_serving_scope(rt | {"graph_mode": "none"}, compiled)
    assert not matches_serving_scope(rt | {"forward_compiled": True}, compiled)

    # 4. Stage 4 served_arm on full_replay verifies live graph_whole replay (graph_replays==1) & records graph_replay_ms.
    gate = write(tmp_path, "cg_gate.safetensors", save({"input_ids": torch.tensor(((0, 1, 0), (1, 0, 2)), dtype=torch.int64)}))
    flags = {"engine_options": codec.text({"dtype": "bfloat16"})}
    cg_proto = write(tmp_path, "cg_t_proto.json", b"{}")
    cg_rec = receipt_fixture(tmp_path)
    cg_rec["evidence"] = {"protocol": cg_proto}
    cg_rec["scope"].update(execution_mode="compiled", graph_mode="full_replay", tessera_e4m3_decode_once="0",
                           protocol_sha256=cg_proto["sha256"], runtime_flags=flags,
                           operators={f"{BF}_R1024/q": op_row(BF, "q", ["q"], [1024])})
    cg_scope = ComminglingScope.parse(cg_rec["scope"])
    cg_rt = dict(contract_sha256=cg_scope.contract_sha256, tp=1, image_digest=cg_scope.runtime_image_digest,
                 tessera_commit=cg_scope.tessera_commit, execution_mode="compiled", graph_mode="full_replay", decode_once="0", flags=flags)
    seen_modes = []
    def run_teacher(graph_replays, out_name):
        out_dir = tmp_path / out_name; out_dir.mkdir()
        def call(_action, *, tokens, destination, teacher):
            logits = torch.tensor([0.25, 0.25, 0.5], dtype=torch.float64).log().expand(len(tokens), -1)
            return [score_window(SimpleNamespace(rank=0, hidden=logits, score_logits=lambda x: (x, {})), tokens, destination, teacher)]
        def fwd(prompts, *, mode, routes):
            seen_modes.append(mode)
            if mode == "graph_whole": return [{"rank": 0, "whole": 25.1, "graph_replays": graph_replays}], []
            return [], [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[2], logprobs=[{2: SimpleNamespace(logprob=log(0.5))}])])]
        served_arm(dict(kind="teacher", arm="teacher", gate_ids=gate,
                        source_files=write(tmp_path, f"src-{out_name}.json", codec.encoded({"m.safetensors": cg_scope.checkpoint_sha256})),
                        receipt=write(tmp_path, f"rec-{out_name}.json", codec.encoded(cg_rec))),
                   tmp_path, out_dir, dict(model="Qwen/Qwen4-35B-A3B", tensor_parallel=1), {}, {}, cg_rt, call, fwd, [], None, cg_scope, {}, contract_raw=None)
        return campaign_json((out_dir / "arm.json").read_bytes())
    assert run_teacher(1, "gold-cg-ok")["graph_replay_ms"] == 25.1 and "graph_whole" in seen_modes
    with pytest.raises(ValueError, match="did not replay a FULL CUDA graph"): run_teacher(0, "gold-cg-fail")


def test_compiled_full_replay_live_probe_and_stage2_trials(tmp_path, monkeypatch):
    from prismaquant.commingling_receipt import ComminglingReceipt
    from prismaquant.pact_campaign_receipt import compiled_decode_phase_names, slowest_rank_trials
    from prismaquant.pact_v2_binder import PhysicalSchedule, PinnedFile, WorkloadSpec, bind_commingling_plan
    from prismaquant.pact_v2_schedule_builder import (
        BlockTopology, EdgeTopology, ModelTopology, assemble_commingling_receipt, build_physical_schedule,
    )
    from tools.pact_runtime_live import LiveProbe

    # 1. C12 LiveProbe graph_whole times torch.cuda.CUDAGraph.replay without triggering Python apply/forward hooks.
    tick = iter([10.0, 35.1, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0])
    class FakeEvent:
        def __init__(self, enable_timing=True): self.t = 0.0
        def record(self): self.t = next(tick)
        def elapsed_time(self, other): return other.t - self.t
    class FakeGraph:
        def replay(self): return "replayed"
    class FakeMethod:
        def __init__(self): self.calls = 0
        def resident_tensors(self, mod): return []
        def apply(self, layer, x): self.calls += 1; return x
    class FakeLayer(torch.nn.Module):
        def __init__(self): super().__init__(); self.quant_method = FakeMethod()
        def forward(self, x): return self.quant_method.apply(self, x)
    class FakeModel(torch.nn.Module):
        def __init__(self): super().__init__(); self.q = FakeLayer()
        def forward(self, input_ids, positions): return self.q(input_ids)
    monkeypatch.setitem(sys.modules, "tessera.serving", SimpleNamespace(
        telemetry=SimpleNamespace(start_route_trace=lambda _p: SimpleNamespace(count=lambda l, r: None), stop_route_trace=lambda: None)))
    monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0, get_tensor_model_parallel_world_size=lambda: 1))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.vocab_parallel_embedding",
                        SimpleNamespace(ParallelLMHead=type("FakeLMHead", (), {})))
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent, raising=False)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph, raising=False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    model = FakeModel()
    probe = LiveProbe(model, {"q": "q"}, {"q": {"fixed": False}}, 1, str(tmp_path), 1)
    try:
        g = FakeGraph()
        probe.begin("graph_whole", [[1]], {})
        model(torch.tensor([[1]]), torch.tensor([[0]]))  # eager prefill step inside max_tokens=2
        g.replay()                                        # single FULL CUDA-graph decode replay
        assert probe.finish() == {"rank": 0, "whole": 25.1, "graph_replays": 1}
        assert probe.handles == {} and probe.counts == {} and model.q.quant_method.calls == 1
        probe.begin("graph_whole", [[1]], {})
        with pytest.raises(ValueError, match="expected 1 CUDA graph replay"): probe.finish()
        probe.begin("whole", [[1]], {})
        model(torch.tensor([1]), torch.tensor([0])); g.replay()
        with pytest.raises(ValueError, match="unexpected CUDA graph replay"): probe.finish()
    finally:
        probe.stack.close()
    # #6077: only a served embedding_gather record from the censused embedding owner is outside the block census.
    model.emb = FakeLayer()
    with pytest.raises(ValueError, match="missing or repeated embedding owner"):
        LiveProbe(model, {"q": "q"}, {"q": {"fixed": False}}, 1, str(tmp_path), 1, embedding="q")
    probe = LiveProbe(model, {"q": "q"}, {"q": {"fixed": False}}, 1, str(tmp_path), 1, embedding="emb")
    try:
        gather = dict(kind="embedding_gather", state="served", reason=None)
        probe.begin("whole", [[1]], {})
        probe.record_dispatch(model.emb, gather)
        assert probe.unmatched == 0
        for layer, record in ((model.emb, gather | {"kind": "dense"}), (model.emb, gather | {"state": "error"}),
                              (torch.nn.Identity(), gather)):
            probe.record_dispatch(layer, record)
        assert probe.unmatched == 3 and not probe.counts
        # A measured forward gathers its input embedding one time: no record and two records are refused (#6077).
        tick = iter(map(float, range(100)))
        block = dict(kind="dense", state="served", reason=None)
        def measured(probe, *gathers):
            probe.begin("whole", [[1]], {})
            for record in gathers:
                probe.record_dispatch(model.emb, record)
            probe.record_dispatch(model.q, block)
            model(torch.tensor([1]), torch.tensor([0]))
            return probe.finish()
        exact = measured(probe, gather)
        assert exact == dict(rank=0, whole=1.0, order=["q"], elapsed={}, joined={}, records={"q": block})
        assert probe.unmatched == 0 and probe.counts == {"q": 1} and probe.handles == {"q": None}
        def refused(call, *args):
            try:
                call(*args)
            except ValueError as refusal:
                return "native dispatch census differs" in str(refusal)
            return False
        # The head projection gathers nothing.
        model.compute_logits = lambda hidden: probe.record_dispatch(model.emb, gather) or hidden
        assert dict(missing=refused(measured, probe), duplicate=refused(measured, probe, gather, gather),
                    head=refused(probe.score_logits, torch.zeros(1))) == dict(missing=True, duplicate=True, head=True)
    finally:
        probe.stack.close()
    # A probe without an embedding owner has the same block census and time, and it has no owner for a gather record.
    probe = LiveProbe(model, {"q": "q"}, {"q": {"fixed": False}}, 1, str(tmp_path), 1)
    try:
        assert measured(probe) == exact
        with pytest.raises(ValueError, match="native dispatch census differs"):
            measured(probe, gather)
    finally:
        probe.stack.close()

    # 2. slowest_rank_trials compiled decode validation + schedule builder / binder end-to-end coverage.
    draw_ok = {"phase": "decode", "rep": 0, "order": ["a", "b"],
               "A": {"isolated": {"a": 1.0, "b": 2.0}, "whole": 3.4, "graph_replays": 1},
               "B": {"isolated": {"a": 1.1, "b": 2.1}, "whole": 3.6, "graph_replays": 1}}
    combined = slowest_rank_trials([[draw_ok]], compiled_decode_phases=frozenset({"decode"}))
    assert combined[0]["A"]["whole"] == 3.4 and combined[0]["A"]["graph_replays"] == 1
    for bad_a in (draw_ok["A"] | {"graph_replays": 0}, draw_ok["A"] | {"joined": {"b": 1.0}}):
        with pytest.raises(ValueError, match="invalid compiled CUDA graph event draw"):
            slowest_rank_trials([[draw_ok | {"A": bad_a}]], compiled_decode_phases=frozenset({"decode"}))

    ev = {"p": write(tmp_path, "cg_proto.json", b"{}")}
    phases_cg = {"decode": {"M": 1, "batch_size": 1, "context_length": 1},
                 "decode_b4": {"M": 4, "batch_size": 4, "context_length": 1},
                 "prefill": {"M": 8, "batch_size": 1, "context_length": 8}}
    assert compiled_decode_phase_names("full_replay", phases_cg) == frozenset({"decode", "decode_b4"})
    assert compiled_decode_phase_names("none", phases_cg) == frozenset()
    sc = receipt_fixture(tmp_path)["scope"] | {
        "execution_mode": "compiled", "graph_mode": "full_replay", "tessera_e4m3_decode_once": "0",
        "phases": phases_cg, "fixed_launches": {p: [] for p in phases_cg},
        "operators": {f"{BF}_R1024/{m}": op_row(BF, m, [m], [1024]) | {"launches": {p: ["s", "d"] for p in phases_cg}} for m in ("a", "b")},
    }
    obs = {"mean_ms": 0.1, "ci95_ms": [0.09, 0.11], "matched_aa_q95_ms": 0.005, "evidence": "p", "aa_evidence": "p"}
    backings = [{"rank": 0, "backing": f"b-{m}", "byte_count": 64, "owners": [{"operator": f"{BF}_R1024/{m}", "module": m, "tensor": "w"}]} for m in ("a", "b")]
    ev["resident_tensors"] = write(tmp_path, "cg_back.json", codec.encoded({
        "scope_sha256": ComminglingReceipt.parse(
            assemble_commingling_receipt(scope=sc, ticks_per_ms=1000, evidence=ev, inventory_basis="decoded_copy_only",
                                         resident_inventory=[]).receipt, directory=tmp_path, expected_scope=sc).scope_digest,
        "modules": {f"{BF}_R1024/{m}": [m] for m in ("a", "b")}, "backings": backings,
    }))
    def mk_rec(b_phases):
        return ComminglingReceipt.parse(assemble_commingling_receipt(
            scope=sc, ticks_per_ms=1000, evidence=ev, inventory_basis="resident_tensors",
            resident_inventory=[b | {"evidence": "resident_tensors"} for b in backings],
            boundary_rows=[{"phase": p, "edge": "a->b", "left": ["s", "d"], "right": ["s", "d"], "observation": obs} for p in b_phases],
            checkpoint_rows=[{"phase": p, "active_set": [BF], "observation": obs} for p in phases_cg],
        ).receipt, directory=tmp_path, expected_scope=sc)
    parsed_r = mk_rec(("prefill",))
    topo = ModelTopology((BlockTopology(0, "a", "a", ("a",), "input", "a", candidate_formats=((f"{BF}_R1024", f"{BF}_R1024"),)),
                          BlockTopology(0, "b", "b", ("b",), "input", "b", candidate_formats=((f"{BF}_R1024", f"{BF}_R1024"),))),
                         (EdgeTopology("a->b", 0, 1),), fixed_resident=(0,))
    sched = build_physical_schedule(
        topo, parsed_r, {"a": {f"{BF}_R1024": 1.0}, "b": {f"{BF}_R1024": 1.0}}, {("a", f"{BF}_R1024"): 64, ("b", f"{BF}_R1024"): 64},
        {(p, f"{BF}_R1024/{m}"): 1.0 for p in phases_cg for m in ("a", "b")}, byte_scope="wire",
    )
    s_pin = write(tmp_path, "cg_sched.json", sched.raw_bytes)
    sched_obj = PhysicalSchedule.read(PinnedFile(tmp_path / s_pin["path"], s_pin["sha256"]))
    wl = WorkloadSpec("request", 3, ((1, 1), (4, 1), (8, 1)))
    bound = bind_commingling_plan(parsed_r, sched_obj, wl)
    assert [(e.phase, e.equivalent_zero, bool(e.ticks)) for e in bound.edges] == [(0, True, False), (1, True, False), (2, False, True)]
    assert all(t > 0 for t in next(iter(bound.checkpoint_ticks.values())))
    for stray in ("decode", "decode_b4"):
        with pytest.raises(ValueError, match="must not carry eager boundary rows"):
            bind_commingling_plan(mk_rec(("prefill", stray)), sched_obj, wl)


@pytest.mark.parametrize("verified", [True, False])
def test_solve_case_replays_only_a_document_without_the_python_proof(tmp_path, monkeypatch, verified):
    from prismaquant import pact_campaign

    doc = dict(complete=True, status="complete", independent_python_verified=verified,
               points=[dict(point_id="p1", assignment={"q": BF})])
    replays = []
    monkeypatch.setattr(pact_campaign, "solve_and_publish_v2", lambda **_: doc, raising=False)
    monkeypatch.setattr(pact_campaign, "replay_pareto_v2", lambda *a, **_: replays.append(a[2]), raising=False)
    monkeypatch.setattr(pact_campaign, "replay_proposal_bytes", lambda _, point, digest: digest.encode(), raising=False)
    name, result = pact_campaign.solve_case("case", root=tmp_path, inputs={})
    digest = file_sha256hex(tmp_path / "case" / "frontier.json")
    assert (name, result["frontier"]["sha256"]) == ("case", digest) and replays == ([] if verified else [digest])
    assert (tmp_path / "case" / "p1" / "replay_proposal.json").read_bytes() == digest.encode()
    assert campaign_json((tmp_path / "case" / "p1" / "assignment.json").read_bytes()) == {"q": BF}


def test_published_engine_roots_fail_closed(tmp_path):
    from prismaquant.campaign_container_spec import published_engine_roots

    good = dict(schema="prismaquant.rust_bins_manifests.v1", architectures=dict(
        aarch64=dict(crates={"a": dict(path="/mnt/shared/rust-bins/aarch64/1/a"), "b": dict(path="/mnt/shared/rust-bins/aarch64/2/b")})))
    manifest = tmp_path / "prismaquant" / "rust_bins_manifests.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps(good))
    assert published_engine_roots(tmp_path) == {Path("/mnt/shared/rust-bins/aarch64")}
    crates = good["architectures"]["aarch64"]["crates"]
    refused = [json.dumps(good | dict(schema="other")), json.dumps(good | dict(architectures={})),
               json.dumps(good)[:-1] + ', "schema": "prismaquant.rust_bins_manifests.v1"}',
               json.dumps(good | dict(architectures=dict(aarch64=dict(crates={})))),
               json.dumps(good | dict(architectures=dict(aarch64=dict(crates=crates | {"c": dict(path="/mnt/shared/other/c")}))))]
    for path in ("//mnt/shared/rust-bins/aarch64/1/a", "mnt/a", "/mnt/shared/rust-bins/../a", " /mnt/a", "/mnt/a\x00", "/"):
        refused.append(json.dumps(good | dict(architectures=dict(aarch64=dict(crates={"a": dict(path=path)})))))
    for raw in refused:
        manifest.write_text(raw)
        with pytest.raises(RuntimeError):
            published_engine_roots(tmp_path)
    manifest.unlink()
    (tmp_path / "real.json").write_text(json.dumps(good))
    manifest.symlink_to(tmp_path / "real.json")
    with pytest.raises(ValueError, match="non-symlink"):
        published_engine_roots(tmp_path)



def test_sparse_stage1_prefix_and_incremental_join(tmp_path, stage1_bundle, monkeypatch):
    from prismaquant import pact_campaign_probe as probe
    from prismaquant.pact_campaign_jobs import join_stage1
    from prismaquant.pact_continuous_surface import require_b2_measurement

    run = stage1_bundle
    full = tmp_path / "full"
    full.mkdir()
    part = run.parts[1]
    unit = part["block"] + ".0.gate"
    menu = list(read_pin(tmp_path, part["wire_shard"])["catalog"])
    run.stage(run.spec | part, tmp_path, full, device="cpu")
    exact = campaign_json((full / "sensitivity.json").read_bytes())["per_unit"]
    f, other = menu[:2]
    assert exact[unit][f]["b2"] > 0.
    calls = []
    scorer = probe._projection_scores
    def count(n, w, g, x, rows, renders, contracts, maxima, **kwargs):
        calls.extend((n, fmt) for _, fs in contracts.values() for fmt in fs)
        return scorer(n, w, g, x, rows, renders, contracts, maxima, **kwargs)
    monkeypatch.setattr(probe, "_projection_scores", count)
    def measure(label, formats, **settings):
        dest = tmp_path / label
        dest.mkdir()
        run.stage(run.spec | part | dict(unit_formats={unit: formats}, **settings), tmp_path, dest, device="cpu")
        return file_pin(dest / "shard.json"), campaign_json((dest / "sensitivity.json").read_bytes())["per_unit"]
    ref, sparse = measure("prefix", [f, other], early_stop_bounds={unit: {f: 0., other: exact[unit][other]["b2"]}})
    assert sparse.keys() == {unit} and sparse[unit].keys() == {f, other}
    row = sparse[unit][f]
    assert row["status"] == row["cost_source"] == "early_stopped_lower_bound"
    assert row["completed_windows"] == 1 and row["total_windows"] == 2
    assert 0. < row["b2_lower_bound"] <= exact[unit][f]["b2"]
    assert calls.count((unit, f)) == 1 and calls.count((unit, other)) == 2 and len(calls) == 3
    assert sparse[unit][other] == exact[unit][other] and "b2" not in row
    with pytest.raises(ValueError, match="measured"):
        require_b2_measurement(row)
    joined = tmp_path / "seed"
    join_stage1(run.spec | dict(unit_formats={unit: [f, other]}, shards=[ref]), tmp_path, joined)
    prior = {k: file_pin(joined / (k + ".json")) for k in ("catalog", "sensitivity")}
    retry, complete = measure("complete", [f])
    assert complete[unit] == {f: exact[unit][f]}
    damaged = read_pin(joined, prior["catalog"])
    sibling = next(n for n in exact if n != unit)
    full_cache = read_pin(full, read_pin(full, file_pin(full / "shard.json"))["cache"])
    damaged["catalog"][other][sibling] = full_cache["catalog"][other][sibling]
    orphan = prior | {"catalog": write(tmp_path, "orphan-wire.json", codec.encoded(damaged))}
    with pytest.raises(ValueError, match="incomplete prior B2 format menu"):
        join_stage1(run.spec | dict(previous=orphan, unit_formats={unit: [f]}, shards=[retry]), tmp_path, tmp_path / "orphan")
    dest = tmp_path / "refined"
    def refine(previous, output):
        request = run.spec | dict(previous=previous, unit_formats={unit: [f]}, shards=[retry])
        path = tmp_path / (output.name + ".json")
        path.write_bytes(codec.encoded(request))
        campaign_main(["join-stage1", str(path), str(output)])
    refine(prior, dest)
    refs = campaign_json((dest / "sensitivity.json").read_bytes())
    assert Path(refs[0]["path"]).parent == dest / "refinement"
    rows = [read_pin(dest, pin)["per_unit"][unit] for pin in refs]
    assert rows == [{other: exact[unit][other]}, {f: exact[unit][f]}]
    refine({k: file_pin(dest / (k + ".json")) for k in prior}, tmp_path / "again")
    assert campaign_json((tmp_path / "again/sensitivity.json").read_bytes()) == refs
    mixed = prior | {"sensitivity": file_pin(dest / "sensitivity.json")}
    with pytest.raises(ValueError, match="prior join indexes differ"):
        join_stage1(run.spec | dict(previous=mixed, unit_formats={unit: [f]}, shards=[retry]), tmp_path, tmp_path / "mixed")
    with pytest.raises(ValueError, match="invalid sparse formats"):
        measure("illegal", ["invalid"])
    bad = read_pin(tmp_path, retry)
    doc = read_pin(Path(retry["path"]).parent, bad["sensitivity"])
    root = Path(retry["path"]).parent
    cell = doc["per_unit"][unit][f]
    for label, value, reason in (("invalid", None, "invalid wire_health"), ("conflict", "leak", "conflicting Stage 1 scores")):
        cell["wire_health"] = value
        changed = bad | dict(sensitivity=write(root, label + "-cost", codec.encoded(doc)))
        write(root, label, codec.encoded(changed))
        with pytest.raises(ValueError, match=reason):
            join_stage1(run.spec | dict(previous=prior, unit_formats={unit: [f]}, shards=[file_pin(root / label)]),
                        tmp_path, tmp_path / label)
    del cell["wire_health"]
    cell["b2"] = 0.
    bad["sensitivity"] = write(root, "bad-cost.json", codec.encoded(doc))
    bad_ref = write(root, "bad-shard.json", codec.encoded(bad))
    with pytest.raises(ValueError, match="conflicting Stage 1 scores"):
        join_stage1(run.spec | dict(previous=prior, unit_formats={unit: [f]},
                    shards=[bad_ref | dict(path=str(root / bad_ref["path"]))]), tmp_path, tmp_path / "bad-join")


def test_sparse_jobs_encode_requested_physical_roles_and_reuse_joined_wire(
        wire_campaign, campaign_checkout, tmp_path, monkeypatch):
    from tessera import export
    from prismaquant import pact_campaign_wire as wire

    plan, spec, blocks, formats, _ = wire_campaign
    a, b = blocks[0]["members"]
    expert = blocks[1]["members"][0]
    selected = {a: [formats[0]], b: [formats[1]], expert: [formats[0]]}
    work, out = tmp_path / "jobs-work", tmp_path / "sparse-jobs"
    work.mkdir()
    jobs(dict(stage="wire-shard", plan_inputs=spec["plan_inputs"], topology=spec["topology"],
              measurement={}, image=QWEN4_IMAGE, work_dir=str(work), experts_per_shard=1,
              layers_per_shard=2, unit_formats=selected), tmp_path, out, out)
    job, = campaign_json((out / "jobs.json").read_bytes())
    shards = read_pin(out, job["spec"])["shards"]
    assert [s["unit_formats"] for s in shards] == [{a: [formats[0]], b: [formats[1]]}, {expert: [formats[0]]}]
    encode = Mock(wraps=export.encode_linears_planes)
    monkeypatch.setattr(export, "encode_linears_planes", encode)
    dest = tmp_path / "first-wires"
    wire.wire_shard(spec | dict(shards=shards), tmp_path, dest, device="cpu")
    # One split source (two slices), one whole dense source and one routed source.
    assert sum(len(call.args[0]) for call in encode.call_args_list) == 4
    refs = read_pin(dest, file_pin(dest / "bundle.json"))["shards"]
    catalog = {}
    for ref in refs:
        root = (dest / ref["path"]).parent
        for f, units in read_pin(dest, ref)["catalog"].items():
            for n, record in units.items():
                for r in wire_roles(record):
                    r["rel_path"] = str(root / r["file"])
                catalog.setdefault(f, {})[n] = record
    assert {(n, f) for f, units in catalog.items() for n in units} == {(n, fs[0]) for n, fs in selected.items()}
    prior = write(tmp_path, "prior.json", codec.encoded(dict(catalog=catalog) |
                  {k: spec[k] for k in ("plan_inputs", "source_files", "hessian_reference")}))
    encode.reset_mock()
    reads = Mock(wraps=wire.read_pin)
    monkeypatch.setattr(wire, "read_pin", reads)
    dest = tmp_path / "reused"
    wire.wire_shard(spec | dict(shards=shards, prior_catalog=prior), tmp_path, dest, device="cpu")
    assert [c.args[1] for c in reads.call_args_list].count(prior) == 1
    assert encode.call_count == 0
    for ref, shard in zip(read_pin(dest, file_pin(dest / "bundle.json"))["shards"], shards, strict=True):
        reused = read_pin(dest, ref)["catalog"]
        for n, (f,) in shard["unit_formats"].items():
            assert wire_roles(reused[f][n]) == [dict(r, rel_path=r["file"]) for r in wire_roles(catalog[f][n])]


def test_planned_dense_sigma_reencodes_dense_wires_and_reuses_routed(
        wire_campaign, campaign_checkout, tmp_path, monkeypatch, put):
    """A prior catalog made at Tessera's sigma 1.0, offered under a plan with dense sigma 0.05: identity decides reuse."""
    from tessera import export
    from prismaquant import pact_campaign_wire as wire

    plan, spec, blocks, formats, _ = wire_campaign
    a, b = blocks[0]["members"]
    expert = blocks[1]["members"][0]
    selected = {a: [formats[0]], b: [formats[1]], expert: [formats[0]]}
    encode = Mock(wraps=export.encode_linears_planes)
    monkeypatch.setattr(export, "encode_linears_planes", encode)

    def bundle(spec, label):
        work, out = tmp_path / f"{label}-work", tmp_path / f"{label}-jobs"
        work.mkdir()
        jobs(dict(stage="wire-shard", plan_inputs=spec["plan_inputs"], topology=spec["topology"], measurement={},
                  image=QWEN4_IMAGE, work_dir=str(work), experts_per_shard=1, layers_per_shard=2,
                  unit_formats=selected), tmp_path, out, out)
        job, = campaign_json((out / "jobs.json").read_bytes())
        return read_pin(out, job["spec"])

    def catalog_of(dest):
        catalog = {}
        for ref in read_pin(dest, file_pin(dest / "bundle.json"))["shards"]:
            root = (dest / ref["path"]).parent
            for f, units in read_pin(dest, ref)["catalog"].items():
                for n, record in units.items():
                    for r in wire_roles(record):
                        r["rel_path"] = str(root / r["file"])
                    catalog.setdefault(f, {})[n] = record
        return catalog

    legacy = bundle(spec, "legacy")
    assert "ldlq_sigma" not in legacy and not legacy.keys() & WINDOW.keys()
    windowed = bundle(spec | dict(plan_inputs=put("window-plan", read_pin(tmp_path, spec["plan_inputs"]) | WINDOW)), "window")
    assert {k: windowed[k] for k in WINDOW} == WINDOW
    wire.wire_shard(spec | dict(shards=legacy["shards"]), tmp_path, tmp_path / "legacy-wires", device="cpu")
    prior = catalog_of(tmp_path / "legacy-wires")
    damped = spec | dict(plan_inputs=put("damped-plan", read_pin(tmp_path, spec["plan_inputs"]) | dict(ldlq_sigma={"dense": 0.05})))
    job = bundle(damped, "damped")
    assert job["ldlq_sigma"] == {"dense": 0.05}
    ref = write(tmp_path, "prior.json", codec.encoded(dict(catalog=prior) |
                {k: damped[k] for k in ("plan_inputs", "source_files", "hessian_reference")}))
    encode.reset_mock()
    dest = tmp_path / "damped-wires"
    wire.wire_shard(damped | dict(shards=job["shards"], ldlq_sigma=job["ldlq_sigma"], prior_catalog=ref), tmp_path, dest,
                    device="cpu")
    # Encoded again: the split dense source (two slices) and the whole one. Copied: the routed expert.
    assert sum(len(call.args[0]) for call in encode.call_args_list) == 3
    reused = catalog_of(dest)
    for n, (f,) in selected.items():
        for old, new in zip(wire_roles(prior[f][n]), wire_roles(reused[f][n]), strict=True):
            sigma = new["identity"]["calibration"]["settings"]["ldlq_sigma"]
            assert old["identity"]["calibration"]["settings"]["ldlq_sigma"] == 1.0
            if n == expert:
                assert sigma == 1.0 and (new["weight_wire_key"], new["blob_sha256"]) == (old["weight_wire_key"], old["blob_sha256"])
            else:
                assert sigma == 0.05 and new["weight_wire_key"] != old["weight_wire_key"]


def test_b2_splits_only_rank_local_scales_on_a_shared_input():
    from prismaquant.pact_campaign_probe import measure_b2

    t1 = FP8 + "_R1024"
    t2 = t1 + "@e4m3_per_row_unfloored_t2"
    x = torch.zeros(1, 2048)
    x[0, 0], x[0, 1], x[0, 1024] = 448., 431., 2**-12
    w = torch.zeros_like(x)
    w[0, 1024] = 1
    widths = {"full": 2048, "split": 1024}
    renders = {(n, f): w for n in widths for f in (t1, t2)}
    window = [((n,), x, (w,), torch.ones(1, 1, 1)) for n in widths]
    scores, _ = measure_b2(torch.zeros(1, 1), widths, renders, [t1, t2], {}, 1, windows=[window],
                           structures=dict.fromkeys(widths, "dense"), rank_k=widths)
    assert scores["full", t1] == 2**-25 and scores["split", t1] == 0
    assert scores["full", t2] == scores["split", t2] > 0


def test_early_stop_squares_only_complete_signed_joint_scores(monkeypatch):
    from prismaquant.pact_campaign_probe import measure_b2
    from prismaquant import perturbed_x_cache
    # W subtracts half the output. The activation term on the rendered weight restores it.
    monkeypatch.setattr(perturbed_x_cache, "_activation_qdq", lambda x, *a, **kw: x * 2)
    w = torch.tensor([[4., 2.]])
    x = torch.tensor([[1., 2.]])
    g = torch.ones(1, 1, 1)
    fmt = FP8 + "_R512@e4m3_per_row_unfloored_t2"
    window = [(("q",), x, (w,), g)]
    result, seen = measure_b2(torch.tensor([[0], [0]]), {"q": None}, {("q", fmt): w/2}, [fmt], {},
                              1, structures={"q": "dense"}, windows=[window, window], early_stop_bounds={("q", fmt): 0.})
    assert result == {("q", fmt): 0.} and seen == {"q": 2}


def test_join_binds_protocol_prefix_and_legacy_cache(stage1_bundle, tmp_path):
    from prismaquant.pact_campaign_jobs import join_stage1

    run = stage1_bundle
    out = tmp_path / "source"
    out.mkdir()
    run.stage(run.spec | {"shards":run.parts}, tmp_path, out, device="cpu")
    refs = [file_pin(out / r["path"]) for r in read_pin(out, file_pin(out / "bundle.json"))["shards"]]
    root = Path(refs[0]["path"]).parent
    shard = read_pin(root, refs[0])
    doc = read_pin(root, shard["sensitivity"])
    unit, = doc["per_unit"]
    fmt = next(iter(doc["per_unit"][unit]))
    partial = deepcopy(doc)
    cell = partial["per_unit"][unit][fmt]
    cell.update(b2_lower_bound=cell.pop("b2")/2, completed_windows=1, total_windows=2,
                status="early_stopped_lower_bound", cost_source="early_stopped_lower_bound")
    def changed(label, cost):
        ref = write(root, label, codec.encoded(shard | dict(sensitivity=write(root, label+"-cost", codec.encoded(cost)))))
        return file_pin(root / ref["path"])
    for field, value in (("components", ["W"]), ("weights_sha256", "0"*64), ("routing_traces_sha256", None),
                         ("temperature", 2.), ("seq_len", 1), ("token_scope", "last"), ("probe_distribution", "normal"),
                         ("cost_currency", "mse"), ("total_seqs", 3), ("prefix", None)):
        bad = changed(field, partial if field == "prefix" else doc | {field:value})
        with pytest.raises(ValueError, match="B2"):
            join_stage1(run.spec | {"shards":[bad, *refs[1:]]}, tmp_path, tmp_path / field)
        assert not (tmp_path / field / "catalog.json").exists()
    menu = {unit:list(doc["per_unit"][unit])}
    join_stage1(run.spec | dict(shards=[bad], unit_formats=menu), tmp_path, tmp_path / "partial")
    assert read_pin(tmp_path, file_pin(tmp_path / "partial/catalog.json"))["join_mode"] == "refinement"

    seed = tmp_path / "seed"
    join_stage1(run.spec | dict(shards=[refs[0]], unit_formats=menu), tmp_path, seed)
    prior = read_pin(seed, file_pin(seed / "catalog.json"))
    for key in ("stage1_draw_sha256", "stage1_inputs", "sensitivity_shards_sha256"):
        prior.pop(key)
    def extend(label, old):
        previous = dict(sensitivity=file_pin(seed / "sensitivity.json"), catalog=write(tmp_path, label, codec.encoded(old)))
        join_stage1(run.spec | dict(shards=[refs[0]], unit_formats=menu, previous=previous), tmp_path, tmp_path / (label+"-out"))
    extend("legacy", prior)
    for key in ("source_files", "hessian_reference", "hout_diags", "input_scales"):
        with pytest.raises(ValueError, match="prior catalog differs"):
            extend(key, prior | {key:dict(path="other", sha256="0"*64)})
    wrong = deepcopy(prior)
    wire_roles(wrong["catalog"][fmt][unit])[0]["rel_path"] = "elsewhere"
    with pytest.raises(ValueError, match="differs from shard cache"):
        extend("foreign-cache", wrong)

    blocks = read_pin(tmp_path, run.spec["topology"])["blocks"]
    roster = {b["module"]:dict(choices=[dict(assignment=dict.fromkeys(b["members"], f), resident_bytes=0)
                                        for _, f in b["candidate_formats"]]) for b in blocks}
    def propose(label, legal):
        join_stage1(run.spec | dict(shards=refs, proposal=dict(legal_blocks=legal, budgets=[dict(resident_bytes=0)])),
                    tmp_path, tmp_path / label)
    propose("pending", roster)
    release, = campaign_json((tmp_path / "pending/acquisition.json").read_bytes())["releases"]
    assert release["resident_cap_verified"] is False and release["incumbent"] is None
    roster[unit]["choices"][0]["assignment"] = {"forged":fmt}
    with pytest.raises(ValueError, match="pinned topology"):
        propose("forged", roster)


def _measure_refinement(wire_campaign, tmp_path, monkeypatch, menu, *, legacy=False, damping=None, stage1_extra=None):
    """``damping`` plans and echoes an ``ldlq_sigma`` map. ``stage1_extra`` adds request fields to the Stage 1 receipt
    and the join; the returned spec holds them."""
    from collections import OrderedDict
    from prismaquant import pact_campaign_probe as probe, pact_campaign_wire as wire
    from prismaquant.pact_campaign_jobs import join_stage1

    plan, spec, blocks, formats, weights = wire_campaign
    if damping is not None:
        spec = spec | dict(plan_inputs=write(tmp_path, "damped-plan", codec.encoded(plan | dict(ldlq_sigma=damping))),
                           ldlq_sigma=damping)
    block = blocks[0]
    unit = block["members"][0]
    domain = {n:formats + menu for b in blocks for n in b["members"]}
    pin = write(tmp_path, "domain", codec.encoded(dict(schema="prismaquant.pact_continuous_proposals.v1",
        plan_inputs_sha256=spec["plan_inputs"]["sha256"], topology_sha256=plan["topology_sha256"],
        scope_sha256="a"*64, contract_sha256=installed_runtime_snapshot().sha256, serving_image=QWEN4_IMAGE,
        qualified_formats=domain)))
    spec |= dict(refinement_domain=pin, k_probes=2, seed_base=5774)
    part = dict(block=block["module"], start=0, end=2, unit_formats={unit:menu})
    with pytest.raises(ValueError, match="invalid sparse formats"):
        wire.wire_shard(spec | part | dict(unit_formats={unit:[BF+"_R784"]}), tmp_path, tmp_path/"illegal", device="cpu")
    first = tmp_path / "wire"
    wire.wire_shard(spec | part, tmp_path, first, device="cpu")

    wire_ref = file_pin(first/"wire-shard.json")
    if legacy:
        manifest = read_pin(first, wire_ref)
        for fmt in menu:
            for i, role in enumerate(wire_roles(manifest["catalog"][fmt][unit])):
                del role["weight_wire_key"]
                filename = f"{fmt}-{i}.tessera"
                write(first, filename, (first / role["file"]).read_bytes())
                role.update(file=filename, rel_path=filename)
        write(first, "legacy.json", codec.encoded(manifest))
        wire_ref = file_pin(first/"legacy.json")

    class Teacher(torch.nn.Module):
        config = SimpleNamespace(hidden_size=64, vocab_size=64, num_hidden_layers=1)
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(5774)
                linear = torch.nn.Linear(64,64, bias=False, dtype=torch.bfloat16)
            linear.weight = torch.nn.Parameter(weights[unit], requires_grad=False)
            self.model.layers = torch.nn.ModuleList([torch.nn.Sequential(OrderedDict(a=linear))])
        def forward(self, input_ids, use_cache):
            x = torch.nn.functional.one_hot(input_ids, 64).bfloat16()
            return SimpleNamespace(logits=self.model.layers[0](x))

    files = read_pin(tmp_path, spec["source_files"])
    teacher = Teacher()
    monkeypatch.setattr(probe, "streamed_teacher", lambda *a, **kw: (teacher, SimpleNamespace(live_to_recipe_name=str, hidden_streams=lambda _: 1),
                        files, lambda *_:None, lambda _:None, lambda:dict(status="completed"), (0,0), lambda:(0,0)))
    def reserve(label, *, reserve_bytes=0):
        assert reserve_bytes <= 16 << 20
        return {"host_mem_available_bytes": 16 << 20}
    guard = SimpleNamespace(check=reserve, reservation_probe=lambda:reserve)
    monkeypatch.setattr(probe, "campaign_capture_guard", lambda _:guard)
    dest = tmp_path / "measure"
    dest.mkdir()
    probe.stage1(spec | part | dict(wire_shard=wire_ref), tmp_path, dest, device="cpu")
    shard = dest / "shard.json"
    if stage1_extra:
        doc = campaign_json(shard.read_bytes())
        doc["inputs"] |= stage1_extra
        shard, spec = dest / "shard-extra.json", spec | stage1_extra
        write(dest, shard.name, codec.encoded(doc))
    joined = tmp_path / "joined"
    join_stage1(spec | dict(unit_formats=part["unit_formats"], shards=[file_pin(shard)]), tmp_path, joined)
    previous = {k:file_pin(joined/(k+".json")) for k in ("catalog","sensitivity")}
    return spec, part, unit, joined, previous


def test_nonseed_refinement_and_wire_only_repair(wire_campaign, campaign_checkout, tmp_path, monkeypatch):
    from prismaquant import pact_campaign_wire as wire
    from prismaquant.pact_campaign_jobs import join_stage1
    from prismaquant.pact_continuous_surface import WireCatalog
    from prismaquant.pact_frontier_acquisition import propose

    fmt = BF + "_R768"
    spec, part, unit, joined, previous = _measure_refinement(wire_campaign, tmp_path, monkeypatch, [fmt])
    catalog = read_pin(joined, previous["catalog"])["catalog"]
    obs = read_pin(joined, read_pin(joined, previous["sensitivity"])[0])["per_unit"]
    assert set(obs) == {unit} and obs[unit][fmt]["b2"] > 0.
    for row in wire_roles(catalog[fmt][unit]):
        Path(row["rel_path"]).unlink()
    batch, = propose(obs, {"dense":dict(layer=0,choices=[dict(assignment={unit:fmt},resident_bytes=1)])},
                     [dict(resident_bytes=1)], WireCatalog(catalog, joined))["next_batches"]
    assert batch["missing_evals"] == [] and batch["wire_formats"] == {unit:[fmt]}
    work = tmp_path/"jobs-work"
    work.mkdir()
    for stage in ("wire-shard", "stage1"):
        out = tmp_path / (stage+"-jobs")
        jobs(dict(stage=stage, plan_inputs=spec["plan_inputs"], topology=spec["topology"], refinement_domain=spec["refinement_domain"],
                  measurement={}, image=QWEN4_IMAGE, experts_per_shard=1, work_dir=str(work), **batch), tmp_path, out, out)
        jobs_out = campaign_json((out/"jobs.json").read_bytes())
        if stage == "wire-shard":
            job, = jobs_out
            roster = read_pin(out, job["spec"])["unit_formats"]
        else:
            assert jobs_out == []
    repair = tmp_path / "replacement"
    merged = tmp_path / "merged"
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin
    runtime = load_tessera_serving_runtime_pin()
    producer = dict(platform="aarch64-cuda", image=QWEN4_IMAGE, gpu_arch="sm_121",
                    tessera_commit=runtime.producer_commit, contract_sha256=runtime.contract_sha256)
    monkeypatch.setattr(wire, "_wire_provenance", lambda *_: producer)
    wire.wire_shard(spec | part | dict(unit_formats=roster, prior_catalog=previous["catalog"]), tmp_path, repair, device="cpu")
    replacement = campaign_json((repair / "wire-shard.json").read_bytes())
    def rejoin(label, receipt, destination):
        write(repair, label, codec.encoded(replacement | {"producer": receipt}))
        join_stage1(spec | dict(previous=previous, unit_formats=roster, wire_shards=[file_pin(repair / label)]),
                    tmp_path, destination)
    with pytest.raises(ValueError, match="wire producer receipt differs"):
        rejoin("wrong-gpu.json", producer | {"gpu_arch": "gfx1201"}, tmp_path / "rejected")
    rejoin("attested.json", producer, merged)
    table = campaign_json((merged/"catalog.json").read_bytes())["catalog"]
    assert (merged/"sensitivity.json").read_bytes() == (joined/"sensitivity.json").read_bytes()
    for row in wire_roles(table[fmt][unit]):
        path = Path(row["rel_path"])
        assert path.parent == repair and file_sha256hex(path) == row["blob_sha256"]
        assert row["producer"] == producer and "copied_by" not in row


def test_mode_only_routed_hessian_survives_join_repair_and_acquisition(wire_campaign, campaign_checkout, tmp_path, monkeypatch):
    """A bare moe_hessian_mode joins as its resolved 0.10, so wire-only repair and acquisition read the same draw.
    The fixture capture has no routed blend, so the mode is named on the receipts and the joins, which do not open it."""
    from prismaquant import pact_campaign_wire as wire
    from prismaquant.pact_campaign_io import hessian_experts, routed_hessian_policy, trace_digests
    from prismaquant.pact_campaign_jobs import join_stage1
    from prismaquant.pact_frontier_acquisition import _fit_features

    plan = wire_campaign[0]
    mode = dict(moe_hessian_mode="routing_weighted_gate_up")
    fmt = BF + "_R768"
    spec, part, unit, joined, previous = _measure_refinement(wire_campaign, tmp_path, monkeypatch, [fmt], stage1_extra=mode)
    prior = read_pin(joined, previous["catalog"])
    assert prior["stage1_inputs"]["moe_hessian_eps"] == 0.1 and "moe_hessian_mode" not in prior["stage1_inputs"]
    for row in wire_roles(prior["catalog"][fmt][unit]):
        Path(row["rel_path"]).unlink()
    repair = tmp_path / "replacement"
    wire.wire_shard({k: v for k, v in spec.items() if k not in mode} | part | dict(prior_catalog=previous["catalog"]),
                    tmp_path, repair, device="cpu")
    replacement = campaign_json((repair / "wire-shard.json").read_bytes())
    replacement["inputs"] |= mode
    write(repair, "mode.json", codec.encoded(replacement))
    merged = tmp_path / "merged"
    join_stage1(spec | dict(previous=previous, unit_formats=part["unit_formats"], wire_shards=[file_pin(repair / "mode.json")]),
                tmp_path, merged)
    stage1 = campaign_json((merged / "catalog.json").read_bytes())["stage1_inputs"]
    assert stage1["moe_hessian_eps"] == 0.1
    for row in wire_roles(campaign_json((merged / "catalog.json").read_bytes())["catalog"][fmt][unit]):
        assert Path(row["rel_path"]).parent == repair
    # Adaptive acquisition compares the joined draw with a fit capture made with the default blend.
    calibration = dict(fit_ids_file_sha256=stage1["fit_ids"]["sha256"],
                       **{k + "_sha256": stage1[k]["sha256"] for k in ("routing_traces", "route_capture", "source_files")},
                       **routed_hessian_policy(mode), **trace_digests(stage1), **hessian_experts(plan))
    capture = write(tmp_path, "mode-capture.json", codec.encoded(dict(identity=dict(units={}, calibration=calibration))))
    reference = write(tmp_path, "mode-reference.json", codec.encoded(
        dict(canonical_capture=capture, provenance=dict(calibration, hessian_role="fit"))))
    inputs = stage1 | dict(hessian_reference=reference)
    assert _fit_features({}, {}, plan, inputs, tmp_path) == {}
    with pytest.raises(ValueError, match="routed Hessian calibration"):
        _fit_features({}, {}, plan, {k: v for k, v in inputs.items() if k != "moe_hessian_eps"}, tmp_path)


def test_stage1_join_refuses_a_wire_at_another_planned_sigma(wire_campaign, campaign_checkout, tmp_path, monkeypatch):
    """Dense wires encoded at the planned 0.05 join; the same Stage 1 receipt naming a 1.0 wire is refused."""
    from prismaquant.pact_campaign_jobs import join_stage1

    fmt = BF + "_R768"
    spec, part, unit, joined, previous = _measure_refinement(wire_campaign, tmp_path, monkeypatch, [fmt],
                                                            damping={"dense": 0.05})
    table = read_pin(joined, previous["catalog"])["catalog"]
    assert {r["identity"]["calibration"]["settings"]["ldlq_sigma"] for r in wire_roles(table[fmt][unit])} == {0.05}
    dest = tmp_path / "measure"
    shard = campaign_json((dest / "shard.json").read_bytes())
    cache = read_pin(dest, shard["cache"])
    for role in wire_roles(cache["catalog"][fmt][unit]):
        role["identity"]["calibration"]["settings"]["ldlq_sigma"] = 1.0
    shard["cache"] = write(dest, "cache-sigma-1.json", codec.encoded(cache))
    write(dest, "shard-sigma-1.json", codec.encoded(shard))
    with pytest.raises(ValueError, match="wire ldlq_sigma"):
        join_stage1(spec | dict(unit_formats=part["unit_formats"], shards=[file_pin(dest / "shard-sigma-1.json")]),
                    tmp_path, tmp_path / "rejected")


def test_new_alias_upgrades_only_equivalent_ordered_legacy_roles():
    from prismaquant.pact_campaign_jobs import _join_wire_record

    bare = FP4 + "_R896"
    alias = bare + "@e2m1_group16_ue4m3_dynamic_t2"
    old = [dict(identity=dict(dense_slice=dict(row_offset=i), input_global_scale=2.), rel_path=str(i),
                blob_bytes=8, rank_blob_bytes=[4, 4], blob_sha256="f"*64, source_wire_sha256="f"*64) for i in range(2)]
    new = [dict(r, identity=dict(dense_slice=r["identity"]["dense_slice"]), rel_path=f"new{i}",
                weight_wire_key=str(i)*64) for i, r in enumerate(old)]
    catalog = {bare: {"q": deepcopy(old)}}
    for field, value in dict(blob_bytes=9, rank_blob_bytes=[3, 5], blob_sha256="a"*64, source_wire_sha256="a"*64,
                             identity=old[0]["identity"]).items():
        with pytest.raises(ValueError, match="conflicting Stage 1 wire"):
            _join_wire_record(catalog, alias, "q", [new[0], new[1] | {field: value}], repair=False)
        assert catalog == {bare: {"q": old}}
    _join_wire_record(catalog, alias, "q", new, repair=False)
    assert catalog[alias]["q"] == new
    assert catalog[bare]["q"] == [dict(r, weight_wire_key=str(i)*64) for i, r in enumerate(old)]


def test_stage1_reuses_only_shared_legacy_slices_in_each_wave(wire_campaign, tmp_path, monkeypatch):
    """One CPU, less than 2 GiB. Both activation operators read slice zero from the same file."""
    from tessera.unit_artifact import read_unit_artifact
    from prismaquant import pact_campaign_probe as probe, pact_campaign_wire as wire, pact_campaign_workspace as workspace

    bare = FP8 + "_R768"
    alias = bare + "@e4m3_per_row_unfloored_t2"
    spec, part, unit, _, _ = _measure_refinement(wire_campaign, tmp_path, monkeypatch, [bare, alias], legacy=True)
    root = tmp_path / "wire"
    shard = campaign_json((root / "legacy.json").read_bytes())
    left, right = (shard["catalog"][fmt][unit] for fmt in (bare, alias))
    right[0] = deepcopy(left[0])
    assert right[1]["file"] != left[1]["file"]
    ref = write(root, "partial.json", codec.encoded(shard))
    raw = [(root / p["file"]).read_bytes() for p in left]
    assert raw[0] != raw[1]
    expected = torch.cat([read_unit_artifact(blob).bfloat16() for blob in raw])
    decoded, live, seen = [], [], []
    decode, score = wire._decode_role, wire.scored_wires
    def observe(blob, weight, recipe):
        decoded.append(raw.index(blob))
        result = decode(blob, weight, recipe)
        live.append(weakref(result))
        return result
    def check(*args, **kwargs):
        if not args[-1]:
            assert all(r() is None for r in live)
        renders, cells = score(*args, **kwargs)
        live.extend(weakref(view) for view in args[-1].values())
        for (name, fmt), render in renders.items():
            assert name == unit and torch.equal(render, expected)
            seen.append(fmt)
            live.append(weakref(render))
        return renders, cells
    monkeypatch.setattr(wire, "_decode_role", observe)
    monkeypatch.setattr(wire, "scored_wires", check)
    plan, _, _, _, weights = wire_campaign
    check({unit: weights[unit]}, [bare, alias], root, deepcopy(shard["catalog"]), plan["source_keys"], {}, {})
    assert decoded == [0, 1, 1] and seen == [bare, alias] and all(r() is None for r in live)
    for label, calls in (("together", [0, 1, 1]), ("apart", [0, 1, 0, 1])):
        if label == "apart":
            monkeypatch.setattr(workspace, "stage1_waves", lambda spaces, guard: [[key] for key in spaces])
        decoded.clear()
        seen.clear()
        dest = tmp_path / label
        dest.mkdir()
        probe.stage1(spec | part | dict(wire_shard=file_pin(root / ref["path"])), tmp_path, dest, device="cpu")
        assert decoded == calls and seen == [bare, alias]
        assert all(r() is None for r in live)
        assert (dest / "sensitivity.json").read_bytes() == (tmp_path / "measure/sensitivity.json").read_bytes()


def test_legacy_wire_only_repair_authenticates_sliced_aliases(wire_campaign, tmp_path, monkeypatch):
    from prismaquant import pact_campaign_wire as wire
    from prismaquant.pact_campaign_jobs import join_stage1

    bare = FP8 + "_R768"
    alias = bare + "@e4m3_per_row_unfloored_t2"
    spec, part, unit, joined, previous = _measure_refinement(wire_campaign, tmp_path, monkeypatch, [bare, alias], legacy=True)
    prior = read_pin(joined, previous["catalog"])
    old = wire_roles(prior["catalog"][alias][unit])
    assert len(old) == 2 and all("weight_wire_key" not in r for r in old)
    for role in old:
        Path(role["rel_path"]).unlink()
    roster = {unit: [alias]}
    repair = tmp_path / "replacement"
    wire.wire_shard(spec | part | dict(unit_formats=roster, prior_catalog=previous["catalog"]), tmp_path, repair, device="cpu")
    replacement = read_pin(repair, file_pin(repair / "wire-shard.json"))
    def merge(label, manifest, old_catalog=previous["catalog"]):
        write(repair, label + ".json", codec.encoded(manifest))
        join_stage1(spec | dict(previous=previous | {"catalog": old_catalog}, unit_formats=roster,
                                wire_shards=[file_pin(repair / (label + ".json"))]), tmp_path, tmp_path / label)

    merge("merged", replacement)
    merged = campaign_json((tmp_path / "merged/catalog.json").read_bytes())["catalog"]
    for before, after in zip(old, wire_roles(merged[alias][unit]), strict=True):
        path = Path(after["rel_path"])
        assert path == repair / (after["weight_wire_key"] + ".tessera")
        assert file_sha256hex(path) == before["blob_sha256"] and after["identity"] == before["identity"]
    for sibling, repaired, before in zip(wire_roles(merged[bare][unit]), wire_roles(merged[alias][unit]),
                                         wire_roles(prior["catalog"][bare][unit]), strict=True):
        assert sibling == before | {"weight_wire_key": repaired["weight_wire_key"]}
        assert file_sha256hex(Path(sibling["rel_path"])) == before["blob_sha256"]
    assert (tmp_path / "merged/sensitivity.json").read_bytes() == (joined / "sensitivity.json").read_bytes()
    for key, value in (("blob_bytes", 1), ("blob_sha256", "a"*64), ("source_wire_sha256", "a"*64),
                       ("identity", old[0]["identity"] | {"input_global_scale": 9.0})):
        bad = deepcopy(replacement)
        wire_roles(bad["catalog"][alias][unit])[0][key] = value
        with pytest.raises(ValueError, match="conflicting Stage 1 wire|invalid physical wire"):
            merge(key, bad)
    for fmt in (bare, alias):
        wire_roles(prior["catalog"][fmt][unit])[0]["weight_wire_key"] = "a"*64
    with pytest.raises(ValueError, match="conflicting Stage 1 wire"):
        merge("wrong-key", replacement, write(tmp_path, "keyed-catalog.json", codec.encoded(prior)))


def test_nonseed_mixed_census_placement_and_export(tmp_path, put, campaign_checkout):
    from prismaquant.pact_campaign_jobs import plan_placements, stage2_placement
    from prismaquant.pact_frontier_acquisition import propose

    seed, high = BF + "_R512", BF + "_R640"
    middle = BF + "_R576"
    domain = {"q": [seed, middle, high], "k": [seed, middle]}
    block = dict(module="qkv", members=list(domain), candidate_formats=[[seed, seed]])
    topo = dict(blocks=[block], fixed_wire_manifest={})
    topology = put("topology", topo)
    config = put("model/config.json", dict(architectures=[QWEN4_ARCH]))
    plan = put("plan", dict(topology_sha256=topology["sha256"], shared_files={}, passthrough={}, fixed_entries={},
        model=str(tmp_path/"model"), architectures=[QWEN4_ARCH], tensor_parallel=1, config_sha256=config["sha256"],
        stacks={}, source_keys={n:n+".weight" for n in domain}, format_entries={seed:dict(grid="BF16", q256=512)}))
    costs = {"q": {seed: {"b2": 2.}, middle: {"b2": 1.}, high: {"b2": 0.}},
             "k": {seed: {"b2": 1.}, middle: {"b2": 2.}}}
    options = dict(layer=0, choices=[dict(assignment=dict.fromkeys(domain, seed), resident_bytes=2)], relaxed_formats=[domain])
    acquisition = propose(costs, {"qkv": options}, [dict(resident_bytes=3)], {(n,f) for n, fs in domain.items() for f in fs})
    census, = acquisition["missing_censuses"]
    assignment = census["assignment"]
    assert assignment == {"q": high, "k": seed}
    pin = put("domain", dict(schema="prismaquant.pact_continuous_proposals.v1", scope_sha256="a"*64,
        serving_image=QWEN4_IMAGE, contract_sha256=installed_runtime_snapshot().sha256, qualified_formats=domain,
        plan_inputs_sha256=plan["sha256"], topology_sha256=topology["sha256"], acquisition=acquisition))
    spec = dict(plan_inputs=plan, topology=topology)
    arm = dict(assignment=put("choices", assignment), placement=dict(layout="uniform"), checkpoint=str(tmp_path/"model"))
    for request, choices in ((spec, assignment), (spec | {"refinement_domain": pin}, {"q": seed, "k": high})):
        with pytest.raises(ValueError, match="assignment outside"):
            stage2_placement(request | arm, tmp_path, topo, choices, "mixed")
        choice_pin = arm["assignment"] if choices == assignment else put("swapped", choices)
        with pytest.raises(ValueError, match="assignment outside"):
            export_plan(request | {"assignment": choice_pin}, tmp_path, tmp_path/"bad-export")
    placements = tmp_path / "placements"
    plan_placements(spec | dict(refinement_domain=pin, arms={"control": dict(pattern=[middle], run_length=1, layout="uniform")}),
                    tmp_path, placements)
    control = campaign_json((placements / "placements.json").read_bytes())["control"]
    assert control["refinement_domain"]["sha256"] == pin["sha256"]
    assert read_pin(placements, control["assignment"]) == {"q": middle, "k": middle}
    for stage in ("stage2", "export-arm"):
        out = tmp_path / stage
        jobs(spec | dict(stage=stage, refinement_domain=pin, work_dir=str(tmp_path/"work"), measurement={},
                         image=QWEN4_IMAGE, arms={"mixed": arm}), tmp_path, out, out)
        job, = campaign_json((out/"jobs.json").read_bytes())
        payload = read_pin(out, job["spec"])
        if stage == "stage2":
            assert stage2_placement(payload, out, topo, assignment, "mixed") == (("uniform", {BF: 1}), None)
        else:
            export_plan(payload, out, out)
            assert {u: v["q256"] for u, v in campaign_json((out/"plan.json").read_bytes()).items()} == {
                "q.weight": 640, "k.weight": 512}


@pytest.mark.parametrize("sparse", [False, True])
def test_wire_producer_dispatch(tmp_path, campaign_checkout, put, sparse):
    images = {"aarch64-cuda": GLM_IMAGE, "x86_64-rocm": "registry/amd@sha256:" + "a" * 64}
    env = {"capture": {"image": GLM_IMAGE}, "serving": {"image": QWEN4_IMAGE}}
    model = tmp_path / "model"
    model.mkdir()
    fmt = BF + "_R1024"
    topology = put("topology", {"blocks": [dict(module=k, members=[k], candidate_formats=[[fmt, fmt]]) for k in ("a", "b")]})
    request = {}
    if sparse:
        request.update(unit_formats={}, wire_formats={u: [fmt] for u in ("a", "b")})
    plan = dict(model=str(model), topology_sha256=topology["sha256"], stacks={}, fixed_members={},
                architectures=[QWEN4_ARCH], shared_files={})

    def dispatch(name, environment, **options):
        target = tmp_path / name
        jobs(dict(stage="wire-shard", image=QWEN4_IMAGE, topology=topology, work_dir=str(tmp_path / "work"),
                  plan_inputs=put(name + "-plan", plan | dict(environment=environment)),
                  experts_per_shard=1, measurement={}, **request, **options), tmp_path, target, target)
        return [(r, read_pin(target, r["spec"]), json.loads(r["argv"][4]))
                for r in json.loads((target / "jobs.json").read_bytes())]

    for row, payload, launch in dispatch("legacy", env):
        assert row["placement"] == "aarch64"
        assert row["image"] == payload["image"] == launch["container"]["image"] == QWEN4_IMAGE
        assert "producer_platform" not in payload
    for index, invalid in enumerate(({}, {"x86_64-rocm": "registry/amd:latest"}, {"sparc-rocm": GLM_IMAGE})):
        with pytest.raises(ValueError, match="producer"):
            dispatch(f"invalid-{index}", env | {"producers": invalid})
    pins = env | {"producers": images}
    rows = dispatch("mixed", pins, wire_speeds={"celestia": 1.0})
    assert len(rows) == 2
    for (row, payload, launch), (platform, image), placement in zip(rows, images.items(), ("aarch64", "host:celestia"), strict=True):
        assert row["placement"] == placement and row["flux_submit_args"] == ["--requires=" + placement]
        assert row["image"] == payload["image"] == launch["container"]["image"] == image
        assert row["gpus"] == 1
        assert payload["producer_platform"] == launch["producer_platform"] == platform
        assert payload["environment"] == pins and payload["environment"]["serving"]["image"] == QWEN4_IMAGE
        if sparse:
            assert payload["unit_formats"] == {payload["block"]: [fmt]}


@pytest.mark.parametrize("tp", [1, 2])
def test_wire_bundle_admission_before_publication(tmp_path, campaign_checkout, put, tp):
    """One CPU, under 1 MiB of metadata. The checkpoint has no tensor payload."""
    model = tmp_path / "model"
    model.mkdir()
    shapes = dict(proj=(8192, 2048), lm_head=(248320, 2048))
    keys = {u: u + ".weight" for u in shapes}
    if tp == 1:
        header = codec.encoded({keys[u]: dict(shape=shape) for u, shape in shapes.items()})
        (model / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    blocks = [dict(module=u, members=[u], candidate_formats=[("f", "f")], layer_index=i)
              for i, u in enumerate(shapes)]
    topology = put("topology", dict(blocks=blocks))
    amd = {"x86_64-rocm": "registry/amd@sha256:" + "a" * 64}
    env = dict(capture=dict(image=GLM_IMAGE), serving=dict(image=QWEN4_IMAGE), producers=amd)
    plan = dict(model=str(model), topology_sha256=topology["sha256"], stacks={}, fixed_members={},
                architectures=[QWEN4_ARCH], shared_files={}, source_keys=keys, environment=env, tensor_parallel=tp,
                tp_axes=dict(proj="row", lm_head="column"),
                rank_shapes=dict(proj=[8192, 1024], lm_head=[124160, 2048]) if tp == 2 else {})
    spec = dict(stage="wire-shard", topology=topology, work_dir=str(tmp_path / "work"), measurement={},
                plan_inputs=put("plan", plan), layers_per_shard=1, experts_per_shard=1)
    target = tmp_path / "jobs"
    with pytest.raises(ValueError, match="wire-chunk-1-l1-1: estimated wire peak VRAM .*wire producers .*x86_64-rocm"):
        jobs(spec, tmp_path, target, target)
    assert not target.exists()
    env["producers"] = amd | {"aarch64-cuda": GLM_IMAGE}
    rows = list(shard_rows(spec, tmp_path, plan, dict(blocks=blocks)))
    assert [(r["name"], r["platform"]) for r in rows] == [
        ("wire-chunk-0-l0-0", "x86_64-rocm"), ("wire-chunk-1-l1-1", "aarch64-cuda")]


def test_wire_balances_sparse_recipes_and_experts(tmp_path):
    """One CPU, under 1 MiB. Each work unit represents 31040 x 2048 elements."""
    cuda, rocm = "aarch64-cuda", "x86_64-rocm"
    entries = {f: dict(grid="g", q256=q) for f, q in (("a", 512), ("alias", 512), ("b", 640))}
    menu = [(f, f) for f in entries]
    experts = {f"e{i}": dict(expert=i, rows=r, cols=2048) for i, r in enumerate((31040, 93120, 93120))}
    blocks = [dict(module="moe", members=list(experts), candidate_formats=menu)]
    dense = dict(d0=[62080, 2048], d1=[62080, 2048], lm_head=[248320, 2048])
    blocks.extend(dict(module=u, members=[u], candidate_formats=menu) for u in dense)
    plan = dict(environment=dict(producers={rocm: "amd", cuda: "spark"}), stacks={"moe": {}}, fixed_members={},
                expert_units=experts, rank_shapes=dense, format_entries=entries)
    request = dict(e0=["a"], e1=list(entries), e2=["a"], d0=["a", "b"], d1=["b"], lm_head=["a", "alias"])
    spec = dict(stage="wire-shard", measurement={}, experts_per_shard=1, wire_formats=request,
                wire_speeds={"celestia": 1.0})
    rows = list(shard_rows(spec, tmp_path, plan, dict(blocks=blocks)))
    assert [next(iter(row["inputs"]["unit_formats"])) for row in rows] == list(request)
    platforms = [row["platform"] for row in rows]
    assert platforms == [cuda, rocm, cuda, cuda, rocm, cuda]
    costs = [1, 6, 3, 4, 2, 8]
    def makespan(order):
        loads = Counter()
        for platform, cost in zip(order, costs, strict=True):
            loads[platform] += cost
        return max(loads[cuda] / 2, loads[rocm])
    assert makespan(platforms) == 8 < makespan([cuda, rocm] * 3)


def test_wire_row_split_charges_full_hessian(tmp_path):
    """One CPU, under 1 MiB. The per-rank Hessian fits. The full Hessian exceeds 12 GiB."""
    plan = dict(environment=dict(producers={"x86_64-rocm": "amd"}), stacks={}, fixed_members={},
                tensor_parallel=2, rank_shapes=dict(down=[1024, 16384]), tp_axes=dict(down="row"))
    spec = dict(stage="wire-shard", measurement={}, experts_per_shard=1)
    with pytest.raises(ValueError, match="peak VRAM"):
        list(shard_rows(spec, tmp_path, plan, dict(blocks=[dict(module="down", members=["down"])])))


def test_wire_producer_stage1_receipt(tmp_path, put):
    from prismaquant import pact_campaign_wire as wire
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin

    image = "registry/amd@sha256:" + "a" * 64
    environment = dict(capture={"image": GLM_IMAGE}, serving={"image": QWEN4_IMAGE},
                       producers={"x86_64-rocm": image, "aarch64-cuda": GLM_IMAGE})
    plan = dict(stacks={}, environment=environment)
    producer = dict(environment=environment, producer_platform="x86_64-rocm", image=image)
    pin = load_tessera_serving_runtime_pin()
    observed = dict(platform="x86_64-rocm", image=image, gpu_arch="gfx1201",
                    tessera_commit=pin.producer_commit, contract_sha256=pin.contract_sha256)
    def consume(label, inputs=producer, receipt=observed):
        ref = put(label, dict(inputs=inputs, catalog={}, producer=receipt))
        return wire.stage1_wire_catalog(dict(environment=environment, image=GLM_IMAGE, wire_shard=ref), tmp_path, plan)
    assert consume("valid") == (tmp_path, {})
    with pytest.raises(ValueError, match="scale_grid differs from plan_inputs"):
        consume("unplanned-scale", inputs=producer | dict(scale_grid="po2"))
    for field, bad in dict(image=QWEN4_IMAGE, platform="aarch64-cuda", gpu_arch="sm_121",
                           tessera_commit="f" * 40, contract_sha256="f" * 64).items():
        with pytest.raises(ValueError, match="producer"):
            consume("bad-" + field, receipt=observed | {field: bad})
    with pytest.raises(ValueError, match="producer"):
        consume("no-receipt", receipt=None)
    with pytest.raises(ValueError, match="environment"):
        consume("wrong-serve", inputs=producer | dict(environment=environment | {"serving": {"image": image}}))


@pytest.mark.parametrize("sparse", [False, True])
def test_wire_producer_write_and_read(wire_campaign, tmp_path, monkeypatch, put, sparse):
    import tessera
    from prismaquant import pact_campaign_io as io, pact_campaign_wire as wire
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin

    plan, common, blocks, _, _ = wire_campaign
    amd = "registry/amd@sha256:" + "a" * 64
    env = dict(serving={"image": QWEN4_IMAGE}, capture={"image": GLM_IMAGE},
               producers={"x86_64-rocm": amd, "aarch64-cuda": QWEN4_IMAGE})
    plan = plan | dict(environment=env, architectures=[QWEN4_ARCH])
    block = blocks[0]
    spec = common | dict(image=amd, environment=env, producer_platform="x86_64-rocm", plan_inputs=put("plan-gpu", plan),
                         block=block["module"], start=0, end=len(block["members"]))
    if sparse:
        unit, fmt = block["members"][0], block["candidate_formats"][0][1]
        spec["unit_formats"] = {unit: [fmt]}
    host = tmp_path / "hostname"
    host.write_text("celestia\n")
    monkeypatch.setattr(io, "SPARK_HOST_FILE", host)
    monkeypatch.setattr(io.socket, "gethostname", lambda: "producer-container")
    monkeypatch.setattr(wire, "TESSERA_PRODUCER_TARGET", Path(tessera.__file__).resolve().parents[1])
    monkeypatch.setenv("PACT_IMAGE_DIGEST", amd.split("@")[1])
    monkeypatch.setenv("PACT_WIRE_PRODUCER_IMAGE", amd)
    # Keep the encoder on CPU. Supply the two device observations at the runtime identity boundary.
    provenance = wire._wire_provenance
    def observed(plan, spec):
        with monkeypatch.context() as hw:
            hw.setattr(torch.version, "hip", "7.1")
            hw.setattr(torch.cuda, "device_count", lambda: 1)
            hw.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(gcnArchName="gfx1201"))
            return provenance(plan, spec)
    monkeypatch.setattr(wire, "_wire_provenance", observed)
    out = tmp_path / "mixed-wire"
    wire.wire_shard(spec, tmp_path, out, device="cpu")
    ref = json.loads((out / "wire-shard.pin.json").read_text())
    shard = read_pin(out, ref)
    if sparse:
        assert set(shard["catalog"]) == {fmt} and set(shard["catalog"][fmt]) == {unit}
    pin = load_tessera_serving_runtime_pin()
    assert shard["producer"] == dict(platform="x86_64-rocm", image=amd, gpu_arch="gfx1201",
                                     tessera_commit=pin.producer_commit, contract_sha256=pin.contract_sha256)
    assert shard["inputs"]["environment"]["serving"]["image"] == QWEN4_IMAGE
    consumer = dict(spec, image=GLM_IMAGE, wire_shard=ref)
    del consumer["producer_platform"]
    assert wire.stage1_wire_catalog(consumer, out, plan) == (out, shard["catalog"])
    if sparse:
        from tessera import export
        roles = wire_roles(shard["catalog"][fmt][unit])
        for role in roles:
            role["rel_path"] = str(out / role["file"])
        prior = put("prior", dict(catalog=shard["catalog"]) |
                    {k: spec[k] for k in ("plan_inputs", "source_files", "hessian_reference")})
        copy = spec | dict(prior_catalog=prior, producer_platform="aarch64-cuda", image=QWEN4_IMAGE)
        monkeypatch.setattr(wire, "_wire_provenance", io.expected_wire_producer)
        monkeypatch.setattr(export, "encode_linears_planes", lambda *a, **kw: pytest.fail("re-encoded copy"))
        copied = tmp_path / "copied"
        wire.wire_shard(copy, tmp_path, copied, device="cpu")
        copy_ref = file_pin(copied / "wire-shard.json")
        manifest = read_pin(copied, copy_ref)
        _, table = wire.stage1_wire_catalog(dict(consumer, wire_shard=copy_ref), copied, plan)
        for before, after in zip(roles, wire_roles(table[fmt][unit]), strict=True):
            assert after["producer"] == shard["producer"]
            assert after["producer_receipt_sha256"] == before["producer_receipt_sha256"]
            assert after["copied_by"] == manifest["producer"] and after["copied_by"]["platform"] == "aarch64-cuda"
            assert (copied / after["file"]).read_bytes() == Path(before["rel_path"]).read_bytes()
        wire_roles(manifest["catalog"][fmt][unit])[0]["producer"] = manifest["producer"]
        with pytest.raises(ValueError, match="producer receipt"):
            wire.stage1_wire_catalog(dict(consumer, wire_shard=put("forged", manifest)), tmp_path, plan)
    monkeypatch.setenv("PACT_WIRE_PRODUCER_IMAGE", "alias@" + amd.split("@")[1])
    with pytest.raises(ValueError, match="producer"):
        observed(plan, spec)
    from prismaquant.wire_producer_contract import probed_wire_gpu_arch
    rocm_torch = SimpleNamespace(
        version=SimpleNamespace(hip="7.1"),
        cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(gcnArchName="gfx1201:sramecc-:xnack-")),
    )
    assert probed_wire_gpu_arch(rocm_torch) == "gfx1201"
    cuda_torch = SimpleNamespace(
        version=SimpleNamespace(hip=None),
        cuda=SimpleNamespace(get_device_capability=lambda _: (12, 1)),
    )
    assert probed_wire_gpu_arch(cuda_torch) == "sm_121"
    bad_rocm = SimpleNamespace(
        version=SimpleNamespace(hip="7.1"),
        cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(gcnArchName=None)),
    )
    with pytest.raises(ValueError, match="gcnArchName"):
        probed_wire_gpu_arch(bad_rocm)


def test_real_dense_and_routed_census_binds_standalone_digests(tmp_path, monkeypatch):
    from hashlib import sha256
    from tessera import export_serving
    from tessera.container import parse
    from tessera.fused_frame import parse_fused, pack_fused
    from tessera.shared_alphabet import SIDECAR_NAME
    from prismaquant.pact_checkpoint_files import audit_wires, wire_census

    src, out = tmp_path / "model", tmp_path / "checkpoint"
    stack = "model.layers.1.mlp.experts"
    dense = "model.layers.0.mlp.down_proj.weight"
    weights = [dense, *(f"{stack}.0.{role}_proj.weight" for role in ("gate", "up", "down"))]
    gen = torch.Generator().manual_seed(6372)
    write(src, "config.json", codec.encoded(dict(architectures=["TestForCausalLM"], num_hidden_layers=2,
          hidden_size=256, moe_intermediate_size=256, num_experts=1)))
    save_file({k: torch.randn(256, 256, generator=gen).bfloat16() for k in weights}, src / "model.safetensors")
    scales = tmp_path / "scales.safetensors"
    save_file({k.removesuffix(".weight") + ".input_global_scale": torch.ones(1) for k in weights}, scales)
    write(tmp_path, "plan", codec.encoded(dict.fromkeys([dense, stack], dict(grid="E2M1x2", q256=896))))
    monkeypatch.setenv("TESSERA_GIT", installed_runtime_snapshot().require_exact_pin().commit)
    monkeypatch.setattr(sys, "argv", ["export_serving", str(src), str(out), "--grid", "E2M1x2", "--q256", "896",
                        "--device", "cpu", "--no-verify", "--input-scales", str(scales), "--plan-json", str(tmp_path / "plan"),
                        "--allow-unrouted", "--allow-unserveable"])
    standalone = {}
    store = export_serving.stored_unit

    def capture(blob, *args, **kwargs):
        standalone[parse(blob).manifest.branch.unit_id] = sha256(blob).hexdigest()
        return store(blob, *args, **kwargs)

    monkeypatch.setattr(export_serving, "stored_unit", capture)
    export_serving.main()
    manifest = campaign_json((out / export_serving.WIRE_MANIFEST_NAME).read_bytes())
    modules = manifest["modules"]
    for name, info in modules.items():
        info["source_module"] = name
        for role in info["roles"]:
            role["cached_blob_sha256"] = standalone[role["tensor"]]
    census = wire_census(out, modules, manifest, dict(shared_alphabets=manifest["shared_alphabets"]))
    assert len(census["alphabet_tables"]) == 1 and set(census["alphabet_refs"]) == set(modules)
    assert sum(census["wire_container_bytes"].values()) + (out / SIDECAR_NAME).stat().st_size == manifest["totals"]["on_disk_bytes"]
    file = out / "model.safetensors"
    state = load_file(file)
    target, _, substitute = modules[stack]["roles"]
    member, = parse_fused(state[substitute["wire"]].numpy().tobytes())
    assert parse(member.blob).manifest.schema_minor == 9
    swapped = pack_fused([(target["role"], target["rows"], member.blob)])
    assert len(swapped) == target["blob_bytes"]
    state[target["wire"]] = torch.frombuffer(bytearray(swapped), dtype=torch.uint8)
    save_file(state, file)
    with pytest.raises(ValueError, match="invalid exported frame"):
        audit_wires(out, modules)


def _reject_shared_alphabet_damage(checkpoint, modules, manifest, census):
    from hashlib import sha256
    from tessera.shared_alphabet import SIDECAR_NAME, checkpoint_sidecar, parse_shared_tables
    from prismaquant.pact_campaign_prices import _capture_alphabets
    from prismaquant.pact_checkpoint_files import audit_wires, reconcile_wire_bytes

    record = manifest["shared_alphabets"]
    path = checkpoint / SIDECAR_NAME
    data = path.read_bytes()
    tables = parse_shared_tables(data, path)
    bare = dict(totals={})
    with pytest.raises(ValueError, match="undeclared"):
        audit_wires(checkpoint, modules, manifest=bare)
    original = path.rename(checkpoint / "original")
    with pytest.raises(ValueError, match="missing"):
        audit_wires(checkpoint, modules)
    with pytest.raises(ValueError, match="shared_alphabet_sha256"):
        audit_wires(checkpoint, modules, manifest=bare)
    path.symlink_to(original)
    with pytest.raises(ValueError, match="symlink"):
        audit_wires(checkpoint, modules)
    path.unlink()
    damaged = data[:-1] + bytes([data[-1] ^ 1])
    path.write_bytes(damaged)
    with pytest.raises(ValueError, match="different"):
        audit_wires(checkpoint, modules)
    with pytest.raises(ValueError, match="corrupt or substituted"):
        audit_wires(checkpoint, modules, manifest=dict(manifest, shared_alphabets=dict(record, sha256=sha256(damaged).hexdigest())))
    extra = b"unpriced"
    raw, more = checkpoint_sidecar(tables | {sha256(extra).hexdigest(): extra})
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="unreferenced"):
        audit_wires(checkpoint, modules, manifest=dict(manifest, shared_alphabets=more, totals=dict(shared_alphabet_bytes=len(raw))))
    original.replace(path)
    for bad in (dict(record, sha256="0"*64), dict(record, tables=dict.fromkeys(tables, 1)), dict(record, file="wrong")):
        with pytest.raises(ValueError):
            audit_wires(checkpoint, modules, manifest=dict(manifest, shared_alphabets=bad))
    role, = modules[EMB]["roles"]
    changed = dict(modules[EMB], roles=[dict(role, cached_blob_sha256="0"*64)])
    with pytest.raises(ValueError, match="invalid exported frame"):
        audit_wires(checkpoint, modules | {EMB: changed})
    for key in ("on_disk_bytes", "shared_alphabet_bytes"):
        bad = dict(manifest, totals=dict(manifest["totals"], **{key: manifest["totals"][key]+1}))
        with pytest.raises(ValueError, match=key):
            reconcile_wire_bytes(bad, census)
        with pytest.raises(ValueError, match=key):
            _capture_alphabets(census, bad, modules, {})


def test_dynamic_embedding_menu_and_export(tmp_path, campaign_checkout, embedding_inputs, put, monkeypatch):
    from prismaquant import pact_campaign_offload as offload
    from prismaquant.pact_campaign_plan import deployed, _plan_embedding
    from prismaquant.pact_campaign_offload import export_arm
    from prismaquant.pact_campaign_wire import wire_embedding, scored_wires
    from prismaquant.pact_embedding import lookup_bytes, lookup_wire_bytes, verify_lookup_storage

    plan = read_pin(tmp_path, embedding_inputs["plan_inputs"])
    config = campaign_json((Path(plan["model"]) / "config.json").read_bytes())
    tensor, shape = EMB + ".weight", [64, 256]
    header = {tensor: dict(dtype="BF16", shape=shape)}
    low, high = BF + "_R1024", BF + "_R1536"
    formats = [low, high, "BF16"]
    def menu(fs, **extra):
        return _plan_embedding(dict(candidate_formats=dict(embedding=fs), **extra), config, header, [], 1)
    with pytest.raises(ValueError, match="cannot combine"):
        menu(formats, embedding_format=low)
    for bad in ([], [low, low], "BF16"):
        with pytest.raises(ValueError, match="nonempty, unique"):
            menu(bad)
    for i, tier in enumerate(("a16", "fp8", "blackwell")):
        all_formats = formats + ["TESSERA_E4M3_K1_R1024", "TESSERA_E2M1_K2_R896"]
        assert menu(all_formats, platform_tier=tier)["formats"] == all_formats[:3+i]
    assert lookup_bytes("BF16", [96, 64], 2) == [64 * 64 * 2] * 2
    assert lookup_wire_bytes("BF16", [96, 64], None) == 96 * 64 * 2
    full = [low, high, BF + "_R2048", BF + "_R2816", "BF16"]
    assert menu(full)["formats"] == full
    from prismaquant.pact_campaign_select import unit_structures
    from prismaquant.select_validated_frontier import _layer_config_from_assignment
    emb = menu(formats)
    roles = unit_structures({}, {EMB: [EMB]}, emb)
    control = _layer_config_from_assignment({EMB: low}, roles)[EMB]
    assert control["tessera_format"] == low and control["tessera_body_rate_q256"] == 1024
    assert emb["resident_bytes_by_rank"]["BF16"] == [64 * 256 * 2]
    plan.update(embedding=emb)
    spec = embedding_inputs | dict(plan_inputs=put("dynamic-plan", plan))
    directory = tmp_path / "lookups"
    ref = wire_embedding(spec, tmp_path, directory)
    catalog = read_pin(directory, ref)["catalog"]
    assert set(catalog) == {low, high} and len(list(directory.glob("*.tessera"))) == 2
    base = embedding_arm(tmp_path, spec, monkeypatch)
    joined = read_pin(tmp_path, base["catalog"])
    source = load_file(Path(plan["model"]) / "model.safetensors")[tensor]
    for fmt, entries in catalog.items():
        scored_wires({EMB: source}, [fmt], directory, catalog, {EMB: tensor}, {})
        joined["catalog"].setdefault(fmt, {}).update(entries)
    base.update(catalog=put("joined", joined), embedding_wire=dict(ref, path=str(directory / ref["path"])))
    dest = tmp_path / "export-jobs"
    pins = {key: base[key] for key in ("plan_inputs", "topology", "image")}
    measurement = dict(device="cuda", catalog=base["catalog"], embedding_wire=base["embedding_wire"])
    jobs(dict(pins, stage="export-arm", work_dir=str(tmp_path / "work"), arms={"lookup": {}},
              measurement=measurement), tmp_path, dest, dest)
    job, = campaign_json((dest / "jobs.json").read_bytes())
    mounts = campaign_json(job["argv"][4].encode())["container"]["mounts"]
    assert [m for m in mounts if m["target"] == str(directory)] == [
        dict(source=str(directory), target=str(directory), readonly=True)]
    for i, fmt in enumerate(formats):
        assignment = {"lm_head": low, EMB: fmt}
        arm = base | dict(assignment=put(f"assignment-{i}", assignment))
        output = tmp_path / f"arm-{i}"
        export_plan(arm, tmp_path, output)
        with monkeypatch.context() as patch:
            spans = Mock(wraps=offload.file_range_sha256hex)
            patch.setattr(offload, "file_range_sha256hex", spans)
            export_arm(arm, tmp_path, output)
            spans.assert_not_called()
        checkpoint = output / "checkpoint"
        manifest = campaign_json((checkpoint / "tessera_serving_manifest.json").read_bytes())
        modules, actual = deployed(plan, read_pin(tmp_path, spec["topology"]), manifest)
        assert actual == assignment
        config = campaign_json((checkpoint / "config.json").read_bytes())
        assert (EMB in config["quantization_config"]["ignore"]) == (fmt == "BF16")
        binding = campaign_json((output / "export_binding.json").read_bytes())
        from tessera.shared_alphabet import SIDECAR_NAME
        from prismaquant.pact_checkpoint_files import wire_census
        from prismaquant.pact_campaign_report import assignment_sidecar
        from prismaquant.pact_campaign_prices import _capture_alphabets

        assert binding["shared_alphabets"] == manifest["shared_alphabets"]
        assert SIDECAR_NAME not in binding["files"] and SIDECAR_NAME not in binding["tensors"].values()
        census = wire_census(checkpoint, modules, manifest, binding)
        prices = dict(members={m: [m] for m in assignment})
        shared = _capture_alphabets(census, manifest, modules, prices)
        assert shared == (checkpoint / SIDECAR_NAME).stat().st_size
        assert sum(census["wire_container_bytes"].values()) + shared == manifest["totals"]["on_disk_bytes"]
        assert assignment_sidecar(prices, assignment)["shared_alphabets"] == manifest["shared_alphabets"]
        if fmt == high:
            _reject_shared_alphabet_damage(checkpoint, modules, manifest, census)
        if fmt == "BF16":
            assert EMB not in modules
            assert torch.equal(load_file(checkpoint / binding["tensors"][tensor])[tensor], source)
            assert binding["files"] == {name: file_sha256hex(checkpoint / name) for name in binding["files"]}
        else:
            row = catalog[fmt][EMB]
            assert checkpoint_unit(checkpoint, binding["tensors"], EMB + ".wire_bytes") == (directory / row["file"]).read_bytes()
            assert modules[EMB]["resident_bytes_by_rank"] == emb["resident_bytes_by_rank"][fmt]
            assert modules[EMB]["container_bytes"] == row["frame"]["container_bytes"] == lookup_wire_bytes(fmt, shape, row["stored_blob_bytes"])
            assert row["frame"]["roles_sha256"] == codec.sha256(manifest["modules"][EMB]["roles"])
        backing = dict(rank=0, byte_count=emb["resident_bytes_by_rank"][fmt][0],
                       owners=[dict(operator="stock", module=emb["runtime_module"])])
        verify_lookup_storage(plan, assignment, [backing])
        with pytest.raises(ValueError, match="resident bytes"):
            verify_lookup_storage(plan, assignment, [dict(backing, byte_count=backing["byte_count"] + 1)])
    # A discrete export spec selects the host lookup. A producer without C10 cannot serve it; C10 fits it to the TP ranks.
    import subprocess
    from prismaquant import pact_campaign_roles as roles
    host_arm = base | dict(assignment=put("assignment-host", {"lm_head": low, EMB: "BF16_HOST"}), unified_memory=False)
    export_plan(host_arm, tmp_path, tmp_path / "arm-host")
    with monkeypatch.context() as patch, pytest.raises(ValueError, match="cannot serve a declared embed_tokens placement"):
        patch.setattr(roles, "_tessera_embed_placement_capable", lambda: False)
        export_arm(host_arm, tmp_path, tmp_path / "arm-host")
    calls = []

    def exporter(cmd, **kwargs):
        calls.append(cmd)
        raise RuntimeError("exporter")
    with monkeypatch.context() as patch:
        patch.setattr(roles, "_tessera_embed_placement_capable", lambda: True)
        patch.setattr(subprocess, "run", exporter)
        with pytest.raises(RuntimeError, match="exporter"):
            export_arm(host_arm, tmp_path, tmp_path / "arm-host")
    cmd, = calls
    assert cmd[cmd.index("--fit-tp-size") + 1] == "1" and json.loads(Path(cmd[cmd.index("--plan-json") + 1]).read_bytes())[
        tensor] == dict(passthrough="BF16", placement="host_pinned")
    blob = directory / catalog[high][EMB]["file"]
    blob.write_bytes(bytes(blob.stat().st_size))
    from prismaquant.io_engine import EntryError
    with pytest.raises(EntryError, match="checksum changed"):
        scored_wires({EMB: source}, [high], directory, catalog, {EMB: tensor}, {})


def _c10_sources():
    """Tessera C10 (RobTand/tessera#3170 at f8909737) as published: the placement schema and pricing leaf."""
    import gzip

    return json.loads(gzip.decompress((Path(__file__).parent / "fixtures/tessera_c10_embed_placement.json.gz")
                                      .read_bytes()))["files"]


def test_host_pinned_lookup_geometry_plan_export_and_storage(tmp_path, embedding_inputs, put, monkeypatch):
    """Discrete GPUs may keep the raw lookup in pinned host RAM; unified memory and tied heads refuse it."""
    import ast
    import types
    import tessera.resident_pricing as pricing
    import tessera.serving_plan as serving_plan
    from prismaquant.activation_operators import HOST_BF16_FORMAT as HOST
    from prismaquant.pact_campaign_plan import _plan_embedding, deployed
    from prismaquant.pact_embedding import (
        embed_host_resident_bytes, embedding_menu, lookup_bytes, lookup_host_bytes, lookup_wire_bytes, verify_lookup_storage,
    )

    # The locked Tessera C10 example, and a padded vocabulary whose last shard holds fewer real rows.
    assert embed_host_resident_bytes(151936, 3584, 2) == [544538624, 544538624]
    assert lookup_bytes("BF16", [96, 64], 2) == [8192, 8192] and lookup_bytes(HOST, [96, 64], 2) == [0, 0]
    assert lookup_host_bytes(HOST, [96, 64], 2) == [8192, 4096] and lookup_host_bytes("BF16", [96, 64], 2) == [0, 0]
    assert lookup_wire_bytes(HOST, [96, 64], None) == lookup_wire_bytes("BF16", [96, 64], None) == 96 * 64 * 2
    c10 = types.ModuleType("c10_resident_pricing")  # C10's own stdlib pricing leaf, not a stand-in
    exec(compile(_c10_sources()["src/tessera/resident_pricing.py"], "c10_resident_pricing", "exec"), c10.__dict__)
    shapes = ((151936, 3584, 2), (96, 64, 2), (50, 8, 4))
    assert [c10.embed_host_resident_bytes(*shape) for shape in shapes] == [
        embed_host_resident_bytes(*shape) for shape in shapes] == [[544538624, 544538624], [8192, 4096], [256, 256, 256, 32]]
    with monkeypatch.context() as patch:  # The installed C10 helper is the authority when it exists.
        patch.setattr(pricing, "embed_host_resident_bytes", lambda *a, **k: [7], raising=False)
        assert embed_host_resident_bytes(96, 64, 1) == [7]
    from prismaquant.activation_operators import HOST_BF16_FORMAT as name
    from prismaquant.pact_embedding import EMBEDDING_OWNERS
    from prismaquant.pact_v2_promotion import _LOOKUP_OWNERS
    assert name == HOST and sorted(EMBEDDING_OWNERS) == sorted(_LOOKUP_OWNERS)
    plan = read_pin(tmp_path, embedding_inputs["plan_inputs"])
    config = campaign_json((Path(plan["model"]) / "config.json").read_bytes())
    key, low, discrete = EMB + ".weight", BF + "_R1024", dict(unified_memory=False)

    def menu(formats, cfg=config, **extra):
        return _plan_embedding(dict(candidate_formats=dict(embedding=formats), **extra), cfg,
                               {key: dict(dtype="BF16", shape=[64, 256])}, [], 1)
    explicit, legacy = menu([low, "BF16", HOST], **discrete), menu([low, "BF16"])
    assert (explicit["reference_format"], explicit["resident_bytes_by_rank"][HOST]) == (low, [0])
    assert explicit["host_resident_bytes_by_rank"] == {HOST: [64 * 256 * 2]} and "host_resident_bytes_by_rank" not in legacy
    assert menu([HOST], **discrete)["reference_format"] == HOST and menu([HOST], **discrete)["entries"] == {}
    assert embedding_menu(legacy, None) == embedding_menu(legacy, True) == [low, "BF16"]
    assert embedding_menu(legacy, False) == [low, "BF16", HOST]
    for uma in (dict(unified_memory=True), dict(platform_tier="gb10"), dict(target_platform="apple_silicon")):
        assert menu([low, "BF16", HOST], **uma)["formats"] == [low, "BF16"]
        with pytest.raises(ValueError, match="0 B"):
            menu([HOST], **uma)
    for formats, bad, error in (([low, HOST], {}, "declared discrete"),
                                ([HOST], dict(unified_memory=False, platform_tier="gb10"), "contradicts"),
                                ([HOST], dict(unified_memory=True, target_platform="sm_89"), "contradicts"),
                                ([HOST], dict(unified_memory="no"), "boolean"),
                                ([HOST], dict(discrete, cfg=dict(config, tie_word_embeddings=True)), "tie_word")):
        with pytest.raises(ValueError, match=error):
            menu(formats, **bad)

    def exported(name, emb, fmt, plan_extra=(), **spec_extra):
        spec = dict(embedding_inputs, plan_inputs=put(f"{name}-plan.json", dict(plan, embedding=emb, **dict(plan_extra))),
                    assignment=put(f"{name}-assignment.json", {"lm_head": low, EMB: fmt}), **spec_extra)
        export_plan(spec, tmp_path, tmp_path / name)
        return json.loads((tmp_path / name / "plan.json").read_bytes()).get(key)
    host = dict(passthrough="BF16", placement="host_pinned")
    assert exported("legacy", legacy, "BF16") is None  # Contract v89 plans stay byte-identical.
    assert exported("device", legacy, "BF16", unified_memory=False) == dict(host, placement="device")
    assert exported("explicit", explicit, "BF16", discrete) == dict(host, placement="device")
    # C10's validator spells the placement entry {"passthrough", "placement"} with EMBED_PLACEMENTS values.
    sources = _c10_sources()
    placements, = [ast.literal_eval(node.value) for node in ast.parse(sources["src/tessera/structure.py"]).body
                   if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "EMBED_PLACEMENTS"]
    seen, real = [], serving_plan.validate_serving_plan
    with monkeypatch.context() as patch:
        def c10_validate(entries):  # the C10 placement rule, then v89 for every other entry
            placed = {name: entry for name, entry in entries.items() if isinstance(entry, dict) and "passthrough" in entry}
            assert all(entry.keys() == {"passthrough", "placement"} and entry["placement"] in placements
                       for entry in placed.values()) and "is_passthrough_entry" in sources["src/tessera/serving_plan.py"]
            seen.append(entries)
            real({k: "BF16" if k in placed else v for k, v in entries.items()})
        patch.setattr(serving_plan, "validate_serving_plan", c10_validate)
        assert exported("host", legacy, HOST, unified_memory=False) == host and seen[-1][key] == host
        assert exported("pinned-device", explicit, "BF16", discrete) == seen[-1][key] == dict(host, placement="device")
    for name, emb, extra, spec, error in (("undeclared", legacy, (), {}, "declared discrete"),
                                          ("uma", explicit, discrete, dict(platform="gb10"), "contradicts"),
                                          ("uma-plan", legacy, (), dict(target_platform="m4"), "unified memory"),
                                          ("contradiction", legacy, (), dict(unified_memory=False, platform="m4"), "contradicts")):
        with pytest.raises(ValueError, match=error):
            exported(name, emb, HOST, extra, **spec)
    undeclared = dict(plan, embedding=legacy)
    pinned = {EMB: dict(tensor=key, placement="host_pinned", dtype="bfloat16", rows=64, cols=256, resident_bytes=0,
                        resident_bytes_by_rank=[0], host_resident_bytes=32768, host_resident_bytes_by_rank=[32768])}
    manifest = dict(modules={}, host_pinned_modules=pinned)
    # Stage 4 reads the discrete target from the plan, or from the Stage 3 prices of a neutral plan.
    assert deployed(dict(undeclared, **discrete), None, manifest) == ({}, {EMB: HOST})
    assert deployed(undeclared, None, manifest, unified_memory=False) == ({}, {EMB: HOST})
    with pytest.raises(ValueError, match="host-pinned"):
        deployed(undeclared, None, dict(modules={}, host_pinned_modules={EMB: dict(pinned[EMB], resident_bytes_by_rank=[1])}),
                 unified_memory=False)
    for topology, error in ((None, "declared discrete"), (True, "unified memory")):
        with pytest.raises(ValueError, match=error):
            deployed(undeclared, None, manifest, unified_memory=topology)
    # TP2 x EP2: no rank may hold a CUDA backing for a host lookup.
    world = dict(tensor_parallel=2, expert_parallel=2, embedding=dict(
        owner=EMB, runtime_module=EMB_RT, shape=[96, 64], formats=["BF16"], reference_format="BF16",
        resident_bytes_by_rank={"BF16": [8192, 8192]}))
    body = [dict(rank=r, byte_count=7, owners=[dict(operator=f"rank{r}/stock" if r else "stock", module="body")]) for r in range(4)]
    assert verify_lookup_storage(world, {EMB: HOST}, body, False) is None
    for backings, topology, error in ((body + [dict(body[3], byte_count=1, owners=[dict(operator="rank3/stock", module=EMB_RT)])],
                                       False, "resident"), (body, None, "declared discrete")):
        with pytest.raises(ValueError, match=error):
            verify_lookup_storage(world, {EMB: HOST}, backings, topology)


@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (2, 2)])
def test_discrete_prices_add_a_host_lookup_and_the_solver_spends_its_vram(tmp_path, tp, ep):
    """A measured raw BF16 lookup also prices BF16_HOST: 0 CUDA bytes, zero B2 and the same wire. Freed VRAM buys a decoder rung."""
    from prismaquant.activation_operators import HOST_BF16_FORMAT as HOST
    from prismaquant.commingling_receipt import ComminglingReceipt
    from prismaquant.pact_campaign_mixed import lookup_prices
    from prismaquant.pact_embedding import lookup_bytes, world_shards
    from prismaquant.pact_v2_binder import BlockOption, OperatorUse, WorkloadCaps
    from tests.pact_v2_fixtures import D, P, census_row, one_block, price

    world, shape = tp * ep, [96, 64]
    shards = lookup_bytes("BF16", shape, tp)
    emb = dict(owner=EMB, runtime_module=EMB_RT, shape=shape, formats=["BF16"], entries={}, reference_format="BF16",
               resident_bytes_by_rank={"BF16": shards})
    costs = {EMB: {"BF16": dict(shape=shape, b2=0, wire_sha256=None)}}
    wire = receipt_fixture(tmp_path, ranks=world)
    scope, records = wire["scope"], []
    for r in range(world):
        stock = f"rank{r}/stock" if r else "stock"
        scope["operators"][stock] = op_row("stock", EMB_RT, (EMB_RT,), (1024,), rank=r)
        records.append(census_row(r, f"embed-{r}", shards[r % tp], [(stock, EMB_RT, "weight")]))
    decoder = []
    for loss, resident, rung in ((0, 20000, 1024), (5, 2000, 512)):
        for r in range(world):
            key = f"op-{rung}" + (f"/rank{r}" if r else "")
            scope["operators"][key] = op_row(BF, "x", ("x",), (rung,), rank=r)
            records.append(census_row(r, key, resident, [(key, "x", "weight")]))
        decoder.append(BlockOption({"x": f"{BF}_R{rung}"}, loss, rung, {D: 1, P: 1},
                                   tuple(OperatorUse(f"op-{rung}" + (f"/rank{r}" if r else ""), "x", ("x",)) for r in range(world)),
                                   (resident,) * world, (0,) * world, (0,) * world))
    wire["checkpoint_rows"] = [dict(phase=p, active_set=[BF], price=price(0)) for p in scope["phases"]]
    wire["inventory_basis"] = "resident_tensors"
    wire["evidence"]["resident_tensors"] = write(tmp_path, "census.json", codec.encoded(dict(
        scope_sha256=ComminglingScope.parse(scope).digest(), modules={k: op["modules"] for k, op in scope["operators"].items()},
        backings=[{k: v for k, v in row.items() if k != "evidence"} for row in records])))
    wire["resident_inventory"] = [dict(row, evidence="resident_tensors") for row in records]
    receipt = ComminglingReceipt.parse(wire, directory=tmp_path, expected_scope=scope)
    legacy, _, legacy_menu, _ = lookup_prices(emb, receipt, costs, {})
    assert set(legacy) == {"owner", "shape", "runtime_module", "reference_format", "blob_bytes"} | ({"tensor_parallel"} if ep > 1 else set())
    # Unified memory, declared or read from a concrete tier, keeps the earlier lookup and menu.
    assert [o.assignment[EMB] for o in legacy_menu] == ["BF16"] and lookup_prices(emb, receipt, costs, {}, True)[::2] == (legacy, legacy_menu)
    lookup, _, menu, frames = lookup_prices(emb, receipt, costs, {}, False)
    host = list(world_shards([8192, 4096] if tp == 2 else [96 * 64 * 2], world))  # one TP-sharded copy in each EP group
    raw, pinned = menu
    assert (raw, pinned.assignment) == (legacy_menu[0], {EMB: HOST}) and lookup["host_resident_bytes_by_rank"] == host
    assert (tuple(pinned.resident_bytes), pinned.loss, pinned.wire_bytes) == ((0,) * world, 0, 96 * 64 * 2)
    assert frames[f"{HOST}/{EMB}"]["lookup_host_resident"] == host and sum(host[:tp]) == 96 * 64 * 2

    def best(lookup, menu, cap):
        schedule = dict(blocks=(tuple(decoder), tuple(menu)), embedding=lookup, fixed_resident=(0,) * world)
        solved = one_block(tmp_path, wire, decoder[0], **schedule).run(
            caps=WorkloadCaps(None, (cap,) * world, None, None), goal="frontier")
        return min((p["loss"], p["assignment"]) for p in solved["points"] if max(p["resident_by_rank"]) <= cap)
    cap = 20000 + max(shards) - 1  # With the raw lookup in VRAM only the low decoder rung fits.
    legacy_loss, legacy_assignment = best(legacy, legacy_menu, cap)
    assert legacy_assignment == {"x": f"{BF}_R512", EMB: "BF16"} and legacy_loss > 0
    assert best(lookup, menu, cap) == (0, {"x": f"{BF}_R1024", EMB: HOST})


@pytest.mark.parametrize("storage", ["I8", "U8"])
def test_logical_parameter_inventory_reconciles_tables_and_packed_experts(storage):
    from prismaquant.pact_campaign_plan import checkpoint_parameter_counts

    expert = "layers.0.ffn.experts.7.w1"
    table = {"table.weight": dict(dtype="F8_E4M3", shape=[12, 64]),
             "table.scale": dict(dtype="F8_E8M0", shape=[12, 2])}
    header = table | {expert + ".weight": dict(dtype=storage, shape=[3, 32]),
                      expert + ".scale": dict(dtype="F8_E8M0", shape=[3, 2]),
                      "norm.weight": dict(dtype="BF16", shape=[64]),
                      "hc_scale": dict(dtype="F32", shape=[3]), "other.scale": dict(dtype="F32", shape=[3])}
    counts = checkpoint_parameter_counts(header, registered_params=set(header), file_backed=table)
    assert counts == {"table.weight": 768, expert + ".weight": 192, "norm.weight": 64, "hc_scale": 3}
    ple = sum(checkpoint_parameter_counts({"table.weight": table["table.weight"]}).values())
    assert ple == 768 and sum(counts.values()) - ple == 259
    header[expert + ".scale"]["shape"] = [2, 3]
    with pytest.raises(ValueError, match="declared MXFP4"):
        checkpoint_parameter_counts(header)
    del header[expert + ".scale"]
    with pytest.raises(ValueError, match="missing checkpoint tensor"):
        checkpoint_parameter_counts(header)


@pytest.mark.parametrize("code", ["EXDEV", "EEXIST", "EPERM", "EACCES", "EMLINK", "ENOTSUP", "EOPNOTSUPP"])
def test_cached_unit_staging_links_and_checks_each_wire_once(tmp_path, monkeypatch, code):
    """One CPU, under 1 MiB. Six units share three wires. The file system cannot link one wire."""
    import errno
    from prismaquant import io_engine, pact_campaign_offload as offload
    from prismaquant.digests import bytes_sha256hex

    blobs = [bytes([i]) * (64 + i) for i in range(3)]
    for i, blob in enumerate(blobs):
        (tmp_path / f"wire-{i}").write_bytes(blob)
    rows = {f"u{u}": dict(identity=dict(unit=f"u{u}"), rel_path=str(tmp_path / f"wire-{u % 3}"), blob_bytes=len(blobs[u % 3]),
                          blob_sha256=bytes_sha256hex(blobs[u % 3]), source_wire_sha256=bytes_sha256hex(blobs[u % 3]))
            for u in range(6)}
    checked, verify, link = [], io_engine.DigestVerifyPool.verify, os.link

    def counted(self, checks, **kwargs):
        checked.extend(path.name for path, *_ in checks)
        return verify(self, checks, **kwargs)

    def cross_device(source, target):
        if Path(source).name == "wire-0":
            raise OSError(getattr(errno, code), "cannot link")
        return link(source, target)

    monkeypatch.setattr(io_engine.DigestVerifyPool, "verify", counted)
    monkeypatch.setattr(os, "link", cross_device)
    cache = tmp_path / "cache"
    units, paths = offload._stage_cached_units(cache, [(None, {"fmt": rows}, dict.fromkeys(rows, "fmt"))])
    # Each linked wire is hashed once. A copied wire is checked as it is published. Aliases share an inode.
    assert sorted(checked) == sorted(bytes_sha256hex(b) + ".tessera" for b in blobs[1:])
    assert sorted(p.name for p in cache.iterdir()) == sorted(p.name for p in paths) and len(set(paths)) == 6
    for name, row in rows.items():
        staged = cache / units[name]["file"]
        assert staged.read_bytes() == Path(row["rel_path"]).read_bytes()
        assert staged.samefile(row["rel_path"]) == (row["rel_path"] != str(tmp_path / "wire-0"))
        assert units[name] == dict(file=staged.name, blob_sha256=row["blob_sha256"], blob_bytes=row["blob_bytes"],
                                   identity=row["identity"])
    for i, damage in enumerate((b"\xff" * 65, b"\x01" * 3)):  # Same size, other bytes; then another size.
        (tmp_path / "wire-1").unlink()
        (tmp_path / "wire-1").write_bytes(damage)
        with pytest.raises(ValueError, match="size or digest differs"):
            offload._stage_cached_units(tmp_path / f"damaged-{i}", [(None, {"fmt": rows}, dict.fromkeys(rows, "fmt"))])


def test_passthrough_identity_hashes_tensor_spans_on_the_io_pool(tmp_path):
    """One CPU, under 1 MiB. Compare each span digest with the tensor's own bytes."""
    from prismaquant import pact_campaign_offload as offload
    from prismaquant.digests import bytes_sha256hex

    tensors = {f"t{i}": torch.arange(4 * (i + 1), dtype=torch.bfloat16) * (i + 1) for i in range(5)}
    mapping = {key: ("a" if key < "t3" else "b") + ".safetensors" for key in tensors}
    for name in set(mapping.values()):
        save_file({k: v for k, v in tensors.items() if mapping[k] == name}, tmp_path / name)

    def own(key):
        return ["BF16", list(tensors[key].shape), bytes_sha256hex(tensors[key].view(torch.uint8).numpy().tobytes())]

    identity = offload.passthrough_identity(tmp_path, mapping, reversed(list(tensors)))
    assert list(identity) == sorted(tensors) and identity == {key: own(key) for key in tensors}
    tensors["t4"] = -tensors["t4"]
    save_file({k: tensors[k] for k in ("t3", "t4")}, tmp_path / "b.safetensors")
    changed = offload.passthrough_identity(tmp_path, mapping, tensors)
    assert {k for k in tensors if changed[k] != identity[k]} == {"t4"} and changed["t4"] == own("t4")
    with pytest.raises(ValueError, match="missing passthrough"):
        offload.passthrough_identity(tmp_path, mapping, ["absent"])


@pytest.mark.parametrize("kind", ["uniform", "teacher"])
@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_stage4_launcher_splits_the_stage2_world_as_its_plan_does(tmp_path, monkeypatch, put, tp, ep, kind):
    """One CPU, under 1 MiB. A student and a Stage 2-bound resident teacher reach the TP x EP check of their plan."""
    from importlib import metadata
    from prismaquant import pact_campaign_gold as gold, pact_campaign_io
    from tools import pact_runtime_measure as measure

    class Reached(Exception):
        pass

    topology = put("topology", {})
    plan = dict(tensor_parallel=tp, topology_sha256=topology["sha256"], shared_files={}, stacks={})
    if ep > 1:
        plan.update(expert_parallel=ep, stacks={"router": {"experts": 4}}, engine_options=dict(enable_expert_parallel=True))
    for name, value in (("require_spark_host", lambda: None), ("measured_environment", lambda *a, **k: None),
                        ("serving_identity", lambda *a: ({}, {"native_extensions": []}, b"{}")),
                        ("_verify_built_extensions_in_container", lambda *a: (None, None))):
        monkeypatch.setattr(measure, name, value)
    version = metadata.version
    monkeypatch.setattr(metadata, "version", lambda name: "test" if name == "vllm" else version(name))
    monkeypatch.setattr("tessera.checkpoint_identity.SourceSnapshot", lambda *a: SimpleNamespace(watch=lambda path: None))
    monkeypatch.setattr(pact_campaign_io, "loader_inventory", lambda *a, **k: {})
    ranks = gold.serving_ranks
    monkeypatch.setattr(gold, "serving_ranks", lambda scope, plan: (_ for _ in ()).throw(Reached(ranks(scope, plan))))
    spec = dict(kind=kind, plan_inputs=put("plan", plan), topology=topology, image="local/vllm@sha256:" + "a" * 64,
                checkpoint=str(tmp_path), scope={}, receipt={})
    for world in (tp * ep, 2 * tp * ep):
        monkeypatch.setattr(gold, "stage4_scope", lambda spec, base, world=world: _world_scope(world))
        with pytest.raises(Reached if world == tp * ep else ValueError) as stopped:
            measure.measure_arm("stage4", spec, tmp_path, tmp_path / "out")
        assert stopped.value.args[0] == ((tp, ep) if world == tp * ep else
                                         "Gold plan tensor and expert parallel degrees differ from the Stage 2 world")


def test_streamed_teacher_starts_no_vllm_engine(tmp_path, monkeypatch, put):
    """One CPU, under 1 MiB. The plan or the arm names the mode. Each other Stage 4 arm starts vLLM."""
    from prismaquant import pact_campaign_gold as gold
    from prismaquant.pact_v2_promotion import TEACHER_REFERENCE_MODES
    from tools import pact_runtime_measure as measure

    resident, streamed = TEACHER_REFERENCE_MODES
    assert (resident, streamed) == (gold.TEACHER_REFERENCE_RESIDENT, gold.TEACHER_REFERENCE_STREAMED)
    calls = []
    monkeypatch.setattr(measure, "require_spark_host", lambda: calls.append("host"))
    monkeypatch.setattr(measure, "_measure_arm", lambda stage, spec, base, output: calls.append("vllm"))
    monkeypatch.setattr(gold, "streamed_teacher_arm", lambda spec, base, output: calls.append("streamed"))
    plan, streamed_plan = put("plan", {}), put("streamed-plan", {"teacher_reference_mode": streamed})
    for spec, expected in ((dict(kind="teacher", plan_inputs=plan, teacher_reference_mode=streamed), ["host", "streamed"]),
                           (dict(kind="teacher", plan_inputs=streamed_plan), ["host", "streamed"]),
                           (dict(kind="teacher", plan_inputs=plan), ["vllm"]),
                           (dict(kind="teacher", plan_inputs=plan, teacher_reference_mode=resident), ["vllm"]),
                           (dict(kind="uniform", plan_inputs=streamed_plan), ["vllm"])):
        calls.clear()
        measure.measure_arm("stage4", spec, tmp_path, tmp_path)
        assert calls == expected, spec
    for spec in (dict(kind="teacher", plan_inputs=plan, teacher_reference_mode="other"),
                 dict(kind="teacher", plan_inputs=streamed_plan, teacher_reference_mode=resident)):
        with pytest.raises(ValueError, match="teacher reference mode"):
            measure.measure_arm("stage4", spec, tmp_path, tmp_path)


def test_host_reference_lookup_holds_no_cuda_storage():
    """A Stage 2 census of a host-pinned reference has no CUDA owner for the lookup, and prices 0 B."""
    from prismaquant.commingling_receipt import ComminglingReceipt
    from prismaquant.pact_campaign_mixed import lookup_prices
    from prismaquant.pact_embedding import stock_lookup_owners

    def receipt(*modules):
        scope = SimpleNamespace(operators={"stock": SimpleNamespace(rank=0, family="stock", modules=["norm", *modules])},
                                phases=["decode"], tensor_parallel=1, checkpoint_sha256="c" * 64)
        rows = tuple(SimpleNamespace(rank=0, byte_count=128 * 64 * 2 if m == EMB_RT else 8,
                                     owners=[SimpleNamespace(operator="stock", module=m)]) for m in ("norm", *modules))
        return ComminglingReceipt("fixture", scope, 1, {}, (), (), (), (), "resident_tensors", rows)
    lookup = dict(owner=EMB, runtime_module=EMB_RT, shape=[96, 64], reference_format="BF16_HOST")
    assert stock_lookup_owners(receipt(), lookup) == []
    with pytest.raises(ValueError, match="complete stock census"):
        stock_lookup_owners(receipt(), dict(lookup, reference_format="BF16"))
    with pytest.raises(ValueError, match="differ from the census"):  # a CUDA copy of a host reference
        stock_lookup_owners(receipt(EMB_RT), lookup)
    emb = dict(owner=EMB, runtime_module=EMB_RT, shape=[96, 64], formats=["BF16_HOST"], entries={},
               reference_format="BF16_HOST", resident_bytes_by_rank={"BF16_HOST": [0]})
    costs = {EMB: {"BF16_HOST": dict(shape=[96, 64], b2=0, wire_sha256=None)}}
    priced, owners, (option,), frames = lookup_prices(emb, receipt(), costs, {}, False)
    assert (owners, option.assignment, list(option.resident_bytes), option.wire_bytes) == ([], {EMB: "BF16_HOST"}, [0], 12288)
    assert priced["unified_memory"] is False and frames[f"BF16_HOST/{EMB}"]["lookup_host_resident"] == [12288]
    with pytest.raises(ValueError, match="declared discrete"):
        lookup_prices(emb, receipt(), costs, {}, None)


def test_plan_preserves_target_platform_and_rejects_price_contradiction(tmp_path):
    """P1-1 regression: plan_inputs keeps target_platform/platform so a later price spec cannot contradict a UMA plan."""
    from prismaquant.pact_campaign_plan import campaign_plan_documents
    from prismaquant.pact_platform_tiers import resolve_unified_memory

    model = tmp_path / "model"
    write(model, "config.json", codec.encoded(dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"],
          num_hidden_layers=1, hidden_size=256, vocab_size=64, tie_word_embeddings=False)))
    save_file({n: torch.zeros(64, 256, dtype=torch.bfloat16) for n in
               ("model.layers.0.self_attn.o_proj.weight", "model.embed_tokens.weight", "lm_head.weight")},
              model / "model.safetensors")
    dense_fmt, low = "TESSERA_E4M3_K1_R1024", BF + "_R1024"
    base_spec = dict(model=str(model), lane="tessera", tensor_parallel=1,
                     candidate_formats=dict(dense=[dense_fmt], embedding=[low, "BF16", "BF16_HOST"]))
    legacy_plan, _ = campaign_plan_documents(base_spec | dict(candidate_formats=dict(dense=[dense_fmt],
                                                                                     embedding=[low, "BF16"])), tmp_path)
    assert "target_platform" not in legacy_plan and "platform" not in legacy_plan
    for key, uma_target in (("target_platform", "gb10"), ("platform", "m4")):
        uma_plan, _ = campaign_plan_documents(base_spec | {key: uma_target}, tmp_path)
        assert uma_plan[key] == uma_target and uma_plan["embedding"]["formats"] == [low, "BF16"]
        with pytest.raises(ValueError, match="contradicts"):
            resolve_unified_memory((dict(unified_memory=False), uma_plan))


def test_winning_uniform_control_serializes_bf16_host_and_rejects_decoder_owner():
    """P1-4 regression: layer_config & select_validated_frontier admit BF16_HOST strictly on embedding owners."""
    from prismaquant.footprint import assignment_serialization_sha256
    from prismaquant.layer_config import canonicalize_assignment
    from prismaquant.select_validated_frontier import _layer_config_from_assignment

    decoder = "model.layers.0.self_attn.q_proj"
    assignment = {decoder: BF + "_R1024", EMB: "BF16_HOST"}
    serialized = _layer_config_from_assignment(assignment, {decoder: "dense", EMB: "dense"})
    assert serialized[EMB] == "BF16_HOST" and serialized[decoder]["tessera_format"] == BF + "_R1024"
    roundtrip = canonicalize_assignment(serialized)
    assert roundtrip == assignment
    assert assignment_serialization_sha256(roundtrip) == assignment_serialization_sha256(assignment)
    for bad in ({decoder: "BF16_HOST"}, {decoder: "bf16_host"}):
        with pytest.raises(ValueError, match="not an input embedding"):
            canonicalize_assignment(bad)
    with pytest.raises(ValueError, match="not an input embedding"):
        _layer_config_from_assignment({decoder: "BF16_HOST"}, {decoder: "dense"})


MCW1_K5, MCW1_K7, MCW1_NC = "TESSERA_MCW1_K5_R768", "TESSERA_MCW1_K7_R1024", "TESSERA_MCW1_K6_NC"


def _mcw1_blob(fmt, shape, carry):
    """A real MCW1 v1.4 unit whose tile headers hold ``carry`` bytes on each vocabulary rank."""
    from tessera.vocab_geometry import embedding_partition
    from prismaquant.pact_embedding import parse_mcw1_format
    from tests.pact_v2_fixtures import mcw1_unit

    spec, (rows, cols), carried = parse_mcw1_format(fmt), shape, []
    segment = 4 * -(-(4 * -(-min(256, cols // 8) // 32) + 1) // 4)  # one carried tile: mask words, one code, pad
    for r, c in enumerate(carry):
        _, start, stop = embedding_partition(rows, len(carry), r)
        assert c % segment == 0 and c // segment <= stop - start
        carried += range(start, start + c // segment)
    return mcw1_unit(rows, cols, spec.kind, spec.k_hot, spec.k_cold, spec.split_row, carried)


def _mcw1_frame(fmt, shape, tp, carry, blob=None, tensor=EMB + ".weight"):
    """What a Tessera C11 pack_embedding returns for one MCW1 unit: the fused frame, the scheme and the manifest module."""
    from tessera.fused_frame import pack_fused
    from prismaquant.pact_embedding import lookup_bytes, parse_mcw1_format

    spec, (rows, cols) = parse_mcw1_format(fmt), shape
    blob = _mcw1_blob(fmt, shape, carry) if blob is None else blob
    frame = pack_fused([("embed_tokens", rows, blob)])
    body = dict(kind=spec.kind, k_hot=spec.k_hot, k_cold=spec.k_cold, split_row=spec.split_row)
    scheme = dict(structure="embedding_gather", tp_axis="column", family="TESSERA_MCW1", body="MCW1", rows=rows, columns=cols,
                  roles=[["embed_tokens", rows]], wire_bytes=len(frame), **body)
    info = dict(structure="embedding_gather", tp_axis="column", family="TESSERA_MCW1", body="MCW1", **body, **spec.rate(), rows=rows,
                cols=cols, wire_bytes=len(blob), container_bytes=len(frame),
                roles=[dict(tensor=tensor, role="embed_tokens", rows=rows, cols=cols, blob_bytes=len(blob), **spec.rate())],
                resident_bytes_resident_mode=lookup_bytes(fmt, shape, 1, carry_blob_bytes_by_rank=[sum(carry)])[0],
                resident_bytes_by_rank=lookup_bytes(fmt, shape, tp, carry_blob_bytes_by_rank=list(carry)),
                **({"carry_blob_bytes_by_rank": list(carry)} if spec.kind else {}))
    return frame, scheme, info


def _mcw1_record(fmt, shape, tp, carry, owner=EMB):
    """A Stage 1 catalog record of an encoded MCW1 unit with its bound frame and C11 cached-unit identity."""
    from prismaquant.digests import bytes_sha256hex
    from prismaquant.pact_checkpoint_files import sidecar_frame_identity
    from prismaquant.pact_embedding import parse_mcw1_format

    blob = _mcw1_blob(fmt, shape, carry)
    frame, _, info = _mcw1_frame(fmt, shape, tp, carry, blob)
    info["roles"][0]["cached_blob_sha256"] = digest = bytes_sha256hex(blob)
    spec = parse_mcw1_format(fmt)
    recipe = dict(body="MCW1", kind=spec.kind, k_hot=spec.k_hot, k_cold=spec.k_cold, split_row=spec.split_row, **spec.rate())
    return dict(blob_sha256=digest, source_wire_sha256=digest, blob_bytes=len(blob), stored_blob_bytes=len(blob),
                rel_path=f"embedding-{fmt}.tessera", file=f"embedding-{fmt}.tessera",
                identity=dict(unit=owner, source=dict(shape=list(shape)), recipe=recipe, calibration=None),
                frame=sidecar_frame_identity(info | dict(source_module=owner), {owner + ".wire_bytes": bytes_sha256hex(frame)}))


def _lookup_receipt(root, tp, ep, reference, name):
    """A Stage 2 census of a TP x EP world whose stock lookup holds ``reference`` bytes per TP shard, and a decoder block."""
    from prismaquant.commingling_receipt import ComminglingReceipt
    from prismaquant.pact_v2_binder import BlockOption, OperatorUse
    from tests.pact_v2_fixtures import D, P, census_row, price

    world = tp * ep
    wire = receipt_fixture(root, ranks=world)
    scope, records = wire["scope"], []
    for r in range(world):
        stock = f"rank{r}/stock" if r else "stock"
        scope["operators"][stock] = op_row("stock", EMB_RT, (EMB_RT,), (1024,), rank=r)
        records.append(census_row(r, f"embed-{r}", reference[r % tp], [(stock, EMB_RT, "weight")]))
    decoder = []
    for loss, resident, rung in ((0, 20000, 1024), (5, 2000, 512)):
        for r in range(world):
            key = f"op-{rung}" + (f"/rank{r}" if r else "")
            scope["operators"][key] = op_row(BF, "x", ("x",), (rung,), rank=r)
            records.append(census_row(r, key, resident, [(key, "x", "weight")]))
        decoder.append(BlockOption({"x": f"{BF}_R{rung}"}, loss, rung, {D: 1, P: 1},
                                   tuple(OperatorUse(f"op-{rung}" + (f"/rank{r}" if r else ""), "x", ("x",)) for r in range(world)),
                                   (resident,) * world, (0,) * world, (0,) * world))
    wire["checkpoint_rows"] = [dict(phase=p, active_set=[BF], price=price(0)) for p in scope["phases"]]
    wire["inventory_basis"] = "resident_tensors"
    wire["evidence"]["resident_tensors"] = write(root, f"census-{name}.json", codec.encoded(dict(
        scope_sha256=ComminglingScope.parse(scope).digest(), modules={k: op["modules"] for k, op in scope["operators"].items()},
        backings=[{k: v for k, v in row.items() if k != "evidence"} for row in records])))
    wire["resident_inventory"] = [dict(row, evidence="resident_tensors") for row in records]
    return wire, ComminglingReceipt.parse(wire, directory=root, expected_scope=scope), decoder


def test_mcw1_resident_bytes_follow_the_wire_formula(monkeypatch):
    """WIRE.md v1.4 planes at TP 1, 2 and 4, by hand: one label guard, a carry guard on each nonempty kind 1 rank."""
    import tessera.resident_pricing as pricing
    from prismaquant.pact_embedding import (
        lookup_bytes, lookup_host_bytes, lookup_wire_bytes, mcw1_estimated_bytes, mcw1_estimated_rank_resident_bytes,
        mcw1_ntiles, mcw1_rank_resident_bytes, mcw1_row_stride_bytes,
    )

    assert [mcw1_row_stride_bytes(256, k) for k in (3, 5, 7, 8)] == [48, 80, 112, 128] and mcw1_row_stride_bytes(8, 1) == 4
    assert [mcw1_ntiles(c) for c in (8, 2048, 2056, 5120)] == [1, 1, 2, 3]
    shape = [96, 256]  # rows 96 pad to 128: TP2 holds 64 + 32 rows, TP4 holds 32 + 32 + 32 + 0 rows
    # kind 1, k = 7: scales 2n, labels 112n + 16, headers 4 (n + 1), carry payload + 16 (also at 0 B of carries)
    assert lookup_bytes(MCW1_K7, shape, 4, carry_blob_bytes_by_rank=[64, 0, 8, 0]) == [3876, 3812, 3820, 0]
    assert lookup_bytes(MCW1_K7, shape, 1, carry_blob_bytes_by_rank=[72]) == [11436]
    # kind 0, k = 5: scales and one guarded label buffer only
    assert lookup_bytes("TESSERA_MCW1_K5_NC", shape, 2) == [5264, 2640] and lookup_bytes("TESSERA_MCW1_K5_NC", shape, 1) == [7888]
    # Two bands at row 40: rank 0 holds 40 hot and 24 cold rows, rank 1 only cold rows, still one label guard
    two_band = "TESSERA_MCW1_K8_3_S40_R896"
    assert lookup_bytes(two_band, shape, 2, carry_blob_bytes_by_rank=[4, 12]) == [6696, 1776]
    assert lookup_bytes(two_band, shape, 1, carry_blob_bytes_by_rank=[16]) == [8436]
    assert mcw1_rank_resident_bytes(96, 256, 2, kind=1, k_hot=8, k_cold=3, split_row=40,
                                    carry_blob_bytes_by_rank=[4, 12]) == [6696, 1776]
    # Stage 0 spreads the rate target's carry words over the rows of each rank, 0 B on an empty rank.
    assert mcw1_estimated_bytes(96, 256, kind=1, k=7, target_bpw=4.0) == 12288
    assert lookup_bytes(MCW1_K7, shape, 4) == mcw1_estimated_rank_resident_bytes(
        96, 256, 4, kind=1, k=7, target_bpw=4.0) == [4120, 4120, 4120, 0]
    assert lookup_bytes(MCW1_K7, shape, 1) == [12288]
    assert mcw1_estimated_bytes(96, 256, kind=1, k=7, carry_frac=0.25) == 11364 + 96 * 12
    assert mcw1_estimated_bytes(96, 256, kind=1, k=7, carry_frac=0.25, escape_per_row=2.0) == 11364 + 96 * 28
    assert mcw1_estimated_bytes(96, 256, kind=1, k=7, target_bpw=0.5) == 11364  # never below the planes
    assert mcw1_estimated_bytes(96, 256, kind=0, k=5) == 7888
    # Telescoping: the encoded carries of each TP degree sum to the TP 1 carry blob.
    for carry, tp in (([64, 0, 8, 0], 4), ([28, 44], 2)):
        whole, = lookup_bytes(MCW1_K7, shape, 1, carry_blob_bytes_by_rank=[sum(carry)])
        assert whole == 11364 + sum(carry) and len(lookup_bytes(MCW1_K7, shape, tp, carry_blob_bytes_by_rank=carry)) == tp
    assert lookup_host_bytes(MCW1_K7, shape, 2) == [0, 0] and lookup_wire_bytes(MCW1_K7, shape, 100) > 100
    # Tessera C11 bounds each rank's carry payload by its rows: 32 rows of 256 columns hold at most 9344 B.
    cap = lookup_bytes(MCW1_K7, shape, 4, carry_blob_bytes_by_rank=[9344, 0, 0, 0])
    assert cap[0] == 3812 + 9344 and cap[1:] == [3812, 3812, 0]
    for fmt, carry, size in ((MCW1_K7, [2, 0, 0, 0], shape), (MCW1_K7, [0, 0, 0, 4], shape), (MCW1_K7, [-4, 0, 0, 0], shape),
                             (MCW1_K7, [0, 0, 0], shape), (MCW1_K7, [9348, 0, 0, 0], shape),
                             (MCW1_K7, [4 * 0xFFFFFFFF + 4, 0, 0, 0], shape),
                             (MCW1_K7, [4 * 0xFFFFFFFF, 4, 0, 0], shape),
                             ("TESSERA_MCW1_K5_NC", [4, 0, 0, 0], shape), (MCW1_K7, None, [96, 100]),
                             ("TESSERA_MCW1_K8_3_S96_R896", None, shape), ("TESSERA_MCW1_K8_3_S100_NC", None, shape),
                             ("BF16", [0, 0, 0, 0], shape), (BF + "_R1024", [0, 0, 0, 0], shape)):
        with pytest.raises(ValueError):
            lookup_bytes(fmt, size, 4, carry_blob_bytes_by_rank=carry)
    for kwargs in (dict(kind=1, k=7), dict(kind=2, k=7, carry_blob_bytes_by_rank=[0]), dict(kind=0, k=7, k_hot=6),
                   dict(kind=0, k_hot=3, k_cold=3, split_row=4), dict(kind=0, k_hot=3, k_cold=4), dict(kind=0, k=9)):
        with pytest.raises(ValueError):
            mcw1_rank_resident_bytes(96, 256, 1, **kwargs)
    # The installed Tessera C11 pricing leaf is the authority when it defines the name. It takes the D12 band
    # arguments (mcw1_wire._bands): k alone for a uniform body, the three band fields for a two-band body.
    def attested(rows, cols, tp_size, *, kind, k=None, k_hot=None, k_cold=None, split_row=0, carry_blob_bytes_by_rank=None):
        assert (k is None) == bool(split_row) and (split_row or (k_hot, k_cold) == (None, None))
        return [7] * tp_size
    monkeypatch.setattr(pricing, "mcw1_rank_resident_bytes", attested, raising=False)
    for fmt, carry in ((MCW1_K7, [0, 0]), (MCW1_K7, None), ("TESSERA_MCW1_K8_3_S40_NC", None),
                       ("TESSERA_MCW1_K8_3_S40_R896", [8, 0]), ("TESSERA_MCW1_K5_NC", None)):
        assert lookup_bytes(fmt, shape, 2, carry_blob_bytes_by_rank=carry) == [7, 7]
    # Aggregate u32 word-offset cap holds even when installed C11 pricing validates ranks independently (P1-4).
    with pytest.raises(ValueError, match="at most"):
        lookup_bytes(MCW1_K7, shape, 2, carry_blob_bytes_by_rank=[4 * 0xFFFFFFFF, 4])


def test_mcw1_lookup_is_an_input_embedding_format_only(tmp_path):
    """WIRE.md D6: dense, routed, head, fixed and MTP plans and each other assignment owner refuse an MCW1 body."""
    from prismaquant.layer_config import canonicalize_assignment
    from prismaquant.pact_campaign_plan import campaign_plan_documents, embedding_format_entry, format_entry
    from prismaquant.pact_campaign_roles import is_weight_only_embedding_format, module_role_formats, tier_admits
    from prismaquant.pact_embedding import mcw1_plan_entry
    from prismaquant.select_validated_frontier import _layer_config_from_assignment

    for fmt in (MCW1_K5, MCW1_K7, MCW1_NC, "TESSERA_MCW1_K8_3_S40_NC"):
        assert embedding_format_entry(fmt) == mcw1_plan_entry(fmt) and is_weight_only_embedding_format(fmt)
        assert tier_admits("blackwell", fmt, fixed=True) and not tier_admits("blackwell", fmt)
        with pytest.raises(ValueError, match="catalog format"):
            format_entry(fmt)  # the entry of each dense, routed, head, fixed and MTP plan
        assert canonicalize_assignment({EMB: fmt.lower()}) == {EMB: fmt} == _layer_config_from_assignment({EMB: fmt}, {EMB: "dense"})
        for owner in ("model.layers.0.self_attn.q_proj", "lm_head", "model.layers.0.mlp.experts.0.gate_proj", MTP):
            with pytest.raises(ValueError, match="not an input embedding"):
                canonicalize_assignment({owner: fmt})
            with pytest.raises(ValueError, match="not an input embedding"):
                _layer_config_from_assignment({owner: fmt}, {owner: "dense"})
    with pytest.raises(ValueError, match="unsupported tessera scheme"):
        canonicalize_assignment({EMB: {"data_type": "tessera", "tessera_format": MCW1_K7}})
    # Continuous pricing reads decoder rates from an allowed list that also names lookup formats.
    from prismaquant.pact_campaign_prices import allowed_decoder_rates
    allowed = [MCW1_K7, MCW1_NC, "BF16", "BF16_HOST", BF + "_R1024", BF + "_R768", "TESSERA_E4M3_K1_R1024"]
    assert allowed_decoder_rates(allowed, BF, "bf16_unquantized") == {768, 1024}
    with pytest.raises(ValueError):
        canonicalize_assignment({EMB: "TESSERA_MCW1_K9_R768"})
    model = tmp_path / "model"
    config = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"], num_hidden_layers=1, hidden_size=256, vocab_size=64,
                  tie_word_embeddings=False)
    write(model, "config.json", codec.encoded(config))
    save_file({n: torch.zeros(64, 256, dtype=torch.bfloat16) for n in
               ("model.layers.0.self_attn.o_proj.weight", "model.embed_tokens.weight", "lm_head.weight")},
              model / "model.safetensors")
    dense = "TESSERA_E4M3_K1_R1024"
    spec = dict(model=str(model), lane="tessera", tensor_parallel=1, unified_memory=True,
                candidate_formats=dict(dense=[dense], embedding=[MCW1_K7, "BF16"]))
    plan, _ = campaign_plan_documents(spec, tmp_path)
    assert plan["embedding"]["formats"] == [MCW1_K7, "BF16"] and plan["embedding"]["reference_format"] == MCW1_K7
    assert plan["embedding"]["entries"] == {MCW1_K7: mcw1_plan_entry(MCW1_K7)} and plan["unified_memory"] is True
    for menus in (dict(dense=[MCW1_K7]), dict(dense=[dense, MCW1_NC])):  # head, routed and MTP menus share format_entry
        with pytest.raises(ValueError, match="catalog format"):
            campaign_plan_documents(dict(spec, candidate_formats=menus), tmp_path)
    from prismaquant.pact_campaign_plan import _plan_embedding
    header = {"model.embed_tokens.weight": dict(dtype="BF16", shape=[64, 256])}
    for ties in ({}, dict(tie_word_embeddings=True), dict(text_config=dict(tie_word_embeddings=True))):
        tied = {k: v for k, v in config.items() if k != "tie_word_embeddings"} | ties
        with pytest.raises(ValueError, match="tie_word_embeddings"):
            _plan_embedding(dict(candidate_formats=dict(embedding=[MCW1_K7])), tied, header, [], 1)
    # A manifest frame names MCW1 only as one embed_tokens role of an embedding_gather; never a trellis grid.
    _, _, info = _mcw1_frame(MCW1_K7, [64, 256], 1, [8], b"abc")
    units = {EMB + ".weight": EMB}
    assert module_role_formats(info, units) == ({EMB: MCW1_K7}, "bf16_unquantized")
    for fmt, alpha in ((MCW1_NC, 1.0), ("TESSERA_MCW1_K6_NC_A320", 1.25)):  # kind 0 states its alpha only
        _, _, nc = _mcw1_frame(fmt, [64, 256], 1, [0], b"abc")
        assert nc["alpha"] == alpha and "target_bpw" not in nc and module_role_formats(nc, units)[0] == {EMB: fmt}
        for bad in (dict(nc, target_bpw=4.0), {k: v for k, v in nc.items() if k != "alpha"}, dict(nc, alpha=0.0)):
            with pytest.raises(ValueError):
                module_role_formats(bad, units)
    # Only an MCW1 role binds its body fields; every earlier role keeps its digest.
    from prismaquant.pact_campaign_roles import role_shape
    trellis = dict(tensor=EMB + ".weight", role="embed_tokens", rows=64, cols=256, family="TESSERA_BF16", grid="BF16", q256=1024)
    assert role_shape(trellis) == {k: trellis[k] for k in ("tensor", "role", "rows", "cols")}
    body = ("family", "body", "kind", "k_hot", "k_cold", "split_row", "target_bpw")
    assert role_shape(dict(info["roles"][0], **{k: info[k] for k in body})).keys() == {"tensor", "role", "rows", "cols", *body}
    for bad in (dict(info, structure="dense"), dict(info, structure="routed_moe"), dict(info, body="WINDOW"),
                dict(info, grid="BF16"), dict(info, q256=1024), dict(info, roles=[dict(info["roles"][0], role="lm_head")]),
                dict(info, roles=[dict(info["roles"][0], q256=1024)]), dict(info, target_bpw=4.001),
                dict(info, kind=0), dict(info, k_hot=9, k_cold=9), dict(info, cols=255),
                dict(info, roles=info["roles"] * 2), dict(info, split_row=8), dict(info, kind=True),
                dict(info, k_hot=True, k_cold=True), dict(info, target_bpw=4), dict(info, alpha=1.0),
                {k: v for k, v in info.items() if k != "target_bpw"},
                dict(info, roles=[dict(info["roles"][0], tensor="lm_head.weight")]),
                dict(info, roles=[dict(info["roles"][0], tensor="model.layers.0.mlp.experts.0.gate_proj.weight")])):
        with pytest.raises(ValueError):
            module_role_formats(bad, units)


@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (2, 2)])
def test_mcw1_lookup_menu_prices_encoded_carries_on_each_topology(tmp_path, tp, ep):
    """Unified memory prices MCW1 bodies beside the raw table; a discrete GPU adds the host lookup. Each price is the
    encoded carry bytes, not the Stage 0 rate target, and a changed or missing carry fails closed."""
    from prismaquant.pact_campaign_mixed import lookup_prices
    from prismaquant.pact_campaign_plan import _plan_embedding
    from prismaquant.pact_embedding import DEFAULT_UMA_EMBEDDING_FORMATS, default_embedding_menu, lookup_bytes, world_shards
    from prismaquant.pact_v2_binder import WorkloadCaps
    from tests.pact_v2_fixtures import one_block

    world, shape = tp * ep, [96, 256]
    config = dict(architectures=[QWEN4_ARCH], model_type="qwen4_moe", vocab_size=96, hidden_size=256, tie_word_embeddings=False)
    header = {EMB + ".weight": dict(dtype="BF16", shape=shape)}

    def menu(formats, **spec):
        return _plan_embedding(dict(candidate_formats=dict(embedding=formats), **spec), config, header, [], tp)
    assert default_embedding_menu(True) == DEFAULT_UMA_EMBEDDING_FORMATS == (MCW1_K5, MCW1_K7, "BF16")
    assert default_embedding_menu(False) == ("BF16", "BF16_HOST")
    with pytest.raises(ValueError, match="memory topology"):
        menu("auto")
    for uma in (dict(unified_memory=True), dict(platform_tier="gb10"), dict(target_platform="m4"), dict(target_platform="sm_121")):
        assert menu("auto", **uma)["formats"] == list(DEFAULT_UMA_EMBEDDING_FORMATS)
        assert menu([MCW1_K5, MCW1_K7, "BF16", "BF16_HOST"], **uma)["formats"] == [MCW1_K5, MCW1_K7, "BF16"]
    for discrete in (dict(unified_memory=False), dict(unified_memory=False, target_platform="sm_120"),
                     dict(unified_memory=False, target_platform="gfx1201")):
        assert menu("auto", **discrete)["formats"] == ["BF16", "BF16_HOST"]
        assert menu([MCW1_K7, "BF16", "BF16_HOST"], **discrete)["formats"] == [MCW1_K7, "BF16", "BF16_HOST"]
    emb = menu([MCW1_K5, MCW1_K7, "BF16"], unified_memory=True)
    assert emb["reference_format"] == MCW1_K5 and emb["resident_bytes_by_rank"][MCW1_K7] == lookup_bytes(MCW1_K7, shape, tp)
    # Stage 1 encoded fewer carries than the K7 rate target and more than the K5 one.
    carries = {MCW1_K5: [16, 8] if tp == 2 else [40], MCW1_K7: [128, 64] if tp == 2 else [96]}
    catalog = {fmt: {EMB: _mcw1_record(fmt, shape, tp, carries[fmt])} for fmt in carries}
    exact = {fmt: lookup_bytes(fmt, shape, tp, carry_blob_bytes_by_rank=c) for fmt, c in carries.items()}
    assert all(exact[fmt] != emb["resident_bytes_by_rank"][fmt] for fmt in carries)
    costs = {EMB: {MCW1_K5: dict(shape=shape, b2=7, wire_sha256=catalog[MCW1_K5][EMB]["blob_sha256"]),
                   MCW1_K7: dict(shape=shape, b2=2, wire_sha256=catalog[MCW1_K7][EMB]["blob_sha256"]),
                   "BF16": dict(shape=shape, b2=0, wire_sha256=None)}}
    emb = dict(emb, owner=EMB, runtime_module=EMB_RT)

    wire, receipt, decoder = _lookup_receipt(tmp_path, tp, ep, exact[MCW1_K5], "k5")  # the reference served encoded K5
    lookup, _, options, frames = lookup_prices(emb, receipt, costs, catalog, True)
    assert lookup["carry_blob_bytes_by_rank"] == carries and [o.assignment[EMB] for o in options] == [MCW1_K5, MCW1_K7, "BF16"]
    for option in options[:2]:
        fmt = option.assignment[EMB]
        assert list(option.resident_bytes) == list(world_shards(exact[fmt], world)) == frames[f"{fmt}/{EMB}"]["lookup_resident"]
        assert frames[f"{fmt}/{EMB}"]["carry_blob_bytes_by_rank"] == carries[fmt]
    discrete_lookup, _, discrete, _ = lookup_prices(emb, receipt, costs, catalog, False)
    assert [o.assignment[EMB] for o in discrete] == [MCW1_K5, MCW1_K7, "BF16", "BF16_HOST"]
    assert tuple(discrete[-1].resident_bytes) == (0,) * world and discrete[:3] == options

    def best(lookup, menu, cap):
        schedule = dict(blocks=(tuple(decoder), tuple(menu)), embedding=lookup, fixed_resident=(0,) * world)
        solved = one_block(tmp_path, wire, decoder[0], **schedule).run(
            caps=WorkloadCaps(None, (cap,) * world, None, None), goal="frontier")
        return min((p["loss"], p["assignment"]) for p in solved["points"] if max(p["resident_by_rank"]) <= cap)
    raw = max(lookup_bytes("BF16", shape, tp))
    cap = 20000 + max(exact[MCW1_K7])  # the raw table does not fit beside the high decoder rung; K7 does
    assert raw > max(exact[MCW1_K7]) and best(lookup, options, cap) == (2, {"x": f"{BF}_R1024", EMB: MCW1_K7})
    assert best(discrete_lookup, discrete, cap) == (0, {"x": f"{BF}_R1024", EMB: "BF16_HOST"})
    # A changed carry or rank size, a missing carry, or a census at the Stage 0 estimate fails closed.
    for fmt, change, reason in ((MCW1_K7, dict(carry_blob_bytes_by_rank=[c + 4 for c in carries[MCW1_K7]]), "carry bytes differ"),
                                (MCW1_K7, dict(resident_bytes_by_rank=[n + 1 for n in exact[MCW1_K7]]), "carry bytes differ"),
                                (MCW1_K7, dict(carry_blob_bytes_by_rank=None), "carry bytes that Stage 1"),
                                (MCW1_K5, dict(carry_blob_bytes_by_rank=[c + 4 for c in carries[MCW1_K5]]), "differ")):
        record = catalog[fmt][EMB]
        bad = catalog | {fmt: {EMB: dict(record, frame=dict(record["frame"], **change))}}
        with pytest.raises(ValueError, match=reason):
            lookup_prices(emb, receipt, costs, bad, True)
    _, estimate, _ = _lookup_receipt(tmp_path, tp, ep, emb["resident_bytes_by_rank"][MCW1_K5], "estimate")
    with pytest.raises(ValueError, match="differ from the census"):
        lookup_prices(emb, estimate, costs, catalog, True)
    # Stages 3 and 4 read the served carries from the manifest; the selected lookup holds them on each rank.
    from prismaquant.pact_embedding import verify_lookup_storage
    storage = dict(tensor_parallel=tp, expert_parallel=ep, embedding=emb)
    backings = [dict(rank=r, byte_count=exact[MCW1_K7][r % tp], owners=[dict(operator=f"rank{r}/stock" if r else "stock",
                                                                         module=EMB_RT)]) for r in range(world)]
    verify_lookup_storage(storage, {EMB: MCW1_K7}, backings, True, carry_blob_bytes_by_rank=carries[MCW1_K7])
    for carry, error in ((None, "carry bytes"), ([c + 4 for c in carries[MCW1_K7]], "resident bytes")):
        with pytest.raises(ValueError, match=error):
            verify_lookup_storage(storage, {EMB: MCW1_K7}, backings, True, carry_blob_bytes_by_rank=carry)
    # A fixed MCW1 lookup is also checked at Stages 3 and 4, against its served carries.
    fixed = dict(tensor_parallel=tp, expert_parallel=ep, embedding=dict(
        owner=EMB, runtime_module=EMB_RT, shape=shape, format=MCW1_K7, entry=emb["entries"][MCW1_K7],
        resident_bytes_by_rank=emb["resident_bytes_by_rank"][MCW1_K7]))
    verify_lookup_storage(fixed, {}, backings, True, carry_blob_bytes_by_rank=carries[MCW1_K7])
    for carry, rows in ((carries[MCW1_K7], [dict(b, byte_count=b["byte_count"] + 1) for b in backings]),
                        (None, backings)):
        with pytest.raises(ValueError):
            verify_lookup_storage(fixed, {}, rows, True, carry_blob_bytes_by_rank=carry)
    # The canary and Stage 2 joins reconcile the served reference to the carries of its export manifest.
    from prismaquant.pact_embedding import served_reference_shards
    _, _, module = _mcw1_frame(MCW1_K5, shape, tp, carries[MCW1_K5])
    assert list(served_reference_shards(emb, {EMB: module}, world)) == list(world_shards(exact[MCW1_K5], world))
    assert list(served_reference_shards(emb, {EMB: module}, world)) != list(
        world_shards(emb["resident_bytes_by_rank"][MCW1_K5], world))
    with pytest.raises(ValueError, match="carry bytes"):
        served_reference_shards(emb, {}, world)  # an MCW1 kind 1 reference without its export carries


def _mock_c11(monkeypatch, shape, encoded, bump=None):
    """Stand in for the merged D12 codec and the locked C11 seams that tessera_supports_mcw1_embedding checks:
    tessera.mcw1.encode_mcw1 (raw bytes) and decode_mcw1, cached_unit.mcw1_input_identity with MCW1 records, and
    the MCW1 branches of embedding_export.plan_embedding and pack_embedding(blob, ...). ``encoded`` holds the
    carries of each format; ``bump`` changes the kind 1 pack record."""
    import sys
    import types
    import tessera.cached_unit as cached_unit
    import tessera.embedding_export as embedding_export
    from tessera.tensor_digest import tensor_identity
    from prismaquant import pact_campaign_roles as roles
    from prismaquant.activation_operators import mcw1_entry_format, mcw1_fields_format
    from prismaquant.digests import bytes_sha256hex

    calls, decoded, sources = [], [], {}

    def encode_mcw1(weight, *, k=None, kind=1, split_row=0, k_hot=None, k_cold=None, alpha=None, target_bpw=None,
                    scales=None):
        assert [x is not None for x in (scales, alpha, target_bpw)].count(True) == 1  # D12: exactly one
        assert (k is None) == bool(split_row) and (split_row or k_hot is k_cold is None)  # D12 mcw1_wire._bands
        calls.append(dict(k=k, kind=kind, split_row=split_row, k_hot=k_hot, k_cold=k_cold, alpha=alpha, target_bpw=target_bpw))
        fmt = mcw1_fields_format(kind=kind, k_hot=k_hot or k, k_cold=k_cold or k, split_row=split_row,
                                 target_bpw=target_bpw, alpha=alpha)
        blob = _mcw1_blob(fmt, shape, encoded[fmt])
        sources[bytes(blob)] = weight.detach().clone()
        return blob

    def decode_mcw1(blob):
        decoded.append(bytes(blob))
        return sources[bytes(blob)]

    def mcw1_input_identity(weight, unit_name, spec, *, source_identity=None, verify_digests=True):
        fmt = mcw1_entry_format(spec)
        rate = dict(target_bpw=spec["target_bpw"]) if spec["kind"] else dict(alpha=spec["alpha"])
        bands = dict(k_hot=spec.get("k_hot", spec.get("k")), k_cold=spec.get("k_cold", spec.get("k")),
                     split_row=spec.get("split_row", 0))
        assert fmt and verify_digests
        return dict(unit=unit_name.removesuffix(".weight"), source=source_identity or tensor_identity(weight),
                    recipe=dict(body="MCW1", kind=spec["kind"], **bands, **rate), calibration=None,
                    encoder_source_sha256=cached_unit.encoder_source_sha256())
    real_record, real_verify = cached_unit.make_unit_record, cached_unit.verify_cached_unit

    def make_unit_record(blob, identity, *, filename, **kwargs):
        if bytes(blob[:4]) != b"MCW1":
            return real_record(blob, identity, filename=filename, **kwargs)
        return dict(file=filename, blob_sha256=bytes_sha256hex(blob), blob_bytes=len(blob), identity=dict(identity))

    def verify_cached_unit(blob, record, identity, **kwargs):
        if bytes(blob[:4]) != b"MCW1":
            return real_verify(blob, record, identity, **kwargs)
        assert record == make_unit_record(blob, identity, filename=record["file"])
    real_plan, real_pack = embedding_export.plan_embedding, embedding_export.pack_embedding

    def plan_embedding(src, shards, config, entry, fit_tp, *, weight_name, **kwargs):
        if entry.get("body") != "MCW1":
            return real_plan(src, shards, config, entry, fit_tp, weight_name=weight_name, **kwargs)
        return SimpleNamespace(structure="embedding_gather", owner=weight_name.removesuffix(".weight"), entry=entry)

    def pack_embedding(blob, plan, *, fit_tp, stock_twin, **kwargs):
        if not isinstance(plan, SimpleNamespace):
            return real_pack(blob, plan, fit_tp=fit_tp, stock_twin=stock_twin, **kwargs)
        assert isinstance(blob, bytes)  # C11 packs the raw unit
        fmt = mcw1_entry_format(plan.entry)
        frame, scheme, info = _mcw1_frame(fmt, shape, fit_tp, encoded[fmt], blob)
        for field, delta in (bump or {}).items() if info["kind"] else ():  # change only the kind 1 pack
            info[field] = None if delta is None else [n + delta for n in info[field]]
        return torch.frombuffer(bytearray(frame), dtype=torch.uint8), scheme, info, None
    module = types.ModuleType("tessera.mcw1")
    module.encode_mcw1, module.decode_mcw1 = encode_mcw1, decode_mcw1
    monkeypatch.setitem(sys.modules, "tessera.mcw1", module)
    for target, name, value in ((cached_unit, "mcw1_input_identity", mcw1_input_identity),
                                (cached_unit, "make_unit_record", make_unit_record),
                                (cached_unit, "verify_cached_unit", verify_cached_unit),
                                (embedding_export, "plan_embedding", plan_embedding),
                                (embedding_export, "pack_embedding", pack_embedding)):
        monkeypatch.setattr(target, name, value, raising=False)
    monkeypatch.setattr(roles, "_tessera_mcw1_embedding_capable", lambda: True)
    return calls, decoded


def test_mcw1_wire_embedding_binds_encoded_carries_and_v89_refuses(tmp_path, monkeypatch, put, embedding_inputs):
    """Contract v89 refuses the live MCW1 encode and export. Under D12 and C11, Stage 1 binds the encoded carries that its
    tile headers state, Stage 1 B2 decodes the unit, export-arm stages it, and Stage 2 prices the carries to 0 B in place
    of the Stage 0 estimate. export_plan writes the MCW1 entry for the input embedding only."""
    import subprocess
    import tessera.serving_plan as serving_plan
    from prismaquant import pact_campaign_roles as roles
    from prismaquant.activation_operators import mcw1_recipe_format
    from prismaquant.pact_campaign_io import embedding_catalog
    from prismaquant.pact_campaign_mixed import lookup_prices
    from prismaquant.pact_campaign_offload import export_arm
    from prismaquant.pact_campaign_plan import _plan_embedding
    from prismaquant.pact_campaign_wire import scored_wires, wire_embedding
    from prismaquant.pact_embedding import lookup_bytes, mcw1_plan_entry

    plan = read_pin(tmp_path, embedding_inputs["plan_inputs"])
    config = campaign_json((Path(plan["model"]) / "config.json").read_bytes())
    shape, key, low, band = [64, 256], EMB + ".weight", BF + "_R1024", "TESSERA_MCW1_K7_5_S32_R1024"
    emb = _plan_embedding(dict(candidate_formats=dict(embedding=[MCW1_K7, MCW1_NC, band, "BF16"]), unified_memory=True),
                          config, {key: dict(dtype="BF16", shape=shape)}, [], 1)
    spec = embedding_inputs | dict(plan_inputs=put("mcw1-plan", plan | dict(embedding=emb, unified_memory=True)))
    # The gate needs each D12 and C11 name that PrismaQuant calls; the pin has them and Tessera d5fab080 has none.
    assert roles.tessera_supports_mcw1_embedding() and ("unit_artifact.py",) not in roles.MCW1_BODY_SOURCES
    monkeypatch.setattr(roles, "_tessera_mcw1_embedding_capable", lambda: False)
    c11 = {("mcw1.py",): "def encode_mcw1(w): pass\ndef decode_mcw1(b): pass",
           ("mcw1_wire.py",): "def parse_mcw1(b): pass\ndef mcw1_slice_resident_bytes(b, s, e): pass",
           ("mcw1_plan.py",): "B = 'MCW1'\ndef normalize_mcw1_entry(s, n): pass",
           ("cached_unit.py",): "def mcw1_input_identity(w, u, s): pass",
           ("embedding_export.py",): "B = 'MCW1'\ndef plan_embedding(): pass\ndef pack_embedding(): pass",
           ("resident_pricing.py",): "def mcw1_rank_resident_bytes(): pass\ndef mcw1_estimated_bytes(): pass",
           ("serving_plan.py",): "def validate_serving_plan(p): normalize_mcw1_entry(p, 'e')",
           ("serving", "embedding.py"): "B = 'MCW1'"}
    assert c11.keys() == {*roles.MCW1_PRODUCER_SURFACE, *roles.MCW1_BODY_SOURCES, *roles.MCW1_VALIDATOR_CALLS}
    assert roles._parse_mcw1_sources(c11) and not any(roles._parse_mcw1_sources(c11 | {path: ""}) for path in c11)
    assert "carry_blob_bytes_by_rank" not in _mcw1_frame(MCW1_NC, shape, 1, [0])[2]
    with pytest.raises(ValueError, match="Tessera C11"):
        wire_embedding(spec, tmp_path, tmp_path / "v89")
    arm = embedding_arm(tmp_path, spec, monkeypatch) | dict(assignment=put("mcw1-assignment", {"lm_head": low, EMB: MCW1_K7}))
    with pytest.raises(ValueError, match="Tessera C11"):
        export_arm(arm, tmp_path, tmp_path / "v89-arm")
    export_plan(arm, tmp_path, tmp_path / "v89-plan")  # v89 validates each other entry
    assert json.loads((tmp_path / "v89-plan" / "plan.json").read_bytes())[key] == mcw1_plan_entry(MCW1_K7)
    # WIRE.md D6 in a materialized plan: the head block, an MTP module and a fixed frame refuse an MCW1 body.
    inputs, entry = read_pin(tmp_path, arm["plan_inputs"]), mcw1_plan_entry(MCW1_K7)
    fixed_topology = put("mcw1-fixed-topology", dict(blocks=[], fixed_wire_manifest={"lm_head": MCW1_K7}))
    for name, changes, reason in (
            ("head", dict(assignment=put("mcw1-head", {"lm_head": MCW1_K7, EMB: MCW1_K7})), "outside menu"),
            ("mtp-format", dict(plan_inputs=put("mcw1-mtp-format", dict(inputs, mtp_plan=dict(
                inputs["mtp_plan"], formats={MTP: MCW1_K7})))), "excludes MTP format"),
            ("mtp-entry", dict(plan_inputs=put("mcw1-mtp-entry", dict(inputs, mtp_plan=dict(
                inputs["mtp_plan"], entries={MTP + ".weight": entry})))), "only the input embedding"),
            ("fixed", dict(topology=fixed_topology, assignment=put("mcw1-fixed-assignment", {EMB: MCW1_K7}),
                           plan_inputs=put("mcw1-fixed", dict(inputs, topology_sha256=fixed_topology["sha256"],
                                                               fixed_members={"lm_head": ["lm_head"]},
                                                               fixed_entries={"lm_head.weight": entry}))), "catalog format")):
        with pytest.raises(ValueError, match=reason):
            export_plan(arm | changes, tmp_path, tmp_path / f"d6-{name}")
    # D12 and C11: encode_mcw1 returns the unit; Stage 1 binds the carries its tile headers state.
    encoded = {MCW1_K7: [24], MCW1_NC: [0], band: [16]}
    calls, decoded = _mock_c11(monkeypatch, shape, encoded)
    assert roles.tessera_supports_mcw1_embedding()
    export_plan(arm, tmp_path, tmp_path / "c11-pinned-validator")  # The pinned validate_serving_plan accepts the entry.
    assert json.loads((tmp_path / "c11-pinned-validator" / "plan.json").read_bytes())[key] == mcw1_plan_entry(MCW1_K7)
    seen, real = [], serving_plan.validate_serving_plan

    def c11_validate(entries):
        seen.append(entries)
        real({k: "BF16" if isinstance(v, dict) and v.get("body") == "MCW1" else v for k, v in entries.items()})
    with monkeypatch.context() as patch:
        patch.setattr(serving_plan, "validate_serving_plan", c11_validate)
        export_plan(arm, tmp_path, tmp_path / "c11-plan")
    assert seen[-1][key] == mcw1_plan_entry(MCW1_K7) and "grid" not in seen[-1][key]
    directory = tmp_path / "lookups"
    ref = wire_embedding(spec, tmp_path, directory)
    catalog = read_pin(directory, ref)["catalog"]
    none = dict(k=None, k_hot=None, k_cold=None, split_row=0, alpha=None, target_bpw=None)
    assert set(catalog) == set(encoded) and sorted(calls, key=codec.sha256) == sorted((
        none | dict(k=7, kind=1, target_bpw=4.0), none | dict(k=6, kind=0, alpha=1.0),
        none | dict(kind=1, k_hot=7, k_cold=5, split_row=32, target_bpw=4.0)), key=codec.sha256)
    for fmt, carry in encoded.items():
        row = catalog[fmt][EMB]
        exact = lookup_bytes(fmt, shape, 1, carry_blob_bytes_by_rank=carry)
        assert row["frame"]["carry_blob_bytes_by_rank"] == carry and row["frame"]["resident_bytes_by_rank"] == exact
        assert mcw1_recipe_format(row["identity"]["recipe"]) == fmt and row["identity"]["unit"] == EMB
        assert file_sha256hex(directory / row["file"]) == row["blob_sha256"] == row["source_wire_sha256"]
        assert (exact != emb["resident_bytes_by_rank"][fmt]) == (fmt != MCW1_NC)
    # Stage 1 B2 decodes the unit with D12 decode_mcw1 against the same source weight.
    wired = dict(spec, embedding_wire=dict(ref, path=str(directory / ref["path"])))
    assert embedding_catalog(read_pin(tmp_path, spec["plan_inputs"]), wired, tmp_path)[1] == catalog
    source = load_file(Path(plan["model"]) / "model.safetensors")[key]
    _, cells = scored_wires({EMB: source}, [MCW1_K7], directory, catalog, {EMB: key}, {})
    assert decoded == [(directory / catalog[MCW1_K7][EMB]["file"]).read_bytes()]
    assert cells[EMB][MCW1_K7] == dict(shape=shape, wire_sha256=catalog[MCW1_K7][EMB]["blob_sha256"])
    # export-arm stages the encoded MCW1 unit, fits it to the TP ranks and writes the MCW1 plan entry.
    joined = read_pin(tmp_path, arm["catalog"])
    joined["catalog"].update(catalog)
    export = dict(arm, catalog=put("mcw1-joined", joined), embedding_wire=wired["embedding_wire"])
    exported = []

    def exporter(cmd, **kwargs):
        exported.append((cmd, json.loads(Path(cmd[cmd.index("--plan-json") + 1]).read_bytes()),
                         json.loads(Path(cmd[cmd.index("--cached-units") + 1]).read_bytes())))
        raise RuntimeError("exporter")
    with monkeypatch.context() as patch:
        patch.setattr(serving_plan, "validate_serving_plan", c11_validate)
        patch.setattr(subprocess, "run", exporter)
        export_plan(export, tmp_path, tmp_path / "c11-arm")
        with pytest.raises(RuntimeError, match="exporter"):
            export_arm(export, tmp_path, tmp_path / "c11-arm")
    (cmd, planned, cached), = exported
    assert cmd[cmd.index("--fit-tp-size") + 1] == "1" and planned[key] == mcw1_plan_entry(MCW1_K7)
    unit = cached["units"][EMB]
    assert mcw1_recipe_format(unit["identity"]["recipe"]) == MCW1_K7 and unit["blob_sha256"] == catalog[MCW1_K7][EMB]["blob_sha256"]
    # Stage 2 prices the encoded carries: the census and each lookup option hold them, to 0 B.
    exact = lookup_bytes(MCW1_K7, shape, 1, carry_blob_bytes_by_rank=[24])
    _, receipt, _ = _lookup_receipt(tmp_path, 1, 1, exact, "wired")
    costs = {EMB: {fmt: dict(shape=shape, b2=1, wire_sha256=catalog[fmt][EMB]["blob_sha256"]) for fmt in encoded}
             | {"BF16": dict(shape=shape, b2=0, wire_sha256=None)}}
    lookup, _, options, _ = lookup_prices(dict(emb, owner=EMB, runtime_module=EMB_RT), receipt, costs, catalog, True)
    assert [list(o.resident_bytes) for o in options[:3]] == [
        exact, lookup_bytes(MCW1_NC, shape, 1), lookup_bytes(band, shape, 1, carry_blob_bytes_by_rank=[16])]
    assert lookup["carry_blob_bytes_by_rank"] == {MCW1_K7: [24], band: [16]}
    # A pack whose rank bytes or carries disagree with the unit's tile headers, or that drops its carries, is refused.
    for bump in (dict(resident_bytes_by_rank=1), dict(carry_blob_bytes_by_rank=8), dict(carry_blob_bytes_by_rank=None)):
        with monkeypatch.context() as patch:
            _mock_c11(patch, shape, encoded, bump)
            with pytest.raises(ValueError, match="carry pricing"):
                wire_embedding(spec, tmp_path, tmp_path / f"bad-{codec.sha256(bump)}")


def _rco_forward(spec, base, catalog, valid):
    return lambda p, indices: p[:, 1].sum()


def test_rco_campaign_stage(tmp_path):
    catalog = write(tmp_path, "catalog.json", codec.encoded(
        dict(groups=["a"], candidate_formats=["left", "right"], costs=[[1, 3]])))
    spec = dict(catalog=catalog, target=2, config=dict(steps=1), forward_factory=f"{__name__}:_rco_forward")
    path = tmp_path / "spec.json"
    path.write_bytes(codec.encoded(spec))
    out = tmp_path / "rco"
    campaign_main(["rco", str(path), str(out)])
    assert campaign_json((out / "assignment.json").read_bytes()) == {"a": "left"}
    assert campaign_json((out / "rco_receipt.json").read_bytes())["hard_dp_cost"] == 1


@pytest.mark.parametrize("source", ["files", "flags", "spec", "inline", "over", "hash", "partial", "conflict"])
def test_rco_campaign_pricing(tmp_path, put, source, capsys):
    # Hand-written JSON checks the external format independently of the plan writer.
    lane = [["unit", "x"]]
    menu = [dict(assignment=[["a", name]], loss=7, wire=wire, resident=[4], scratch_peak=[2],
                 activation_peak=[1], needs=[], block_ticks=[6], entry=lane, exit=lane)
            for name, wire in (("left", 1), ("right", 3))]
    plan = put("plan", dict(schema="prismaquant.pact_priced_plan.v1", blocks=[menu], edges=[], ticks_per_ms=8, loss_scale=3,
                            fixed_ids=[], first_use=[], checkpoint_ticks=[[[], [2]]], fixed_wire=2,
                            fixed_resident=[3], phase_weights=[[1, 2]], scope_digest="scope", tuple_extensions=0,
                            placement=dict(fixed=[1], charge_activation=True, non_step_peak=None,
                                           pool_gross=None, scratch_overlap=None, activation_overlap=None)))
    limits = dict(wire=3, resident=[7], placement=[11], latency=4, ticks_per_ms=8)
    caps = put("caps", limits)
    catalog = put("catalog", dict(groups=["a"], candidate_formats=["left", "right"], costs=[[1, 3]],
                                  scope_digest="scope"))
    spec = dict(catalog=catalog, target=2, config=dict(steps=1, gumbel_noise=False),
                forward_factory=f"{__name__}:_rco_forward")
    pins = dict(catalog=catalog)
    flags = []
    if source in ("spec", "inline", "conflict"):
        spec["plan"] = pins["plan"] = plan
        spec["caps"] = caps if source == "spec" else limits
        if source == "spec":
            pins["caps"] = caps
    else:
        flags = ["--plan", "plan", "--plan-sha256", plan["sha256"]]
        pins["plan"] = dict(path="plan", sha256=plan["sha256"])
    if source in ("files", "hash", "partial", "conflict"):
        flags += ["--caps", "caps", "--caps-sha256", "0"*64 if source == "hash" else caps["sha256"]]
        pins["caps"] = dict(path="caps", sha256=caps["sha256"])
        if source == "partial":
            flags = flags[:-2]
    elif source in ("flags", "over"):
        flags += ["--wire-cap-bytes", "3", "--resident-cap-bytes", "7", "--placement-cap-bytes",
                  "10" if source == "over" else "11", "--latency-cap-ticks", "4", "--ticks-per-ms", "8"]
    put("spec", spec)
    out = tmp_path / "result"
    argv = ["rco", str(tmp_path / "spec"), str(out), *flags]
    errors = dict(over="exceeds PACT caps", hash="SHA-256 mismatch", partial="must occur together",
                  conflict="duplicate caps")
    if source in errors:
        with pytest.raises(SystemExit) as error:
            campaign_main(argv)
        assert error.value.code == 2 and errors[source] in capsys.readouterr().err
        assert not out.exists()
        return
    campaign_main(argv)
    receipt = campaign_json((out / "rco_receipt.json").read_bytes())
    assert receipt["repricing_verified"] is True
    assert receipt["plan_scope_digest"] == receipt["catalog_scope_digest"] == "scope"
    assert (receipt["plan_ticks_per_ms"], receipt["plan_loss_scale"], receipt["plan_sha256"]) == (8, 3, plan["sha256"])
    assert receipt["pins"] == pins and receipt["plan_caps"] == limits
    assert receipt["repriced_totals"] == dict(wire=3, loss=7, resident_by_rank=[7],
                                               placement_by_rank=[11], workload_ticks=4)


@pytest.mark.parametrize("flag", ["--plan", "--plan-sha256", "--caps", "--caps-sha256", "--wire-cap-bytes",
                                  "--resident-cap-bytes", "--placement-cap-bytes", "--latency-cap-ticks", "--ticks-per-ms"])
def test_rco_flags_are_stage_specific(tmp_path, capsys, flag):
    with pytest.raises(SystemExit) as error:
        campaign_main(["solve", str(tmp_path / "spec"), str(tmp_path / "out"), flag, "1"])
    assert error.value.code == 2 and flag in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--pl", "--wire-cap"])
def test_rco_refuses_abbreviations(tmp_path, capsys, flag):
    with pytest.raises(SystemExit) as error:
        campaign_main(["rco", str(tmp_path / "spec"), str(tmp_path / "out"), flag, "1"])
    assert error.value.code == 2 and f"unrecognized arguments: {flag}" in capsys.readouterr().err


@pytest.mark.parametrize("state", ["empty", "full", "dangling"])
def test_rco_refuses_existing_output_before_factory(tmp_path, put, monkeypatch, capsys, state):
    factory = Mock(side_effect=_rco_forward)
    monkeypatch.setattr(sys.modules[__name__], "_rco_forward", factory)
    catalog = put("catalog", dict(groups=["a"], candidate_formats=["left", "right"], costs=[[1, 3]]))
    put("spec", dict(catalog=catalog, target=2, config=dict(steps=1), forward_factory=f"{__name__}:_rco_forward"))
    out = tmp_path / "out"
    if state == "dangling":
        out.symlink_to(tmp_path / "missing")
    else:
        out.mkdir()
        if state == "full":
            (out / "keep").write_text("keep")
    with pytest.raises(SystemExit) as error:
        campaign_main(["rco", str(tmp_path / "spec"), str(out)])
    assert error.value.code == 2 and f"output exists at {out}" in capsys.readouterr().err
    factory.assert_not_called()


def test_rco_caps_must_use_the_plan_tick_scale(tmp_path, put, monkeypatch, capsys):
    from dataclasses import asdict
    from prismaquant.pact_v2_binder import _bind_case, WorkloadCaps
    from tests.pact_v2_fixtures import D, historical_frontier_inputs, pin

    inputs = historical_frontier_inputs(tmp_path)
    schedule = json.loads(inputs["schedule"].path.read_bytes())
    for option, ms in zip(schedule["blocks"][0], ("0.09", "0.07")):
        option["phase_ms"][D] = ms
    inputs["schedule"] = pin(tmp_path, "timed", schedule)

    def bind(ms):
        return _bind_case(**dict(inputs, caps=WorkloadCaps(100, None, None, ms))).binding.problem

    a, b = bind("0.05"), bind("0.0500000000001")
    assert a.plan.scope_digest == b.plan.scope_digest
    assert (a.ticks_per_ms, b.ticks_per_ms) == (1_000_000, 10_000_000_000_000)
    plan = a.plan
    options = plan.blocks[0]
    priced = put("plan", dict(schema="prismaquant.pact_priced_plan.v1", ticks_per_ms=a.ticks_per_ms,
        loss_scale=a.loss_scale, scope_digest=plan.scope_digest, phase_weights=[[1, 1]], tuple_extensions=0,
        blocks=[[dict(asdict(o), needs=list(o.needs)) for o in options]], edges=[], placement=asdict(plan.placement),
        fixed_ids=[], first_use=list(plan.first_use.items()), fixed_wire=0, fixed_resident=[0],
        checkpoint_ticks=[[list(k), v] for k, v in plan.checkpoint_ticks.items()]))
    catalog = put("catalog", dict(scope_digest=plan.scope_digest, groups=["x"], costs=[[1, 0]],
                                  candidate_formats=[o.assignment[0][1] for o in options]))
    spec = dict(plan=priced, catalog=catalog, target=0.5, config=dict(steps=1), forward_factory=f"{__name__}:_rco_forward")
    factory = Mock(side_effect=_rco_forward)
    monkeypatch.setattr(sys.modules[__name__], "_rco_forward", factory)
    out = tmp_path / "out"

    def run(name, **changes):
        put(name, spec | changes)
        return ["rco", str(tmp_path / name), str(out)]

    wrong = dict(asdict(b.caps), ticks_per_ms=b.ticks_per_ms)
    flags = ["--wire-cap-bytes", "100", "--latency-cap-ticks", str(b.caps.latency), "--ticks-per-ms", str(b.ticks_per_ms)]
    for args in (run("pinned", caps=put("caps", wrong)), run("inline", caps=wrong), run("flags") + flags):
        with pytest.raises(SystemExit) as error:
            campaign_main(args)
        assert error.value.code == 2 and "caps ticks_per_ms" in capsys.readouterr().err
        assert not out.exists()
    factory.assert_not_called()
    right = dict(asdict(a.caps), ticks_per_ms=a.ticks_per_ms)
    with pytest.raises(SystemExit) as error:
        campaign_main(run("over", caps=right))
    assert error.value.code == 2 and "20000" in capsys.readouterr().err and not out.exists()
    campaign_main(run("exact", caps=dict(right, latency=70_000)))
    assert campaign_json((out / "rco_receipt.json").read_bytes())["repriced_totals"]["workload_ticks"] == 70_000


@contextmanager
def _watch_payloads(monkeypatch, paths):
    import hashlib

    markers = {p.name: p.read_bytes()[-64:] for p in paths}
    hashes, sha256, file_digest = [], hashlib.sha256, hashlib.file_digest

    class ObservedHash:
        def __init__(self, data=b"", **kwargs):
            self.inner = sha256(**kwargs)
            self.update(data)

        def update(self, data):
            raw = bytes(data)
            hashes.extend(name for name, marker in markers.items() if marker in raw)
            self.inner.update(data)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    with monkeypatch.context() as patch:
        patch.setattr(hashlib, "sha256", ObservedHash)
        patch.setattr(hashlib, "file_digest", lambda f, name, **kw:
                      file_digest(f, ObservedHash if name == "sha256" else name, **kw))
        yield hashes


def _head_reports(root, put, spec, plan, checkpoint, wires, unit, fmt):
    from dataclasses import asdict
    from prismaquant import pact_campaign
    from prismaquant.pact_campaign_package import MANIFEST
    from prismaquant.pact_campaign_report import report_campaign
    from prismaquant.pact_checkpoint_files import alphabet_inventory, authenticated_tables
    from prismaquant.pact_v2_binder import BlockOption, OperatorUse
    from tests.pact_v2_fixtures import D, P, census_row, one_block, price

    manifest = campaign_json((checkpoint / MANIFEST).read_bytes())
    info = manifest["modules"][plan["runtime_modules"][unit]]
    tables = authenticated_tables(checkpoint, manifest)
    stock, fixed, key = "stock/fixed", "model.embed_tokens.weight", f"{fmt}/{unit}"
    floor, resident = 17_000_000_000, 1_700_000_000
    receipt = receipt_fixture(root)
    scope = receipt["scope"]
    scope.update(profile_sha256=spec["plan_inputs"]["sha256"], tessera_e4m3_decode_once="0",
                 operators={stock: op_row("stock", fixed, [fixed], [1024]), key: op_row(BF, unit, [unit], [1024])})
    digest = ComminglingScope.parse(scope).digest()
    records = [census_row(0, "fixed", floor, [(stock, fixed, "weight")]),
               census_row(0, key, resident, [(key, unit, "weight")])]
    receipt.update(inventory_basis="resident_tensors",
                   resident_inventory=[dict(row, evidence="resident_tensors") for row in records],
                   checkpoint_rows=[dict(phase=p, active_set=[BF], price=price(0)) for p in scope["phases"]])
    receipt["evidence"]["resident_tensors"] = put("census.json", dict(
        scope_sha256=digest, modules={k: row["modules"] for k, row in scope["operators"].items()},
        backings=[{k: v for k, v in row.items() if k != "evidence"} for row in records]))
    option = BlockOption({unit: fmt}, 0, info["container_bytes"], {D: 1, P: 1}, (OperatorUse(key, unit, (unit,)),),
                         (resident,), (0,), (0,))
    schedule = put("schedule.json", asdict(one_block(root, receipt, option, fixed_resident=(floor,)).schedule))
    b2 = {unit: {fmt: dict(b2=0, wire_sha256=wires[fmt][unit]["blob_sha256"])}}
    inputs = dict(scope=put("scope.json", scope), receipt=put("receipt.json", receipt),
                  sensitivity=[put("b2.json", dict(per_unit=b2))], plan_inputs=spec["plan_inputs"],
                  topology=spec["topology"], image=spec["image"], catalog=spec["catalog"])
    frames = {key: dict(container_bytes=info["container_bytes"], roles_sha256=codec.sha256(info["roles"]), operative_scales=None)}
    prices = put("prices.json", dict(inputs=inputs, input_directory=str(root), scope_digest=digest, schedule=schedule,
                 members={unit: [unit]}, quantizable_params=plan["quantizable_params"], fixed_frames={}, frames=frames,
                 stock=[(stock, fixed)], shared_bf16_bytes=4, uniform_endpoints={}, cell_launch_agreement={},
                 decode_once="0", **alphabet_inventory(tables, {key: list(tables)})))
    case = dict(workload=dict(unit="step", denominator=1, phases=[[1, 1]], decode_only=True),
                caps=dict(wire=None, resident=None, placement=None, latency_ms=None), objective="workload_ms")
    pact_campaign.solve_campaign(dict(scope=inputs["scope"], receipt=inputs["receipt"], schedule=schedule,
                                      cases={"full": case}, goal="frontier", limits={}), root, root, schedule_base=root)
    name = "stage3_frontier_summary.json"
    report_campaign(dict(prices=prices, solved=file_pin(root / name, base=root), track="blackwell",
                         summary_schema="fixture"), root, root / "report")
    # All three editions have the same one-choice BF16 menu.
    refs = dict(prices=prices, summary=file_pin(root / "report" / name, base=root), case="full")
    return dict.fromkeys(("blackwell", "a16", "fp8"), refs)


def test_offloaded_stage1_wire_exports_packages_and_verifies(tmp_path, monkeypatch, put, capfd):
    """Four CPU threads and 2 GiB. Run the installed exporter with a real Stage 1 wire."""
    from prismaquant import pact_campaign_offload as offload
    from prismaquant.pact_campaign_package import verify_revision_trees

    monkeypatch.setattr("prismaquant.pact_campaign.require_spark_host", lambda: None)
    fmt, unit = BF + "_R1024", "lm_head"
    spec = cached_head_input(tmp_path, monkeypatch, arch="Lfm2MoeForCausalLM", model_type="lfm2_moe",
                             image=LFM_IMAGE, formats=(fmt,), offload=True)
    spec["assignment"] = put("pick", {unit: fmt})
    plan, wires = read_pin(tmp_path, spec["plan_inputs"]), read_pin(tmp_path, spec["catalog"])["catalog"]
    wire = Path(wires[fmt][unit]["rel_path"])
    sources = [*Path(plan["model"]).glob("*.safetensors"), wire]
    prepared, body, out, view, served = (tmp_path / n for n in ("prepared", "body", "out", "view", "served"))
    body.mkdir()
    served.mkdir()
    export_plan(spec, tmp_path, out)
    with _watch_payloads(monkeypatch, sources) as hashes:
        body_source(spec, tmp_path, prepared)
        spec.update(shared_proof=file_pin(prepared / "shared_proof.json"), checkpoint_mounts=file_pin(prepared / "mounts.json"),
                    body_source=str(body))
        body_view(spec, tmp_path, body)
        run = subprocess.run

        def export(cmd, **kw):
            assert not hashes
            cache = campaign_json(Path(cmd[cmd.index("--cached-units") + 1]).read_bytes())["source"]
            assert "file_digest" not in cache and cache["files"] == read_pin(tmp_path, spec["shared_proof"])["files"]
            return run(cmd, **kw)

        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", export)
            offload.export_arm(spec, tmp_path, out)
        for path in sources:
            file_sha256hex(path)
            assert path.name in hashes

    checkpoint, pin = out / "checkpoint", file_pin(out / "export_binding.json")
    binding = read_pin(tmp_path, pin)
    shards = [checkpoint / name for name in binding["files"]]
    assert binding["files"] == {p.name: file_sha256hex(p) for p in shards}
    assert binding["file_sizes"] == {p.name: p.stat().st_size for p in shards}
    with _watch_payloads(monkeypatch, [*sources, *shards]) as hashes:
        arm_view(spec | dict(body=str(checkpoint), export_binding=pin), tmp_path, view)
        for name, entry in campaign_json((view / "mounts.json").read_bytes()).items():
            assert entry["read_only"]
            os.link(view / entry["source"], served / name)
        with monkeypatch.context() as patch:
            patch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
            bind_export(served, plan, binding)
            table = served / "rows.safetensors"
            table.rename(view / table.name)
            table.write_bytes((view / table.name).read_bytes())
            with pytest.raises(ValueError, match="mount"):
                bind_export(served, plan, binding)
        assert not hashes

    for name in ("config.json", offload.INDEX, "tessera_serving_manifest.json"):
        path = checkpoint / name
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="configuration|SHA-256"):
            bind_export(checkpoint, plan, binding, composed=False)
        path.write_bytes(original)

    variants = _head_reports(tmp_path, put, spec, plan, checkpoint, wires, unit, fmt)
    tokenizer = dict(version="1.0", added_tokens=[], model=dict(
        type="WordLevel", vocab={"[UNK]": 0, "test": 1}, unk_token="[UNK]"))
    assets = {"tokenizer.json": put("tokenizer.json", tokenizer),
              "chat_template.jinja": write(tmp_path, "chat_template.jinja", b"{{ messages[0].content }}"),
              "tokenizer_config.json": put("tokenizer_config.json", dict(tokenizer_class="TokenizersBackend"))}
    package = dict(variants=variants, exports=[dict(checkpoint=str(checkpoint), binding=pin)],
                   assets=assets, flagship="blackwell-min", optional_resident_bytes=dict(vision=None, mtp=None))

    def package_arm(name):
        campaign_main(["package", str(tmp_path / put(name + ".json", package)["path"]), str(tmp_path / name)])
        return tmp_path / name

    root = package_arm("hf")
    verify_revision_trees(root, spec=tmp_path / "hf.json")
    for i, path in enumerate(shards):
        with _flipped_byte(path), pytest.raises(SystemExit) as refused:
            package_arm(f"damaged-{i}")
        assert "file identity differs" in str(refused.value.__context__) and not (tmp_path / f"damaged-{i}").exists()
    published = list((root / "main").glob("*.safetensors"))
    assert len(published) >= 3
    for path in published:
        with _flipped_byte(path), pytest.raises(ValueError, match="file identity differs"):
            verify_revision_trees(root)
    verify_revision_trees(root)

    broken = tmp_path / "broken"
    export_plan(spec, tmp_path, broken)
    alias = tmp_path / "alias"
    alias.symlink_to(broken, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        offload.export_arm(spec, tmp_path, alias)
    with _flipped_byte(wire):
        _assert_exporter_rejects_changed_wire(spec, tmp_path, broken, capfd)


@contextmanager
def _flipped_byte(path):
    mode, raw = path.stat().st_mode, path.read_bytes()
    path.chmod(0o644)
    try:
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        yield
    finally:
        path.write_bytes(raw)
        path.chmod(mode)


def test_native_teacher_binds_offloaded_rows_without_a_second_hash(tmp_path, monkeypatch, put):
    """One CPU and 2 GiB. The loader still verifies content on its own descriptors."""
    from prismaquant import pact_campaign_offload as offload, pact_campaign_probe as probe, streaming_model

    raw, replica = tmp_path / "raw", tmp_path / "prepared"
    config = put("raw/config.json", dict(
        model_type="qwen4_exp_text", architectures=["Qwen4ExpForCausalLM"], vocab_size=32, hidden_size=16,
        num_hidden_layers=2, hc_count=2, hc_lowrank=4, moe_intermediate_size=16, shared_expert_intermediate_size=16,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, linear_conv_kernel_dim=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2, num_experts=2, num_experts_per_tok=1,
        layer_types=["linear_attention", "full_attention"], indexer_n_heads=2, indexer_kv_heads=1,
        indexer_head_dim=8, indexer_budget=4, indexer_compress_ratio=2, ple_layer_ids=[1], ngram_size=2,
        heads_per_ngram=2, ngram_vocab_size_base=11, make_ngram_vocab_size_divisible_by=2, eos_token_id=2,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 2])))
    cfg = streaming_model.load_streaming_auto_config(str(raw), str(raw), local_files_only=True, trust_remote_code=False)
    meta = streaming_model.build_streaming_skeleton(cfg, multimodal=False, attn_implementation="eager")
    weights = {k: torch.ones(v.shape, dtype=torch.bfloat16) for k, v in meta.state_dict().items()}
    key, = (k for k in weights if k.endswith("ngram_embedding.weight"))
    weights[key] = torch.arange(weights[key].numel()).reshape_as(weights[key]).bfloat16()
    save_file(weights, raw / "model.safetensors")
    put("raw/" + offload.INDEX, dict(weight_map=dict.fromkeys(weights, "model.safetensors")))
    patterns = ["ngram_embedding"]
    refs = offload.prepare_table_shards(raw, replica, file_backed_tables=patterns)["disk_offload"]
    mapping, files = shared_files(refs, replica, {key: dict(shape=list(weights[key].shape))})
    rows = replica / mapping[key]
    shared = dict(files=files, weight_map=mapping, payload_bytes=weights[key].nbytes,
                  row_binding=read_pin(replica, refs["row_binding"]))
    plan = dict(model=str(replica), tensor_parallel=1, shared_files=shared, file_backed_tables=patterns,
                config_sha256=config["sha256"], index_sha256=file_sha256hex(replica / offload.INDEX))
    spec = dict(source_digest_cache=str(tmp_path / "cache"),
                source_files=put("pins", {p.name: file_sha256hex(p) for p in replica.glob("*.safetensors")}))
    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    bind, checked = offload.bind_shared_view, []

    def observe(shared, checkpoint, active, **kwargs):
        with _watch_payloads(monkeypatch, [rows]) as hashes:
            bind(shared, checkpoint, active, **kwargs)
            assert not hashes
        checked.append(checkpoint)

    with _watch_payloads(monkeypatch, [rows]) as hashes:
        assert file_sha256hex(rows) == files[rows.name]["sha256"] and hashes == [rows.name]
    monkeypatch.setattr(offload, "bind_shared_view", observe)

    def check(label, *, reserve_bytes=0):
        assert reserve_bytes <= 2 << 30, label

    def load():
        return probe.native_teacher(plan, spec, tmp_path, tmp_path, device="cpu", reload=True, resource_check=check)

    model, _, _ = load()
    table = model.get_submodule(key.removesuffix(".weight"))
    try:
        assert checked == [replica] and set(table.tensor_names) == {key}
        assert torch.equal(table(torch.tensor([0, 1])), weights[key][:2])
    finally:
        table.close()
    with monkeypatch.context() as patch:
        patch.setattr(os, "statvfs", lambda p: SimpleNamespace(f_flag=0 if p == rows else os.ST_RDONLY))
        with pytest.raises(ValueError, match="read-only"):
            load()
    with monkeypatch.context() as patch:
        patch.setitem(files[rows.name], "sha256", "a" * 64)
        with pytest.raises(ValueError, match="replica shard pins"):
            load()
    with _flipped_byte(replica / "row-binding.json"), pytest.raises(ValueError):
        load()
    data = rows.read_bytes()
    rows.chmod(0o644)
    for bad in (data[:-1], bytes(8) + data[8:]):
        rows.write_bytes(bad)
        with pytest.raises(ValueError, match="size|header|span"):
            bind(shared, replica, mapping, replica_binding=shared["row_binding"])
        with pytest.raises((ValueError, OSError)):
            load()
    rows.write_bytes(data)
    rows.rename(tmp_path / "moved")
    rows.symlink_to(tmp_path / "moved")
    with pytest.raises((OSError, ValueError)):
        load()


def test_internal_offload_rejects_a_changed_table_layout(tmp_path, monkeypatch):
    """One CPU and less than 1 MiB of tensor data."""
    from prismaquant import pact_campaign_offload as offload

    root, body, view = (tmp_path / name for name in ("model", "body", "view"))
    root.mkdir()
    table, weight = root / "table.safetensors", root / "body.safetensors"
    save_file({"table": torch.ones(2, 4, dtype=torch.bfloat16)}, table)
    save_file({"weight": torch.arange(4)}, weight)
    config = write(root, "config.json", b"{}")
    index = write(root, offload.INDEX, codec.encoded(dict(weight_map=dict(weight=weight.name, table=table.name))))
    files = {p.name: file_sha256hex(p) for p in (table, weight)}
    shared = dict(files={table.name: dict(source=str(table), sha256=file_sha256hex(table))},
                  weight_map=dict(table=table.name), payload_bytes=16)
    plan = dict(model=str(root), config_sha256=config["sha256"], index_sha256=index["sha256"],
                fixed_source_bytes=dict(weight=32, table=16), shared_files=shared, tensor_parallel=1)
    spec = dict(plan_inputs=write(tmp_path, "plan", codec.encoded(plan)),
                source_files=write(tmp_path, "files", codec.encoded(files)))
    from prismaquant import pact_campaign_io as io
    sizes = {p.name: p.stat().st_size for p in (table, weight)}
    for i, bad in enumerate((sizes, files | {table.name: True}, files | {table.name: sizes[table.name]})):
        with pytest.raises(ValueError, match="SHA-256 shard digests"):
            body_source(spec | dict(source_files=write(tmp_path, f"bad-{i}", codec.encoded(bad))), tmp_path, body)
    pin = dict(path=weight.name, size=sizes[weight.name])
    assert torch.equal(io.read_tensors(root, pin, allow_size_only=True)["weight"], torch.arange(4))
    with pytest.raises(ValueError, match="names no SHA-256"):
        io.pinned_bytes(root, pin)
    body_source(spec, tmp_path, body)
    spec.update(checkpoint_mounts=file_pin(body / "mounts.json"), shared_proof=file_pin(body / "shared_proof.json"))
    view.mkdir()
    body_view(spec, tmp_path, view)
    assert (view / weight.name).samefile(weight)
    request = spec | dict(body=str(view), body_index=file_pin(view / offload.INDEX, base=view))
    arm_view(request, tmp_path, tmp_path / "arm")
    assert campaign_json((tmp_path / "arm" / offload.INDEX).read_bytes())["metadata"] == {"total_size": 48}
    save_file({"table": torch.ones(4, 2, dtype=torch.bfloat16)}, table)
    with pytest.raises(ValueError, match="shared table layout"):
        arm_view(request, tmp_path, tmp_path / "changed")


def test_internal_shard_layout_fences_shape_offsets_roster_and_generation(tmp_path, monkeypatch):
    """One CPU, one sparse file and less than 1 MiB of resident fixture data."""
    from prismaquant import pact_campaign_offload as offload

    path = tmp_path / "model.safetensors"
    mapping = dict(x=path.name, y=path.name)
    x = dict(dtype="U8", shape=[4], data_offsets=[0, 4])
    y = dict(x, data_offsets=[4, 8])

    def shard(header, size):
        raw = codec.encoded(header)
        with path.open("wb") as stream:
            stream.write(struct.pack("<Q", len(raw)) + raw)
            stream.truncate(stream.tell() + size)

    large = 3 << 30
    shard(dict(x=dict(x, shape=[large], data_offsets=[0, large])), large)
    monkeypatch.setattr(offload, "file_range_sha256hex", lambda *args: pytest.fail("hashed 3 GiB"))
    assert offload._tensor_layout(tmp_path, dict(x=path.name), ["x"]) == {"x": ["U8", [large], large]}
    for header, size in ((dict(x=x, y=y), 7), (dict(x=x, y=y), 9), (dict(x=x), 4),
                         (dict(x=x, y=y, z=dict(x, shape=[0], data_offsets=[8, 8])), 8),
                         (dict(x=x, y=dict(y, dtype="U16")), 8), (dict(x=x, y=dict(y, shape=[5])), 8),
                         (dict(x=x, y=dict(y, data_offsets=[3, 7])), 8),
                         (dict(x=x, y=dict(y, data_offsets=[5, 9])), 9)):
        shard(header, size)
        with pytest.raises(ValueError):
            offload._tensor_layout(tmp_path, mapping, ["x"])
    shard(dict(x=x, y=y), 8)
    with pytest.raises(ValueError, match="size"):
        offload._tensor_layout(tmp_path, mapping, ["x"], {path.name: path.stat().st_size + 1})
    alias = tmp_path / "alias"
    alias.symlink_to(path)
    with pytest.raises((ValueError, OSError)):
        offload._tensor_layout(tmp_path, dict(x=alias.name, y=alias.name), ["x"])
    read = offload.read_descriptor_header

    def replace(*args, **kwargs):
        result = read(*args, **kwargs)
        path.rename(tmp_path / "old")
        shard(dict(x=x, y=y), 8)
        return result

    monkeypatch.setattr(offload, "read_descriptor_header", replace)
    with pytest.raises(ValueError, match="changed during read"):
        offload._tensor_layout(tmp_path, mapping, ["x"])


@pytest.mark.parametrize("copy", [False, True])
def test_internal_pin_and_wire_publication_fence_size_and_generation(tmp_path, monkeypatch, copy):
    """One CPU and under 1 MiB."""
    import errno
    from prismaquant import io_engine
    from prismaquant import pact_campaign_io as io, pact_campaign_offload as offload
    from prismaquant.digests import bytes_sha256hex

    source, target = tmp_path / "wire", tmp_path / "cache"
    raw = b"wire-data"
    source.write_bytes(raw)
    digest = bytes_sha256hex(raw)
    pin = dict(path=source.name, size=len(raw))
    row = dict(identity=dict(unit="x"), rel_path=str(source), blob_bytes=len(raw),
               blob_sha256=digest, source_wire_sha256=digest)
    with monkeypatch.context() as patch:
        def no_digest(*args):
            pytest.fail("hashed a wire payload")
        patch.setattr(io, "file_digest_sha256hex", no_digest)
        patch.setattr(io, "bytes_sha256hex", no_digest)
        patch.setattr(io_engine.DigestVerifyPool, "verify", no_digest)
        if copy:
            link, transfer = os.link, offload._kernel_copy
            def copy_and_link(*args):
                transfer(*args)
                link(source, tmp_path / "concurrent-link")
            patch.setattr(offload, "_kernel_copy", copy_and_link)
            patch.setattr(os, "link", Mock(side_effect=OSError(errno.EXDEV, "cross-device")))
        assert io.pinned_bytes(tmp_path, pin, allow_size_only=True) == raw
        units, paths = offload._stage_cached_units(target, [(None, {"fmt": {"x": row}}, {"x": "fmt"})],
                                                   verify_digests=False)
        assert paths == [target / units["x"]["file"]] and paths[0].read_bytes() == raw
        assert units["x"]["blob_sha256"] == digest and paths[0].samefile(source) != copy
        with pytest.raises(ValueError, match="size or digest"):
            io.publish_wire(paths[0], len(raw), digest, lambda p: p.write_bytes(raw[:-1]), verify_digests=False)
        assert paths[0].read_bytes() == raw
        with pytest.raises(ValueError, match="size"):
            io.verify_pin(tmp_path, dict(pin, size=len(raw) + 1))
        alias = tmp_path / "alias"
        alias.symlink_to(source)
        with pytest.raises(ValueError, match="symlink"):
            io.pinned_bytes(tmp_path, dict(pin, path=alias.name), allow_size_only=True)
        with pytest.raises(ValueError, match="symlink"):
            io.publish_wire(alias, len(raw), digest, lambda p: p.write_bytes(raw), verify_digests=False)
        with pytest.raises(ValueError, match="changed during read"):
            with io._internal_pin(tmp_path, pin) as (_, handle, _):
                assert handle.read(1) == b"w"
                source.rename(tmp_path / "old")
                source.write_bytes(raw)
    signed = dict(pin, sha256=digest)
    assert io.pinned_bytes(tmp_path, signed) == raw
    source.write_bytes(b"W" + raw[1:])
    for internal in (False, True):
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            io.pinned_bytes(tmp_path, signed, allow_size_only=internal)


def test_release_fixed_and_mtp_sources_refuse_one_changed_byte(tmp_path):
    """One CPU and under 1 MiB."""
    from prismaquant import pact_campaign_offload as offload
    from prismaquant.pact_campaign_plan import require_merged_partition
    from prismaquant.digests import bytes_sha256hex

    model, update = tmp_path / "model", tmp_path / "update"
    key = "mtp.a.weight"
    for root in (model, update):
        config = write(root, "config.json", b'{"architectures":[]}')
        save_file({key: torch.arange(4, dtype=torch.uint8)}, root / "model.safetensors")
    path = model / "model.safetensors"
    plan = dict(model=str(model), fixed_source_bytes={key: 4}, config_sha256=config["sha256"], index_sha256=None)
    files = {path.name: file_sha256hex(path)}
    identities, _ = offload.authenticated_fixed_source(plan, files)
    assert identities == {key: ["U8", [4], bytes_sha256hex(bytes(range(4)))]}
    override = dict(directory="update", files=files, revision="a")
    assert offload.mtp_source_identities(plan, tmp_path, override, files, identities)[1] == identities
    part = dict(index=0, path="part", output_sha256=files)
    name = "part-00000-" + path.name
    require_merged_partition(dict(export_identity={}, merged_from=[part]), {name: files[path.name]}, require_digests=True)
    sizes = {path.name: path.stat().st_size}
    manifest = dict(export_identity=dict(options=dict(verify_digests=False)),
                    merged_from=[dict(index=0, path="part", output_sizes=sizes)])
    with pytest.raises(ValueError, match="digest-sealed"):
        require_merged_partition(manifest, {name: sizes[path.name]}, require_digests=True)
    for root in (model, update):
        data = bytearray((root / path.name).read_bytes())
        data[-1] ^= 1
        (root / path.name).write_bytes(data)
    from prismaquant.pact_checkpoint_files import require_fixed_source_identity
    with pytest.raises(ValueError, match="content differs"):
        require_fixed_source_identity(identities, offload.passthrough_identity(model, {key: path.name}, [key]))
    with pytest.raises(ValueError, match="file identity differs"):
        offload.mtp_source_identities(plan, tmp_path, override, files, identities)
    with pytest.raises(ValueError, match="source identity differs"):
        offload.authenticated_fixed_source(plan, files)
    with pytest.raises(ValueError, match="source identity differs"):
        offload.authenticated_fixed_source(plan, sizes)
    with pytest.raises(ValueError, match="shard digests"):
        require_merged_partition(dict(export_identity={}, merged_from=[part]), {name: file_sha256hex(path)}, require_digests=True)


def test_swiglu_gate_bias_source_clamp_and_a8_upgrade(monkeypatch):
    from prismaquant import pact_campaign_probe as probe
    from prismaquant.format_registry import get_format

    monkeypatch.setattr(probe, "STAGE1_TILE_ELEMENTS", 2)
    # Only the first input is quantized. Its first gate hits the upper limit.
    x = torch.nn.functional.pad(torch.tensor([[1., .19, .6234], [.25, 1., .4321]]), (0, 13))
    w = torch.nn.functional.pad(torch.tensor([[1., -4., .75], [.5, .25, -.5]]), (0, 13))
    rendered = w - .125
    gate, up, down = "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
    window = [((n,), x, (matrix,), torch.ones(1, 2, 2)) for n, matrix in
              ((gate, w), (up, torch.eye(2, 16)), (down, torch.eye(2)))]
    fmt = FP4 + "_R512@e2m1_group16_ue4m3_dynamic_t2"
    key = gate, fmt
    dense = {gate: SimpleNamespace(bias=torch.tensor([.2, -.1])), up: SimpleNamespace(bias=torch.tensor([-.3, .4]))}
    part = probe.measure_b2(torch.zeros(1, 2), dense, {key: rendered}, {gate: [fmt]}, {}, 1, windows=[window],
                            swiglu={gate: probe._SwiGLU(up, down, .8)}, decode_always_a16=True,
                            completion_mask=torch.tensor([[False, True]]), shard=range(1), identity="joint")
    def product(rows, weight):
        g = (rows @ weight.T + dense[gate].bias).clamp(max=.8)
        return torch.nn.functional.silu(g) * (x[:, :2] + dense[up].bias).clamp(-.8, .8)
    for table, activation in (("total", fmt), ("a16", None), ("a8", "FP8_E4M3")):
        rows = x.clone()
        if activation:
            rows[:1] = get_format(activation).activation_quantize_dequantize(x[:1])
        change = product(rows, rendered) - product(x, w)
        assert part.terms[table][key][0][1] == pytest.approx(float(change.sum().double().square() / 2), rel=2e-6)
