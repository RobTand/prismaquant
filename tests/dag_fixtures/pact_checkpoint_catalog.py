"""Extracted fixtures from tests/test_pact_checkpoint_catalog.py (auto-split to avoid test-to-test imports)."""

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file
from tessera.fused_frame import pack_fused
from prismaquant.commingling_receipt import ComminglingScope
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.model_profiles import profile_from_config
from prismaquant.pact_campaign_io import campaign_json, read_pin, write
from prismaquant.pact_campaign_report import file_ref
from tests.pact_v2_fixtures import BF, FP4, FP8, P, QWEN4_IMAGE, op_row


FORMATS = (FP4 + "_R896", FP8 + "_R1024", BF + "_R1024")


def _json(path):
    return campaign_json(path.read_bytes())


def _minor9_export(root, swap=False):
    from tessera.shared_alphabet import SIDECAR_NAME, checkpoint_sidecar
    from tests.pact_shared_fixtures import shared_unit

    full, stored, key, table = shared_unit(FORMATS[2])
    cached = bytes_sha256hex(full)
    if swap:
        _, other, other_key, _ = shared_unit(FORMATS[2], "swap")
        assert key == other_key and len(stored) == len(other) and stored != other
        stored = other
    frame = pack_fused([("weight", 32, stored)])
    save_file({"proj.wire_bytes": np.frombuffer(frame, np.uint8)}, root / "model.safetensors")
    raw, record = checkpoint_sidecar({key: table})
    (root / SIDECAR_NAME).write_bytes(raw)
    role = dict(tensor="proj.weight", role="weight", rows=32, cols=256, q256=1024,
                blob_bytes=len(stored), cached_blob_sha256=cached)
    manifest = dict(modules=dict(proj=dict(family="TESSERA_BF16", roles=[role], container_bytes=len(frame))),
                    shared_alphabets=record, totals=dict(shared_alphabet_bytes=len(raw), on_disk_bytes=len(frame)+len(raw)))
    pin = dict(stored_blob_bytes=len(stored), stored_blob_sha256=bytes_sha256hex(stored), shared_alphabet_sha256=key)
    return manifest, dict(shared_alphabets=record, stored_blobs={cached: pin})


def _minor9_prices(root, degree, *, swap=False, legacy=False):
    """One CPU worker, two 32 by 256 units and at most two simulated ranks. Budget 1 GiB."""
    from safetensors.torch import save
    from prismaquant.pact_campaign_plan import deployed
    from prismaquant.pact_campaign_prices import assemble_prices
    from prismaquant.pact_campaign_receipt import assemble_stage2
    from prismaquant.pact_checkpoint_files import wire_census
    from prismaquant.tessera_runtime_contract import installed_runtime_snapshot
    from tests.pact_shared_fixtures import shared_unit
    from tests.pact_v2_fixtures import BF16_LAUNCH, QWEN4_ARCH, QWEN4_CODE

    def put(name, doc):
        return write(root, name, codec.encoded(doc))

    fmt = FORMATS[2]
    full, stored, key, _ = shared_unit(fmt)
    cached = bytes_sha256hex(full)
    topo = put("topology", dict(blocks=[dict(module="proj", members=["proj"], group_name="proj", layer_index=0,
        operator_suffix="proj", input_alias="input", candidate_formats=[[fmt, fmt]])], edges=[], fixed_wire_manifest={}))
    rows = 32 // degree
    plan = dict(tensor_parallel=degree, topology_sha256=topo["sha256"], stacks={}, fixed_members={}, expert_units={},
                architectures=[QWEN4_ARCH], source_keys=dict(proj="proj.weight"), producer_modules=dict(proj="proj"),
                rank_shapes=dict(proj=[rows, 256]))
    plan["runtime_modules"] = dict(proj=profile_from_config(plan).to_vllm_internal_name("proj"))
    plan_ref = put("plan", plan)
    row = dict(blob_sha256=cached, source_wire_sha256=cached, blob_bytes=len(full), shared_alphabet_sha256=key,
               stored_blob_sha256=bytes_sha256hex(stored), stored_blob_bytes=len(stored))
    catalog = dict(plan_inputs=plan_ref, catalog={fmt: {"proj": row}})
    files = put("source", {"model.safetensors": "1"*64})
    fit = write(root, "fit", save({"input_ids": torch.tensor([[1, 2], [3, 4]])}))
    gate = write(root, "gate", save({"input_ids": torch.tensor([[5, 6], [7, 8]])}))
    snapshot = installed_runtime_snapshot()
    runtime = dict(**QWEN4_CODE, tp=degree, image_digest=QWEN4_IMAGE.split("@")[1], contract_sha256=snapshot.sha256,
                   packages={}, execution_mode="eager", flags={}, decode_once="0")
    measurement = dict(source_files_sha256=files["sha256"], plan_inputs_sha256=plan_ref["sha256"], split="fit",
                       ids_sha256=fit["sha256"], routing_sha256=None, phases={P: dict(windows=[0], context_length=2)}, reps=8)
    manifest, binding = _minor9_export(root, swap)
    modules, _ = deployed(plan, read_pin(root, topo), manifest)
    manifest_ref = put("manifest", manifest)
    frames = [dict(proj={"proj.wire_bytes": dict(bytes=100)}) for _ in range(degree)]
    binding.update(manifest_sha256=manifest_ref["sha256"], plan_inputs_sha256=plan_ref["sha256"],
                   source_files_sha256=files["sha256"], rank_frames=frames if degree > 1 else [])
    if legacy:
        del binding["stored_blobs"]
    arm = dict(manifest=manifest_ref, export_binding=put("export_binding.json", binding), census=[], trials=[])
    wires = wire_census(root, modules, manifest, binding)
    draw = dict(isolated=dict(proj=1), left={}, right={}, joined={}, whole=1)
    trials = [dict(phase=P, rep=i, order=["proj"], A=draw, B=draw) for i in range(8)]
    for rank in range(degree):
        prefix = f"rank{rank}/" if rank else ""
        label = f"{prefix}{fmt}/proj"
        op = op_row(BF, "proj", ["proj"], [1024], rank=rank) | dict(role_rows=[rows], columns=256,
            activation_contract="bf16_unquantized", quantizer="bf16_unquantized", launches={P: BF16_LAUNCH})
        launch = dict(kind="dense", state="served", reason=None, symbol=BF16_LAUNCH[0], decoder=BF16_LAUNCH[1],
            shape=f"M2:N{rows}:K256", platform="sm_121", contract="bf16_unquantized", policy="TESSERA_BF16:resident")
        backings = [dict(rank=rank, backing=m, byte_count=n, owners=[dict(operator=k, module=m, tensor="weight")])
                    for k, m, n in [(label, "proj", 100), (prefix+"stock", "norm", 8)]]
        census = dict(**wires, arm="body", rank=rank, placement=dict(layout="uniform"), runtime=runtime,
            operators={label: op}, backings=backings, native_extensions={"fixture.so": "a"*64}, fixed_modules=["norm"],
            resident_cuda_bytes=108, checkpoint_manifest_sha256=manifest_ref["sha256"], isolated_stream_prime_cycles=2000,
            measurement=measurement, launch_records={P: dict(proj=launch)})
        if not legacy:
            census["export_binding_sha256"] = arm["export_binding"]["sha256"]
        if degree > 1:
            census.update(rank_wire_bytes=dict(proj=100), rank_frames_sha256=codec.sha256(frames[rank]))
        arm["census"].append(put(f"c{rank}", census))
        arm["trials"].append(put(f"t{rank}", dict(census_sha256=arm["census"][-1]["sha256"], prime_cycles=2000,
                                                rows=trials, measurement=measurement)))
    common = dict(plan_inputs=plan_ref, topology=topo, image=QWEN4_IMAGE, catalog=put("catalog", catalog))
    request = dict(**common, arms=dict(body=arm), fit_ids=fit, gate_ids=gate, source_files=files,
                   scope=dict(checkpoint_kind="operator_fixture"))
    stage = root / "stage2"
    if swap:
        with pytest.raises(ValueError, match="stored_blobs"):
            assemble_stage2(request, root, root / "refused")
        # Seal the forged census and trials together. Give pricing the authentic Stage 1 evidence.
        row.update(binding["stored_blobs"][cached])
        request["catalog"] = put("forged", catalog)
    assemble_stage2(request, root, stage)
    receipt = _json(stage / "commingling_penalties.json")
    assert read_pin(stage, receipt["evidence"]["export/body"]) == binding
    if legacy:
        del receipt["evidence"]["export/body"]
    if swap:
        receipt["evidence"]["producer_catalog"] = write(stage, "authentic", (root / "catalog").read_bytes())
    b2 = put("b2", dict(plan_inputs_sha256=plan_ref["sha256"], weights_sha256="1"*64, routing_traces_sha256=None,
        fit_ids_sha256=fit["sha256"], total_seqs=2, k_probes=1, seed_base=42, seq_len=2, token_scope="fixture",
        gate_estimator="swiglu_finite_delta_v1", probe_distribution="fixture", temperature=1, components=["W", "A", "WA"],
        per_unit={"proj": {fmt: dict(b2=1, shape=[32, 256], wire_sha256=cached)}}))
    spec = dict(**common, scope=file_ref(stage / "scope.json"), receipt=put("stage2/receipt", receipt), sensitivity=[b2],
                runtime_contract=write(root, "contract", snapshot.raw), trial_evidence="trace")
    def qualify(*args, **kwargs):
        return dict(agreement=dict(agrees=True), problems=[], platform="sm_121")
    assemble_prices(spec, root, root / "prices", qualify, lambda info: None)
    if legacy:
        # A TP1 protocol can name a stored map even when the receipt lacks export evidence.
        _, other = _minor9_export(root, swap=True)
        evidence = receipt["evidence"]
        protocol = read_pin(stage, evidence["protocol"])
        protocol["arms"]["body"]["export_binding"] = put("swapped-binding", binding | other)
        evidence["protocol"] = write(stage, "swapped-protocol", codec.encoded(protocol))
        receipt["scope"]["protocol_sha256"] = evidence["protocol"]["sha256"]
        backings = read_pin(stage, evidence["resident_tensors"])
        backings["scope_sha256"] = ComminglingScope.parse(receipt["scope"]).digest()
        evidence["resident_tensors"] = write(stage, "swapped-backings", codec.encoded(backings))
        forged = dict(spec, scope=put("swapped-scope", receipt["scope"]), receipt=put("stage2/swapped", receipt))
        with pytest.raises(ValueError, match="census omits export binding"):
            assemble_prices(forged, root, root / "refused", qualify, lambda info: None)
    return spec, modules, census
