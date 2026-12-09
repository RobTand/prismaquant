import json
import pickle
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import torch

from prismaquant import allocator, digests, native_row_admission
from prismaquant.joint_aura import activation_identity, arithmetic_identity
from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry
from prismaquant.layer_config import LAYER_CONFIG_META_KEY
from prismaquant.measured_runtime_prices import CONTEXT_SCHEMA, SCHEMA, identity_sha256
from prismaquant.transient_charge_boundary import BOUNDARY_V1
import builtins
from prismaquant import aura_additivity_gate
from types import SimpleNamespace
from torch import nn
from transformers import AutoConfig
from prismaquant import export_structure, glm_source_derivative, model_walk, prefill_frontier, release_receipts, shape_runtime_prices, ship_gates, streaming_model
import hashlib
import importlib.util
from pathlib import Path
from prismaquant.joint_retained_window_plan import EXECUTION_SCHEMA, RetainedWindowBudget
import re
import pytest
from safetensors.torch import save_file
from prismaquant import day0_model_intake, gpu_guard, production_recache
from prismaquant import export_native_compressed as exporter
from prismaquant import tessera_plan_writer as writer
from prismaquant.production_weight_cache import ProductionWeightCache
from prismaquant import layer_config, select_validated_frontier as selector
from prismaquant.footprint import assignment_serialization_sha256
from prismaquant.layer_config import RESOLVED_ASSIGNMENT_SCHEMA
from frontier_receipt_fixtures import fixture_kl_receipt
from prismaquant import index_entropy
from contextlib import nullcontext
from tessera import image_metadata
from prismaquant import joint_aura_retained_budget_transition as transition, joint_cost_quantum as quantum, joint_cost_stage_a as stage_a, tessera_calibration_cache as calibration, tessera_campaign_identity as campaign_identity, tessera_hessian as hessian, tessera_joint_aura as aura, tessera_route_receipt as receipt
import sys
from tools import materialize_wikitext_corpus
from prismaquant import joint_cost_quantum
from functools import partial
from prismaquant.artifact_registry import ArtifactRecord, ArtifactRegistry
from prismaquant.pipeline import PipelineSpec, write_pipeline_spec
from prismaquant.prepriced_cost import _write_report
from prismaquant import sensitivity_probe


def _allocator_inputs(tmp_path, monkeypatch):
    unit, fmt, shape = "model.layers.0.self_attn.o_proj", "FP8_E4M3", [64, 64]
    spec = allocator.fr.get_format(fmt)
    source = {"config": {}, "weight_map": {"fixture.weight": "fixture.weight"},
              "shards": [{"path": "/fixture/fixture.weight", "size": 1, "sha256": "a" * 64}]}
    source_sha = identity_sha256(source)
    arithmetic = arithmetic_identity(torch.float32)
    probe = {"schema": "prismaquant.joint_aura.probes.v2", "seed_base": 0,
             "n_probes": 3, "calibration_sha256": "c" * 64,
             "producer_source_sha256": "d" * 64,
             "source_model": {"schema": "prismaquant.streamed_model.identity.v1",
                              "source": "synthetic", "resolved_commit": None,
                              "content_sha256": source_sha, **source},
             "distribution": "rademacher", "normalization": "global_kl_fisher",
             "temperature": 1.0, "arithmetic": arithmetic}
    operator = {"schema": "prismaquant.joint_aura.operator.v2", "qname": unit,
                "format": fmt, "probe_identity_sha256": joint_identity_sha256(probe),
                "source_weight": {"content_sha256": "a" * 64, "shape": shape,
                                  "dtype": "torch.float32", "logical_bytes": 16384},
                "rendered_weight": {"content_sha256": "b" * 64, "shape": shape,
                                    "dtype": "torch.float32", "logical_bytes": 16384},
                "activation": activation_identity(spec, {}, unit), "arithmetic": arithmetic}
    row = make_joint_aura_entry(
        operator_identity=operator, probe_identity=probe,
        signed_components=[dict(weight=1.0, activation=0.0, mixed=0.0, total=1.0)] * 3)
    probe_path, cost_path = tmp_path / "probe.pkl", tmp_path / "costs.pkl"
    probe_path.write_bytes(pickle.dumps({"stats": {unit: {"h_trace": 1.0,
        "n_params": 4096, "in_features": 64, "out_features": 64}}, "meta": {"model": None}}))
    cost_path.write_bytes(pickle.dumps({"costs": {unit: {fmt: row}}, "meta": {"formats": [fmt]},
        "provenance": {"cost_mode": "aura", "joint_activation": True,
                       "cost_currency": "joint_aura_predicted_dloss"}}))

    context = {"schema": CONTEXT_SCHEMA, "transient_charge_boundary": BOUNDARY_V1,
               "serving_context": {"platform": "sm_121", "structure": "dense",
                                   "residency": "resident", "execution_mode": "eager",
                                   "runtime_image": "fixture@sha256:" + "a" * 64},
               "gpu_identity": "synthetic", "runtime_sha256": "a" * 64,
               "source_sha256": source_sha, "calibration_sha256": "c" * 64,
               "prompt_tokens": 16, "batch_size": 1, "tensor_parallel": 1,
               "graph_mode": "eager", "operator_routes": {unit: {fmt: "synthetic"}}}
    receipt = tmp_path / "receipt.txt"
    receipt.write_text("The fixture has no GPU measurements.\n")
    receipt_sha = digests.bytes_sha256hex(receipt.read_bytes())
    fixed = dict(prefill_ms=0, decode_ms=0, serialized_bytes=0, resident_bytes=0,
                 activation_bytes=0, peak_scratch_bytes=0, kv_bytes=0)
    serialized, _, _ = allocator.serialized_candidate_payload(spec, shape, qname=unit)
    runtime_row = {"unit": unit, "format": fmt, "decode": None,
                   "binding": {"member_formats": {unit: fmt}, "member_shapes": {unit: shape},
                               "member_operator_identity_sha256": {
                                   unit: row["joint_operator_identity_sha256"]},
                               "operator_route": "synthetic"},
                   "resources": dict(fixed, prefill_ms=1, decode_ms=None,
                                     serialized_bytes=serialized, resident_bytes=16384),
                   "prefill": {"method": "cuda_events", "samples_ms": [1.0] * 3,
                               "warmup_iterations": 3, "receipt_path": receipt.name,
                               "receipt_sha256": receipt_sha}}
    now = datetime.now(timezone.utc)
    table = {"schema": SCHEMA, "table_id": "synthetic", "status": "proposal_data",
             "composition": "sequential_operator_sum", "context": context,
             "cost_sha256": digests.bytes_sha256hex(cost_path.read_bytes()),
             "measured_at": (now - timedelta(days=1)).isoformat(),
             "valid_until": (now + timedelta(days=1)).isoformat(), "fixed_assignment": {},
             "fixed_resources": fixed, "fixed_resources_receipt_path": receipt.name,
             "fixed_resources_receipt_sha256": receipt_sha, "rows": [runtime_row]}
    table_path, context_path = tmp_path / "runtime.json", tmp_path / "context.json"
    table_path.write_text(json.dumps(table))
    context_path.write_text(json.dumps(context))
    load = native_row_admission.load_measured_runtime_table

    def admit(*args, **kwargs):
        return replace(load(*args, **kwargs), native_rows_admitted=True,
                       fixed_resources_admitted=True, fixed_resources_refusal=None,
                       runtime_provenance={"path": "synthetic", "sha256": "0" * 64})

    monkeypatch.setattr(native_row_admission, "load_measured_runtime_table", admit)
    return ["--probe", str(probe_path), "--costs", str(cost_path), "--formats", fmt,
            "--allow-default-profile", "--target-bits", "9", "--pareto-targets", "9",
            "--pareto-csv", str(tmp_path / "pareto.csv"),
            "--pareto-output-dir", str(tmp_path / "seeds")], [
        "--measured-runtime-table", str(table_path), "--measured-runtime-context", str(context_path)]


def test_allocator_json_writes_use_insertion_ascii_indent2_lax(tmp_path, monkeypatch):
    argv, runtime = _allocator_inputs(tmp_path, monkeypatch)
    real_text = digests.JsonProfile.text
    expected = {}

    def observe(self, value):
        text = real_text(self, value)
        if self is digests.INSERTION_ASCII_INDENT2_LAX:
            if LAYER_CONFIG_META_KEY in value:
                name = "replay" if "prefill_frontier_replay" in value[LAYER_CONFIG_META_KEY] else "ordinary"
                lf = b""
            else:
                name, lf = "report", b"\n"
            expected[name] = marker.encode("ascii") + json.dumps(value, indent=2).encode("utf-8") + lf
            return marker + text
        return text

    def emit(sweep):
        assignment = sweep.solve(5.0, 9.0)["assignment"]
        sweep.emit_replay(5.0, 9.0, assignment, {"assignment_sha256": identity_sha256(assignment)})

    monkeypatch.setattr(digests.JsonProfile, "text", observe)
    # Add a space on the second run. Check that it reaches each file.
    for index, marker in enumerate(("", " ")):
        expected.clear()
        paths = {name: tmp_path / str(index) / f"{name}.json"
                 for name in ("ordinary", "report", "replay")}
        allocator.main([*argv, "--layer-config", str(paths["ordinary"]),
                        "--bit-attribution-json", str(paths["report"])])
        allocator.main([*argv, *runtime, "--layer-config", str(paths["replay"])],
                       measured_runtime_sweep=emit)
        assert expected.keys() == paths.keys(), "The profile must supply all three outputs."
        for name, path in paths.items():
            assert path.read_bytes() == expected[name], name


def test_listed_calls_use_insertion_ascii_indent1_lax(tmp_path, monkeypatch, capsysbinary):
    costs, assignment, report = (tmp_path / name for name in ("cost.pkl", "a.json", "report.json"))
    payload = {"costs": {}}
    formats = {"layer_é": "FP8_E4M3"}
    costs.write_bytes(pickle.dumps(payload))
    assignment.write_text(json.dumps(formats))
    expected = json.dumps(aura_additivity_gate.additivity_gate(payload, formats, 1.0), indent=1).encode()
    profile_outputs, printed = [], []
    real_text = digests.JsonProfile.text

    def observe_text(self, value):
        text = real_text(self, value)
        if self is digests.INSERTION_ASCII_INDENT1_LAX:
            profile_outputs.append(text)
        return text

    def observe_print(text):
        printed.append(text)
        builtins.print(text)

    monkeypatch.setattr(digests.JsonProfile, "text", observe_text)
    monkeypatch.setattr(aura_additivity_gate, "print", observe_print, raising=False)
    assert aura_additivity_gate.main([
        "--costs", str(costs), "--assignment", str(assignment), "--measured-kl", "1",
        "--output", str(report),
    ]) == 0
    assert report.read_bytes() == expected
    assert capsysbinary.readouterr().out == expected + b"\n"
    assert any(printed[0] is text for text in profile_outputs), "Print the text from the shared profile."


def test_listed_calls_use_insertion_ascii_spaced_lax_cli_status_reports(tmp_path, monkeypatch, capsys):
    real_text = digests.JsonProfile.text
    calls = []
    marker = False

    def observe(profile, value):
        text = real_text(profile, value)
        if profile is digests.INSERTION_ASCII_SPACED_LAX:
            calls.append(text.encode("ascii"))
            if marker:
                return (" " + text.replace("ROUTER", "other").replace("EXPERT", "other")
                        .replace('"lower_bound": -5', '"lower_bound": -6')
                        .replace('"torch.float32"', '"torch.float64"')
                        .replace("[1, 2]", "[1, 3]"))
        return text

    monkeypatch.setattr(digests.JsonProfile, "text", observe)
    monkeypatch.setattr(export_structure, "verify_export_structure", _refuse)
    monkeypatch.setattr(release_receipts, "ingest_receipts", _refuse)
    price = {"table_id": "caf\u00e9", "rows": 2}
    monkeypatch.setattr(shape_runtime_prices, "load_shape_table",
                        lambda _: SimpleNamespace(identity=lambda: price))
    path = tmp_path / "report.json"
    path.write_bytes(b"{}")
    problems = ["caf\u00e9"]
    monkeypatch.setattr(ship_gates, "run_ship_gates", lambda *a, **kw: {
        "status": "refused", "stages": [], "problems": problems,
    })
    summary = {"status": "refused", "evidence": [
        {"path": str(path), "sha256": digests.bytes_sha256hex(b"{}")},
    ], "problems": problems}

    derivative = glm_source_derivative
    image = derivative.CORRECTED_IMAGE_CONTENT_SHA256
    build = {"corrected_image_content_sha256": image}
    build_path = tmp_path / "build.json"
    build_path.write_text(json.dumps(build))
    binding = {"path": str(build_path), "sha256": digests.file_sha256hex(build_path)}
    policy = {"schema": derivative.SCHEMA, "version": derivative.VERSION, "image_build": binding}
    observed = {"image_content_sha256": image, "gates": {"unit": {"lower_bound": -5}}}
    monkeypatch.setattr(derivative, "validate_image_build", lambda value: value)
    monkeypatch.setattr(derivative, "_observe", lambda *_: observed)
    monkeypatch.setenv("PRISMAQUANT_CONTAINER_CONTENT_SHA256", image)
    profile = SimpleNamespace(source_derivative_contract=derivative.declaration)

    config = AutoConfig.for_model(
        "qwen3", vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=64, rope_theta=10000.0,
        attention_dropout=0.0, tie_word_embeddings=False,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    config.save_pretrained(tmp_path)
    rules = ({"disposition": "pin", "predicate": "ROUTER"},
             {"disposition": "decide", "predicate": "EXPERT"})
    walk_model = model_walk.walk_model

    def walk(*args, **kwargs):
        result = walk_model(*args, **kwargs)
        return replace(result, provenance=replace(result.provenance, claim_rules=rules))

    monkeypatch.setattr(model_walk, "walk_model", walk)
    model = nn.Module()
    model.embed_tokens = nn.Embedding(2, 2)
    model.layers = nn.ModuleList(nn.Linear(2, 2) for _ in range(2))
    weights = {name: name for name, _ in model.named_parameters()}
    audit = streaming_model._StreamingInitializationAudit(SimpleNamespace(
        model=model, layers_prefix="layers.", num_layers=2, dtype=torch.float32,
        weight_ckpt=weights, weight_shard=dict.fromkeys(weights, "tiny.safetensors"),
        install_resolvers=[{f"layers.{i}.{key}": None for key in ("weight", "bias")}
                           for i in range(2)],
    ))
    audit.observe_layer(0, audit.context.install_resolvers[0])

    expected = {}
    actual = {}

    def check_calls(site, *values):
        expected[site] = [json.dumps(value).encode("ascii") for value in values]
        actual[site] = calls[:]
        calls.clear()

    def check_print(site, status, payload):
        assert status == {"structure_error": 1, "error": 2, "refused": 1}.get(payload.get("status"), 0)
        assert capsys.readouterr().out == (" " if marker else "") + json.dumps(payload) + "\n"
        check_calls(site, payload)

    for marker in (False, True):
        check_print("export_structure", export_structure.main([str(tmp_path)]),
                    {"status": "structure_error", "error": "caf\u00e9"})
        check_print("release_receipts", release_receipts.main([str(tmp_path)]),
                    {"status": "error", "error": "caf\u00e9"})
        check_print("shape_runtime_prices", shape_runtime_prices.main(["check", str(path)]), price)
        path.write_bytes(b"{}")
        check_print("ship_gates", ship_gates.main(["--config", "local", "--output", str(path)]), summary)

        identity = derivative.bind_source_derivative(nn.Linear(1, 1), profile, policy)
        assert identity == {
            **observed, "image_build_sha256": binding["sha256"],
            "gates": {"unit": {"lower_bound": -6 if marker else -5}},
        }
        check_calls("bind_source_derivative", {**observed, "image_build_sha256": binding["sha256"]})
        assert prefill_frontier._as_json({"tuple": (1, 2)}) == {"tuple": [1, 3 if marker else 2]}
        check_calls("_as_json", {"tuple": (1, 2)})

        for method, layers in ((audit.complete_prefix, 0), (audit.complete_selected, [0])):
            state = method(layers)["state"]
            assert state == {name: {**record, "dtype": "torch.float64" if marker else "torch.float32"}
                             for name, record in audit.records.items()}
            assert state is not audit.records
            check_calls(method.__name__, audit.records)

        assert model_walk.main(["--model", str(tmp_path), "--output", str(path)]) == 0
        scope = json.loads(path.read_text())["gate"]["scope"]
        assert scope["router_pin_rules"] == (0 if marker else 1)
        assert scope["packed_expert_decide_rules"] == (0 if marker else 1)
        check_calls("model_walk", *rules)
        capsys.readouterr()
        assert actual == expected, "Each site must use the profile and keep the original bytes."


def _refuse(*args, **kwargs):
    raise ValueError("caf\u00e9")


KEY = ("model.layers.0.q_proj", "FP8_E4M3")


class _Cache:
    def __init__(self, render):
        self.render = render

    def resolve_key(self, name, fmt):
        return KEY if (name, fmt) == KEY else None

    def estimate_nbytes(self, keys):
        assert keys == [KEY]
        return self.render.stat().st_size


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cache_and_report_use_owner_profiles(tmp_path, monkeypatch, capsysbinary):
    spec = importlib.util.spec_from_file_location(
        "derive_retained_window_budget",
        Path(__file__).resolve().parents[1] / "tools/derive_retained_window_budget.py",
    )
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.setattr(tool, "time", SimpleNamespace(time=lambda: 0.0))

    plan, prepared, census, payload, render, out, sizes = (
        tmp_path / name for name in (
            "plan.json", "prepared.json", "census.json", "cache.pkl", "render.bin",
            "out.json", "sizes.json",
        )
    )
    unit, fmt = KEY
    render.write_bytes(b"render")
    payload.write_bytes(pickle.dumps(_Cache(render)))
    prepared.write_text(json.dumps({
        "status": "complete", "formats_by_qname": {unit: [fmt]},
        "production_cache": {"path": str(payload), "sha256": _sha(payload)},
    }))
    census.write_text(json.dumps({"unit_shapes": {unit: [32, 32]}, "max_abs": {unit: 1.0}}))
    mib = 1024**2
    budget = RetainedWindowBudget(
        physical_limit_bytes=64 * mib, safety_margin_bytes=mib,
        metadata_reserve_bytes=mib, runtime_reserve_bytes=mib,
        workspace_reserve_bytes=mib, boundary_reserve_bytes=mib,
        auxiliary_reserve_bytes=mib, load_buffer_bytes=mib,
        read_page_reserve_bytes=4096, candidate_delta_bytes=mib,
        statistics_cap_bytes=mib, retained_render_cap_bytes=mib,
        max_windows_per_layer=8,
    )
    plan.write_text(json.dumps({
        "schema": "prismaquant.tessera_joint_aura.plan.v1", "max_gpu_bytes": 32 * mib,
        "execution": {
            "retained_operator_windows": {
                "schema": EXECUTION_SCHEMA, "budget": budget.as_dict(),
                "source_reserve_bytes": mib, "source_loading_reserve_bytes": mib,
            },
            "operator_windows": {
                "max_statistics_bytes": mib, "max_candidate_bytes": mib,
                "max_load_buffer_bytes": mib, "prefetch_workers": 1,
            },
            "boundary_storage": {
                "capture_order": "layer_major", "max_resident_bytes": mib,
                "max_auxiliary_bytes": mib,
            },
        },
    }))
    plan_sha = _sha(plan)
    argv = [
        "--plan", str(plan), "--plan-sha256", plan_sha,
        "--prepared", str(prepared), "--prepared-sha256", _sha(prepared),
        "--census", str(census), "--out", str(out), "--render-size-cache", str(sizes),
    ]

    calls = []
    prefixes = ("", "", "")
    spaced = id(digests.INSERTION_ASCII_SPACED_LAX)
    indent1 = id(digests.INSERTION_ASCII_INDENT1_LAX)
    real_text = digests.JsonProfile.text

    def observe(self, value):
        text = real_text(self, value)
        if id(self) in (spaced, indent1):
            prefix = prefixes[len(calls)] if len(calls) < len(prefixes) else ""
            calls.append((id(self), value))
            return prefix + text
        return text

    monkeypatch.setattr(digests.JsonProfile, "text", observe)
    assert tool.main(argv) == 0
    output = json.loads(out.read_text())
    derived = output["execution"]["retained_operator_windows"]["budget"]
    record = output["retained_window_budget_derivation"]
    key_text = json.dumps(list(KEY))
    cache = {key_text: render.stat().st_size}
    report = {
        "out": str(out.resolve()), "sha256": _sha(out), "superseded_plan_sha256": plan_sha,
        "changed": {
            "load_buffer_bytes": [mib, derived["load_buffer_bytes"]],
            "candidate_delta_bytes": [mib, derived["candidate_delta_bytes"]],
            "statistics_cap_bytes": [mib, derived["statistics_cap_bytes"]],
            "retained_render_cap_bytes": [mib, derived["retained_render_cap_bytes"]],
            "max_windows_per_layer": [8, 1],
        },
        "available_window_bytes": record["available_window_bytes"],
        "host_cap_bytes": 32 * mib,
        "host_render_bound_bytes": record["host_render_bound_bytes"],
        "windows_by_layer_max": 1,
        "retained_window_replay_multiplier": record["retained_window_replay_multiplier"],
        "candidate_files_measured": 1,
        "measure_seconds": 0.0,
    }
    stdout = (json.dumps(report, indent=1) + "\n").encode()
    assert sizes.read_bytes() == json.dumps(cache).encode()
    assert capsysbinary.readouterr().out == stdout
    assert calls == [(spaced, list(KEY)), (spaced, cache), (indent1, report)]

    calls.clear()
    prefixes = (" ", "  ", "   ")
    assert tool.main(argv) == 0
    prefixed_cache = {prefixes[0] + key_text: cache[key_text]}
    assert sizes.read_bytes() == (prefixes[1] + json.dumps(prefixed_cache)).encode()
    assert capsysbinary.readouterr().out == prefixes[2].encode() + stdout


def _intake_stdout(root, capsys):
    source = root / "intake-source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 1, "hidden_size": 4, "vocab_size": 8,
        "num_attention_heads": 2, "num_key_value_heads": 2, "intermediate_size": 6,
    }))
    save_file({"model.layers.0.self_attn.q_proj.weight": torch.ones(4, 4, dtype=torch.bfloat16)},
              str(source / "model.safetensors"))
    assert day0_model_intake.main(["--checkpoint", str(source), "--output", str(root / "intake")]) == 0
    return capsys.readouterr().out.encode("utf-8")


def _export_writes(root, monkeypatch):
    shards = root / "shards"
    shard_writer = exporter.IncrementalSafetensorsWriter(shards, shard_bytes=32)
    shard_writer.add_tensors({"b.weight": torch.ones(8), "é.weight": torch.ones(8)})
    shard_writer.finalize()

    source = root / "export-source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({
        "model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"],
        "vision_config": {"num_hidden_layers": 1, "hidden_size": 32, "head_dim": 16,
                          "num_attention_heads": 2, "num_key_value_heads": 2},
    }))
    vision = "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear"
    save_file({vision + ".weight": torch.ones(32, 32, dtype=torch.bfloat16) / 64},
              str(source / "model.safetensors"))
    recipe = root / "layer_config.json"
    recipe.write_text(json.dumps({vision: "FP8_E4M3"}))
    output = root / "export"
    # Replace text-model setup and the GPU sweep. Keep the export writes on CPU.
    monkeypatch.setattr(exporter, "_native_export_skeleton", lambda *a, **k: torch.nn.Module())
    monkeypatch.setattr(exporter, "materialize_tensors_streaming", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(gpu_guard, "require_cuda_hot_path", lambda *a, **k: torch.device("cpu"))
    monkeypatch.setattr(exporter, "_ALLOCATOR_TARGET_PROFILE", "research")
    exporter.main([
        "--model", str(source), "--layer-config", str(recipe), "--output", str(output),
        "--no-gptq", "--no-scale-sweep",
    ])
    return (shards / "model.safetensors.index.json", output / "config.json",
            output / "mixed_native_manifest.json")


def _recache_writes(root, monkeypatch):
    cache = ProductionWeightCache(weights={}, levers={}, cache_dir=str(root),
                                  activation_max_abs={"l1": 1.0})
    monkeypatch.setattr(production_recache, "measure_production_activation_max_abs",
                        lambda *a, **k: {"l1": 2.0})
    production_recache.recache_production_weight_cache(
        torch.nn.Linear(1, 1), torch.ones(1, 1, dtype=torch.long),
        {"l1": "BF16"}, cache, progress=False,
    )
    return (root / "activation_max_abs.json", root / "activation_max_abs_delta.json")


def _plan_writes(root, monkeypatch):
    module = "model.layers.0.self_attn"
    qkv = tuple(f"{module}.{role}_proj.weight" for role in "qkv")
    shapes = dict.fromkeys(qkv, (32, 32))
    surface = SimpleNamespace(
        MOE_ROUTER=re.compile(r"^.*\.mlp\.(?:gate|router)\.weight$"),
        quantizable=lambda model: ([], shapes, {}, {}),
        expert_stacks=lambda routed: {},
        packed_expert_stacks=lambda packed: {},
        body_layer=lambda tensor: 0,
        fused_module=lambda tensor: (module, qkv) if tensor in qkv else None,
        source_padding_rows=lambda module, members, config: {},
        grid_for_name=lambda name: name,
        module_scheme_key=lambda grid, q256: grid,
        validate_serving_plan=lambda plan: None,
        units_from_plan=lambda plan, shapes: list(plan.values()),
        selection_requirement=lambda units: {"requires_validation": False},
    )
    monkeypatch.setattr(writer, "tessera_surface", lambda: surface)
    assignment = root / "assignment.json"
    plan = root / "plan.json"
    config = {name.removesuffix(".weight"): {"tessera_format": "TESSERA_E4M3_K1_R1024"}
              for name in qkv}
    assignment.write_text(json.dumps(config))
    assert writer.main([str(assignment), str(root), str(plan), "--no-uniform-control"]) == 0
    config[qkv[1].removesuffix(".weight")] = {"tessera_format": "TESSERA_E2M1_K2_R896"}
    with pytest.raises(writer.PlanError, match=r"^1 fused module\(s\) do not share one scheme") as exc:
        writer.build_serving_plan(config, shapes, cover="as-allocated", allow_disagreement=False,
                                  surface=surface, with_control=False)
    fragment = str(exc.value).split(": ", 1)[1].split("vLLM builds ONE", 1)[0]
    return plan.with_suffix(".json.provenance.json"), fragment.encode("utf-8")


def test_listed_calls_use_insertion_ascii_indent2_lax_export_and_plan_writes(tmp_path, monkeypatch, capsys):
    real_text = digests.JsonProfile.text
    expected = []

    def observe(self, value):
        text = real_text(self, value)
        if self is digests.INSERTION_ASCII_INDENT2_LAX:
            prefix = marker * (len(expected) + 1)
            expected.append((prefix + json.dumps(value, indent=2)).encode("utf-8"))
            return prefix + text
        return text

    monkeypatch.setattr(digests.JsonProfile, "text", observe)
    # Add a different number of spaces for each call on the second run.
    for run, marker in enumerate(("", " ")):
        expected.clear()
        root = tmp_path / str(run)
        root.mkdir()
        capsys.readouterr()
        stdout = _intake_stdout(root, capsys)
        files = (*_export_writes(root, monkeypatch), *_recache_writes(root, monkeypatch))
        sidecar, refusal = _plan_writes(root, monkeypatch)
        actual = {"intake stdout": stdout,
                  **{path.name: path.read_bytes() for path in (*files, sidecar)},
                  "plan refusal": refusal}
        assert len(expected) == len(actual), "The profile must supply all eight outputs."
        for (name, output), encoded in zip(actual.items(), expected, strict=True):
            lf = b"\n" if name in {"intake stdout", "plan refusal"} else b""
            assert output == encoded + lf, name


def test_resolved_assignment_payload_uses_direct_utf8_strict(tmp_path, monkeypatch):
    source = str(tmp_path / "café.json")
    assignment = {"model.layers.0.self_attn.q_proj": "NVFP4"}
    identity = assignment_serialization_sha256(assignment)
    payload = {
        "schema": RESOLVED_ASSIGNMENT_SCHEMA,
        "source_path": source,
        "assignment": assignment,
        "assignment_sha256": identity,
    }
    expected = json.dumps(
        payload, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    validation = tmp_path / "validation.json"
    receipt = fixture_kl_receipt({"results": [{
        "label": "candidate",
        "path": source,
        "bpp": 2.3, "bpp_scope": "body_assignment_tensor_payload",
        "last_token_kl": 0.01,
        "assignment_sha256": identity,
        "resolved_assignment_payload": payload,
        "resolved_assignment_payload_sha256": hashlib.sha256(expected).hexdigest(),
    }]})
    payload = receipt["results"][0]["resolved_assignment_payload"]
    expected = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    validation.write_text(json.dumps(receipt))

    owner_outputs = []
    hash_inputs = []
    real_text = digests.JsonProfile.text
    real_hash = layer_config.text_sha256hex

    def record_text(self, value):
        text = real_text(self, value)
        if self is digests.DIRECT_UTF8_STRICT and value == payload:
            owner_outputs.append(text)
        return text

    def record_hash(text):
        hash_inputs.append(text)
        return real_hash(text)

    monkeypatch.setattr(digests.JsonProfile, "text", record_text)
    monkeypatch.setattr(layer_config, "text_sha256hex", record_hash)
    selector.main([
        "--validation-json", str(validation),
        "--mode", "best-kl",
        "--output-layer-config", str(tmp_path / "layer_config.json"),
        "--output-assignment", str(tmp_path / "assignment.json"),
        "--output-summary", str(tmp_path / "summary.json"),
    ])

    assert [text.encode("utf-8") for text in hash_inputs] == [expected]
    assert any(text is hash_inputs[0] for text in owner_outputs), (
        "The selector must hash the text from DIRECT_UTF8_STRICT."
    )


def test_index_entropy_report_uses_indent2_profile(tmp_path, monkeypatch, capsysbinary):
    fields = tmp_path / "fields.pt"
    report = tmp_path / "report.json"
    torch.save({"indices": torch.empty(0, dtype=torch.long, device="cpu"), "k": 2}, fields)
    expected = b'''{
  "k": 2,
  "n": 0,
  "n_unique": 0,
  "H": 0.0,
  "redundancy": 2.0,
  "H_conditional": 0.0,
  "conditional_gain": 0.0
}'''
    calls = []
    real_text = digests.JsonProfile.text

    def observe_text(self, value):
        text = real_text(self, value)
        if self is digests.INSERTION_ASCII_INDENT2_LAX:
            calls.append(value)
            return marker + text
        return text

    monkeypatch.setattr(digests.JsonProfile, "text", observe_text)
    for marker in ("", " "):
        calls.clear()
        index_entropy.main([str(fields), "--output", str(report)])
        assert report.read_bytes() == marker.encode("ascii") + expected
        assert capsysbinary.readouterr().out == marker.encode("ascii") + expected + b"\n"
        assert len(calls) == 1, "The shared JSON profile did not get exactly one call."


def _prepare_progress(tmp_path, monkeypatch):
    name, fmt = "model.layers.0.a", "TESSERA_E4M3_K1_R1024"
    weight = torch.ones(4, 4, dtype=torch.bfloat16)
    render, wire = tmp_path / "render.pt", tmp_path / "wire"
    torch.save(weight, render)
    wire.write_bytes(b"fixture")
    anchor = dict(qname=name, family="TESSERA_E4M3_K1", format_name=fmt,
                  body_rate_q256=1024, dloss=0.0, dloss_stderr=0.0,
                  memory_bytes=32, bits_per_param=16.0, seconds=0.0,
                  activation_contract="fp8_per_token_dynamic", activation_quantized=True,
                  wire_bytes=7)
    cell = dict(render=str(render), wire=str(wire), anchor=anchor, render_origin="encoded",
                record=dict(blob_bytes=7, blob_sha256=hashlib.sha256(b"fixture").hexdigest()))
    capture_path = tmp_path / "capture.json"
    capture_path.write_bytes(b"{}")
    capture = dict(path=str(capture_path), sha256=hashlib.sha256(b"{}").hexdigest())
    identity = dict(max_act_rows=4, calibration={"draw": "fixture"})
    data = SimpleNamespace(
        payload={"provenance": {"calibration_cache": capture,
                                "hessian": {"calibration_identity": identity["calibration"]}}},
        inputs={"census": {"path": "census"}},
        census=dict(model_load_contract={}, attention_implementation="eager"),
        manifest={"identity": {"calibration": identity["calibration"]}},
        cells={(name, fmt): cell}, formats_by_qname={name: [fmt]},
    )
    context = SimpleNamespace(schedule_prefetch=lambda *_: None, install=lambda *a, **k: None,
                              unload=lambda *_: None)
    runner = SimpleNamespace(model=torch.nn.Module(), context=context, source_layers=(0,),
                             prefetch_lookahead=1, require_prefetched_residency=True,
                             device="cpu", profile=None, layer_index_for_qname=lambda _: 0)
    monkeypatch.setattr(calibration, "require_capture_contract", lambda *a, **k: {"identity": identity})
    monkeypatch.setattr(calibration, "capture_identity", lambda *a, **k: identity)
    monkeypatch.setattr(calibration, "prefetch_capture", lambda *a, **k: (({}, {}, {}, {}), {}))
    monkeypatch.setattr(hessian, "activation_source", lambda *a: None)
    monkeypatch.setattr(aura, "calibrated_maxima", lambda *a: ({}, {}))
    monkeypatch.setattr(aura, "_live_targets", lambda *a: {name: SimpleNamespace(weight=weight)})
    monkeypatch.setattr(campaign_identity, "bind_checkpoint_unit_identity", lambda *a, **k: nullcontext())
    monkeypatch.setattr(aura, "verify_anchor_render", lambda *a, **k: {"render_origin": "encoded"})
    aura.prepare_cache(runner, data, capture=capture, max_render_bytes=4096, file_load_workers=1)
    return {"qualified_layer": 0, "qualified_cells": 1, "total_cells": 1,
            "prefetch": {"entries": 1, "resident_bytes": render.stat().st_size,
                         "loaded": 1, "misses": 0}}


def test_listed_calls_use_insertion_ascii_spaced_lax_joint_and_tessera_reports(tmp_path, monkeypatch, capsysbinary):
    profile_outputs, printed, missing = [], [], []
    real_text = digests.JsonProfile.text

    def observe_text(self, value):
        text = real_text(self, value)
        if self is digests.INSERTION_ASCII_SPACED_LAX:
            profile_outputs.append(text)
        return text

    def observe_print(text, **kwargs):
        printed.append((text, kwargs))
        builtins.print(text, **kwargs)

    def check_owner(label, text):
        if not any(text is output for output in profile_outputs):
            missing.append(label)
        profile_outputs.clear()

    def check_print(label, expected, **kwargs):
        assert capsysbinary.readouterr().out == json.dumps(expected).encode() + b"\n", label
        (text, options), = printed
        printed.clear()
        assert options == kwargs, label
        check_owner(label, text)

    monkeypatch.setattr(digests.JsonProfile, "text", observe_text)
    for module in (transition, quantum, stage_a, aura):
        monkeypatch.setattr(module, "print", observe_print, raising=False)
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "1")
    monkeypatch.delenv("FLUX_JOB_ID", raising=False)
    plan_args = ["--plan", str(tmp_path / "plan"), "--plan-sha256", "a" * 64]
    prepared_args = ["--prepared", str(tmp_path / "prepared"), "--prepared-sha256", "b" * 64]
    job_args = [*plan_args, *prepared_args, "--output-root", str(tmp_path)]
    sample = {"label": "café", "estimate": float("nan")}
    monkeypatch.setattr(aura, "load_joint_anchor_plan", lambda *a, **k: {"output_root": tmp_path})

    binding = {"path": str(tmp_path / "café"), "sha256": "c" * 64}
    monkeypatch.setattr(transition, "create_transition", lambda **k: binding)
    transition_args = ["--output", binding["path"]]
    for name in ("prepared-plan", "run-plan", "prepared", "campaign-identity"):
        transition_args.extend([f"--{name}", str(tmp_path / name), f"--{name}-sha256", "a" * 64])
    assert transition.main(transition_args) == 0
    check_print("transition", binding)

    record_path = tmp_path / "quantum"
    record_bytes = b"fixture"
    quantum_result = dict(quantum_id="café", passed=True, status="complete", units_done=1,
                          units_total=1, counters={"path": str(tmp_path / "counters.json")})
    monkeypatch.setattr(quantum, "verify_quantum_identity", lambda **k: ({}, {}, record_bytes))
    monkeypatch.setattr(quantum, "require_chain_readset", lambda *a, **k: None)
    monkeypatch.setattr(quantum, "run_layer_quantum", lambda *a, **k: quantum_result)
    assert quantum.main([*job_args, "--quantum", str(record_path), "--quantum-sha256", "c" * 64,
                         "--adjoint-slice", str(tmp_path / "slice"), "--adjoint-slice-sha256", "d" * 64]) == 0
    check_print("quantum", {"schema": "prismaquant.joint_layer_quantum.completion.v1",
                           "quantum_record": {"path": str(record_path), "sha256": hashlib.sha256(record_bytes).hexdigest(),
                                              "bytes": len(record_bytes)}, **quantum_result})

    report = {"command": "cpu-input-preflight", **sample}
    monkeypatch.setattr(stage_a, "preflight_adjoint_inputs", lambda *a, **k: report)
    assert stage_a.main([*job_args, "--cpu-input-preflight"]) == 0
    check_print("preflight", report)
    capture_result = {"command": "capture", "passed": False, "plane_comparison": sample}
    monkeypatch.setattr(stage_a, "run_adjoint_capture", lambda *a, **k: {"hidden": True, **dict(reversed(capture_result.items()))})
    assert stage_a.main(job_args) == stage_a.EXIT_FAILURE
    check_print("capture", capture_result)

    monkeypatch.setattr(aura, "build_source_digest_cache", lambda *a: sample)
    assert aura.main(["identity", "--model", str(tmp_path), "--out", str(tmp_path / "identity")]) == 0
    check_print("identity", sample)
    summary = dict(units_read=1, cells=1, renders_synthesized_now=1,
                   seconds=float("nan"), render_origins={"synthesized_from_wire": 1})
    monkeypatch.setattr(aura, "synthesize_renders", lambda *a, **k: {"hidden": True, **dict(reversed(summary.items()))})
    assert aura.main(["synthesize", *plan_args]) == 0
    check_print("synthesize", summary)
    result = dict(command="run", passed=True, units=1, measured_cells=1,
                  render_origins={"encoded": 1}, render_comparisons={"independent_render_vs_wire": 1})
    monkeypatch.setattr(aura, "execute", lambda *a, **k: {"hidden": True, **dict(reversed(result.items()))})
    assert aura.main(["run", *plan_args]) == 0
    check_print("execute", result)
    check_print("qualification", _prepare_progress(tmp_path, monkeypatch), flush=True)

    image = "example/runtime@sha256:" + "e" * 64
    launch = {"schema": "tessera.runtime_image/1", "requested": image, "requested_tag": None,
              "pinned": image, "required": image, "gated": True, "present": True,
              "repo_digests": [image], "resolved_digest": image.rsplit("@", 1)[1],
              "resolved_reference": image, "local_id": "café", "refused": False,
              "reason": "pinned", "fix": None}
    image_key, declaration_key = image_metadata.CENSUS_IMAGE_ENV, image_metadata.CENSUS_DECLARATION_ENV
    expected_env = {image_key: image, declaration_key: json.dumps(launch)}
    real_reference = image_metadata.declared_reference
    declaration = real_reference(image, env=expected_env)
    seen = []

    def observe_reference(requested, *, env):
        seen.append(env)
        return real_reference(requested, env=env)

    monkeypatch.setattr(image_metadata, "declared_reference", observe_reference)
    receipt._check_runtime_image_declaration({"runtime_image_declaration": declaration}, image)
    received, = seen
    assert received[image_key] == image
    assert received[declaration_key].encode() == expected_env[declaration_key].encode()
    check_owner("receipt", received[declaration_key])
    assert not missing, f"Use text from INSERTION_ASCII_SPACED_LAX at these calls: {missing}"


def test_corpus_index_uses_indent1_profile(tmp_path, monkeypatch, capsys):
    out_dir = tmp_path / "corpus"
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(sys, "argv", [
        "materialize_wikitext_corpus.py", "--out-dir", str(out_dir),
        "--cache-dir", str(cache_dir), "--split", "test", "--revision", "rév",
    ])
    rows = [{"text": "café"}, {"text": " \t"}, {"text": "Wiki"}]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **kw: rows))
    corpus = b"caf\xc3\xa9\n\nWiki"
    path = out_dir / "wikitext-2-raw-v1.test.txt"
    digest = hashlib.sha256(corpus).hexdigest()
    expected = b'''{
 "test": {
  "path": %s,
  "bytes": 11,
  "sha256": "%s",
  "dataset": "wikitext",
  "config": "wikitext-2-raw-v1",
  "revision": "r\\u00e9v",
  "split": "test",
  "datasets_fingerprint": null,
  "n_rows_kept": 2
 }
}''' % (json.dumps(str(path)).encode("ascii"), digest.encode("ascii"))
    real_text = digests.JsonProfile.text
    calls = []

    def observe_text(self, value):
        text = real_text(self, value)
        if self is digests.INSERTION_ASCII_INDENT1_LAX:
            calls.append(self)
            return prefix.decode("ascii") + text
        return text

    monkeypatch.setattr(digests.JsonProfile, "text", observe_text)
    for prefix in (b"", b" "):
        calls.clear()
        assert materialize_wikitext_corpus.main() == 0
        assert path.read_bytes() == corpus
        assert capsys.readouterr().out == f"[corpus] test: 11 bytes  sha256 {digest[:16]}  rows 2\n"
        assert (out_dir / "corpus_index.json").read_bytes() == prefix + expected
        assert len(calls) == 1, "Call the shared JSON profile once."


def test_status_record_uses_direct_ascii_spaced_strict(tmp_path, monkeypatch):
    calls = []
    original = digests.JsonProfile.text

    def recording_text(self, value):
        if self is digests.DIRECT_ASCII_SPACED_STRICT:
            calls.append(value)
        return original(self, value)

    monkeypatch.setattr(digests.JsonProfile, "text", recording_text)
    monkeypatch.setattr(joint_cost_quantum.time, "time", lambda: 123.0)
    record = {
        "quantum_id": "layer-\u00e9",
        "identity_sha256": "a" * 64,
        "output_space": {
            "root": tmp_path,
            "counters": tmp_path / "counters.json",
            "results": tmp_path / "results.json",
        },
    }
    status = joint_cost_quantum.publish_quantum_outputs(
        record, payload=None, result={}, counters={})

    assert (tmp_path / "status.json").read_bytes() == (
        b'{"identity_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", '
        b'"quantum_id": "layer-\\u00e9", "schema": "prismaquant.joint_layer_quantum.status.v1", '
        b'"status": "gapped", "units": [0, 0], "unix": 123.0}\n')
    assert len(calls) == 1
    assert calls[0] is status


def test_listed_calls_use_direct_ascii_indent2_lax(tmp_path, monkeypatch):
    registry = ArtifactRegistry(tmp_path / "registry.json")
    record = ArtifactRecord(
        record_id="test", model_path="model", artifact_path=None,
        layer_config_sha="a" * 64, layer_config_path=None, target_bpp=4.5,
        achieved_bpp=4.5, format_histogram={}, ppl_wikitext=None,
        ppl_mmlu_acc=None, end_kl=float("inf"), eval_meta={}, created_at="",
        notes="caf\u00e9",
    )
    spec = PipelineSpec(id="caf\u00e9", stages=())
    spec_path = tmp_path / "spec.json"
    source = tmp_path / "cost.pkl"
    source.touch()
    report = {"path": str(source), "note": "caf\u00e9", "cost": float("nan")}
    report_path = tmp_path / "receipt.json"
    real_text = digests.JsonProfile.text

    def mark(profile, value):
        text = real_text(profile, value)
        return " " + text if profile is digests.DIRECT_ASCII_INDENT2_LAX else text

    for path, write, payload in (
        (registry.path, partial(registry._write, [record]), {"records": [record.to_dict()]}),
        (spec_path, partial(write_pipeline_spec, spec, spec_path), spec.to_dict()),
        (report_path, partial(_write_report, report_path, report), report),
    ):
        expected = json.dumps(payload, indent=2, sort_keys=True).encode("ascii") + b"\n"
        write()
        assert path.read_bytes() == expected, f"Keep the original bytes in {path.name}."
        with monkeypatch.context() as patch:
            patch.setattr(digests.JsonProfile, "text", mark)
            write()
        assert path.read_bytes() == b" " + expected, f"Publish the profile text in {path.name}."


def test_listed_calls_use_insertion_ascii_indent2_lax_sensitivity_probe(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source"
    source.mkdir()
    text_config = {"z": "é", "a": float("inf")}
    full_config = {**text_config, "vision_config": {}}
    (source / "config.json").write_text(json.dumps(full_config), encoding="utf-8")
    monkeypatch.setenv("PRISMAQUANT_TMPDIR", str(tmp_path / "staging"))

    real_text = digests.JsonProfile.text
    calls = []

    def observe(self, value):
        text = real_text(self, value)
        if self is digests.INSERTION_ASCII_INDENT2_LAX:
            calls.append(self)
            return prefix + text
        return text

    monkeypatch.setattr(digests.JsonProfile, "text", observe)
    for prefix in ("", " "):
        for stage, config in ((sensitivity_probe.stage_text_only, text_config),
                              (sensitivity_probe.stage_multimodal, full_config)):
            calls.clear()
            staged = Path(stage(str(source)))
            expected = (prefix + json.dumps(config, indent=2)).encode("utf-8")
            assert (staged / "config.json").read_bytes() == expected, stage.__name__
            assert len(calls) == 1, f"{stage.__name__} must use the shared JSON profile."
            assert capsys.readouterr().out == "", stage.__name__
