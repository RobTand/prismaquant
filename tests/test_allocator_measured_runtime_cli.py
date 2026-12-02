"""CPU synthetic CLI contracts; fixture timings are not measured GPU evidence."""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from prismaquant import allocator, assignment_space
from prismaquant.serve_constraints import (
    ServeConstraintError, ServeSLOs, evaluate_measured_assignment,
)
from prismaquant.transient_charge_boundary import BOUNDARIES, BOUNDARY_V1


def _resources(**updates):
    return SimpleNamespace(**(dict(prefill_ms=0.0, decode_ms=0.0,
        serialized_bytes=0, resident_bytes=0, activation_bytes=0,
        peak_scratch_bytes=0, kv_bytes=0) | updates))


def test_expanded_group_and_fixed_auxiliary_resource_accounting():
    verdict = evaluate_measured_assignment(
        {"q": "A", "k": "B", "head": "BF16"},
        option_assignments={("qkv", "mixed"): {"q": "A", "k": "B"}},
        resources={("qkv", "mixed"): _resources(prefill_ms=3, decode_ms=2,
            serialized_bytes=100, resident_bytes=800, activation_bytes=40, peak_scratch_bytes=20)},
        fixed_assignment={"head": "BF16"},
        fixed_resources=_resources(prefill_ms=2, decode_ms=1, resident_bytes=500,
                                  activation_bytes=10, peak_scratch_bytes=30, kv_bytes=50),
        slos=ServeSLOs(p95_ttft_ms=4, p95_itl_ms=3, device_budget_bytes=1400,
                      kv_bytes=5, peak_scratch_bytes=6), table_identity={"synthetic": True},
        boundary=BOUNDARIES[BOUNDARY_V1],
    )
    # 1461 charged the row's 40 activation bytes; under boundary v1 they are a
    # witness (`coverage["memory"]["row_activation_bytes_witness"]`), not a term.
    assert verdict.predicted == {"operator_sum_prefill_ms": 5,
        "operator_sum_decode_ms": 3, "device_memory_bytes": 1421}
    assert verdict.coverage["memory"]["row_activation_bytes_witness"] == 40
    assert verdict.violation_names() == ("operator_sum_prefill_ms", "device_memory_bytes")
    assert verdict.coverage["units_priced"] == 1
    assert verdict.as_dict()["certifies_p95"] is False
    assert verdict.as_dict()["certifies_end_to_end_slo"] is False


@pytest.mark.parametrize("assignment", [
    {"q": "A", "k": "A", "head": "BF16"},
    {"q": "A", "k": "B", "head": "FP8"},
    {"q": "A", "k": "B", "head": "BF16", "extra": "BF16"},
])
def test_expansion_promotion_and_auxiliary_drift_refuse(assignment):
    with pytest.raises(ServeConstraintError):
        evaluate_measured_assignment(assignment,
            option_assignments={("qkv", "mixed"): {"q": "A", "k": "B"}},
            resources={("qkv", "mixed"): _resources(prefill_ms=1)},
            fixed_assignment={"head": "BF16"}, fixed_resources=_resources(),
            slos=ServeSLOs(p95_ttft_ms=5), table_identity={})


def test_measured_assignment_requires_resources_for_the_selected_row():
    with pytest.raises(ServeConstraintError, match=r"measured runtime row is missing: .*qkv.*mixed"):
        evaluate_measured_assignment(
            {"q": "A", "k": "B"},
            option_assignments={("qkv", "mixed"): {"q": "A", "k": "B"}},
            resources={("qkv", "uniform"): _resources()},
            fixed_assignment={}, fixed_resources=_resources(),
            slos=ServeSLOs(p95_ttft_ms=5), table_identity={})


@pytest.mark.parametrize("options,diagnostic", [
    (["--serve-dispatch-table", "old.json"], "mutually exclusive"),
    (["--serve-workload-mix", "prefill:a=1"], "mutually exclusive"),
    (["--slo-decode-p05-tps", "100"], "cannot certify"),
    (["--slo-prefill-p95-ttft-ms", "nan"], "positive and finite"),
])
def test_measured_cli_refuses_ambiguous_configuration(monkeypatch, capsys, options, diagnostic):
    monkeypatch.setattr(sys, "argv", ["allocator", "--probe", "unused.pkl",
        "--costs", "unused.pkl", "--layer-config", "unused-layer.json",
        "--pareto-csv", "unused-pareto.csv", "--measured-runtime-table", "unused.json",
        "--measured-runtime-context", "unused-context.json",
        "--slo-prefill-p95-ttft-ms", "5", *options])
    with pytest.raises(SystemExit, match="2"):
        allocator.main()
    assert diagnostic in capsys.readouterr().err


#: Format -> (predicted_dloss, prefill_ms) for the default one-unit fixture:
#: a same-byte pair where the slower rung has the lower loss.
DEFAULT_MENU = {"FP8_E4M3": (1.0, 8.0), "FP8_E5M2": (2.0, 2.0)}


def admit_synthetic_table(monkeypatch):
    """Stub ONLY the producer attestation for synthetic CLI fixtures.

    PQ #560 defect 3 refuses v1 tables at the pricing/budget consumers, so a
    synthetic v1 fixture reaches no downstream allocator mechanics on its own.
    The CLI tests in this file exercise mechanics *past* admission (selection,
    fixed charge, promotion, device constraint) — the gate itself is covered
    in `tests/test_runtime_admission_split.py`. The stub wraps the real
    loader, so parse, receipt-hash, cost-sha and context checks still run; it
    marks the parsed table admitted exactly as a passing v2 admission would.
    """
    from dataclasses import replace

    import prismaquant.native_row_admission as mrp
    real_load = mrp.load_measured_runtime_table

    def admitted_load(*args, **kwargs):
        table = real_load(*args, **kwargs)
        return replace(table,
                       runtime_provenance={"path": "synthetic", "sha256": "0" * 64},
                       native_rows_admitted=True, fixed_resources_admitted=True,
                       fixed_resources_refusal=None)

    monkeypatch.setattr(mrp, "load_measured_runtime_table", admitted_load)


@pytest.fixture(autouse=True)
def _synthetic_producer_admitted(monkeypatch):
    admit_synthetic_table(monkeypatch)


def _main_fixture(tmp_path, *, fixed_ms=0.0, units=("model.layers.0.self_attn.o_proj",),
                  menu=DEFAULT_MENU, target_bits="9", shape=(64, 64),
                  stats_extra=None, activation_max_abs=None, structure=None):
    """Synthetic probe/cost/table/context files plus the allocator argv.

    ``units`` are the Linears priced (each with the same ``menu``); ``menu``
    maps a registry format to its per-unit (predicted_dloss, prefill_ms).
    The defaults reproduce the original one-unit, two-format fixture exactly;
    ``tests/test_prefill_frontier.py`` passes several units and three formats
    to get a curve with more than one corner. Returns ``(name, argv)`` where
    ``name`` is the first unit, as before.
    """
    import torch
    from prismaquant.joint_aura import activation_identity, arithmetic_identity
    from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry
    from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA
    from prismaquant.cost_stage_checkpoint import canonical_json_sha256
    from prismaquant.measured_runtime_prices import SCHEMA, CONTEXT_SCHEMA

    units = list(units)
    name = units[0]
    formats = list(menu)
    n_params = shape[0] * shape[1]
    source_content = {"config": {"fixture": True}, "weight_map": {"fixture.weight": "fixture.weight"},
        "shards": [{"path": "/fixture/synthetic.safetensors", "size": 1, "sha256": "a" * 64}]}
    source_model = {"schema": STREAMED_MODEL_IDENTITY_SCHEMA, "source": "synthetic",
        "resolved_commit": None,
        "content_sha256": canonical_json_sha256(source_content, where="synthetic CLI fixture"),
        **source_content}
    arithmetic = arithmetic_identity(torch.float32)
    probe = {"schema": "prismaquant.joint_aura.probes.v2", "seed_base": 0,
             "n_probes": 3, "calibration_sha256": "c" * 64,
             "producer_source_sha256": "d" * 64, "source_model": source_model,
             "distribution": "rademacher", "normalization": "global_kl_fisher",
             "temperature": 1.0, "arithmetic": arithmetic}
    probe_sha = joint_identity_sha256(probe)
    rows_by_unit = {}
    for unit in units:
        rows = {}
        for fmt, (loss, _milliseconds) in menu.items():
            operator = {"schema": "prismaquant.joint_aura.operator.v2", "qname": unit,
                        "format": fmt, "probe_identity_sha256": probe_sha,
                        "source_weight": {"content_sha256": "a" * 64, "shape": list(shape),
                                          "dtype": "torch.float32", "logical_bytes": n_params * 4},
                        "rendered_weight": {"content_sha256": "b" * 64, "shape": list(shape),
                                            "dtype": "torch.float32", "logical_bytes": n_params * 4},
                        "activation": activation_identity(allocator.fr.get_format(fmt),
                                                          activation_max_abs or {}, unit),
                        "arithmetic": arithmetic}
            signed = math.sqrt(2 * loss)
            rows[fmt] = make_joint_aura_entry(operator_identity=operator, probe_identity=probe.copy(),
                signed_components=[dict(weight=signed, activation=0.0, mixed=0.0, total=signed)
                                   for _ in range(3)])
        rows_by_unit[unit] = rows
    probe_path, cost_path = tmp_path / "probe.pkl", tmp_path / "costs.pkl"
    probe_path.write_bytes(pickle.dumps({"stats": {unit: {
        "h_trace": 1.0, "n_params": n_params, "in_features": shape[1], "out_features": shape[0],
        **(stats_extra or {})}
        for unit in units}, "meta": {"model": None}}))
    cost_path.write_bytes(pickle.dumps({"costs": rows_by_unit,
        "meta": {"formats": formats}, "provenance": {"cost_mode": "aura",
            "joint_activation": True, "cost_currency": "joint_aura_predicted_dloss"}}))
    receipt = tmp_path / "synthetic-receipt.txt"
    receipt.write_text("Synthetic CPU test fixture, not GPU measurement evidence.\n")
    receipt_sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
    # The fixture declares a fixed device charge inline, and a charge composes
    # with the priced rows only under a named transient charge boundary.
    context = {"schema": CONTEXT_SCHEMA, "transient_charge_boundary": BOUNDARY_V1,
        "serving_context": {"platform": "sm_121", "structure": "dense", "residency": "resident",
                            "runtime_image": "fixture@sha256:" + "a" * 64, "execution_mode": "eager"},
        "gpu_identity": "synthetic", "runtime_sha256": "a" * 64,
        "source_sha256": source_model["content_sha256"], "calibration_sha256": "c" * 64,
        "prompt_tokens": 16, "batch_size": 1, "tensor_parallel": 1, "graph_mode": "eager",
        "operator_routes": {unit: {fmt: f"synthetic-{fmt}" for fmt in formats} for unit in units}}
    table_rows = []
    from prismaquant.allocator_candidates import serialized_candidate_payload
    for unit in units:
        for fmt, (_loss, milliseconds) in menu.items():
            serialized, _, _ = serialized_candidate_payload(
                allocator.fr.get_format(fmt), shape, qname=unit, structure=structure)
            table_rows.append({"unit": unit, "format": fmt,
                "binding": {"member_formats": {unit: fmt},
                    "member_operator_identity_sha256": {unit: rows_by_unit[unit][fmt]["joint_operator_identity_sha256"]},
                    "member_shapes": {unit: list(shape)}, "operator_route": context["operator_routes"][unit][fmt]},
                "resources": vars(_resources(prefill_ms=milliseconds, decode_ms=None,
                    serialized_bytes=serialized, resident_bytes=n_params * 4)),
                "prefill": {"method": "cuda_events", "samples_ms": [milliseconds] * 3,
                    "warmup_iterations": 3, "receipt_path": receipt.name, "receipt_sha256": receipt_sha},
                "decode": None})
    now = datetime.now(timezone.utc)
    table = {"schema": SCHEMA, "table_id": "synthetic-only", "status": "proposal_data",
        "composition": "sequential_operator_sum", "context": context,
        "cost_sha256": hashlib.sha256(cost_path.read_bytes()).hexdigest(),
        "measured_at": (now - timedelta(days=1)).isoformat(),
        "valid_until": (now + timedelta(days=1)).isoformat(), "fixed_assignment": {},
        "fixed_resources": vars(_resources(prefill_ms=fixed_ms)),
        "fixed_resources_receipt_path": receipt.name,
        "fixed_resources_receipt_sha256": receipt_sha, "rows": table_rows}
    table_path, context_path = tmp_path / "runtime.json", tmp_path / "context.json"
    table_path.write_text(json.dumps(table))
    context_path.write_text(json.dumps(context))
    argv = ["allocator", "--probe", str(probe_path), "--costs", str(cost_path),
        "--formats", ",".join(formats), "--allow-default-profile", "--target-bits", target_bits,
        "--pareto-targets", target_bits, "--layer-config", str(tmp_path / "layer.json"),
        "--pareto-csv", str(tmp_path / "pareto.csv"),
        "--pareto-output-dir", str(tmp_path / "seeds"),
        "--measured-runtime-table", str(table_path), "--measured-runtime-context", str(context_path),
        "--slo-prefill-p95-ttft-ms", "5"]
    return name, argv


def test_glm_attention_lift_offers_the_priced_class_menus(tmp_path, monkeypatch):
    monkeypatch.setenv("PRISMAQUANT_TESSERA_MENU", "research")
    monkeypatch.delenv("PRISMAQUANT_TESSERA_DEV_PIN", raising=False)
    kda = "model.language_model.layers.0.self_attn.o_proj"
    mla = "model.language_model.layers.3.self_attn.q_b_proj"
    kv = "model.language_model.layers.3.self_attn.kv_b_proj"
    indexer = "model.language_model.layers.3.self_attn.indexer.wq_b"
    e4m3, t16 = "TESSERA_E4M3_K1_R1024", "TESSERA_BF16_K1_R1792"
    _, argv = _main_fixture(tmp_path, units=(kda, mla, kv, indexer), shape=(256, 256),
        menu={e4m3: (0.2, 1), t16: (0.1, 1), "BF16": (0.0, 1)})
    cost_path = tmp_path / "costs.pkl"
    cost = pickle.loads(cost_path.read_bytes())
    del cost["costs"][kv][e4m3]
    cost_path.write_bytes(pickle.dumps(cost))
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {"num_hidden_layers": 4, "num_nextn_predict_layers": 0,
                        "layer_types": ["linear_attention"] * 3 + ["deepseek_sparse_attention"]},
    }))

    class BidsChecked(Exception):
        pass

    build = allocator.build_candidates

    def check_bids(*args, **kwargs):
        bids = build(*args, **kwargs).admitted
        assert {name: {bid.fmt for bid in rows} for name, rows in bids.items()} == {
            kda: {e4m3, t16, "BF16"}, mla: {e4m3, t16, "BF16"}, kv: {t16, "BF16"},
        }
        raise BidsChecked

    monkeypatch.setattr(allocator, "build_candidates", check_bids)
    with pytest.raises(BidsChecked):
        allocator.main([*argv[1:argv.index("--measured-runtime-table")],
            "--model-override", str(tmp_path), "--target-profile", "research",
            "--allow-pinned", "self_attn.o_proj,self_attn.q_b_proj,self_attn.kv_b_proj"])


def test_real_cli_selects_same_byte_faster_alternative(tmp_path, monkeypatch):
    name, argv = _main_fixture(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    allocator.main()
    result = json.loads((tmp_path / "layer.json").read_text())
    from prismaquant.layer_config import load_assignment
    assert load_assignment(tmp_path / "layer.json")[name] == "FP8_E5M2"
    verdict = result["__prismaquant__"]["serve_constraints"]
    assert verdict["predicted"]["operator_sum_prefill_ms"] == 2
    assert verdict["certifies_p95"] is False
    seeds = list((tmp_path / "seeds").glob("allocator_target_*.json"))
    assert seeds
    assert json.loads(seeds[0].read_text())["serve_constraints"]["certifies_end_to_end_slo"] is False


def test_real_cli_charges_fixed_runtime_before_search(tmp_path, monkeypatch):
    _, argv = _main_fixture(tmp_path, fixed_ms=4)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="measured runtime proposal infeasible"):
        allocator.main()
    assert not (tmp_path / "layer.json").exists()


def test_real_cli_without_measured_opt_in_keeps_quality_objective(tmp_path, monkeypatch):
    name, argv = _main_fixture(tmp_path)
    argv = argv[:argv.index("--measured-runtime-table")]
    monkeypatch.setattr(sys, "argv", argv)
    allocator.main()
    from prismaquant.layer_config import load_assignment
    assert load_assignment(tmp_path / "layer.json")[name] == "FP8_E4M3"
    meta = json.loads((tmp_path / "layer.json").read_text())["__prismaquant__"]
    assert "measured_runtime_search" not in meta
    assert "serve_constraints" not in meta


def test_real_cli_refuses_promotion_of_priced_proposal(tmp_path, monkeypatch):
    name, argv = _main_fixture(tmp_path)
    def change_format(assignment, *args, **kwargs):
        return {**assignment, name: "FP8_E4M3"}
    monkeypatch.setattr(assignment_space, "promote_serving_units", change_format)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="promotion changed a measured runtime proposal"):
        allocator.main()
    assert not (tmp_path / "layer.json").exists()


def test_real_cli_refuses_mismatched_fixed_auxiliary_assignment(tmp_path, monkeypatch):
    _, argv = _main_fixture(tmp_path)
    path = tmp_path / "runtime.json"
    payload = json.loads(path.read_text())
    payload["fixed_assignment"] = {"mtp.head": "BF16"}
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="fixed auxiliary assignment differs"):
        allocator.main()
    assert not (tmp_path / "layer.json").exists()


def test_real_cli_uses_resident_bytes_in_device_constraint(tmp_path, monkeypatch):
    _, argv = _main_fixture(tmp_path)
    # Wire payload is 4352 bytes; terminal resident weights are 16384.
    monkeypatch.setattr(sys, "argv", argv + ["--serve-device-budget-bytes", "10000"])
    with pytest.raises(SystemExit, match="measured runtime proposal infeasible"):
        allocator.main()
    assert not (tmp_path / "layer.json").exists()


@pytest.mark.parametrize("field", ["source_sha256", "calibration_sha256"])
def test_real_cli_binds_expected_context_to_joint_cost_evidence(tmp_path, monkeypatch, field):
    _, argv = _main_fixture(tmp_path)
    table_path, context_path = tmp_path / "runtime.json", tmp_path / "context.json"
    table, context = json.loads(table_path.read_text()), json.loads(context_path.read_text())
    context[field] = "f" * 64
    table["context"] = context
    context_path.write_text(json.dumps(context))
    table_path.write_text(json.dumps(table))
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="source/calibration differs from the joint AURA"):
        allocator.main()
    assert not (tmp_path / "layer.json").exists()


def test_real_cli_rejects_cost_bytes_swapped_between_admission_and_parsing(tmp_path, monkeypatch):
    """Restoring admitted bytes after parsing must not authenticate different prices."""
    from prismaquant import native_row_admission
    from prismaquant.joint_aura_rows import make_joint_aura_entry

    name, argv = _main_fixture(tmp_path)
    cost_path = tmp_path / "costs.pkl"
    admitted_bytes = cost_path.read_bytes()
    changed = pickle.loads(admitted_bytes)
    row = changed["costs"][name]["FP8_E5M2"]
    changed["costs"][name]["FP8_E5M2"] = make_joint_aura_entry(
        operator_identity=row["joint_operator_identity"],
        probe_identity=row["probe_identity"],
        signed_components=[dict(weight=6.0, activation=0.0, mixed=0.0, total=6.0)] * 3,
    )
    changed_bytes = pickle.dumps(changed)
    assert hashlib.sha256(changed_bytes).digest() != hashlib.sha256(admitted_bytes).digest()
    real_admit = native_row_admission.load_measured_runtime_table
    real_load = pickle.load

    def admit_then_replace(*args, **kwargs):
        table = real_admit(*args, **kwargs)
        cost_path.write_bytes(changed_bytes)
        return table

    def parse_then_restore(stream, *args, **kwargs):
        value = real_load(stream, *args, **kwargs)
        if getattr(stream, "name", None) == str(cost_path):
            # Simulate an in-place writer restoring the admitted file between
            # the vulnerable parser's first read and its later hash read.
            cost_path.write_bytes(admitted_bytes)
        return value

    monkeypatch.setattr(native_row_admission, "load_measured_runtime_table", admit_then_replace)
    monkeypatch.setattr(pickle, "load", parse_then_restore)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="cost payload changed after measured runtime admission"):
        allocator.main()
    assert not (tmp_path / "layer.json").exists()
