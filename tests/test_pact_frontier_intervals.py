"""PQ #1659: frontier materiality comes from real bootstrap intervals.

A sweep replay attaches the ``prismaquant.pact_selection.v1`` record, and the
record's intervals reproduce from the receipts' own repeated samples at a
fixed seed. CPU-only; the sample counts are tiny on purpose.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
from datetime import datetime, timedelta, timezone

import pytest

from prismaquant import allocator, prefill_frontier

from prismaquant.layer_config import _pact_selection_claim
from prismaquant.measured_runtime_prices import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_SEED,
    CONTEXT_SCHEMA,
    PROVENANCE_CONTEXT_SCHEMA,
    PROVENANCE_IDENTITY_KIND,
    PROVENANCE_TABLE_SCHEMA,
    SCHEMA,
    SHAPE_ONLY_SCOPE,
    RuntimePriceError,
    bootstrap_sum,
)
from prismaquant.pact_selection import (
    select_pact,
    validate_pact_selection,
)
from prismaquant.prefill_frontier import (
    PrefillFrontierError,
    _select,
    sweep_selection_points,
)

#: Two priced rows, thirty repeated samples each, fixed for every test here.
SAMPLES = [[100.0 + 0.1 * i for i in range(30)],
           [50.0 + 0.05 * i for i in range(30)]]
DRAWS = 2000
TABLE = {"table_id": "interval-test-table", "sha256": "0" * 64}


@pytest.fixture(scope="module")
def bootstrap():
    return bootstrap_sum(SAMPLES, draws=DRAWS, seed=BOOTSTRAP_SEED)


CURVE_MENU = {"FP8_E4M3": (1.0, 8.0), "FP8_E5M2": (2.0, 2.0), "NVFP4": (4.0, 1.0)}
UNITS = tuple(f"model.layers.{layer}.self_attn.o_proj" for layer in range(3))


def _resources(**updates):
    return dict(prefill_ms=0.0, decode_ms=0.0, serialized_bytes=0, resident_bytes=0,
                activation_bytes=0, peak_scratch_bytes=0, kv_bytes=0) | updates


def _curve_inputs():
    import torch
    from prismaquant.allocator_candidates import serialized_candidate_payload
    from prismaquant.cost_stage_checkpoint import canonical_json_sha256
    from prismaquant.joint_aura import activation_identity, arithmetic_identity
    from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry
    from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA
    from prismaquant.transient_charge_boundary import BOUNDARY_V1

    formats = list(CURVE_MENU)
    shape = (64, 64)
    content = {"config": {"fixture": True}, "weight_map": {"fixture.weight": "fixture.weight"},
               "shards": [{"path": "/fixture/synthetic.safetensors", "size": 1, "sha256": "a" * 64}]}
    source = {"schema": STREAMED_MODEL_IDENTITY_SCHEMA, "source": "synthetic",
              "resolved_commit": None, **content,
              "content_sha256": canonical_json_sha256(content, where="synthetic CLI fixture")}
    arithmetic = arithmetic_identity(torch.float32)
    probe = {"schema": "prismaquant.joint_aura.probes.v2", "seed_base": 0,
             "n_probes": 3, "calibration_sha256": "c" * 64,
             "producer_source_sha256": "d" * 64, "source_model": source,
             "distribution": "rademacher", "normalization": "global_kl_fisher",
             "temperature": 1.0, "arithmetic": arithmetic}
    context = {"schema": CONTEXT_SCHEMA, "transient_charge_boundary": BOUNDARY_V1,
               "serving_context": {"platform": "sm_121", "structure": "dense", "residency": "resident",
                                   "runtime_image": "fixture@sha256:" + "a" * 64, "execution_mode": "eager"},
               "gpu_identity": "synthetic", "runtime_sha256": "a" * 64,
               "source_sha256": source["content_sha256"], "calibration_sha256": "c" * 64,
               "prompt_tokens": 16, "batch_size": 1, "tensor_parallel": 1, "graph_mode": "eager",
               "operator_routes": {unit: {fmt: f"synthetic-{fmt}" for fmt in formats} for unit in UNITS}}
    receipt = b"Synthetic CPU test fixture, not GPU measurement evidence.\n"
    receipt_sha = hashlib.sha256(receipt).hexdigest()
    costs = {unit: {} for unit in UNITS}
    rows = []
    for unit in UNITS:
        for fmt, (loss, milliseconds) in CURVE_MENU.items():
            spec = allocator.fr.get_format(fmt)
            operator = {"schema": "prismaquant.joint_aura.operator.v2", "qname": unit,
                        "format": fmt, "probe_identity_sha256": joint_identity_sha256(probe),
                        "source_weight": {"content_sha256": "a" * 64, "shape": list(shape),
                                          "dtype": "torch.float32", "logical_bytes": 16384},
                        "rendered_weight": {"content_sha256": "b" * 64, "shape": list(shape),
                                            "dtype": "torch.float32", "logical_bytes": 16384},
                        "activation": activation_identity(spec, {}, unit), "arithmetic": arithmetic}
            component = dict(weight=math.sqrt(2 * loss), activation=0.0,
                             mixed=0.0, total=math.sqrt(2 * loss))
            entry = make_joint_aura_entry(operator_identity=operator, probe_identity=probe,
                                         signed_components=[component.copy() for _ in range(3)])
            costs[unit][fmt] = entry
            serialized, _, _ = serialized_candidate_payload(spec, shape, qname=unit)
            rows.append({"unit": unit, "format": fmt,
                "binding": {"member_formats": {unit: fmt}, "member_shapes": {unit: list(shape)},
                    "member_operator_identity_sha256": {unit: entry["joint_operator_identity_sha256"]},
                    "operator_route": context["operator_routes"][unit][fmt]},
                "resources": _resources(prefill_ms=milliseconds, decode_ms=None,
                                        serialized_bytes=serialized, resident_bytes=16384),
                "prefill": {"method": "cuda_events", "samples_ms": [milliseconds] * 3,
                    "warmup_iterations": 3, "receipt_path": "synthetic-receipt.txt",
                    "receipt_sha256": receipt_sha}, "decode": None})
    probe_bytes = pickle.dumps({"stats": {unit: {"h_trace": 1.0, "n_params": 4096,
        "in_features": 64, "out_features": 64} for unit in UNITS}, "meta": {"model": None}})
    cost_bytes = pickle.dumps({"costs": costs, "meta": {"formats": formats},
        "provenance": {"cost_mode": "aura", "joint_activation": True,
                       "cost_currency": "joint_aura_predicted_dloss"}})
    now = datetime.now(timezone.utc)
    table = {"schema": SCHEMA, "table_id": "synthetic-only", "status": "proposal_data",
             "composition": "sequential_operator_sum", "context": context,
             "cost_sha256": hashlib.sha256(cost_bytes).hexdigest(),
             "measured_at": (now - timedelta(days=1)).isoformat(),
             "valid_until": (now + timedelta(days=1)).isoformat(), "fixed_assignment": {},
             "fixed_resources": _resources(), "fixed_resources_receipt_path": "synthetic-receipt.txt",
             "fixed_resources_receipt_sha256": receipt_sha, "rows": rows}
    return (("probe.pkl", probe_bytes), ("costs.pkl", cost_bytes),
            ("synthetic-receipt.txt", receipt), ("runtime.json", json.dumps(table).encode()),
            ("context.json", json.dumps(context).encode()))


def _curve_fixture(tmp_path):
    for name, content in _curve_inputs():
        (tmp_path / name).write_bytes(content)
    return UNITS[0], ["--probe", str(tmp_path / "probe.pkl"), "--costs", str(tmp_path / "costs.pkl"),
        "--formats", ",".join(CURVE_MENU), "--allow-default-profile", "--target-bits", "9",
        "--pareto-targets", "9", "--layer-config", str(tmp_path / "layer.json"),
        "--pareto-csv", str(tmp_path / "pareto.csv"), "--pareto-output-dir", str(tmp_path / "seeds"),
        "--measured-runtime-table", str(tmp_path / "runtime.json"),
        "--measured-runtime-context", str(tmp_path / "context.json")]


D37 = ("no qualified recomputable full-engine resource partition: "
       "the table declares no transient charge boundary, so no candidate activation or "
       "scratch term may be compared to a priced row")


def _stand_in_for_the_gates(monkeypatch):
    """Control native-row admission and the fixed-resource refusal for this fixture."""
    import prismaquant.native_row_admission as rp

    monkeypatch.setattr(rp, "load_runtime_relation", lambda *a, **k: {"relation": True})
    monkeypatch.setattr(rp, "admit_native_rows", lambda table, relation: None)

    def fixed(table, relation):
        raise RuntimePriceError(D37)

    monkeypatch.setattr(rp, "admit_fixed_resources", fixed)


def _promote_to_v2(tmp_path):
    """Re-emit the curve fixture's table at the v2 schema, numbers unchanged."""
    context_path, table_path = tmp_path / "context.json", tmp_path / "runtime.json"
    context = json.loads(context_path.read_text())
    context["schema"] = PROVENANCE_CONTEXT_SCHEMA
    context["runtime_identity_kind"] = PROVENANCE_IDENTITY_KIND
    context_path.write_text(json.dumps(context))
    table = json.loads(table_path.read_text())
    table["schema"] = PROVENANCE_TABLE_SCHEMA
    table["context"] = context
    table["runtime_provenance"] = {"path": "relation.json", "sha256": "e" * 64}
    table["native_receipt_bindings"] = []
    table_path.write_text(json.dumps(table))


def _sweep(tmp_path, allocator_argv):
    output = tmp_path / "frontier.json"
    argv = ["--slo-grid", "auto", "--output", str(output), "--", *allocator_argv,
            "--measured-runtime-fixed-scope", SHAPE_ONLY_SCOPE]
    code = prefill_frontier.main(argv)
    return code, json.loads(output.read_text())


def _v2_sweep_fixture(tmp_path, monkeypatch):
    _, allocator_argv = _curve_fixture(tmp_path)
    _promote_to_v2(tmp_path)
    _stand_in_for_the_gates(monkeypatch)
    return allocator_argv


def _replay(tmp_path, point, output):
    assert prefill_frontier.main([
        "replay", "--frontier", str(tmp_path / "frontier.json"),
        "--assignment-sha256", point["assignment_sha256"],
        "--layer-config", str(output),
    ]) == 0
    return json.loads(output.read_text())


def _interval_point(point_id, sha, time_ms, boot, dloss, nbytes=1000):
    return {
        "point_id": point_id,
        "assignment_sha256": sha,
        "bytes": nbytes,
        "time_ms": time_ms,
        "time_interval_ms": [boot["p2.5"], boot["p97.5"]],
        "predicted_dloss": dloss,
        "kernel_lanes": None,
        "time_samples": {"samples_per_row": list(boot["samples_per_row"]),
                         "distinct_measurements": None},
    }


def test_same_seed_same_interval():
    first = bootstrap_sum(SAMPLES, draws=DRAWS, seed=BOOTSTRAP_SEED)
    second = bootstrap_sum(SAMPLES, draws=DRAWS, seed=BOOTSTRAP_SEED)
    assert first == second
    assert first["confidence"] == BOOTSTRAP_CONFIDENCE == 0.95
    assert first["samples_per_row"] == [30, 30]
    assert first["p2.5"] < first["p50"] < first["p97.5"]


def test_repeated_samples_resolve_material_never_unresolved(bootstrap):
    boot = bootstrap
    spread = boot["p97.5"] - boot["p2.5"]
    fast = _interval_point("fast", "a" * 64, boot["p50"], boot, 0.5)
    # The accurate endpoint sits ten interval-widths above the fast one.
    slow_center = boot["p50"] + 10 * spread
    slow = _interval_point(
        "best", "b" * 64, slow_center,
        {"p2.5": slow_center - spread / 2, "p97.5": slow_center + spread / 2,
         "samples_per_row": [30, 30]},
        0.1)
    record = _select([fast, slow], regime_m=2048, table_identity=TABLE,
                     frontier_scope="test_scope", draws=DRAWS, seed=BOOTSTRAP_SEED)
    assert record["materiality"]["verdict"] == "material"
    validate_pact_selection(record, require_resolved=True)


def test_repeated_samples_resolve_flat_never_unresolved(bootstrap):
    boot = bootstrap
    spread = boot["p97.5"] - boot["p2.5"]
    fast = _interval_point("fast", "a" * 64, boot["p50"], boot, 0.5)
    # Same interval, a quarter-width apart: distinct endpoints, overlapping bounds.
    best = _interval_point("best", "b" * 64, boot["p50"] + spread / 4, boot, 0.1)
    record = _select([fast, best], regime_m=2048, table_identity=TABLE,
                     frontier_scope="test_scope", draws=DRAWS, seed=BOOTSTRAP_SEED)
    assert record["materiality"]["verdict"] == "flat"
    validate_pact_selection(record, require_resolved=True)


def test_record_carries_time_samples_and_interval_provenance(bootstrap):
    boot = bootstrap
    points = [_interval_point("fast", "a" * 64, boot["p50"], boot, 0.5),
              _interval_point("best", "b" * 64, boot["p50"] + 1.0, boot, 0.1)]
    record = _select(points, regime_m=2048, table_identity=TABLE,
                     frontier_scope="test_scope", draws=DRAWS, seed=BOOTSTRAP_SEED)
    assert record["time_axis"]["interval"] == {
        "method": "per_shape_bootstrap_sum_v1",
        "confidence": BOOTSTRAP_CONFIDENCE, "draws": DRAWS, "seed": BOOTSTRAP_SEED}
    for entry in record["roster"]:
        assert entry["time_samples"] == {
            "samples_per_row": [30, 30], "distinct_measurements": None}


def test_sweep_point_without_bootstrap_raises():
    point = {"feasible": True, "assignment_sha256": "c" * 64,
             "payload_bytes": 1000, "attained_prefill_ms": 150.0,
             "attained_prefill_ms_bootstrap": None,
             "predicted_dloss": 0.2}
    with pytest.raises(PrefillFrontierError, match="carries no prefill bootstrap interval"):
        sweep_selection_points([point])


def test_sweep_selection_dedupes_by_digest_keeps_feasible_only(bootstrap):
    boot = bootstrap
    blob = {"attained_prefill_ms_bootstrap": dict(
        boot, samples_per_row=list(boot["samples_per_row"])),
        "predicted_dloss": 0.2}
    tight = {"feasible": True, "assignment_sha256": "d" * 64,
             "payload_bytes": 1000, "attained_prefill_ms": 150.0, **blob}
    loose = dict(tight, attained_prefill_ms=999.0)
    refused = dict(tight, feasible=False, assignment_sha256="e" * 64)
    # Points arrive tightest-SLO first, so the first occurrence stands for the digest.
    selected = sweep_selection_points([tight, refused, loose])
    assert [p["assignment_sha256"] for p in selected] == ["d" * 64]
    assert selected[0]["time_ms"] == 150.0


def test_sweep_replay_attaches_record_and_passes_claim(tmp_path, monkeypatch):
    allocator_argv = _v2_sweep_fixture(tmp_path, monkeypatch)
    code, doc = _sweep(tmp_path, allocator_argv)
    assert code == 0
    assert doc["regime_m"] >= 1
    selection = doc["pact_selection"]
    validate_pact_selection(selection, require_resolved=True)
    assert selection["time_axis"]["interval"]["seed"] == BOOTSTRAP_SEED
    point = next(p for p in doc["points"] if p["feasible"])
    result = _replay(tmp_path, point, tmp_path / "replayed.json")
    from prismaquant.layer_config import LAYER_CONFIG_META_KEY
    meta = result[LAYER_CONFIG_META_KEY]
    replay = meta["prefill_frontier_replay"]
    assert replay["pact_selection_sha256"] == selection["identity_sha256"]
    assert meta["pact_selection"]["identity_sha256"] == selection["identity_sha256"]
    assert _pact_selection_claim(meta["pact_selection"], replay)["identity_sha256"] == \
        selection["identity_sha256"]


def test_select_pact_without_time_interval_stays_unresolved_capable():
    # The shared selector did not lose its old shape: no interval named, no
    # samples carried, and the record still validates on its own terms.
    points = [{"point_id": "p1", "assignment_sha256": "f" * 64, "bytes": 100,
               "time_ms": 10.0, "time_interval_ms": [9.0, 11.0],
               "predicted_dloss": 0.3, "kernel_lanes": None}]
    record = select_pact(points, regime_m=8, table_identity=TABLE,
                         frontier_scope="legacy_scope")
    assert record["time_axis"]["interval"] is None
    assert record["roster"][0]["time_samples"] is None
    validate_pact_selection(record)
