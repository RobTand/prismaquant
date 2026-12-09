"""The paired-family transfer evaluator must stay prospective and receipted."""
import hashlib
import json
from pathlib import Path

import pytest

from experiments.sparse_rate_adaptive import CURRENCY, CURVE_SCHEMA, MEASUREMENT_PLAN_SCHEMA
from experiments.sparse_rate_family_transfer import (
    FamilyTransferError, audit_predictions, freeze_protocol, seal_predictions,
)
import numpy as np
from experiments.sparse_rate_context import (
    CONTEXT_MODELS, RHI, RLO, predict_context_surface,
)
from experiments.sparse_rate_gridbook_transfer import RANCHOR, anchored_prediction, floor_mixture, log_chord, rate_features
from prismaquant.anchored_shape import (
    AnchoredShapeError, fit_anchor_correction, fit_centered_log_shape,
    LogShapeObservation, predict_anchored,
)
from experiments.sparse_rate_adaptive import CAPS, error_metrics, evaluate_curve, fixed_schedule, validate_curve, policy_caps, study_plan
import shutil
import sys
from experiments import sparse_rate_allocation_audit as audit
from experiments.sparse_rate_study_seal import StudySealError, create_seal
from itertools import combinations
import math
import experiments.sparse_rate_curve_oracle as oracle
from experiments.sparse_rate_curve_oracle import minimum_anchors
from prismaquant.adaptive_anchored_shape import _predict_between
from experiments.sparse_rate_models import ONE_MODELS, SCHEMA, TWO_MODELS, one_predict, two_predict, validate_choice, validate_dataset
import importlib.util
import pickle
import subprocess
from types import SimpleNamespace
from experiments.sparse_rate_dataset import DATASET_NAME, MANIFEST_NAME, SparseRateDatasetError, build_snapshot
from experiments.sparse_rate_allocation_audit import AllocationAuditError, audit_model


def _write(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return str(path)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _plan(tmp_path, role, family, rates, *, terminal=False):
    activation = "fp8_per_token_dynamic" if family == "TESSERA_E4M3_K1" else (
        "bf16_unquantized" if family == "TESSERA_BF16_K1" else "e2m1_group16_ue4m3_static")
    value = {"schema": MEASUREMENT_PLAN_SCHEMA, "status": "frozen_before_measurement",
             "measurement_kind": "measured", "currency": CURRENCY, "curve_id": role,
             "qname": "model.layers.20.down_proj", "family": family,
             "activation_contract": activation, "legal_rates": rates, "audit_regions": {},
             "source_identity": {"model": "fixture", "weight_identity": {"x": 1}, "producer": "fixture"},
             "calibration_identity": {"capture": "fixture"},
             "recipe_identity": {"family": family, "terminal": terminal}}
    path = tmp_path / f"{role}.plan.json"
    _write(path, value)
    return path, value


def _curve(tmp_path, plan_path, plan, values):
    receipts = []
    for rate, value in zip(plan["legal_rates"], values):
        receipt = tmp_path / f"{plan['curve_id']}-{rate}.receipt.json"
        _write(receipt, {"curve_id": plan["curve_id"], "measurement_plan_sha256": _sha(plan_path),
                         "rate": rate, "value": value, "kind": "measured"})
        receipts.append({"rate": rate, "value": value, "kind": "measured", "path": str(receipt), "sha256": _sha(receipt)})
    curve = {key: plan[key] for key in ("currency", "curve_id", "qname", "family", "activation_contract",
             "source_identity", "calibration_identity", "recipe_identity", "legal_rates", "audit_regions")}
    curve.update(schema=CURVE_SCHEMA, measurement_kind="measured", rates=plan["legal_rates"],
                 values=values, receipts=receipts,
                 measurement_plan={"path": str(plan_path), "sha256": _sha(plan_path)})
    path = tmp_path / f"{plan['curve_id']}.curve.json"
    _write(path, curve)
    return path


def _replace_curve_value(curve_path, index, value):
    """Rewrite a fixture curve and its individual receipt consistently."""
    curve = json.loads(curve_path.read_text())
    receipt = Path(curve["receipts"][index]["path"])
    record = json.loads(receipt.read_text())
    record["value"] = value
    _write(receipt, record)
    curve["values"][index] = value
    curve["receipts"][index]["value"] = value
    curve["receipts"][index]["sha256"] = _sha(receipt)
    _write(curve_path, curve)


@pytest.fixture
def fixture(tmp_path):
    specs = {
        "bf_source": ("TESSERA_BF16_K1", [832, 833, 834], False, [10.0, 8.0, 6.0]),
        "e4_left": ("TESSERA_E4M3_K1", [832], False, [14.0]),
        "e4_right": ("TESSERA_E4M3_K1", [834], False, [10.0]),
        "e4_interior": ("TESSERA_E4M3_K1", [833], False, [12.0]),
        "e2_left": ("TESSERA_E2M1_K2", [832], False, [20.0]),
        "e2_right": ("TESSERA_E2M1_K2", [895], False, [11.0]),
        "e2_interior": ("TESSERA_E2M1_K2", [833, 894], False, [19.9, 11.1]),
        "e2_terminal": ("TESSERA_E2M1_K2", [896], True, [99.0]),
    }
    plans, curves = {}, {}
    for role, (family, rates, terminal, values) in specs.items():
        plan_path, plan = _plan(tmp_path, role, family, rates, terminal=terminal)
        plans[role] = str(plan_path); curves[role] = str(_curve(tmp_path, plan_path, plan, values))
    protocol = tmp_path / "protocol.json"
    freeze_protocol(plans, protocol)
    return protocol, curves


def test_sealer_accepts_only_endpoint_inputs_and_uses_fixed_e4_forms(fixture, tmp_path):
    protocol, curves = fixture
    out = tmp_path / "e4.seal.json"
    with pytest.raises(FamilyTransferError, match="exactly its endpoint"):
        seal_predictions(protocol, "e4", {"bf_source": curves["bf_source"],
                                            "e4_left": curves["e4_left"],
                                            "e4_right": curves["e4_right"],
                                            "e4_interior": curves["e4_interior"]}, out)
    seal = seal_predictions(protocol, "e4", {key: curves[key] for key in ("bf_source", "e4_left", "e4_right")}, out)
    middle = seal["predictions"][1]
    assert middle == {"rate": 833, "affine_bf_from_paired_endpoints": 12.0,
                      "rate_linear_delta_from_bf": 12.0}
    assert seal["inputs"].keys() == {"bf_source", "e4_left", "e4_right"}
    audit = audit_predictions(protocol, out,
                              {key: curves[key] for key in ("bf_source", "e4_left", "e4_right")},
                              {"e4_interior": curves["e4_interior"]}, tmp_path / "e4.audit.json")
    assert set(audit["metrics"]) == {"affine_bf_from_paired_endpoints", "rate_linear_delta_from_bf"}


def test_audit_rechecks_input_bytes_and_never_mixes_the_e2_terminal(fixture, tmp_path):
    protocol, curves = fixture
    seal_path = tmp_path / "e2.seal.json"
    seal = seal_predictions(protocol, "e2", {key: curves[key] for key in ("e2_left", "e2_right")}, seal_path)
    assert [row["rate"] for row in seal["predictions"]] == [832, 833, 894, 895]
    audit = audit_predictions(protocol, seal_path,
                              {key: curves[key] for key in ("e2_left", "e2_right")},
                              {key: curves[key] for key in ("e2_interior", "e2_terminal")},
                              tmp_path / "e2.audit.json")
    assert audit["unseen_only"] is True
    assert audit["terminal"]["prediction"] is None
    with open(curves["e2_left"], "a") as handle:
        handle.write(" ")
    with pytest.raises(FamilyTransferError, match="sealed source curve bytes changed"):
        audit_predictions(protocol, seal_path,
                          {key: curves[key] for key in ("e2_left", "e2_right")},
                          {key: curves[key] for key in ("e2_interior", "e2_terminal")},
                          tmp_path / "tampered.audit.json")


def test_resealed_prediction_roster_tamper_and_wrong_preselection_are_refused(fixture, tmp_path):
    protocol, curves = fixture
    seal_path = tmp_path / "e2.seal.json"
    seal_predictions(protocol, "e2", {key: curves[key] for key in ("e2_left", "e2_right")}, seal_path)
    seal = json.loads(seal_path.read_text())
    seal["predictions"].pop()
    seal.pop("seal_sha256")
    seal["seal_sha256"] = hashlib.sha256(json.dumps(
        seal, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    _write(seal_path, seal)
    with pytest.raises(FamilyTransferError, match="prediction roster"):
        audit_predictions(protocol, seal_path,
                          {key: curves[key] for key in ("e2_left", "e2_right")},
                          {key: curves[key] for key in ("e2_interior", "e2_terminal")},
                          tmp_path / "bad-roster.audit.json")

    root = Path(curves["bf_source"]).parent
    plans = {role: str(root / f"{role}.plan.json") for role in (
        "bf_source", "e4_left", "e4_right", "e4_interior", "e2_left", "e2_right", "e2_interior", "e2_terminal")}
    selection = {"schema": "prismaquant.family_transfer_preselection.v1",
                 "status": "frozen_before_new_dense_measurements", "research_only": True,
                 "qname": "wrong.linear", "measurement_plans": {
                     role: {"path": path, "sha256": _sha(path)} for role, path in plans.items()}}
    selection_path = root / "bad-preselection.json"; _write(selection_path, selection)
    with pytest.raises(FamilyTransferError, match="preselection"):
        freeze_protocol(plans, root / "bad-protocol.json", preselection_path=selection_path)


def test_sealer_refuses_a_fixed_secondary_formula_that_becomes_nonpositive(fixture, tmp_path):
    protocol, curves = fixture
    # All measured source and endpoint values remain valid.  The fixed delta
    # form itself is what becomes negative at the unseen BF interior.
    _replace_curve_value(Path(curves["bf_source"]), 1, 0.1)
    _replace_curve_value(Path(curves["e4_left"]), 0, 0.1)
    _replace_curve_value(Path(curves["e4_right"]), 0, 0.1)
    with pytest.raises(FamilyTransferError, match="nonpositive"):
        seal_predictions(protocol, "e4", {key: curves[key] for key in
                                             ("bf_source", "e4_left", "e4_right")},
                         tmp_path / "nonpositive.seal.json")


# Moved from test_sparse_rate_context (PQ #6031).
# Synthetic contracts for contextual sparse-rate surfaces.
RATES = np.asarray([RLO, 896, 960, 1037, RHI], dtype=np.int64)


def _data(layers=12, experts=2):
    rows = []
    for layer in range(layers):
        for expert in range(experts):
            stem = f"model.layers.{layer}.mlp.experts.{expert}"
            support = 1 + layer * 7 + expert
            # The modulo component makes sibling context informative beyond a
            # smooth layer trend, the down endpoints, and token support.
            gate_level = (-6.0 - .03 * layer - .02 * expert
                          + .12 * ((layer + 3 * expert) % 5))
            gate_slope = -2.1 + .01 * layer
            for structure, level, slope in (
                ("gate_proj", gate_level, gate_slope),
                ("up_proj", gate_level - .1, gate_slope + .04),
                ("down_proj", -7.0 - .02 * layer, -2.7 + .015 * layer),
            ):
                values = []
                sibling_signal = gate_level + .7 * gate_slope
                for rate in RATES:
                    t = (rate - RLO) / (RHI - RLO)
                    correction = (.05 + .004 * level - .009 * slope
                                  + .006 * np.log1p(support) + .003 * layer
                                  + .012 * sibling_signal + .02 * t)
                    values.append(np.exp2(level + (t - .5) * slope
                                          + t * (1 - t) * correction))
                rows.append((f"{stem}.{structure}", layer, structure, support, values))
    return {
        "values": np.asarray([row[4] for row in rows]),
        "qnames": np.asarray([row[0] for row in rows]),
        "families": np.asarray(["F"] * len(rows)),
        "activation_contracts": np.asarray(["A"] * len(rows)),
        "roles": np.asarray(["expert"] * len(rows)),
        "structures": np.asarray([row[2] for row in rows]),
        "rows": np.asarray([4096] * len(rows)),
        "cols": np.asarray([2048] * len(rows)),
        "layers": np.asarray([row[1] for row in rows]),
        "counts": np.asarray([row[3] for row in rows]),
    }


def _masks(data):
    down = data["structures"] == "down_proj"
    train = data["layers"] < 10
    target = data["layers"] >= 10
    return train, target, down


def test_context_models_preserve_endpoints_and_predict_arbitrary_interior_rates():
    data = _data()
    train, target, down = _masks(data)
    for model in CONTEXT_MODELS:
        predicted = predict_context_surface(model, data, RATES, train, target, down)
        selected = target & down
        np.testing.assert_array_equal(predicted[selected, 0], data["values"][selected, 0])
        np.testing.assert_array_equal(predicted[selected, -1], data["values"][selected, -1])
        np.testing.assert_allclose(predicted[selected, 1:-1], data["values"][selected, 1:-1],
                                   rtol=2e-3, atol=0)
        assert np.isnan(predicted[~selected]).all()


def test_target_interior_truth_and_sibling_interiors_do_not_enter_prediction():
    data = _data()
    train, target, down = _masks(data)
    baseline = predict_context_surface(
        "context_siblings", data, RATES, train, target, down,
    )
    changed = {key: value.copy() for key, value in data.items()}
    # Change every target interior, including the gate/up siblings.  Endpoint
    # values remain the only permitted target-fold observations.
    changed["values"][target, 1:-1] *= np.asarray([1e8, 1e-8, 1e6])
    replay = predict_context_surface(
        "context_siblings", changed, RATES, train, target, down,
    )
    np.testing.assert_array_equal(replay, baseline)


def test_nonpilot_training_layer_interiors_do_not_expand_the_fit():
    data = _data()
    _train, target, down = _masks(data)
    # Simulate a bounded shared panel: only layers 0..7 are selected pilots;
    # layers 8..9 are development data available to the driver but absent
    # from both the fitting and target masks for this call.
    pilots = data["layers"] < 8
    baseline = predict_context_surface(
        "context_siblings", data, RATES, pilots, target, down,
    )
    changed = {key: value.copy() for key, value in data.items()}
    nonpilot = (data["layers"] >= 8) & (data["layers"] < 10)
    changed["values"][nonpilot, 1:-1] *= np.asarray([1e7, 1e-7, 1e5])
    replay = predict_context_surface(
        "context_siblings", changed, RATES, pilots, target, down,
    )
    np.testing.assert_array_equal(replay, baseline)


def test_sibling_model_reads_endpoint_context_that_self_model_does_not():
    data = _data()
    train, target, down = _masks(data)
    self_before = predict_context_surface("context_self", data, RATES, train, target, down)
    sibling_before = predict_context_surface("context_siblings", data, RATES, train, target, down)
    changed = {key: value.copy() for key, value in data.items()}
    sibling_target = target & ~down
    changed["values"][sibling_target, 0] *= 4.0
    changed["values"][sibling_target, -1] *= .25
    self_after = predict_context_surface("context_self", changed, RATES, train, target, down)
    sibling_after = predict_context_surface("context_siblings", changed, RATES, train, target, down)
    np.testing.assert_array_equal(self_after, self_before)
    assert not np.array_equal(sibling_after, sibling_before)


def test_context_fit_refuses_cross_segment_training():
    data = _data()
    train, target, down = _masks(data)
    mixed = down.copy()
    mixed[np.flatnonzero(data["structures"] == "gate_proj")[0]] = True
    with np.testing.assert_raises_regex(ValueError, "crosses dataset field 'structures'"):
        predict_context_surface("context_self", data, RATES, train, target, mixed)


# Moved from test_sparse_rate_gridbook_transfer (PQ #6031).
# Numerical contracts for the development-only Gridbook transfer replay.
GRIDBOOK_RATES = np.asarray([RLO, 864, 896, RANCHOR, 1024, RHI], dtype=np.int64)


@pytest.fixture(scope="module")
def curves():
    values = np.empty((12, len(GRIDBOOK_RATES)))
    for unit in range(len(values)):
        left, right = 2.0 ** (-6 - unit / 10), 2.0 ** (-9 - unit / 12)
        for column, rate in enumerate(GRIDBOOK_RATES):
            t = (rate - RLO) / (RHI - RLO)
            values[unit, column] = 2.0 ** ((1 - t) * np.log2(left) + t * np.log2(right))
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


@pytest.fixture(scope="module")
def observations(curves):
    return tuple(LogShapeObservation(str(unit), str(int(rate)), float(curves[unit, column]))
                 for unit in range(10) for column, rate in enumerate(GRIDBOOK_RATES))


@pytest.fixture(scope="module")
def gridbook_shape(observations):
    return fit_centered_log_shape(observations, rate_features(GRIDBOOK_RATES, gridbook=True))


def test_anchored_gridbook_shape_keeps_exact_endpoints(curves, gridbook_shape):
    predicted = anchored_prediction(gridbook_shape, rate_features(GRIDBOOK_RATES, gridbook=True), curves, GRIDBOOK_RATES,
                                    np.arange(len(curves)) >= 10, (RLO, RHI))
    np.testing.assert_array_equal(predicted[10:, 0], curves[10:, 0])
    np.testing.assert_array_equal(predicted[10:, -1], curves[10:, -1])


def test_rate_only_two_anchor_shape_equals_log_chord(curves, observations):
    features = rate_features(GRIDBOOK_RATES, gridbook=False)
    shape = fit_centered_log_shape(observations, features)
    target = np.arange(len(curves)) >= 10
    anchored = anchored_prediction(shape, features, curves, GRIDBOOK_RATES, target, (RLO, RHI))
    np.testing.assert_allclose(anchored[target], log_chord(curves, GRIDBOOK_RATES, target)[target], rtol=2e-14, atol=0)


def test_floor_mixture_uses_integer_neighbor_coordinate_and_exact_anchors():
    rates = np.asarray([832, 896, 960, 1024, 1088])
    beta, floor, coefficient = 2, .01, 7.0
    def q(rate):
        k, f = divmod(rate / 256, 1)
        return (1 - f) * 2 ** (-beta * int(k)) + f * 2 ** (-beta * (int(k) + 1))
    values = np.asarray([[floor + coefficient * q(rate) for rate in rates]])
    predicted, detail, strict_valid = floor_mixture(values, rates, np.asarray([True]), beta, np.asarray([True]))
    np.testing.assert_allclose(predicted, values, rtol=2e-15, atol=0)
    assert detail["negative_floor_count"] == 0
    assert strict_valid[0]


def test_floor_mixture_reports_negative_floor_without_clamping_anchor():
    values = np.asarray([[.3, .2, .15, .1, .05]])
    rates = np.asarray([832, 896, 960, 1024, 1088])
    predicted, detail, strict_valid = floor_mixture(values, rates, np.asarray([True]), 1, np.asarray([True]))
    assert detail["negative_floor_count"] == 1
    assert not detail["strict_nonnegative_floor_valid"]
    assert not strict_valid[0]
    assert predicted[0, 0] == values[0, 0] and predicted[0, -1] == values[0, -1]


def test_anchored_shape_refuses_prediction_outside_declared_rate_domain(curves, gridbook_shape):
    correction = fit_anchor_correction(gridbook_shape, {str(RLO): curves[10, 0], str(RHI): curves[10, -1]},
                                       {str(int(rate)): float(rate) for rate in GRIDBOOK_RATES})
    with np.testing.assert_raises(AnchoredShapeError):
        predict_anchored(correction, "outside_declared_domain")


# Moved from test_sparse_rate_adaptive (PQ #6031).
# The hidden complete curve must never steer acquisition or stopping.
def seal(path, record):
    data = json.dumps(record).encode("utf-8")
    path.write_bytes(data)
    return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}


def bind_receipt(source, receipt, directory):
    record = {key: receipt[key] for key in ("rate", "value", "kind")}
    record.update(curve_id=source["curve_id"], measurement_plan_sha256=source["measurement_plan"]["sha256"])
    receipt.update(seal(directory / f"rate-{receipt['rate']}.json", record))


def curve(directory, values=None):
    rates = list(range(832, 1089))
    values = values or [100.0 - .25 * (rate - 832) for rate in rates]
    result = {"schema": CURVE_SCHEMA, "currency": CURRENCY, "curve_id": "test-curve",
        "measurement_kind": "measured", "qname": "test.linear", "family": "TESSERA_E4M3_K1",
        "activation_contract": "fp8_per_token_dynamic",
        "source_identity": {"model": "test", "weight_identity": "test", "producer": "test"},
        "calibration_identity": {"capture": "test"}, "recipe_identity": {"recipe": "test"},
        "rates": rates, "legal_rates": rates.copy(), "values": values,
        "receipts": [{"rate": rate, "value": value, "kind": "measured"}
                     for rate, value in zip(rates, values)]}
    plan = {key: result[key] for key in ("curve_id", "qname", "family", "activation_contract",
        "source_identity", "calibration_identity", "recipe_identity", "legal_rates")}
    plan["schema"] = MEASUREMENT_PLAN_SCHEMA
    result["measurement_plan"] = seal(directory / "measurement-plan.json", plan)
    for receipt in result["receipts"]:
        bind_receipt(result, receipt, directory)
    return result


def run(source, **kwargs):
    return evaluate_curve(source, mode="value", tolerance=.005, checks_per_interval=1, **kwargs)


@pytest.fixture(scope="module")
def baseline_curve(tmp_path_factory):
    return json.dumps(curve(tmp_path_factory.mktemp("sparse-curve")))


@pytest.fixture
def source(baseline_curve):
    return json.loads(baseline_curve)


def test_unrevealed_truth_changes_audit_but_never_the_trajectory(source, tmp_path):
    first = run(source)
    index = source["rates"].index(900)
    source["values"][index] *= .8
    receipt = source["receipts"][index]
    receipt["value"] = source["values"][index]
    bind_receipt(source, receipt, tmp_path)
    second = run(source)
    assert first["probes"] == second["probes"]
    assert first["actual_measurements"] == second["actual_measurements"] == 3
    assert first["snapshots"][-1]["never_revealed_metrics"]["screen_pass"]
    assert not second["snapshots"][-1]["never_revealed_metrics"]["screen_pass"]


def test_audit_excludes_every_revealed_point_and_charges_endpoints(source):
    result = run(source)
    for snapshot in result["snapshots"]:
        count = snapshot["measurement_count"]
        assert snapshot["never_revealed_metrics"]["count"] == 257 - count
        assert len(snapshot["fixed_measured_rates"]) == count
    assert result["probes"][0]["rate"] == 960
    assert result["snapshots"][-1]["measured_rates"] == [832, 960, 1088]


def test_rejected_nonmonotone_reveal_is_charged_and_never_clamped(source, tmp_path):
    index = source["rates"].index(960)
    source["values"][index] = 150.0
    receipt = source["receipts"][index]
    receipt["value"] = 150.0
    bind_receipt(source, receipt, tmp_path)
    result = run(source)
    assert result["status"] == "invalid_measurement"
    assert result["actual_measurements"] == 3
    assert result["probes"][-1]["measured_value"] == 150.0
    assert "interpolation refused" in result["required_fallback"]


def test_fixed_baseline_order_is_geometry_only_and_complete():
    order = fixed_schedule(tuple(range(9)))
    assert order[:5] == (0, 8, 4, 2, 6)
    assert sorted(order) == list(range(9))


@pytest.mark.parametrize("change", ["partial", "interpolated", "receipt", "currency"])
def test_refuse_unbound_or_incomplete_measurement_inputs(change, source):
    if change == "partial":
        source["rates"].pop()
    elif change == "interpolated":
        source["measurement_kind"] = "interpolated"
    elif change == "receipt":
        source["receipts"][1]["value"] += 1
    else:
        source["currency"] = "joint_aura"
    with pytest.raises(ValueError):
        validate_curve(source)


def test_empty_audit_does_not_claim_a_pass_or_measurement_coverage():
    assert error_metrics([], [], .01) == {"count": 0, "empty_audit": True, "screen_pass": None}


def test_cannot_drop_a_hard_rate_from_the_sealed_measurement_roster(source):
    for key in ("rates", "values", "legal_rates", "receipts"):
        source[key].pop(10)
    with pytest.raises(ValueError, match="pre-measurement plan"):
        validate_curve(source)


def test_tampered_receipt_bytes_are_refused(source, tmp_path):
    receipt = source["receipts"][0]
    bind_receipt(source, receipt, tmp_path)
    Path(receipt["path"]).write_text("{}")
    with pytest.raises(ValueError, match="receipt reference"):
        validate_curve(source)


def test_caps_are_increasing_prefixes_of_one_trace(tmp_path):
    source = curve(tmp_path, [10000.0 / (1 + i / 10) for i in range(257)])
    result = evaluate_curve(source, mode="value", tolerance=.001, checks_per_interval=2)
    previous = set()
    for snapshot in result["snapshots"]:
        current = set(snapshot["measured_rates"])
        assert previous <= current
        previous = current
        assert snapshot["measurement_count"] in CAPS or snapshot is result["snapshots"][-1]


def test_followup_plan_binds_raw_measurements_and_larger_budget():
    plan = study_plan(require_strict_decrease=False, max_measurements=257)
    assert plan["caps"] == [2, 3, 5, 9, 17, 33, 65, 129, 257]
    assert plan["require_strict_decrease"] is False
    assert plan["max_measurements"] == 257
    assert len(plan["oracle_source_sha256"]) == 64
    assert study_plan()["require_strict_decrease"] is True
    assert study_plan()["caps"] == list(CAPS)


@pytest.mark.parametrize("policy", [
    {"require_strict_decrease": 0}, {"require_strict_decrease": "false"},
    {"max_measurements": True}, {"max_measurements": 1},
    {"max_measurements": 258}, {"max_measurements": 65.0},
])
def test_policy_rejects_ambiguous_or_out_of_range_values(policy):
    with pytest.raises(ValueError):
        policy_caps(**policy)


def test_raw_followup_preserves_reversals_and_can_exhaust_full_roster(tmp_path):
    source = curve(tmp_path, [100000.0 - 100 * i + i * i for i in range(257)])
    result = evaluate_curve(source, mode="value", tolerance=0, checks_per_interval=2,
                            require_strict_decrease=False, max_measurements=257)
    assert result["status"] == "empirically_checked"
    assert result["actual_measurements"] == 257
    assert result["require_strict_decrease"] is False
    assert result["effective_max_measurements"] == 257
    assert all(probe["measured_value"] == source["values"][probe["rate"] - 832]
               for probe in result["probes"])
    assert result["snapshots"][-1]["measurement_count"] == result["actual_measurements"]
    assert result["snapshots"][-1]["never_revealed_metrics"]["screen_pass"] is None


# Moved from test_sparse_rate_allocation_integrity (PQ #6031).
# Regression setup for allocation-audit evidence binding.
def _integrity_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_unsealed_inputs(tmp_path, *, currency="wrong_currency", altered_anchor=True):
    dataset, study = tmp_path / "dataset", tmp_path / "study"
    dataset.mkdir(); study.mkdir()
    qnames = np.asarray([f"model.layers.1.mlp.experts.0.{p}"
                         for p in ("gate_proj", "up_proj", "down_proj")])
    values = np.asarray([[4., 2., 1.], [3., 1.5, .75], [8., 4., 2.]])
    np.savez(dataset / "sparse_rate_dataset.npz", qnames=qnames,
             families=np.asarray([audit.FAMILY] * 3), activation_contracts=np.asarray(["fp8"] * 3),
             roles=np.asarray(["expert"] * 3),
             structures=np.asarray(["gate_proj", "up_proj", "down_proj"]),
             layers=np.asarray([1, 1, 1]), rows=np.asarray([32] * 3), cols=np.asarray([64] * 3),
             counts=np.asarray([7, 7, 11]), rates=np.asarray([832, 960, 1088]),
             values=values, wire_bytes=np.asarray([[832, 960, 1088]] * 3))
    npz = dataset / "sparse_rate_dataset.npz"
    npz_sha = _integrity_sha(npz)
    manifest = {"schema": audit.DATASET_SCHEMA, "currency": currency, "npz_sha256": npz_sha}
    (dataset / "manifest.json").write_text(json.dumps(manifest))
    plan = {"schema": audit.STUDY_SCHEMA, "stage": "development", "currency": currency,
            "identity": {"dataset_npz_sha256": npz_sha,
                         "dataset_manifest_sha256": _integrity_sha(dataset / "manifest.json")}}
    (study / "plan.json").write_text(json.dumps(plan))
    predictions = values.copy()
    if altered_anchor:
        predictions[:, 0] *= 100
    truth = np.full_like(values, np.nan); truth[:, 1] = values[:, 1]
    np.savez(study / "model.npz", predictions=predictions, truth=truth)
    (study / "report.json").write_text(json.dumps({**plan, "models": [
        {"model": "model", "anchors": [832, 1088]}]}))
    return dataset, study


@pytest.fixture(scope="module")
def sealed_study(tmp_path_factory):
    root = tmp_path_factory.mktemp("sealed-study")
    dataset, study = _write_unsealed_inputs(root, currency=audit.CURRENCY, altered_anchor=False)
    create_seal(dataset, study, root / "seal.json")
    return root


@pytest.fixture
def audit_study(tmp_path, monkeypatch, sealed_study):
    shutil.copytree(sealed_study, tmp_path, dirs_exist_ok=True)
    monkeypatch.setattr(sys, "argv", [
        "audit", "--dataset", str(tmp_path / "dataset"), "--study", str(tmp_path / "study"),
        "--seal", str(tmp_path / "seal.json"), "--out", str(tmp_path / "audit"),
    ])
    return tmp_path


def test_good_sealed_artifact_is_audited_with_its_measured_currency(audit_study):
    audit.main()
    payload = json.loads((audit_study / "audit/allocation_audit.json").read_text())
    assert payload["currency"] == audit.CURRENCY
    assert payload["objective_label"] == "scalar_output_mse_allocation_regret_proxy"


def test_study_seal_refuses_changed_endpoint_before_sealing(tmp_path):
    dataset, study = _write_unsealed_inputs(tmp_path, currency=audit.CURRENCY)
    with pytest.raises(StudySealError, match="anchor prediction"):
        create_seal(dataset, study, tmp_path / "seal.json")


def test_study_seal_refuses_wrong_currency(tmp_path):
    dataset, study = _write_unsealed_inputs(tmp_path, altered_anchor=False)
    with pytest.raises(StudySealError, match="currency"):
        create_seal(dataset, study, tmp_path / "seal.json")


def test_audit_refuses_prediction_change_after_sealing(audit_study):
    model = audit_study / "study/model.npz"
    with np.load(model, allow_pickle=False) as archive:
        predictions, truth = archive["predictions"], archive["truth"]
    predictions[0, 0] *= 2
    np.savez(model, predictions=predictions, truth=truth)
    with pytest.raises(audit.AllocationAuditError, match="seal study binding"):
        audit.main()


def test_audit_refuses_stale_model_roster_after_sealing(audit_study):
    path = audit_study / "study/report.json"
    report = json.loads(path.read_text())
    report["models"].append({"model": "other", "anchors": [832, 1088]})
    path.write_text(json.dumps(report))
    with pytest.raises(audit.AllocationAuditError, match="study model artifact missing"):
        audit.main()


def test_final_seal_refuses_choice_identity_mismatch(tmp_path):
    dataset, development = _write_unsealed_inputs(
        tmp_path, currency=audit.CURRENCY, altered_anchor=False)
    (development / "log_chord.npz").write_bytes((development / "model.npz").read_bytes())
    development_plan = json.loads((development / "plan.json").read_text())
    development_report = {**development_plan, "models": [
        {"model": "log_chord", "anchors": [832, 1088]}, {"model": "model", "anchors": [832, 1088]}]}
    (development / "report.json").write_text(json.dumps(development_report))
    choice = {"schema": audit.STUDY_SCHEMA, "identity": {"tampered": True},
              "two_anchor": "model", "one_anchor": "model",
              "development_report_sha256": _integrity_sha(development / "report.json")}
    choice_path = tmp_path / "choice.json"; choice_path.write_text(json.dumps(choice))
    final = tmp_path / "final"; final.mkdir()
    final_plan = {**development_plan, "stage": "final", "choice_sha256": _integrity_sha(choice_path)}
    (final / "plan.json").write_text(json.dumps(final_plan))
    (final / "report.json").write_text(json.dumps({**final_plan, "models": development_report["models"]}))
    for name in ("model", "log_chord"):
        (final / f"{name}.npz").write_bytes((development / f"{name}.npz").read_bytes())
    with pytest.raises(StudySealError, match="final choice"):
        create_seal(dataset, final, tmp_path / "seal.json", development_study=development, choice=choice_path)


# Moved from test_sparse_rate_curve_oracle (PQ #6031).
# Pure synthetic tests for the offline complete-curve oracle.
def brute_force_count(rates, values, mode, tolerance):
    """Independent exhaustive reference for small finite rosters."""
    for additional in range(len(rates) - 1):
        for middle in combinations(range(1, len(rates) - 1), additional):
            anchors = (0, *middle, len(rates) - 1)
            valid = True
            for left, right in zip(anchors, anchors[1:]):
                if values[left] <= values[right]:
                    valid = False
                    break
                for point in range(left + 1, right):
                    prediction = _predict_between(mode, rates[left], values[left], rates[right], values[right], rates[point])
                    if abs(prediction / values[point] - 1.0) > tolerance:
                        valid = False
                        break
                if not valid:
                    break
            if valid:
                return len(anchors)
    return None


@pytest.mark.parametrize("mode", ["value", "log2"])
@pytest.mark.parametrize("values", [
    [100.0, 83.0, 70.0, 55.0, 41.0],
    [128.0, 100.0, 75.0, 48.0, 33.0],
    [100.0, 94.0, 52.0, 47.0, 18.0],
])
def test_exact_cardinality_matches_all_anchor_subsets(mode, values):
    rates = [10, 20, 30, 40, 50]
    tolerance = .08
    result = minimum_anchors(rates, values, mode=mode, max_relative_error=tolerance)
    assert result["optimal_anchor_count"] == brute_force_count(rates, values, mode, tolerance)


@pytest.mark.parametrize("mode", ["value", "log2"])
def test_straight_line_uses_only_two_endpoints(mode):
    rates = [10, 20, 30, 40, 50]
    values = ([100.0 - 2.0 * index for index in range(5)] if mode == "value"
              else [100.0 * (0.8 ** index) for index in range(5)])
    result = minimum_anchors(rates, values, mode=mode, max_relative_error=1e-12)
    assert result["status"] == "optimal"
    assert result["optimal_anchor_count"] == 2
    assert result["anchor_rates"] == [10, 50]
    assert result["actual_max_relative_error"] <= 1e-12


def test_hard_bend_requires_more_than_endpoints():
    result = minimum_anchors([10, 20, 30, 40, 50], [100.0, 99.0, 30.0, 29.0, 1.0],
                             mode="value", max_relative_error=.01)
    assert result["status"] == "optimal"
    assert result["optimal_anchor_count"] > 2
    assert result["actual_max_relative_error"] <= .01


def test_equal_cardinality_paths_use_the_lowest_predecessor_index():
    result = minimum_anchors([10, 20, 30, 40], [100.0, 80.0, 50.0, 10.0],
                             mode="value", max_relative_error=.15)
    assert result["optimal_anchor_count"] == 3
    assert result["anchor_indices"] == [0, 1, 3]
    assert result["tie_break"] == "lowest_predecessor_index"


def test_nonmonotone_shape_is_explicitly_refused():
    result = minimum_anchors([10, 20, 30], [10.0, 12.0, 11.0], mode="value", max_relative_error=.01)
    assert result["status"] == "refused_shape"
    assert result["optimal_anchor_count"] is None
    assert result["actual_max_relative_error"] is None
    assert result["require_strict_decrease"] is True


@pytest.mark.parametrize("values,expected_count", [
    ([10.0, 10.0, 10.0], 2),
    ([10.0, 8.0, 9.0, 1.0], 4),
])
def test_nonmonotone_opt_in_finds_minimum_path_that_strict_default_refuses(values, expected_count):
    rates = list(range(10, 10 * (len(values) + 1), 10))
    strict = minimum_anchors(rates, values, mode="value", max_relative_error=.1)
    relaxed = minimum_anchors(
        rates, values, mode="value", max_relative_error=.1,
        require_strict_decrease=False,
    )
    assert strict["status"] == "refused_shape"
    assert relaxed["status"] == "optimal"
    assert relaxed["optimal_anchor_count"] == expected_count
    assert relaxed["require_strict_decrease"] is False


def test_evaluate_curve_forwards_the_strict_decrease_policy(monkeypatch):
    monkeypatch.setattr(oracle, "validate_curve", lambda curve: ((10, 20, 30), (5.0, 5.0, 5.0)))
    relaxed = oracle.evaluate_curve(
        object(), mode="value", tolerance=0.0, require_strict_decrease=False,
    )
    strict = oracle.evaluate_curve(object(), mode="value", tolerance=0.0)
    assert relaxed["status"] == "optimal"
    assert relaxed["require_strict_decrease"] is False
    assert strict["status"] == "refused_shape"
    assert strict["require_strict_decrease"] is True


def test_allow_nonmonotone_cli_records_the_selected_policy(tmp_path, monkeypatch):
    curve_path = tmp_path / "curve.json"
    curve_path.write_text(json.dumps({
        "curve_id": "synthetic", "qname": "test.linear", "family": "test",
        "activation_contract": "test", "source_identity": {"test": True},
        "calibration_identity": {"test": True}, "recipe_identity": {"test": True},
    }))
    out = tmp_path / "out"
    monkeypatch.setattr(oracle, "validate_curve", lambda curve: ((10, 20, 30), (5.0, 5.0, 5.0)))
    monkeypatch.setattr(sys, "argv", [
        "sparse_rate_curve_oracle.py", "--curve", str(curve_path), "--out", str(out),
        "--allow-nonmonotone",
    ])
    oracle.main()
    report = json.loads((out / "report.json").read_text())
    assert report["require_strict_decrease"] is False
    assert {result["require_strict_decrease"] for result in report["results"].values()} == {False}


@pytest.mark.parametrize("values,tolerance", [
    ([10.0, math.inf, 1.0], .01), ([10.0, math.nan, 1.0], .01), ([10.0, 5.0, 1.0], math.inf),
])
def test_invalid_finite_bounds_are_refused(values, tolerance):
    with pytest.raises(ValueError):
        minimum_anchors([10, 20, 30], values, mode="value", max_relative_error=tolerance)


@pytest.mark.parametrize("require_strict_decrease", [0, 1, None, "false"])
def test_strict_decrease_policy_must_be_boolean(require_strict_decrease):
    with pytest.raises(ValueError, match="require_strict_decrease"):
        minimum_anchors(
            [10, 20, 30], [10.0, 5.0, 1.0], mode="value", max_relative_error=.01,
            require_strict_decrease=require_strict_decrease,
        )


# Moved from test_sparse_rate_models (PQ #6031).
# Synthetic numerical contracts for the sparse-rate research predictors.
MODEL_RATES = np.asarray([RLO, 896, RANCHOR, 1024, RHI], dtype=np.int64)
LO, MID, HI = 0, 2, 4


def _complete_dataset_fixture():
    """Small complete manifest/data pair accepted by the provenance gate."""
    rates = np.asarray([RLO, RANCHOR, RHI], dtype=np.int64)
    data = {
        "values": np.asarray([[.5, .25, .125], [.4, .2, .1]], dtype=np.float64),
        "rates": rates,
        "qnames": np.asarray(["model.layers.0.mlp.down_proj", "model.layers.1.mlp.down_proj"]),
        "families": np.asarray(["TESSERA_E4M3_K1", "TESSERA_E4M3_K1"]),
        "activation_contracts": np.asarray(["fp8", "fp8"]),
        "layers": np.asarray([0, 1], dtype=np.int64),
        "roles": np.asarray(["dense", "dense"]),
        "structures": np.asarray(["down_proj", "down_proj"]),
        "rows": np.asarray([8, 8], dtype=np.int64),
        "cols": np.asarray([4, 4], dtype=np.int64),
        "counts": np.asarray([2, 2], dtype=np.int64),
        "wire_bytes": np.asarray([[10, 11, 12], [10, 11, 12]], dtype=np.int64),
        "encode_seconds": np.asarray([[1., 2., 3.], [1., 2., 3.]], dtype=np.float64),
    }
    manifest = {
        "schema": "prismaquant.sparse_rate_dataset.v1", "currency": CURRENCY,
        "research_only": True, "not_joint_aura": True, "not_serving_admission": True,
        "arrays": {name: {"dtype": str(array.dtype), "shape": list(array.shape)}
                   for name, array in data.items()},
    }
    identity = {"dataset_npz_sha256": "a" * 64, "dataset_manifest_sha256": "b" * 64,
                "script_sha256": "c" * 64}
    return data, manifest, identity


def _endpoint_population(n=16):
    """Positive curves with enough independent training observations for fits."""
    values = np.empty((n, len(MODEL_RATES)), dtype=np.float64)
    for unit in range(n):
        left, right = 2.0 ** (-8 - unit / 20), 2.0 ** (-11 - unit / 25)
        for index, rate in enumerate(MODEL_RATES):
            t = (rate - RLO) / (RHI - RLO)
            # The shared quadratic log correction is zero at exact anchors.
            values[unit, index] = 2.0 ** ((1 - t) * np.log2(left) + t * np.log2(right)
                                         + .17 * t * (1 - t))
    return values


def test_two_anchor_models_preserve_observed_endpoints_exactly():
    values = _endpoint_population()
    train = np.arange(len(values)) < 12
    target = ~train

    for model in ("log_chord", "value_chord", "log_constant", "log_ridge2", "log_surface2", "exp4"):
        prediction = two_predict(model, values, MODEL_RATES, train, target)
        np.testing.assert_array_equal(prediction[target, LO], values[target, LO])
        np.testing.assert_array_equal(prediction[target, HI], values[target, HI])


def test_one_anchor_models_preserve_the_observed_middle_anchor_exactly():
    values = _endpoint_population()
    train = np.arange(len(values)) < 12
    target = ~train
    counts = np.arange(1, len(values) + 1, dtype=np.int64)

    for model in ("one_constant", "one_ridge1", "one_ridge2"):
        prediction = one_predict(model, values, MODEL_RATES, train, target, counts)
        np.testing.assert_array_equal(prediction[target, MID], values[target, MID])


def test_affine_exponential_with_floor_matches_endpoint_conditioned_exp_template():
    beta, floor, amplitude = 3, 0.125, 7.0
    values = np.empty((13, len(MODEL_RATES)), dtype=np.float64)
    for unit in range(len(values)):
        # This underlying function is independent of the endpoint-conditioned
        # interpolation algebra.  It has a nonzero activation-like floor.
        unit_floor, unit_amplitude = floor * (unit + 1), amplitude * (unit + 2)
        for index, rate in enumerate(MODEL_RATES):
            t = (rate - RLO) / (RHI - RLO)
            values[unit, index] = unit_floor + unit_amplitude * 2.0 ** (-beta * t)
    train = np.arange(len(values)) < 12
    target = ~train

    prediction = two_predict("exp3", values, MODEL_RATES, train, target)

    np.testing.assert_allclose(prediction[target], values[target], rtol=5e-15, atol=0)


def test_endpoint_conditioned_surface_transfers_to_heldout_unit_at_arbitrary_interior_rate():
    rates = np.asarray([RLO, 864, 901, RANCHOR, 1037, 1056, RHI], dtype=np.int64)
    values = np.empty((16, len(rates)), dtype=np.float64)
    for unit in range(len(values)):
        left, right = 2.0 ** (-7 - unit / 10), 2.0 ** (-10 - unit / 12)
        logleft, slope = np.log2(left), np.log2(right) - np.log2(left)
        for index, rate in enumerate(rates):
            t = (rate - RLO) / (RHI - RLO)
            # Exactly the surface feature basis used by log_surface1.
            correction = .07 + .011 * logleft - .019 * slope + .031 * t
            values[unit, index] = 2.0 ** (logleft + t * slope + t * (1 - t) * correction)
    train = np.arange(len(values)) < 15
    target = ~train
    # The queried rates are audit-only for the held-out unit.  The surface fit
    # gets t=.125/.5/.875 from other units, so t dependence is identifiable
    # without reading the query columns.
    values[train, 2] = np.nan
    values[train, 4] = np.nan

    prediction = two_predict("log_surface1", values, rates, train, target)

    np.testing.assert_allclose(prediction[target, 2], values[target, 2], rtol=2e-4, atol=0)
    np.testing.assert_allclose(prediction[target, 4], values[target, 4], rtol=2e-4, atol=0)


def test_withheld_layer_truth_does_not_enter_the_two_anchor_fit():
    values = _endpoint_population()
    train = np.arange(len(values)) < 12
    target = ~train
    baseline = two_predict("log_ridge2", values, MODEL_RATES, train, target)
    mutated = values.copy()
    # These are the held-out layer's audit values, and changing them must not
    # change its prediction.  Its endpoints remain the allowed anchors.
    mutated[target, 1:4] *= np.asarray([1e9, 1e-9, 1e7])
    replay = two_predict("log_ridge2", mutated, MODEL_RATES, train, target)

    np.testing.assert_array_equal(replay, baseline)


def test_missing_required_anchor_produces_no_prediction_for_that_target_unit():
    values = _endpoint_population(14)
    train = np.arange(len(values)) < 12
    target = ~train
    values[12, LO] = np.nan
    values[13, MID] = np.nan
    counts = np.ones(len(values), dtype=np.int64)

    two = two_predict("log_chord", values, MODEL_RATES, train, target)
    one = one_predict("one_constant", values, MODEL_RATES, train, target, counts)

    assert np.isnan(two[12]).all()
    assert np.isfinite(two[13, LO]) and np.isfinite(two[13, HI])
    assert np.isnan(one[13]).all()
    assert np.isfinite(one[12, MID])


def test_validate_choice_rejects_a_stale_script_identity_and_unknown_model():
    _, _, identity = _complete_dataset_fixture()
    choice = {"schema": SCHEMA, "identity": dict(identity),
              "two_anchor": TWO_MODELS[0], "one_anchor": ONE_MODELS[0]}
    stale = {**choice, "identity": {**identity, "script_sha256": "d" * 64}}
    with np.testing.assert_raises_regex(ValueError, "frozen choice"):
        validate_choice(stale, identity)
    unknown = {**choice, "two_anchor": "made_up_model"}
    with np.testing.assert_raises_regex(ValueError, "frozen choice"):
        validate_choice(unknown, identity)


def test_validate_dataset_rejects_wrong_currency_and_malformed_array_shape():
    data, manifest, _ = _complete_dataset_fixture()
    validate_dataset(data, manifest)

    wrong_currency = {**manifest, "currency": "different_currency"}
    with np.testing.assert_raises_regex(ValueError, "dataset contract"):
        validate_dataset(data, wrong_currency)
    malformed = dict(data)
    malformed["encode_seconds"] = data["encode_seconds"][:, :2]
    with np.testing.assert_raises_regex(ValueError, "dimensions|shape"):
        validate_dataset(malformed, manifest)


# Moved from test_sparse_rate_dataset (PQ #6031).
# Fixture contracts for the measured sparse-rate research snapshot.
def _cell(family, rate, value, wire, seconds, *, measured=True):
    return {
        "output_mse": value,
        "output_mse_measured": measured,
        "cost_source": "tessera_campaign_measured" if measured else "tessera_campaign_interpolated",
        "currency": CURRENCY,
        "tessera_provenance": "measured" if measured else "interpolated",
        "tessera_family": family,
        "tessera_body_rate_q256": rate,
        "activation_contract": "w8a8-dynamic-e4m3-channel",
        **({"wire_bytes": wire, "encode_seconds": seconds} if measured else {}),
    }


def _payload(qname, cells, *, model="fixture-model", commit="fixture-commit"):
    return {
        "schema": "prismaquant.tessera_campaign_cost.v1", "currency": CURRENCY,
        "costs": {qname: cells},
        "provenance": {
            "model": model, "tessera_commit": commit,
            "identity_migration": [{"new_pins": {"prismaquant_source_sha256": "a" * 64,
                                                     "encoder_source_sha256": "b" * 64}}],
            "calibration_cache": {"sha256": "c" * 64, "path": "/fixture/capture.json"},
            "hessian": {"reference_binding": {"capture_sha256": "d" * 64}},
            "cost_mode": "production-render-score", "nsamples": 2, "seqlen": 4,
            "max_act_rows": 4, "layer_stride": 1, "tp_degree": 1,
            "family_restriction": {"policy": "fixture"}, "rate_band": [1, 9],
            "menu_mode": "fixture",
        },
    }


def _write_fixture(tmp_path, rows, *, model="fixture-model"):
    workspace = tmp_path / "workspace"
    plan_rows, counts, shapes = [], {}, {}
    for index, (qname, cells) in enumerate(rows):
        row_dir = workspace / "rows" / f"row-{index:04d}"
        row_dir.mkdir(parents=True)
        (row_dir / "cost.pkl").write_bytes(pickle.dumps(_payload(qname, cells, model=model)))
        plan_rows.append({"row_id": f"row-{index:04d}", "dir": str(row_dir), "members": [qname]})
        counts[qname] = 11 + index
        shapes[qname] = [16, 8]
    census = {
        "counts": counts, "unit_shapes": shapes,
        "dense_targets": [qname for qname in counts if ".experts." not in qname],
        "expert_targets": [qname for qname in counts if ".experts." in qname],
    }
    plan_path, census_path = workspace / "plan.json", workspace / "census.json"
    plan = {"schema": "prismaquant.tessera_campaign_plan.v1", "census": str(census_path), "rows": plan_rows}
    plan_path.write_text(json.dumps(plan, sort_keys=True))
    census_path.write_text(json.dumps(census, sort_keys=True))
    return plan_path, census_path


def test_snapshot_keeps_only_measured_observations_and_all_measured_rates(tmp_path):
    qname = "model.layers.3.mlp.experts.7.gate_proj"
    plan, census = _write_fixture(tmp_path, [(qname, {
        "F_R832": _cell("F", 832, 0.4, 100, 1.5),
        "F_R833": _cell("F", 833, 0.3, 101, 0.0),
        "F_R834": _cell("F", 834, 0.2, 102, 2.5, measured=False),
        "G_R832": _cell("G", 832, 0.1, 111, 3.5),
    })])

    result = build_snapshot(plan, census, tmp_path / "out")

    assert result["status"] == "written"
    with np.load(tmp_path / "out" / DATASET_NAME, allow_pickle=False) as snapshot:
        assert snapshot["rates"].tolist() == [832, 833]
        assert snapshot["qnames"].tolist() == [qname, qname]
        assert snapshot["families"].tolist() == ["F", "G"]
        assert snapshot["roles"].tolist() == ["expert", "expert"]
        assert snapshot["structures"].tolist() == ["gate_proj", "gate_proj"]
        assert snapshot["values"][0].tolist() == [0.4, 0.3]
        assert np.isnan(snapshot["values"][1, 1])
        assert snapshot["wire_bytes"].tolist() == [[100, 101], [111, 0]]
        assert snapshot["encode_seconds"][0].tolist() == [1.5, 0.0]
        assert np.isnan(snapshot["encode_seconds"][1, 1])
    manifest = json.loads((tmp_path / "out" / MANIFEST_NAME).read_text())
    assert manifest["research_only"] is True
    assert manifest["not_joint_aura"] is True
    assert manifest["not_serving_admission"] is True
    assert manifest["coverage"]["measured_observations"] == 3
    assert manifest["coverage"]["ignored_unmeasured_or_interpolated"] == 1


def test_snapshot_refuses_duplicate_observations_and_source_discrepancies(tmp_path):
    qname = "model.layers.3.mlp.down_proj"
    cell = {"F_R832": _cell("F", 832, 0.4, 100, 1.5)}
    plan, census = _write_fixture(tmp_path / "duplicate", [(qname, cell), (qname, cell)])
    with pytest.raises(SparseRateDatasetError, match="duplicate measured rate"):
        build_snapshot(plan, census, tmp_path / "duplicate" / "out")

    left, right = "model.layers.3.mlp.down_proj", "model.layers.4.mlp.down_proj"
    plan, census = _write_fixture(tmp_path / "source", [(left, cell), (right, cell)], model="other-model")
    first = json.loads(plan.read_text())
    # Make just the second payload differ from the exact source identity.
    second_cost = tmp_path / "source" / "workspace" / "rows" / "row-0001" / "cost.pkl"
    second_cost.write_bytes(pickle.dumps(_payload(right, cell, model="third-model")))
    with pytest.raises(SparseRateDatasetError, match="source/calibration identity mismatch"):
        build_snapshot(plan, census, tmp_path / "source" / "out")
    assert first["rows"][1]["dir"] == str(second_cost.parent)


def test_snapshot_hashes_exact_parsed_bytes_and_is_reproducible(tmp_path):
    qname = "model.layers.3.mlp.down_proj"
    plan, census = _write_fixture(tmp_path, [(qname, {"F_R832": _cell("F", 832, 0.4, 100, 1.5)})])
    first = build_snapshot(plan, census, tmp_path / "one")
    repeated = build_snapshot(plan, census, tmp_path / "one")
    second = build_snapshot(plan, census, tmp_path / "two")

    manifest = json.loads((tmp_path / "one" / MANIFEST_NAME).read_text())
    assert repeated["status"] == "verified_existing"
    assert first["npz_sha256"] == second["npz_sha256"]
    assert manifest["input_files"]["plan"]["sha256"] == hashlib.sha256(plan.read_bytes()).hexdigest()
    assert manifest["input_files"]["census"]["sha256"] == hashlib.sha256(census.read_bytes()).hexdigest()
    cost = tmp_path / "workspace" / "rows" / "row-0000" / "cost.pkl"
    assert manifest["input_files"]["rows/row-0000"]["sha256"] == hashlib.sha256(cost.read_bytes()).hexdigest()

    plan.write_text(plan.read_text() + "\n")
    with pytest.raises(SparseRateDatasetError, match="identity differs"):
        build_snapshot(plan, census, tmp_path / "one")


@pytest.mark.parametrize("entrypoint", ["script", "module"])
def test_snapshot_dotted_layer_owner_preserves_parsed_results(tmp_path, monkeypatch, entrypoint):
    """#2779 / #1303: exercise outputs and delegation, not regex cache identity."""
    from prismaquant import qnames

    owner = qnames.DOTTED_LAYER_QNAME
    searched = []

    def search(name):
        searched.append(name)
        return owner.search(name)

    # Patch before a fresh import so both import styles can use the owner.
    monkeypatch.setattr(qnames, "DOTTED_LAYER_QNAME", SimpleNamespace(search=search))
    root = Path(__file__).resolve().parents[1]
    script = root / "experiments" / "sparse_rate_dataset.py"
    spec = importlib.util.spec_from_file_location("_sparse_rate_qname_2779", script)
    consumer = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, consumer)
    spec.loader.exec_module(consumer)
    searched.clear()

    cases = [
        ("model.layers.7.mlp.down_proj", 7, "dense", "down_proj"),
        ("model.layers.7.mlp.experts.2.gate_proj", 7, "expert", "gate_proj"),
        ("layers.7.mlp.down_proj", None, None, None),
        ("model.layers.7", None, None, None),
        ("model.layers.3.layers.19.mlp.down_proj", 3, "dense", "down_proj"),
        ("model.layers.bad.layers.19.mlp.down_proj", 19, "dense", "down_proj"),
        ("model.layers.٧.mlp.experts.2.up_proj", 7, "expert", "up_proj"),
        ("model.embed_tokens", None, None, None),
        # Keep this consumer's substring-based expert classification.
        ("model.layers.7.mlp.experts.shared.down_proj", 7, "expert", "down_proj"),
    ]
    for index, (qname, layer, role, structure) in enumerate(cases):
        case_dir = tmp_path / str(index)
        plan, census = _write_fixture(case_dir, [
            (qname, {"F_R832": _cell("F", 832, 0.4, 100, 1.5)}),
        ])
        out = case_dir / "out"
        if layer is None:
            with pytest.raises(consumer.SparseRateDatasetError, match="qname has no layer") as exc:
                consumer.build_snapshot(plan, census, out)
            assert qname in str(exc.value)
            assert not (out / consumer.DATASET_NAME).exists()
        else:
            result = consumer.build_snapshot(plan, census, out)
            assert result["status"] == "written"
            with np.load(out / consumer.DATASET_NAME, allow_pickle=False) as snapshot:
                assert snapshot["qnames"].tolist() == [qname]
                assert snapshot["layers"].tolist() == [layer]
                assert snapshot["roles"].tolist() == [role]
                assert snapshot["structures"].tolist() == [structure]
                assert snapshot["values"].tolist() == [[0.4]]

    # -E prevents a runner's PYTHONPATH from masking direct-script import bugs.
    args = [str(script)] if entrypoint == "script" else ["-m", "experiments.sparse_rate_dataset"]
    help_result = subprocess.run(
        [sys.executable, "-E", *args, "--help"], cwd=root,
        capture_output=True, text=True, timeout=30,
    )
    assert help_result.returncode == 0, help_result.stdout + help_result.stderr
    assert "--plan" in help_result.stdout
    assert "--census" in help_result.stdout
    # Parsed behavior alone already passes with the duplicate local grammar.
    assert searched == [case[0] for case in cases], "snapshot bypassed the dotted-layer owner"


# Moved from test_sparse_rate_allocation_audit (PQ #6031).
# Numerical contracts for the scalar sparse-rate allocation replay.
def _audit_data():
    # One development expert stack and one final-holdout stack.  Each scalar has
    # 2,048 quantizable parameters, so its exact wire bpp is rate / 256.
    qnames = []
    layers = []
    for layer in (1, 3):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            qnames.append(f"model.layers.{layer}.mlp.experts.0.{projection}")
            layers.append(layer)
    rates = np.asarray([832, 960, 1088], dtype=np.int64)
    values = np.asarray([[4.0, 2.0, 1.0], [3.0, 1.5, .75], [8.0, 4.0, 2.0],
                         [9.0, 5.0, 2.5], [8.0, 4.0, 2.0], [16.0, 8.0, 4.0]])
    # bytes = bpp * 2048 / 8 = rate exactly for each scalar.
    return {"qnames": np.asarray(qnames), "families": np.asarray(["TESSERA_E4M3_K1"] * 6),
            "activation_contracts": np.asarray(["fp8"] * 6), "roles": np.asarray(["expert"] * 6),
            "structures": np.asarray(["gate_proj", "up_proj", "down_proj"] * 2),
            "layers": np.asarray(layers, dtype=np.int64),
            "rows": np.asarray([32] * 6), "cols": np.asarray([64] * 6),
            "counts": np.asarray([7, 7, 11, 7, 7, 11]), "rates": rates, "values": values,
            "wire_bytes": np.asarray([[832, 960, 1088]] * 6, dtype=np.int64)}


def _at_bpp(result, mode, bpp):
    return next(row for row in result["modes"][mode] if row["requested_bpp"] == bpp)


def _development_predictions(data):
    prediction = np.full_like(data["values"], np.nan)
    prediction[:3] = data["values"][:3]
    return prediction


def test_perfect_predictor_has_zero_regret_and_exact_measured_bytes():
    data = _audit_data()
    result = audit_model(data, _development_predictions(data), stage="development")

    assert result["evaluated_groups"] == 1
    assert result["quantizable_params"] == 6144
    assert result["coverage"]["grouping"] == "whole_routed_layer__all_experts_gate_up_down"
    for mode in result["modes"].values():
        for row in mode:
            assert row["regret"] == 0.0
            assert row["oracle_bytes"] <= row["bytes_budget"]
            assert row["predicted_choice_bytes"] <= row["bytes_budget"]
    # The final group is excluded in development even though its truth exists
    # in the snapshot; the audit never puts it in the allocation population.
    assert all(group.get("group", [1])[0] != 3 for group in result["omissions"])


def test_prediction_reversal_has_positive_regret_at_fixed_exact_budget():
    data = _audit_data()
    reversed_prediction = _development_predictions(data)
    # At 3.75 bpp the dev group can afford R960 but not R1088.  Make R832 look
    # best to the predictor; truth still ranks R960 best among feasible rates.
    reversed_prediction[:3] = np.asarray([[.1, 10.0, 20.0]] * 3)
    result = audit_model(data, reversed_prediction, stage="development")

    for mode in ("uniform", "routed_token_count_weighted"):
        row = _at_bpp(result, mode, 3.75)
        assert row["bytes_budget"] == 2880
        assert row["oracle_bytes"] == 2880
        assert row["predicted_choice_bytes"] == 2496
        assert row["regret"] > 0


def test_final_stage_cannot_include_development_predictions():
    data = _audit_data()
    final_only = np.full_like(data["values"], np.nan)
    final_only[3:] = data["values"][3:]
    result = audit_model(data, final_only, stage="final")
    assert result["evaluated_groups"] == 1
    assert result["quantizable_params"] == 6144

    with pytest.raises(AllocationAuditError, match="outside its declared stage"):
        audit_model(data, data["values"], stage="final")
