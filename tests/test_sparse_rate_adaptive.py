"""The hidden complete curve must never steer acquisition or stopping."""
import hashlib
import json
from pathlib import Path

import pytest

from experiments.sparse_rate_adaptive import (
    CAPS, CURRENCY, CURVE_SCHEMA, MEASUREMENT_PLAN_SCHEMA, error_metrics, evaluate_curve, fixed_schedule,
    validate_curve, policy_caps, study_plan,
)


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
