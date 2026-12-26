"""Exercise allocator admission using actual streamed joint measurement rows."""
import copy
import math

import pytest

from prismaquant import joint_aura_rows, rung_allowability
from prismaquant import priced_cell
from prismaquant import allocator_candidates as ac
from prismaquant.activation_fair_pricing import (
    ActivationFairPricing, FamilyCalibration, _family_of)
from prismaquant.cost_currency import CostCurrencyError, require_run_currency
from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry
from joint_aura_streamed_fixtures import _fixture, _run


@pytest.fixture(scope="module")
def measured_payload():
    _, _, runner, cache = _fixture()
    return _run(runner, cache)


def _first(payload):
    name = next(iter(payload["costs"]))
    return name, payload["costs"][name]["FP8_E4M3"]


def test_actual_joint_table_admits_in_one_aura_currency(measured_payload):
    report = require_run_currency(measured_payload)
    assert report["joint_aura_rows"] == sum(map(len, measured_payload["costs"].values()))
    assert report["activation_quantization_included"] is True


def _calibrated_transfer(fmt, penalty):
    """A run calibration whose family penalty for ``fmt`` is ``penalty``."""
    family = _family_of(fmt)
    fit = FamilyCalibration(family, 8, penalty, math.log2(penalty), 0.0, 0.0, 0.0, 0.0,
                            (fmt,), ((fmt, math.log2(penalty), 8),), 0.0, (), "f" * 64)
    return ActivationFairPricing(True, "synthetic calibration", {family: fit},
                                 {family: 8}, {family: 8}, ())


def test_joint_cost_consumed_without_scalar_sensitivity_or_activation_transfer(measured_payload, monkeypatch):
    _, row = _first(measured_payload)
    monkeypatch.setenv("PRISMAQUANT_COST_UCB_Z", "0")
    pricing = _calibrated_transfer("FP8_E4M3", 1000.0)
    stats = {"h_trace": 1e8}
    # The trap is armed: under this calibration a weight-only row of the same
    # format and value IS transferred, so a joint row routed past its branch
    # would be priced 1000x.
    assert row["predicted_dloss"] != 0.0, "a zero price cannot show a transfer"
    weight_only = {"predicted_dloss": row["predicted_dloss"]}
    assert priced_cell.cost_entry_predicted_dloss(
        stats, weight_only, format_name="FP8_E4M3", activation_pricing=pricing
    ) == pytest.approx(1000.0 * row["predicted_dloss"])
    assert priced_cell.cost_entry_activation_pricing_branch(
        {}, weight_only, "FP8_E4M3", pricing) != "joint_aura"
    assert priced_cell.cost_entry_predicted_dloss(
        stats, row, format_name="FP8_E4M3", activation_pricing=pricing) == row["predicted_dloss"]
    assert priced_cell.cost_entry_activation_pricing_branch({}, row, "FP8_E4M3", pricing) == "joint_aura"


@pytest.mark.parametrize("gain", [0.5, 2.0, float("nan")])
def test_joint_cost_refuses_second_gain(measured_payload, gain):
    _, row = _first(measured_payload)
    with pytest.raises(ValueError, match="gain"):
        priced_cell.cost_entry_predicted_dloss({}, row, gain=gain, format_name="FP8_E4M3")


def test_joint_row_cannot_price_another_format(measured_payload):
    _, row = _first(measured_payload)
    with pytest.raises(ValueError, match="different format"):
        priced_cell.cost_entry_predicted_dloss({}, row, format_name="NVFP4A16")


@pytest.mark.parametrize("field,value", [("fisher_application_count", True),
    ("activation_pricing_applied", True), ("act_dloss", 1.0),
    ("output_mse", 0.0), ("predicted_dloss_stderr", float("nan"))])
def test_malformed_joint_claim_never_falls_into_generic_pricing(measured_payload, field, value):
    _, source = _first(measured_payload)
    row = copy.deepcopy(source)
    row[field] = value
    with pytest.raises(ValueError, match="joint AURA"):
        priced_cell.cost_entry_predicted_dloss({"h_trace": 1.0}, row, format_name="FP8_E4M3")


def test_joint_table_refuses_weight_only_control(measured_payload):
    payload = copy.deepcopy(measured_payload)
    name, _ = _first(payload)
    payload["costs"][name]["BF16"] = {"predicted_dloss": 0.0}
    with pytest.raises(CostCurrencyError, match="mixes joint"):
        require_run_currency(payload)


def test_joint_table_binds_row_coordinates(measured_payload):
    payload = copy.deepcopy(measured_payload)
    name, row = _first(payload)
    payload["costs"][name]["NVFP4A16"] = row
    with pytest.raises(CostCurrencyError, match="cost-table key"):
        require_run_currency(payload)


def test_a_joint_row_is_only_its_own_cell(measured_payload):
    """The currency check binds a table; this binds one row to its own key.

    A coverage decision reads keys, and every internal check a joint row
    carries is true of it under any key: the row is self-consistent and its
    operator identity names the cell it was produced for. That name is the
    only thing that says the row is not this cell's A-side, so it is what the
    predicate compares -- under a donated unit, under a donated format, both
    with a row that is otherwise valid.
    """
    name, row = _first(measured_payload)
    assert rung_allowability.joint_row_binds_cell(row, name, "FP8_E4M3", where="test") is True

    other = next(unit for unit in sorted(measured_payload["costs"])
                 if unit != name)
    # The mismatch is its own error class, not the one a malformed row raises:
    # a caller that turns it into a refusal must not also swallow the
    # malformed-evidence failures `validate_joint_aura_entry` reports.
    with pytest.raises(joint_aura_rows.JointCellCoordinateError, match="produced for"):
        rung_allowability.joint_row_binds_cell(row, other, "FP8_E4M3", where="test")
    with pytest.raises(joint_aura_rows.JointCellCoordinateError, match="produced for"):
        rung_allowability.joint_row_binds_cell(row, name, "NVFP4A16", where="test")
    # Callers that catch ValueError around this predicate still see the mismatch.
    assert issubclass(joint_aura_rows.JointCellCoordinateError, ValueError)


def test_a_row_that_is_not_joint_is_not_this_predicate(measured_payload):
    """Callers ask about every row they hold, so a plain row answers False."""
    name, _ = _first(measured_payload)
    assert rung_allowability.joint_row_binds_cell(
        {"predicted_dloss": 0.1}, name, "FP8_E4M3", where="test") is False


def test_joint_table_refuses_unaligned_probe_population(measured_payload):
    payload = copy.deepcopy(measured_payload)
    _, row = _first(payload)
    probe = copy.deepcopy(row["probe_identity"])
    probe["seed_base"] += 1
    operator = copy.deepcopy(row["joint_operator_identity"])
    operator["probe_identity_sha256"] = joint_identity_sha256(probe)
    replacement = make_joint_aura_entry(operator_identity=operator, probe_identity=probe,
        signed_components=row["signed_components_per_probe"])
    payload["costs"][operator["qname"]][operator["format"]] = replacement
    with pytest.raises(CostCurrencyError, match="probe/calibration identity"):
        require_run_currency(payload)


def test_group_uncertainty_does_not_reapply_activation_penalty(measured_payload):
    _, row = _first(measured_payload)
    linear, bound = ac._super_item_ucb_hedge(
        [({}, row, row["predicted_dloss"], 1000.0)], 2.0)
    assert bound == row["predicted_dloss_stderr"]
    assert linear == 2.0 * bound


def test_single_probe_cannot_claim_zero_sampling_uncertainty(measured_payload):
    _, row = _first(measured_payload)
    probe = copy.deepcopy(row["probe_identity"])
    probe["n_probes"] = 1
    operator = copy.deepcopy(row["joint_operator_identity"])
    operator["probe_identity_sha256"] = joint_identity_sha256(probe)
    with pytest.raises(ValueError, match="at least two probes"):
        make_joint_aura_entry(operator_identity=operator, probe_identity=probe,
            signed_components=row["signed_components_per_probe"][:1])


def _paired_costs(payload, name):
    return {name: dict(payload["costs"][name])}


@pytest.mark.parametrize("alias", ["FP8_DYNAMIC", "FP8"])
def test_resolved_alias_prices_same_paired_trade_as_canonical_row(measured_payload, alias):
    """A supported alias prices the trade of its canonical row."""
    from prismaquant.model_profiles import DefaultProfile
    name, _ = _first(measured_payload)
    costs = _paired_costs(measured_payload, name)
    baseline = {name: "NVFP4A16"}
    canonical = ac.price_paired_rate_trade(
        costs, {name: "FP8_E4M3"}, baseline, profile=DefaultProfile(), ucb_z=1.0)
    assert canonical["mean_difference"] != 0
    aliased = ac.price_paired_rate_trade(
        costs, {name: alias}, baseline, profile=DefaultProfile(), ucb_z=1.0)
    for key in ("difference_per_probe", "mean_difference", "paired_standard_error",
                "predicted_dloss", "hedged_difference", "candidate_point_cost",
                "probe_ids", "probe_identity_sha256"):
        assert aliased[key] == canonical[key]
    assert aliased["assignment_a"] == canonical["assignment_a"]
    assert aliased["assignment_b"] == canonical["assignment_b"]


def test_paired_trade_still_refuses_genuine_mismatches(measured_payload):
    """The resolved identity keeps every genuine mismatch a refusal."""
    from prismaquant.model_profiles import DefaultProfile
    name, _ = _first(measured_payload)
    costs = _paired_costs(measured_payload, name)
    baseline = {name: "NVFP4A16"}
    with pytest.raises(ValueError, match="missing matched cost row"):
        ac.price_paired_rate_trade(
            costs, {name: "FP8_E5M2"}, baseline, profile=DefaultProfile(), ucb_z=1.0)
    other = next(unit for unit in sorted(measured_payload["costs"]) if unit != name)
    donated = {other: dict(costs[name])}
    with pytest.raises(joint_aura_rows.JointCellCoordinateError, match="produced for"):
        ac.price_paired_rate_trade(
            donated, {other: "FP8_DYNAMIC"}, {other: "NVFP4A16"},
            profile=DefaultProfile(), ucb_z=1.0)
    plain = _paired_costs(measured_payload, name)
    plain[name]["FP8_E4M3"] = {"predicted_dloss": 0.1}
    with pytest.raises(ValueError, match="matched joint AURA currency"):
        ac.price_paired_rate_trade(
            plain, {name: "FP8_E4M3"}, baseline, profile=DefaultProfile(), ucb_z=1.0)
    _, row = _first(measured_payload)
    probe = copy.deepcopy(row["probe_identity"])
    probe["seed_base"] += 1
    operator = copy.deepcopy(row["joint_operator_identity"])
    operator["probe_identity_sha256"] = joint_identity_sha256(probe)
    resampled = make_joint_aura_entry(operator_identity=operator, probe_identity=probe,
        signed_components=row["signed_components_per_probe"])
    forked = _paired_costs(measured_payload, name)
    forked[name]["FP8_E4M3"] = resampled
    with pytest.raises(ValueError, match="align"):
        ac.price_paired_rate_trade(
            forked, {name: "FP8_E4M3"}, baseline, profile=DefaultProfile(), ucb_z=1.0)
