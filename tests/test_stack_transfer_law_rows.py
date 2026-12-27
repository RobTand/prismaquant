"""Verify the fitted transfer law and its per-expert predictions."""

import math

import pytest

from prismaquant.rate_surface import (
    RateSurfaceError, StackRateSample, fit_stack_transfer_law, predict_stack_rates,
)

MODULE_A = "model.layers.7.feed_forward.experts"
MODULE_B = "model.layers.8.feed_forward.experts"
REFERENCE = 960
TARGETS = (832, 1088)
#: The transfer-law draw: the experts that were also encoded at 832 and 1088.
LAW_EXPERTS = (0, 2, 5, 7)
EXPERTS = 12
PLANTED = {832: {"w1": (1.05, 1.30), "w3": (0.95, 1.45)},
           1088: {"w1": (0.96, -1.20), "w3": (1.04, -1.35)}}


def _stack(module, offset, sampled=LAW_EXPERTS):
    roles = ("w1", "w3")
    experts = tuple(range(EXPERTS))
    reference = {e: {p: 2 ** (-8 + offset + .21 * e + .37 * i) for i, p in enumerate(roles)}
                 for e in experts}
    measured = {q: {e: {p: 2 ** b * reference[e][p] ** m for p, (m, b) in coefficients.items()}
                    for e in sampled} for q, coefficients in PLANTED.items()}
    return StackRateSample(module, roles, experts, REFERENCE, reference, sampled, measured,
                           {e: 1 + .3 * e for e in experts}, "output_mse")


@pytest.mark.parametrize("extra", [None, MODULE_A, MODULE_B])
def test_predict_all_experts_from_a_held_out_stack(extra):
    stacks = {name: _stack(name, i, LAW_EXPERTS + ((10,) if name == extra else ()))
              for i, name in enumerate((MODULE_A, MODULE_B))}
    target = stacks[MODULE_A]
    law = fit_stack_transfer_law(stacks, hold_out=MODULE_A)
    record = law.as_dict()
    assert record["reference_q256"] == REFERENCE
    assert record["target_q256"] == list(TARGETS)
    assert record["held_out"] == MODULE_A
    assert record["pooled_stacks"] == [MODULE_B]
    row = predict_stack_rates(target, law)
    assert row["sample_experts"] == list(target.sampled_experts)
    assert row["intercept_sample_size"] == len(target.sampled_experts)
    for q, coefficients in PLANTED.items():
        assert record["pooled_rows"][str(q)] == len(stacks[MODULE_B].sampled_experts)
        for p, (slope, intercept) in coefficients.items():
            assert record["slope"][str(q)][p] == pytest.approx(slope, abs=1e-9)
            assert row["intercept"][q][p] == pytest.approx(intercept, abs=1e-9)
        truth = {e: sum(2 ** b * ref[p] ** m for p, (m, b) in coefficients.items())
                 for e, ref in target.reference_mse.items()}
        assert row["predicted_per_expert"][q] == pytest.approx(truth, rel=1e-12)
        assert row["predicted"][q] == pytest.approx(
            math.fsum(target.weights[e] * value for e, value in truth.items()), rel=1e-12)
        error = row["model_error"][q]
        assert error["kind"] == "transfer_law_model_error_log2"
        assert error["is_sampling_error"] is False
        assert error["stack_total_sd_log2"] == pytest.approx(0, abs=1e-12)
        for data in (row, error):
            assert {"dloss_stderr", "dloss_stderr_currency", "estimator", "variance_estimator"}.isdisjoint(data)


def test_a_stack_cannot_supply_its_own_pooled_slope():
    with pytest.raises(RateSurfaceError, match="at least one stack other than"):
        fit_stack_transfer_law([_stack(MODULE_A, 0)], hold_out=MODULE_A)
