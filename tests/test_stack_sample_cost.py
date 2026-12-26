from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import pytest

from prismaquant.calibration_census import draw_stack_sample
from prismaquant import serving_scope as scope


FIXTURE = Path(__file__).parent / "fixtures" / "stack_lfm_layer18.json"
STEM = "model.layers.18.feed_forward.experts"
MODULE = "model.layers.18.feed_forward.experts"
IMAGE = "example/runtime@sha256:" + "b" * 64


def _fixture():
    return json.loads(FIXTURE.read_text())


def _packed_probe_row(num_experts, per_expert, *, packed_param="gate_up_proj",
                      out_features=8, in_features=4):
    """The probe's own packed row -- the shape the allocator prices bytes from."""
    return {
        "h_trace": float(math.fsum(per_expert)),
        "h_trace_per_expert": [float(v) for v in per_expert],
        "num_experts": int(num_experts),
        "_packed_experts_module": MODULE,
        "_packed_param": packed_param,
        "out_features": out_features,
        "in_features": in_features,
        "n_params": num_experts * out_features * in_features,
        "router_path": None,
        "expert_id": None,
    }


def _profile():
    from prismaquant.model_profiles.lfm2_moe import Lfm2MoeProfile
    return Lfm2MoeProfile()


def test_horvitz_thompson_is_unbiased_for_the_stack_total():
    """Averaged over draws, the estimate equals the full 32-expert sum.

    Sampling is PPS on the probe's own Fisher weights with a certainty stratum,
    so the check is on the ESTIMATOR, not on one lucky draw: the mean over many
    independent draws must sit inside the standard error of that mean.
    """
    rng = random.Random(20260906)
    n_experts, n_draw = 32, 8
    h = [rng.lognormvariate(0.0, 1.0) for _ in range(n_experts)]
    mse = [rng.lognormvariate(-3.0, 0.45) for _ in range(n_experts)]
    truth = math.fsum(hi * mi for hi, mi in zip(h, mse))

    # pi_i = min(1, c*h_i) with c the root of sum_i min(1, c*h_i) = n_draw.
    def probs(c):
        return [min(1.0, c * hi) for hi in h]
    lo, hi_c = 0.0, n_draw / min(h)
    for _ in range(200):
        mid = (lo + hi_c) / 2
        if math.fsum(probs(mid)) < n_draw:
            lo = mid
        else:
            hi_c = mid
    pi = probs((lo + hi_c) / 2)
    assert math.fsum(pi) == pytest.approx(n_draw, rel=1e-9)

    estimates = []
    for trial in range(4000):
        draw_rng = random.Random(trial)
        drawn = [e for e in range(n_experts) if draw_rng.random() < pi[e]]
        if len([e for e in drawn if pi[e] < 1.0]) < 2:
            continue
        estimates.append(math.fsum(h[e] * mse[e] / pi[e] for e in drawn))
    mean = math.fsum(estimates) / len(estimates)
    spread = math.sqrt(math.fsum((v - mean) ** 2 for v in estimates)
                       / (len(estimates) - 1))
    # Two standard errors OF THE MEAN, which is the tolerance an unbiasedness
    # claim actually has; the per-draw spread is far wider and is the point.

    assert abs(mean - truth) < 2.0 * spread / math.sqrt(len(estimates))

    draw = draw_stack_sample({str(i): w for i, w in enumerate(h)}, n_draw, seed=31, stack=STEM)
    assert draw["inclusion_probability"] == pytest.approx({str(i): p for i, p in enumerate(pi)})
    assert set(draw["certainty"]) == {str(i) for i, p in enumerate(pi) if p == 1.0}
    assert len(set(draw["units"])) == n_draw


def test_real_census_matches_the_32_measured_experts():
    data = _fixture()
    stack = f"{STEM}.down_proj"
    h = data["packed_probe_rows"][stack]["h_trace_per_expert"]
    weights = {str(i): w for i, w in enumerate(h)}
    draw = draw_stack_sample(weights, 32, seed=290, stack=stack)
    assert draw["method"] == "census"
    assert draw["inclusion_probability"] == dict.fromkeys(weights, 1.)
    assert sorted(draw["units"]) == sorted(draw["certainty"]) == sorted(weights)
    assert draw["random_draws"] == 0
    losses = [next(a["dloss"] for a in data["member_anchors"][f"{STEM}.{e}.w2"]
                   if a["format_name"] == "PQ_BF16_R256") for e in draw["units"]]
    assert len(losses) == 32
    assert math.fsum(losses) == pytest.approx(0.00872659120936936, rel=1e-12)


def test_zero_weight_has_zero_inclusion_probability():
    draw = draw_stack_sample({"a": 1., "b": 0., "c": 2.}, 3, seed=0, stack=STEM)
    assert draw["units"] == ["a", "c"] and draw["zero_size"] == ["b"]
    assert draw["inclusion_probability"] == {"a": 1., "b": 0., "c": 1.}


def _target():
    return scope.serving_target_from_args(argparse.Namespace(
        serving_runtime_image=IMAGE, serving_execution_mode="eager",
        serving_residency="resident", serving_platform="sm_121"))


def test_stack_rows_resolve_routed_moe_with_no_fallback():
    """The whole point of #290: the explicit scope resolves every unit."""

    stats = {
        f"{STEM}.gate_up_proj": _packed_probe_row(4, [1.0, 2.0, 3.0, 4.0]),
        f"{STEM}.down_proj": _packed_probe_row(
            4, [1.0, 2.0, 3.0, 4.0], packed_param="down_proj", out_features=4),
        "model.layers.18.self_attn.o_proj": {
            "router_path": None, "expert_id": None,
            "out_features": 8, "in_features": 8, "n_params": 64},
    }
    contexts = scope.context_by_unit_from_stats(_target(), stats, _profile())
    assert {n: c.structure for n, c in contexts.items()} == {
        f"{STEM}.gate_up_proj": "routed_moe",
        f"{STEM}.down_proj": "routed_moe",
        "model.layers.18.self_attn.o_proj": "dense"}


def test_a_per_expert_row_without_packed_topology_still_refuses():
    """Principle 14: the scope may not invent a topology it was not given.

    This is the refusal campaign-01 section 7a hit on all nine runs, and it must
    survive #290 -- the fix is to stop EXPANDING the probe, not to teach the
    scope to guess.
    """

    expanded_child = {"router_path": None, "expert_id": 0}
    with pytest.raises(ValueError, match="conflicting router_path/expert_id"):
        scope.unit_structure_from_stats(f"{STEM}.0.w2", expanded_child, _profile())


def test_fixture_records_the_probe_it_was_distilled_from():
    """A committed fixture that cannot say where it came from is a guess."""
    data = _fixture()
    sources = data["sources"]
    probe = next(k for k in sources if k.endswith("probe.pkl"))
    assert len(sources[probe]["sha256"]) == 64
    assert "not the campaign's own calibration draw" in data["note"].replace(
        "NOT", "not")


def test_topology_restamp_refuses_a_table_with_existing_restamp_provenance():

    profile = _profile()
    payload = {"stats": {f"{STEM}.gate_up_proj": _packed_probe_row(1, [1.0])}}
    stamped, summary = scope.restamp_unit_topology(payload, profile)
    with pytest.raises(ValueError) as error:
        scope.restamp_unit_topology(stamped, profile)
    assert str(error.value) == "table already carries a unit topology restamp"
    assert stamped["provenance"]["unit_topology_restamp"] == summary
