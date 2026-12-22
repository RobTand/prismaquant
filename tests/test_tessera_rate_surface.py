"""Tessera rate-surface schedule grammar (#161) and second-moment model (#5504).

Issue #161: ``uniform_column_schedule`` asks Tessera's grammar directly with no
per-block coded minimum.

Issue #5504: ``SecondMomentRateSurface`` preserves the activation floor and
signed weight-activation cross-moment across W4A4, W4A8, and W4A16 regimes.
"""

import dataclasses
import hashlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
import types

import pytest

import prismaquant.tessera_rate_surface as rates
from prismaquant.rust_engines import locate_engine
from prismaquant.tessera_formats import (
    TesseraFormatError,
    family_rate_cap,
    get_tessera_family,
    tessera_serving_route,
)


def _surface(family="TESSERA_E2M1_K1", lo=256, mid=512, hi=768):
    return rates.TesseraRateSurface(
        unit_name="u",
        family=family,
        layout="tight",
        currency="kl",
        anchor_q256=(lo, mid, hi),
        anchor_dloss=(4.0, 2.0, 1.0),
        anchor_stderr=(0.1, 0.1, 0.1),
    )


def test_top_rung_schedule_is_accepted():
    """The rung the old guard refused: zero sub-cap columns in the block."""
    spec = get_tessera_family("TESSERA_E2M1_K1")
    cap = family_rate_cap(spec)
    top = cap * 256 // spec.arity
    schedule = rates.uniform_column_schedule(256, top, family="TESSERA_E2M1_K1")
    assert len(schedule) == 256
    assert set(schedule) == {cap}
    assert sum(schedule) * 256 == top * spec.arity * 256


def test_out_of_bounds_rung_is_refused():
    spec = get_tessera_family("TESSERA_E2M1_K1")
    cap = family_rate_cap(spec)
    with pytest.raises(TesseraFormatError):
        rates.uniform_column_schedule(
            256, cap * 256 // spec.arity + 1, family="TESSERA_E2M1_K1",
        )


def test_short_block_width_is_refused():
    with pytest.raises(TesseraFormatError):
        rates.uniform_column_schedule(320, 512, family="TESSERA_E2M1_K1")


def test_densify_prices_the_top_rung():
    """End to end: the allocator's most-wanted rung densifies, with bytes."""
    alphabets = {1: [0] * 4, 2: [0] * 8, 3: [0] * 16}
    built = rates.densify_rate_surface(
        _surface(), (96, 256), q256_values=[768], alphabets=alphabets,
    )
    assert len(built) == 1
    assert built[0].body_rate_q256 == 768


def _from_probes(activation, residuals, *, unit="u", family="TESSERA_E2M1_K2",
                 contract=None, stderr=None):
    resolved = tessera_serving_route(family).contract if contract is None else contract
    return rates.second_moment_surface_from_probes(
        unit, family, "tight", "joint_aura_predicted_dloss", resolved,
        activation, residuals, anchor_stderr=stderr,
    )


def _probe_loss(activation, residual):
    return sum((a + r) ** 2 for a, r in zip(activation, residual)) / (2 * len(activation))


def _scalar_fit(surface):
    return rates.TesseraRateSurface(surface.unit_name, surface.family, surface.layout, surface.currency,
                                   surface.anchor_q256, surface.anchor_dloss, surface.anchor_stderr)


def test_probe_anchors_and_signed_components():
    activation = (1, 0)
    residuals = {1024: (-1, 0), 768: (0, 4)}
    surface = _from_probes(activation, residuals)
    assert surface.q256_range == (768, 1024)
    for index, q in enumerate(surface.anchor_q256):
        assert surface.predict(q) == surface.anchor_dloss[index] == _probe_loss(activation, residuals[q])
        assert surface.predict_components(q)["cross_moment"] == (0, -1)[index]
        assert surface.provenance(q) == "measured"
    # The two per-probe losses are (0.5, 8) at 768 and (0, 0) at 1024.
    assert surface.anchor_stderr == (3.75, 0)
    assert [surface.predict_stderr(q) for q in (768, 896, 1024)] == [3.75, 3.75, 0]
    assert surface.provenance(896) == "interpolated"
    assert surface.predict_components(896) == pytest.approx(dict(
        predicted_dloss=0.75, activation_floor=0.25, weight_term=1, cross_term=-0.5,
        cross_cosine=-0.5, weight_energy=4, cross_moment=-1, activation_energy=1, probe_count=2,
    ))
    # Single-probe stderr derivation must refuse rather than publish 0.0 certainty.
    with pytest.raises(TesseraFormatError, match="at least two probes"):
        _from_probes((1,), {256: (2,), 512: (-1,)})
    # Explicit caller-supplied stderr still admits K=1.
    explicit = _from_probes((1,), {256: (2,), 512: (-1,)}, stderr={256: 0.2, 512: 0.1})
    assert explicit.probe_count == 1 and explicit.anchor_stderr == (0.2, 0.1)


def test_zero_floor_matches_the_scalar_curve_at_every_rung():
    surface = _from_probes((0, 0, 0), {256: (2, -1, 3), 400: (1, 1, 0), 768: (0.5, 0, 0)},
                           family="TESSERA_BF16_K1")
    scalar = _scalar_fit(surface)
    assert surface.activation_floor == 0
    assert surface.predict_components(512)["cross_cosine"] == 0
    for q in range(256, 769):
        assert surface.predict(q) == pytest.approx(scalar.predict(q), rel=1e-12, abs=0)


def test_signed_cross_moment_preserves_the_small_probe_after_cancellation():
    surface = _from_probes((1e16, 1, -1e16), {256: (1, 1, 1), 768: (0.5, 0.5, 0.5)})
    assert surface.anchor_cross_moment == (1, 0.5)


def test_activation_floor_changes_the_allocation_at_a_fixed_budget():
    rungs = (768, 896, 1024)
    moments, scalars, truth = {}, {}, {}
    # Include both zero-cross (W4A4/W4A8) and varying-cosine (W4A4_COS) units.
    for unit, family, a, decay in (("W4A4", "TESSERA_E2M1_K2", 0.6, 0.25),
                                   ("W4A8", "TESSERA_E4M3_K1", 0.1, 0.5)):
        residuals = {q: (0.6 * decay**i, -0.6 * decay**i) for i, q in enumerate(rungs)}
        activation = (a, a)
        truth[unit] = {q: _probe_loss(activation, r) for q, r in residuals.items()}
        surface = _from_probes(activation, {q: residuals[q] for q in (768, 1024)},
                               unit=unit, family=family)
        moments[unit], scalars[unit] = surface, _scalar_fit(surface)
        assert surface.predict(896) == pytest.approx(truth[unit][896], rel=1e-12)
        assert scalars[unit].predict(896) - truth[unit][896] > 0.004
    # Unit with nonzero cosine shifting from 0 at 768 to -1 at 1024 (midpoint -0.5).
    cos_act = (0.4, 0.0)
    cos_res = {768: (0.0, 0.4), 896: (-0.1, 0.1 * 3**0.5), 1024: (-0.1, 0.0)}
    truth["W4A4_COS"] = {q: _probe_loss(cos_act, r) for q, r in cos_res.items()}
    cos_surf = _from_probes(cos_act, {768: cos_res[768], 1024: cos_res[1024]},
                            unit="W4A4_COS", family="TESSERA_E2M1_K2")
    assert cos_surf.predict_components(896)["cross_cosine"] == pytest.approx(-0.5)
    assert cos_surf.predict(896) == pytest.approx(truth["W4A4_COS"][896], rel=1e-12)
    moments["W4A4_COS"], scalars["W4A4_COS"] = cos_surf, _scalar_fit(cos_surf)
    assert moments["W4A4"].activation_floor == pytest.approx(0.18)
    costs = {unit: {q: q for q in rungs} for unit in truth}
    fitted, naive = (rates.allocation_regret(model, truth, unit_bytes=costs, byte_budget=768 * 2 + 896)
                     for model in (moments, scalars))
    assert fitted["assignment_interpolated"] == fitted["assignment_truth"] == {
        "W4A4": 896, "W4A8": 768, "W4A4_COS": 768,
    }
    assert fitted["regret_pct"] == 0
    assert naive["assignment_interpolated"] != fitted["assignment_truth"]
    assert naive["regret_pct"] > 5


def test_negative_cross_moments_allow_a_nonmonotone_total():
    activation = (1, 0)
    residuals = {256: (-2, 0), 512: (-0.75, 0), 768: (-0.25, 0)}
    surface = _from_probes(activation, residuals)
    assert surface.anchor_dloss == tuple(_probe_loss(activation, r) for r in residuals.values())
    with pytest.raises(TesseraFormatError, match="strictly decrease"):
        _scalar_fit(surface)
    assert all(surface.predict(q) >= 0 for q in range(256, 769))


def test_residual_energy_includes_the_component_orthogonal_to_the_reference():
    activation, reference = (1, 0), (4, 0)
    residual = (1, 3**0.5)
    rho = sum(x * y for x, y in zip(residual, reference)) / sum(x*x for x in reference)
    projected = tuple(rho * x for x in reference)
    # cos(theta) = 1/2. Projection loses three quarters of the four units of energy.
    assert sum(x*x for x in projected) == 1
    truth = _probe_loss(activation, residual)
    assert truth - _probe_loss(activation, projected) == pytest.approx(0.75)
    surface = _from_probes(activation, {768: reference, 1024: (0, 1)})
    assert surface.predict_components(896)["weight_energy"] == pytest.approx(4)
    assert surface.predict(896) == pytest.approx(truth)


def _moments(**overrides):
    family = overrides.get("family", "TESSERA_E2M1_K2")
    fields = dict(unit_name="u", family=family, layout="tight",
                  currency="joint_aura_predicted_dloss",
                  activation_contract=tessera_serving_route(family).contract,
                  probe_count=2, activation_energy=1, anchor_q256=(256, 768),
                  anchor_weight_energy=(16, 1), anchor_cross_moment=(0, -1),
                  anchor_stderr=(0.1, 0.2))
    return rates.SecondMomentRateSurface(**(fields | overrides))


@pytest.mark.parametrize("fields", [
    {"probe_count": count} for count in (0, -1, True, 1.0)
] + [
    {"activation_contract": " "}, {"activation_contract": "w8a8-dynamic-e4m3-channel"},
    {"family": "TESSERA_BF16_K1", "activation_energy": 1.0},
    {"activation_energy": -1}, {"activation_energy": float("nan")},
    {"activation_energy": 0}, {"anchor_cross_moment": (4.01, 0)}, {"anchor_cross_moment": (0, -1.01)},
    {"anchor_cross_moment": (4.0 * (1.0 + 1e-9), 0)},
    {"anchor_cross_moment": (float("inf"), 0)}, {"anchor_cross_moment": (0,)},
    {"anchor_weight_energy": (1, 0)}, {"anchor_weight_energy": (1, -1)}, {"anchor_weight_energy": (1, 1)},
    {"anchor_weight_energy": (1, 2)}, {"anchor_weight_energy": (float("inf"), 1)},
    {"anchor_weight_energy": (2,)}, {"anchor_stderr": (-1, 0)}, {"anchor_stderr": (0, float("nan"))},
    {"anchor_stderr": (0,)}, {"anchor_q256": (768, 256)}, {"anchor_q256": (256, 256)},
    {"anchor_q256": (True, 768)}, {"anchor_q256": (256.0, 768)},
    dict(probe_count=1, activation_energy=0.9 * sys.float_info.max,
         anchor_weight_energy=(0.9 * sys.float_info.max, 0.8 * sys.float_info.max),
         anchor_cross_moment=(0.9 * sys.float_info.max, 0.0)),
    dict(anchor_q256=(256,), anchor_weight_energy=(16,), anchor_cross_moment=(0,), anchor_stderr=(0,)),
])
def test_invalid_second_moments_raise_format_error(fields):
    with pytest.raises(TesseraFormatError):
        _moments(**fields)


def test_cauchy_schwarz_roundoff_clamps_cosine_and_loss():
    eps = 8.0 * sys.float_info.epsilon
    cross = -(1.0 + eps)
    surface = _moments(anchor_cross_moment=(4.0 * (1.0 + eps), cross))
    assert surface.predict_components(256)["cross_cosine"] == 1
    tip = surface.predict_components(768)
    assert (tip["cross_moment"], tip["cross_cosine"], tip["predicted_dloss"]) == (cross, -1, 0)
    assert surface.anchor_dloss[-1] == 0


def test_anchor_sums_before_rounding_a_subnormal_mean():
    tiny = 2.0**-1074
    surface = _moments(probe_count=1, activation_energy=tiny,
                       anchor_weight_energy=(2 * tiny, tiny), anchor_cross_moment=(tiny, tiny))
    assert surface.anchor_dloss[-1] == surface.predict(768) == 2 * tiny


def test_weight_energy_stays_between_finite_anchors_at_the_float_limit():
    low = float.fromhex("0x1.fffffffffffffp1023")
    high = float.fromhex("0x1.ffffffffffffdp1023")
    surface = _moments(activation_energy=0, anchor_weight_energy=(low, high), anchor_cross_moment=(0, 0))
    assert high <= surface.predict_components(512)["weight_energy"] <= low


def test_probe_mean_and_stderr_can_fit_when_a_single_quadratic_exceeds_float_range():
    amplitude = 1.25e154
    surface = _from_probes((amplitude, 0), {256: (amplitude, 0), 768: (0, 1)})
    # For two losses (2 * amplitude squared, 0), both mean and SE equal amplitude squared.
    expected = amplitude * amplitude
    assert surface.predict(256) == pytest.approx(expected)
    assert surface.predict_stderr(256) == pytest.approx(expected)


@pytest.mark.parametrize(("activation", "residuals", "stderr"), [
    ((), {256: (), 768: ()}, None), ((1, 0), {256: (2, 0), 768: (1,)}, None),
    ((float("inf"),), {256: (2,), 768: (1,)}, None), ((1,), {256: (float("nan"),), 768: (1,)}, None),
    ((1,), {True: (2,), 768: (1,)}, None), ((1,), {256: (2,), "768": (1,)}, None),
    ((1,), {256: (2,), 768: (1,)}, {256: 1}), ((1,), {256: (2,), 768: (1,)}, {256: 1, 768: 0, 900: 0}),
])
def test_invalid_probe_rows_raise_format_error(activation, residuals, stderr):
    with pytest.raises(TesseraFormatError):
        _from_probes(activation, residuals, stderr=stderr)


@pytest.mark.parametrize("q", [255, 769, True, 512.0])
def test_moment_surface_refuses_invalid_queries(q):
    surface = _moments()
    for query in (surface.predict, surface.predict_components, surface.predict_stderr, surface.provenance):
        with pytest.raises(TesseraFormatError):
            query(q)


def test_leave_one_anchor_out_marks_zero_loss_misses_infinite():
    chord = (3 - 2**0.5) / 4
    for low, middle, expected, predicted in [((0, 4), (0, -1), 0.5, chord),
                                             ((0, 4), (-1, 0), 0, chord),
                                             ((-2, 0), (0, 1), 0.5, 0)]:
        surface = _from_probes((1, 0), {256: low, 512: middle, 768: (-0.5, 0)})
        report = rates.leave_one_anchor_out(surface)
        row, = report["per_anchor"]
        assert row["true_dloss"] == expected
        assert row["predicted_dloss"] == pytest.approx(predicted)
        assert row["abs_error"] == pytest.approx(abs(predicted - expected))
        if expected and predicted:
            assert 2**row["log2_error"] == pytest.approx(predicted / expected)
            assert row["rel_error_pct"] == pytest.approx(100 * (predicted / expected - 1))
        elif expected == 0 and predicted > 0:
            assert row["log2_error"] == math.inf and row["rel_error_pct"] == math.inf
            assert report["max_abs_log2_error"] == math.inf
        else:
            assert row["log2_error"] == -math.inf and row["rel_error_pct"] == -100.0
            assert report["max_abs_log2_error"] == math.inf
    # 4-anchor surface with one zero-loss miss must propagate +inf to summary max.
    four = _from_probes((1, 0), {256: (-2, 0), 512: (0, 1), 768: (-0.5, 0), 1024: (-0.25, 0)})
    four_report = rates.leave_one_anchor_out(four)
    assert four_report["max_abs_log2_error"] == math.inf
    # Exact zero match reports 0.0 error (not inf or None).
    zero_exact = _from_probes((1, 0), {256: (-2, 0), 512: (-1, 0), 768: (-0.5, 0)})
    zrow, = rates.leave_one_anchor_out(zero_exact)["per_anchor"]
    assert zrow["true_dloss"] == 0.0 and zrow["predicted_dloss"] == 0.0
    assert zrow["log2_error"] == 0.0 and zrow["rel_error_pct"] == 0.0
    scalar_row, = rates.leave_one_anchor_out(_surface())["per_anchor"]
    assert scalar_row == dict(q256=512, true_dloss=2, predicted_dloss=2, log2_error=0, rel_error_pct=0)


@pytest.mark.parametrize(("tip", "middle", "regret"), [(-1, -2, 0), (-0.5, -1, float("inf"))])
def test_allocation_regret_at_zero_measured_loss(tip, middle, regret):
    activation = (1, 0)
    residuals = {256: (0, 4), 512: (middle, 0), 768: (tip, 0)}
    surface = _from_probes(activation, {q: residuals[q] for q in (256, 768)})
    truth = {"u": {q: _probe_loss(activation, r) for q, r in residuals.items()}}
    report = rates.allocation_regret({"u": surface}, truth, unit_bytes={"u": {q: q for q in residuals}},
                                     byte_budget=768)
    assert report["true_loss_deciding_on_truth"] == 0
    assert report["regret_pct"] == regret


def test_densify_retains_moment_prices_stderr_and_provenance():
    surface = _from_probes((1, 0), {768: (0, 4), 1024: (-1, 0)}, family="TESSERA_E4M3_K1",
                           stderr={1024: 0.1, 768: 0.2})
    middle, anchor = rates.densify_rate_surface(surface, (64, 256), q256_values=[896, 1024])
    assert (middle.body_rate_q256, middle.predicted_dloss_mean, middle.variant_label) == (896, 0.75, "interpolated")
    assert (anchor.body_rate_q256, anchor.predicted_dloss_mean, anchor.variant_label) == (1024, 0, "measured")
    assert (middle.predicted_dloss_stderr, anchor.predicted_dloss_stderr) == (0.2, 0.1)
    assert 0 < middle.memory_bytes < anchor.memory_bytes
    with pytest.raises(TesseraFormatError):
        rates.densify_rate_surface(surface, (64, 256), q256_values=[896.5])


def test_leave_one_anchor_out_observed_dloss_paths():
    scalar = _surface()
    row, = rates.leave_one_anchor_out(scalar, observed_dloss={512: 4.0})["per_anchor"]
    assert row["true_dloss"] == 4.0 and row["predicted_dloss"] == pytest.approx(2.0)
    assert row["log2_error"] == pytest.approx(-1.0) and row["rel_error_pct"] == pytest.approx(-50.0)
    for bad in ({}, {512: -0.1}, {512: 0.0}):
        with pytest.raises(TesseraFormatError):
            rates.leave_one_anchor_out(scalar, observed_dloss=bad)
    moment = _from_probes((1, 0), {256: (0, 4), 512: (0, -1), 768: (-0.5, 0)})
    mrow, = rates.leave_one_anchor_out(moment, observed_dloss={512: 0.0})["per_anchor"]
    assert mrow["true_dloss"] == 0.0 and mrow["log2_error"] == math.inf
    for bad in ({}, {512: -0.1}):
        with pytest.raises(TesseraFormatError):
            rates.leave_one_anchor_out(moment, observed_dloss=bad)


# --- Rust core differential oracle: the Python reference is the oracle, bit for bit (#5643) ---------------

RS, PIN = locate_engine("pq-rate-surface-rs")


def _stack(rng, name, experts, targets, projections, spread, weighted):
    frame = tuple(range(experts))
    sampled = tuple(sorted(rng.sample(frame, rng.randint(3, experts))))
    level = lambda: 2.0 ** (rng.uniform(-spread, spread) - 6)
    reference = {e: {p: level() for p in projections} for e in frame}
    drop = {r: rng.uniform(0.5, 1.5) for r in targets}
    sampled_mse = {r: {e: {p: 2.0 ** max(-1000, min(1000, math.log2(reference[e][p]) * drop[r] + rng.uniform(-1, 1))) for p in projections}
                       for e in sampled} for r in targets}
    weights = {e: rng.uniform(-0.5 if weighted == "negative" else 0.1, 2.0) for e in frame} if weighted else None
    return rates.StackRateSample(name, projections, frame, 960, reference, sampled, sampled_mse, weights, "c")


def _gate_case(seed):
    rng = random.Random(seed)
    targets = (640, 768, 896)[: rng.randint(1, 3)]
    projections = ("down", "gate", "up")[: rng.randint(1, 3)]
    spread = rng.choice((2.0, 8.0, 500.0, 1000.0))
    weighted = rng.choice((None, "positive", "negative"))
    records = {f"s{i}": _stack(rng, f"s{i}", rng.randint(4, 9), targets, projections, spread, weighted)
               for i in range(rng.randint(2, 4))}
    menu = (*targets, 960)
    unit_bytes = {n: {r: r * rng.randint(900, 1100) + rng.choice((0, 0, 7)) for r in menu} for n in records}
    cheap = sum(min(unit_bytes[n].values()) for n in records)
    full = sum(max(unit_bytes[n].values()) for n in records)
    budget = int(cheap + rng.uniform(-0.05, 1.1) * (full - cheap))
    return records, dict(unit_bytes=unit_bytes, byte_budget=max(budget, 1), draws=rng.choice((50, 64)), seed=seed)


def _outcome(call):
    try:
        return "ok", call()
    except Exception as exc:  # refusals and overflows must also match the reference
        return type(exc).__name__, str(exc)


def _predict(pairs, data):
    def loss(surface, rate):
        if isinstance(surface, rates.SecondMomentRateSurface):
            return surface.predict_components(rate)["predicted_dloss"]
        lo, hi, fraction = rates._anchor_bracket(surface.anchor_q256, rate)
        if lo == hi:
            return surface.anchor_dloss[lo]
        left, right = map(math.log2, (surface.anchor_dloss[lo], surface.anchor_dloss[hi]))
        return 2.0 ** (left + (right - left) * fraction)
    return [{r: loss(s, r) for r in rungs} for s, rungs in pairs]


def _greedy(score, sizes, budget, **kwargs):
    menus = {n: sorted(rates._distinct_prices(score[n], sizes[n])) for n in sorted(score)}
    chosen = {n: menu[0] for n, menu in menus.items()}
    spent = sum(sizes[n][q] for n, q in chosen.items())
    rates._check_floor(spent, budget)
    while True:
        best = 0
        for n, q in chosen.items():
            for r in menus[n]:
                step = sizes[n][r] - sizes[n][q]
                if r > q and 0 < step <= budget - spent:
                    benefit = (score[n][q] - score[n][r]) / step
                    if benefit > best:
                        best, choice = benefit, (n, r, step)
        if not best:
            return chosen
        n, chosen_rate, step = choice
        chosen[n] = chosen_rate
        spent += step


def _draws(samples, draws, seed):
    rng = random.Random(seed)
    laws = {n: rates.fit_stack_transfer_law(samples, hold_out=n) for n in samples}
    for i in range(draws + 1):
        table = {}
        for n in sorted(samples):
            sample = samples[n]
            if i:
                ids = sample.sampled_experts
                sample = dataclasses.replace(sample, sampled_experts=tuple(rng.choices(ids, k=len(ids))))
            table[n] = rates.predict_stack_rates(sample, laws[n])
        yield table


def _transfer(samples, sizes, draws, seed, reference, targets, budgets, data):
    def totals(table):
        return {n: {reference: samples[n].reference_total(), **row["predicted"]} for n, row in table.items()}
    base, *truths = map(totals, _draws(samples, draws, seed))
    curves = []
    for budget in budgets:
        selected = _greedy(base, sizes, budget)
        values = []
        for truth in truths:
            def loss(assignment):
                return math.fsum(truth[n][r] for n, r in assignment.items())
            values.append((loss(selected) / loss(_greedy(truth, sizes, budget)) - 1.0) * 100.0)
        curves.append(sorted(values))
    return curves, _greedy(base, sizes, budgets[0])


def _scores(samples, draws, seed, population, changed, reference, targets, data):
    def scores(table):
        def value(n, e, p, r):
            x = samples[n].reference_mse[e][p]
            if r != reference:
                x = 2.0 ** (table[n]["intercept"][r][p] + table[n]["slope"][r][p] * math.log2(x))
            return samples[n].weight(e) * x
        return {u: {f: math.fsum(value(n, e, p, r) for n, e, p in population[u]) for f, r in menu.items()}
                for u, menu in changed.items()}
    base, *truths = map(scores, _draws(samples, draws, seed))
    return base, truths


def _both(monkeypatch, call):
    with monkeypatch.context() as reference:
        reference.setattr(rates, "_rs_predict", _predict)
        reference.setattr(rates, "_greedy_allocate", _greedy)
        reference.setattr(rates, "_rs_transfer", _transfer)
        reference.setattr(rates, "_rs_scores", _scores)
        want = _outcome(call)
    return want, _outcome(call)


@pytest.fixture
def served(monkeypatch):
    """(op, exit status) of every spawn of the Rust core, so a test can prove which call Rust served."""
    calls, run = [], subprocess.run

    def spy(*args, **kwargs):
        done = run(*args, **kwargs)
        calls.append((json.loads(kwargs["input"])["op"], done.returncode))
        return done

    monkeypatch.setattr(subprocess, "run", spy)
    return calls


_GREEDY = ({"a": {1: 2.0, 2: 1.0}, "b": {1: 2.0, 2: 1.0}}, {"a": {1: 1, 2: 2}, "b": {1: 1, 2: 2}}, 4)


@pytest.fixture
def engine(monkeypatch, tmp_path):
    """A real executable file for PQ_RATE_SURFACE_RS; these tests stub subprocess.run, so it never runs."""
    path = tmp_path / "engine"
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    monkeypatch.delenv("PQ_RATE_SURFACE_RS_SHA256", raising=False)
    monkeypatch.setenv("PQ_RATE_SURFACE_RS", str(path))
    return path


def _stub(monkeypatch, code, out=b""):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, code, out, b"boom"))


@pytest.mark.parametrize(("code", "reply"), [
    (0, b"null"), (0, b"[]"), (0, b"not json"), (0, b"{}"), (0, b'{"chosen": null}'), (0, b'{"chosen": [2]}'),
    (0, b'{"chosen": [1]}'), (0, b'{"chosen": [1, 2]}'), (0, b'{"chosen": [1, true]}'), (0, b'{"chosen": [1, "1"]}'),
    (0, b'{"chosen": [0, 1], "chosen": [1, 1]}'), (0, b'{"chosen": [0, 1], "extra": 1}'), (0, b'{"chosen": [0, 1], "x": NaN}'),
    (0, b'{"chosen": [0, 1], "x": Infinity}'), (0, b'\xff\xfe'), (0, b'{"chosen": [0, 1]}\xff'),
    (1, b""), (3, b""), (101, b""), (-9, b"")])
def test_bridge_fails_closed_on_a_bad_reply(monkeypatch, engine, code, reply):
    _stub(monkeypatch, code, reply)
    with pytest.raises(RuntimeError, match="pq-rate-surface-rs"):
        rates._greedy_allocate(*_GREEDY)


@pytest.mark.parametrize("reply", [b"null", b'{"predicted": []}', b'{"predicted": [[1.0]]}', b'{"predicted": [[null, 1.0]]}',
                                   b'{"predicted": [[1, 2.0]]}', b'{"predicted": [[1.0, 2.0], [3.0]]}',
                                   b'{"predicted": [[NaN, 1.0]]}', b'{"predicted": [[1e999, 1.0]]}',
                                   b'{"predicted": [[1.0, 2.0]], "predicted": [[1.0, 2.0]]}'])
def test_bridge_checks_every_predicted_row(monkeypatch, engine, reply):
    _stub(monkeypatch, 0, reply)
    with pytest.raises(RuntimeError, match="pq-rate-surface-rs"):
        rates._rs_predict([(_surface(), [300, 600])], rates._rs_read())


def test_a_reply_over_the_byte_budget_is_refused(monkeypatch, engine):
    _stub(monkeypatch, 0, b'{"chosen": [1, 1]}')
    with pytest.raises(RuntimeError, match="byte budget"):
        rates._greedy_allocate(*_GREEDY[:2], 3)


def test_refusal_raises_and_a_good_reply_is_used(monkeypatch, engine):
    monkeypatch.setenv("PQ_RATE_SURFACE_RS_SHA256", hashlib.sha256(engine.read_bytes()).hexdigest())
    _stub(monkeypatch, 2)
    with pytest.raises(TesseraFormatError, match="boom"):
        rates._greedy_allocate(*_GREEDY)
    _stub(monkeypatch, 0, b'{"chosen": [0, 1]}')
    assert rates._greedy_allocate(*_GREEDY) == {"a": 1, "b": 2}


def test_one_public_call_reads_and_verifies_the_engine_once(monkeypatch):
    reads, read = [], rates._rs_read
    monkeypatch.setattr(rates, "_rs_read", lambda: reads.append(1) or read())
    surfaces, truth, sizes, _ = _surfaces_case(3)
    rates.allocation_regret(surfaces, truth, unit_bytes=sizes, byte_budget=sum(max(row.values()) for row in sizes.values()))
    assert len(reads) == 1
    records, _ = _population(random.Random(0))
    bytes_ = {n: {640: 700, 768: 800, 960: 1000} for n in records}
    rates.stack_transfer_regret_gate(records, unit_bytes=bytes_, byte_budget=2400, draws=50, seed=3)
    assert len(reads) == 2


@pytest.mark.parametrize("kind", ["empty", "blank", "relative", "missing", "symlink", "directory", "fifo", "plain", "parent-symlink",
                                  "dotdot", "double-slash", "other-exec", "empty-pin", "short-pin", "upper-pin", "wrong-pin"])
def test_a_broken_engine_setting_fails_before_any_input_is_judged(monkeypatch, tmp_path, engine, kind):
    (tmp_path / "link").symlink_to(engine)
    os.mkfifo(tmp_path / "fifo")
    (tmp_path / "plain").write_text("x")
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "engine").write_bytes(engine.read_bytes())
    (tmp_path / "real" / "engine").chmod(0o755)
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    paths = {"empty": "", "blank": "  ", "relative": "engine", "missing": str(tmp_path / "none"), "symlink": str(tmp_path / "link"),
             "directory": str(tmp_path), "fifo": str(tmp_path / "fifo"), "plain": str(tmp_path / "plain"),
             "parent-symlink": str(tmp_path / "alias" / "engine"), "dotdot": f"{tmp_path}/real/../real/engine", "double-slash": f"/{engine}"}
    pins = {"empty-pin": "", "short-pin": "abc", "upper-pin": "A" * 64, "wrong-pin": "0" * 64}
    if kind == "other-exec":  # an execute bit that belongs to someone else is no permission for this process
        if os.geteuid() == 0:
            pytest.skip("root may execute any file with an execute bit")
        engine.chmod(0o601)
    monkeypatch.setenv("PQ_RATE_SURFACE_RS", paths.get(kind, str(engine)))
    if kind in pins:
        monkeypatch.setenv("PQ_RATE_SURFACE_RS_SHA256", pins[kind])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("spawned"))
    with pytest.raises(RuntimeError, match="PQ_RATE_SURFACE_RS"):
        rates._greedy_allocate({"a": {1: 2, 2: 1}}, {"a": {1: 1, 2: 2}}, 2)  # integer scores: the engine would never take them
    with pytest.raises(RuntimeError, match="PQ_RATE_SURFACE_RS"):
        rates.stack_transfer_regret_gate({}, unit_bytes={}, byte_budget=1)  # would otherwise raise TesseraFormatError


@pytest.mark.parametrize("pin", ["", "abc", "0" * 64, hashlib.sha256(b"x").hexdigest()])
def test_a_pin_without_an_engine_path_fails_instead_of_being_ignored(monkeypatch, pin):
    monkeypatch.delenv("PQ_RATE_SURFACE_RS", raising=False)
    monkeypatch.setenv("PQ_RATE_SURFACE_RS_SHA256", pin)
    with pytest.raises((RuntimeError, ValueError), match="PQ_RATE_SURFACE_RS_SHA256"):
        rates._greedy_allocate(*_GREEDY)


@pytest.mark.parametrize("pinned", [False, True])
def test_the_executed_bytes_are_the_verified_bytes_even_if_the_file_changes_afterwards(monkeypatch, engine, pinned):
    original = engine.read_bytes()
    if pinned:
        monkeypatch.setenv("PQ_RATE_SURFACE_RS_SHA256", hashlib.sha256(original).hexdigest())
    seen = []

    def run(argv, **kwargs):
        engine.write_bytes(b"#!/bin/sh\necho changed after verification\n")
        with open(argv[0], "rb") as executed:
            seen.append(executed.read())
        writer = os.open(argv[0], os.O_RDWR)
        try:
            with pytest.raises(OSError):  # the sealed copy cannot be written either
                os.write(writer, b"x")
        finally:
            os.close(writer)
        return subprocess.CompletedProcess(argv, 0, b'{"chosen": [0, 1]}', b"")

    monkeypatch.setattr(subprocess, "run", run)
    assert rates._greedy_allocate(*_GREEDY) == {"a": 1, "b": 2}
    assert seen == [original]


def test_an_infeasible_primary_budget_is_refused_before_a_huge_sensitivity_factor_overflows():
    records, kwargs = _gate_case(1)
    with pytest.raises(TesseraFormatError, match="cheapest assignment"):
        rates.stack_transfer_regret_gate(records, **{**kwargs, "byte_budget": 2, "budget_sensitivity": (1e308,)})


def test_transfer_gate_runs_in_rust_and_matches_python_bit_for_bit(monkeypatch, served):
    outcomes = []
    for seed in range(120):
        records, kwargs = _gate_case(seed)
        want, got = _both(monkeypatch, lambda: rates.stack_transfer_regret_gate(records, **kwargs))
        if want[0] == "ok":
            assert got == want, seed
        else:
            assert got[0] == "TesseraFormatError", seed
        outcomes.append(want[0])
    assert outcomes.count("ok") > 60 and len(set(outcomes)) > 1  # parity holds on passes and on refusals
    assert served.count(("transfer_regret", 0)) > 60 and ("transfer_regret", 2) in served


def test_a_subclass_that_overrides_the_reference_total_is_refused(monkeypatch, served):
    class Doubled(rates.StackRateSample):
        def reference_total(self):
            return 2.0 * super().reference_total()

    records, _ = _population(random.Random(0))
    kwargs = dict(unit_bytes={n: {640: 700, 768: 800, 960: 1000} for n in records}, byte_budget=2400, draws=50, seed=3)
    records = {n: Doubled(**{f.name: getattr(r, f.name) for f in dataclasses.fields(r)}) for n, r in records.items()}
    with pytest.raises(TypeError, match="uniform population"):
        rates.stack_transfer_regret_gate(records, **kwargs)
    assert not served


def _surfaces_case(seed):
    rng = random.Random(seed)
    grid = sorted(rng.sample(range(256, 2048, 16), 5))
    names = [f"u{i}" for i in range(rng.randint(1, 5))]
    truth = {n: {q: 2.0 ** -(i * 0.7 + rng.uniform(0.0, 0.3)) for i, q in enumerate(grid)} for n in names}
    sizes = {n: {q: q * rng.randint(1, 3) + rng.randint(0, 9) for q in grid} for n in names}
    surfaces = {n: rates.TesseraRateSurface(n, "TESSERA_E2M1_K1", "tight", "c", tuple(grid[::2]),
                tuple(truth[n][q] for q in grid[::2]), (0.1,) * 3) for n in names}  # grid[1], grid[3] are interior
    budget = rng.randint(sum(min(s.values()) for s in sizes.values()) - 2, sum(max(s.values()) for s in sizes.values()))
    return surfaces, truth, sizes, budget


def test_interior_chords_and_greedy_match_python_bit_for_bit(monkeypatch, served):
    for seed in range(200):
        surfaces, truth, sizes, budget = _surfaces_case(seed)
        before = len(served)
        want, got = _both(monkeypatch, lambda: rates.allocation_regret(surfaces, truth, unit_bytes=sizes, byte_budget=budget))
        assert got == want, seed
        assert ("predict", 0) in served[before:], seed  # this very call priced its interior rungs in Rust
        want, got = _both(monkeypatch, lambda: rates._greedy_allocate(truth, sizes, budget))
        assert got == want, seed
    assert served.count(("greedy", 0)) > 300


def _moment(**kw):
    return rates.SecondMomentRateSurface(**{**dict(
        unit_name="m", family="TESSERA_E4M3_K1", layout="tight", currency="c",
        activation_contract=rates.tessera_serving_route("TESSERA_E4M3_K1", rung=768).contract, probe_count=3,
        activation_energy=2.0, anchor_q256=(768, 1024, 1280), anchor_weight_energy=(4.0, 2.0, 0.5),
        anchor_cross_moment=(1.0, -0.5, 0.25), anchor_stderr=(0.1, 0.1, 0.1)), **kw})


@pytest.mark.parametrize(("surface", "rungs", "ran"), [
    (_surface(lo=256, mid=512, hi=768), (256, 300, 512, 600, 768), "chord"),
    (rates.TesseraRateSurface("w", "TESSERA_E2M1_K1", "tight", "c", (0, 2 ** 54 + 2), (4.0, 1.0), (0.1, 0.1)), (2 ** 53 + 1,), "refused"),
    (rates.TesseraRateSurface("v", "TESSERA_E2M1_K1", "tight", "c", (1 - 2 ** 53, 2 ** 53 - 1), (4.0, 1.0), (0.1, 0.1)), (2 ** 53 - 2,), "refused"),
    (rates.TesseraRateSurface("m", "TESSERA_E2M1_K1", "tight", "c", (0, 2 ** 53), (4.0, 1.0), (0.1, 0.1)), (2 ** 52 + 1,), "chord"),
    (rates.TesseraRateSurface("e", "TESSERA_E2M1_K1", "tight", "c", (-2 ** 63, -2 ** 63 + 4), (4.0, 1.0), (0.1, 0.1)), (-2 ** 63 + 2,), "chord"),
    (_moment(), (768, 800, 1024, 1100, 1280), "moment"),
    (_moment(activation_energy=0.0, anchor_cross_moment=(0.0, 0.0, 0.0)), (900, 1280), "moment")])
def test_dense_rung_prices_match_python_exactly_and_wide_spans_are_refused(monkeypatch, served, surface, rungs, ran):
    call = lambda: rates._rs_predict([(surface, rungs)], rates._rs_read())
    if ran == "refused":
        with pytest.raises(TesseraFormatError, match="anchor span"):
            call()
    else:
        want, got = _both(monkeypatch, call)
        assert got == want and want[0] == "ok"
    assert served == [("predict", 2 if ran == "refused" else 0)]


@pytest.mark.parametrize(("surface", "shape", "rungs", "alphabets"), [
    (_surface(), (96, 256), [384, 640, 768], {1: [0] * 4, 2: [0] * 8, 3: [0] * 16}), (_moment(), (64, 256), [896, 1152, 1280], None)])
def test_densify_prices_its_dense_rungs_in_one_rust_call(monkeypatch, served, surface, shape, rungs, alphabets):
    price = lambda: [(c.body_rate_q256, c.predicted_dloss_mean, c.predicted_dloss_stderr, c.variant_label)
                     for c in rates.densify_rate_surface(surface, shape, q256_values=rungs, alphabets=alphabets)]
    want, got = _both(monkeypatch, price)
    assert got == want and want[0] == "ok" and len(want[1]) == 3
    assert served == [("predict", 0)]


def _population(rng, stacks=3):
    targets, projections = (640, 768), ("down", "up")
    records = {f"s{i}": _stack(rng, f"s{i}", 6, targets, projections, 3.0, "positive") for i in range(stacks)}
    return records, {f"u{i}": tuple((n, e, p) for e in s.experts for p in s.projections)
                     for i, (n, s) in enumerate(records.items())}


class _Problem:
    """The scalar solver's surface that the production gate reads; the exact optimum by enumeration."""
    currency, solver_contract, legal_formats = "c", "stub", {f"u{i}": ("A", "B") for i in range(3)}
    sizes = {"A": 100, "B": 60}

    def budget_scope(self):
        return {"stub": 1}

    def evidence_inputs(self):
        return {"stub": 1}

    def prepare(self, table):
        loss = lambda assignment: math.fsum(table[u][f] for u, f in assignment.items())
        fits = lambda assignment, cap: sum(self.sizes[f] for f in assignment.values()) <= cap

        def solve(cap):
            options = [dict(zip(table, c)) for c in itertools.product("AB", repeat=len(table)) if fits(dict(zip(table, c)), cap)]
            best = min(options, key=loss, default=None)
            return best and types.SimpleNamespace(assignment=best, exact_bytes=sum(self.sizes[f] for f in best.values()))
        return solve, loss


def test_production_gate_scores_in_rust_and_matches_python_bit_for_bit(monkeypatch, served):
    for seed in range(12):
        records, population = _population(random.Random(seed))
        call = lambda: rates.production_stack_transfer_regret_gate(
            records, problem=_Problem(), population=population, format_rates={"A": 960, "B": 640}, byte_budget=240 + 10 * seed,
            draws=50, seed=seed)
        want, got = _both(monkeypatch, call)
        assert got == want and want[0] == "ok", seed
    assert served.count(("transfer_scores", 0)) >= 10


@pytest.mark.parametrize("reason,exit_code", [
    ("three pooled rows", 2), ("no spread", 2), ("loss currency", None), ("projections", None),
])
def test_production_gate_reports_insufficient_transfer_evidence(served, reason, exit_code):
    records, population = _population(random.Random(0), stacks=2)
    if reason == "three pooled rows":
        records = {n: dataclasses.replace(s, sampled_experts=s.sampled_experts[:2]) for n, s in records.items()}
    elif reason == "no spread":
        records = {n: dataclasses.replace(s, reference_mse={e: dict.fromkeys(s.projections, 1.0) for e in s.experts})
                   for n, s in records.items()}
    elif reason == "loss currency":
        records["s1"] = dataclasses.replace(records["s1"], currency="other")
    else:
        records["s1"] = dataclasses.replace(records["s1"], projections=("up", "down"))
    verdict = rates.production_stack_transfer_regret_gate(
        records, problem=_Problem(), population=population, format_rates={"A": 960, "B": 640},
        byte_budget=120, draws=50)
    assert verdict["status"] == "insufficient_evidence" and verdict["passes"] is False
    assert reason in verdict["evidence_reason"]
    assert served == ([("transfer_scores", exit_code)] if exit_code else [])


def test_transfer_gates_use_the_shared_target_rungs(served):
    records, population = _population(random.Random(0), stacks=2)
    extra = records["s0"]
    records["s0"] = dataclasses.replace(extra, sampled_mse=extra.sampled_mse | {896: extra.sampled_mse[768]})
    research = rates.stack_transfer_regret_gate(
        records, unit_bytes={n: {640: 60, 768: 80, 960: 100} for n in records}, byte_budget=120, draws=50)
    production = rates.production_stack_transfer_regret_gate(
        records, problem=_Problem(), population=population, format_rates={"A": 960, "B": 640},
        byte_budget=120, draws=50)
    assert research["target_q256"] == production["target_q256"] == [640, 768]
    assert research["passes"] is production["passes"] is True
    assert research["predicted_assignment"] == {"s0": 640, "s1": 640}
    assert production["predicted_assignment"] == {"u0": "B", "u1": "B"}
    assert served == [("transfer_regret", 0), ("transfer_scores", 0)]


@pytest.mark.parametrize("code,reply", [(1, b""), (0, b"not JSON")])
def test_production_gate_raises_on_transfer_engine_fault(monkeypatch, engine, code, reply):
    records, population = _population(random.Random(0), stacks=2)
    _stub(monkeypatch, code, reply)
    with pytest.raises(RuntimeError, match="pq-rate-surface-rs"):
        rates.production_stack_transfer_regret_gate(
            records, problem=_Problem(), population=population, format_rates={"A": 960, "B": 640},
            byte_budget=120, draws=50)


def test_a_string_reference_mse_is_never_coerced_for_the_engine(monkeypatch, served):
    records, population = _population(random.Random(0))
    records["s0"].reference_mse[0]["down"] = "1.5"  # passes construction; the production gate multiplies it unconverted
    call = lambda: rates.production_stack_transfer_regret_gate(
        records, problem=_Problem(), population=population, format_rates={"A": 960, "B": 640}, byte_budget=240, draws=50, seed=1)
    with pytest.raises(TypeError, match="plain numbers"):
        call()
    assert "transfer_scores" not in {op for op, _ in served}


def test_schedule_callbacks_cannot_change_the_priced_snapshot(served):
    def densify():
        surface = rates.TesseraRateSurface("u", "TESSERA_E2M1_K1", "tight", "c", [256, 512, 768], [4.0, 2.0, 1.0], [0.1] * 3)

        def schedule_for(columns, rate):
            with pytest.raises(TypeError):
                surface.anchor_dloss[:] = [16.0, 8.0, 4.0]
            return rates.uniform_column_schedule(columns, rate, family="TESSERA_E2M1_K1")

        return [c.predicted_dloss_mean for c in rates.densify_rate_surface(
            surface, (96, 256), q256_values=[384, 640], alphabets={1: [0] * 4, 2: [0] * 8, 3: [0] * 16}, schedule_for=schedule_for)]

    assert densify() == pytest.approx([math.sqrt(8), math.sqrt(2)])
    assert served == [("predict", 0)]


def test_the_engine_never_panics_on_extremes_and_exit_codes_are_distinct():
    run = lambda text: subprocess.run([RS], input=text, capture_output=True, text=True)
    query = lambda q, rung: json.dumps(dict(op="predict", queries=[dict(surface=dict(kind="chord", q=q, d=[2.0, 1.0]), rungs=[rung])]))
    low = -2 ** 63
    done = run(query([low, low + 4], low + 2))
    assert done.returncode == 0 and json.loads(done.stdout) == {"predicted": [[2.0 ** 0.5]]}
    done = run(query([low, 2 ** 63 - 1], 0))
    assert done.returncode == 2 and "panic" not in done.stderr
    assert run("{").returncode == 1 and run('{"op": "greedy", "units": [], "budget": 1.5}').returncode == 2
    with open("/dev/full", "wb") as full:  # a reply that cannot be written is an error, not a success
        assert subprocess.run([RS], input=b'{"op": "greedy", "units": [], "budget": 1}', stdout=full).returncode == 3

def test_near_cancellation_at_interior_rung_matches_decimal_in_both_engines(monkeypatch, served):
    from decimal import Decimal, localcontext

    amplitude = Decimal(10)**8
    with localcontext() as ctx:
        ctx.prec = 70
        residual = ((amplitude+1)**3 * (amplitude-1)).sqrt().sqrt()
        expected = float((amplitude-residual)**2 / 2)
    a = float(amplitude)
    surface = _from_probes((a,a), {512:(-a-1,)*2,768:(-a+1,)*2})
    actual, = rates._rs_predict([(surface,[512,576,768])],rates._rs_read())
    assert served == [("predict",0)]
    assert actual[512] == actual[768] == .5
    assert actual[576] == surface.predict(576) == pytest.approx(expected,rel=5e-8)
