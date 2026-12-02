"""Tessera rate-surface schedule grammar (#161) and second-moment model (#5504).

Issue #161: ``uniform_column_schedule`` asks Tessera's grammar directly with no
per-block coded minimum.

Issue #5504: ``SecondMomentRateSurface`` preserves the activation floor and
signed weight-activation cross-moment across W4A4, W4A8, and W4A16 regimes.
"""

import math
import os
import random
import subprocess
import sys

import pytest

import prismaquant.tessera_rate_surface as rates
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

RS = os.environ.get("PQ_RATE_SURFACE_RS")
needs_rs = pytest.mark.skipif(not RS, reason="PQ_RATE_SURFACE_RS names the built pq-rate-surface-rs binary")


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


def _both(monkeypatch, call):
    monkeypatch.delenv("PQ_RATE_SURFACE_RS", raising=False)
    want = _outcome(call)
    monkeypatch.setenv("PQ_RATE_SURFACE_RS", RS)
    return want, _outcome(call)


def test_python_reference_never_spawns_the_rust_core(monkeypatch):
    monkeypatch.delenv("PQ_RATE_SURFACE_RS", raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("spawned"))
    records, kwargs = _gate_case(1)
    assert _outcome(lambda: rates.stack_transfer_regret_gate(records, **kwargs))[0] in {"ok", "TesseraFormatError"}


@pytest.fixture
def served(monkeypatch):
    """Exit status of every spawn of the Rust core, so a test can prove Rust did the work."""
    codes, run = [], subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: codes.append((done := run(*a, **k)).returncode) or done)
    return codes


@needs_rs
def test_transfer_gate_runs_in_rust_and_matches_python_bit_for_bit(monkeypatch, served):
    outcomes = []
    for seed in range(120):
        records, kwargs = _gate_case(seed)
        want, got = _both(monkeypatch, lambda: rates.stack_transfer_regret_gate(records, **kwargs))
        assert got == want, seed
        outcomes.append(want[0])
    assert outcomes.count("ok") > 60 and len(set(outcomes)) > 1  # parity holds on passes and on refusals
    assert served.count(0) > 60 and set(served) == {0, 2}  # Rust served the passes and refused the rest


@needs_rs
def test_greedy_and_chord_match_python_bit_for_bit(monkeypatch, served):
    for seed in range(200):
        rng = random.Random(seed)
        names = [f"u{i}" for i in range(rng.randint(1, 5))]
        grid = sorted(rng.sample(range(256, 2048, 16), 5))
        sizes = {n: {q: q * rng.randint(1, 3) + rng.randint(0, 9) for q in grid} for n in names}
        truth = {n: {q: 2.0 ** -(i * 0.7 + rng.uniform(0.0, 0.3)) for i, q in enumerate(grid)} for n in names}
        surfaces = {n: rates.TesseraRateSurface(n, "TESSERA_E2M1_K1", "tight", "c", tuple(grid[:3]),
                    tuple(truth[n][q] for q in grid[:3]), (0.1,) * 3) for n in names}
        truth = {n: {q: v for q, v in truth[n].items() if q <= grid[2]} for n in names}
        sizes = {n: {q: sizes[n][q] for q in truth[n]} for n in names}
        budget = rng.randint(sum(min(s.values()) for s in sizes.values()) - 2, sum(max(s.values()) for s in sizes.values()))
        want, got = _both(monkeypatch, lambda: rates.allocation_regret(surfaces, truth, unit_bytes=sizes, byte_budget=budget))
        assert got == want, seed
        want, got = _both(monkeypatch, lambda: rates._greedy_allocate(truth, sizes, budget))
        assert got == want, seed
    assert served.count(0) > 300


@needs_rs
def test_unfit_input_is_refused_to_the_python_reference(monkeypatch):
    records, kwargs = _gate_case(3)
    kwargs["unit_bytes"] = {n: {r: float(b) for r, b in row.items()} for n, row in kwargs["unit_bytes"].items()}
    want, got = _both(monkeypatch, lambda: rates.stack_transfer_regret_gate(records, **kwargs))
    assert got == want
    assert subprocess.run([RS], input="{", capture_output=True, text=True).returncode == 2
