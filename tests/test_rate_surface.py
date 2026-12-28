"""Check activation moments, rate prediction and native engine parity."""

import hashlib
import json
import math
import os
import random
import subprocess
import sys

import pytest

import prismaquant.rate_surface as rates
from prismaquant.rust_engines import locate_engine
from prismaquant.activation_operators import resolve_activation_contract
from prismaquant.quality_prefill_population import RateDomain
from prismaquant.rate_surface import RateSurfaceError


def _surface(family="PQ_FP4_K1", lo=256, mid=512, hi=768):
    return rates.ChordRateSurface(
        unit_name="u",
        family=family,
        layout="tight",
        currency="kl",
        anchor_q256=(lo, mid, hi),
        anchor_dloss=(4.0, 2.0, 1.0),
        anchor_stderr=(0.1, 0.1, 0.1),
    )


@pytest.mark.parametrize("currency", ["pact_v2_b2", "b2"])
def test_b2_uses_only_the_declared_rates_and_activation(currency):
    domain = RateDomain("PQ_FP8", (256, 384, 512, 768), ())
    contract = resolve_activation_contract("PQ_FP8")
    args = ("u", "PQ_FP8", "tight", currency, (256, 512, 768), (4., 2., 1.), (0.,) * 3)
    surface = rates.ChordRateSurface(*args, domain=domain, activation_contract=contract)
    assert surface.predict(384) == pytest.approx(math.sqrt(8))
    with pytest.raises(RateSurfaceError, match="outside the supplied domain"):
        surface.predict(640)
    for kwargs in (dict(domain=domain), dict(activation_contract=contract)):
        with pytest.raises(RateSurfaceError, match="explicit rate domain"):
            rates.ChordRateSurface(*args, **kwargs)
    with pytest.raises(RateSurfaceError, match="activation contract"):
        rates.ChordRateSurface(*args, domain=domain, activation_contract="invalid")


def _from_probes(activation, residuals, *, unit="u", family="PQ_FP4",
                 contract=None, stderr=None):
    resolved = resolve_activation_contract(family) if contract is None else contract
    return rates.second_moment_surface_from_probes(
        unit, family, "tight", "joint_aura_predicted_dloss", resolved,
        activation, residuals, anchor_stderr=stderr,
    )


def _probe_loss(activation, residual):
    return sum((a + r) ** 2 for a, r in zip(activation, residual)) / (2 * len(activation))


def _scalar_fit(surface):
    return rates.ChordRateSurface(surface.unit_name, surface.family, surface.layout, surface.currency,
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
    with pytest.raises(RateSurfaceError, match="at least two probes"):
        _from_probes((1,), {256: (2,), 512: (-1,)})
    # Explicit caller-supplied stderr still admits K=1.
    explicit = _from_probes((1,), {256: (2,), 512: (-1,)}, stderr={256: 0.2, 512: 0.1})
    assert explicit.probe_count == 1 and explicit.anchor_stderr == (0.2, 0.1)


def test_zero_floor_matches_the_scalar_curve_at_every_rung():
    surface = _from_probes((0, 0, 0), {256: (2, -1, 3), 400: (1, 1, 0), 768: (0.5, 0, 0)},
                           family="PQ_BF16")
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
    for unit, family, a, decay in (("W4A4", "PQ_FP4", 0.6, 0.25),
                                   ("W4A8", "PQ_FP8", 0.1, 0.5)):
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
                            unit="W4A4_COS", family="PQ_FP4")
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
    with pytest.raises(RateSurfaceError, match="strictly decrease"):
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
    family = overrides.get("family", "PQ_FP4")
    fields = dict(unit_name="u", family=family, layout="tight",
                  currency="joint_aura_predicted_dloss",
                  activation_contract=resolve_activation_contract(family),
                  probe_count=2, activation_energy=1, anchor_q256=(256, 768),
                  anchor_weight_energy=(16, 1), anchor_cross_moment=(0, -1),
                  anchor_stderr=(0.1, 0.2))
    return rates.SecondMomentRateSurface(**(fields | overrides))


@pytest.mark.parametrize("fields", [
    {"probe_count": count} for count in (0, -1, True, 1.0)
] + [
    {"activation_contract": " "}, {"activation_contract": "w8a8-dynamic-e4m3-channel"},
    {"family": "PQ_BF16", "activation_energy": 1.0},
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
    with pytest.raises(RateSurfaceError):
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
    with pytest.raises(RateSurfaceError):
        _from_probes(activation, residuals, stderr=stderr)


@pytest.mark.parametrize("q", [255, 769, True, 512.0])
def test_moment_surface_refuses_invalid_queries(q):
    surface = _moments()
    for query in (surface.predict, surface.predict_components, surface.predict_stderr, surface.provenance):
        with pytest.raises(RateSurfaceError):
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


def test_moment_predictions_retain_loss_stderr_and_provenance():
    surface = _from_probes((1, 0), {768: (0, 4), 1024: (-1, 0)}, family="PQ_FP8",
                           stderr={1024: 0.1, 768: 0.2})
    for q, loss, stderr, source in ((896, 0.75, 0.2, "interpolated"), (1024, 0, 0.1, "measured")):
        assert surface.predict(q) == loss
        assert surface.predict_stderr(q) == stderr
        assert surface.provenance(q) == source
    with pytest.raises(RateSurfaceError):
        surface.predict(896.5)


def test_leave_one_anchor_out_observed_dloss_paths():
    scalar = _surface()
    row, = rates.leave_one_anchor_out(scalar, observed_dloss={512: 4.0})["per_anchor"]
    assert row["true_dloss"] == 4.0 and row["predicted_dloss"] == pytest.approx(2.0)
    assert row["log2_error"] == pytest.approx(-1.0) and row["rel_error_pct"] == pytest.approx(-50.0)
    for bad in ({}, {512: -0.1}, {512: 0.0}):
        with pytest.raises(RateSurfaceError):
            rates.leave_one_anchor_out(scalar, observed_dloss=bad)
    moment = _from_probes((1, 0), {256: (0, 4), 512: (0, -1), 768: (-0.5, 0)})
    mrow, = rates.leave_one_anchor_out(moment, observed_dloss={512: 0.0})["per_anchor"]
    assert mrow["true_dloss"] == 0.0 and mrow["log2_error"] == math.inf
    for bad in ({}, {512: -0.1}):
        with pytest.raises(RateSurfaceError):
            rates.leave_one_anchor_out(moment, observed_dloss=bad)


# --- Rust core differential oracle: the Python reference is the oracle, bit for bit (#5643) ---------------

RS, PIN = locate_engine("pq-rate-surface-rs")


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


def _both(monkeypatch, call):
    with monkeypatch.context() as reference:
        reference.setattr(rates, "_rs_predict", _predict)
        reference.setattr(rates, "_greedy_allocate", _greedy)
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
    with pytest.raises(RateSurfaceError, match="boom"):
        rates._greedy_allocate(*_GREEDY)
    _stub(monkeypatch, 0, b'{"chosen": [0, 1]}')
    assert rates._greedy_allocate(*_GREEDY) == {"a": 1, "b": 2}


def test_one_public_call_reads_and_verifies_the_engine_once(monkeypatch):
    reads, read = [], rates._rs_read
    monkeypatch.setattr(rates, "_rs_read", lambda: reads.append(1) or read())
    surfaces, truth, sizes, _ = _surfaces_case(3)
    rates.allocation_regret(surfaces, truth, unit_bytes=sizes, byte_budget=sum(max(row.values()) for row in sizes.values()))
    assert len(reads) == 1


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


def _surfaces_case(seed):
    rng = random.Random(seed)
    grid = sorted(rng.sample(range(256, 2048, 16), 5))
    names = [f"u{i}" for i in range(rng.randint(1, 5))]
    truth = {n: {q: 2.0 ** -(i * 0.7 + rng.uniform(0.0, 0.3)) for i, q in enumerate(grid)} for n in names}
    sizes = {n: {q: q * rng.randint(1, 3) + rng.randint(0, 9) for q in grid} for n in names}
    surfaces = {n: rates.ChordRateSurface(n, "PQ_FP4_K1", "tight", "c", tuple(grid[::2]),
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
        unit_name="m", family="PQ_FP8", layout="tight", currency="c",
        activation_contract=resolve_activation_contract("PQ_FP8"), probe_count=3,
        activation_energy=2.0, anchor_q256=(768, 1024, 1280), anchor_weight_energy=(4.0, 2.0, 0.5),
        anchor_cross_moment=(1.0, -0.5, 0.25), anchor_stderr=(0.1, 0.1, 0.1)), **kw})


@pytest.mark.parametrize(("surface", "rungs", "ran"), [
    (_surface(lo=256, mid=512, hi=768), (256, 300, 512, 600, 768), "chord"),
    (rates.ChordRateSurface("w", "PQ_FP4_K1", "tight", "c", (0, 2 ** 54 + 2), (4.0, 1.0), (0.1, 0.1)), (2 ** 53 + 1,), "refused"),
    (rates.ChordRateSurface("v", "PQ_FP4_K1", "tight", "c", (1 - 2 ** 53, 2 ** 53 - 1), (4.0, 1.0), (0.1, 0.1)), (2 ** 53 - 2,), "refused"),
    (rates.ChordRateSurface("m", "PQ_FP4_K1", "tight", "c", (0, 2 ** 53), (4.0, 1.0), (0.1, 0.1)), (2 ** 52 + 1,), "chord"),
    (rates.ChordRateSurface("e", "PQ_FP4_K1", "tight", "c", (-2 ** 63, -2 ** 63 + 4), (4.0, 1.0), (0.1, 0.1)), (-2 ** 63 + 2,), "chord"),
    (_moment(), (768, 800, 1024, 1100, 1280), "moment"),
    (_moment(activation_energy=0.0, anchor_cross_moment=(0.0, 0.0, 0.0)), (900, 1280), "moment")])
def test_dense_rung_prices_match_python_exactly_and_wide_spans_are_refused(monkeypatch, served, surface, rungs, ran):
    call = lambda: rates._rs_predict([(surface, rungs)], rates._rs_read())
    if ran == "refused":
        with pytest.raises(RateSurfaceError, match="anchor span"):
            call()
    else:
        want, got = _both(monkeypatch, call)
        assert got == want and want[0] == "ok"
    assert served == [("predict", 2 if ran == "refused" else 0)]


@pytest.mark.parametrize("surface,rungs", [
    (_surface(), [384, 640, 768]), (_moment(), [896, 1152, 1280])])
def test_predict_all_dense_rungs_in_one_rust_call(monkeypatch, served, surface, rungs):
    price = lambda: rates._rs_predict([(surface, rungs)], rates._rs_read())[0]
    want, got = _both(monkeypatch, price)
    assert got == want and want[0] == "ok" and len(want[1]) == 3
    assert served == [("predict", 0)]


def test_caller_cannot_change_the_measured_snapshot(served):
    values = [4., 2., 1.]
    surface = rates.ChordRateSurface("u", "PQ_FP4_K1", "tight", "c", [256, 512, 768], values, [0.1] * 3)
    values[:] = [16., 8., 4.]
    with pytest.raises(TypeError):
        surface.anchor_dloss[:] = values
    result, = rates._rs_predict([(surface, [384, 640])], rates._rs_read())
    assert result == pytest.approx({384: math.sqrt(8), 640: math.sqrt(2)})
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
