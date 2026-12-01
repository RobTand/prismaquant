"""Check MTP rung selection against hand-derived costs and acceptance points."""
from __future__ import annotations

import json
import math
import sys

import pytest

from prismaquant.mtp_rung_selection import (
    AcceptancePoint,
    RungPoint,
    ServeConstants,
    _continuous_bstar_lambertw,
    fit_acceptance,
    select_rung,
)

_BIG = 1 << 40  # a memory budget that admits every rung in these tests


_INTERIOR = ServeConstants(t_ms=1.0, d0_ms=0.0, c_ms_per_bit=0.1)
_EAGER = ServeConstants(t_ms=76.0, d0_ms=50.0, c_ms_per_bit=0.1)
_STEEP = ServeConstants(t_ms=1.0, d0_ms=0.0, c_ms_per_bit=0.5)
_ADJACENT_MENU = (RungPoint("b3", 3.0, 1_000_000, 0.04),
                  RungPoint("b4", 4.0, 1_000_000, 0.01))
_LINE_POINTS = tuple(AcceptancePoint(0.98 - 1.5 * 2.0 ** -b, rung_name=f"b{b}") for b in (2, 5))
_NAMED_POINTS = (AcceptancePoint(0.6, rung_name="b2"), AcceptancePoint(0.9, rung_name="b5"))


# E(b)=2**(-2*b) makes acceptance linear in sqrt(E).
_IDEAL_MENU = tuple(RungPoint(f"b{b}", float(b), 1_000_000, 2.0 ** (-2.0 * b)) for b in range(2, 6))


def test_fit_zero_points_is_no_data():
    a_inf, beta, mode = fit_acceptance([], {})
    assert (a_inf, beta, mode) == (None, None, "no_data")


def test_fit_one_point_is_single_point_no_slope():
    # a_inf = the one measured acceptance; no slope (beta None) per the doc.
    pts = [AcceptancePoint(0.83, rung_name="b4")]
    a_inf, beta, mode = fit_acceptance(pts, {"b4": 2.0 ** -8})
    assert mode == "single_point"
    assert beta is None
    assert a_inf == pytest.approx(0.83)


def test_fit_two_points_least_squares_recovers_line():
    # points (sqrt E, a) = (0.2, 0.6) and (0.1, 0.9) -> beta=3, a_inf=1.2.
    pts = [AcceptancePoint(0.6, rung_name="lo"),
           AcceptancePoint(0.9, rung_name="hi")]
    a_inf, beta, mode = fit_acceptance(pts, {"lo": 0.04, "hi": 0.01})
    assert mode == "least_squares"
    assert beta == pytest.approx(3.0)
    assert a_inf == pytest.approx(1.2)


def test_fit_same_E_multiple_points_has_no_slope():
    # >=2 points but identical E -> no fidelity spread -> single_point (mean).
    pts = [AcceptancePoint(0.80, rung_name="a"),
           AcceptancePoint(0.84, rung_name="b")]
    a_inf, beta, mode = fit_acceptance(pts, {"a": 0.01, "b": 0.01})
    assert mode == "single_point"
    assert beta is None
    assert a_inf == pytest.approx(0.82)


def test_fit_missing_E_is_hard_error():
    with pytest.raises(KeyError):
        fit_acceptance([AcceptancePoint(0.8, rung_name="ghost")], {"real": 0.01})


@pytest.mark.parametrize("include_name", [False, True])
def test_selector_resolves_bits_acceptance_like_named_acceptance(include_name):
    numeric = [
        AcceptancePoint(0.6, bits=2.0, rung_name="b2" if include_name else None),
        AcceptancePoint(0.9, bits=5.0, rung_name="b5" if include_name else None),
    ]
    expected = select_rung(_IDEAL_MENU, _INTERIOR, _NAMED_POINTS, _BIG)
    actual = select_rung(_IDEAL_MENU, _INTERIOR, numeric, _BIG)

    assert actual.rung == expected.rung
    assert actual.regime == expected.regime
    assert actual.per_rung_T == expected.per_rung_T
    for field in ("a_inf", "beta", "fit_mode"):
        assert actual.provenance["fit"][field] == expected.provenance["fit"][field]
    assert [point["E"] for point in actual.provenance["fit"]["points"]] == [
        _IDEAL_MENU[0].E, _IDEAL_MENU[-1].E,
    ]
    assert [point["rung"] for point in actual.provenance["fit"]["points"]] == [
        "b2", "b5",
    ]
    assert [point["bits"] for point in actual.provenance["fit"]["points"]] == [
        2.0, 5.0,
    ]


@pytest.mark.parametrize("include_name", [False, True])
def test_selector_refuses_ambiguous_bits_acceptance(include_name):
    menu = [RungPoint("first", 4.0, 1_000_000, 0.04),
            RungPoint("second", 4.0, 1_000_000, 0.01)]
    point = AcceptancePoint(
        0.8, bits=4.0, rung_name="second" if include_name else None)

    with pytest.raises(ValueError, match="ambiguous acceptance bits"):
        select_rung(menu, _INTERIOR, [point], _BIG)

    named = select_rung(
        menu, _INTERIOR, [AcceptancePoint(0.8, rung_name="second")], _BIG)
    assert named.provenance["fit"]["points"][0]["E"] == 0.01
    assert named.rung.name == "second"


def test_selector_refuses_bits_absent_from_menu():
    with pytest.raises(KeyError, match="no rung has bits"):
        select_rung(_IDEAL_MENU[:2], _INTERIOR,
                    [AcceptancePoint(0.8, bits=4.0)], _BIG)


def test_selector_uses_numeric_calibration_from_memory_excluded_rung():
    menu = [RungPoint("b2", 2.0, 100, 2.0 ** -4), RungPoint("b5", 5.0, 200, 2.0 ** -10)]
    named = select_rung(
        menu, _INTERIOR, [AcceptancePoint(0.9, rung_name="b5")], 100)
    numeric = select_rung(
        menu, _INTERIOR, [AcceptancePoint(0.9, bits=5.0)], 100)

    assert numeric.rung == named.rung == menu[0]
    assert numeric.per_rung_T == named.per_rung_T
    assert numeric.provenance["fit"]["points"][0]["E"] == menu[1].E


def test_selector_records_acceptance_clamping_for_an_unmeasured_passing_rung():
    menu = [RungPoint("exact", 4.0, 100, 0.0),
            RungPoint("mid", 3.0, 80, 1.0), RungPoint("low", 2.0, 60, 4.0)]
    points = [AcceptancePoint(0.9, rung_name="mid"), AcceptancePoint(0.1, rung_name="low")]
    before = repr((menu, points))
    result = select_rung(menu, ServeConstants(100.0, 1.0, 0.0), points, 100, k=1)
    assert result.rung == menu[0]
    assert result.regime == "degenerate"
    assert result.provenance["a_clamped"] is True
    assert result.provenance["fit"]["a_inf"] == pytest.approx(1.7)
    assert result.provenance["fit"]["beta"] == pytest.approx(0.8)
    assert result.per_rung_T["exact"] == pytest.approx(2.0 / 101.0)
    assert repr((menu, points)) == before


def test_interior_argmax_matches_brute_force():
    res = select_rung(_IDEAL_MENU, _INTERIOR, _LINE_POINTS, _BIG, k=1)

    a_inf, beta, _ = fit_acceptance(_LINE_POINTS, {r.name: r.E for r in _IDEAL_MENU})
    assert (a_inf, beta) == pytest.approx((0.98, 1.5))

    def T(r):
        a = a_inf - beta * math.sqrt(r.E)
        d = _INTERIOR.d0_ms + _INTERIOR.c_ms_per_bit * r.bits
        return (1.0 + a) / (_INTERIOR.t_ms + d)

    best = max(_IDEAL_MENU, key=T)
    assert res.regime == "interior"
    assert res.rung.name == best.name == "b3"


def test_continuous_bstar_present_and_interior():
    res = select_rung(_IDEAL_MENU, _INTERIOR, _LINE_POINTS, _BIG, k=1)
    bstar = res.provenance["continuous_bstar"]
    assert bstar is not None and 2.0 < bstar < 4.0  # ~2.92, near the discrete b3


def test_lambertw_agrees_with_fixed_point_when_scipy_present():
    pytest.importorskip("scipy")
    prov = select_rung(_IDEAL_MENU, _INTERIOR, _LINE_POINTS, _BIG, k=1).provenance
    fp, lw = prov["continuous_bstar"], prov["continuous_bstar_lambertw"]
    assert lw is not None
    assert abs(fp - lw) < 0.5


# Hy3 eager drafting sets (t+d0)/c to 1260, above the float64 exp limit.
def _lw_residual(b_star, a_inf, beta, const):
    """|stationarity residual| of 2^-b*beta*(ln2*(t+d0+c*b)+c) == c*(1+a_inf)."""
    lhs = 2.0 ** (-b_star) * beta * (
        math.log(2) * (const.t_ms + const.d0_ms + const.c_ms_per_bit * b_star)
        + const.c_ms_per_bit)
    return abs(lhs - const.c_ms_per_bit * (1.0 + a_inf))


def test_lambertw_survives_d0_dominated_overflow_regime():
    pytest.importorskip("scipy")
    # (t+d0)/c = 1260 puts ln M at -874: below even denormal float64 range,
    # so the answer comes from the exact log-space continuation of W_-1.
    value, status = _continuous_bstar_lambertw(0.98, 1.5, _EAGER)
    assert status == "log_space_continuation"
    assert value is not None
    # The stationarity equation is solved to float precision there.
    assert _lw_residual(value, 0.98, 1.5, _EAGER) < 1e-9 * 0.1 * 1.98
    # ...and agrees with the fixed point iterated to convergence.
    b = 3.0
    for _ in range(60):
        bracket = math.log(2) * (76.0 + 50.0 + 0.1 * b) + 0.1
        b = math.log(1.5 * bracket / (0.1 * 1.98)) / math.log(2)
    assert abs(value - b) < 1e-6


def test_lambertw_uses_scipy_while_the_argument_is_representable():
    pytest.importorskip("scipy")
    const = ServeConstants(t_ms=90.0, d0_ms=10.0, c_ms_per_bit=0.1)
    value, status = _continuous_bstar_lambertw(0.98, 1.5, const)
    assert status == "scipy_lambertw"
    assert value is not None
    assert _lw_residual(value, 0.98, 1.5, const) < 1e-9 * 0.1 * 1.98


def test_lambertw_overflow_threshold_now_continuous_across_the_boundary():
    pytest.importorskip("scipy")
    # Status hands over where ln((1+a_inf)/beta) - ln2*(t+d0)/c - 1 crosses
    # the -700 representability floor (between ratio 1000 and 1022 here);
    # the VALUE must stay correct and smooth on both sides.
    values = []
    statuses = []
    for ratio in (1000.0, 1022.0, 1023.0, 1260.0, 5000.0):
        span = ratio * 0.1
        const = ServeConstants(t_ms=span * 0.9, d0_ms=span * 0.1,
                               c_ms_per_bit=0.1)
        value, status = _continuous_bstar_lambertw(0.98, 1.5, const)
        assert value is not None, ratio
        assert _lw_residual(value, 0.98, 1.5, const) < 1e-8 * 0.1 * 1.98
        values.append(value)
        statuses.append(status)
    assert statuses[0] == "scipy_lambertw"
    assert all(s == "log_space_continuation" for s in statuses[1:])
    # The optimum drifts smoothly upward with (t+d0)/c; no cliff at ~1023.
    assert all(b2 > b1 for b1, b2 in zip(values, values[1:]))


def test_lambertw_reports_no_real_solution_and_invalid_constants():
    pytest.importorskip("scipy")
    # beta -> 0 makes M = (1+a_inf)/(beta*e^g) huge: outside [-1/e, 0).
    const = ServeConstants(t_ms=1.0, d0_ms=0.0, c_ms_per_bit=1.0)
    assert _continuous_bstar_lambertw(0.5, 0.001, const) == (
        None, "no_real_solution")
    assert _continuous_bstar_lambertw(None, 1.5, const) == (
        None, "invalid_fit_constants")
    assert _continuous_bstar_lambertw(0.5, None, const) == (
        None, "invalid_fit_constants")


def test_lambertw_scipy_absent_is_a_distinct_status(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy.special", None)
    assert _continuous_bstar_lambertw(0.98, 1.5, _EAGER) == (
        None, "scipy_absent")


def test_provenance_records_which_continuous_solver_answered():
    pytest.importorskip("scipy")
    p = select_rung(_IDEAL_MENU, _EAGER, _LINE_POINTS, _BIG, k=1).provenance
    # In the formerly-dead overflow regime both estimators answer, and
    # provenance records which solver produced each continuous estimate.
    assert p["continuous_bstar"] is not None
    assert p["continuous_method"] == "fixed_point"
    assert p["continuous_bstar_lambertw"] is not None
    assert p["continuous_bstar_lambertw_status"] == "log_space_continuation"
    assert json.loads(json.dumps(p))["continuous_bstar_lambertw_status"] == (
        "log_space_continuation")


def test_larger_k_pushes_argmax_to_higher_fidelity():
    # Two rungs; a(b3)=0.6, a(b4)=0.9 via E=(0.04, 0.01). With t=1,d0=0,c=0.5,
    # k=1 prefers the cheaper b3; k=2 amplifies acceptance and flips to b4.
    accepts = [AcceptancePoint(0.6, rung_name="b3"),
               AcceptancePoint(0.9, rung_name="b4")]

    r1 = select_rung(_ADJACENT_MENU, _STEEP, accepts, _BIG, k=1)
    r2 = select_rung(_ADJACENT_MENU, _STEEP, accepts, _BIG, k=2)
    assert r1.regime == "interior" and r2.regime == "interior"
    assert r1.rung.name == "b3"
    assert r2.rung.name == "b4"
    assert r2.rung.bits > r1.rung.bits


# The resident bytes increase with fidelity so the budget can exclude high rungs.
_HY3_MENU = tuple(RungPoint(f"r{b}", b, int(b * 1e8), 2.0 ** (-2.0 * b))
                  for b in (2.25, 2.75, 3.5, 4.5, 5.5))
_HY3_POINTS = (AcceptancePoint(0.78, rung_name="r2.75"), AcceptancePoint(0.92, rung_name="r5.5"))


def test_degenerate_regime_picks_highest_fidelity():
    res = select_rung(_HY3_MENU, _EAGER, _HY3_POINTS, _BIG, k=1)
    assert res.regime == "degenerate"
    assert res.provenance["degenerate_reason"] == "cost_flat"
    assert res.provenance["degenerate_test"]["ratio"] < 0.01
    # highest fidelity == lowest E == highest bits == the 5.5 rung
    assert res.rung.name == "r5.5"


def test_memory_gate_excludes_rungs_and_reshapes_choice():
    # budget below the 4.5 and 5.5 rungs' bytes -> only <=3.5 pass
    budget = int(3.5 * 1e8)
    res = select_rung(_HY3_MENU, _EAGER, _HY3_POINTS, budget, k=1)
    excluded = {e["name"] for e in res.provenance["memory"]["excluded"]}
    assert excluded == {"r4.5", "r5.5"}
    assert res.provenance["memory"]["passing"] == ["r2.25", "r2.75", "r3.5"]
    # degenerate -> highest fidelity AMONG PASSING == r3.5
    assert res.regime == "degenerate"
    assert res.rung.name == "r3.5"


def test_no_rung_fits_budget_raises():
    accepts = [AcceptancePoint(0.9, rung_name="r5.5")]
    with pytest.raises(ValueError, match="no rung fits"):
        select_rung(_HY3_MENU, _EAGER, accepts, 1, k=1)


def test_single_point_falls_back_to_degenerate():
    # c is large (cost NOT flat), so the ONLY reason to be degenerate is the
    # missing acceptance slope from a single calibration point.
    res = select_rung(_ADJACENT_MENU, _STEEP, [AcceptancePoint(0.8, rung_name="b4")],
                      _BIG, k=1)
    assert res.regime == "degenerate"
    assert res.provenance["degenerate_reason"] == "insufficient_acceptance_data"
    assert res.provenance["degenerate_test"]["cost_flat"] is False
    assert res.provenance["fit"]["fit_mode"] == "single_point"
    assert res.rung.name == "b4"  # highest fidelity (lowest E)


def test_no_acceptance_points_still_selects_highest_fidelity():
    res = select_rung(_ADJACENT_MENU, _STEEP, [], _BIG, k=1)
    assert res.regime == "degenerate"
    assert res.provenance["fit"]["fit_mode"] == "no_data"
    assert res.rung.name == "b4"
    assert all(v is None for v in res.per_rung_T.values())  # no curve to score


def test_provenance_fields_present_and_json_serialisable():
    res = select_rung(_IDEAL_MENU, _INTERIOR, _NAMED_POINTS, _BIG, k=1, h_source="uniform")
    p = res.provenance
    for key in ("schema", "selected_rung", "regime", "degenerate_reason", "k",
                "h_source", "constants", "fit", "memory", "menu",
                "degenerate_test", "per_rung_T", "continuous_bstar",
                "continuous_method"):
        assert key in p, f"missing provenance key {key}"
    assert p["h_source"] == "uniform"
    assert p["fit"]["fit_mode"] == "least_squares"
    assert set(p["per_rung_T"]) == {"b2", "b3", "b4", "b5"}
    # documented sub-fields present
    for k in ("a_inf", "beta", "fit_mode", "n_points", "beta_negative", "points"):
        assert k in p["fit"]
    for k in ("cost_span_ms", "cycle_ms", "ratio", "cost_flat",
              "insufficient_slope"):
        assert k in p["degenerate_test"]
    assert "a_clamped" in p and "continuous_bstar_lambertw" in p
    assert p["fit"]["n_points"] == 2
    # must round-trip through JSON (doc §3.7)
    assert json.loads(json.dumps(p))["selected_rung"] == res.rung.name


def test_input_validation_fail_fast():
    with pytest.raises(ValueError):
        RungPoint("bad", -1.0, 10, 0.01)
    with pytest.raises(ValueError):
        ServeConstants(t_ms=0.0, d0_ms=0.0, c_ms_per_bit=0.1)
    with pytest.raises(ValueError):
        AcceptancePoint(1.5, rung_name="x")  # acceptance outside [0,1]
    with pytest.raises(ValueError):
        AcceptancePoint(0.5)  # neither rung_name nor bits
