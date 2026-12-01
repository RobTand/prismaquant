"""The schedule helper asks Tessera's grammar; it carries no trellis minimum.

Issue #161: ``uniform_column_schedule`` refused any 256-column block with
fewer than ``MIN_TRELLIS_STEPS = 8`` coded (non-bypass) columns, while the
wire the schedules are checked against -- ``tessera.grammar`` /
``tessera.manifest`` -- has no per-block coded minimum at all: a schedule is
legal iff every rate is in ``1..cap`` and the quota closes
(``validate_rate_schedule`` + ``superblock_quota_ok``).  The "bypass" word
itself is the retired Gridbook wire's: ``TesseraFamily`` has no
``bypass_rate``, so every call raised ``AttributeError`` before reaching any
guard.  These tests pin the grammar as the authority rather than any number.
"""

import pytest

import prismaquant.tessera_rate_surface as rates
from prismaquant.tessera_formats import (
    TesseraFormatError,
    family_rate_cap,
    get_tessera_family,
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
                 contract="W4A4", stderr=None):
    return rates.second_moment_surface_from_probes(
        unit, family, "tight", "joint_aura_predicted_dloss", contract,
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
    assert _from_probes((1,), {256: (2,), 512: (-1,)}).anchor_stderr == (0, 0)


def test_zero_floor_matches_the_scalar_curve_at_every_rung():
    surface = _from_probes((0, 0, 0), {256: (2, -1, 3), 400: (1, 1, 0), 768: (0.5, 0, 0)},
                           contract="W4A16")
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
    for unit, family, a, decay in (("W4A4", "TESSERA_E2M1_K2", 0.6, 0.25),
                                   ("W4A8", "TESSERA_E4M3_K1", 0.1, 0.5)):
        residuals = {q: (0.6 * decay**i, -0.6 * decay**i) for i, q in enumerate(rungs)}
        activation = (a, a)
        truth[unit] = {q: _probe_loss(activation, r) for q, r in residuals.items()}
        surface = _from_probes(activation, {q: residuals[q] for q in (768, 1024)},
                               unit=unit, family=family, contract=unit)
        moments[unit], scalars[unit] = surface, _scalar_fit(surface)
        assert surface.predict(896) == pytest.approx(truth[unit][896], rel=1e-12)
        assert scalars[unit].predict(896) - truth[unit][896] > 0.004
    assert moments["W4A4"].activation_floor == pytest.approx(0.18)
    costs = {unit: {q: q for q in rungs} for unit in truth}
    fitted, naive = (rates.allocation_regret(model, truth, unit_bytes=costs, byte_budget=768 + 896)
                     for model in (moments, scalars))
    assert fitted["assignment_interpolated"] == fitted["assignment_truth"] == {"W4A4": 896, "W4A8": 768}
    assert fitted["regret_pct"] == 0
    assert naive["assignment_interpolated"] == {"W4A4": 768, "W4A8": 896}
    assert naive["regret_pct"] > 8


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
    fields = dict(unit_name="u", family="TESSERA_E2M1_K2", layout="tight",
                  currency="joint_aura_predicted_dloss", activation_contract="W4A4", probe_count=2,
                  activation_energy=1, anchor_q256=(256, 768), anchor_weight_energy=(16, 1),
                  anchor_cross_moment=(0, -1), anchor_stderr=(0.1, 0.2))
    return rates.SecondMomentRateSurface(**(fields | overrides))


@pytest.mark.parametrize("fields", [
    {"probe_count": count} for count in (0, -1, True, 1.0)
] + [
    {"activation_contract": " "}, {"activation_energy": -1}, {"activation_energy": float("nan")},
    {"activation_energy": 0}, {"anchor_cross_moment": (4.01, 0)}, {"anchor_cross_moment": (0, -1.01)},
    {"anchor_cross_moment": (float("inf"), 0)}, {"anchor_cross_moment": (0,)},
    {"anchor_weight_energy": (1, 0)}, {"anchor_weight_energy": (1, -1)}, {"anchor_weight_energy": (1, 1)},
    {"anchor_weight_energy": (1, 2)}, {"anchor_weight_energy": (float("inf"), 1)},
    {"anchor_weight_energy": (2,)}, {"anchor_stderr": (-1, 0)}, {"anchor_stderr": (0, float("nan"))},
    {"anchor_stderr": (0,)}, {"anchor_q256": (768, 256)}, {"anchor_q256": (256, 256)},
    {"anchor_q256": (True, 768)}, {"anchor_q256": (256.0, 768)},
    dict(anchor_q256=(256,), anchor_weight_energy=(16,), anchor_cross_moment=(0,), anchor_stderr=(0,)),
])
def test_invalid_second_moments_raise_format_error(fields):
    with pytest.raises(TesseraFormatError):
        _moments(**fields)


def test_cauchy_schwarz_roundoff_clamps_cosine_and_loss():
    cross = -1.0000000005
    surface = _moments(anchor_cross_moment=(4.000000002, cross))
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


def test_leave_one_anchor_out_reports_only_defined_errors():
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
        else:
            assert {"log2_error", "rel_error_pct"}.isdisjoint(row)
            assert report["max_abs_log2_error"] is None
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
                           contract="W4A8", stderr={1024: 0.1, 768: 0.2})
    middle, anchor = rates.densify_rate_surface(surface, (64, 256), q256_values=[896, 1024])
    assert (middle.body_rate_q256, middle.predicted_dloss_mean, middle.variant_label) == (896, 0.75, "interpolated")
    assert (anchor.body_rate_q256, anchor.predicted_dloss_mean, anchor.variant_label) == (1024, 0, "measured")
    assert (middle.predicted_dloss_stderr, anchor.predicted_dloss_stderr) == (0.2, 0.1)
    assert 0 < middle.memory_bytes < anchor.memory_bytes
    with pytest.raises(TesseraFormatError):
        rates.densify_rate_surface(surface, (64, 256), q256_values=[896.5])
