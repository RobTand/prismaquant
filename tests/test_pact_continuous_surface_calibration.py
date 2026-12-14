"""Pilot calibration checks use one CPU and less than 2 GiB."""
from dataclasses import replace
from math import e, inf, log

import pytest

from prismaquant.activation_operators import resolve_activation_contract
from prismaquant.pact_continuous_surface import B2Curve, FitScope, Pilot, PilotCalibration, campaign_estimates

BF = "TESSERA_BF16_K1"
SCOPE = FitScope(BF, resolve_activation_contract(BF), "dense", "up", "draw", "window")
CONFORMAL = "group_split_conformal"


def curve(unit="target", left=1., right=1., lo=512, gap=128):
    rows = {f"{BF}_R{q}": dict(b2=y, shape=[512, 512]) for q, y in [(lo, left), (lo+gap, right)]}
    return B2Curve.fit(unit, BF, "dense", SCOPE.activation_contract, rows)


def sample(layer, unit="u", loss=1., q=576, *, split="calibrate", role="up", level=1.):
    return Pilot(layer, split, replace(SCOPE, role=role), curve(unit, level, level), q, loss, 1, "b", str(q))


def test_two_layers_with_five_correlated_experts_do_not_establish_90_percent_coverage():
    rows = [sample(layer, str(i)) for layer in range(2) for i in range(5)]
    band = PilotCalibration(rows).estimate(curve(), 576, SCOPE, 2)
    # Two quiet layers and a new noisy layer miss with probability .8 * .8 * .2.
    assert band.lower <= 1 <= band.upper < e
    assert 1 - .8**2 * .2 == pytest.approx(.872)
    assert not band.calibrated and band.coverage_mode == "ranking_only"
    band = PilotCalibration(rows, coverage_mode=CONFORMAL).estimate(curve(), 576, SCOPE, 2)
    assert (band.lower, band.upper, band.calibration_groups) == (0., inf, 2)


@pytest.mark.parametrize("groups", [8, 9, 11, 19])
def test_conformal_rank_uses_the_worst_cell_across_roles_and_offsets_in_each_layer(groups):
    rows = [r for layer in range(groups) for r in
            (sample(layer), sample(layer, "other", 2. if layer else 8., 528, role="down"))]
    model = PilotCalibration(rows, coverage_mode=CONFORMAL)
    band = model.estimate(curve(), 576, SCOPE, 20)
    assert (band.calibration_groups, band.coverage_mode) == (groups, CONFORMAL)
    if groups == 8:
        assert (band.lower, band.upper, band.calibrated) == (0., inf, False)
    else:
        factor = 2 if groups == 19 else 8
        assert band.calibrated and (band.lower, band.upper) == pytest.approx((1/factor, factor))
        assert band.lower <= 1/factor and band.upper >= factor
    if groups == 9:
        assert model.estimate(curve(), 576, SCOPE, 0).upper == inf
    assert model.estimate(curve(), 528, SCOPE, 20).upper == inf


def test_nine_layers_suffice_for_an_additive_band_with_repeat_noise():
    rows = [replace(sample(i, loss=3., level=0.), repeat_sd=1.) for i in range(9)]
    model = PilotCalibration(rows, coverage_mode=CONFORMAL)
    band = model.estimate(curve(left=0., right=0.), 576, SCOPE, 9)
    assert band.calibrated and band.lower == 0. and band.upper == pytest.approx(4.)
    assert model.estimate(curve(), 576, SCOPE, 9).upper == inf
    with pytest.raises(ValueError, match="policy"):
        PilotCalibration(rows, coverage_mode="unknown")


def test_hinge_refuses_a_shifted_target_inside_its_own_endpoints():
    rows = [sample(layer, loss=y, q=q, split=split)
            for layer, split in enumerate(("fit", "fit", "gate", "gate", "calibrate", "calibrate"))
            for q, y in ((544, 2.), (576, .25), (608, 2.))]
    model = PilotCalibration(rows, min_samples=2)
    assert model.estimate(curve(), 576, SCOPE, 6).center < 2.
    band = model.estimate(curve(lo=640), 704, SCOPE, 6)
    assert (band.extrapolation, band.lower, band.upper) == (True, 0., inf)
    assert (band.min_train_q, band.max_train_q, band.train_layers, band.role_layers) == (544, 608, 2, 2)
    unknown = model.estimate(curve(), 576, replace(SCOPE, role="down"), 6)
    assert unknown.extrapolation and unknown.role_layers == 0 and unknown.upper == inf


@pytest.mark.parametrize("log_offset,additive_offset", [(128, 16), (16, 128)])
def test_gap_lattices_use_only_their_own_residuals_for_a_role_or_pool(log_offset, additive_offset):
    log_curve, zero = curve(gap=256), curve("zero", 0., 0., gap=256)
    rows = [r for i in range(2) for r in (
        replace(sample(i, loss=3.), curve=log_curve, q=512+log_offset),
        replace(sample(i, loss=1e-14), curve=zero, q=512+additive_offset))]
    model = PilotCalibration(rows, min_samples=2)
    for role in ("up", "down"):
        for c, step, kind, scale in [(log_curve, log_offset, "log", log(3.)), (zero, additive_offset, "additive", 1e-14)]:
            for offset in range(16, 256, 16):
                band = model.estimate(c, 512+offset, replace(SCOPE, role=role), 2)
                if step == 128 and offset != 128:
                    assert (band.lower, band.upper, band.evidence_count) == (0., inf, 0)
                else:
                    assert (band.interval_type, band.scale, band.evidence_count) == (kind, scale, 2)


def test_relabelled_copies_do_not_meet_the_evidence_threshold():
    rows = [replace(sample(layer), decision=str(i)) for layer in range(2) for i in range(5)]
    assert PilotCalibration(rows).estimate(curve(), 576, SCOPE, 2).upper == inf
    with pytest.raises(ValueError, match="conflict"):
        PilotCalibration([*rows, replace(rows[0], loss=2.)])


def gated_rows(truths, extra_bytes=0):
    # The baseline chooses the exact right endpoint (11). The correction picks the midpoint (22 / 4).
    c = curve("u", 44., 11.)
    rows = [Pilot(i, "fit", SCOPE, c, 576, 5.5, 1, "b", "mid") for i in (0, 1)]
    for i, truth in enumerate(truths, 2):
        rows.extend([Pilot(i, "gate", SCOPE, c, 576, truth, 1+extra_bytes, "b", "mid"),
                     Pilot(i, "gate", SCOPE, c, 640, 11., 1, "b", "anchor")])
    return rows


def test_gate_rejects_a_nine_unit_loss_despite_a_ten_unit_gain():
    rows = gated_rows([1., 20.])
    assert PilotCalibration(rows).estimate(rows[0].curve, 576, SCOPE, 8).center == pytest.approx(22.)


@pytest.mark.parametrize("price, anchor, sizes, gain, expected", [
    (.2, .5, (1, 3), True, 5.5),
    (.1, .4, (2, 5), False, 22.),
])
def test_breakpoint_ties_neither_veto_nor_create_a_gain(price, anchor, sizes, gain, expected):
    rows = gated_rows([1.] if gain else [])
    c = curve("tie", anchor, anchor/4)
    for layer in ((3,) if gain else (2, 3)):
        rows.extend([Pilot(layer, "gate", SCOPE, c, 512, anchor, sizes[0], "b", "anchor"),
                     Pilot(layer, "gate", SCOPE, c, 576, .1, sizes[1], "b", "mid")])
    band = PilotCalibration(rows, prices=[price]).estimate(rows[0].curve, 576, SCOPE, 8)
    assert band.center == pytest.approx(expected)


def test_gate_checks_every_supplied_price():
    rows = gated_rows([10., 10.], extra_bytes=1)
    for prices, expected in [([0.], 5.5), ([0., 1.5], 22.)]:
        band = PilotCalibration(rows, prices=prices).estimate(rows[0].curve, 576, SCOPE, 8)
        assert band.center == pytest.approx(expected)
    with pytest.raises(ValueError, match="policy"):
        PilotCalibration(rows, prices=iter(()))


def test_campaign_uses_supplied_release_prices_and_rejects_conflicting_anchors():
    lo, mid, hi = formats = [f"{BF}_R{q}" for q in (512, 576, 640)]
    observations, blocks = {}, {}
    alternatives = []
    for layer in range(5):
        unit = f"{layer}.up"
        blocks[unit] = dict(layer=layer, choices=[dict(assignment={unit: f}) for f in formats])
        values = (44., 5.5 if layer < 2 else 10., 11.)
        observations[unit] = {f: dict(b2=y, shape=[512, 512]) for f, y in zip(formats, values)}
        if layer == 4:
            del observations[unit][mid]
            break
        for f in (mid, hi):
            alternatives.append(dict(unit=unit, format=f, anchors=[lo, hi], split="fit" if layer < 2 else "gate",
                                     resident_bytes=2 if f == mid else 1, decision="b", option=f))
    pilot = dict(alternatives=alternatives, recipes=dict.fromkeys(formats, "window"))
    for prices, expected in [([0.], 5.5), ([1.5], 22.)]:
        estimates = campaign_estimates(observations, blocks, "draw", dict(pilot, release_prices=prices))
        assert estimates[unit, mid].center == pytest.approx(expected)
    alternatives.append(dict(alternatives[0], anchors=[lo, mid, hi]))
    with pytest.raises(ValueError, match="conflict"):
        campaign_estimates(observations, blocks, "draw", pilot)


def test_gate_permits_one_measurement_in_distinct_whole_options():
    rows = gated_rows([1., 1.])
    for layer in (2, 3):
        common = sample(layer, "other", split="gate")
        rows.extend(replace(common, option=option) for option in ("mid", "anchor"))
    band = PilotCalibration(rows).estimate(rows[0].curve, 576, SCOPE, 8)
    assert band.center == pytest.approx(5.5)
    with pytest.raises(ValueError, match="conflict"):
        PilotCalibration([*rows[:-1], replace(rows[-1], loss=2.)])


def test_duplicate_fit_rows_do_not_change_role_shrinkage():
    rows = gated_rows([1., 1.])
    rows.extend(sample(layer, f"other{i}", split="fit", role="down") for layer in (0, 1) for i in range(2))
    for copies in (0, 5):
        model = PilotCalibration(rows + rows[:1]*copies, shrinkage=1.)
        band = model.estimate(rows[0].curve, 576, SCOPE, 8)
        assert log(band.center/22) == pytest.approx(-2*log(4)/3)
