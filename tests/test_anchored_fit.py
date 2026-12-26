"""Panel fit, its anchor corrections and the sparse-rate transfer replay."""
from dataclasses import FrozenInstanceError
import math

import numpy as np
import pytest

from experiments.sparse_rate_log_shape_transfer import (
    MODELS, RANCHOR, RHI, RLO, SCHEMA, anchored_prediction, floor_mixture, log_chord, rate_features,
)
from prismaquant.anchored_fit import fit_centered_log_shape
from prismaquant.anchored_shape import (
    AnchoredShapeError, LogShapeObservation, audit_anchored, fit_anchor_correction, predict_anchored,
)


def _panel(offsets=(0.0, 2.0)):
    features = {str(k): (float(k), float(k * k)) for k in range(7)}
    observations = [
        LogShapeObservation(str(unit), str(k), 10.0 ** (offset - 0.7*k + 0.04*k*k))
        for unit, offset in enumerate(offsets) for k in (0, 2, 4, 6)
    ]
    return fit_centered_log_shape(observations, features)


def test_two_anchors_recover_unit_tilt_over_curved_shared_shape():
    shape = _panel()
    coords = {str(k): float(k) for k in range(7)}
    truth = {str(k): 10.0 ** (1.3 - 0.5*k + 0.04*k*k) for k in range(7)}
    one = fit_anchor_correction(shape, {"0": truth["0"]}, coords)
    two = fit_anchor_correction(shape, {k: truth[k] for k in ("0", "6")}, coords)
    assert predict_anchored(one, "5") == pytest.approx(truth["5"] / 10)
    for key, value in truth.items():
        assert predict_anchored(two, key) == pytest.approx(value, rel=3e-14)


def test_shared_shape_is_invariant_to_each_panel_units_level():
    first, shifted = _panel(), _panel((-190.0, 230.0))
    assert shifted.coefficients == pytest.approx(first.coefficients, abs=2e-14)
    assert shifted.log_shape_by_key == pytest.approx(first.log_shape_by_key, abs=1e-13)


def test_shared_shape_rank_deficiency_and_duplicate_observations_refuse():
    rows = [LogShapeObservation("u", str(k), 2.0**-k) for k in range(3)]
    with pytest.raises(AnchoredShapeError, match="rank"):
        fit_centered_log_shape(rows, {str(k): (k, 2*k) for k in range(3)})
    with pytest.raises(AnchoredShapeError, match="duplicate"):
        fit_centered_log_shape([*rows, rows[0]], {str(k): (k,) for k in range(3)})
    with pytest.raises(AnchoredShapeError, match="fewer than two"):
        fit_centered_log_shape(rows[:1], {str(k): (k,) for k in range(3)})


@pytest.mark.parametrize("offset,step", [(1e15, 0.5), (-1e300, 1e290), (0.0, 1e-290)])
def test_correction_is_stable_under_coordinate_translation_and_scaling(offset, step):
    shape = _panel()
    coords = {str(k): offset + step*k for k in range(7)}
    anchors = {"0": 2.0, "6": 0.02}
    fit = fit_anchor_correction(shape, anchors, coords)
    baseline = fit_anchor_correction(shape, anchors, {str(k): k for k in range(7)})
    # The extreme-offset input's float coordinates themselves lose ~1e-6 of
    # their spacing. Compare against the represented coordinate geometry.
    for key in ("1", "3", "5"):
        position = (coords[key] - coords["0"]) / (coords["6"] - coords["0"])
        expected_log = (math.log10(anchors["0"]) + shape.log_shape_by_key[key]
                        + position*(math.log10(anchors["6"]/anchors["0"])
                                    - shape.log_shape_by_key["6"]))
        assert predict_anchored(fit, key) == pytest.approx(10**expected_log, rel=2e-14)
    assert predict_anchored(baseline, "0") == 2.0


def test_exact_measured_anchors_survive_overdetermined_residual_fit():
    shape = _panel()
    anchors = {"0": 0.123456789, "3": 7.1, "6": 0.0003456789}
    correction = fit_anchor_correction(shape, anchors, {str(k): k for k in range(7)})
    for key, value in anchors.items():
        assert predict_anchored(correction, key) == value


def test_audit_is_independent_immutable_and_does_not_refit():
    shape = _panel()
    coords = {str(k): k for k in range(7)}
    anchors = {"0": 2.0, "6": 0.02}
    correction = fit_anchor_correction(shape, anchors, coords)
    before = predict_anchored(correction, "3")
    audit = audit_anchored(correction, {"3": before*100})
    assert audit.rows[0].predicted == before
    assert audit.rows[0].measured == before*100
    assert audit.max_absolute_log10_error == pytest.approx(2.0)
    assert predict_anchored(correction, "3") == before
    refit = fit_anchor_correction(shape, {**anchors, "3": before*100}, coords)
    assert predict_anchored(refit, "3") == before*100
    assert audit.rows[0].predicted == before
    with pytest.raises(AnchoredShapeError, match="anchor"):
        audit_anchored(correction, {"0": anchors["0"]})
    with pytest.raises(FrozenInstanceError):
        audit.rows[0].predicted = 1.0
    anchors["0"] = 4.0
    coords["3"] = 999.0
    assert predict_anchored(correction, "0") == 2.0
    assert predict_anchored(correction, "3") == before
    with pytest.raises(TypeError):
        correction.anchors["0"] = 1.0


def test_extreme_costs_use_logs_without_overflowing_ratios():
    features = {"a": (0.0,), "b": (1.0,), "c": (2.0,)}
    shape = fit_centered_log_shape([
        LogShapeObservation("u", "a", 1e-300),
        LogShapeObservation("u", "c", 1e300),
    ], features)
    correction = fit_anchor_correction(shape, {"a": 1e-300, "c": 1e300},
                                       {"a": 0, "b": 1, "c": 2})
    assert predict_anchored(correction, "a") == 1e-300
    assert predict_anchored(correction, "b") == pytest.approx(1.0)
    assert predict_anchored(correction, "c") == 1e300
    assert math.isfinite(audit_anchored(correction, {"b": 1e-300}).max_absolute_log10_error)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf, -math.inf, True])
def test_invalid_observations_refuse(bad):
    with pytest.raises(AnchoredShapeError):
        LogShapeObservation("u", "a", bad)
    with pytest.raises(AnchoredShapeError):
        fit_anchor_correction(_panel(), {"0": bad}, {str(k): k for k in range(7)})


def test_unsupported_missing_duplicate_and_nonfinite_coordinates_refuse():
    shape = _panel()
    coords = {str(k): k for k in range(7)}
    with pytest.raises(AnchoredShapeError, match="coordinate"):
        fit_anchor_correction(shape, {"0": 1.0}, {"0": 0})
    for value in (math.nan, math.inf, True, coords["2"]):
        with pytest.raises(AnchoredShapeError, match="coordinate"):
            fit_anchor_correction(shape, {"0": 1.0}, {**coords, "1": value})
    with pytest.raises(AnchoredShapeError, match="unknown"):
        fit_anchor_correction(shape, {"missing": 1.0}, coords)
    correction = fit_anchor_correction(shape, {"0": 1.0}, coords)
    with pytest.raises(AnchoredShapeError, match="unknown"):
        predict_anchored(correction, "missing")
    with pytest.raises(AnchoredShapeError, match="empty"):
        audit_anchored(correction, {})


def test_prediction_outside_finite_positive_float_range_refuses():
    features = {"a": (0.0,), "b": (1.0,), "c": (10.0,)}
    shape = fit_centered_log_shape([
        LogShapeObservation("u", "a", 1.0),
        LogShapeObservation("u", "b", 10.0),
    ], features)
    for anchors in ({"a": 1e300}, {"a": 1e-300, "b": 1e-310}):
        fit = fit_anchor_correction(shape, anchors, {"a": 0, "b": 1, "c": 10})
        with pytest.raises(AnchoredShapeError, match="representable"):
            predict_anchored(fit, "c")


def test_log_shape_transfer_contract():
    assert SCHEMA == "prismaquant.sparse_rate_log_shape_transfer.v1"
    assert MODELS[1:3] == ("shared_logshape_two_anchor", "shared_logshape_one_anchor960")
    rates = np.array([960, 1024, 1088])
    assert rate_features(rates, include_hinge=True) == {
        "960": (3.75, 0.0), "1024": (4.0, 0.0), "1088": (4.25, 0.25)}
    assert rate_features(rates, include_hinge=False)["1088"] == (4.25,)


PQ_LOG_SHAPE_RATES = np.asarray([RLO, 864, 896, RANCHOR, 1024, RHI], dtype=np.int64)


@pytest.fixture(scope="module")
def curves():
    values = np.empty((12, len(PQ_LOG_SHAPE_RATES)))
    for unit in range(len(values)):
        left, right = 2.0 ** (-6 - unit / 10), 2.0 ** (-9 - unit / 12)
        for column, rate in enumerate(PQ_LOG_SHAPE_RATES):
            t = (rate - RLO) / (RHI - RLO)
            values[unit, column] = 2.0 ** ((1 - t) * np.log2(left) + t * np.log2(right))
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


@pytest.fixture(scope="module")
def observations(curves):
    return tuple(LogShapeObservation(str(unit), str(int(rate)), float(curves[unit, column]))
                 for unit in range(10) for column, rate in enumerate(PQ_LOG_SHAPE_RATES))


@pytest.fixture(scope="module")
def hinged_shape(observations):
    return fit_centered_log_shape(observations, rate_features(PQ_LOG_SHAPE_RATES, include_hinge=True))


def test_anchored_hinged_shape_keeps_exact_endpoints(curves, hinged_shape):
    features = rate_features(PQ_LOG_SHAPE_RATES, include_hinge=True)
    predicted = anchored_prediction(hinged_shape, features, curves, PQ_LOG_SHAPE_RATES,
                                    np.arange(len(curves)) >= 10, (RLO, RHI))
    np.testing.assert_array_equal(predicted[10:, 0], curves[10:, 0])
    np.testing.assert_array_equal(predicted[10:, -1], curves[10:, -1])


def test_rate_only_two_anchor_shape_equals_log_chord(curves, observations):
    features = rate_features(PQ_LOG_SHAPE_RATES, include_hinge=False)
    shape = fit_centered_log_shape(observations, features)
    target = np.arange(len(curves)) >= 10
    anchored = anchored_prediction(shape, features, curves, PQ_LOG_SHAPE_RATES, target, (RLO, RHI))
    np.testing.assert_allclose(anchored[target], log_chord(curves, PQ_LOG_SHAPE_RATES, target)[target], rtol=2e-14, atol=0)


def test_floor_mixture_uses_integer_neighbor_coordinate_and_exact_anchors():
    rates = np.asarray([832, 896, 960, 1024, 1088])
    beta, floor, coefficient = 2, .01, 7.0
    def q(rate):
        k, f = divmod(rate / 256, 1)
        return (1 - f) * 2 ** (-beta * int(k)) + f * 2 ** (-beta * (int(k) + 1))
    values = np.asarray([[floor + coefficient * q(rate) for rate in rates]])
    predicted, detail, strict_valid = floor_mixture(values, rates, np.asarray([True]), beta, np.asarray([True]))
    np.testing.assert_allclose(predicted, values, rtol=2e-15, atol=0)
    assert detail["negative_floor_count"] == 0
    assert strict_valid[0]


def test_floor_mixture_reports_negative_floor_without_clamping_anchor():
    values = np.asarray([[.3, .2, .15, .1, .05]])
    rates = np.asarray([832, 896, 960, 1024, 1088])
    predicted, detail, strict_valid = floor_mixture(values, rates, np.asarray([True]), 1, np.asarray([True]))
    assert detail["negative_floor_count"] == 1
    assert not detail["strict_nonnegative_floor_valid"]
    assert not strict_valid[0]
    assert predicted[0, 0] == values[0, 0] and predicted[0, -1] == values[0, -1]


def test_anchored_shape_refuses_prediction_outside_declared_rate_domain(curves, hinged_shape):
    correction = fit_anchor_correction(hinged_shape, {str(RLO): curves[10, 0], str(RHI): curves[10, -1]},
                                       {str(int(rate)): float(rate) for rate in PQ_LOG_SHAPE_RATES})
    with np.testing.assert_raises(AnchoredShapeError):
        predict_anchored(correction, "outside_declared_domain")
