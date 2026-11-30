"""Numerical contracts for the development-only Gridbook transfer replay."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.sparse_rate_gridbook_transfer import (
    RANCHOR, RHI, RLO, anchored_prediction, floor_mixture, log_chord,
    rate_features,
)
from prismaquant.anchored_shape import (
    AnchoredShapeError, fit_anchor_correction, fit_centered_log_shape,
    LogShapeObservation, predict_anchored,
)


RATES = np.asarray([RLO, 864, 896, RANCHOR, 1024, RHI], dtype=np.int64)


@pytest.fixture(scope="module")
def curves():
    values = np.empty((12, len(RATES)))
    for unit in range(len(values)):
        left, right = 2.0 ** (-6 - unit / 10), 2.0 ** (-9 - unit / 12)
        for column, rate in enumerate(RATES):
            t = (rate - RLO) / (RHI - RLO)
            values[unit, column] = 2.0 ** ((1 - t) * np.log2(left) + t * np.log2(right))
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


@pytest.fixture(scope="module")
def observations(curves):
    return tuple(LogShapeObservation(str(unit), str(int(rate)), float(curves[unit, column]))
                 for unit in range(10) for column, rate in enumerate(RATES))


@pytest.fixture(scope="module")
def gridbook_shape(observations):
    return fit_centered_log_shape(observations, rate_features(RATES, gridbook=True))


def test_anchored_gridbook_shape_keeps_exact_endpoints(curves, gridbook_shape):
    predicted = anchored_prediction(gridbook_shape, rate_features(RATES, gridbook=True), curves, RATES,
                                    np.arange(len(curves)) >= 10, (RLO, RHI))
    np.testing.assert_array_equal(predicted[10:, 0], curves[10:, 0])
    np.testing.assert_array_equal(predicted[10:, -1], curves[10:, -1])


def test_rate_only_two_anchor_shape_equals_log_chord(curves, observations):
    features = rate_features(RATES, gridbook=False)
    shape = fit_centered_log_shape(observations, features)
    target = np.arange(len(curves)) >= 10
    anchored = anchored_prediction(shape, features, curves, RATES, target, (RLO, RHI))
    np.testing.assert_allclose(anchored[target], log_chord(curves, RATES, target)[target], rtol=2e-14, atol=0)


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


def test_anchored_shape_refuses_prediction_outside_declared_rate_domain(curves, gridbook_shape):
    correction = fit_anchor_correction(gridbook_shape, {str(RLO): curves[10, 0], str(RHI): curves[10, -1]},
                                       {str(int(rate)): float(rate) for rate in RATES})
    with np.testing.assert_raises(AnchoredShapeError):
        predict_anchored(correction, "outside_declared_domain")
