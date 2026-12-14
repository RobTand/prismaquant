import math

import pytest

from prismaquant.anchored_shape import (
    AnchoredShapeError,
    EndpointCurvatureModel,
    LogShapeObservation,
    fit_endpoint_curvature,
)


def test_endpoint_curvature_context_refuses_text_sequences():
    model = EndpointCurvatureModel("value", 1, 3, 1, (0.0,) * 4, (1.0,) * 4, (0.0,) * 5)
    assert model.bind(2.0, 1.0, (3.0,)).predict(2) == 1.5
    for context in ("3", b"3"):
        with pytest.raises(AnchoredShapeError, match="context must be a finite numeric sequence"):
            model.bind(2.0, 1.0, context)


@pytest.mark.parametrize("mode", ["value", "log2"])
def test_endpoint_noise_does_not_dominate_untouched_midpoint(mode):
    coords = {"lo": 0., "a": .01, "mid": .5, "b": .99, "hi": 1.}
    rows = []
    for i in range(6):
        for key, t in coords.items():
            error = .01 if key in ("a", "b") else 0.
            residual = .4*t*(1-t) + error
            value = 2**residual if mode == "log2" else 1+residual
            rows.append(LogShapeObservation(str(i), key, value))
    held = fit_endpoint_curvature(rows, coords, mode=mode).bind(8., 8.)
    assert held.predict(0.) == held.predict(1.) == 8.
    midpoint = held.predict(.5)/8.
    assert (math.log2(midpoint) if mode == "log2" else midpoint-1) == pytest.approx(.1, abs=.001)
