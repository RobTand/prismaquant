"""Fit the shared log shape with the pinned native kernel."""
from collections.abc import Mapping, Sequence

from . import anchored_cost_rs
from .anchored_shape import AnchoredShapeError, LogShapeObservation, SharedLogShape, _finite, _label


def fit_centered_log_shape(
    observations: Sequence[LogShapeObservation],
    features_by_key: Mapping[str, Sequence[float]],
    *,
    reference_key: str | None = None,
) -> SharedLogShape:
    """Fit log shape after removing each panel unit's own log-cost level.

    A caller may declare unmeasured target keys, provided the observed panel
    identifies every feature column. Feature and observation iteration order
    is retained to preserve the established AURA fitter's arithmetic.
    """
    if not observations or not features_by_key:
        raise AnchoredShapeError("shape input is empty")
    features = {
        _label(key, "feature key"): tuple(_finite(value, "shape feature") for value in row)
        for key, row in features_by_key.items()
    }
    widths = {len(row) for row in features.values()}
    if len(widths) != 1 or not next(iter(widths)):
        raise AnchoredShapeError("shape feature width is invalid")
    reference = min(features) if reference_key is None else reference_key
    if reference not in features:
        raise AnchoredShapeError("unknown shape reference key")
    for observation in observations:
        if not isinstance(observation, LogShapeObservation):
            raise AnchoredShapeError("shape observation type is invalid")
        if observation.key not in features:
            raise AnchoredShapeError("unknown shape observation key")
    try:
        coefficients, log_shape, rank, n_units = anchored_cost_rs.fit_shape(
            anchored_cost_rs.engine(), [o.unit for o in observations], [o.key for o in observations],
            [o.value for o in observations], features, reference)
    except ValueError as exc:
        raise AnchoredShapeError(str(exc)) from exc
    return SharedLogShape(coefficients, reference, log_shape, rank, n_units, len(observations))
