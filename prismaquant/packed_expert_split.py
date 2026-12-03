"""Split a packed expert tensor into the projection views declared by its profile."""
from __future__ import annotations

import torch


def _packed_expert_projection_names(profile, param_name: str) -> tuple[str, ...]:
    if profile is None:
        try:
            from .model_profiles import DefaultProfile
            profile = DefaultProfile()
        except Exception:
            profile = None
    if profile is not None:
        try:
            projections = tuple(profile.packed_expert_projection_names(param_name))
            if projections:
                return projections
        except Exception:
            pass
    return (str(param_name),)


def _split_packed_expert_tensor(
    packed_param: torch.Tensor,
    param_name: str,
    profile,
) -> list[tuple[str, torch.Tensor]]:
    projections = _packed_expert_projection_names(profile, param_name)
    if projections == (param_name,):
        return [(param_name, packed_param)]
    rows = int(packed_param.shape[1])
    n_parts = len(projections)
    if rows % n_parts != 0:
        raise ValueError(
            f"packed expert tensor {param_name!r} with rows={rows} cannot "
            f"split evenly into configured projections {projections!r}"
        )
    chunk = rows // n_parts
    return [
        (proj_name, packed_param[:, i * chunk:(i + 1) * chunk, :])
        for i, proj_name in enumerate(projections)
    ]
