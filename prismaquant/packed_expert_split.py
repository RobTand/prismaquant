"""Split a packed expert tensor into the projection views declared by its profile."""
from __future__ import annotations

import torch


def split_packed_expert_views(
    packed_param: torch.Tensor,
    param_name: str,
    projections: tuple[str, ...],
) -> list[tuple[str, torch.Tensor]]:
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
