"""Adapt last-axis format registry tensors to the two-dimensional NVFP4 codec."""
from __future__ import annotations

from typing import TYPE_CHECKING

from .native_render_levers import NativeRenderLevers

if TYPE_CHECKING:
    import torch


def registry_rtn_levers():
    """Resolve the process recipe for one registry render."""
    return NativeRenderLevers.resolve()


def _nvfp4_export_aligned_rtn(x: torch.Tensor) -> torch.Tensor:
    """Use the export codec for NVFP4 weights. Pad the last dimension to 16."""
    import torch
    from .native_render_codec import rtn_dequant_nvfp4

    orig_shape = x.shape
    in_features = int(orig_shape[-1])
    flat = x.reshape(-1, in_features).to(torch.float32)
    pad = (-in_features) % 16
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    out = rtn_dequant_nvfp4(
        flat, group_size=16, levers=registry_rtn_levers())
    if pad:
        out = out[:, :in_features]
    return out.reshape(orig_shape).to(x.dtype)
