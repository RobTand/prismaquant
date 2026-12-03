"""FP4 grid values, device tables and MX exponent rounding."""
from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
_E2M1_POSITIVE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

def _e2m1_codebook(*, device=None) -> torch.Tensor:
    import torch
    values = set(_E2M1_POSITIVE)
    return torch.tensor(sorted(values | {-value for value in values}),
                        dtype=torch.float32, device=device)


@cache
def cpu_e2m1_codebook():
    return _e2m1_codebook(device="cpu")


_CODEBOOK_DEVICE_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _codebook_on_device(
    codebook: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    import torch
    if codebook.device == device and codebook.dtype == dtype:
        return codebook.contiguous()
    key = (id(codebook), str(device), dtype)
    cached = _CODEBOOK_DEVICE_CACHE.get(key)
    if cached is not None and cached.device == device and cached.dtype == dtype:
        return cached
    source = codebook
    if (
        torch.device(device).type == "cuda"
        and codebook.device.type == "cpu"
        and torch.cuda.is_available()
        and not codebook.is_pinned()
    ):
        try:
            source = codebook.pin_memory()
        except RuntimeError:
            source = codebook
    cached = source.to(
        device=device,
        dtype=dtype,
        non_blocking=bool(source.device.type == "cpu" and source.is_pinned()),
    ).contiguous()
    _CODEBOOK_DEVICE_CACHE[key] = cached
    return cached


def _e2m1_positive_table(device) -> torch.Tensor:
    import torch
    grid = _codebook_on_device(cpu_e2m1_codebook(), device=device, dtype=torch.float32)
    return grid[-len(_E2M1_POSITIVE):]


def _mx_rounded_amax_power2(amax: torch.Tensor) -> torch.Tensor:
    """Round the block maximum with the FP4 mantissa mask."""
    import torch
    x = amax.to(torch.float32).clamp_min(torch.finfo(torch.float32).tiny)
    raw = x.view(torch.int32).to(torch.int64)
    val_to_add = 1 << (23 - 1 - 1)
    sign_exponent_mask = ((1 << (8 + 1)) - 1) << 23
    rounded = torch.bitwise_and(raw + val_to_add, sign_exponent_mask)
    return rounded.to(torch.int32).view(torch.float32)
