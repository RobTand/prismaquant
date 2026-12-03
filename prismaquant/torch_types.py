"""Resolve PyTorch annotations on demand in metadata-only modules."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor, device, dtype


def __getattr__(name):
    if name not in {"Tensor", "device", "dtype"}:
        raise AttributeError(name)
    import torch
    return getattr(torch, name)
