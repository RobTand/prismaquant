"""Metadata shared by exact activation writers and finite recovery planning."""
from __future__ import annotations

from dataclasses import dataclass, field
import re

_FNAME_SUB = re.compile(r"[^A-Za-z0-9_-]")


VERIFIED_ACTIVATION_LOAD_SCHEMA = 'prismaquant.verified_activation_load.v1'


def normalize_verified_activation_load(config):
    if config is None:
        return None
    if (not isinstance(config, dict) or set(config) !=
            {'schema', 'max_buffer_bytes', 'max_scratch_bytes'} or
            config.get('schema') != VERIFIED_ACTIVATION_LOAD_SCHEMA):
        raise ValueError('verified activation load requires a complete closed v1 policy')
    for key in ('max_buffer_bytes', 'max_scratch_bytes'):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f'verified activation load requires positive {key}')
    if config['max_scratch_bytes'] < 1024**2:
        raise ValueError('verified activation load requires at least 1 MiB metadata scratch')
    return dict(config)


def activation_cache_filename(name: str) -> str:
    return _FNAME_SUB.sub("__", name) + ".pt"


def fp8_two_term_parts(rows):
    """Return the E4M3FN codes, row scales and FP32 reconstruction per term."""
    import torch

    parts = []
    x = rows.float()
    for _ in range(2):
        amax = x.abs().amax(dim=1, keepdim=True)
        torch._assert_async(amax.isfinite().all(), "expected finite FP32 activations and residuals")
        scale = (amax.double() / 448).float()
        normalized = x / torch.where(scale == 0, 1., scale)
        codes = normalized.clamp(-448, 448).to(torch.float8_e4m3fn)
        decoded = codes.float() * scale
        parts.append((codes, scale, decoded))
        x = x - decoded
    return tuple(parts)


def fp8_two_term_qdq(x):
    hi, lo = fp8_two_term_parts(x.reshape(-1, x.shape[-1]))
    return (hi[2] + lo[2]).reshape(x.shape)


EXACT_ACTIVATION_SCHEMA = 'prismaquant.exact_activation_entry.v1'


@dataclass(frozen=True)
class ExactActivationReference:
    """An immutable exact tensor receipt, never an activation sample/cache."""

    path: str
    name: str
    metadata_json: str
    shape: tuple[int, ...]
    dtype: str
    tensor_bytes: int
    file_bytes: int
    sha256: str
    writer_file_identity: tuple[int, ...] | None = field(default=None, compare=False, repr=False)
