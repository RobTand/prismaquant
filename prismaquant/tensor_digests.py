"""Tensor digests: exact recipes for a tensor's host bytes.

A tensor digest is an identity stored in receipts, cache manifests and
checkpoint identities, so every site must hash the same bytes. The bytes are
the tensor's host copy: ``tensor.detach().to("cpu").contiguous()`` viewed as
``uint8``. Viewing a zero-dimensional tensor whose element is wider than a
byte raises torch's ``RuntimeError``; that refusal is kept, not papered over.

Profiles:

- ``tensor_identity``: ``{"dtype", "shape", "sha256"}``, in that key order.
- ``capture_tensor_identity``: include the algorithm and frame the host bytes.
- ``tensor_value_stamp``: ``{"shape", "dtype", "sha256"}``, in that key order,
  after ``torch.as_tensor``, so a list or a scalar is stamped too.
- ``tensor_hash_update``: feeds ``str(tuple(shape))``, ``str(dtype)`` and the
  bytes into a running hash object (the calibration content hash).
- ``tensor_host_bytes``: the bytes alone, for a site that frames them itself.
- ``tensor_payload_buffer``: a view of an already contiguous CPU tensor.
- ``token_ids_int32_sha256``: caller-ordered int32 batches with no delimiter,
  shape or dtype header (PQ #2638). The cast and per-batch fold stay here.

This module imports only torch, numpy, hashlib and ``digests`` for hashing.
``digests`` uses only the standard library.
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import hashlib
from typing import Any

import numpy  # noqa: F401  Tensor.numpy() needs it
import torch

from .digests import DIRECT_ASCII_SPACED_LAX, bytes_sha256hex


def _host(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to("cpu").contiguous()


def _raw(host: torch.Tensor) -> bytes:
    return host.view(torch.uint8).numpy().tobytes()


def tensor_host_bytes(tensor: torch.Tensor) -> bytes:
    """The tensor's host bytes, C-contiguous."""
    return _raw(_host(tensor))


def tensor_payload_buffer(host: torch.Tensor) -> memoryview:
    """View the bits of a contiguous CPU tensor without making a bytes copy."""
    return memoryview(host.view(torch.uint8).numpy())


def tensor_sha256(tensor: torch.Tensor) -> str:
    """SHA-256 of the tensor's exact host bits, C-contiguous (PQ #1531)."""
    return bytes_sha256hex(tensor_host_bytes(tensor))


def tensor_identity(tensor: torch.Tensor) -> dict[str, object]:
    """``{"dtype", "shape", "sha256"}`` of the tensor's host bytes."""
    host = _host(tensor)
    return {
        "dtype": str(host.dtype),
        "shape": [int(dim) for dim in host.shape],
        "sha256": bytes_sha256hex(_raw(host)),
    }


def tensor_value_stamp(value: Any) -> dict[str, object]:
    """``{"shape", "dtype", "sha256"}`` of ``torch.as_tensor(value)``."""
    host = _host(torch.as_tensor(value))
    return {
        "shape": [int(dim) for dim in host.shape],
        "dtype": str(host.dtype),
        "sha256": bytes_sha256hex(_raw(host)),
    }


def tensor_hash_update(digest: Any, tensor: torch.Tensor) -> None:
    """Feed shape text, dtype text and the host bytes into ``digest``."""
    host = _host(tensor)
    digest.update(str(tuple(host.shape)).encode())
    digest.update(str(host.dtype).encode())
    digest.update(_raw(host))


def token_ids_int32_sha256(batches: Sequence[torch.Tensor]) -> str:
    """SHA-256 over caller-ordered batches cast to int32 (PQ #2638)."""
    digest = hashlib.sha256()
    for batch in batches:
        digest.update(batch.to(dtype=torch.int32).cpu().numpy().tobytes())
    return digest.hexdigest()


CAPTURE_ALGORITHM = "sha256.dtype_shape_contiguous.v1"


def _capture_tensor_hasher(dtype, shape):
    header = DIRECT_ASCII_SPACED_LAX.encoded({"dtype": dtype, "shape": shape})
    return hashlib.sha256(header + b"\0")


@lru_cache
def zero_float32_square_digest(columns: int) -> str:
    """Hash a square FP32 matrix of positive zeros in bounded chunks."""
    digest = _capture_tensor_hasher("torch.float32", [columns, columns])
    remaining = 4 * columns**2
    zeros = memoryview(bytes(min(remaining, 64 * 1024)))
    while remaining:
        chunk = zeros[:remaining]
        digest.update(chunk)
        remaining -= len(chunk)
    return digest.hexdigest()


def digest_host_tensor(value: torch.Tensor) -> str:
    """Hash the dtype, shape and contiguous host buffer of a capture."""
    if value.device.type != "cpu" or not value.is_contiguous():
        raise ValueError("digest_host_tensor needs a contiguous CPU tensor")
    digest = _capture_tensor_hasher(str(value.dtype), list(value.shape))
    digest.update(tensor_payload_buffer(value))
    return digest.hexdigest()


def capture_tensor_identity(tensor: torch.Tensor) -> dict:
    value = _host(tensor)
    return {"algorithm": CAPTURE_ALGORITHM, "dtype": str(value.dtype),
            "shape": list(value.shape), "sha256": digest_host_tensor(value)}
