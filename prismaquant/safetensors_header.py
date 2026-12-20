"""Read a safetensors length prefix or header without loading its payload."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any
import math
import json
import os
import stat
import struct

# The same bound ``layer_streaming._advise_consumed_safetensors_pages`` puts on
# the same structure.
MAX_HEADER_BYTES = 100_000_000


def safetensors_prefix_length(raw: bytes, size: int, *, max_bytes: int,
                              short_error: str, range_error: str | Callable[[int], str]) -> int:
    """Decode a bounded u64 prefix; acquisition and refusal text stay local.

    Callers supply exactly the eight prefix bytes, not the header body. The
    explicit bound and messages preserve each reader's existing contract.
    A callable range message receives the decoded unsigned length only on
    refusal; existing literal messages remain unchanged.
    """
    if len(raw) != 8:
        raise ValueError(short_error)
    (length,) = struct.unpack("<Q", raw)
    if not 0 < length <= min(max_bytes, size - 8):
        message = (range_error(length)
                   if callable(range_error) and not isinstance(range_error, str)
                   else range_error)
        raise ValueError(message)
    return length


def _read_shard_header(path: str) -> tuple[dict, int, int]:
    """Read the header, payload offset, and file size through one open descriptor."""
    handle = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    try:
        return read_descriptor_header(handle)
    finally:
        os.close(handle)


def read_descriptor_header(handle, *, loads=json.loads, consume=None):
    info = os.fstat(handle)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("source shard is not a regular file")
    raw = os.pread(handle, 8, 0)
    header_bytes = safetensors_prefix_length(
        raw, info.st_size, max_bytes=MAX_HEADER_BYTES,
        short_error="source shard has no safetensors header length",
        range_error="source shard header length is out of range")
    blob = os.pread(handle, header_bytes, 8)
    if len(blob) != header_bytes:
        raise ValueError("source shard header is shorter than it declares")
    header = loads(blob)
    if type(header) is not dict:
        raise ValueError("source shard header is not an object")
    if consume is not None:
        consume(raw, blob)
    return header, 8 + header_bytes, info.st_size


_SAFETENSORS_DTYPE_BITS = {
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "F8_E4M3": 8,
    "F8_E4M3FN": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2": 8,
    "F8_E5M2FNUZ": 8,
    "F8_E8M0": 8,
    "F4": 4,
    "F4_E2M1": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "U16": 16,
    "I16": 16,
    "F16": 16,
    "BF16": 16,
    "U32": 32,
    "I32": 32,
    "F32": 32,
    "U64": 64,
    "I64": 64,
    "F64": 64,
}


def _strict_json_object(raw: bytes, *, where: str, parse_float=float) -> Mapping[str, Any]:
    def _pairs(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"{where}: duplicate JSON key {key!r}")
            out[key] = value
        return out

    def _constant(value: str) -> None:
        raise ValueError(f"{where}: nonfinite JSON constant {value!r}")

    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_pairs,
            parse_constant=_constant,
            parse_float=parse_float,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{where}: invalid safetensors header JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"{where}: safetensors header must be an object")
    return payload


def safetensors_header_spans(
    raw_header: bytes,
    *,
    data_bytes: int,
    where: str,
) -> tuple[tuple[int, int, str], ...]:
    """Validate one header and return its exact contiguous payload geometry."""

    return validate_header_spans(_strict_json_object(raw_header, where=where), data_bytes=data_bytes, where=where)


def validate_header_spans(header: Mapping, *, data_bytes: int, where: str) -> tuple[tuple[int, int, str], ...]:
    """Check every tensor in a decoded header against the same payload."""
    spans: list[tuple[int, int, str]] = []
    for tensor_name, descriptor in header.items():
        if tensor_name == "__metadata__":
            if not isinstance(descriptor, Mapping) or any(
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in descriptor.items()
            ):
                raise ValueError(
                    f"{where}: __metadata__ must be a string-to-string object"
                )
            continue
        offsets = descriptor.get("data_offsets") if isinstance(
            descriptor, Mapping
        ) else None
        dtype = descriptor.get("dtype") if isinstance(
            descriptor, Mapping
        ) else None
        shape = descriptor.get("shape") if isinstance(
            descriptor, Mapping
        ) else None
        if (
            not isinstance(tensor_name, str)
            or not tensor_name
            or not isinstance(descriptor, Mapping)
            or set(descriptor) != {"dtype", "shape", "data_offsets"}
            or dtype not in _SAFETENSORS_DTYPE_BITS
            or not isinstance(shape, list)
            or any(type(dim) is not int or dim < 0 for dim in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(offset) is not int for offset in offsets)
        ):
            raise ValueError(f"{where}: invalid tensor header {tensor_name!r}")
        start, end = offsets
        if not 0 <= start <= end <= data_bytes:
            raise ValueError(f"{where}: invalid data span for {tensor_name!r}")
        expected_bits = math.prod(shape) * _SAFETENSORS_DTYPE_BITS[dtype]
        if (end - start) * 8 != expected_bits:
            raise ValueError(
                f"{where}: tensor {tensor_name!r} span is {end - start}B but "
                f"{dtype}{tuple(shape)} requires {expected_bits} bits"
            )
        spans.append((start, end, tensor_name))
    spans.sort()
    if not spans:
        raise ValueError(f"{where}: safetensors container has no tensors")
    cursor = 0
    for start, end, tensor_name in spans:
        if start != cursor:
            relation = "overlaps" if start < cursor else "leaves a gap after"
            raise ValueError(
                f"{where}: tensor {tensor_name!r} {relation} the preceding "
                f"data span (expected offset {cursor}, got {start})"
            )
        cursor = end
    if cursor != data_bytes:
        raise ValueError(
            f"{where}: tensor spans end at {cursor}B but data area is "
            f"{data_bytes}B"
        )
    return tuple(spans)
