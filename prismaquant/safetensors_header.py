"""Read a safetensors length prefix or header without loading its payload."""
from __future__ import annotations

from collections.abc import Callable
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
