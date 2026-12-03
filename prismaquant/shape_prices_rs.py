"""Bridge to ``pq-shape-prices-rs``, the Rust core of the shape-time price table (PQ #5645).

Opt-in: both ``PQ_SHAPE_PRICES_RS`` (the binary) and ``PQ_SHAPE_PRICES_RS_SHA256`` (its pin)
select it, and a binary without a matching pin is an error. Unset, every caller runs the
Python reference in ``shape_runtime_prices``, which is also the oracle the binary is tested
against. ``call`` returns ``None`` whenever the native core declines (a request it cannot
carry faithfully, or a refusal); the caller then runs the reference, which raises the exact
error. A binary that fails to run is an error, never a silent fallback.

This module imports nothing from ``shape_runtime_prices``: it moves plain JSON.
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
from pathlib import Path

from .digests import bytes_sha256hex
from .io_buffers import _create_memfd

BINARY_ENV = "PQ_SHAPE_PRICES_RS"
PIN_ENV = "PQ_SHAPE_PRICES_RS_SHA256"


def enabled() -> bool:
    return bool(os.environ.get(BINARY_ENV))


@functools.cache
def _program(path: str, pin: str) -> int:
    """A sealed copy of the pinned binary; the file at ``path`` is read once and hashed."""
    data = Path(path).read_bytes()
    if bytes_sha256hex(data) != pin:
        raise ValueError(f"{BINARY_ENV} binary does not match {PIN_ENV}")
    fd = _create_memfd("pq-shape-prices-rs", getattr(os, "MFD_CLOEXEC", 1) | getattr(os, "MFD_EXEC", 0))
    with open(fd, "wb", closefd=False) as sealed:
        sealed.write(data)
    return fd


def _plain(value) -> bool:
    """Whether ``value`` is exactly JSON-native: a tuple, a subclass or a non-str key would change in transit."""
    kind = type(value)
    if kind is dict:
        return all(type(key) is str and _plain(item) for key, item in value.items())
    return all(map(_plain, value)) if kind is list else kind in (str, int, float, bool, type(None))


def call(request: dict) -> dict | None:
    """The native response body, or ``None`` when the reference must answer."""
    if not _plain(request):
        return None
    try:
        text = json.dumps(request, allow_nan=False, separators=(",", ":"))
    except ValueError:  # NaN or an infinity
        return None
    pin = os.environ.get(PIN_ENV, "")
    fd = _program(os.environ[BINARY_ENV], pin)
    child = subprocess.run([f"/proc/self/fd/{fd}"], pass_fds=(fd,), input=text.encode(),
                           capture_output=True)
    if child.returncode:
        raise ValueError(f"pq-shape-prices-rs exited {child.returncode}: "
                         f"{child.stderr.decode(errors='replace')[:2000]}")
    response = json.loads(child.stdout)
    return response if response["ok"] is True else None


def parse_rows(regimes, rows, rate_pools) -> list[int] | None:
    """The positions of the validated ``rows`` in sorted key order; the pools were validated too."""
    body = call({"op": "rows", "regimes": list(regimes), "rows": rows, "rate_pools": rate_pools})
    return None if body is None else body["order"]


def lookup(rows: list, rate_pools: list, keys: list) -> list | None:
    """One answer per ``[structure, shape, family, rate, m]`` key: ``s`` is row, pool, pool_empty or miss."""
    body = call({"op": "lookup", "rows": rows, "rate_pools": rate_pools, "keys": keys})
    return None if body is None else body["answers"]


def operators(tensor_parallel: int, units: list) -> list | None:
    """One operator shape (or ``None``, which the reference must explain) per ``{structure, members}`` unit."""
    body = call({"op": "operators", "tp": tensor_parallel, "units": units})
    return None if body is None else body["shapes"]
