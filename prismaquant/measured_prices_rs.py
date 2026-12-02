"""Process boundary to the standalone measured-price kernels (``pq-measured-prices-rs``).

Opt-in: ``PRISMAQUANT_MEASURED_PRICES_RS`` names the binary and
``PRISMAQUANT_MEASURED_PRICES_RS_SHA256`` pins its bytes. With neither set the
Python reference in ``measured_runtime_prices`` runs alone. A configured but
broken binary (bad pin, crash, malformed reply) raises: a silent fallback would
leave no way to say which engine produced a number. A *decline* is not a
failure -- the kernel only answers inputs it reproduces exactly, and every
other input goes to the Python reference, which also words every refusal.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .digests import bytes_sha256hex, is_sha256hex

BINARY_ENV = "PRISMAQUANT_MEASURED_PRICES_RS"
PIN_ENV = "PRISMAQUANT_MEASURED_PRICES_RS_SHA256"
REQUEST = "prismaquant.measured_prices.request.v1"
RESULT = "prismaquant.measured_prices.result.v1"


def _exchange(request: dict) -> dict | None:
    """The kernel's reply, or None when no kernel is configured."""
    path = os.environ.get(BINARY_ENV)
    if not path:
        return None
    pin = os.environ.get(PIN_ENV, "")
    if not is_sha256hex(pin):
        raise ValueError(f"{BINARY_ENV} requires a trusted binary SHA-256 in {PIN_ENV}")
    if bytes_sha256hex(Path(path).read_bytes()) != pin:
        raise ValueError(f"pq-measured-prices-rs SHA-256 mismatch for {path}")
    # allow_nan=False and ensure_ascii keep the wire strict JSON; an unencodable
    # input is not ours to answer.
    try:
        wire = json.dumps({"schema": REQUEST, **request}, allow_nan=False).encode()
    except (TypeError, ValueError):
        return None
    done = subprocess.run([path], input=wire, capture_output=True, check=False)
    if done.returncode:
        raise RuntimeError(f"pq-measured-prices-rs exited {done.returncode}: "
                           f"{done.stderr.decode(errors='replace').strip()}")
    reply = json.loads(done.stdout)
    if reply.get("schema") != RESULT or reply.get("status") not in ("ok", "decline"):
        raise RuntimeError("pq-measured-prices-rs returned a malformed reply")
    return reply


def _exact_float(value) -> bool:
    return type(value) is float


def bootstrap(samples_per_row, *, draws: int, seed: int, offset_ms, multiplicities):
    """``(p2.5, p50, p97.5)`` of the operator-sum bootstrap, or None to run Python.

    CPython 3.12 made ``sum()`` over floats Neumaier-compensated, and the kernel
    reproduces that, so earlier interpreters take the reference loop.
    """
    if (sys.version_info < (3, 12) or type(draws) is not int or type(seed) is not int
            or not (_exact_float(offset_ms) or (type(offset_ms) is int and abs(offset_ms) < 2**53))
            or not samples_per_row or not all(
                len(samples) and all(_exact_float(v) for v in samples) for samples in samples_per_row)):
        return None
    key, magnitude = [], abs(seed)
    while magnitude:
        key.append(magnitude & 0xFFFFFFFF)
        magnitude >>= 32
    reply = _exchange({
        "op": "bootstrap", "draws": draws, "seed_key": key or [0], "offset_ms": float(offset_ms),
        "indices": [int(0.025 * draws), draws // 2, min(draws - 1, int(0.975 * draws))],
        "rows": [list(samples) for samples in samples_per_row],
        "multiplicities": None if multiplicities is None else list(multiplicities)})
    return tuple(reply["values"]) if reply and reply["status"] == "ok" else None


def measurement_medians(items) -> list[float | None] | None:
    """Per item: the sample median of an operator measurement the kernel accepts.

    ``None`` entries are declines (and absent measurements): the caller parses
    those with the Python reference. The whole result is None when no kernel is
    configured.
    """
    reply = _exchange({"op": "measurements", "items": list(items)})
    if reply is None:
        return None
    medians = reply.get("medians")
    if reply["status"] != "ok" or not isinstance(medians, list) or len(medians) != len(items):
        raise RuntimeError("pq-measured-prices-rs returned a malformed measurements reply")
    return medians
