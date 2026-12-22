"""Run the required pq-measured-prices-rs bootstrap kernel.

PRISMAQUANT_MEASURED_PRICES_RS and PRISMAQUANT_MEASURED_PRICES_RS_SHA256
override the pinned build. Run only the verified bytes from a sealed memfd.
Reject any request the kernel declines.
"""
from __future__ import annotations

import ctypes
import fcntl
import json
import math
import os
import stat
import subprocess
import sys
from contextlib import contextmanager

from .contract_checks import strict_json_loads
from .digests import bytes_sha256hex, is_sha256hex
from .rust_engines import locate_engine

BINARY_ENV = "PRISMAQUANT_MEASURED_PRICES_RS"
PIN_ENV = "PRISMAQUANT_MEASURED_PRICES_RS_SHA256"
REQUEST = "prismaquant.measured_prices.request.v1"
RESULT = "prismaquant.measured_prices.result.v1"
# Linux ABI values: CPython 3.12's fcntl does not export them. SEAL | SHRINK | GROW | WRITE.
_F_ADD_SEALS = 1033
_SEALS = 0x1 | 0x2 | 0x4 | 0x8
# A trampoline that fexecve's the sealed descriptor with an empty environment: no path is ever executed.
_EXEC = "import os; os.execve({fd}, ['pq-measured-prices-rs'], {{}})"


def _memfd_create() -> int:
    """A close-on-exec, sealable memfd (some CPython builds lack os.memfd_create)."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create("pq-measured-prices-rs", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.memfd_create.argtypes, libc.memfd_create.restype = [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int
    fd = libc.memfd_create(b"pq-measured-prices-rs", 0x1 | 0x2)  # MFD_CLOEXEC | MFD_ALLOW_SEALING
    if fd < 0:
        raise OSError(ctypes.get_errno(), "memfd_create failed")
    return fd


def _verified_bytes(path: str, pin: str) -> bytes:
    if not os.path.isabs(path):
        raise ValueError(f"{BINARY_ENV} must be an absolute path, not {path!r}")
    try:
        # O_NOFOLLOW refuses a symlink; O_NONBLOCK keeps a FIFO from hanging the open.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot open pq-measured-prices-rs {path!r}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"pq-measured-prices-rs {path!r} is not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as source:
            data = source.read()
    finally:
        os.close(fd)
    if bytes_sha256hex(data) != pin:
        raise ValueError(f"pq-measured-prices-rs SHA-256 mismatch for {path}")
    return data


@contextmanager
def kernel():
    """A sealed descriptor holding the verified kernel bytes."""
    path, pin = locate_engine("pq-measured-prices-rs")
    if not is_sha256hex(pin or ""):
        raise ValueError(f"{BINARY_ENV} requires a trusted binary SHA-256 in {PIN_ENV}")
    data = _verified_bytes(path, pin)
    memfd = _memfd_create()
    try:
        with os.fdopen(memfd, "wb", closefd=False) as sink:
            sink.write(data)
        fcntl.fcntl(memfd, _F_ADD_SEALS, _SEALS)
        yield memfd
    finally:
        os.close(memfd)


def _reply(done) -> dict:
    if done.returncode:
        raise RuntimeError(f"pq-measured-prices-rs exited {done.returncode}: "
                           f"{done.stderr.decode(errors='replace').strip()}")
    try:
        reply = strict_json_loads(done.stdout, duplicate=lambda _: ValueError("repeated JSON key"),
                                  constant=lambda name: ValueError(f"non-finite JSON constant {name}"))
    except ValueError as exc:
        raise RuntimeError(f"pq-measured-prices-rs returned malformed JSON: {exc}") from exc
    if not isinstance(reply, dict) or reply.get("schema") != RESULT:
        raise RuntimeError("pq-measured-prices-rs returned a malformed reply")
    if reply.get("status") == "decline":
        if set(reply) != {"schema", "status", "reason"} or not isinstance(reply["reason"], str):
            raise RuntimeError("pq-measured-prices-rs returned a malformed decline reply")
        raise RuntimeError(f"pq-measured-prices-rs declined bootstrap: {reply['reason']}")
    values = reply.get("values")
    if (reply.get("status") != "ok" or set(reply) != {"schema", "status", "values"}
            or not isinstance(values, list) or len(values) != 3
            or not all(type(v) in (int, float) and math.isfinite(v) for v in values)
            or not values[0] <= values[1] <= values[2]):
        raise RuntimeError("pq-measured-prices-rs returned a malformed ok reply")
    return reply


def _exchange(memfd: int, request: dict) -> dict:
    wire = json.dumps({"schema": REQUEST, **request}, allow_nan=False).encode()
    done = subprocess.run([sys.executable, "-I", "-S", "-c", _EXEC.format(fd=memfd)], input=wire,
                          capture_output=True, check=False, pass_fds=(memfd,))
    return _reply(done)


def bootstrap(memfd, samples_per_row, *, draws: int, seed: int, offset_ms, multiplicities):
    """Get the three ordered percentiles for validated rows."""
    if sys.version_info < (3, 12):
        raise RuntimeError("pq-measured-prices-rs requires Python 3.12 or later for compensated sums")
    key, magnitude = [], abs(seed)
    while magnitude:
        key.append(magnitude & 0xFFFFFFFF)
        magnitude >>= 32
    reply = _exchange(memfd, {
        "op": "bootstrap", "draws": draws, "seed_key": key or [0], "offset_ms": float(offset_ms),
        "indices": [int(0.025 * draws), draws // 2, min(draws - 1, int(0.975 * draws))],
        "rows": [list(samples) for samples in samples_per_row],
        "multiplicities": None if multiplicities is None else list(multiplicities)})
    return tuple(map(float, reply["values"]))
