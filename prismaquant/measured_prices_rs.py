"""Process boundary to the standalone measured-price kernel (``pq-measured-prices-rs``).

Opt-in: ``PRISMAQUANT_MEASURED_PRICES_RS`` names the binary (an absolute path to a
regular file, never a symlink or a ``PATH`` lookup) and
``PRISMAQUANT_MEASURED_PRICES_RS_SHA256`` pins its bytes. With neither set the
Python reference in ``measured_runtime_prices`` runs alone. If either is set, both
are checked on every call before the input is looked at, and any fault raises: a
silent fallback would leave no way to say which engine produced a number.

The bytes that are hashed are the bytes that run: they are copied into a sealed
memfd and executed from that descriptor, so a swap of the file after the check
changes nothing. A *decline* is not a failure -- the kernel only answers inputs it
reproduces exactly, and every other input goes to the Python reference, which also
words every refusal.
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

from .digests import bytes_sha256hex, is_sha256hex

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
    """A sealed descriptor holding the verified kernel bytes, or None when unconfigured."""
    path, pin = os.environ.get(BINARY_ENV), os.environ.get(PIN_ENV)
    if path is None and pin is None:
        yield None
        return
    if path is None:
        raise ValueError(f"{PIN_ENV} is set without {BINARY_ENV}")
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


def _reject_constant(name):
    raise ValueError(f"non-finite JSON constant {name}")


def _no_repeated_keys(pairs):
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("repeated JSON key")
    return dict(pairs)


def _reply(done) -> dict:
    if done.returncode:
        raise RuntimeError(f"pq-measured-prices-rs exited {done.returncode}: "
                           f"{done.stderr.decode(errors='replace').strip()}")
    try:
        reply = json.loads(done.stdout, parse_constant=_reject_constant, object_pairs_hook=_no_repeated_keys)
    except ValueError as exc:
        raise RuntimeError(f"pq-measured-prices-rs returned malformed JSON: {exc}") from exc
    if not isinstance(reply, dict) or reply.get("schema") != RESULT:
        raise RuntimeError("pq-measured-prices-rs returned a malformed reply")
    if reply.get("status") == "decline":
        if set(reply) != {"schema", "status", "reason"} or not isinstance(reply["reason"], str):
            raise RuntimeError("pq-measured-prices-rs returned a malformed decline reply")
        return reply
    values = reply.get("values")
    if (reply.get("status") != "ok" or set(reply) != {"schema", "status", "values"}
            or not isinstance(values, list) or len(values) != 3
            or not all(type(v) in (int, float) and math.isfinite(v) for v in values)
            or not values[0] <= values[1] <= values[2]):
        raise RuntimeError("pq-measured-prices-rs returned a malformed ok reply")
    return reply


def _exchange(memfd: int, request: dict) -> dict | None:
    """The kernel's reply, or None for a request that is not strict JSON."""
    try:
        wire = json.dumps({"schema": REQUEST, **request}, allow_nan=False).encode()
    except (TypeError, ValueError):
        return None
    done = subprocess.run([sys.executable, "-I", "-S", "-c", _EXEC.format(fd=memfd)], input=wire,
                          capture_output=True, check=False, pass_fds=(memfd,))
    return _reply(done)


def bootstrap(memfd, samples_per_row, *, draws: int, seed: int, offset_ms, multiplicities):
    """``(p2.5, p50, p97.5)`` of the operator-sum bootstrap, or None to run Python.

    ``memfd`` is what :func:`kernel` yielded (None when unconfigured). CPython 3.12 made
    ``sum()`` over floats Neumaier-compensated, and the kernel reproduces that, so earlier
    interpreters take the reference loop. Counts outside 1..2^53-1 are not in the exact subset.
    """
    if (memfd is None or sys.version_info < (3, 12) or type(draws) is not int or type(seed) is not int
            or not (type(offset_ms) is float or (type(offset_ms) is int and abs(offset_ms) < 2**53))
            or not samples_per_row or not all(
                len(samples) and all(type(v) is float for v in samples) for samples in samples_per_row)
            or not (multiplicities is None or (len(multiplicities) == len(samples_per_row) and all(
                type(count) is int and 1 <= count < 2**53 for count in multiplicities)))):
        return None
    key, magnitude = [], abs(seed)
    while magnitude:
        key.append(magnitude & 0xFFFFFFFF)
        magnitude >>= 32
    reply = _exchange(memfd, {
        "op": "bootstrap", "draws": draws, "seed_key": key or [0], "offset_ms": float(offset_ms),
        "indices": [int(0.025 * draws), draws // 2, min(draws - 1, int(0.975 * draws))],
        "rows": [list(samples) for samples in samples_per_row],
        "multiplicities": None if multiplicities is None else list(multiplicities)})
    return tuple(map(float, reply["values"])) if reply and reply["status"] == "ok" else None
