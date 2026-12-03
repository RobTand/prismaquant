"""ctypes bridge to the ``pq-allocator-core-rs`` cdylib (stdlib only; #5660).

``PQ_ALLOCATOR_CORE_ENGINE``: ``python`` never loads the library, ``rust`` requires
it, ``auto`` (default) uses it when ``PQ_ALLOCATOR_CORE_RS_LIB`` is set. The library
is a trusted binary: ``PQ_ALLOCATOR_CORE_RS_SHA256`` pins its bytes, and the bytes
that were hashed are the bytes that run (copied once into a sealed memfd, then
loaded from that descriptor). The configuration is checked on every call before
any input is read, and a bad configuration raises.

A kernel answers only inputs it reproduces exactly; it returns ``DECLINED`` for
every other input, and the caller runs its Python reference, which also words every
error. An internal kernel error or an invalid reply raises: a silent fallback would
leave no way to say which engine produced a number.
"""
from __future__ import annotations

from array import array
import ctypes
import fcntl
import hashlib
import os
import re
import stat

ENGINE_ENV, LIB_ENV, SHA_ENV = "PQ_ALLOCATOR_CORE_ENGINE", "PQ_ALLOCATOR_CORE_RS_LIB", "PQ_ALLOCATOR_CORE_RS_SHA256"
ABI_VERSION = 1
DECLINED = object()
calls = {"dp": 0, "kneedle": 0, "prune": 0}  # kernel answers: proof the engine ran
declines = {"dp": 0, "kneedle": 0, "prune": 0}
# Linux ABI values CPython's fcntl does not export: F_ADD_SEALS; SEAL | SHRINK | GROW | WRITE.
_F_ADD_SEALS, _SEALS = 1033, 0x1 | 0x2 | 0x4 | 0x8
_P, _S = ctypes.c_void_p, ctypes.c_size_t
_SIGNATURES = {"dp": [_S, _S, _P, _S, _P, _P, _P, _P, _P], "kneedle": [_S, _P, _P, _P], "prune": [_S, _P, _P, _P, _P]}
# One library per (path, pin). Its memfd stays open, so no later library can reuse
# the descriptor number and with it the name the dynamic loader caches.
_loaded: dict[tuple[str, str], ctypes.CDLL] = {}


class AllocatorCoreError(RuntimeError):
    """A configuration fault or an internal kernel error: never a fallback."""


def _verified_bytes(path: str, pin: str) -> bytes:
    if not os.path.isabs(path):
        raise AllocatorCoreError(f"{LIB_ENV} must be an absolute path, not {path!r}")
    try:
        # O_NOFOLLOW refuses a symlink; O_NONBLOCK keeps a FIFO from hanging the open.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise AllocatorCoreError(f"cannot open {LIB_ENV} {path!r}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise AllocatorCoreError(f"{LIB_ENV} {path!r} is not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as source:
            data = source.read()
    finally:
        os.close(fd)
    if hashlib.sha256(data).hexdigest() != pin:
        raise AllocatorCoreError(f"pq-allocator-core-rs SHA-256 mismatch for {path}")
    return data


def _memfd() -> int:
    if hasattr(os, "memfd_create"):
        return os.memfd_create("pq-allocator-core-rs", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.memfd_create(b"pq-allocator-core-rs", 0x1 | 0x2)  # MFD_CLOEXEC | MFD_ALLOW_SEALING
    if fd < 0:
        raise OSError(ctypes.get_errno(), "memfd_create failed")
    return fd


def _open_library(path: str, pin: str) -> ctypes.CDLL:
    data = _verified_bytes(path, pin)
    fd = _memfd()
    with os.fdopen(os.dup(fd), "wb") as sink:
        sink.write(data)
    fcntl.fcntl(fd, _F_ADD_SEALS, _SEALS)
    lib = ctypes.CDLL(f"/proc/self/fd/{fd}")
    lib.pqalloc_abi_version.restype = ctypes.c_uint32
    if lib.pqalloc_abi_version() != ABI_VERSION:
        raise AllocatorCoreError("pq-allocator-core-rs ABI version differs")
    for name, argtypes in _SIGNATURES.items():
        fn = getattr(lib, f"pqalloc_{name}")
        fn.restype, fn.argtypes = ctypes.c_int32, argtypes
    return lib


def engine() -> ctypes.CDLL | None:
    """The verified library, or None when the Python reference is selected."""
    mode = os.environ.get(ENGINE_ENV, "auto")
    if mode not in {"auto", "python", "rust"}:
        raise AllocatorCoreError(f"{ENGINE_ENV} must be auto, python or rust, not {mode!r}")
    path, pin = os.environ.get(LIB_ENV), os.environ.get(SHA_ENV)
    if mode == "python":
        return None
    if path is None:
        if pin is not None:
            raise AllocatorCoreError(f"{SHA_ENV} is set without {LIB_ENV}")
        if mode == "rust":
            raise AllocatorCoreError(f"{ENGINE_ENV}=rust requires {LIB_ENV}")
        return None
    if pin is None or not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise AllocatorCoreError(f"{LIB_ENV} requires its lowercase SHA-256 in {SHA_ENV}")
    if (path, pin) not in _loaded:
        _loaded[path, pin] = _open_library(path, pin)
    return _loaded[path, pin]


def _addr(values: array) -> int:
    return values.buffer_info()[0]


def _status(kernel: str, code: int) -> bool:
    """True for an answer, False for a decline; anything else raises."""
    if code == 2:
        declines[kernel] += 1
        return False
    if code not in (0, 1):
        raise AllocatorCoreError(f"pq-allocator-core-rs {kernel} failed with status {code}")
    calls[kernel] += 1
    return True


def dp(lib, n_bins: int, units, fallback: list[int], sizes: list[int]):
    """Chosen candidate index per unit, None (infeasible) or DECLINED.

    ``units`` holds each unit's ``(dbins, gain, idx)`` options; ``sizes`` its menu length.
    """
    if (not 0 < n_bins < 2**62 or not all(b >= 0 for b in fallback)
            or not all(isinstance(g, float) for opts in units for _, g, _ in opts)):
        declines["dp"] += 1
        return DECLINED
    offsets = array("Q", [0])
    for opts in units:
        offsets.append(offsets[-1] + len(opts))
    flat = [o for opts in units for o in opts]
    dbins, gain, idx = array("q", (o[0] for o in flat)), array("d", (o[1] for o in flat)), array("q", (o[2] for o in flat))
    fb, out = array("q", (min(b, n_bins) for b in fallback)), array("q", bytes(8 * len(units)))
    code = lib.pqalloc_dp(len(units), n_bins, _addr(offsets), len(flat), _addr(dbins), _addr(gain), _addr(idx),
                          _addr(fb), _addr(out))
    if not _status("dp", code):
        return DECLINED
    if code == 1:
        return None
    if not all(0 <= i < n for i, n in zip(out, sizes)):
        raise AllocatorCoreError("pq-allocator-core-rs dp returned an index outside a menu")
    return list(out)


def kneedle(lib, x, y):
    """The knee index, or DECLINED for inputs that are not equal-length floats."""
    if len(x) != len(y) or not all(isinstance(v, float) for v in (*x, *y)):
        declines["kneedle"] += 1
        return DECLINED
    xs, ys, out = array("d", x), array("d", y), array("Q", [0])
    if not _status("kneedle", lib.pqalloc_kneedle(len(xs), _addr(xs), _addr(ys), _addr(out))):
        return DECLINED
    if not (out[0] == 0 or out[0] < len(xs)):
        raise AllocatorCoreError("pq-allocator-core-rs kneedle returned an index outside the curve")
    return int(out[0])


def prune(lib, rows):
    """Indices of the rows ``prune_dominated`` keeps, in order, or DECLINED."""
    if not all(type(r[0]) is int and -2**63 <= r[0] < 2**63 and isinstance(r[1], float) for r in rows):
        declines["prune"] += 1
        return DECLINED
    n = len(rows)
    size, cost = array("q", (r[0] for r in rows)), array("d", (r[1] for r in rows))
    out, count = array("Q", bytes(8 * max(n, 1))), array("Q", [0])
    if not _status("prune", lib.pqalloc_prune(n, _addr(size), _addr(cost), _addr(out), _addr(count))):
        return DECLINED
    kept = list(out[:count[0]]) if count[0] <= n else None
    if kept is None or len(set(kept)) != len(kept) or not all(i < n for i in kept):
        raise AllocatorCoreError("pq-allocator-core-rs prune returned an invalid row set")
    return kept
