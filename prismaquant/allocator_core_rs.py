"""ctypes bridge to the ``pq-allocator-core-rs`` cdylib (stdlib and ``digests`` only; #5660).

An explicit ``PQ_ALLOCATOR_CORE_ENGINE`` requires ``rust`` (#6074). The library
is a trusted binary: ``PQ_ALLOCATOR_CORE_RS_SHA256`` pins its bytes, and the bytes
that were hashed are the bytes that run (copied once into a sealed memfd, then
loaded from that descriptor). The configuration is checked on every call, before
any input is read, and a bad configuration raises.

A kernel answers only inputs it reproduces exactly; it returns ``DECLINED`` for
every other input, and the caller runs its Python reference, which also words every
error. An internal kernel error or an invalid reply raises: a silent fallback would
leave no way to say which engine produced a number.
"""
from __future__ import annotations

from array import array
import ctypes
import os
import threading

from .digests import is_sha256hex
from .rust_engines import load_sealed_cdylib, optional_engine

ENGINE_ENV, LIB_ENV, SHA_ENV = "PQ_ALLOCATOR_CORE_ENGINE", "PQ_ALLOCATOR_CORE_RS_LIB", "PQ_ALLOCATOR_CORE_RS_SHA256"
ABI_VERSION = 2
DECLINED = object()
calls = {"dp": 0}  # kernel answers: proof the engine ran
declines = {"dp": 0}
_P, _S = ctypes.c_void_p, ctypes.c_size_t
_SIGNATURES = {"dp": [_S, _S, _P, _S, _P, _P, _P, _P, ctypes.c_uint32, _P]}
# numpy floating-point events the kernel reports (lib.rs OVERFLOW, INVALID).
TRAPS = {"over": 1, "invalid": 2}
# One library per (path, pin), loaded once under the lock.
_loaded: dict[tuple[str, str], ctypes.CDLL] = {}
_load_lock = threading.Lock()


class AllocatorCoreError(RuntimeError):
    """A configuration fault or an internal kernel error: never a fallback."""


def _check_path(path: str) -> None:
    if (not os.path.isabs(path) or path != path.strip() or path.startswith("//")
            or os.path.normpath(path) != path):
        raise AllocatorCoreError(f"{LIB_ENV} must be a normalized absolute path, not {path!r}")


def allocator_core_engine() -> ctypes.CDLL | None:
    if (mode := os.environ.get(ENGINE_ENV, "rust")) != "rust":
        raise AllocatorCoreError(f"{ENGINE_ENV} must be rust, not {mode!r}")
    engine = optional_engine("pq-allocator-core-rs")
    if engine is None:
        return None
    path, pin = engine
    if not is_sha256hex(pin):
        raise AllocatorCoreError(f"{LIB_ENV} requires its lowercase SHA-256 in {SHA_ENV}")
    _check_path(path)
    with _load_lock:
        if (path, pin) not in _loaded:
            _loaded[path, pin] = load_sealed_cdylib("pq-allocator-core-rs", path, pin, prefix="pqalloc_", abi=ABI_VERSION,
                                                    signatures=_SIGNATURES, error=AllocatorCoreError)
        return _loaded[path, pin]


def _alloc_core_addr(values: array) -> int:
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


def dp(lib, n_bins: int, units, fallback: list[int], sizes: list[int], errstate: dict):
    """Chosen candidate index per unit, None (infeasible) or DECLINED.

    ``units`` holds each unit's ``(dbins, gain, idx)`` options; ``sizes`` its menu length.
    ``errstate`` is ``numpy.geterr()``: the kernel declines on any event numpy would report.
    """
    traps = sum(bit for name, bit in TRAPS.items() if errstate[name] != "ignore")
    if not 0 < n_bins < 2**62 or not all(b >= 0 for b in fallback):
        declines["dp"] += 1
        return DECLINED
    offsets = array("Q", [0])
    for opts in units:
        offsets.append(offsets[-1] + len(opts))
    flat = [o for opts in units for o in opts]
    dbins, gain, idx = array("q", (o[0] for o in flat)), array("d", (o[1] for o in flat)), array("q", (o[2] for o in flat))
    fb, out = array("q", (min(b, n_bins) for b in fallback)), array("q", bytes(8 * len(units)))
    addr = _alloc_core_addr
    code = lib.pqalloc_dp(len(units), n_bins, addr(offsets), len(flat), addr(dbins), addr(gain), addr(idx),
                          addr(fb), traps, addr(out))
    if not _status("dp", code):
        return DECLINED
    if code == 1:
        return None
    if not all(0 <= i < n for i, n in zip(out, sizes)):
        raise AllocatorCoreError("pq-allocator-core-rs dp returned an index outside a menu")
    return list(out)
