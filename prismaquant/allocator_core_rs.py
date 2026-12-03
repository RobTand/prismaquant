"""ctypes bridge to the ``pq-allocator-core-rs`` cdylib (stdlib and ``digests`` only; #5660).

``PQ_ALLOCATOR_CORE_ENGINE``: ``python`` never loads the library, ``rust`` requires
it, ``auto`` (default) uses it when ``PQ_ALLOCATOR_CORE_RS_LIB`` is set. The library
is a trusted binary: ``PQ_ALLOCATOR_CORE_RS_SHA256`` pins its bytes, and the bytes
that were hashed are the bytes that run (copied once into a sealed memfd, then
loaded from that descriptor). The configuration is checked on every call, in every
mode, before any input is read, and a bad configuration raises.

A kernel answers only inputs it reproduces exactly; it returns ``DECLINED`` for
every other input, and the caller runs its Python reference, which also words every
error. An internal kernel error or an invalid reply raises: a silent fallback would
leave no way to say which engine produced a number.
"""
from __future__ import annotations

from array import array
import ctypes
import fcntl
import os
import stat
import threading

from .digests import bytes_sha256hex, is_sha256hex

ENGINE_ENV, LIB_ENV, SHA_ENV = "PQ_ALLOCATOR_CORE_ENGINE", "PQ_ALLOCATOR_CORE_RS_LIB", "PQ_ALLOCATOR_CORE_RS_SHA256"
ABI_VERSION = 2
DECLINED = object()
calls = {"dp": 0}  # kernel answers: proof the engine ran
declines = {"dp": 0}
# Linux ABI values CPython's fcntl does not export: F_ADD_SEALS; SEAL | SHRINK | GROW | WRITE.
_F_ADD_SEALS, _SEALS = 1033, 0x1 | 0x2 | 0x4 | 0x8
_P, _S = ctypes.c_void_p, ctypes.c_size_t
_SIGNATURES = {"dp": [_S, _S, _P, _S, _P, _P, _P, _P, ctypes.c_uint32, _P]}
# numpy floating-point events the kernel reports (lib.rs OVERFLOW, INVALID).
TRAPS = {"over": 1, "invalid": 2}
# One library per (path, pin), loaded once under the lock. Its memfd stays open, so no
# later library can reuse the descriptor number and with it the name the loader caches.
_loaded: dict[tuple[str, str], ctypes.CDLL | AllocatorCoreError] = {}
_load_lock = threading.Lock()


class AllocatorCoreError(RuntimeError):
    """A configuration fault or an internal kernel error: never a fallback."""


def _check_path(path: str) -> None:
    if (not os.path.isabs(path) or path != path.strip() or path.startswith("//")
            or os.path.normpath(path) != path):
        raise AllocatorCoreError(f"{LIB_ENV} must be a normalized absolute path, not {path!r}")


def _open_nofollow(path: str) -> int:
    """Open ``path`` one component at a time, refusing a symlink anywhere in it."""
    *parents, name = path.split("/")[1:]
    fd, leaf = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC), None
    try:
        for part in parents:
            parent, fd = fd, os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
            os.close(parent)
        # O_NONBLOCK keeps a FIFO from hanging the open.
        leaf = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=fd)
    finally:
        try:
            os.close(fd)
        except BaseException:
            if leaf is not None:
                os.close(leaf)
            raise
    return leaf


def _alloc_core_verified_bytes(path: str, pin: str) -> bytes:
    try:
        fd = _open_nofollow(path)
    except OSError as exc:
        raise AllocatorCoreError(f"cannot open {LIB_ENV} {path!r}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise AllocatorCoreError(f"{LIB_ENV} {path!r} is not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as source:
            data = source.read()
    finally:
        os.close(fd)
    if bytes_sha256hex(data) != pin:
        raise AllocatorCoreError(f"pq-allocator-core-rs SHA-256 mismatch for {path}")
    return data


def _alloc_core_memfd() -> int:
    if hasattr(os, "memfd_create"):
        return os.memfd_create("pq-allocator-core-rs", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    create = ctypes.CDLL(None, use_errno=True).memfd_create
    create.argtypes, create.restype = [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int
    fd = create(b"pq-allocator-core-rs", 0x1 | 0x2)  # MFD_CLOEXEC | MFD_ALLOW_SEALING
    if fd < 0:
        raise OSError(ctypes.get_errno(), "memfd_create failed")
    return fd


def _alloc_core_open_library(path: str, pin: str) -> ctypes.CDLL | AllocatorCoreError:
    """The loaded library, or the error that a library loaded under this name gave."""
    data = _alloc_core_verified_bytes(path, pin)
    fd = _alloc_core_memfd()
    try:
        with os.fdopen(fd, "wb", closefd=False) as sink:
            sink.write(data)
        fcntl.fcntl(fd, _F_ADD_SEALS, _SEALS)
        lib = ctypes.CDLL(f"/proc/self/fd/{fd}")
    except BaseException as exc:  # nothing is loaded under this descriptor's name
        os.close(fd)
        if isinstance(exc, OSError):
            raise AllocatorCoreError(f"cannot load pq-allocator-core-rs {path!r}: {exc}") from exc
        raise
    # The loader now holds /proc/self/fd/{fd}, so fd stays open and the error is cached.
    try:
        lib.pqalloc_abi_version.restype = ctypes.c_uint32
        if lib.pqalloc_abi_version() != ABI_VERSION:
            return AllocatorCoreError("pq-allocator-core-rs ABI version differs")
        for name, argtypes in _SIGNATURES.items():
            fn = getattr(lib, f"pqalloc_{name}")
            fn.restype, fn.argtypes = ctypes.c_int32, argtypes
    except AttributeError as exc:
        return AllocatorCoreError(f"pq-allocator-core-rs lacks a symbol: {exc}")
    return lib


def allocator_core_engine() -> ctypes.CDLL | None:
    """The verified library, or None when the Python reference is selected."""
    mode = os.environ.get(ENGINE_ENV, "auto")
    if mode not in {"auto", "python", "rust"}:
        raise AllocatorCoreError(f"{ENGINE_ENV} must be auto, python or rust, not {mode!r}")
    path, pin = os.environ.get(LIB_ENV), os.environ.get(SHA_ENV)
    if path is None and pin is not None:
        raise AllocatorCoreError(f"{SHA_ENV} is set without {LIB_ENV}")
    if path is not None:
        if not is_sha256hex(pin):
            raise AllocatorCoreError(f"{LIB_ENV} requires its lowercase SHA-256 in {SHA_ENV}")
        _check_path(path)
    if mode == "python" or (mode == "auto" and path is None):
        return None
    if path is None:
        raise AllocatorCoreError(f"{ENGINE_ENV}=rust requires {LIB_ENV}")
    with _load_lock:
        if (path, pin) not in _loaded:
            _loaded[path, pin] = _alloc_core_open_library(path, pin)
        lib = _loaded[path, pin]
    if isinstance(lib, AllocatorCoreError):
        raise lib
    return lib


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
