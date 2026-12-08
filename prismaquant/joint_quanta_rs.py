"""Optional native kernels for ``tessera_campaign_table`` (PQ #5661).

``PQ_JOINT_QUANTA_RS`` names an absolute, normalized path to
``libpq_joint_quanta_rs.so`` (built from ``rust/crates/pq-joint-quanta-rs``) and
``PQ_JOINT_QUANTA_RS_SHA256`` pins its bytes; the two are set together.
``PQ_JOINT_QUANTA_RS_MODE`` is ``python`` (reference only), ``auto`` (the default when
the library is configured) or ``rust``.

The configuration is parsed and its syntax checked before any input is looked at, in
every mode: an unknown mode, one variable without the other, a path that is relative,
empty, padded, holds a NUL byte or is unnormalized (``//``, ``.``, ``..``, a trailing
``/``), and a malformed pin all raise. ``python`` checks nothing more and never opens
the file, so it works with no library built. ``auto`` and ``rust`` load the library on
the first call that names a ``(path, pin)`` pair, under a lock: the path is walked
through directory descriptors without following a symlink, the leaf must be a regular
file, the bytes are hashed once against the pin, written into a sealed ``memfd`` and
loaded from ``/proc/self/fd/<memfd>``, which stays open for as long as the mapping lives (glibc names
a loaded object by that path, so a reused number would hand back the wrong library). A symlink, a non-regular file, a digest
mismatch, a library that will not load or another ABI raises there. The loaded handle
is cached under ``(path, pin)`` for the life of the process (append-only, never
closed), so every later call with the same pair reads no disk; a different path or pin
misses the cache and is verified in full.

A loaded engine answers or declines. In ``auto`` a decline (input outside what the
engine proves it answers identically) returns ``None``/``False`` and the caller's
Python reference runs, raising its own refusals. In ``rust`` a decline raises. A fault
code or a malformed reply raises in both modes: a configured engine never falls back
in silence.

Imports only the standard library and ``digests`` (itself stdlib-only): a leaf of the
import graph.
"""
from __future__ import annotations

from collections import deque
from contextlib import ExitStack
import ctypes
import fcntl
from itertools import compress
from operator import itemgetter
import math
import os
import stat
import sys
import threading
from array import array

from .digests import bytes_sha256hex
from .rust_engines import locate_engine

ENGINE = "PQ_JOINT_QUANTA_RS"
PIN = f"{ENGINE}_SHA256"
MODE = f"{ENGINE}_MODE"
_MODES = ("auto", "rust", "python")
_ABI_VERSION = 2
_MAX_BYTES = 256 << 20
_OK, _DECLINED = 0, 1
_HEX = frozenset("0123456789abcdef")
_F_ADD_SEALS = 1033  # F_LINUX_SPECIFIC_BASE + 9: fcntl.h's F_ADD_SEALS, absent from the fcntl module
_SEALS = 1 | 2 | 4 | 8  # F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_libraries: dict = {}
_JQ_SEALED: list = []  # one ``(memfd list, state)`` slot per load; ``state[1]`` set means the memfd is reserved
_parsed: dict = {}
_lock = threading.Lock()


def _jq_address(buffer: array) -> int:
    return buffer.buffer_info()[0]


def _jq_configuration():
    """``None`` for the Python reference, else ``(mode, path, pin)``. Raises on any bad setting."""
    mode = os.environ.get(MODE)
    if mode is not None and mode not in _MODES:
        raise RuntimeError(f"{MODE} must be one of {', '.join(_MODES)}")
    unset = mode == "python" and ENGINE not in os.environ and PIN not in os.environ
    raw = (mode, *((None, None) if unset else locate_engine("pq-joint-quanta-rs")))
    if raw in _parsed:
        return _parsed[raw]
    path, pin = raw[1:]
    if unset:
        result = None
    elif path is None or pin is None:
        raise RuntimeError(f"{ENGINE} and {PIN} must be set together")
    else:
        parts = path.split("/")
        if (not path.startswith("/") or path != path.strip() or "\0" in path
                or any(part in ("", ".", "..") for part in parts[1:]) or len(parts) < 2):
            raise RuntimeError(f"{ENGINE} must be an absolute normalized path to the library")
        if len(pin) != 64 or not _HEX.issuperset(pin):
            raise RuntimeError(f"{PIN} must be 64 lowercase hex digits")
        result = None if mode == "python" else (mode or "auto", path, pin)
    _parsed[raw] = result
    return result


def _jq_open_owned(stack: ExitStack, opener, *args, **kwargs) -> int:
    """Run ``opener`` (an ``open``-like call) with its result owned by ``stack`` from the same statement.

    The close callback is registered before the call and reads ``held`` when it runs, so no Python
    line sits between the syscall and ownership; a negative result (a failed libc call) is skipped.
    """
    held: list = []
    stack.callback(deque, map(os.close, filter((0).__le__, held)), 0)
    held.append(opener(*args, **kwargs))
    return held[0]


def _jq_read_library(path: str, pin: str) -> bytes:
    """The bytes at ``path``, reached without following a symlink, if they hash to ``pin``.

    The stack is closed by two nested ``finally`` blocks, not a ``with``: CPython runs a line event
    before ``__exit__``, and an interrupt there would skip every close. ``close`` is idempotent, so the
    outer block covers an interrupt that lands in the inner one.
    """
    names = path.split("/")[1:]
    stack = ExitStack()
    try:
        try:
            descriptor = _jq_open_owned(stack, os.open, "/", _DIRECTORY)
            for name in names[:-1]:
                descriptor = _jq_open_owned(stack, os.open, name, _DIRECTORY, dir_fd=descriptor)
            descriptor = _jq_open_owned(stack, os.open, names[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                                        | os.O_CLOEXEC, dir_fd=descriptor)
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise RuntimeError(f"{ENGINE} is not a regular file")
            chunks, size = [], 0
            while chunk := os.read(descriptor, 1 << 20):
                chunks.append(chunk)
                size += len(chunk)
                if size > _MAX_BYTES:
                    raise RuntimeError(f"{ENGINE} is larger than {_MAX_BYTES} bytes")
        finally:
            stack.close()
    finally:
        stack.close()
    blob = b"".join(chunks)
    if bytes_sha256hex(blob) != pin:
        raise RuntimeError(f"{ENGINE} does not match {PIN}")
    return blob


def _jq_memfd_creator():
    """``(callable, args)`` creating a sealable anonymous file: ``os.memfd_create``, else libc's."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create, ("pq-joint-quanta-rs", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.memfd_create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    libc.memfd_create.restype = ctypes.c_int
    return libc.memfd_create, (b"pq-joint-quanta-rs", 1 | 2)  # MFD_CLOEXEC | MFD_ALLOW_SEALING


def _jq_dlclose(lib: ctypes.CDLL) -> int:
    """``dlclose`` of the handle: 0 when the object was released."""
    libc = ctypes.CDLL(None)
    libc.dlclose.argtypes = [ctypes.c_void_p]
    libc.dlclose.restype = ctypes.c_int
    return libc.dlclose(lib._handle)


def _jq_check_library(lib: ctypes.CDLL) -> None:
    try:
        lib.pq_abi_version.restype = ctypes.c_uint32
        if lib.pq_abi_version() != _ABI_VERSION:
            raise RuntimeError(f"{ENGINE} reports ABI {lib.pq_abi_version()}, not {_ABI_VERSION}")
        pointer, size = ctypes.c_void_p, ctypes.c_size_t
        lib.pq_draw.restype = ctypes.c_int32
        lib.pq_draw.argtypes = [pointer, size, size, pointer, size, pointer, pointer, pointer, pointer, pointer]
    except AttributeError as exc:
        raise RuntimeError(f"{ENGINE} lacks an expected export: {exc}") from exc


def _jq_sealed_fds() -> tuple:
    """The memfds reserved for libraries that are, or may be, mapped: they stay open for the process."""
    return tuple(fd for memfd, state in _JQ_SEALED if state[1] for fd in memfd)


def _jq_settle(state: list, lib: list, ok: list) -> None:
    """The first exit step of a load: take ownership of the memfd back, once nothing is mapped.

    Not a ``try``/``except``: a trace-raised interrupt on the first line of a nested ``try`` can skip
    every enclosing handler, so the region holds no nested ``try`` and this runs as a stack callback.
    Skipped, or interrupted, it leaves ``state`` as it is, which is the safe direction.
    """
    ok or state[1] and (not lib and isinstance(sys.exc_info()[1], OSError) and state.reverse()
                        or lib and _jq_dlclose(lib[0]) == 0 and state.reverse())


def _jq_load_library(path: str, pin: str) -> ctypes.CDLL:
    """Verify, seal and load the library. Its memfd stays open for as long as the mapping lives.

    glibc names a loaded object by its path, ``/proc/self/fd/<n>``; closing the memfd while the object
    is mapped would let a later load reuse ``n`` and be handed this object instead of its own. The
    memfd's fate is one list, ``state = [close on exit, reserved]``, and its slot ``(memfd, state)``
    joins ``_JQ_SEALED`` before the memfd exists. A close callback registered then reads it lazily.
    ``state.reverse()`` is a single C call that runs just before ``dlopen``: from that instant the
    slot reads as reserved, with no callback and no ``contextlib`` frame needed to record it, so an
    interrupt at any later point, inside ``CDLL`` after the object is mapped or inside
    ``ExitStack.__exit__`` included, leaves the memfd open and reserved. ``_jq_settle`` reverses it
    again, in the same statement, only once ``dlclose`` has returned 0 or ``dlopen`` itself failed
    with an ``OSError``; then the memfd is closed and the slot reads as released. The worst an
    interrupt can do is leave an unmapped memfd open; it can never leave a mapped object without its
    memfd. Released slots are pruned by the next load.
    """
    try:
        blob = _jq_read_library(path, pin)
        creator, arguments = _jq_memfd_creator()
        _JQ_SEALED[:] = compress(_JQ_SEALED, map(itemgetter(1), map(itemgetter(1), _JQ_SEALED)))  # keep reserved
        memfd, lib, ok, state, outer = [], [], [], [1, 0], ExitStack()
        _JQ_SEALED.append((memfd, state))
        try:
            try:
                outer.callback(deque, map(os.close, filter((0).__le__, compress(memfd, state))), 0)
                outer.callback(_jq_settle, state, lib, ok)
                memfd.append(creator(*arguments))
                if memfd[0] < 0:
                    raise OSError(ctypes.get_errno(), "memfd_create failed")
                with os.fdopen(memfd[0], "wb", closefd=False) as handle:
                    handle.write(blob)
                fcntl.fcntl(memfd[0], _F_ADD_SEALS, _SEALS)
                state.reverse()
                lib.append(ctypes.CDLL(f"/proc/self/fd/{memfd[0]}"))
                _jq_check_library(lib[0])
                ok.append(1)
            finally:
                outer.close()
        finally:
            outer.close()
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"{ENGINE} cannot be loaded: {exc}") from exc
    return lib[0]


def _jq_only(values, kind) -> bool:
    """Every value is exactly ``kind``: compared by identity, so no metaclass can answer for a subclass."""
    return {*map(id, map(type, values))} <= {id(kind)}


def _jq_exactly(values, kind) -> bool:
    return (type(values) is list or type(values) is tuple) and _jq_only(values, kind)


class _Native:
    def __init__(self, lib: ctypes.CDLL, strict: bool = False):
        self._lib, self._strict = lib, strict

    def _decline(self, name: str):
        if self._strict:
            raise RuntimeError(f"{ENGINE} declined {name}: unsupported input in rust mode")

    def _answered(self, name: str, code: int) -> bool:
        if code == _OK:
            return True
        if code != _DECLINED:
            raise RuntimeError(f"{ENGINE} {name} faulted (code {code})")
        self._decline(name)
        return False

    def exact_draw_inputs(self, weights, n, seed, stack) -> bool:
        """True when every input the reference would convert, sort or format is an exact built-in.

        Checked on the caller's own values before any conversion, because a subclass can
        answer differently each time Python reads it.
        """
        exact = (type(weights) is dict and type(n) is int and type(seed) is int and type(stack) is str
                 and _jq_only(weights, str) and _jq_only(weights.values(), float))
        return exact or self._decline("draw inputs") or False

    def draw(self, sizes, want, seed, stack):
        """The PPS draw over non-census ``sizes`` (floats, finite, nonnegative, name order).

        Returns ``(pi, certainty, permutation, start, remaining, drawn)`` -- indices into
        ``sizes`` -- or ``None`` when the engine declines. Only exact ``float``, ``int`` and
        ``str`` values are eligible: a subclass can answer differently each time it is read.
        """
        n = len(sizes) if type(sizes) is list or type(sizes) is tuple else 0
        eligible = (type(want) is int and type(seed) is int and type(stack) is str
                    and 0 < want < n < 1 << 32 and _jq_exactly(sizes, float))
        try:
            prefix = f"{seed}:pps:{stack}:".encode() if eligible else None
        except UnicodeEncodeError:
            prefix = None
        if prefix is None:
            return self._decline("pq_draw")
        given, head = array("d", sizes), array("B", prefix)
        pi, flags = array("d", bytes(8 * n)), array("B", bytes(n))
        order, meta, start = array("I", bytes(4 * n)), array("q", bytes(24)), array("d", bytes(8))
        code = self._lib.pq_draw(_jq_address(given), n, want, _jq_address(head), len(head), _jq_address(pi),
                                 _jq_address(flags), _jq_address(order), _jq_address(meta), _jq_address(start))
        if not self._answered("pq_draw", code):
            return None
        length, remaining, has_start = meta
        certainty = [i for i, flag in enumerate(flags) if flag & 1]
        drawn = [i for i, flag in enumerate(flags) if flag & 2]
        permutation = list(order[:length]) if 0 <= length <= n else None
        frame = {i for i, size in enumerate(given) if size > 0.0}
        sound = (permutation is not None and has_start in (0, 1) and set(flags) <= {0, 2, 3}
                 and remaining == want - len(certainty) >= 0 and remaining != 1 and len(drawn) == want
                 and all(flags[i] & 2 for i in certainty) and has_start == (remaining > 0 and length > 0)
                 and all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in pi)
                 and all(pi[i] == 1.0 for i in certainty) and abs(sum(pi) - want) <= 1e-9
                 and all(pi[i] == 0.0 and not flags[i] for i in range(n) if i not in frame)
                 and len(permutation) == len(set(permutation)) == len(frame) - len(certainty)
                 and all(i in frame and not flags[i] & 1 for i in permutation)
                 and (0.0 <= start[0] < 1.0 if has_start else start[0] == 0.0 and not remaining))
        if not sound:
            raise RuntimeError(f"{ENGINE} pq_draw returned a malformed reply")
        return list(pi), certainty, permutation, (start[0] if has_start else None), remaining, drawn


def joint_quanta_engine() -> _Native | None:
    """The configured engine; ``None`` for the Python reference; raises when misconfigured."""
    configuration = _jq_configuration()
    if configuration is None:
        return None
    mode, path, pin = configuration
    with _lock:  # append-only: a loaded handle is never evicted or closed
        if (path, pin) not in _libraries:
            _libraries[path, pin] = _jq_load_library(path, pin)
        return _Native(_libraries[path, pin], strict=mode == "rust")
