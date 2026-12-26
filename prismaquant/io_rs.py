"""ctypes bridge to the ``pq-io-rs`` cdylib (standard library and ``digests`` only).

The loader checks the SHA-256 pin and loads the same bytes from a sealed
memfd. An invalid library or configuration always raises an error.

The library takes descriptors the caller opened and fenced, and caller
buffers, and releases the GIL for each call (ctypes does). It never opens a
path, so every no-follow open, stat fence and error text stays in Python.
``calls`` counts each answer per primitive: the proof that the engine ran.

* :func:`read_hash_into` fills a buffer from a descriptor and hashes it on
  the same pass (``SealedBuffer.fill``).
* :func:`copy_hash` copies a byte range and hashes it (``copy_extent``).
* :func:`write_concat` writes a head and source spans to one output and
  returns the digest of all of it (``pact_campaign_package._stable_shard``).
* :func:`hash_files` hashes whole files on a pool of ``workers`` threads,
  by default the process's CPU affinity.
* :func:`pread_batch` reads independent spans into disjoint buffer ranges.
* :func:`check_safetensors_header` applies the strict safetensors rules.
* :class:`SpillRing` queues reads and writes on caller buffers, with
  ``O_DIRECT`` where the file system takes it.
"""
from __future__ import annotations

from array import array
from collections import Counter
import ctypes
from operator import index
import os
import threading

from .digests import is_sha256hex
from .rust_engines import load_sealed_cdylib, locate_engine

LIB_ENV, SHA_ENV = "PQ_IO_RS", "PQ_IO_RS_SHA256"
ABI_VERSION = 2
calls: Counter = Counter()
TRUNCATED, LONGER, SHORT_WRITE = 1, 2, 3
_HEADER_FAULTS = ("too short", "length out of range", "not JSON", "not an object", "metadata not str->str",
                  "entry not an object", "unknown dtype", "invalid shape", "invalid data_offsets",
                  "byte size differs from shape", "tensors do not tile the payload")
_P, _S, _U64, _I32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_int32
_SIGNATURES = {
    "read_hash": [_I32, _U64, _P, _U64, ctypes.c_uint32, _P],
    "copy_hash": [_I32, _I32, _U64, _U64, _P],
    "write_concat": [_I32, _P, _U64, _U64, _P, _P, _P, _P, _P],
    "hash_files": [_U64, _P, _P, ctypes.c_uint32, _P, _P],
    "pread_batch": [_U64, _P, _P, _P, _P, ctypes.c_uint32, _P],
    "check_header": [_I32, _U64, _U64, _P, _P],
    "ring_new": [_I32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, _U64, _P],
    "ring_submit": [_P, ctypes.c_uint32, _P, _U64, _U64, _P],
    "ring_wait": [_P, _U64],
    "ring_counters": [_P, _P],
    "ring_close": [_P],
}
_cache: dict = {}
_lock = threading.Lock()


def _io_rs_after_fork() -> None:
    """A child inherits ``_lock`` in whatever state a parent thread held it; give it a fresh one."""
    global _lock
    _lock = threading.Lock()


os.register_at_fork(after_in_child=_io_rs_after_fork)


class IoRsError(RuntimeError):
    """A configuration fault or an internal library error: never a fallback."""


def library() -> ctypes.CDLL:
    path, pin = locate_engine("pq-io-rs")
    if not is_sha256hex(pin):
        raise IoRsError(f"{LIB_ENV} requires its lowercase SHA-256 in {SHA_ENV}")
    if not path.startswith("/") or path.startswith("//") or os.path.normpath(path) != path:
        raise IoRsError(f"{LIB_ENV} must be a normalized absolute path, not {path!r}")
    key = (path, pin)
    with _lock:
        if key not in _cache:
            try:
                _cache[key] = load_sealed_cdylib("pq-io-rs", path, pin, prefix="pqio_", abi=ABI_VERSION,
                                                 signatures=_SIGNATURES, error=IoRsError)
            except IoRsError as exc:
                _cache[key] = exc
        lib = _cache[key]
    if isinstance(lib, IoRsError):
        raise lib
    return lib


def _raise_io_error(code: int, what: str):
    raise OSError(code, f"{os.strerror(code)}: {what}")


def _check(code: int, what: str, allowed=()) -> int:
    """``code`` when 0 or ``allowed``; an OS error raises ``OSError``, anything else ``IoRsError``."""
    if code == 0 or code in allowed:
        calls[what] += 1
        return code
    if code < 0:
        _raise_io_error(-code, f"pq-io-rs {what}")
    raise IoRsError(f"pq-io-rs {what} failed with status {code}")


def _digest() -> ctypes.Array:
    return (ctypes.c_ubyte * 32)()


def _u64s(values) -> ctypes.Array:
    return (ctypes.c_uint64 * len(values))(*values)


def _io_rs_view(buffer, writable: bool) -> tuple[object, int, int]:
    """``(owner, address, nbytes)`` of a contiguous buffer; ``owner`` holds its export.

    While ``owner`` lives the buffer cannot be resized, closed or unmapped, so
    a native call or a queued op may use ``address``. ``bytes`` (read-only)
    is immutable already and is its own owner.
    """
    if isinstance(buffer, bytes) and not writable:
        return buffer, ctypes.cast(ctypes.c_char_p(buffer), _P).value or 0, len(buffer)
    view = memoryview(buffer)
    if view.readonly or not view.c_contiguous:
        raise ValueError("pq-io-rs needs bytes or a writable contiguous buffer")
    if not view.nbytes:
        return None, 0, 0
    owner = (ctypes.c_char * view.nbytes).from_buffer(view)
    return owner, ctypes.addressof(owner), view.nbytes


def read_hash_into_buffer(fd: int, offset: int, buffer, eof: bool) -> str | None:
    """:func:`read_hash_into` the whole of a writable ``buffer``, holding its export for the call."""
    owner, address, length = _io_rs_view(buffer, True)
    try:
        return read_hash_into(fd, offset, address, length, eof)
    finally:
        del owner


def read_hash_into(fd: int, offset: int, address: int, length: int, eof: bool) -> str | None:
    """Read ``length`` bytes at ``offset`` into ``address`` and hash them; ``None`` if short or longer.

    ``address`` 0 hashes the range without keeping it. ``eof`` requires the
    file to end at ``offset + length``.
    """
    out = _digest()
    code = _check(library().pqio_read_hash(fd, offset, address or None, length, int(eof), out),
                  "read_hash", (TRUNCATED, LONGER))
    return None if code else bytes(out).hex()


def copy_hash(src: int, dst: int, offset: int, length: int) -> str:
    """Copy ``length`` bytes of ``src`` from ``offset`` to ``dst``'s position; their SHA-256."""
    out = _digest()
    code = _check(library().pqio_copy_hash(src, dst, offset, length, out), "copy_hash",
                  (TRUNCATED, SHORT_WRITE))
    if code == TRUNCATED:
        raise RuntimeError("source extent truncated while copying")
    if code == SHORT_WRITE:
        raise RuntimeError("object publication short write")
    return bytes(out).hex()


def write_concat(dst: int, head: bytes, spans) -> tuple[str, int] | None:
    """Write ``head`` then each ``(fd, begin, end)`` span; ``(sha256, bytes)``, or ``None`` if a span is short."""
    spans = list(spans)
    fds = (ctypes.c_int32 * len(spans))(*(fd for fd, _, _ in spans))
    out, total = _digest(), ctypes.c_uint64()
    code = _check(library().pqio_write_concat(
        dst, head, len(head), len(spans), fds, _u64s([b for _, b, _ in spans]),
        _u64s([e for _, _, e in spans]), out, ctypes.byref(total)), "write_concat", (TRUNCATED,))
    return None if code else (bytes(out).hex(), total.value)


def _pread_index(value):
    if isinstance(value, bool):
        raise TypeError("pread_batch needs integers, got bool")
    return index(value)


def pread_span(target, destination: range, offset: int):
    """Plan a batch read for an (fd, buffer index) pair and a byte range."""
    if not isinstance(destination, range):
        raise TypeError("pread_batch needs a destination range")
    if destination.step != 1:
        raise ValueError("pread_batch needs a contiguous destination")
    fd, plane = target
    return _pread_index(fd), _pread_index(offset), _pread_index(plane), destination.start, len(destination)


def pread_batch(buffers, spans, *, workers: int | None = None) -> None:
    """Read (fd, file offset, buffer index, destination offset, length) byte spans.

    Keep descriptors open and buffers exclusive until return. On any error,
    discard the outputs. Other reads can finish before a failure is reported.
    """
    workers = min(16, len(os.sched_getaffinity(0))) if workers is None else _pread_index(workers)
    if not 0 <= workers < 2**32:
        raise ValueError("invalid pread_batch worker count")
    fds, offsets, lengths = array("i"), array("Q"), array("Q")
    addresses = array("Q" if ctypes.sizeof(_P) == 8 else "I")
    owners = [_io_rs_view(buf, True) for buf in buffers]
    try:
        for span in spans:
            fd, offset, plane, start, length = map(_pread_index, span)
            if not (0 <= fd < 2**31 and 0 <= offset < 2**64 and 0 <= plane < len(owners)
                    and start >= 0 and 0 <= length <= owners[plane][2] - start):
                raise ValueError(f"invalid pread_batch span {len(fds)}")
            fds.append(fd)
            offsets.append(offset)
            lengths.append(length)
            addresses.append(owners[plane][1] + start)
        n = len(fds)
        codes = (_I32 * n)()
        _check(library().pqio_pread_batch(
            n, fds.buffer_info()[0], offsets.buffer_info()[0], lengths.buffer_info()[0],
            addresses.buffer_info()[0], workers, codes), "pread_batch")
    finally:
        del owners
    for i, code in enumerate(codes):
        if code == TRUNCATED:
            raise EOFError(f"pread_batch span {i} truncated")
        if code:
            _check(code, f"pread_batch span {i}")


def hash_files(files, workers: int | None = None) -> list[str | BaseException]:
    """SHA-256 of each whole ``(fd, length)`` file, in order; a per-file exception in its place.

    ``workers`` defaults to the process's CPU affinity: the cores this
    process was given, and no more.
    """
    files = list(files)
    workers = workers or len(os.sched_getaffinity(0))
    out = (ctypes.c_ubyte * (32 * len(files)))()
    codes = (ctypes.c_int32 * len(files))()
    fds = (ctypes.c_int32 * len(files))(*(fd for fd, _ in files))
    _check(library().pqio_hash_files(len(files), fds, _u64s([n for _, n in files]), workers, out, codes),
           "hash_files")
    results: list[str | BaseException] = []
    for i, code in enumerate(codes):
        if code == 0:
            results.append(bytes(out[32 * i:32 * i + 32]).hex())
        elif code < 0:
            results.append(OSError(-code, os.strerror(-code)))
        else:
            results.append(RuntimeError("file changed length while hashing" if code in (TRUNCATED, LONGER)
                                        else f"pq-io-rs hash_files failed with status {code}"))
    return results


def check_safetensors_header(fd: int, *, max_bytes: int = 100_000_000) -> tuple[int, int]:
    """``(payload base, tensor count)`` of a header that passes the strict rules; else ``ValueError``."""
    base, tensors = ctypes.c_uint64(), ctypes.c_uint64()
    size = os.fstat(fd).st_size
    code = _check(library().pqio_check_header(fd, size, max_bytes, ctypes.byref(base), ctypes.byref(tensors)),
                  "check_header", range(10, 10 + len(_HEADER_FAULTS)))
    if code:
        raise ValueError(f"safetensors header refused: {_HEADER_FAULTS[code - 10]}")
    return base.value, tensors.value


class SpillRing:
    """Queued reads and writes on caller buffers over one open descriptor.

    Each op returns a ticket. The ring holds the buffer's export until
    :meth:`wait` on that ticket, or :meth:`close`, returns, so the buffer
    cannot be resized or unmapped under a queued op; the caller must not
    write to it meanwhile. :meth:`close` stops new calls, waits for every
    native call in flight on other threads, drains every op, and raises the
    first failure, by ticket, among ops not waited for. ``O_DIRECT`` is used
    when ``direct`` and the file system and every op allow it; ``counters``
    reports the fallback. The ring does not verify bytes: the reader holds
    them to the digest it recorded. A ring is refused in a forked child: its
    workers did not cross the fork.
    """

    _KEYS = ("direct_ops", "buffered_ops", "direct_fallbacks", "bytes_written", "bytes_read")

    def __init__(self, fd: int, *, workers: int | None = None, depth: int = 2, direct: bool = True,
                 align: int = 4096):
        self._lib, self._owners = library(), {}
        self._pid, self._gate, self._inflight, self._handle = os.getpid(), threading.Condition(), 0, None
        self._closing = False
        handle = ctypes.c_void_p()
        _check(self._lib.pqio_ring_new(fd, workers or min(4, len(os.sched_getaffinity(0))), depth,
                                       int(direct), align, ctypes.byref(handle)), "ring_new")
        self._handle = handle

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _same_process(self) -> None:
        """Refuse a forked child before it touches the gate: it may inherit the gate locked."""
        if os.getpid() != self._pid:
            raise IoRsError("a SpillRing is not usable in a forked child")

    def _native(self, name: str, *args) -> int:
        """Call ``pqio_ring_<name>`` on the live handle; :meth:`close` waits for the call to return."""
        self._same_process()
        with self._gate:
            if self._closing or self._handle is None:
                raise IoRsError("spill ring is closed")
            self._inflight += 1
            handle = self._handle
        try:
            return getattr(self._lib, f"pqio_ring_{name}")(handle, *args)
        finally:
            with self._gate:
                self._inflight -= 1
                self._gate.notify_all()

    def _submit(self, kind: int, buffer, offset: int, address: int | None, nbytes: int | None) -> int:
        self._same_process()
        owner = buffer
        if address is None:
            owner, address, nbytes = _io_rs_view(buffer, bool(kind))
        ticket = ctypes.c_uint64()
        _check(self._native("submit", kind, address, nbytes, offset, ctypes.byref(ticket)), "ring_submit")
        self._owners[ticket.value] = owner
        return ticket.value

    def write(self, buffer, offset: int, *, address: int | None = None, nbytes: int | None = None) -> int:
        """Queue a write of ``buffer`` (or ``nbytes`` at ``address``, kept alive by ``buffer``) at ``offset``."""
        return self._submit(0, buffer, offset, address, nbytes)

    def read_into(self, buffer, offset: int, *, address: int | None = None, nbytes: int | None = None) -> int:
        """Queue a read into ``buffer`` (or ``nbytes`` at ``address``) from ``offset``."""
        return self._submit(1, buffer, offset, address, nbytes)

    @staticmethod
    def _raise_op(code: int, what: str) -> None:
        if code in (TRUNCATED, SHORT_WRITE):
            raise RuntimeError("spill read truncated" if code == TRUNCATED else "spill short write")
        _check(code, what)

    def wait(self, ticket: int) -> None:
        """Block until ``ticket`` completes; raise its failure."""
        code = self._native("wait", ticket)
        # Only a wait that ran releases the export; a refused one leaves it to close().
        self._owners.pop(ticket, None)
        self._raise_op(code, "ring_wait")

    @property
    def counters(self) -> dict[str, int]:
        out = (ctypes.c_uint64 * 5)()
        _check(self._native("counters", out), "ring_counters")
        return dict(zip(self._KEYS, out))

    def close(self) -> None:
        """Drain every op, stop the workers and release every buffer; raise the first failure.

        New calls are refused from the first line, but the handle stays live
        until no native call is in flight and ``ring_close`` runs, so a close
        interrupted while it waits can be called again and still frees the ring.
        """
        self._same_process()
        with self._gate:
            if self._handle is None:
                return
            self._closing = True
            while self._inflight:
                self._gate.wait()
            # One statement: the handle is forgotten as the call returns, never freed twice.
            code, self._handle = self._lib.pqio_ring_close(self._handle), None
        self._owners.clear()  # the workers are joined: no op still reads or writes a buffer
        self._raise_op(code, "ring_close")
