"""ctypes bridge to the ``pq-io-rs`` cdylib (standard library and ``digests`` only).

The library loads by default. :data:`PINS` names, per machine architecture,
the published library and the SHA-256 of its bytes; ``PQ_IO_RS`` and
``PQ_IO_RS_SHA256`` name another build instead. :func:`library` is ``None``,
and every caller runs its Python reference, only where the pinned file does
not exist (a host without the shared mount, such as the cloud CI gate, until
the Bazel build provides the library). A pinned file that is not the pinned
bytes, and an environment configuration that is set but wrong, raise on every
call and never fall back: a silent fallback would leave no way to say which
engine moved the bytes. The bytes that were hashed are the bytes that run, copied into a sealed
memfd and loaded from that descriptor, which stays open for the process.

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
* :func:`check_safetensors_header` applies the strict safetensors rules.
* :class:`SpillRing` queues reads and writes on caller buffers, with
  ``O_DIRECT`` where the file system takes it (Python reference without it).
"""
from __future__ import annotations

from collections import Counter
from itertools import count
import ctypes
import fcntl
import os
import stat
import threading

from .digests import bytes_sha256hex, is_sha256hex

LIB_ENV, SHA_ENV = "PQ_IO_RS", "PQ_IO_RS_SHA256"
ABI_VERSION = 1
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
    "check_header": [_I32, _U64, _U64, _P, _P],
    "ring_new": [_I32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, _U64, _P],
    "ring_submit": [_P, ctypes.c_uint32, _P, _U64, _U64, _P],
    "ring_wait": [_P, _U64],
    "ring_counters": [_P, _P],
    "ring_close": [_P],
}
#: ``os.uname().machine`` -> (library path, SHA-256 of its bytes), built and published by
#: ``rust/crates/pq-io-rs/flux-check.sh``.
PINS = {
    "x86_64": ("/mnt/shared/rust-bins/x86_64/pq-io-rs-74bb2042d860/libpq_io_rs.so",
               "74bb2042d860bf02f082385613ec854b742405e004618a0851adc7309dbd2319"),
}
_cache: dict = {}
_lock = threading.Lock()


class IoRsError(RuntimeError):
    """A configuration fault or an internal library error: never a fallback."""


def _memfd() -> int:
    """A sealable close-on-exec memfd; portable CPython builds lack ``os.memfd_create``, libc has it."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create("pq-io-rs", 0x3)  # MFD_CLOEXEC | MFD_ALLOW_SEALING
    create = ctypes.CDLL(None, use_errno=True).memfd_create
    create.argtypes, create.restype = [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int
    fd = create(b"pq-io-rs", 0x3)
    if fd < 0:
        _raise(ctypes.get_errno(), "memfd_create")
    return fd


def _io_rs_load(path: str, pin: str) -> ctypes.CDLL:
    """Open ``path`` refusing every symlink, hold its bytes to ``pin``, and load them sealed."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    at = os.open("/", flags | os.O_DIRECTORY)
    try:
        *parents, leaf = path[1:].split("/")
        for part in parents:
            at, parent = os.open(part, flags | os.O_DIRECTORY, dir_fd=at), at
            os.close(parent)
        fd = os.open(leaf, flags | os.O_NONBLOCK, dir_fd=at)
    except OSError as exc:
        raise IoRsError(f"cannot open {LIB_ENV} {path!r}: {exc}") from exc
    finally:
        os.close(at)
    with os.fdopen(fd, "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise IoRsError(f"{LIB_ENV} {path!r} is not a regular file")
        data = source.read()
    if bytes_sha256hex(data) != pin:
        raise IoRsError(f"pq-io-rs SHA-256 mismatch for {path}")
    sealed = _memfd()
    view = memoryview(data)
    while view:
        view = view[os.write(sealed, view):]
    fcntl.fcntl(sealed, 1033, 0xF)  # F_ADD_SEALS: SEAL | SHRINK | GROW | WRITE (Linux UAPI)
    try:
        lib = ctypes.CDLL(f"/proc/self/fd/{sealed}")
    except OSError as exc:
        os.close(sealed)
        raise IoRsError(f"cannot load pq-io-rs {path!r}: {exc}") from exc
    lib.pqio_abi_version.restype = ctypes.c_uint32
    if lib.pqio_abi_version() != ABI_VERSION:
        raise IoRsError("pq-io-rs ABI version differs")
    for name, argtypes in _SIGNATURES.items():
        fn = getattr(lib, f"pqio_{name}")
        fn.restype, fn.argtypes = ctypes.c_int32, argtypes
    return lib  # the memfd stays open: the loader caches its name


def _io_rs_pinned() -> tuple[str, str] | None:
    """This architecture's pinned library, or ``None`` where its file does not exist (read once)."""
    with _lock:
        if "pinned" not in _cache:
            pinned = PINS.get(os.uname().machine)
            _cache["pinned"] = pinned if pinned is not None and os.path.lexists(pinned[0]) else None
        return _cache["pinned"]


def library() -> ctypes.CDLL | None:
    """The verified library, or ``None`` where neither the environment nor :data:`PINS` names one."""
    path, pin = os.environ.get(LIB_ENV), os.environ.get(SHA_ENV)
    if path is None and pin is None:
        pinned = _io_rs_pinned()
        if pinned is None:
            return None
        path, pin = pinned
    if path is None:
        raise IoRsError(f"{SHA_ENV} is set without {LIB_ENV}")
    if not is_sha256hex(pin):
        raise IoRsError(f"{LIB_ENV} requires its lowercase SHA-256 in {SHA_ENV}")
    if not path.startswith("/") or path.startswith("//") or os.path.normpath(path) != path:
        raise IoRsError(f"{LIB_ENV} must be a normalized absolute path, not {path!r}")
    with _lock:
        if (path, pin) not in _cache:
            try:
                _cache[path, pin] = _io_rs_load(path, pin)
            except IoRsError as exc:
                _cache[path, pin] = exc
        lib = _cache[path, pin]
    if isinstance(lib, IoRsError):
        raise lib
    return lib


def _raise(code: int, what: str):
    raise OSError(code, f"{os.strerror(code)}: {what}")


def _check(code: int, what: str, allowed=()) -> int:
    """``code`` when 0 or ``allowed``; an OS error raises ``OSError``, anything else ``IoRsError``."""
    if code == 0 or code in allowed:
        calls[what] += 1
        return code
    if code < 0:
        _raise(-code, f"pq-io-rs {what}")
    raise IoRsError(f"pq-io-rs {what} failed with status {code}")


def _digest() -> ctypes.Array:
    return (ctypes.c_ubyte * 32)()


def _u64s(values) -> ctypes.Array:
    return (ctypes.c_uint64 * len(values))(*values)


def buffer_address(buffer) -> tuple[int, int]:
    """``(address, nbytes)`` of a writable contiguous buffer, holding no export after return."""
    view = memoryview(buffer)
    try:
        if view.readonly or not view.c_contiguous:
            raise ValueError("pq-io-rs needs a writable contiguous buffer")
        if not view.nbytes:
            return 0, 0
        anchor = ctypes.c_char.from_buffer(view)
        address = ctypes.addressof(anchor)
        del anchor
        return address, view.nbytes
    finally:
        view.release()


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

    Each op returns a ticket. The caller keeps the buffer alive and
    untouched until :meth:`wait` on that ticket, or :meth:`close`, returns;
    the ring holds a reference to it until then. :meth:`close` drains every
    op before it raises the first failure, by ticket, among ops not waited
    for. ``O_DIRECT`` is used when ``direct`` and the file system and every
    op allow it; ``counters`` reports the fallback. The ring does not verify
    bytes: the reader holds them to the digest it recorded. Without the
    library each op runs at submit, in the calling thread.
    """

    _KEYS = ("direct_ops", "buffered_ops", "direct_fallbacks", "bytes_written", "bytes_read")

    def __init__(self, fd: int, *, workers: int | None = None, depth: int = 2, direct: bool = True,
                 align: int = 4096):
        self._lib, self._fd, self._owners, self._results = library(), fd, {}, {}
        self._tickets, self._counts = count(), dict.fromkeys(self._KEYS, 0)
        if self._lib is not None:
            handle = ctypes.c_void_p()
            _check(self._lib.pqio_ring_new(fd, workers or min(4, len(os.sched_getaffinity(0))), depth,
                                           int(direct), align, ctypes.byref(handle)), "ring_new")
            self._handle = handle

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _submit(self, kind: int, buffer, offset: int, address: int | None, nbytes: int | None) -> int:
        if address is None:
            if isinstance(buffer, bytes) and not kind:
                address, nbytes = ctypes.cast(ctypes.c_char_p(buffer), _P).value, len(buffer)
            else:
                address, nbytes = buffer_address(buffer)
        if self._lib is None:
            return self._run(kind, address, nbytes, offset, buffer)
        ticket = ctypes.c_uint64()
        _check(self._lib.pqio_ring_submit(self._handle, kind, address, nbytes, offset, ctypes.byref(ticket)),
               "ring_submit")
        self._owners[ticket.value] = buffer
        return ticket.value

    def _run(self, kind, address, nbytes, offset, buffer) -> int:
        view = (ctypes.c_char * nbytes).from_address(address) if nbytes else bytearray(0)
        ticket = next(self._tickets)
        try:
            done = 0
            while done < nbytes:
                part = memoryview(view)[done:]
                moved = os.preadv(self._fd, [part], offset + done) if kind else os.pwrite(self._fd, part, offset + done)
                if moved <= 0:
                    raise RuntimeError("spill read truncated" if kind else "spill short write")
                done += moved
            self._counts["buffered_ops"] += 1
            self._counts["bytes_read" if kind else "bytes_written"] += nbytes
            self._results[ticket] = None
        except (OSError, RuntimeError) as exc:
            self._results[ticket] = exc
        return ticket

    def write(self, buffer, offset: int, *, address: int | None = None, nbytes: int | None = None) -> int:
        """Queue a write of ``buffer`` (or ``nbytes`` at ``address``, kept alive by ``buffer``) at ``offset``."""
        return self._submit(0, buffer, offset, address, nbytes)

    def read_into(self, buffer, offset: int, *, address: int | None = None, nbytes: int | None = None) -> int:
        """Queue a read into ``buffer`` (or ``nbytes`` at ``address``) from ``offset``."""
        return self._submit(1, buffer, offset, address, nbytes)

    def wait(self, ticket: int) -> None:
        """Block until ``ticket`` completes; raise its failure."""
        if self._lib is None:
            if ticket not in self._results:
                raise IoRsError(f"spill ticket {ticket} is unknown or already waited for")
            error = self._results.pop(ticket)
            if error is not None:
                raise error
            return
        try:
            code = self._lib.pqio_ring_wait(self._handle, ticket)
        finally:
            self._owners.pop(ticket, None)
        if code in (TRUNCATED, SHORT_WRITE):
            raise RuntimeError("spill read truncated" if code == TRUNCATED else "spill short write")
        _check(code, "ring_wait")

    @property
    def counters(self) -> dict[str, int]:
        if self._lib is None:
            return dict(self._counts)
        out = (ctypes.c_uint64 * 5)()
        _check(self._lib.pqio_ring_counters(self._handle, out), "ring_counters")
        return dict(zip(self._KEYS, out))

    def close(self) -> None:
        """Drain every op, stop the workers and release every buffer; raise the first failure."""
        if self._lib is None:
            errors = [e for e in self._results.values() if e is not None]
            self._results.clear()
            if errors:
                raise errors[0]
            return
        handle, self._handle = getattr(self, "_handle", None), None
        if handle is None:
            return
        try:
            code = self._lib.pqio_ring_close(handle)
        finally:
            self._owners.clear()
        if code in (TRUNCATED, SHORT_WRITE):
            raise RuntimeError("spill read truncated" if code == TRUNCATED else "spill short write")
        _check(code, "ring_close")
