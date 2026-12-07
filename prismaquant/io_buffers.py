"""Descriptor IO primitives: sealed buffers, bounded copies and no-follow directories."""
from __future__ import annotations

from collections import deque
from contextlib import ExitStack, contextmanager
from itertools import compress
import ctypes
import fcntl
import io
import mmap
import os
from pathlib import Path
import shutil
import weakref

from . import io_rs
from .digests import bytes_sha256hex

# The memfd seal numbers are Linux UAPI and ABI-fixed since kernel 3.11
# (uapi/asm-generic/fcntl.h, uapi/linux/memfd.h). CPython defines the
# ``fcntl`` names only when its build headers had them, so a portable
# interpreter built against pre-glibc-2.27 headers lacks them and the module
# must not read them at import (PB be3dd1332259: the capture qualification set
# failed collection there with ``AttributeError: module 'fcntl' has no
# attribute 'F_SEAL_SEAL'``). The kernel stays the authority: the seal is
# attempted through fcntl and read back with ``F_GET_SEALS`` (tests/
# test_io_engine.py::test_seal_constants_resolve_without_cpython_build_time_names).
_F_ADD_SEALS = getattr(fcntl, "F_ADD_SEALS", 1033)
_F_GET_SEALS = getattr(fcntl, "F_GET_SEALS", 1034)
_SEALS = (
    getattr(fcntl, "F_SEAL_SEAL", 0x0001)
    | getattr(fcntl, "F_SEAL_SHRINK", 0x0002)
    | getattr(fcntl, "F_SEAL_GROW", 0x0004)
    | getattr(fcntl, "F_SEAL_WRITE", 0x0008)
)
_MFD_CLOEXEC = getattr(os, "MFD_CLOEXEC", 0x0001)
_MFD_ALLOW_SEALING = getattr(os, "MFD_ALLOW_SEALING", 0x0002)

#: The runtime libc's ``memfd_create``, bound once with explicit ctypes
#: signatures (D5 review of b601b76b9b5: rebuilding the ``CDLL`` handle per
#: call re-dlopened and re-resolved on every sealed buffer). ``None`` until
#: the first portable call needs it.
_LIBC_MEMFD_CREATE = None


def _memfd_call():
    """The call that creates one anon_inode memfd: ``(name: bytes, flags) -> fd``.

    ``os.memfd_create`` exists only in interpreters whose build headers had
    the syscall; a portable build (pq-cpu312, PB ded8698fa4d6) lacks it and
    every stream read died on the missing attribute. The runtime libc on the
    same box still wraps the syscall (glibc 2.27+, musl 1.1.20+), so fall
    through to it; that call returns -1 and sets ``errno`` on failure. The MFD
    flag numbers are Linux UAPI, ABI-fixed.
    """
    global _LIBC_MEMFD_CREATE
    if hasattr(os, "memfd_create"):
        return os.memfd_create
    if _LIBC_MEMFD_CREATE is None:
        libc = ctypes.CDLL(None, use_errno=True)
        try:
            call = libc.memfd_create
        except AttributeError:
            raise OSError("this runtime libc exposes no memfd_create; sealed io buffers cannot be made here") from None
        call.argtypes = (ctypes.c_char_p, ctypes.c_int)
        call.restype = ctypes.c_int
        _LIBC_MEMFD_CREATE = call
    return _LIBC_MEMFD_CREATE


def _create_memfd(name: str, flags: int) -> int:
    """One sealing-capable memfd this process owns, as the value of the call that makes it.

    No line runs between creating the descriptor and returning it, so a caller
    can own it first (:func:`open_owned`). The libc fallback returns -1 with
    ``errno`` set instead of raising; callers check ``< 0`` once they own it.
    """
    return _memfd_call()(os.fsencode(name), flags)


def open_owned(stack: ExitStack, opener, *args, gate=(1,), **kwargs) -> int:
    """Acquire a descriptor that ``stack`` already owns.

    The close is registered before ``opener`` runs, and the descriptor joins
    the list that close reads on the line that acquires it, so an interrupt at
    any line leaves it unopened or owned, and it is closed once. The close runs
    only C code (a negative result, a libc failure, is skipped), so no Python
    line inside the cleanup can be interrupted. ``gate`` is a list whose first
    item says whether the stack still owns the descriptor: ``[1, 0]`` reversed
    to ``[0, 1]`` hands it to a new owner (see :func:`_file_owning`).
    """
    held: list[int] = []
    stack.callback(deque, map(os.close, filter((0).__le__, compress(held, gate))), 0)
    held.append(opener(*args, **kwargs))
    return held[0]


def _file_owning(fd: int, gate: list[int], mode: str) -> io.FileIO:
    """Hand ``fd`` from its stack (``gate``) to a C file on one line.

    The gate flips, then ``io.FileIO`` takes the descriptor, with no line
    between. The file closes it in one C call that clears its number before
    ``close(2)``, so a close retried after an interrupt never closes twice. If
    the file is not made because of any ``Exception`` (``OSError``,
    ``MemoryError``, ...), the gate flips back and the stack closes the
    descriptor; a ``BaseException`` such as ``KeyboardInterrupt`` propagates
    without flipping it back.
    """
    try:
        return None if gate.reverse() else io.FileIO(fd, mode)
    except Exception:
        gate.reverse()
        raise


def kernel_seal_bits(fd: int) -> int:
    """The kernel's actual seal bits on an open memfd (``F_GET_SEALS``)."""
    return fcntl.fcntl(fd, _F_GET_SEALS)


_libc = ctypes.CDLL(None, use_errno=True)
_mmap = _libc.mmap
_mmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                  ctypes.c_int, ctypes.c_long)
_mmap.restype = ctypes.c_void_p
_munmap = _libc.munmap
_munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
_munmap.restype = ctypes.c_int


def private_file_view(fd: int, size: int) -> memoryview:
    """Map a file privately. The last buffer alias releases the pages without a descriptor."""
    if size <= 0:
        raise ValueError("private mapping needs a positive size")
    st_size = os.fstat(fd).st_size
    if size > st_size:
        raise ValueError(f"private mapping size {size} exceeds file size {st_size}")
    addr = _mmap(None, size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE, fd, 0)
    if addr in (None, 0, ctypes.c_void_p(-1).value):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    try:
        buf = (ctypes.c_ubyte * size).from_address(addr)
        view = memoryview(buf).cast("B")
        finalizer = weakref.finalize(buf, _munmap, addr, size)
    except BaseException:
        _munmap(addr, size)
        raise
    finalizer.atexit = False  # A live tensor can still use its pages during shutdown.
    return view


class MemoryViewReader(io.RawIOBase):
    """Read-only access to one private buffer, with no full-copy fallback."""
    def __init__(self, buffer, *, max_copy_bytes):
        self._view = memoryview(buffer).toreadonly()
        self._position = 0
        self._max_copy_bytes = max_copy_bytes

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        self._checkClosed()
        return self._position

    def seek(self, offset, whence=0):
        self._checkClosed()
        if whence not in (0, 1, 2):
            raise ValueError('invalid verified-buffer seek origin')
        position = offset + (0 if whence == 0 else self._position if whence == 1 else len(self._view))
        if position < 0:
            raise ValueError('negative verified-buffer seek')
        self._position = position
        return position

    def read(self, size=-1):
        self._checkClosed()
        available = max(0, len(self._view) - self._position)
        size = available if size is None or size < 0 else min(size, available)
        if size > self._max_copy_bytes:
            raise RuntimeError('verified-buffer copying read exceeds scratch budget; readinto required')
        result = bytes(self._view[self._position:self._position+size])
        self._position += size
        return result

    def readinto(self, target):
        self._checkClosed()
        output = memoryview(target).cast('B')
        try:
            size = min(len(output), max(0, len(self._view)-self._position))
            output[:size] = self._view[self._position:self._position+size]
            self._position += size
            return size
        finally:
            output.release()

    def close(self):
        if not self.closed:
            self._view.release()
            self._view = None
        super().close()


def _require_kernel_seals(fd):
    if kernel_seal_bits(fd) & _SEALS != _SEALS:
        raise RuntimeError("original material lacks required kernel seals")


@contextmanager
def sealed_executable(name, source):
    """Yield a sealed Linux executable descriptor, positioned for identity verification."""
    flags = _MFD_CLOEXEC | _MFD_ALLOW_SEALING | getattr(os, "MFD_EXEC", 0)
    stack, gate, raw = ExitStack(), [1, 0], None  # gate[0]: the stack, not the file, owns the memfd
    try:
        fd = open_owned(stack, _create_memfd, name, flags, gate=gate)
        if fd < 0:
            raise OSError(ctypes.get_errno(), f"memfd_create({name!r}) failed")
        raw = _file_owning(fd, gate, "r+")
        program = io.BufferedRandom(raw)
        shutil.copyfileobj(source, program)
        program.flush()
        fcntl.fcntl(program.fileno(), _F_ADD_SEALS, _SEALS)
        _require_kernel_seals(program.fileno())
        program.seek(0)
        yield program
    finally:  # not `with`: see SealedBuffer.__init__
        stack.close()
        if raw is not None:
            raw.close()


class SealedBuffer:
    """One file's bytes in a memfd this process owns, sealed once hashed.

    A stream holds what it reads ahead, so those bytes must leave the
    process's committed memory the moment the stream or its consumer drops
    them: the stream's depth is a live reading of that memory, and its
    reclaim frees bytes so a check can pass. A tensor that ``torch.load``
    allocates does not do that on this platform. Torch 2.11 on aarch64 bundles
    mimalloc in ``libc10``, which keeps freed CPU pages: freeing 3.84 GB of
    ``torch.empty`` tensors left 3.85 GB in RssAnon, where the same bytes in a
    ``bytearray`` were returned (PQ #1291, PrismaBuild probe on a GB10).
    Decoded tensors held ahead then pinned the row's committed memory: an
    eviction of 1.95 GB did not move the guard's reading, and the row was
    refused.

    So a stream's read lands in a memfd: its pages are shared memory charged
    to the reading cgroup (``committed_cgroup_bytes`` counts ``shmem``), and
    they are freed when the last descriptor and mapping go. The bytes are
    hashed on the one pass that reads them, then the memfd is sealed against
    every write, so the bytes a decoder sees are the bytes the digest names.
    The decoder maps the descriptor privately. The decoded tensor owns its
    mapping until the last storage alias is released.
    """

    __slots__ = ("size", "_file", "_map", "_digest")

    def __init__(self, size: int):
        self.size = int(size)
        self._map = self._file = self._digest = None
        # Not `with`: CPython 3.12 emits a line event on a `with` exit outside
        # its handler, so an interrupt there would skip the close. Once the file
        # owns the memfd the stack's close is gated off.
        stack, gate = ExitStack(), [1, 0]
        try:
            fd = open_owned(stack, _create_memfd, "pq-io", _MFD_CLOEXEC | _MFD_ALLOW_SEALING, gate=gate)
            if fd < 0:  # the libc call's failure; os.memfd_create raises instead
                raise OSError(ctypes.get_errno(), "memfd_create('pq-io') failed")
            os.ftruncate(fd, self.size)
            if self.size:
                self._map = mmap.mmap(
                    fd, self.size,
                    flags=mmap.MAP_SHARED | getattr(mmap, "MAP_POPULATE", 0))
            self._file = _file_owning(fd, gate, "r")
        finally:
            stack.close()

    @property
    def _fd(self) -> int | None:
        """The open descriptor, or ``None`` once closed."""
        return None if self._file is None or self._file.closed else self._file.fileno()

    def fill_bytes(self, payload: bytes) -> None:
        """Fill owned writable pages from an already-delivered exact byte payload."""
        if not isinstance(payload, bytes) or len(payload) != self.size:
            raise ValueError("sealed io payload must be bytes of the declared size")
        target = self._map
        if self._fd is None or (self.size and target is None):
            raise RuntimeError("sealed io buffer is not writable")
        self._digest = None
        if target is not None:
            target[:] = payload

    def fill(self, fd: int, *, source_offset: int = 0, require_eof: bool = True) -> bool:
        """Read ``fd`` from offset 0 into the buffer; whether it held exactly ``size`` bytes.

        With ``pq-io-rs`` configured the read hashes on the same pass, and
        :meth:`seal` reuses that digest instead of reading the bytes again.
        """
        self._digest = None  # a failed refill must not leave an earlier fill's digest for seal()
        if self.size and io_rs.library() is not None:
            self._digest = io_rs.read_hash_into_buffer(fd, source_offset, self._map, require_eof)
            return self._digest is not None
        offset = 0
        if self.size:
            view = memoryview(self._map)
            try:
                while offset < self.size:
                    got = os.preadv(fd, [view[offset:]], source_offset + offset)
                    if got <= 0:
                        break
                    offset += got
            finally:
                view.release()
        return offset == self.size and (not require_eof or os.pread(fd, 1, source_offset + self.size) == b"")

    def seal(self) -> str:
        """Hash the bytes read, drop the writable mapping and seal; the SHA-256 hex."""
        digest = self._digest
        if self._map is None:
            digest = bytes_sha256hex(b"")
        else:
            if digest is None:
                view = memoryview(self._map)
                try:
                    digest = bytes_sha256hex(view)
                finally:
                    view.release()
            self._map.close()
            self._map = None
        fcntl.fcntl(self._fd, _F_ADD_SEALS, _SEALS)
        return digest

    def require_sealed(self) -> None:
        """Require actual kernel write/grow/shrink/seal protection, not a flag."""
        if self._fd is None:
            raise RuntimeError("sealed io buffer is closed")
        _require_kernel_seals(self._fd)

    def dup_sealed_fd(self) -> int:
        """Return a close-on-exec duplicate; the caller owns it from the return.

        The seals belong to the file, so they are checked on this buffer's
        descriptor before the duplicate exists, and the duplicate is the value
        of the last call: register its close first (:func:`open_owned`).
        """
        fd = self._fd
        if fd is None:
            raise RuntimeError("sealed io buffer is closed")
        _require_kernel_seals(fd)
        return fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 0)

    @contextmanager
    def readonly(self):
        """A read-only, seekable view of the bytes (an ``mmap``), without a copy."""
        if self._fd is None:
            raise RuntimeError("sealed io buffer is closed")
        if not self.size:
            yield io.BytesIO(b"")
            return
        # Before Linux 6.7, F_SEAL_WRITE rejects shared mappings of an O_RDWR
        # memfd even with PROT_READ. Private reads still use the memfd's pages;
        # without writes, they never trigger copy-on-write.
        view = mmap.mmap(self._fd, self.size, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ)
        try:
            yield view
        finally:
            view.close()

    def __bytes__(self) -> bytes:
        with self.readonly() as view:
            return view.read()

    def __len__(self) -> int:
        return self.size

    def close(self) -> None:
        """Drop this buffer's descriptor; a decoder's mapping keeps the pages it maps."""
        if self._map is not None:
            self._map.close()
            self._map = None
        if self._file is not None:
            self._file.close()  # one C call clears the number, then closes; a retry does nothing




def copy_extent(source_fd, destination_fd, source_offset, length, *, chunk_bytes=8 << 20):
    """Offline bounded copy on the caller thread, hashing the bytes written."""
    from .digests import chunks_sha256hex
    if type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise ValueError('copy chunk size must be a positive integer')
    if io_rs.library() is not None:
        return io_rs.copy_hash(source_fd, destination_fd, source_offset, length)

    def copied_chunks():
        copied = 0
        while copied < length:
            raw = os.pread(source_fd, min(chunk_bytes, length - copied), source_offset + copied)
            if not raw:
                raise RuntimeError('source extent truncated while copying')
            view = memoryview(raw)
            try:
                written = 0
                while written < len(view):
                    moved = os.write(destination_fd, view[written:])
                    if moved <= 0:
                        raise RuntimeError('object publication short write')
                    written += moved
            finally:
                view.release()
            copied += len(raw)
            yield raw

    return chunks_sha256hex(copied_chunks())



def rename_new_at(directory_fd: int, source: str, target: str) -> None:
    """Rename within one directory and refuse an existing target."""
    rename_noreplace = 1
    if _libc.renameat2(directory_fd, os.fsencode(source), directory_fd, os.fsencode(target), rename_noreplace):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), target)


def open_nofollow_directory(filename, *, create=False, identity=None, check=None):
    """Hold a canonical directory without following any symlink component."""
    filename = os.fspath(filename)
    if not isinstance(filename, str) or not filename.startswith('/') or '\0' in filename or os.path.normpath(filename) != filename:
        raise ValueError('path must be normalized and absolute')
    directory = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
    try:
        if check is not None:
            check(directory)
        for part in Path(filename).parts[1:]:
            if create:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=directory)
                except FileExistsError:
                    pass
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            # Own the child before closing its parent: a failed close then
            # releases the child once and never closes the parent twice.
            parent, directory = directory, child
            os.close(parent)
            if check is not None:
                check(directory)
        if identity is not None:
            current = os.fstat(directory)
            if (current.st_dev, current.st_ino) != tuple(identity):
                raise ValueError('writer directory identity changed')
        return directory
    except BaseException:
        os.close(directory)
        raise


def rust_manifest_crate_pin(crate: str) -> tuple[str, str] | None:
    """Return (path, sha256) for crate from checked-in rust_bins_manifests.json if present on host."""
    import json
    from pathlib import Path
    import platform

    manifests = Path(__file__).resolve().with_name("rust_bins_manifests.json")
    if not manifests.is_file():
        return None
    try:
        doc = json.loads(manifests.read_text(encoding="utf-8"))
        entry = doc["architectures"][platform.machine()]["crates"][crate]
        art_path, sha = entry["path"], entry["sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(art_path, str) or not isinstance(sha, str) or not Path(art_path).parent.is_dir():
        return None
    return art_path, sha
