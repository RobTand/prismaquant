"""One stat identity for every file fence (PQ #1531, epic #1295).

A fence records a file's stat identity and later holds the file to it, so
reuse without a re-read is admitted only while the file is the same object
with the same bytes and times. Every fence in the tree reads that identity
here. A site that persists a subset of it projects the subset from this
tuple; it never builds its own from the ``stat_result``.
"""
from __future__ import annotations

import errno
import os
from contextlib import contextmanager
from pathlib import Path
import sys


def durable_package_path(relative: Path) -> bool:
    """Exclude only disposable interpreter bytecode from package identity."""
    return "__pycache__" not in relative.parts and relative.suffix not in {".pyc", ".pyo"}


def _reraise_walk_error(exc: OSError) -> None:
    raise exc


def _production_cache_files(root: Path) -> list[tuple[Path, str]]:
    paths = []
    for directory, dirnames, filenames in os.walk(root, onerror=_reraise_walk_error):
        dirnames[:] = [name for name in dirnames if name != "__pycache__"]
        parent = Path(directory)
        prefix = parent.relative_to(root)
        for name in filenames:
            relative = prefix / name
            path = parent / name
            if durable_package_path(relative) and path.is_file():
                paths.append((path, relative.as_posix()))
    return sorted(paths)


def file_stat_signature(value: os.stat_result) -> tuple[int, int, int, int, int]:
    """``(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)`` of one stat."""
    return (value.st_dev, value.st_ino, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns)


def read_production_cache_index(path, digest_file, *, expected_sha256=None):
    """Read a trusted cache index and verify the bytes of the open file."""
    import pickle

    path = Path(path)
    with path.open("rb") as stream:
        signature = file_stat_signature(os.fstat(stream.fileno()))
        digest = digest_file(stream)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("Production cache index SHA-256 differs from the KL receipt")
        stream.seek(0)
        cache = pickle.load(stream)
        if signature != file_stat_signature(path.stat()):
            raise ValueError("Production cache index changed while it was open")
    return cache, digest


def descriptor_statx(fd, mask):
    """Read Linux struct statx for an open descriptor with AT_EMPTY_PATH."""
    import ctypes

    call = getattr(ctypes.CDLL(None, use_errno=True), "statx", None)
    if call is None:
        raise OSError(errno.ENOSYS, "libc does not provide statx")
    call.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p]
    buf = ctypes.create_string_buffer(256)
    if call(fd, b"", 0x1000, mask, buf) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return buf.raw


def descriptor_mount(fd: int) -> tuple[tuple[int, int], bytes]:
    """Get the superblock device and filesystem type of an open descriptor."""
    statx_mnt_id = 0x1000
    raw = descriptor_statx(fd, statx_mnt_id)
    if not int.from_bytes(raw[:4], sys.byteorder) & statx_mnt_id:
        raise ValueError("statx did not return a mount ID")
    mount = str(int.from_bytes(raw[144:152], sys.byteorder)).encode("ascii")
    for line in Path('/proc/self/mountinfo').read_bytes().splitlines():
        fields, _, filesystem = line.partition(b' - ')
        row = fields.split()
        if row[0] == mount:
            major, minor = row[2].split(b':')
            return (int(major), int(minor)), filesystem.split()[0]
    raise ValueError("native runtime mount ID absent from mountinfo")


@contextmanager
def capture_writer_identity(handle, paths, identities, *, directory_fd):
    """Retain only aliases of the held writer, including a failed partial file."""
    try:
        yield
    finally:
        if identities is not None:
            original = sys.exception()
            try:
                handle.flush()
                identity = file_stat_signature(os.fstat(handle.fileno()))
                for path in paths:
                    try:
                        current = os.stat(Path(path).name, dir_fd=directory_fd, follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if (current.st_dev, current.st_ino) == identity[:2]:
                        identities[str(path)] = identity
            except BaseException as error:
                if original is None:
                    raise
                original.add_note('writer ownership capture also failed: ' + repr(error))


class WriterIdentities(dict):
    """Aliases retained by a publisher that owns the open writer descriptors."""

    def capture(self, handle, paths, *, directory_fd):
        return capture_writer_identity(handle, paths, self, directory_fd=directory_fd)

    def retain(self, path, handle):
        self[str(path)] = file_stat_signature(os.fstat(handle.fileno()))
