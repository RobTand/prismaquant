"""Observe file operations against fixture-owned paths and descriptors."""
import builtins
import errno
from contextlib import contextmanager
import io
import os
from pathlib import Path
import resource
from unittest.mock import patch


def targets(path, dir_fd, expected):
    if dir_fd is None or os.path.isabs(path):
        return os.path.abspath(path) == os.fspath(expected)
    parent, name = os.path.split(path)
    return (name == expected.name
            and os.path.samestat(os.stat(parent or '.', dir_fd=dir_fd), expected.parent.stat()))


def deny_pool_opens(monkeypatch, paths):
    paths = tuple(map(Path, paths))

    def guard(original):
        def opened(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                for candidate in paths:
                    if targets(os.fsdecode(path), kwargs.get('dir_fd'), candidate):
                        raise AssertionError(f"undeclared pool metadata open: {candidate}")
            return original(path, *args, **kwargs)
        return opened

    for module in (builtins, io, os):
        monkeypatch.setattr(module, 'open', guard(module.open))


@contextmanager
def observe_read_opens(reads):
    """Reconstruct openat paths from the directory descriptors acquired by the call."""
    real_open = os.open
    directories = {}

    def observed(path, flags, mode=0o777, *, dir_fd=None):
        name = Path(os.fsdecode(path))
        if dir_fd is not None and not name.is_absolute():
            name = directories[dir_fd] / name
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        try:
            name = name.resolve()
            if name.is_dir():
                directories[fd] = name
            if flags & os.O_ACCMODE in (os.O_RDONLY, os.O_RDWR):
                reads.append(str(name))
        except BaseException:
            os.close(fd)
            raise
        return fd

    with patch.object(os, 'open', observed):
        yield


def fixture_path(fd, root):
    """Locate this open inode among the test's own files and their ancestors."""
    info = os.fstat(fd)
    for path in (*root.parents, root, *root.rglob('*')):
        try:
            if os.path.samestat(info, path.stat()):
                return path
        except FileNotFoundError:
            continue
    raise AssertionError(f"unidentified descriptor {fd} in fixture {root}")


def open_file_stats():
    """Inspect low-numbered open descriptors, including duplicates of an observed file."""
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    limit = 4096 if soft == resource.RLIM_INFINITY else min(soft, 4096)
    for fd in range(limit):
        try:
            yield os.fstat(fd)
        except OSError as exc:
            if exc.errno != errno.EBADF:
                raise
