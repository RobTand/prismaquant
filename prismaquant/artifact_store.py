"""Publish immutable campaign outputs. Only the controller owns output reservations."""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from operator import attrgetter
import os
from pathlib import Path
from secrets import token_hex
import stat

from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256, file_digest_sha256hex, is_sha256hex


_signature = attrgetter("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")


@contextmanager
def regular_file(path, *, directory=None):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"expected a regular file at {path}")
        yield stream


@dataclass(frozen=True)
class SourceFence:
    signature: tuple[int, int, int, int, int]
    sha256: str

    @classmethod
    def capture(cls, path) -> SourceFence:
        with regular_file(path) as stream:
            return cls.from_stream(path, stream)

    @classmethod
    def from_stream(cls, path, stream, *, directory=None) -> SourceFence:
        """Hash the open file from byte zero. Check both the descriptor and its name."""
        before = _signature(os.fstat(stream.fileno()))
        stream.seek(0)
        fence = cls(before, file_digest_sha256hex(stream))
        fence.check_stat(path, stream, directory=directory)
        return fence

    def check_stat(self, path, stream, *, directory=None):
        if (_signature(os.fstat(stream.fileno())) != self.signature
                or _signature(os.stat(path, dir_fd=directory, follow_symlinks=False)) != self.signature):
            raise ValueError(f"source changed at {path}")


def _stage_artifact(dest, data, byte_count, sha256):
    digest = IncrementalSha256()
    size = 0
    for chunk in (data,) if isinstance(data, bytes) else data:
        if type(chunk) is not bytes:
            raise TypeError("expected byte chunks")
        size += len(chunk)
        if byte_count is not None and size > byte_count:
            raise ValueError("artifact exceeds declared size")
        dest.write(chunk)
        digest.update(chunk)
    actual = digest.hexdigest()
    if (byte_count is not None and size != byte_count) or (sha256 is not None and actual != sha256):
        raise ValueError("artifact differs from declared size or SHA-256")
    dest.flush()
    os.fchmod(dest.fileno(), 0o444)
    os.fsync(dest.fileno())
    return actual, size


def publish_atomic(directory: Path, data: bytes | Iterable[bytes], *, name: str | None = None,
                   sha256: str | None = None, byte_count: int | None = None) -> dict:
    """Return a campaign pin relative to directory. By default the file name is its SHA-256."""
    if name is not None and (not name or name in (".", "..") or Path(name).name != name):
        raise ValueError("expected a single file name")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    parent = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    temporary = ".stage-" + token_hex(16)
    try:
        fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=parent)
        with os.fdopen(fd, "wb") as dest:
            try:
                actual, size = _stage_artifact(dest, data, byte_count, sha256)
                name = name or actual
                owned = os.fstat(fd)
                if owned.st_size != size or not os.path.samestat(owned, os.lstat(temporary, dir_fd=parent)):
                    raise ValueError("staged artifact changed")
                # Removing the temporary name changes ctime. A loser must hash after that change.
                fcntl.flock(fd, fcntl.LOCK_EX)
                try:
                    os.link(temporary, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
                except FileExistsError:
                    with regular_file(name, directory=parent) as winner:
                        fcntl.flock(winner, fcntl.LOCK_SH)
                        if (os.fstat(winner.fileno()).st_mode & 0o222
                                or SourceFence.from_stream(name, winner, directory=parent).sha256 != actual):
                            raise ValueError(f"conflicting artifact at {name}")
            finally:
                if os.path.samestat(os.fstat(fd), os.lstat(temporary, dir_fd=parent)):
                    os.unlink(temporary, dir_fd=parent)
            os.fsync(parent)
            return dict(path=name, sha256=actual, byte_count=size)
    finally:
        os.close(parent)


def _artifact_directory(root):
    if root.resolve() != root:
        raise ValueError("artifact path must be canonical")
    return os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def artifact_tree_sha256(root: Path, *, sync=False, seal=False, hash_files=None) -> str:
    """Hash each physical file once. Fence every name, including aliases in other revisions."""
    physical = {}

    def protect(fd):
        mode = os.fstat(fd).st_mode
        if mode & 0o222:
            os.fchmod(fd, stat.S_IMODE(mode) & ~0o222)

    def visit(directory, path):
        if seal:
            protect(directory)
        before = _signature(os.fstat(directory))
        entries = {}
        for name in sorted(os.listdir(directory)):
            info = os.lstat(name, dir_fd=directory)
            if stat.S_ISDIR(info.st_mode):
                child = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                try:
                    entries[name] = visit(child, path / name)
                    if not os.path.samestat(info, os.lstat(name, dir_fd=directory)):
                        raise ValueError(f"changed directory: {name}")
                finally:
                    os.close(child)
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"not a regular file: {name}")
            if sync or (seal and info.st_mode & 0o222):
                with regular_file(name, directory=directory) as stream:
                    if seal and info.st_mode & 0o222:
                        if info.st_nlink != 1:
                            raise ValueError(f"writable hard link: {name}")
                        protect(stream.fileno())
                        info = os.fstat(stream.fileno())
                    if sync:
                        os.fsync(stream.fileno())
            identity = _signature(info)
            entries[name] = identity, None
            physical.setdefault(identity, path / name)
        if sync:
            os.fsync(directory)
        return before, entries

    def finish(directory, before, entries):
        for name, (identity, children) in entries.items():
            if children is not None:
                child = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                try:
                    entries[name] = ("directory", finish(child, identity, children))
                finally:
                    os.close(child)
            else:
                if identity not in digests:
                    with regular_file(name, directory=directory) as stream:
                        digests[identity] = SourceFence.from_stream(name, stream, directory=directory).sha256
                entries[name] = ("file", digests[identity])
            if identity != _signature(os.lstat(name, dir_fd=directory)):
                raise ValueError(f"changed entry: {name}")
        if before != _signature(os.fstat(directory)):
            raise ValueError("tree changed during verification")
        return codec.sha256(entries)

    fd = _artifact_directory(root)
    try:
        tree = visit(fd, root)
        hashes = hash_files([(str(path), *sig[:3]) for sig, path in physical.items()]) if physical and hash_files else None
        digests = {} if hashes is None else dict(zip(physical, hashes, strict=True))
        digest = finish(fd, *tree)
        if not os.path.samestat(os.fstat(fd), root.lstat()):
            raise ValueError("output directory changed")
        return digest
    finally:
        os.close(fd)


def artifact_tree_fingerprint(root: Path, *, sync=False) -> str:
    """Digest the sorted relative paths and exact sizes of a tree. Read no file body.

    Internal campaign stages use this fingerprint. A release tree uses ``artifact_tree_sha256``.
    """
    def visit(directory):
        before = _signature(os.fstat(directory))
        entries, seen = {}, {}
        for name in sorted(os.listdir(directory)):
            info = os.lstat(name, dir_fd=directory)
            if stat.S_ISDIR(info.st_mode):
                child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                try:
                    entries[name] = ("directory", visit(child))
                finally:
                    os.close(child)
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"not a regular file: {name}")
            if sync:
                with regular_file(name, directory=directory) as stream:
                    os.fsync(stream.fileno())
            entries[name], seen[name] = ("file", info.st_size), _signature(info)
        if sync:
            os.fsync(directory)
        # A rename changes the directory. An in-place write or truncation changes only the file, so stat it again.
        if before != _signature(os.fstat(directory)) or any(
                _signature(os.lstat(name, dir_fd=directory)) != signature for name, signature in seen.items()):
            raise ValueError("tree changed during fingerprint")
        return entries

    fd = _artifact_directory(root)
    try:
        return codec.sha256(dict(fingerprint="path_size.v1", tree=visit(fd)))
    finally:
        os.close(fd)


class ArtifactStore:
    """The controller reserves space before launch. Publication consumes that grant once."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def install(self, staged: Path, target: str, expected: str, *, rename_new_at, hash_tree=artifact_tree_sha256) -> Path:
        """A durable worker digest permits recovery after rename and before acceptance."""
        if (not is_sha256hex(expected) or staged.parent != self.root or target in ("", ".", "..", staged.name)
                or Path(target).name != target):
            raise ValueError("expected sibling directories and a tree digest")
        dest = self.root / target
        parent = _artifact_directory(self.root)
        try:
            if os.path.lexists(staged):
                if hash_tree(staged, sync=True) != expected:
                    raise ValueError("staged tree differs")
                try:
                    rename_new_at(parent, staged.name, target)
                except FileExistsError:
                    pass
            os.fsync(parent)
            if hash_tree(dest, seal=True) != expected:
                raise ValueError("conflicting artifact tree")
            return dest
        finally:
            os.close(parent)
