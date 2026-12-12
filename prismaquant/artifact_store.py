"""Publish immutable campaign outputs. Only the controller owns output reservations."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import InitVar, dataclass, field
import fcntl
from operator import attrgetter
import os
from pathlib import Path
from secrets import token_hex
import stat
from tempfile import TemporaryDirectory

from .dag_protocol import check, compute_node_key
from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256, file_digest_sha256hex
from .io_buffers import open_nofollow_directory, rename_new_at


@dataclass(frozen=True)
class ArtifactKey:
    stage: str
    spec_digest: str
    input_pins: InitVar[Mapping[str, str]]
    node_key: str = field(init=False)

    def __post_init__(self, input_pins):
        object.__setattr__(self, "node_key", compute_node_key(self.stage, self.spec_digest, input_pins))

    @classmethod
    def from_pins(cls, stage, spec_digest, input_pins):
        return cls(stage, spec_digest, input_pins)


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

    def verify(self, path):
        if self.capture(path) != self:
            raise ValueError(f"source fence differs at {path}")

    def link(self, source, target) -> SourceFence:
        """Link once. A successful link changes ctime, so return the new fence."""
        if _signature(os.lstat(source)) != self.signature:
            raise ValueError(f"source fence differs at {source}")
        with TemporaryDirectory(dir=Path(target).parent) as private:
            alias = Path(private) / "wire"
            os.link(source, alias, follow_symlinks=False)
            linked = self.capture(alias)
            if linked.signature[:4] != self.signature[:4] or linked.sha256 != self.sha256:
                raise ValueError("source changed during link")
            os.link(alias, target, follow_symlinks=False)
        try:
            final = self.capture(target)
            if (final.signature[:4] != self.signature[:4] or final.sha256 != self.sha256
                    or _signature(os.lstat(source)) != final.signature):
                raise ValueError("source changed during link")
            return final
        except BaseException:
            if _signature(os.lstat(target))[:2] == self.signature[:2]:
                os.unlink(target)
            raise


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
                        if SourceFence.from_stream(name, winner, directory=parent).sha256 != actual:
                            raise ValueError(f"conflicting artifact at {name}")
            finally:
                if os.path.samestat(os.fstat(fd), os.lstat(temporary, dir_fd=parent)):
                    os.unlink(temporary, dir_fd=parent)
            os.fsync(parent)
            return dict(path=name, sha256=actual, byte_count=size)
    finally:
        os.close(parent)


def tree_digest(root: Path, *, sync=False) -> str:
    """Include empty directories. Reject links, special files and changes during a read."""
    def visit(directory):
        before = _signature(os.fstat(directory))
        entries = {}
        for name in sorted(os.listdir(directory)):
            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                child = os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                try:
                    entries[name] = ("directory", visit(child))
                finally:
                    os.close(child)
            else:
                check.require(stat.S_ISREG(info.st_mode), f"not a regular file: {name}")
                with regular_file(name, directory=directory) as stream:
                    entries[name] = ("file", SourceFence.from_stream(name, stream, directory=directory).sha256)
                    if sync:
                        os.fsync(stream.fileno())
            check.require(_signature(info) == _signature(os.lstat(name, dir_fd=directory)), f"changed entry: {name}")
        check.require(before == _signature(os.fstat(directory)), "tree changed during verification")
        if sync:
            os.fsync(directory)
        return codec.sha256(entries)

    fd = open_nofollow_directory(root)
    try:
        digest = visit(fd)
        check.require(os.path.samestat(os.fstat(fd), root.lstat()), "output directory changed")
        return digest
    finally:
        os.close(fd)


class ArtifactStore:
    """The controller reserves space before launch. Publication consumes that grant once."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, key: ArtifactKey) -> Path:
        return self.root / key.node_key

    def publish(self, key: ArtifactKey, data: bytes | Iterable[bytes], *, byte_count=None, sha256=None) -> dict:
        return publish_atomic(self.root, data, name=key.node_key, sha256=sha256, byte_count=byte_count)

    def install(self, staged: Path, target: str, expected: str) -> Path:
        """A durable worker digest permits recovery after rename and before acceptance."""
        check.sha256(expected, where="staged tree")
        check.require(staged.parent == self.root and target not in ("", ".", "..", staged.name)
                      and Path(target).name == target, "expected sibling directories")
        dest = self.root / target
        parent = open_nofollow_directory(self.root)
        try:
            if os.path.lexists(staged):
                check.require(tree_digest(staged, sync=True) == expected, "staged tree differs")
                try:
                    rename_new_at(parent, staged.name, target)
                except FileExistsError:
                    pass
            os.fsync(parent)
            check.require(tree_digest(dest) == expected, "conflicting artifact tree")
            return dest
        finally:
            os.close(parent)
