"""Publish immutable campaign outputs. Only the controller owns output reservations."""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import InitVar, dataclass, field
import errno
import fcntl
from fractions import Fraction
from operator import attrgetter
import os
from pathlib import Path
from secrets import token_hex
import stat
from tempfile import TemporaryDirectory
from threading import Lock

from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256, file_digest_sha256hex, is_sha256hex


@dataclass(frozen=True)
class ArtifactKey:
    stage: str
    spec_digest: str
    input_pin_digest: str
    input_pins: InitVar[dict | None] = None
    node_key: str = field(init=False)

    @classmethod
    def from_pins(cls, stage, spec_digest, input_pins):
        """Bind the full DAG input map, including predecessor keys."""
        if type(input_pins) is not dict:
            raise ValueError("expected a DAG input map")
        return cls(stage, spec_digest, codec.sha256(input_pins), input_pins)

    def __post_init__(self, input_pins):
        if (not isinstance(self.stage, str) or not self.stage.strip()
                or not is_sha256hex(self.spec_digest) or not is_sha256hex(self.input_pin_digest)):
            raise ValueError("invalid artifact identity")

        if input_pins is None:
            input_pins = self.input_pin_digest
        elif type(input_pins) is not dict or codec.sha256(input_pins) != self.input_pin_digest:
            raise ValueError("input pins differ from their digest")
        identity = dict(stage=self.stage, spec_digest=self.spec_digest, input_pins=input_pins)
        object.__setattr__(self, "node_key", codec.sha256(identity))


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


def _filesystem_usage(path):
    directory = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        device = os.fstat(directory).st_dev
        info = os.statvfs(directory)
        return device, info.f_blocks * info.f_frsize, (info.f_blocks - info.f_bavail) * info.f_frsize
    finally:
        os.close(directory)


class FsByteReservation:
    """Hold one process-wide total per device across controller jobs and path aliases."""

    _reserved: dict[int, int] = {}
    _lock = Lock()

    def __init__(self, ceiling_fraction=0.88, *, stat_provider=_filesystem_usage):
        """The provider returns device number, total bytes and unavailable bytes."""
        self.fraction = Fraction(str(ceiling_fraction))
        if not 0 < self.fraction <= 1:
            raise ValueError("invalid filesystem ceiling")
        self.stat_provider = stat_provider

    @contextmanager
    def reserve(self, path, requested: int):
        with self._lock:
            device, total, used = self.stat_provider(path)
            if (any(type(n) is not int or not 0 <= n < 1 << 63 for n in (device, total, used, requested))
                    or not device or not total or used > total):
                raise ValueError("invalid filesystem or byte count")
            running = self._reserved.get(device, 0) + requested
            if used + running > total * self.fraction:
                raise OSError(errno.ENOSPC, "filesystem reservation exceeds ceiling", str(path))
            if requested:
                self._reserved[device] = running
        try:
            yield
        finally:
            if requested:
                with self._lock:
                    self._reserved[device] -= requested
                    if not self._reserved[device]:
                        del self._reserved[device]


class ArtifactStore:
    def __init__(self, root: Path, *, reservations=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.reservations = reservations or FsByteReservation()

    def path(self, key: ArtifactKey) -> Path:
        return self.root / key.node_key

    def publish(self, key: ArtifactKey, data: bytes | Iterable[bytes], *, byte_count=None, sha256=None) -> dict:
        if byte_count is None and isinstance(data, bytes):
            byte_count = len(data)
        with self.reservations.reserve(self.root, byte_count):
            return publish_atomic(self.root, data, name=key.node_key, sha256=sha256, byte_count=byte_count)
