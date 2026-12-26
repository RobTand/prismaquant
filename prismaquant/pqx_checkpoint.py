"""Read and publish PQX checkpoint trees without loading the encoder or allocator."""
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

from .digests import bytes_sha256hex, is_sha256hex
from .io_buffers import rename_new_at
from .pqx_spec import MUL1_MARKER_BYTES, is_ring_sidecar
from .safetensors_header import read_descriptor_header, safetensors_header_spans

OPEN_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)


def read_checkpoint_headers(directory):
    """``(shard_headers, marker_bytes_map, data_starts_by_file, file_sizes)`` of one checkpoint directory.

    Only header bytes and the four bytes of each ``.mul1`` or ``.urtq1`` marker are read. ``shard_headers`` has the form
    ``validate_strict_exllamav3_1_7`` takes. Ring sidecars are not model shards. Symlinks, other files, gaps in the
    shard series and keys in two shards are refused.
    """
    shards, markers, starts, sizes, owner = {}, {}, {}, {}, {}
    dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        names = sorted(name for name in os.listdir(dir_fd) if name.endswith(".safetensors"))
        model = [name for name in names if not is_ring_sidecar(name)]
        if not model or model != ["model.safetensors"] and model != [
                f"model-{i:05}-of-{len(model):05}.safetensors" for i in range(1, len(model) + 1)]:
            raise ValueError(f"{directory}: unexpected safetensors files {model}")
        for name in names:
            try:
                fd = os.open(name, OPEN_FLAGS, dir_fd=dir_fd)
            except OSError as error:
                raise ValueError(f"{name} is not a regular file") from error
            try:
                blob = []
                header, start, size = read_descriptor_header(fd, consume=lambda _, raw: blob.append(raw))
                safetensors_header_spans(blob[0], data_bytes=size - start, where=name)
                meta = header.pop("__metadata__", None)
                for key, record in header.items():
                    if owner.setdefault(key, name) != name:
                        raise ValueError(f"tensor {key} is in both {owner[key]} and {name}")
                    if key.endswith((".mul1", ".urtq1")):
                        begin, end = record["data_offsets"]
                        markers[key] = os.pread(fd, min(end - begin, MUL1_MARKER_BYTES), start + begin)
            finally:
                os.close(fd)
            shards[name] = dict(header_len=start - 8, data_size=size - start, tensors=header, header_sha256=bytes_sha256hex(blob[0]))
            if meta is not None:
                shards[name]["__metadata__"] = meta
            starts[name], sizes[name] = start, size
    finally:
        os.close(dir_fd)
    return shards, markers, starts, sizes


def _fsync(path, flags):
    fd = os.open(path, os.O_RDONLY | flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_file(path):
    _fsync(path, os.O_NOFOLLOW)


def fsync_dir(path):
    _fsync(path, os.O_DIRECTORY)


def checkpoint_entries(root):
    """List each directory before its children. Refuse symlinks and special files before reading metadata."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"missing directory or symlink in {root}")
    entries, pending = {}, [root]
    while pending:
        for path in pending.pop().iterdir():
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif not stat.S_ISREG(info.st_mode):
                raise ValueError(f"symlink or special file at {path}")
            entries[path.relative_to(root).as_posix()] = info
    return entries


def read_checkpoint_sums(src):
    try:
        fd = os.open(src, OPEN_FLAGS)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"invalid SHA256SUMS at {src}")
            with os.fdopen(fd, encoding="utf-8", closefd=False) as stream:
                lines = stream.read().splitlines()
        finally:
            os.close(fd)
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"invalid SHA256SUMS at {src}") from exc
    entries = {}
    for line in lines:
        if line.strip():
            digest, sep, name = line.partition("  ")
            if not sep or not is_sha256hex(digest.lower()) or not name or name in entries:
                raise ValueError("invalid SHA256SUMS")
            entries[name] = digest
    return entries


def refresh_checkpoint_sums(src, dst, changed, *, expected=None):
    """Keep the file order and the digests of all unchanged files, including nested files."""
    entries = read_checkpoint_sums(src)
    if expected is not None and (entries != expected or not changed.keys() <= entries.keys()):
        raise ValueError(f"SHA256SUMS changed or missing entries at {src}")
    entries.update(changed)
    dst.write_text("".join(f"{digest}  {name}\n" for name, digest in entries.items()), encoding="utf-8")
    dst.chmod(0o644)
    fsync_file(dst)


@contextmanager
def staged_checkpoint(dst):
    """Publish a complete sibling directory in one rename. Check the destination first if rename flags fail."""
    with TemporaryDirectory(dir=dst.parent, prefix=f".{dst.name}.") as tmp:
        stage = Path(tmp)
        yield stage
        stage.chmod(0o755)
        fsync_dir(stage)
        parent = os.open(dst.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                rename_new_at(parent, stage.name, dst.name)
            except OSError as error:
                if error.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                    raise
                if os.path.lexists(dst):
                    raise FileExistsError(dst) from error
                os.rename(stage, dst)
            os.fsync(parent)
        finally:
            os.close(parent)
