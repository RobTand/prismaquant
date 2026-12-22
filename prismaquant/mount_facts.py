"""Kernel mount facts used by staged readers and portable source identity."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
import errno
import os
from pathlib import Path
import re
import stat
import sys
from types import MappingProxyType
from typing import Mapping

_MOUNT_ESCAPE = re.compile(rb"\\([0-3][0-7]{2})")
MOUNTINFO_PATH = Path("/proc/self/mountinfo")
_PROC_SUPER_MAGIC = 0x9FA0


@dataclass(frozen=True)
class MountFacts:
    point: str
    filesystem: str
    options: Mapping[str, str]
    superblock_read_only: bool = False
    has_nested_mounts: bool = False
    mount_read_only: bool = False
    root: str | None = None


def _decode_mount_path(path: bytes) -> str:
    return os.fsdecode(_MOUNT_ESCAPE.sub(lambda match: bytes([int(match[1], 8)]), path))


def descriptor_mount_id(fd: int) -> int:
    """Return the Linux mount ID of an open descriptor via statx(AT_EMPTY_PATH)."""
    import ctypes

    if sys.platform != "linux":
        raise OSError(errno.ENOSYS, "statx requires Linux")

    class _StatxMntId(ctypes.Structure):
        _fields_ = [
            ("stx_mask", ctypes.c_uint32),
            ("_pad0", ctypes.c_uint8 * 140),
            ("stx_mnt_id", ctypes.c_uint64),
            ("_pad1", ctypes.c_uint8 * 104),
        ]

    statx = getattr(ctypes.CDLL(None, use_errno=True), "statx", None)
    if statx is None:
        raise OSError(errno.ENOSYS, "libc does not provide statx")
    statx.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p]
    out = _StatxMntId()
    statx_mnt_id = 0x1000
    if statx(fd, b"", 0x1000, statx_mnt_id, ctypes.byref(out)) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    if not (out.stx_mask & statx_mnt_id):
        raise ValueError("statx did not return a mount ID")
    return int(out.stx_mnt_id)


def _filesystem_magic(fd: int) -> int:
    import ctypes

    if sys.platform != "linux":
        raise OSError(errno.ENOSYS, "fstatfs requires Linux")
    fstatfs = ctypes.CDLL(None, use_errno=True).fstatfs
    fstatfs.argtypes = [ctypes.c_int, ctypes.c_void_p]
    # Linux statfs starts with f_type, a native long. Reserve space for the entire struct.
    fields = (ctypes.c_long * 32)()
    if fstatfs(fd, fields) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return fields[0]


_PROC_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def opened_proc_self(proc_fd, open_entry):
    """Open the current process directory in the PID namespace of this procfs."""
    link = os.lstat("self", dir_fd=proc_fd)
    with open_entry("self", os.O_PATH | os.O_NOFOLLOW, dir_fd=proc_fd) as fd:
        if not stat.S_ISLNK(link.st_mode) or not os.path.samestat(link, os.fstat(fd)):
            raise ValueError("procfs self is not the verified symbolic link")
        # Linux readlinkat reads the held symlink when the path is empty.
        pid = os.readlink("", dir_fd=fd)
    if re.fullmatch(r"[1-9][0-9]*", pid) is None:
        raise ValueError("procfs self does not name a positive PID")
    with open_entry(pid, _PROC_DIRECTORY, dir_fd=proc_fd) as pid_fd:
        yield pid_fd


def _read_proc_mountinfo(root: Path, pid: str, proc_fd: int | None, read_mount_id) -> bytes:
    with ExitStack() as stack:
        if proc_fd is None:
            proc_fd = os.open(root, _PROC_DIRECTORY)
            stack.callback(os.close, proc_fd)
        if _filesystem_magic(proc_fd) != _PROC_SUPER_MAGIC:
            raise ValueError("mount table root is not procfs")
        proc_mount_id = read_mount_id(proc_fd)
        if not proc_mount_id:
            raise ValueError("procfs mount ID is unavailable")

        @contextmanager
        def open_entry(component, flags, *, dir_fd):
            fd = os.open(component, flags, dir_fd=dir_fd)
            try:
                if _filesystem_magic(fd) != _PROC_SUPER_MAGIC or read_mount_id(fd) != proc_mount_id:
                    raise ValueError(f"mount table entry {component} is outside the procfs mount")
                yield fd
            finally:
                os.close(fd)

        pid_fd = stack.enter_context(opened_proc_self(proc_fd, open_entry) if pid == "self"
                                     else open_entry(pid, _PROC_DIRECTORY, dir_fd=proc_fd))
        fd = stack.enter_context(open_entry("mountinfo", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=pid_fd))
        with open(fd, "rb", closefd=False) as stream:
            return stream.read()


def find_mount(
    path: str | Path, *, table: str | Path | None = None, mount_id: int | None = None,
    proc_root: str | Path = "/proc", proc_fd: int | None = None,
    read_mount_id: Callable[[int], int] | None = None,
) -> MountFacts | None:
    """Read a mount table. Require a mount ID reader for live procfs."""
    target = "/" + os.path.abspath(path).lstrip("/")
    strict = mount_id is not None
    id_field = str(mount_id).encode() if strict else None
    try:
        proc_path = Path("/" + os.path.abspath(proc_root).lstrip("/"))
        table_path = proc_path / "self/mountinfo" if table is None else Path("/" + os.path.abspath(table).lstrip("/"))
        live_root = proc_path if table_path.is_relative_to(proc_path) else Path("/proc")
        if not strict and table_path == Path("/proc/self/mounts"):
            data = table_path.read_bytes()
        elif table_path.is_relative_to(live_root):
            parts = table_path.relative_to(live_root).parts
            if (read_mount_id is None or len(parts) != 2 or parts[1] != "mountinfo"
                    or not re.fullmatch(r"self|[0-9]+", parts[0])):
                return None
            data = _read_proc_mountinfo(live_root, parts[0], proc_fd if live_root == proc_path else None, read_mount_id)
        else:
            data = table_path.read_bytes()
    except (OSError, ValueError):
        return None
    best = None
    has_nested_mounts = False
    for row in data.split(b"\n"):
        if not row:
            continue
        fields = row.split(b" ")
        separator = fields.index(b"-") if b"-" in fields else 0
        if (separator >= 6 and len(fields) == separator + 4 and fields[0].isdigit()
                and fields[1].isdigit() and re.fullmatch(rb"[0-9]+:[0-9]+", fields[2])
                and all(fields) and fields[4].startswith(b"/")):
            row_id = fields[0]
            escaped_point, filesystem = fields[4], fields[separator + 1]
            mount_options, super_options = fields[5].split(b","), fields[-1].split(b",")
            root = _decode_mount_path(fields[3])
        elif strict:
            return None
        elif separator == 0 and len(fields) == 6 and fields[1].startswith(b"/"):
            row_id = None
            escaped_point, filesystem = fields[1:3]
            mount_options, super_options = fields[3].split(b","), []
            root = None
        else:
            continue
        point = _decode_mount_path(escaped_point)
        has_nested_mounts |= point != target and point.startswith(target.rstrip("/") + "/")
        contains_target = target == point or target.startswith(point.rstrip("/") + "/")
        if strict:
            if row_id != id_field:
                continue
            if best is not None or not contains_target:
                return None
        elif not contains_target or (best is not None and len(point) < len(best.point)):
            continue
        options = {}
        for item in (*mount_options, *super_options):
            name, _, value = os.fsdecode(item).partition("=")
            if strict and options.get(name, value) != value:
                return None
            options[name] = value
        superblock_read_only = b"ro" in super_options and b"rw" not in super_options
        if best is not None and best.point == point:
            superblock_read_only &= best.superblock_read_only
        best = MountFacts(point, os.fsdecode(filesystem), MappingProxyType(options), superblock_read_only,
                          mount_read_only=b"ro" in mount_options and b"rw" not in mount_options, root=root)
    if best is None:
        return None
    return replace(best, has_nested_mounts=has_nested_mounts)


def nfs_over_rdma(fstype: str, options: Mapping[str, str]) -> bool:
    return fstype in {"nfs", "nfs4"} and options.get("proto") == "rdma"


def mount_for_directory(resolved: str | Path, *, table: str | Path = MOUNTINFO_PATH,
                        read_mount_id=descriptor_mount_id) -> tuple[str, Mapping[str, str], int | None]:
    """Match the open directory's mount ID. A longer path can name a hidden mount."""
    try:
        fd = os.open(resolved, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0))
        try:
            mount_id = read_mount_id(fd)
            facts = find_mount(resolved, table=table, mount_id=mount_id, read_mount_id=read_mount_id)
        finally:
            os.close(fd)
    except (OSError, ValueError):
        facts = None
    return ("", {}, None) if facts is None else (facts.filesystem, facts.options, mount_id)


def require_scratch_root(root: str | Path, rdma: bool = False, *, table: str | Path = MOUNTINFO_PATH,
                         read_mount_id=descriptor_mount_id) -> tuple[Path, int | None]:
    """Return the resolved scratch directory and its verified mount ID."""
    root = Path(root)
    if not root.is_absolute() or not root.is_dir() or root.is_symlink():
        raise ValueError("cotangent scratch requires an existing absolute local directory")
    resolved = root.resolve(strict=True)
    fstype, options, mount_id = mount_for_directory(resolved, table=table, read_mount_id=read_mount_id)
    if nfs_over_rdma(fstype, options) if rdma else fstype in {"ext4", "xfs", "btrfs", "zfs"}:
        return resolved, mount_id
    raise ValueError("cotangent scratch requires local disk, or for a tier declared rdma an NFS mount over "
                     "RDMA (other NFS, tmpfs and overlay refused)")
