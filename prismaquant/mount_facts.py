"""Kernel mount facts used by staged readers and portable source identity."""
from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping

_MOUNT_ESCAPE = re.compile(rb"\\([0-3][0-7]{2})")
MOUNTINFO_PATH = Path("/proc/self/mountinfo")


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


def find_mount(
    path: str | Path, *, table: str | Path = MOUNTINFO_PATH, mount_id: int | None = None,
) -> MountFacts | None:
    """Require an exact mountinfo match when the caller supplies a kernel mount ID."""
    target = "/" + os.path.abspath(path).lstrip("/")
    strict = mount_id is not None
    id_field = str(mount_id).encode() if strict else None
    try:
        rows = Path(table).read_bytes().split(b"\n")
    except OSError:
        return None
    best = None
    has_nested_mounts = False
    for row in rows:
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
