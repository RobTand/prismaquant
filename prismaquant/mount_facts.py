"""Kernel mount facts used by staged readers and portable source identity."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping


_MOUNT_ESCAPE = re.compile(r"\\([0-7]{3})")
MOUNTINFO_PATH = Path("/proc/self/mountinfo")


@dataclass(frozen=True)
class MountFacts:
    point: str
    filesystem: str
    options: Mapping[str, str]
    superblock_read_only: bool = False
    has_nested_mounts: bool = False


def find_mount(path: str | Path, *, table: str | Path = MOUNTINFO_PATH) -> MountFacts | None:
    target = os.path.abspath(path)
    try:
        rows = Path(table).read_text().splitlines()
    except OSError:
        return None
    best = None
    has_nested_mounts = False
    for row in rows:
        head, separator, tail = row.partition(" - ")
        fields = head.split()
        if separator:
            super_fields = tail.split()
            if len(fields) < 6 or len(super_fields) < 3:
                continue
            escaped_point, filesystem = fields[4], super_fields[0]
            option_fields = (fields[5], super_fields[2])
        else:
            if len(fields) < 4:
                continue
            escaped_point, filesystem = fields[1:3]
            option_fields = (fields[3],)
        point = _MOUNT_ESCAPE.sub(lambda match: chr(int(match.group(1), 8)), escaped_point)
        has_nested_mounts |= point != target and point.startswith(target.rstrip("/") + "/")
        if target != point and not target.startswith(point.rstrip("/") + "/"):
            continue
        # The last mount at an equal path is above its autofs trigger.
        if best is not None and len(point) < len(best.point):
            continue
        options = {}
        for text in option_fields:
            for item in text.split(","):
                name, _, value = item.partition("=")
                options[name] = value
        superblock_read_only = bool(separator and "ro" in super_fields[2].split(","))
        if best is not None and best.point == point:
            superblock_read_only &= best.superblock_read_only
        best = MountFacts(point, filesystem, MappingProxyType(options), superblock_read_only)
    if best is None:
        return None
    return MountFacts(best.point, best.filesystem, best.options, best.superblock_read_only, has_nested_mounts)
