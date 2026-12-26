"""Producer Git and package identity helpers without AURA checkpoint dependencies."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from prismaquant.digests import LengthFramedSourceSha256, bytes_sha256hex
from prismaquant.file_identity import _production_cache_files


def read_producer_git_commit(*, package_file: str | os.PathLike[str] = __file__) -> str | None:
    """Best-effort commit of the prismaquant tree this cost was computed by."""
    override = str(os.environ.get(
        "PRISMAQUANT_IDENTITY_GIT_COMMIT", ""
    )).strip().lower()
    if override:
        if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", override) is None:
            raise RuntimeError(
                "PRISMAQUANT_IDENTITY_GIT_COMMIT must be a full 40- or "
                "64-character hexadecimal commit id"
            )
        return override
    return read_producer_git_head_commit(package_file=package_file)


def read_producer_git_head_commit(*, package_file: str | os.PathLike[str] = __file__) -> str | None:
    """Best-effort ``git rev-parse HEAD`` of the package's checkout.

    The one owner of this recipe (PQ #1302): 5 s timeout, run from the package
    directory, ``None`` when git is absent, fails or prints nothing.
    """
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(package_file).resolve().parent,
            capture_output=True, text=True, timeout=5,
        ).stdout.strip() or None
    except Exception:
        return None


def read_producer_package_sha256(
    package_root: Path | None = None,
    *,
    package_file: str | os.PathLike[str] = __file__,
    hasher_cls=LengthFramedSourceSha256,
) -> str:
    """Hash all producer files, including package data and model profiles.

    Hashing the whole package tree (rather than a hand-kept import list) keeps
    source identity fail-closed across every sibling module and data file.
    """
    return read_producer_source_profile(
        package_root, package_file=package_file, hasher_cls=hasher_cls
    )[0]


def read_producer_source_profile(
    package_root: Path | None = None,
    *,
    package_file: str | os.PathLike[str] = __file__,
    hasher_cls=LengthFramedSourceSha256,
) -> tuple[str, dict[str, str]]:
    """Read each file once for the aggregate digest and the #2218 per-file checkpoint map."""
    root = Path(package_root) if package_root is not None else Path(package_file).resolve().parent
    if not root.is_dir():
        raise RuntimeError(f"production source identity cannot read package root {root}")
    digest = hasher_cls()
    digests: dict[str, str] = {}
    try:
        entries = _production_cache_files(root)
    except OSError as exc:
        raise RuntimeError(f"production source identity cannot walk package root {root}") from exc
    for path, relative in entries:
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise RuntimeError(f"production source identity cannot read {relative}") from exc
        digest.update(relative, payload)
        digests[relative] = bytes_sha256hex(payload)
    if not digests:
        raise RuntimeError(f"production source identity found no files under {root}")
    return digest.hexdigest(), digests
