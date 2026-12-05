"""Verify and write the Tessera provisioner's source manifest."""
from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import stat

_digests = runpy.run_path(str(Path(__file__).with_name("digests.py")))
file_sha256hex = _digests["file_sha256hex"]
MANIFEST = ".pinned-source.json"


def raise_walk_error(exc: OSError) -> None:
    raise exc


def reject_symlinks(root: Path, *, skip_dirs=(".git",)) -> None:
    """Refuse symlinks and non-regular files inside ``root`` with traversal errors fatal."""
    st = os.lstat(root)
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"symlink root refused: {root}")
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"non-directory root refused: {root}")
    root_str = str(root)
    for dirpath, dirnames, filenames in os.walk(root, onerror=raise_walk_error, followlinks=False):
        for name in dirnames:
            full = os.path.join(dirpath, name)
            dst = os.lstat(full)
            if stat.S_ISLNK(dst.st_mode):
                raise ValueError(f"symlink directory refused: {full}")
            if not stat.S_ISDIR(dst.st_mode):
                raise ValueError(f"non-directory entry refused: {full}")
        if dirpath == root_str:
            dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        else:
            dirnames.sort()
        for name in filenames:
            full = os.path.join(dirpath, name)
            fst = os.lstat(full)
            if stat.S_ISLNK(fst.st_mode):
                raise ValueError(f"symlink file refused: {full}")
            if not stat.S_ISREG(fst.st_mode):
                raise ValueError(f"non-regular file refused: {full}")


def _verify_readable_regular(full: str) -> None:
    """Confirm ``full`` is a readable regular file (never following symlinks or blocking)."""
    fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"non-regular file refused: {full}")
    finally:
        os.close(fd)


def tree_digest(root: Path, skip=None, *, strict=False) -> tuple[str, int]:
    """``(sha256 over the tree's paths and bytes, file count)``.

    Path-and-content, not content alone: a tree that lost a file entirely, and
    a tree whose bytes moved, are both things this has to see, and a digest
    over concatenated contents would miss a rename.
    """
    reject_symlinks(root, skip_dirs=() if strict else (".git",))
    entries: list[tuple[Path, Path]] = []
    root_str = str(root)
    for dirpath, dirnames, filenames in os.walk(root, onerror=raise_walk_error, followlinks=False):
        if dirpath == root_str and not strict:
            dirnames[:] = sorted(d for d in dirnames if d != ".git")
        else:
            dirnames.sort()
        for name in filenames:
            full = os.path.join(dirpath, name)
            fst = os.lstat(full)
            if stat.S_ISLNK(fst.st_mode):
                raise ValueError(f"symlink file refused: {full}")
            if not stat.S_ISREG(fst.st_mode):
                raise ValueError(f"non-regular file refused: {full}")
            path = Path(full)
            rel = path.relative_to(root)
            if not strict and rel.parent.name == "__pycache__" and path.suffix in {".pyc", ".pyo"}:
                _verify_readable_regular(full)
                continue
            if rel == Path(MANIFEST) or not strict and rel.name == MANIFEST:
                continue
            if skip is not None and skip(rel):
                continue
            entries.append((rel, path))
    entries.sort(key=lambda item: item[0])
    records = ((str(rel), path.read_bytes()) for rel, path in entries)
    return _digests["provisioning_tree_sha256"](records), len(entries)


def source_manifest_holds(target: Path, commit: str, *, strict=False) -> bool:
    """Does ``target`` still digest to what its own manifest recorded?"""

    manifest = target / MANIFEST
    if manifest.is_symlink() or not manifest.is_file():
        return False
    try:
        held = json.loads(manifest.read_text(encoding="utf-8"))
    except ValueError:
        return False
    if not isinstance(held, dict) or held.get("commit") != commit:
        return False
    digest, count = tree_digest(target, strict=strict)
    return digest == held.get("tree_sha256") and count == held.get("files")


def write_source_manifest(target: Path, commit: str) -> None:
    """Record what ``target`` digests to, atomically, beside itself.

    The manifest lives inside the tree it describes, so ``tree_digest``
    excludes it by name; otherwise writing it would change the thing it
    records and no cached tree could ever verify.
    """
    digest, count = tree_digest(target, strict=True)
    body = json.dumps({"commit": commit, "tree_sha256": digest,
                       "files": count}, indent=1)
    scratch = target / f".{MANIFEST}.writing"
    scratch.write_text(body, encoding="utf-8")
    os.replace(scratch, target / MANIFEST)
