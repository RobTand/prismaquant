#!/usr/bin/env python3
"""Assert the built artifacts carry every package file that Git tracks.

The package reads JSON contracts, tensor tables, native extension sources,
patch-set manifests and `run-pipeline.sh` at run time, and it imports
successfully when one of them is missing. The expected set is every file that
Git tracks below `prismaquant/`, minus `NOT_SHIPPED`. A new data file needs a
pattern in `[tool.setuptools.package-data]` or a line in `NOT_SHIPPED`.

Usage: check_dist.py <dist-dir> <source-root>
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
import tarfile
import zipfile

#: Tracked below `prismaquant/` and not opened by the package at run time.
NOT_SHIPPED = frozenset((
    "prismaquant/README.md",
    "prismaquant/serving_runtime_patches/README.md",
    "prismaquant/serving_runtime_patches/glm53_dflash2_drafter/README.md",
    "prismaquant/serving_runtime_patches/glm53_draft_cache_copy/README.md",
    "prismaquant/tessera_runtime/README.md",
    "prismaquant/vendored/transformers_deepseek_v4/__init__.pyi",
))


def _expected(source_root: str) -> set[str]:
    """Every tracked package file that each artifact must carry."""
    tracked = subprocess.check_output(
        ["git", "-C", source_root, "ls-files", "-z", "--", "prismaquant"], text=True)
    out = set(filter(None, tracked.split("\0"))) - NOT_SHIPPED
    if not out:
        sys.exit(f"Git tracks no package file under {source_root!r} — the "
                 "check itself is misconfigured, refusing to pass vacuously")
    return out


def main() -> None:
    dist_dir, source_root = sys.argv[1], sys.argv[2]
    expected = _expected(source_root)
    print(f"expecting {len(expected)} tracked package files in each artifact")

    wheels = glob.glob(os.path.join(dist_dir, "*.whl"))
    sdists = glob.glob(os.path.join(dist_dir, "*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        sys.exit(f"expected exactly one wheel and one sdist, got "
                 f"{wheels} / {sdists}")

    with zipfile.ZipFile(wheels[0]) as zf:
        names = set(zf.namelist())
    missing = sorted(n for n in expected if n not in names)
    if missing:
        sys.exit(f"wheel {os.path.basename(wheels[0])} is missing "
                 f"{len(missing)} tracked package file(s): {missing}. Check "
                 "[tool.setuptools.package-data] in pyproject.toml.")
    print(f"wheel OK: all {len(expected)} tracked package files present")

    # The sdist prefixes everything with `<name>-<version>/`.
    with tarfile.open(sdists[0]) as tf:
        members = tf.getnames()
    prefix = os.path.commonprefix(members).split("/")[0]
    sd = {m[len(prefix) + 1:] for m in members if m.startswith(prefix + "/")}
    missing = sorted(n for n in expected if n not in sd)
    if missing:
        sys.exit(f"sdist {os.path.basename(sdists[0])} is missing "
                 f"{len(missing)} tracked package file(s): {missing}")
    print(f"sdist OK: all {len(expected)} tracked package files present")


if __name__ == "__main__":
    main()
