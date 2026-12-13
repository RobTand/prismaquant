#!/usr/bin/env python3
"""Assert the built artifacts carry every package file that Git tracks, and each platform wheel its engines.

The package reads JSON contracts, tensor tables, native extension sources,
patch-set manifests and `run-pipeline.sh` at run time, and it imports
successfully when one of them is missing. The expected set is every file that
Git tracks below `prismaquant/`, minus `NOT_SHIPPED`. A new data file needs a
pattern in `[tool.setuptools.package-data]` or a line in `NOT_SHIPPED`.

Without an architecture, the directory must hold one sdist and one pure wheel. With architectures (the release
gives `x86_64 aarch64`), it must hold one sdist and one platform wheel for each of them, and no other wheel.
A platform wheel carries one engine for each crate that Git tracks below `rust/crates/`. Each engine is an
executable ELF file for the architecture of the wheel tag, and its bytes hash to its pin in
`prismaquant/_rust_engines/engines.json`. The sdist and a pure wheel carry no engine.

Usage: check_dist.py <dist-dir> <source-root> [<arch>...]
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import posixpath
import re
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


#: Where a platform wheel carries its engines, and the ELF `e_machine` of each supported architecture.
BUNDLE = "prismaquant/_rust_engines/"
ELF_MACHINE = {"x86_64": 62, "aarch64": 183}
#: PyPI refuses a plain `linux_<arch>` tag.
_WHEEL = re.compile(r".+-(py3-none-(?:(any)|manylinux_\d+_\d+_(x86_64|aarch64)))\.whl")


def _tracked(source_root: str, below: str, what: str) -> set[str]:
    tracked = subprocess.check_output(["git", "-C", source_root, "ls-files", "-z", "--", below], text=True)
    out = set(filter(None, tracked.split("\0"))) - NOT_SHIPPED
    if not out:
        sys.exit(f"Git tracks no {what} under {source_root!r} — the "
                 "check itself is misconfigured, refusing to pass vacuously")
    return out


def _check_engines(name: str, zf: zipfile.ZipFile, tag: str, arch: str, crates: set[str]) -> None:
    """Refuse a platform wheel whose engines differ from its manifest, its tag or the tracked crates."""
    metadata = [zf.read(n).decode() for n in zf.namelist() if n.endswith(".dist-info/WHEEL")]
    if len(metadata) != 1 or f"Tag: {tag}\n" not in metadata[0] or "Root-Is-Purelib: false\n" not in metadata[0]:
        sys.exit(f"wheel {name}: the WHEEL metadata does not declare the platform tag {tag}")
    members = {n for n in zf.namelist() if n.startswith(BUNDLE)}
    if BUNDLE + "engines.json" not in members:
        sys.exit(f"wheel {name} has no {BUNDLE}engines.json")
    doc = json.loads(zf.read(BUNDLE + "engines.json"))
    entries = doc.get("crates") if isinstance(doc.get("crates"), dict) else {}
    if doc.get("arch") != arch or set(entries) != crates:
        sys.exit(f"wheel {name}: engines.json is for {doc.get('arch')!r} and lists {sorted(entries)}; "
                 f"expected {arch} and the tracked crates {sorted(crates)}")
    for crate, entry in sorted(entries.items()):
        member = BUNDLE + str(entry.get("path"))
        if posixpath.dirname(member) + "/" != BUNDLE or member not in members:
            sys.exit(f"wheel {name}: {crate} names no file in {BUNDLE}: {entry.get('path')!r}")
        data = zf.read(member)
        if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
            sys.exit(f"wheel {name}: {crate} does not hash to its SHA-256 pin in engines.json")
        if data[:4] != b"\x7fELF" or int.from_bytes(data[18:20], "little") != ELF_MACHINE[arch]:
            sys.exit(f"wheel {name}: {crate} is not an ELF file for {arch}")
        if not zf.getinfo(member).external_attr >> 16 & 0o111:
            sys.exit(f"wheel {name}: {crate} has no execute bit, which the binary bridges require")
        members.remove(member)
    if members != {BUNDLE + "engines.json"}:
        sys.exit(f"wheel {name} carries files that engines.json does not pin: "
                 f"{sorted(members - {BUNDLE + 'engines.json'})}")
    print(f"wheel {name} OK: {len(entries)} engines match their pins for {arch}")


def main() -> None:
    dist_dir, source_root, *arches = sys.argv[1:]
    expected = _tracked(source_root, "prismaquant", "package file")
    print(f"expecting {len(expected)} tracked package files in each artifact")

    wheels = {wheel: _WHEEL.fullmatch(os.path.basename(wheel)) for wheel in sorted(glob.glob(os.path.join(dist_dir, "*.whl")))}
    sdists = glob.glob(os.path.join(dist_dir, "*.tar.gz"))
    want = sorted(arches) or ["any"]
    if len(sdists) != 1 or not all(wheels.values()) or sorted(m[2] or m[3] for m in wheels.values()) != want:
        sys.exit(f"expected exactly one sdist and one py3-none wheel for each of {want} "
                 f"(a platform wheel as manylinux_<glibc>_<arch>), got {list(wheels)} / {sdists}")
    crates = {path.split("/")[2] for path in _tracked(source_root, "rust/crates", "crate")} if arches else set()

    for wheel, match in wheels.items():
        name = os.path.basename(wheel)
        with zipfile.ZipFile(wheel) as zf:
            names = set(zf.namelist())
            missing = sorted(n for n in expected if n not in names)
            if missing:
                sys.exit(f"wheel {name} is missing "
                         f"{len(missing)} tracked package file(s): {missing}. Check "
                         "[tool.setuptools.package-data] in pyproject.toml.")
            if match[3]:
                _check_engines(name, zf, match[1], match[3], crates)
            elif any(n.startswith(BUNDLE) for n in names):
                sys.exit(f"wheel {name} has the tag any and carries engine files")
        print(f"wheel {name} OK: all {len(expected)} tracked package files present")

    # The sdist prefixes everything with `<name>-<version>/`.
    with tarfile.open(sdists[0]) as tf:
        members = tf.getnames()
    prefix = os.path.commonprefix(members).split("/")[0]
    sd = {m[len(prefix) + 1:] for m in members if m.startswith(prefix + "/")}
    missing = sorted(n for n in expected if n not in sd)
    if missing:
        sys.exit(f"sdist {os.path.basename(sdists[0])} is missing "
                 f"{len(missing)} tracked package file(s): {missing}")
    if any(n.startswith(BUNDLE) for n in sd):
        sys.exit(f"sdist {os.path.basename(sdists[0])} carries engine files: an sdist is source only")
    print(f"sdist OK: all {len(expected)} tracked package files present")


if __name__ == "__main__":
    main()
