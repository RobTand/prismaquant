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
executable ELF file for the architecture of the wheel tag, its bytes hash to its pin in
`prismaquant/_rust_engines/engines.json`, and it needs no library of the host outside `ALLOWED_NEEDED`
(PEP 600). The sdist and a pure wheel carry no engine.

Usage: check_dist.py <dist-dir> <source-root> [<arch>...]
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import posixpath
import re
import struct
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
#: PEP 600: a manylinux wheel may need only the libraries of the policy from its host. This is the part of that
#: list a Rust engine can need: glibc, the unwinder, the loader, and `libstdc++.so.6` (the engines that Bazel
#: builds). No `libcrypto.so.*` is in the policy.
ALLOWED_NEEDED = frozenset((
    "libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1", "libutil.so.1", "libresolv.so.2",
    "libgcc_s.so.1", "libstdc++.so.6", "ld-linux-x86-64.so.2", "ld-linux-aarch64.so.1"))
#: PyPI refuses a plain `linux_<arch>` tag.
_WHEEL = re.compile(r".+-(py3-none-(?:(any)|manylinux_\d+_\d+_(x86_64|aarch64)))\.whl")


def _tracked(source_root: str, below: str, what: str) -> set[str]:
    tracked = subprocess.check_output(["git", "-C", source_root, "ls-files", "-z", "--", below], text=True)
    out = set(filter(None, tracked.split("\0"))) - NOT_SHIPPED
    if not out:
        sys.exit(f"Git tracks no {what} under {source_root!r} — the "
                 "check itself is misconfigured, refusing to pass vacuously")
    return out


def host_libraries(data: bytes, arch: str) -> set[str]:
    """The `DT_NEEDED` names of the engine `data`, read as the loader reads them: each `PT_DYNAMIC` segment, with
    `DT_STRTAB` (an address) found in the file through its `PT_LOAD` segment. Each range must lie in the file, and
    `PT_DYNAMIC`, `DT_STRTAB` and `DT_STRSZ` must each be one, so no reader can see another table.

    `ValueError` says why `data` is not an engine that a manylinux wheel for `arch` may carry. The wheel tool
    calls this before it writes a wheel, and the release gate after.
    """
    if data[:6] != b"\x7fELF\x02\x01" or int.from_bytes(data[18:20], "little") != ELF_MACHINE[arch]:
        raise ValueError(f"is not an ELF file for {arch}")
    try:
        (start,), (size, count) = struct.unpack_from("<Q", data, 32), struct.unpack_from("<HH", data, 54)
        segments = [struct.unpack_from("<IIQQQQ", data, start + size * index) for index in range(count)]
        def within(offset: int, length: int) -> bytes:  # a slice past the end would read as fewer entries
            if length <= 0 or offset + length > len(data):
                raise ValueError(f"the range {offset}+{length} lies outside the {len(data)}-byte file")
            return data[offset:offset + length]
        dynamic = [within(offset, length) for kind, _, offset, _, _, length in segments if kind == 2]  # PT_DYNAMIC
        if len(dynamic) != 1 or len(dynamic[0]) % 16:
            raise ValueError(f"has {len(dynamic)} PT_DYNAMIC segments, not one of whole (d_tag, d_val) pairs")
        tags = list(struct.iter_unpack("<qQ", dynamic[0]))
        (strtab,), (strsz,) = ([value for tag, value in tags if tag == want] for want in (5, 10))  # one DT_STRTAB, DT_STRSZ
        table = within([offset + strtab - base for kind, _, offset, base, _, length in segments  # PT_LOAD
                        if kind == 1 and base <= strtab < base + length][0], strsz)
        names = {table[value:table.index(b"\0", value)].decode() for tag, value in tags if tag == 1}  # DT_NEEDED
    except (struct.error, LookupError, ValueError) as error:
        raise ValueError(f"has a dynamic section that this check cannot read ({error})") from error
    if foreign := sorted(names - ALLOWED_NEEDED):
        raise ValueError(f"needs {foreign} of the host, which a manylinux wheel may not need (PEP 600)")
    return names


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
    needed: set[str] = set()
    for crate, entry in sorted(entries.items()):
        member = BUNDLE + str(entry.get("path"))
        if posixpath.dirname(member) + "/" != BUNDLE or member not in members:
            sys.exit(f"wheel {name}: {crate} names no file in {BUNDLE}: {entry.get('path')!r}")
        data = zf.read(member)
        if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
            sys.exit(f"wheel {name}: {crate} does not hash to its SHA-256 pin in engines.json")
        try:
            needed |= host_libraries(data, arch)
        except ValueError as fault:
            sys.exit(f"wheel {name}: {crate} {fault}")
        if not zf.getinfo(member).external_attr >> 16 & 0o111:
            sys.exit(f"wheel {name}: {crate} has no execute bit, which the binary bridges require")
        members.remove(member)
    if members != {BUNDLE + "engines.json"}:
        sys.exit(f"wheel {name} carries files that engines.json does not pin: "
                 f"{sorted(members - {BUNDLE + 'engines.json'})}")
    print(f"wheel {name} OK: {len(entries)} engines match their pins for {arch}; of the host they need only {sorted(needed)}")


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
