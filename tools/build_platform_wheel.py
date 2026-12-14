"""Add the Rust engines to a pure wheel and tag the result for one Linux architecture.

The manifest is the file that tools/build_rust_engines.py --all writes on this host, or a published one of the
same schema. Each engine goes to prismaquant/_rust_engines/<crate>, beside an engines.json with the same
SHA-256 pins, where prismaquant.rust_engines.locate_engine finds it. The source tree and the sdist get no binary.

The default platform tag is manylinux_<glibc of this host>_<arch>: an engine built on this host needs no newer
glibc. PyPI refuses a plain linux_<arch> tag. For engines built on another host, give that host's tag.
The tag also promises that an engine needs no library of the host outside the manylinux policy (PEP 600). The
release gate owns that check (.github/scripts/check_dist.py), and this tool applies it to each engine.
"""
import argparse
import base64
import csv
import importlib.util
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prismaquant import rust_engines  # noqa: E402
from prismaquant.digests import bytes_sha256digest, bytes_sha256hex  # noqa: E402

BUNDLE = "prismaquant/_rust_engines/"
_GATE = importlib.util.spec_from_file_location("check_dist", ROOT / ".github/scripts/check_dist.py")
gate = importlib.util.module_from_spec(_GATE)
_GATE.loader.exec_module(gate)


def host_platform(arch: str) -> str:
    """The tag of the glibc that runs this process. platform.libc_ver reads the interpreter file, not the host."""
    try:
        _, version = os.confstr("CS_GNU_LIBC_VERSION").split()
        major, minor = version.split(".")[:2]
    except (AttributeError, OSError, ValueError) as error:
        raise SystemExit(f"this host reports no glibc version ({error}): give the tag with --platform") from error
    return f"manylinux_{major}_{minor}_{arch}"


def add_engines(wheel: Path, manifest: Path, out_dir: Path, platform_tag: str | None = None) -> Path:
    """Write the platform wheel of ``wheel`` with the engines of ``manifest`` into ``out_dir``; return its path."""
    # One read: the document that passes the checks is the document that the wheel gets.
    doc = json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=rust_engines._manifest_object_pairs)
    # This host's arch, the env contract, and each file against its SHA-256.
    rust_engines._load_rust_env_doc(doc, source=str(manifest))
    arch, crates = doc["arch"], doc["crates"]
    if crates.keys() != rust_engines.KNOWN_CRATES.keys():
        raise SystemExit(f"{manifest} lacks {sorted(rust_engines.KNOWN_CRATES.keys() - crates.keys())}: "
                         "a platform wheel carries every known crate")
    tag = platform_tag or host_platform(arch)
    if not re.fullmatch(rf"manylinux_\d+_\d+_{arch}", tag):
        raise SystemExit(f"{tag!r} is not a manylinux_<major>_<minor>_{arch} tag")
    name = wheel.name.removesuffix("-py3-none-any.whl")
    meta = f"{name}.dist-info/"
    with zipfile.ZipFile(wheel) as source:
        files = {info.filename: (info, source.read(info)) for info in source.infolist()}
    info, pure = files.get(meta + "WHEEL", (None, b""))
    if (pure.count(b"Root-Is-Purelib: true\n") != 1 or pure.count(b"Tag: ") != 1 or b"Tag: py3-none-any\n" not in pure
            or any(filename.startswith(BUNDLE) for filename in files)):
        raise SystemExit(f"{wheel.name} is not a py3-none-any wheel without engines")

    stamp = info.date_time

    def member(filename: str, mode: int) -> zipfile.ZipInfo:
        entry = zipfile.ZipInfo(filename, stamp)
        entry.external_attr, entry.compress_type = (0o100000 | mode) << 16, zipfile.ZIP_DEFLATED
        return entry

    files[meta + "WHEEL"] = info, pure.replace(b"Root-Is-Purelib: true\n", b"Root-Is-Purelib: false\n").replace(
        b"Tag: py3-none-any\n", f"Tag: py3-none-{tag}\n".encode())
    for crate, entry in sorted(crates.items()):
        data = Path(entry["path"]).read_bytes()
        if bytes_sha256hex(data) != entry["sha256"]:
            raise SystemExit(f"{crate} changed after its SHA-256 check: {entry['path']}")
        try:
            gate.host_libraries(data, arch)
        except ValueError as fault:
            raise SystemExit(f"{crate} {fault}: {entry['path']}") from fault
        files[BUNDLE + crate] = member(BUNDLE + crate, 0o755), data  # the binary bridges need the execute bit
        entry["path"] = crate
    bundled = {"schema": rust_engines.MANIFEST_SCHEMA, "arch": arch, "crates": dict(sorted(crates.items()))}
    files[BUNDLE + "engines.json"] = member(BUNDLE + "engines.json", 0o644), (json.dumps(bundled, indent=2) + "\n").encode()
    files.pop(meta + "RECORD", None)
    files = dict(sorted(files.items(), key=lambda item: item[0].startswith(meta)))  # stable: .dist-info stays last
    record = io.StringIO()
    rows = csv.writer(record, lineterminator="\n")
    for filename, (_, data) in files.items():
        digest = base64.urlsafe_b64encode(bytes_sha256digest(data)).rstrip(b"=").decode()
        rows.writerow([filename, f"sha256={digest}", len(data)])
    rows.writerow([meta + "RECORD", "", ""])
    files[meta + "RECORD"] = member(meta + "RECORD", 0o644), record.getvalue().encode()
    target = out_dir / f"{name}-py3-none-{tag}.whl"
    with zipfile.ZipFile(target, "w") as out:
        for info, data in files.values():
            out.writestr(info, data)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wheel", type=Path, help="the py3-none-any wheel that python -m build wrote")
    parser.add_argument("manifest", type=Path, help="the engines manifest, for example rust/target/engines.json")
    parser.add_argument("out_dir", type=Path, help="the directory that gets the platform wheel")
    parser.add_argument("--platform", help="the wheel platform tag (default: manylinux_<glibc of this host>_<arch>)")
    args = parser.parse_args(argv)
    print(add_engines(args.wheel, args.manifest, args.out_dir, args.platform))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
