"""A platform wheel carries the Rust engines; the release gate and the resolver accept nothing less (#5976)."""
from __future__ import annotations

import base64
import copy
import ctypes
import hashlib
import json
import os
import platform
import re
import struct
import subprocess
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile

import pytest
from setuptools.build_meta import build_sdist, build_wheel

from prismaquant import io_rs, rust_engines
from tools import build_platform_wheel

CHECKER = Path(__file__).resolve().parents[1] / ".github/scripts/check_dist.py"
ARCH = platform.machine()
OTHER = {"x86_64": "aarch64", "aarch64": "x86_64"}[ARCH]
MACHINE = {"x86_64": 62, "aarch64": 183}  # ELF e_machine: EM_X86_64, EM_AARCH64
TAG = f"manylinux_2_39_{ARCH}"
BUNDLE = "prismaquant/_rust_engines/"
MANIFEST = BUNDLE + "engines.json"


def _elf(crate: str, arch: str = ARCH, needed=("libc.so.6", "libgcc_s.so.1")) -> bytes:
    """A minimal ELF64 file that needs ``needed``: one PT_LOAD at the address 0x1000, and one PT_DYNAMIC."""
    names = b"\0" + b"".join(name.encode() + b"\0" for name in needed)
    tags = [(1, names.index(name.encode())) for name in needed] + [(5, 0x1000 + 176 + 16 * (len(needed) + 3)), (10, len(names)), (0, 0)]
    dynamic = b"".join(struct.pack("<qQ", *tag) for tag in tags)
    size = 176 + len(dynamic) + len(names)
    return (struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01", 3, MACHINE[arch], 1, 0, 64, 0, 0, 64, 56, 2, 0, 0, 0)
            + struct.pack("<IIQQQQQQ", 1, 5, 0, 0x1000, 0x1000, size, size, 0x1000)
            + struct.pack("<IIQQQQQQ", 2, 6, 176, 0x1000 + 176, 0x1000 + 176, len(dynamic), len(dynamic), 8)
            + dynamic + names + crate.encode())


def _engines(directory: Path, crates=rust_engines.KNOWN_CRATES, built=None) -> Path:
    """The manifest of ``built`` engines, or of fake ones, in the form that the engine build tool writes."""
    directory.mkdir()
    doc = {"schema": rust_engines.MANIFEST_SCHEMA, "arch": ARCH, "crates": {}}
    for crate in crates:
        path_env, sha_env, mode = rust_engines.KNOWN_CRATES[crate]
        path = Path(built[crate]) if built else directory / f"built-{crate}"
        if not built:
            path.write_bytes(_elf(crate))
        doc["crates"][crate] = {"path": str(path), "path_env": path_env, "sha256_env": sha_env,
                                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "source_sha256": "of the sources"}
        if mode is not None:
            doc["crates"][crate] |= {"mode_env": mode[0], "mode_value": mode[1][0]}
    (directory / "engines.json").write_text(json.dumps(doc))
    return directory / "engines.json"


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A source tree, its sdist in ``dist`` and its pure wheel in ``pure``, built by setuptools."""
    source, dist, pure = tmp_path / "source", tmp_path / "dist", tmp_path / "pure"
    (source / "prismaquant").mkdir(parents=True)
    (source / "prismaquant/__init__.py").write_text("NAME = 'prismaquant'\n")
    (source / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "prismaquant"\nversion = "1.0"\n[tool.setuptools]\npackages = ["prismaquant"]\n')
    for crate in rust_engines.KNOWN_CRATES:  # the crates that Git tracks: the gate's own list of engines
        source.joinpath("rust", "crates", crate).mkdir(parents=True)
        source.joinpath("rust", "crates", crate, "Cargo.toml").touch()
    subprocess.run(["git", "init", "-q", source], check=True)
    subprocess.run(["git", "-C", source, "add", "prismaquant", "rust"], check=True)
    monkeypatch.chdir(source)
    dist.mkdir()
    pure.mkdir()
    build_sdist(str(dist))
    wheel = pure / build_wheel(str(pure))
    return source, dist, wheel, _engines(tmp_path / "engines")


def _gate(dist: Path, source: Path, *arches: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, CHECKER, dist, source, *arches], capture_output=True, text=True)


def _rewrite(wheel: Path, change) -> None:
    """Write ``wheel`` again after ``change`` edited its ``{name: (ZipInfo, bytes)}``."""
    with ZipFile(wheel) as source:
        files = {info.filename: (info, source.read(info)) for info in source.infolist()}
    change(files)
    with ZipFile(wheel, "w") as out:
        for name, (info, data) in files.items():
            member = copy.copy(info)
            member.filename = name
            out.writestr(member, data)


def _manifest(change):
    def edit(files):
        info, data = files[MANIFEST]
        doc = json.loads(data)
        change(doc, files)
        files[MANIFEST] = info, json.dumps(doc).encode()
    return edit


def test_platform_wheel_passes_the_release_gate_and_the_resolver_finds_each_engine(release, tmp_path, monkeypatch):
    source, dist, pure, manifest = release
    wheel = build_platform_wheel.add_engines(pure, manifest, dist, TAG)
    assert wheel == dist / f"prismaquant-1.0-py3-none-{TAG}.whl"
    with ZipFile(wheel) as built, ZipFile(pure) as original:
        files = {info.filename: built.read(info) for info in built.infolist()}
        metadata = files["prismaquant-1.0.dist-info/WHEEL"].decode()
        assert "Root-Is-Purelib: false\n" in metadata and f"Tag: py3-none-{TAG}\n" in metadata and "none-any" not in metadata
        assert files["prismaquant/__init__.py"] == original.read("prismaquant/__init__.py")
        assert {name for name in files if name.startswith(BUNDLE)} == {MANIFEST} | {BUNDLE + c for c in rust_engines.KNOWN_CRATES}
        assert all(built.getinfo(BUNDLE + crate).external_attr >> 16 == 0o100755 for crate in rust_engines.KNOWN_CRATES)
        record = files.pop("prismaquant-1.0.dist-info/RECORD").decode().splitlines()
    assert record.pop() == "prismaquant-1.0.dist-info/RECORD,,"
    assert sorted(record) == sorted(
        f"{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()},{len(data)}"
        for name, data in files.items())
    result = _gate(dist, source, ARCH)
    assert result.returncode == 0, result.stderr
    assert (f"{len(rust_engines.KNOWN_CRATES)} engines match their pins for {ARCH}; "
            "of the host they need only ['libc.so.6', 'libgcc_s.so.1']") in result.stdout
    # The engines are in the wheel only: not in the source tree, and not in the sdist.
    assert [path.name for path in (source / "prismaquant").iterdir()] == ["__init__.py"]
    with tarfile.open(next(dist.glob("*.tar.gz"))) as sdist:
        assert not [name for name in sdist.getnames() if "_rust_engines" in name]
    # An install of the wheel: the resolver finds each of the 12 engines there, with no other source.
    site = tmp_path / "site"
    with ZipFile(wheel) as built:
        built.extractall(site)
    monkeypatch.setattr(rust_engines, "_engines", {})
    monkeypatch.setattr(rust_engines, "LOCAL_MANIFEST_PATH", tmp_path / "absent.json")
    monkeypatch.setattr(rust_engines, "DEFAULT_MANIFESTS_PATH", tmp_path / "absent-index.json")
    monkeypatch.setattr(rust_engines, "BUNDLED_MANIFEST_PATH", site / MANIFEST)
    monkeypatch.setattr(rust_engines, "CRATES_ROOT", source / "rust" / "crates")
    with monkeypatch.context() as sdist:
        sdist.setattr(rust_engines, "BUNDLED_MANIFEST_PATH", source / MANIFEST)
        sdist.setattr(rust_engines, "BUILD_SCRIPT", source / "tools" / "build_rust_engines.py")
        for crate in rust_engines.KNOWN_CRATES:
            with pytest.raises(rust_engines.RustEnvError, match=f"no {crate} engine.*platform wheel"):
                rust_engines.locate_engine(crate, {})
    assert len(rust_engines.KNOWN_CRATES) == 12
    for crate in rust_engines.KNOWN_CRATES:
        path, pin = rust_engines.locate_engine(crate, {})
        assert path == str(site / BUNDLE / crate) and Path(path).read_bytes() == _elf(crate)
        assert pin == hashlib.sha256(_elf(crate)).hexdigest()


@pytest.mark.skipif(not Path.cwd().parent.name.endswith(".runfiles"), reason="Bazel builds the engines into runfiles")
def test_built_engines_pass_the_release_gate_and_load_from_the_wheel(release, tmp_path, monkeypatch):
    """The 12 engines that Bazel built: real ELF files through the wheel tool, the gate and the pq-io-rs bridge."""
    source, dist, pure, _ = release
    built = {crate: os.environ[path_env] for crate, (path_env, _, _) in rust_engines.KNOWN_CRATES.items()}
    wheel = build_platform_wheel.add_engines(pure, _engines(tmp_path / "built", built=built), dist, TAG)
    result = _gate(dist, source, ARCH)
    assert result.returncode == 0, result.stderr
    print(result.stdout)  # the DT_NEEDED names of the 12 engines on this architecture, all in the PEP 600 list
    needed = set(re.findall(r"'([^']+)'", result.stdout.split("they need only")[1].splitlines()[0]))
    assert needed and needed <= build_platform_wheel.gate.ALLOWED_NEEDED and not any("crypto" in name for name in needed)
    site = tmp_path / "site"
    with ZipFile(wheel) as archive:
        archive.extractall(site)
    for name in rust_engines.ALLOWED_ENV_KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(rust_engines, "_engines", {})
    monkeypatch.setattr(rust_engines, "LOCAL_MANIFEST_PATH", tmp_path / "absent.json")
    monkeypatch.setattr(rust_engines, "DEFAULT_MANIFESTS_PATH", tmp_path / "absent-index.json")
    monkeypatch.setattr(rust_engines, "BUNDLED_MANIFEST_PATH", site / MANIFEST)
    bundled = site / BUNDLE / "pq-io-rs"
    assert rust_engines.locate_engine("pq-io-rs")[0] == str(bundled) != built["pq-io-rs"]
    assert isinstance(io_rs.library(), ctypes.CDLL)
    with open(bundled, "rb") as handle:
        assert io_rs.hash_files([(handle.fileno(), bundled.stat().st_size)], workers=1) == [
            hashlib.sha256(bundled.read_bytes()).hexdigest()]
    binary = bundled.with_name("pq-graph-rs")
    binary.chmod(0o755)  # extractall drops the mode of the wheel member
    assert subprocess.run([binary, "--help"], capture_output=True, text=True, check=True).stdout.startswith("Usage: pq-graph-rs")


def test_default_tag_is_the_glibc_that_runs_this_process():
    libc = ctypes.CDLL(None)
    libc.gnu_get_libc_version.restype = ctypes.c_char_p
    major, minor = libc.gnu_get_libc_version().decode().split(".")[:2]
    assert build_platform_wheel.host_platform(ARCH) == f"manylinux_{major}_{minor}_{ARCH}"


def test_wheel_tool_refuses_incomplete_or_changed_engines(release, tmp_path):
    source, dist, pure, manifest = release
    with pytest.raises(SystemExit, match=f"linux_{ARCH}' is not a manylinux"):  # PyPI refuses this tag
        build_platform_wheel.add_engines(pure, manifest, dist, f"linux_{ARCH}")
    with pytest.raises(SystemExit, match=f"is not a manylinux_<major>_<minor>_{ARCH} tag"):
        build_platform_wheel.add_engines(pure, manifest, dist, f"manylinux_2_39_{OTHER}")
    platform_wheel = build_platform_wheel.add_engines(pure, manifest, dist, TAG)
    with pytest.raises(SystemExit, match="is not a py3-none-any wheel without engines"):
        build_platform_wheel.add_engines(platform_wheel, manifest, dist, TAG)
    bridged = [crate for crate in rust_engines.KNOWN_CRATES if crate != "pq-graph-rs"]
    with pytest.raises(SystemExit, match=r"lacks \['pq-graph-rs'\]"):  # the engine build without --all
        build_platform_wheel.add_engines(pure, _engines(tmp_path / "bridged", bridged), dist, TAG)
    doc = json.loads(manifest.read_text())
    manifest.write_text(json.dumps(doc | {"arch": OTHER}))
    with pytest.raises(rust_engines.RustEnvError, match="does not match expected arch"):
        build_platform_wheel.add_engines(pure, manifest, dist, TAG)
    manifest.write_text(json.dumps(doc))
    Path(doc["crates"]["pq-io-rs"]["path"]).write_bytes(b"changed after the build")
    with pytest.raises(rust_engines.RustEnvError, match="sha256 mismatch"):
        build_platform_wheel.add_engines(pure, manifest, dist, TAG)
    for data, reason in ((_elf("pq-io-rs", needed=("libc.so.6", "libcrypto.so.3")), r"pq-io-rs needs \['libcrypto.so.3'\]"),
                         (_elf("pq-io-rs")[:200], "pq-io-rs has a dynamic section that this check cannot read"),
                         (b"#!/bin/sh\n", f"pq-io-rs is not an ELF file for {ARCH}")):
        Path(doc["crates"]["pq-io-rs"]["path"]).write_bytes(data)
        doc["crates"]["pq-io-rs"]["sha256"] = hashlib.sha256(data).hexdigest()
        manifest.write_text(json.dumps(doc))
        with pytest.raises(SystemExit, match=reason):
            build_platform_wheel.add_engines(pure, manifest, dist, TAG)
    assert list(dist.glob("*.whl")) == [platform_wheel]


def _repin(doc, files, crate, data):
    files[BUNDLE + crate] = files[BUNDLE + crate][0], data
    doc["crates"][crate]["sha256"] = hashlib.sha256(data).hexdigest()


def _mode(files, name, mode):
    files[name][0].external_attr = mode << 16


@pytest.mark.parametrize("change,reason", [
    (lambda files: files.update({BUNDLE + "pq-io-rs": (files[BUNDLE + "pq-io-rs"][0], _elf("other"))}),
     "pq-io-rs does not hash to its SHA-256 pin"),
    (lambda files: files.pop(BUNDLE + "pq-io-rs"), "pq-io-rs names no file in"),
    (lambda files: files.pop(MANIFEST), "has no prismaquant/_rust_engines/engines.json"),
    (lambda files: files.update({BUNDLE + "extra": files[BUNDLE + "pq-io-rs"]}), "does not pin: .*extra"),
    (lambda files: _mode(files, BUNDLE + "pact-solve-rs", 0o100644), "pact-solve-rs has no execute bit"),
    (lambda files: files.update({name: (info, data.replace(b"manylinux_2_39", b"manylinux_2_17"))
                                 for name, (info, data) in files.items() if name.endswith("/WHEEL")}),
     "does not declare the platform tag"),
    (_manifest(lambda doc, files: doc.update(arch=OTHER)), f"engines.json is for '{OTHER}'"),
    (_manifest(lambda doc, files: (doc["crates"].pop("pq-graph-rs"), files.pop(BUNDLE + "pq-graph-rs"))),
     "expected .* and the tracked crates"),
    (_manifest(lambda doc, files: doc["crates"]["pq-io-rs"].update(path="../__init__.py")), "pq-io-rs names no file in"),
    (_manifest(lambda doc, files: _repin(doc, files, "pq-io-rs", _elf("pq-io-rs", OTHER))),
     f"pq-io-rs is not an ELF file for {ARCH}"),
    (_manifest(lambda doc, files: _repin(doc, files, "pq-io-rs", b"#!/bin/sh\n")), f"pq-io-rs is not an ELF file for {ARCH}"),
    (_manifest(lambda doc, files: _repin(doc, files, "pq-io-rs", _elf("pq-io-rs", needed=("libc.so.6", "libcrypto.so.3")))),
     r"pq-io-rs needs \['libcrypto.so.3'\] of the host, which a manylinux wheel may not need"),
    (_manifest(lambda doc, files: _repin(doc, files, "pq-io-rs", _elf("pq-io-rs")[:200])),
     "pq-io-rs has a dynamic section that this check cannot read"),
], ids=["tampered", "engine-missing", "no-manifest", "unpinned-file", "not-executable", "tag-differs", "manifest-arch",
        "crate-missing", "parent-path", "other-machine", "not-elf", "needs-libcrypto", "truncated-elf"])
def test_release_gate_refuses_a_platform_wheel_with_bad_engines(release, change, reason):
    source, dist, pure, manifest = release
    wheel = build_platform_wheel.add_engines(pure, manifest, dist, TAG)
    _rewrite(wheel, change)
    result = _gate(dist, source, ARCH)
    assert result.returncode == 1, result.stdout
    assert result.stderr.startswith(f"wheel {wheel.name}") and re.search(reason, result.stderr), result.stderr


def _dynamic(elf: bytes, offset: int, size: int) -> bytes:
    """``elf`` with its PT_DYNAMIC header (the second) moved to ``offset`` and ``size``."""
    return elf[:64 + 56 + 8] + struct.pack("<Q", offset) + elf[64 + 56 + 16:64 + 56 + 32] + struct.pack("<Q", size) + elf[64 + 56 + 40:]


@pytest.mark.parametrize("change", [
    lambda elf: _dynamic(elf, len(elf), 16),  # truncated at the start of PT_DYNAMIC
    lambda elf: _dynamic(elf, 176, len(elf)),  # PT_DYNAMIC runs past the end
    lambda elf: _dynamic(elf, 176, 0),
    lambda elf: _dynamic(elf, 176, 24),  # not whole entries
    lambda elf: elf[:240] + struct.pack("<qQ", 5, 0x1000) + elf[256:],  # a second DT_STRTAB replaces DT_NULL
    lambda elf: elf[:240] + struct.pack("<qQ", 10, 1) + elf[256:],  # a second DT_STRSZ replaces DT_NULL
], ids=["at-dynamic", "mid-dynamic", "empty-dynamic", "partial-entry", "two-strtab", "two-strsz"])
def test_host_libraries_refuses_a_dynamic_section_out_of_the_file_or_ambiguous(change):
    elf = _elf("pq-io-rs")
    assert build_platform_wheel.gate.host_libraries(elf, ARCH) == {"libc.so.6", "libgcc_s.so.1"}
    with pytest.raises(ValueError, match="has a dynamic section that this check cannot read"):
        build_platform_wheel.gate.host_libraries(change(elf), ARCH)


def test_release_gate_requires_exactly_the_sdist_and_one_manylinux_wheel_for_each_architecture(release, tmp_path):
    source, dist, pure, manifest = release
    wheel = build_platform_wheel.add_engines(pure, manifest, dist, TAG)
    refusal = "expected exactly one sdist and one py3-none wheel for each of"
    for arches in ((), ("x86_64", "aarch64"), (OTHER,)):  # a pure release, both architectures, the other one
        result = _gate(dist, source, *arches)
        assert result.returncode == 1 and refusal in result.stderr, result.stderr
    plain = wheel.rename(dist / f"prismaquant-1.0-py3-none-linux_{ARCH}.whl")  # the tag that PyPI refuses
    assert refusal in _gate(dist, source, ARCH).stderr
    plain.rename(wheel)
    (dist / pure.name).write_bytes(pure.read_bytes())  # the pure wheel must not ship beside it
    assert refusal in _gate(dist, source, ARCH).stderr
    wheel.unlink()
    assert _gate(dist, source).returncode == 0
    _rewrite(dist / pure.name, lambda files: files.update({BUNDLE + "x": files["prismaquant/__init__.py"]}))
    assert "has the tag any and carries engine files" in _gate(dist, source).stderr


def test_release_gate_refuses_an_sdist_with_engines(release, tmp_path):
    source, dist, pure, manifest = release
    build_platform_wheel.add_engines(pure, manifest, dist, TAG)
    sdist = next(dist.glob("*.tar.gz"))
    (tmp_path / "engine").write_bytes(_elf("pq-io-rs"))
    with tarfile.open(sdist) as old, tarfile.open(tmp_path / "new.tar.gz", "w:gz") as new:
        for member in old.getmembers():
            new.addfile(member, old.extractfile(member) if member.isfile() else None)
        new.add(tmp_path / "engine", arcname=f"prismaquant-1.0/{BUNDLE}pq-io-rs")
    (tmp_path / "new.tar.gz").replace(sdist)
    result = _gate(dist, source, ARCH)
    assert result.returncode == 1 and "carries engine files: an sdist is source only" in result.stderr, result.stderr


# --- moved from test_check_dist.py -------------------------------------------------
# The release gate requires every Git-tracked package file in each archive.

@pytest.mark.parametrize("missing_from", [None, "wheel", "sdist"])
def test_release_archives_require_every_tracked_package_file(tmp_path, missing_from):
    source = tmp_path / "source"
    module = Path("prismaquant/some_module.py")
    data = Path("prismaquant/some_patches/some_set/MANIFEST.json")
    not_shipped = Path("prismaquant/README.md")
    with ZipFile(tmp_path / "pq-1-py3-none-any.whl", "w") as wheel, tarfile.open(tmp_path / "pq.tar.gz", "w:gz") as sdist:
        for asset in (module, data, not_shipped):
            path = source / asset
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
            if asset != not_shipped and (asset != data or missing_from != "wheel"):
                wheel.write(path, asset)
            if asset != not_shipped and (asset != data or missing_from != "sdist"):
                sdist.add(path, arcname=f"pq/{asset}")
    subprocess.run(["git", "init", "-q", source], check=True)
    subprocess.run(["git", "-C", source, "add", "prismaquant"], check=True)
    (source / "prismaquant/untracked.json").write_text("{}")

    checker = Path(__file__).resolve().parents[1] / ".github/scripts/check_dist.py"
    result = subprocess.run([sys.executable, checker, tmp_path, source], capture_output=True, text=True)
    if missing_from is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1, result.stdout
        assert result.stderr.startswith(f"{missing_from} ")
        assert str(data) in result.stderr and str(module) not in result.stderr

def test_release_gate_refuses_a_source_tree_with_no_tracked_package_file(tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    checker = Path(__file__).resolve().parents[1] / ".github/scripts/check_dist.py"
    result = subprocess.run([sys.executable, checker, tmp_path, tmp_path], capture_output=True, text=True)
    assert result.returncode == 1 and "refusing to pass vacuously" in result.stderr
