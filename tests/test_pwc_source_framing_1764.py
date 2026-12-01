"""The package-source hash delegates framing, not cache/tensor behavior (#1764)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import struct

import pytest

from prismaquant import aura_provenance
from prismaquant import digests
from prismaquant import production_weight_cache as cache
from source_framing_recording import record_source_frames


def _legacy(entries):
    digest = hashlib.sha256()
    for name, raw in sorted(entries, key=lambda row: Path(row[0])):
        encoded = name.encode("utf-8")
        digest.update(struct.pack(">I", len(encoded)))
        digest.update(encoded)
        digest.update(struct.pack(">Q", len(raw)))
        digest.update(raw)
    return digest.hexdigest()


def _fixture(tmp_path, payload):
    root = tmp_path / "package"
    root.mkdir()
    files = {
        "__init__.py": b"# package\r\n",
        "kernel.cu": b"source\x00bytes\n",
        "model/profile.json": b'{"format":"BF16"}\r\n',
        "nested/é.bin": payload,
        "lattice.tbl": b"\xff\x00\x01",
    }
    for name, raw in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    for name in ("__pycache__/ignored.py", "nested/cache.pyc", "ignored.pyo"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"interpreter-only bytes")
    return root, sorted(files.items(), key=lambda row: Path(row[0]))


def _spy(monkeypatch):
    class RecordingProfile:
        def update(self, name, raw):
            self._record(name, raw)

    return record_source_frames(aura_provenance, monkeypatch, RecordingProfile)


@pytest.mark.parametrize("default_root", (False, True))
@pytest.mark.parametrize("payload", (b"", b"\x00\xff\r\nUTF-8:\xc3\xa9"))
def test_package_source_routes_owner(tmp_path, monkeypatch, payload, default_root):
    root, rows = _fixture(tmp_path, payload)
    batches = _spy(monkeypatch)
    if default_root:
        monkeypatch.setattr(aura_provenance, "__file__", str(root / "__init__.py"))
        result = cache._production_cache_source_sha256()
    else:
        result = cache._production_cache_source_sha256(root)
    assert result == _legacy(rows)
    assert batches == [rows]


def test_package_walk_matches_original_paths_and_digests(tmp_path, monkeypatch):
    root, _ = _fixture(tmp_path, b"binary")
    outside = tmp_path / "external.bin"
    outside.write_bytes(b"external target\x00\xff")
    (root / "model.link").symlink_to(outside)
    (root / "dir.link").symlink_to(root / "model")
    (root / "broken.link").symlink_to(root / "missing")
    # model/profile.json sorts before model.link only in path-component order.
    paths = sorted(p for p in root.rglob("*") if p.is_file()
                   and "__pycache__" not in p.relative_to(root).parts and p.suffix not in {".pyc", ".pyo"})
    rows = [(p.relative_to(root).as_posix(), p.read_bytes()) for p in paths]
    scandir = os.scandir

    def scan(path):
        assert "__pycache__" not in Path(path).parts
        return scandir(path)

    monkeypatch.setattr(os, "scandir", scan)
    assert cache._production_cache_files(root) == [
        (p, p.relative_to(root).as_posix()) for p in paths
    ]
    assert aura_provenance._production_cache_source_profile(root) == (
        _legacy(rows), {name: hashlib.sha256(data).hexdigest() for name, data in rows})


def test_package_walk_refuses_unreadable_subdirectory(tmp_path, monkeypatch):
    root, _ = _fixture(tmp_path, b"binary")
    blocked = root / "model"
    scandir = os.scandir

    def failing_scan(path):
        if Path(path) == blocked:
            raise PermissionError("synthetic unreadable directory")
        return scandir(path)

    monkeypatch.setattr(os, "scandir", failing_scan)
    with pytest.raises(RuntimeError, match="production source identity cannot walk package root") as error:
        cache._production_cache_source_sha256(root)
    assert isinstance(error.value.__cause__, PermissionError)


@pytest.mark.parametrize("missing", (False, True))
def test_package_source_missing_or_bytecode_only_root_refuses(tmp_path, missing):
    root = tmp_path / "package"
    if not missing:
        root.mkdir()
        (root / "ignored.pyc").write_bytes(b"bytecode")
    message = "cannot read package root" if missing else "found no files under"
    with pytest.raises(RuntimeError, match=message):
        cache._production_cache_source_sha256(root)


def test_package_source_preserves_read_error_and_cause(tmp_path, monkeypatch):
    root, _ = _fixture(tmp_path, b"binary")
    read = Path.read_bytes

    def failing(path):
        if path == root / "lattice.tbl":
            raise OSError("synthetic read failure")
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", failing)
    with pytest.raises(RuntimeError, match="production source identity cannot read lattice.tbl") as error:
        cache._production_cache_source_sha256(root)
    assert isinstance(error.value.__cause__, OSError)
    assert str(error.value.__cause__) == "synthetic read failure"


def test_package_source_preserves_strict_utf8_name_refusal(tmp_path):
    root = tmp_path / "package"
    root.mkdir()
    (root / "bad_\udcff.py").write_bytes(b"source")
    with pytest.raises(UnicodeEncodeError):
        cache._production_cache_source_sha256(root)


def test_package_source_recent_writes_name_the_newest_hashed_inputs(tmp_path):
    """A digest mismatch must be diagnosable by file, not only by digest (#2218)."""
    root, _ = _fixture(tmp_path, b"binary")
    os.utime(root / "lattice.tbl", (2_000_000_000, 2_000_000_000))
    os.utime(root / "nested" / "é.bin", (1_999_999_999, 1_999_999_999))
    report = cache._production_cache_recent_writes(root, limit=2)
    assert report.startswith(f"5 hashed files under {root}; newest: ")
    assert "lattice.tbl (3B, mtime 2000000000.000)" in report
    assert "nested/é.bin (6B, mtime 1999999999.000)" in report
    # The diagnosis and the digest share one filter: interpreter-only files
    # are never named, so they can never masquerade as the writer.
    assert "__pycache__" not in report and ".pyc" not in report and ".pyo" not in report


@pytest.mark.parametrize("payload", (b"", b"\x00\xff\r\nUTF-8:\xc3\xa9"))
def test_one_pass_profile_aggregate_is_the_source_digest(tmp_path, payload):
    # The checkpoint manifest's write pass returns (aggregate, per-file) from
    # one read of the tree; its aggregate must be byte-identical to the
    # producer digest the identity seals (#2218).
    root, rows = _fixture(tmp_path, payload)
    aggregate, files = cache._production_cache_source_profile(root)
    assert aggregate == cache._production_cache_source_sha256(root)
    assert set(files) == {name for name, _ in rows}
    for name, raw in rows:
        assert files[name] == hashlib.sha256(raw).hexdigest()
