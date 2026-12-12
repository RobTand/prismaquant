"""CPU only. At most two publishing threads and 4 MiB of test payload per worker."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import errno
from hashlib import sha256
import json
import os
import stat
from threading import Barrier

import pytest

from prismaquant.artifact_store import SourceFence, publish_atomic


def digest(data):
    return sha256(data).hexdigest()


def test_source_fence_rejects_rewrite_with_restored_mtime_and_ctime_only_drift(tmp_path):
    path = tmp_path / "wire"
    path.write_bytes(b"original")
    before = path.stat()
    fence = SourceFence.capture(path)
    assert fence.signature == (before.st_dev, before.st_ino, 8, before.st_mtime_ns, before.st_ctime_ns)
    assert SourceFence.capture(path) == fence
    drift = replace(fence, signature=(*fence.signature[:4], before.st_ctime_ns - 1))
    with path.open("rb") as stream, pytest.raises(ValueError, match="changed"):
        drift.check_stat(path, stream)
    path.write_bytes(b"tampered")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert SourceFence.capture(path).signature[:4] == fence.signature[:4]
    assert SourceFence.capture(path).sha256 != fence.sha256


def test_publish_never_copies_across_devices(tmp_path, monkeypatch):
    def cross_device(*args, **kwargs):
        raise OSError(errno.EXDEV, "cross device")

    monkeypatch.setattr(os, "link", cross_device)
    with pytest.raises(OSError) as error:
        publish_atomic(tmp_path, b"data", name="output")
    assert error.value.errno == errno.EXDEV and not list(tmp_path.iterdir())


@pytest.mark.parametrize("second", [b"first", b"other"])
def test_contested_publish_verifies_winner_and_never_replaces(tmp_path, monkeypatch, second):
    link, ready = os.link, Barrier(2)

    def compete(*args, **kwargs):
        ready.wait(timeout=30)
        return link(*args, **kwargs)

    monkeypatch.setattr(os, "link", compete)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(publish_atomic, tmp_path, data, name="key") for data in (b"first", second)]
    target = tmp_path / "key"
    winner = target.read_bytes()
    assert winner in (b"first", second)
    for data, result in zip((b"first", second), futures, strict=True):
        if data == winner:
            assert result.result() == dict(path="key", byte_count=5, sha256=digest(winner))
        else:
            with pytest.raises(ValueError, match="conflicting artifact"):
                result.result()
    assert list(tmp_path.iterdir()) == [target]


def test_publish_orders_syncs_and_removes_failed_stages(tmp_path, monkeypatch):
    target, synced, sync = tmp_path / "key", [], os.fsync

    def observe(fd):
        directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        synced.append((directory, target.read_bytes() if target.exists() else None))
        sync(fd)

    def aborted():
        yield b"partial"
        raise RuntimeError("interrupted")

    monkeypatch.setattr(os, "fsync", observe)
    with pytest.raises(RuntimeError, match="interrupted"):
        publish_atomic(tmp_path, aborted(), name="key")
    with pytest.raises(ValueError, match="SHA-256"):
        publish_atomic(tmp_path, b"x", name="key", sha256=digest(b"y"))
    assert not list(tmp_path.iterdir())
    publish_atomic(tmp_path, b"complete", name="key")
    assert synced == [(False, None), (True, b"complete")]
    assert not target.stat().st_mode & 0o222


def test_direct_key_binds_flat_roles_to_the_same_canonical_bytes():
    from prismaquant.dag_identity import compute_node_key

    pins = {"trials": "b" * 64, "census": "b" * 64}
    expected = digest(b'{"input_pins":{"census":"' + b'b' * 64 + b'","trials":"' + b'b' * 64
                      + b'"},"spec_digest":"' + b'a' * 64 + b'","stage":"join"}')
    assert compute_node_key("join", "a" * 64, pins) == expected
    assert compute_node_key("join", "a" * 64, {"census": "b" * 64}) != compute_node_key(
        "join", "a" * 64, {"trials": "b" * 64})
    with pytest.raises(ValueError):
        compute_node_key("join", "a" * 64, "b" * 64)


def test_parallel_tree_digest_matches_reference_and_fences_mutation(tmp_path, monkeypatch):
    from pathlib import Path
    from prismaquant import catalog_rs
    from prismaquant.artifact_store import artifact_tree_sha256

    (tmp_path / "empty").mkdir()
    for name in ("a", "b"):
        (tmp_path / name).write_bytes(name.encode())
    monkeypatch.setattr(catalog_rs, "rs_hash_files_parallel", lambda _: None)
    expected = artifact_tree_sha256(tmp_path)
    calls = []

    def batch(entries):
        calls.append([Path(item[0]).name for item in entries])
        hashes = [digest(Path(path).read_bytes()) for path, *_ in entries]
        if len(calls) == 2:
            (tmp_path / "a").write_bytes(b"replaced")
        return hashes

    monkeypatch.setattr(catalog_rs, "rs_hash_files_parallel", batch)
    assert artifact_tree_sha256(tmp_path) == expected and calls == [["a", "b"]]
    with pytest.raises(ValueError, match="changed entry"):
        artifact_tree_sha256(tmp_path)
