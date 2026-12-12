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

from prismaquant.artifact_store import ArtifactKey, ArtifactStore, SourceFence, publish_atomic, tree_digest


def digest(data):
    return sha256(data).hexdigest()


def test_dag_key_and_campaign_pin(tmp_path):
    pins = {"é": "2" * 64, "probe": "3" * 64}
    key = ArtifactKey.from_pins("join", "1" * 64, pins)
    identity = dict(stage="join", input_pins=pins, spec_digest="1" * 64)
    expected = digest(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode())
    pins.clear()
    store = ArtifactStore(tmp_path)
    assert store.path(key) == tmp_path / expected
    pin = store.publish(key, iter([b"ab", b"cd"]), byte_count=4, sha256=digest(b"abcd"))
    assert pin == dict(path=expected, sha256=digest(b"abcd"), byte_count=4)
    assert (tmp_path / pin["path"]).read_bytes() == b"abcd"
    other = ArtifactKey("join", "1" * 64, {"é": "4" * 64})
    assert other.node_key != key.node_key
    with pytest.raises(ValueError, match="declared size"):
        store.publish(other, b"123456789", byte_count=8)
    assert not store.path(other).exists()
    with pytest.raises(ValueError):
        ArtifactKey("join", "A" * 64, "1" * 64)


def test_source_fence_rejects_rewrite_with_restored_mtime_and_ctime_only_drift(tmp_path):
    path = tmp_path / "wire"
    path.write_bytes(b"original")
    before = path.stat()
    fence = SourceFence.capture(path)
    assert fence.signature == (before.st_dev, before.st_ino, 8, before.st_mtime_ns, before.st_ctime_ns)
    fence.verify(path)
    drift = replace(fence, signature=(*fence.signature[:4], before.st_ctime_ns - 1))
    with pytest.raises(ValueError, match="fence"):
        drift.verify(path)
    path.write_bytes(b"tampered")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert SourceFence.capture(path).signature[:4] == fence.signature[:4]
    with pytest.raises(ValueError, match="fence"):
        fence.verify(path)


def test_link_is_same_inode_or_fails_without_copy(tmp_path, monkeypatch):
    source, target = tmp_path / "wire", tmp_path / "alias"
    source.write_bytes(b"payload")
    linked = SourceFence.capture(source).link(source, target)
    assert source.samefile(target)
    linked.verify(source)

    def cross_device(*args, **kwargs):
        raise OSError(errno.EXDEV, "cross device")

    monkeypatch.setattr(os, "link", cross_device)
    for operation in (lambda: linked.link(source, tmp_path / "copy"),
                      lambda: publish_atomic(tmp_path, b"data", name="output")):
        with pytest.raises(OSError) as error:
            operation()
        assert error.value.errno == errno.EXDEV
    assert set(tmp_path.iterdir()) == {source, target}


def test_link_refuses_a_source_swap_before_publishing_the_alias(tmp_path, monkeypatch):
    source, replacement, target = (tmp_path / name for name in ("source", "new", "alias"))
    source.write_bytes(b"old")
    replacement.write_bytes(b"new")
    fence, link = SourceFence.capture(source), os.link

    def swap(src, dest, **kwargs):
        replacement.replace(source)
        link(src, dest, **kwargs)

    monkeypatch.setattr(os, "link", swap)
    with pytest.raises(ValueError, match="source changed"):
        fence.link(source, target)
    assert list(tmp_path.iterdir()) == [source]
    assert source.read_bytes() == b"new"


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


def test_tree_recovery_and_contested_install_never_replace_winner(tmp_path):
    store = ArtifactStore(tmp_path)
    stage = tmp_path / "stage"
    (stage / "inner").mkdir(parents=True)
    (stage / "inner/pin").write_bytes(b"first")
    expected = tree_digest(stage)
    winner = store.install(stage, "result", expected)
    assert store.install(stage, "result", expected) == winner
    (stage / "inner").mkdir(parents=True)
    (stage / "inner/pin").write_bytes(b"other")
    with pytest.raises(ValueError, match="conflicting"):
        store.install(stage, "result", tree_digest(stage))
    assert (winner / "inner/pin").read_bytes() == b"first"
    assert (stage / "inner/pin").read_bytes() == b"other"
    (winner / "inner/pin").unlink()
    with pytest.raises(ValueError, match="conflicting"):
        store.install(tmp_path / "gone", "result", expected)
    (stage / "loop").symlink_to(stage)
    with pytest.raises(ValueError, match="regular"):
        tree_digest(stage)


def test_direct_key_binds_flat_roles_to_the_same_canonical_bytes():
    from prismaquant.dag_protocol import compute_node_key

    pins = {"trials": "b" * 64, "census": "b" * 64}
    expected = digest(b'{"input_pins":{"census":"' + b'b' * 64 + b'","trials":"' + b'b' * 64
                      + b'"},"spec_digest":"' + b'a' * 64 + b'","stage":"join"}')
    assert compute_node_key("join", "a" * 64, pins) == expected
    assert ArtifactKey("join", "a" * 64, pins).node_key == expected
    assert ArtifactKey.from_pins("join", "a" * 64, pins).node_key == expected
    assert ArtifactKey("join", "a" * 64, {"trials": "b" * 64}).node_key != expected
    assert compute_node_key("join", "a" * 64, {"census": "b" * 64}) != compute_node_key(
        "join", "a" * 64, {"trials": "b" * 64})
    with pytest.raises(ValueError):
        ArtifactKey("join", "a" * 64, "b" * 64)
