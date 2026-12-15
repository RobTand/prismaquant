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


def test_parallel_tree_digest_matches_reference_and_fences_mutation(tmp_path):
    from pathlib import Path
    from prismaquant.artifact_store import artifact_tree_sha256

    (tmp_path / "empty").mkdir()
    for name in ("a", "b"):
        (tmp_path / name).write_bytes(name.encode())
    expected = artifact_tree_sha256(tmp_path)
    calls = []

    def batch(entries):
        calls.append([Path(item[0]).name for item in entries])
        hashes = [digest(Path(path).read_bytes()) for path, *_ in entries]
        if len(calls) == 2:
            (tmp_path / "a").write_bytes(b"replaced")
        return hashes

    assert artifact_tree_sha256(tmp_path, hash_files=batch) == expected and calls == [["a", "b"]]
    with pytest.raises(ValueError, match="changed entry"):
        artifact_tree_sha256(tmp_path, hash_files=batch)


def test_revision_aliases_share_one_digest_and_keep_independent_names(tmp_path):
    from pathlib import Path
    from prismaquant.artifact_store import artifact_tree_sha256

    catalog, revision = tmp_path / "catalog", tmp_path / "release"
    catalog.mkdir()
    revision.mkdir()
    (revision / "empty").mkdir()
    publish_atomic(catalog, b"weights", name="rows")
    alias = revision / "rows"
    alias.hardlink_to(catalog / "rows")
    reference = artifact_tree_sha256(tmp_path)
    seen = []

    def batch(entries):
        seen.extend(path for path, *_ in entries)
        return [digest(Path(path).read_bytes()) for path, *_ in entries]

    assert artifact_tree_sha256(tmp_path, hash_files=batch) == reference
    assert seen == [str(catalog / "rows")]
    (revision / "empty").rmdir()
    assert artifact_tree_sha256(tmp_path) != reference

    def substitute(entries):
        hashes = batch(entries)
        alias.unlink()
        alias.write_bytes(b"changed")
        return hashes

    with pytest.raises(ValueError, match="changed"):
        artifact_tree_sha256(tmp_path, hash_files=substitute)
    alias.unlink()
    alias.symlink_to(catalog / "rows")
    with pytest.raises(ValueError, match="regular"):
        artifact_tree_sha256(tmp_path)


def test_sealing_does_not_change_a_writable_shared_source(tmp_path):
    from prismaquant.artifact_store import artifact_tree_sha256

    output = tmp_path / "private"
    output.mkdir()
    source = tmp_path / "source"
    source.write_bytes(b"same")
    source.chmod(0o644)
    (output / "rows").hardlink_to(source)
    with pytest.raises(ValueError, match="conflicting"):
        publish_atomic(output, b"same", name="rows")
    try:
        with pytest.raises(ValueError, match="writable hard link"):
            artifact_tree_sha256(output, seal=True)
        assert source.stat().st_mode & 0o200
        source.chmod(0o444)
        expected = digest(b'{"rows":["file","' + digest(b"same").encode() + b'"]}')
        assert artifact_tree_sha256(output, sync=True, seal=True) == expected
    finally:
        output.chmod(0o755)


def test_tree_fingerprint_reads_no_body_and_keys_on_paths_and_sizes(tmp_path, monkeypatch):
    from prismaquant import artifact_store
    from prismaquant.artifact_store import artifact_tree_fingerprint, artifact_tree_sha256

    root = tmp_path / "stage"
    (root / "empty").mkdir(parents=True)
    (root / "rows").write_bytes(b"weights")
    content = artifact_tree_sha256(root)
    with monkeypatch.context() as blocked:
        blocked.setattr(artifact_store, "regular_file", lambda *a, **k: pytest.fail("read a file body"))
        expected = artifact_tree_fingerprint(root)
    assert artifact_tree_fingerprint(root, sync=True) == expected
    # Same paths and sizes: the fingerprint is equal, the release content digest is not.
    (root / "rows").write_bytes(b"WEIGHTS")
    assert artifact_tree_fingerprint(root) == expected and artifact_tree_sha256(root) != content
    for change in ("size", "name", "directory"):  # each change against its own clean tree
        clean = artifact_tree_fingerprint(root)
        if change == "size":
            (root / "rows").write_bytes(b"weights!")
        elif change == "name":
            (root / "rows").rename(root / "renamed")
        else:
            (root / "empty").rmdir()
        assert artifact_tree_fingerprint(root) != clean
    # A file truncated in place during the walk leaves the directory unchanged. The second stat sees it.
    lstat = os.lstat
    def truncate_after_stat(name, *args, **kwargs):
        info = lstat(name, *args, **kwargs)
        if name == "renamed" and info.st_size:
            os.truncate(root / "renamed", 0)
        return info
    with monkeypatch.context() as patch:
        patch.setattr(artifact_store.os, "lstat", truncate_after_stat)
        with pytest.raises(ValueError, match="tree changed during fingerprint"):
            artifact_tree_fingerprint(root)
    for kind in ("symlink", "fifo"):
        other = root / kind
        other.symlink_to(root / "renamed") if kind == "symlink" else os.mkfifo(other)
        with pytest.raises(ValueError, match="regular"):
            artifact_tree_fingerprint(root)
        other.unlink()
