"""Parallel source hashing preserves serial identities, cache bytes and failures."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from prismaquant import streamed_model_identity as model_identity
from prismaquant.digests import file_sha256hex

_SHARDS = 6


def _write_checkpoint(tmp_path: Path, *, stride: int = 1) -> tuple[Path, list[Path]]:
    root = tmp_path / "ckpt"
    root.mkdir()
    paths = [root / f"model-{i:05d}-of-{_SHARDS:05d}.safetensors" for i in range(1, _SHARDS + 1)]
    for i, path in enumerate(paths, 1):
        path.write_bytes(bytes([i]) * (i * stride + i - 1))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {f"t{i}": path.name for i, path in enumerate(paths)}}),
        encoding="utf-8",
    )
    (root / "config.json").write_text('{"model_type": "fixture"}', encoding="utf-8")
    return root, paths


def _identity(root: Path, monkeypatch, threads: int, cache: Path | None = None):
    monkeypatch.setenv("PRISMAQUANT_SOURCE_HASH_THREADS", str(threads))
    return model_identity.build_source_checkpoint_identity(root, digest_cache_path=cache)


def test_parallel_identity_equals_forced_serial(tmp_path, monkeypatch):
    # The larger shards cross the production 16 MiB read boundary.
    root, _ = _write_checkpoint(tmp_path, stride=5 * 1024 * 1024)
    serial_cache = tmp_path / "serial_cache.json"
    parallel_cache = tmp_path / "parallel_cache.json"

    serial = _identity(root, monkeypatch, 1, serial_cache)
    parallel = _identity(root, monkeypatch, 4, parallel_cache)

    assert parallel == serial
    assert json.dumps(parallel, sort_keys=True) == json.dumps(serial, sort_keys=True)
    assert [row["name"] for row in parallel["shards"]] == sorted(
        row["name"] for row in serial["shards"]
    )
    assert len(parallel["shards"]) == _SHARDS
    assert parallel_cache.read_bytes() == serial_cache.read_bytes()


def test_partial_cache_hits_merge_in_order(tmp_path, monkeypatch):
    """Hits and misses interleave; misses fill their own slots."""
    root, paths = _write_checkpoint(tmp_path)
    cache = tmp_path / "cache.json"
    reference = _identity(root, monkeypatch, 1, cache)

    payload = json.loads(cache.read_text(encoding="utf-8"))
    payload["entries"] = payload["entries"][::2]  # keep every other shard
    cache.write_text(json.dumps(payload), encoding="utf-8")
    hashed: list[str] = []
    real = model_identity._file_sha256

    def recording(path):
        hashed.append(Path(path).name)
        return real(path)

    monkeypatch.setattr(model_identity, "_file_sha256", recording)
    assert _identity(root, monkeypatch, 4, cache) == reference
    shard_reads = sorted(n for n in hashed if n.endswith(".safetensors"))
    assert shard_reads == [p.name for p in paths[1::2]]


def test_parallel_path_really_runs_concurrently(tmp_path, monkeypatch):
    """Two shard reads must reach the barrier together."""
    root, _ = _write_checkpoint(tmp_path)
    barrier = threading.Barrier(2, timeout=30)
    real = model_identity._file_sha256

    def gated(path):
        if Path(path).name.endswith(".safetensors"):
            barrier.wait()
        return real(path)

    monkeypatch.setattr(model_identity, "_file_sha256", gated)
    _identity(root, monkeypatch, 2)


def test_shard_mutated_mid_hash_is_refused_in_parallel(tmp_path, monkeypatch):
    root, paths = _write_checkpoint(tmp_path)
    target = paths[3]
    real = model_identity._file_sha256

    def mutating(path):
        digest = real(path)
        if Path(path) == target.resolve():
            # A same-size in-place rewrite: only ctime/mtime can tell.
            with target.open("r+b") as handle:
                handle.write(b"\xff")
        return digest

    monkeypatch.setattr(model_identity, "_file_sha256", mutating)
    with pytest.raises(RuntimeError, match="changed while hashing") as excinfo:
        _identity(root, monkeypatch, 4, tmp_path / "cache.json")
    assert target.name in str(excinfo.value)
    assert not (tmp_path / "cache.json").exists()


def test_first_failure_in_sorted_order_is_raised(tmp_path, monkeypatch):
    """The later shard finishes (and fails) first; the earlier one still wins."""
    root, paths = _write_checkpoint(tmp_path)
    early, late = paths[1].resolve(), paths[4].resolve()
    late_failed = threading.Event()
    real = model_identity._file_sha256

    def failing(path):
        path = Path(path)
        if path == early:
            assert late_failed.wait(30)
            raise OSError(f"early read failed: {path.name}")
        if path == late:
            try:
                raise OSError(f"late read failed: {path.name}")
            finally:
                late_failed.set()
        return real(path)

    monkeypatch.setattr(model_identity, "_file_sha256", failing)
    for _ in range(3):
        late_failed.clear()
        with pytest.raises(OSError, match="early read failed"):
            _identity(root, monkeypatch, _SHARDS)


def test_thread_override_and_default(monkeypatch):
    monkeypatch.setenv("PRISMAQUANT_SOURCE_HASH_THREADS", "3")
    assert model_identity.source_identity_hash_threads() == 3
    monkeypatch.setenv("PRISMAQUANT_SOURCE_HASH_THREADS", "0")
    assert model_identity.source_identity_hash_threads() == 1
    monkeypatch.delenv("PRISMAQUANT_SOURCE_HASH_THREADS")
    assert model_identity.source_identity_hash_threads() == len(os.sched_getaffinity(0))


def test_sha256_files_equals_serial_digests_in_input_order(tmp_path, monkeypatch):
    _, paths = _write_checkpoint(tmp_path, stride=5 * 1024 * 1024)
    paths = paths[::-1]
    serial = [file_sha256hex(path) for path in paths]
    for threads in (1, 4):
        monkeypatch.setenv("PRISMAQUANT_SOURCE_HASH_THREADS", str(threads))
        assert model_identity.sha256_files(paths) == serial


def test_sha256_files_workers_follow_cpu_affinity(tmp_path, monkeypatch):
    _, paths = _write_checkpoint(tmp_path)
    monkeypatch.delenv("PRISMAQUANT_SOURCE_HASH_THREADS", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1})
    barrier = threading.Barrier(2, timeout=30)
    workers = set()
    real = model_identity._file_sha256

    def gated(path):
        workers.add(threading.current_thread().name)
        barrier.wait()
        return real(path)

    monkeypatch.setattr(model_identity, "_file_sha256", gated)
    assert model_identity.sha256_files(paths) == [file_sha256hex(path) for path in paths]
    assert len(workers) == 2


def test_sha256_files_refuses_a_missing_file(tmp_path):
    _, paths = _write_checkpoint(tmp_path)
    paths[2].unlink()
    with pytest.raises(FileNotFoundError):
        model_identity.sha256_files(paths)
