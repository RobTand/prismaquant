"""Dev-portable source-identity reuse across hosts (PQ #843).

The stat fingerprint keys cached digests on host-local ``st_dev``.
The tests use local fixture shards to check cache reuse and rehashes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from prismaquant import streamed_identity_cache, streamed_model_identity as cs_identity
from prismaquant.streamed_model_identity import (
    build_source_checkpoint_identity,
    stat_fingerprint_reusable,
    validate_cached_streamed_model_identity,
)
import os
import threading
from prismaquant import streamed_model_identity as model_identity
from prismaquant.digests import file_sha256hex
import copy
import sys
import torch
from safetensors.torch import save
from prismaquant import streamed_model_identity as cost_streaming_identity
from prismaquant import calibration_capture_cache as cc
from prismaquant.digests import canonical_json_sha256


DEV_ENV = "PRISMAQUANT_DEV_MODE"


def _fingerprint(**overrides):
    base = {"path": "/mnt/shared/model/a.safetensors", "device": 64,
            "inode": 1368, "size": 5368221856, "mtime_ns": 1788063368825961508,
            "ctime_ns": 1788063368825961508}
    base.update(overrides)
    return base


def _dev_on(monkeypatch):
    monkeypatch.setenv(DEV_ENV, "1")


def _dev_off(monkeypatch):
    monkeypatch.setenv(DEV_ENV, "0")


# -- the shared predicate ------------------------------------------------

@pytest.mark.parametrize("field,value", [
    ("device", 75),  # the cross-host case: same file, other mount
])
def test_device_only_difference_reuses_in_dev(monkeypatch, field, value):
    _dev_on(monkeypatch)
    assert stat_fingerprint_reusable(_fingerprint(), _fingerprint(**{field: value}))


def _filesystem(monkeypatch, fstype):
    monkeypatch.setattr(streamed_identity_cache, "_mount_filesystem_type", lambda _path: fstype)


def test_device_only_difference_is_strict_in_certified(monkeypatch):
    _dev_off(monkeypatch)
    _filesystem(monkeypatch, "ext4")
    assert not stat_fingerprint_reusable(_fingerprint(), _fingerprint(device=75))


@pytest.mark.parametrize("fstype", ["nfs", "nfs4"])
def test_two_nfs_mounts_of_one_object_reuse_in_certified(monkeypatch, fstype):
    """PQ #1363: the pool export read st_dev 64 on one mount and 66 on
    another with identical inode, size, mtime and ctime on all 120 shards.
    On NFS the device number names the client's mount, so certified mode
    admits it, and says it was a mount difference rather than dev mode."""
    _dev_off(monkeypatch)
    _filesystem(monkeypatch, fstype)
    assert cs_identity.stat_fingerprint_reuse(_fingerprint(device=66), _fingerprint()) == "mount"
    assert cs_identity.stat_fingerprint_reuse(_fingerprint(), _fingerprint()) == "exact"
    _dev_on(monkeypatch)
    assert cs_identity.stat_fingerprint_reuse(_fingerprint(device=66), _fingerprint()) == "mount"
    _filesystem(monkeypatch, "ext4")
    assert cs_identity.stat_fingerprint_reuse(_fingerprint(device=66), _fingerprint()) == "dev"


@pytest.mark.parametrize("field,value", [
    ("size", 5368221857), ("mtime_ns", 1788063368825961509),
    ("ctime_ns", 1788063368825961509)])
def test_certified_swapped_object_refuses_on_nfs(monkeypatch, field, value):
    _filesystem(monkeypatch, 'nfs4')
    _dev_off(monkeypatch)
    for device in (64, 66):
        assert cs_identity.stat_fingerprint_reuse(
            _fingerprint(device=device, **{field: value}), _fingerprint()) is None


def test_mountinfo_names_the_longest_mount_holding_the_path(monkeypatch, tmp_path):
    info = tmp_path / "mountinfo"
    info.write_text("\n".join([
        "22 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw",
        "95 22 0:64 / /pq1363/shared rw,relatime shared:50 - nfs4 dl380g10:/pool rw",
        "96 95 0:65 / /pq1363/shared/local\\040disk rw - ext4 /dev/sdb1 rw",
        "97 22 0:66 /pool/pq1363-models /pq1363-models rw - nfs4 dl380g10:/pool rw",
        "not a mountinfo line",
    ]) + "\n")
    monkeypatch.setattr(streamed_identity_cache, "_MOUNTINFO", info)
    assert cs_identity._mount_filesystem_type("/pq1363/shared/pq1363-models/a.safetensors") == "nfs4"
    assert cs_identity._mount_filesystem_type("/pq1363/shared") == "nfs4"
    assert cs_identity._mount_filesystem_type("/pq1363/shared/local disk/a") == "ext4"
    assert cs_identity._mount_filesystem_type("/pq1363/sharedx/a") == "ext4"
    assert cs_identity._mount_filesystem_type("/pq1363-models/GLM/a.safetensors") == "nfs4"
    assert cs_identity.device_number_is_client_local("/pq1363-models/GLM/a.safetensors")
    assert not cs_identity.device_number_is_client_local("/home/rob/a")
    monkeypatch.setattr(streamed_identity_cache, "_MOUNTINFO", tmp_path / "missing")
    assert cs_identity._mount_filesystem_type("/pq1363/shared/a") is None
    assert not cs_identity.device_number_is_client_local("/pq1363/shared/a")


@pytest.mark.parametrize("field,value", [
    ("path", "/mnt/shared/model/b.safetensors"),
    ("inode", 1369),
    ("size", 5368221857),
    ("mtime_ns", 1788063368825961509),
    ("ctime_ns", 1788063368825961509),
    ("device", "64"),
    ("device", True),
])
def test_byte_reuse_never_admits_object_or_malformed_stat_drift(monkeypatch, field, value):
    live, cached = _fingerprint(), _fingerprint(**{field: value})
    for dev in (_dev_on, _dev_off):
        dev(monkeypatch)
        assert not cs_identity.stat_fingerprint_reusable(live, cached)
        assert not cs_identity.stat_fingerprint_reusable(live, 'not-a-dict')


def test_malformed_fingerprints_never_reuse(monkeypatch):
    """Missing fields, extra fields, and empty rows never match -- a
    missing field is not a match and an extra field could carry mutation
    signal no comparison reads."""
    full = _fingerprint()
    missing = {key: value for key, value in full.items() if key != "device"}
    extra = dict(full, provenance="elsewhere")
    for live, cached in ((full, missing), (missing, full), (full, extra),
                         (extra, full), ({}, {}), (full, None)):
        _dev_on(monkeypatch)
        assert not stat_fingerprint_reusable(live, cached)
        _dev_off(monkeypatch)
        assert not stat_fingerprint_reusable(live, cached)


# -- build-level reuse (fixture checkpoint, mocked hashing) ---------------

def _checkpoint(root):
    root.mkdir()
    shards = {}
    for name, payload in (("a.safetensors", b"a" * 65536),
                          ("b.safetensors", b"b" * 131072)):
        path = root / name
        path.write_bytes(payload)
        shards[name] = path
    return root, shards


@pytest.fixture
def checkpoint(tmp_path):
    return _checkpoint(tmp_path / "model")


def _runner(shard_paths, *, config=None):
    return SimpleNamespace(
        model=SimpleNamespace(config=config or SimpleNamespace(
            to_dict=lambda: {"model_type": "fixture"})),
        context=SimpleNamespace(
            weight_ckpt={},
            weight_shard={name: str(path)
                          for name, path in shard_paths.items()}))


def _build_cache(root, shards):
    """First build (certified, real tiny-figure hashes) to seed a cache."""
    cache = root / "identity-cache.json"
    runner = _runner(shards)
    identity = cs_identity.build_streamed_model_identity(
        runner, str(root), identity_cache_path=cache)
    assert cache.is_file()
    return identity


@pytest.fixture(scope="module")
def seeded_checkpoint(tmp_path_factory):
    root, shards = _checkpoint(tmp_path_factory.mktemp("identity") / "model")
    with pytest.MonkeyPatch.context() as patch:
        _dev_off(patch)
        initial = _build_cache(root, shards)
    return root, tuple(shards.items()), (root / "identity-cache.json").read_bytes(), json.dumps(initial)


def _retarget_device(cache_path):
    payload = json.loads(cache_path.read_text())
    device = payload["fingerprints"][0]["device"] + 1000
    for row in payload["fingerprints"]:
        row["device"] = device
    cache_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def _refusing_hash(monkeypatch):
    """Refuse shard payload hashes; metadata kilobytes still hash for real."""
    real = cs_identity._file_sha256

    def _refuse(path):
        if str(path).endswith(".safetensors"):
            raise AssertionError(f"payload hash called for {path}")
        return real(path)
    monkeypatch.setattr(cs_identity, "_file_sha256", _refuse)


def _counting_hash(monkeypatch):
    """Count shard payload hashes; metadata kilobytes still hash for real."""
    calls = []
    real = cs_identity._file_sha256

    def _count(path):
        if str(path).endswith(".safetensors"):
            calls.append(str(path))
        return real(path)
    monkeypatch.setattr(cs_identity, "_file_sha256", _count)
    return calls

@pytest.mark.parametrize('value', [None, '', '1', 'true', '00'])
@pytest.mark.parametrize('field', ['device', 'inode', 'size', 'mtime_ns', 'ctime_ns'])
def test_dev_stat_drift_reuses_stored_source_without_hashing(monkeypatch, seeded_checkpoint, tmp_path, capsys, value, field):
    root, shards, cache_bytes, initial_json = seeded_checkpoint
    cache = tmp_path / 'identity-cache.json'
    first = json.loads(initial_json)
    payload = json.loads(cache_bytes)
    for row in payload['fingerprints']:
        row[field] += 1
    cache.write_text(json.dumps(payload))
    if value is None:
        monkeypatch.delenv(DEV_ENV, raising=False)
    else:
        monkeypatch.setenv(DEV_ENV, value)
    _refusing_hash(monkeypatch)
    before = cache.read_bytes()
    identity = cs_identity.build_streamed_model_identity(_runner(dict(shards)), str(root), identity_cache_path=cache)
    assert cache.read_bytes() == before
    assert {key: identity[key] for key in first} == first
    assert identity['dev_uncertified'] is True
    assert '[DEV-MODE]' in capsys.readouterr().out


def test_dev_reuses_across_device_difference_without_hashing(
        monkeypatch, checkpoint):
    root, shards = checkpoint
    cache = root / "identity-cache.json"
    first = _build_cache(root, shards)
    _retarget_device(cache)
    _dev_on(monkeypatch)
    _refusing_hash(monkeypatch)
    runner = _runner(shards)
    identity = cs_identity.build_streamed_model_identity(
        runner, str(root), identity_cache_path=cache)
    assert identity["content_sha256"] == first["content_sha256"]
    assert [row["sha256"] for row in identity["shards"]] == [
        row["sha256"] for row in first["shards"]]


def test_certified_rehashes_across_device_difference(
        monkeypatch, checkpoint):
    root, shards = checkpoint
    cache = root / "identity-cache.json"
    _build_cache(root, shards)
    _retarget_device(cache)
    _dev_off(monkeypatch)
    calls = _counting_hash(monkeypatch)
    cs_identity.build_streamed_model_identity(
        _runner(shards), str(root), identity_cache_path=cache)
    assert len(calls) == len(shards)


def test_dev_stat_drift_keeps_old_identity_without_rehash(monkeypatch, checkpoint, capsys):
    root, shards = checkpoint
    cache = root/'identity-cache.json'
    first = _build_cache(root, shards)
    grown = root/sorted(shards)[0]
    grown.write_bytes(b'a' * 65537)
    _dev_on(monkeypatch)
    calls = _counting_hash(monkeypatch)
    identity = cs_identity.build_streamed_model_identity(
        _runner(shards), str(root), identity_cache_path=cache)
    assert calls == []
    assert {key: identity[key] for key in first} == first
    assert identity['dev_uncertified'] is True
    assert '[DEV-MODE]' in capsys.readouterr().out


def test_certified_still_rehashes_mutated_cache(monkeypatch, checkpoint):
    root, shards = checkpoint
    cache = root / "identity-cache.json"
    _build_cache(root, shards)
    names = sorted(shards)
    (root / names[0]).write_bytes(b"a" * 65537)
    _dev_off(monkeypatch)
    calls = _counting_hash(monkeypatch)
    cs_identity.build_streamed_model_identity(
        _runner(shards), str(root), identity_cache_path=cache)
    assert len(calls) == 1


def test_dev_missing_cache_warns_and_hashes(
        monkeypatch, checkpoint, capsys):
    root, shards = checkpoint
    _dev_on(monkeypatch)
    calls = _counting_hash(monkeypatch)
    cs_identity.build_streamed_model_identity(
        _runner(shards), str(root),
        identity_cache_path=root / "identity-cache.json")
    assert len(calls) == len(shards)
    assert "[DEV-MODE] source rehash of 196608 bytes" in capsys.readouterr().out


def test_certified_missing_cache_hashes(monkeypatch, checkpoint):
    root, shards = checkpoint
    _dev_off(monkeypatch)
    calls = _counting_hash(monkeypatch)
    cs_identity.build_streamed_model_identity(
        _runner(shards), str(root),
        identity_cache_path=root / "identity-cache.json")
    assert len(calls) == len(shards)


def test_dev_top_up_warns_and_hashes_only_new_shards(
        monkeypatch, tmp_path, capsys):
    root = tmp_path / "model"
    root.mkdir()
    shard_a = root / "a.safetensors"
    shard_a.write_bytes(b"a" * 65536)
    cache = root / "identity-cache.json"
    _dev_off(monkeypatch)
    cs_identity.build_streamed_model_identity(
        _runner({"a": shard_a}), str(root), identity_cache_path=cache)
    shard_b = root / "b.safetensors"
    shard_b.write_bytes(b"b" * 131072)
    _dev_on(monkeypatch)
    calls = _counting_hash(monkeypatch)
    cs_identity.build_streamed_model_identity(
        _runner({"a": shard_a, "b": shard_b}), str(root),
        identity_cache_path=cache)
    assert [Path(call).resolve() for call in calls] == [shard_b.resolve()]
    assert "[DEV-MODE] source rehash of 131072 bytes" in capsys.readouterr().out


def test_certified_top_up_hashes_only_new_shards(monkeypatch, tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    shard_a = root / "a.safetensors"
    shard_a.write_bytes(b"a" * 65536)
    cache = root / "identity-cache.json"
    cs_identity.build_streamed_model_identity(
        _runner({"a": shard_a}), str(root), identity_cache_path=cache)
    shard_b = root / "b.safetensors"
    shard_b.write_bytes(b"b" * 131072)
    _dev_off(monkeypatch)
    calls = _counting_hash(monkeypatch)
    identity = cs_identity.build_streamed_model_identity(
        _runner({"a": shard_a, "b": shard_b}), str(root),
        identity_cache_path=cache)
    assert len(calls) == 1
    assert [row["path"] for row in identity["shards"]] == [
        str(shard_a.resolve()), str(shard_b.resolve())]
    refreshed = json.loads(cache.read_text())["fingerprints"]
    assert {row["path"] for row in refreshed} == {
        str(shard_a.resolve()), str(shard_b.resolve())}


def test_dev_portable_reuse_is_stamped_uncertified(
        monkeypatch, checkpoint, capsys):
    root, shards = checkpoint
    cache = root / "identity-cache.json"
    _build_cache(root, shards)
    _retarget_device(cache)
    _dev_on(monkeypatch)
    _refusing_hash(monkeypatch)
    cs_identity.build_streamed_model_identity(
        _runner(shards), str(root), identity_cache_path=cache)
    assert "DEV-MODE" in capsys.readouterr().out


# -- digest-cache memo path ----------------------------------------------

def _write_index(root):
    index = {"metadata": {"total_size": 196608},
             "weight_map": {"a.weight": "a.safetensors",
                            "b.weight": "b.safetensors"}}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))


@pytest.fixture(scope="module")
def memo_root(tmp_path_factory):
    root, _ = _checkpoint(tmp_path_factory.mktemp("source-memo") / "ckpt")
    _write_index(root)
    (root / "config.json").write_text(json.dumps({"model_type": "fixture"}))
    return root


@pytest.fixture(scope="module")
def memo_shards(memo_root):
    paths = (memo_root / "a.safetensors", memo_root / "b.safetensors")
    return tuple((path, hashlib.sha256(path.read_bytes()).hexdigest()) for path in paths)


def test_digest_cache_memo_reuses_across_device_in_dev(
        monkeypatch, tmp_path, memo_root, memo_shards):
    cache_path = tmp_path / "digest-cache.json"
    entries = []
    for path, digest in memo_shards:
        moved = cs_identity._streamed_identity_stat_fingerprint(path)
        moved["device"] += 1000
        entries.append({"fingerprint": moved, "sha256": digest})
    cache_path.write_text(json.dumps(
        {"schema": "prismaquant.source_checkpoint.digest_cache.v1",
         "entries": entries}))
    _dev_on(monkeypatch)
    _refusing_hash(monkeypatch)
    identity = build_source_checkpoint_identity(
        str(memo_root), digest_cache_path=cache_path)
    assert [row["sha256"] for row in identity["shards"]] == [
        digest for _, digest in memo_shards]


def test_digest_cache_memo_stays_strict_in_certified(
        monkeypatch, tmp_path, memo_root):
    root = memo_root
    cache_path = tmp_path / "digest-cache.json"
    live = [cs_identity._streamed_identity_stat_fingerprint(root / name)
            for name in ("a.safetensors", "b.safetensors")]
    entries = []
    for fingerprint in live:
        moved = dict(fingerprint)
        moved["device"] = fingerprint["device"] + 1000
        entries.append({"fingerprint": moved, "sha256": "0" * 64})
    cache_path.write_text(json.dumps(
        {"schema": "prismaquant.source_checkpoint.digest_cache.v1",
         "entries": entries}))
    _dev_off(monkeypatch)
    calls = _counting_hash(monkeypatch)
    build_source_checkpoint_identity(str(root), digest_cache_path=cache_path)
    assert len(calls) == 2


def test_digest_cache_memo_miss_warns_and_hashes_in_dev(
        monkeypatch, tmp_path, memo_root, memo_shards, capsys):
    cache_path = tmp_path / "digest-cache.json"
    path, digest = memo_shards[0]
    entries = [{"fingerprint": cs_identity._streamed_identity_stat_fingerprint(path),
                "sha256": digest}]
    cache_path.write_text(json.dumps(
        {"schema": "prismaquant.source_checkpoint.digest_cache.v1",
         "entries": entries}))
    _dev_on(monkeypatch)
    calls = _counting_hash(monkeypatch)
    identity = build_source_checkpoint_identity(
        str(memo_root), digest_cache_path=cache_path)
    assert [Path(call).resolve() for call in calls] == [
        (memo_root / "b.safetensors").resolve()]
    assert "[DEV-MODE] source rehash of 131072 bytes" in capsys.readouterr().out
    assert identity["shards"][1]["sha256"] == hashlib.sha256(
        b"b" * 131072).hexdigest()


def test_digest_cache_memo_none_path_warns_and_hashes_in_dev(
        monkeypatch, memo_root, capsys):
    """Omitting the cache path hides nothing: dev mode hashes every shard,
    as certified mode does, and prints the byte count first (PQ #1147)."""
    _dev_on(monkeypatch)
    calls = _counting_hash(monkeypatch)
    build_source_checkpoint_identity(str(memo_root), digest_cache_path=None)
    assert len(calls) == 2
    assert "[DEV-MODE] source rehash of 196608 bytes" in capsys.readouterr().out


def test_digest_cache_memo_none_path_hashes_in_certified(monkeypatch, memo_root):
    _dev_off(monkeypatch)
    calls = _counting_hash(monkeypatch)
    build_source_checkpoint_identity(str(memo_root), digest_cache_path=None)
    assert len(calls) == 2


@pytest.mark.parametrize("mutation", [
    "missing-device",
    "wrong-typed-device",
    "extra-unknown-field",
])
def test_digest_cache_memo_malformed_rows_never_reuse_in_dev(
        monkeypatch, tmp_path, memo_root, memo_shards, mutation, capsys):
    """A stored row without the exact six-field shape must never reuse --
    without the gate a device-less row would match every host's portable
    key. Every shard is hashed, with a ``[DEV-MODE]`` line; certified
    behavior is covered beside."""
    cache_path = tmp_path / "digest-cache.json"
    entries = []
    for path, digest in memo_shards:
        stored = cs_identity._streamed_identity_stat_fingerprint(path)
        if mutation == "missing-device":
            del stored["device"]
        elif mutation == "wrong-typed-device":
            stored["device"] = str(stored["device"])
        else:
            stored["provenance"] = "elsewhere"
        entries.append({"fingerprint": stored, "sha256": digest})
    cache_path.write_text(json.dumps(
        {"schema": "prismaquant.source_checkpoint.digest_cache.v1",
         "entries": entries}))
    _dev_on(monkeypatch)
    calls = _counting_hash(monkeypatch)
    identity = build_source_checkpoint_identity(
        str(memo_root), digest_cache_path=cache_path)
    assert len(calls) == 2
    assert "[DEV-MODE] source rehash of 196608 bytes" in capsys.readouterr().out
    assert [row["sha256"] for row in identity["shards"]] == [
        digest for _, digest in memo_shards]


def test_digest_cache_memo_malformed_rows_hash_in_certified(
        monkeypatch, tmp_path, memo_root):
    root = memo_root
    cache_path = tmp_path / "digest-cache.json"
    live = [cs_identity._streamed_identity_stat_fingerprint(root / name)
            for name in ("a.safetensors", "b.safetensors")]
    entries = []
    for fingerprint in live:
        stored = dict(fingerprint)
        del stored["device"]
        entries.append({"fingerprint": stored, "sha256": "0" * 64})
    cache_path.write_text(json.dumps(
        {"schema": "prismaquant.source_checkpoint.digest_cache.v1",
         "entries": entries}))
    _dev_off(monkeypatch)
    calls = _counting_hash(monkeypatch)
    build_source_checkpoint_identity(str(root), digest_cache_path=cache_path)
    assert len(calls) == 2


def test_build_none_path_warns_and_hashes_in_dev(
        monkeypatch, checkpoint, capsys):
    root, shards = checkpoint
    _dev_on(monkeypatch)
    calls = _counting_hash(monkeypatch)
    cs_identity.build_streamed_model_identity(
        _runner(shards), str(root), identity_cache_path=None)
    assert len(calls) == len(shards)
    assert "[DEV-MODE] source rehash of 196608 bytes" in capsys.readouterr().out


def test_build_none_path_hashes_in_certified(monkeypatch, checkpoint):
    root, shards = checkpoint
    _dev_off(monkeypatch)
    calls = _counting_hash(monkeypatch)
    cs_identity.build_streamed_model_identity(
        _runner(shards), str(root), identity_cache_path=None)
    assert len(calls) == len(shards)


# -- seed path -----------------------------------------------------------

def test_seed_copies_the_bound_cache_byte_identical(tmp_path):
    from prismaquant.joint_statistics_replay import seed_source_identity_cache
    source = tmp_path / "plan-cache.json"
    source.write_bytes(b'{"identity": "fixture"}')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    out_root = tmp_path / "run"
    out_root.mkdir()
    slot = seed_source_identity_cache(
        {"source_identity_cache": {"path": str(source), "sha256": digest}},
        out_root)
    assert slot == out_root / "source-identity.json"
    assert slot.read_bytes() == b'{"identity": "fixture"}'


def test_seed_refuses_a_different_preexisting_cache(tmp_path):
    from prismaquant.joint_statistics_replay import seed_source_identity_cache
    source = tmp_path / "plan-cache.json"
    source.write_bytes(b'{"identity": "fixture"}')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    out_root = tmp_path / "run"
    out_root.mkdir()
    (out_root / "source-identity.json").write_bytes(b"something else")
    with pytest.raises(Exception):
        seed_source_identity_cache(
            {"source_identity_cache": {"path": str(source),
                                       "sha256": digest}},
            out_root)


# -- validate path, end to end -------------------------------------------

def _validate_fixture(tmp_path):
    pytest.importorskip("transformers")
    try:
        from transformers import LlamaConfig
    except ImportError:
        pytest.skip("no LlamaConfig in installed transformers")
    root, shards = _checkpoint(tmp_path / "ckpt")
    config = SimpleNamespace(to_dict=LlamaConfig().to_dict)
    (root / "config.json").write_text(json.dumps(config.to_dict()))
    _write_index(root)
    cache = root / "identity-cache.json"
    cs_identity.build_streamed_model_identity(
        _runner(shards, config=config), str(root), identity_cache_path=cache)
    return root, cache


def test_validate_reuses_across_device_in_dev(monkeypatch, tmp_path):
    root, cache = _validate_fixture(tmp_path)
    payload = _retarget_device(cache)
    _dev_on(monkeypatch)
    _refusing_hash(monkeypatch)
    identity = validate_cached_streamed_model_identity(str(root), cache)
    assert identity["content_sha256"] == payload["identity"]["content_sha256"]


def test_validate_stays_strict_in_certified(monkeypatch, tmp_path):
    root, cache = _validate_fixture(tmp_path)
    _retarget_device(cache)
    _dev_off(monkeypatch)
    with pytest.raises(RuntimeError, match="[Dd]rift"):
        validate_cached_streamed_model_identity(str(root), cache)


# Moved from test_source_checkpoint_identity_parallel_hash (PQ #6031).
# Parallel source hashing preserves serial identities, cache bytes and failures.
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


# Moved from test_single_file_streamed_source_proof (PQ #6031).
# Complete single-file source coverage (PQ #1852, research prerequisite #275).
#
# Real CPU safetensors exercise the shared identity builder and adoption gate.
# The tiny runner is a unit-test double, never operational model evidence.
_TENSOR_NAMES = ("lm_head.weight", "model.layers.0.proj.weight", "model.mtp.layers.0.proj.weight")


@pytest.fixture(scope="module")
def single_file_bytes():
    return save({name: torch.ones(2, 2, dtype=torch.bfloat16) for name in _TENSOR_NAMES},
                metadata={"fixture": "single"})


@pytest.fixture
def single_file_source_checkpoint(tmp_path, single_file_bytes):
    root = tmp_path / "source"
    root.mkdir()
    (root / "config.json").write_text("{}")
    shard = root / "model.safetensors"
    shard.write_bytes(single_file_bytes)
    complete_map = dict.fromkeys(_TENSOR_NAMES, shard.name)
    # The live decoder intentionally omits the auxiliary MTP namespace.
    live_map = {name: name for name in _TENSOR_NAMES if ".mtp." not in name}
    runner = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(to_dict=lambda: {"model_type": "fixture"})),
        context=SimpleNamespace(
            weight_ckpt=live_map,
            weight_shard=dict.fromkeys(live_map, shard),
        ),
    )
    return root, runner, complete_map


def _build_single_file_proof_fixture(root, runner, directory):
    cache = directory / "identity.json"
    identity = cost_streaming_identity.build_streamed_model_identity(
        runner, str(root), identity_cache_path=cache
    )
    return cache, identity


def _adopt_single_file_proof_fixture(root, cache, *, source_files=None):
    if source_files is None:
        source_files = {"model.safetensors": cc.sha256(root / "model.safetensors")}
    return cc.streamed_identity_proof_digests(
        root, cache, source_files,
        live_stat=lambda name: (root / name).stat(),
        expected_sha256=cc.sha256(cache),
    )


def _reseal_single_file_proof_fixture(cache, checkpoint_map):
    """A deliberately edited, self-consistent unit-test proof; not real evidence."""
    record = json.loads(cache.read_text())
    identity = record["identity"]
    identity["checkpoint_weight_map"] = checkpoint_map
    value = {key: identity[key] for key in (
        "config", "weight_map", "shards", "checkpoint_weight_map"
    )}
    identity["content_sha256"] = canonical_json_sha256(
        value, where="single-file tamper fixture"
    )
    cache.write_text(json.dumps(record))


def test_single_file_checkpoint_map_covers_auxiliary_header_names(single_file_source_checkpoint):
    root, _, expected = single_file_source_checkpoint
    mapping, shards = cost_streaming_identity._local_checkpoint_shards(root)
    assert mapping == expected, "single-file header must define complete checkpoint coverage"
    assert shards == [(root / "model.safetensors").resolve()]
    assert not (root / "model.safetensors.index.json").exists()


def test_single_file_identity_includes_complete_map_not_only_live_decoder(
    single_file_source_checkpoint, tmp_path
):
    root, runner, expected = single_file_source_checkpoint
    _, identity = _build_single_file_proof_fixture(root, runner, tmp_path)
    assert identity.get("checkpoint_weight_map") == expected
    live_weight_map = identity["weight_map"]
    assert isinstance(live_weight_map, dict)
    assert "model.mtp.layers.0.proj.weight" not in live_weight_map
    assert cost_streaming_identity.validate_streamed_model_identity(
        identity, where="actual single-file builder fixture"
    ) == identity


def test_single_file_real_builder_proof_is_adoptable_without_index(
    single_file_source_checkpoint, tmp_path
):
    root, runner, _ = single_file_source_checkpoint
    cache, _ = _build_single_file_proof_fixture(root, runner, tmp_path)
    digests, proof_sha = _adopt_single_file_proof_fixture(root, cache)
    assert digests == {"model.safetensors": cc.sha256(root / "model.safetensors")}
    assert proof_sha == cc.sha256(cache)
    assert not (root / "model.safetensors.index.json").exists()


def test_indexed_checkpoint_map_remains_the_authority(single_file_source_checkpoint):
    root, _, expected = single_file_source_checkpoint
    declared = {"lm_head.weight": expected["lm_head.weight"]}
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": declared}))
    mapping, shards = cost_streaming_identity._local_checkpoint_shards(root)
    assert mapping == declared
    assert shards == [(root / "model.safetensors").resolve()]


@pytest.mark.parametrize("tamper", ["omit_auxiliary", "wrong_shard", "extra_tensor"])
def test_resealed_single_file_map_tampering_is_refused(
    single_file_source_checkpoint, tmp_path, tamper
):
    root, runner, expected = single_file_source_checkpoint
    cache, _ = _build_single_file_proof_fixture(root, runner, tmp_path)
    mapping = expected.copy()
    if tamper == "omit_auxiliary":
        mapping.pop("model.mtp.layers.0.proj.weight")
    elif tamper == "wrong_shard":
        mapping["lm_head.weight"] = "foreign.safetensors"
    else:
        mapping["foreign.weight"] = "model.safetensors"
    _reseal_single_file_proof_fixture(cache, mapping)
    with pytest.raises(RuntimeError, match="complete checkpoint index"):
        _adopt_single_file_proof_fixture(root, cache)


def test_single_file_source_mutation_refuses_old_digest(single_file_source_checkpoint, tmp_path):
    root, runner, _ = single_file_source_checkpoint
    cache, _ = _build_single_file_proof_fixture(root, runner, tmp_path)
    path = root / "model.safetensors"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(RuntimeError, match="SHA differs|another object"):
        _adopt_single_file_proof_fixture(root, cache)


def test_single_file_capture_roster_must_cover_the_shard(single_file_source_checkpoint, tmp_path):
    root, runner, _ = single_file_source_checkpoint
    cache, _ = _build_single_file_proof_fixture(root, runner, tmp_path)
    with pytest.raises(RuntimeError, match="SHA differs|omits canonical capture"):
        _adopt_single_file_proof_fixture(root, cache, source_files={})


def test_identity_validation_refuses_corrupt_cache_without_source_changes(
    single_file_source_checkpoint, tmp_path
):
    root, runner, _ = single_file_source_checkpoint
    cache, _ = _build_single_file_proof_fixture(root, runner, tmp_path)
    cache.write_bytes(b"{")
    source_before = {path.name: path.read_bytes() for path in root.iterdir()}
    with pytest.raises(RuntimeError) as refusal:
        cost_streaming_identity.validate_cached_streamed_model_identity(root, cache)
    assert str(refusal.value) == (
        f"streamed model identity cache {cache} is corrupt; refusing identity reuse"
    )
    assert cache.read_bytes() == b"{"
    assert {path.name: path.read_bytes() for path in root.iterdir()} == source_before


def test_invalid_single_file_header_is_not_complete_checkpoint_coverage(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"not a safetensors checkpoint")
    with pytest.raises(RuntimeError, match="header|safetensors|checkpoint"):
        cost_streaming_identity._local_checkpoint_shards(tmp_path)


def _assert_streamed_identity_digest_outcomes():
    consumer = sys.modules["prismaquant.streamed_model_identity"]
    owner = sys.modules["prismaquant.digests"]
    where = "compatibility fixture"
    body = {
        "config": {"model_type": "fixture"},
        "weight_map": {"layer.weight": "fixture.safetensors"},
        "shards": [{"path": "fixture.safetensors", "size": 8, "sha256": "b" * 64}],
    }
    good = {"schema": consumer.STREAMED_MODEL_IDENTITY_SCHEMA, **body,
            "content_sha256": canonical_json_sha256(body, where=where)}
    values = [None, 1, int("1" * 64), "a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 64 + "\n"]
    exact = "459745ebbe76cae9e9180dca5443516726434c38e13ef0c226ff4ba038e1b058"
    mismatch = "c2c370868c61bfba7c050eb4080eeadabd956e365e1aef8e79cd0fa31fe9dbb4"
    lacks = "5ef1f8d6c1ed024c5b4d2cab7141a39003401e1f652c4419e4c38a3245008b6a"
    malformed = "3de69b17b3f9a81cc58593e72c790f01a708a36be3d465456778be6c38e065a6"
    refusals = {
        exact: "compatibility fixture requires exact model content_sha256",
        mismatch: "compatibility fixture model content_sha256 does not match its source shard identity",
        lacks: "compatibility fixture model shard 0 lacks content sha256",
        malformed: "compatibility fixture model shard 0 is malformed",
    }
    for case, expected in (
        ("valid", "febf379436d516cddd830c627ad8c0bee8958dd2630e27ad3cc13ff02c3b8e00"),
        *((f"content{i}", digest) for i, digest in enumerate(
            [exact, exact, mismatch, exact, exact, mismatch, exact, exact]
        )),
        *((f"shard{i}", digest) for i, digest in enumerate([
            lacks, lacks, "25653e233105ee6babff840463180b0586491d1a0a5378d07353e41a0214c6b8",
            lacks, lacks, "86205872cdb06870761b1a5df19829e6435234923dd68a6cc0ee1c3d088e9787",
            lacks, lacks,
        ])),
        ("uppercase-content", "99433c0e94fac86e860eb90e794fc61be205dac969bd710354771062298da868"),
        ("malformed-shard", malformed),
    ):
        identity = copy.deepcopy(good)
        if case.startswith("content"):
            identity["content_sha256"] = values[int(case[-1])]
        elif case.startswith("shard"):
            identity["shards"][0]["sha256"] = values[int(case[-1])]
            identity["content_sha256"] = canonical_json_sha256(
                {key: identity[key] for key in body}, where=where
            )
        elif case == "uppercase-content":
            identity["content_sha256"] = good["content_sha256"].upper()
        elif case == "malformed-shard":
            identity["shards"] = [None]
        try:
            outcome = ("return", consumer.validate_streamed_model_identity(identity, where=where))
        except Exception as error:
            kind = type(error)
            outcome = (f"{kind.__module__}.{kind.__qualname__}", str(error))
        if expected in refusals:
            assert outcome == ("builtins.RuntimeError", refusals[expected]), case
        assert owner.bytes_sha256hex(repr(outcome).encode("utf-8")) == expected, case

    contradictory = copy.deepcopy(good)
    contradictory["checkpoint_weight_map"] = {"layer.weight": None}
    contradictory["content_sha256"] = canonical_json_sha256(
        {key: contradictory[key] for key in (*body, "checkpoint_weight_map")}, where=where
    )
    with pytest.raises(RuntimeError) as refusal:
        consumer.validate_streamed_model_identity(contradictory, where=where)
    assert type(refusal.value) is RuntimeError
    assert str(refusal.value) == "compatibility fixture model checkpoint_weight_map is malformed"


def test_streamed_identity_validation_preserves_digest_outcomes():
    _assert_streamed_identity_digest_outcomes()


def test_streamed_identity_validation_uses_shared_sha256_grammar(
    single_file_source_checkpoint, tmp_path, monkeypatch
):
    _assert_streamed_identity_digest_outcomes()
    from prismaquant import streamed_identity_cache as consumer
    owner = sys.modules["prismaquant.digests"]
    root, runner, _ = single_file_source_checkpoint
    _, identity = _build_single_file_proof_fixture(root, runner, tmp_path)
    real_is_sha256hex = owner.is_sha256hex
    calls = []

    def record(value):
        calls.append(value)
        return real_is_sha256hex(value)

    monkeypatch.setattr(consumer, "is_sha256hex", record)
    consumer.validate_streamed_model_identity(identity, where="single-file grammar fixture")
    assert calls == [str(identity["content_sha256"]).lower(), *(
        str(shard["sha256"]).lower() for shard in identity["shards"]
    )]
