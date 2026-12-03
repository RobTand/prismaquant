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
    from prismaquant.tessera_joint_aura import seed_source_identity_cache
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
    from prismaquant.tessera_joint_aura import seed_source_identity_cache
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
