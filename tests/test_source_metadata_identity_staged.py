"""Auxiliary source identity hashes use declared staged metadata bytes."""
from __future__ import annotations

import builtins
import hashlib
import io
import os

import pytest

from prismaquant import streamed_model_identity as cost_streaming_identity
from prismaquant.staged_tier_policy import TierPolicyRefused
from staged_native_fixtures import bind, native_staged_state, publish_inputs  # noqa: F401

pytestmark = [pytest.mark.own_process, pytest.mark.usefixtures("native_staged_state")]
METADATA = ("config.json", "model.safetensors.index.json")


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "pool"
    root.mkdir()
    (root / METADATA[0]).write_text('{"model_type": "pq_cpu_fixture", "architectures": []}')
    (root / METADATA[1]).write_text(
        '{"weight_map": {"model.layers.0.proj.weight": "weights.safetensors"}}')
    (root / "weights.safetensors").write_bytes(b"payload is not read in this test")
    return root


def _activate(monkeypatch, root):
    paths = {str(root / name) for name in METADATA}
    bind(monkeypatch, publish_inputs(root.parent, sorted(paths)))

    def guard(original):
        def opened(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                value = os.fsdecode(path)
                if not os.path.isabs(value) and (fd := kwargs.get("dir_fd")) is not None:
                    value = os.path.join(os.readlink(f"/proc/self/fd/{fd}"), value)
                if os.path.abspath(value) in paths:
                    raise AssertionError(f"undeclared pool metadata open: {value}")
            return original(path, *args, **kwargs)
        return opened

    for module in (builtins, io, os):
        monkeypatch.setattr(module, "open", guard(module.open))


@pytest.mark.parametrize("name", METADATA)
def test_auxiliary_digest_never_opens_pool(root, monkeypatch, name):
    path = root / name
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    _activate(monkeypatch, root)
    assert cost_streaming_identity._source_checkpoint_metadata_sha256(path) == expected


def test_digest_cache_hit_does_not_bypass_staged_auxiliary_reads(root, tmp_path, monkeypatch):
    cache = tmp_path / "source-digests.json"
    expected = cost_streaming_identity.build_source_checkpoint_identity(root, digest_cache_path=cache)
    _activate(monkeypatch, root)
    calls = []

    def no_shard_rehash(paths):
        calls.append(paths)
        assert paths == []
        return []

    monkeypatch.setattr(cost_streaming_identity, "_hash_source_shards", no_shard_rehash)
    actual = cost_streaming_identity.build_source_checkpoint_identity(root, digest_cache_path=cache)
    assert actual == expected
    assert calls == [[]]


def test_unbound_root_module_refuses_instead_of_hashing_pool(root, tmp_path, monkeypatch):
    (root / "modeling_fixture.py").write_bytes(b"# auxiliary model source\n")
    cache = tmp_path / "source-digests.json"
    cost_streaming_identity.build_source_checkpoint_identity(root, digest_cache_path=cache)
    _activate(monkeypatch, root)
    with pytest.raises(TierPolicyRefused, match="metadata-readset-not-staged"):
        cost_streaming_identity.build_source_checkpoint_identity(root, digest_cache_path=cache)


def test_inactive_digest_preserves_raw_binary_newlines(tmp_path):
    path = tmp_path / "source.py"
    raw = b"a\r\nb\r\n\xff"
    path.write_bytes(raw)
    assert cost_streaming_identity._source_checkpoint_metadata_sha256(path) == hashlib.sha256(raw).hexdigest()


def test_staged_digest_does_not_decode_metadata(root, monkeypatch):
    path = root / "config.json"
    raw = b"not JSON\r\n\xff"
    path.write_bytes(raw)
    _activate(monkeypatch, root)
    assert cost_streaming_identity._source_checkpoint_metadata_sha256(path) == hashlib.sha256(raw).hexdigest()
