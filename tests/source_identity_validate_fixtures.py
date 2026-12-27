import json
from types import SimpleNamespace

import pytest

from prismaquant import streamed_model_identity as cs_identity


def _llama_config_dict():
    from transformers import LlamaConfig

    return LlamaConfig().to_dict()


def _checkpoint(tmp_path, config_json):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "config.json").write_text(config_json)
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 196608},
        "weight_map": {"a.weight": "a.safetensors",
                       "b.weight": "b.safetensors"},
    }))
    shards = {}
    for name, payload in (("a.safetensors", b"a" * 65536),
                          ("b.safetensors", b"b" * 131072)):
        path = root / name
        path.write_bytes(payload)
        shards[name] = path
    return root, shards


@pytest.fixture
def checkpoint(tmp_path):
    return _checkpoint(tmp_path, json.dumps(_llama_config_dict()))


def _runner(shard_paths, config_dict):
    return SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(
            to_dict=lambda: dict(config_dict))),
        context=SimpleNamespace(
            weight_ckpt={},
            weight_shard={name: str(path)
                          for name, path in shard_paths.items()}))


def _build_cache(root, shards, config_dict):
    cache = root / "identity-cache.json"
    identity = cs_identity.build_streamed_model_identity(
        _runner(shards, config_dict), str(root), identity_cache_path=cache)
    assert cache.is_file()
    return cache, identity
