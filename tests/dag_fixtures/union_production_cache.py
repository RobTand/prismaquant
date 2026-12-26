"""Extracted fixtures from tests/test_union_production_cache.py (auto-split to avoid test-to-test imports)."""

from __future__ import annotations
from prismaquant.cost_stage_checkpoint import canonical_json_sha256
from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA


CODE_IDENTITY = {
    "git_commit": "1" * 40,
    "producer_source_sha256": "2" * 64,
}


def _source_identity(*, shard_sha: str = "3" * 64) -> dict:
    value_bearing = {
        "config": {"model_type": "test", "hidden_size": 4},
        "weight_map": {
            "model.a.weight": "model.safetensors",
            "model.b.weight": "model.safetensors",
        },
        "shards": [{
            "path": "/source/model.safetensors",
            "size": 128,
            "sha256": shard_sha,
        }],
        "checkpoint_weight_map": {
            "model.a.weight": "model.safetensors",
            "model.b.weight": "model.safetensors",
        },
    }
    return {
        "schema": STREAMED_MODEL_IDENTITY_SCHEMA,
        "source": "/source",
        "resolved_commit": "source-commit",
        "content_sha256": canonical_json_sha256(
            value_bearing, where="test source identity"
        ),
        **value_bearing,
    }
