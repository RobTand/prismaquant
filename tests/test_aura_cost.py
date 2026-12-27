"""Check AURA format and routed-expert policies."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from prismaquant.aura_cost import _delta_w, _guard_packed_expert_coverage, _target_linears
import json
from pathlib import Path
from prismaquant import sensitivity_probe
from prismaquant.aura_cost import _stage_aura_model
from prismaquant.layer_streaming import _build_weight_map


def test_aura_delta_refuses_a_retired_codebook_rung():
    # A stale menu naming a retired codebook rung (archived 2026-09-25, #1304)
    # refuses; it is never priced from an RTN fallback.
    from prismaquant import format_registry as fr

    with pytest.raises(fr.RetiredFormatError, match="retired_codebook_lane_2026-09-02"):
        _delta_w(
            "layer.q_proj",
            "NVFP4_CB_K16",
            torch.randn(2, 256),
            cache=None,
        )


def test_cost_ucb_z_charges_stderr(monkeypatch):
    from prismaquant.priced_cell import cost_entry_predicted_dloss

    stats = {"h_trace": 1.0}
    row = {"predicted_dloss": 0.010, "predicted_dloss_stderr": 0.002,
           "output_mse_measured": False}
    assert cost_entry_predicted_dloss(stats, row) == 0.010  # default: identical
    monkeypatch.setenv("PRISMAQUANT_COST_UCB_Z", "2")
    assert abs(cost_entry_predicted_dloss(stats, row) - 0.014) < 1e-15
    # rows without stderr (old payloads) are unaffected even with z set
    old = {"predicted_dloss": 0.010, "output_mse_measured": False}
    assert cost_entry_predicted_dloss(stats, old) == 0.010


class _PackedExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.zeros(2, 32, 16))
        self.down_proj = nn.Parameter(torch.zeros(2, 32, 32))


class _PackedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].mlp = nn.Module()
        self.model.layers[0].mlp.experts = _PackedExperts()


class _Dsv4UnpackedExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(32, 32, bias=False)
        self.up_proj = nn.Linear(32, 32, bias=False)
        self.down_proj = nn.Linear(32, 32, bias=False)


class _Dsv4UnpackedModel(nn.Module):
    """DSv4 live/probe shape: routed experts are per-expert Linears."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        layer = self.model.layers[0]
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj = nn.Linear(32, 32, bias=False)
        layer.mlp = nn.Module()
        layer.mlp.experts = nn.ModuleList(
            [_Dsv4UnpackedExpert(), _Dsv4UnpackedExpert()]
        )


@pytest.fixture(scope="module")
def packed_model():
    return _PackedModel()


@pytest.fixture(scope="module")
def unpacked_model():
    return _Dsv4UnpackedModel()


def test_aura_guard_rejects_packed_experts_by_default(packed_model):
    with pytest.raises(RuntimeError, match="packed-MoE expert costs"):
        _guard_packed_expert_coverage(packed_model)


def test_aura_guard_requires_explicit_omission_for_packed_experts(packed_model):
    omitted = _guard_packed_expert_coverage(packed_model, allow_omission=True)
    assert omitted == [
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.0.mlp.experts.gate_up_proj",
    ]


def test_aura_guard_allows_dense_only_models():
    model = nn.Sequential(nn.Linear(16, 16, bias=False))

    assert _guard_packed_expert_coverage(model) == []


def test_aura_guard_rejects_profile_declared_dsv4_unpacked_experts(unpacked_model):
    from prismaquant.model_profiles.deepseek_v4 import DeepseekV4Profile

    with pytest.raises(RuntimeError, match="expert costs"):
        _guard_packed_expert_coverage(unpacked_model, DeepseekV4Profile())


def test_aura_smooth_targets_exclude_dsv4_unpacked_experts(unpacked_model):
    from prismaquant.model_profiles.deepseek_v4 import DeepseekV4Profile

    profile = DeepseekV4Profile()
    omitted = _guard_packed_expert_coverage(unpacked_model, profile, allow_omission=True)

    assert omitted == [
        f"model.layers.0.mlp.experts.{expert_id}.{projection}"
        for expert_id in range(2)
        for projection in ("down_proj", "gate_proj", "up_proj")
    ]
    assert list(_target_linears(unpacked_model, profile=profile)) == [
        "model.layers.0.self_attn.q_proj"
    ]


def test_aura_guard_fails_closed_when_profile_cannot_classify_experts(unpacked_model):
    from prismaquant.model_profiles.deepseek_v4 import DeepseekV4Profile

    class BrokenProfile(DeepseekV4Profile):
        def packed_expert_format_group(self, qname: str):
            raise LookupError(f"classification unavailable for {qname}")

    with pytest.raises(RuntimeError, match="could not determine routed-expert"):
        _guard_packed_expert_coverage(unpacked_model, BrokenProfile())


def test_source_digest_mismatch_names_the_package_inputs():
    """A ``producer_source_sha256`` refusal must name files, not just digests (#2218)."""
    from pathlib import Path

    from prismaquant.aura_checkpoint_journal import _checkpoint_identity_mismatch

    from prismaquant import production_weight_cache as cache

    error = _checkpoint_identity_mismatch(
        field="producer_source_sha256", stored="0" * 64, expected="1" * 64)
    text = str(error)
    assert "AURA checkpoint identity mismatch at producer_source_sha256" in text
    assert "refusing reuse or recompute" in text
    assert f"hashed files under {Path(cache.__file__).resolve().parent}" in text
    assert "newest:" in text

    # Only the source digest is opaque enough to need the listing: every
    # other field's refusal message stays exactly as it was.
    untouched = _checkpoint_identity_mismatch(
        field="manifest.schema", stored="old", expected="new")
    assert "hashed files under" not in str(untouched)


# --- moved from test_aura_text_staging.py ---------------------------------------------

_CHECKPOINT_KEY = "model.language_model.layers.0.self_attn.q_proj.weight"
_LIVE_KEY = "model.layers.0.self_attn.q_proj.weight"
_SHARD = "model-00001-of-00001.safetensors"


def _write_source(tmp_path: Path, name: str, config: dict) -> Path:
    source = tmp_path / name
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config, indent=2))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": 1},
        "weight_map": {_CHECKPOINT_KEY: _SHARD},
    }))
    (source / _SHARD).write_bytes(b"fixture")
    (source / "tokenizer_config.json").write_text("{}")
    return source


def test_aura_wrapper_staging_prefers_nested_text_execution_config(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PRISMAQUANT_TMPDIR", str(tmp_path / "staging"))
    source = _write_source(tmp_path, "wrapper", {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "hidden_size": 1024,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "intermediate_size": 2048,
        "rope_theta": 10_000,
        "tie_word_embeddings": True,
        "vision_config": {"hidden_size": 256},
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "intermediate_size": 17_408,
            "rope_theta": 10_000_000,
            "tie_word_embeddings": False,
        },
    })

    staged = Path(_stage_aura_model(str(source)))
    config = json.loads((staged / "config.json").read_text())

    assert staged != source
    assert config["model_type"] == "qwen3_5_text"
    assert config["architectures"] == ["Qwen3_5ForCausalLM"]
    assert "text_config" not in config
    assert "vision_config" not in config
    assert {
        key: config[key]
        for key in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
            "rope_theta",
            "tie_word_embeddings",
        )
    } == {
        "hidden_size": 5120,
        "num_hidden_layers": 64,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "intermediate_size": 17_408,
        "rope_theta": 10_000_000,
        "tie_word_embeddings": False,
    }

    # The streaming builder applies the same stager once more.  AURA's staged
    # tree is already canonical, so this second pass must preserve its path.
    assert sensitivity_probe.stage_text_only(str(staged)) == str(staged)

    # Staging preserves the original source index/shards as symlinks, and the
    # streaming weight-map adapter still translates wrapper checkpoint names
    # to the flattened live skeleton without rewriting source identity.
    assert (staged / "model.safetensors.index.json").is_symlink()
    assert (staged / _SHARD).is_symlink()
    weight_shard, weight_checkpoint = _build_weight_map(str(staged))
    assert weight_shard[_LIVE_KEY] == str(staged / _SHARD)
    assert weight_checkpoint[_LIVE_KEY] == _CHECKPOINT_KEY

    # The shared stager, not AURA, owns cleanup.  Registration keeps the tree
    # alive until resident/streaming teardown has completed at process exit.
    assert staged in sensitivity_probe._STAGED_TEMP_DIRS


def test_aura_flattened_text_source_is_an_exact_staging_noop(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PRISMAQUANT_TMPDIR", str(tmp_path / "staging"))
    source = _write_source(tmp_path, "flattened", {
        "model_type": "qwen3_5_text",
        "architectures": ["Qwen3_5ForCausalLM"],
        "hidden_size": 5120,
        "num_hidden_layers": 64,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "intermediate_size": 17_408,
        "rope_theta": 10_000_000,
        "tie_word_embeddings": False,
    })
    registered_before = list(sensitivity_probe._STAGED_TEMP_DIRS)

    staged = _stage_aura_model(str(source))

    assert staged == str(source)
    assert sensitivity_probe._STAGED_TEMP_DIRS == registered_before
