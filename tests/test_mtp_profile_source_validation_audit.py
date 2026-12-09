"""Profile validation must check the source weights named in its result."""
from __future__ import annotations

import json
from functools import cache

import pytest
import torch
from safetensors.torch import load, save, save_file
from transformers import AutoConfig
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

from prismaquant.model_profiles.qwen3_5 import Qwen3_5Profile
from prismaquant.model_profiles.validate import _check_mtp


@cache
def _mtp_source_bytes():
    config = Qwen3_5MoeTextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
        rms_norm_eps=1e-6, attention_bias=False, attention_dropout=0.0, attn_output_gate=True,
        tie_word_embeddings=False, layer_types=["full_attention", "full_attention"],
        linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_conv_kernel_dim=4, mtp_num_hidden_layers=1,
        partial_rotary_factor=0.25, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, shared_expert_intermediate_size=64,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        module = Qwen3_5Profile().build_mtp_module(config)
    raw = {"mtp." + name: torch.full_like(tensor, 0.125)
           for name, tensor in module.state_dict().items()}
    return config.to_json_string(), save(raw)


@pytest.mark.parametrize("scope", [
    "complete", "missing_fc", "missing_packed_parent", "empty", "unmatched",
    "missing_up_slice", "missing_file", "malformed",
])
def test_profile_mtp_validation_checks_actual_source_coverage(tmp_path, monkeypatch, scope):
    config_json, weights = _mtp_source_bytes()
    config = Qwen3_5MoeTextConfig.from_dict(json.loads(config_json))
    profile = Qwen3_5Profile()
    raw = load(weights)
    if scope == "missing_fc":
        del raw["mtp.fc.weight"]
    elif scope == "missing_packed_parent":
        del raw["mtp.layers.0.mlp.experts.down_proj"]
    elif scope == "empty":
        raw.clear()
    elif scope == "unmatched":
        raw["mtp.not_a_module.weight"] = torch.zeros(1)
    elif scope == "missing_up_slice":
        gate_up = raw.pop("mtp.layers.0.mlp.experts.gate_up_proj")
        inter = gate_up.shape[1] // 2
        for expert in range(gate_up.shape[0]):
            raw[f"mtp.layers.0.mlp.experts.{expert}.gate_proj.weight"] = gate_up[expert, :inter].clone()
            if expert != gate_up.shape[0] - 1:
                raw[f"mtp.layers.0.mlp.experts.{expert}.up_proj.weight"] = gate_up[expert, inter:].clone()
    root = tmp_path / "model"
    root.mkdir()
    (root / "config.json").write_text(config_json)
    save_file(raw, root / "model.safetensors")
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "model.safetensors" for name in raw},
    }))
    if scope == "missing_file":
        (root / "model.safetensors").unlink()
    elif scope == "malformed":
        (root / "model.safetensors").write_bytes(b"not a safetensors container")
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *args, **kwargs: config)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        result = _check_mtp(profile, config.to_dict(), str(root))
    if scope == "complete":
        assert result.ok, str(result)
    else:
        assert not result.ok, (
            f"MTP source validator accepted {scope}: {result}; "
            "constructing a module does not establish source coverage"
        )
        assert "MTP source load failed" in result.detail


def test_profile_validation_preserves_no_mtp_skip(tmp_path):
    from prismaquant.model_profiles import DefaultProfile

    result = _check_mtp(DefaultProfile(), {}, str(tmp_path / "absent"))
    assert result.ok, str(result)
    assert "skipped" in result.detail


def test_profile_resolution_accepts_declared_forms_and_rejects_other_classes():
    from prismaquant.model_profiles.validate import _get_profile

    for spelling in ("Qwen3_5Profile", "prismaquant.model_profiles.qwen3_5.Qwen3_5Profile",
                     "prismaquant.model_profiles.qwen3_5:Qwen3_5Profile"):
        profile, source = _get_profile(spelling, "/unused")
        assert type(profile) is Qwen3_5Profile
        assert source == "explicit: Qwen3_5Profile"
    with pytest.raises(SystemExit, match="Could not resolve profile"):
        _get_profile("MissingProfileForTest", "/unused")
    with pytest.raises(SystemExit, match="not a ModelProfile subclass"):
        _get_profile("builtins:dict", "/unused")
