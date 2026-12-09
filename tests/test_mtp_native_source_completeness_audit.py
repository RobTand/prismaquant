"""Native MTP materialization must not emit constructor bytes absent from source."""
from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import load, save, save_file

from prismaquant import export_native_compressed as exporter
from prismaquant.model_profiles.qwen3_5 import Qwen3_5Profile


INITIAL_VALUE = -7.0
GATE = "layers.0.mlp.experts.gate_up_proj"
DOWN = "layers.0.mlp.experts.down_proj"


class _InitializedQwenMtpProfile(Qwen3_5Profile):
    def build_mtp_module(self, text_config):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            module = super().build_mtp_module(text_config)
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.fill_(INITIAL_VALUE)
        return module


def _minimal_moe_text_config():
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    return Qwen3_5MoeTextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
        rms_norm_eps=1e-6, attention_bias=False, attention_dropout=0.0, attn_output_gate=True,
        tie_word_embeddings=False, layer_types=["full_attention", "full_attention"],
        linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_conv_kernel_dim=4, mtp_num_hidden_layers=1,
        partial_rotary_factor=0.25, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, shared_expert_intermediate_size=64,
    )


@pytest.fixture(scope="module")
def complete_source():
    config = _minimal_moe_text_config()
    state = _InitializedQwenMtpProfile().build_mtp_module(config).state_dict()
    experts, two_inter, hidden = state[GATE].shape
    inter = two_inter // 2
    expected = {name: torch.full_like(value, 0.125) for name, value in state.items()}
    raw = {
        "mtp." + name: value.to(torch.bfloat16)
        for name, value in expected.items() if name not in {GATE, DOWN}
    }
    expected["norm.weight"].fill_(0.123456)
    raw["mtp.norm.weight"] = expected["norm.weight"].clone()
    expected["fc.weight"].fill_(0.234567)
    raw["mtp.fc.weight"] = expected["fc.weight"].clone()
    for expert in range(experts):
        for projection, shape, value in (
            ("gate_proj", (inter, hidden), (expert + 1) / 8),
            ("up_proj", (inter, hidden), (expert + 1) / 4),
            ("down_proj", (hidden, inter), (expert + 1) / 16),
        ):
            if projection == "gate_proj":
                expected[GATE][expert, :inter].fill_(value)
            elif projection == "up_proj":
                expected[GATE][expert, inter:].fill_(value)
            else:
                expected[DOWN][expert].fill_(value)
            raw[f"mtp.layers.0.mlp.experts.{expert}.{projection}.weight"] = torch.full(shape, value)
    return experts, inter, save(raw), save(expected)


@pytest.mark.parametrize("scope", [
    "complete", "missing_expert", "missing_up", "missing_down", "missing_fc",
])
def test_native_mtp_materialization_requires_complete_source(tmp_path, monkeypatch, scope, complete_source):
    from transformers import AutoConfig

    experts, inter, source_bytes, expected_bytes = complete_source
    config = _minimal_moe_text_config()
    raw = load(source_bytes)
    expert = f"mtp.layers.0.mlp.experts.{experts - 1}"
    for name in {
        "complete": (),
        "missing_expert": tuple(f"{expert}.{proj}_proj.weight" for proj in ("gate", "up", "down")),
        "missing_up": (f"{expert}.up_proj.weight",),
        "missing_down": (f"{expert}.down_proj.weight",),
        "missing_fc": ("mtp.fc.weight",),
    }[scope]:
        del raw[name]
    root = tmp_path / "model"
    root.mkdir()
    (root / "config.json").write_text(config.to_json_string())
    save_file(raw, root / "model.safetensors")
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "model.safetensors" for name in raw},
    }))
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *args, **kwargs: config)
    monkeypatch.setattr(exporter, "_PRODUCTION_WEIGHT_CACHE", None)

    def materialize():
        return exporter._materialize_mtp_tensors(
            str(root), {"mtp.fc": "BF16"}, profile=_InitializedQwenMtpProfile(),
            bf16_passthrough=set(), hist={}, device="cpu",
        )

    if scope == "complete":
        output = materialize()
        for name, value in load(expected_bytes).items():
            actual = output["mtp." + name]
            dtype = torch.float32 if name in {"norm.weight", "fc.weight", GATE, DOWN} else torch.bfloat16
            assert actual.dtype == dtype
            assert torch.equal(actual, value.to(dtype)), name
        return

    with pytest.raises(RuntimeError, match="MTP source/module coverage failure"):
        output = materialize()
        if scope == "missing_fc":
            name = "mtp.fc.weight"
            witness = output[name]
        elif scope == "missing_down":
            name = "mtp." + DOWN
            witness = output[name][experts - 1]
        else:
            name = "mtp." + GATE
            witness = output[name][experts - 1, inter:]
        assert witness.numel() > 0
        assert torch.all(witness == INITIAL_VALUE)
        pytest.fail(
            f"native MTP materialization returned {name} shape={tuple(output[name].shape)} "
            f"with {witness.numel()} BF16 constructor values {INITIAL_VALUE} absent from "
            f"checkpoint source ({scope}); complete source coverage must refuse before output"
        )
