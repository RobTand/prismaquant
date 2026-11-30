"""Compare real resident HF and packed-restore values with serialized source."""
from __future__ import annotations

import json
import shutil
from types import MappingProxyType

import pytest
import torch
from safetensors.torch import load_file, save_file

from prismaquant.build_rtn_cache import stage_multimodal
from prismaquant.layer_streaming import fill_packed_experts_from_source
from prismaquant.model_profiles import detect_profile
from prismaquant.model_runtime import initialize_model_runtime
from prismaquant.streaming_model import load_resident_source_model


@pytest.fixture(scope="module")
def source_template():
    initialize_model_runtime()
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    config = Qwen3_5MoeTextConfig(
        architectures=["Qwen3_5MoeForCausalLM"],
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=128, partial_rotary_factor=0.25, rms_norm_eps=1e-6,
        attention_bias=False, attention_dropout=0.0, attn_output_gate=True,
        tie_word_embeddings=False, layer_types=["full_attention", "full_attention"],
        linear_num_key_heads=4, linear_num_value_heads=8,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        mtp_num_hidden_layers=1, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, shared_expert_intermediate_size=64,
    )
    with torch.random.fork_rng(devices=[]):
        template = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    return json.dumps(config.to_dict()), MappingProxyType({
        name: (tensor.shape, tensor.dtype) for name, tensor in template.state_dict().items()
    })


@pytest.mark.parametrize("source_kind", ["bf16", "block_fp8"])
def test_actual_resident_packed_values_match_serialized_decoded_source(tmp_path, source_kind, source_template):
    from transformers import AutoModelForCausalLM

    config_json, state = source_template
    raw = {}
    source_parts = {}
    for name, (shape, dtype) in state.items():
        if not name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            raw[name] = torch.full(shape, 0.125, dtype=dtype)
            continue
        prefix, projection = name.rsplit(".", 1)
        source_parts[name] = []
        for expert in range(shape[0]):
            if projection == "gate_up_proj":
                inter = shape[1] // 2
                projections = (
                    ("gate_proj", (inter, shape[2]), slice(0, inter), 0.5, expert + 2),
                    ("up_proj", (inter, shape[2]), slice(inter, 2 * inter), 1.5, expert + 6),
                )
            else:
                projections = (("down_proj", tuple(shape[1:]), slice(None), 0.25, expert + 10),)
            for leaf, part_shape, rows, code, scale in projections:
                key = f"{prefix}.{expert}.{leaf}.weight"
                source_parts[name].append((expert, rows, key))
                if source_kind == "block_fp8":
                    raw[key] = torch.full(part_shape, code).to(torch.float8_e4m3fn)
                    raw[key + "_scale_inv"] = torch.full((1, 1), float(scale))
                else:
                    raw[key] = torch.full(part_shape, code * scale, dtype=torch.bfloat16)
    assert source_parts, "real HF fixture did not construct packed expert Parameters"
    root = tmp_path / "model"
    root.mkdir()
    if source_kind == "block_fp8":
        payload = json.loads(config_json)
        payload["quantization_config"] = {
            "quant_method": "fp8", "weight_block_size": [128, 128],
        }
        config_json = json.dumps(payload)
    (root / "config.json").write_text(config_json)
    save_file(raw, root / "model.safetensors")
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "model.safetensors" for name in raw},
    }))
    serialized = load_file(root / "model.safetensors")
    expected = {}
    for name, parts in source_parts.items():
        shape, dtype = state[name]
        expected[name] = torch.empty(shape, dtype=dtype)
        for expert, rows, key in parts:
            decoded = serialized[key].float()
            if source_kind == "block_fp8":
                scale = serialized[key + "_scale_inv"]
                assert tuple(scale.shape) == (1, 1)
                assert max(decoded.shape) <= 128
                decoded = decoded * scale[0, 0]
            expected[name][expert, rows] = decoded.to(torch.bfloat16)
    del serialized, raw
    profile = detect_profile(str(root))
    staged, cleanup = (str(root), None) if source_kind == "block_fp8" else stage_multimodal(str(root))
    try:
        if source_kind == "block_fp8":
            loaded = load_resident_source_model(
                str(root), device=torch.device("cpu"), dtype=torch.bfloat16,
                offload_folder=str(tmp_path / "offload"),
                resource_check=lambda *_args, **_kwargs: None,
            )
            info = None
        else:
            loaded, info = AutoModelForCausalLM.from_pretrained(
                staged, torch_dtype=torch.bfloat16, trust_remote_code=True,
                local_files_only=True, output_loading_info=True,
            )
        parameters = dict(loaded.named_parameters())
        post_load = {name: parameters[name].detach().clone() for name in expected}
        filled = fill_packed_experts_from_source(loaded, str(root), profile)
        mismatches = []
        for name, wanted in expected.items():
            actual = parameters[name].detach()
            if not torch.equal(actual, wanted):
                mismatches.append(
                    f"{name}: post_load_first={post_load[name].flatten()[0].item()} "
                    f"post_helper_first={actual.flatten()[0].item()} "
                    f"decoded_source_first={wanted.flatten()[0].item()} "
                    f"post_load_max_error={(post_load[name].float() - wanted.float()).abs().max().item()} "
                    f"post_helper_max_error={(actual.float() - wanted.float()).abs().max().item()} "
                    f"source_keys={[key for _, _, key in source_parts[name]]}"
                )
        assert not mismatches, (
            f"{source_kind} actual resident values differ from serialized decoded source; "
            f"filled={filled}, hf_loading_info={info}:\n" + "\n".join(mismatches)
        )
    finally:
        if cleanup is not None:
            shutil.rmtree(cleanup)
