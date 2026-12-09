"""Export must ignore the absent sibling + fused name of an incomplete fused
group whose present members are BF16.

vLLM fuses q/k/v -> qkv_proj and requires one scheme across the group. Gemma4
attention_k_eq_v layers synthesize v=k and ship NO v_proj. If q/k are BF16 but
v_proj/qkv_proj aren't in the ignore list, vLLM rejects the mixed fused group
("Found a different quantization schemes for ['q_proj','k_proj','v_proj']").
build_quantization_config must add the absent v_proj AND the fused qkv_proj to
ignore so the fused module loads uniformly unquantized.
"""
from prismaquant.export_native_compressed import build_quantization_config
from prismaquant.model_profiles.gemma4 import Gemma4Profile


def test_kv_eq_v_layer_ignores_absent_vproj_and_fused():
    p = Gemma4Profile()
    # sliding layer 0: complete q/k/v, quantized. k_eq_v layer 5: q/k BF16, v absent.
    assignment = {
        "model.layers.0.self_attn.q_proj": "NVFP4",
        "model.layers.0.self_attn.k_proj": "NVFP4",
        "model.layers.0.self_attn.v_proj": "NVFP4",
    }
    bf16_passthrough = {
        "model.layers.5.self_attn.q_proj",
        "model.layers.5.self_attn.k_proj",
        # v_proj absent (synthesized v=k)
    }
    cfg = build_quantization_config(assignment, bf16_passthrough, profile=p)
    ign = set(cfg["ignore"])

    # the absent v_proj AND the fused qkv_proj for the k_eq_v layer must be ignored
    assert any(x.endswith("layers.5.self_attn.v_proj") for x in ign), ign
    assert any(x.endswith("layers.5.self_attn.qkv_proj") for x in ign), ign

    # the complete, quantized sliding layer must NOT have its qkv_proj ignored
    assert not any(x.endswith("layers.0.self_attn.qkv_proj") for x in ign), ign

def test_qwen4_wrapper_uses_the_runtime_hyper_connection_and_qsa_names():
    from prismaquant.model_profiles.registry import profile_from_config

    p = profile_from_config({"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"]})
    block = "model.layers.3."
    attn = block + "self_attn."
    source = {block + side + "_hyper_connection." + leaf
              for side in ("attn", "mlp") for leaf in ("input_mix_weight_down", "block_inject_weight")}
    source.update({attn + "indexer.index_qk_proj", "model.hyper_connection_mixer.input_mix_weight_down"})
    config = build_quantization_config({attn + leaf: "NVFP4" for leaf in ("q_proj", "k_proj", "v_proj")},
                                       source, profile=p)
    ignore = set(config["ignore"])
    for side in ("attn", "mlp"):
        owner = "language_model." + block + side + "_hyper_connection.input_mix_weight_down_block_inject"
        assert owner in ignore
        assert p.is_pinned_name(owner + ".weight")
        assert not p.is_pinned_name(owner + "_extra")
        assert not p.is_pinned_name(owner, pins=(side + "_hyper_connection.block_inject_weight",))
    assert "language_model.model.hyper_connection_mixer.input_mix_weight_down" in ignore
    assert "language_model." + attn + "indexer.index_qk_proj" in ignore
    assert "language_model." + attn + "qkv_proj" not in ignore
    import re
    assert any(re.fullmatch(pattern.removeprefix("re:"), "language_model." + attn + "qkv_proj")
               for group in config["config_groups"].values() for pattern in group["targets"])


    # In the BF16 teacher vLLM can absorb the fourth projection into QKV.
    kv = {attn + leaf for leaf in ("q_proj", "k_proj", "v_proj")}
    config = build_quantization_config({block + "mlp.shared_expert.down_proj": "NVFP4"},
                                       source | kv, profile=p)
    for leaf in ("qkv_proj", "indexer.index_qk_proj"):
        name = "language_model." + attn + leaf
        assert name in config["ignore"]
        assert not any(re.fullmatch(pattern.removeprefix("re:"), name)
                       for group in config["config_groups"].values() for pattern in group["targets"])
