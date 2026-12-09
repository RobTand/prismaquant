"""Generic vLLM fused-load invariant: a fused-sibling group missing a member
must ship its present members as BF16 (vLLM can't partially-quantize a fused
projection whose absent sibling carries no scale — e.g. Gemma4 k_eq_v layers
synthesize v=k and have no v_proj/v_scale, which KeyErrors on a quantized k).
"""
from prismaquant.decision_units import incomplete_fused_group_members
from prismaquant.allocator import incomplete_fused_group_dp_exclusions
from prismaquant.export_native_compressed import build_quantization_config
from prismaquant.model_profiles.gemma4 import Gemma4Profile


class _FakeProfile:
    LEAF = {"qkv_proj": ("q_proj", "k_proj", "v_proj"),
            "gate_up_proj": ("gate_proj", "up_proj")}

    def fused_sibling_leaf_mapping(self):
        return self.LEAF

    def fused_sibling_group(self, q):
        for fused, members in self.LEAF.items():
            for m in members:
                if q.endswith("." + m):
                    return q[: -len(m)] + fused
        return q


P = _FakeProfile()
A = "model.layers.{}.self_attn.{}"
M = "model.layers.{}.mlp.{}"


def test_incomplete_qkv_pins_present_members():
    names = {A.format(5, "q_proj"), A.format(5, "k_proj")}  # no v_proj (k_eq_v)
    assert incomplete_fused_group_members(names, P) == names


def test_complete_qkv_pins_nothing():
    names = {A.format(0, "q_proj"), A.format(0, "k_proj"), A.format(0, "v_proj")}
    assert incomplete_fused_group_members(names, P) == set()


def test_complete_gate_up_pins_nothing():
    names = {M.format(0, "gate_proj"), M.format(0, "up_proj")}
    assert incomplete_fused_group_members(names, P) == set()


def test_incomplete_gate_up_pins_present():
    names = {M.format(0, "gate_proj")}  # up_proj missing
    assert incomplete_fused_group_members(names, P) == names


def test_non_fused_linears_ignored():
    names = {A.format(0, "o_proj"), M.format(0, "down_proj")}
    assert incomplete_fused_group_members(names, P) == set()


def test_mixed_realistic_set():
    names = {
        A.format(0, "q_proj"), A.format(0, "k_proj"), A.format(0, "v_proj"),  # sliding: complete
        A.format(5, "q_proj"), A.format(5, "k_proj"),                          # full k_eq_v: incomplete
        A.format(0, "o_proj"), M.format(0, "gate_proj"), M.format(0, "up_proj"),
    }
    assert incomplete_fused_group_members(names, P) == {
        A.format(5, "q_proj"), A.format(5, "k_proj")}


def test_no_profile_returns_empty():
    assert incomplete_fused_group_members({A.format(5, "q_proj")}, None) == set()


def test_allocator_excludes_incomplete_fused_members_from_dp():
    q = A.format(5, "q_proj")
    k = A.format(5, "k_proj")
    o = A.format(5, "o_proj")
    gate = M.format(0, "gate_proj")
    up = M.format(0, "up_proj")
    stats = {q: {}, k: {}, o: {}, gate: {}, up: {}}
    costs = {q: {}, k: {}, o: {}, gate: {}, up: {}}

    excluded = set(incomplete_fused_group_dp_exclusions(stats, costs, P))
    mutable_stats = {name: value for name, value in stats.items()
                     if name not in excluded}
    mutable_costs = {name: value for name, value in costs.items()
                     if name not in excluded}

    assert excluded == {q, k}
    assert q not in mutable_stats
    assert k not in mutable_costs
    assert o in mutable_stats
    assert gate in mutable_stats
    assert up in mutable_costs


# Export must ignore the absent sibling + fused name of an incomplete fused
# group whose present members are BF16.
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
