"""GLM fused projection groups in checkpoint and live names."""
import re


_GLM_SIBLINGS = {
    "gate_up_proj": ("gate_proj", "up_proj"),
    "fused_qkv_a_proj": ("q_a_proj", "kv_a_proj_with_mqa"),
    "wk_weights_proj": ("wk", "weights_proj"),
    "in_proj_qkvbfg_a": ("q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj"),
}


def glm_fused_sibling_leaf_mapping():
    return dict(_GLM_SIBLINGS)


def glm_fused_sibling_group(linear_qname: str, *, config=None):
    """Require a declared linear attention layer for KDA ownership."""
    source = linear_qname.removesuffix(".weight").replace(
        ".self_attn.forget_gate.f_a_proj", ".self_attn.f_a_proj")
    parent, _, leaf = source.rpartition(".")
    if leaf in _GLM_SIBLINGS["gate_up_proj"] and re.search(
            r"(?:^|\.)mlp(?:\.shared_experts|\.experts\.\d+)?$", parent):
        return parent + ".gate_up_proj"
    if parent.endswith(".self_attn.indexer") and leaf in _GLM_SIBLINGS["wk_weights_proj"]:
        return parent + ".wk_weights_proj"
    if not parent.endswith(".self_attn"):
        return None
    if leaf in _GLM_SIBLINGS["fused_qkv_a_proj"]:
        return parent + ".fused_qkv_a_proj"
    if leaf in _GLM_SIBLINGS["in_proj_qkvbfg_a"]:
        from .model_profiles.base import _read_config_value

        kinds = _read_config_value(config, "layer_types")
        layer = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn$", parent)
        if not layer or not isinstance(kinds, (list, tuple)) or int(layer[1]) >= len(kinds):
            raise ValueError(f"{source} needs a declared config with the layer type")
        if kinds[int(layer[1])] == "linear_attention":
            return parent + ".in_proj_qkvbfg_a"
    return None


def glm_fused_ownership_provider():
    """Use this module for both hooks of the GLM profile."""
    from . import glm_fused_ownership

    return glm_fused_ownership
