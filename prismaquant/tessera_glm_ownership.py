"""GLM fused module names and members from Tessera metadata."""

def glm_fused_sibling_group(linear_qname: str, *, config=None):
    """Resolve the GLM fused owner through the runtime's authoritative rule."""
    from tessera.metadata import fused_module

    source = linear_qname.replace(".self_attn.forget_gate.f_a_proj", ".self_attn.f_a_proj")
    tensor = source if source.endswith(".weight") else source + ".weight"
    fused = fused_module(tensor, "Glm5NextForConditionalGeneration", config=config)
    return None if fused is None else fused[0]


def glm_fused_sibling_leaf_mapping():
    """Read GLM fused members from the same runtime owner."""
    from tessera.metadata import fused_module, glm_fused_groups

    owner, mlp_members = fused_module("model.layers.0.mlp.gate_proj.weight")
    return {owner.rsplit(".", 1)[-1]: tuple(member.rsplit(".", 2)[1] for member in mlp_members),
            **dict(glm_fused_groups())}
