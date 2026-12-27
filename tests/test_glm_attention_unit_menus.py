"""GLM MLA's absorbed kv_b projection prices BF16 activations only (#2096)."""
import pytest

from prismaquant import format_registry as fr
from prismaquant.model_profiles.glm5_next import Glm5NextProfile


KV = "model.language_model.layers.3.self_attn.kv_b_proj"
Q = "model.language_model.layers.3.self_attn.q_b_proj"


@pytest.mark.parametrize("fmt,changes", [("BF16", False), ("MXFP8A16", False),
                                          ("FP8_E4M3", True), ("NVFP4", True)])
def test_absorbed_projection_allows_only_unchanged_inputs(fmt, changes):
    profile = Glm5NextProfile()
    spec = fr.get_format(fmt)
    assert spec.act_quant_changes_input is changes
    assert profile.linear_requires_unquantized_activations(KV)
    assert not profile.linear_requires_unquantized_activations(Q)


@pytest.mark.parametrize("name", [KV, "model.layers.3.self_attn.kv_b_proj",
    "language_model.model.layers.3.self_attn.kv_b_proj",
    "model.layers.45.self_attn.kv_b_proj.weight", "self_attn.kv_b_proj"])
def test_unit_policy_recognizes_checkpoint_live_and_served_spellings(name):
    profile = Glm5NextProfile()
    assert profile.linear_requires_unquantized_activations(name) is True
    assert profile.is_pinned_name(name)


@pytest.mark.parametrize("name", [Q, "model.layers.3.mlp.kv_b_proj",
    "model.layers.3.self_attn.kv_b_proj_extra", "lm_head"])
def test_unit_policy_does_not_constrain_other_linears(name):
    assert Glm5NextProfile().linear_requires_unquantized_activations(name) is False
