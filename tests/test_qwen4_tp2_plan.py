"""Check Qwen4 role splits and refuse unqualified TP2 plans (#5779)."""
import pytest

from prismaquant.model_profiles import profile_from_config
from prismaquant.pact_campaign_plan import campaign_plan_documents, legal_rank_shape

PACT = profile_from_config(dict(architectures=["Qwen4MoeForConditionalGeneration"])).structure_spec().pact
PLAIN = "PQ_FP8_R1024"
CENSUS = {
    "self_attn.q_proj": ("column", (8192, 2048)), "self_attn.k_proj": ("column", (512, 2048)),
    "self_attn.v_proj": ("column", (512, 2048)), "self_attn.o_proj": ("row", (2048, 4096)),
    "linear_attn.in_proj_qkv": ("column", (8192, 2048)), "linear_attn.in_proj_z": ("column", (4096, 2048)),
    "linear_attn.in_proj_b": ("column", (32, 2048)), "linear_attn.in_proj_a": ("column", (32, 2048)),
    "linear_attn.out_proj": ("row", (2048, 4096)),
    "ple.key_proj": ("column", (8192, 2048)), "ple.value_proj": ("column", (2048, 2048)),
    "mlp.shared_expert.gate_proj": ("column", (512, 2048)), "mlp.shared_expert.up_proj": ("column", (512, 2048)),
    "mlp.shared_expert.down_proj": ("row", (2048, 512)),
    "mlp.experts.0.gate_proj": ("column", (512, 2048)), "mlp.experts.0.up_proj": ("column", (512, 2048)),
    "mlp.experts.0.down_proj": ("row", (2048, 512)),
}
OUTSIDE_LAYERS = {"lm_head": ("column", (248320, 2048)), "mtp.fc_embedding": ("column", (2048, 2048)),
                  "mtp.fc_hidden": ("column", (2048, 2048)), "mtp.layers.0.self_attn.o_proj": ("row", (2048, 4096))}


def test_qwen4_roles_keep_their_k_splits_without_attesting_tp2():
    for unit, (axis, shape) in (CENSUS | OUTSIDE_LAYERS).items():
        assert PACT.tp_splits_for_role(unit.rsplit(".", 1)[-1]) == (2 if axis == "row" else None), unit
        structure = "routed_moe" if ".experts." in unit else "dense"
        assert legal_rank_shape(PLAIN, shape, 1, axis, structure) == shape
        with pytest.raises(ValueError, match="rank sharding requires qualified runtime geometry"):
            legal_rank_shape(PLAIN, shape, 2, axis, structure)


def test_pqx_refuses_tp2_before_opening_the_checkpoint(tmp_path):
    spec = dict(model="qwen4", tensor_parallel=2, candidate_formats={"dense": ["EXL3_K2"]})
    with pytest.raises(ValueError, match="PQX requires tensor_parallel=1"):
        campaign_plan_documents(spec, tmp_path)
