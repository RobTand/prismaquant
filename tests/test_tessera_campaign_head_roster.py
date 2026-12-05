"""The campaign includes an output head only when the pinned lane admits it."""
import json
from types import SimpleNamespace

import pytest

from prismaquant import tessera_campaign as tc
from prismaquant.model_profiles.glm5_next import Glm5NextProfile


def _linears(layer, group, leaves):
    return tuple(f"model.language_model.layers.{layer}.{group}.{leaf}" for leaf in leaves.split())


_KDA = "q_proj k_proj v_proj b_proj forget_gate.f_a_proj forget_gate.f_b_proj g_a_proj g_b_proj o_proj"
_MLP = "gate_proj up_proj down_proj"
_DENSE = _linears(0, "mlp", _MLP)
_SHARED = _linears(3, "mlp.shared_experts", _MLP)
_GLM_LINEARS = (
    *_linears(0, "self_attn", _KDA), *_DENSE,
    *_linears(3, "self_attn", "q_a_proj q_b_proj kv_a_proj_with_mqa kv_b_proj o_proj"),
    *_linears(3, "self_attn.indexer", "wq_b wk weights_proj"),
    *_linears(3, "mlp", "gate"), *_SHARED, *_linears(4, "self_attn", _KDA),
    "lm_head", "model.language_model.embed_tokens",
)


@pytest.mark.parametrize("admitted", [False, True])
def test_glm_head_roster_uses_lane_admission(admitted):
    profile = Glm5NextProfile()
    roster = tc.campaign_roster(_GLM_LINEARS, profile, head_admitted=admitted)
    assert roster.lifted == ()
    assert set(roster.dense) == set((*_DENSE, *_SHARED)) | ({"lm_head"} if admitted else set())
    assert not profile.is_pinned_name("lm_head")


def test_non_head_lift_keeps_its_census_scope(tmp_path):
    profile = Glm5NextProfile()
    name, = _linears(0, "self_attn", "q_proj")
    roster = tc.campaign_roster(_GLM_LINEARS, profile, allow_pinned=name,
                                pinned_roster_only=True, head_admitted=True)
    assert roster.dense == roster.lifted == (name,)
    body = SimpleNamespace(model="m", nsamples=4, seqlen=8, seed=0, layer_stride=1,
                           allow_pinned=None, pinned_roster_only=False, calibration_input_receipt=None)
    args = SimpleNamespace(**dict(vars(body), allow_pinned=name, pinned_roster_only=True))
    payload = tc.calibration_census(
        {name: 3}, {name: 1.0}, args=args, groups={name: [name]}, dense_targets=[name],
        expert_targets=[], shapes={name: (2, 2)}, identity={"text_sha256": "t", "fit_ids_sha256": "f"},
        pinned_roster=tc.pinned_roster_block(args, roster))
    path = tmp_path / "census.json"
    path.write_text(json.dumps(payload))
    assert payload["pinned_roster"]["lifted"] == [name]
    tc.load_calibration_census(path, request=args)
    with pytest.raises(RuntimeError, match="must be the same scope"):
        tc.load_calibration_census(path, request=body)


def test_a_head_token_cannot_lift_any_unit():
    with pytest.raises(ValueError, match="lift no profile-pinned Linear"):
        tc.campaign_roster(_GLM_LINEARS, Glm5NextProfile(), allow_pinned="lm_head")


def test_current_producer_body_plan_still_refuses_a_quantized_head(tmp_path):
    import torch
    from safetensors.torch import save_file
    from prismaquant import tessera_plan_writer as writer

    # Run the pinned producer's source-header census.
    (tmp_path / 'config.json').write_text(json.dumps({
        'architectures': ['Glm5NextForConditionalGeneration'], 'model_type': 'glm5_next'}))
    save_file({'lm_head.weight': torch.ones(32, 32),
               'model.language_model.layers.0.mlp.down_proj.weight': torch.ones(32, 32)},
              tmp_path / 'model.safetensors')
    surface = writer.tessera_surface()
    _, shapes, _, _ = surface.quantizable(tmp_path)
    assert 'lm_head.weight' not in shapes
    with pytest.raises(writer.PlanError, match='absent from the producer.*body projection'):
        writer.plan_from_assignment(
            {'lm_head': {'tessera_format': 'TESSERA_E4M3_K1_R1024'}},
            shapes, {}, {}, model=tmp_path, cover='as-allocated',
            allow_disagreement=False, surface=surface, with_control=False)
