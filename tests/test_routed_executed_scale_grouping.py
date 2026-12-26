"""Group routed static activation scales by projection and execution stage."""
import pytest

pytest.importorskip("torch")

from prismaquant import nvfp4_activation_contract as nac

ROUTED_FMT = "PQ_FP4_R896"
A8_FMT = "PQ_FP8_R1024"
DENSE = "model.layers.0.self_attn.o_proj"
POLICY = nac.LEGACY_INPUT_GLOBAL_SCALE_POLICY


def _expert(layer, index, proj):
    return f"model.layers.{layer}.mlp.experts.{index}.{proj}"


def _per_unit_stamp():
    return {"schema": nac.ROUTED_EXECUTED_SCALE_GROUPING_SCHEMA,
            "grouping": nac.ACTIVATION_SCALE_GROUPING_PER_UNIT}


# ---------------------------------------------------------------------------
# Membership
# ---------------------------------------------------------------------------

def test_gate_and_up_share_one_group_and_down_is_its_own():
    """w13 (gate+up) and w2 (down) are two different executed tensors."""
    w13 = nac.routed_expert_scale_group(_expert(3, 0, "gate_proj"))
    w13_up = nac.routed_expert_scale_group(_expert(3, 7, "up_proj"))
    w2 = nac.routed_expert_scale_group(_expert(3, 0, "down_proj"))
    assert w13 is not None and w2 is not None
    assert w13[2] == "w13" and w2[2] == "w2"
    assert w13[0] == w13_up[0]
    assert w13[0] != w2[0]
    assert w13[1] == w2[1] == "model.layers.3.mlp.experts"


def test_the_group_key_separates_layers_and_stages():
    down3 = nac.routed_expert_scale_group(_expert(3, 0, "down_proj"))[0]
    down4 = nac.routed_expert_scale_group(_expert(4, 0, "down_proj"))[0]
    gate3 = nac.routed_expert_scale_group(_expert(3, 0, "gate_proj"))[0]
    assert len({down3, down4, gate3}) == 3


def test_dense_and_native_packed_names_are_not_per_expert():
    for name in ("model.layers.0.mlp.down_proj",
                 "model.layers.3.mlp.experts.gate_up_proj",
                 "model.layers.3.mlp.experts.down_proj"):
        assert not nac.is_routed_expert_projection_name(name)
        assert nac.routed_expert_scale_group(name) is None


def test_an_unknown_per_expert_leaf_is_per_expert_but_ungroupable():
    """The shape and the group are separate answers, so callers can refuse."""
    name = _expert(3, 0, "bogus_proj")
    assert nac.is_routed_expert_projection_name(name)
    assert nac.routed_expert_scale_group(name) is None
    with pytest.raises(ValueError, match="no routed-MoE"):
        nac.routed_static_scale_grouping([DENSE, name])


def test_the_declaration_producer():
    assert nac.routed_static_scale_grouping([DENSE]) is None
    assert nac.routed_static_scale_grouping([]) is None
    assert nac.routed_static_scale_grouping(
        [DENSE, _expert(3, 0, "down_proj")]) == _per_unit_stamp()

def test_the_allocator_block_declares_per_unit_for_routed_static_rows_only():
    from prismaquant.joint_served_activation import PRICED_STATIC_SCALES_SCHEMA, priced_static_scales

    routed = _expert(3, 0, "down_proj")
    assignment = {routed: ROUTED_FMT, DENSE: ROUTED_FMT}
    costs = {routed: {ROUTED_FMT: {"input_global_scale": 0.5}},
             DENSE: {ROUTED_FMT: {"input_global_scale": 0.25}}}
    assert priced_static_scales(assignment, costs, policy=POLICY)[
        "activation_scale_grouping"] == _per_unit_stamp()
    # Dense-only: one scale per executed tensor already, no declaration.
    assert "activation_scale_grouping" not in priced_static_scales(
        {DENSE: ROUTED_FMT}, costs, policy=POLICY)
    # An A8 routed row carries no static scale, so the block is unchanged.
    a8 = {routed: {A8_FMT: {"output_mse": 0.1}}}
    assert priced_static_scales({routed: A8_FMT}, a8, policy=POLICY) == {
        "schema": PRICED_STATIC_SCALES_SCHEMA, "units": {}}
