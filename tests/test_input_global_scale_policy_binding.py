"""Bind static scale prices to the policy that produced them."""
import pytest

pytest.importorskip("torch")

from prismaquant import nvfp4_activation_contract as nac
from prismaquant import joint_served_activation as activation

A4_FMT = "PQ_FP4_R896"
DENSE = "model.layers.0.self_attn.o_proj"
LEGACY = nac.LEGACY_INPUT_GLOBAL_SCALE_POLICY
FULL = nac.FULL_E4M3_INPUT_GLOBAL_SCALE_POLICY

#: A scalar produced by the legacy formula from a calibration maximum, rounded
#: exactly as an exported F32 tensor carries it.
LEGACY_SCALE = nac.input_global_scale_from_max_abs(37.5, policy=LEGACY)


def test_the_allocation_block_carries_the_cost_table_s_own_policy():
    from prismaquant.joint_served_activation import priced_static_scales

    block = priced_static_scales(
        {DENSE: A4_FMT},
        {DENSE: {A4_FMT: {"input_global_scale": LEGACY_SCALE}}},
        policy=LEGACY)
    assert block["input_global_scale_policy"] == LEGACY
    assert block["units"] == {DENSE: LEGACY_SCALE}


def test_a_cost_table_with_no_policy_is_refused_not_defaulted():
    """A table that never said is not a table that said 'legacy'."""
    from prismaquant.joint_served_activation import priced_static_scales

    with pytest.raises(ValueError, match="carries no activation_static_scales"):
        priced_static_scales(
            {DENSE: A4_FMT},
            {DENSE: {A4_FMT: {"input_global_scale": LEGACY_SCALE}}},
            policy=None)


def test_a_selection_that_priced_no_static_scale_names_no_policy():
    """No priced scalar, no formula to name -- and nothing invented either.

    The export gate refuses such a unit as unbound (its row never said what
    priced it) before it would ever ask for a policy, so requiring one here
    would refuse a dynamic-contract selection that is perfectly exportable.
    """
    from prismaquant.joint_served_activation import priced_static_scales

    block = priced_static_scales(
        {DENSE: "PQ_FP8_R1024"},
        {DENSE: {"PQ_FP8_R1024": {"output_mse": 0.1}}},
        policy=None)
    assert block == {"schema": activation.PRICED_STATIC_SCALES_SCHEMA,
                     "units": {}}


def test_an_alias_is_canonicalised_so_two_spellings_cannot_disagree():
    from prismaquant.joint_served_activation import priced_static_scales

    block = priced_static_scales(
        {DENSE: A4_FMT},
        {DENSE: {A4_FMT: {"input_global_scale": LEGACY_SCALE}}},
        policy="legacy")
    assert block["input_global_scale_policy"] == LEGACY


# ---------------------------------------------------------------------------
# The gate: the file's label and the allocation's label are one object
# ---------------------------------------------------------------------------

def test_the_two_policies_are_exactly_448x_apart():
    """The headroom question #624 records, stated as arithmetic.

    Nothing here is a preference between them: the legacy scalar puts every
    stored block scale in (0, 1] (underflow at 1024x below the calibration
    maximum, 448x of clip headroom above it), the full-E4M3 scalar puts them in
    (0, 448] (no clip headroom above the calibration maximum).  Which is better
    is a served measurement, not a constant.
    """
    legacy = nac.input_global_scale_from_max_abs(37.5, policy=LEGACY)
    full = nac.input_global_scale_from_max_abs(37.5, policy=FULL)
    assert full == pytest.approx(legacy * nac.FP8_E4M3_MAX, rel=1e-6)
