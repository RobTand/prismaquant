"""Static scale consumers read the registry contract."""
import dataclasses

import pytest

from prismaquant import format_registry as fr
from prismaquant import nvfp4_activation_contract as owner


@pytest.fixture
def fp8_gains_a_static_contract(monkeypatch):
    """The hazard #221 names, made real: a SECOND row gets a contract.

    One ``dataclasses.replace`` in a distant file -- which is the point.  The
    execution string is deliberately NOT an NVFP4 one, so a refusal that still
    says "NVFP4" is visibly restating a name instead of reading the contract.
    ``group_size`` stays 16 only so the contract's oracle remains callable;
    nothing here asserts anything about FP8 numerics.
    """
    row = fr.REGISTRY["FP8_E4M3"]
    assert row.static_activation_contract is None, (
        "fixture precondition: FP8_E4M3 must not already carry a contract")
    contract = owner.StaticActivationContract(
        execution="e4m3_per_tensor_static", group_size=16)
    monkeypatch.setitem(
        fr.REGISTRY, "FP8_E4M3",
        dataclasses.replace(row, static_activation_contract=contract))
    return contract


# --------------------------------------------------------------- nothing moves

def test_the_two_predicates_coincide_over_the_whole_registry_today():
    """The auditor's proof, kept as a pin: this fix changes no resolution.

    If a second row ever gains a contract this test is the one that must be
    updated -- deliberately, by whoever adds it -- and by then every consumer
    already reads the row rather than the name.
    """
    rows = sorted(fr.REGISTRY)
    # 80 until 2026-09-25, when the 52 retired codebook rows (NVFP4_CB_K*,
    # FP8_CB_K*) left the registry (#1304); none of them carried a contract,
    # so the equivalence below was re-derived and still holds.
    assert len(rows) == 28, (
        f"the registry grew to {len(rows)} rows; re-derive the equivalence "
        "below before trusting it")
    by_name = {n for n in rows if fr.canonical_format_name(n) == "NVFP4"}
    by_contract = {n for n in rows
                   if fr.REGISTRY[n].static_activation_contract is not None}
    assert by_name == by_contract == {"NVFP4"}


def test_static_scale_lookup_tracks_the_registry(fp8_gains_a_static_contract):
    from prismaquant.joint_served_activation import static_activation_contract_for

    assert static_activation_contract_for("FP8_E4M3") is fp8_gains_a_static_contract
    assert static_activation_contract_for("NVFP4") is owner.NVFP4_SERVED_ACTIVATION_CONTRACT
    assert static_activation_contract_for("BF16") is None
