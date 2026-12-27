"""Opt-in routed allocation policy, exercised before any stack aggregation."""

import pytest

from prismaquant import source_format_contracts
from prismaquant import allocator_candidates as ac
from prismaquant import format_registry as fr
from prismaquant import serving_profiles as sp

PROFILE = "research"
ROUTED = "model.language_model.layers.4.mlp.experts.17.gate_proj"


def test_research_allows_stock_candidates():
    assert sp.load_serving_profile(None).id == PROFILE
    for fmt in ("BF16", "NVFP4", "FP8_E4M3"):
        assert sp.check_serving_format(PROFILE, ROUTED, fmt).legal


def test_packed_rule_keeps_exact_denials_and_scope():
    rule = sp.ServingFormatRule.from_dict(dict(id="packed", scope="packed_experts",
        allow_formats=["BF16", "FP8_E4M3"], deny_formats=["FP8_E4M3"]))
    assert rule.check(ROUTED, "BF16", packed_expert=True).legal
    assert not rule.check(ROUTED, "FP8_E4M3", packed_expert=True).legal
    assert not rule.check(ROUTED, "NVFP4", packed_expert=True).legal
    assert rule.check(ROUTED, "NVFP4", packed_expert=False) is None
    with pytest.raises(ValueError, match="unknown scope"):
        sp.ServingFormatRule.from_dict(dict(id="bad", scope="expert"))


def candidate_table(names, specs, *, shape=(2048, 4096), packed=False):
    stats = {name: dict(h_trace=1., n_params=shape[0]*shape[1]*(2 if packed else 1),
        in_features=shape[1], out_features=shape[0], num_experts=2 if packed else 0)
        for name in names}
    costs = {name: {spec.name: dict(output_mse=0. if spec.name == 'BF16' else 1e-4,
        weight_mse=0. if spec.name == 'BF16' else 1e-4, output_mse_measured=True)
        for spec in specs} for name in names}
    return stats, costs


def test_family_allowance_does_not_bypass_shape_refusal():
    specs = [fr.get_format("NVFP4"), fr.get_format("BF16")]
    stats, costs = candidate_table([ROUTED], specs, shape=(2048, 4095))
    masks = []
    result = ac.build_candidates(stats, costs, specs, target_profile=PROFILE,
        source_manifest={ROUTED: 'bf16'}, mask_records=masks).candidates
    assert {candidate.fmt for candidate in result[ROUTED]} == {'BF16'}
    assert [(m['format'], m['reason']) for m in masks] == [
        ("NVFP4", "group_divisibility")]


def test_family_allowance_does_not_bypass_source_ceiling():
    decision = ac.check_format_applicability((2048, 4096), "MXFP8_E4M3", qname=ROUTED,
        source_kind='fp8', target_profile=PROFILE)
    assert not decision.legal
    assert decision.reason == source_format_contracts.SOURCE_BPP_EXCEEDED_REASON
