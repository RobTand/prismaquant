"""Validate offline scale menus and solve exact budgets with explicit fixture prices."""
from fractions import Fraction

import pytest

from prismaquant import activation_operators as ops
from prismaquant.commingling_receipt import ScaleRung
from prismaquant.pact_exact_v2 import (
    Caps, EdgeFactor, Limits, PactV2Problem, PlacementRule, PricedBlockOption, PricedExecutionPlan,
    price_assignment, solve_pact_v2,
)
from prismaquant.pact_platform_tiers import format_operator, operator_problem, tier_admits_format
from tests.pact_v2_fixtures import BF, FP4, FP8

BASE = FP8 + "_R1024"
MOE = "model.layers.0.mlp.experts"
MEMBERS = tuple(f"{MOE}.{e}.{p}_proj" for e in range(2) for p in ("gate", "up", "down"))

@pytest.mark.parametrize("k", [32, 64, 128, 256])
def test_scale_group_and_activation_are_independent(k):
    name = ops.candidate_format(BASE, ops.FP8_T2, scale_group_k=k)
    assert name == f"{BASE}_S{k}@{ops.FP8_T2}"
    assert ops.candidate_scale_group_k(name) == k
    assert ops.base_rate_format(name) == BASE
    assert ops.candidate_activation(name) == ops.FP8_T2
    assert ops.candidate_format(name, ops.FP8_T2, scale_group_k=k) == name
    with pytest.raises(ValueError, match="conflicting scale_group_k"):
        ops.candidate_format(name, scale_group_k=256 if k == 128 else 128)


def test_offline_tiers_and_explicit_device_support():
    assert ops.MX_SCALE_GROUP_KS == (32, 64, 128, 256)
    assert ops.FP8_MX_SCALE_GROUP_KS == (128, 256)
    assert ops.LUT_SCALE_GROUP_K == (16, 32, 64, 128, 256)
    for k in (None, 32, 64, 128, 256):
        fmt = ops.candidate_format(BASE, scale_group_k=k)
        assert tier_admits_format("blackwell", fmt)
        assert tier_admits_format("fp8", fmt) == (k in (None, 128, 256))
        assert not tier_admits_format("a16", fmt)
        with pytest.raises(ValueError, match="supported_operators"):
            tier_admits_format("sm_89", fmt)
        assert not tier_admits_format("sm_89", fmt, {})
        supported = {format_operator(fmt): ("sm_89",)}
        assert tier_admits_format("sm_89", fmt, supported) == (k in (None, 128, 256))
    assert "excludes the MX scale group" in operator_problem("sm_89", BASE + "_S32", {})
    assert "lacks verified support" in operator_problem("sm_89", BASE + "_S128", {})


def test_reject_scale_errors():
    for name in [BASE+"_S"+s for s in ("", "0", "16", "512", "032", "32x", "32_S64")] + [
            f+"_R1024_S32" for f in (BF, "INT8", "PQ_INT8", "PQ_FP4_K1")]:
        with pytest.raises(ValueError, match="invalid scale_group_k"):
            ops.candidate_scale_group_k(name)
    for invalid in (0, 16, 512, True, 128.0, "128"):
        with pytest.raises(ValueError):
            ops.candidate_format(BASE, scale_group_k=invalid)


def test_routed_plane_compatibility():
    ops.validate_routed_formats([BASE + "_S128", BASE + "_S256"])
    with pytest.raises(ValueError, match="cannot mix CHANNEL and MX"):
        ops.validate_routed_formats([BASE, BASE + "_S128"])
    assert ops.family_default_scale_group_k(FP8) is None
    assert ops.family_default_scale_group_k(FP4) == 16


def test_exact_multiblock_scale_budgets():
    fp8 = [(BASE+suffix, 1024 if not suffix else ScaleRung(1024, int(suffix[2:])))
           for suffix in ("_S256", "_S128", "", "_S32")]
    fp4 = [(FP4+f"_R512_S{k}", ScaleRung(512,k)) for k in (256,64,16)]
    def price(fmt, q, family, name, loss):
        n = 6 if name == MOE else 1
        # Explicit 256 x 256 fixture planes. FP8 uses bytes and FP4 uses nibbles.
        plane_bytes = {FP8: {256: 256, 128: 512, None: 1024, 32: 2048},
                       FP4: {256: 128, 64: 512, 16: 2048}, BF: {None: 0}}
        plane = plane_bytes[family][ops.candidate_scale_group_k(fmt)]
        resident = wire = n * (32768 + plane)
        assignment = tuple((u,fmt) for u in (sorted(MEMBERS) if n == 6 else [name]))
        lane = ((family, "routed_moe" if n == 6 else "dense"),)
        return PricedBlockOption(assignment, loss, wire, (resident,), (0,), (0,), frozenset(), (0,), lane, lane)
    menus = [[price(f,q,FP8,name,3-i) for i,(f,q) in enumerate(fp8)] for name in ("dense", MOE)]
    menus += [[price(f,q,FP4,"lut",2-i) for i,(f,q) in enumerate(fp4)], [price(BF+"_R1024",1024,BF,"bf",0)]]
    edges = tuple(EdgeFactor(0, str(i), i, i+1, {}, equivalent_zero=True) for i in range(3))
    bound = PricedExecutionPlan(tuple(map(tuple,menus)), edges, frozenset(), {}, {frozenset(): (0,)},
                                0, (0,), PlacementRule((0,)), (Fraction(1),), "mixed scales")
    minimum = sum(menu[0].resident[0] for menu in menus)
    for delta, indices in ((0, (0,0,0,0)), (640, (1,0,1,0)), (14464, (3,3,2,0))):
        cap = minimum + delta
        problem = PactV2Problem(bound, Caps(10**8, (cap,), None, 100), 1, 1)
        result = solve_pact_v2(problem, goal="optimum", limits=Limits())
        assert result.complete
        point, = result.points
        expected = dict(pair for menu,i in zip(menus,indices) for pair in menu[i].assignment)
        assert dict(point.assignment) == expected
        assert point.totals.resident_by_rank == price_assignment(bound, point.assignment).resident_by_rank == (cap,)
