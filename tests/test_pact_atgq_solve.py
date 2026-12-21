"""Stage 2 for mixed PQX codecs: E-tuple fused groups, dominance pruning and ATGQ1 MoE plan tables (T-SOLVE-1..3).

Oracles: brute-force enumeration of every member tuple under the same caps, and the frozen ABI table formula."""
import itertools
import random
from fractions import Fraction

import pytest

from prismaquant import atgq_spec
from prismaquant.exl3_spec import native_linear_bytes
from prismaquant.fused_tuple_pruner import prune_dominated
from prismaquant.pact_campaign_mixed import codec_set, exl3_block_options
from prismaquant.pact_exact_v2 import CoverageError, price_assignment
from prismaquant.pact_v2_binder import (EXL3_BYTE_SCOPE, WorkloadCaps, bind_exl3_problem, solve_exl3_schedule,
                                        validate_pqx_assignment)

A2, A4, K3, BF16 = "ATGQ1_KA2_M0000", "ATGQ1_KA4_M0000", "EXL3_K3", "BF16"
EXT = dict(compat_profile="extended")
QKV = ("l0.q_proj", "l0.k_proj", "l0.v_proj")
UNITS = {m: dict(structure="dense", in_features=64, out_features=n) for m, n in zip(QKV, (64, 32, 32))}
# Signed whole-group residuals by codec set (decode phase, ms): a joint launch can be cheaper than its parts.
PSI = {"atgq1": {"decode": -0.02}, "mul1": {"decode": 0.0}, "bf16": {"decode": 0.0}, "atgq1+mul1": {"decode": 0.05},
       "atgq1+bf16": {"decode": 0.04}, "bf16+mul1": {"decode": 0.03}, "atgq1+bf16+mul1": {"decode": 0.07}}


def _costs(seed):
    rng = random.Random(seed)
    return {m: {f: dict(b2=rng.uniform(0.1, 1.0) * scale, phase_ms={"decode": rng.uniform(0.01, 0.1)})
                for f, scale in ((A2, 8), (A4, 3), (K3, 5), (BF16, 0.2))} for m in QKV}


def _schedule(units, costs, *, fused=(), degree=1, phase_ms=None):
    blocks = list(exl3_block_options(units, costs, gated=True, degree=degree, phase_ms=phase_ms or {"capacity": 0},
                                     fused_groups=fused, **EXT))
    return dict(lane="exl3", byte_scope=EXL3_BYTE_SCOPE, units=units, gated=True, blocks=blocks,
                fixed=dict(fixed_wire=0, fixed_resident=[0] * degree), fixed_wire=0, fixed_resident=[0] * degree,
                **EXT, **({"fused_groups": list(fused)} if fused else {}))


def _brute(costs, wire_cap=None, time_cap=None):
    """Every raw member tuple, no pruning: (loss, wire, decode ms) of each feasible one."""
    rows = []
    for choice in itertools.product(*(sorted(costs[m]) for m in QKV)):
        assignment = dict(zip(QKV, choice))
        loss = sum(Fraction(costs[m][f]["b2"]) for m, f in assignment.items())
        wire, _ = validate_pqx_assignment(assignment, UNITS, {}, True, 1, **EXT)
        ms = sum(Fraction(costs[m][f]["phase_ms"]["decode"]) for m, f in assignment.items())
        ms += Fraction(PSI[codec_set(choice)]["decode"])
        if (wire_cap is None or wire <= wire_cap) and (time_cap is None or ms <= time_cap):
            rows.append((loss, wire, ms, assignment))
    return rows


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rust_optimum_equals_brute_force_over_every_tuple(seed):
    """T-SOLVE-1: the pact-solve-rs optimum of a 3-member QKV group under wire and latency caps."""
    costs = _costs(seed)
    schedule = _schedule(UNITS, costs, fused=[dict(members=list(QKV), psi_ms=PSI)])
    every = _brute(costs)
    wires, times = sorted({w for _, w, _, _ in every}), sorted({t for _, _, t, _ in every})
    for wire_cap, time_cap in ((None, None), (wires[len(wires) // 3], None), (None, times[len(times) // 2]),
                               (wires[len(wires) // 2], times[len(times) // 2])):
        feasible = _brute(costs, wire_cap, time_cap)
        result = solve_exl3_schedule(schedule, WorkloadCaps(wire_cap, None, None, time_cap))
        if not feasible:
            assert result.status == "infeasible"
            continue
        chosen = dict(result.points[0].assignment)
        assert sum(Fraction(costs[m][f]["b2"]) for m, f in chosen.items()) == min(r[0] for r in feasible)


def test_pruning_keeps_every_capped_optimum():
    """T-SOLVE-2: 100 seeded cap draws give the same optimum loss before and after removing dominated tuples."""
    rng = random.Random(7)
    costs = _costs(11)
    (menu,) = _schedule(UNITS, costs, fused=[dict(members=list(QKV), psi_ms=PSI)])["blocks"]
    every = _brute(costs)
    assert len(menu) < len(every)
    kept = [(Fraction(o["loss"]), o["wire_bytes"], Fraction(o["phase_ms"]["decode"])) for o in menu]
    for _ in range(100):
        wire_cap = rng.choice([w for _, w, _, _ in every])
        time_cap = rng.choice([t for _, _, t, _ in every])
        before = [l for l, w, t, _ in every if w <= wire_cap and t <= time_cap]
        after = [l for l, w, t in kept if w <= wire_cap and t <= time_cap]
        assert (min(before) if before else None) == (min(after) if after else None)


def test_dominance_filter_is_exact_on_ties_and_strict_points():
    assert prune_dominated([(1, 2), (1, 2), (2, 2), (0, 3)], lambda v: v) == [(1, 2), (1, 2), (0, 3)]


def test_unmeasured_codec_set_is_capacity_only():
    costs = {m: {f: dict(b2=1.0) for f in (A4, K3)} for m in QKV}
    schedule = _schedule(UNITS, costs, fused=[dict(members=list(QKV))])
    assert {o["time_source"] for o in schedule["blocks"][0]} == {"isolated"}
    assert bind_exl3_problem(schedule, WorkloadCaps(None, None, None, None)).plan.blocks
    timed = {m: {f: dict(b2=1.0, phase_ms={"decode": 0.1}) for f in (A4, K3)} for m in QKV}
    with pytest.raises(ValueError, match="no measured psi_ms"):
        _schedule(UNITS, timed, fused=[dict(members=list(QKV), psi_ms={"atgq1": {"decode": 0.0}})])


def _moe_units():
    units = {}
    for layer in ("L0", "L1"):
        for expert in (0, 1):
            for proj in ("gate", "up", "down"):
                units[f"{layer}.experts.{expert}.{proj}"] = dict(structure="routed_moe", in_features=32, out_features=48,
                                                                 moe_role=[layer, expert, proj])
    return units


def test_moe_plan_tables_are_charged_once_per_layer_with_an_atgq1_expert():
    """T-SOLVE-3: 48*E*R + 4*E + 8*E_global on the owning rank, only when the layer selects ATGQ1."""
    units = _moe_units()
    costs = {u: {A4: dict(b2=1.0), K3: dict(b2=2.0)} for u in units}
    problem = bind_exl3_problem(_schedule(units, costs), WorkloadCaps(None, None, None, None))
    table = 48 * 2 * 3 + 4 * 2 + 8 * 2
    assert atgq_spec.moe_plan_table_bytes(2, 3, 2) == table

    def totals(fmt_of):
        return price_assignment(problem.plan, tuple(sorted((u, fmt_of(u)) for u in units)))

    legacy = totals(lambda u: K3)
    assert not legacy.breakdown.first_use
    one = totals(lambda u: A4 if u.startswith("L0.") and not u.endswith("down") else K3)
    assert dict(one.breakdown.first_use) == {("table", 0, "atgq1_moe_plan:L0"): (0, (table,))}
    both = totals(lambda u: A4)
    assert len(both.breakdown.first_use) == 2
    per_leaf = atgq_spec.atgq_linear_bytes(32, 48, 4).resident_bytes
    assert both.resident_by_rank[0] == len(units) * per_leaf + 2 * table


def test_native_leaf_bytes_follow_the_wire_shapes():
    assert native_linear_bytes("BF16", 64, 32).resident_bytes == 2 * 64 * 32
    assert native_linear_bytes("FP8_E4M3", 64, 32).resident_bytes == 64 * 32 + 4 * 32
    assert native_linear_bytes("NVFP4", 64, 32).resident_bytes == 64 * 32 // 2 + 64 * 32 // 16 + 4
    nvfp4 = 64 * 64 // 2 + 64 * 64 // 16 + 4
    assert validate_pqx_assignment({"p": "NVFP4"}, {"p": UNITS["l0.q_proj"]}, {}, True, 1, **EXT) == (nvfp4, (nvfp4,))
    units = _moe_units()
    with pytest.raises(CoverageError, match="routed expert needs a trellis format"):
        validate_pqx_assignment({"L0.experts.0.down": BF16}, units, {"L0.experts.0.down": ("L0", 0, "down")}, True, 1, **EXT)
