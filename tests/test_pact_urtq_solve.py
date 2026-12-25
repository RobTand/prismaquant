"""Stage 2 for mixed PQX codecs: E-tuple fused groups, dominance pruning and URTQ1 MoE plan tables (T-SOLVE-1..3).

Oracles: brute-force enumeration of every member tuple under the same caps, the pinned vllm-pqx stacked-launch
admission table, and the frozen ABI table formula. Fused groups read the pinned runtime contract, so this module runs
in the PQX contract lane with the vllm-pqx source on the path."""
import itertools
import random
from fractions import Fraction

import pytest
from vllm_pqx.runtime_contract import stacked_codec_set_admitted

from prismaquant import urtq_spec
from prismaquant.exact_mckp import solve_exact_mckp
from prismaquant.pqx_spec import native_linear_bytes
from prismaquant.fused_tuple_pruner import prune_dominated_tuples
from prismaquant.pact_campaign_mixed import codec_set, pqx_block_options
from prismaquant.pact_exact_v2 import CoverageError, price_assignment
from prismaquant.pact_v2_binder import (PQX_BYTE_SCOPE, WorkloadCaps, bind_pqx_problem, solve_pqx_schedule,
                                        validate_pqx_assignment)

A2, A4, FP8, K3, BF16 = "URTQ1_KA2_M0000", "URTQ1_KA4_M0000", "FP8_E4M3", "EXL3_K3", "BF16"
EXT = dict(compat_profile="extended")
QKV = ("l0.q_proj", "l0.k_proj", "l0.v_proj")
UNITS = {m: dict(structure="dense", in_features=64, out_features=n) for m, n in zip(QKV, (64, 32, 32))}
# Signed whole-group residuals by codec set (decode phase, microseconds): a joint launch can beat its parts.
PSI_US = {"urtq1": {"decode": -20}, "fp8_e4m3": {"decode": 0}, "bf16": {"decode": 0}, "fp8_e4m3+urtq1": {"decode": 50},
          "bf16+urtq1": {"decode": 40}, "bf16+fp8_e4m3": {"decode": 30}, "bf16+fp8_e4m3+urtq1": {"decode": 70}}
TARGET = dict(workload="decode-m1", silicon="gb10_sm121a", image="sha256:" + "0" * 64)
GROUP = dict(members=list(QKV), psi_us=PSI_US, site="layers.0.qkv_proj", **TARGET)
CODEC = {A2: "urtq1", A4: "urtq1", FP8: "fp8_e4m3", K3: "mul1", BF16: "bf16"}


def _costs(seed):
    rng = random.Random(seed)
    return {m: {f: dict(b2=rng.uniform(0.1, 1.0) * scale, phase_ms={"decode": rng.uniform(0.01, 0.1)})
                for f, scale in ((A2, 8), (A4, 3), (FP8, 1.5), (BF16, 0.2))} for m in QKV}


def _schedule(units, costs, *, fused=(), degree=1, phase_ms=None):
    blocks = list(pqx_block_options(units, costs, gated=True, degree=degree, phase_ms=phase_ms or {"capacity": 0},
                                     fused_groups=fused, serving_target=TARGET, **EXT))
    return dict(lane="pqx", byte_scope=PQX_BYTE_SCOPE, units=units, gated=True, blocks=blocks,
                fixed=dict(fixed_wire=0, fixed_resident=[0] * degree), fixed_wire=0, fixed_resident=[0] * degree,
                **EXT, **({"fused_groups": list(fused)} if fused else {}))


def _brute(costs, wire_cap=None, time_cap=None):
    """Every raw member tuple the runtime admits, no pruning: (loss, wire, decode ms) of each feasible one."""
    rows = []
    for choice in itertools.product(*(sorted(costs[m]) for m in QKV)):
        if not stacked_codec_set_admitted(tuple(CODEC[f] for f in choice)):
            continue
        assignment = dict(zip(QKV, choice))
        loss = sum(Fraction(costs[m][f]["b2"]) for m, f in assignment.items())
        wire, _ = validate_pqx_assignment(assignment, UNITS, {}, True, 1, **EXT)
        ms = sum(Fraction(costs[m][f]["phase_ms"]["decode"]) for m, f in assignment.items())
        ms += Fraction(PSI_US["+".join(sorted({CODEC[f] for f in choice}))]["decode"], 1000)
        if (wire_cap is None or wire <= wire_cap) and (time_cap is None or ms <= time_cap):
            rows.append((loss, wire, ms, assignment))
    return rows


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rust_optimum_equals_brute_force_over_every_tuple(seed):
    """T-SOLVE-1: the pact-solve-rs optimum of a 3-member QKV group under wire and latency caps."""
    costs = _costs(seed)
    schedule = _schedule(UNITS, costs, fused=[GROUP])
    every = _brute(costs)
    wires, times = sorted({w for _, w, _, _ in every}), sorted({t for _, _, t, _ in every})
    for wire_cap, time_cap in ((None, None), (wires[len(wires) // 3], None), (None, times[len(times) // 2]),
                               (wires[len(wires) // 2], times[len(times) // 2])):
        feasible = _brute(costs, wire_cap, time_cap)
        result = solve_pqx_schedule(schedule, WorkloadCaps(wire_cap, None, None, time_cap))
        if not feasible:
            assert result.status == "infeasible"
            continue
        chosen = dict(result.points[0].assignment)
        assert sum(Fraction(costs[m][f]["b2"]) for m, f in chosen.items()) == min(r[0] for r in feasible)


def test_pruning_keeps_every_capped_optimum():
    """T-SOLVE-2: 100 seeded cap draws give the same optimum loss before and after removing dominated tuples."""
    rng = random.Random(7)
    costs = _costs(11)
    (menu,) = _schedule(UNITS, costs, fused=[GROUP])["blocks"]
    every = _brute(costs)
    assert len(menu) < len(every)
    kept = [(Fraction(o["loss"]), o["wire_bytes"], Fraction(o["phase_ms"]["decode"])) for o in menu]
    for _ in range(100):
        wire_cap = rng.choice([w for _, w, _, _ in every])
        time_cap = rng.choice([t for _, _, t, _ in every])
        before = [l for l, w, t, _ in every if w <= wire_cap and t <= time_cap]
        after = [l for l, w, t in kept if w <= wire_cap and t <= time_cap]
        assert (min(before) if before else None) == (min(after) if after else None)


def test_rates_below_2_bits_open_tight_budgets_and_never_cost_a_loose_one():
    """At each byte cap a menu with 1 and 1.5 bits has at most the loss of the same menu from 2 bits, and both solvers
    agree. The caps below all-2-bit are feasible only with 1 and 1.5 bits. A cap that affords the top rate selects neither."""
    rng, rates = random.Random(25), (1, 1.5, 2, 2.5, 3, 4)
    units = {f"u{i}": dict(structure="dense", in_features=64, out_features=16 * rng.randint(1, 4)) for i in range(8)}
    weight = {u: 10 ** rng.uniform(-1, 1) for u in units}
    size = {(u, r): urtq_spec.urtq_linear_bytes(64, units[u]["out_features"], r).disk_bytes for u in units for r in rates}
    b2 = {(u, r): weight[u] * 4.0 ** -r for u in units for r in rates}
    uniform = {r: sum(size[u, r] for u in units) for r in rates}

    def solve(menu, cap):
        costs = {u: {urtq_spec.format_urtq_name(r): dict(b2=b2[u, r]) for r in menu} for u in units}
        result = solve_pqx_schedule(_schedule(units, costs), WorkloadCaps(cap, None, None, None))
        exact = solve_exact_mckp({u: [(urtq_spec.format_urtq_name(r), int(Fraction(b2[u, r]) * 2 ** 80), size[u, r]) for r in menu]
                                  for u in units}, max_bytes=cap)
        assert (exact is None) == (result.status == "infeasible")
        if exact is None:
            return None, None
        picks = [{u: urtq_spec.parse_urtq_format_name(f) for u, f in dict(a).items()} for a in (result.points[0].assignment, exact)]
        loss = [sum(Fraction(b2[u, r]) for u, r in p.items()) for p in picks]
        assert loss[0] == loss[1]
        return loss[0], picks[0]

    for cap in (uniform[1], (uniform[1] + uniform[1.5]) // 2, uniform[1.5], uniform[2], uniform[2.5], uniform[3], uniform[4]):
        (loss, picks), (narrow, base) = solve(rates, cap), solve(rates[2:], cap)
        assert (narrow is None) == (cap < uniform[2]) and (narrow is None or loss <= narrow)
        assert cap >= uniform[2] or min(picks.values()) < 2
        assert cap != uniform[1] or set(picks.values()) == {1}
        assert cap != uniform[4] or picks == base == dict.fromkeys(units, 4)


def test_dominance_filter_is_exact_on_ties_and_strict_points():
    assert prune_dominated_tuples([(1, 2), (1, 2), (2, 2), (0, 3)], lambda v: v) == [(1, 2), (1, 2), (0, 3)]


def test_unmeasured_codec_set_is_capacity_only():
    costs = {m: {f: dict(b2=1.0) for f in (A4, FP8)} for m in QKV}
    schedule = _schedule(UNITS, costs, fused=[dict(members=list(QKV))])
    assert {o["time_source"] for o in schedule["blocks"][0]} == {"isolated"}
    assert bind_pqx_problem(schedule, WorkloadCaps(None, None, None, None)).plan.blocks
    timed = {m: {f: dict(b2=1.0, phase_ms={"decode": 0.1}) for f in (A4, FP8)} for m in QKV}
    with pytest.raises(ValueError, match="no measured psi_us"):
        _schedule(UNITS, timed, fused=[dict(GROUP, psi_us={"urtq1": {"decode": 0}})])


def _moe_units():
    units = {}
    for layer in ("L0", "L1"):
        for expert in (0, 1):
            for proj in ("gate", "up", "down"):
                units[f"{layer}.experts.{expert}.{proj}"] = dict(structure="routed_moe", in_features=32, out_features=48,
                                                                 moe_role=[layer, expert, proj])
    return units


def test_moe_plan_tables_are_charged_once_per_layer_with_an_urtq1_expert():
    """T-SOLVE-3: 48*E*R + 4*E + 8*E_global on the owning rank, only when the layer selects URTQ1."""
    units = _moe_units()
    costs = {u: {A4: dict(b2=1.0), K3: dict(b2=2.0)} for u in units}
    problem = bind_pqx_problem(_schedule(units, costs), WorkloadCaps(None, None, None, None))
    table = 48 * 2 * 3 + 4 * 2 + 8 * 2
    assert urtq_spec.moe_plan_table_bytes(2, 3, 2) == table

    def totals(fmt_of):
        return price_assignment(problem.plan, tuple(sorted((u, fmt_of(u)) for u in units)))

    legacy = totals(lambda u: K3)
    assert not legacy.breakdown.first_use
    one = totals(lambda u: A4 if u.startswith("L0.") and not u.endswith("down") else K3)
    assert dict(one.breakdown.first_use) == {("table", 0, "urtq1_moe_plan:L0"): (0, (table,))}
    both = totals(lambda u: A4)
    assert len(both.breakdown.first_use) == 2
    per_leaf = urtq_spec.urtq_linear_bytes(32, 48, 4).resident_bytes
    assert both.resident_by_rank[0] == len(units) * per_leaf + 2 * table


def test_native_leaf_bytes_follow_the_wire_shapes():
    assert native_linear_bytes("BF16", 64, 32).resident_bytes == 2 * 64 * 32
    assert native_linear_bytes("FP8_E4M3", 64, 32).resident_bytes == 64 * 32 + 4 * 32
    assert native_linear_bytes("FP8_E4M3_BLOCK", 64, 32).resident_bytes == 64 * 32 + 4
    block = 64 * 64 + 4
    assert validate_pqx_assignment({"p": "FP8_E4M3_BLOCK"}, {"p": UNITS["l0.q_proj"]}, {}, True, 1, **EXT) == (block, (block,))
    units = _moe_units()
    bf16_down = native_linear_bytes(BF16, units["L0.experts.0.down"]["in_features"],
                                    units["L0.experts.0.down"]["out_features"]).resident_bytes
    assert validate_pqx_assignment(
        {"L0.experts.0.down": BF16}, units, {"L0.experts.0.down": ("L0", 0, "down")}, True, 1, **EXT
    ) == (bf16_down, (bf16_down,))
    with pytest.raises(CoverageError, match="native_fp8_fp4"):
        validate_pqx_assignment(
            {"L0.experts.0.down": "FP8_E4M3_BLOCK"}, units, {"L0.experts.0.down": ("L0", 0, "down")}, True, 1, **EXT
        )


def test_runtime_refused_codec_tuples_never_enter_the_menu():
    """P1-09: legacy mul1/rtq1 codecs are refused by clean-room vllm-pqx and never enter a fused stacked menu."""
    costs = {m: rows | {K3: dict(b2=0.5, phase_ms={"decode": 0.05})} for m, rows in _costs(5).items()}
    (menu,) = _schedule(UNITS, costs, fused=[GROUP])["blocks"]
    tuples = {tuple(CODEC[o["assignment"][m]] for m in QKV) for o in menu}
    assert tuples and all(stacked_codec_set_admitted(t) for t in tuples)
    assert not any("mul1" in t for t in tuples)
    assert not stacked_codec_set_admitted(("mul1", "bf16"))
    assert not stacked_codec_set_admitted(("urtq1", "rtq1", "urtq1"))


def test_declared_group_order_survives_a_permuted_unit_inventory():
    """P1-09: units listed K, V, Q price the same declared Q, K, V group, option for option."""
    costs = _costs(6)
    permuted = {m: UNITS[m] for m in (QKV[1], QKV[2], QKV[0])}
    a, b = _schedule(UNITS, costs, fused=[GROUP]), _schedule(permuted, costs, fused=[GROUP])
    assert [list(o["assignment"]) for o in b["blocks"][0]] == [list(QKV)] * len(b["blocks"][0])
    assert a["blocks"] == b["blocks"]


def test_timing_binds_its_site_and_serving_target_and_converts_microseconds_once():
    from prismaquant.pact_campaign_mixed import fused_group_timing

    assert fused_group_timing(GROUP, TARGET)["urtq1"] == {"decode": Fraction(-20, 1000)}
    for bad in (dict(GROUP, silicon="rdna4_gfx1201"), {k: v for k, v in GROUP.items() if k != "site"},
                dict(GROUP, psi_ms=PSI_US)):
        with pytest.raises(ValueError):
            fused_group_timing(bad, TARGET)


def test_binder_refuses_an_isolated_option_in_a_declared_fused_group():
    timed = {m: {f: dict(b2=1.0, phase_ms={"decode": 0.1}) for f in (A4, FP8)} for m in QKV}
    schedule = _schedule(UNITS, timed, fused=[GROUP])
    for option in schedule["blocks"][0]:
        option["time_source"] = "isolated"
    with pytest.raises(ValueError, match="isolated time in a declared fused group"):
        bind_pqx_problem(schedule, WorkloadCaps(None, None, None, None))


def test_energy_replays_per_point_and_refuses_unmeasured_rows():
    from prismaquant.pact_campaign_mixed import replay_energy

    costs = {m: {A4: dict(b2=1.0, energy_mJ={"decode": 0.5}), BF16: dict(b2=0.5)} for m in QKV}
    group = dict(members=list(QKV), psi_energy_mJ={"urtq1": {"decode": -0.25}})
    assert replay_energy(dict.fromkeys(QKV, A4), costs, [group]) == {"decode": Fraction(5, 4)}
    with pytest.raises(ValueError, match="UNMEASURED"):
        replay_energy(dict(dict.fromkeys(QKV, A4), **{QKV[0]: BF16}), costs, [group])
