"""Independent Cartesian-product reference for signed, integer PACT v2 prices."""
import itertools
import json
import math
import random
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from prismaquant.pact_exact_v2 import (
    Caps, CoverageError, EdgeFactor, Limits, PactV2Problem, PlacementRule, PricedBlockOption,
    PricedExecutionPlan, exact_column, price_assignment, solve_pact_v2,
)

EMPTY = frozenset()
A, B = ("family", None, "A"), ("family", None, "B")
STOCK = ("stock", "linear")
WIDE = Caps(10**20, None, None, 10**20)
LIMITS = Limits()
PREFIX = Path(__file__).parent / "fixtures/pact_glm53_e4m3_prefix_1584.json"


def option(name, fmt, *, loss=0, wire=0, resident=(0,), scratch=None, activation=None, needs=(),
           ticks=(0,), entry=None, exit=None):
    zero = (0,) * len(resident)
    classes = (STOCK,) * len(ticks)
    assignment = ((name, fmt),) if isinstance(name, str) else tuple(zip(name, fmt))
    return PricedBlockOption(assignment, loss, wire, resident, scratch or zero, activation or zero,
                             frozenset(needs), ticks, entry or classes, exit or entry or classes)


def plan(*blocks, edges=None, weights=(Fraction(1),), fixed=(), prices=None, checkpoint=None,
         wire=0, resident=(0,), placement=None):
    if edges is None:
        edges = [EdgeFactor(p, str(i), i, i + 1, {}, equivalent_zero=True)
                 for p in range(len(weights)) for i in range(len(blocks) - 1)]
    return PricedExecutionPlan(tuple(map(tuple, blocks)), tuple(edges), frozenset(fixed), prices or {},
                               {EMPTY: (0,) * len(weights)} if checkpoint is None else checkpoint, wire,
                               resident, placement or PlacementRule((0,) * len(resident)), weights, "fixture")


def solve(bound, caps=WIDE, goal="optimum", limits=LIMITS, baseline=None, backend=None):
    return solve_pact_v2(PactV2Problem(bound, caps, 1, 1), goal=goal, limits=limits, baseline=baseline, backend=backend)


def literal(bound, chosen):
    """Walk each physical endpoint and its signed row. Compute rank ownership directly."""
    names = tuple(sorted(pair for o in chosen for pair in o.assignment))
    ids = frozenset(itertools.chain(bound.fixed_ids, *(o.needs for o in chosen)))
    fam = frozenset(k for k in ids if k[0] == "family")
    phase = []
    for p, c in enumerate(bound.checkpoint_ticks[fam]):
        t = c + sum(o.block_ticks[p] for o in chosen)
        for edge in bound.edges:
            if edge.phase == p and not edge.equivalent_zero:
                left = ("stock", edge.left) if isinstance(edge.left, str) else chosen[edge.left].exit[p]
                right = ("stock", edge.right) if isinstance(edge.right, str) else chosen[edge.right].entry[p]
                t += edge.multiplicity * edge.ticks[(left, right)]
        phase.append(t)
    cost = sum(o.loss for o in chosen)
    wire = bound.fixed_wire + sum(o.wire for o in chosen) + sum(bound.first_use[k][0] for k in ids)
    work = sum(w * t for w, t in zip(bound.phase_weights, phase))
    resident, scratch, activation, placement = [], [], [], []
    rule = bound.placement
    for r, fixed in enumerate(bound.fixed_resident):
        size = fixed + sum(o.resident[r] for o in chosen) + sum(bound.first_use[k][1][r] for k in ids)
        s = max((o.scratch_peak[r] for o in chosen), default=0)
        a = max((o.activation_peak[r] for o in chosen), default=0)
        gross = 0 if rule.pool_gross is None else rule.pool_gross[r]
        overlaps = sum(v[r] for v in (rule.scratch_overlap, rule.activation_overlap) if v is not None)
        step = size + rule.fixed[r] + gross - overlaps + s + (a if rule.charge_activation else 0)
        placement.append(step if rule.non_step_peak is None else max(step, rule.non_step_peak[r]))
        resident.append(size)
        scratch.append(s)
        activation.append(a)
    vector = (cost, wire, work, tuple(resident), tuple(placement))
    return names, vector, (tuple(scratch), tuple(activation), tuple(phase), ids)


def oracle(bound, caps):
    """Pick the lexical witness of every feasible vector and test all pairs for dominance."""
    feasible = {}
    for chosen in itertools.product(*bound.blocks):
        assignment, vector, _ = literal(bound, chosen)
        loss, wire, work, resident, placement = vector
        if wire > caps.wire or work > caps.latency:
            continue
        if any(cap is not None and any(x > y for x, y in zip(totals, cap))
               for totals, cap in ((resident, caps.resident), (placement, caps.placement))):
            continue
        flat = (loss, wire, work, *resident, *placement)
        feasible[flat] = min(assignment, feasible.get(flat, assignment))
    return sorted((v, a) for v, a in feasible.items()
                  if not any(o != v and all(x <= y for x, y in zip(o, v)) for o in feasible))


def compare(bound, caps=WIDE):
    for selected in itertools.product(*bound.blocks):
        assignment, vector, detail = literal(bound, selected)
        t = price_assignment(bound, assignment)
        assert (t.loss, t.wire, t.workload_ticks, t.resident_by_rank, t.placement_by_rank) == vector
        assert (t.scratch_peak, t.activation_peak, t.phase_ticks, t.identities) == detail
    expected = oracle(bound, caps)
    for goal, use_bound in (("frontier", True), ("optimum", True), ("optimum", False)):
        result = solve(bound, caps, goal, Limits(use_lagrangian=use_bound))
        assert result.complete and result.status == ("complete" if expected else "infeasible")
        assert [(p.totals.vector, p.assignment) for p in result.points] == (
            expected if goal == "frontier" else expected[:1])
    return expected


def test_signed_decode_wrap_fixed_edges_and_terminal_checkpoint():
    run, head, sample, embed = ("kernel", "decoder"), ("stock", "lm_head"), ("stock", "sampling"), ("stock", "embed")
    o = option("z", "A", wire=5, ticks=(11,), entry=(run,))
    edges = (EdgeFactor(0, "ingress", "embed", 0, {(embed, run): 3}),
             EdgeFactor(0, "close", 0, "lm_head", {(run, head): -2}),
             EdgeFactor(0, "draw", "lm_head", "sampling", {(head, sample): -2}, multiplicity=2),
             EdgeFactor(0, "wrap", "sampling", "embed", {(sample, embed): 3}))
    model = plan([o], edges=edges, checkpoint={EMPTY: (-2,)})
    assert compare(model, Caps(5, None, None, 10))[0][0][2] == 9
    t = price_assignment(model, o.assignment)
    assert [charge for _, _, charge in t.breakdown.edges] == [3, -2, -4, 3]
    assert t.breakdown.checkpoint_ticks == (-2,)
    assert compare(plan([o], edges=[edges[1]]), replace(WIDE, latency=10))[0][0][2] == 9
    assert not compare(model, replace(WIDE, latency=8))


def test_shared_site_and_nonmonotone_actual_family_cost():
    first = option(("gate", "up"), ("A", "A"), ticks=(5 + 5,), needs=[A])
    mixed = option(("gate", "up"), ("B", "A"), ticks=(8,), loss=1, needs=[A, B])
    bound = plan([first, mixed], prices={A: (0, (0,)), B: (0, (0,))},
                 checkpoint={frozenset({A}): (5,), frozenset({A, B}): (0,)})
    assert [v[2] for v, _ in compare(bound)] == [15, 8]
    assert compare(bound, replace(WIDE, latency=9))[0][1] == mixed.assignment


def test_switch_count_has_n_plus_one_attainable_points():
    n = 6
    reset = ("stock", "reset")
    b = ("kernel", "B")
    blocks = [(option(str(i), "A", loss=1, entry=(reset,)), option(str(i), "B", entry=(b,))) for i in range(n)]
    edges = []
    for i in range(n):
        edges.extend((EdgeFactor(0, f"in{i}", "reset", i, {(reset, reset): 0, (reset, b): 2}),
                      EdgeFactor(0, f"out{i}", i, "reset", {(reset, reset): 0, (b, reset): 1})))
    assert [(v[0], v[2]) for v, _ in compare(plan(*blocks, edges=edges))] == [(n - k, 3 * k) for k in reversed(range(n + 1))]


def test_executed_decoders_in_one_family_and_per_phase_null_decision():
    classes = tuple(("symbol", str(i)) for i in range(5))
    other = tuple(("prefill", str(i)) for i in range(5))
    left = [option("z", str(i), loss=i, needs=[A], ticks=(0, 0), entry=(c, other[i])) for i, c in enumerate(classes)]
    right = [option("a", str(i), ticks=(0, 0), entry=(c, other[i])) for i, c in enumerate(classes)]
    rows = {(a, b): i - 2 * j + (7 if a == b else 0) for i, a in enumerate(classes) for j, b in enumerate(classes)}
    resolved = EdgeFactor(0, "z-a", 0, 1, rows)
    pooled = EdgeFactor(1, "z-a", 0, 1, {}, equivalent_zero=True)
    bound = plan(left, right, edges=(resolved, pooled), prices={A: (0, (0,))}, checkpoint={frozenset({A}): (0, 0)},
                 weights=(Fraction(1), Fraction(2)))
    expected = compare(bound)
    assert min(v[2] for v, _ in expected) == min(rows.values())
    winner, = solve(bound, limits=Limits(max_states=4)).points
    assert (winner.totals.vector, winner.assignment) == expected[0]
    # All five exits stay eligible until the resolved edge reads them when their losses tie.
    tied = replace(bound, blocks=(tuple(replace(o, loss=0) for o in left), tuple(right)))
    limited = solve(tied, limits=Limits(max_states=4))
    assert (limited.status, limited.points, limited.first_refusal) == ("search_limit", (), "max_states at block 0")
    zero = replace(bound, edges=(replace(resolved, ticks={}, equivalent_zero=True), pooled))
    assert solve(zero, limits=Limits(max_states=1), goal="frontier").status == "complete"
    assert compare(zero)[0][0][:3] == (0, 0, 0)


def test_only_the_next_resolved_reader_keeps_a_phase_exit_live():
    x, y = ("kernel", "x"), ("kernel", "y")
    phases = (Fraction(1), Fraction(1))
    def row(name, fmt, exits):
        return option(name, fmt, ticks=(0, 0), entry=(x, y), exit=exits)

    blocks = [[row("a", "X", (x, x)), row("a", "Y", (y, y))],
              [row("b", str(i), (("expired", str(i)), last)) for i, last in enumerate((x, y, x, y))],
              [row("c", "X", (x, x)), row("c", "Y", (y, y))], [row("d", "Y", (x, y))]]
    edges = (EdgeFactor(0, "ab", 0, 1, {(x, x): 5, (y, x): -2}),
             EdgeFactor(0, "close", 1, "s", {(o.exit[0], ("stock", "s")): 3 for o in blocks[1]}),
             EdgeFactor(0, "sc", "s", 2, {}, equivalent_zero=True),
             EdgeFactor(0, "cd", 2, 3, {}, equivalent_zero=True),
             EdgeFactor(1, "ab", 0, 1, {}, equivalent_zero=True),
             EdgeFactor(1, "bc", 1, 2, {(x, y): 0, (y, y): -3}),
             EdgeFactor(1, "cd", 2, 3, {}, equivalent_zero=True),
             EdgeFactor(1, "close", 3, "s", {(y, ("stock", "s")): 1}))
    bound = plan(*blocks, edges=edges, weights=phases)
    actual = solve(bound, goal="frontier", limits=Limits(max_states=2))
    assert actual.status == "complete"
    assert [(p.totals.vector, p.assignment) for p in actual.points] == compare(bound)
    assert actual.points[0].totals.phase_ticks == (1, -2)


def test_3d_frontier_keeps_all_pre_w1_counters_across_blocks():
    blocks = [[option(name, fmt, loss=loss, wire=wire, ticks=(time,)) for fmt, loss, wire, time in
               (("A", 0, 2, 2), ("B", 1, 0, 3), ("C", 1, 1, 0), ("D", 3, 2, 2))] for name in "ab"]
    bound = replace(plan(*blocks), tuple_extensions=7)
    result = solve(bound, goal="frontier", limits=Limits(max_dominance_checks=1))
    assert result.complete and [(p.totals.vector, p.assignment) for p in result.points] == oracle(bound, WIDE)
    assert (result.tuple_extensions, result.coverage_transitions, result.transitions, result.peak_states,
            result.pruned_by_bound, result.dominance_checks) == (7, 0, 16, 6, 0, 0)


def test_only_optimum_indexes_shared_families_once_at_last_use(monkeypatch):
    from prismaquant.pact_exact_v2 import _Bounds
    families = [("family", None, str(i)) for i in range(100)]
    menus = [[option(f"b{i:02}", "A", needs=families[max(0, i-1):i+1])] for i in range(100)]
    bound = plan(*menus, prices=dict.fromkeys(families, (1, (2,))), checkpoint={frozenset(families): (0,)})
    expected = tuple(menu[0].assignment[0] for menu in menus)
    built = []
    make_index = _Bounds.first_use_suffix.func

    def record_index(bounds):
        index = make_index(bounds)
        built.append(index)
        return index

    monkeypatch.setattr(_Bounds.first_use_suffix, "func", record_index)
    for goal in ("frontier", "optimum"):
        if goal == "frontier":
            assert solve(bound, goal=goal, limits=Limits(max_transitions=1), backend="python").status == "search_limit"
        winner, = solve(bound, goal=goal, backend="python").points
        assert (winner.assignment, winner.totals.vector) == (expected, (0, 100, 0, 200, 200))
        if goal == "frontier":
            assert built == []
    (last_use, suffix), = built
    assert last_use == {family: min(i+1, 99) for i, family in enumerate(families)}
    assert suffix == [(n, 2*n) for n in (100, *range(100, 1, -1), 0)]


def test_resident_skyline_refuses_at_the_global_comparison_limit():
    rows = [option("x", str(i), resident=(i, 15 - i, i, 15 - i)) for i in range(16)]
    bound = plan(rows, resident=(0, 0, 0, 0))
    # All 16 options trade bytes between ranks. Both the block and terminal skyline compare 120 pairs.
    for cap in (3, 239):
        result = solve(bound, goal="frontier", limits=Limits(max_dominance_checks=cap))
        assert (result.status, result.complete, result.points, result.dominance_checks) == ("search_limit", False, (), cap)
        assert "max_dominance_checks" in result.first_refusal
    done = solve(bound, goal="frontier", limits=Limits(max_dominance_checks=240))
    assert done.complete and [(p.totals.vector, p.assignment) for p in done.points] == oracle(bound, WIDE)


def test_discrete_middle_lp_infeasibility_and_one_byte_at_binary64_limit():
    m = [option("x", f, loss=l, ticks=(t,)) for f, l, t in (("slow", 0, 12), ("middle", 4, 8), ("fast", 5, 4))]
    assert [v[:3] for v, _ in compare(plan(m))] == [(0, 0, 12), (4, 0, 8), (5, 0, 4)]
    assert compare(plan(m), replace(WIDE, latency=8))[0][1] == m[1].assignment
    assert not compare(plan([option("x", "A", wire=2), option("x", "B", ticks=(2,))]), Caps(1, None, None, 1))
    big = 2**53
    menu = [option("x", "A", wire=big + 1), option("x", "B", wire=big, loss=1)]
    assert compare(plan(menu), replace(WIDE, wire=big))[0][1] == menu[1].assignment


def test_decimal_and_dyadic_scales_price_a_baseline_with_a_lost_ulp():
    for token in (float("inf"), Decimal("NaN"), True, "1e1000000000", Decimal("1e-1000000000"),
                  "0e-999999999", "1." + "0" * 1074 + "1"):
        with pytest.raises(ValueError):
            exact_column([token])
    (small, large), scale = exact_column(["1e-18", Decimal("1e18")])
    assert (Fraction(small, scale), Fraction(large, scale)) == (Fraction(1, 10**18), 10**18)
    weights = (Fraction(1, 3), Fraction(2, 5))
    values = ("0.1", Decimal("0.200000000000000000001"), Decimal("0.299999999999999999999"), 0.1)
    ticks, den = exact_column(values, weights=weights)
    assert [Fraction(t, den) for t in ticks] == list(map(Fraction, values))
    bound = plan([option("x", "A", ticks=(6 * ticks[0], ticks[1])),
                  option("x", "B", ticks=(6 * ticks[0], ticks[1] + weights[1].denominator), loss=-1)], weights=weights)
    cap = int((6 * Fraction(values[0]) / 3 + 2 * Fraction(values[1]) / 5) * den)
    assert compare(bound, replace(WIDE, latency=cap))[0][1] == (("x", "A"),)
    assert not compare(bound, replace(WIDE, latency=cap - 1))
    tiny = 2.0**-53
    (one, half, ulp), scale = exact_column([1.0, tiny, math.ulp(1.0)])
    bound = plan([option("first", "A", ticks=(one,))],
                 [option("second", "A", ticks=(half,)), option("second", "B")],
                 [option("third", "A", ticks=(half,), loss=1), option("third", "B", ticks=(ulp,))])
    baseline = (("first", "A"), ("second", "A"), ("third", "A"))
    cap = price_assignment(bound, baseline).workload_ticks
    assert Fraction(cap, scale) == Fraction(math.nextafter(1.0, 2.0)) and (1.0 + tiny) + tiny == 1.0
    caps = replace(WIDE, latency=cap)
    assert solve(bound, caps, baseline=baseline).points[0].assignment == compare(bound, caps)[0][1]
    assert solve(bound, caps, baseline=baseline).points[0].totals.loss == 0


def test_prefix_ties_use_logical_names_and_a_later_max_erases_advantage():
    pair = lambda n: [option(n, "A", wire=1), option(n, "B", loss=1)]
    bound = plan(pair("z"), pair("a"))
    assert compare(bound, replace(WIDE, wire=1))[0][1] == (("a", "A"), ("z", "B"))
    bound = plan([option("z", "B", scratch=(1,)), option("z", "A", scratch=(5,))],
                 [option("a", "B", scratch=(8,))])
    assert compare(bound)[0][1] == (("a", "B"), ("z", "A"))


def test_global_dominance_across_terminal_buckets_and_signed_local_byte_offsets():
    menu = [option("z", "Z", needs=[A], loss=2, wire=10, resident=(8,), ticks=(11,)),
            option("z", "B", needs=[B], wire=10, resident=(8,), ticks=(9,)),
            option("z", "A", wire=10, resident=(8,), ticks=(9,))]
    tail = option("a", "fixed", loss=-3, wire=-2, resident=(-4,), ticks=(-2,))
    bound = plan(menu, [tail], prices={A: (0, (0,)), B: (0, (0,))},
                 checkpoint={EMPTY: (0,), frozenset({A}): (0,), frozenset({B}): (0,)})
    assert compare(bound, Caps(8, (4,), (4,), 10)) == [((-3, 8, 7, 4, 4), (("a", "fixed"), ("z", "A")))]


@pytest.mark.parametrize("shapes", [(1,), (512,), (1, 512)])
def test_module_local_decode_once_persists_across_phases_and_rank_owners(shapes):
    rows, cols = 16, 256
    decoded = rows * cols + 4 * rows
    workspace, backing, prepaid = ("workspace", 0, "w"), ("backing", 1, "one"), ("backing", 1, "two")
    weights = tuple(Fraction(1) if m == 1 else Fraction(2, 3) for m in shapes)
    ticks = tuple(3 if m == 1 else 6 for m in shapes)
    classes = tuple(("fp8", "native" if m == 1 else "decoded") for m in shapes)
    fmt = "TESSERA_E4M3_K1"

    def module(name, ids):
        return option(name, fmt, wire=67, resident=(decoded, decoded), needs=ids, ticks=ticks,
                      scratch=(10, 1), activation=(6, 9), entry=classes)

    rule = PlacementRule((2, 3), True, (0, 9000), pool_gross=(12, 7), scratch_overlap=(7, 0), activation_overlap=(4, 2))
    bound = plan([module("q", (A, workspace, prepaid))], [module("k", (A, workspace, backing))],
                 prices={A: (0, (0, 0)), workspace: (0, (13, 0)), backing: (7, (0, 11)), prepaid: (5, (0, 8))},
                 fixed=(A, prepaid), checkpoint={frozenset({A}): ticks}, resident=(1, 2), wire=3,
                 placement=rule, weights=weights)
    tot = price_assignment(bound, (("k", fmt), ("q", fmt)))
    assert tot.wire == 149 and tot.resident_by_rank == (2 * decoded + 14, 2 * decoded + 21)
    assert rule.pool_net == (1, 5)
    assert tot.placement_by_rank == (2 * decoded + 33, 9000)
    assert len(tot.breakdown.first_use) == 4 and tot.phase_ticks == tuple(3 * t for t in ticks)
    assert compare(bound, Caps(149, tot.resident_by_rank, tot.placement_by_rank, 100))
    assert not compare(bound, Caps(149, (2 * decoded + 13, 20000), None, 100))
    assert not compare(bound, Caps(149, None, (20000, 8999), 100))
    witnessed = replace(bound, placement=PlacementRule((2, 3), charge_activation=False))
    assert compare(witnessed)[0][0][-2:] == (tot.resident_by_rank[0] + 12, tot.resident_by_rank[1] + 4)


def test_ranked_v1_and_v2_admit_the_same_workspace_and_activation_boundaries():
    from prismaquant.allocator_solver import Candidate, solve_runtime_frontier
    from prismaquant.measured_runtime_prices import RankDeviceBounds, RankResources, RuntimeRankResources
    from prismaquant.rank_placement import device_placement_bytes
    from prismaquant.runtime_provenance import RankFixedCharge

    fixed = (3, 4)
    shared, first, second = ("workspace", 0, "a" * 64), ("workspace", 1, "a" * 64), ("workspace", 1, "b" * 64)
    workspaces = {shared: (0, (11, 0)), first: (0, (0, 13)), second: (0, (0, 7))}
    rows = (option("q", "A", wire=1000, resident=(10, 20), scratch=(6, 1), activation=(2, 8), needs=(shared, first)),
            option("k", "A", wire=1000, resident=(7, 5), scratch=(2, 9), activation=(10, 3), needs=(shared, second)))
    bound = plan(*([o] for o in rows), prices=workspaces, resident=(0, 0), placement=PlacementRule(fixed))
    candidates, resources = {}, {}
    for o in rows:
        name, fmt = o.assignment[0]
        candidates[name] = [Candidate(fmt, 4.0, 1000, 0.0)]
        ranks = tuple(RankResources(r, o.resident[r], o.scratch_peak[r], o.activation_peak[r],
                                   workspaces[key][1][r], key[2], "b" * 64) for r, key in enumerate(sorted(o.needs)))
        resources[name, fmt] = RuntimeRankResources(1.0, None, 2, {"prefill": (1.0, 1.0), "decode": (None, None)},
                                                    o.wire, "0" * 64, ranks)
    placement = tuple(device_placement_bytes(r, s, a, fixed_device_bytes=f)
                      for r, s, a, f in zip((28, 45), (6, 9), (10, 8), fixed))
    assert placement == (47, 66)
    partition = RankFixedCharge(2, fixed, tuple({"fixed_resident": n} for n in fixed),
                                {"per_rank_partition": True, "full_engine_report": {"path": "report.json", "sha256": "e" * 64}}, "d" * 64)
    for cap, fits in ((placement, True), ((46, 66), False), ((47, 65), False)):
        bounds = RankDeviceBounds.recomputed(world_size=2, budgets_per_rank=cap, charge_per_rank=fixed,
                                             recomputation=partition)
        v1 = solve_runtime_frontier(candidates, resources, max_memory_bytes=2000, max_prefill_ms=2.0, rank_devices=bounds)
        v2 = solve(bound, Caps(2000, None, cap, 0))
        assert bool(v1) == fits and v2.status == ("complete" if fits else "infeasible")
        if fits:
            assert v1[0].rank_workspace_bytes == (11, 20)
            assert v2.points[0].totals.placement_by_rank == placement


def test_signed_solver_selects_between_emitted_wire_and_resident_prices(tmp_path, monkeypatch):
    import struct

    import torch
    from safetensors.torch import save_file
    from tessera import export_serving
    from tessera.container import parse
    from tessera.fused_frame import parse_fused
    from tessera.shared_alphabet import SIDECAR_NAME, read_shared_tables

    root = Path(__file__).resolve().parents[1]
    pin = json.loads((root / "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json").read_bytes())["commit"]
    monkeypatch.setenv("TESSERA_GIT", pin)
    src, out = tmp_path / "source", tmp_path / "output"
    src.mkdir()
    mlp = "model.layers.0.mlp"
    gate, up = (f"{mlp}.{role}_proj" for role in ("gate", "up"))
    fused = mlp + ".gate_up_proj"
    full, compact = (f"model.layers.{i}.self_attn.o_proj" for i in range(2))
    gen = torch.Generator().manual_seed(5514)
    weights = {n + ".weight": torch.randn(32, 256, generator=gen).bfloat16() for n in (gate, up)}
    # Both attention sites have identical weights. The shard contains one copy of each real rate.
    weights[full + ".weight"] = torch.randn(256, 16, generator=gen).bfloat16()
    weights[compact + ".weight"] = weights[full + ".weight"].clone()
    save_file(weights, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"], "hidden_size": 256,
                                                 "intermediate_size": 32, "head_dim": 16, "num_attention_heads": 1}))
    menu = tmp_path / "menu.json"
    menu.write_text(json.dumps({n + ".weight": {"grid": "E2M1x2", "q256": 896} if n in (gate, up) else
                                {"grid": "E4M3", "q256": 768 if n == compact else 1024}
                                for n in (gate, up, full, compact)}))
    scales = tmp_path / "scales.safetensors"
    save_file({n + ".input_global_scale": torch.ones(1) for n in (gate, up)}, str(scales))
    monkeypatch.setattr("sys.argv", ["export_tessera_serving", str(src), str(out), "--device", "cpu", "--no-verify",
                                     "--plan-json", str(menu), "--input-scales", str(scales)])
    export_serving.main()
    assert {p.name for p in out.glob("*.safetensors")} == {"model.safetensors", SIDECAR_NAME}
    raw = (out / "model.safetensors").read_bytes()
    length, = struct.unpack_from("<Q", raw)
    header = json.loads(raw[8:8 + length])
    data = raw[8 + length:]
    spans = {k: data[a:b] for k, row in header.items() if k != "__metadata__" for a, b in [row["data_offsets"]]}
    scale = fused + ".trellis_input_global_scale"
    assert set(spans) == {scale, *(n + ".wire_bytes" for n in (fused, full, compact))}
    assert (header[scale]["dtype"], len(spans[scale])) == ("F32", 4)
    tables = read_shared_tables(out / SIDECAR_NAME)
    sidecar = (out / SIDECAR_NAME).stat().st_size
    def digests(name):
        return [parse(m.blob).manifest.shared_alphabet_sha256.hex() for m in parse_fused(spans[name + ".wire_bytes"])]

    gate_table, up_table = digests(fused)
    full_table, = digests(full)
    compact_table, = digests(compact)
    assert gate_table == up_table and full_table == compact_table
    assert {key: len(value) for key, value in tables.items()} == {gate_table: 16384, full_table: 16384}
    assert gate_table != full_table
    manifest = json.loads((out / export_serving.WIRE_MANIFEST_NAME).read_bytes())
    assert manifest["totals"]["on_disk_bytes"] == len(data) - len(spans[scale]) + sidecar
    modules = manifest["modules"]
    def row(site, source, fmt, loss=0):
        m = modules[source]
        return option(site, fmt, wire=m["container_bytes"] + (4 if source == fused else 0),
                      resident=(m["resident_bytes_resident_mode"],), loss=loss,
                      needs=[("family", None, m["family"])])

    pair = row((gate, up), fused, ("E2M1", "E2M1"))
    blocks = [[row(n, full, "R1024"), row(n, compact, "R768", loss)] for n, loss in ((full, 3), (compact, 1))]
    families = pair.needs | blocks[0][0].needs
    assert len(families) == 2
    bound = plan([pair], *blocks, prices={f: (0, (0,)) for f in families}, checkpoint={families: (0,)}, wire=sidecar)
    saved_wire = len(spans[full + ".wire_bytes"]) - len(spans[compact + ".wire_bytes"])
    saved_resident = modules[full]["resident_bytes_resident_mode"] - modules[compact]["resident_bytes_resident_mode"]
    wire = len(data) + sidecar + saved_wire
    resident = sum(m["resident_bytes_resident_mode"] for m in modules.values()) + saved_resident
    assert saved_wire > 0 and saved_resident > 0
    for byte_cap, rank_cap, compact_count in ((wire, resident, 0), (wire - 1, resident, 1),
                                             (wire, resident - 1, 1), (wire - saved_wire - 1, resident, 2)):
        winner, = solve(bound, Caps(byte_cap, (rank_cap,), None, 0)).points
        expected = {full: "R768" if compact_count == 2 else "R1024",
                    compact: "R768" if compact_count else "R1024", gate: "E2M1", up: "E2M1"}
        assert dict(winner.assignment) == expected
        assert winner.totals.wire == wire - compact_count * saved_wire
        assert winner.totals.resident_by_rank == (resident - compact_count * saved_resident,)
    too_small = resident - 2 * saved_resident - len(tables[full_table])
    assert solve(bound, Caps(wire, (too_small,), None, 0)).status == "infeasible"


def test_fixed_only_plan_reprices_actual_empty_set_and_stock_edges():
    edge = EdgeFactor(0, "handoff", "x", "y", {(("stock", "x"), ("stock", "y")): -2})
    bound = plan(edges=(edge,), checkpoint={EMPTY: (5,)}, resident=(2,), wire=7)
    assert compare(bound) == [((0, 7, 3, 2, 2), ())]


def test_missing_prices_refuse_before_cap_pruning_but_unreachable_pairs_need_no_row():
    c, d = ("sym", "first"), ("sym", "second")
    menu = [option("u", "A", wire=99, needs=[A], entry=(c,)), option("u", "B", needs=[B], entry=(d,))]
    edge = EdgeFactor(0, "close", 0, "end", {(d, ("stock", "end")): 1})
    bound = plan(menu, edges=(edge,), prices={A: (0, (0,)), B: (0, (0,))}, checkpoint={frozenset({B}): (0,)})
    def refuses(candidate, phrase):
        result = solve(candidate, Caps(0, None, None, 0))
        assert (result.status, result.complete, result.points, result.transitions) == ("coverage_error", False, (), 0)
        assert phrase in result.first_refusal
    refuses(bound, "missing directed price")
    filled = replace(edge, ticks={**edge.ticks, (c, ("stock", "end")): -5})
    refuses(replace(bound, edges=(filled,)), "missing checkpoint")
    ok = replace(bound, edges=(filled,), checkpoint_ticks={frozenset({A}): (0,), frozenset({B}): (0,)})
    assert compare(ok)
    refuses(replace(ok, edges=(filled, filled)), "duplicate edge")
    refuses(replace(ok, blocks=(tuple(menu), tuple(menu))), "overlapping")
    refuses(replace(ok, blocks=((menu[0], menu[0]),)), "duplicate")
    refuses(replace(ok, first_use={A: (-1, (0,)), B: (0, (0,))}), "first_use")
    refuses(replace(ok, first_use={**ok.first_use, ("backing", 0, "x"): (0, (4,)), ("workspace", 0, "x"): (0, (8,))}),
            "conflicting backing")
    for first, second in ((None, 0), (0, None)):
        refuses(replace(ok, first_use={**ok.first_use, ("backing", first, "x"): (1, (0,)),
                                       ("backing", second, "x"): (1, (0,))}), "conflicting backing")
    refuses(replace(ok, placement=PlacementRule((0,), pool_gross=(2,), scratch_overlap=(3,))), "overlap")
    refuses(replace(ok, placement=PlacementRule((0,), pool_gross=(2,), activation_overlap=(2,))), "owned")
    refuses(replace(ok, blocks=(tuple(menu), (option("v", "K"),)), edges=()), "schedule")
    with pytest.raises(CoverageError, match="duplicate"):
        price_assignment(ok, (("u", "A"), ("u", "B")))


def test_incumbent_must_fit_every_original_cap():
    small = option("x", "small", loss=4, wire=1, resident=(2,), scratch=(1,))
    too_large = option("x", "cheap", loss=-10, wire=1, resident=(2,), scratch=(3,))
    bound = plan([small, too_large])
    caps = Caps(1, (2,), (4,), 0)
    assert solve(bound, caps, baseline=too_large.assignment).points[0].assignment == small.assignment
    assert compare(bound, caps)[0][1] == small.assignment


def test_global_limits_refuse_after_a_feasible_incumbent():
    left = [option("z", "A", needs=[A]), option("z", "B", needs=[B])]
    right = [option("a", "A"), option("a", "B")]
    bound = plan(left, right, prices={A: (0, (0,)), B: (0, (0,))},
                 checkpoint={frozenset({A}): (0,), frozenset({B}): (0,)})
    baseline = (("a", "A"), ("z", "A"))
    assert solve(bound, baseline=baseline).points[0].assignment == baseline
    limited = solve(bound, limits=Limits(max_transitions=7), baseline=baseline)
    assert (limited.status, limited.complete, limited.points, limited.first_refusal) == (
        "search_limit", False, (), "max_transitions at block 1")
    assert (limited.coverage_transitions, limited.transitions, limited.peak_states) == (2, 5, 2)
    bound = replace(bound, tuple_extensions=3)
    assert solve(bound, limits=Limits(max_transitions=10), baseline=baseline).points == ()
    assert solve(bound, limits=Limits(max_transitions=11), baseline=baseline).status == "complete"
    capped = Caps(2, None, None, 2)
    weighted = [[replace(o, wire=2 * i, block_ticks=(2 - 2 * i,)) for i, o in enumerate(menu)]
                for menu in (left, right)]
    split = replace(bound, blocks=tuple(map(tuple, weighted)), tuple_extensions=0)
    mixed = (("a", "B"), ("z", "A"))
    assert capped.admits(price_assignment(split, mixed))
    limits = Limits(max_transitions=7)
    late = solve(split, capped, limits=limits, baseline=mixed)
    assert late.status == "search_limit" and not late.complete and late.points == ()
    assert late.transitions <= limits.max_transitions
    winner, = solve(split, capped, limits=Limits(max_transitions=12), baseline=mixed).points
    assert capped.admits(winner.totals) and winner.assignment == oracle(split, capped)[0][1]
    # Two different class buckets each retain one label after a checked baseline.
    routed = plan([option("z", "A", entry=(("x", "a"),)), option("z", "B", entry=(("x", "b"),))], right,
                  edges=(EdgeFactor(0, "pair", 0, 1, {(("x", "a"), STOCK): 1, (("x", "b"), STOCK): 2}),))
    r = solve(routed, limits=Limits(max_states=1), baseline=baseline)
    assert (r.status, r.peak_states, r.first_refusal, r.points) == ("search_limit", 2, "max_states at block 0", ())


@pytest.mark.parametrize("seed", range(16))
def test_signed_weighted_menus_match_exhaustive_with_and_without_bounds(seed):
    rng = random.Random(seed)
    phases = (Fraction(1, 2), Fraction(2, 3))
    classes = (("symbol", "a"), ("symbol", "b"))
    blocks = []
    for name in ("z", "m", "a", "j"):
        blocks.append([option(name, fmt, loss=rng.randrange(-3, 6), wire=rng.randrange(-1, 6),
                              resident=(rng.randrange(3), rng.randrange(4)), scratch=(rng.randrange(4), 2),
                              activation=(3, rng.randrange(4)), needs=[A] if k == 0 else [B],
                              ticks=(2 * rng.randrange(-1, 4), 3 * rng.randrange(-1, 5)),
                              entry=tuple(rng.choice(classes) for _ in phases),
                              exit=tuple(rng.choice(classes) for _ in phases)) for k, fmt in enumerate("ABC")])
    edges = tuple(EdgeFactor(p, str(i), i, i + 1, {(x, y): mult * rng.randrange(-3, 4) for x, y in itertools.product(classes, repeat=2)})
                  for p, mult in enumerate((2, 3)) for i in range(len(blocks) - 1))
    bound = plan(*blocks, edges=edges, weights=phases, resident=(1, 2), prices={A: (1, (0, 0)), B: (2, (0, 0))},
                 checkpoint={frozenset({A}): (2, 3), frozenset({B}): (-2, 3), frozenset({A, B}): (0, -6)})
    compare(bound, Caps(12, (8, 11), (12, 18), 7))


def test_lagrangian_bound_prunes_with_a_verified_incumbent_and_keeps_equal_loss_ties():
    blocks = [[option(k, "expensive", wire=3), option(k, "slow", loss=2, ticks=(4,)), option(k, "bad", loss=8)] for k in "zyxw"]
    bound = plan(*blocks)
    caps = Caps(6, None, None, 8)
    baseline = (("w", "slow"), ("x", "slow"), ("y", "expensive"), ("z", "expensive"))
    result = solve(bound, caps, baseline=baseline)
    assert result.pruned_by_bound > 0 and result.points[0].assignment == compare(bound, caps)[0][1]


@pytest.mark.parametrize("storage", ["wire", "placement"])
def test_joint_cap_repair_and_rational_bounds_keep_the_canonical_optimum(storage):
    def choice(name, fmt, loss, size, ticks):
        return option(name, fmt, loss=loss, wire=size if storage == "wire" else 0,
                      resident=(size if storage == "placement" else 0,), ticks=(ticks,))

    blocks = [[choice(name, *terms) for terms in (("A", 0, 3, 3), ("B", 3, 0, 3),
                                                  ("C", 2, 3, 0), ("D", 99, 0, 0))]
              for name in "zyxwv"]
    bound = plan(*blocks, placement=PlacementRule((5,)))
    caps = Caps(9, None, (14,) if storage == "placement" else None, 9)
    expected = oracle(bound, caps)[0]
    result = solve(bound, caps)
    winner, = result.points
    assert (winner.totals.vector, winner.assignment) == expected
    assert winner.totals.loss == 10 and caps.admits(price_assignment(bound, winner.assignment))
    control = solve(bound, caps, limits=Limits(use_lagrangian=False, max_transitions=result.transitions))
    assert control.status == "search_limit" and control.points == ()


@pytest.mark.parametrize("seed", range(6))
def test_four_axes_with_signed_suffix_prices_match_cartesian_product(seed):
    rng = random.Random(5574 + seed)
    shared = ("backing", 0, "shared")
    classes = (("kernel", "a"), ("kernel", "b"))
    menus = [[option(name, str(k), loss=rng.randrange(3), wire=rng.randrange(-3, 9),
                     ticks=(rng.randrange(-4, 6),), resident=(rng.randrange(-2, 8),),
                     needs=[A] if k == 0 else [B, shared], entry=(classes[k % 2],))
              for k in range(3)] for name in "zdmac"]
    edges = [EdgeFactor(0, str(i), i, i + 1,
                        {pair: rng.randrange(-5, 6) for pair in itertools.product(classes, repeat=2)})
             for i in range(len(menus) - 1)]
    edges.append(EdgeFactor(0, "end", 4, "stock", {(c, ("stock", "stock")): t
                                                   for c, t in zip(classes, (-5, 7))}, multiplicity=3))
    bound = plan(*menus, edges=edges, resident=(4,), prices={A: (2, (1,)), B: (7, (3,)), shared: (11, (13,))},
                 checkpoint={frozenset({A}): (-8,), frozenset({B}): (4,), frozenset({A, B}): (12,)})
    loose = Caps(200, (200,), (200,), 200)
    witness = price_assignment(bound, tuple(sorted(m[1].assignment[0] for m in menus)))
    tight = Caps(max(0, witness.wire), None, witness.placement_by_rank, witness.workload_ticks)
    for caps in (tight, replace(tight, wire=loose.wire), replace(tight, latency=loose.latency), loose):
        assert compare(bound, caps)


@pytest.mark.parametrize("charge", ["shared_wire", "shared_resident", "checkpoint", "edge", "placement"])
def test_terminal_charge_keeps_the_only_cheap_feasible_prefix(charge):
    # The first option saves one loss tick but spends four units of the tested resource.
    shared = ("backing", 0, "shared")
    priced = charge.startswith("shared")
    size = charge in ("shared_resident", "placement")
    timed = charge in ("checkpoint", "edge")
    prefix = [option("a", "A", wire=4 if charge == "shared_wire" else 0,
                     resident=(4 if size else 0,), ticks=(4 if timed else 0,)), option("a", "B", loss=1)]
    later = [option("b", "A", needs=[shared] if priced else [])]
    cheap = option("c", "A", needs=[shared] if priced else [A], entry=(("op", "a"),),
                   scratch=(6 if charge == "placement" else 0,))
    other = option("c", "B", loss=20, entry=(("op", "b"),))
    bound = plan(prefix, later, [cheap, other],
                 prices={A: (0, (0,)), shared: (6 if charge == "shared_wire" else 0, (6 if size and priced else 0,))},
                 checkpoint={EMPTY: (-2,), frozenset({A}): (4 if charge == "checkpoint" else -2,)})
    if charge == "edge":
        close = EdgeFactor(0, "exit", 2, "end", {(("op", "a"), ("stock", "end")): 2,
                                                 (("op", "b"), ("stock", "end")): -1}, multiplicity=2)
        bound = replace(bound, edges=(*bound.edges, close))
    caps = Caps(6 if charge == "shared_wire" else 100, (6,) if charge == "shared_resident" else None,
                (6,) if charge == "placement" else None, 4 if charge == "checkpoint" else 2 if charge == "edge" else 100)
    assert compare(bound, caps)[0][1] == (("a", "B"), ("b", "A"), ("c", "A"))


def test_four_dimensional_antichain_and_duplicate_ties_fit_a_subquadratic_budget():
    n = 256
    rng = random.Random(5574)
    choices = [option("x", f"B{i:03}", loss=i, wire=n-i, ticks=(rng.randrange(n),),
                      resident=(rng.randrange(n),)) for i in range(n)]
    # Each loss buys strictly less wire. The A witness wins every identical price tuple.
    bound = plan(choices + [replace(o, assignment=(("x", "A" + o.assignment[0][1][1:]),)) for o in choices])
    expected = oracle(bound, WIDE)
    assert len(expected) == n
    result = solve(bound, goal="frontier", limits=Limits(max_dominance_checks=2*n*n.bit_length()))
    assert result.complete and [(p.totals.vector, p.assignment) for p in result.points] == expected
    for cap in (1, result.dominance_checks - 1):
        limited = solve(bound, goal="frontier", limits=Limits(max_dominance_checks=cap))
        assert (limited.status, limited.points, limited.dominance_checks) == ("search_limit", (), cap)


def test_full_horizon_repair_prices_56_swaps_before_search():
    from prismaquant.pact_exact_v2 import _Bounds, _Fold
    names = [f"b{i:03}" for i in range(112)]
    menus = [[option(name, "A", resident=(2,)), option(name, "B", ticks=(2,), loss=1),
              option(name, "C", loss=1000)] for name in names]
    bound = plan(*menus)
    caps = Caps(0, (112,), None, 112)
    expected = tuple((name, "A" if i < 56 else "B") for i, name in enumerate(names))
    assert caps.admits(price_assignment(bound, expected))
    bounds = _Bounds(_Fold(bound, {EMPTY}), caps, True)
    assert bounds.incumbent(None) == 56
    result = solve(bound, caps, limits=Limits(max_dominance_checks=8000))
    winner, = result.points
    assert (winner.assignment, winner.totals.loss) == (expected, 56)
    control = solve(bound, caps, limits=Limits(use_lagrangian=False, max_transitions=result.transitions))
    assert control.status == "search_limit" and "max_transitions" in control.first_refusal


def test_twenty_glm53_blocks_match_a_separate_wire_indexed_reference():
    units = json.loads(PREFIX.read_bytes())["units"]
    assert len(units) == 20
    rows = [o for menu in units.values() for o in menu]
    loss, loss_scale = exact_column(o[1] for o in rows)
    times, ticks_per_ms = exact_column(o[3] for o in rows)
    prices = iter(zip(loss, times))
    blocks = []
    for name, menu in units.items():
        block = []
        for fmt, _, wire, _ in menu:
            cost, time = next(prices)
            block.append(option(name, fmt, wire=wire, loss=cost, ticks=(time,)))
        blocks.append(block)
    low = sum(min(o[2] for o in m) for m in units.values())
    high = sum(max(o[2] for o in m) for m in units.values())
    cap = (low + high) // 2
    # One best (loss, time, names) per exact wire sum suffices with an open time cap.
    by_wire = {0: (Fraction(0), Fraction(0), ())}
    for name in sorted(units):
        after = {}
        for previous, (c, t, names) in by_wire.items():
            for fmt, delta, size, latency in units[name]:
                b = previous + size
                key = (c + Fraction(delta), t + Fraction(latency), names + ((name, fmt),))
                if b <= cap and (b not in after or key < after[b]):
                    after[b] = key
        by_wire = after
    truth = min((c, b, t, names) for b, (c, t, names) in by_wire.items())
    bound = plan(*blocks)
    ceiling = sum(max(o.block_ticks[0] for o in m) for m in blocks)
    result = solve_pact_v2(PactV2Problem(bound, Caps(cap, None, None, ceiling), loss_scale, ticks_per_ms),
                           goal="optimum", limits=LIMITS)
    assert result.status == "complete"
    p, = result.points
    assert (Fraction(p.totals.loss, loss_scale), p.totals.wire, Fraction(p.totals.workload_ticks, ticks_per_ms),
            p.assignment) == truth


def test_run_collapsed_projection_matches_global_lex_order_with_interleaved_and_constant_runs():
    from prismaquant.pact_exact_v2 import _Projection

    # Block 0 owns (a, b, e, h), block 1 owns (c, d, f, g), block 2 is single-option constant (i, j).
    # Global sorted order interleaves blocks across 6 maximal runs; (c, d), (h), and (i, j) have radix 1.
    block0 = [
        option(("a", "b", "e", "h"), ("X", "Y", "Z", "K"), loss=1, wire=1),
        option(("a", "b", "e", "h"), ("X", "X", "A", "K"), loss=1, wire=2),
        option(("a", "b", "e", "h"), ("X", "Y", "A", "K"), loss=1, wire=1),
    ]
    block1 = [
        option(("c", "d", "f", "g"), ("M", "N", "Q", "R"), loss=1, wire=2),
        option(("c", "d", "f", "g"), ("M", "N", "P", "S"), loss=1, wire=1),
    ]
    block2 = [option(("i", "j"), ("C0", "C1"), loss=0, wire=0)]
    bound = plan(block0, block1, block2)
    proj = _Projection(bound)

    assert [len(choices) for choices in proj.runs] == [1, 1, 2, 2, 1, 2]
    encoded = []
    for chosen in itertools.product(*(enumerate(menu) for menu in bound.blocks)):
        full = tuple(sorted(pair for _, o in chosen for pair in o.assignment))
        code = sum(proj.option_codes[b][opt_idx] for b, (opt_idx, _) in enumerate(chosen))
        assert proj.decode(code) == full
        encoded.append((full, code))
    encoded.sort(key=lambda item: item[0])
    assert all(a[1] < b[1] for a, b in itertools.pairwise(encoded))
    with pytest.raises(ValueError):
        proj.decode(-1)
    with pytest.raises(ValueError):
        proj.decode(1 << 20)

    # All-tied costs: compare() verifies Python exact solver (and Rust via differential.py) matches full lex oracle.
    tied = plan(
        [replace(o, loss=0, wire=0) for o in block0],
        [replace(o, loss=0, wire=0) for o in block1],
        block2,
    )
    assert compare(tied) == [((0, 0, 0, 0, 0), encoded[0][0])]
    assert compare(bound, Caps(3, None, None, 0))


def test_constant_only_runs_decode_faithfully_with_zero_bits():
    from prismaquant.pact_exact_v2 import _Projection

    bound = plan(
        [option(("m0", "m1"), ("A", "B"))],
        [option(("a0", "a1"), ("C", "D"))],
    )
    proj = _Projection(bound)
    assert proj.option_codes == ((0,), (0,))
    expected = (("a0", "C"), ("a1", "D"), ("m0", "A"), ("m1", "B"))
    assert proj.decode(0) == expected
    with pytest.raises(ValueError):
        proj.decode(1)
    assert compare(bound) == [((0, 0, 0, 0, 0), expected)]


def test_qwen4_256_expert_scale_projection_and_exact_solve():
    from prismaquant.pact_exact_v2 import _Projection

    formats = ("TESSERA_E2M1_K1_R896", "TESSERA_E4M3_K1_R832", "TESSERA_BF16_K1_R1024")
    blocks = []
    for layer in range(40):
        dense = tuple(f"model.layers.{layer:02d}.self_attn.{p}" for p in ("k_proj", "o_proj", "q_proj"))
        blocks.append([option(dense, (fmt,) * 3, loss=2 - k, wire=100 * (k + 1), resident=(100 * (k + 1),))
                       for k, fmt in enumerate(formats)])
        routed = tuple(f"model.layers.{layer:02d}.mlp.experts.{e:03d}.{p}"
                       for e in range(256) for p in ("down_proj", "gate_proj", "up_proj"))
        blocks.append([option(routed, (fmt,) * len(routed), loss=10 * (2 - k), wire=1000 * (k + 1), resident=(1000 * (k + 1),))
                       for k, fmt in enumerate(formats)])
    assert sum(len(m[0].assignment) for m in blocks) == 30_840
    fixed_resident = 43_750_000_000
    bound = plan(*blocks, resident=(fixed_resident,))
    proj = _Projection(bound)
    assert len(proj.runs) == 80
    max_code = sum(max(codes) for codes in proj.option_codes)
    assert (max_code.bit_length() + 7) // 8 <= 256
    chosen = [m[i % len(formats)] for i, m in enumerate(blocks)]
    full = tuple(sorted(pair for o in chosen for pair in o.assignment))
    assert proj.decode(sum(proj.option_codes[i][i % len(formats)] for i in range(80))) == full
    # Tight wire cap admits only all-k=0 (40*100 + 40*1000 = 44_000).
    result = solve(bound, Caps(44_000, (fixed_resident + 44_000,), None, 0))
    assert result.status == "complete" and len(result.points) == 1
    assert result.points[0].totals.resident_by_rank == (fixed_resident + 44_000,)
    assert all(fmt == formats[0] for _, fmt in result.points[0].assignment)


def test_balanced_selection_on_a_two_phase_frontier():
    from prismaquant.pact_exact_v2 import select_balanced_workload_point as pick

    # The two equally weighted phases give latencies 12, 5, and 2.
    menu = [option("unit", fmt, loss=loss, ticks=ticks) for fmt, loss, ticks in (
        ("accurate", -10, (4, 20)), ("middle", -8, (2, 8)), ("fast", 0, (2, 2)))]
    result = solve(plan(menu, weights=(Fraction(1, 2),) * 2), goal="frontier")
    assert [p.totals.workload_ticks for p in result.points] == [12, 5, 2]
    chosen = pick(result, loss_weight="0.4", latency_weight="2/5")
    assert (chosen.selected_index, chosen.pure_loss_index, chosen.pure_latency_index, chosen.eligible_count) == (1, 0, 2, 3)
    assert (chosen.norm_loss, chosen.norm_latency, chosen.score) == (Fraction(1, 5), Fraction(3, 10), Fraction(1, 4))
    assert chosen.loss_weight == chosen.latency_weight == Fraction(1, 2)
    assert pick(result, loss_weight=4).selected_index == 0
    assert pick(result, latency_weight=4).selected_index == 2
    assert pick(result, max_loss_rel="1/5", max_latency_rel="3/2") == replace(chosen, eligible_count=1)
    for inputs in (dict(max_loss_rel=0, max_latency_rel=0), dict(loss_weight=False), dict(latency_weight=0),
                   dict(max_latency_rel="-0.1"), dict(max_loss_rel=-1), dict(loss_weight="nan")):
        with pytest.raises(ValueError):
            pick(result, **inputs)
    for empty in (replace(result, complete=False), replace(result, points=())):
        with pytest.raises(ValueError, match="complete"):
            pick(empty)


@pytest.mark.parametrize("loss,ticks,winner", [((2,), (2,), "a"), ((1, 1), (4, 2), "b"),
                                                ((1, 2), (4, 4), "a"), ((1, 2), (4, 2), "a")])
def test_balanced_zero_ranges_and_canonical_ties(loss, ticks, winner):
    from prismaquant.pact_exact_v2 import select_balanced_workload_point

    # Wire costs keep the equal-loss or equal-latency alternatives on the skyline.
    menu = [option("unit", fmt, loss=l, ticks=(t,), wire=i if len(set(ticks)) != 1 else 2-i)
            for i, (fmt, l, t) in enumerate(zip("ab", loss, ticks))]
    result = solve(plan(menu), goal="frontier")
    result = replace(result, points=result.points[::-1])
    chosen = select_balanced_workload_point(result)
    assert result.points[chosen.selected_index].assignment == (("unit", winner),)
    if len(set(loss)) == 1:
        assert chosen.norm_loss == 0
    if len(set(ticks)) == 1:
        assert chosen.norm_latency == 0
