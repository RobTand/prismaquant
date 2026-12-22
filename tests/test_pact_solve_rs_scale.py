"""Exercise the native solver and its independent proof within one CPU and 4 GiB."""
from dataclasses import replace
from fractions import Fraction
from functools import partial

import pytest

from prismaquant import pact_solve_rs as adapter
from prismaquant.digests import DIRECT_ASCII_STRICT
from prismaquant.pact_exact_v2 import (
    Caps, EdgeFactor, Limits, PactV2Problem, PlacementRule, PricedBlockOption, PricedExecutionPlan, solve_pact_v2,
    solve_pact_v2_batch,
)

solve = partial(solve_pact_v2, goal="frontier", limits=Limits())


def option(names, fmt, resident=(0,), *, loss=0, wire=0):
    lane = (("stock", "linear"),)
    assignments = ((names, fmt),) if isinstance(names, str) else tuple((k, fmt) for k in names)
    zero = (0,) * len(resident)
    return PricedBlockOption(assignments, loss, wire, resident, zero, zero, frozenset(), (0,), lane, lane)


def problem(menu, *other):
    zero = (0,) * len(menu[0].resident)
    edges = tuple(EdgeFactor(0, str(i), i, i + 1, {}, equivalent_zero=True) for i in range(len(other)))
    plan = PricedExecutionPlan(tuple(map(tuple, (menu, *other))), edges, frozenset(), {}, {frozenset(): (0,)},
                               0, zero, PlacementRule(zero), (Fraction(1),), "scale")
    return PactV2Problem(plan, Caps(1024, None, None, 0), 1, 1)


def all_pairs(rows):
    # Only the four rank sizes vary. Each rank pays its resident size for placement too.
    witnesses = {o.resident: o.assignment for o in sorted(rows, key=lambda o: o.assignment, reverse=True)}
    for sizes, assignment in sorted(witnesses.items()):
        w, x, y, z = sizes
        if not any(a <= w and b <= x and c <= y and d <= z and (a, b, c, d) != sizes
                   for a, b, c, d in witnesses):
            yield (0, 0, 0, *sizes, *sizes), assignment


def test_large_incomparable_bucket_and_terminal_match_all_pairs():
    # Both reductions have four varying axes. No one rank can decide dominance.
    rows = [option("expert", str(i), resident=(i % 13, i % 7, i, 4000 - i)) for i in range(4001)]
    rows += [replace(rows[64], assignment=(("expert", "000"),)),
             option("expert", "dominated", resident=(13, 7, 1234, 2766))]
    bound = problem(rows[::-1])
    native = solve(bound, backend="rust")
    assert native.complete
    assert len(native.points) == 4001
    assert [(p.totals.vector, p.assignment) for p in native.points] == list(all_pairs(rows))


def test_full_batch_charges_one_query_and_keeps_global_limits():
    rows = [option("x", str(i), resident=(i, 64 - i, i, 64 - i)) for i in range(65)]
    bound = problem(rows)
    # Each reduction spends 2,016 pairs for the first 64 witnesses and one indexed query.
    for limits, refusal in [(Limits(max_dominance_checks=4033), "max_dominance_checks at block 1"),
                            (Limits(max_states=64), "max_states at block 0")]:
        stopped = solve(bound, limits=limits)
        assert (stopped.status, stopped.first_refusal, stopped.points) == ("search_limit", refusal, ())
    result = solve(bound, limits=Limits(max_dominance_checks=4034))
    assert result.complete and result.dominance_checks == 4034
    assert [(p.totals.vector, p.assignment) for p in result.points] == list(all_pairs(rows))


def _legacy(bound):
    return adapter._wire(bound, "frontier", Limits(), None)[0]


def test_compact_wire_matches_legacy_bytes_and_independent_proof(monkeypatch):
    names = tuple(f"model.layers.12.mlp.experts.{i:03}.down_proj.weight" for i in range(256))
    formats = [f"TESSERA_E2M1_K1_R{i:04}" for i in reversed(range(32))]
    menu = [option(names, fmt, loss=-(1 << 170) + i // 2, wire=32 - i // 2)
            for i, fmt in enumerate(formats)]
    bound = problem(menu, [option("model.layers.12.mlp.experts.100.up_proj.weight", "BF16")])
    legacy = DIRECT_ASCII_STRICT.encoded(_legacy(bound))
    run = adapter.subprocess.run
    frames = []

    def compare_frames(argv, **kwargs):
        frames.append(kwargs["input"])
        result = run(argv, **kwargs)
        old = run(argv, **(kwargs | dict(input=legacy)))
        assert old.returncode == result.returncode == 0
        assert old.stdout == result.stdout
        return result

    monkeypatch.setattr(adapter.subprocess, "run", compare_frames)
    native = solve(bound, backend="rust")
    assert native.complete
    assert [p.assignment for p in native.points] == [
        tuple(sorted((*menu[i].assignment, *bound.plan.blocks[1][0].assignment))) for i in range(1, 32, 2)]
    assert len(native.points) == 16 and native.points[0].assignment[0] == (names[0], formats[1])
    frame, = frames
    assert frame == DIRECT_ASCII_STRICT.encoded(adapter._compact(_legacy(bound)))
    assert len(frame) * 4 < len(legacy)


def test_assignment_bytes_alone_exceed_legacy_limit():
    # Escaped names cross the real byte limit with only 32,768 assignment pairs.
    names = tuple(f"{i:04}." + "λ" * 1400 for i in range(512))
    menu = [option(names, f"F{i:02}") for i in reversed(range(64))]
    bound = problem(menu)
    assert len(DIRECT_ASCII_STRICT.encoded(menu[0].assignment)) * len(menu) > 256 * 1024**2
    assert len(adapter._encode_solver_request(adapter._compact(_legacy(bound)))) < 5 * 1024**2
    winner, = solve(bound, backend="rust").points
    assert winner.assignment == menu[-1].assignment


def test_exact_frame_limit_before_spawn(monkeypatch):
    bound = problem([option("λ", "A"), option("λ", "B")])
    size = len(DIRECT_ASCII_STRICT.encoded(adapter._compact(_legacy(bound))))
    monkeypatch.setattr(adapter, "MAX_REQUEST_BYTES", size)
    winner, = solve(bound, backend="rust").points
    assert winner.assignment == (("λ", "A"),)
    monkeypatch.setattr(adapter, "MAX_REQUEST_BYTES", size - 1)
    monkeypatch.setattr(adapter.subprocess, "run", lambda *a, **kw: pytest.fail("oversized request started Rust"))
    with pytest.raises(ValueError, match=rf"needs {size} bytes, limit {size - 1}.*Reduce"):
        solve(bound, backend="rust")


def test_v1_reader_negotiates_only_on_unknown_table(monkeypatch):
    bound = problem([option("x", "B"), option("x", "A")])
    legacy = _legacy(bound)
    frames = []
    run = adapter.subprocess.run
    refusal = dict(schema="prismaquant.pact_solve.error.v1", code="invalid_request",
                   message="unknown field `assignment_table`, expected one of `schema`, `goal`")

    def old_reader(argv, **kwargs):
        frames.append(kwargs["input"])
        if len(frames) == 1:
            return adapter.subprocess.CompletedProcess(argv, 2, b"", DIRECT_ASCII_STRICT.encoded(refusal))
        return run(argv, **kwargs)

    monkeypatch.setattr(adapter.subprocess, "run", old_reader)
    winner, = solve(bound, backend="rust").points
    assert winner.assignment == (("x", "A"),)
    assert frames == list(map(DIRECT_ASCII_STRICT.encoded, (adapter._compact(legacy), legacy)))
    frames.clear()
    refusal["message"] = "invalid assignment"
    with pytest.raises(ValueError, match="invalid assignment"):
        solve(bound, backend="rust")
    assert frames == [DIRECT_ASCII_STRICT.encoded(adapter._compact(legacy))]


def test_batch_equals_single_solves_for_any_thread_count(monkeypatch):
    # Optimum, frontier, a binding cap, an infeasible cap and a search limit, all on one plan.
    menus = [[option(f"b{b}", f"F{k}", resident=(k, 3 - k), loss=(b + 2) * (3 - k) - (1 << 170), wire=k)
              for k in range(4)] for b in range(5)]
    bound = problem(*menus)
    items = [(replace(bound, caps=replace(bound.caps, resident=resident)), goal, limits, None)
             for resident, goal, limits in [(None, "optimum", Limits()), (None, "frontier", Limits()),
                                            ((6, 9), "optimum", Limits()), ((0, 0), "optimum", Limits()),
                                            (None, "frontier", Limits(max_states=2))]]
    single = [solve_pact_v2(p, goal=g, limits=lim, backend="rust") for p, g, lim, _ in items]
    assert {r.status for r in single} == {"complete", "infeasible", "search_limit"}
    run = adapter.subprocess.run
    frames = []

    def count(argv, **kwargs):
        frames.append(kwargs["input"])
        return run(argv, **kwargs)

    monkeypatch.setattr(adapter.subprocess, "run", count)
    for threads in ("1", "3", "8", "999999"):
        monkeypatch.setenv("PACT_SOLVE_THREADS", threads)
        frames.clear()
        assert solve_pact_v2_batch(items, backend="rust") == single
        assert len(frames) == 1 and b'"schema":"prismaquant.pact_solve.batch_request.v1"' in frames[0]
    monkeypatch.setenv("PACT_SOLVE_THREADS", "0")
    with pytest.raises(ValueError, match="PACT_SOLVE_THREADS must be a positive integer"):
        solve_pact_v2_batch(items, backend="rust")
