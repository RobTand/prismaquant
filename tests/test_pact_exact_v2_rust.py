"""Check the Rust process boundary on the pure-Python test lane."""
from dataclasses import replace
import fcntl
from fractions import Fraction
import json
import os
import shlex
import signal
import sys

import pytest

from prismaquant import pact_solve_rs as adapter
from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex
from prismaquant.pact_exact_v2 import (
    Caps, EdgeFactor, FrontierPoint, Limits, PactV2Problem, PlacementRule, PricedBlockOption,
    PricedExecutionPlan, price_assignment, solve_pact_v2, solve_pact_v2_batch,
)
from tests.pact_v2_fixtures import BF, D, historical_frontier_inputs, one_block, op_row, price, receipt_fixture, register
from prismaquant.pact_v2_binder import (
    BlockOption, OperatorUse, TraceEdge, _verify_witnesses, replay_pareto_v2, solve_and_publish_v2, verify_frontier_v2,
)
from rust.benchmark import compare_receipts, measure, read_frontier


@pytest.fixture
def problem():
    n = 2**170
    lane = (("stock", "linear"),)
    option = PricedBlockOption((("x", "A"),), -n, n, (0,), (0,), (0,), frozenset(), (n+1,), lane, lane)
    plan = PricedExecutionPlan(((option,),), (), frozenset(), {}, {frozenset(): (0,)},
                               0, (0,), PlacementRule((0,)), (Fraction(1),), "wire-test")
    return PactV2Problem(plan, Caps(n, (0,), (0,), n+1), 1, 1)


def reply(problem):
    n = problem.caps.wire
    return dict(schema=adapter.RESULT, status="complete", first_refusal=None,
                counters=dict(transitions=1, coverage_transitions=0, tuple_extensions=0, peak_states=1,
                              dominance_checks=0, pruned_by_bound=0),
                points=[dict(choices=[0], vector=[-n, n, n+1, 0, 0], peaks=[0, 0], phases=[n+1], identities=[])])


def solve(problem):
    return solve_pact_v2(problem, goal="optimum", limits=Limits(), backend="rust")


def test_binary_digest_is_recorded_not_required_and_wire_round_trips(tmp_path, monkeypatch, problem):
    program = tmp_path / "pact-solve-rs"
    body = f"""import json, sys
req = json.load(sys.stdin)
assert req["schema"] == "prismaquant.pact_solve.request.v1"
assert req["blocks"][0][0]["amounts"] == [-2**170, 2**170, 0]
print({json.dumps(reply(problem))!r})
"""
    program.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -c {shlex.quote(body)}\n")
    monkeypatch.setenv("PACT_SOLVE_RS", str(program))
    # Rob, 2026-12-15: the digest of the binary that ran is metadata. No pin or another pin still runs it.
    for pin in (None, "0"*64, bytes_sha256hex(program.read_bytes())):
        if pin is None:
            monkeypatch.delenv("PACT_SOLVE_RS_SHA256", raising=False)
        else:
            monkeypatch.setenv("PACT_SOLVE_RS_SHA256", pin)
        result = solve(problem)
        point, = result.points
        assert point.assignment == (("x", "A"),) and point.totals.workload_ticks == 2**170 + 1
        assert result.solver_binary_sha256 == bytes_sha256hex(program.read_bytes())
    program.unlink()
    with pytest.raises(FileNotFoundError):
        solve(problem)
    with pytest.raises(ValueError, match="unknown PACT solver backend"):
        solve_pact_v2(problem, goal="optimum", limits=Limits(), backend="python")


@pytest.mark.parametrize("target,key,value", [
    ("root", "schema", "v0"), ("root", "extra", None), ("root", "status", "search_limit"),
    ("root", "first_refusal", "limit"), ("root", "points", []), ("stats", "peak_states", True),
    ("stats", "coverage_transitions", 8_000_000), ("stats", "tuple_extensions", 1),
    ("point", "vector", [0]*5), ("point", "choices", [-1]), ("point", "choices", [False]),
    ("point", "phases", [1]), ("point", "identities", [0]), ("point", "peaks", [False, False]),
])
def test_refuses_invalid_native_evidence(monkeypatch, problem, target, key, value):
    doc = reply(problem)
    {"root": doc, "stats": doc["counters"], "point": doc["points"][0]}[target][key] = value
    monkeypatch.setattr(adapter, "_pact_solve_exchange", lambda request: (doc, "a"*64))
    with pytest.raises(ValueError, match="invalid pact-solve-rs response"):
        solve(problem)


def test_refuses_exact_price_above_cap(monkeypatch, problem):
    doc = reply(problem)
    monkeypatch.setattr(adapter, "_pact_solve_exchange", lambda request: (doc, "a"*64))
    with pytest.raises(ValueError, match="original caps"):
        solve(replace(problem, caps=replace(problem.caps, wire=problem.caps.wire-1)))


@pytest.mark.parametrize("raw", ['{"schema":0,"schema":1}', '{"a":NaN}', 'false false'])
def test_rejects_ambiguous_stdout(tmp_path, monkeypatch, problem, raw):
    program = tmp_path / "solver"
    program.write_text(f"#!/bin/sh\nprintf %s {shlex.quote(raw)}\n")
    monkeypatch.setenv("PACT_SOLVE_RS", str(program))
    monkeypatch.setenv("PACT_SOLVE_RS_SHA256", bytes_sha256hex(program.read_bytes()))
    with pytest.raises(ValueError):
        solve(problem)

def test_publication_runs_one_search_and_replay_refuses_another_frontier(tmp_path, monkeypatch):
    args = historical_frontier_inputs(tmp_path)
    calls = []

    def change_frontier(request):
        # Both assignments have valid signed prices. The replay solve omits the non-first witness.
        calls.append(request)
        choices = [0, 1] if len(calls) == 1 else [0]
        points = [dict(choices=[i], vector=[i, 1-i, 0, 0, 0], peaks=[0, 0], phases=[0], identities=[0])
                  for i in choices]
        return dict(schema=adapter.RESULT, status="complete", first_refusal=None, points=points,
                    counters=dict(transitions=2, coverage_transitions=0, tuple_extensions=0,
                                  peak_states=2, dominance_checks=0, pruned_by_bound=0)), "a"*64

    monkeypatch.setattr(adapter, "_pact_solve_exchange", change_frontier)
    doc = solve_and_publish_v2(**args, backend="rust")
    assert len(calls) == 1 and len(doc["points"]) == 2 and doc["independent_python_verified"] is True
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    with pytest.raises(ValueError, match="frontier replay differs"):
        replay_pareto_v2(doc, raw, bytes_sha256hex(raw), point_id=None, **args)
    assert len(calls) == 2 and calls[0] == calls[1]


def install_reply(tmp_path, monkeypatch, choices, transitions=2):
    points = [dict(choices=[i], vector=[i, 1-i, 0, 0, 0], peaks=[0, 0], phases=[0], identities=[0])
              for i in choices]
    doc = dict(schema=adapter.RESULT, status="complete" if points else "infeasible", first_refusal=None, points=points,
               counters=dict(transitions=transitions, coverage_transitions=0, tuple_extensions=0,
                             peak_states=2, dominance_checks=0, pruned_by_bound=0))
    calls = tmp_path / "calls"
    program = tmp_path / "native"
    program.write_text(f"#!/bin/sh\necho called >> {shlex.quote(str(calls))}\nprintf %s {shlex.quote(json.dumps(doc))}\n")
    pin = bytes_sha256hex(program.read_bytes())
    monkeypatch.setenv("PACT_SOLVE_RS", str(program))
    monkeypatch.setenv("PACT_SOLVE_RS_SHA256", pin)
    return calls, pin


@pytest.mark.parametrize("goal,choices", [("optimum", [1]), ("frontier", [0]), ("frontier", [])])
def test_independent_witness_check_rejects_consistent_wrong_answers(tmp_path, monkeypatch, goal, choices):
    inputs = historical_frontier_inputs(tmp_path) | {"goal": goal}
    install_reply(tmp_path, monkeypatch, choices)
    with pytest.raises(ValueError, match="independent Python"):
        solve_and_publish_v2(**inputs, backend="rust")


def test_publication_replays_when_cartesian_product_exceeds_transition_limit(tmp_path):
    wire = receipt_fixture(tmp_path)
    blocks = []
    names = [f"x{i}" for i in range(10)]
    for name in names:
        menu = []
        for loss, rung in enumerate((1024, 512)):
            key = f"{name}/{rung}"
            register(wire, key, op_row(BF, name, ("x",), (rung,)))
            menu.append(BlockOption({name: f"{BF}_R{rung}"}, loss, 1, {D: 0},
                                    (OperatorUse(key, name, (name,)),), (0,), (0,), (0,)))
        blocks.append(tuple(menu))
    edges = tuple(TraceEdge(f"edge-{i}", i, i + 1) for i in range(len(blocks) - 1))
    lane = wire["scope"]["operators"]["x0/1024"]["launches"][D]
    wire["boundary_rows"] = [dict(phase=D, edge=e.edge_id, left=lane, right=lane, price=price(0)) for e in edges]
    wire["checkpoint_rows"] = [dict(phase=D, active_set=[BF], price=price(0))]
    case = one_block(tmp_path, wire, blocks[0][0], blocks=tuple(blocks), edges={D: edges})
    limits = Limits(max_transitions=100)
    inputs = case.inputs(limits=limits)
    doc = solve_and_publish_v2(**inputs)
    assert doc["status"] == "complete", doc["first_refusal"]
    point, = doc["points"]
    assert point["assignment"] == dict.fromkeys(names, f"{BF}_R1024")
    assert 20 <= doc["counters"]["transitions"] <= limits.max_transitions < 2**len(blocks)
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    assert replay_pareto_v2(doc, raw, bytes_sha256hex(raw), point_id=point["point_id"], **inputs).point_id == point["point_id"]


def test_large_product_checks_minima_and_rejects_dominated_points(problem):
    # The two aligned assignments are both worse than the alternating minima.
    base = problem.plan.blocks[0][0]
    blocks = tuple(tuple(replace(base, assignment=((f"x{i}", str(j)),), loss=(i+j) % 2,
                                 block_ticks=(0,), wire=0) for j in range(2)) for i in range(17))
    edges = tuple(EdgeFactor(0, str(i), i, i+1, {}, equivalent_zero=True) for i in range(16))
    problem = replace(problem, plan=replace(problem.plan, blocks=blocks, edges=edges))
    result = solve(problem)
    best, = result.points
    assert best.totals.loss == 0
    _verify_witnesses(problem, result, "optimum", Limits())
    underreported = replace(result, transitions=33)
    with pytest.raises(ValueError, match="reported transitions"):
        _verify_witnesses(problem, underreported, "optimum", Limits())
    forged_plan = replace(problem.plan, tuple_extensions=2)
    with pytest.raises(ValueError, match="max_transitions"):
        _verify_witnesses(replace(problem, plan=forged_plan), underreported, "optimum", Limits(max_transitions=35))
    chosen = tuple(sorted(menu[0].assignment[0] for menu in blocks))
    worse = FrontierPoint(chosen, price_assignment(problem.plan, chosen))
    with pytest.raises(ValueError, match="uncovered feasible witness"):
        _verify_witnesses(problem, replace(result, points=(worse,)), "optimum", Limits())
    with pytest.raises(ValueError, match="dominated native point"):
        _verify_witnesses(problem, replace(result, points=(best, worse)), "frontier", Limits())


def test_infeasible_publication_checks_witnesses_and_records_exact_binary(tmp_path, monkeypatch):
    inputs = historical_frontier_inputs(tmp_path)
    inputs["caps"] = replace(inputs["caps"], latency_ms=-1)
    calls, pin = install_reply(tmp_path, monkeypatch, [])
    doc = solve_and_publish_v2(**inputs, backend="rust")
    assert calls.read_text().splitlines() == ["called"]
    assert doc["status"] == "infeasible" and doc["points"] == []
    assert (doc["solver_backend"], doc["solver_binary_sha256"], doc["independent_python_verified"],
            doc["replay_backend"]) == ("rust", pin, True, None)


def test_unfinished_witness_check_cannot_publish(tmp_path, monkeypatch):
    inputs = historical_frontier_inputs(tmp_path) | {"limits": Limits(max_transitions=1)}
    install_reply(tmp_path, monkeypatch, [0, 1], transitions=1)
    with pytest.raises(ValueError, match="independent Python verification: max_transitions"):
        solve_and_publish_v2(**inputs, backend="rust")


def test_replay_accepts_another_binary_with_the_same_points_and_refuses_changed_fields(tmp_path, monkeypatch):
    inputs = historical_frontier_inputs(tmp_path)
    _, pin = install_reply(tmp_path, monkeypatch, [0, 1])
    doc = solve_and_publish_v2(**inputs, backend="rust")
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    assert doc["solver_binary_sha256"] == pin
    with pytest.raises(ValueError, match="unknown PACT solver backend"):
        solve_and_publish_v2(**inputs, backend="python")
    program = tmp_path / "native"
    program.write_bytes(program.read_bytes() + b"\n")
    monkeypatch.setenv("PACT_SOLVE_RS_SHA256", bytes_sha256hex(program.read_bytes()))
    point_id = doc["points"][1]["point_id"]
    assert replay_pareto_v2(doc, raw, bytes_sha256hex(raw), point_id=point_id, **inputs).point_id == point_id
    # The engine record is provenance only; every other field is recomputed and compared.
    for key, value in [("counters", doc["counters"] | {"transitions": 3}), ("solver_binary_sha256", "b" * 64),
                       ("selected_point_id", "c" * 64), ("status", "infeasible"), ("loss_scale", 7),
                       ("points", doc["points"][:1]), ("caps", doc["caps"] | {"wire": 1})]:
        changed = doc | {key: value}
        changed_raw = DIRECT_ASCII_STRICT.encoded(changed)
        check = lambda: replay_pareto_v2(changed, changed_raw, bytes_sha256hex(changed_raw), point_id=None, **inputs)
        if key in ("counters", "solver_binary_sha256"):
            assert len(check()) == 2
        else:
            with pytest.raises(ValueError, match="frontier replay differs"):
                check()
    # A single-solve frontier records no replay. A frontier published before #6440 records its Rust replay.
    for value, accepted in [(None, True), ("rust", True), ("python", False), ("bogus", False)]:
        changed = doc | {"replay_backend": value}
        changed_raw = DIRECT_ASCII_STRICT.encoded(changed)
        for verify in (replay_pareto_v2, verify_frontier_v2):
            check = lambda: verify(changed, changed_raw, bytes_sha256hex(changed_raw), point_id=None, **inputs)
            if accepted:
                assert len(check()) == 2
            else:
                with pytest.raises(ValueError, match="frontier replay differs"):
                    check()


def test_native_process_executes_the_sealed_descriptor(tmp_path, monkeypatch, problem):
    body = json.dumps(reply(problem))
    program = tmp_path / "native"
    program.write_text(f"#!/bin/sh\nprintf %s {shlex.quote(body)}\n")
    monkeypatch.setenv("PACT_SOLVE_RS", str(program))
    monkeypatch.setenv("PACT_SOLVE_RS_SHA256", bytes_sha256hex(program.read_bytes()))
    run = adapter.subprocess.run

    def inspect_seals(argv, **kwargs):
        fd, = kwargs["pass_fds"]
        assert argv == [f"/proc/self/fd/{fd}"]
        # Linux F_GET_SEALS and its four immutable-file bits, including on portable CPython.
        assert fcntl.fcntl(fd, 1034) & 0xf == 0xf
        assert os.pread(fd, len(program.read_bytes()), 0) == program.read_bytes()
        return run(argv, **kwargs)

    monkeypatch.setattr(adapter.subprocess, "run", inspect_seals)
    assert solve(problem).points[0].assignment == (("x", "A"),)


def test_benchmark_compares_single_solve_receipts(tmp_path, monkeypatch):
    full, synthetic, native, independent = dirs = [tmp_path / d for d in ("full", "synthetic", "rust", "independent")]
    for directory in dirs:
        directory.mkdir()
    monkeypatch.setenv("OUT", str(tmp_path))
    monkeypatch.setattr("rust.benchmark.collect_host_series", lambda windows, out: {})
    historical = "frontier_292083c93"
    calls, _ = install_reply(tmp_path, monkeypatch, [0, 1])
    handler, timer = signal.getsignal(signal.SIGPROF), signal.getitimer(signal.ITIMER_PROF)
    try:
        measure(historical, historical_frontier_inputs(tmp_path), "rust", native)
    finally:
        signal.signal(signal.SIGPROF, handler)
        signal.setitimer(signal.ITIMER_PROF, *timer)
    assert calls.read_text().splitlines() == ["called"]
    stats_path = native / f"{historical}.json"
    stats = json.loads(stats_path.read_bytes())
    assert stats["solve_backends"] == ["rust"] and stats["solve_calls"] == [stats["solve_s"]]
    doc = read_frontier(native / f"{historical}.frontier.json", native=True)
    assert doc["replay_backend"] is None and doc["independent_python_verified"] is True

    limited = "prefill_m512_tight_ram_fast_slo"
    cases = (historical, "moe45", "moe80", limited, "prefill_m512_unconstrained_ram_fast_slo",
             "prefill_m512_tight_ram_12p5ms", "prefill_m512_tight_ram_14p5ms",
             "prefill_m512_strict_1x_ram_12p5ms", "prefill_m512_strict_1x_ram_14p5ms")
    best = doc["points"][0]
    optimum = doc | dict(goal="optimum", points=[best], selected_point_id=best["point_id"])
    for name in cases:
        path = f"{name}.frontier.json"
        before = full if name.startswith("prefill") else synthetic
        if name != historical:
            (native / path).write_bytes(DIRECT_ASCII_STRICT.encoded(optimum))
            result = stats | dict(name=name, replayed=1, point_ids=[best["point_id"]])
            (native / f"{name}.json").write_text(json.dumps(result))
        oracle = (doc if name == historical else optimum) | dict(
            solver_backend="python", solver_binary_sha256=None, independent_python_verified=False)
        if name == limited:
            (independent / path).write_bytes(DIRECT_ASCII_STRICT.encoded(oracle))
            oracle.update(status="search_limit", complete=False, points=[], selected_point_id=None,
                          first_refusal="max_dominance_checks")
        (before / path).write_bytes(DIRECT_ASCII_STRICT.encoded(oracle))
        baseline = dict(name=name, backend="python", status=oracle["status"], start=1, end=2,
                        solve_s=1, solve_calls=[1], solve_backends=["python"])
        (before / f"{name}.json").write_text(json.dumps(baseline))

    compare_receipts(*dirs)
    rows = json.loads((tmp_path / "comparison.json").read_bytes())["cases"]
    assert [(r["name"], r["replay_discrepancies"]) for r in rows] == [(name, 0) for name in sorted(cases)]
    assert [r["name"] for r in rows if r["python"]["status"] == "search_limit"] == [limited]
    for backends, timings in [(["rust", "rust"], [1, 1]), (["rust"], [1, 1]), (["python"], [1])]:
        stats_path.write_text(json.dumps(stats | dict(solve_backends=backends, solve_calls=timings)))
        with pytest.raises(AssertionError):
            compare_receipts(*dirs)


def test_benchmark_compares_stored_frontier_bytes(tmp_path, monkeypatch):
    pin = "a" * 64
    monkeypatch.setenv("PACT_SOLVE_RS_SHA256", pin)
    fixture = {"points": [{"loss": 7}]}
    doc = fixture | dict(solver_backend="rust", solver_binary_sha256=pin, replay_backend=None, independent_python_verified=True)
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    path = tmp_path / "frontier.json"
    path.write_bytes(raw)
    assert read_frontier(path, fixture=fixture, native=True) == doc
    for drift in (raw + b"\n", b'{"replay_backend":"rust",' + raw[1:], raw.replace(pin.encode(), b"b" * 64)):
        path.write_bytes(drift)
        with pytest.raises(ValueError, match="canonical JSON"):
            read_frontier(path, fixture=fixture, native=True)


def test_benchmark_requires_external_pin_for_native_receipt(tmp_path, monkeypatch):
    inputs = historical_frontier_inputs(tmp_path)
    install_reply(tmp_path, monkeypatch, [0, 1])
    receipt = solve_and_publish_v2(**inputs, backend="rust")
    receipt["solver_binary_sha256"] = bytes_sha256hex(b"another executable")
    path = tmp_path / "frontier.json"
    path.write_bytes(DIRECT_ASCII_STRICT.encoded(receipt))
    monkeypatch.delenv("PACT_SOLVE_RS_SHA256")
    with pytest.raises(ValueError, match="PACT_SOLVE_RS_SHA256"):
        read_frontier(path, native=True)



def batch_engine(tmp_path, monkeypatch, problem, *, batches):
    """A fake engine that logs each request schema and PACT_SOLVE_THREADS, and may predate batch requests."""
    log = tmp_path / "requests"
    refusal = json.dumps(dict(schema="prismaquant.pact_solve.error.v1", code="invalid_request",
                              message="unknown field `cases`, expected one of `schema`, `goal`"))
    body = f"""import json, os, sys
req = json.load(sys.stdin)
with open({str(log)!r}, "a") as out:
    out.write(req["schema"] + " " + os.environ.get("PACT_SOLVE_THREADS", "-") + "\\n")
reply = {json.dumps(reply(problem))!r}
if req["schema"] != "prismaquant.pact_solve.batch_request.v1":
    print(reply)
elif {batches!r}:
    assert [c["goal"] for c in req["cases"]] == ["optimum", "frontier"] and "goal" not in req
    print(json.dumps(dict(schema="prismaquant.pact_solve.batch_result.v1",
                          results=[json.loads(reply) | dict(case_index=i) for i in range(2)])))
else:
    sys.stderr.write({refusal!r})
    sys.exit(2)
"""
    program = tmp_path / "pact-solve-rs"
    program.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -c {shlex.quote(body)}\n")
    monkeypatch.setenv("PACT_SOLVE_RS", str(program))
    monkeypatch.setenv("PACT_SOLVE_THREADS", "3")
    return log


@pytest.mark.parametrize("batches", [True, False])
def test_batch_runs_one_engine_or_falls_back_to_single_requests(tmp_path, monkeypatch, problem, batches):
    log = batch_engine(tmp_path, monkeypatch, problem, batches=batches)
    items = [(problem, "optimum", Limits(), None), (problem, "frontier", Limits(), None)]
    single = [solve_pact_v2(p, goal=g, limits=lim, backend="rust") for p, g, lim, _ in items]
    log.unlink()
    assert solve_pact_v2_batch(items, backend="rust") == single
    batch = "prismaquant.pact_solve.batch_request.v1 3"
    assert log.read_text().splitlines() == ([batch] if batches else [batch, adapter.REQUEST + " 3", adapter.REQUEST + " 3"])


def test_batch_checks_each_reply_and_keeps_refusals_per_case(tmp_path, monkeypatch, problem):
    replies = [reply(problem) | dict(case_index=i) for i in range(2)]
    replies[1]["points"][0]["vector"][0] += 1
    monkeypatch.setattr(adapter, "_pact_solve_exchange", lambda request: (
        dict(schema=adapter.BATCH_RESULT, results=replies), "a"*64))
    items = [(problem, "optimum", Limits(), None)] * 2
    with pytest.raises(ValueError, match="signed prices or original caps"):
        solve_pact_v2_batch(items, backend="rust")
    # An exit-0 JSON null is not a legacy refusal, and swapped replies name the wrong cases.
    for doc in (None, dict(schema=adapter.BATCH_RESULT, results=replies[::-1])):
        monkeypatch.setattr(adapter, "_pact_solve_exchange", lambda request, doc=doc: (doc, "a"*64))
        with pytest.raises(ValueError, match="batch schema"):
            solve_pact_v2_batch(items, backend="rust")
    stopped = replace(problem, plan=replace(problem.plan, tuple_extensions=2))
    stopped = [(stopped, "optimum", Limits(max_transitions=1), None)]
    assert [r.status for r in solve_pact_v2_batch(stopped + stopped, backend="rust")] == ["search_limit"] * 2
    with pytest.raises(ValueError, match="shares one plan"):
        adapter.solve_batch([items[0], (replace(problem, plan=replace(problem.plan)), "optimum", Limits(), None)],
                            price_assignment)
