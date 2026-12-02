"""Check the Rust process boundary on the pure-Python test lane."""
from dataclasses import replace
import json
import sys

import pytest

from prismaquant import pact_solve_rs as adapter
from prismaquant.digests import bytes_sha256hex
from prismaquant.pact_exact_v2 import Caps, Limits, PactV2Problem, solve_pact_v2
from tests.test_pact_exact_v2 import option, plan


@pytest.fixture
def problem():
    n = 2**170
    o = option("x", "A", wire=n, loss=-n, ticks=(n+1,))
    return PactV2Problem(plan([o]), Caps(n, (0,), (0,), n+1), 1, 1)


def reply(problem):
    n = problem.caps.wire
    return dict(schema=adapter.RESULT, status="complete", first_refusal=None,
                counters=dict(transitions=1, coverage_transitions=0, tuple_extensions=0, peak_states=1,
                              dominance_checks=0, pruned_by_bound=0),
                points=[dict(choices=[0], vector=[-n, n, n+1, 0, 0], peaks=[0, 0], phases=[n+1], identities=[])])


def solve(problem):
    return solve_pact_v2(problem, goal="optimum", limits=Limits(), backend="rust")


def test_binary_pin_and_wire_round_trip(tmp_path, monkeypatch, problem):
    program = tmp_path / "pact-solve-rs"
    body = f"""#!{sys.executable}
import json, sys
req = json.load(sys.stdin)
assert req["schema"] == "prismaquant.pact_solve.request.v1"
assert req["blocks"][0][0]["amounts"] == [-2**170, 2**170, 0]
print({json.dumps(reply(problem))!r})
"""
    program.write_text(body)
    monkeypatch.setenv("PACT_SOLVE_RS", str(program))
    monkeypatch.delenv("PACT_SOLVE_RS_SHA256", raising=False)
    with pytest.raises(ValueError, match="trusted binary"):
        solve(problem)
    monkeypatch.setenv("PACT_SOLVE_RS_SHA256", "0"*64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        solve(problem)
    monkeypatch.setenv("PACT_SOLVE_RS_SHA256", bytes_sha256hex(program.read_bytes()))
    point, = solve(problem).points
    assert point.assignment == (("x", "A"),) and point.totals.workload_ticks == 2**170 + 1
    program.unlink()
    with pytest.raises(FileNotFoundError):
        solve(problem)
    assert solve_pact_v2(problem, goal="optimum", limits=Limits()).points == (point,)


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
    monkeypatch.setattr(adapter, "_exchange", lambda request: doc)
    with pytest.raises(ValueError, match="invalid pact-solve-rs response"):
        solve(problem)


def test_refuses_exact_price_above_cap(monkeypatch, problem):
    doc = reply(problem)
    monkeypatch.setattr(adapter, "_exchange", lambda request: doc)
    with pytest.raises(ValueError, match="original caps"):
        solve(replace(problem, caps=replace(problem.caps, wire=problem.caps.wire-1)))


@pytest.mark.parametrize("raw", ['{"schema":0,"schema":1}', '{"a":NaN}', 'false false'])
def test_rejects_ambiguous_stdout(tmp_path, monkeypatch, problem, raw):
    program = tmp_path / "solver"
    program.write_text(f"#!{sys.executable}\nprint({raw!r})\n")
    monkeypatch.setenv("PACT_SOLVE_RS", str(program))
    monkeypatch.setenv("PACT_SOLVE_RS_SHA256", bytes_sha256hex(program.read_bytes()))
    with pytest.raises(ValueError):
        solve(problem)
