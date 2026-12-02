"""Compare the built binary with the reference at each existing PACT solve."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
import os
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory

import pytest

from prismaquant import pact_exact_v2 as exact, pact_solve_rs as wire, pact_v2_binder as binder
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from tests import test_pact_exact_v2 as cases
from tests.pact_v2_fixtures import historical_frontier_inputs

SUITES = ["tests/test_pact_exact_v2.py", "tests/test_pact_pareto_v2_cli.py",
          "tests/test_pact_v2_binder.py", "tests/test_pact_v2_promotion.py"]
reference = exact.solve_pact_v2
counts = Counter()


def compare(problem, *, backend="python", **kwargs):
    if backend == "rust":
        return reference(problem, backend=backend, **kwargs)
    expected = reference(problem, **kwargs)
    native = reference(problem, backend="rust", **kwargs)
    if expected.status == "search_limit" and native.complete and expected.first_refusal.startswith("max_dominance_checks"):
        # Compare against a completed oracle when the two skyline algorithms spend different budgets.
        limits = replace(kwargs["limits"], max_dominance_checks=10**9)
        oracle = reference(problem, **(kwargs | {"limits": limits}))
        assert oracle.complete and (oracle.status, oracle.points) == (native.status, native.points)
        counts["reference_dominance_limit"] += 1
    else:
        assert (native.status, native.complete, native.points) == (expected.status, expected.complete, expected.points)
    counts[native.status] += 1
    counts["points"] += len(native.points)
    return expected


def fuzz(seed):
    rng = random.Random(seed)
    ranks = rng.randint(1, 4)
    n = rng.randint(2, 5)
    magnitude = 1 << rng.choice((0, 0, 55, 128, 260))
    weights = (Fraction(1, 2), Fraction(2, 3))
    shared = ("backing", 0, "shared")
    families = [cases.A, cases.B]
    prices = {f: (rng.randrange(4), (0,)*ranks) for f in families}
    prices[shared] = (2, (3, *(0 for _ in range(1, ranks))))
    menu = []
    for i in range(n):
        choices = []
        for a in range(3):
            ids = [families[a % 2]] + ([shared] if rng.randrange(2) else [])
            names = (f"a.{n-i}", f"expert.{i}")
            choices.append(cases.option(names, (str(a), str(2-a)), needs=ids,
                loss=rng.randint(-3, 5)*magnitude + a, wire=rng.randint(-2, 7),
                resident=tuple(rng.randint(-1, 6) for _ in range(ranks)),
                scratch=tuple(rng.randint(0, 3) for _ in range(ranks)),
                activation=tuple(rng.randint(0, 3) for _ in range(ranks)),
                ticks=(2*rng.randint(-1, 6)*magnitude, 3*rng.randint(-2, 7)),
                entry=tuple(("lane", str(rng.randrange(2))) for _ in weights),
                exit=tuple(("lane", str(rng.randrange(2))) for _ in weights)))
        menu.append(choices)
    lanes = [("lane", "0"), ("lane", "1")]
    edges = [exact.EdgeFactor(p, str(i), i, i+1, {pair: d*rng.randint(-2, 3) for pair in product(lanes, repeat=2)},
                              multiplicity=2) for p, d in enumerate((2, 3)) for i in range(n-1)]
    cp = {frozenset(f): (2*rng.randrange(-5, 6), 3*rng.randrange(-5, 6)) for f in ([cases.A], [cases.B], families)}
    plan = cases.plan(*menu, edges=edges, resident=(0,)*ranks, weights=weights, prices=prices, checkpoint=cp)
    cap = exact.Caps(4*n, (3*n,)*ranks, (4*n,)*ranks, 3*n*magnitude)
    problem = exact.PactV2Problem(plan, cap, 1, 1)
    oracle = cases.oracle(plan, cap)
    for goal in ("frontier", "optimum"):
        result = compare(problem, goal=goal, limits=exact.Limits())
        assert [(p.totals.vector, p.assignment) for p in result.points] == (oracle if goal == "frontier" else oracle[:1])
    return problem


def main():
    binary = os.environ["PACT_SOLVE_RS"]
    with TemporaryDirectory() as tmp:
        args = historical_frontier_inputs(Path(tmp))
        doc = binder.solve_and_publish_v2(**args, backend="rust")
        raw = Path("tests/fixtures/pact_v2_frontier_292083c93.json").read_bytes()
        assert codec.encoded(doc) == raw
        for p in doc["points"]:
            assert binder.replay_pareto_v2(doc, raw, codec.sha256(doc), point_id=p["point_id"], backend="rust",
                                           **args).assignment_sha256 == p["assignment_sha256"]
    for seed in range(96):
        problem = fuzz(560900 + seed)
    request, _ = wire._wire(problem, "optimum", exact.Limits(), None)
    spent = 2**200
    small = cases.plan([cases.option("x", "A")])
    for room in (0, 1):
        result = compare(exact.PactV2Problem(replace(small, tuple_extensions=spent), cases.WIDE, 1, 1),
                         goal="optimum", limits=exact.Limits(spent, spent+room, True, spent))
        assert result.status == ("complete" if room else "search_limit") and result.tuple_extensions == spent
    for malformed in (request | {"schema": "unknown"}, request | {"extra": False}, request | {"weights": [[1, 0]]},
                      request | {"tuple_extensions": {"$serde_json::private::Number": "1"}},
                      {k:v for k,v in request.items() if k != "baseline"}):
        proc = subprocess.run([binary], input=json.dumps(malformed), text=True, capture_output=True)
        assert proc.returncode == 2 and proc.stdout == "" and proc.stderr
    # The existing oracle tests retain their implementation-specific counter assertions.
    exact.solve_pact_v2 = binder.solve_pact_v2 = cases.solve_pact_v2 = compare
    rc = pytest.main(["-q", "--disable-warnings", *SUITES])
    print("Native differential:", dict(counts), "randomized seeds=96", "historical frontier bytes=identical", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
