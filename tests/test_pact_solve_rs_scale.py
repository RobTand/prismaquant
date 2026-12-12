"""Exercise the native solver and its independent proof within one CPU and 4 GiB."""
from dataclasses import replace

import pytest

from prismaquant import pact_solve_rs as adapter
from prismaquant.digests import DIRECT_ASCII_STRICT
from prismaquant.pact_exact_v2 import Limits, PactV2Problem
from tests.test_pact_exact_v2 import WIDE, option, oracle, plan, solve


def test_large_incomparable_bucket_and_terminal_match_all_pairs():
    # Both reductions have four varying axes. No one rank can decide dominance.
    rows = [option("expert", str(i), resident=(i % 13, i % 7, i, 4000 - i)) for i in range(4001)]
    rows += [replace(rows[64], assignment=(("expert", "000"),)),
             option("expert", "dominated", resident=(13, 7, 1234, 2766))]
    bound = plan(rows[::-1], resident=(0,) * 4)
    native = solve(bound, goal="frontier", backend="rust")
    proof = solve(bound, goal="frontier", backend="python")
    assert native.complete and proof.complete, (native.first_refusal, proof.first_refusal)
    assert native.dominance_checks == proof.dominance_checks
    assert native.points == proof.points
    assert len(native.points) == 4001
    assert [(p.totals.vector, p.assignment) for p in native.points] == oracle(bound, WIDE)
