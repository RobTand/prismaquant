"""The Rust fused-group fold matches the Python reference row for row (PQ #5644).

The differential test needs a built ``rust/crates/pq-alloc-candidates-rs``
binary in ``PQ_ALLOC_CANDIDATES_RS``; the bridge test needs none.
"""
from __future__ import annotations

import json
import os
import random
import struct
import sys

import pytest

from prismaquant import allocator_candidates as ac

ENV = "PQ_ALLOC_CANDIDATES_RS"
NATIVE = os.environ.get(ENV)


def _fake(tmp_path, reply, code=0):
    (tmp_path / "reply").write_bytes(reply)
    program = tmp_path / "fake-fold"
    program.write_text(f"#!{sys.executable}\nimport json, sys\n"
                       "assert json.load(sys.stdin)['schema'] == 'prismaquant.alloc_candidates.fold.request.v1'\n"
                       f"sys.stdout.buffer.write(open({str(tmp_path / 'reply')!r}, 'rb').read())\n"
                       f"sys.stderr.write('bad request'); sys.exit({code})\n")
    program.chmod(0o755)
    return str(program)


def _reply(body=b"", **fields):
    header = {"schema": "prismaquant.alloc_candidates.fold.result.v1", "sizes": [], "refused": None,
              "rows": 0, "members": 2, **fields}
    return json.dumps(header).encode() + b"\n" + body


def test_bridge_maps_picks_and_fails_closed(tmp_path, monkeypatch):
    menus = [[(1, 0.5, "a"), (2, 0.25, "b")], [(3, 1.0, "c")]]
    run = lambda reply, code=0: (monkeypatch.setenv(ENV, _fake(tmp_path, reply, code)),
                                 ac._legacy_fused_frontier(menus, True, "g"))[1]
    row = struct.pack("=qdII", 5, 1.25, 1, 0)
    assert run(_reply(row, rows=1, sizes=[2, 1])) == ([(5, 1.25, ("b", "c"))], [2, 1])
    with pytest.raises(AssertionError, match=r"would build 6 intermediate options \(2 x 3\)"):
        run(_reply(refused=[2, 3]))
    with pytest.raises(ValueError, match="exited 2: bad request"):
        run(_reply(), code=2)
    with pytest.raises(ValueError, match="answered schema"):
        run(_reply(schema="other"))
    with pytest.raises(ValueError, match="body bytes"):
        run(_reply(row[:-4], rows=1))


def _menu(rng):
    fmts = [f"T{rng.randrange(6)}" for _ in range(3)]
    costs = [0.0, -0.0, 0.1, 0.2, 0.30000000000000004, 1e-17]
    return [(rng.randrange(1, 9) * rng.choice((1, 1 << 40)),
             rng.choice(costs) if rng.random() < 0.4 else rng.uniform(-1.0, 3.0),
             rng.choice(fmts))
            for _ in range(rng.randrange(0, 30))]


def _outcome(menus, pareto):
    try:
        return repr(ac._legacy_fused_frontier(menus, pareto, "group"))
    except AssertionError as error:
        return f"AssertionError: {error}"


@pytest.mark.skipif(not NATIVE, reason=f"set {ENV} to a built binary")
def test_rust_fold_matches_python_on_random_menus(monkeypatch):
    rng = random.Random(5644)
    cases = int(os.environ.get("PQ_ALLOC_CANDIDATES_RS_CASES", "3000"))
    refused = 0
    for case in range(cases):
        menus = [_menu(rng) for _ in range(rng.randrange(1, 5))]
        pareto = rng.random() < 0.5
        monkeypatch.setattr(ac, "_GROUP_FOLD_MAX_PAIRS", rng.choice((50, 400, 8_000_000)))
        monkeypatch.delenv(ENV)
        expected = _outcome(menus, pareto)
        monkeypatch.setenv(ENV, NATIVE)
        assert _outcome(menus, pareto) == expected, (case, menus, pareto)
        refused += expected.startswith("AssertionError")
    print(f"parity: {cases} cases, {refused} guard refusals, all identical")
    assert 0 < refused < cases
