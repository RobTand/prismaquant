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


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_full_batch_charges_one_query_and_keeps_global_limits(backend):
    rows = [option("x", str(i), resident=(i, 64 - i, i, 64 - i)) for i in range(65)]
    bound = plan(rows, resident=(0,) * 4)
    # Each reduction spends 2,016 pairs for the first 64 witnesses and one indexed query.
    for limits, refusal in [(Limits(max_dominance_checks=4033), "max_dominance_checks at block 1"),
                            (Limits(max_states=64), "max_states at block 0")]:
        stopped = solve(bound, goal="frontier", backend=backend, limits=limits)
        assert (stopped.status, stopped.first_refusal, stopped.points) == ("search_limit", refusal, ())
    result = solve(bound, goal="frontier", backend=backend, limits=Limits(max_dominance_checks=4034))
    assert result.complete and result.dominance_checks == 4034
    assert [(p.totals.vector, p.assignment) for p in result.points] == oracle(bound, WIDE)


def _legacy(bound):
    return adapter._wire(PactV2Problem(bound, WIDE, 1, 1), "frontier", Limits(), None)[0]


def test_compact_wire_matches_legacy_bytes_and_independent_proof(monkeypatch):
    names = tuple(f"model.layers.12.mlp.experts.{i:03}.down_proj.weight" for i in range(256))
    formats = [f"TESSERA_E2M1_K1_R{i:04}" for i in reversed(range(32))]
    menu = [option(names, [fmt] * len(names), loss=-(1 << 170) + i // 2, wire=32 - i // 2)
            for i, fmt in enumerate(formats)]
    bound = plan(menu, [option("model.layers.12.mlp.experts.100.up_proj.weight", "BF16")])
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
    native = solve(bound, goal="frontier", backend="rust")
    proof = solve(bound, goal="frontier", backend="python")
    assert native.complete and native.points == proof.points
    assert len(native.points) == 16 and native.points[0].assignment[0] == (names[0], formats[1])
    frame, = frames
    assert frame == DIRECT_ASCII_STRICT.encoded(adapter._compact(_legacy(bound)))
    assert len(frame) * 4 < len(legacy)


def test_assignment_bytes_alone_exceed_legacy_limit():
    # Escaped names cross the real byte limit with only 32,768 assignment pairs.
    names = tuple(f"{i:04}." + "λ" * 1400 for i in range(512))
    menu = [option(names, [f"F{i:02}"] * len(names)) for i in reversed(range(64))]
    bound = plan(menu)
    assert len(DIRECT_ASCII_STRICT.encoded(menu[0].assignment)) * len(menu) > 256 * 1024**2
    assert len(adapter._frame(adapter._compact(_legacy(bound)))) < 5 * 1024**2
    winner, = solve(bound, goal="frontier", backend="rust").points
    assert winner.assignment == menu[-1].assignment


def test_exact_frame_limit_before_spawn(monkeypatch):
    bound = plan([option("λ", "A"), option("λ", "B")])
    size = len(DIRECT_ASCII_STRICT.encoded(adapter._compact(_legacy(bound))))
    monkeypatch.setattr(adapter, "MAX_REQUEST_BYTES", size)
    winner, = solve(bound, goal="frontier", backend="rust").points
    assert winner.assignment == (("λ", "A"),)
    monkeypatch.setattr(adapter, "MAX_REQUEST_BYTES", size - 1)
    monkeypatch.setattr(adapter.subprocess, "run", lambda *a, **kw: pytest.fail("oversized request started Rust"))
    with pytest.raises(ValueError, match=rf"needs {size} bytes, limit {size - 1}.*Reduce"):
        solve(bound, goal="frontier", backend="rust")


def test_v1_reader_negotiates_only_on_unknown_table(monkeypatch):
    bound = plan([option("x", "B"), option("x", "A")])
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
    winner, = solve(bound, goal="frontier", backend="rust").points
    assert winner.assignment == (("x", "A"),)
    assert frames == list(map(DIRECT_ASCII_STRICT.encoded, (adapter._compact(legacy), legacy)))
    frames.clear()
    refusal["message"] = "invalid assignment"
    with pytest.raises(ValueError, match="invalid assignment"):
        solve(bound, goal="frontier", backend="rust")
    assert frames == [DIRECT_ASCII_STRICT.encoded(adapter._compact(legacy))]
