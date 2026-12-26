"""Each case uses one CPU and at most four choices per block."""

from fractions import Fraction
import json

import pytest

from tools.pact_masked_replay import acquire, main, masked_replay


LOW, MID, HIGH = (f"TESSERA_BF16_K1_R{q}" for q in (768, 832, 896))
FP8 = "TESSERA_E4M3_K1_R768"
ALIAS = FP8 + "@e4m3_per_row_unfloored_t2"


def block(name, *entries):
    return [dict(operators=[dict(module=name)], assignment={name: f} if isinstance(f, str) else f,
                 resident_bytes=[size], loss=str(loss), wire_bytes=size + 10, phase_ms={"decode": "1/4"})
            for f, size, loss in entries]


def schedule(*blocks):
    return dict(blocks=list(blocks), fixed_resident=[1], scope_digest="fixture")


def test_fit_boundary_regret_and_budget():
    data = schedule(block("a", (LOW, 4, 10), (MID, 3, 7), (HIGH, 6, 4)),
                    block("b", (LOW, 1, 2), (HIGH, 3, 1)))
    caps = [4, 5, 6, 7, 8, 10]
    limited = masked_replay(data, caps, max_rounds=0, share_caps=[])
    below, unlocked, tight, *rest = limited["releases"]
    assert below["C"] is None and not below["unlocked"]
    assert unlocked["unlocked"] and unlocked["B"] is unlocked["D"] is None
    assert tight["gain_exact"] == "1/4" and tight["regret_exact"] == "1/3"
    assert tight["D"] == tight["B"] and not tight["certified"]
    assert tight["block_match"] == .5 and not tight["match"]
    assert limited["work"]["D"]["probes_avoided"] == .2
    result = masked_replay(data, caps, batch_size=1, share_caps=[])
    assert result["reveals"][1:] == [[("a", MID)]]
    for row, optimum in zip(result["releases"][1:], [9, 9, 8, 6, 5], strict=True):
        assert row["D"] == row["C"] and row["match"] and row["certified"]
        assert row["D"]["b2"] == optimum and row["D"]["resident_bytes"] <= row["cap"]
        assert row["D"]["isolated_ms"] == {"decode": .5}
        if row["B"]:
            assert optimum <= row["B"]["b2"]


def test_acquisition_does_not_read_unrequested_cells():
    # The middle rate exceeds this cap. Its loss must stay inaccessible.
    legal = {"x": dict(layer=0, choices=[dict(assignment={"x": f}, resident_bytes=s)
                                        for f, s in [(LOW, 1), (MID, 2), (HIGH, 3)]])}
    reads = []

    def read(unit, fmt):
        reads.append((unit, fmt))
        return Fraction({LOW: 7, HIGH: 3}[fmt])

    seen, trace, bounds = acquire(legal, read, [1], 0, batch_size=1, max_rounds=10)
    assert trace == [reads] and reads == [("x", LOW), ("x", HIGH)]
    assert seen == {("x", LOW): 7, ("x", HIGH): 3}
    assert bounds == {1: dict(lower=7., certified=True)}

    # Both hidden cells fit. Equal gains buy layer 0 first. Layer 1 must stay masked.
    legal["y"] = dict(layer=1, choices=[dict(assignment={"y": f}, resident_bytes=s)
                                        for f, s in [(LOW, 1), (MID, 2), (HIGH, 3)]])
    reads.clear()

    def one_round(unit, fmt):
        if fmt == MID:
            assert unit == "x"
            reads.append((unit, fmt))
            return Fraction(1)
        return read(unit, fmt)

    seen, trace, bounds = acquire(legal, one_round, [4], 0, batch_size=1, max_rounds=1)
    assert trace[1:] == [[("x", MID)]] and reads == trace[0] + trace[1]
    assert len(seen) == len(reads) == 5 and not bounds[4]["certified"]


def test_activation_aliases_share_encodes_and_charge_separate_scores():
    data = schedule(block("x", (FP8, 1, 5), (ALIAS, 1, 3), (MID, 3, 2), (HIGH, 4, 1)))
    timing = dict(teacher_seconds=5, dense={FP8: dict(encode_seconds=3, score_seconds=1),
                                          ALIAS: dict(score_seconds=4), MID: dict(encode_seconds=7, score_seconds=2),
                                          HIGH: dict(encode_seconds=5, score_seconds=3)})
    result = masked_replay(data, [2], timings=timing)
    assert result["releases"][0]["D"]["formats"] == {"x": ALIAS}
    work = result["work"]
    assert work["C"]["wires"] == 3 and work["C"]["probes"] == 4
    assert work["D"]["wires"] == 2 and work["D"]["probes"] == 3
    assert work["D"]["unit_seconds_saved"] == 2 and work["D"]["modeled_seconds_saved"] == 9
    assert work["D"]["modeled_seconds"] == 21
    timing["dense"][MID]["score_seconds"] = -1
    with pytest.raises(ValueError, match="invalid timing"):
        masked_replay(data, [2], timings=timing)


def test_sharing_pins_the_assignment_and_counts_only_new_frames():
    data = schedule(block("x", (LOW, 9, 100), (HIGH, 11, "498/5")))
    data["packaged_files"] = {"x": {LOW: {"sha256": "a"*64, "bytes": 239},
                                     HIGH: {"sha256": "b"*64, "bytes": 241}}}
    arms = masked_replay(data, [10, 12])["sharing"]
    ref, free, pin = (arms[k] for k in ("independent", "unpinned", "pinned"))
    assert ref["unique_frame_bytes"] == pin["unique_frame_bytes"] == 40
    assert free["unique_frame_bytes"] == 19 and free["saved_bytes"] == 21
    assert pin["adjacent_new_wire_bytes"] == [21] and free["adjacent_new_wire_bytes"] == [0]
    assert pin["adjacent_new_file_bytes"] == [241] and free["adjacent_new_file_bytes"] == [0]
    assert pin["releases"][1]["formats"] == ref["releases"][1]["formats"] == {"x": HIGH}
    assert free["releases"][1]["formats"] == {"x": LOW}
    assert free["releases"][1]["relative_b2_delta"] == pytest.approx(1 / 249)
    assert pin["status"] == free["status"] == "certified"


def test_zero_oracle_and_exact_ties():
    data = schedule(block("x", (LOW, 2, 1), (MID, 3, 0), (HIGH, 4, 0)))
    limited = masked_replay(data, [4, 5], max_rounds=0, share_caps=[])
    tight, loose = limited["releases"]
    assert tight["gain"] == 1 and tight["regret"] is None and not tight["certified"]
    assert loose["regret"] == 0 and not loose["match"] and loose["certified"]
    assert loose["C"]["formats"] == {"x": MID}


def test_unpruned_mixed_choice_uses_measured_member_losses():
    data = schedule(block("fused", ({"x": LOW, "y": LOW}, 2, 8), ({"x": MID, "y": LOW}, 3, 5),
                          ({"x": HIGH, "y": HIGH}, 4, 3)))
    data["per_unit"] = {"x": {LOW: {"b2": 6}, MID: {"b2": 3}, HIGH: {"b2": 2}},
                        "y": {LOW: {"b2": 2}, HIGH: {"b2": 1}}}
    result = masked_replay(data, [4, 5])
    assert result["releases"][0]["C"]["b2_exact"] == "5"
    assert result["releases"][0]["D"]["b2_exact"] == "5"
    assert result["work"]["C"]["probes"] == 5
    assert result["sharing"]["pinned"]["unique_frame_bytes"] == 27
    data["per_unit"]["x"][MID]["b2"] = 4
    with pytest.raises(ValueError, match="member sum"):
        masked_replay(data, [4, 5])


def test_cli_emits_repeatable_json_and_markdown(tmp_path):
    source, receipt, table = (tmp_path / n for n in ("input.json", "out.json", "out.md"))
    source.write_text(json.dumps(schedule(block("x", (LOW, 9, 100), (HIGH, 11, "498/5")))))
    args = [str(source), "--caps", "10", "12", "--json", str(receipt), "--markdown", str(table)]
    main(args)
    first = receipt.read_bytes()
    assert json.loads(first)["sharing"]["unpinned"]["saved_bytes"] == 21
    assert "| unpinned | 19 | 21 | [0] |" in table.read_text()
    assert "| 10 | 100 | 100 | 100 |" in table.read_text()
    main(args)
    assert first == receipt.read_bytes()


def _check_replay_highs_engines():
    from scipy.optimize._highspy import _core as core
    engines, highs = [], core._Highs

    def record():
        engines.append(highs())
        return engines[-1]

    def reset(wait):
        assert not engines, "reset between solves"
        highs.resetGlobalScheduler(wait)

    record.resetGlobalScheduler = reset
    core._Highs = record
    from tests.test_pact_masked_replay import HIGH, LOW, block, schedule
    from tools.pact_masked_replay import masked_replay
    result = masked_replay(schedule(block("a", (LOW, 1, 2), (HIGH, 2, 1))), [2, 3])
    assert [r["formats"] for r in result["sharing"]["pinned"]["releases"]] == [{"a": LOW}, {"a": HIGH}]
    assert {bool(len(m.getLp().integrality_)) for m in engines} == {True, False}
    assert all(m.getOptionValue("threads") == (core.HighsStatus.kOk, 1) for m in engines)
    assert all(m.getModelStatus() == core.HighsModelStatus.kOptimal for m in engines)


def test_masked_replay_highs_single_thread_and_sparse(monkeypatch):
    """Four CPUs, under 1 GiB. Verify masked_replay uses single-thread HiGHS and sparse constraints."""
    from concurrent.futures import ThreadPoolExecutor
    import inspect
    import subprocess
    import sys
    from threading import Barrier, local
    from scipy.optimize import LinearConstraint, linprog
    from scipy.optimize._highspy import _core
    from scipy.sparse import issparse

    def _run_replay():
        result = masked_replay(schedule(block("a", (LOW, 1, 2), (HIGH, 2, 1))), [2, 3])
        assert [r["formats"] for r in result["sharing"]["pinned"]["releases"]] == [{"a": LOW}, {"a": HIGH}]

    code = inspect.getsource(_check_replay_highs_engines) + "\n_check_replay_highs_engines()"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=90)
    assert done.returncode == 0, done.stderr

    def after_two_thread(_):
        assert linprog([1.], options={"threads": 2}).success
        _run_replay()

    with ThreadPoolExecutor(1) as pool:
        list(pool.map(after_two_thread, [None]))

    init = LinearConstraint.__init__

    def sparse(self, A, *args, **kwargs):
        assert issparse(A), "a dense constraint changes the process warning filter"
        init(self, A, *args, **kwargs)

    start, worker, highs = Barrier(4, timeout=60), local(), _core._Highs

    def engine():
        if worker.first:
            worker.first = False
            start.wait()
        return highs()

    def run(_):
        worker.first = True
        start.wait()
        _run_replay()

    monkeypatch.setattr(LinearConstraint, "__init__", sparse)
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(run, range(4))) == [None] * 4
        monkeypatch.setattr(_core, "_Highs", engine)
        for _ in range(2):
            assert list(pool.map(run, range(4))) == [None] * 4
