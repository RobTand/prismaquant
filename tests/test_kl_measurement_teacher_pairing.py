"""Teacher/student pairing guards in kl_measurement (audit M7 / M10).

M7: measure_assignment_kl must hard-fail when the teacher references were
built at a different KL scope than the one the measurement resolves to,
instead of silently broadcasting a [1,1,V] teacher against [1,T,V] student
log-probs.

M10: the lane-replay KL must pair each (possibly microbatch-regrouped)
teacher entry against exactly its own student rows; teacher group i must
never broadcast against student row i.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from prismaquant.build_rtn_cache import kl_divergence
from prismaquant.kl_measurement import (
    _replay_lane_kl_totals,
    measure_assignment_kl,
)
from prismaquant import kl_measurement as km
import math
from prismaquant.kl_measurement import _quantile, sequence_token_nll, summarize_per_sequence_kl


class _Output:
    def __init__(self, logits):
        self.logits = logits


class _KnownLogits(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.nn.Parameter(logits, requires_grad=False)

    def forward(self, input_ids):
        return _Output(self.logits[: input_ids.size(0)])


def test_measure_assignment_kl_rejects_scope_mismatched_refs(tmp_path, monkeypatch):
    monkeypatch.setenv("PRISMAQUANT_KL_CUDA_GRAPHS", "0")
    student_logits = torch.randn(1, 3, 5)
    teacher_logits = torch.randn(1, 3, 5)
    # Last-token references, as _end_kl-style callers build them...
    last_token_refs = [F.log_softmax(teacher_logits[:, -1:, :].float(), dim=-1)]
    calib_ids = torch.ones(1, 3, dtype=torch.long)
    model = _KnownLogits(student_logits)

    # ... meeting a full-sequence student must fail loudly, not broadcast
    # into mean_t KL(p_last || q_t) (audit M7 repro: 0.0043 -> 4.27 silent).
    with pytest.raises(RuntimeError, match="shape mismatch"):
        measure_assignment_kl(
            model,
            {},
            calib_ids,
            last_token_refs,
            work_root=tmp_path,
            kl_scope="full_sequence",
        )

    # The matched scope still measures fine on the exact same refs.
    value = measure_assignment_kl(
        model,
        {},
        calib_ids,
        last_token_refs,
        work_root=tmp_path,
        kl_scope="last_token",
    )
    expected = kl_divergence(
        student_logits[:, -1:, :], last_token_refs[0],
    ).item()
    assert value == pytest.approx(expected)


def _reference_lane_totals(stacked, teacher_rows):
    """Per-lane KL totals computed one (lane, row) pair at a time."""
    lanes, n_rows = stacked.size(0), stacked.size(1)
    totals = torch.zeros(lanes, dtype=torch.float64)
    for lane in range(lanes):
        for row in range(n_rows):
            student_lp = F.log_softmax(stacked[lane, row].double(), dim=-1)
            teacher_lp = teacher_rows[row].double()
            kl_per_pos = (
                teacher_lp.exp() * (teacher_lp - student_lp)
            ).sum(dim=-1)
            totals[lane] += kl_per_pos.mean()
    return totals


def test_replay_lane_kl_totals_microbatched_refs_match_mb1():
    torch.manual_seed(0)
    lanes, n_rows, seq, vocab = 2, 4, 3, 5
    stacked = torch.randn(lanes, n_rows, seq, vocab)
    teacher_rows = [
        F.log_softmax(torch.randn(seq, vocab), dim=-1) for _ in range(n_rows)
    ]
    refs_mb1 = [row.unsqueeze(0) for row in teacher_rows]           # 4 x [1,L,V]
    refs_mb2 = [
        torch.cat(refs_mb1[i : i + 2], dim=0) for i in range(0, n_rows, 2)
    ]                                                               # 2 x [2,L,V]

    totals_mb1 = _replay_lane_kl_totals(
        stacked, refs_mb1, full_sequence_kl=True,
    )
    totals_mb2 = _replay_lane_kl_totals(
        stacked, refs_mb2, full_sequence_kl=True,
    )
    reference = _reference_lane_totals(stacked, teacher_rows)

    assert torch.allclose(totals_mb1, totals_mb2, atol=1e-5)
    assert torch.allclose(totals_mb1, reference.float(), atol=1e-5)


def test_replay_lane_kl_totals_last_token_scope_slices_teacher():
    torch.manual_seed(1)
    lanes, n_rows, vocab = 2, 4, 5
    # Replay logits already sliced to the last position by the caller.
    stacked = torch.randn(lanes, n_rows, 1, vocab)
    full_teachers = [
        F.log_softmax(torch.randn(1, 3, vocab), dim=-1) for _ in range(n_rows)
    ]
    refs_mb2 = [
        torch.cat(full_teachers[i : i + 2], dim=0) for i in range(0, n_rows, 2)
    ]
    totals = _replay_lane_kl_totals(stacked, refs_mb2, full_sequence_kl=False)
    reference = _reference_lane_totals(
        stacked, [t[0, -1:, :] for t in full_teachers],
    )
    assert torch.allclose(totals, reference.float(), atol=1e-5)


def test_replay_lane_kl_totals_row_mismatch_raises():
    torch.manual_seed(2)
    stacked = torch.randn(2, 4, 3, 5)
    refs_short = [F.log_softmax(torch.randn(3, 3, 5), dim=-1)]       # 3 of 4 rows
    refs_long = [F.log_softmax(torch.randn(5, 3, 5), dim=-1)]        # 5 of 4 rows

    with pytest.raises(RuntimeError, match="does not cover"):
        _replay_lane_kl_totals(stacked, refs_short, full_sequence_kl=True)
    with pytest.raises(RuntimeError, match="row mismatch"):
        _replay_lane_kl_totals(stacked, refs_long, full_sequence_kl=True)

def test_measure_assignment_kl_return_per_sequence_is_free_and_exact(
    tmp_path, monkeypatch,
):
    """R9: the per-sequence values already existed; returning them changes
    nothing about the mean, and the NLL is the same one an extra forward would
    have produced."""
    monkeypatch.setenv("PRISMAQUANT_KL_CUDA_GRAPHS", "0")
    torch.manual_seed(3)
    n, seq, vocab = 3, 4, 7
    student_logits = torch.randn(n, seq, vocab)
    teacher_refs = [
        F.log_softmax(torch.randn(1, seq, vocab), dim=-1) for _ in range(n)
    ]
    calib_ids = torch.randint(0, vocab, (n, seq))
    model = _KnownLogits(student_logits)

    def _run(**kwargs):
        return measure_assignment_kl(
            model, {}, calib_ids, teacher_refs,
            work_root=tmp_path, kl_scope="full_sequence", **kwargs,
        )

    # _KnownLogits slices by batch size, so every row sees logits[:1].
    scalar = _run()
    mean, per_seq, stats = _run(return_per_sequence=True)

    assert mean == pytest.approx(scalar)
    assert len(per_seq) == n
    assert sum(per_seq) / n == pytest.approx(mean)
    for i, value in enumerate(per_seq):
        assert value == pytest.approx(
            kl_divergence(student_logits[:1], teacher_refs[i]).item())

    assert stats["mode"] == "hooks"
    assert stats["kl_scope"] == "full_sequence"
    assert stats["n_sequences"] == n
    assert len(stats["nll_per_sample"]) == n
    for i, nll in enumerate(stats["nll_per_sample"]):
        expected = F.cross_entropy(
            student_logits[0, :-1, :], calib_ids[i, 1:]).item()
        assert nll == pytest.approx(expected, rel=1e-5)


def test_measure_assignment_kl_last_token_scope_has_no_nll(tmp_path, monkeypatch):
    monkeypatch.setenv("PRISMAQUANT_KL_CUDA_GRAPHS", "0")
    torch.manual_seed(4)
    student_logits = torch.randn(1, 3, 5)
    refs = [F.log_softmax(torch.randn(1, 1, 5), dim=-1)]
    mean, per_seq, stats = measure_assignment_kl(
        model=_KnownLogits(student_logits),
        assignment={},
        calib_ids=torch.ones(1, 3, dtype=torch.long),
        ref_log_probs=refs,
        work_root=tmp_path,
        kl_scope="last_token",
        return_per_sequence=True,
    )
    assert len(per_seq) == 1 and mean == pytest.approx(per_seq[0])
    # No next-token label exists for the only emitted position.
    assert stats["nll_per_sample"] is None


def test_static_graph_inputs_clone_nested_tensors_without_gradients():
    from prismaquant.kl_measurement import _clone_static_tree

    original = torch.tensor([1.0, 2.0], requires_grad=True)
    copied = _clone_static_tree({"args": (original, [original]), "mode": "fixed"})
    assert isinstance(copied["args"], tuple)
    assert isinstance(copied["args"][1], list)
    assert copied["mode"] == "fixed"
    first, second = copied["args"][0], copied["args"][1][0]
    assert not first.requires_grad and not second.requires_grad
    assert len({original.data_ptr(), first.data_ptr(), second.data_ptr()}) == 3
    first.add_(10)
    assert original.tolist() == second.tolist() == [1.0, 2.0]
    assert first.tolist() == [11.0, 12.0]


# Lane replay keeps exact teacher pairing and per-row KL reductions (#1303).
def _raw(value):
    return value.detach().contiguous().reshape(-1).view(torch.uint8)


@pytest.mark.parametrize("full_sequence", [False, True])
@pytest.mark.parametrize("microbatch", [1, 2, 3])
def test_lane_consumer_routes_each_teacher_group_and_keeps_row_normalization(monkeypatch, full_sequence, microbatch):
    teacher_logits = (torch.arange(3 * 4 * 7).reshape(3, 4, 7) % 17 - 8).float() / 4
    teacher = torch.log_softmax(teacher_logits, -1)
    stacked = torch.stack([teacher_logits.flip(-1), teacher_logits * 2])
    refs = [teacher[i:i + microbatch] for i in range(0, 3, microbatch)]
    if not full_sequence:
        stacked = stacked[:, :, -1:, :]
    expected = torch.zeros(2)
    groups, calls = [], []
    offset = 0
    for ref in refs:
        if not full_sequence:
            ref = ref[:, -1:, :]
        lp = torch.log_softmax(stacked[:, offset:offset + len(ref)].float(), -1)
        old = (ref.exp().unsqueeze(0) * (ref.unsqueeze(0) - lp)).sum(-1)
        groups.append(old)
        expected += old.mean(dim=2).sum(dim=1)
        offset += len(ref)
    owner = km.forward_kl_per_token

    def record(student, teacher):
        got = owner(student, teacher)
        group = groups[len(calls)]
        assert got.dtype == group.dtype and got.shape == group.shape
        assert torch.equal(_raw(got), _raw(group))
        calls.append(None)
        return got

    monkeypatch.setattr(km, "forward_kl_per_token", record)
    actual = km._replay_lane_kl_totals(stacked, refs, full_sequence_kl=full_sequence)
    assert torch.equal(_raw(actual), _raw(expected))
    assert len(calls) == len(refs)


# R9: the per-sequence tail and the free rung-2 NLL term.
def test_sequence_token_nll_matches_cross_entropy():
    rng = torch.Generator().manual_seed(0)
    logits = torch.randn(1, 6, 11, generator=rng)
    ids = torch.randint(0, 11, (1, 6), generator=rng)

    expected = F.cross_entropy(
        logits[0, :-1, :].float(), ids[0, 1:], reduction="mean"
    ).item()

    assert sequence_token_nll(logits, ids) == pytest.approx(expected, rel=1e-6)


def test_sequence_token_nll_chunking_is_exact():
    rng = torch.Generator().manual_seed(1)
    logits = torch.randn(1, 17, 23, generator=rng)
    ids = torch.randint(0, 23, (1, 17), generator=rng)
    whole = sequence_token_nll(logits, ids, chunk=1024)
    for chunk in (1, 2, 5, 16):
        assert sequence_token_nll(logits, ids, chunk=chunk) == pytest.approx(
            whole, rel=1e-6)


def test_sequence_token_nll_is_none_without_a_next_token_label():
    # The last-token KL scope emits only position T-1, whose label lies outside
    # the calibration window: there is nothing to score, so report None.
    rng = torch.Generator().manual_seed(1)
    logits = torch.randn(1, 1, 7, generator=rng)
    ids = torch.randint(0, 7, (1, 8), generator=rng)
    assert sequence_token_nll(logits, ids) is None
    # Batched student logits are not the per-sequence contract.
    assert sequence_token_nll(torch.randn(2, 4, 7, generator=rng), torch.zeros(2, 4).long()) is None


def test_quantile_matches_torch():
    values = [0.4, 0.1, 0.9, 0.2, 0.7]
    tensor = torch.tensor(values, dtype=torch.float64)
    quantiles = torch.tensor([0.5, 0.95, 0.99, 1.0, 0.0], dtype=tensor.dtype)
    for q, expected in zip(quantiles.tolist(), tensor.quantile(quantiles).tolist(), strict=True):
        assert _quantile(values, q) == pytest.approx(expected, rel=1e-12)
    assert _quantile([0.3], 0.99) == 0.3


def test_summarize_per_sequence_kl_uses_gold_lane_key_names():
    summary = summarize_per_sequence_kl([0.1, 0.2, 0.3, 1.0])
    assert set(summary) >= {
        "kl_per_sample", "kl_p95", "kl_p99", "kl_max", "kl_tail_domain"}
    assert summary["kl_max"] == 1.0
    # Honest about the sample unit: these are per-SEQUENCE means, not positions.
    assert summary["kl_tail_domain"] == "sequence"
    assert "nll_mean" not in summary


def test_summarize_per_sequence_kl_drops_non_finite_nll():
    summary = summarize_per_sequence_kl(
        [0.1, 0.2], nll_values=[2.0, float("nan"), 4.0, None])
    assert summary["nll_per_sample"] == [2.0, 4.0]
    assert summary["nll_mean"] == pytest.approx(3.0)
    assert math.isfinite(summary["nll_p99"])


def test_summarize_per_sequence_kl_refuses_empty():
    with pytest.raises(ValueError):
        summarize_per_sequence_kl([])
