"""CPU only. One worker, one native thread and 4 GB. The largest draw has 11 x 3 x 7 logits."""
from dataclasses import replace
from fractions import Fraction
from itertools import permutations
from math import inf, nan
import subprocess
import sys

import pytest
import torch

from prismaquant.format_registry import get_format
from prismaquant.kl_fisher import fisher_probe_scalar
from prismaquant.pact_campaign_probe import measure_b2
from prismaquant.sequence_group_sharding import (
    SequenceGroupScores, SequenceScore, plan_sequence_groups, reduce_sequence_group_scores,
    verify_sequence_partition_equivalence,
)


NUMERIC = dict(device_arch="cpu", dtype_contract="fp64", grouped_backend="eager", image_digest="sha256:" + "a" * 64)
DRAW = dict(seq_len=3, vocab_size=7, k_probes=3, probe_seed=101, trace_digest="b" * 64, numeric_class=NUMERIC)
CELL = ("up", "INT8_W8A16")


def test_planning_and_head_sizing_need_only_the_standard_library():
    subprocess.run([sys.executable, "-S", "-c", f"""
import sys
from prismaquant.sequence_group_sharding import plan_sequence_groups
plan = plan_sequence_groups(4, 2, **{DRAW!r})
assert plan.sweep_work(40, [40])["boundary_slots"] == (6, 6)
assert plan.sweep_work(40, [21])["boundary_slots"] == (44, 44)
assert "prismaquant.kl_fisher" not in sys.modules
assert {{key.split(".")[0] for key in sys.modules}} <= sys.stdlib_module_names | {{"prismaquant", "__main__"}}
"""], check=True)


def test_digest_spelling_does_not_change_draw_or_worker_identity():
    plan = plan_sequence_groups(4, 2, **DRAW)
    alternate = NUMERIC | dict(image_digest="A" * 64)
    assert replace(plan, numeric_class=alternate) == plan
    left, right = _partials(plan)
    result = reduce_sequence_group_scores(plan, [left, replace(right, numeric_class=alternate)])
    assert result.token_sum == 3


def test_capacity_order_and_batch_boundaries():
    plan = plan_sequence_groups(12, 3, **DRAW, weights=[.5, 1, 1.5])
    assert [s.seq_indices for s in plan.shards] == [(0, 1), (2, 3, 4, 5), (6, 7, 8, 9, 10, 11)]
    assert [s.token_count for s in plan.shards] == [6, 12, 18]
    assert plan.shards == plan_sequence_groups(12, 3, **DRAW, weights=[1, 2, 3]).shards
    skew = plan_sequence_groups(5, 3, **DRAW, weights=[1000, 1, 1])
    assert [s.seq_indices for s in skew.shards] == [(0, 1, 2), (3,), (4,)]
    batched = plan_sequence_groups(7, 3, batch_size=2, **DRAW)
    assert [s.seq_indices for s in batched.shards] == [(0, 1, 2, 3), (4, 5), (6,)]
    work = batched.sweep_work(8, [5, 7])
    assert work["boundary_slots"] == (24, 12, 6) and work["monolithic_boundary_slots"] == 42
    assert work["host_fractions"] == (Fraction(4, 7), Fraction(2, 7), Fraction(1, 7))


def test_work_counts_include_the_head_and_each_layer_shards_reverse_extent():
    plan = plan_sequence_groups(12, 3, **DRAW)
    assert plan.sweep_work(9, [0, 3, 6]) == dict(
        boundary_slots=(36, 36, 36), monolithic_boundary_slots=108, host_fractions=(Fraction(1, 3),) * 3,
        forward_visits=(36, 36, 36), reverse_visits=(40, 40, 40),
        forward_ratio=Fraction(1, 3), reverse_ratio=Fraction(10, 21), sweep_ratio=Fraction(19, 48))
    for starts in ([], [-1], [10]):
        with pytest.raises(ValueError):
            plan.sweep_work(9, starts)


@pytest.mark.parametrize("invalid", [
    dict(total_seqs=0), dict(hosts=True), dict(hosts=0), dict(hosts=5), dict(batch_size=4),
    dict(weights=[1]), dict(weights={1, 2}), dict(weights=[0, 1]), dict(weights=[-1, 2]), dict(weights=[True, 1]),
    dict(weights=[nan, 1]), dict(weights=[1, inf]), dict(probe_seed=False), dict(seq_len=0),
    dict(vocab_size=0), dict(k_probes=0), dict(batch_size=0), dict(trace_digest="unbound"),
    dict(numeric_class={}), dict(numeric_class=NUMERIC | dict(image_digest="latest")),
])
def test_invalid_draw_or_capacity(invalid):
    with pytest.raises(ValueError):
        plan_sequence_groups(**(DRAW | dict(total_seqs=4, hosts=2) | invalid))


def test_draw_binding_covers_the_global_protocol_and_rejects_local_geometry():
    plan = plan_sequence_groups(4, 2, **DRAW)
    shard = plan.shards[1]
    assert shard.draw_seed_binding == plan_sequence_groups(4, 1, **DRAW).shards[0].draw_seed_binding
    for change in (dict(probe_seed=99), dict(seq_len=2), dict(vocab_size=9), dict(total_seqs=5),
                   dict(k_probes=2), dict(trace_digest="c" * 64), dict(batch_size=2),
                   dict(numeric_class=NUMERIC | dict(grouped_backend="other"))):
        other = replace(plan, **change).shards[1]
        assert shard.draw_seed_binding != other.draw_seed_binding
        with pytest.raises(ValueError, match="shard differs"):
            plan.probe_draws(other, torch.zeros(1, 3, 7))
    for shape, offset in [((3, 7), 0), ((1, 2, 7), 0), ((1, 3, 8), 0), ((2, 3, 7), 1), ((1, 3, 7), -1)]:
        with pytest.raises(ValueError):
            plan.probe_draws(shard, torch.zeros(shape), local_row=offset)


def test_head_uses_the_global_row_and_normalizer_for_a_single_local_row():
    plan = plan_sequence_groups(8, 2, **DRAW)
    logits = torch.zeros(8, 3, 7, requires_grad=True)
    scalar = fisher_probe_scalar(logits, seed=101, token_scope="all", distribution="rademacher",
                                 global_row_offset=0, token_count_override=24)
    full, = torch.autograd.grad(scalar, logits)
    with pytest.raises(ValueError, match="local_row"):
        plan.probe_draws(plan.shards[1], logits[7:])
    gradient = next(plan.probe_draws(plan.shards[1], logits[7:], local_row=3))
    assert torch.equal(gradient, full[7:]) and not torch.equal(gradient, full[3:4])


def test_mlp_shards_match_full_fisher_autograd_and_stage1_b2():
    generator = torch.Generator().manual_seed(601)

    def tensor(*shape):
        return torch.randint(-8, 9, shape, generator=generator).double() / 16

    x = tensor(11, 3, 4)
    weights = {"up": tensor(5, 4), "down": tensor(7, 5)}
    formats = ("INT8_W8A16", "FP8_E4M3", "BF16")
    renders = {(name, fmt): get_format(fmt).quantize_dequantize(w) for name, w in weights.items() for fmt in formats}

    def forward(inputs):
        up = torch.nn.functional.linear(inputs, weights["up"]).requires_grad_()
        return up, torch.nn.functional.linear(up.relu(), weights["down"])

    def windows(inputs, up, gradients):
        for i in range(len(inputs)):
            yield [((name,), rows[i].detach(), (weights[name],), grad[:, i])
                   for name, rows, grad in zip(weights, (inputs, up.relu()), gradients, strict=True)]

    def b2(batch):
        ids = torch.arange(len(batch) * 3).reshape(-1, 3)
        return measure_b2(ids, weights, renders, formats, {}, 3, windows=batch)[0]

    # Differentiate the scalar on the entire draw. This path never uses the plan's draw helper.
    up, logits = forward(x)
    scalars = [fisher_probe_scalar(logits, seed=seed, token_scope="all", distribution="rademacher",
                                   global_row_offset=0, token_count_override=33) for seed in range(101, 104)]
    reference = [torch.stack(group) for group in zip(*(
        torch.autograd.grad(s, (up, logits), retain_graph=True) for s in scalars), strict=True)]
    expected = b2(list(windows(x, up, reference)))
    assert all(expected[n, fmt] > 0 for n in weights for fmt in formats[:2])
    assert all(expected[n, "BF16"] == 0 for n in weights)

    def score(plan, shard):
        inputs = x[list(shard.seq_indices)]
        hidden, out = forward(inputs)
        draws = plan.probe_draws(shard, out)
        gradients = [torch.stack(group) for group in zip(*(
            torch.autograd.grad(out, (hidden, out), draw, retain_graph=True) for draw in draws), strict=True)]
        for grad, full in zip(gradients, reference, strict=True):
            assert torch.equal(grad, full[:, list(shard.seq_indices)])
        rows = []
        for i, window in enumerate(windows(inputs, hidden, gradients)):
            terms = (gradients[1][:, i] * out[i].detach()).sum((1, 2))
            rows.append(SequenceScore(shard.seq_indices[i], out[i].detach().square().sum().item(),
                                      tuple(terms.tolist()), b2([window])))
        return SequenceGroupScores(shard, NUMERIC, DRAW["trace_digest"], 101, rows)

    full = plan_sequence_groups(11, 1, **DRAW)
    baseline = score(full, full.shards[0])
    monolithic = reduce_sequence_group_scores(full, [baseline])
    for hosts, capacities in [(2, None), (3, None), (4, None), (4, [1, 4, 2, 1])]:
        plan = plan_sequence_groups(11, hosts, **DRAW, weights=capacities)
        parts = [score(plan, shard) for shard in plan.shards]
        result = verify_sequence_partition_equivalence(plan, reversed(parts), baseline)
        assert result == monolithic == reduce_sequence_group_scores(plan, parts)
        assert result.b2 == expected
        assert result.token_mean == logits.detach().square().sum().item() / 33


def _partials(plan):
    def row(i):
        value = [1e16, 1., -1e16, 2.][i]
        return SequenceScore(i, value, (value, -value, 1.), {CELL: abs(value) if i != 2 else 1.})
    return [SequenceGroupScores(shard, NUMERIC, DRAW["trace_digest"], 101, tuple(map(row, shard.seq_indices)))
            for shard in plan.shards]


def test_cancellation_and_all_arrival_orders_preserve_global_row_arithmetic():
    plan = plan_sequence_groups(4, 3, **DRAW)
    for parts in permutations(_partials(plan)):
        scores = reduce_sequence_group_scores(plan, parts)
        assert (scores.token_sum, scores.token_count, scores.token_mean) == (3., 12, .25)
        assert scores.fisher_terms == (3., -3., 4.)
        assert scores.b2 == {CELL: 10_000_000_000_000_002.}


def test_reject_missing_duplicate_and_reordered_sequences():
    plan = plan_sequence_groups(4, 2, **DRAW)
    left, right = _partials(plan)
    for parts in ([left], [right, right], [left, right, left], []):
        with pytest.raises(ValueError, match="sequence shard"):
            reduce_sequence_group_scores(plan, parts)
    for rows in (left.rows, right.rows[:1], right.rows * 2, right.rows[::-1], (right.rows[0],) * 2):
        with pytest.raises(ValueError):
            reduce_sequence_group_scores(plan, [left, replace(right, rows=rows)])
    for changes in (dict(shard_index=2), dict(shard_index=True), dict(total_shards=3), dict(token_count=12),
                    dict(seq_indices=(1, 2)), dict(seq_indices=(2, 2)), dict(seq_indices=(3, 2)),
                    dict(seq_indices=(2., 3)), dict(shard_digest="c" * 64), dict(draw_seed_binding="c" * 64)):
        with pytest.raises(ValueError, match="shard"):
            reduce_sequence_group_scores(plan, [left, replace(right, shard=replace(right.shard, **changes))])


def test_reject_mismatched_receipts_even_when_every_worker_agrees():
    plan = plan_sequence_groups(4, 2, **DRAW)
    left, right = _partials(plan)
    for change in (dict(numeric_class=NUMERIC | dict(device_arch="other")), dict(trace_digest="f" * 64),
                   dict(probe_seed=102), dict(probe_seed=101.)):
        with pytest.raises(ValueError, match=next(iter(change))):
            reduce_sequence_group_scores(plan, [left, replace(right, **change)])
        with pytest.raises(ValueError, match=next(iter(change))):
            reduce_sequence_group_scores(plan, [replace(left, **change), replace(right, **change)])


def test_reject_incomplete_or_invalid_scores_and_wrong_reference():
    plan = plan_sequence_groups(4, 2, **DRAW)
    left, right = _partials(plan)
    first, last = right.rows
    invalid = [dict(b2={}), dict(b2={("down", CELL[1]): 1.}), dict(b2={("up", "BF16"): 1.}),
               dict(b2={CELL: -1.}), dict(b2={CELL: {"b2_lower_bound": 1.}}),
               dict(fisher_terms=(1.,)), dict(fisher_terms={1., 2., 3.})]
    for bad in (nan, inf, -inf, True):
        invalid.extend([dict(b2={CELL: bad}), dict(token_sum=bad), dict(fisher_terms=(1., bad, 2.))])
    for change in invalid:
        with pytest.raises(ValueError):
            reduce_sequence_group_scores(plan, [left, replace(right, rows=(first, replace(last, **change)))])
    for bad_key in ("up", ("up", ""), ("up",), ("up", 1)):
        malformed = replace(left.rows[0], b2={bad_key: 1.})
        with pytest.raises(ValueError, match="invalid unit/format keys"):
            reduce_sequence_group_scores(plan, [replace(left, rows=(malformed, left.rows[1])), right])
    for high in (dict(b2={CELL: 1e308}), dict(token_sum=1e308), dict(fisher_terms=(1e308, 1., 0.))):
        with pytest.raises(ValueError, match="overflow"):
            reduce_sequence_group_scores(plan, [left, replace(right, rows=[replace(r, **high) for r in right.rows])])
    reference, = _partials(plan_sequence_groups(4, 1, **DRAW))
    swapped = replace(first, token_sum=last.token_sum), replace(last, token_sum=first.token_sum)
    with pytest.raises(ValueError, match="differ from monolithic"):
        verify_sequence_partition_equivalence(plan, [left, replace(right, rows=swapped)], reference)
