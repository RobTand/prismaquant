"""Split a Stage 1 fit draw across hosts. Reduce each layer roster separately.

Keep complete decoder batches together. The head still uses the original row
numbers and token count. Only complete per-sequence scores can enter the sum.
"""
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import floor, fsum, isfinite
from types import MappingProxyType

from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT as codec
from .pact_planning_contracts import NumericClass, layer_major_slot_count


_check = Contract()
from .sequence_group_plan import (  # noqa: F401 -- shared leaf module
    SequenceGroupPlan,
    SequenceShard,
    _DRAW_LAYOUT,
    _batch_counts,
    batch_row_ranges,
    mask_targets,
    plan_sequence_groups,
)














@dataclass(frozen=True)
class SequenceScore:
    """One token numerator, signed Fisher terms and complete measure_b2 contributions."""
    seq_index: int
    token_sum: float
    fisher_terms: tuple[float, ...]
    b2: Mapping[tuple[str, str], float]


@dataclass(frozen=True)
class SequenceGroupScores:
    shard: SequenceShard
    numeric_class: Mapping[str, str]
    trace_digest: str
    probe_seed: int
    rows: Iterable[SequenceScore]


@dataclass(frozen=True)
class ReducedScores:
    token_sum: float
    token_count: int
    fisher_terms: tuple[float, ...]
    b2: Mapping[tuple[str, str], float]

    @property
    def token_mean(self):
        return self.token_sum / self.token_count


def _ordered_rows(plan, partials):
    groups = {}
    for part in partials:
        plan._require_shard(part.shard)
        index = part.shard.shard_index
        _check.require(index not in groups, "duplicate sequence shard")
        _check.require(NumericClass.from_dict(part.numeric_class).to_dict() == plan.numeric_class, "numeric_class mismatch")
        _check.require(part.trace_digest == plan.trace_digest, "trace_digest mismatch")
        _check.require(type(part.probe_seed) is int and part.probe_seed == plan.probe_seed, "probe_seed mismatch")
        groups[index] = part.rows
    _check.require(len(groups) == len(plan.shards), "missing sequence shard")
    for shard in plan.shards:
        for index, row in zip(shard.seq_indices, groups[shard.shard_index], strict=True):
            _check.require(type(row.seq_index) is int and row.seq_index == index, "wrong sequence index or order")
            _check.require(type(row.fisher_terms) is tuple and len(row.fisher_terms) == plan.k_probes,
                           "wrong Fisher probe order or count")
            _check.require(all(type(x) in (int, float) and isfinite(x) for x in (row.token_sum, *row.fisher_terms)),
                           "invalid token or Fisher score")
            _check.require(isinstance(row.b2, Mapping) and row.b2, "missing unit/format scores")
            _check.require(all(type(x) in (int, float) and isfinite(x) and x >= 0 for x in row.b2.values()),
                           "invalid B2 score")
            yield row


def reduce_sequence_group_scores(plan: SequenceGroupPlan, partials: Iterable[SequenceGroupScores]) -> ReducedScores:
    """Add B2 in the same FP64 row order as measure_b2. Never average globally normalized B2."""
    return _reduce_rows(plan, _ordered_rows(plan, partials))


def _reduce_rows(plan, rows):
    tokens, probes, totals = [], [[] for _ in range(plan.k_probes)], {}
    for row in rows:
        if not totals:
            _check.require(all(type(k) is tuple and len(k) == 2 and all(type(s) is str and s.strip() for s in k)
                               for k in row.b2), "invalid unit/format keys")
            totals = dict.fromkeys(sorted(row.b2), 0.)
        _check.require(row.b2.keys() == totals.keys(), "different unit/format keys")
        tokens.append(row.token_sum)
        for terms, value in zip(probes, row.fisher_terms, strict=True):
            terms.append(value)
        for key, value in row.b2.items():
            totals[key] += value
    _check.require(all(map(isfinite, totals.values())), "B2 overflow")
    try:
        return ReducedScores(fsum(tokens), plan.token_count, tuple(map(fsum, probes)), totals)
    except OverflowError as exc:
        raise ValueError("token or Fisher score overflow") from exc


def verify_sequence_partition_equivalence(plan: SequenceGroupPlan, partials: Iterable[SequenceGroupScores],
                                          monolithic: SequenceGroupScores) -> ReducedScores:
    """Require an exact match to an independent full-draw record under the same protocol."""
    def checked_rows():
        reference = _ordered_rows(replace(plan, weights=(1,)), [monolithic])
        for row, expected in zip(_ordered_rows(plan, partials), reference, strict=True):
            _check.require(row == expected, "sequence scores differ from monolithic draw")
            yield row

    return _reduce_rows(plan, checked_rows())
