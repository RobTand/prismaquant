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
from .kl_fisher import ROW_PROBE_LAYOUT
from .layer_major import probe_draws


_check = Contract()
_NUMERIC_KEYS = frozenset(("device_arch", "dtype_contract", "grouped_backend", "image_digest"))


@dataclass(frozen=True)
class SequenceShard:
    shard_index: int
    total_shards: int
    seq_indices: tuple[int, ...]
    token_count: int
    shard_digest: str
    draw_seed_binding: str


def _batch_counts(batches, weights):
    """Use largest remainders. Give each host at least one batch. Break ties by host index."""
    _check.require(1 <= len(weights) <= batches, "need at least one batch per host")
    _check.require(all((type(w) is int or type(w) is float and isfinite(w)) and w > 0 for w in weights),
                   "host weights must be finite and positive")
    weights = tuple(map(Fraction, weights))
    remaining, capacity = batches, sum(weights)
    for weight in sorted(weights):
        if remaining * weight >= capacity:
            break
        remaining -= 1
        capacity -= weight
    quotas = [max(1, remaining * w / capacity) for w in weights]
    counts = list(map(floor, quotas))
    order = sorted(range(len(weights)), key=lambda i: counts[i] - quotas[i])
    for index in order[:batches - sum(counts)]:
        counts[index] += 1
    return counts


@dataclass(frozen=True)
class SequenceGroupPlan:
    total_seqs: int
    seq_len: int
    vocab_size: int
    k_probes: int
    probe_seed: int
    trace_digest: str
    numeric_class: Mapping[str, str]
    batch_size: int
    weights: tuple[int | float, ...]
    shards: tuple[SequenceShard, ...] = field(init=False)

    def __post_init__(self):
        for name in ("total_seqs", "seq_len", "vocab_size", "k_probes", "batch_size"):
            _check.integer(getattr(self, name), where=name, minimum=1)
        _check.integer(self.probe_seed, where="probe_seed", minimum=0)
        _check.sha256(self.trace_digest, where="trace_digest")
        numeric = dict(_check.exact_mapping(self.numeric_class, keys=_NUMERIC_KEYS, where="numeric_class"))
        for key, value in numeric.items():
            _check.string(value, where=key)
        _check.sha256(numeric["image_digest"].removeprefix("sha256:"), where="image_digest")
        object.__setattr__(self, "numeric_class", MappingProxyType(numeric))
        _check.require(type(self.weights) is tuple, "weights must follow host order")
        counts = _batch_counts((self.total_seqs + self.batch_size - 1) // self.batch_size, self.weights)
        binding = codec.sha256(dict(layout=ROW_PROBE_LAYOUT, seed_base=self.probe_seed, k_probes=self.k_probes,
                                    token_scope="all", distribution="rademacher", temperature=1.0,
                                    shape=[self.total_seqs, self.seq_len, self.vocab_size], batch_size=self.batch_size,
                                    trace_digest=self.trace_digest, numeric_class=numeric))
        partition = codec.sha256([binding, counts])
        shards, start = [], 0
        for index, count in enumerate(counts):
            stop = min(start + count * self.batch_size, self.total_seqs)
            rows = tuple(range(start, stop))
            digest = codec.sha256([partition, index, rows])
            shards.append(SequenceShard(index, len(counts), rows, len(rows) * self.seq_len, digest, binding))
            start = stop
        _check.require(start == self.total_seqs and all(s.seq_indices for s in shards), "incomplete sequence plan")
        object.__setattr__(self, "shards", tuple(shards))

    @property
    def token_count(self):
        return self.total_seqs * self.seq_len

    def _require_shard(self, shard):
        i = _check.integer(shard.shard_index, where="shard_index", minimum=0, maximum=len(self.shards) - 1)
        if shard is self.shards[i]:
            return
        _check.require(type(shard.total_shards) is type(shard.token_count) is int
                       and all(type(row) is int for row in shard.seq_indices) and shard == self.shards[i],
                       "sequence shard differs from plan")

    def probe_draws(self, shard: SequenceShard, logits, *, local_row: int | None = None):
        """Give the first local row for a partial batch. Omit it only for a whole shard."""
        self._require_shard(shard)
        _check.require(logits.ndim == 3 and tuple(logits.shape[1:]) == (self.seq_len, self.vocab_size),
                       "wrong shard logits shape")
        if local_row is None:
            _check.require(logits.shape[0] == len(shard.seq_indices), "partial draw requires local_row")
            local_row = 0
        _check.integer(local_row, where="local_row", minimum=0, maximum=len(shard.seq_indices) - 1)
        _check.require(0 < logits.shape[0] <= len(shard.seq_indices) - local_row, "draw outside sequence shard")
        return probe_draws(logits, self.k_probes, self.probe_seed, shard.seq_indices[local_row], self.token_count)

    def sweep_work(self, layer_count: int, layer_starts: Sequence[int]):
        """Count sequence-layer visits for one wave per layer. Include the head in reverse.

        Compare one sequence partition of the union with one full draw per layer shard.
        Each start is the first scored layer of one such shard.
        """
        _check.integer(layer_count, where="layer_count", minimum=1)
        _check.require(layer_starts, "missing layer starts")
        for start in layer_starts:
            _check.integer(start, where="first layer", minimum=0, maximum=layer_count)
        first = min(layer_starts)
        # LayerMajor keeps inputs 1..L. At most two slots roll below the first scored layer.
        slots = min(layer_count, layer_count - first + 3)
        sizes = tuple(len(shard.seq_indices) for shard in self.shards)
        reverse = layer_count - first + 1
        layer_forward = layer_count * len(layer_starts)
        layer_reverse = sum(layer_count - start + 1 for start in layer_starts)
        return dict(monolithic_boundary_slots=self.total_seqs * slots,
                    boundary_slots=tuple(n * slots for n in sizes),
                    host_fractions=tuple(Fraction(n, self.total_seqs) for n in sizes),
                    forward_visits=tuple(n * layer_count for n in sizes),
                    reverse_visits=tuple(n * reverse for n in sizes),
                    forward_ratio=Fraction(layer_count, layer_forward),
                    reverse_ratio=Fraction(reverse, layer_reverse),
                    sweep_ratio=Fraction(layer_count + reverse, layer_forward + layer_reverse))


def plan_sequence_groups(total_seqs: int, hosts: int, *, seq_len: int, vocab_size: int, k_probes: int,
                         probe_seed: int, trace_digest: str, numeric_class: Mapping[str, str],
                         weights: Sequence[int | float] | None = None, batch_size: int = 1) -> SequenceGroupPlan:
    """Partition the pinned fit draw in host order. Only the final batch can be short."""
    _check.integer(total_seqs, where="total_seqs", minimum=1)
    _check.integer(hosts, where="hosts", minimum=1, maximum=total_seqs)
    weights = (1,) * hosts if weights is None else weights
    _check.require(isinstance(weights, Sequence) and len(weights) == hosts, "need one weight per host in host order")
    return SequenceGroupPlan(total_seqs, seq_len, vocab_size, k_probes, probe_seed, trace_digest,
                             numeric_class, batch_size, tuple(weights))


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
        _check.require(part.numeric_class == plan.numeric_class, "numeric_class mismatch")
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
