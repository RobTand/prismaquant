"""Exact PACT selection over a bound physical schedule and integer prices."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from functools import cached_property
from itertools import product
from math import lcm
from operator import add, sub
from types import MappingProxyType
from typing import Literal, NamedTuple

from . import pact_solve_rs
from .rank_placement import device_placement_bytes

Assignment = tuple[tuple[str, str], ...]
RankBytes = tuple[int, ...]
LaunchClass = tuple[str, str]
Identity = tuple[str, int | None, str]
Price = tuple[int, RankBytes]
Number = int | str | Decimal | Fraction | float
Status = Literal["complete", "infeasible", "coverage_error", "search_limit"]


def exact_column(values: Iterable[Number], *, weights: Iterable[Fraction] = ()) -> tuple[tuple[int, ...], int]:
    """Return integer ticks and ticks per unit. Include cap tokens in the same column.

    Decimal strings retain their decimal value. Python floats retain their binary64 value.
    Decimal magnitudes use adjusted exponents from -18 to 18 and at most 1,074 fractional places.
    The scale also makes each weighted tick contribution integral.
    """
    def rational(value):
        if isinstance(value, bool):
            raise ValueError("a boolean has no price")
        try:
            if isinstance(value, Decimal) or isinstance(value, str) and "/" not in value:
                value = Decimal(value)
                if not value.is_finite() or abs(value.adjusted()) > 18 or value.as_tuple().exponent < -1074:
                    raise ValueError("decimal price exceeds the supported exponent range")
            return Fraction(value)
        except (ArithmeticError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid finite price {value!r}") from exc

    numbers = tuple(map(rational, values))
    scale = lcm(*(v.denominator for v in numbers)) * lcm(*(rational(w).denominator for w in weights))
    return tuple(v.numerator * (scale // v.denominator) for v in numbers), scale


class CoverageError(ValueError):
    """A bound plan or assignment lacks an unambiguous price."""


def _require_coverage(condition, message):
    if not condition:
        raise CoverageError(message)


def _check_integer_price(value, where, *, minimum=None):
    _require_coverage(type(value) is int and (minimum is None or value >= minimum), f"invalid integer at {where}")


def _vector(values, length, where, *, minimum=None):
    _require_coverage(isinstance(values, tuple) and len(values) == length, f"wrong vector width at {where}")
    for value in values:
        _check_integer_price(value, where, minimum=minimum)


def _name(value):
    return isinstance(value, str) and bool(value)


def _named_pair(value):
    return isinstance(value, tuple) and len(value) == 2 and all(map(_name, value))


def _add_columns(a, b):
    return tuple(map(add, a, b))


def _subtract_columns(a, b):
    return tuple(map(sub, a, b))


def _families(ids):
    return frozenset(identity for identity in ids if identity[0] == "family")


@dataclass(frozen=True)
class EdgeFactor:
    """One directed edge in phase trace order. Integers name blocks, strings name stock events.

    A pooled equivalent_zero row covers all reachable pairs. Multiplicity counts traversals.
    """
    phase: int
    edge_id: str
    left: int | str
    right: int | str
    ticks: Mapping[tuple[LaunchClass, LaunchClass], int]
    equivalent_zero: bool = False
    multiplicity: int = 1

    def __post_init__(self):
        object.__setattr__(self, "ticks", MappingProxyType(dict(self.ticks)))


@dataclass(frozen=True)
class PlacementRule:
    """Fixed step bytes exclude the graph pool. Overlap belongs to the two charged rank peaks."""
    fixed: RankBytes
    charge_activation: bool = True
    non_step_peak: RankBytes | None = None
    pool_gross: RankBytes | None = None
    scratch_overlap: RankBytes | None = None
    activation_overlap: RankBytes | None = None

    @cached_property
    def pool_net(self) -> RankBytes:
        zero = (0,) * len(self.fixed)
        return _subtract_columns(_subtract_columns(self.pool_gross or zero, self.scratch_overlap or zero), self.activation_overlap or zero)

    def compose(self, resident, scratch, activation) -> RankBytes:
        return tuple(device_placement_bytes(
            size, scratch[r], activation[r], fixed_device_bytes=self.fixed[r] + self.pool_net[r],
            non_step_transient_peak_bytes=None if self.non_step_peak is None else self.non_step_peak[r],
            charge_activation=self.charge_activation) for r, size in enumerate(resident))


@dataclass(frozen=True)
class PricedBlockOption:
    assignment: Assignment
    loss: int
    wire: int
    resident: RankBytes
    scratch_peak: RankBytes
    activation_peak: RankBytes
    needs: frozenset[Identity]
    block_ticks: tuple[int, ...]
    entry: tuple[LaunchClass, ...]
    exit: tuple[LaunchClass, ...]


@dataclass(frozen=True)
class PricedExecutionPlan:
    blocks: tuple[tuple[PricedBlockOption, ...], ...]
    edges: tuple[EdgeFactor, ...]
    fixed_ids: frozenset[Identity]
    first_use: Mapping[Identity, Price]
    checkpoint_ticks: Mapping[frozenset[Identity], tuple[int, ...]]
    fixed_wire: int
    fixed_resident: RankBytes
    placement: PlacementRule
    phase_weights: tuple[Fraction, ...]
    scope_digest: str
    tuple_extensions: int = 0  # Work already spent constructing the bound block menus.

    def __post_init__(self):
        for field in ("first_use", "checkpoint_ticks"):
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))

    @cached_property
    def _index(self):
        return _Index(self)


@dataclass(frozen=True)
class Caps:
    wire: int
    resident: RankBytes | None
    placement: RankBytes | None
    latency: int

    def gaps(self, totals):
        """Signed excess on wire, latency, and the tighter original cap on each charged rank."""
        ranks = [_subtract_columns(used, cap) for used, cap in ((totals.resident_by_rank, self.resident),
                                                                (totals.placement_by_rank, self.placement))
                 if cap is not None]
        return (totals.wire - self.wire, totals.workload_ticks - self.latency, *map(max, zip(*ranks)))

    def admits(self, totals):
        return max(self.gaps(totals)) <= 0


@dataclass(frozen=True)
class PactV2Problem:
    plan: PricedExecutionPlan
    caps: Caps
    loss_scale: int
    ticks_per_ms: int


@dataclass(frozen=True)
class Limits:
    max_states: int = 100_000
    max_transitions: int = 8_000_000
    use_lagrangian: bool = True
    max_dominance_checks: int = 8_000_000


@dataclass(frozen=True)
class PriceBreakdown:
    fixed_wire: int
    fixed_resident: RankBytes
    first_use: Mapping[Identity, Price]
    blocks: tuple[PricedBlockOption, ...]
    # Physical row, executed pair, signed ticks including multiplicity.
    edges: tuple[tuple[EdgeFactor, tuple[LaunchClass, LaunchClass], int], ...]
    checkpoint_ticks: tuple[int, ...]
    placement: PlacementRule
    phase_weights: tuple[Fraction, ...]


@dataclass(frozen=True)
class SignedTotals:
    loss: int
    wire: int
    resident_by_rank: RankBytes
    scratch_peak: RankBytes
    activation_peak: RankBytes
    placement_by_rank: RankBytes
    phase_ticks: tuple[int, ...]
    workload_ticks: int
    identities: frozenset[Identity]
    breakdown: PriceBreakdown

    @property
    def vector(self):
        return (self.loss, self.wire, self.workload_ticks, *self.resident_by_rank, *self.placement_by_rank)


@dataclass(frozen=True)
class FrontierPoint:
    assignment: Assignment
    totals: SignedTotals


@dataclass(frozen=True)
class SolveResult:
    status: Status
    complete: bool
    points: tuple[FrontierPoint, ...]
    transitions: int
    peak_states: int
    tuple_extensions: int
    coverage_transitions: int
    first_refusal: str | None
    pruned_by_bound: int
    dominance_checks: int
    solver_binary_sha256: str | None = None


def select_latency_aware_frontier_point(
    skyline: SolveResult, *, max_loss_rel: Number,
) -> tuple[int, int]:
    """Return indices for the fastest point within the loss budget and the pure-loss optimum.

    The input must be a completed exact frontier under the original caps.
    The relative budget uses the magnitude of the optimum loss, including for signed loss.
    """
    (ticks,), scale = exact_column((max_loss_rel,))
    if ticks < 0:
        raise ValueError("max_loss_rel must be nonnegative")
    if not skyline.complete or not skyline.points:
        raise ValueError("latency-aware selection requires a complete, feasible skyline")
    points = skyline.points
    optimum = min(range(len(points)), key=lambda i: (points[i].totals.vector, points[i].assignment))
    base = points[optimum].totals.loss
    eligible = (i for i, point in enumerate(points) if (point.totals.loss - base) * scale <= abs(base) * ticks)
    selected = min(eligible, key=lambda i: (points[i].totals.workload_ticks, points[i].totals.vector, points[i].assignment))
    return selected, optimum


@dataclass(frozen=True)
class BalancedSelectionPolicy:
    loss_weight: Number = 1
    latency_weight: Number = 1
    max_loss_rel: Number | None = None
    max_latency_rel: Number | None = None

    def __post_init__(self):
        (loss, latency), _ = exact_column((self.loss_weight, self.latency_weight))
        if min(loss, latency) <= 0:
            raise ValueError("balanced selection requires positive weights")
        total = loss + latency
        object.__setattr__(self, "loss_weight", Fraction(loss, total))
        object.__setattr__(self, "latency_weight", Fraction(latency, total))
        for name in ("max_loss_rel", "max_latency_rel"):
            value = getattr(self, name)
            if value is not None:
                (ticks,), scale = exact_column((value,))
                if ticks < 0:
                    raise ValueError(f"{name} must be nonnegative")
                object.__setattr__(self, name, Fraction(ticks, scale))


@dataclass(frozen=True)
class BalancedSelection:
    selected_index: int
    pure_loss_index: int
    pure_latency_index: int
    score: Fraction
    norm_loss: Fraction
    norm_latency: Fraction
    loss_weight: Fraction
    latency_weight: Fraction
    eligible_count: int


def select_balanced_workload_point(
    skyline: SolveResult, *, loss_weight: Number = 1, latency_weight: Number = 1,
    max_loss_rel: Number | None = None, max_latency_rel: Number | None = None,
) -> BalancedSelection:
    """Select one point using exact loss and latency ranges from the full frontier."""
    points = skyline.points
    if not skyline.complete or not points:
        raise ValueError("balanced selection requires a complete, feasible skyline")
    policy = BalancedSelectionPolicy(loss_weight, latency_weight, max_loss_rel, max_latency_rel)
    indices = range(len(points))

    def order(i):
        return points[i].totals.vector, points[i].assignment

    pure_loss = min(indices, key=order)
    fastest = min(indices, key=lambda i: (points[i].totals.workload_ticks, order(i)))
    base_loss, base_lat = points[pure_loss].totals.loss, points[fastest].totals.workload_ticks
    loss_range = max(p.totals.loss for p in points) - base_loss
    lat_range = max(p.totals.workload_ticks for p in points) - base_lat
    loss_limit = None if policy.max_loss_rel is None else abs(base_loss) * policy.max_loss_rel
    lat_limit = None if policy.max_latency_rel is None else abs(base_lat) * policy.max_latency_rel
    best = None
    count = 0
    for i, point in enumerate(points):
        loss = point.totals.loss - base_loss
        latency = point.totals.workload_ticks - base_lat
        if (loss_limit is not None and loss > loss_limit) or (lat_limit is not None and latency > lat_limit):
            continue
        count += 1
        norm_loss = Fraction(loss, loss_range) if loss_range else Fraction(0)
        norm_lat = Fraction(latency, lat_range) if lat_range else Fraction(0)
        score = policy.loss_weight * norm_loss + policy.latency_weight * norm_lat
        key = score, order(i)
        if best is None or key < best:
            best = key
            selected, selected_loss, selected_lat = i, norm_loss, norm_lat
    if best is None:
        raise ValueError("no frontier point satisfies the balanced selection caps")
    return BalancedSelection(selected, pure_loss, fastest, best[0], selected_loss, selected_lat,
                             policy.loss_weight, policy.latency_weight, count)


def _check_ids(plan, ids):
    _require_coverage(isinstance(ids, frozenset) and ids <= plan.first_use.keys(), f"unpriced identity in {ids!r}")


def _check_assignment(assignment):
    _require_coverage(isinstance(assignment, tuple) and all(map(_named_pair, assignment)), "invalid expanded assignment")
    names = tuple(name for name, _ in assignment)
    _require_coverage(names == tuple(sorted(set(names))), "duplicate or unsorted member in assignment")
    return names


class _Index:
    """Validate the binding once. Index whole options by their expanded logical assignments."""

    def __init__(self, plan):
        ranks = len(plan.fixed_resident)
        phases = len(plan.phase_weights)
        _require_coverage(ranks and phases and _name(plan.scope_digest), "missing ranks, phases or scope")
        _require_coverage(isinstance(plan.phase_weights, tuple) and
                 all(isinstance(w, Fraction) and w > 0 for w in plan.phase_weights), "invalid active phase weight")
        _check_integer_price(plan.tuple_extensions, "tuple extensions", minimum=0)
        _check_integer_price(plan.fixed_wire, "fixed wire", minimum=0)
        _vector(plan.fixed_resident, ranks, "fixed resident", minimum=0)
        backing = defaultdict(set)
        for identity, price in plan.first_use.items():
            _require_coverage(isinstance(identity, tuple) and len(identity) == 3, f"invalid identity {identity!r}")
            kind, rank, name = identity
            _require_coverage(_name(kind) and _name(name) and (rank is None or type(rank) is int and 0 <= rank < ranks),
                     f"invalid identity {identity!r}")
            _require_coverage(isinstance(price, tuple) and len(price) == 2, f"invalid first_use at {identity!r}")
            wire, resident = price
            _check_integer_price(wire, f"first_use wire {identity!r}", minimum=0)
            _vector(resident, ranks, f"first_use resident {identity!r}", minimum=0)
            if kind != "family" and rank is None:
                _require_coverage(not any(resident), f"resident backing lacks an owning rank at {identity!r}")
            if kind == "family":
                _require_coverage(rank is None, f"a family cannot own a rank: {identity!r}")
            else:
                _require_coverage(not any(v for r, v in enumerate(resident) if rank is not None and r != rank),
                         f"first_use outside owning rank at {identity!r}")
                owners = backing[name]
                _require_coverage(rank not in owners and (not owners or rank is not None and None not in owners),
                                  f"duplicate or conflicting backing {(rank, name)!r}")
                owners.add(rank)
        _check_ids(plan, plan.fixed_ids)
        self.menus = []
        self.names = []
        owned = set()
        _require_coverage(isinstance(plan.blocks, tuple), "blocks must follow a fixed physical order")
        for i, menu in enumerate(plan.blocks):
            _require_coverage(isinstance(menu, tuple) and menu, f"empty or invalid block {i}")
            options = {}
            names = _check_assignment(menu[0].assignment)
            _require_coverage(names and owned.isdisjoint(names), f"overlapping or empty member ownership at block {i}")
            owned.update(names)
            for option in menu:
                _require_coverage(_check_assignment(option.assignment) == names and option.assignment not in options,
                         f"duplicate or inconsistent binding at block {i}")
                options[option.assignment] = option
                _check_integer_price(option.loss, "block loss")
                _check_integer_price(option.wire, "block wire")
                _vector(option.resident, ranks, "block resident")
                _vector(option.scratch_peak, ranks, "scratch peak", minimum=0)
                _vector(option.activation_peak, ranks, "activation peak", minimum=0)
                self.check_ticks(plan, option.block_ticks, f"block {i}")
                _check_ids(plan, option.needs)
                for classes in (option.entry, option.exit):
                    _require_coverage(isinstance(classes, tuple) and len(classes) == phases and all(map(_named_pair, classes)),
                             f"missing launch class at block {i}")
            self.menus.append(options)
            self.names.append(names)
        self.members = owned
        for families, ticks in plan.checkpoint_ticks.items():
            _check_ids(plan, families)
            _require_coverage(families == _families(families), "checkpoint must name only active families")
            self.check_ticks(plan, ticks, "checkpoint")
        self.edge_range = self.check_edges(plan)
        self.check_placement(plan, ranks)

    @staticmethod
    def check_ticks(plan, ticks, where):
        _vector(ticks, len(plan.phase_weights), where)
        _require_coverage(all(t % w.denominator == 0 for t, w in zip(ticks, plan.phase_weights)),
                 f"tick scale loses a weighted contribution at {where}")

    @staticmethod
    def check_edges(plan):
        n = len(plan.blocks)
        paths = [[] for _ in plan.phase_weights]
        ranges = {}
        _require_coverage(isinstance(plan.edges, tuple), "edges must follow a fixed physical trace")
        for edge in plan.edges:
            p = edge.phase
            _check_integer_price(p, "edge phase", minimum=0)
            _require_coverage(p < len(paths) and _name(edge.edge_id), "invalid edge binding")
            key = p, edge.edge_id
            _require_coverage(key not in ranges, f"duplicate edge {key!r}")
            _check_integer_price(edge.multiplicity, "edge multiplicity", minimum=1)
            _require_coverage(type(edge.equivalent_zero) is bool, f"invalid edge decision at {key!r}")
            for end in (edge.left, edge.right):
                _require_coverage(_name(end) or type(end) is int and 0 <= end < n, f"invalid endpoint at {key!r}")
            path = paths[p]
            if not path:
                path.append(edge.left)
            _require_coverage(path[-1] == edge.left, f"missing physical edge before {key!r}")
            path.append(edge.right)
            for pair, ticks in edge.ticks.items():
                _require_coverage(isinstance(pair, tuple) and len(pair) == 2 and all(map(_named_pair, pair)),
                         f"invalid executed pair at {key!r}")
                _check_integer_price(ticks, f"edge {key!r}")
                _require_coverage(ticks * edge.multiplicity % plan.phase_weights[p].denominator == 0,
                         f"tick scale loses a weighted edge at {key!r}")
            if edge.equivalent_zero:
                _require_coverage(not any(edge.ticks.values()), f"conflicting equivalent_zero at {key!r}")
                ranges[key] = (0, 0)
                continue
            left = ({o.exit[p] for o in plan.blocks[edge.left]} if type(edge.left) is int
                    else {("stock", edge.left)})
            right = ({o.entry[p] for o in plan.blocks[edge.right]} if type(edge.right) is int
                     else {("stock", edge.right)})
            try:
                values = [edge.ticks[pair] * edge.multiplicity for pair in product(sorted(left), sorted(right))]
                ranges[key] = min(values), max(values)
            except KeyError as exc:
                raise CoverageError(f"missing directed price at {key!r} for {exc}") from None
        for p, path in enumerate(paths):
            if path or n > 1:
                _require_coverage([end for end in path if type(end) is int] == list(range(n)),
                         f"missing or unaligned physical schedule in phase {p}")
        return ranges

    @staticmethod
    def check_placement(plan, ranks):
        rule = plan.placement
        _require_coverage(type(rule.charge_activation) is bool, "invalid activation charge boundary")
        _vector(rule.fixed, ranks, "placement fixed", minimum=0)
        for value in (rule.non_step_peak, rule.pool_gross, rule.scratch_overlap, rule.activation_overlap):
            if value is not None:
                _vector(value, ranks, "placement boundary", minimum=0)
        _require_coverage(min(rule.pool_net) >= 0, "peak overlap exceeds gross pool bytes")
        for field, overlap in (("scratch_peak", rule.scratch_overlap), ("activation_peak", rule.activation_overlap)):
            if overlap is None:
                continue
            _require_coverage(field != "activation_peak" or rule.charge_activation or not any(overlap),
                     "pool overlap names uncharged activation")
            for r, size in enumerate(overlap):
                guaranteed = max((min(getattr(o, field)[r] for o in menu) for menu in plan.blocks), default=0)
                _require_coverage(size <= guaranteed, f"pool overlap exceeds owned {field} on rank {r}")

    def select(self, assignment):
        _check_assignment(assignment)
        selected = dict(assignment)
        _require_coverage(selected.keys() == self.members, "assignment does not cover the bound members")
        try:
            return tuple(menu[tuple((k, selected[k]) for k in names)] for menu, names in zip(self.menus, self.names))
        except KeyError as exc:
            raise CoverageError(f"missing whole-block binding {exc}") from None


def _weighted(plan, ticks):
    return sum(t // w.denominator * w.numerator for t, w in zip(ticks, plan.phase_weights))


def price_assignment(plan: PricedExecutionPlan, assignment: Assignment) -> SignedTotals:
    """Walk the original rows and physical edges. Charge each backing once across all phases."""
    blocks = plan._index.select(assignment)
    ids = plan.fixed_ids.union(*(o.needs for o in blocks))
    ordered_ids = sorted(ids, key=lambda k: (k[0], -1 if k[1] is None else k[1], k[2]))
    prices = {identity: plan.first_use[identity] for identity in ordered_ids}
    families = _families(ids)
    if families not in plan.checkpoint_ticks:
        raise CoverageError(f"missing checkpoint price for {families!r}")
    checkpoint = plan.checkpoint_ticks[families]
    phase = [c + sum(o.block_ticks[p] for o in blocks) for p, c in enumerate(checkpoint)]
    edges = []
    for edge in plan.edges:
        p = edge.phase
        left = blocks[edge.left].exit[p] if type(edge.left) is int else ("stock", edge.left)
        right = blocks[edge.right].entry[p] if type(edge.right) is int else ("stock", edge.right)
        ticks = 0 if edge.equivalent_zero else edge.multiplicity * edge.ticks[left, right]
        edges.append((edge, (left, right), ticks))
        phase[p] += ticks
    wire = plan.fixed_wire + sum(o.wire for o in blocks) + sum(w for w, _ in prices.values())
    ranks = range(len(plan.fixed_resident))
    resident = tuple(plan.fixed_resident[r] + sum(o.resident[r] for o in blocks)
                     + sum(v[r] for _, v in prices.values()) for r in ranks)
    scratch = tuple(max((o.scratch_peak[r] for o in blocks), default=0) for r in ranks)
    activation = tuple(max((o.activation_peak[r] for o in blocks), default=0) for r in ranks)
    return SignedTotals(sum(o.loss for o in blocks), wire, resident, scratch, activation,
                        plan.placement.compose(resident, scratch, activation), tuple(phase), _weighted(plan, phase), ids,
                        PriceBreakdown(plan.fixed_wire, plan.fixed_resident, MappingProxyType(prices), blocks, tuple(edges),
                                       checkpoint, plan.placement, plan.phase_weights))


class _SearchLimit(Exception):
    pass


class _Budget:
    def __init__(self, limits, spent):
        self.limits = limits
        self.tuples = spent
        self.transitions = self.coverage = self.peak = self.pruned = self.comparisons = 0

    def extend(self, block, *, coverage=False):
        if self.tuples + self.transitions + self.coverage >= self.limits.max_transitions:
            raise _SearchLimit(f"max_transitions at block {block}")
        if coverage:
            self.coverage += 1
        else:
            self.transitions += 1

    def compare(self, block):
        if self.comparisons >= self.limits.max_dominance_checks:
            raise _SearchLimit(f"max_dominance_checks at block {block}")
        self.comparisons += 1

    def retained(self, size, block):
        self.peak = max(self.peak, size)
        if size > self.limits.max_states:
            raise _SearchLimit(f"max_states at block {block}")

    def result(self, status, points=(), refusal=None):
        return SolveResult(status, status in ("complete", "infeasible"), points, self.transitions,
                           self.peak, self.tuples, self.coverage, refusal, self.pruned, self.comparisons)


def _reachable_checkpoints(plan, budget):
    """Check every reachable C before cap pruning. Mandatory families need no subset search."""
    menus = [{_families(o.needs) for o in menu} for menu in plan.blocks]
    mandatory = _families(plan.fixed_ids).union(*(frozenset.intersection(*m) for m in menus))
    sets = {mandatory}
    for i, menu in enumerate(menus):
        choices = {ids - mandatory for ids in menu}
        if choices == {frozenset()}:
            continue
        after = set()
        # Refusal counters must replay across Python hash seeds too.
        for prior, choice in product(sorted(sets, key=sorted), sorted(choices, key=sorted)):
            budget.extend(i, coverage=True)
            after.add(prior | choice)
            budget.retained(len(after), i)
        sets = after
    missing = sets - plan.checkpoint_ticks.keys()
    if missing:
        raise CoverageError(f"missing checkpoint price for {min(sorted(s) for s in missing)!r}")
    return sets


class _Projection:
    """Run-collapsed mixed-radix digits follow logical name order. A common suffix adds the same integer."""
    def __init__(self, plan):
        units = [
            (name, block_idx, pos)
            for block_idx, menu in enumerate(plan.blocks)
            for pos, (name, _) in enumerate(menu[0].assignment)
        ]
        units.sort()
        spans = []
        start, total = 0, len(units)
        while start < total:
            block_idx = units[start][1]
            p_start = units[start][2]
            end = start + 1
            while end < total and units[end][1] == block_idx:
                end += 1
            spans.append((block_idx, p_start, units[end - 1][2] + 1))
            start = end

        codes = [[0] * len(menu) for menu in plan.blocks]
        runs = []
        stride = 1
        for block_idx, p_start, p_end in reversed(spans):
            menu = plan.blocks[block_idx]
            whole = p_start == 0 and p_end == len(menu[0].assignment)
            slices = [o.assignment if whole else o.assignment[p_start:p_end] for o in menu]
            order = sorted(range(len(menu)), key=slices.__getitem__)
            choices = []
            ranks = [0] * len(menu)
            for opt_idx in order:
                value = slices[opt_idx]
                if not choices or value != choices[-1]:
                    choices.append(value)
                ranks[opt_idx] = len(choices) - 1
            choices = tuple(choices)
            radix = len(choices)
            runs.append(choices)
            if radix > 1:
                block_codes = codes[block_idx]
                for opt_idx, rank in enumerate(ranks):
                    if rank:
                        block_codes[opt_idx] += rank * stride
                stride *= radix
        self.runs = tuple(runs)
        self.option_codes = tuple(map(tuple, codes))

    def decode(self, code):
        if code < 0:
            raise ValueError(f"negative assignment code {code}")
        parts = []
        for choices in self.runs:
            radix = len(choices)
            if radix == 1:
                parts.append(choices[0])
            else:
                code, digit = divmod(code, radix)
                parts.append(choices[digit])
        if code:
            raise ValueError(f"invalid assignment code remainder {code}")
        return tuple(pair for part in reversed(parts) for pair in part)


def _minima(vectors):
    return tuple(map(min, zip(*vectors)))


def _first_use(plan, identities):
    charge = (0, *(0 for _ in plan.fixed_resident))
    for identity in identities:
        wire, resident = plan.first_use[identity]
        charge = _add_columns(charge, (wire, *resident))
    return charge


class _Option(NamedTuple):
    raw: PricedBlockOption
    sums: tuple[int, ...]  # loss, wire, workload, resident by rank
    phases: tuple[int, ...]
    needs: frozenset[Identity]
    peaks: RankBytes  # scratch ranks followed by activation ranks
    exits: tuple[LaunchClass, ...]  # Only values the next boundary reads.
    code: int


class _Label(NamedTuple):
    sums: tuple[int, ...]
    code: int
    peaks: RankBytes
    phases: tuple[int, ...]


class _Fold:
    """Move each factor's reachable minima into one offset, including terminal factors."""

    def __init__(self, plan, checkpoints):
        self.plan = plan
        self.projection = _Projection(plan)
        self.n = len(plan.blocks)
        self.zero = (0,) * len(plan.phase_weights)
        phase_floor = _minima(plan.checkpoint_ticks[s] for s in checkpoints)
        self.checkpoint = {s: _subtract_columns(plan.checkpoint_ticks[s], phase_floor) for s in checkpoints}
        read_exits = [[] for _ in range(self.n + 1)]
        self.due = [[] for _ in range(self.n + 1)]
        edge_floor = list(phase_floor)
        for e in plan.edges:
            if e.equivalent_zero:
                continue
            floor = plan._index.edge_range[e.phase, e.edge_id][0]
            edge_floor[e.phase] += floor
            # Fold ingress at entry. Charge a last-block exit and fixed-only edges at termination.
            depth = e.right if type(e.right) is int else self.n
            if type(e.right) is str and type(e.left) is int and e.left < self.n - 1:
                depth = e.left
            slot = None
            if type(e.left) is int and e.left < depth:
                slot = len(read_exits[depth])
                read_exits[depth].append(e.phase)
            self.due[depth].append((e, floor, slot))

        owners = defaultdict(set)
        for i, menu in enumerate(plan.blocks):
            for o in menu:
                for identity in o.needs:
                    owners[identity].add(i)
        self.local = {k for k, v in owners.items() if len(v) == 1 and k[0] != "family" and k not in plan.fixed_ids}
        self.phase_offset = tuple(edge_floor)
        self.offset = (0, 0, _weighted(plan, edge_floor), *((0,) * len(plan.fixed_resident)))
        self.menus = []
        for i, menu in enumerate(plan.blocks):
            prices = []
            for o in menu:
                wire, *resident = _first_use(plan, o.needs & self.local)
                prices.append((o.loss, o.wire + wire, *_add_columns(o.resident, resident)))
            floor = _minima(prices)
            phase_floor = _minima(o.block_ticks for o in menu)
            self.phase_offset = _add_columns(self.phase_offset, phase_floor)
            self.offset = _add_columns(self.offset, (*floor[:2], _weighted(plan, phase_floor), *floor[2:]))
            options = []
            for o, price, code in zip(menu, prices, self.projection.option_codes[i]):
                phases = _subtract_columns(o.block_ticks, phase_floor)
                loss, wire, *resident = _subtract_columns(price, floor)
                options.append(_Option(o, (loss, wire, _weighted(plan, phases), *resident), phases,
                                       o.needs - self.local, o.scratch_peak + o.activation_peak,
                                       tuple(o.exit[p] for p in read_exits[i + 1]), code))
            self.menus.append(options)

    def edge_delta(self, i, exits, option=None):
        phase = list(self.zero)
        for edge, floor, slot in self.due[i]:
            p = edge.phase
            if type(edge.left) is str:
                left = ("stock", edge.left)
            else:
                left = option.exit[p] if edge.left == i else exits[slot]
            right = ("stock", edge.right) if type(edge.right) is str else option.entry[p]
            phase[p] += edge.multiplicity * edge.ticks[left, right] - floor
        return tuple(phase)

    def seed(self):
        plan = self.plan
        wire, *resident = _first_use(plan, plan.fixed_ids)
        sums = (0, plan.fixed_wire + wire, 0, *_add_columns(plan.fixed_resident, resident))
        return _Label(sums, 0, (0,) * (2 * len(resident)), self.zero)

    def extend(self, i, prior, ids, exits, option):
        plan = self.plan
        sums = _add_columns(prior.sums, option.sums)
        phases = _add_columns(prior.phases, option.phases)
        if self.due[i]:
            edge = self.edge_delta(i, exits, option.raw)
            phases = _add_columns(phases, edge)
            sums = (sums[0], sums[1], sums[2] + _weighted(plan, edge), *sums[3:])
        if added := option.needs - ids:
            wire, *resident = _first_use(plan, added)
            sums = (sums[0], sums[1] + wire, sums[2], *_add_columns(sums[3:], resident))
        return _Label(sums, prior.code + option.code, tuple(map(max, prior.peaks, option.peaks)), phases)

    def terminal(self, row, ids, exits):
        plan = self.plan
        end = _add_columns(self.edge_delta(self.n, exits), self.checkpoint[_families(ids)])
        phases = _add_columns(_add_columns(row.phases, end), self.phase_offset)
        sums = _add_columns(row.sums, self.offset)
        loss, wire, work, *resident = sums
        total = price_assignment(plan, self.projection.decode(row.code))
        ranks = len(resident)
        scratch, activation = row.peaks[:ranks], row.peaks[ranks:]
        local = frozenset().union(
            *(o.needs & self.local for o in total.breakdown.blocks))
        if ((loss, wire, work + _weighted(plan, end), tuple(resident), scratch, activation, phases, ids | local,
             plan.placement.compose(resident, scratch, activation)) !=
                (total.loss, total.wire, total.workload_ticks, total.resident_by_rank, total.scratch_peak,
                 total.activation_peak, total.phase_ticks, total.identities, total.placement_by_rank)):
            raise ArithmeticError("shifted PACT totals disagree with the original signed prices")
        return total


def _integer_weights(axes, weights):
    den = lcm(*(w.denominator for w in weights))
    return den, tuple((j, int(w * den)) for j, w in zip(axes, weights) if w)


def _axis_price(menus, axis, capacity, den, other_terms):
    """Maximize the dual on one coordinate. Each menu contributes a lower envelope of lines."""
    used = 0
    changes = []
    for menu in menus:
        lines = sorted((-o.sums[axis], den * o.sums[0] + sum(k * o.sums[j] for j, k in other_terms))
                       for o in menu)
        hull = []
        for neg_slope, intercept in lines:
            slope = -neg_slope
            if hull and slope == hull[-1][0]:
                continue
            while hull:
                previous, base, start = hull[-1]
                cross = Fraction(intercept - base, den * (previous - slope))
                if cross > start:
                    break
                hull.pop()
            hull.append((slope, intercept, cross if hull else 0))
        used += hull[0][0]
        changes.extend((start, slope - old[0]) for old, (slope, _, start) in zip(hull, hull[1:]))
    price = 0
    for start, delta in sorted(changes):
        if used <= capacity:
            break
        price = start
        used += delta
    return price


def _joint_prices(axes, capacities, active, max_loss, evaluate):
    """Price columns of the continuous menu relaxation. Each column is one whole assignment.

    The basis has one convexity row and one slack per active cap. The initial column uses
    exactly the caps and costs more than any assignment. Only nonnegative prices reach the DP.
    """
    n = len(active) + 1
    inverse = [[Fraction(i == j) for j in range(n)] for i in range(n)]
    costs = [max_loss + 1] + [0] * (n - 1)
    # Each pivot proposes a lower bound. Correctness does not require LP convergence.
    for _ in range(32):
        shadow = [sum(c * x for c, x in zip(costs, col)) for col in zip(*inverse)]
        slack = max(range(1, n), key=shadow.__getitem__)
        if shadow[slack] > 0:
            column = [int(i == slack) for i in range(n)]
            cost = 0
        else:
            weights = [0] * len(axes)
            for i, price in zip(active, shadow[1:]):
                weights[i] = -price
            chosen = evaluate(tuple(weights))
            cost = sum(o.sums[0] for o in chosen)
            column = [1, *(sum(o.sums[axes[i]] for o in chosen) - capacities[i] for i in active)]
            if cost >= sum(x * y for x, y in zip(column, shadow)):
                break
        direction = [sum(a * x for a, x in zip(row, column)) for row in inverse]
        # Lexical ratio ties keep degenerate pivots deterministic.
        ratios = [(tuple(x / d for x in row), i) for i, (row, d) in enumerate(zip(inverse, direction)) if d > 0]
        if not ratios:
            break
        pivot, leaving = min(ratios)
        costs[leaving] = cost
        inverse = [pivot if i == leaving else [x - direction[i] * y for x, y in zip(row, pivot)]
                   for i, row in enumerate(inverse)]


class _Bounds:
    """Coordinate minima and exact integer numerators of rational Lagrangian suffix bounds."""
    def __init__(self, fold, caps, lagrangian):
        self.fold = fold
        self.caps = caps
        rule = fold.plan.placement
        resources = [caps.wire, caps.latency]
        for r in range(len(rule.fixed)):
            choices = []
            if caps.resident is not None:
                choices.append(caps.resident[r])
            if caps.placement is not None:
                choices.append(caps.placement[r] - rule.fixed[r] - rule.pool_net[r])
            resources.append(min(choices) if choices else None)
        self.axes = [j for j, c in enumerate(resources, 1) if c is not None]
        self.room = tuple(resources[j-1] - fold.offset[j] for j in self.axes)
        zero = (0,) * len(fold.offset)
        self.suffix = [zero] * (fold.n + 1)
        self.max_suffix = [zero] * (fold.n + 1)
        max_checkpoint = max(_weighted(fold.plan, ticks) for ticks in fold.checkpoint.values())
        for i in reversed(range(fold.n + 1)):
            edge_ticks = sum((fold.plan._index.edge_range[e.phase, e.edge_id][1] - floor)
                             // fold.plan.phase_weights[e.phase].denominator * fold.plan.phase_weights[e.phase].numerator
                             for e, floor, _ in fold.due[i])
            if i == fold.n:
                self.max_suffix[i] = (0, 0, max_checkpoint + edge_ticks, *zero[3:])
                continue
            menu = fold.menus[i]
            columns = tuple(zip(*(o.sums for o in menu)))
            self.suffix[i] = _add_columns(self.suffix[i+1], map(min, columns))
            high = list(map(max, columns))
            high[2] += edge_ticks
            self.max_suffix[i] = _add_columns(self.max_suffix[i+1], high)
        self.peak_ceiling = tuple(map(max, zip(*(o.peaks for menu in fold.menus for o in menu))))
        self.duals = []
        self.seeds = {}
        if lagrangian:
            self._refine(fold.seed().sums)

    @cached_property
    def first_use_suffix(self):
        """Index each shared identity once, at the last block that can acquire it."""
        last_use = {}
        suffix = [(0,) * (1 + len(self.fold.plan.fixed_resident))] * (self.fold.n + 1)
        for i in reversed(range(self.fold.n)):
            added = {k for o in self.fold.menus[i] for k in o.needs if k not in last_use}
            last_use.update(dict.fromkeys(added, i))
            suffix[i] = _add_columns(suffix[i+1], _first_use(self.fold.plan, added))
        return last_use, suffix

    def skyline_axes(self, rows, ids, i):
        """Keep every resource that a common continuation can take above its cap."""
        last_use, suffix = self.first_use_suffix
        paid = _first_use(self.fold.plan, (k for k in ids if last_use.get(k, -1) >= i))
        extra = _subtract_columns(suffix[i], paid)
        future = _add_columns(self.max_suffix[i], (0, extra[0], 0, *extra[1:]))
        upper = _add_columns(map(max, zip(*(r.sums for r in rows))), future)
        active = {j for j, room in zip(self.axes, self.room) if upper[j] > room}
        if self.caps.placement is not None:
            resident = _add_columns(upper[3:], self.fold.offset[3:])
            n = len(resident)
            placed = self.fold.plan.placement.compose(resident, self.peak_ceiling[:n], self.peak_ceiling[n:])
            active.update(3 + r for r, (v, c) in enumerate(zip(placed, self.caps.placement)) if v > c)
        return sorted(active)

    def _refine(self, initial):
        capacities = tuple(room - initial[j] for j, room in zip(self.axes, self.room))
        active = [i for i, j in enumerate(self.axes) if self.max_suffix[0][j] > capacities[i]]
        zero = (0,) * len(self.axes)
        records = {}

        def evaluate(weights):
            if weights in records:
                return records[weights][2]
            den, terms = _integer_weights(self.axes, weights)
            cap = sum(int(w * den) * c for w, c in zip(weights, self.room))
            chosen = []
            suffix = [0] * (self.fold.n + 1)
            for i, menu in enumerate(self.fold.menus):
                value, _, option = min((den * o.sums[0] + sum(k * o.sums[j] for j, k in terms), o.code, o)
                                       for o in menu)
                chosen.append(option)
                suffix[i] = value
            for i in reversed(range(self.fold.n)):
                suffix[i] += suffix[i + 1]
            self.seeds[sum(o.code for o in chosen)] = chosen
            score = Fraction(suffix[0] + sum(k * initial[j] for j, k in terms) - cap, den)
            records[weights] = score, (den, terms, cap, suffix), chosen
            return chosen

        def maximize(weights, i):
            rest = list(weights)
            rest[i] = 0
            den, terms = _integer_weights(self.axes, rest)
            price = _axis_price(self.fold.menus, self.axes[i], capacities[i], den, terms)
            # Limit denominator growth across joint sweeps. Every candidate is repriced exactly.
            rest[i] = Fraction(price).limit_denominator(10**9) if terms else price
            result = tuple(rest)
            evaluate(result)
            return result

        if active:
            units = [max(1, abs(capacities[i] - self.suffix[0][self.axes[i]])) for i in active]
            scale = lcm(*units)
            terms = [(self.axes[i], scale // u) for i, u in zip(active, units)]
            for prices in ([[term] for term in terms] + [terms]):
                chosen = [min(menu, key=lambda o: (sum(k * o.sums[j] for j, k in prices), o.sums[0], o.code))
                          for menu in self.fold.menus]
                self.seeds[sum(o.code for o in chosen)] = chosen

        evaluate(zero)
        singles = [maximize(zero, i) for i in active]
        joint = list(zero)
        for i, single in zip(active, singles):
            joint[i] = single[i]
        evaluate(tuple(joint))

        def score(weights):
            return records[weights][0]

        if 2 <= len(active) <= 3:
            _joint_prices(self.axes, capacities, active, self.max_suffix[0][0], evaluate)
        elif len(active) > 3:
            weights = max(records, key=score)
            for _ in range(6):
                previous = weights
                for i in active:
                    weights = max((maximize(weights, i), weights), key=score)
                if weights == previous:
                    break
        weights = max(records, key=score)
        for factor in (Fraction(15, 16), Fraction(17, 16)):
            evaluate(tuple(factor * w for w in weights))
        # Keep the strongest joint prices first in the hot loop. Reserve slots for axis bounds.
        best = sorted(records, key=score, reverse=True)
        keep = list(dict.fromkeys([zero, *sorted(singles, key=score, reverse=True)[:4], *best]))[:10]
        self.duals = [records[w][1] for w in sorted(keep, key=score, reverse=True)]

    def _repair_move(self, chosen, gaps, factors):
        """Estimate cap relief from a one-block swap. The caller checks the full signed price."""
        excess = sum(max(0, g) * k for g, k in zip(gaps, factors))
        move = None
        for i, (old, menu) in enumerate(zip(chosen, self.fold.menus)):
            for option in menu:
                loss = option.sums[0] - old.sums[0]
                after = sum(max(0, g + option.sums[j] - old.sums[j]) * k
                            for j, g, k in zip(self.axes, gaps, factors))
                if after < excess:
                    merit = Fraction(loss, excess - after)
                elif not excess and not after and loss < 0:
                    merit = loss
                else:
                    continue
                candidate = (merit, after, i, option.code, option)
                if move is None or candidate < move:
                    move = candidate
        return move

    def incumbent(self, baseline):
        plan = self.fold.plan
        best = None
        if baseline is not None:
            total = price_assignment(plan, baseline)
            if self.caps.admits(total):
                best = total.loss
        units = [max(1, abs(room)) for room in self.room]
        scale = lcm(*units)
        factors = [scale // u for u in units]
        seen = set()
        for code, seed in self.seeds.items():
            chosen = seed.copy()
            for step in range(2 * self.fold.n + 1):
                if code in seen:
                    break
                seen.add(code)
                total = price_assignment(plan, self.fold.projection.decode(code))
                gaps = self.caps.gaps(total)
                if max(gaps) <= 0 and (best is None or total.loss < best):
                    best = total.loss
                if step == 2 * self.fold.n or (move := self._repair_move(chosen, gaps, factors)) is None:
                    break
                _, _, i, _, option = move
                code += option.code - chosen[i].code
                chosen[i] = option
        return best

    def fits(self, row, i):
        lower = _add_columns(row.sums, self.suffix[i])
        if any(lower[j] > room for j, room in zip(self.axes, self.room)):
            return False
        if self.caps.placement is not None:
            resident = _add_columns(lower[3:], self.fold.offset[3:])
            n = len(resident)
            placed = self.fold.plan.placement.compose(resident, row.peaks[:n], row.peaks[n:])
            return all(x <= cap for x, cap in zip(placed, self.caps.placement))
        return True

    def loses(self, sums, i, incumbent):
        gap = sums[0] + self.fold.offset[0] - incumbent
        return any(den * gap + suffix[i] + sum(k * sums[j] for j, k in terms) > cap
                   for den, terms, cap, suffix in self.duals)


class _PrefixMinimum:
    """Fenwick tree for inclusive prefix queries on integer coordinates."""

    def __init__(self, coordinates):
        self.positions = {x: i for i, x in enumerate(sorted(set(coordinates)), 1)}
        self.tree = [None] * (len(self.positions) + 1)

    def admits(self, x, y):
        i = self.positions[x]
        while i:
            value = self.tree[i]
            if value is not None and value <= y:
                return True
            i -= i & -i
        return False

    def insert(self, x, y):
        i = self.positions[x]
        while i < len(self.tree):
            if self.tree[i] is None or y < self.tree[i]:
                self.tree[i] = y
            i += i & -i


def _prefix_masks(points):
    """Index inclusive coordinate prefixes. Bit i always refers to point i."""
    for column in zip(*points):
        values, masks = [], [0]
        for i in sorted(range(len(column)), key=column.__getitem__):
            values.append(column[i])
            masks.append(masks[-1] | (1 << i))
        yield values, masks


def _skyline(rows, budget, depth, axes=None):
    """Sweep full canonical order. A common suffix preserves all additive ties."""
    rows.sort(key=lambda r: (r.sums, r.code, r.peaks))
    if len(rows) < 2:
        yield from rows
        return
    first = rows[0]
    if axes is None:
        axes = range(1, len(first.sums))
    axes = [j for j in axes if any(r.sums[j] != first.sums[j] for r in rows)]
    if all(r.peaks == first.peaks for r in rows) and len(axes) <= 3:
        if not axes:
            yield first
            return
        if len(axes) == 1:
            best = None
            for row in rows:
                value = row.sums[axes[0]]
                if best is None or value < best:
                    yield row
                    best = value
            return
        y, z = axes[-2:]
        if len(axes) == 2:
            tree = _PrefixMinimum(r.sums[y] for r in rows)
            for row in rows:
                if not tree.admits(row.sums[y], row.sums[z]):
                    yield row
                    tree.insert(row.sums[y], row.sums[z])
            return

        # Divide canonical order. Sweep x across each cut and query the left half at y <= right.y.
        x = axes[0]
        def survivors(group):
            if len(group) < 2:
                return group
            mid = len(group) // 2
            left = survivors(group[:mid])
            right = group[mid:]
            by_x = iter(sorted(left, key=lambda k: rows[k].sums[x]))
            k = next(by_x, None)
            tree = _PrefixMinimum(rows[k].sums[y] for k in (*left, *right))
            dropped = set()
            for r in sorted(right, key=lambda k: rows[k].sums[x]):
                sums = rows[r].sums
                while k is not None and rows[k].sums[x] <= sums[x]:
                    tree.insert(rows[k].sums[y], rows[k].sums[z])
                    k = next(by_x, None)
                budget.compare(depth)
                if tree.admits(sums[y], sums[z]):
                    dropped.add(r)
            return left + survivors([k for k in right if k not in dropped])

        yield from (rows[k] for k in survivors(list(range(len(rows)))))
        return
    # Count one indexed query per full 64-row batch, then one check per remaining pair.
    batches, tail = [], []

    def dominated(point):
        for batch in batches:
            budget.compare(depth)
            possible = -1
            for x, (values, masks) in zip(point, batch):
                possible &= masks[bisect_right(values, x)]
                if not possible:
                    break
            else:
                return True
        for other in tail:
            budget.compare(depth)
            if all(a <= b for a, b in zip(other, point)):
                return True
        return False

    for row in rows:
        point = tuple(row.sums[j] for j in axes) + row.peaks
        if not dominated(point):
            tail.append(point)
            if len(tail) == 64:
                batches.append(tuple(_prefix_masks(tail)))
                tail.clear()
            yield row


def solve_pact_v2(problem: PactV2Problem, *, goal: Literal["optimum", "frontier"], limits: Limits,
                  baseline: Assignment | None = None, backend: Literal["python", "rust"] | None = None) -> SolveResult:
    """Solve within the original caps. A baseline is a complete incumbent candidate.

    To bind a baseline latency cap, use price_assignment(plan, baseline).workload_ticks.
    """
    if backend is None:
        backend = "rust"
    plan, caps = problem.plan, problem.caps
    if (goal not in ("optimum", "frontier") or type(limits.use_lagrangian) is not bool
            or any(type(n) is not int or n < 1 for n in (limits.max_states, limits.max_transitions, limits.max_dominance_checks))):
        raise ValueError("invalid PACT goal or search limits")
    if backend not in ("python", "rust"):
        raise ValueError(f"unknown PACT solver backend {backend!r}")
    budget = _Budget(limits, plan.tuple_extensions)
    try:
        _check_integer_price(problem.loss_scale, "loss scale", minimum=1)
        _check_integer_price(problem.ticks_per_ms, "ticks per ms", minimum=1)
        _check_integer_price(caps.latency, "latency cap")
        _check_integer_price(caps.wire, "wire cap", minimum=0)
        for cap in (caps.resident, caps.placement):
            if cap is not None:
                _vector(cap, len(plan.fixed_resident), "rank cap", minimum=0)
        plan._index  # Validate all prices before search.
        if budget.tuples > limits.max_transitions:
            raise _SearchLimit("max_transitions during block menu construction")
        if backend == "rust":
            stats, points = pact_solve_rs.solve(problem, goal, limits, baseline, price_assignment)
            return SolveResult(points=tuple(FrontierPoint(*p) for p in points), **stats)
        budget.retained(1, 0)
        fold = _Fold(plan, _reachable_checkpoints(plan, budget))
        bounds = _Bounds(fold, caps, goal == "optimum" and limits.use_lagrangian)
        incumbent = bounds.incumbent(baseline)

        front = {(plan.fixed_ids, ()): [fold.seed()]}
        for i, menu in enumerate(fold.menus):
            candidates = defaultdict(list)
            final_optimum = goal == "optimum" and i + 1 == fold.n
            for (ids, exits), rows in front.items():
                for prior, option in product(rows, menu):
                    budget.extend(i)
                    row = fold.extend(i, prior, ids, exits, option)
                    if not bounds.fits(row, i + 1):
                        continue
                    if incumbent is not None and bounds.loses(row.sums, i + 1, incumbent):
                        budget.pruned += 1
                        continue
                    last = option.exits
                    actual = ids | option.needs
                    if final_optimum and (incumbent is None or row.sums[0] + fold.offset[0] < incumbent):
                        total = fold.terminal(row, actual, last)
                        if caps.admits(total):
                            incumbent = total.loss
                    candidates[actual, last].append(row)
            front = {}
            size = 0
            for key, rows in candidates.items():
                front[key] = kept = []
                axes = bounds.skyline_axes(rows, key[0], i + 1) if goal == "optimum" else None
                for row in _skyline(rows, budget, i, axes):
                    size += 1
                    budget.retained(size, i)
                    kept.append(row)
            if not front:
                break

        terminal = []
        for (ids, exits), rows in front.items():
            for row in rows:
                total = fold.terminal(row, ids, exits)
                if caps.admits(total):
                    terminal.append(_Label(total.vector, row.code, (), ()))
        points = []
        if terminal and goal == "optimum":
            winners = [min(terminal)]
        else:
            ranks = len(plan.fixed_resident)
            axes = list(range(1, 3 + ranks))
            # A constant placement surcharge has exactly the same ordering as resident bytes.
            axes.extend(j + ranks for j in range(3, 3 + ranks)
                        if len({r.sums[j + ranks] - r.sums[j] for r in terminal}) > 1)
            winners = _skyline(terminal, budget, fold.n, axes)
        for row in winners:
            assignment = fold.projection.decode(row.code)
            points.append(FrontierPoint(assignment, price_assignment(plan, assignment)))
        return budget.result("complete" if points else "infeasible", tuple(points))
    except CoverageError as exc:
        return budget.result("coverage_error", refusal=str(exc))
    except _SearchLimit as exc:
        return budget.result("search_limit", refusal=str(exc))
