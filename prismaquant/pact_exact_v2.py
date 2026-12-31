"""Exact PACT selection over a bound physical schedule and integer prices."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from functools import cached_property
from itertools import product
from math import lcm
from operator import sub
from types import MappingProxyType
from typing import Literal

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


def solve_pact_v2(problem: PactV2Problem, *, goal: Literal["optimum", "frontier"], limits: Limits,
                  baseline: Assignment | None = None, backend: Literal["rust"] | None = None) -> SolveResult:
    """Solve within the original caps. A baseline is a complete incumbent candidate.

    To bind a baseline latency cap, use price_assignment(plan, baseline).workload_ticks.
    """
    return solve_pact_v2_batch(((problem, goal, limits, baseline),), backend=backend)[0]


def solve_additive_blocks(blocks, fixed, caps, scope_digest, *, solver=solve_pact_v2, limits=None):
    """Minimize exact loss over menus of (assignment, loss, additive costs). Each coordinate has its own cap."""
    scaled, loss_scale = exact_column(loss for menu in blocks for _, loss, _ in menu)
    prices, launches, zeros = iter(scaled), (("pqx", "leaf"),), (0,) * len(caps)
    options = tuple(tuple(
        PricedBlockOption(assignment, next(prices), 0, tuple(costs), zeros, zeros, frozenset(), (0,), launches, launches)
        for assignment, _, costs in menu) for menu in blocks)
    edges = tuple(EdgeFactor(0, str(i), i, i + 1, {}, True) for i in range(len(options) - 1))
    plan = PricedExecutionPlan(options, edges, frozenset(), {}, {frozenset(): (0,)}, 0, tuple(fixed),
                               PlacementRule(zeros), (Fraction(1),), scope_digest)
    result = solver(PactV2Problem(plan, Caps(0, tuple(caps), None, 0), loss_scale, 1),
                    goal="optimum", limits=Limits() if limits is None else limits, backend="rust")
    if result.status == "infeasible":
        if not result.complete or result.points:
            raise ValueError(f"inconsistent infeasible joint PACT result: complete={result.complete} points={len(result.points)}")
        return None
    if result.status != "complete" or not result.complete or len(result.points) != 1:
        raise ValueError(f"joint PACT subproblem did not complete cleanly: status={result.status!r} complete={result.complete} "
                         f"points={len(result.points)} refusal={result.first_refusal!r}")
    return dict(result.points[0].assignment)


def validate_problem(problem: PactV2Problem) -> None:
    """Check the integer scales, the full rank width of each cap, and all prices. Raise CoverageError."""
    plan, caps = problem.plan, problem.caps
    _check_integer_price(problem.loss_scale, "loss scale", minimum=1)
    _check_integer_price(problem.ticks_per_ms, "ticks per ms", minimum=1)
    _check_integer_price(caps.latency, "latency cap")
    _check_integer_price(caps.wire, "wire cap", minimum=0)
    for cap in (caps.resident, caps.placement):
        if cap is not None:
            _vector(cap, len(plan.fixed_resident), "rank cap", minimum=0)
    plan._index  # Validate all prices before search.


check_counters = pact_solve_rs.check_counters


def solve_pact_v2_batch(items, *, backend: Literal["rust"] | None = None) -> list[SolveResult]:
    """solve_pact_v2 for each (problem, goal, limits, baseline). Items of one plan share one engine run."""
    results, groups = {}, {}

    def coverage(plan, exc):
        return SolveResult("coverage_error", False, (), 0, 0, plan.tuple_extensions, 0, str(exc), 0, 0)

    for i, (problem, goal, limits, baseline) in enumerate(items):
        plan = problem.plan
        if (goal not in ("optimum", "frontier") or type(limits.use_lagrangian) is not bool
                or any(type(n) is not int or n < 1 for n in (limits.max_states, limits.max_transitions, limits.max_dominance_checks))):
            raise ValueError("invalid PACT goal or search limits")
        if backend not in (None, "rust"):
            raise ValueError(f"unknown PACT solver backend {backend!r}")
        try:
            validate_problem(problem)
            if plan.tuple_extensions > limits.max_transitions:
                results[i] = SolveResult("search_limit", False, (), 0, 0, plan.tuple_extensions, 0,
                                         "max_transitions during block menu construction", 0, 0)
                continue
            if baseline is not None:
                plan._index.select(baseline)
        except CoverageError as exc:
            results[i] = coverage(plan, exc)
            continue
        groups.setdefault(id(plan), []).append(i)
    for group in groups.values():
        checks = pact_solve_rs.solve_batch([items[i] for i in group], price_assignment)
        for i, check in zip(group, checks):
            try:
                stats, points = check()
                results[i] = SolveResult(points=tuple(FrontierPoint(*p) for p in points), **stats)
            except CoverageError as exc:
                results[i] = coverage(items[i][0].plan, exc)
    return [results[i] for i in range(len(items))]
