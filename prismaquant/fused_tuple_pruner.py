"""Exact composition of admitted whole tuples or one lane's additive role prices."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from heapq import merge
from operator import add
from typing import Any, Literal, Protocol


@dataclass(frozen=True, slots=True)
class SharingKeys:
    """Supply the physical openings and legal transitions for one complete assignment.

    Give each role's family and rate in producer order. Use the original layout rank
    for total order or None for family order. Include all restrictions in eligible.
    Each physical key must have one nonnegative opening price across releases.
    """

    rates: tuple[tuple[str, int], ...]
    wire_rank: int | None
    eligible: frozenset
    keys: frozenset

    def __post_init__(self):
        if (not isinstance(self.rates, tuple) or not self.rates
                or any(not family or type(q) is not int or q < 0 for family, q in self.rates)
                or self.wire_rank is not None and (type(self.wire_rank) is not int or self.wire_rank < 0)
                or not isinstance(self.eligible, frozenset) or not isinstance(self.keys, frozenset) or not self.keys):
            raise ValueError("invalid sharing keys")

    def _covers(self, other):
        return self.keys <= other.keys and self.eligible >= other.eligible


_Assignment = tuple[tuple[str, str], ...]
_Sharing = bool | Callable[[_Assignment], SharingKeys]
_sharing_scope: ContextVar[_Sharing] = ContextVar("fused_tuple_sharing", default=False)


def _sharing_mode(mode):
    if mode is False:
        mode = _sharing_scope.get()
    if type(mode) is not bool and not callable(mode):
        raise ValueError("preserve_sharing_keys requires a boolean or a sharing key function")
    return mode


class _WholeOperatorBinding(Protocol):
    """The two fields read from an admitted RuntimeBinding."""

    @property
    def member_formats(self) -> Mapping[str, str]: ...
    @property
    def operator_route(self) -> str: ...


@dataclass(frozen=True, slots=True)
class RoleAlternative:
    """q256 records the rung. The unique format name identifies it in assignments and breaks ties."""

    role: str
    fmt: str
    q256: int
    loss: int
    wire_bytes: int
    resident_bytes: tuple[int, ...]
    latency_deltas: tuple[int, ...]
    continuation_key: tuple[Any, ...]
    lane_predicate_state: Any
    expanded_assignment: tuple[tuple[str, str], ...] = ()

    @staticmethod
    @contextmanager
    def sharing_scope(mode: _Sharing):
        """Apply the builder's policy to all lanes of one mixed spec."""
        token = _sharing_scope.set(mode)
        try:
            yield
        finally:
            _sharing_scope.reset(token)


@dataclass(frozen=True, slots=True)
class MeasuredTuplePrice:
    """Exact whole-operator resources in the requested phase and rank order."""

    binding: _WholeOperatorBinding
    wire_bytes: int
    resident_bytes: tuple[int, ...]
    phase_ticks: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class EnumeratedTupleCandidate:
    assignment: tuple[tuple[str, str], ...]
    loss: int
    wire_bytes: int
    resident_bytes: tuple[int, ...]
    phase_ticks: tuple[int, ...]
    lane: str
    provenance: str


@dataclass(frozen=True, slots=True)
class FusedPruneResult:
    status: Literal["complete", "search_limit", "coverage_error"]
    group_name: str
    tuples: tuple[EnumeratedTupleCandidate, ...]
    attempted_extensions: int
    surviving_per_role: tuple[int, ...]
    refusal_detail: Mapping[str, Any] | None = None
    dominance_checks: int = 0


_Vector = tuple[int, ...]  # loss, wire bytes, rank bytes, phase ticks


@dataclass(frozen=True, slots=True)
class _Choice:
    vector: _Vector
    assignment: _Assignment
    continuation: tuple
    state: Any
    sharing: SharingKeys | None = None

    def order(self):
        if self.sharing is not None:
            return self.vector, len(self.sharing.keys), -len(self.sharing.eligible), self.assignment
        return self.vector, self.assignment


_DEFAULT_WORK_LIMIT = 8_000_000


class _SearchLimit(Exception):
    def result(self, group, attempts, survivors, **where):
        return FusedPruneResult("search_limit", group, (), attempts, survivors, {
            "group_name": group, "attempted_count": attempts, "surviving_per_role": survivors,
            **where, **self.args[0],
        })


@dataclass(slots=True)
class _DominanceBudget:
    limit: int
    checks: int = 0

    def dominates(self, prior, choice):
        if self.checks == self.limit:
            raise _SearchLimit({"dominance_checks": self.checks, "max_dominance_checks": self.limit})
        self.checks += 1
        return (all(a <= b for a, b in zip(prior.vector, choice.vector))
                and (choice.sharing is None or prior.sharing._covers(choice.sharing)))


def _tuple_skyline(ordered: Iterable[_Choice], budget: _DominanceBudget, *, by_assignment=False) -> list[_Choice]:
    """On equal vectors, fewer keys and more eligible releases sort first."""
    buckets = defaultdict(list)
    minima = {}
    kept = []
    for choice in ordered:
        key = choice.continuation, choice.state
        if by_assignment:
            key += (choice.assignment,)
        elif choice.sharing is not None:
            key += (choice.sharing.rates, choice.sharing.wire_rank)
        bucket = buckets[key]
        vector = choice.vector
        if bucket:
            if bucket[-1].vector == vector and bucket[-1].sharing == choice.sharing:
                continue
            lower = minima[key]
            # A new minimum proves survival without scanning a large tradeoff curve.
            if all(a >= b for a, b in zip(vector, lower)) and any(
                budget.dominates(prior, choice) for prior in bucket
            ):
                continue
            minima[key] = tuple(map(min, lower, vector))
        else:
            minima[key] = vector
        bucket.append(choice)
        kept.append(choice)
    return kept


def _sharing_keys(mode, assignment):
    if callable(mode):
        profile = mode(assignment)
        if not isinstance(profile, SharingKeys) or len(profile.rates) != len(assignment):
            raise ValueError(f"invalid sharing keys for {assignment}")
        return profile


def _require_axes(values, count, label, *, signed=False):
    if (not isinstance(values, tuple) or len(values) != count
            or any(type(v) is not int or (v < 0 and not signed) for v in values)):
        raise ValueError(f"{label} requires {count} exact integer coordinates")


def _member_index(members, phases, *, quality_only=False):
    if not members or (not phases and not quality_only) or len(set(phases)) != len(phases):
        raise ValueError("supply roles and distinct requested phases")
    index = {}
    for role, menu in members.items():
        by_format = {}
        for alt in menu:
            if (alt.role != role or not alt.fmt or alt.fmt in by_format
                    or type(alt.q256) is not int or type(alt.loss) is not int):
                raise ValueError(f"{role}: invalid or duplicate member {alt.fmt}")
            by_format[alt.fmt] = alt
        if not by_format:
            raise ValueError(f"{role}: empty member menu")
        index[role] = by_format
    return index


def _complete_group(group, choices, phases, attempts, survivors, provenance, skipped, **where):
    if not choices:
        return FusedPruneResult("coverage_error", group, (), attempts, survivors, {
            "reason": "no_legal_tuple", "skipped": dict(skipped), **where,
        })
    phase_start = len(choices[0].vector) - phases
    tuples = tuple(EnumeratedTupleCandidate(
        c.assignment, c.vector[0], c.vector[1], c.vector[2:phase_start],
        c.vector[phase_start:], c.state, provenance,
    ) for c in choices)
    return FusedPruneResult("complete", group, tuples, attempts, survivors)


def compose_enumerated_domain(
    group_name: str, members: Mapping[str, Iterable[RoleAlternative]],
    bindings: Iterable[MeasuredTuplePrice], *, phases: tuple[str, ...],
    max_dominance_checks: int = _DEFAULT_WORK_LIMIT,
    preserve_sharing_keys: _Sharing = False,
) -> FusedPruneResult:
    """Join each admitted binding to its legal members. Use its whole-operator prices.

    True protects distinct assignments. A function can certify replacements
    with SharingKeys for each complete assignment.
    """
    attempts, survivors = 0, ()
    try:
        sharing = _sharing_mode(preserve_sharing_keys)
        index = _member_index(members, phases)
        _require_axes((max_dominance_checks,), 1, "max_dominance_checks")
        survivors = tuple(map(len, index.values()))
        skipped = Counter()
        choices = []
        ranks = None
        for price in bindings:
            attempts += 1
            formats = price.binding.member_formats
            if formats.keys() != index.keys():
                skipped["binding_roles_mismatch"] += 1
                continue
            if any(f not in index[r] for r, f in formats.items()):
                skipped["member_format_not_admitted"] += 1
                continue
            assignment = tuple(sorted(formats.items()))
            alternatives = [index[r][f] for r, f in assignment]
            if ranks is None:
                ranks = len(price.resident_bytes)
            _require_axes(price.phase_ticks, len(phases), f"{assignment} {phases}")
            _require_axes(price.resident_bytes, ranks, "whole-tuple resident bytes")
            _require_axes((price.wire_bytes,), 1, "whole-tuple wire bytes")
            vector = (sum(a.loss for a in alternatives), price.wire_bytes,
                      *price.resident_bytes, *price.phase_ticks)
            choices.append(_Choice(vector, assignment, tuple(a.continuation_key for a in alternatives),
                                   price.binding.operator_route, _sharing_keys(sharing, assignment)))
        if not attempts:
            return FusedPruneResult("coverage_error", group_name, (), 0, survivors, {"reason": "no_bindings"})
        skyline = _tuple_skyline(sorted(choices, key=_Choice.order), _DominanceBudget(max_dominance_checks),
                                 by_assignment=sharing is True)
        return _complete_group(group_name, skyline, len(phases), attempts, survivors, "measured_whole_tuple", skipped)
    except _SearchLimit as exc:
        return exc.result(group_name, attempts, survivors)
    except (ValueError, TypeError) as exc:
        return FusedPruneResult("coverage_error", group_name, (), attempts, survivors, {"reason": str(exc)})


def compose_factorized_domain(
    group_name: str, members: Mapping[str, Iterable[RoleAlternative]], *,
    phases: tuple[str, ...] | None, lane: str, base_ticks: tuple[int, ...] | None,
    initial_state: Any, combine_state: Callable[[Any, Any], Any], admits_state: Callable[[Any], bool],
    remaining_key: Callable[[tuple, tuple, tuple[str, ...]], tuple | None] | None = None,
    complete_vector: Callable[[_Assignment, _Vector], _Vector] | None = None,
    max_extensions: int = _DEFAULT_WORK_LIMIT, max_dominance_checks: int = _DEFAULT_WORK_LIMIT,
    preserve_sharing_keys: _Sharing = False,
) -> FusedPruneResult:
    """Fold one admitted lane receipt in its declared role order.

    Each supplied role/rung is reachable on this receipt and needs every phase delta.
    Equal continuation keys certify interchangeable legal continuations. The lane
    supplies a finite hashable predicate state and its transition. Only accepting
    final states execute this lane. Other lanes require their own prices.
    remaining_key receives the prefix key, this role's key and the unassigned roles.
    It may discard resolved constraints or return None for an illegal join. By
    default every chosen role's continuation key remains relevant downstream.
    complete_vector prices a final expanded assignment before the final dominance comparison.
    preserve_sharing_keys protects distinct prefixes. A sharing key function
    sees only complete expanded assignments, after all lane checks and pricing.
    max_extensions bounds the sum of prefix products. max_dominance_checks
    bounds pairwise scans across all role and prefix frontiers in this group.
    Set phases to None to compare only quality and bytes without a timing claim.
    """
    attempts, survivors = 0, ()
    try:
        sharing = _sharing_mode(preserve_sharing_keys)
        quality_only = phases is None
        phases = () if quality_only else phases
        index = _member_index(members, phases, quality_only=quality_only)
        _require_axes(base_ticks, len(phases), f"{lane} base ticks {phases}")
        _require_axes((max_extensions,), 1, "max_extensions")
        _require_axes((max_dominance_checks,), 1, "max_dominance_checks")
        budget = _DominanceBudget(max_dominance_checks)
        skipped = Counter()
        first_menu = next(iter(index.values()))
        ranks = len(next(iter(first_menu.values())).resident_bytes)
        frontiers = {}
        for role, menu in index.items():
            choices = []
            for alt in menu.values():
                where = f"{role}/{alt.fmt}"
                _require_axes(alt.latency_deltas, len(phases), f"{where} deltas {phases}", signed=True)
                _require_axes(alt.resident_bytes, ranks, f"{where} resident bytes")
                _require_axes((alt.wire_bytes,), 1, f"{where} wire bytes")
                vector = (alt.loss, alt.wire_bytes, *alt.resident_bytes, *alt.latency_deltas)
                choices.append(_Choice(vector, alt.expanded_assignment or ((role, alt.fmt),), alt.continuation_key,
                                       alt.lane_predicate_state))
            choices.sort(key=_Choice.order)
            frontiers[role] = _tuple_skyline(choices, budget) if sharing is False else choices
        survivors = tuple(map(len, frontiers.values()))
        partials = [_Choice((0,) * (2 + ranks) + base_ticks, (), (), initial_state)]

        def extensions(prefix, options, remaining):
            for option in options:
                key = (prefix.continuation + (option.continuation,) if remaining_key is None
                       else remaining_key(prefix.continuation, option.continuation, remaining))
                if key is None:
                    skipped["illegal_continuation"] += 1
                    continue
                state = combine_state(prefix.state, option.state)
                if not remaining and not admits_state(state):
                    skipped["lane_state_rejected"] += 1
                    continue
                vector = tuple(map(add, prefix.vector, option.vector))
                assignment = tuple(sorted(prefix.assignment + option.assignment))
                if not remaining and complete_vector is not None:
                    vector = complete_vector(assignment, vector)
                    key = ()
                if not remaining and phases and min(vector[-len(phases):]) < 0:
                    raise ValueError(f"{lane}: negative complete phase time")
                yield _Choice(vector, assignment, key, state if remaining else lane,
                              None if remaining else _sharing_keys(sharing, assignment))

        roles = tuple(frontiers)
        for depth, (role, options) in enumerate(frontiers.items(), 1):
            attempts += len(partials) * len(options)
            if attempts > max_extensions:
                raise _SearchLimit({"max_extensions": max_extensions})
            remaining = roles[depth:]
            streams = (extensions(prefix, options, remaining) for prefix in partials)
            if not remaining and (complete_vector is not None or callable(sharing)):
                streams = (sorted(stream, key=_Choice.order) for stream in streams)
            ordered = merge(*streams, key=_Choice.order)
            partials = (list(ordered) if remaining and sharing is not False else
                        _tuple_skyline(ordered, budget, by_assignment=sharing is True))
            if not partials:
                break
        result = _complete_group(group_name, partials, len(phases), attempts, survivors,
                               "lane_additive_fused_v1" if phases else "quality_and_bytes", skipped, role=role, lane=lane)
        return replace(result, dominance_checks=budget.checks)
    except _SearchLimit as exc:
        return exc.result(group_name, attempts, tuple(map(len, frontiers.values())), role=role)
    except (ValueError, TypeError) as exc:
        return FusedPruneResult("coverage_error", group_name, (), attempts, survivors, {"reason": str(exc)})


def compose_quality_and_bytes_frontier(members, menus, label, *, preserve_assignments: bool, max_extensions: int):
    """Compare the exact binary values of member losses on a common integer scale."""
    scale = max(loss.as_integer_ratio()[1] for menu in menus for _, loss, _, _ in menu)
    roles = {}
    for member, menu in zip(members, menus, strict=True):
        options = []
        for size, loss, fmt, rung in menu:
            numerator, denominator = loss.as_integer_ratio()
            options.append(RoleAlternative(member, fmt, rung,
                numerator * (scale // denominator), size, (), (), (fmt,) if preserve_assignments else (), True))
        roles[member] = options
    result = compose_factorized_domain(label, roles, phases=None, lane="quality_and_bytes", base_ticks=(),
        initial_state=True, combine_state=lambda left, right: left and right, admits_state=bool,
        max_extensions=max_extensions)
    if result.status != "complete":
        raise ValueError(f"{label}: {result.status}: {result.refusal_detail}")
    frontier = []
    for option in result.tuples:
        assignment = dict(option.assignment)
        frontier.append((option.wire_bytes, option.loss / scale, tuple(assignment[m] for m in members)))
    work = {"fold_frontier": [len(frontier)], "surviving_per_role": list(result.surviving_per_role),
            "attempted_extensions": result.attempted_extensions}
    return sorted(frontier), work


def prune_dominated_tuples(options, axes):
    """Keep the options that no other option weakly beats on every axis and strictly beats on one.

    Every PACT cap and goal is monotone in additive axes (loss, wire, resident by rank, signed phase ticks), so a
    dominated option is never needed: the optimum and every capped optimum survive."""
    vectors = [tuple(axes(o)) for o in options]
    return [o for o, v in zip(options, vectors)
            if not any(w != v and all(a <= b for a, b in zip(w, v)) for w in vectors)]
