"""Physical operator bindings and whole-block prices in the schedule wire format."""
from __future__ import annotations

from collections import ChainMap
from collections.abc import Mapping
import copyreg
from dataclasses import dataclass, field, replace
from decimal import Decimal
from fractions import Fraction
from io import BytesIO
import pickle
from types import MappingProxyType
from uuid import uuid4

from .commingling_receipt import SiteKey
from .contract_checks import Contract
from .fused_tuple_pruner import EnumeratedTupleCandidate
from .pact_exact_v2 import CoverageError, Number, RankBytes, exact_column
from .pact_quality_resolver import QualityGap, QualityResolver, QualityScopeKey

coverage = Contract(CoverageError, "coverage_error: ")


def _read_only(table):
    return MappingProxyType(table)


@dataclass(frozen=True)
class MapTask:
    """One task of an ordered map, and its answer. ``payload`` is ``(fn, item)`` on the way out and ``(result,)`` back.

    Receipts and priced plans hold read-only maps, which Python does not pickle. The state of a task carries them as dicts
    and restores them read-only. The rule belongs to this pickler alone: nothing changes for other objects."""
    index: int
    identity: object
    payload: tuple
    invocation: bytes = b''

    def __getstate__(self):
        out = BytesIO()
        pickler = pickle.Pickler(out, pickle.HIGHEST_PROTOCOL)
        pickler.dispatch_table = ChainMap({MappingProxyType: lambda table: (_read_only, (dict(table),))}, copyreg.dispatch_table)
        pickler.dump(self.__dict__)
        return out.getvalue()

    def __setstate__(self, state):
        self.__dict__.update(pickle.loads(state))


def _answer(task):
    fn, item = task.payload
    return replace(task, payload=(fn(item),))


def checked_map(ordered_map, fn, tasks) -> list:
    """``[fn(item) for identity, item in tasks]`` on ``ordered_map``. Each answer names the position and the identity of its
    task. A map that loses, adds, repeats or moves an answer refuses here, before any result is used."""
    # One transport token binds all inputs of this call (including receipts, modes, menus and prices).
    # It survives a process map and never enters a solver result or a receipt.
    invocation = uuid4().bytes
    roster = tuple(MapTask(i, identity, (fn, item), invocation) for i, (identity, item) in enumerate(tasks))
    answers = list(ordered_map(_answer, list(roster)))
    if len(answers) != len(roster) or any(
        type(a) is not MapTask or a.invocation != invocation or a.index != t.index or a.identity != t.identity
        for a, t in zip(answers, roster)
    ):
        raise ValueError("the ordered map lost, added, repeated or moved a result")
    return [result for result, in (a.payload for a in answers)]


@dataclass(frozen=True)
class OperatorUse:
    """One receipt operator and physical module. Members follow its role_order."""
    operator: str
    module: str
    members: tuple[str, ...]


@dataclass(frozen=True)
class SlicedOperatorUse(OperatorUse):
    """The producer's contiguous wire slices in allocator member order."""
    member_wire_roles: tuple[tuple[str, ...], ...]


def _check_fused_timing(source, sites):
    coverage.require(source in ("embedding_lookup_v1", "measured_whole_tuple", "lane_additive_fused_v1", "routed_class_additive_v1", "rate_bracket_v1"), f"unknown fused timing source {source!r}")
    coverage.require(not sites, f"{source} includes the site effect. Only isolated split-reader times can declare sites")


@dataclass(frozen=True)
class BlockOption:
    """One whole-block price. Phase times exclude edge and checkpoint costs.

    For an isolated option with a site key, phase_ms sums the isolated split readers' times.
    The binder adds the site's signed residual Ψ once. Whole-tuple and fused lane prices already include it.

    resident_bytes is the whole-option total, as in the tuple pruner. A full census can supply it.
    A decoded-copy census can instead supplement an explicit non_decoded_resident price.
    """
    assignment: Mapping[str, str]
    loss: Number
    wire_bytes: int
    phase_ms: Mapping[str, Number]
    operators: tuple[OperatorUse, ...]
    resident_bytes: RankBytes | None
    scratch_peak: RankBytes
    activation_peak: RankBytes
    sites: Mapping[str, tuple[SiteKey, ...]] = field(default_factory=dict)
    non_decoded_resident: RankBytes | None = None
    time_source: str = "isolated"

    def __post_init__(self):
        if self.time_source != "isolated":
            _check_fused_timing(self.time_source, self.sites)
        # Keep a binary64 measurement distinct from the JSON decimal that prints the same way.
        def token(value):
            if isinstance(value, float):
                (n,), scale = exact_column((value,))
                return str(Fraction(n, scale))
            return str(value) if isinstance(value, (Fraction, Decimal)) else value
        object.__setattr__(self, "loss", token(self.loss))
        object.__setattr__(self, "phase_ms", {p: token(ms) for p, ms in self.phase_ms.items()})

    @classmethod
    def from_json(cls, row):
        uses = []
        for u in row["operators"]:
            fields = dict(u, members=tuple(u["members"]))
            if "member_wire_roles" in fields:
                fields["member_wire_roles"] = tuple(tuple(group) for group in fields["member_wire_roles"])
                uses.append(SlicedOperatorUse(**fields))
            else:
                uses.append(OperatorUse(**fields))
        return cls(**(row | {
            "operators": tuple(uses),
            "sites": {p: tuple((site, tuple(readers), tuple(aliases)) for site, readers, aliases in keys)
                      for p, keys in row.get("sites", {}).items()},
        }))

    @classmethod
    def menu_from_json(cls, rows):
        """One immutable block menu. Pure: a worker can build it."""
        return tuple(map(cls.from_json, rows))

    @classmethod
    def from_quality(cls, resolver: QualityResolver, scope: QualityScopeKey, fmt: str, **physical):
        price = resolver.resolve(scope.unit, fmt, scope)
        if isinstance(price, QualityGap):
            raise CoverageError(f"{scope.unit}/{fmt}: {price.reason}")
        return cls({scope.unit: fmt}, price.row["predicted_dloss"], **physical)

    @classmethod
    def from_fused(cls, candidate: EnumeratedTupleCandidate, *, phases, loss_scale, ticks_per_ms, sites=None, **physical):
        """Keep the pruner's expanded assignment and whole-tuple price, in their original units."""
        _check_fused_timing(candidate.provenance, sites)
        if any(type(s) is not int or s <= 0 for s in (loss_scale, ticks_per_ms)) or len(set(phases)) != len(phases):
            raise ValueError("fused prices require positive integer scales and unique phases")
        return cls(dict(candidate.assignment), str(Fraction(candidate.loss, loss_scale)), candidate.wire_bytes,
                   {p: str(Fraction(t, ticks_per_ms)) for p, t in zip(phases, candidate.phase_ticks, strict=True)},
                   resident_bytes=candidate.resident_bytes, time_source=candidate.provenance, **physical)
