"""Load exact latency prices and persistent allocations for one physical workload.

A phase identifies one M, batch size and context length. Site keys include the ordered
reader options and their activation aliases. Edge keys include the physical edge
and both executed launch pairs. A checkpoint key is the exact active-family set.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from functools import cached_property, lru_cache
from itertools import product
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, TypeVar

from .contract_checks import Contract, unique_json_object
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex
from .staged_manifest import open_regular
from .activation_operators import FP8_T2, candidate_format, e2m1_multiclass_supported, resolve_activation_contract

__all__ = [
    "COMMINGLING_RECEIPT_SCHEMA", "E4M3_LAYOUT_EVIDENCE", "EdgeKey", "LaunchPair", "PhaseKeys", "SiteKey",
    "BoundaryRow", "CheckpointRow", "ComminglingReceipt", "ComminglingScope", "CoverageReport", "EvidenceRef",
    "FusedAdditiveModel", "RateBracketModel", "RoutedClassAdditiveModel", "FusedControl", "HeldOutTuple", "LatencyPrice", "OperatorScope", "Phase",
    "ResidentInventoryRow", "SiteRow", "TensorOwner", "classify_interval", "exact_ms", "exact_receipt_json",
    "load_commingling_penalties", "verify_coverage",
]

COMMINGLING_RECEIPT_SCHEMA = "prismaquant.commingling_penalties.v1"
LaunchPair = tuple[str, str]  # Executed symbol and decoder, in trace order.
EdgeKey = tuple[str, LaunchPair, LaunchPair]
SiteKey = tuple[str, tuple[str, ...], tuple[str, ...]]
K = TypeVar("K")
PhaseKeys = Mapping[str, Iterable[K]] | Iterable[K]
check = Contract(prefix="commingling: ")
_E4M3 = "TESSERA_E4M3_K1"
_DECODED = ("decoded.weight", "decoded.scale")
_LAYOUT_COMMIT = "e89757b9e39866dd253ca76215c112226724921f"
E4M3_LAYOUT_EVIDENCE = f"pinned_e4m3_prefill_layout@{_LAYOUT_COMMIT[:8]}"


def exact_receipt_json(raw: bytes) -> Any:
    try:
        return json.loads(raw, parse_float=Decimal, parse_constant=check.fail,
                          object_pairs_hook=unique_json_object(lambda key: ValueError(f"duplicate JSON key {key}")))
    except InvalidOperation as exc:
        raise check.exception("JSON decimal exponent exceeds Decimal's range") from exc


def _exact_decimal(value: Any, *, max_adjusted: int) -> Fraction:
    if type(value) is str:
        check.require(re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", value),
                      f"invalid decimal {value!r}")
    check.require(type(value) in (int, str, Decimal), f"expected a decimal, got {value!r}")
    try:
        decimal = Decimal(value)
    except InvalidOperation as exc:
        raise check.exception(f"invalid decimal {value!r}") from exc
    check.require(decimal.is_finite(), f"expected a finite decimal, got {value!r}")
    check.require(abs(decimal.adjusted()) <= max_adjusted and decimal.as_tuple().exponent >= -24,
                  "decimal exponent outside supported range")
    return Fraction(decimal)


def exact_ms(value: Any) -> Fraction:
    """Read milliseconds with an adjusted exponent in [-12, 12] and at most 24 decimal places."""
    return _exact_decimal(value, max_adjusted=12)


def _tick_integer(value: Any) -> int:
    # At 10**18 ticks per millisecond, a time with adjusted exponent 12 has tick exponent 30.
    price = _exact_decimal(value, max_adjusted=30)
    check.require(price.denominator == 1, f"fractional ticks {value!r}")
    return price.numerator


def _record_fields(cls, value):
    return dict(check.exact_mapping(value, keys=frozenset(f.name for f in fields(cls) if not f.metadata.get("derived")), where=cls.__name__))


def _bound_label(value, names, label):
    name = check.string(value, where=label)
    check.require(name in names, f"unknown {label} {name!r}")
    return name


def _row_array(value, label):
    check.require(isinstance(value, (list, tuple)), f"{label} must be an array")
    return value


def _distinct(values, label, *, allow_empty=False):
    values = tuple(values)
    check.require(values or allow_empty, f"empty {label}")
    check.require(len(set(values)) == len(values), f"duplicate {label}")
    return values


def _names_in(value, label, *, allow_empty=False):
    return _distinct((check.string(v, where=label) for v in _row_array(value, label)),
                     label, allow_empty=allow_empty)


def _receipt_map(raw, label, parse):
    return MappingProxyType({check.string(k, where=label): parse(v)
                             for k, v in check.mapping(raw, where=label).items()})


def _launch_pair(raw) -> LaunchPair:
    check.require(len(_row_array(raw, "launch pair")) == 2, "expected [symbol, decoder]")
    return check.string(raw[0], where="symbol"), check.string(raw[1], where="decoder")


def _positive_coordinate(value, label):
    check.require(type(value) is int and value > 0, f"{label} must be a positive integer")
    return value


def _scope_mapping(value):
    omitted = ()
    if isinstance(value, OperatorScope):
        if value.activation_contract is None or value.activation_contract == resolve_activation_contract(value.family):
            omitted = ("activation_contract",)
        if not value.reference_scale_group_k:
            omitted += ("reference_scale_group_k",)
        if value.default_scale_group_k is None:
            omitted += ("default_scale_group_k",)
    elif isinstance(value, ComminglingScope):
        omitted = tuple(k for k in ("serving_source_sha256", "runtime_image") if getattr(value, k) is None)
        if value.graph_mode == "none":
            omitted = (*omitted, "graph_mode")
    if is_dataclass(value):
        value = vars(value)
    if isinstance(value, Mapping):
        return {key: _scope_mapping(item) for key, item in value.items() if key not in omitted}
    return value


def _normalize_raw_scope(value):
    if isinstance(value, ComminglingScope):
        return _scope_mapping(value)
    if not isinstance(value, Mapping):
        return value
    operators = value.get("operators")
    if not isinstance(operators, Mapping):
        return value
    normalized = {}
    for label, op in operators.items():
        if isinstance(op, Mapping) and "activation_contract" in op:
            family = op.get("family")
            contract = op.get("activation_contract")
            if contract is None or (family in _receipt_families()
                                    and contract == resolve_activation_contract(family)):
                op = {k: v for k, v in op.items() if k != "activation_contract"}
        normalized[label] = op
    return {**{k: v for k, v in value.items()
               if (k not in ("serving_source_sha256", "runtime_image") or v is not None)
               and not (k == "graph_mode" and v in (None, "none"))},
            "operators": normalized}


def _scope_match(actual, expected, path="scope"):
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        check.exact_mapping(expected, keys=frozenset(actual), where=path)
        for key in actual:
            _scope_match(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(actual, (list, tuple)) and isinstance(expected, (tuple, list)):
        check.require(len(actual) == len(expected), f"{path} differs from expected_scope")
        for i, (left, right) in enumerate(zip(actual, expected)):
            _scope_match(left, right, f"{path}[{i}]")
    else:
        check.require(type(actual) is type(expected) and actual == expected, f"{path} differs from expected_scope")


@dataclass(frozen=True)
class EvidenceRef:
    path: str
    byte_count: int
    sha256: str

    @classmethod
    def read(cls, raw, directory, *, evidence_root: Path | None = None):
        ref = cls(**_record_fields(cls, raw))
        check.string(ref.path, where="evidence.path")
        _positive_coordinate(ref.byte_count, "evidence.byte_count")
        check.sha256(ref.sha256, where="evidence.sha256")
        size_error = f"evidence.byte_count mismatch at {ref.path}"
        try:
            path = (directory / ref.path).resolve()
            if evidence_root is not None:
                check.require(path.is_relative_to(Path(evidence_root).resolve()), f"evidence outside evidence_root: {ref.path}")
            with os.fdopen(open_regular(path), "rb") as stream:
                check.require(os.fstat(stream.fileno()).st_size == ref.byte_count, size_error)
                data = stream.read(ref.byte_count + 1)
        except (OSError, RuntimeError) as exc:
            raise check.exception(f"cannot read evidence at {ref.path}: {exc}") from exc
        check.require(len(data) == ref.byte_count, size_error)
        check.require(bytes_sha256hex(data) == ref.sha256, f"evidence.sha256 mismatch at {ref.path}")
        return ref, data


@dataclass(frozen=True)
class Phase:
    M: int
    batch_size: int | None
    context_length: int | None

    @property
    def single_token_decode(self) -> bool:
        return self.M == self.batch_size


def _role_key(role: str, structure: str) -> str:
    if structure == "routed_moe":
        match = re.search(r"(?:^|\.)([0-9]+\.[^.]+)$", role)
        return match[1] if match else role
    return role.rsplit(".", 1)[-1]


def _role_belongs_to_module(role: str, module: str, structure: str) -> bool:
    key = _role_key(role, structure)
    if role == key:
        return True
    if not role.endswith("." + key):
        return False
    prefix = role[:-(len(key) + 1)]
    parent = module.rpartition(".")[0]
    return prefix == module or (bool(parent) and prefix == parent)


def role_names_match(first: str, second: str, structure: str, *, module: str | None = None) -> bool:
    if module is not None and not (_role_belongs_to_module(first, module, structure)
                                   and _role_belongs_to_module(second, module, structure)):
        return False
    if first == second:
        return True
    key = _role_key(first, structure)
    return key == _role_key(second, structure) and (first == key or second == key)


def role_permutation(
    target_roles: Sequence[str], source_roles: Sequence[str], structure: str, *, module: str | None = None,
) -> tuple[int, ...] | None:
    if len(target_roles) != len(source_roles):
        return None
    if module is not None and not all(_role_belongs_to_module(r, module, structure)
                                      for r in (*target_roles, *source_roles)):
        return None
    if tuple(target_roles) == tuple(source_roles):
        return tuple(range(len(target_roles)))
    if set(target_roles) == set(source_roles):
        index = {role: i for i, role in enumerate(source_roles)}
        return tuple(index[role] for role in target_roles)
    target_keys = [_role_key(role, structure) for role in target_roles]
    source_keys = [_role_key(role, structure) for role in source_roles]
    if len(set(target_keys)) != len(target_roles) or len(set(source_keys)) != len(source_roles):
        return None
    index = {key: i for i, key in enumerate(source_keys)}
    perm = []
    for role, key in zip(target_roles, target_keys, strict=True):
        j = index.get(key)
        if j is None or not role_names_match(role, source_roles[j], structure, module=module):
            return None
        perm.append(j)
    return tuple(perm)


class ScaleRung(NamedTuple):
    q256: int
    scale_group_k: int
    explicit: bool = True


def rate_of(rung):
    return rung.q256 if isinstance(rung, ScaleRung) else rung


def scale_of(rung, *, default=16):
    return rung.scale_group_k if isinstance(rung, ScaleRung) else default


@dataclass(frozen=True)
class OperatorScope:
    """Module instances with the same rank-local shape, role order and dispatch."""
    rank: int
    modules: tuple[str, ...]
    family: str
    structure: str
    quantizer: str
    role_order: tuple[str, ...]
    role_rows: tuple[int, ...]
    columns: int
    reference_rungs: tuple[int, ...]
    alias: str
    launches: Mapping[str, LaunchPair]
    activation_contract: str | None = None
    reference_scale_group_k: tuple[int | None, ...] = ()
    default_scale_group_k: int | None = None

    @property
    def format_scope(self):
        return self.family, self.coordinates, self.activation_contract

    def rung(self, q, k):
        if k:
            return ScaleRung(q, k)
        return ScaleRung(q, self.default_scale_group_k, False) if self.default_scale_group_k else q

    @property
    def coordinates(self):
        if not self.reference_scale_group_k and not self.default_scale_group_k:
            return self.reference_rungs
        groups = self.reference_scale_group_k or (None,) * len(self.reference_rungs)
        return tuple(map(self.rung, self.reference_rungs, groups))

    @property
    def formats(self):
        return tuple(map(self.format_for, self.coordinates))

    def format_for(self, rung):
        return candidate_format(f"{self.family}_R{rate_of(rung)}", self.activation_contract,
                                scale_group_k=rung.scale_group_k if isinstance(rung, ScaleRung) and rung.explicit else None)

    def candidate(self, rung):
        if self.reference_scale_group_k:
            matches = {q for q in self.coordinates if rate_of(q) == rung}
            if matches:
                check.require(len(matches) == 1, "ambiguous scale_group_k for rate")
                rung = matches.pop()
        return self.format_for(rung)

    @classmethod
    def parse(cls, raw):
        d = _record_fields(cls, {"activation_contract": None, "reference_scale_group_k": (),
                                 "default_scale_group_k": None, **check.mapping(raw, where=cls.__name__)})
        check.require(d["structure"] in ("dense", "routed_moe"), "invalid operator structure")
        family = _bound_label(d["family"], (*_receipt_families(), "stock"), "operator family")
        operator = d["activation_contract"]
        if family == "stock":
            check.require(operator is None, "stock operator cannot declare Tessera activation_contract")
        else:
            try:
                d["activation_contract"] = resolve_activation_contract(family, operator)
            except (KeyError, ValueError) as exc:
                raise check.exception(str(exc)) from exc
        for key in ("quantizer", "alias"):
            check.string(d[key], where=key)
        for key in ("modules", "role_order"):
            d[key] = _names_in(d[key], key)
        for key in ("role_rows", "reference_rungs"):
            d[key] = tuple(_positive_coordinate(x, key) for x in _row_array(d[key], key))
            check.require(len(d[key]) == len(d["role_order"]), f"{key} differs from role_order width")
        if "default_scale_group_k" in raw:
            check.require(family == "TESSERA_E2M1_K2" and d["default_scale_group_k"] is not None, "invalid default_scale_group_k")
            candidate_format(f"{family}_R{d['reference_rungs'][0]}", scale_group_k=d["default_scale_group_k"])
        if "reference_scale_group_k" in raw:
            groups = tuple(_row_array(d["reference_scale_group_k"], "reference_scale_group_k"))
            check.require(family in ("TESSERA_E2M1_K2", "TESSERA_E4M3_K1") and len(groups) == len(d["role_order"]) and any(groups),
                          "invalid reference_scale_group_k")
            for q, k in zip(d["reference_rungs"], groups):
                candidate_format(f"{family}_R{q}", scale_group_k=k)
            if family == "TESSERA_E4M3_K1" and d["structure"] == "routed_moe":
                from .activation_operators import require_routed_scale_groups

                require_routed_scale_groups(groups, family)
            d["reference_scale_group_k"] = groups
        _positive_coordinate(d["columns"], "columns")
        d["launches"] = _receipt_map(d["launches"], "launches", _launch_pair)
        return cls(**d)


@dataclass(frozen=True)
class ComminglingScope:
    checkpoint_kind: str
    checkpoint_sha256: str
    profile_sha256: str
    runtime_image_digest: str
    tessera_commit: str
    contract_sha256: str
    kernel_build_sha256: str
    tessera_serve_mode: str
    tessera_e4m3_decode_once: Literal["unset", "0", "1"]
    forward_compiled: bool
    execution_mode: str
    runtime_flags: Mapping[str, str]
    tensor_parallel: int
    rank_ownership: tuple[str, ...]
    structure: str
    phases: Mapping[str, Phase]
    operators: Mapping[str, OperatorScope]
    fixed_launches: Mapping[str, tuple[LaunchPair, ...]]
    routing_trace_sha256: str | None
    routing_histogram: Mapping[str, int]
    timing_rule: str
    protocol_sha256: str
    workload_denominator: str
    required_fused_strata: tuple[str, ...]
    serving_source_sha256: str | None = None
    runtime_image: str | None = None
    graph_mode: str = "none"

    def digest(self) -> str:
        """Hash the serving scope with the receipt's canonical JSON encoding."""
        return DIRECT_ASCII_STRICT.sha256(_scope_mapping(self))

    @classmethod
    def parse(cls, raw):
        d = _record_fields(cls, {"serving_source_sha256": None, "runtime_image": None, "graph_mode": "none",
                                 **check.mapping(raw, where=cls.__name__)})
        check.require(d["checkpoint_kind"] in ("checkpoint", "operator_fixture"), "unknown checkpoint_kind")
        for key in ("checkpoint_sha256", "profile_sha256", "contract_sha256", "kernel_build_sha256", "protocol_sha256"):
            check.sha256(d[key], where=key)
        check.string(d["runtime_image_digest"], where="runtime_image_digest", pattern=re.compile("sha256:[0-9a-f]{64}"))
        if d["runtime_image"] is not None:
            check.require(check.string(d["runtime_image"], where="runtime_image").endswith("@" + d["runtime_image_digest"]),
                          "serving image differs from its digest")
        check.string(d["tessera_commit"], where="tessera_commit", pattern=re.compile("[0-9a-f]{40}"))
        if d["serving_source_sha256"] is not None:
            check.sha256(d["serving_source_sha256"], where="serving_source_sha256")
        check.require(d["tessera_serve_mode"] in ("resident", "streamed"), "invalid tessera_serve_mode")
        check.require(d["tessera_e4m3_decode_once"] in ("unset", "0", "1"), "invalid tessera_e4m3_decode_once")
        check.require(type(d["forward_compiled"]) is bool, "invalid forward_compiled")
        check.require(not (d["tessera_e4m3_decode_once"] == "1"
                           and d["tessera_serve_mode"] == "resident"
                           and (d["forward_compiled"] or d["execution_mode"] == "compiled")),
                      "tessera_e4m3_decode_once conflicts with forward_compiled or compiled execution_mode")
        d["runtime_flags"] = _receipt_map(d["runtime_flags"], "runtime_flags", lambda v: check.string(v, where="flag"))
        check.require(not {"TESSERA_SERVE_MODE", "TESSERA_E4M3_DECODE_ONCE"}.intersection(d["runtime_flags"]),
                      "runtime_flags repeats an explicit scope flag")
        check.require(d["execution_mode"] in ("eager", "compiled", "cuda_graph"), "invalid execution_mode")
        check.require(d["graph_mode"] in ("none", "full_replay"), "invalid graph_mode")
        check.require(d["execution_mode"] != "eager" or d["graph_mode"] == "none",
                      "eager execution_mode requires graph_mode='none'")
        check.require(d["structure"] in ("dense", "routed_moe"), "invalid structure")
        for key in ("timing_rule", "workload_denominator"):
            check.string(d[key], where=key)
        _positive_coordinate(d["tensor_parallel"], "tensor_parallel")
        d["rank_ownership"] = _names_in(d["rank_ownership"], "rank_ownership")
        check.require(len(d["rank_ownership"]) == d["tensor_parallel"], "rank_ownership differs from tensor_parallel")
        d["phases"] = _receipt_map(d["phases"], "phases", lambda p: Phase(**_record_fields(Phase, p)))
        for phase in d["phases"].values():
            _positive_coordinate(phase.M, "M")
            for key in ("batch_size", "context_length"):
                value = getattr(phase, key)
                if value is not None or d["checkpoint_kind"] == "checkpoint":
                    _positive_coordinate(value, key)
        _distinct(d["phases"].values(), "phase coordinates")
        d["operators"] = _receipt_map(d["operators"], "operators", OperatorScope.parse)
        owners = []
        for op in d["operators"].values():
            check.require(d["structure"] == "routed_moe" or op.structure == "dense", "routed operator in a dense scope")
            check.integer(op.rank, where="operator rank", minimum=0, maximum=d["tensor_parallel"] - 1)
            check.require(op.launches.keys() == d["phases"].keys(), "operator launches differ from phases")
            check.require(
                not (d["tessera_e4m3_decode_once"] == "1" and op.structure == "dense"
                     and op.family == _E4M3 and op.activation_contract == FP8_T2),
                "tessera_e4m3_decode_once=1 is unsupported for two-term dense E4M3",
            )
            owners.extend((op.rank, module, *op.format_scope) for module in op.modules)
        _distinct(owners, "rank/module/format")
        d["fixed_launches"] = _receipt_map(d["fixed_launches"], "fixed_launches", lambda pairs:
            _distinct(map(_launch_pair, _row_array(pairs, "fixed_launches")), "fixed launch", allow_empty=True))
        check.require(d["fixed_launches"].keys() == d["phases"].keys(), "fixed_launches differ from phases")
        d["routing_histogram"] = _receipt_map(d["routing_histogram"], "routing_histogram", lambda n:
            check.integer(n, where="routing_histogram count", minimum=0))
        if d["structure"] == "routed_moe":
            check.sha256(d["routing_trace_sha256"], where="routing_trace_sha256")
            check.require(sum(d["routing_histogram"].values()) > 0, "empty routing_histogram for routed_moe")
        else:
            check.require(d["routing_trace_sha256"] is None and not d["routing_histogram"], "dense routing trace/histogram")
        d["required_fused_strata"] = _names_in(d["required_fused_strata"], "required_fused_strata", allow_empty=True)
        return cls(**d)


def classify_interval(estimate: int, interval: tuple[int, int] | None, band: int | None):
    """The two endpoints of the equivalence band belong to the zero region."""
    if interval is not None:
        check.require(len(interval) == 2 and interval[0] <= estimate <= interval[1], "invalid interval_ticks")
    if band is not None:
        check.require(band >= 0, "negative A/A band")
        if interval is not None:
            lo, hi = interval
            if -band <= lo and hi <= band:
                return "equivalent_zero", 0
            if hi < -band or lo > band:
                return "resolved_nonzero", estimate
    return "hold", None


@dataclass(frozen=True)
class LatencyPrice:
    estimate_ticks: int
    interval_ticks: tuple[int, int] | None
    aa_band_ticks: int | None
    evidence: str
    aa_evidence: str | None
    status: str
    admitted_ticks: int | None

    @classmethod
    def parse(cls, raw, evidence):
        d = _record_fields(cls, raw)
        _bound_label(d["evidence"], evidence, "price evidence")
        estimate = d["estimate_ticks"] = _tick_integer(d["estimate_ticks"])
        interval, band = d["interval_ticks"], d["aa_band_ticks"]
        if interval is not None:
            interval = d["interval_ticks"] = tuple(map(_tick_integer, _row_array(interval, "interval_ticks")))
        if band is not None:
            band = d["aa_band_ticks"] = _tick_integer(band)
            _bound_label(d["aa_evidence"], evidence, "aa_evidence")
        else:
            check.require(d["aa_evidence"] is None, "aa_evidence requires an A/A band")
        status, admitted = classify_interval(estimate, interval, band)
        if d["admitted_ticks"] is not None:
            d["admitted_ticks"] = _tick_integer(d["admitted_ticks"])
        check.require(d["status"] == status, f"status contradicts interval and A/A band: expected {status}")
        check.require(d["admitted_ticks"] == admitted, f"admitted_ticks must equal {admitted}")
        return cls(**d)


@dataclass(frozen=True)
class SiteRow:
    phase: str
    site: str
    readers: tuple[str, ...]  # Ordered operator bindings. Repeated labels in aliases share a quantizer.
    aliases: tuple[str, ...]
    price: LatencyPrice

    @property
    def key(self) -> SiteKey:
        return self.site, self.readers, self.aliases


@dataclass(frozen=True)
class BoundaryRow:
    phase: str
    edge: str
    left: LaunchPair
    right: LaunchPair
    price: LatencyPrice

    @property
    def key(self) -> EdgeKey:
        return self.edge, self.left, self.right


@dataclass(frozen=True)
class CheckpointRow:
    phase: str
    active_set: frozenset[str]
    price: LatencyPrice

    @property
    def key(self):
        return self.active_set


def _latency_rows(kind, raw, scope, evidence, models=()):
    rows = []
    for item in _row_array(raw, kind.__name__):
        d = _record_fields(kind, item)
        phase = _bound_label(d["phase"], scope.phases, "phase")
        d["price"] = LatencyPrice.parse(d["price"], evidence)
        if kind is BoundaryRow:
            check.string(d["edge"], where="edge")
            lanes = {op.launches[phase] for op in scope.operators.values()} | set(scope.fixed_launches[phase])
            lanes.update(m.lane for m in models if m.phase == phase)
            for side in ("left", "right"):
                d[side] = _launch_pair(d[side])
                check.require(d[side] in lanes, f"{side} symbol/decoder outside phase {phase}")
        elif kind is SiteRow:
            check.string(d["site"], where="site")
            for key in ("readers", "aliases"):
                d[key] = tuple(check.string(v, where=key) for v in _row_array(d[key], key))
            check.require(len(d["readers"]) == len(d["aliases"]) >= 2, "site readers/aliases differ")
            check.require(set(d["readers"]) <= scope.operators.keys(), "unknown site reader")
            readers = [scope.operators[label] for label in d["readers"]]
            check.require(len({(r.rank, r.alias) for r in readers}) == 1, "site readers do not share an input alias")
            quantizers = {(alias, r.quantizer, r.activation_contract)
                          for alias, r in zip(d["aliases"], readers, strict=True)}
            check.require(len(quantizers) == len(set(d["aliases"])), "quantizer alias crosses activation contracts")
        else:
            d["active_set"] = frozenset(_names_in(d["active_set"], "active_set", allow_empty=True))
            check.require(d["active_set"] <= {op.family for op in scope.operators.values()}, "unknown active_set family")
        rows.append(kind(**d))
    _distinct(((r.phase, r.key) for r in rows), kind.__name__, allow_empty=True)
    return tuple(rows)


@dataclass(frozen=True)
class FusedControl:
    rung: int
    delta_ticks: int
    lane: LaunchPair


@dataclass(frozen=True)
class HeldOutTuple:
    stratum: str
    q: tuple[int, ...]
    lane: LaunchPair
    observed_interval_ticks: tuple[int, int]
    aa_band_ticks: int
    aa_evidence: str


def _rungs(values):
    return tuple(_positive_coordinate(v, "rung") for v in _row_array(values, "rungs"))


def _duration(ticks, phase):
    check.require(ticks >= int(phase.single_token_decode), "invalid absolute timing for this phase")
    return ticks


def _controls(raw, domain, lane, ref, reference_ticks, phase):
    controls = {}
    for sample in _row_array(raw, "role controls"):
        term = _record_fields(FusedControl, sample)
        q = _positive_coordinate(term["rung"], "rung")
        check.require(q not in controls, "duplicate fused role controls")
        check.require(_launch_pair(term["lane"]) == lane, "fused control lane crossing")
        delta = _tick_integer(term["delta_ticks"])
        _duration(reference_ticks + delta, phase)
        controls[q] = FusedControl(q, delta, lane)
    check.require(controls.keys() == set(domain), "incomplete fused role controls")
    if ref is not None:
        check.require(ref in controls and controls[ref].delta_ticks == 0, "invalid reference delta")
    return MappingProxyType(controls)


def _trials(raw, evidence, phase):
    held_out = []
    for trial in _row_array(raw, "held_out"):
        t = _record_fields(HeldOutTuple, trial)
        interval = tuple(map(_tick_integer, _row_array(t["observed_interval_ticks"], "observed_interval_ticks")))
        band = _tick_integer(t["aa_band_ticks"])
        check.require(len(interval) == 2 and int(phase.single_token_decode) <= interval[0] <= interval[1], "invalid held-out interval")
        _bound_label(t["aa_evidence"], evidence, "held-out A/A evidence")
        check.require(band >= 0, "negative held-out A/A band")
        held_out.append(HeldOutTuple(check.string(t["stratum"], where="stratum"), _rungs(t["q"]),
                                     _launch_pair(t["lane"]), interval, band, t["aa_evidence"]))
    return tuple(held_out)


def _timing_capture(document, table, model):
    rows = check.mapping(document, where="timing evidence").get(table, [])
    matches = [r for r in _row_array(rows, table) if (r.get("operator"), r.get("phase")) == (model.operator, model.phase)
               and _launch_pair(r.get("lane")) == model.lane and (table != "held_out" or r.get("kind") == model.kind)]
    check.require(len(matches) == 1, f"missing or duplicate {table} capture")
    return matches[0]


def _residual(trial, predicted):
    lo, hi = trial.observed_interval_ticks
    check.require(predicted - trial.aa_band_ticks <= lo and hi <= predicted + trial.aa_band_ticks,
                  f"held-out {trial.stratum} residual exceeds its A/A band")


def _check_held_out_strata(held_out, scope):
    check.require(held_out and {t.stratum for t in held_out} == set(scope.required_fused_strata),
                  "missing or unknown held-out stratum")
    check.require(len({(t.stratum, t.aa_evidence, t.aa_band_ticks) for t in held_out}) == len(scope.required_fused_strata),
                  "held-out A/A band differs within a stratum")
    _distinct(((t.stratum, t.q) for t in held_out), "held-out tuple in stratum")


@dataclass(frozen=True)
class FusedAdditiveModel:
    """Add one measured role delta to the reference time for each role in the bound operator."""
    kind: str
    operator: str
    phase: str
    lane: LaunchPair
    predicate: str
    reference_tuple: tuple[int, ...]
    reference_ticks: int
    covered_rungs: tuple[tuple[int, ...], ...]
    role_deltas: tuple[Mapping[int, FusedControl], ...]
    held_out: tuple[HeldOutTuple, ...]
    evidence: str

    def ticks_for(self, q, *, lane: LaunchPair) -> int:
        """The predicate requires the executed lane and a covered rung at each role."""
        check.require(lane == self.lane, "fused lane crossing")
        check.require(len(q) == len(self.covered_rungs), "fused tuple width differs from role_order")
        total = self.reference_ticks
        for rung, controls in zip(q, self.role_deltas):
            check.require(type(rung) is int and rung in controls, f"fused rung {rung!r} outside covered_rungs")
            total += controls[rung].delta_ticks
        return total

    def verify_controls(self, evidence, scope):
        """Read absolute single-role measurements from the authenticated fit capture."""
        capture = _timing_capture(evidence, "dense_controls", self)
        check.require(tuple(capture["role_order"]) == scope.operators[self.operator].role_order, "dense control role order differs")
        observed = {}
        for row in _row_array(capture["observations"], "dense control observations"):
            q = _rungs(row["rungs"])
            check.require(q not in observed, "duplicate dense control observation")
            observed[q] = _duration(_tick_integer(row["ticks"]), scope.phases[self.phase])
        expected = {self.reference_tuple[:i] + (q,) + self.reference_tuple[i+1:]: self.reference_ticks + term.delta_ticks
                    for i, terms in enumerate(self.role_deltas) for q, term in terms.items()}
        check.require(observed == expected, "dense control timings differ from measured role rungs")

    @classmethod
    def parse(cls, raw, scope, evidence):
        d = _record_fields(cls, raw)
        check.require(d["kind"] == "lane_additive_fused_v1" and d["predicate"] == "executed_lane_and_role_rungs_v1",
                      "unknown fused model or lane predicate")
        _bound_label(d["evidence"], evidence, "fused evidence")
        op = scope.operators[_bound_label(d["operator"], scope.operators, "fused operator")]
        _bound_label(d["phase"], scope.phases, "fused phase")
        d["lane"] = _launch_pair(d["lane"])
        check.require(d["lane"] == op.launches.get(d["phase"]), "fused reference lane differs from phase dispatch")

        d["reference_tuple"] = _rungs(d["reference_tuple"])
        check.require(op.structure == "dense" and len(op.role_order) >= 2 and d["reference_tuple"] == op.reference_rungs, "invalid fused reference_tuple")
        d["reference_ticks"] = _tick_integer(d["reference_ticks"])
        check.require(d["reference_ticks"] > 0, "invalid fused reference_ticks")
        domains = d["covered_rungs"] = tuple(_distinct(_rungs(v), "covered rung") for v in _row_array(d["covered_rungs"], "covered_rungs"))
        controls = _row_array(d["role_deltas"], "role_deltas")
        check.require(len(controls) == len(domains) == len(op.role_order), "role domain differs from role_order")
        role_deltas = []
        for domain, ref, measured in zip(domains, op.reference_rungs, controls):
            role_deltas.append(_controls(measured, domain, d["lane"], ref, d["reference_ticks"], scope.phases[d["phase"]]))
        min_fused = d["reference_ticks"] + sum(min(t.delta_ticks for t in terms.values()) for terms in role_deltas)
        check.require(min_fused >= 0, "negative runtime in the fused domain")
        check.require(not scope.phases[d["phase"]].single_token_decode or min_fused > 0,
                      f"{d['phase']}: isolated decode timing must be positive")
        d["role_deltas"] = tuple(role_deltas)
        held_out = d["held_out"] = _trials(d["held_out"], evidence, scope.phases[d["phase"]])
        model = cls(**d)
        _check_held_out_strata(held_out, scope)
        mixed_control = any(len(set(q)) > 1 and sum(a != b for a, b in zip(q, op.reference_rungs)) >= 2
                            for q in product(*domains))
        for trial in held_out:
            predicted = model.ticks_for(trial.q, lane=trial.lane)
            check.require((not mixed_control or len(set(trial.q)) > 1) and sum(q != r for q, r in zip(trial.q, op.reference_rungs)) >= 2,
                          "held-out tuple must be mixed and independent of single-role controls")
            _residual(trial, predicted)
        return model


def require_pricing_pin(scope):
    from .tessera_serving_runtime_pin import load_tessera_serving_runtime_pin, require_pinned_tessera_runtime

    pin = load_tessera_serving_runtime_pin()
    require_pinned_tessera_runtime(pin)
    check.require(scope.contract_sha256 == pin.contract_sha256, "pricing scope differs from the Tessera runtime pin")
    if scope.tessera_commit != pin.commit:
        from .tessera_runtime_contract import installed_runtime_snapshot
        cells = [c for c in installed_runtime_snapshot().eligibility.cells if c.runtime_image == scope.runtime_image]
        check.require(cells and scope.serving_source_sha256 and all(c.runtime_exact_image_only
                      and (c.runtime_tessera_commit, c.runtime_serving_source_sha256) ==
                          (scope.tessera_commit, scope.serving_source_sha256) for c in cells),
                      "pricing scope differs from the Tessera runtime pin")


def _model_fields(cls, raw, scope, evidence, kind, predicate):
    require_pricing_pin(scope)
    d = _record_fields(cls, raw)
    check.require((d["kind"], d["predicate"]) == (kind, predicate), "unknown timing model or predicate")
    op = scope.operators[_bound_label(d["operator"], scope.operators, "operator")]
    _bound_label(d["phase"], scope.phases, "phase")
    _bound_label(d["evidence"], evidence, "model evidence")
    d["lane"] = _launch_pair(d["lane"])
    d["held_out"] = _trials(d["held_out"], evidence, scope.phases[d["phase"]])
    return d, op


@lru_cache(maxsize=1)
def _pricing_metadata():
    from .lane_eligibility import _allowable_rung_tables
    from .tessera_runtime_contract import installed_runtime_snapshot

    snapshot = installed_runtime_snapshot()
    snapshot.require_exact_pin()
    rates = {family: _allowable_rung_tables(row, family) for family, row in snapshot.published_formats.items()}
    launches = defaultdict(set)
    for cell in snapshot.eligibility.cells:
        if cell.structure == "routed_moe":
            launches[cell.activation_contract].update(cell.executes)
    return rates, launches


def _admit_rungs(op, domain):
    admit_family_rungs(op.family, op.structure, getattr(op, "activation_contract", None), domain)


@lru_cache(maxsize=1)
def _receipt_families():
    from .tessera_legal_domain import CONTROL_FAMILIES, PRIMARY_FAMILIES

    return (*PRIMARY_FAMILIES, *CONTROL_FAMILIES)


def admit_family_rungs(family, structure, activation_contract, domain):
    from tessera.window_layout import WINDOW_GEMM_RATE_MAX
    from tessera.fragment_rates import FRAGMENT_RATES
    from tessera.metadata import FP8_T2
    from .tessera_formats import tessera_served_wire_recipe, validate_body_rate_q256

    tables = _pricing_metadata()[0].get(family, {})
    for q in set(domain):
        check.require(q in tables, f"rung {q} outside family allowable_rungs")
        if structure == "routed_moe":
            check.require(max(tables[q]) <= WINDOW_GEMM_RATE_MAX, f"unsupported routed rung {q}")
        recipe = tessera_served_wire_recipe(family, q, structure=structure, refuse_unattested=False)
        validate_body_rate_q256(family, q, recipe=recipe)
        if structure == "routed_moe" and activation_contract == FP8_T2:
            check.require(q % 256 == 0 and q // 256 in FRAGMENT_RATES, f"unsupported fragment rung {q}")


# The contract uses the uniform symbol as the census alias for the class launch.
_WINDOW_CLASS_SYMBOL = "tessera::routed_window_classes"


@lru_cache(maxsize=1)
def _window_decoders():
    from tessera.metadata import BF16_ACTIVATION_CONTRACT, FP8_ACTIVATION_CONTRACT
    launches = _pricing_metadata()[1]
    return {(symbol, decoder): (contract, library)
            for contract, library, decoder in (
                (BF16_ACTIVATION_CONTRACT, "value", "native_routed_window_classes_bf16"),
                (FP8_ACTIVATION_CONTRACT, "e4m3mma", "native_routed_window_classes_e4m3mma"),
                (FP8_ACTIVATION_CONTRACT, "e4m3", "native_routed_window_classes"))
            for symbol, observed in launches[contract]
            if observed == decoder or (library == "e4m3" and observed == "native_routed_fused_window")}


@lru_cache(maxsize=32)
def _window_uniform(lane):
    if lane in _window_decoders():
        return True
    if lane[0] == _WINDOW_CLASS_SYMBOL and any(decoder == lane[1] for _, decoder in _window_decoders()):
        return False
    return None


def is_rdna_routed_lane(lane) -> bool:
    """True when a launch pair targets the RDNA register-direct routed lane."""
    return (isinstance(lane, (tuple, list)) and len(lane) == 2
            and isinstance(lane[0], str) and isinstance(lane[1], str)
            and (lane[0].startswith("tessera::rdna_regdirect_") or lane[1].startswith("native_rdna_regdirect_")))


def _routed_library(lane, contract, *, uniform):
    from tessera.metadata import FP8_T2, NVFP4_ACTIVATION_CONTRACT, NVFP4_T2
    from tessera.regdirect_launch import REGDIRECT_T2_PAIR

    if contract == FP8_T2:
        check.require(lane == REGDIRECT_T2_PAIR, "wrong register-direct launch")
        return None
    if contract in (NVFP4_ACTIVATION_CONTRACT, NVFP4_T2):
        check.require(uniform and lane in _pricing_metadata()[1][contract], "wrong E2M1 routed launch")
        return None
    libraries = {library for (_, decoder), (activation, library) in _window_decoders().items()
                 if activation == contract and decoder == lane[1]}
    check.require(_window_uniform(lane) is uniform and len(libraries) == 1, "wrong routed class-count launch pair")
    return libraries.pop()


def expert_projection_name(role):
    leaf = role.rsplit(".", 1)[-1]
    return {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}.get(leaf, leaf)


@lru_cache(maxsize=128)
def expert_role_indices(role_order):
    projections = ("gate_proj", "up_proj", "down_proj")
    groups = defaultdict(dict)
    for i, role in enumerate(role_order):
        match = re.search(r"(?:^|\.)([0-9]+)\.([^.]+)$", role)
        projection = expert_projection_name(role)
        check.require(match and projection in projections, f"unknown expert projection {role}")
        roles = groups[int(match[1])]
        check.require(projection not in roles, f"duplicate projection {role}")
        roles[projection] = i
    check.require(set(groups) == set(range(len(groups))) and all(set(g) == set(projections) for g in groups.values()),
                     "incomplete expert roster")
    return tuple(tuple(groups[e][p] for p in projections) for e in range(len(groups)))


@dataclass(frozen=True)
class RoutedClassAdditiveModel:
    """Weight projection deltas in original expert order. Each held-out q flattens the expert pairs."""
    kind: str
    operator: str
    phase: str
    lane: LaunchPair
    predicate: str
    reference_q256: int
    reference_ticks: int
    covered_w13_rungs: tuple[int, ...]
    covered_w2_rungs: tuple[int, ...]
    class_count_bounds: tuple[int, int]
    routing_histogram: tuple[int, ...]
    w13_deltas: Mapping[int, FusedControl]
    w2_deltas: Mapping[int, FusedControl]
    class_overhead_ticks: Mapping[int, FusedControl]
    held_out: tuple[HeldOutTuple, ...]
    evidence: str

    def verify_controls(self, evidence, scope):
        capture = _timing_capture(evidence, "routed_controls", self)
        check.require((_tick_integer(capture["reference_ticks"]), _positive_coordinate(capture["reference_q256"], "reference rung"))
                      == (self.reference_ticks, self.reference_q256), "routed reference measurement differs")
        expected = {(group, q): self.reference_ticks + control.delta_ticks
                    for group, controls in (("w13", self.w13_deltas), ("w2", self.w2_deltas),
                                            ("class_count", self.class_overhead_ticks)) for q, control in controls.items()}
        observed = {}
        for row in _row_array(capture["observations"], "routed controls"):
            key = row["group"], _positive_coordinate(row["coordinate"], "control coordinate")
            check.require(key not in observed, "duplicate routed control")
            raw_ticks = _duration(_tick_integer(row["ticks"]), scope.phases[self.phase])
            if row["group"] == "class_count" and (key[1] > 1 or "q" in row):
                check.require("q" in row, "routed class control with more than one class has no expert tuple q")
                q_flat = _rungs(row["q"])
                check.require(len(q_flat) == 2 * len(self.routing_histogram), "wrong routed class control expert count")
                pairs = tuple(zip(q_flat[::2], q_flat[1::2], strict=True))
                check.require(len(set(pairs)) == key[1], "routed class control expert tuple has wrong class count")
                total = 0
                for pair, count in zip(pairs, self.routing_histogram, strict=True):
                    check.require(pair[0] in self.w13_deltas and pair[1] in self.w2_deltas, "uncovered routed class control profile")
                    total += count * (self.w13_deltas[pair[0]].delta_ticks + self.w2_deltas[pair[1]].delta_ticks)
                proj_delta = round(Fraction(total, sum(self.routing_histogram)))
                if "projection_delta_ticks" in row:
                    check.require(_tick_integer(row["projection_delta_ticks"]) == proj_delta,
                                  "routed class control projection delta differs from model deltas")
                observed[key] = _duration(raw_ticks - proj_delta, scope.phases[self.phase])
            else:
                check.require("projection_delta_ticks" not in row and "q" not in row,
                              "unexpected projection adjustment on non-class routed control")
                observed[key] = raw_ticks
        check.require(observed == expected, "routed control timings differ from measurements")

    def admits_classes(self, count: int) -> bool:
        if not self.class_count_bounds[0] <= count <= self.class_count_bounds[1]:
            return False
        uniform = _window_uniform(self.lane)
        return uniform is None or uniform == (count == 1)

    def ticks_for(self, expert_profiles, *, lane: LaunchPair) -> int:
        check.require(lane == self.lane, "routed lane crossing")
        pairs = tuple(tuple(p) for p in expert_profiles)
        check.require(len(pairs) == len(self.routing_histogram), "wrong expert count")
        k = len(set(pairs))
        check.require(k in self.class_overhead_ticks, "outside class_count_bounds")
        check.require(self.admits_classes(k), "wrong routed class-count launch pair")
        total = 0
        for pair, count in zip(pairs, self.routing_histogram):
            pair = tuple(map(rate_of, pair))
            check.require(len(pair) == 2 and all(type(q) is int for q in pair)
                          and pair[0] in self.w13_deltas and pair[1] in self.w2_deltas, "uncovered expert profile")
            total += count * (self.w13_deltas[pair[0]].delta_ticks + self.w2_deltas[pair[1]].delta_ticks)
        return self.reference_ticks + round(Fraction(total, sum(self.routing_histogram))) + self.class_overhead_ticks[k].delta_ticks

    @classmethod
    def parse(cls, raw, scope, evidence):
        d, op = _model_fields(cls, raw, scope, evidence, "routed_class_additive_v1", "executed_lane_and_routed_classes_v1")
        ref = _positive_coordinate(d["reference_q256"], "reference_q256")
        check.require(op.structure == "routed_moe" and set(op.reference_rungs) == {ref} and len(set(op.coordinates)) == 1, "invalid routed reference")
        d["reference_ticks"] = _positive_coordinate(_tick_integer(d["reference_ticks"]), "reference_ticks")
        weights = d["routing_histogram"] = tuple(check.integer(n, where="expert weight", minimum=0)
            for n in _row_array(d["routing_histogram"], "routing_histogram"))
        check.require(len(weights) == len(expert_role_indices(op.role_order)) and sum(weights) > 0, "invalid routing histogram")
        for module in op.modules:
            layer = re.search(r"(?:^|\.)layers\.(\d+)\.", module)
            prefix = f"{layer[1]}/" if layer else ""
            layer_weights = {k: n for k, n in scope.routing_histogram.items()
                             if (k.startswith(prefix) if prefix else "/" not in k)}
            check.require(layer_weights == {f"{prefix}{e}": n for e, n in enumerate(weights)},
                          "expert weights differ from scope routing histogram")
        bounds = d["class_count_bounds"] = _rungs(d["class_count_bounds"])
        check.require(len(bounds) == 2 and bounds[0] <= bounds[1] <= len(weights), "invalid class_count_bounds")
        base_lib = _routed_library(op.launches[d["phase"]], op.activation_contract, uniform=True)
        uniform = _window_uniform(d["lane"])
        check.require(_routed_library(d["lane"], op.activation_contract, uniform=uniform is not False) == base_lib,
                      "routed library differs from uniform reference")
        if op.family == "TESSERA_E2M1_K2" and bounds != (1, 1):
            if is_rdna_routed_lane(d["lane"]):
                raise check.exception("RDNA E2M1 requires a single expert class")
            check.require(e2m1_multiclass_supported(), "E2M1 requires a single expert class on this Tessera runtime")
        domains = []
        for group in ("w13", "w2"):
            key = f"covered_{group}_rungs"
            domain = d[key] = _distinct(_rungs(d[key]), key)
            _admit_rungs(op, domain)
            domains.append(domain)
            controls = f"{group}_deltas"
            d[controls] = _controls(d[controls], domain, d["lane"], ref, d["reference_ticks"], scope.phases[d["phase"]])
        check.require(bounds[1] <= len(domains[0]) * len(domains[1]), "unreachable class count")
        d["class_overhead_ticks"] = _controls(d["class_overhead_ticks"], range(bounds[0], bounds[1]+1),
                                              d["lane"], 1 if bounds[0] == 1 and uniform is not False else None,
                                              d["reference_ticks"], scope.phases[d["phase"]])
        reachable_ks = [k for k in range(bounds[0], bounds[1] + 1) if uniform is None or uniform == (k == 1)]
        check.require(reachable_ks, "no reachable routed class count for launch pair")
        sorted_weights = sorted(weights)
        total_weight = sum(sorted_weights)
        pair_deltas = sorted(w13.delta_ticks + w2.delta_ticks
                             for w13 in d["w13_deltas"].values() for w2 in d["w2_deltas"].values())
        min_routed = min(
            d["reference_ticks"]
            + round(Fraction(
                (total_weight - sum(sorted_weights[:k - 1])) * pair_deltas[0]
                + sum(sorted_weights[j] * pair_deltas[k - 1 - j] for j in range(k - 1)),
                total_weight,
            ))
            + d["class_overhead_ticks"][k].delta_ticks
            for k in reachable_ks
        )
        check.require(min_routed >= 0, "negative routed time")
        check.require(not scope.phases[d["phase"]].single_token_decode or min_routed > 0,
                      f"{d['phase']}: isolated decode timing must be positive")
        model = cls(**d)
        _check_held_out_strata(model.held_out, scope)
        needs_independent = any(g != d and ref not in (g, d) for g, d in product(*domains))
        multiclass_stratum = defaultdict(bool)
        active_multiclass_stratum = defaultdict(bool)
        independent_stratum = defaultdict(bool)
        for t in model.held_out:
            check.require(len(t.q) == 2 * len(weights), "wrong held-out expert count")
            pairs = tuple(zip(t.q[::2], t.q[1::2]))
            active_pairs = tuple(pair for pair, w in zip(pairs, weights, strict=True) if w > 0)
            active_rungs = {q for pair in active_pairs for q in pair}
            check.require(len(active_rungs) > 1, "routed class held-out trial must mix rungs among routed experts")
            independent_stratum[t.stratum] |= any(g != d and ref not in (g, d) for g, d in active_pairs)
            active_multiclass_stratum[t.stratum] |= len(set(active_pairs)) > 1
            multiclass_stratum[t.stratum] |= (
                len(set(pairs)) > 1 and (len(active_pairs) == 1 or len(set(active_pairs)) > 1)
            )
            _residual(t, model.ticks_for(pairs, lane=t.lane))
        for stratum in scope.required_fused_strata:
            check.require(
                (bounds[1] == 1 or multiclass_stratum[stratum])
                and (not needs_independent or independent_stratum[stratum] or active_multiclass_stratum[stratum]),
                "missing independent routed class held-out trial",
            )
        return model


@dataclass(frozen=True)
class RateBracketModel:
    kind: str
    operator: str
    phase: str
    lane: LaunchPair
    predicate: str
    anchor_lo_q256: int
    anchor_hi_q256: int
    anchor_lo_ticks: int
    anchor_hi_ticks: int
    covered_rungs: tuple[int, ...]
    held_out: tuple[HeldOutTuple, ...]
    evidence: str

    expected_width: int = field(metadata={"derived": True})

    def ticks_for(self, q_or_rungs, *, lane: LaunchPair) -> int:
        check.require(lane == self.lane, "rate bracket lane crossing")
        qs = (q_or_rungs,) if type(q_or_rungs) is int else _rungs(q_or_rungs)
        check.require(type(q_or_rungs) is int or len(qs) == self.expected_width, "bracket tuple width differs from role_order")
        check.require(len(set(qs)) == 1 and qs[0] in self.covered_rungs, "outside covered bracket rungs")
        fraction = Fraction(qs[0] - self.anchor_lo_q256, self.anchor_hi_q256 - self.anchor_lo_q256)
        return round(self.anchor_lo_ticks + fraction * (self.anchor_hi_ticks - self.anchor_lo_ticks))

    @classmethod
    def parse(cls, raw, scope, evidence):
        d, op = _model_fields(cls, raw, scope, evidence, "rate_bracket_v1", "executed_lane_and_rate_bracket_v1")
        domain = d["covered_rungs"] = _distinct(_rungs(d["covered_rungs"]), "covered bracket rung")
        lo, hi = (_positive_coordinate(d[f"anchor_{side}_q256"], "anchor") for side in ("lo", "hi"))
        check.require(domain == tuple(sorted(domain)) and lo < hi and (lo, hi) == (domain[0], domain[-1]),
                      "invalid bracket endpoints")
        check.require(set(op.reference_rungs) in ({lo}, {hi}) and d["lane"] == op.launches[d["phase"]],
                      "bracket anchor differs from reference lane or rung")
        _admit_rungs(op, domain)
        if op.structure == "routed_moe":
            _routed_library(d["lane"], op.activation_contract, uniform=True)
        for key in ("anchor_lo_ticks", "anchor_hi_ticks"):
            d[key] = _positive_coordinate(_tick_integer(d[key]), key)
        model = cls(**d, expected_width=len(op.role_order))
        check.require(len(domain) == 2 or model.held_out, "missing interior bracket trial")
        if model.held_out:
            _check_held_out_strata(model.held_out, scope)
        for trial in model.held_out:
            predicted = model.ticks_for(trial.q, lane=trial.lane)
            check.require(lo < trial.q[0] < hi, "held-out bracket trial must be interior")
            _residual(trial, predicted)
        return model


def covered_coordinates(model, op, rungs):
    """Translate a captured tuple in operator role order to the model's domain."""
    rates = tuple(map(rate_of, rungs))
    if isinstance(model, RateBracketModel):
        return rates if len(set(rungs)) == 1 and rates[0] in model.covered_rungs else None
    if isinstance(model, FusedAdditiveModel):
        return rates if all(q in domain for q, domain in zip(rates, model.covered_rungs, strict=True)) else None
    roles = expert_role_indices(op.role_order)
    if any(rungs[g] != rungs[u] or rates[g] not in model.w13_deltas or rates[d] not in model.w2_deltas for g, u, d in roles):
        return None
    pairs = tuple((rungs[g], rungs[d]) for g, _, d in roles)
    return pairs if model.admits_classes(len(set(pairs))) else None


def _verify_measured_models(models, scope, timings):
    captures = defaultdict(list)
    for (phase, readers), ticks in timings.items():
        if len(readers) == 1:
            (key, module), = readers
            op = scope.operators[key]
            captures[phase, module, op.rank, op.family, op.activation_contract].append((key, op, ticks))
    for model in models:
        op = scope.operators[model.operator]
        for module in op.modules:
            for key, other, ticks in captures[model.phase, module, op.rank, op.family, op.activation_contract]:
                if key == model.operator and isinstance(model, RoutedClassAdditiveModel):
                    # The class model uses the measured uniform operator as its baseline.
                    check.require(model.reference_ticks == ticks, "routed reference differs from exact capture timing")
                if other.structure != op.structure or other.launches[model.phase] != model.lane:
                    continue
                perm = role_permutation(op.role_order, other.role_order, op.structure, module=module)
                if perm is None:
                    continue
                rungs = tuple(map(other.coordinates.__getitem__, perm))
                coordinates = covered_coordinates(model, op, rungs)
                if coordinates is not None:
                    check.require(model.ticks_for(coordinates, lane=model.lane) == ticks,
                                  f"{model.phase}/{key}: modeled time differs from exact capture timing")


def parse_timing_models(raw, scope, evidence):
    parsers = {"lane_additive_fused_v1": FusedAdditiveModel, "routed_class_additive_v1": RoutedClassAdditiveModel,
               "rate_bracket_v1": RateBracketModel}
    models = []
    for row in _row_array(raw, "fused_models"):
        kind = _bound_label(check.mapping(row, where="timing model").get("kind"), parsers, "timing model kind")
        models.append(parsers[kind].parse(row, scope, evidence))
    _distinct(((m.phase, m.operator, m.kind, m.lane) for m in models), "fused model", allow_empty=True)
    return tuple(models)


@dataclass(frozen=True)
class TensorOwner:
    operator: str
    module: str
    tensor: str


@dataclass(frozen=True)
class ResidentInventoryRow:
    """One persistent backing on one rank. All tensor views name their owners."""
    rank: int
    backing: str
    byte_count: int
    owners: tuple[TensorOwner, ...]
    evidence: str


def _resident_inventory(raw, scope, basis, evidence):
    check.require(basis in ("resident_tensors", "decoded_copy_only"), "unknown resident inventory basis")
    decoded_ops = {}
    # Tessera defaulted TESSERA_E4M3_DECODE_ONCE on only at _LAYOUT_COMMIT; every later commit defaults it off.
    decode_once = scope.tessera_e4m3_decode_once == "1" or (
        scope.tessera_e4m3_decode_once == "unset" and scope.tessera_commit == _LAYOUT_COMMIT)
    if decode_once and scope.tessera_serve_mode == "resident" and not scope.forward_compiled:
        decoded_ops = {
            k: op for k, op in scope.operators.items()
            if op.structure == "dense" and op.family == _E4M3 and op.activation_contract != FP8_T2
        }
    rows, seen_tensors, seen_backings = [], set(), set()
    for item in _row_array(raw, "resident_inventory"):
        d = _record_fields(ResidentInventoryRow, item)
        rank = check.integer(d["rank"], where="resident rank", minimum=0, maximum=scope.tensor_parallel - 1)
        backing = check.string(d["backing"], where="backing")
        check.require((rank, backing) not in seen_backings, f"duplicate resident backing {backing} on rank {rank}")
        seen_backings.add((rank, backing))
        size = _positive_coordinate(d["byte_count"], "resident byte_count")
        if d["evidence"] == E4M3_LAYOUT_EVIDENCE:
            check.require(basis == "decoded_copy_only" and scope.tessera_commit == _LAYOUT_COMMIT,
                          "pinned E4M3 layout requires its Tessera commit and decoded_copy_only basis")
        else:
            _bound_label(d["evidence"], evidence, "resident evidence")
        owners = []
        for raw_owner in _row_array(d["owners"], "owners"):
            owner = TensorOwner(**_record_fields(TensorOwner, raw_owner))
            check.string(owner.tensor, where="tensor")
            op = scope.operators[_bound_label(owner.operator, scope.operators, "resident operator")]
            check.require(op.rank == rank and owner.module in op.modules, "invalid resident tensor owner")
            check.require(owner not in seen_tensors, f"duplicate resident tensor {owner}")
            seen_tensors.add(owner)
            if owner.tensor in _DECODED:
                check.require(owner.operator in decoded_ops, "decoded tensor outside dense resident E4M3 scope")
                expected = sum(op.role_rows) * (op.columns if owner.tensor == "decoded.weight" else 4)
                check.require(size == expected, f"{owner.tensor} byte_count must equal {expected}")
            else:
                check.require(basis == "resident_tensors", "decoded_copy_only cannot price another backing")
            owners.append(owner)
        check.require(owners, "resident backing requires an owner")
        if any(o.tensor in _DECODED for o in owners):
            check.require(len({(o.operator, o.module) for o in owners}) == 1
                          and sum(o.tensor in _DECODED for o in owners) == 1,
                          "decoded backings are private to a module and tensor")
        rows.append(ResidentInventoryRow(rank, backing, size, tuple(owners), d["evidence"]))
    for label, op in decoded_ops.items():
        for module in op.modules:
            for tensor in _DECODED:
                check.require(TensorOwner(label, module, tensor) in seen_tensors, f"missing {module}/{tensor}")
    return tuple(rows)


def _measured_tuple_table(raw, scope):
    measured_tuples = {}
    for row in _row_array(raw, "measured whole tuples"):
        phase = _bound_label(row["phase"], scope.phases, "measured phase")
        readers = []
        for reader in _row_array(row["readers"], "measured readers"):
            key = _bound_label(reader["operator"], scope.operators, "measured operator")
            op = scope.operators[key]
            module = _bound_label(reader["module"], op.modules, "measured module")
            check.require(_rungs(reader["reference_rungs"]) == op.reference_rungs
                          and _launch_pair(reader["lane"]) == op.launches[phase], "measured tuple differs from scope")
            readers.append((key, module))
        coordinate = phase, _distinct(readers, "measured reader")
        ticks = _duration(_tick_integer(row["ticks"]), scope.phases[phase])
        check.require(coordinate not in measured_tuples, "duplicate whole-tuple timing")
        measured_tuples[coordinate] = ticks
    return measured_tuples


@dataclass(frozen=True)
class ComminglingReceipt:
    schema: str
    scope: ComminglingScope
    ticks_per_ms: int
    evidence: Mapping[str, EvidenceRef]
    site_rows: tuple[SiteRow, ...]
    boundary_rows: tuple[BoundaryRow, ...]
    checkpoint_rows: tuple[CheckpointRow, ...]
    fused_models: tuple[FusedAdditiveModel | RoutedClassAdditiveModel | RateBracketModel, ...]
    inventory_basis: str
    resident_inventory: tuple[ResidentInventoryRow, ...]

    measured_tuples: Mapping[tuple[str, tuple[tuple[str, str], ...]], int] = field(default_factory=dict, metadata={"derived": True})

    def whole_tuple_ticks(self, phase, readers):
        key = phase, tuple(readers)
        check.require(key in self.measured_tuples, f"{key}: missing measured whole-tuple timing")
        return self.measured_tuples[key]

    @cached_property
    def timing_models(self):
        by_key = defaultdict(list)
        for m in self.fused_models:
            by_key[m.phase, m.operator, m.kind].append(m)
        return MappingProxyType({k: tuple(v) for k, v in by_key.items()})

    @property
    def scope_digest(self) -> str:
        return self.scope.digest()

    def resident_bytes_by_rank(self, *, phase: str, selected: Iterable[tuple[str, str]],
                               decoded_only: bool = False) -> tuple[int, ...]:
        """Sum private and shared backings for selected (operator, module) instances."""
        check.require(phase in self.scope.phases, f"unknown resident phase {phase}")
        check.require(decoded_only or self.inventory_basis == "resident_tensors",
                      "coverage_error: full resident_tensors inventory is missing")
        selected = set(selected)
        placements = []
        for key, module in selected:
            op = self.scope.operators.get(key)
            check.require(op and module in op.modules, f"unknown selected resident module {key}/{module}")
            placements.append((op.rank, module))
        _distinct(placements, "selected rank/module", allow_empty=True)
        totals = [0] * self.scope.tensor_parallel
        for row in self.resident_inventory:
            if any((o.operator, o.module) in selected and (not decoded_only or o.tensor in _DECODED)
                   for o in row.owners):
                totals[row.rank] += row.byte_count
        return tuple(totals)

    @classmethod
    def parse(cls, document, *, directory: Path, expected_scope: Mapping[str, Any] | ComminglingScope,
              evidence_root: Path | None = None):
        d = _record_fields(cls, document)
        check.require(d["schema"] == COMMINGLING_RECEIPT_SCHEMA, "unknown commingling receipt schema")
        check.require(isinstance(expected_scope, (Mapping, ComminglingScope)),
                      "expected_scope must be a mapping or ComminglingScope")
        _scope_match(_normalize_raw_scope(d["scope"]), _normalize_raw_scope(expected_scope))
        scope = ComminglingScope.parse(d["scope"])
        ticks_per_ms = _positive_coordinate(d["ticks_per_ms"], "ticks_per_ms")
        evidence = {}
        census = None
        specs = check.mapping(d["evidence"], where="evidence")
        models = parse_timing_models(d["fused_models"], scope, specs)
        fit_sources = {m.evidence for m in models if isinstance(m, (FusedAdditiveModel, RoutedClassAdditiveModel))}
        trial_sources = {t.aa_evidence for m in models for t in m.held_out}
        measurements, measured_tuples = {}, {}
        for name, spec in specs.items():
            check.string(name, where="evidence name")
            evidence[name], raw = EvidenceRef.read(spec, directory, evidence_root=evidence_root)
            if name in fit_sources or name in trial_sources:
                measurements[name] = exact_receipt_json(raw)
            if name == "measured_whole_tuple":
                measured_tuples = _measured_tuple_table(exact_receipt_json(raw), scope)
            if name == "resident_tensors" and d["inventory_basis"] == "resident_tensors":
                census = exact_receipt_json(raw)
        check.require(evidence, "receipt requires evidence")
        evidence = MappingProxyType(evidence)
        inventory = _resident_inventory(d["resident_inventory"], scope, d["inventory_basis"], evidence)
        if d["inventory_basis"] == "resident_tensors":
            # The runtime capture lists the modules it inspected, including any with no backings.
            # A known decoded layout alone cannot establish a full resident byte total.
            check.exact_mapping(census, keys={"scope_sha256", "modules", "backings"}, where="resident_tensors census")
            check.require(census["scope_sha256"] == scope.digest(), "resident_tensors scope mismatch")
            roster = _receipt_map(census["modules"], "census modules", lambda v: frozenset(_names_in(v, "captured module")))
            check.require(roster == {k: frozenset(op.modules) for k, op in scope.operators.items()}, "resident_tensors module coverage")
            observed = [dict(r, evidence="resident_tensors") for r in _row_array(census["backings"], "captured backings")]
            captured = _resident_inventory(observed, scope, "resident_tensors", evidence)
            check.require(set(inventory) == set(captured), "resident_tensors backing mismatch")
        for model in models:
            if isinstance(model, (FusedAdditiveModel, RoutedClassAdditiveModel)):
                model.verify_controls(measurements[model.evidence], scope)
            for name in {t.aa_evidence for t in model.held_out}:
                capture = _timing_capture(measurements[name], "held_out", model)
                observed = _trials(capture["trials"], specs, scope.phases[model.phase])
                expected = [t for t in model.held_out if t.aa_evidence == name]
                check.require(Counter(observed) == Counter(expected), "held-out trials differ from measured evidence")
        if models and measured_tuples:
            _verify_measured_models(models, scope, measured_tuples)
        return cls(d["schema"], scope, ticks_per_ms, evidence, _latency_rows(SiteRow, d["site_rows"], scope, evidence),
                   _latency_rows(BoundaryRow, d["boundary_rows"], scope, evidence, models),
                   _latency_rows(CheckpointRow, d["checkpoint_rows"], scope, evidence), models, d["inventory_basis"],
                   inventory, MappingProxyType(measured_tuples))


def load_commingling_penalties(path: Path, *, expected_sha256: str,
                              expected_scope: Mapping[str, Any] | ComminglingScope,
                              evidence_root: Path | None = None) -> ComminglingReceipt:
    """Bind the receipt to the caller's scope. Optionally confine all evidence files to evidence_root."""
    path = Path(path)
    check.sha256(expected_sha256, where="expected_sha256")
    raw = path.read_bytes()
    check.require(bytes_sha256hex(raw) == expected_sha256, "expected_sha256 differs from opened receipt")
    return ComminglingReceipt.parse(exact_receipt_json(raw), directory=path.parent, expected_scope=expected_scope,
                                    evidence_root=evidence_root)


@dataclass(frozen=True)
class CoverageReport:
    status: str
    errors: tuple[str, ...]

    def __bool__(self):
        return self.status == "complete"


def verify_coverage(receipt: ComminglingReceipt, *, reachable_edges: PhaseKeys[EdgeKey], reachable_sites: PhaseKeys[SiteKey],
                    reachable_active_sets: PhaseKeys[Iterable[str]], required_phases: Iterable[str]) -> CoverageReport:
    """Check row keys per phase. A common iterable requests the same keys in each phase.

    A phase mapping gives each requested phase its own reachable keys. An empty iterable
    certifies that none are reachable. Edge and site keys have the shape of their row's key.
    """
    phases = tuple(required_phases)
    errors = [f"unknown phase {p}" for p in phases if p not in receipt.scope.phases]
    if not phases:
        errors.append("no required phases")
    for name, rows, required in (("edge", receipt.boundary_rows, reachable_edges),
                                 ("site", receipt.site_rows, reachable_sites),
                                 ("active_set", receipt.checkpoint_rows, reachable_active_sets)):
        available = {(r.phase, r.key): r.price.status for r in rows}
        if not isinstance(required, Mapping):
            common = tuple(required)
            required = dict.fromkeys(phases, common)
        for p in phases:
            if p not in required:
                errors.append(f"{p}: missing reachable {name} list")
                continue
            for key in required[p]:
                lookup = frozenset(key) if name == "active_set" else key
                state = available.get((p, lookup), "missing")
                if state in ("hold", "missing"):
                    errors.append(f"{p} {name} {key!r}: {state}")
    return CoverageReport("coverage_error" if errors else "complete", tuple(errors))
