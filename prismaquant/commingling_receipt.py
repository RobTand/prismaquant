"""Load exact latency prices and persistent allocations for one physical workload.

A phase identifies one M, batch size and context length. Site keys include the ordered
reader options and their activation aliases. Edge keys include the physical edge
and both executed launch pairs. A checkpoint key is the exact active-family set.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, TypeVar

from .contract_checks import Contract, unique_json_object
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex
from .staged_manifest import open_regular
from .activation_operators import candidate_format, resolve_activation_contract
from .tessera_legal_domain import CONTROL_FAMILIES, PRIMARY_FAMILIES

__all__ = [
    "COMMINGLING_RECEIPT_SCHEMA", "E4M3_LAYOUT_EVIDENCE", "EdgeKey", "LaunchPair", "PhaseKeys", "SiteKey",
    "BoundaryRow", "CheckpointRow", "ComminglingReceipt", "ComminglingScope", "CoverageReport", "EvidenceRef",
    "FusedAdditiveModel", "FusedControl", "HeldOutTuple", "LatencyPrice", "OperatorScope", "Phase",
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
_FAMILIES = (*PRIMARY_FAMILIES, *CONTROL_FAMILIES, "stock")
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
    return dict(check.exact_mapping(value, keys=frozenset(f.name for f in fields(cls)), where=cls.__name__))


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
    if isinstance(value, OperatorScope) and (value.activation_contract is None
            or value.activation_contract == resolve_activation_contract(value.family)):
        omitted = ("activation_contract",)
    elif isinstance(value, ComminglingScope) and value.serving_source_sha256 is None:
        omitted = ("serving_source_sha256",)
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
            if contract is None or (family in (*PRIMARY_FAMILIES, *CONTROL_FAMILIES)
                                    and contract == resolve_activation_contract(family)):
                op = {k: v for k, v in op.items() if k != "activation_contract"}
        normalized[label] = op
    return {**{k: v for k, v in value.items() if k != "serving_source_sha256" or v is not None},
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

    @property
    def format_scope(self):
        return self.family, self.reference_rungs, self.activation_contract

    def candidate(self, rung):
        return candidate_format(f"{self.family}_R{rung}", self.activation_contract)

    @classmethod
    def parse(cls, raw):
        d = _record_fields(cls, {"activation_contract": None, **check.mapping(raw, where=cls.__name__)})
        check.require(d["structure"] in ("dense", "routed_moe"), "invalid operator structure")
        family = _bound_label(d["family"], _FAMILIES, "operator family")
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

    def digest(self) -> str:
        """Hash the serving scope with the receipt's canonical JSON encoding."""
        return DIRECT_ASCII_STRICT.sha256(_scope_mapping(self))

    @classmethod
    def parse(cls, raw):
        d = _record_fields(cls, {"serving_source_sha256": None, **check.mapping(raw, where=cls.__name__)})
        check.require(d["checkpoint_kind"] in ("checkpoint", "operator_fixture"), "unknown checkpoint_kind")
        for key in ("checkpoint_sha256", "profile_sha256", "contract_sha256", "kernel_build_sha256", "protocol_sha256"):
            check.sha256(d[key], where=key)
        check.string(d["runtime_image_digest"], where="runtime_image_digest", pattern=re.compile("sha256:[0-9a-f]{64}"))
        check.string(d["tessera_commit"], where="tessera_commit", pattern=re.compile("[0-9a-f]{40}"))
        if d["serving_source_sha256"] is not None:
            check.sha256(d["serving_source_sha256"], where="serving_source_sha256")
        check.require(d["tessera_serve_mode"] in ("resident", "streamed"), "invalid tessera_serve_mode")
        check.require(d["tessera_e4m3_decode_once"] in ("unset", "0", "1"), "invalid tessera_e4m3_decode_once")
        check.require(type(d["forward_compiled"]) is bool, "invalid forward_compiled")
        check.require(not (d["tessera_e4m3_decode_once"] == "1"
                           and d["tessera_serve_mode"] == "resident" and d["forward_compiled"]),
                      "tessera_e4m3_decode_once conflicts with forward_compiled")
        d["runtime_flags"] = _receipt_map(d["runtime_flags"], "runtime_flags", lambda v: check.string(v, where="flag"))
        check.require(not {"TESSERA_SERVE_MODE", "TESSERA_E4M3_DECODE_ONCE"}.intersection(d["runtime_flags"]),
                      "runtime_flags repeats an explicit scope flag")
        check.require(d["execution_mode"] in ("eager", "cuda_graph"), "invalid execution_mode")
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


def _latency_rows(kind, raw, scope, evidence):
    rows = []
    for item in _row_array(raw, kind.__name__):
        d = _record_fields(kind, item)
        phase = _bound_label(d["phase"], scope.phases, "phase")
        d["price"] = LatencyPrice.parse(d["price"], evidence)
        if kind is BoundaryRow:
            check.string(d["edge"], where="edge")
            lanes = {op.launches[phase] for op in scope.operators.values()} | set(scope.fixed_launches[phase])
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

        def rungs(values):
            return tuple(_positive_coordinate(v, "rung") for v in _row_array(values, "rungs"))

        d["reference_tuple"] = rungs(d["reference_tuple"])
        check.require(len(op.role_order) >= 2 and d["reference_tuple"] == op.reference_rungs, "invalid fused reference_tuple")
        d["reference_ticks"] = _tick_integer(d["reference_ticks"])
        check.require(d["reference_ticks"] > 0, "invalid fused reference_ticks")
        domains = d["covered_rungs"] = tuple(_distinct(rungs(v), "covered rung") for v in _row_array(d["covered_rungs"], "covered_rungs"))
        controls = _row_array(d["role_deltas"], "role_deltas")
        check.require(len(controls) == len(domains) == len(op.role_order), "role domain differs from role_order")
        role_deltas = []
        for domain, ref, measured in zip(domains, op.reference_rungs, controls):
            terms = []
            for sample in _row_array(measured, "role controls"):
                term = _record_fields(FusedControl, sample)
                terms.append(FusedControl(_positive_coordinate(term["rung"], "rung"),
                                          _tick_integer(term["delta_ticks"]), _launch_pair(term["lane"])))
            by_rung = {t.rung: t for t in terms}
            check.require(len(terms) == len(domain) and by_rung.keys() == set(domain) and ref in by_rung,
                          "incomplete fused role controls")
            check.require(all(t.lane == d["lane"] for t in terms), "fused control lane crossing")
            check.require(by_rung[ref].delta_ticks == 0, "nonzero reference delta")
            role_deltas.append(MappingProxyType(by_rung))
        check.require(d["reference_ticks"] + sum(min(t.delta_ticks for t in terms.values()) for terms in role_deltas) >= 0,
                      "negative runtime in the fused domain")
        d["role_deltas"] = tuple(role_deltas)
        held_out = []
        for trial in _row_array(d["held_out"], "held_out"):
            t = _record_fields(HeldOutTuple, trial)
            interval = tuple(map(_tick_integer, _row_array(t["observed_interval_ticks"], "observed_interval_ticks")))
            band = _tick_integer(t["aa_band_ticks"])
            check.require(len(interval) == 2 and 0 <= interval[0] <= interval[1], "invalid held-out interval")
            _bound_label(t["aa_evidence"], evidence, "held-out A/A evidence")
            check.require(band >= 0, "negative held-out A/A band")
            held_out.append(HeldOutTuple(check.string(t["stratum"], where="stratum"), rungs(t["q"]),
                                         _launch_pair(t["lane"]), interval, band, t["aa_evidence"]))
        d["held_out"] = tuple(held_out)
        model = cls(**d)
        check.require(held_out and {t.stratum for t in held_out} == set(scope.required_fused_strata),
                      "missing or unknown held-out stratum")
        check.require(len({(t.stratum, t.aa_evidence, t.aa_band_ticks) for t in held_out}) == len(scope.required_fused_strata),
                      "held-out A/A band differs within a stratum")
        _distinct(((t.stratum, t.q) for t in held_out), "held-out tuple in stratum")
        for trial in held_out:
            predicted = model.ticks_for(trial.q, lane=trial.lane)
            check.require(len(set(trial.q)) > 1 and sum(q != r for q, r in zip(trial.q, op.reference_rungs)) >= 2,
                          "held-out tuple must be mixed and independent of single-role controls")
            lo, hi = trial.observed_interval_ticks
            check.require(predicted - trial.aa_band_ticks <= lo and hi <= predicted + trial.aa_band_ticks,
                          f"held-out {trial.stratum} residual exceeds its A/A band")
        return model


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
    if scope.tessera_e4m3_decode_once != "0" and scope.tessera_serve_mode == "resident" and not scope.forward_compiled:
        decoded_ops = {k: op for k, op in scope.operators.items() if op.structure == "dense" and op.family == _E4M3}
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


@dataclass(frozen=True)
class ComminglingReceipt:
    schema: str
    scope: ComminglingScope
    ticks_per_ms: int
    evidence: Mapping[str, EvidenceRef]
    site_rows: tuple[SiteRow, ...]
    boundary_rows: tuple[BoundaryRow, ...]
    checkpoint_rows: tuple[CheckpointRow, ...]
    fused_models: tuple[FusedAdditiveModel, ...]
    inventory_basis: str
    resident_inventory: tuple[ResidentInventoryRow, ...]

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
        for name, spec in check.mapping(d["evidence"], where="evidence").items():
            check.string(name, where="evidence name")
            evidence[name], raw = EvidenceRef.read(spec, directory, evidence_root=evidence_root)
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
        models = tuple(FusedAdditiveModel.parse(m, scope, evidence) for m in _row_array(d["fused_models"], "fused_models"))
        _distinct(((m.phase, m.operator) for m in models), "fused model", allow_empty=True)
        return cls(d["schema"], scope, ticks_per_ms, evidence, _latency_rows(SiteRow, d["site_rows"], scope, evidence),
                   _latency_rows(BoundaryRow, d["boundary_rows"], scope, evidence),
                   _latency_rows(CheckpointRow, d["checkpoint_rows"], scope, evidence), models, d["inventory_basis"],
                   inventory)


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
