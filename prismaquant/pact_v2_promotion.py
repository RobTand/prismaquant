"""Bind a served validation receipt to a PACT v2 proposal for selection."""
from __future__ import annotations

import argparse
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from types import MappingProxyType
from pathlib import Path

from .contract_checks import Contract, strict_json_loads
from .cost_stage_checkpoint import publish_new_bytes
from .utq_lane import pqx_format, trellis_lane
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex, is_sha256hex
from .layer_config import (
    EMBEDDING_LOOKUP_OWNERS as _LOOKUP_OWNERS,
    LAYER_CONFIG_META_KEY,
    PACT_V2_ASSIGNMENT_SCHEMA,
    PACT_V2_RECEIPT_PIN,
    PACT_V2_SERVED_VALIDATION_SCHEMA,
    SERVED_VALIDATION_KEY,
    canonicalize_assignment,
    canonicalize_format,
    layer_config_metadata,
    require_embedding_owner_for_host_format,
)

_INPUTS_KEY = "pact_v2_served_validation_inputs"
_TESSERA_INPUT_KEYS = frozenset({"proposal_json", "receipt_json", "max_resident_delta_bytes"})
_PQX_INPUT_KEYS = _TESSERA_INPUT_KEYS | frozenset({"schedule_json"})
_PQX_BIAS_DTYPES = frozenset({"FP16", "BF16", "FP32"})
_ADMITTED_META_KEYS = frozenset({
    "selection_status", "research_only", "certifies_placement", "certifies_p95", "proposal_provenance",
    SERVED_VALIDATION_KEY, _INPUTS_KEY,
})
_EXPORT_METADATA_KEYS = frozenset({"tessera_hessian", "tessera_serving_scope"})
_HESSIAN_DIGESTS = frozenset({"text_sha", "text_sha256", "fit_ids_sha256", "capture_sha256"})
_HESSIAN_COUNTS = frozenset({"token_count", "fit_tokens", "stamped_rows", "legacy_rows", "unstamped_rows"})
_DIGEST_FIELDS = (
    "frontier_sha256", "point_id", "assignment_sha256", "scope_digest", "proposal_config_sha256",
    "exported_wire_sha256", "runtime_contract_sha256", "teacher_logits_sha256",
)
_TAIL_FIELDS = frozenset({"kl_p95", "kl_p99", "kl_max"})
_METRICS = {"bpp": "payload_bpp", "kl": "full_vocab_kl_mean", "kl_stderr": "full_vocab_kl_stderr", "ppl": "ppl"}
PACT_V2_PAYLOAD_BPP_SCOPE = "tsrfuse1_quantizable_container_bytes"
#: The PQX lane counts the payload bytes that ``validate_pqx_assignment`` prices (``EXL3_BYTE_SCOPE``).
PQX_PAYLOAD_BPP_SCOPE = "exl3_safetensors_v1_payload_bytes"
PAYLOAD_BPP_SCOPES = MappingProxyType({"tessera": PACT_V2_PAYLOAD_BPP_SCOPE, "pqx": PQX_PAYLOAD_BPP_SCOPE})
#: A PQX served receipt. Its ``pqx`` block binds the lane and population, the runtime pin, the assignment, the fitted
#: artifact, the evaluation and fit draws, the bind-time route census and the fitted matched-byte uniform control.
PQX_SERVED_VALIDATION_SCHEMA = "prismaquant.pact_v2_served_validation.pqx.v1"
_PQX_ARM = frozenset({"fitted", "reloaded", "artifact_sha256", "assignment_sha256", "payload_bytes", "nll", "ppl", "kl",
                      "kl_max"})
_PQX_ALLOCATOR_CENSUS = frozenset({"scope", "allocated_by_rank", "reserved_by_rank", "max_reserved_delta_bytes"})
_PQX_UPPER_CONTROL_ARM = _PQX_ARM | frozenset({"uniform_format", "assignment"})
_PQX_CONTROL_ARM = _PQX_UPPER_CONTROL_ARM | frozenset({"next_rung_format", "next_rung_payload_bytes"})
_PQX_BLOCK = frozenset({"lane", "byte_population", "runtime", "fit_draw_sha256", "eval_draw_sha256", "draws_disjoint",
                        "gate_scope", "route_census", "allocator_census", "unit_shapes", "allowed_formats", "selected", "control"})
_PQX_BLOCK_OPTIONAL = frozenset({"fixed_payload_bytes", "upper_control"})
DECODE_METRICS = ("itl_p50_ms", "itl_p95_ms", "decode_tok_s", "decode_tok_per_j")
WHOLE_MODEL_COUNTS = ("total_unique_params", "total_disk_bytes", "total_resident_bytes")
ACCOUNTING_COUNTS = ("wire_bytes", "quantizable_params", "unquantizable_unique_params", "fixed_resident_bytes")
ACCOUNTING_FIELDS = (*WHOLE_MODEL_COUNTS, *ACCOUNTING_COUNTS, "whole_model_resident_by_rank")
_OPTIONAL_METRICS = frozenset((*DECODE_METRICS, "decode_workload", *ACCOUNTING_FIELDS))
TEACHER_REFERENCE_MODES = ("resident_vllm", "streamed_native")
_check = Contract(prefix="PACT v2 served validation: ")


def _validation_json(raw: bytes):
    return strict_json_loads(raw, duplicate=lambda key: _check.exception(f"duplicate JSON key {key!r}"),
                             constant=lambda token: _check.exception(f"invalid JSON number {token}"))


def _receipt_count(value, where: str, *, minimum: int = 0) -> int:
    _check.require(type(value) is int and value >= minimum, f"{where} must be an integer >= {minimum}")
    return value


def _receipt_metric(value, where: str, *, positive: bool = False) -> float:
    _check.require(type(value) in (int, float), f"{where} must be a number")
    try:
        value = float(value)
    except OverflowError:
        _check.fail(f"{where} must be finite")
    _check.require(math.isfinite(value) and value >= 0 and (not positive or value > 0),
                   f"{where} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


def _validation_rank_bytes(value, where: str) -> tuple[int, ...]:
    _check.require(isinstance(value, (list, tuple)) and value, f"{where} must contain bytes for each rank")
    return tuple(_receipt_count(n, f"{where}[{rank}]") for rank, n in enumerate(value))


def canonical_decode_workload(value: object) -> str:
    _check.require(isinstance(value, str) and re.fullmatch(r"B[1-9][0-9]*", value) is not None,
                   "decode_workload must be a canonical batch key such as B8")
    return value


def frontier_observations(payload: Mapping, *, resident_by_rank=None) -> dict:
    """Validate the optional, explicitly scoped serving metrics and model counts."""
    observed: dict = {name: _receipt_metric(payload[name], name, positive=True) for name in DECODE_METRICS if name in payload}
    if "itl_p50_ms" in observed and "itl_p95_ms" in observed:
        _check.require(observed["itl_p50_ms"] <= observed["itl_p95_ms"], "requires itl_p50_ms <= itl_p95_ms")
    if observed or "decode_workload" in payload:
        observed["decode_workload"] = canonical_decode_workload(payload.get("decode_workload"))
    for name in (*WHOLE_MODEL_COUNTS, *ACCOUNTING_COUNTS):
        if name in payload:
            observed[name] = _receipt_count(payload[name], name, minimum=int(name in WHOLE_MODEL_COUNTS))
    total = observed.get("total_resident_bytes")
    if resident_by_rank is not None:
        resident_by_rank = _validation_rank_bytes(resident_by_rank, "resident_by_rank")
    reconciled = sum(resident_by_rank) if resident_by_rank is not None else None
    if total is not None and "fixed_resident_bytes" in observed:
        _check.require(total >= observed["fixed_resident_bytes"], "total_resident_bytes is below the fixed floor")
    if total is not None and reconciled is not None:
        _check.require(total >= reconciled, "total_resident_bytes is below the reconciled rank sum")
        if "fixed_resident_bytes" in observed:
            _check.require(total == reconciled + observed["fixed_resident_bytes"],
                           "total_resident_bytes differs from the reconciled ranks plus the fixed floor")
    if "whole_model_resident_by_rank" in payload:
        ranks = observed["whole_model_resident_by_rank"] = _validation_rank_bytes(
            payload["whole_model_resident_by_rank"], "whole_model_resident_by_rank")
        _check.require(total is None or total == sum(ranks),
                       "total_resident_bytes differs from the whole-model rank sum")
        if resident_by_rank is not None:
            _check.require(len(ranks) == len(resident_by_rank) and all(
                full >= live for full, live in zip(ranks, resident_by_rank)),
                "whole_model_resident_by_rank is below the reconciled rank census")
    if "total_disk_bytes" in observed and "wire_bytes" in observed:
        _check.require(observed["total_disk_bytes"] >= observed["wire_bytes"], "total_disk_bytes is below wire_bytes")
    if "total_unique_params" in observed:
        unique = observed["total_unique_params"]
        quantizable = observed.get("quantizable_params")
        fixed = observed.get("unquantizable_unique_params")
        _check.require(quantizable is None or unique >= quantizable, "total_unique_params is below quantizable_params")
        if fixed is not None:
            _check.require(quantizable is not None and unique == quantizable + fixed,
                           "total_unique_params differs from quantizable_params plus unquantizable_unique_params")
    return observed


def whole_model_bpp(observations: Mapping) -> dict:
    report = {}
    for basis in ("disk", "resident"):
        key = f"whole_model_{basis}_bpp"
        count_key = f"total_{basis}_bytes"
        missing = [k for k in ("total_unique_params", count_key) if observations.get(k) is None]
        report[key] = None if missing else 8 * observations[count_key] / observations["total_unique_params"]
        if missing:
            report[f"{key}_reason"] = "missing " + ", ".join(missing)
    return report


@dataclass(frozen=True)
class PactV2ServedValidation:
    schema: str
    frontier_sha256: str
    point_id: str
    assignment_sha256: str
    scope_digest: str
    proposal_config_sha256: str
    exported_wire_sha256: str
    runtime_contract_sha256: str
    serve_mode: str
    tessera_e4m3_decode_once: str
    teacher_logits_sha256: str
    eval_window_count: int
    payload_bpp: float
    full_vocab_kl_mean: float
    full_vocab_kl_stderr: float
    ppl: float
    kl_tail: Mapping[str, float]
    live_resident_bytes: tuple[int, ...]
    solver_resident_by_rank: tuple[int, ...]
    resident_cap_bytes: tuple[int, ...] | None
    native_dispatches: int
    fallback_dispatches: int
    verdict: str
    export_metadata_sha256: str | None = None
    workload_dispatch_sha256: str | None = None
    itl_p50_ms: float | None = None
    itl_p95_ms: float | None = None
    decode_tok_s: float | None = None
    decode_tok_per_j: float | None = None
    decode_workload: str | None = None
    total_unique_params: int | None = None
    total_disk_bytes: int | None = None
    total_resident_bytes: int | None = None
    wire_bytes: int | None = None
    quantizable_params: int | None = None
    unquantizable_unique_params: int | None = None
    fixed_resident_bytes: int | None = None
    whole_model_resident_by_rank: tuple[int, ...] | None = None
    # A served arm scored against a streamed teacher names its mode (pact_campaign_gold.TEACHER_REFERENCE_*).
    teacher_reference_mode: str | None = None
    pqx: Mapping | None = None

    @property
    def payload_scope(self) -> str:
        """The byte population, from the receipt itself: the PQX schema binds it; v1 receipts are Tessera."""
        return PQX_PAYLOAD_BPP_SCOPE if self.schema == PQX_SERVED_VALIDATION_SCHEMA else PACT_V2_PAYLOAD_BPP_SCOPE

    @classmethod
    def parse(cls, raw: bytes) -> PactV2ServedValidation:
        document = dict(_check.mapping(_validation_json(raw), where="receipt"))
        pqx = document.get("schema") == PQX_SERVED_VALIDATION_SCHEMA
        _check.require(pqx == ("pqx" in document), "a PQX receipt, and only one, carries the pqx block")
        if pqx:  # Tessera fields are optional on the PQX lane.
            document.setdefault("tessera_e4m3_decode_once", "unset")
        optional = _OPTIONAL_METRICS | _OPTIONAL_DIGEST_FIELDS | {"teacher_reference_mode", "pqx"}
        values = dict(_check.exact_mapping(document, keys=_REQUIRED_RECEIPT_FIELDS | (document.keys() & optional),
                                           where="receipt"))
        _check.require(values.get("teacher_reference_mode", TEACHER_REFERENCE_MODES[0]) in TEACHER_REFERENCE_MODES,
                       "invalid teacher_reference_mode")
        for name, allowed in (
            ("schema", (PACT_V2_SERVED_VALIDATION_SCHEMA, PQX_SERVED_VALIDATION_SCHEMA)), ("verdict", ("pass",)),
            ("serve_mode", ("resident", "streamed")), ("tessera_e4m3_decode_once", ("unset", "0", "1")),
        ):
            _check.require(values[name] in allowed, f"invalid {name}")
        for name in _DIGEST_FIELDS:
            _check.sha256(values[name], where=name)
        for name in _OPTIONAL_DIGEST_FIELDS & values.keys():
            _check.sha256(values[name], where=name)
        _receipt_count(values["eval_window_count"], "eval_window_count", minimum=2)
        _receipt_count(values["native_dispatches"], "native_dispatches", minimum=1)
        _check.require(type(values["fallback_dispatches"]) is int and values["fallback_dispatches"] == 0,
                       "fallback_dispatches must be zero")
        for field in _METRICS.values():
            values[field] = _receipt_metric(values[field], field, positive=field in ("payload_bpp", "ppl"))
        tail = _check.exact_mapping(values["kl_tail"], keys=_TAIL_FIELDS, where="kl_tail")
        tail = {name: _receipt_metric(tail[name], name) for name in tail}
        _check.require(tail["kl_p95"] <= tail["kl_p99"] <= tail["kl_max"], "kl_tail requires kl_p95 <= kl_p99 <= kl_max")
        values["kl_tail"] = tail
        for name in ("live_resident_bytes", "solver_resident_by_rank", "resident_cap_bytes"):
            if name != "resident_cap_bytes" or values[name] is not None:
                values[name] = _validation_rank_bytes(values[name], name)
                _check.require(len(values[name]) == len(values["live_resident_bytes"]),
                               f"{name} has a different rank count")
        values.update(frontier_observations(document, resident_by_rank=values["live_resident_bytes"]))
        if pqx:
            values["pqx"] = _validate_pqx_block(values["pqx"], values)
        return cls(**values)

    def _optional_metrics(self) -> dict:
        return {name: value for name in _OPTIONAL_METRICS if (value := getattr(self, name)) is not None}

    def frontier_metrics(self) -> dict:
        return ({name: getattr(self, field) for name, field in _METRICS.items()} | dict(self.kl_tail)
                | self._optional_metrics() | {"bpp_scope": self.payload_scope})

    def _summary(self, receipt_sha256: str) -> dict:
        return {name: getattr(self, name) for name in _SUMMARY_FIELDS} | self._optional_metrics() | {"receipt_sha256": receipt_sha256}


_OPTIONAL_DIGEST_FIELDS = frozenset({"export_metadata_sha256", "workload_dispatch_sha256"})
_REQUIRED_RECEIPT_FIELDS = (frozenset(field.name for field in fields(PactV2ServedValidation)) - _OPTIONAL_METRICS
                            - _OPTIONAL_DIGEST_FIELDS - {"teacher_reference_mode", "pqx"})


def _pqx_unit_shapes(value: object) -> dict[str, tuple[int, int, bool, str | None]]:
    raw = _check.mapping(value, where="pqx.unit_shapes")
    _check.require(bool(raw), "pqx.unit_shapes must be non-empty")
    shapes: dict[str, tuple[int, int, bool, str | None]] = {}
    for layer, dims in raw.items():
        _check.string(layer, where="pqx.unit_shapes layer name")
        _check.require(isinstance(dims, (list, tuple)) and len(dims) in (3, 4)
                       and type(dims[0]) is int and dims[0] > 0
                       and type(dims[1]) is int and dims[1] > 0
                       and type(dims[2]) is bool,
                       f"pqx.unit_shapes[{layer}] must be [in_features, out_features, False] or "
                       "[in_features, out_features, True, bias_dtype]")
        if dims[2]:
            _check.require(len(dims) == 4 and type(dims[3]) is str and dims[3] in _PQX_BIAS_DTYPES,
                           f"pqx.unit_shapes[{layer}] with has_bias=True requires bias_dtype in {sorted(_PQX_BIAS_DTYPES)}")
            shapes[layer] = (dims[0], dims[1], True, dims[3])
        else:
            _check.require(len(dims) == 3 or dims[3] is None,
                           f"pqx.unit_shapes[{layer}] with has_bias=False must not declare a bias_dtype")
            shapes[layer] = (dims[0], dims[1], False, None)
    return shapes


def _pqx_allowed_formats(value: object) -> tuple[str, ...]:
    _check.require(isinstance(value, (list, tuple)) and bool(value), "pqx.allowed_formats must be a non-empty array")
    seen: set[str] = set()
    out: list[str] = []
    for fmt in value:
        _check.string(fmt, where="pqx.allowed_formats entry")
        _check.require(pqx_format(fmt), f"pqx.allowed_formats contains non-PQX format {fmt!r}")
        _check.require(fmt not in seen, f"pqx.allowed_formats contains duplicate format {fmt!r}")
        seen.add(fmt)
        out.append(fmt)
    return tuple(out)


def _validate_pqx_arm(raw_arm: object, *, expected_keys: frozenset[str], where: str) -> dict:
    arm = dict(_check.exact_mapping(raw_arm, keys=expected_keys, where=where))
    _check.require(arm["fitted"] is True and arm["reloaded"] is True, f"the {where.removeprefix('pqx.')} arm was not fitted and reloaded")
    for key in ("artifact_sha256", "assignment_sha256"):
        _check.sha256(arm[key], where=f"{where}.{key}")
    _receipt_count(arm["payload_bytes"], f"{where}.payload_bytes", minimum=1)
    for key in ("nll", "ppl", "kl", "kl_max"):
        arm[key] = _receipt_metric(arm[key], f"{where}.{key}", positive=key == "ppl")
    return arm


def _validate_pqx_uniform_assignment(
    arm: dict, *, unit_shapes: Mapping[str, tuple[int, int, bool, str | None]], allowed_formats: tuple[str, ...], where: str,
) -> str:
    fmt = _check.string(arm["uniform_format"], where=f"{where}.uniform_format")
    _check.require(fmt in allowed_formats, f"{where}.uniform_format {fmt!r} is not in pqx.allowed_formats")
    raw_assignment = _check.mapping(arm["assignment"], where=f"{where}.assignment")
    _check.require(bool(raw_assignment), f"{where}.assignment must be non-empty")
    assignment: dict[str, str] = {}
    for layer, layer_fmt in raw_assignment.items():
        _check.string(layer, where=f"{where}.assignment layer name")
        _check.string(layer_fmt, where=f"{where}.assignment[{layer}]")
        _check.require(layer_fmt == fmt,
                       f"the uniform control is not uniform: {layer} uses {layer_fmt!r}, expected {fmt!r}")
        assignment[layer] = layer_fmt
    _check.require(assignment.keys() == unit_shapes.keys(),
                   f"{where}.assignment roster differs from pqx.unit_shapes")
    _check.require(DIRECT_ASCII_STRICT.sha256(assignment) == arm["assignment_sha256"],
                   f"{where}.assignment_sha256 does not match {where}.assignment")
    arm["assignment"] = assignment
    return fmt


def _validate_pqx_control(control: dict, selected: dict, *, info, upper_control: dict | None) -> dict:
    """Derive control and next-rung payload bytes from the pinned schedule; enforce tight bracketing and slack.

    A rate with a row-collapsed cell on any unit is not an eligible uniform rung: a uniform arm at that rate serves the
    collapsed cell, so it is a weak control and it cannot be exported."""
    from .pact_exact_v2 import CoverageError
    from .pact_v2_binder import pqx_assignment_payload_bytes

    fmt = control["uniform_format"]
    for where, arm in (("control", control), ("upper_control", upper_control)):
        if arm is not None:
            _check.require(arm["uniform_format"] not in info.escaped_formats,
                           f"pqx.{where} at {arm['uniform_format']!r} contains a cell in row_collapse_escapes of the pinned schedule")
    try:
        derived_control_bytes = pqx_assignment_payload_bytes(control["assignment"], info)
    except (CoverageError, ValueError) as exc:
        raise _check.exception(f"pqx.control.uniform_format {fmt!r} is not uniformly eligible on the pinned schedule: {exc}") from exc
    _check.require(control["payload_bytes"] == derived_control_bytes,
                   f"pqx.control.payload_bytes ({control['payload_bytes']}) does not match derived uniform payload bytes ({derived_control_bytes})")
    _check.require(derived_control_bytes <= selected["payload_bytes"],
                   "the uniform control is not at matched bytes")

    eligible_bytes: dict[str, int] = {}
    for candidate in sorted(info.offered_formats - info.escaped_formats):
        try:
            eligible_bytes[candidate] = pqx_assignment_payload_bytes(dict.fromkeys(info.units, candidate), info)
        except (CoverageError, ValueError):
            continue
    _check.require(fmt in eligible_bytes, f"pqx.control.uniform_format {fmt!r} is not uniformly eligible on the pinned schedule")

    higher = {f: b for f, b in eligible_bytes.items() if b > derived_control_bytes}
    next_fmt = control["next_rung_format"]
    next_bytes = control["next_rung_payload_bytes"]
    slack_bytes = selected["payload_bytes"] - derived_control_bytes
    within_0p1pct = slack_bytes * 1000 <= selected["payload_bytes"]
    slack_ratio = slack_bytes / selected["payload_bytes"]

    if not higher:
        _check.require(next_fmt is None and next_bytes is None,
                       "the highest eligible uniform rung in the pinned schedule has no higher PQX rung")
        _check.require(selected["payload_bytes"] == derived_control_bytes,
                       "a control at the highest eligible uniform rung must match selected payload bytes exactly")
        _check.require(upper_control is None,
                       "pqx.upper_control is forbidden when no higher eligible uniform rung exists")
        return dict(slack_bytes=0, slack_ratio=0.0, within_0p1pct=True, upper_neighbor_served=False)

    min_next_bytes = min(higher.values())
    immediate_next = {f for f, b in higher.items() if b == min_next_bytes}
    _check.require(isinstance(next_fmt, str) and next_fmt in immediate_next,
                   f"pqx.control.next_rung_format {next_fmt!r} must be an immediate next eligible uniform rung in {sorted(immediate_next)}")
    _receipt_count(next_bytes, "pqx.control.next_rung_payload_bytes", minimum=1)
    _check.require(next_bytes == min_next_bytes,
                   f"pqx.control.next_rung_payload_bytes ({next_bytes}) does not match derived next-rung payload bytes ({min_next_bytes})")
    _check.require(selected["payload_bytes"] < min_next_bytes,
                   "the uniform control is undersized: selected payload reaches or exceeds the next uniform rung")

    if not within_0p1pct:
        _check.require(upper_control is not None,
                       "pqx control slack exceeds 0.1% and requires a served pqx.upper_control at next_rung_format")
    if upper_control is not None:
        upper_fmt = upper_control["uniform_format"]
        _check.require(upper_fmt == next_fmt,
                       f"pqx.upper_control.uniform_format {upper_fmt!r} must equal pqx.control.next_rung_format {next_fmt!r}")
        _check.require(upper_control["payload_bytes"] == min_next_bytes,
                       f"pqx.upper_control.payload_bytes ({upper_control['payload_bytes']}) does not match derived next-rung payload bytes ({min_next_bytes})")
        _check.require(upper_control["assignment_sha256"] not in (selected["assignment_sha256"], control["assignment_sha256"])
                       and upper_control["artifact_sha256"] not in (selected["artifact_sha256"], control["artifact_sha256"]),
                       "pqx.upper_control must be a distinct served uniform arm")

    return dict(slack_bytes=slack_bytes, slack_ratio=slack_ratio, within_0p1pct=within_0p1pct,
                upper_neighbor_served=upper_control is not None)


def _validate_pqx_against_schedule(
    receipt: PactV2ServedValidation, assignment: Mapping[str, str], schedule_raw: bytes,
) -> dict:
    """Authenticate receipt geometry, bias dtypes, fixed bytes, and format menu against the pinned schedule."""
    from .pact_exact_v2 import CoverageError
    from .pact_v2_binder import PQX_RUNTIME, pqx_assignment_payload_bytes, pqx_schedule_info

    schedule_doc = _check.mapping(_validation_json(schedule_raw), where="schedule")
    try:
        info = pqx_schedule_info(schedule_doc, verify_options=True)
    except (CoverageError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise _check.exception(f"invalid pinned PQX schedule: {exc}") from exc
    _check.require(info.scope_digest == receipt.scope_digest,
                   "pinned schedule scope_digest differs from the receipt")
    _check.require(len(receipt.solver_resident_by_rank) == info.degree,
                   "pinned schedule rank count differs from the receipt")
    pqx = receipt.pqx
    _check.require(pqx["fixed_payload_bytes"] == info.fixed_wire,
                   f"pqx.fixed_payload_bytes ({pqx['fixed_payload_bytes']}) differs from the pinned schedule ({info.fixed_wire})")
    _check.require(pqx["unit_shapes"].keys() == info.units.keys() == assignment.keys(),
                   "pqx.unit_shapes roster differs from the pinned schedule")
    for layer, (in_features, out_features, has_bias, bias_dtype) in pqx["unit_shapes"].items():
        unit = info.units[layer]
        unit_has_bias = unit.get("has_bias", False)
        _check.require(type(unit_has_bias) is bool
                       and (unit["in_features"], unit["out_features"], unit_has_bias) == (in_features, out_features, has_bias),
                       f"pqx.unit_shapes[{layer}] differs from the pinned schedule")
        if has_bias:
            _check.require(info.runtime == PQX_RUNTIME,
                           "PQX units with bias require runtime='vllm-pqx' for exact bias dtype accounting")
            _check.require(unit.get("bias_dtype") == bias_dtype,
                           f"pqx.unit_shapes[{layer}] bias_dtype differs from the pinned schedule")
        else:
            _check.require(unit.get("bias_dtype") is None,
                           f"pinned schedule unit {layer} declares bias_dtype without has_bias")
    _check.require(frozenset(pqx["allowed_formats"]) == info.offered_formats,
                   "pqx.allowed_formats differs from the pinned schedule menu")
    for menu in info.menus:
        block_assignment = {name: assignment[name] for name in menu[0].assignment}
        _check.require(any(option.assignment == block_assignment for option in menu),
                       "selected assignment is not offered by the pinned schedule")
    try:
        derived_selected = pqx_assignment_payload_bytes(assignment, info)
    except (CoverageError, ValueError) as exc:
        raise _check.exception(f"selected assignment cannot be priced on the pinned schedule: {exc}") from exc
    _check.require(pqx["selected"]["payload_bytes"] == derived_selected,
                   f"pqx.selected.payload_bytes ({pqx['selected']['payload_bytes']}) does not match derived assignment payload bytes ({derived_selected})")
    return _validate_pqx_control(
        pqx["control"], pqx["selected"], info=info, upper_control=pqx.get("upper_control"),
    )


def _validate_pqx_block(value, receipt) -> dict:
    """PQX standing: pinned runtime, exact residency, allocator reserved-delta census, native routes, disjoint draws and
    a fitted matched-byte control.

    Both arms must be fitted and reloaded; payload bytes for the selected arm, uniform control, and immediate next
    eligible uniform rung are authenticated against the pinned PQX schedule (reusing ``pact_v2_binder`` runtime-aware
    accounting, including exact FP32/BF16/FP16 bias sizes); the uniform control must tightly bracket the selected
    payload (``bytes(r) <= selected_payload_bytes < bytes(next_r)``) and provide a served ``upper_control`` whenever
    slack exceeds 0.1%; on the same disjoint evaluation draw the selected arm must not regress next-token NLL, PPL,
    teacher KL or the R9 ``kl_max`` over per-sequence window means against the lower uniform control. A control
    acknowledgment is not accepted."""
    from .pqx_runtime import ALLOCATOR_CENSUS_SCOPE, GATE_SCOPE, PIN, require_reserved_delta

    raw_block = _check.mapping(value, where="pqx")
    block = dict(_check.exact_mapping(raw_block, keys=_PQX_BLOCK | (raw_block.keys() & _PQX_BLOCK_OPTIONAL), where="pqx"))
    _check.require(block["lane"] == "pqx" and block["byte_population"] == PQX_PAYLOAD_BPP_SCOPE, "pqx lane or population")
    runtime = _check.mapping(block["runtime"], where="pqx.runtime")
    _check.require({k: runtime.get(k) for k in ("package", "commit", "contract_sha256")} == {
        k: PIN[k] for k in ("package", "commit", "contract_sha256")} and is_sha256hex(runtime.get("wheel_sha256")),
        "pqx runtime differs from the pin or names no wheel digest")
    for key in ("fit_draw_sha256", "eval_draw_sha256"):
        _check.sha256(block[key], where=f"pqx.{key}")
    _check.require(block["draws_disjoint"] is True and block["fit_draw_sha256"] != block["eval_draw_sha256"],
                   "the evaluation draw is not disjoint from the fit draw")
    _check.require(block["gate_scope"] == GATE_SCOPE, "pqx dispatch gate is not the bind-time static route census")
    census = _check.mapping(block["route_census"], where="pqx.route_census")
    for codec, counts in census.items():
        counts = _check.exact_mapping(counts, keys=frozenset({"native", "fallback", "plain"}), where=f"route {codec}")
        _check.require(all(type(n) is int and n >= 0 for n in counts.values()) and counts["fallback"] == 0,
                       f"{codec} has a fallback route")
    _check.require(receipt["live_resident_bytes"] == receipt["solver_resident_by_rank"],
                   "PQX standing requires exact per-rank resident equality")
    alloc = dict(_check.exact_mapping(block["allocator_census"], keys=_PQX_ALLOCATOR_CENSUS, where="pqx.allocator_census"))
    _check.require(alloc["scope"] == ALLOCATOR_CENSUS_SCOPE,
                   "pqx allocator_census scope must match same-process post-load accounting")
    alloc["allocated_by_rank"] = _validation_rank_bytes(alloc["allocated_by_rank"], "pqx.allocator_census.allocated_by_rank")
    alloc["reserved_by_rank"] = _validation_rank_bytes(alloc["reserved_by_rank"], "pqx.allocator_census.reserved_by_rank")
    alloc["max_reserved_delta_bytes"] = _receipt_count(alloc["max_reserved_delta_bytes"],
                                                       "pqx.allocator_census.max_reserved_delta_bytes")
    live = receipt["live_resident_bytes"]
    _check.require(len(alloc["allocated_by_rank"]) == len(live) and len(alloc["reserved_by_rank"]) == len(live),
                   "pqx allocator_census has a different rank count")
    for rank, (lv, al, rs) in enumerate(zip(live, alloc["allocated_by_rank"], alloc["reserved_by_rank"])):
        try:
            require_reserved_delta(rs, al, max_reserved_delta_bytes=alloc["max_reserved_delta_bytes"], resident_bytes=lv)
        except ValueError as exc:
            _check.fail(f"rank {rank} {exc}")
    block["allocator_census"] = alloc
    unit_shapes = _pqx_unit_shapes(block["unit_shapes"])
    allowed_formats = _pqx_allowed_formats(block["allowed_formats"])
    fixed_payload_bytes = _receipt_count(block.get("fixed_payload_bytes", 0), "pqx.fixed_payload_bytes", minimum=0)
    selected = _validate_pqx_arm(block["selected"], expected_keys=_PQX_ARM, where="pqx.selected")
    control = _validate_pqx_arm(block["control"], expected_keys=_PQX_CONTROL_ARM, where="pqx.control")
    upper_control = (_validate_pqx_arm(block["upper_control"], expected_keys=_PQX_UPPER_CONTROL_ARM, where="pqx.upper_control")
                     if "upper_control" in block else None)
    _check.require(selected["assignment_sha256"] == receipt["assignment_sha256"]
                   and selected["artifact_sha256"] == receipt["exported_wire_sha256"]
                   and control["assignment_sha256"] != selected["assignment_sha256"]
                   and control["artifact_sha256"] != selected["artifact_sha256"], "pqx arm digests")
    _validate_pqx_uniform_assignment(control, unit_shapes=unit_shapes, allowed_formats=allowed_formats, where="pqx.control")
    if upper_control is not None:
        _validate_pqx_uniform_assignment(
            upper_control, unit_shapes=unit_shapes, allowed_formats=allowed_formats, where="pqx.upper_control",
        )
    if control["next_rung_format"] is None:
        _check.require(control["next_rung_payload_bytes"] is None,
                       "pqx.control.next_rung_payload_bytes must be null when next_rung_format is null")
    else:
        _check.require(isinstance(control["next_rung_format"], str) and control["next_rung_format"] in allowed_formats,
                       "pqx.control.next_rung_format must be in pqx.allowed_formats")
        _receipt_count(control["next_rung_payload_bytes"], "pqx.control.next_rung_payload_bytes", minimum=1)
    regressed = [k for k in ("nll", "ppl", "kl", "kl_max") if selected[k] > control[k]]
    _check.require(not regressed, f"the selected arm regresses {regressed} against the matched uniform control")
    # One set of selected values: what the receipt publishes and ranks is the arm the gate compared.
    published = dict(ppl=receipt["ppl"], kl=receipt["full_vocab_kl_mean"], kl_max=receipt["kl_tail"]["kl_max"])
    _check.require(all(selected[k] == v for k, v in published.items())
                   and receipt.get("wire_bytes") in (None, selected["payload_bytes"]),
                   "the published metrics or payload bytes differ from the selected arm")
    _check.require(receipt["runtime_contract_sha256"] == PIN["contract_sha256"],
                   "the published runtime digest differs from the pinned runtime contract")
    out = block | dict(selected=selected, control=control, unit_shapes=unit_shapes, allowed_formats=allowed_formats,
                       fixed_payload_bytes=fixed_payload_bytes)
    if upper_control is not None:
        out["upper_control"] = upper_control
    return out
_SUMMARY_FIELDS = _REQUIRED_RECEIPT_FIELDS - {
    "proposal_config_sha256", "serve_mode", "tessera_e4m3_decode_once", "eval_window_count",
    "solver_resident_by_rank", "resident_cap_bytes", "verdict",
}


def _flat_assignment(payload: Mapping) -> dict:
    return {name: value for name, value in payload.items() if name != LAYER_CONFIG_META_KEY}


def _proposal_stamp(meta: Mapping) -> Mapping:
    _check.require(meta.get("selection_status") == "proposal" and meta.get("research_only") is True
                   and meta.get("certifies_placement") is False, "config must declare proposal standing")
    if meta.get("schema") == PACT_V2_ASSIGNMENT_SCHEMA:
        return meta
    replay = _check.mapping(meta.get("prefill_frontier_replay"), where="prefill_frontier_replay")
    _check.require(replay.get("schema") == "prismaquant.prefill_frontier.replay.v1"
                   and replay.get("selection_status") == "proposal", "config must be a PACT v2 replay")
    _check.sha256(replay.get("frontier_sha256"), where="replay frontier_sha256")
    return replay


def _validate_tessera_hessian(value, selected: set[str]) -> None:
    block = _check.mapping(value, where="tessera_hessian")
    allowed = _HESSIAN_DIGESTS | _HESSIAN_COUNTS | {
        "supplied", "identity_schema", "kwarg", "reference_binding", "unit_capture_sha256",
    }
    _check.require(block.keys() <= allowed, "tessera_hessian contains unknown fields")
    supplied = block.get("supplied")
    _check.require(type(supplied) is bool, "tessera_hessian.supplied must be a boolean")
    required = {"text_sha256", "fit_ids_sha256", "fit_tokens", "capture_sha256"} if supplied else set()
    _check.require(all(block.get(key) is not None for key in required), "tessera_hessian requires a bound fit capture")
    for key in _HESSIAN_DIGESTS:
        if (value := block.get(key)) is not None:
            _check.sha256(value, where=f"tessera_hessian.{key}")
    for key in _HESSIAN_COUNTS:
        if (value := block.get(key)) is not None:
            _receipt_count(value, f"tessera_hessian.{key}", minimum=int(key == "fit_tokens" and supplied))
    _check.require(block.get("identity_schema") in (None, "modern", "legacy"), "invalid tessera_hessian.identity_schema")
    if (kwarg := block.get("kwarg")) is not None:
        _check.require(isinstance(kwarg, (list, tuple)) and all(type(name) is str for name in kwarg),
                       "tessera_hessian.kwarg must be an array of names")
    binding = block.get("reference_binding")
    rebound = block.get("unit_capture_sha256")
    if not supplied:
        _check.require(all(block.get(k) is None for k in ("capture_sha256", "reference_binding", "unit_capture_sha256")),
                       "weights-only tessera_hessian must have no capture binding")
    if binding is not None:
        from tessera.hessian_capture import normalize_reference_binding

        normalize_reference_binding(binding)
    if rebound is not None:
        units = _check.mapping(rebound, where="tessera_hessian.unit_capture_sha256")
        _check.require(binding is not None and units.keys() <= selected, "invalid tessera_hessian unit capture roster")
        for unit, digest in units.items():
            _check.require(_check.sha256(digest, where=f"tessera_hessian capture for {unit}") != block["capture_sha256"],
                           f"tessera_hessian capture for {unit} must differ from the primary capture")


def _validate_export_metadata(export: dict, receipt: PactV2ServedValidation, assignment: Mapping) -> None:
    digest = DIRECT_ASCII_STRICT.sha256(export) if export else None
    _check.require(digest == receipt.export_metadata_sha256, "export_metadata_sha256 mismatch")
    if not export:
        return
    selected = {name for name, fmt in canonicalize_assignment(assignment).items() if fmt.startswith("TESSERA_")}
    if "tessera_hessian" in export:
        _validate_tessera_hessian(export["tessera_hessian"], selected)
    if "tessera_serving_scope" in export:
        from .tessera_serving_scope import ServingTarget, serving_scope_world

        scope = _check.mapping(export["tessera_serving_scope"], where="tessera_serving_scope")
        _check.require(set(scope) - {"tp_degree", "ep_degree", "world_size"} == {"target", "by_unit"},
                       "invalid tessera_serving_scope fields")
        # A TP-only scope serves tp_degree ranks. An EP scope serves world_size = tp_degree x ep_degree ranks.
        _check.require(serving_scope_world(scope) == len(receipt.live_resident_bytes),
                       "tessera_serving_scope TP degree differs from the served rank count")
        try:
            target = ServingTarget(**_check.mapping(scope["target"], where="tessera_serving_scope.target"))
        except TypeError as exc:
            raise _check.exception("invalid tessera_serving_scope.target fields") from exc
        _check.require(target.residency == receipt.serve_mode, "tessera_serving_scope target differs from serve_mode")
        units = _check.mapping(scope["by_unit"], where="tessera_serving_scope.by_unit")
        _check.require(selected <= units.keys(), "tessera_serving_scope omits a selected unit")
        for name, context in units.items():
            _check.string(name, where="tessera_serving_scope.by_unit key")
            context = _check.mapping(context, where=f"tessera_serving_scope.by_unit[{name}]")
            _check.require(context == target.context(context.get("structure")).as_dict(),
                           f"tessera_serving_scope context for {name} differs from the target")


def _validate_uniform_control(value, receipt: PactV2ServedValidation, assignment: Mapping) -> None:
    control = _check.mapping(value, where="uniform_control")
    status = control.get("status")
    formats = set(canonicalize_assignment(assignment).values())
    expected = ("not_applicable",) if len(formats) == 1 else ("outstanding", "acknowledged")
    _check.require(status in expected, "uniform_control status differs from the assignment")
    keys = {"status", "rate_axis_formats", "selected_label", "selected_measured_kl", "selected_bpp",
            "selected_artifact_bytes", "compared", "to_pass"}
    if status == "acknowledged":
        keys.update(("acknowledged_run", "acknowledged_via"))
        _check.string(control.get("acknowledged_run"), where="uniform_control.acknowledged_run")
        _check.require(control.get("acknowledged_via") in ("flag", "env"), "invalid uniform_control.acknowledged_via")
    if status == "not_applicable":
        keys.add("reason")
        _check.require(control.get("reason") == "uniform_assignment", "invalid uniform_control.reason")
    _check.exact_mapping(control, keys=frozenset(keys), where="uniform_control")
    rungs = control["rate_axis_formats"]
    _check.require(isinstance(rungs, list) and rungs and all(isinstance(r, str) and r in formats for r in rungs),
                   "uniform_control formats differ from the assignment")
    _check.require(all(isinstance(control[k], str) for k in ("selected_label", "compared", "to_pass")),
                   "uniform_control needs text fields")
    for key, metric in (("selected_bpp", receipt.payload_bpp), ("selected_measured_kl", receipt.full_vocab_kl_mean)):
        _check.require(_receipt_metric(control[key], f"uniform_control.{key}") == metric,
                       f"uniform_control.{key} differs from the receipt")
    _check.require(control["selected_artifact_bytes"] is None, "uniform_control has no verified artifact byte count")


def _validated_config(
    proposal: bytes, receipt: PactV2ServedValidation, receipt_raw: bytes, tolerance: int, export: dict,
    *, schedule_raw: bytes | None = None, max_reserved_delta_bytes: int | None = None,
) -> tuple[dict, PactV2ServedValidation]:
    _check.require(bytes_sha256hex(proposal) == receipt.proposal_config_sha256, "proposal_config_sha256 mismatch")
    payload = _check.mapping(_validation_json(proposal), where="proposal config")
    meta = layer_config_metadata(payload)
    stamp = _proposal_stamp(meta)
    assignment = _flat_assignment(payload)
    _check.require(assignment, "proposal assignment must contain a layer")
    for layer, fmt in assignment.items():
        _check.string(layer, where="assignment layer name")
        # A host lookup is the input embedding only, never a decoder Linear.
        fmt = _check.string(fmt, where=f"format for {layer}")
        # A PQX trellis name (EXL3_* or UTQ1_*) is never a host lookup; every other name canonicalizes first.
        require_embedding_owner_for_host_format(layer, fmt if trellis_lane(fmt) else canonicalize_format(fmt))
    for field in ("point_id", "assignment_sha256", "scope_digest", "frontier_sha256"):
        if field != "frontier_sha256" or field in stamp:
            _check.require(stamp.get(field) == getattr(receipt, field), f"proposal {field} mismatch")
    _check.require(DIRECT_ASCII_STRICT.sha256(assignment) == receipt.assignment_sha256, "assignment_sha256 mismatch")
    # The schema is bound to the assignment, at admission and on every replay: a PQX trellis needs the PQX gate, and
    # only a PQX assignment may use it.
    trellis = any(trellis_lane(fmt) for fmt in assignment.values())
    _check.require(trellis == (receipt.pqx is not None)
                   and (receipt.pqx is None or all(pqx_format(fmt) for fmt in assignment.values())),
                   "a PQX trellis assignment needs the PQX receipt schema, and only a PQX assignment may use it")
    _validate_export_metadata(export, receipt, assignment)

    _receipt_count(tolerance, "max_resident_delta_bytes")
    verified_receipt = receipt
    inputs_block = {"proposal_json": proposal.decode("utf-8"), "receipt_json": receipt_raw.decode("utf-8"),
                    "max_resident_delta_bytes": tolerance}
    if max_reserved_delta_bytes is not None:
        _receipt_count(max_reserved_delta_bytes, "max_reserved_delta_bytes")
        inputs_block["max_reserved_delta_bytes"] = max_reserved_delta_bytes
        _check.require(receipt.pqx is not None, "max_reserved_delta_bytes requires a PQX receipt with allocator_census")
        alloc = receipt.pqx["allocator_census"]
        _check.require(alloc["max_reserved_delta_bytes"] <= max_reserved_delta_bytes,
                       f"receipt max_reserved_delta_bytes {alloc['max_reserved_delta_bytes']} B exceeds ceiling {max_reserved_delta_bytes} B")
        from .pqx_runtime import require_reserved_delta
        for rank, (lv, al, rs) in enumerate(zip(receipt.live_resident_bytes, alloc["allocated_by_rank"], alloc["reserved_by_rank"])):
            try:
                require_reserved_delta(rs, al, max_reserved_delta_bytes=max_reserved_delta_bytes, resident_bytes=lv)
            except ValueError as exc:
                _check.fail(f"rank {rank} {exc}")
    if receipt.pqx is not None:
        _check.require(tolerance == 0, "PQX standing admits no resident byte tolerance")
        _check.require(schedule_raw is not None, "PQX standing requires a pinned schedule and schedule_sha256")
        _check.require(stamp.get("schedule_sha256") == bytes_sha256hex(schedule_raw),
                       "proposal schedule_sha256 differs from the pinned schedule")
        _check.require(receipt.pqx["unit_shapes"].keys() == assignment.keys()
                       and receipt.pqx["control"]["assignment"].keys() == assignment.keys(),
                       "the uniform control assignment roster differs from the selected assignment")
        allowed_formats = set(receipt.pqx["allowed_formats"])
        _check.require(all(fmt in allowed_formats for fmt in assignment.values()),
                       "selected assignment uses a format outside pqx.allowed_formats")
        control_slack = _validate_pqx_against_schedule(receipt, assignment, schedule_raw)
        if any(str(fmt).startswith("UTQ1_") for fmt in assignment.values()):
            _check.require(receipt.pqx["route_census"].get("utq1", {}).get("native", 0) >= 1,
                           "an UTQ1 assignment has no native UTQ1 route")
        inputs_block["schedule_json"] = schedule_raw.decode("utf-8")
        verified_receipt = replace(receipt, pqx=dict(receipt.pqx, control_slack=control_slack))
    else:
        _check.require(schedule_raw is None, "Tessera admission does not accept a PQX schedule")
    for rank, (live, solver) in enumerate(zip(receipt.live_resident_bytes, receipt.solver_resident_by_rank)):
        cap = receipt.resident_cap_bytes
        _check.require(cap is None or live <= cap[rank], f"rank {rank} exceeds resident_cap_bytes")
        _check.require(abs(live - solver) <= tolerance, f"rank {rank} resident byte delta exceeds the tolerance")
        _check.require(cap is not None or live == solver, f"rank {rank} resident byte delta requires a resident cap")

    return ({**assignment, LAYER_CONFIG_META_KEY: {
        "selection_status": "validated", "research_only": False, "certifies_placement": False, "certifies_p95": False,
        "proposal_provenance": meta,
        SERVED_VALIDATION_KEY: receipt._summary(bytes_sha256hex(receipt_raw)),
        _INPUTS_KEY: inputs_block,
        **export,
    }}, verified_receipt)


def _pinned_validation_input(path: str | Path, sha256: str, where: str) -> bytes:
    _check.sha256(sha256, where=f"{where} SHA-256 pin")
    data = Path(path).read_bytes()
    _check.require(bytes_sha256hex(data) == sha256, f"{where} SHA-256 mismatch")
    return data


def _check_frontier(
    path: str | Path, sha256: str, receipt: PactV2ServedValidation, *, schedule_sha256: str | None = None,
) -> None:
    raw = _pinned_validation_input(path, sha256, "frontier")
    _check.require(receipt.frontier_sha256 == sha256, "receipt frontier_sha256 mismatch")
    doc = _check.mapping(_validation_json(raw), where="frontier")
    _check.require(doc.get("schema") == "prismaquant.pact_frontier.v2" and doc.get("status") == "complete"
                   and doc.get("scope_digest") == receipt.scope_digest, "frontier schema, status, or scope differs")
    if receipt.pqx is not None:
        _check.require(schedule_sha256 is not None and doc.get("schedule_sha256") == schedule_sha256,
                       "frontier schedule_sha256 differs from the pinned schedule")
    provenance = ("solver_backend", "solver_binary_sha256", "replay_backend", "independent_python_verified")
    if any(k in doc for k in provenance):
        _check.require(all(k in doc for k in provenance), "incomplete frontier solver provenance")
        if doc["solver_backend"] == "rust":
            _check.sha256(doc["solver_binary_sha256"], where="solver_binary_sha256")
            # A single-solve frontier records no replay. A historical frontier records its Rust replay.
            _check.require(doc["replay_backend"] in (None, "rust") and doc["independent_python_verified"] is True,
                           "native frontier requires independent Python verification")
        else:
            _check.require(tuple(doc[k] for k in provenance[:3]) == ("python", None, None)
                           and doc["independent_python_verified"] is False, "invalid Python solver provenance")
    points = doc.get("points")
    _check.require(isinstance(points, list), "frontier points must be an array")
    matches = [p for p in points if _check.mapping(p, where="frontier point").get("point_id") == receipt.point_id]
    _check.require(len(matches) == 1, "frontier must contain exactly one matching point_id")
    point, = matches
    scope = doc.get("byte_scope")
    _check.require(scope == receipt.payload_scope if receipt.pqx is not None else scope in (None, receipt.payload_scope),
                   "frontier byte_scope differs from the receipt's payload scope")
    _check.require(receipt.pqx is None or point.get("wire_bytes") == receipt.pqx["selected"]["payload_bytes"],
                   "the selected arm's payload bytes differ from the pinned frontier point")
    _check.require(DIRECT_ASCII_STRICT.sha256({k: v for k, v in point.items() if k != "point_id"}) == receipt.point_id
                   and point.get("assignment_sha256") == receipt.assignment_sha256
                   and DIRECT_ASCII_STRICT.sha256(point.get("assignment")) == receipt.assignment_sha256,
                   "frontier point identity differs")
    solver = _validation_rank_bytes(point.get("resident_by_rank"), "frontier resident_by_rank")
    caps = _check.mapping(doc.get("caps"), where="frontier caps")
    _check.require("resident" in caps, "frontier caps must declare resident")
    cap = caps["resident"]
    _check.require(solver == receipt.solver_resident_by_rank, "frontier solver_resident_by_rank mismatch")
    for key in ("wire_bytes", "quantizable_params", "unquantizable_unique_params"):
        if key in point:
            expected = _receipt_count(point[key], f"frontier {key}")
            _check.require(getattr(receipt, key) in (None, expected), f"frontier {key} mismatch")
    frontier_observations(receipt._optional_metrics() | {
        key: point[key] for key in ("wire_bytes", "quantizable_params", "unquantizable_unique_params") if key in point
    }, resident_by_rank=receipt.live_resident_bytes)
    _check.require((None if cap is None else _validation_rank_bytes(cap, "frontier resident cap")) == receipt.resident_cap_bytes,
                   "frontier resident_cap_bytes mismatch")


def admit_served_pact_v2_proposal(
    proposal_config: str | Path, served_validation_receipt: str | Path, output: str | Path, *,
    proposal_config_sha256: str, served_validation_receipt_sha256: str, frontier: str | Path,
    frontier_sha256: str, expected_teacher_sha256: str, expected_runtime_contract_sha256: str,
    expected_exported_wire_sha256: str, max_resident_delta_bytes: int = 0,
    max_reserved_delta_bytes: int | None = None,
    tessera_hessian: Mapping | None = None, tessera_serving_scope: Mapping | None = None,
    schedule: str | Path | None = None, schedule_sha256: str | None = None,
) -> Path:
    """Publish served standing. PQX receipts require a pinned schedule; Tessera receipts pin any supplied export metadata."""
    proposal = _pinned_validation_input(proposal_config, proposal_config_sha256, "proposal config")
    receipt_raw = _pinned_validation_input(served_validation_receipt, served_validation_receipt_sha256, "receipt")
    _check.require((schedule is None) == (schedule_sha256 is None),
                   "schedule and schedule_sha256 must be supplied together")
    schedule_raw = (_pinned_validation_input(schedule, schedule_sha256, "schedule")
                    if schedule is not None else None)
    receipt = PactV2ServedValidation.parse(receipt_raw)
    for expected, field in ((expected_teacher_sha256, "teacher_logits_sha256"),
                            (expected_runtime_contract_sha256, "runtime_contract_sha256"),
                            (expected_exported_wire_sha256, "exported_wire_sha256")):
        _check.require(_check.sha256(expected, where=f"expected {field}") == getattr(receipt, field),
                       f"{field} mismatch")
    export = {key: dict(_check.mapping(value, where=key)) for key, value in (
        ("tessera_hessian", tessera_hessian), ("tessera_serving_scope", tessera_serving_scope),
    ) if value is not None}
    validated, _ = _validated_config(proposal, receipt, receipt_raw, max_resident_delta_bytes, export,
                                     schedule_raw=schedule_raw, max_reserved_delta_bytes=max_reserved_delta_bytes)
    _check_frontier(frontier, frontier_sha256, receipt, schedule_sha256=schedule_sha256)
    output = Path(output).absolute()
    _check.require(publish_new_bytes(output, DIRECT_ASCII_STRICT.encoded(validated), nofollow=True),
                   f"cannot overwrite {output}")
    return output


def validated_pact_v2_receipt(payload) -> PactV2ServedValidation | None:
    """Verify the standing and original input bytes in an admitted config."""
    meta = layer_config_metadata(payload)
    if not (meta.get("schema") == PACT_V2_SERVED_VALIDATION_SCHEMA or meta.get("selection_status") == "validated"
            or SERVED_VALIDATION_KEY in meta or _INPUTS_KEY in meta):
        return None
    export = {key: meta[key] for key in _EXPORT_METADATA_KEYS & meta.keys()}
    has_control = "uniform_control" in meta
    keys = _ADMITTED_META_KEYS | export.keys() | ({"uniform_control"} if has_control else set())
    _check.exact_mapping(meta, keys=keys, where="admitted metadata")
    raw_inputs = _check.mapping(meta.get(_INPUTS_KEY), where=_INPUTS_KEY)
    receipt_text = raw_inputs.get("receipt_json")
    _check.require(type(receipt_text) is str, "admission inputs must contain JSON text")
    receipt_raw = receipt_text.encode("utf-8")
    receipt = PactV2ServedValidation.parse(receipt_raw)
    inputs = _check.exact_mapping(raw_inputs, where=_INPUTS_KEY,
                                  keys=_TESSERA_INPUT_KEYS if receipt.pqx is None else _PQX_INPUT_KEYS
                                  | (raw_inputs.keys() & {"max_reserved_delta_bytes"}))
    proposal = inputs["proposal_json"]
    _check.require(type(proposal) is str, "admission inputs must contain JSON text")
    schedule_raw: bytes | None = None
    if receipt.pqx is not None:
        schedule_text = inputs["schedule_json"]
        _check.require(type(schedule_text) is str, "admission inputs must contain JSON text")
        schedule_raw = schedule_text.encode("utf-8")
    expected, verified_receipt = _validated_config(
        proposal.encode("utf-8"), receipt, receipt_raw, inputs["max_resident_delta_bytes"], export,
        schedule_raw=schedule_raw, max_reserved_delta_bytes=inputs.get("max_reserved_delta_bytes"),
    )
    expected_meta = expected[LAYER_CONFIG_META_KEY]
    if has_control:
        _validate_uniform_control(meta.pop("uniform_control"), verified_receipt, _flat_assignment(expected))
    _check.require(DIRECT_ASCII_STRICT.sha256(_flat_assignment(payload)) == receipt.assignment_sha256,
                   "admitted assignment_sha256 mismatch")
    _check.require(DIRECT_ASCII_STRICT.encoded(meta) == DIRECT_ASCII_STRICT.encoded(expected_meta),
                   "admitted metadata differs from the pinned inputs")
    return verified_receipt


def build_validated_frontier_row(admitted_config_path: str | Path, *, label: str, expected_receipt_sha256: str) -> dict:
    """A frontier row of an admitted proposal. Its byte scope comes from the receipt, never from the caller."""
    payload = _validation_json(Path(admitted_config_path).read_bytes())
    receipt = validated_pact_v2_receipt(payload)
    _check.require(receipt is not None, "layer config requires admitted PACT v2 standing")
    expected = _check.sha256(expected_receipt_sha256, where="expected receipt SHA-256")
    _check.require(payload[LAYER_CONFIG_META_KEY][SERVED_VALIDATION_KEY]["receipt_sha256"] == expected,
                   "admitted receipt SHA-256 mismatch")
    return {"label": label, "path": str(admitted_config_path), "assignment_sha256": receipt.assignment_sha256,
            PACT_V2_RECEIPT_PIN: expected, **receipt.frontier_metrics()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a served PACT v2 proposal for frontier selection.")
    for flag in ("proposal-config", "served-validation-receipt", "frontier", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("proposal-config-sha256", "served-validation-receipt-sha256", "frontier-sha256",
                 "expected-teacher-sha256", "expected-runtime-contract-sha256", "expected-exported-wire-sha256"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--schedule", type=Path, help="Pinned PQX schedule JSON (required for PQX receipts).")
    parser.add_argument("--schedule-sha256", help="SHA-256 of the pinned PQX schedule JSON.")
    parser.add_argument("--max-resident-delta-bytes", type=int, default=0,
                        help="Set the permitted byte difference per rank. A nonzero difference requires a resident cap.")
    parser.add_argument("--max-reserved-delta-bytes", type=int, default=None,
                        help="Optional per-rank allocator reserved-minus-allocated ceiling enforced on PQX receipts.")
    for field in sorted(_EXPORT_METADATA_KEYS):
        parser.add_argument(f"--{field.replace('_', '-')}", type=Path, help="Read a JSON object pinned by the receipt.")
    options = vars(parser.parse_args(argv))
    try:
        for field in _EXPORT_METADATA_KEYS:
            if (path := options[field]) is not None:
                options[field] = _check.mapping(_validation_json(path.read_bytes()), where=field)
        admit_served_pact_v2_proposal(**options)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
