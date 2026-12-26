"""Runtime schema checks for PrismaQuant file handoffs.

The pipeline passes several pickle/JSON artifacts between long-running
steps.  These validators intentionally check only the structural contract
that downstream code relies on, so older artifacts with extra fields still
load while malformed artifacts fail before optimization or export begins.

The contract_checks module owns the checks that contract readers across the
package share (PQ #1300): the strict JSON reader (:func:`strict_json_loads`)
and one refusal vocabulary (:class:`Contract`). Each reader keeps its own
exception type and message text; what they share is the logic.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from numbers import Integral, Real
import re

from .contract_checks import (  # noqa: F401
    Contract, exact_json_equals, strict_json_loads, unique_json_object,
)


class SchemaValidationError(ValueError):
    """Raised when a PrismaQuant handoff artifact is structurally invalid."""


class RetiredFormatError(ValueError):
    """A format name that belongs to a retired lane and is no longer served.

    It is deliberately NOT a ``KeyError``. A reader that tolerates unknown
    names with ``except KeyError`` still refuses a retired one.
    """


#: Shape of a retired codebook rung name (archived
#: 2026-09-02; remnant cleanup 2026-09-25, #1304). This is the one authority.
RETIRED_CODEBOOK_NAME_RE = re.compile(r"^(?:NVFP4_CB_K|FP8_CB_K)\d+$")
RETIRED_CODEBOOK_ARCHIVE = "retired_codebook_lane_2026-09-02"
#: Cost-row fields only the retired codebook lane's min-chain encoder wrote.
_RETIRED_CODEBOOK_COST_FIELDS = (
    "cb_minchain_identity_per_expert",
    "cb_minchain_interpolation",
)


#: ``cost_source`` spellings only the retired codebook lane's RD-ladder
#: interpolation stamped (archived 2026-09-25, #1304). No live producer writes
#: them; the anchor campaign's fitted rows use their own spelling.
RETIRED_LADDER_COST_SOURCES = frozenset({"band_interpolated", "mixed"})


#: Metadata keys that bound a cache or cost table to a source-class format
#: plan, a codebook-campaign feature archived with the lane (#1345).
RETIRED_FORMAT_PLAN_IDENTITY_KEYS = (
    "format_plan_identity_sha256",
    "source_format_plan_identity_sha256",
)


def refuse_retired_format_plan_identity(record, where: str) -> None:
    """Raise ``RetiredFormatError`` when ``record`` names a format-plan identity.

    ``source_class_format_plan`` scoped each qname's menu to its source class.
    It was archived with the codebook lane (#1345), so a cache or cost table
    built under a plan can no longer be read back against that plan. Reading
    it without the plan would price rows the plan withheld, so it refuses.
    A null value, which every artifact since then carries, passes.
    """
    if not _is_mapping(record):
        return
    for key in RETIRED_FORMAT_PLAN_IDENTITY_KEYS:
        if record.get(key) is None:
            continue
        raise RetiredFormatError(
            f"{where}: {key}={record[key]!r} binds it to a source-class format "
            f"plan archived with the retired codebook lane "
            f"({RETIRED_CODEBOOK_ARCHIVE}, #1345)."
        )


def refuse_retired_ladder_cost_source(entry, where: str = "cost row") -> None:
    """Raise ``RetiredFormatError`` when ``entry`` was priced by the retired
    codebook lane's RD ladder; return for every other row.

    ``validate_cost_payload`` calls it on every row it admits, and
    ``priced_cell.cost_entry_is_band_interpolated`` calls it on the
    rows it prices, so a table that skipped validation still refuses.
    """
    source = entry.get("cost_source") if _is_mapping(entry) else None
    if source not in RETIRED_LADDER_COST_SOURCES:
        return
    raise RetiredFormatError(
        f"{where}: cost_source {source!r} was stamped by the retired "
        f"codebook lane's RD-ladder interpolation ({RETIRED_CODEBOOK_ARCHIVE}, "
        f"#1304). This row cannot be priced."
    )


def refuse_retired_codebook_format(name: str) -> None:
    """Raise ``RetiredFormatError`` when ``name`` is a retired codebook rung.

    Returns for every other name.
    """
    if RETIRED_CODEBOOK_NAME_RE.fullmatch(str(name).upper()):
        raise RetiredFormatError(
            f"format {name!r} belongs to the retired codebook "
            f"lane (NVFP4-CB / FP8-CB, {RETIRED_CODEBOOK_ARCHIVE}). "
            f"Its format, cost and render code was archived on 2026-09-25 "
            f"(#1304). A cost table, layer config or selection that names "
            f"it can no longer be priced, rendered or exported."
        )


def _label(path: str | None) -> str:
    return str(path) if path else "<memory>"


def _fail(path: str | None, where: str, message: str) -> None:
    raise SchemaValidationError(f"{_label(path)}:{where}: {message}")


def _is_mapping(value) -> bool:
    return isinstance(value, Mapping)


def _as_non_negative_int(value, path: str | None, where: str) -> int:
    if isinstance(value, bool):
        _fail(path, where, "expected a non-negative integer")
    try:
        out = int(value)
    except (TypeError, ValueError):
        _fail(path, where, "expected a non-negative integer")
    if out < 0:
        _fail(path, where, "expected a non-negative integer")
    return out


def _as_number(value, path: str | None, where: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        _fail(path, where, "expected a number")
    return float(value)


def _as_finite_cost_number(value, path: str | None, where: str) -> float:
    """A usable cost must be finite; other handoff schemas keep their rules."""
    out = _as_number(value, path, where)
    if not math.isfinite(out):
        _fail(path, where, "expected a finite number")
    return out


def _validate_router_number_map(
    payload,
    field: str,
    path: str | None,
    *,
    integral_values: bool = False,
) -> None:
    value = payload.get(field)
    if value is None:
        return
    if not _is_mapping(value):
        _fail(path, f".{field}", "must be a mapping when present")
    for router, values in value.items():
        if not isinstance(router, str):
            _fail(path, f".{field}", "router keys must be strings")
        if not _is_mapping(values):
            _fail(path, f".{field}[{router!r}]", "must be a mapping")
        for eid, count in values.items():
            if not isinstance(eid, (str, Integral)) or isinstance(eid, bool):
                _fail(path, f".{field}[{router!r}]", "expert ids must be strings or ints")
            if integral_values:
                _as_non_negative_int(count, path, f".{field}[{router!r}][{eid!r}]")
            else:
                _as_number(count, path, f".{field}[{router!r}][{eid!r}]")


def validate_probe_payload(payload, path: str | None = None):
    """Validate the merged sensitivity-probe pickle contract."""
    if not _is_mapping(payload):
        _fail(path, "", "probe payload is not a mapping")
    stats = payload.get("stats")
    if not _is_mapping(stats):
        _fail(path, ".stats", "missing or not a mapping")
    for name, entry in stats.items():
        if not isinstance(name, str):
            _fail(path, ".stats", "stat keys must be strings")
        if not _is_mapping(entry):
            _fail(path, f".stats[{name!r}]", "entry is not a mapping")
        if "n_params" not in entry:
            _fail(path, f".stats[{name!r}].n_params", "required field missing")
        _as_non_negative_int(entry["n_params"], path, f".stats[{name!r}].n_params")
        for optional in ("in_features", "out_features", "num_experts"):
            if optional in entry and entry[optional] is not None:
                _as_non_negative_int(
                    entry[optional], path, f".stats[{name!r}].{optional}"
                )
    meta = payload.get("meta", {})
    if meta is not None and not _is_mapping(meta):
        _fail(path, ".meta", "must be a mapping when present")
    _validate_router_number_map(payload, "router_counts", path)
    _validate_router_number_map(payload, "router_active_counts", path, integral_values=True)
    router_totals = payload.get("router_totals")
    if router_totals is not None:
        if not _is_mapping(router_totals):
            _fail(path, ".router_totals", "must be a mapping when present")
        for router, total in router_totals.items():
            if not isinstance(router, str):
                _fail(path, ".router_totals", "router keys must be strings")
            _as_non_negative_int(total, path, f".router_totals[{router!r}]")
    expert_info = payload.get("expert_info", {})
    if expert_info is not None:
        if not _is_mapping(expert_info):
            _fail(path, ".expert_info", "must be a mapping when present")
        for name, pair in expert_info.items():
            if not isinstance(name, str):
                _fail(path, ".expert_info", "expert-info keys must be strings")
            if (not isinstance(pair, Sequence)
                    or isinstance(pair, (str, bytes))
                    or len(pair) != 2):
                _fail(path, f".expert_info[{name!r}]", "must be a 2-item sequence")
            router, eid = pair
            if not isinstance(router, str):
                _fail(path, f".expert_info[{name!r}][0]", "router qname must be a string")
            if not isinstance(eid, (str, Integral)) or isinstance(eid, bool):
                _fail(path, f".expert_info[{name!r}][1]", "expert id must be a string or int")
    return payload


def validate_cost_payload(payload, path: str | None = None):
    """Validate cost structure and finite numeric signals on non-error rows."""
    if not _is_mapping(payload):
        _fail(path, "", "cost payload is not a mapping")
    costs = payload.get("costs")
    if not _is_mapping(costs):
        _fail(path, ".costs", "missing or not a mapping")
    for part in ("provenance", "meta"):
        refuse_retired_format_plan_identity(
            payload.get(part), f"{_label(path)}.{part}")
    formats = payload.get("formats", [])
    if formats is not None:
        if not isinstance(formats, Sequence) or isinstance(formats, (str, bytes)):
            _fail(path, ".formats", "must be a sequence of format names")
        for idx, fmt in enumerate(formats):
            if not isinstance(fmt, str):
                _fail(path, f".formats[{idx}]", "format name must be a string")
            refuse_retired_codebook_format(fmt)
    for name, layer_costs in costs.items():
        if not isinstance(name, str):
            _fail(path, ".costs", "layer keys must be strings")
        if not _is_mapping(layer_costs):
            _fail(path, f".costs[{name!r}]", "entry is not a mapping")
        for fmt, entry in layer_costs.items():
            if not isinstance(fmt, str):
                _fail(path, f".costs[{name!r}]", "format keys must be strings")
            refuse_retired_codebook_format(fmt)
            if not _is_mapping(entry):
                _fail(path, f".costs[{name!r}][{fmt!r}]", "entry is not a mapping")
            if "error" in entry:
                continue
            has_signal = False
            for field in (
                "weight_mse",
                "predicted_dloss",
                "output_mse",
            ):
                if field in entry:
                    _as_finite_cost_number(
                        entry[field], path, f".costs[{name!r}][{fmt!r}].{field}"
                    )
                    has_signal = True
            if "cost_source" in entry and not isinstance(entry["cost_source"], str):
                _fail(
                    path,
                    f".costs[{name!r}][{fmt!r}].cost_source",
                    "must be a string when present",
                )
            refuse_retired_ladder_cost_source(
                entry, f"{_label(path)}.costs[{name!r}][{fmt!r}]")
            if "weight_mse_per_expert" in entry:
                values = entry["weight_mse_per_expert"]
                if (not isinstance(values, Sequence)
                        or isinstance(values, (str, bytes))):
                    _fail(
                        path,
                        f".costs[{name!r}][{fmt!r}].weight_mse_per_expert",
                        "must be a sequence when present",
                    )
                for idx, value in enumerate(values):
                    _as_finite_cost_number(
                        value,
                        path,
                        f".costs[{name!r}][{fmt!r}]"
                        f".weight_mse_per_expert[{idx}]",
                    )
            if "cost_source_per_expert" in entry:
                values = entry["cost_source_per_expert"]
                if (not isinstance(values, Sequence)
                        or isinstance(values, (str, bytes))
                        or not all(isinstance(value, str) for value in values)):
                    _fail(
                        path,
                        f".costs[{name!r}][{fmt!r}].cost_source_per_expert",
                        "must be a sequence of strings when present",
                    )
                mse_values = entry.get("weight_mse_per_expert")
                if (isinstance(mse_values, Sequence)
                        and not isinstance(mse_values, (str, bytes))
                        and len(values) != len(mse_values)):
                    _fail(
                        path,
                        f".costs[{name!r}][{fmt!r}].cost_source_per_expert",
                        "must match weight_mse_per_expert length",
                    )
            for field in _RETIRED_CODEBOOK_COST_FIELDS:
                if field in entry:
                    _fail(
                        path,
                        f".costs[{name!r}][{fmt!r}].{field}",
                        "belongs to the retired codebook lane's "
                        f"min-chain encoder ({RETIRED_CODEBOOK_ARCHIVE}, #1304). "
                        "This row cannot be priced.",
                    )
            if ("output_mse_measured" in entry
                    and not isinstance(entry["output_mse_measured"], bool)):
                _fail(
                    path,
                    f".costs[{name!r}][{fmt!r}].output_mse_measured",
                    "must be a boolean when present",
                )
            if not has_signal:
                _fail(
                    path,
                    f".costs[{name!r}][{fmt!r}]",
                    "usable cost entry needs weight_mse, predicted_dloss, or output_mse",
                )
    return payload


LAYER_CONFIG_META_KEY = "__prismaquant__"
RECIPE_SERVING_FIELDS = frozenset(("export_container", "serving_scope", "tp_degree"))
RECIPE_LANE_METADATA_FIELDS = frozenset((
    "serving_lane_provenance", "serve_constraints", "measured_runtime_search",
    "target_profile", "target_profile_requested", "target_profile_default",
    "pact_v2_served_validation",
))


def validate_assignment_metadata_location(payload: Mapping, path: str | None = None) -> None:
    """An envelope keeps reserved metadata outside its assignment map."""
    entries = payload.get("assignment")
    if _is_mapping(entries) and LAYER_CONFIG_META_KEY in entries:
        _fail(path, "assignment", f"{LAYER_CONFIG_META_KEY} belongs outside the assignment")


def validate_layer_config_payload(payload, path: str | None = None):
    """Validate allocator/exporter layer_config JSON shape."""
    if not _is_mapping(payload):
        _fail(path, "", "layer_config is not a JSON object")
    for name, entry in payload.items():
        if not isinstance(name, str):
            _fail(path, "", "layer_config keys must be strings")
        if name == LAYER_CONFIG_META_KEY:
            # Reserved allocator-metadata block (layer_config.LAYER_CONFIG_META_KEY):
            # travels with the assignment, is not a tensor entry.
            if not _is_mapping(entry):
                _fail(path, f"[{name!r}]", "reserved metadata must be an object")
            continue
        where = f"[{name!r}]"
        if isinstance(entry, dict):
            dt = entry.get("data_type")
            if not isinstance(dt, str):
                _fail(path, f"{where}.data_type", "required string field missing")
            if "bits" in entry:
                _as_non_negative_int(entry["bits"], path, f"{where}.bits")
            if "group_size" in entry and entry["group_size"] is not None:
                _as_non_negative_int(entry["group_size"], path, f"{where}.group_size")
            continue
        if isinstance(entry, str):
            continue
        if isinstance(entry, int) and not isinstance(entry, bool):
            continue
        _fail(path, where, "entry must be a format dict, string, or integer")
    return payload
