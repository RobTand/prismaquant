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


#: Shape of a retired codebook rung name (the Gridbook lane, archived
#: 2026-09-02; remnant cleanup 2026-09-25, #1304). This is the one authority.
RETIRED_CODEBOOK_NAME_RE = re.compile(r"^(?:NVFP4_CB_K|FP8_CB_K)\d+$")
RETIRED_CODEBOOK_ARCHIVE = "archive/gridbook_lane_2026-09-02"
#: Cost-row fields only the retired codebook lane's min-chain encoder wrote.
_RETIRED_CODEBOOK_COST_FIELDS = (
    "cb_minchain_identity_per_expert",
    "cb_minchain_interpolation",
)


#: ``cost_source`` spellings only the retired codebook lane's RD-ladder
#: interpolation stamped (archived 2026-09-25, #1304). No live producer writes
#: them; the Tessera campaign's fitted rows use their own spelling.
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
            f"plan; that feature was archived with the Gridbook codebook lane "
            f"(#1345). See {RETIRED_CODEBOOK_ARCHIVE}/README.md."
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
        f"{where}: cost_source {source!r} was stamped by the retired Gridbook "
        f"codebook lane's RD-ladder interpolation (archived 2026-09-25, "
        f"#1304); a row carrying it cannot be priced. See "
        f"{RETIRED_CODEBOOK_ARCHIVE}/README.md."
    )


def refuse_retired_codebook_format(name: str) -> None:
    """Raise ``RetiredFormatError`` when ``name`` is a retired codebook rung.

    Returns for every other name.
    """
    if RETIRED_CODEBOOK_NAME_RE.fullmatch(str(name).upper()):
        raise RetiredFormatError(
            f"format {name!r} belongs to the retired Gridbook codebook "
            f"lane (NVFP4-CB / FP8-CB), removed on 2026-09-02; its "
            f"format, cost and render code was archived on 2026-09-25 "
            f"(#1304). A cost table, layer config or selection that "
            f"names it can no longer be priced, rendered or exported "
            f"from this repository. See {RETIRED_CODEBOOK_ARCHIVE}/"
            f"README.md."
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
                        "belongs to the retired Gridbook codebook lane's "
                        "min-chain encoder (archived 2026-09-25, #1304); a "
                        "row carrying it cannot be priced. See "
                        f"{RETIRED_CODEBOOK_ARCHIVE}/README.md.",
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


#: Exact (family, rate, row class) rows of the #1588 pre-dispatch packet
#: (PQ #2558). Fourteen (rung, unit-class) pairs over 11 unique
#: (family, rate) rates: BF16 R1152, E4M3 R1152 and E2M1 R768 each
#: appear once as routed and once as dense.
PQ1588_PREDISPATCH_ROWS = (
    ("TESSERA_BF16_K1", 960, "routed"),
    ("TESSERA_BF16_K1", 1088, "routed"),
    ("TESSERA_BF16_K1", 1152, "routed"),
    ("TESSERA_BF16_K1", 1152, "dense"),
    ("TESSERA_BF16_K1", 1408, "dense"),
    ("TESSERA_BF16_K1", 1792, "dense"),
    ("TESSERA_E4M3_K1", 768, "routed"),
    ("TESSERA_E4M3_K1", 1152, "routed"),
    ("TESSERA_E4M3_K1", 1152, "dense"),
    ("TESSERA_E4M3_K1", 1536, "dense"),
    ("TESSERA_E4M3_K1", 2048, "dense"),
    ("TESSERA_E2M1_K2", 640, "routed"),
    ("TESSERA_E2M1_K2", 768, "routed"),
    ("TESSERA_E2M1_K2", 768, "dense"),
)

#: Hour-math constants of the #1588 pre-dispatch packet (PQ #2558).
#: The 30-41 GPU-h receipt half is gone under per-shape time; the
#: encode-plus-joint cost half remains at 145-190 GPU-h. Shape-time
#: rows count (7 routed x 1 shape + 7 dense x 4 shapes) x 4 regimes.
PQ1588_PREDISPATCH_ENCODE_LOW = 145
PQ1588_PREDISPATCH_ENCODE_HIGH = 190
PQ1588_PREDISPATCH_JOINT_RECEIPT = 0
PQ1588_PREDISPATCH_SHAPE_TIME_ROWS = 140

_PQ1588_PIN_KEYS = (
    "reader_dev_pin_commit",
    "reader_dev_pin_contract_sha256",
    "serving_runtime_pinned_commit",
    "serving_runtime_pinned_version",
    "serving_runtime_pinned_contract_sha256",
    "producer_installed_contract_sha256",
)
_PQ1588_DIGEST_KEYS = (
    "tessera_export_sha256",
    "tessera_grammar_sha256",
    "installed_contract_sha256",
)
_PQ1588_OPTIONAL_DIGEST_KEYS = (
    "tessera_wire_recipes_sha256",
)
_GIT_SHA_RE = re.compile(r"[0-9a-f]{40}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def validate_pq1588_predispatch_packet(payload, path: str | None = None):
    """Validate the #1588 pre-dispatch packet shape and hour math (PQ #2558).

    This checks the packet's own structure: the exact 14-row set, the
    40-char source SHA bound to the namespace short id, the pin and
    digest key sets, and the hour-math constants. It does not check
    the values against the live repo state; the packet test re-derives
    pins, digests, legal rates and cell state through the repo APIs,
    so a stale value fails there.
    """
    if not _is_mapping(payload):
        _fail(path, "", "predispatch packet is not a mapping")
    if payload.get("schema") != "prismaquant.predispatch_packet.v1":
        _fail(path, ".schema", "must be prismaquant.predispatch_packet.v1")
    source = payload.get("source_commit")
    if not isinstance(source, str) or _GIT_SHA_RE.fullmatch(source) is None:
        _fail(path, ".source_commit", "must be a 40-char lowercase git SHA")
    provenance = payload.get("provenance")
    if not _is_mapping(provenance) or provenance.get("source_commit") != source:
        _fail(path, ".provenance.source_commit", "must equal .source_commit")
    short_id = payload.get("short_id", provenance.get("short_id"))
    if short_id != source[:8]:
        _fail(path, ".short_id", "must be the first 8 chars of .source_commit")
    pins = payload.get("pins")
    if not _is_mapping(pins) or set(pins) != set(_PQ1588_PIN_KEYS):
        _fail(path, ".pins", f"must hold exactly {sorted(_PQ1588_PIN_KEYS)}")
    digests = payload.get("input_digests")
    required_digests = set(_PQ1588_DIGEST_KEYS)
    allowed_digests = required_digests | set(_PQ1588_OPTIONAL_DIGEST_KEYS)
    if not _is_mapping(digests) or not (required_digests <= set(digests) <= allowed_digests):
        _fail(path, ".input_digests", f"must hold {sorted(required_digests)} (optional: {sorted(_PQ1588_OPTIONAL_DIGEST_KEYS)})")
    for key in sorted(digests):
        if not isinstance(digests[key], str) or _SHA256_RE.fullmatch(digests[key]) is None:
            _fail(path, f".input_digests.{key}", "must be a 64-char hex digest")
    rows = payload.get("requested_rows")
    if not isinstance(rows, list) or len(rows) != 14:
        _fail(path, ".requested_rows", "must list exactly 14 rows")
    seen = []
    for pos, row in enumerate(rows):
        where = f".requested_rows[{pos}]"
        if not _is_mapping(row):
            _fail(path, where, "row is not a mapping")
        for field in ("family", "rate", "row_class"):
            if field not in row:
                _fail(path, f"{where}.{field}", "required field missing")
        if row.get("producer_legal") is not True:
            _fail(path, f"{where}.producer_legal", "must be true")
        if row.get("priced_in_joint_pkl") is not False:
            _fail(path, f"{where}.priced_in_joint_pkl", "must be false")
        if not isinstance(row.get("qualified_structures"), list):
            _fail(path, f"{where}.qualified_structures", "must be a list")
        if not isinstance(row.get("cell_for_requested_class"), bool):
            _fail(path, f"{where}.cell_for_requested_class", "must be a boolean")
        seen.append((row["family"], row["rate"], row["row_class"]))
    if sorted(seen) != sorted(PQ1588_PREDISPATCH_ROWS):
        _fail(path, ".requested_rows", "row set differs from PQ1588_PREDISPATCH_ROWS")
    unique = payload.get("unique_rates")
    if not _is_mapping(unique):
        _fail(path, ".unique_rates", "missing or not a mapping")
    flat = sorted(
        (family, rate) for family, rates in unique.items() for rate in rates
    )
    expect_unique = sorted({(family, rate) for family, rate, _ in PQ1588_PREDISPATCH_ROWS})
    if flat != expect_unique or len(flat) != 11:
        _fail(path, ".unique_rates", "must hold the 11 unique packet rates")
    estimate = payload.get("estimate")
    if not _is_mapping(estimate):
        _fail(path, ".estimate", "missing or not a mapping")
    cost = estimate.get("cost_rows_gpu_h")
    if not _is_mapping(cost):
        _fail(path, ".estimate.cost_rows_gpu_h", "missing or not a mapping")
    if cost.get("encode_low") != PQ1588_PREDISPATCH_ENCODE_LOW:
        _fail(path, ".estimate.cost_rows_gpu_h.encode_low", "must be 145")
    if cost.get("encode_high") != PQ1588_PREDISPATCH_ENCODE_HIGH:
        _fail(path, ".estimate.cost_rows_gpu_h.encode_high", "must be 190")
    if cost.get("joint_receipt") != PQ1588_PREDISPATCH_JOINT_RECEIPT:
        _fail(path, ".estimate.cost_rows_gpu_h.joint_receipt", "must be 0")
    shape_rows = estimate.get("shape_time_rows")
    if not _is_mapping(shape_rows):
        _fail(path, ".estimate.shape_time_rows", "missing or not a mapping")
    routed = sum(1 for _, _, cls in PQ1588_PREDISPATCH_ROWS if cls == "routed")
    dense = sum(1 for _, _, cls in PQ1588_PREDISPATCH_ROWS if cls == "dense")
    if shape_rows.get("count") != (routed * 1 + dense * 4) * 4:
        _fail(path, ".estimate.shape_time_rows.count", "hour math is stale")
    if shape_rows.get("count") != PQ1588_PREDISPATCH_SHAPE_TIME_ROWS:
        _fail(path, ".estimate.shape_time_rows.count", "must be 140")
    namespace = payload.get("namespace")
    if not _is_mapping(namespace):
        _fail(path, ".namespace", "missing or not a mapping")
    if namespace.get("created") is not False:
        _fail(path, ".namespace.created", "must be false: the root stays a plan")
    root = namespace.get("proposed_root")
    if not isinstance(root, str) or source[:8] not in root:
        _fail(path, ".namespace.proposed_root", "must carry the packet short id")
    return payload


LAYER_CONFIG_META_KEY = "__prismaquant__"
RECIPE_SERVING_FIELDS = frozenset(("export_container", "tessera_serving_scope", "tp_degree"))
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
