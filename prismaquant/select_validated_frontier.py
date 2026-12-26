"""Select a measured frontier point from assignment-KL validation output.

A rate-axis pick is refused by default because the byte-matched uniform comparison is absent, and acknowledged per run because building the candidate is a precondition of that comparison, not a way around it (#117).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections.abc import Mapping, Sequence
from itertools import groupby
from pathlib import Path

from prismaquant import format_registry as fr
from prismaquant.activation_operators import HOST_BF16_FORMAT, is_mcw1_format
from prismaquant.layer_config import (
    BODY_ASSIGNMENT_BPP_SCOPE,
    HEAD_INCLUSIVE_ASSIGNMENT_BPP_SCOPE,
    LAYER_CONFIG_META_KEY,
    PACT_V2_RECEIPT_PIN,
    PACT_V2_SERVED_VALIDATION_SCHEMA,
    RECIPE_SERVING_FIELDS,
    RESOLVED_ASSIGNMENT_SCHEMA,
    SERVED_VALIDATION_KEY,
    VALIDATED_FRONTIER_ASSIGNMENT_SCHEMA,
    assignment_standing,
    assignment_standing_fields,
    canonicalize_format,
    is_layer_config_meta_key,
    kl_measurement_scope,
    require_common_kl_input_binding,
    layer_config_metadata,
    quantizable_population_counts,
    require_bound_assignment_policy,
    require_embedding_owner_for_host_format,
    row_matches_kl_scope,
    verified_resolved_assignment_payload,
)
from prismaquant.saturation_select import find_saturation_bpp, kneedle_chord_index
from prismaquant.saturation_select import log_error_values as _log_error_values
from prismaquant.footprint import (
    assignment_serialization_sha256,
    whole_artifact_budget_from_assignment_payload,
)
from .serving_scope_metadata import recipe_serving_metadata
from .contract_checks import strict_json_loads
from .digests import DIRECT_ASCII_INDENT2_LAX, DIRECT_ASCII_STRICT
from .pact_v2_promotion import (
    ACCOUNTING_FIELDS, DECODE_METRICS, PACT_V2_PAYLOAD_BPP_SCOPE, PAYLOAD_BPP_SCOPES, canonical_decode_workload,
    frontier_observations, validated_pact_v2_receipt, whole_model_bpp,
)

_PROPOSAL_REFUSAL = "proposal-only PACT frontiers require served validation before selection"
_MIXED_REFERENCE_REFUSAL = "mixed reference requires served PACT promotion"
_DECODE_MODES = ("latency-constrained", "best-tok-per-j")


def _load_json(path: str | Path):
    return strict_json_loads(Path(path).read_text(), duplicate=lambda key: ValueError(f"duplicate JSON key {key!r}"))


def _read_cached_json(path: str | Path, cache: dict[str, object] | None):
    key = str(path)
    if cache is not None and key in cache:
        return cache[key]
    payload = _load_json(path)
    if cache is not None:
        cache[key] = payload
    return payload


def _refuse_proposal(payload, *, verified_standing: Mapping | None = None) -> None:
    for standing in assignment_standing(payload):
        if (verified_standing is not None and standing.get("schema") == PACT_V2_SERVED_VALIDATION_SCHEMA
                and DIRECT_ASCII_STRICT.encoded(standing) == DIRECT_ASCII_STRICT.encoded(verified_standing)):
            continue
        if ("schema" in standing or "prefill_frontier_replay" in standing
                or standing.get("selection_status") in ("proposal", "validated")
                or standing.get("research_only") is True or standing.get("certifies_placement") is False):
            raise ValueError(_PROPOSAL_REFUSAL)


def _checked_frontier_source(payload):
    try:
        receipt = validated_pact_v2_receipt(payload)
    except (TypeError, ValueError) as exc:
        raise ValueError(_PROPOSAL_REFUSAL) from exc
    standing = assignment_standing_fields(payload[LAYER_CONFIG_META_KEY]) if receipt is not None else None
    _refuse_proposal(payload, verified_standing=standing)
    return receipt, standing


def _saturation_pick(frontier: Sequence[Mapping], z: float) -> tuple[int, dict]:
    """Saturation B* over the measured frontier (the unconstrained selector).

    Builds the bpp grid + a (kl, kl_stderr) lookup from the measured lower
    envelope and runs ``find_saturation_bpp``: B* is the lowest bpp whose KL is
    within z * combined stderr of the highest-bpp asymptote. Returns the chosen
    frontier index and the full saturation result (trace/slopes/measured) for
    the summary. ``no_noise_floor`` is set when the frontier carries no positive
    per-bpp stderr (single-rep validation): the band is then 0, so B* collapses
    to the asymptote (ship the most bits) — a safe but uninformative degenerate
    that the caller must surface (run validation with --calib-repeats>=4).
    """
    grid = [float(r["bpp"]) for r in frontier]
    kl_by = {float(r["bpp"]): float(r["kl"]) for r in frontier}

    def _se(r):
        se = r.get("kl_stderr")
        try:
            se = float(se)
        except (TypeError, ValueError):
            return 0.0
        return se if math.isfinite(se) and se > 0.0 else 0.0

    se_by = {float(r["bpp"]): _se(r) for r in frontier}
    result = find_saturation_bpp(
        grid, lambda b: (kl_by[b], se_by[b]), z=z,
    )
    result["no_noise_floor"] = not any(v > 0.0 for v in se_by.values())
    bstar = result["bpp"]
    idx = min(range(len(frontier)), key=lambda i: abs(float(frontier[i]["bpp"]) - bstar))
    return idx, result


def _load_assignment(path: str | Path) -> dict[str, str]:
    payload = _load_json(path)
    receipt, _ = _checked_frontier_source(payload)
    return _assignment_from_payload(payload, where=str(path), flat=receipt is not None)


def _destination_metadata_for_assignment(
    path: Path, assignment: Mapping[str, str], *, serving: Mapping, served: bool = False,
) -> dict:
    """Keep destination claims only for the exact assignment that owned them.

    An old destination cannot supply wire or scale claims for a new pick.
    Compare the complete canonical assignment, including retained BF16 units;
    comparing only selected Tessera names would miss changed fixed resources.
    """
    if not path.exists():
        return {}
    payload = _load_json(path)
    receipt, _ = _checked_frontier_source(payload)
    metadata = layer_config_metadata(payload)
    if served and metadata and receipt is None:
        raise ValueError("use a new output layer config to preserve destination metadata")
    if not served and receipt is not None:
        raise ValueError("destination PACT v2 receipt requires a served PACT v2 row")
    from .lane_spec import layer_config_meta_prefixes

    lane_prefixes = layer_config_meta_prefixes()
    coupled = sorted(
        key for key in metadata.keys() | (payload.keys() & RECIPE_SERVING_FIELDS)
        if key.startswith(lane_prefixes) or key in {
            "population", "serving_lane_provenance", "serve_constraints",
            "measured_runtime_search", SERVED_VALIDATION_KEY,
        }
    )
    changed = (
        bool(coupled)
        and _assignment_from_payload(payload, where=str(path), flat=receipt is not None) != dict(assignment))
    if changed and coupled == ["serving_lane_provenance"]:
        # A laneless allocation's provenance is a pure function of the
        # assignment and the recipe's target profile (#1387), so a new pick
        # recomputes it instead of inheriting the old one. Lane-declared
        # claims (wire, scale, scope) cannot be recomputed here and still refuse.
        from .allocator_candidates import recompute_serving_lane_provenance

        metadata = dict(metadata)
        recomputed = recompute_serving_lane_provenance(
            dict(assignment), metadata.get("target_profile"))
        if recomputed is not None:
            metadata["serving_lane_provenance"] = recomputed
        else:
            # No declared profile, or units whose route needs a serving
            # context this assignment does not carry: a derivation would be a
            # different claim than the allocator made. The old claim describes
            # another assignment, so drop it and stamp nothing.
            metadata.pop("serving_lane_provenance", None)
    elif changed:
        raise ValueError(
            "destination assignment-coupled metadata cannot describe the selected "
            f"assignment: {', '.join(coupled)}; publish a recipe from the allocator "
            "for this exact assignment with its verified wire, scale and serving "
            "provenance before frontier selection"
        )
    try:
        destination_serving = recipe_serving_metadata(payload, base=serving, where="destination")
    except ValueError as exc:
        raise ValueError(f"destination serving metadata conflicts with the selected assignment: {exc}") from exc
    if scope := destination_serving.get("tessera_serving_scope"):
        measured = serving.get("tessera_serving_scope")
        if measured is None:
            raise ValueError("destination carries an unmeasured Tessera serving scope; remeasure")
        if scope.get("tp_degree", 1) != measured.get("tp_degree", 1):
            raise ValueError("destination TP conflicts with the measured assignment")
    metadata.update({key: destination_serving[key] for key in destination_serving
                     if key in payload or key in metadata})
    metadata.pop("tp_degree", None)
    return metadata


def _assignment_from_payload(
    payload: Mapping[str, object],
    *,
    where: str,
    flat: bool = False,
) -> dict[str, str]:
    raw = payload.get("assignment") if not flat and isinstance(payload, Mapping) else None
    if raw is None and isinstance(payload, Mapping):
        raw = payload
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: expected assignment JSON object")
    # Entries may be format-name strings ({qname: "NVFP4"}) or AutoRound-style
    # dicts ({qname: {"data_type": "nv_fp", "bits": 4, ...}}); str().upper() on
    # a dict silently fabricates a garbage format name. Strings go through the
    # registry canonicalizer (which keeps FP8_SOURCE & friends and preserves
    # lowercase @activation_contract suffixes on lane-owned formats); dicts go
    # through the layer-config parser. Unknown names still fail loudly at
    # fr.get_format in _layer_config_from_assignment.
    return {
        str(name): (
            fr.canonical_format_name(fr.normalize_format_input(fmt))
            if isinstance(fmt, str)
            else canonicalize_format(fmt)
        )
        for name, fmt in raw.items()
        if str(name).strip() and not is_layer_config_meta_key(name)
        and not (raw is payload and not flat and name in RECIPE_SERVING_FIELDS)
    }


def _resolved_measured_assignment(row: Mapping) -> dict[str, str]:
    payload = verified_resolved_assignment_payload(row)
    assignment = _assignment_from_payload(payload, where=f"resolved measured assignment {row.get('label')!r}")
    digest = assignment_serialization_sha256(assignment)
    if row.get("assignment_sha256") != digest or payload.get("assignment_sha256") != digest:
        raise ValueError(
            "resolved measured assignment does not match the exact assignment identity bound to its KL result"
        )
    return assignment


def _legacy_measured_digest(row: Mapping, source) -> str:
    where = f"legacy measured assignment {row.get('label') or row['path']!r}"
    if not isinstance(source, Mapping):
        raise ValueError(f"{where} requires a readable assignment")
    assignment = _assignment_from_payload(source, where=where)
    if not assignment:
        raise ValueError(f"{where} requires a nonempty assignment")
    digest = assignment_serialization_sha256(assignment)
    expected = row.get("assignment_sha256")
    if expected is not None:
        matches = expected == digest
    else:
        matches = row.get("assignment_hash") == [list(item) for item in sorted(assignment.items())]
    if not matches:
        raise ValueError(f"{where} does not match the assignment identity bound to its KL result")
    return digest


def _measured_bpp_accounting(row: Mapping, *, pact: bool) -> tuple[str, int | None]:
    scope = row.get("bpp_scope")
    fields = [row[key] for key in ("quantizable_params", "bpp_quantizable_params") if key in row]
    if any(type(value) is not int or value <= 0 for value in fields) or len(set(fields)) > 1:
        raise ValueError("invalid or conflicting measured quantizable_params; remeasure")
    count = fields[0] if fields else None
    if pact:  # The receipt binds the scope; a missing scope is not Tessera by default.
        if row.get("bpp_scope") not in PAYLOAD_BPP_SCOPES.values():
            raise ValueError(f"PACT row without a receipt-bound payload bpp scope: {row.get('bpp_scope')!r}")
        return row["bpp_scope"], count
    if scope == PACT_V2_PAYLOAD_BPP_SCOPE:
        if row.get("comparison_only"):
            raise ValueError(_MIXED_REFERENCE_REFUSAL)
        raise ValueError("measured PACT bpp scope requires a verified receipt or campaign control")
    if "bpp_scope" in row and scope not in (BODY_ASSIGNMENT_BPP_SCOPE, HEAD_INCLUSIVE_ASSIGNMENT_BPP_SCOPE):
        raise ValueError("measured bpp scope is unknown")
    measured = row.get("resolved_assignment_payload", row)
    population = measured.get("quantizable_population")
    if population is not None:
        body, head = quantizable_population_counts(population)
        possible = {BODY_ASSIGNMENT_BPP_SCOPE: body}
        if head:
            possible[HEAD_INCLUSIVE_ASSIGNMENT_BPP_SCOPE] = body + head
        if scope is not None and scope not in possible:
            raise ValueError("measured bpp scope differs from the quantizable population; remeasure")
        if count is not None:
            for basis, params in possible.items():
                if count == params and scope in (None, basis):
                    return basis, count
            raise ValueError("measured quantizable_params differ from the quantizable population; remeasure")
        if scope is not None:
            if measured is row:
                raise ValueError("legacy bpp denominator is unbound; remeasure")
            return scope, possible[scope]
    if scope is not None:
        return scope, count
    raise ValueError(f"{row.get('label') or row.get('path')}: cannot establish measured bpp scope; remeasure")


def _layer_config_from_assignment(assignment: Mapping[str, str], structures: Mapping[str, str] | None = None) -> dict:
    def entry(name, value):
        if value == HOST_BF16_FORMAT or is_mcw1_format(value):
            return require_embedding_owner_for_host_format(str(name), canonicalize_format(value))
        structure = structures[name] if structures is not None else None
        return fr.get_format(value, structure=structure).autoround_config()
    return {str(name): entry(name, str(fmt).strip()) for name, fmt in sorted(assignment.items())}


def _kneedle_convex_decreasing(
    points: Sequence[Mapping[str, float]],
    *,
    log_error: bool = True,
) -> int:
    """Return knee index for points sorted by increasing bpp, decreasing KL."""
    if len(points) < 3:
        return min(
            range(len(points)),
            key=lambda i: (float(points[i]["kl"]), float(points[i]["bpp"])),
        )
    xs = [float(p["bpp"]) for p in points]
    ys = [float(p["kl"]) for p in points]
    if log_error:
        ys = _log_error_values(ys)
    idx = kneedle_chord_index(xs, ys)
    return min(range(len(points)), key=lambda i: (ys[i], xs[i])) if idx is None else idx


def kneedle_comparison(points: Sequence[Mapping[str, float]]) -> dict:
    if len(points) < 3:
        return {"enabled": False, "reason": "too_few_frontier_points"}

    def _record(mode: str, idx: int) -> dict:
        row = points[idx]
        return {
            "mode": mode,
            "label": row.get("label"),
            "bpp": float(row["bpp"]),
            "kl": float(row["kl"]),
            "index": int(idx),
        }

    log_idx = _kneedle_convex_decreasing(points, log_error=True)
    raw_idx = _kneedle_convex_decreasing(points, log_error=False)
    return {
        "enabled": True,
        "primary": "log_error",
        "log_error": _record("log_error", log_idx),
        "raw_linear": _record("raw_linear", raw_idx),
    }


TAIL_VETO_COLUMNS: tuple[str, ...] = ("kl_p95", "kl_p99", "kl_max", "nll_mean", "nll_p99")
TAIL_VETO_CHOICES: tuple[str, ...] = ("none", "kl_p99", "kl_max", "nll_p99")
#: Per-repeat values of each tail statistic, emitted by
#: `validate_assignments_kl._kl_repeat_summary` at zero extra forward cost.
TAIL_REPEAT_COLUMNS: tuple[str, ...] = tuple(f"{c}_repeats" for c in TAIL_VETO_COLUMNS)
#: The contract statistic (R9/D1, ruled 2026-07-30). `kl_max` — the worst
#: sequence — is the statistic that would have caught the broken 27B that passed
#: on the mean while 80% of its prompts were bad (§7.2's ship gate already
#: guards the p99 per-prompt NLL for the same reason).
DEFAULT_TAIL_VETO: str = "kl_max"
#: `--tail-eta auto`: derive the slack instead of picking one (house rule 2).
DEFAULT_TAIL_ETA: str = "auto"
#: Exit status when the selector refuses to certify a rate-axis pick (#117).
#: The recipe files are still written -- the byte-matched uniform control is
#: built FROM the candidate plan downstream -- but the pipeline must not walk
#: on to export on an uncertified selection.
RATE_AXIS_UNCERTIFIED_EXIT: int = 2
#: Env spelling of the per-run acknowledgement key: carries the same run id
#: for drivers that cannot pass the flag. An explicit flag always wins.
ACKNOWLEDGE_OUTSTANDING_UNIFORM_CONTROL_ENV: str = (
    "PRISMAQUANT_ACKNOWLEDGE_OUTSTANDING_UNIFORM_CONTROL"
)


def rate_axis_rungs(assignment: Mapping[str, str]) -> list[str]:
    """Sorted unique rate-axis rung names in a selected assignment.

    The axis is defined by the lane that owns the name grammar
    (``format_registry.rate_axis_format``, read off the lane spec's
    ``format_families``), never by a list restated here: today the only
    rate-axis container is Tessera, and a future container adds itself by
    declaring a ``rate_axis`` family in its lane spec.
    """
    return sorted({
        str(fmt)
        for fmt in assignment.values()
        if fr.rate_axis_format(fmt)
    })


def rate_axis_uniform_control_status(
    *,
    selected: Mapping,
    assignment: Mapping[str, str],
    rungs: Sequence[str],
    n_rows: int,
    acknowledged: tuple[str, str] | None,
) -> dict:
    """The uniform-control record stamped on a rate-axis pick (#117).

    Measured 2026-09-02: a Tessera allocation served 2.00x worse KL than a
    byte-matched uniform arm while every check this stage owns passed, and an
    oracle over the same menu reaches only 0.941x of uniform -- so no ranking
    this stage can do closes the gap. Three states, all stamped in data, not
    just in a log line:

    * ``outstanding`` -- the pick is non-uniform and no key was given: the
      comparison is absent, so the stage refuses to certify (the caller exits
      ``RATE_AXIS_UNCERTIFIED_EXIT``).
    * ``acknowledged`` -- the pick is non-uniform and a per-run key was given:
      the comparison is still absent, but building the candidate is a
      precondition of running it, not a way around it, so the stage walks on
      with the run id stamped. The wall sits at publication (#121).
    * ``not_applicable`` -- the pick is itself uniform (one distinct format
      over every assigned unit, BF16 included): a uniform arm is its own
      control, so there is nothing to corroborate at this stage.
    """
    record = {
        "rate_axis_formats": list(rungs),
        "selected_label": selected.get("label"),
        "selected_measured_kl": selected.get("kl"),
        "selected_bpp": selected.get("bpp"),
        "selected_artifact_bytes": selected.get("artifact_bytes"),
    }
    n_units = len(assignment)
    if len({str(fmt) for fmt in assignment.values()}) <= 1:
        return {
            **record,
            "status": "not_applicable",
            "reason": "uniform_assignment",
            "compared": (
                "nothing: the selected assignment is itself uniform "
                f"({n_units} assigned unit(s), one distinct format); a "
                "uniform arm is its own control"
            ),
            "to_pass": (
                "nothing at this stage; what the artifact owes at "
                "publication is the publication gate's decision (shipcard "
                "uniform_control slot)"
            ),
        }
    if acknowledged is not None:
        run, via = acknowledged
        return {
            **record,
            "status": "acknowledged",
            "acknowledged_run": run,
            "acknowledged_via": via,
            "compared": (
                f"re-ranked {n_rows} allocator Pareto rows on measured KL; "
                "no byte-matched uniform arm in the validation set; "
                f"acknowledged by run {run!r} via {via} to proceed with "
                "building the candidate the control needs"
            ),
            "to_pass": (
                "build the byte-matched uniform control from the candidate "
                "plan, serve it beside the candidate, and close the shipcard "
                "uniform_control slot (shipcard_cli fill-control); verify "
                "and publish refuse until then"
            ),
        }
    return {
        **record,
        "status": "outstanding",
        "compared": (
            f"re-ranked {n_rows} allocator Pareto rows on measured KL; "
            "no byte-matched uniform arm in the validation set"
        ),
        "to_pass": (
            "build the byte-matched uniform control from the candidate plan, "
            "serve it beside the candidate, and close the shipcard "
            "uniform_control slot (shipcard_cli fill-control); verify and "
            "publish refuse until then"
        ),
    }


def parse_tail_eta(value: float | str) -> float | str:
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "auto"
    if type(value) in (float, int, str):
        try:
            eta = float(value)
        except (ValueError, OverflowError):
            pass
        else:
            if math.isfinite(eta) and eta >= 0:
                return eta
    raise ValueError(f"--tail-eta requires 'auto' or a finite nonnegative number, got {value!r}")


def tail_eta_auto(row: Mapping, column: str) -> tuple[float, str]:
    """Derived tail-veto slack for one incumbent row: `stderr(tail)/mean(tail)`.

    **The derivation.** The veto asks whether a candidate's tail is *really*
    worse than the incumbent's, and the only scale on which "really" means
    anything is the noise of the statistic itself. `--calib-repeats` already
    re-measures every row on independent calibration draws, so each tail
    statistic arrives as a small sample (`<column>_repeats`); its relative
    standard error — `std/sqrt(n)` over `mean` — is exactly "how much this tail
    moves when nothing about the assignment changes". A candidate inside that
    band is not distinguishable from the incumbent and is admitted; one outside
    it is a real tail regression and is refused. Floored at 0 (a negative or
    non-finite spread means no slack, not negative slack).

    This is deliberately *not* a constant: §5's single-seed history (+10% that
    flipped to −5.2% across repeats; between-seed std ~0.02) is the reason a
    hand-set eta would be either vacuous or arbitrary at different scales.

    Returns `(eta, source)` where `source` is one of `derived`,
    `single_repeat` (n<2 — no spread exists, so the slack degrades to a strict
    0 and the caller must say so out loud), `absent` (pre-R9 row that carries no
    per-repeat tails) or `degenerate` (non-positive/non-finite mean).
    """
    repeats = row.get(f"{column}_repeats")
    if repeats is None:
        return 0.0, "absent"
    try:
        vals = [float(v) for v in repeats]
    except (TypeError, ValueError):
        return 0.0, "absent"
    vals = [v for v in vals if math.isfinite(v)]
    if len(vals) < 2:
        return 0.0, "single_repeat"
    mean = sum(vals) / len(vals)
    if not math.isfinite(mean) or mean <= 0.0:
        return 0.0, "degenerate"
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    stderr = math.sqrt(max(var, 0.0)) / math.sqrt(len(vals))
    eta = stderr / mean
    if not math.isfinite(eta):
        return 0.0, "degenerate"
    return max(eta, 0.0), "derived"


def _tail_value(row: Mapping, column: str) -> float | None:
    value = row.get(column)
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def tail_veto_inert_reason(rows: Sequence[Mapping], column: str | None) -> str | None:
    """Why the veto cannot bind on these rows, or None when it can.

    With the veto DEFAULT-ON, a validation JSON written before R9 carries no
    tail column at all: vetoing every row would empty the frontier and turn a
    stale input into a crash. The veto goes inert instead — loudly, never
    silently — and selection falls back to the KL envelope alone.
    """
    if column is None:
        return None
    if not any(_tail_value(row, column) is not None for row in rows):
        return "tail_column_absent_on_every_row"
    return None


def _row_metric(row: Mapping, metric: str) -> float | None:
    candidates: tuple[str, ...]
    # ``kl_mean`` is the canonical mean key (R28); ``last_token_kl`` is the
    # deprecated alias kept one cycle, and stays first so rows written by both
    # the old and new writer resolve identically.
    if metric == "ucb":
        candidates = (
            "kl_ucb", "validation_kl_ucb", "last_token_kl_ucb",
            "last_token_kl", "kl_mean", "kl",
        )
    else:
        candidates = ("last_token_kl", "kl_mean", "validation_kl", "kl")
    for key in candidates:
        value = row.get(key)
        if value is not None:
            return float(value)
    return None


def _accounting_payloads(row: Mapping, source) -> tuple[Mapping, ...]:
    if PACT_V2_RECEIPT_PIN in row:
        return (row,)
    if "resolved_assignment_payload" in row or "resolved_assignment_payload_sha256" in row:
        resolved = row.get("resolved_assignment_payload")
        return (row, resolved) if isinstance(resolved, Mapping) else (row,)
    return (row, source) if isinstance(source, Mapping) else (row,)


def _artifact_bytes_for_row(row: Mapping, source) -> int | None:
    """Conservative whole-artifact selection bound, or None when unpriced.

    A raw safetensors tensor-span estimate is deliberately not accepted as a
    directory budget. Modern allocator payloads expose
    ``whole_artifact_upper_bound_bytes`` (tensor spans + operator reserve) and
    keep ``artifact_bytes`` only as a scope-stamped compatibility alias.
    """
    for payload in _accounting_payloads(row, source):
        if not isinstance(payload, Mapping):
            continue
        value = payload.get("whole_artifact_upper_bound_bytes")
        if value is None and str(payload.get("artifact_byte_scope", "")).startswith(
            "selection_upper_bound_"
        ):
            value = payload.get("artifact_bytes")
        if value is not None:
            return value if type(value) is int and value >= 0 else None
    return None


def _row_surrogate(row: Mapping) -> dict:
    """A row's surrogate value and the basis that names what it measures.

    Validation's local row estimate is not a recorded DP objective, and it is
    comparable only under its own ``mse.predicted_dloss_basis``: a row written
    before that label existed carries the allocator's recorded sum under the
    same ``mse.predicted_dloss_sum`` key. Historical rows may carry an explicit
    top-level ``surrogate_loss``, which takes precedence and names no basis.
    """
    if row.get("surrogate_loss") is not None:
        return {"surrogate_loss": row["surrogate_loss"], "surrogate_basis": None}
    mse = row.get("mse") or {}
    return {"surrogate_loss": mse.get("predicted_dloss_sum"),
            "surrogate_basis": mse.get("predicted_dloss_basis")}


def _bind_served_row(row: Mapping, source) -> tuple[Mapping, bool]:
    pin = row if PACT_V2_RECEIPT_PIN in row else next((
        standing for standing in assignment_standing(row)
        if standing.get("schema") == PACT_V2_SERVED_VALIDATION_SCHEMA
    ), None)
    receipt, verified_standing = _checked_frontier_source(source)
    if pin is None:
        _refuse_proposal(row)
        resolved = row.get("resolved_assignment_payload")
        if "resolved_assignment_payload" in row or "resolved_assignment_payload_sha256" in row:
            _resolved_measured_assignment(row)
        elif receipt is not None:
            raise ValueError("PACT v2 frontier row requires a receipt and assignment SHA-256")
        else:
            require_bound_assignment_policy(row, {})
        message = "measured row cannot authenticate its Tessera serving scope; remeasure"
        try:
            bound = recipe_serving_metadata(resolved) if resolved is not None else {}
            declared = recipe_serving_metadata(source if isinstance(source, Mapping) else {}, base=bound)
            if resolved is None:
                declared = recipe_serving_metadata(row, base=declared)
        except ValueError as exc:
            raise ValueError(f"{message}: {exc}") from exc
        if resolved is not None and resolved.get("schema") != RESOLVED_ASSIGNMENT_SCHEMA:
            if (resolved.get("schema") != "prismaquant.validated_resolved_assignment.v1"
                    or "tessera_serving_scope" not in bound):
                raise ValueError(message)
        scope = bound.get("tessera_serving_scope")
        if declared.get("tessera_serving_scope") != scope:
            raise ValueError(message)
        return row, scope is not None
    if verified_standing is None:
        raise ValueError(_PROPOSAL_REFUSAL)
    for key in (PACT_V2_RECEIPT_PIN, "assignment_sha256"):
        if pin.get(key) != verified_standing[key]:
            raise ValueError(f"PACT v2 frontier row {key} mismatch")
    _refuse_proposal(row, verified_standing=verified_standing)
    if ("resolved_assignment_payload" in row or "resolved_assignment_payload_sha256" in row) and (
        _resolved_measured_assignment(row) != _assignment_from_payload(source, where=str(row.get("path")), flat=True)
    ):
        raise ValueError("resolved measured assignment differs from the served PACT v2 assignment")
    return ({"label": row.get("label"), "path": row.get("path"), PACT_V2_RECEIPT_PIN: pin[PACT_V2_RECEIPT_PIN],
             "assignment_sha256": receipt.assignment_sha256, **receipt.frontier_metrics()}, False)


def _report_observations(row: Mapping, source, bpp: float, count: int | None) -> dict:
    values = {k: row[k] for k in (*DECODE_METRICS, "decode_workload") if row.get(k) is not None}
    if count is not None:
        values["quantizable_params"] = count
    accounting = (*ACCOUNTING_FIELDS, "resident_by_rank")
    for payload in _accounting_payloads(row, source):
        if not isinstance(payload, Mapping):
            continue
        for field in accounting:
            if field != "quantizable_params" and (value := payload.get(field)) is not None:
                if values.setdefault(field, value) != value:
                    raise ValueError(f"conflicting {field} in model accounting")
    observations = frontier_observations(values, resident_by_rank=values.get("resident_by_rank"))
    return {"quantizable_bpp": bpp, **observations, **whole_model_bpp(observations)}


def measured_rows(
    results: Sequence[Mapping],
    *,
    metric: str = "kl",
    _source_cache: dict[str, object] | None = None,
    _verify_identity: bool = False,
    _campaign_controls: Sequence[Mapping] = (),
    _kl_receipt: Mapping | None = None,
) -> list[dict]:
    """Return finite measured KL/bpp rows sorted by bpp."""
    _refuse_proposal(results)
    kl_scope = kl_measurement_scope(_kl_receipt) if _kl_receipt is not None else None
    draw = _kl_receipt.get("calibration", {}).get("calib_hash") if kl_scope is not None else None
    rows: list[dict] = []
    kl_inputs = []
    legacy_scope = tessera_scope = False
    for row in results:
        path = row.get("path")
        comparison_only = row.get("comparison_only")
        try:
            source = _read_cached_json(path, _source_cache) if path else None
        except (OSError, json.JSONDecodeError, UnicodeError, TypeError):
            source = None
        row, scoped = _bind_served_row(row, source)
        served = PACT_V2_RECEIPT_PIN in row
        digest = row.get("assignment_sha256")
        evidence = row.get("resolved_assignment_payload", {}).get("measurement_inputs")
        legacy = not served and "resolved_assignment_payload" not in row
        if legacy and _verify_identity and path:
            digest = _legacy_measured_digest(row, source)
        if not served and row not in _campaign_controls:
            if kl_scope is not None and not row_matches_kl_scope(row, kl_scope, evidence):
                raise ValueError("Frontier row differs from its measurement scope. Remeasure KL.")
            if isinstance(evidence, Mapping) and any(
                    key in row and key in evidence and row[key] != evidence[key]
                    for key in ("kl_scope", "measurement_purpose")):
                raise ValueError("Frontier row differs from its measurement scope. Remeasure KL.")
            kl_inputs.append(evidence)
        kl = _row_metric(row, metric)
        bpp = row.get("bpp")
        label = row.get("label")
        if kl is None or bpp is None or path is None:
            continue
        kl_f = float(kl)
        bpp_f = float(bpp)
        if not (math.isfinite(kl_f) and math.isfinite(bpp_f)):
            continue
        tessera_scope |= scoped
        if legacy:
            legacy_scope |= row not in _campaign_controls
        if legacy_scope and tessera_scope:
            raise ValueError("legacy measured row cannot authenticate its Tessera serving scope; remeasure")
        scope, count = _measured_bpp_accounting(row, pact=served or row in _campaign_controls)
        rows.append({
            "label": str(label or Path(str(path)).stem),
            "path": str(path),
            "kl": kl_f,
            "bpp": bpp_f,
            **_report_observations(row, source, bpp_f, count),
            "bpp_scope": scope,
            **({"bpp_quantizable_params": count} if count is not None and scope != PACT_V2_PAYLOAD_BPP_SCOPE else {}),
            **({"quantizable_population": row["quantizable_population"]}
               if "resolved_assignment_payload" not in row and "quantizable_population" in row
               and scope != PACT_V2_PAYLOAD_BPP_SCOPE else {}),
            "format_counts": dict(row.get("format_counts", {}) or {}),
            "changed_vs_base": int(row.get("changed_vs_base", 0) or 0),
            "assignment_hash": row.get("assignment_hash"),
            "assignment_sha256": digest,
            **({"measurement_inputs": evidence} if evidence is not None else {}),
            **({"comparison_only": True} if comparison_only else {}),
            "mse": dict(row.get("mse", {}) or {}),
            **_row_surrogate(row),
            # Conservative whole-artifact selection bound. Final exact
            # recursive bytes are enforced by the exporter.
            "artifact_bytes": _artifact_bytes_for_row(row, source),
            **({
                "resolved_assignment_payload": dict(
                    row["resolved_assignment_payload"]
                ),
                "resolved_assignment_payload_sha256": row.get(
                    "resolved_assignment_payload_sha256"
                ),
            } if isinstance(
                row.get("resolved_assignment_payload"), Mapping
            ) else {}),
            "kl_repeats": list(row.get("kl_repeats", []) or []),
            "kl_std": row.get("kl_std"),
            "kl_stderr": row.get("kl_stderr"),
            "kl_ucb": row.get("kl_ucb", row.get("validation_kl_ucb")),
            **({"ppl": row["ppl"], PACT_V2_RECEIPT_PIN: row[PACT_V2_RECEIPT_PIN]} if served else {}),
            # R9 tail columns, passed through when validate_assignments_kl
            # emitted them. Absent on pre-R9 rows -> the veto reports
            # 'tail_missing' rather than silently admitting.
            **{
                column: row[column]
                for column in TAIL_VETO_COLUMNS + TAIL_REPEAT_COLUMNS
                if row.get(column) is not None
            },
        })
    if kl_scope is not None or any(inputs is not None for inputs in kl_inputs):
        require_common_kl_input_binding(
            kl_inputs,
            expected_draw=(draw if isinstance(draw, str) else "") if kl_scope is not None else None,
            expected_scope=kl_scope,
        )
    counts = {row.get("quantizable_params") for row in rows}
    if len({row["bpp_scope"] for row in rows}) > 1 or len(counts) > 1:
        raise ValueError("frontier comparison requires a common bpp measurement population")
    rows.sort(key=lambda r: (r["bpp"], r["kl"], r["label"]))
    return rows


def _eligible_measured_rows(rows):
    eligible = [row for row in rows if not row.get("comparison_only")]
    if rows and not eligible:
        raise ValueError("comparison-only control cannot be selected")
    return eligible


def _frontier_from_rows(
    rows: Sequence[Mapping],
    *,
    kl_noise_floor: float = 0.0,
    tail_veto: str | None = None,
    tail_eta: float | str = 0.0,
    vetoed: list | None = None,
    tail_admitted: list | None = None,
) -> list[dict]:
    """Return the eta-dominance lower envelope of measured rows.

    ``rows`` must already be sorted by (bpp, kl); a point enters the envelope
    only when it improves the running best KL by more than the noise floor.

    **Tail veto (D1/R9).** CLAUDE.md §5 rule 4: KL is a *screening* metric, and
    a lower mean can hide a heavier tail — the shipped 27B PrismaSCOUT has a
    worse max-prompt NLL than the artifact it beat on mean KL. With
    ``tail_veto`` naming a column (``kl_p99``/``kl_max``/``nll_p99``), a row
    that improves mean KL is admitted only if its tail also holds:
    ``row[tail] <= incumbent[tail] * (1 + tail_eta)``. The incumbent is the
    last admitted frontier point, so the tail is required to be non-increasing
    along the envelope exactly as the mean is.

    ``tail_eta`` is a number, or ``"auto"`` — the derived slack, recomputed
    against each incumbent as that row's between-repeat relative stderr (see
    ``tail_eta_auto``). ``"auto"`` on a row with a single calibration repeat is
    a strict 0; the CLI says so out loud.

    ``tail_veto=None`` (and ``--tail-veto none``) uses the KL envelope alone.
    The CLI default is ``kl_max`` (ruled 2026-07-30). Vetoed rows go in ``vetoed``
    with a ``veto_reason`` so a rejection is visible in the summary rather than
    silent.
    """
    frontier: list[dict] = []
    best_kl = float("inf")
    floor = max(float(kl_noise_floor), 0.0)
    column = str(tail_veto) if tail_veto and tail_veto != "none" else None
    # Pre-R9 input: nothing to veto on. Go inert rather than veto every row and
    # hand back an empty frontier (the caller reports the reason).
    if tail_veto_inert_reason(rows, column) is not None:
        column = None
    parsed_eta = parse_tail_eta(tail_eta)
    auto_eta = parsed_eta == "auto"
    eta = 0.0 if auto_eta else parsed_eta
    incumbent_tail: float | None = None
    incumbent_row: Mapping | None = None
    for row in rows:
        improves_kl = row["kl"] < best_kl - floor
        if not improves_kl and tail_admitted is None:
            continue
        if column is not None:
            value = _tail_value(row, column)
            if value is None:
                if vetoed is not None:
                    vetoed.append({
                        **dict(row),
                        "veto_reason": "tail_missing",
                        "veto_column": column,
                    })
                continue
            eta_source = "explicit"
            if auto_eta and incumbent_row is not None:
                eta, eta_source = tail_eta_auto(incumbent_row, column)
            if (
                incumbent_tail is not None
                and value > incumbent_tail * (1.0 + eta) + 1e-12
            ):
                if vetoed is not None:
                    vetoed.append({
                        **dict(row),
                        "veto_reason": "tail_regression",
                        "veto_column": column,
                        "veto_value": value,
                        "veto_incumbent": incumbent_tail,
                        "veto_limit": incumbent_tail * (1.0 + eta),
                        "veto_eta": float(eta),
                        "veto_eta_source": eta_source,
                    })
                continue
            if improves_kl:
                incumbent_tail = value
                incumbent_row = row
        if tail_admitted is not None:
            tail_admitted.append(row)
        if improves_kl:
            frontier.append(row)
            best_kl = row["kl"]
    return frontier


def measured_frontier(
    results: Sequence[Mapping],
    *,
    metric: str = "kl",
    kl_noise_floor: float = 0.0,
    tail_veto: str | None = None,
    tail_eta: float | str = 0.0,
    vetoed: list | None = None,
) -> list[dict]:
    """Return non-dominated measured KL/bpp points sorted by bpp.

    A point is dominated when a lower-or-equal bpp assignment already has
    lower-or-equal KL. Kneedle should operate on this measured lower envelope,
    not on noisy interior points. See ``_frontier_from_rows`` for ``tail_veto``.
    """
    return _frontier_from_rows(
        _eligible_measured_rows(measured_rows(results, metric=metric, _verify_identity=True)),
        kl_noise_floor=kl_noise_floor,
        tail_veto=tail_veto,
        tail_eta=tail_eta,
        vetoed=vetoed,
    )


def practical_knee(
    frontier: Sequence[Mapping],
    *,
    rel_eps: float = 0.005,
    abs_eps: float = 0.0,
    kl_noise_floor: float = 0.0,
) -> dict | None:
    if not frontier:
        return None
    best = min(frontier, key=lambda row: (float(row["kl"]), float(row["bpp"])))
    tol = max(
        float(abs_eps),
        float(kl_noise_floor),
        abs(float(best["kl"])) * max(float(rel_eps), 0.0),
    )
    eligible = [
        row for row in frontier
        if float(row["kl"]) <= float(best["kl"]) + tol + 1e-12
    ]
    chosen = min(eligible, key=lambda row: (float(row["bpp"]), float(row["kl"])))
    out = dict(chosen)
    out["best_kl_label"] = best["label"]
    out["best_kl"] = float(best["kl"])
    out["tolerance"] = float(tol)
    return out


def _rank(values: Sequence[float]) -> list[float]:
    ordered = sorted((float(value), idx) for idx, value in enumerate(values))
    ranks = [0.0 for _ in ordered]
    idx = 0
    while idx < len(ordered):
        end = idx + 1
        while end < len(ordered) and ordered[end][0] == ordered[idx][0]:
            end += 1
        rank = (idx + end - 1) / 2.0
        for _value, original_idx in ordered[idx:end]:
            ranks[original_idx] = rank
        idx = end
    return ranks


def _surrogate_pairs(
    rows: Sequence[Mapping],
) -> tuple[list[tuple[int, float, float]], dict]:
    """``(index, surrogate, kl)`` pairs on one surrogate basis, and a report.

    Distinct recorded basis labels define separate cohorts. Pre-label row
    sums and explicit historical ``surrogate_loss`` values both lack a label
    and share the ``None`` cohort. Rows on more than one recorded basis are
    not ranked together. Every row stays a measurement either way; the report
    says what was paired and what was not.
    """
    usable: list[tuple[int, float, float]] = []
    counts: dict = {}
    for index, row in enumerate(rows):
        value = row.get("surrogate_loss")
        if (value is None or not math.isfinite(float(value))
                or not math.isfinite(float(row["kl"]))):
            continue
        basis = row.get("surrogate_basis")
        counts[basis] = counts.get(basis, 0) + 1
        usable.append((index, float(value), float(row["kl"])))
    pooled = len(counts) == 1
    report = {
        "pooled": pooled,
        "basis": next(iter(counts)) if pooled else None,
        "bases": [{"basis": basis, "rows": counts[basis]}
                  for basis in sorted(counts, key=lambda b: (b is not None, str(b)))],
        "n_paired": len(usable) if pooled else 0,
        "n_without_surrogate": len(rows) - len(usable),
    }
    return (usable if pooled else []), report


def surrogate_pairing(rows: Sequence[Mapping]) -> dict:
    """Which rows the surrogate-vs-KL diagnostics ranked together, and why."""
    return _surrogate_pairs(rows)[1]


def spearman_rank_correlation(rows: Sequence[Mapping]) -> float | None:
    paired = [(surrogate, kl) for _index, surrogate, kl in _surrogate_pairs(rows)[0]]
    if len(paired) < 3:
        return None
    xs = _rank([item[0] for item in paired])
    ys = _rank([item[1] for item in paired])
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x <= 0.0 or den_y <= 0.0:
        return None
    return float(num / (den_x * den_y))


def worst_rank_inversion(rows: Sequence[Mapping]) -> dict | None:
    """Surface the single most-misranked pair of measured rows.

    Uses the same single-basis pairing as ``spearman_rank_correlation``
    (``_surrogate_pairs``), so the two agree on which rows count. Returns the
    pair whose surrogate-rank ordering disagrees most strongly with the
    measured-KL-rank ordering, i.e. the pair maximizing ``rank_kl_gap`` among
    discordant pairs. This checks
    surrogate-vs-KL fidelity only; it says nothing about held-out PPL, which is
    measured post-export and is not joined here. Returns ``None`` when fewer than
    three usable pairs exist (same guard as the Spearman).
    """
    paired = [
        {
            "label": str(rows[idx].get("label") or rows[idx].get("path") or f"point[{idx}]"),
            "surrogate_loss": surrogate,
            "kl": kl,
        }
        for idx, surrogate, kl in _surrogate_pairs(rows)[0]
    ]
    if len(paired) < 3:
        return None
    sur_ranks = _rank([p["surrogate_loss"] for p in paired])
    kl_ranks = _rank([p["kl"] for p in paired])

    # For each point, the worst partner has the highest KL rank among all points of a strictly lower surrogate rank.
    # Of equal KL ranks keep the first point: it gives the earliest pair (i, j), the tie rule of the full scan.
    worst, top = (0.0, 0, 0), None
    for _, group in groupby(sorted(range(len(paired)), key=sur_ranks.__getitem__), key=sur_ranks.__getitem__):
        group = list(group)
        if top is not None:
            worst = min(worst, *((kl_ranks[k] + top[0], *sorted((k, top[1]))) for k in group))
        top = min(filter(None, (top, *((-kl_ranks[k], k) for k in group))))
    if worst[0] == 0.0:
        return None

    worst_gap, (i, j) = -worst[0], worst[1:]
    # Order the reported pair so "better" = lower surrogate_loss (predicted best).
    a, b = (paired[i], paired[j]) if paired[i]["surrogate_loss"] <= paired[j]["surrogate_loss"] else (paired[j], paired[i])
    direction = "worse" if a["kl"] > b["kl"] else "better"
    verdict = (
        f"surrogate ranked '{a['label']}' better than '{b['label']}' "
        f"(predicted_dloss {a['surrogate_loss']:.6g} < {b['surrogate_loss']:.6g}) "
        f"but measured KL was {direction} ({a['kl']:.6g} vs {b['kl']:.6g})"
    )
    return {
        "predicted_best_label": a["label"],
        "predicted_best_surrogate_loss": a["surrogate_loss"],
        "predicted_best_kl": a["kl"],
        "predicted_worse_label": b["label"],
        "predicted_worse_surrogate_loss": b["surrogate_loss"],
        "predicted_worse_kl": b["kl"],
        "rank_gap": float(worst_gap),
        "verdict": verdict,
    }


def _row_identity(row: Mapping) -> tuple:
    return (
        str(row.get("label")),
        str(row.get("path")),
        float(row["bpp"]),
        float(row["kl"]),
    )


def _row_kl_stderr(row: Mapping) -> float | None:
    stderr = row.get("kl_stderr")
    try:
        stderr = float(stderr)
    except (TypeError, ValueError):
        return None
    return stderr if math.isfinite(stderr) and stderr > 0.0 else None


def leave_one_out_kneedle_diagnostic(
    frontier: Sequence[Mapping],
    selected: Mapping,
    *,
    tolerance_bpp: float = 0.1,
    kl_noise_floor: float = 0.0,
    all_rows: Sequence[Mapping] | None = None,
    tail_veto: str | None = None,
    tail_eta: float | str = 0.0,
) -> dict:
    """Leave-one-out stability of the kneedle pick.

    For each frontier point, drop it from the *full* measured row set
    (``all_rows``, when provided), rebuild the eta-dominance envelope, and
    re-run the kneedle on that rebuilt envelope. Dropping a frontier point can
    let a previously-dominated interior point re-enter the envelope; freezing
    the envelope (the old behavior, still the fallback when ``all_rows`` is
    omitted) understates the instability.

    KL-axis stability tolerance (no arbitrary constants):
    - an explicit positive ``kl_noise_floor`` wins (source "kl_noise_floor");
    - otherwise the knee point's measured repeat stderr — ``kl_stderr`` from
      validate_assignments_kl's ``_kl_repeat_summary`` — is the measured noise
      scale of the pick: an LOO KL shift within one stderr is
      indistinguishable from measurement noise (source "repeat_stderr");
    - with neither, the tolerance is strict 0: single-rep validation carries
      no measured noise scale, so any shift counts as unstable
      (source "strict").
    ``stability_tolerance_source`` in the output labels which one applied.
    """
    if len(frontier) < 4:
        return {"enabled": False, "reason": "too_few_frontier_points"}
    rows = list(all_rows) if all_rows else [dict(row) for row in frontier]
    rows.sort(key=lambda r: (float(r["bpp"]), float(r["kl"]), str(r.get("label"))))
    selected_bpp = float(selected["bpp"])
    selected_kl = float(selected["kl"])
    picks: list[dict] = []
    for dropped in frontier:
        dropped_key = _row_identity(dropped)
        subset_rows = [row for row in rows if _row_identity(row) != dropped_key]
        subset = _frontier_from_rows(
            subset_rows,
            kl_noise_floor=kl_noise_floor,
            tail_veto=tail_veto,
            tail_eta=tail_eta,
        )
        if len(subset) < 3:
            continue
        chosen = subset[_kneedle_convex_decreasing(subset)]
        picks.append({
            "dropped_label": dropped["label"],
            "selected_label": chosen["label"],
            "bpp": float(chosen["bpp"]),
            "kl": float(chosen["kl"]),
        })
    if not picks:
        return {"enabled": False, "reason": "no_leave_one_out_picks"}
    max_bpp_shift = max(abs(row["bpp"] - selected_bpp) for row in picks)
    max_kl_shift = max(abs(row["kl"] - selected_kl) for row in picks)
    if float(kl_noise_floor) > 0.0:
        kl_tolerance = float(kl_noise_floor)
        tolerance_source = "kl_noise_floor"
    else:
        stderr = _row_kl_stderr(selected)
        if stderr is not None:
            kl_tolerance = stderr
            tolerance_source = "repeat_stderr"
        else:
            kl_tolerance = 0.0
            tolerance_source = "strict"
    stable = (
        max_bpp_shift <= max(float(tolerance_bpp), 0.0) + 1e-12
        and max_kl_shift <= kl_tolerance + 1e-12
    )
    return {
        "enabled": True,
        "stable": bool(stable),
        "max_bpp_shift": float(max_bpp_shift),
        "max_kl_shift": float(max_kl_shift),
        "tolerance_bpp": float(tolerance_bpp),
        "kl_noise_floor": float(kl_noise_floor),
        "kl_stability_tolerance": float(kl_tolerance),
        "stability_tolerance_source": tolerance_source,
        "picks": picks,
    }


def _budget_fitting_rows(rows: Sequence[dict], budget_bytes: int | None) -> list[dict]:
    """Validate and filter measured rows against an exact integer byte cap."""
    if budget_bytes is None:
        raise ValueError("--mode budget requires a byte budget "
                         "(--target-disk-gb)")
    if type(budget_bytes) is not int or budget_bytes < 0:
        raise ValueError("budget_bytes must be a nonnegative integer")
    unpriced = [row["label"] for row in rows if row["artifact_bytes"] is None]
    if unpriced:
        raise ValueError(
            "--mode budget requires an integer whole-artifact upper bound on "
            f"every measured row. {len(unpriced)} rows are unpriced (e.g. {unpriced[:3]}). "
            "Run the allocator with --target-disk-gb and "
            "--artifact-overhead-reserve-bytes to stamp the bound.")
    fitting = [row for row in rows if row["artifact_bytes"] <= budget_bytes]
    if not fitting:
        cheapest = min(row["artifact_bytes"] for row in rows)
        raise ValueError(
            f"no measured allocation fits the {budget_bytes}B budget. "
            f"The cheapest measured artifact is {cheapest}B.")
    return fitting


def _select_decode_point(rows, *, mode, max_itl_p50_ms, max_kl_delta, decode_workload):
    key = "itl_p50_ms" if mode == "latency-constrained" else "decode_tok_per_j"
    if mode == "latency-constrained" and max_itl_p50_ms is None:
        raise ValueError("latency-constrained requires --max-itl-p50-ms")
    if mode == "best-tok-per-j" and max_kl_delta is None:
        raise ValueError("best-tok-per-j requires --max-kl-delta")
    if max_itl_p50_ms is not None and not (math.isfinite(max_itl_p50_ms) and max_itl_p50_ms > 0):
        raise ValueError("--max-itl-p50-ms must be positive and finite")
    if max_kl_delta is not None and not (math.isfinite(max_kl_delta) and max_kl_delta >= 0):
        raise ValueError("--max-kl-delta must be nonnegative and finite")

    def quality(row):
        return row["kl"], row["bpp"], row["label"], row["path"]

    baseline = min(rows, key=quality)
    eligible = [row for row in rows if max_kl_delta is None or row["kl"] <= baseline["kl"] + max_kl_delta]
    required = {key, "itl_p50_ms"} if max_itl_p50_ms is not None else {key}
    for row in eligible:
        missing = required - row.keys()
        if missing:
            raise ValueError(f"{mode} requires measured {', '.join(sorted(missing))} for {row['label']}")
    if max_itl_p50_ms is not None:
        eligible = [row for row in eligible if row["itl_p50_ms"] <= max_itl_p50_ms]
    if not eligible:
        raise ValueError("no measured allocation fits the decode selection bounds")
    if mode == "best-tok-per-j":
        selected = min(eligible, key=lambda row: (-row[key], *quality(row)))
    else:
        selected = min(eligible, key=lambda row: (row["kl"], row[key], *quality(row)[1:]))
    return dict(selected, decode_selection=dict(
        rule=mode, max_itl_p50_ms=max_itl_p50_ms, max_kl_delta=max_kl_delta, decode_workload=decode_workload,
        best_kl=baseline["kl"], best_kl_label=baseline["label"], best_kl_assignment_sha256=baseline["assignment_sha256"],
        delta_kl=selected["kl"] - baseline["kl"], eligible_count=len(eligible),
    ))


def select_frontier_point(
    results: Sequence[Mapping],
    *,
    mode: str = "kneedle",
    metric: str = "kl",
    kl_noise_floor: float = 0.0,
    practical_rel_eps: float = 0.005,
    practical_abs_eps: float = 0.0,
    knee_tolerance_bpp: float = 0.1,
    unstable_policy: str = "keep-kneedle",
    sat_z: float = 2.0,
    tail_veto: str | None = None,
    tail_eta: float | str = 0.0,
    vetoed: list | None = None,
    budget_bytes: int | None = None,
    max_itl_p50_ms: float | None = None,
    max_kl_delta: float | None = None,
    decode_workload: str | None = None,
    _source_cache: dict[str, object] | None = None,
) -> tuple[dict, list[dict]]:
    rows = measured_rows(results, metric=metric, _source_cache=_source_cache, _verify_identity=True)
    return _select_measured_frontier(
        _eligible_measured_rows(rows), mode=mode, kl_noise_floor=kl_noise_floor, practical_rel_eps=practical_rel_eps,
        practical_abs_eps=practical_abs_eps, knee_tolerance_bpp=knee_tolerance_bpp, unstable_policy=unstable_policy,
        sat_z=sat_z, tail_veto=tail_veto, tail_eta=tail_eta, vetoed=vetoed, budget_bytes=budget_bytes,
        max_itl_p50_ms=max_itl_p50_ms, max_kl_delta=max_kl_delta, decode_workload=decode_workload,
    )


def _select_measured_frontier(
    rows: Sequence[dict], *, mode: str, kl_noise_floor: float, practical_rel_eps: float, practical_abs_eps: float,
    knee_tolerance_bpp: float, unstable_policy: str, sat_z: float, tail_veto: str | None,
    tail_eta: float | str, vetoed: list | None, budget_bytes: int | None,
    max_itl_p50_ms: float | None, max_kl_delta: float | None, decode_workload: str | None,
) -> tuple[dict, list[dict]]:
    tail_admitted = [] if mode in _DECODE_MODES else None
    if decode_workload is not None:
        canonical_decode_workload(decode_workload)
    if rows and (tail_admitted is not None or max_itl_p50_ms is not None or decode_workload is not None):
        workloads = {row.get("decode_workload") for row in rows}
        if None in workloads or len(workloads) != 1:
            raise ValueError("comparison rows require one common decode_workload")
        common, = workloads
        if decode_workload is not None and common != decode_workload:
            raise ValueError(f"comparison decode_workload {common} does not match requested {decode_workload}")
        decode_workload = common
    if tail_admitted is None and (max_itl_p50_ms is not None or max_kl_delta is not None):
        raise ValueError("decode selection bounds require latency-constrained or best-tok-per-j mode")
    if mode == "budget" and rows:
        rows = _budget_fitting_rows(rows, budget_bytes)
    frontier = _frontier_from_rows(
        rows,
        kl_noise_floor=kl_noise_floor,
        tail_veto=tail_veto,
        tail_eta=tail_eta,
        vetoed=vetoed,
        tail_admitted=tail_admitted,
    )
    if not frontier:
        raise ValueError("no finite measured KL/bpp points found")
    if tail_admitted is not None:
        return _select_decode_point(tail_admitted, mode=mode, max_itl_p50_ms=max_itl_p50_ms,
                                    max_kl_delta=max_kl_delta, decode_workload=decode_workload), frontier
    if mode in {"budget", "best-kl"}:
        idx = min(range(len(frontier)), key=lambda i: (frontier[i]["kl"], frontier[i]["bpp"]))
    elif mode == "saturation":
        idx, _sat = _saturation_pick(frontier, sat_z)
    elif mode == "lowest-bpp":
        idx = 0
    elif mode == "practical-knee":
        practical = practical_knee(
            frontier,
            rel_eps=practical_rel_eps,
            abs_eps=practical_abs_eps,
            kl_noise_floor=kl_noise_floor,
        )
        idx = next(
            i for i, row in enumerate(frontier)
            if practical is not None and row["label"] == practical["label"]
        )
    elif mode == "kneedle":
        idx = _kneedle_convex_decreasing(frontier)
        diagnostic = leave_one_out_kneedle_diagnostic(
            frontier,
            frontier[idx],
            tolerance_bpp=knee_tolerance_bpp,
            kl_noise_floor=kl_noise_floor,
            all_rows=rows,
            tail_veto=tail_veto,
            tail_eta=tail_eta,
        )
        if diagnostic.get("enabled") and not diagnostic.get("stable", True):
            if unstable_policy == "best-kl":
                idx = min(range(len(frontier)), key=lambda i: (frontier[i]["kl"], frontier[i]["bpp"]))
            elif unstable_policy == "practical-knee":
                practical = practical_knee(
                    frontier,
                    rel_eps=practical_rel_eps,
                    abs_eps=practical_abs_eps,
                    kl_noise_floor=kl_noise_floor,
                )
                idx = next(
                    i for i, row in enumerate(frontier)
                    if practical is not None and row["label"] == practical["label"]
                )
    else:
        raise ValueError(f"unknown selection mode {mode!r}")
    return frontier[idx], frontier


def main(argv: Sequence[str] | None = None, *, _campaign_controls: Sequence[Mapping] = (),
         _recorded_wave2c: bool = False, _campaign_structures: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Select a measured-kneedle assignment from validate_assignments_kl output",
    )
    parser.add_argument("--validation-json", required=True)
    parser.add_argument(
        "--mode",
        choices=("kneedle", "best-kl", "lowest-bpp", "practical-knee",
                 "saturation", "budget", *_DECODE_MODES),
        default="kneedle",
        help="Frontier pick. 'budget' = min measured KL among the rows whose "
             "tensor payload plus operator-supplied non-tensor reserve fits "
             "--target-disk-gb; export then enforces exact recursive file "
             "bytes (re-vet R1: the card is the constraint, measured KL is "
             "the objective). "
             "'saturation' = unconstrained bit-rate selector: "
             "lowest bpp whose KL is within --sat-z stderr of the high-bpp "
             "asymptote (needs a real per-bpp stderr, i.e. validate with "
             "--calib-repeats>=4). 'kneedle' is axis-dependent and a diagnostic "
             "on a log-linear RD curve.",
    )
    parser.add_argument(
        "--metric",
        choices=("kl", "ucb"),
        default="kl",
        help="Metric used for frontier construction. 'ucb' uses kl_ucb when present.",
    )
    parser.add_argument("--kl-noise-floor", type=float, default=0.0)
    parser.add_argument("--max-itl-p50-ms", type=float, help="Measured p50 ITL cap. Required for latency-constrained.")
    parser.add_argument("--decode-workload", help="Require this decode batch key on all comparison rows (for example, B8).")
    parser.add_argument("--max-kl-delta", type=float,
                        help="Absolute increase allowed over the best admitted KL score. Required for best-tok-per-j.")
    parser.add_argument(
        "--tail-veto",
        choices=TAIL_VETO_CHOICES,
        default=DEFAULT_TAIL_VETO,
        help="D1 tail veto: additionally require the named tail column to be "
             "non-increasing along the frontier, so a mean-KL win that "
             "regresses the tail is not admitted (CLAUDE.md §5 rule 4). "
             "Columns come from validate_assignments_kl's per-sequence "
             "emission and share the gold lane's key names. DEFAULT "
             f"'{DEFAULT_TAIL_VETO}' (ruled 2026-07-30): the worst sequence is "
             "the statistic that would have caught the broken 27B that passed "
             "on the mean while 80%% of its prompts were bad. The asymmetry is "
             "the reason it is safe on by default — a spurious veto only makes "
             "the pick MORE conservative (a higher-bpp, lower-tail point), and "
             "it is never silent: every refusal is retained in the summary's "
             "vetoed_rows with its veto_reason. 'none' disables the tail veto "
             "and uses the KL envelope alone.",
    )
    parser.add_argument(
        "--tail-eta", type=parse_tail_eta, default=DEFAULT_TAIL_ETA,
        help="Slack on the tail veto: a row is admitted when "
             "row[tail] <= incumbent[tail] * (1 + tail_eta). DEFAULT 'auto' "
             "DERIVES it (house rule 2) as the incumbent's between-repeat "
             "relative stderr of the tail statistic, i.e. how much that tail "
             "moves when nothing about the assignment changes; a single "
             "calibration repeat has no spread, so auto degrades to a strict "
             "0.0 and says so. An explicit number wins.",
    )
    parser.add_argument("--sat-z", type=float, default=2.0,
                        help="Significance multiplier on the combined per-bpp "
                             "stderr for --mode saturation (2.0 ~= 95%%).")
    parser.add_argument("--practical-rel-eps", type=float, default=0.005)
    parser.add_argument("--practical-abs-eps", type=float, default=0.0)
    parser.add_argument("--knee-tolerance-bpp", type=float, default=0.1)
    parser.add_argument(
        "--unstable-policy",
        choices=("keep-kneedle", "best-kl", "practical-knee"),
        default="keep-kneedle",
    )
    parser.add_argument(
        "--target-disk-gb", type=float, default=None,
        help="Byte budget in decimal GB. Required by --mode budget; ignored "
             "by the other picks (recorded in the summary either way).")
    parser.add_argument("--output-layer-config", required=True)
    parser.add_argument("--output-assignment", required=True)
    parser.add_argument("--output-summary", required=True)
    parser.add_argument(
        "--acknowledge-outstanding-uniform-control", type=str, default=None,
        metavar="RUN_ID",
        help="Per-run key past a rate-axis refusal (#117): stamps the run id "
             "as an ACKNOWLEDGED (not served) outstanding control and returns "
             "0 so the pipeline can build the candidate the control is built "
             "from. Same run id may come through "
             f"{ACKNOWLEDGE_OUTSTANDING_UNIFORM_CONTROL_ENV}; an explicit "
             "flag always wins. The wall sits at publication (#121): verify "
             "and publish still refuse until the served control closes the "
             "shipcard slot.",
    )
    args = parser.parse_args(argv)
    # The acknowledgement key is a run id, an opaque token: only an empty
    # value counts as unset (an explicit flag always wins over the env).
    ack_flag = str(args.acknowledge_outstanding_uniform_control or "").strip()
    ack_env = str(
        os.environ.get(ACKNOWLEDGE_OUTSTANDING_UNIFORM_CONTROL_ENV, "")
    ).strip()
    if ack_flag:
        acknowledged: tuple[str, str] | None = (ack_flag, "flag")
    elif ack_env:
        acknowledged = (ack_env, "env")
    else:
        acknowledged = None
    requested_budget_bytes = None
    if args.mode == "budget":
        if (
            args.target_disk_gb is None
            or not math.isfinite(args.target_disk_gb)
            or args.target_disk_gb <= 0
        ):
            parser.error(
                "--mode budget requires a positive finite --target-disk-gb"
            )
        requested_budget_bytes = int(math.floor(args.target_disk_gb * 1e9))
    # This stage is pure JSON/frontier post-processing. GPU-or-bust applies to
    # tensor hot paths (probe, render, export, validation), not this selector.
    payload = _load_json(args.validation_json)
    _refuse_proposal(payload)
    results = payload.get("results") if isinstance(payload, Mapping) else None
    if not isinstance(results, list):
        raise ValueError("--validation-json must contain a results list")
    require_bound_assignment_policy(payload, {})
    tail_veto = None if args.tail_veto == "none" else args.tail_veto
    tail_eta_arg = args.tail_eta
    tail_eta_auto_mode = tail_eta_arg == "auto"
    source_cache: dict[str, object] = {}
    vetoed_rows: list[dict] = []
    diagnostic_rows = measured_rows(results, metric=args.metric, _source_cache=source_cache,
                                    _verify_identity=True, _campaign_controls=_campaign_controls,
                                    _kl_receipt=None if _recorded_wave2c else payload)
    if _recorded_wave2c:
        # The pinned Wave 2C selection predates model accounting and decode observations.
        added_fields = {*ACCOUNTING_FIELDS, *DECODE_METRICS, "decode_workload", "quantizable_bpp", "comparison_only",
                        *whole_model_bpp({})}
        diagnostic_rows = [{k: v for k, v in row.items() if k not in added_fields} for row in diagnostic_rows]
    eligible_rows = _eligible_measured_rows(diagnostic_rows)
    selected, frontier = _select_measured_frontier(
        eligible_rows,
        mode=args.mode,
        kl_noise_floor=args.kl_noise_floor,
        practical_rel_eps=args.practical_rel_eps,
        practical_abs_eps=args.practical_abs_eps,
        knee_tolerance_bpp=args.knee_tolerance_bpp,
        unstable_policy=args.unstable_policy,
        sat_z=args.sat_z,
        tail_veto=tail_veto,
        tail_eta=tail_eta_arg,
        vetoed=vetoed_rows,
        budget_bytes=requested_budget_bytes,
        max_itl_p50_ms=args.max_itl_p50_ms,
        max_kl_delta=args.max_kl_delta,
        decode_workload=args.decode_workload,
    )
    saturation = None
    if args.mode == "saturation":
        if args.metric == "ucb":
            # The band is z * combined stderr; with metric=ucb the frontier 'kl'
            # is already mean+k*stderr, so the band would double-count the noise.
            # Saturation wants the raw mean — warn rather than silently inflate.
            print("[frontier-select] WARNING: --mode saturation with --metric "
                  "ucb double-counts uncertainty (UCB already folds stderr into "
                  "kl, and the saturation band re-adds it); use --metric kl.",
                  flush=True)
        _sidx, saturation = _saturation_pick(frontier, args.sat_z)
    practical = practical_knee(
        frontier,
        rel_eps=args.practical_rel_eps,
        abs_eps=args.practical_abs_eps,
        kl_noise_floor=args.kl_noise_floor,
    )
    knee_cmp = kneedle_comparison(frontier)
    loo = (
        leave_one_out_kneedle_diagnostic(
            frontier,
            selected,
            tolerance_bpp=args.knee_tolerance_bpp,
            kl_noise_floor=args.kl_noise_floor,
            all_rows=eligible_rows,
            tail_veto=tail_veto,
            tail_eta=tail_eta_arg,
        )
        if args.mode == "kneedle"
        else {"enabled": False, "reason": "mode_not_kneedle"}
    )
    rank_corr = spearman_rank_correlation(diagnostic_rows)
    worst_inversion = worst_rank_inversion(diagnostic_rows)
    pairing = surrogate_pairing(diagnostic_rows)
    # What the veto actually did, recorded rather than inferred: whether it
    # could bind at all on this input, and — under 'auto' — the slack each
    # admitted incumbent contributed.
    tail_rows = (
        _budget_fitting_rows(eligible_rows, requested_budget_bytes)
        if args.mode == "budget"
        else eligible_rows
    )
    tail_inert_reason = tail_veto_inert_reason(tail_rows, tail_veto)
    eta_resolved: list[dict] | None = None
    if tail_veto is not None and tail_inert_reason is None and tail_eta_auto_mode:
        eta_resolved = []
        for row in frontier:
            eta_value, eta_source = tail_eta_auto(row, tail_veto)
            eta_resolved.append({
                "label": row.get("label"),
                "eta": float(eta_value),
                "source": eta_source,
            })
    if _recorded_wave2c and any(isinstance(row, Mapping) and row.get("comparison_only")
                                and row.get("path") == selected["path"] for row in results):
        raise ValueError("comparison-only control cannot be selected")
    resolved_payload = selected.get("resolved_assignment_payload")
    served = PACT_V2_RECEIPT_PIN in selected
    selected_payload = dict(resolved_payload) if isinstance(resolved_payload, Mapping) else source_cache[selected["path"]]
    input_assignment = _assignment_from_payload(selected_payload, where=selected["path"], flat=served)
    effective = selected_payload.get("effective_assignment") if resolved_payload and not served else None
    assignment = input_assignment if effective is None else _assignment_from_payload(effective, where=selected["path"], flat=True)
    if (assignment.keys() != input_assignment.keys()
            or any(fmt not in ("BF16", input_assignment[name]) for name, fmt in assignment.items())):
        raise ValueError("Measured effective assignment differs from its input beyond passthroughs")
    # A rate-axis pick (#117) is a candidate until a byte-matched uniform arm
    # corroborates it. The validated frontier re-ranks the allocator's own
    # Pareto rows and carries no uniform arm, so no input to this stage can
    # corroborate a non-uniform pick -- the absence is structural, and the
    # served comparison that would close it is one this stage cannot run.
    # Recorded in data below and refused at the end, unless a per-run key
    # acknowledges the outstanding control (building the candidate is a
    # precondition of that comparison, not a way around it) or the pick is
    # itself uniform (a uniform arm is its own control): the recipe files the
    # control loop needs are still written either way.
    rate_axis = rate_axis_rungs(assignment)
    uniform_control_status = (
        rate_axis_uniform_control_status(
            selected=selected,
            assignment=assignment,
            rungs=rate_axis,
            n_rows=len(results) if _recorded_wave2c else len(eligible_rows),
            acknowledged=acknowledged,
        )
        if rate_axis else None
    )
    selected_budget = whole_artifact_budget_from_assignment_payload(
        selected_payload,
        where=f"selected frontier assignment {selected['path']}",
        assignment=assignment,
    )
    if args.mode == "budget":
        if selected_budget is None:
            raise ValueError(
                "selected budget-mode assignment has no whole_artifact_budget "
                "stamp; refusing to emit an assignment without the exporter's "
                "hard recursive-byte gate"
            )
        stamped_budget = int(selected_budget["budget_bytes"])
        if stamped_budget != requested_budget_bytes:
            raise ValueError(
                "selected assignment whole-artifact budget differs from "
                f"--target-disk-gb: stamp={stamped_budget}B, "
                f"requested={requested_budget_bytes}B"
            )
        selected_upper = selected.get("artifact_bytes")
        stamped_upper = int(
            selected_budget["selection_whole_artifact_upper_bound_bytes"]
        )
        if selected_upper is None or int(selected_upper) != stamped_upper:
            raise ValueError(
                "selected row whole-artifact upper bound does not reconcile "
                f"with its assignment stamp: row={selected_upper!r}, "
                f"stamp={stamped_upper}B"
            )
    layer_config = dict(selected_payload) if served else _layer_config_from_assignment(assignment, _campaign_structures)

    layer_config_path = Path(args.output_layer_config)
    # This stage OVERWRITES the allocator's layer_config.json, so it must carry
    # the allocator's reserved metadata forward — the exporter reads the
    # resolved serving profile from there (re-vet R11), and dropping it would
    # re-open the allocator/export profile split this run just closed.
    serving = recipe_serving_metadata(selected_payload, where="selected assignment")
    carried = _destination_metadata_for_assignment(
        layer_config_path, assignment, serving=serving, served=served)
    if not served:
        carried.update(serving)
    # The selected payload, not the overwritten destination file, owns
    # assignment-coupled identities. A destination written by the retired
    # codebook lane (archived 2026-09-25, #1304) may still carry its stamps;
    # they are dropped rather than carried onto this selection.
    carried.pop("cb_serialized_payload", None)
    carried.pop("cb_render_identity", None)
    carried.pop("whole_artifact_budget", None)
    carried.pop("quantizable_population", None)
    carried.pop("assignment_sha256", None)
    carried.pop("profile_pins", None)
    carried.pop("measurement_inputs", None)
    carried.pop("selected_achieved_bits_scope", None)
    carried.pop("selected_bpp_quantizable_params", None)
    population = None if served else (resolved_payload or selected).get("quantizable_population")
    population_metadata = {
        "quantizable_population": population,
        "assignment_sha256": assignment_serialization_sha256(assignment),
    } if population is not None else {}
    if population_metadata:
        carried.update(population_metadata)
        if population["head"].get("mode") == "dp":
            carried["lm_head_mode"] = "dp"
    if uniform_control_status is not None:
        if served:
            layer_config[LAYER_CONFIG_META_KEY] = layer_config_metadata(layer_config) | {"uniform_control": uniform_control_status}
        else:
            carried["uniform_control"] = uniform_control_status
    selected_scope = selected.get("bpp_scope")
    pin_policy = {"profile_pins": resolved_payload["profile_pins"]} if (
        not served and resolved_payload and "profile_pins" in resolved_payload
    ) else {}
    if not served:
        carried.update(pin_policy)
        if "measurement_inputs" in selected:
            carried["measurement_inputs"] = {
                **selected["measurement_inputs"],
                "assignment_sha256": assignment_serialization_sha256(assignment),
            }
        carried["selected_by"] = f"validated_frontier:{args.mode}"
        carried["selected_label"] = selected.get("label")
        carried["selected_achieved_bits"] = selected.get("bpp")
        carried["selected_achieved_bits_scope"] = selected_scope
        if "bpp_quantizable_params" in selected:
            carried["selected_bpp_quantizable_params"] = selected["bpp_quantizable_params"]
        if selected_budget is not None:
            carried["whole_artifact_budget"] = dict(selected_budget)
        layer_config[LAYER_CONFIG_META_KEY] = carried
    assignment_payload = {
        "schema": VALIDATED_FRONTIER_ASSIGNMENT_SCHEMA,
        "selection_mode": args.mode,
        "selected": selected,
        "assignment": dict(sorted(assignment.items())),
        **({LAYER_CONFIG_META_KEY: carried} if pin_policy or "measurement_inputs" in carried else {}),
        **population_metadata,
        **({} if served else serving),
        **({
            "whole_artifact_budget": dict(selected_budget),
        } if selected_budget is not None else {}),
    }
    recipe_serving_metadata(layer_config, where=str(layer_config_path))
    recipe_serving_metadata(assignment_payload, where=args.output_assignment)
    layer_config_path.parent.mkdir(parents=True, exist_ok=True)
    layer_config_path.write_text(DIRECT_ASCII_INDENT2_LAX.text(layer_config) + "\n")

    assignment_path = Path(args.output_assignment)
    assignment_path.parent.mkdir(parents=True, exist_ok=True)
    assignment_path.write_text(DIRECT_ASCII_INDENT2_LAX.text(assignment_payload) + "\n")

    summary = {
        "schema": "prismaquant.validated_frontier_selection.v1",
        "validation_json": str(Path(args.validation_json)),
        "selection_mode": args.mode,
        "target_disk_gb": args.target_disk_gb,
        "selected_artifact_bytes": selected.get("artifact_bytes"),
        "metric": args.metric,
        "selected": selected,
        "frontier": frontier,
        **({"comparison_only_rows": controls} if (controls := [r for r in diagnostic_rows if r.get("comparison_only")]) else {}),
        "practical_knee": practical,
        "kneedle_comparison": knee_cmp,
        "leave_one_out": loo,
        "saturation": saturation,
        "surrogate_spearman": rank_corr,
        "surrogate_worst_rank_inversion": worst_inversion,
        "surrogate_pairing": pairing,
        "kl_noise_floor": float(args.kl_noise_floor),
        "tail_veto": {
            "column": tail_veto,
            "eta": tail_eta_arg,
            "eta_mode": "auto" if tail_eta_auto_mode else "explicit",
            "eta_resolved": eta_resolved,
            "inert_reason": tail_inert_reason,
            "n_vetoed": len(vetoed_rows),
        },
        "vetoed_rows": vetoed_rows,
        "practical_rel_eps": float(args.practical_rel_eps),
        "practical_abs_eps": float(args.practical_abs_eps),
        "unstable_policy": args.unstable_policy,
        "n_results": len(results),
        "n_frontier": len(frontier),
        "uniform_control": uniform_control_status,
        "output_layer_config": str(layer_config_path),
        "output_assignment": str(assignment_path),
    }
    summary_path = Path(args.output_summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(DIRECT_ASCII_INDENT2_LAX.text(summary) + "\n")

    mse = selected.get("mse", {}) if isinstance(selected, Mapping) else {}
    mse_msg = ""
    if isinstance(mse, Mapping) and mse.get("output_mse_sum") is not None:
        mse_msg = f" output_mse={float(mse['output_mse_sum']):.6g}"
    print(
        "[frontier-select] selected "
        f"{selected['label']} bpp={selected['bpp']:.6f} "
        f"KL={selected['kl']:.8g}{mse_msg} mode={args.mode}",
        flush=True,
    )
    if tail_veto is not None and tail_inert_reason is not None:
        print(
            f"[frontier-select] WARNING: tail-veto={tail_veto} is INERT on this "
            f"input ({tail_inert_reason}) — no row carries the column, so the "
            "frontier is the pre-R9 mean-only envelope. Re-run "
            "validate_assignments_kl at this commit to get the tail columns.",
            flush=True,
        )
    elif tail_veto is not None:
        eta_desc = (
            "auto" if tail_eta_auto_mode
            else f"{float(tail_eta_arg):g}"
        )
        print(
            f"[frontier-select] tail-veto={tail_veto} eta={eta_desc}: "
            f"{len(vetoed_rows)} row(s) refused entry to the frontier",
            flush=True,
        )
        if tail_eta_auto_mode:
            for entry in (eta_resolved or []):
                print(
                    f"[frontier-select]   eta[{entry['label']}]="
                    f"{entry['eta']:.6g} ({entry['source']})",
                    flush=True,
                )
            degraded = sorted({
                e["source"] for e in (eta_resolved or [])
                if e["source"] != "derived"
            })
            if degraded:
                print(
                    "[frontier-select] WARNING: --tail-eta auto fell back to a "
                    f"STRICT 0 on at least one incumbent ({', '.join(degraded)}): "
                    "there is no between-seed spread to derive a slack from, so "
                    "the veto is exact-comparison — and single-seed tails are "
                    "noisy (§5: a +10% reading has flipped to -5.2% across "
                    "repeats). Run validate_assignments_kl with "
                    "--calib-repeats>=4 to derive a real slack.",
                    flush=True,
                )
        for row in vetoed_rows:
            print(
                f"[frontier-select]   vetoed {row['label']} "
                f"bpp={float(row['bpp']):.6f} KL={float(row['kl']):.8g} "
                f"reason={row['veto_reason']}"
                + (
                    f" {tail_veto}={float(row['veto_value']):.8g} > "
                    f"limit={float(row['veto_limit']):.8g}"
                    if row.get("veto_value") is not None else ""
                ),
                flush=True,
            )
    if saturation is not None:
        print(
            "[frontier-select] saturation B*="
            f"{saturation['bpp']:.6f} (KL={saturation['kl_at_bstar']:.8g}, "
            f"asymptote@{saturation['asymptote_bpp']:.4f}="
            f"{saturation['kl_asymptote']:.8g}, z={saturation['z']}, "
            f"{saturation['n_measurements']} probes)",
            flush=True,
        )
        if saturation.get("no_noise_floor"):
            print(
                "[frontier-select] WARNING: frontier has no positive per-bpp "
                "stderr -> saturation band is 0 and B* collapsed to the "
                "asymptote (most bits). Re-run validate_assignments_kl with "
                "--calib-repeats>=4 for a real noise floor.",
                flush=True,
            )
    if knee_cmp.get("enabled"):
        log_k = knee_cmp["log_error"]
        raw_k = knee_cmp["raw_linear"]
        print(
            "[frontier-select] kneedle log-error="
            f"{log_k['label']}@{log_k['bpp']:.6f} "
            f"raw-linear={raw_k['label']}@{raw_k['bpp']:.6f}",
            flush=True,
        )
    if rank_corr is not None:
        print(
            "[frontier-select] surrogate-vs-KL fidelity: "
            f"spearman={rank_corr:.4f} (1.0=perfect, surrogate-vs-KL only; "
            f"{pairing['n_paired']} rows on basis {pairing['basis'] or 'unlabeled'}, "
            f"{pairing['n_without_surrogate']} without a surrogate)",
            flush=True,
        )
        if worst_inversion is not None:
            print(
                f"[frontier-select] worst rank-inversion: {worst_inversion['verdict']}",
                flush=True,
            )
    elif len(pairing["bases"]) > 1:
        print(
            "[frontier-select] surrogate-vs-KL fidelity: unavailable "
            "(surrogate bases differ: " + ", ".join(
                f"{entry['basis'] or 'unlabeled'} x{entry['rows']}"
                for entry in pairing["bases"])
            + "; rows on different bases are not ranked together)",
            flush=True,
        )
    else:
        print(
            "[frontier-select] surrogate-vs-KL fidelity: unavailable "
            "(need >=3 measured points carrying predicted_dloss_sum)",
            flush=True,
        )
    print(f"[frontier-select] layer_config -> {layer_config_path}", flush=True)
    print(f"[frontier-select] summary -> {summary_path}", flush=True)
    if uniform_control_status is None:
        if acknowledged is not None:
            print(
                "[frontier-select] acknowledgement key set but the pick "
                "carries no rate-axis rung; nothing to acknowledge.",
                flush=True,
            )
        return 0
    status = uniform_control_status.get("status")
    if status == "not_applicable":
        if acknowledged is not None:
            print(
                "[frontier-select] acknowledgement key set but the pick is "
                "itself a uniform rate-axis plan; nothing to acknowledge.",
                flush=True,
            )
        print(
            f"[frontier-select] uniform rate-axis assignment "
            f"({', '.join(rate_axis[:4])}): the plan is its own control, "
            "so there is nothing to corroborate at this stage.",
            flush=True,
        )
        return 0
    if status == "acknowledged":
        print(
            f"[frontier-select] ACKNOWLEDGED: {selected.get('label')} ships "
            f"as a CANDIDATE with the uniform control outstanding "
            f"(run {uniform_control_status.get('acknowledged_run')!r} via "
            f"{uniform_control_status.get('acknowledged_via')}) to proceed "
            "with building the candidate the control needs -- verify and "
            "publish refuse until the served control closes the shipcard "
            "slot (prismaquant#117).",
            flush=True,
        )
        return 0
    if uniform_control_status is not None:
        selected_bytes = selected.get("artifact_bytes")
        byte_clause = (
            f"{int(selected_bytes)} bytes (bpp {selected.get('bpp')})"
            if selected_bytes is not None
            else f"unpriced bytes (bpp {selected.get('bpp')})"
        )
        print(
            f"[frontier-select] REFUSED: {selected.get('label')} is a "
            f"rate-axis pick ({len(rate_axis)} distinct rung(s), e.g. "
            f"{', '.join(rate_axis[:4])}) and this stage cannot corroborate "
            "it against a byte-matched uniform arm -- the validation set "
            f"holds {len(results)} allocator Pareto rows and no uniform arm, "
            "and the corroborating measurement (served gold KL on both arms) "
            "is one this stage cannot run. Compared: "
            f"{selected.get('label')} KL={selected.get('kl'):.8g} re-ranked "
            f"among {len(results)} Pareto rows; uniform arm: ABSENT. At "
            f"{byte_clause}. This pick ships as a CANDIDATE, not a "
            "selection: build the byte-matched uniform control from the "
            "candidate plan, serve it beside the candidate, and close the "
            "shipcard uniform_control slot (shipcard_cli fill-control) -- "
            "verify and publish refuse until then (prismaquant#117).",
            flush=True,
        )
        return RATE_AXIS_UNCERTIFIED_EXIT
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
