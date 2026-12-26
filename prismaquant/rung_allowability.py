"""D41 index reader; the producer owns measurement admission.

Allocation intersects producer admission with the published reader rule.
Missing evidence waits; this input is not an identity seal or a serving claim.

The v3 candidate join (PQ #2364) scopes admission to the unit priced: actual
dense or routed structure, declared shape, token-row regime M, activation
build and wire recipe travel from the allocator through the shared lane seam
into the owning producer calls. Rates, geometry and the performant menu are
never re-derived here; unresolvable scope waits.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

from .activation_operators import format_family
from .allocator_contracts import _shape_from_stats
from .joint_aura_rows import JointCellCoordinateError, validate_joint_aura_entry
from .output_head import is_lm_head_name
from .schemas import strict_json_loads


class RungAllowabilityError(ValueError):
    """The current publication cannot supply admitted measurement evidence."""


#: Producer calls the consumer joins through, at their shared boundary.
PRODUCER_API = ("validate_index", "validate_table", "admit_rung",
                "scope_cell_ids", "geometry_class_identity",
                "rung_speed", "rung_quality")

#: Consumer serving-structure vocabulary to producer kernel-kind vocabulary.
#: Routed experts serve under ``routed_moe`` here and ``routed`` there; the
#: map is the whole translation, stated once beside the owner that uses it.
PRODUCER_KERNEL_KINDS = MappingProxyType(
    {"dense": "dense", "routed_moe": "routed", "routed": "routed"})

#: Schema carrying per-cell performance scope (PQ #2364).
V3_SCHEMA = "fleet.rung_allowability.v3"

#: Scope axes the seam carries. Cell resolution reads kernel_kind, rows,
#: columns, m and routing; activation_contract and recipe ride through to
#: the owning admission call unchanged.
SCOPE_FIELDS = ("kernel_kind", "rows", "columns", "m", "routing",
                "activation_contract", "recipe")


def read_allowability_json(path: str | Path) -> dict:
    try:
        payload = strict_json_loads(Path(path).read_text(encoding="utf-8"),
            duplicate=lambda key: RungAllowabilityError(f"{path}: duplicate JSON key {key!r}"),
            constant=lambda token: RungAllowabilityError(f"{path}: nonfinite JSON {token}"))
    except (OSError, ValueError, UnicodeError) as exc:
        raise RungAllowabilityError(f"cannot read {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RungAllowabilityError(f"{path}: expected an object")
    return payload


def owner_for_format(owners: Mapping | None, name: str):
    if owners is None:
        return None
    try:
        return owners.get(format_family(name))
    except ValueError:
        return None


QUALITY_COORDINATES = ("unit", "family", "currency", "calibration", "teacher", "window",
                       "objective", "shape", "source_weight", "activation_contract")
CANONICAL_CHORD_SOURCE = "canonical_qualified_chord"


def _quality_anchor_scope(scope: Mapping, tag: str, family: str) -> str:
    """Validate the complete scientific coordinates, not a provenance label."""
    from .schemas import Contract
    from prismaquant.joint_aura_rows import JOINT_CURRENCY, joint_identity_sha256
    contract = Contract(RungAllowabilityError, f"{tag} quality anchor: ")
    contract.mapping(scope, where="quality_scope")
    required = (*QUALITY_COORDINATES, "format", "validated", "probe_ids",
                "probe_identity", "probe_identity_sha256")
    missing = [key for key in required if key not in scope or scope[key] is None]
    contract.require(not missing, f"incomplete quality_scope coordinates: {missing}")
    unit = contract.string(scope["unit"], where="unit")
    contract.require(scope["family"] == family, "anchor belongs to another format family")
    contract.require(scope["currency"] in ("served_kl", JOINT_CURRENCY),
                     "currency is a screen, not a qualified loss")
    contract.require(scope["validated"] is True, "anchor is not validated; sampled error waits")
    contract.sha256(scope["calibration"], where="calibration")
    contract.sha256(scope["teacher"], where="teacher")
    contract.string(scope["format"], where="format")
    shape = scope["shape"]
    contract.require(isinstance(shape, (list, tuple)) and len(shape) == 2,
                     "shape requires two actual dimensions")
    for dim in shape:
        contract.integer(dim, where="shape dimension", minimum=1)
    source = contract.mapping(scope["source_weight"], where="source_weight")
    contract.require(source.get("shape") == list(shape), "source_weight differs from shape")
    contract.sha256(source.get("content_sha256"), where="source_weight content")
    contract.mapping(scope["activation_contract"], where="activation_contract")
    window = contract.mapping(scope["window"], where="window")
    probe = contract.mapping(scope["probe_identity"], where="probe_identity")
    for axis in ("calibration_shape", "token_scope", "temperature"):
        contract.require(axis in window and axis in probe and window[axis] == probe[axis],
                         f"window {axis} differs from actual probe coordinates")
    dimensions = window["calibration_shape"]
    contract.require(isinstance(dimensions, (list, tuple)) and len(dimensions) == 2,
                     "window calibration_shape requires two dimensions")
    for dim in dimensions:
        contract.integer(dim, where="window dimension", minimum=1)
    contract.string(window["token_scope"], where="token_scope")
    contract.require(type(window["temperature"]) in (int, float)
                     and math.isfinite(window["temperature"]) and window["temperature"] > 0,
                     "temperature must be finite and positive")
    contract.require(probe.get("calibration_sha256") == scope["calibration"],
                     "calibration differs from actual probe coordinates")
    teacher = contract.mapping(probe.get("source_model"), where="probe teacher")
    contract.require(teacher.get("content_sha256") == scope["teacher"],
                     "teacher differs from actual probe coordinates")
    objective = contract.mapping(scope["objective"], where="objective")
    actual_objective = probe.get("objective")
    contract.require(isinstance(actual_objective, (str, Mapping)) and bool(actual_objective),
                     "actual objective coordinate is missing")
    expected_objective = {"currency": scope["currency"],
                          "normalization": probe.get("normalization"),
                          "objective": probe.get("objective")}
    contract.require(objective == expected_objective and isinstance(probe.get("normalization"), str),
                     "objective differs from actual probe coordinates")
    for axis in ("seed_base", "n_probes", "distribution", "normalization"):
        contract.require(axis in probe and probe[axis] is not None,
                         f"probe coordinate {axis} is missing")
    seed = contract.integer(probe["seed_base"], where="seed_base", minimum=0)
    count = contract.integer(probe["n_probes"], where="n_probes", minimum=1)
    contract.require(scope["probe_ids"] == list(range(seed, seed + count)),
                     "sample coordinates differ from actual probe ids")
    contract.sha256(scope["probe_identity_sha256"], where="probe identity digest")
    contract.require(joint_identity_sha256(probe) == scope["probe_identity_sha256"],
                     "probe identity digest differs from its own actual data")
    return unit


def require_quality_scope_alignment(left: Mapping, right: Mapping, *, where: str,
                                    same_unit: bool = True) -> None:
    """Keep current scientific facts strict and use the existing D32 split."""
    from prismaquant.joint_aura_rows import require_probe_alignment
    for axis in QUALITY_COORDINATES:
        if not same_unit and axis in ("unit", "shape", "source_weight", "activation_contract"):
            continue
        if left[axis] != right[axis]:
            raise RungAllowabilityError(f"quality anchors name different {axis}")
    require_probe_alignment(left, right, where=where,
        message="quality anchors name different probe sample coordinates")


def qualified_cost_scope(row: Mapping, *, family: str, unit: str | None = None,
                         format_name: str | None = None) -> Mapping | None:
    """Validate the measured row before any optional scope can be read."""
    from prismaquant.joint_aura_rows import validate_joint_aura_entry, require_probe_alignment
    is_joint = validate_joint_aura_entry(row)
    scope = row.get("quality_scope")
    if scope is None:
        if is_joint:
            raise RungAllowabilityError("joint quality anchor requires complete quality_scope")
        return None
    actual_unit = _quality_anchor_scope(scope, "cost", family)
    if unit is not None and actual_unit != unit:
        raise RungAllowabilityError("quality anchor differs from the actual unit")
    if format_name is not None and scope["format"] != format_name:
        raise RungAllowabilityError("quality anchor differs from its actual format key")
    if is_joint:
        joint_row_binds_cell(row, actual_unit, scope["format"], where="canonical quality anchor")
        operator, probe = row["joint_operator_identity"], row["probe_identity"]
        expected = {"shape": operator["source_weight"]["shape"],
                    "source_weight": operator["source_weight"],
                    "activation_contract": operator["activation"],
                    "currency": row["cost_currency"],
                    "calibration": probe["calibration_sha256"],
                    "teacher": probe["source_model"]["content_sha256"]}
        for axis, value in expected.items():
            if scope[axis] != value:
                raise RungAllowabilityError(f"joint quality_scope {axis} differs from actual row")
        _require_joint_anchor(scope, row["predicted_dloss"])
        evidence = scope["joint_anchor"]
        for axis in ("probe_ids", "signed_per_probe", "x2_per_probe", "signed_components_per_probe"):
            if evidence[axis] != row[axis]:
                raise RungAllowabilityError(f"joint quality_scope {axis} differs from its actual samples")
        if evidence["joint_operator_identity"]["rendered_weight"] != operator["rendered_weight"]:
            raise RungAllowabilityError("joint quality_scope differs from actual rendered bytes")
        require_probe_alignment(scope, row, where="joint quality_scope binding",
            message="joint quality_scope differs from actual probe sample coordinates")
    return scope


def _require_joint_anchor(scope: Mapping, value) -> None:
    """Bind a joint scope and scalar to actual validated joint samples."""
    from prismaquant.joint_aura_rows import JOINT_CURRENCY, validate_joint_aura_entry, require_probe_alignment
    if scope["currency"] != JOINT_CURRENCY:
        return
    original = scope.get("joint_anchor")
    if not isinstance(original, Mapping) or not validate_joint_aura_entry(original):
        raise RungAllowabilityError("joint quality_scope requires its actual validated joint_anchor")
    joint_row_binds_cell(original, scope["unit"], scope["format"], where="joint quality_scope evidence")
    operator, probe = original["joint_operator_identity"], original["probe_identity"]
    expected = {"shape": operator["source_weight"]["shape"],
                "source_weight": operator["source_weight"], "activation_contract": operator["activation"],
                "calibration": probe["calibration_sha256"],
                "teacher": probe["source_model"]["content_sha256"]}
    for axis, actual in expected.items():
        if scope[axis] != actual:
            raise RungAllowabilityError(f"joint quality_scope {axis} differs from actual joint_anchor")
    require_probe_alignment(scope, original, where="joint anchor evidence",
        message="joint anchor differs from actual probe sample coordinates")
    if value != original["predicted_dloss"]:
        raise RungAllowabilityError("joint anchor scalar differs from its actual aligned samples")


CANONICAL_SUM_SOURCE = "canonical_qualified_sum"


def make_scientific_price_sum(members: list, *, format_name: str) -> dict | None:
    """Sum complete objective quantities without another scalar transfer."""
    prices = [complete_scientific_price(item["row"], format_name=item["format"])
              if isinstance(item["row"], Mapping) else None for item in members]
    if not any(value is not None for value in prices):
        return None
    if any(value is None for value in prices):
        raise RungAllowabilityError("scientific sum cannot mix complete and unqualified quantities")
    if len({item["unit"] for item in members}) != len(members):
        raise RungAllowabilityError("scientific sum repeats a physical member")
    reference = members[0]["row"]["quality_scope"]
    for item in members:
        scope = item["row"]["quality_scope"]
        if scope["unit"] != item["unit"] or scope["format"] != item["format"]:
            raise RungAllowabilityError("scientific sum member differs from its actual unit or format")
        require_quality_scope_alignment(reference, scope, where="scientific sum", same_unit=False)
    return {"predicted_dloss": sum(prices), "cost_source": CANONICAL_SUM_SOURCE,
            "cost_currency": reference["currency"], "format": format_name,
            "canonical_members": members}


def complete_scientific_price(row: Mapping, *, format_name: str | None = None) -> float | None:
    """Read a complete objective price without gain or activation transfer."""
    if row.get("cost_source") == CANONICAL_SUM_SOURCE or "canonical_members" in row:
        if row.get("cost_source") != CANONICAL_SUM_SOURCE or not row.get("canonical_members"):
            raise RungAllowabilityError("scientific sum requires its actual member quantities")
        actual = make_scientific_price_sum(row["canonical_members"], format_name=row["format"])
        if (actual is None or row.get("predicted_dloss") != actual["predicted_dloss"]
                or row.get("cost_currency") != actual["cost_currency"]
                or (format_name is not None and row["format"] != format_name)):
            raise RungAllowabilityError("scientific sum differs from its actual quantities or format")
        return float(actual["predicted_dloss"])
    claims = row.get("cost_source") == CANONICAL_CHORD_SOURCE or "canonical_quality" in row
    if claims:
        raise RungAllowabilityError("retired producer claims cannot establish a scientific price")
    measured_joint = validate_joint_aura_entry(row)
    scope = row.get("quality_scope")
    if not isinstance(scope, Mapping):
        return None
    if not measured_joint and scope.get("currency") != "served_kl":
        raise RungAllowabilityError("a non-joint quality scope requires served_kl currency")
    try:
        family = format_family(scope.get("format"))
    except ValueError as exc:
        raise RungAllowabilityError("complete scientific price requires an actual format") from exc
    if format_name is not None and scope["format"] != format_name:
        raise RungAllowabilityError("complete scientific price cannot price a different format")
    qualified_cost_scope(row, family=family, format_name=format_name)
    value = row.get("predicted_dloss")
    if type(value) is bool or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise RungAllowabilityError("complete scientific price must be finite and nonnegative")
    return float(value)



def cost_entry_is_joint_aura(cost_entry: dict) -> bool:
    """Validate any joint claim before interpreting generic cost fields."""
    if (cost_entry.get("cost_source") in (CANONICAL_CHORD_SOURCE, CANONICAL_SUM_SOURCE)
            or "canonical_quality" in cost_entry or "canonical_members" in cost_entry):
        complete_scientific_price(cost_entry)
        return False
    return validate_joint_aura_entry(cost_entry)


def joint_row_binds_cell(cost_entry: dict, name: str, fmt: str, *, where: str) -> bool:
    """Whether a joint A-side found at ``name@fmt`` was produced *for* that cell.

    ``cost_entry_is_joint_aura`` validates a row *internally*: its currency, its
    Fisher application count, and that its operator and probe digests match the
    objects they name. Every one of those is true of a row correctly produced
    for one Linear when it is read under another: the row is self-consistent,
    and nothing in it was ever compared with the key it was found under. The
    operator identity carries the coordinate the row was produced for, so a
    coverage decision -- which reads keys -- has to compare the two. Without
    that comparison a row copied, mis-merged or re-keyed onto another cell
    reports an A-side nobody measured, and the cell it landed on keeps a
    weight-only cost that reads as covered.

    Returns False when the entry is not a joint row at all, so a caller can ask
    about every row it holds. Raises ``JointCellCoordinateError`` on a joint row
    whose operator identity does not name this cell: a known coordinate
    mismatch is a refusal, never a row to skip quietly.
    """
    if not cost_entry_is_joint_aura(cost_entry):
        return False
    operator = cost_entry.get("joint_operator_identity")
    produced = (f"{operator.get('qname')!r}@{operator.get('format')!r}"
                if isinstance(operator, Mapping) else "no operator identity")
    if (not isinstance(operator, Mapping) or operator.get("qname") != name
            or operator.get("format") != fmt):
        raise JointCellCoordinateError(
            f"{where}: the joint A-side at {name}@{fmt} was produced for "
            f"{produced}. A joint row carries the activation term of the "
            "operator it measured, so it is only its own cell; a row copied, "
            "mis-merged or re-keyed onto another (unit, format) is a refusal "
            "rather than coverage.")
    return True


def unit_allowability_scope(fmt, unit, stats, serving_context, rung_allowability, *,
                            m=None, tensor_parallel=1, research_spec=None):
    """Use the shared owner for body, auxiliary and final scope."""
    owner = owner_for_format(rung_allowability, fmt)
    if owner is None:
        return None
    structure = (stats.get("_allowability_structure", stats.get("unit_structure")) if serving_context is None
                 else serving_context.structure)
    # A research candidate carries the same wire for admission, rendering and byte pricing.
    wire = research_spec.bits_for_shape_fn.recipe if owner.scoped and research_spec is not None else None
    source_tensor = stats.get("_source_tensor_name", unit)
    if is_lm_head_name(source_tensor, None):
        unit = source_tensor
    return owner.scope_for_unit(fmt, unit=unit, shape=_shape_from_stats(stats),
        structure=structure, m=m, tensor_parallel=tensor_parallel,
        routing=stats.get("routing"), wire=wire)
