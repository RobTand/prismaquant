"""Select the GLM MTP layer's rungs under a declared byte sub-budget (PQ #1346).

The MTP layer is priced on its own objective, the MTP head's self-KL against
the BF16 MTP head (``glm_mtp.MTP_OBJECTIVE``). Its rows cannot join the body's
table: they are a different currency, and the body join refuses them. A draft
never changes the target's outputs, so its bytes buy throughput, not quality,
and summing its KL into the body knapsack would invent an exchange rate. The
two problems decompose instead: the body is allocated to its own budget, and
this module chooses the draft under a declared sub-budget with the canon
selector, ``mtp_rung_selection.select_rung``.

The payload (``prismaquant.glm_mtp_cost.v1``) carries:

- ``costs[unit][rung]``: complete joint-AURA rows on one MTP probe identity;
- ``wire_bytes[unit][rung]``: the priced rung's serialized bytes;
- ``params[unit]`` and ``source_dtype[unit]``;
- ``groups``: unit lists that each take one uniform rung (the routed stack,
  the shared expert).

A group whose every unit has a BF16 source is also offered BF16 passthrough,
at zero cost and two bytes per parameter (principle 11: never synthesized).
"""
from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from .schemas import Contract
from .digests import bytes_sha256hex

SCHEMA = "prismaquant.glm_mtp_cost.v1"
RECORD_SCHEMA = "prismaquant.glm_mtp_selection.v1"
_BF16 = "BF16"
_STORAGE = Contract(ValueError, "MTP storage: ")


@dataclass(frozen=True, init=False)
class MtpCostInput:
    """One owned cost read and its receipt; consumers treat the payload as read-only."""

    path: str
    sha256: str
    payload: dict = field(repr=False, compare=False)

    def __init__(self, path, raw: bytes, *, expected_sha256=None):
        if not isinstance(raw, bytes):
            raise TypeError("MTP cost input requires owned immutable bytes")
        path = str(path)
        digest = bytes_sha256hex(raw)
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError("MTP cost differs from expected bytes")
        payload = json.loads(raw) if path.endswith(".json") else pickle.loads(raw)
        if not isinstance(payload, Mapping) or payload.get("schema") != SCHEMA:
            raise ValueError(f"MTP cost payload must be {SCHEMA}")
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "sha256", digest)
        object.__setattr__(self, "payload", dict(payload))


def load_mtp_cost(path, *, expected_sha256=None) -> MtpCostInput:
    """Read, optionally authenticate, and parse one MTP cost (pickle or JSON)."""
    return MtpCostInput(path, Path(path).read_bytes(), expected_sha256=expected_sha256)


MERGE_SCHEMA = "prismaquant.glm_mtp_cost.merge.v1"


def merge_mtp_costs(payloads, *, sources=()) -> dict:
    """One payload from several priced on the same MTP probe (PQ #1409).

    A rung is priced where it is measured, and one quantum prices one measured
    rate: GLM-5.3's routed E4M3 is attested at R896 and its routed BF16 at
    R1024, so the layer's menu comes from two runs. The allocator reads one
    ``--mtp-joint-cost``. The parts must describe the same layer on the same
    probe identity (same units, groups, parameter counts and source dtypes),
    and no rung may be priced twice; anything else refuses, by field. Rows are
    carried unchanged. ``sources`` (for example path and sha256 per part) is
    recorded beside each part's own provenance.
    """
    payloads = [dict(payload) for payload in payloads]
    sources = list(sources)
    if len(payloads) < 2:
        raise ValueError("merging MTP cost payloads needs at least two parts")
    if sources and len(sources) != len(payloads):
        raise ValueError(f"{len(sources)} sources for {len(payloads)} MTP cost parts")
    for index, payload in enumerate(payloads):
        if payload.get("schema") != SCHEMA:
            raise ValueError(f"MTP cost part {index} is not {SCHEMA}")
    first = payloads[0]
    for field in ("mtp_layer", "groups", "params", "source_dtype"):
        for index, payload in enumerate(payloads[1:], start=1):
            if payload[field] != first[field]:
                raise ValueError(f"MTP cost part {index} disagrees with part 0 on {field!r}")
    probes = [payload.get("provenance", {}).get("probe_identity_sha256") for payload in payloads]
    if None in probes or len(set(probes)) != 1:
        raise ValueError(f"MTP cost parts must name one probe identity, got {probes}")
    costs = {unit: {} for unit in first["costs"]}
    wire = {unit: {} for unit in first["costs"]}
    for index, payload in enumerate(payloads):
        if set(payload["costs"]) != set(costs):
            raise ValueError(f"MTP cost part {index} prices a different unit set")
        if set(payload["wire_bytes"]) != set(costs):
            raise ValueError(f"MTP cost part {index} serializes a different unit set")
        for unit, by_rung in payload["costs"].items():
            twice = sorted(set(by_rung) & set(costs[unit]))
            if twice:
                raise ValueError(f"MTP unit {unit}: rung(s) {twice} priced by more than one part")
            costs[unit].update(by_rung)
            by_wire = payload["wire_bytes"][unit]
            repeated_wires = sorted(set(by_wire) & set(wire[unit]))
            if repeated_wires:
                raise ValueError(f"MTP unit {unit}: wire rung(s) {repeated_wires} serialized by more than one part")
            wire[unit].update({rung: _STORAGE.integer(value, where=f"wire_bytes[{unit}][{rung}]", minimum=1)
                               for rung, value in by_wire.items()})
    return {
        "schema": SCHEMA,
        "mtp_layer": first["mtp_layer"],
        "costs": costs,
        "wire_bytes": wire,
        "params": dict(first["params"]),
        "source_dtype": dict(first["source_dtype"]),
        "groups": {name: list(members) for name, members in first["groups"].items()},
        "provenance": {
            "schema": MERGE_SCHEMA,
            "probe_identity_sha256": probes[0],
            "parts": [{**({"source": sources[index]} if sources else {}),
                       "rungs": sorted({rung for rows in payload["costs"].values() for rung in rows}),
                       "wire_rungs": sorted({rung for rows in payload["wire_bytes"].values() for rung in rows}),
                       "provenance": payload.get("provenance", {})}
                      for index, payload in enumerate(payloads)],
        },
    }


def _mtp_probe(payload) -> tuple[str, dict]:
    """The one MTP probe identity every row carries, validated."""
    from .glm_mtp import MTP_OBJECTIVE, MTP_OBJECTIVE_SCHEMA
    from .joint_aura_rows import (
        prepare_joint_aura_identities,
        release_joint_aura_identities,
        validate_joint_aura_entry,
    )

    digests, last_row = set(), None
    try:
        # Pickle retains shared probe objects. The joint validator already
        # owns a content-bound immutable wrapper that validates each distinct
        # source model once while continuing to validate every row/operator.
        prepare_joint_aura_identities(payload)
        for unit, by_rung in payload["costs"].items():
            if not by_rung:
                raise ValueError(f"MTP unit {unit}: no priced source operator evidence")
            params = _STORAGE.integer(payload["params"][unit], where=f"params[{unit}]", minimum=1)
            for rung, row in by_rung.items():
                if not validate_joint_aura_entry(row):
                    raise ValueError(f"MTP row {unit} @ {rung} is not a joint-AURA entry")
                operator = row["joint_operator_identity"]
                if operator["qname"] != unit or operator["format"] != rung:
                    raise ValueError(f"MTP row {unit} @ {rung} names {operator['qname']} @ {operator['format']}")
                source_shape = operator["source_weight"]["shape"]
                source_params = math.prod(source_shape)
                if params != source_params:
                    raise ValueError(
                        f"MTP params[{unit}]={params} differ from source shape "
                        f"{source_shape} ({source_params}) for {rung}")
                objective = row["probe_identity"].get("objective")
                if (not isinstance(objective, Mapping) or objective.get("schema") != MTP_OBJECTIVE_SCHEMA
                        or objective.get("objective") != MTP_OBJECTIVE):
                    raise ValueError(f"MTP row {unit} @ {rung} was not priced on the MTP objective")
                if objective.get("mtp_layer") != payload["mtp_layer"]:
                    raise ValueError(f"MTP row {unit} @ {rung} names MTP layer {objective.get('mtp_layer')}")
                digests.add(row["probe_identity_sha256"])
                last_row = row
    finally:
        release_joint_aura_identities(payload)
    if len(digests) != 1:
        raise ValueError(f"MTP rows must share one probe identity, got {len(digests)}")
    return digests.pop(), last_row["probe_identity"]


def add_mtp_scope_arguments(parser) -> None:
    """Declare the MTP workload independently of the body's workload."""
    parser.add_argument("--mtp-regime", type=int, default=None,
                        help="Actual MTP token-row regime M for canonical admission")
    parser.add_argument("--mtp-tensor-parallel", type=int, default=None,
                        help="Serving TP degree for the MTP rank-local shape (default: body TP degree)")
    parser.add_argument("--mtp-routing", default=None,
                        help="Actual routing coordinate for scoped MTP experts")


def _mtp_allowability_scope(unit, rung, measured, stats, context, owners, *, m, tensor_parallel):
    """Derive scope from validated source operators through the shared owner."""
    from .rung_allowability import unit_allowability_scope
    row = measured.get(rung)
    if row is not None:
        shape = row["joint_operator_identity"]["source_weight"]["shape"]
    else:
        shapes = {tuple(anchor["joint_operator_identity"]["source_weight"]["shape"])
                  for anchor in measured.values()}
        shape = next(iter(shapes)) if len(shapes) == 1 else ()
    actual = dict(stats or {})
    # Caller metadata can supply topology, but not replace the measured shape.
    actual.pop("out_features", None)
    actual.pop("in_features", None)
    if len(shape) >= 2:
        actual.update(out_features=shape[-2], in_features=shape[-1])
    return unit_allowability_scope(rung, unit, actual, context, owners,
                                  m=m, tensor_parallel=tensor_parallel)


def _unit_rows(payload, eligible=None, *, rung_allowability=None, quality_prices=None,
               quality_provenance=None, scope_provenance=None, stats=None, context_by_unit=None,
               target_profile=None, allowability_m=None, allowability_tensor_parallel=1) -> tuple[dict, dict]:
    """Price the exact wire menu from measured anchors or bound proposals."""
    from .rung_allowability import owner_for_format
    from .allocator_candidates import candidate_rung_admission
    from .lane_spec import family_hook
    from .serving_profiles import load_serving_profile
    from . import format_registry as fr
    production = not load_serving_profile(target_profile).emulation_only
    groups = payload["groups"]
    units = [unit for members in groups.values() for unit in members]
    if set(units) != set(payload["costs"]) or len(units) != len(set(units)):
        raise ValueError("MTP groups must partition the priced units")
    rows, unattested = {}, {}
    for unit in units:
        wire = {
            rung: _STORAGE.integer(value, where=f"wire_bytes[{unit}][{rung}]", minimum=1)
            for rung, value in payload["wire_bytes"].get(unit, {}).items()
        }
        params = _STORAGE.integer(payload["params"][unit], where=f"params[{unit}]", minimum=1)
        measured = payload["costs"][unit]
        proposals = (quality_prices or {}).get(unit, {})
        if set(wire) != set(measured) and rung_allowability is None and not proposals:
            raise ValueError(f"MTP unit {unit}: wire bytes and costs name different rungs")
        if _BF16 in measured or _BF16 in wire:
            raise ValueError(f"MTP unit {unit}: BF16 is passthrough, not a priced row")
        rows[unit] = {}
        for rung in wire:
            if eligible is not None and not eligible(unit, rung):
                unattested.setdefault(rung, []).append(unit)
                continue
            owner = owner_for_format(rung_allowability, rung)
            if rung_allowability is not None or production:
                context = None if context_by_unit is None else context_by_unit.get(unit)
                unit_scope = _mtp_allowability_scope(unit, rung, measured,
                    (stats or {}).get(unit), context, rung_allowability,
                    m=allowability_m, tensor_parallel=allowability_tensor_parallel)
                if owner is not None and owner.scoped:
                    required = ("kernel_kind", "rows", "columns", "m")
                    if (unit_scope is None or any(unit_scope.get(axis) is None for axis in required)
                            or (unit_scope["kernel_kind"] in ("routed_moe", "routed")
                                and unit_scope.get("routing") is None)):
                        unattested.setdefault(rung, []).append(unit)
                        continue
                admission = candidate_rung_admission(rung, target_profile=target_profile,
                    serving_context=context, rung_allowability=rung_allowability,
                    allowability_scope=unit_scope, tp_degree=allowability_tensor_parallel)
                family = fr.format_family_of(fr.canonical_format_name(rung))
                if admission is not None and (
                        (rung_allowability is not None and owner is None)
                        or not admission.admits(family_hook(family, "menu_mode_in_force")(None))):
                    unattested.setdefault(rung, []).append(unit)
                    continue
                if scope_provenance is not None and unit_scope is not None:
                    scope_provenance[(unit, rung)] = unit_scope
            price = (owner.chord_cost(rung, unit=unit, costs=measured)
                     if owner is not None else proposals.get(rung, measured.get(rung)))
            if price is None:
                unattested.setdefault(rung, []).append(unit)
                continue
            if quality_provenance is not None and price.get("canonical_quality") is not None:
                quality_provenance.setdefault(unit, {})[rung] = price["canonical_quality"]
            rows[unit][rung] = (float(price["predicted_dloss"]), wire[rung])
        if payload["source_dtype"][unit] == "bfloat16":
            rows[unit][_BF16] = (0.0, 2 * params)
    return rows, {rung: sorted(units) for rung, units in sorted(unattested.items())}

def _recompute_recorded_quality(payload, recorded):
    if recorded:
        raise ValueError("retired producer prices cannot establish MTP quality")
    return {}


class MtpMenuRefused(ValueError):
    """A declared MTP menu (``formats``) that the priced, attested rows cannot honour."""


def _declared_menu(formats) -> list[str]:
    """The registry spellings of a declared MTP menu; an empty or unknown name refuses."""
    from . import format_registry as fr

    names = [str(name).strip() for name in formats]
    if not names or not all(names):
        raise MtpMenuRefused("MTP formats must name at least one format, and no empty name")
    declared = set()
    for name in names:
        try:
            fr.get_format(name)
        except (KeyError, ValueError) as exc:
            raise MtpMenuRefused(f"MTP formats name an unknown format: {name!r}") from exc
        declared.add(fr.canonical_format_name(name))
    return sorted(declared)


def _restrict_to_declared(rows: dict, declared) -> tuple[dict, dict, list]:
    """Intersect each unit's offered rungs with the declared menu.

    BF16 passthrough is a rung like any other here: a declaration that omits
    it removes it. Returns the kept rows, ``{rung: units removed}`` and the
    declared names offered to no unit. A unit left with no rung refuses: the
    declaration is never widened back to the attested menu.
    """
    from . import format_registry as fr

    wanted = set(declared)
    kept, removed, offered = {}, {}, set()
    for unit, menu in rows.items():
        kept[unit] = {}
        for rung, value in menu.items():
            canonical = fr.canonical_format_name(rung)
            if canonical in wanted:
                kept[unit][rung] = value
                offered.add(canonical)
            else:
                removed[rung] = removed.get(rung, 0) + 1
    empty = sorted(unit for unit, menu in kept.items() if not menu)
    if empty:
        raise MtpMenuRefused(
            f"MTP formats {sorted(wanted)} leave {len(empty)} unit(s) with an empty "
            f"menu (not priced, not attested, or not a BF16 source): {empty[:3]}")
    return kept, dict(sorted(removed.items())), sorted(wanted - offered)


def select_mtp_rungs(payload: Mapping, *, byte_budget: int, constants: Mapping,
                     acceptance_points=(), k: int = 1, eligible=None,
                     fixed_formats: Mapping[str, str] | None = None,
                     formats=None, rung_allowability=None, stats=None, context_by_unit=None,
                     target_profile=None, allowability_m=None, allowability_tensor_parallel=1) -> dict:
    """The MTP assignment and its selection record under ``byte_budget``.

    ``constants`` are the caller's declared serve constants
    (``t_ms``, ``d0_ms``, ``c_ms_per_bit`` and a ``source``); they are
    recorded, and with no ``acceptance_points`` they cannot move the choice:
    the selector is degenerate and returns the lowest-E rung within the budget.
    Canonical owners enforce admission independently of the native callback.
    Callers supply per-unit topology in stats or context_by_unit, plus regime M.
    The shared scope owner derives rank-local geometry from validated source shapes.
    Missing or unresolved v3 scope removes the option, never broadens admission.
    The native eligible callback remains an additional gate.
    ``fixed_formats`` restricts named whole groups to one format, intersected
    with that same eligible menu. A missing or unpriced group format refuses.
    ``formats``, when given, declares the layer's menu (PQ #1692), the MTP
    twin of the body's ``--formats``: every unit's attested rungs, BF16
    passthrough included, are intersected with it before any pin, and the
    record names the declaration and what it removed. The groups remain
    selections. A declaration that leaves a unit or a group without a rung
    raises ``MtpMenuRefused``. ``None`` leaves the menu and record unchanged.
    """
    from . import mtp_rung_selection as canon

    payload = dict(payload)
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"MTP cost payload must be {SCHEMA}")
    byte_budget = _STORAGE.integer(byte_budget, where="byte_budget", minimum=0)
    probe_sha256, probe = _mtp_probe(payload)
    quality_provenance, scope_provenance = {}, {}
    rows, unattested = _unit_rows(payload, eligible, rung_allowability=rung_allowability,
        quality_provenance=quality_provenance, scope_provenance=scope_provenance,
        stats=stats, context_by_unit=context_by_unit, target_profile=target_profile,
        allowability_m=allowability_m, allowability_tensor_parallel=allowability_tensor_parallel)
    groups = {name: tuple(members) for name, members in payload["groups"].items()}
    declared_record = {}
    if formats is not None:
        declared = _declared_menu(formats)
        rows, restricted, unoffered = _restrict_to_declared(rows, declared)
        declared_record = {"mtp_formats": declared, "menu_restricted_rungs": restricted,
                           "mtp_formats_unoffered": unoffered}
    if fixed_formats is not None:
        if not isinstance(fixed_formats, Mapping) or any(
                not isinstance(name, str) or not isinstance(fmt, str) or not fmt
                for name, fmt in fixed_formats.items()):
            raise ValueError("MTP fixed_formats must map group names to format names")
        unknown = set(fixed_formats) - set(groups)
        if unknown:
            raise ValueError(f"MTP fixed_formats name unknown groups: {sorted(unknown)}")
        for group, fmt in fixed_formats.items():
            absent = [unit for unit in groups[group] if fmt not in rows[unit]]
            if absent:
                raise ValueError(
                    f"MTP fixed {group}={fmt} is missing or ineligible for "
                    f"{len(absent)} member(s): {absent[:3]}")
            for unit in groups[group]:
                rows[unit] = {fmt: rows[unit][fmt]}
    if formats is not None:
        bare = {group: sorted(set().union(*(rows[unit] for unit in members)))
                for group, members in groups.items()
                if not set.intersection(*(set(rows[unit]) for unit in members))}
        if bare:
            raise MtpMenuRefused(
                f"MTP formats {declared_record['mtp_formats']} leave group(s) "
                f"{sorted(bare)} with no complete rung; each member keeps a rung, but no "
                f"rung is priced and attested for every member: {bare}")
    menu, incomplete = canon.group_product_menu(groups, rows, params=payload["params"])
    serve = canon.ServeConstants(t_ms=float(constants["t_ms"]), d0_ms=float(constants["d0_ms"]),
                                 c_ms_per_bit=float(constants["c_ms_per_bit"]))
    points = [canon.AcceptancePoint(**point) for point in acceptance_points]
    result = canon.select_rung(menu, serve, points, mem_budget_bytes=byte_budget, k=k,
                               h_source="joint_aura_mtp_head_self_kl")
    chosen = dict(part.split("=", 1) for part in result.rung.name.split("|"))
    assignment = {unit: chosen[group] for group, members in groups.items() for unit in members}
    return {
        "schema": RECORD_SCHEMA,
        "objective": probe["objective"]["objective"],
        "mtp_layer": int(payload["mtp_layer"]),
        "probe_identity_sha256": probe_sha256,
        "byte_budget": byte_budget,
        "rung": result.rung.name,
        "rung_by_group": chosen,
        "resident_bytes": int(result.rung.resident_bytes),
        "bits": float(result.rung.bits),
        "E": float(result.rung.E),
        "constants_source": str(constants.get("source", "undeclared")),
        "incomplete_rungs": incomplete,
        "unattested_rungs": {rung: len(units) for rung, units in unattested.items()},
        **declared_record,
        "selection": result.provenance,
        **({"fixed_formats": dict(sorted(fixed_formats.items()))}
           if fixed_formats is not None else {}),
        **({"rung_allowability_scopes": {unit: scope_provenance[(unit, fmt)]
               for unit, fmt in assignment.items() if (unit, fmt) in scope_provenance},
            "rung_allowability": {family: owner.provenance()
                for family, owner in rung_allowability.items()}}
           if rung_allowability is not None else {}),
        "assignment": assignment,
        **({"canonical_quality": quality_provenance} if quality_provenance else {}),
    }


__all__ = ["SCHEMA", "RECORD_SCHEMA", "MERGE_SCHEMA", "MtpCostInput",
           "load_mtp_cost", "merge_mtp_costs", "select_mtp_rungs"]
