"""Explicit runtime intake shared by Tessera campaign, allocation and export.

The target describes the requested runtime, not the model. Structure is read
separately for every unit from probe/discovery facts, checked against the model
profile's declarations. Neither a model name nor the calibration device is a
serving target.

A stats row carries its unit's topology in one of three forms, each naming its
source (PQ #1278):

* ``_packed_experts_module`` + ``num_experts`` -- the producer recorded a
  packed expert stack (or one expert's view of it);
* ``router_path`` + ``expert_id`` -- the producer walked the module tree
  (``sensitivity_probe.discover_moe_structure``); both ``None`` means dense;
* ``unit_structure`` + ``unit_topology_source="profile_grammar"`` -- a table
  built before its producer wrote either fact, re-stamped by
  :func:`restamp_unit_topology` from the model profile's declared grammar.

A row with none of the three is refused; nothing here guesses a structure.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import re
from typing import Mapping

from .lane_declarations import layer_config_meta_prefixes
from .lane_eligibility import ServingContext, STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE
from .schemas import (LAYER_CONFIG_META_KEY, RECIPE_LANE_METADATA_FIELDS, RECIPE_SERVING_FIELDS,
                      validate_assignment_metadata_location)

#: Row key of a structure stamped from the profile grammar, never by a producer.
UNIT_STRUCTURE_KEY = "unit_structure"
#: Row key naming where a stamped structure came from.
UNIT_TOPOLOGY_SOURCE_KEY = "unit_topology_source"
#: The one stamp source this reader accepts.
PROFILE_GRAMMAR_SOURCE = "profile_grammar"
RESTAMP_SCHEMA = "prismaquant.unit_topology_restamp.v1"


@dataclass(frozen=True)
class ServingTarget:
    platform: str
    runtime_image: str
    execution_mode: str
    residency: str

    def __post_init__(self):
        # Reuse the owner's validation; this does not classify any model unit.
        self.context(STRUCTURE_DENSE)

    def context(self, structure: str) -> ServingContext:
        return ServingContext(structure=structure, **self.as_dict())

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def add_serving_scope_arguments(parser) -> None:
    """No defaults: a legacy context-free call remains context-free."""
    parser.add_argument("--tessera-platform", default=None,
                        help="Exact serving platform; otherwise the selected serving profile's target_platform")
    parser.add_argument("--tessera-runtime-image", default=None,
                        help="Exact serving repository@sha256 digest, never a mutable tag")
    parser.add_argument("--tessera-execution-mode", default=None,
                        help="Explicit serving execution mode: eager or compiled")
    parser.add_argument("--tessera-residency", default=None,
                        help="Explicit serving residency: resident or streamed")


def serving_target_from_args(args, *, target_platform: str | None = None) -> ServingTarget | None:
    fields = ("platform", "runtime_image", "execution_mode", "residency")
    values = {field: getattr(args, "tessera_" + field, None) for field in fields}
    if all(value is None for value in values.values()):
        return None
    explicit_platform = values["platform"]
    if explicit_platform is not None and target_platform and explicit_platform != target_platform:
        raise ValueError(
            f"tessera platform conflict: --tessera-platform={explicit_platform!r} "
            f"but the selected serving profile declares {target_platform!r}")
    if explicit_platform is None:
        values["platform"] = target_platform
    for field, value in values.items():
        if value is None:
            raise ValueError(f"tessera serving target requires explicit {field}; "
                             f"supply --tessera-{field.replace('_', '-')}")
    return ServingTarget(**values)


def unit_structure_from_profile(qname: str, profile) -> str:
    """Classify a known checkpoint unit with the profile's declared grammar.

    Export first proves the unit exists in the source headers. This function
    does not make a missing source tensor or unknown profile into a dense one.
    """
    if profile is None or profile.structure_spec() is None:
        raise ValueError(f"{qname}: explicit Tessera scope needs a declared model profile")
    if profile.packed_expert_format_group(qname) is not None:
        return STRUCTURE_ROUTED_MOE
    for rule in (profile.per_expert_moe_regex(), profile.per_expert_mtp_regex()):
        if rule and re.fullmatch(rule.removeprefix("re:"), profile.to_vllm_internal_name(qname)):
            return STRUCTURE_ROUTED_MOE
    return STRUCTURE_DENSE


def _has_producer_topology(row: Mapping) -> bool:
    return (row.get("_packed_experts_module") is not None or row.get("num_experts") is not None
            or "router_path" in row or "expert_id" in row)


def unit_structure_from_stats(qname: str, row: Mapping, profile) -> str:
    """Use owned probe facts, never tensor shape or a model-wide MoE guess."""
    declared_structure = unit_structure_from_profile(qname, profile)
    if UNIT_STRUCTURE_KEY in row or UNIT_TOPOLOGY_SOURCE_KEY in row:
        stamped = row.get(UNIT_STRUCTURE_KEY)
        if row.get(UNIT_TOPOLOGY_SOURCE_KEY) != PROFILE_GRAMMAR_SOURCE \
                or stamped not in (STRUCTURE_DENSE, STRUCTURE_ROUTED_MOE):
            stamp = {key: row.get(key) for key in (UNIT_STRUCTURE_KEY, UNIT_TOPOLOGY_SOURCE_KEY)}
            raise ValueError(f"{qname}: unrecognised unit topology stamp {stamp!r}")
        if _has_producer_topology(row):
            raise ValueError(f"{qname}: row carries both producer topology and a "
                             "profile-grammar stamp; one source per unit")
        if stamped != declared_structure:
            raise ValueError(f"{qname}: profile-grammar stamp {stamped!r} differs from the live "
                             f"profile's {declared_structure!r}; re-stamp against this profile")
        return stamped
    packed_module = row.get("_packed_experts_module")
    count = row.get("num_experts")
    if packed_module is not None or count is not None:
        if not isinstance(packed_module, str) or not packed_module or isinstance(count, bool) \
                or not isinstance(count, int) or count <= 0:
            raise ValueError(f"{qname}: ambiguous packed expert topology; "
                             "need _packed_experts_module and positive num_experts")
        structure = STRUCTURE_ROUTED_MOE
    else:
        if "router_path" not in row or "expert_id" not in row:
            raise ValueError(f"{qname}: missing per-unit router_path/expert_id topology")
        router, expert = row["router_path"], row["expert_id"]
        if router is None and expert is None:
            structure = STRUCTURE_DENSE
        elif isinstance(router, str) and router and expert is not None \
                and not isinstance(expert, bool) and str(expert).isdigit():
            structure = STRUCTURE_ROUTED_MOE
        else:
            raise ValueError(f"{qname}: conflicting router_path/expert_id topology")
    if declared_structure == STRUCTURE_ROUTED_MOE and structure != STRUCTURE_ROUTED_MOE:
        raise ValueError(f"{qname}: probe topology conflicts with the profile's routed expert declaration")
    return structure


def context_by_unit_from_stats(target: ServingTarget | None, stats: Mapping[str, Mapping], profile
                               ) -> dict[str, ServingContext] | None:
    if target is None:
        return None
    return {name: target.context(unit_structure_from_stats(name, row, profile))
            for name, row in stats.items()}


def restamp_unit_topology(payload: Mapping, profile, *, input_sha256: str | None = None
                          ) -> tuple[dict, dict]:
    """Stamp every row that lacks producer topology from the profile grammar.

    For a cost table built before its producer wrote per-unit topology (the
    AURA payload before PQ #1278). A row whose producer recorded topology is
    left exactly as it is. Every other row gains ``unit_structure`` from
    :func:`unit_structure_from_profile` and ``unit_topology_source`` naming
    that source; no probe fact (router, expert id, packed module, expert count)
    is written, because none was observed. The payload's provenance records
    the counts per source and per structure. The input mapping is not
    modified: rows, the stats mapping and the provenance mapping are copied,
    and every other value is shared with the input.
    """
    stats = payload.get("stats")
    if not isinstance(stats, Mapping) or not stats:
        raise ValueError("unit topology restamp needs a non-empty stats mapping")
    new_stats, sources, structures = {}, {"producer": 0, PROFILE_GRAMMAR_SOURCE: 0}, {}
    for name, row in stats.items():
        if _has_producer_topology(row):
            structure = unit_structure_from_stats(name, row, profile)
            new_stats[name] = row
            sources["producer"] += 1
        else:
            if UNIT_STRUCTURE_KEY in row or UNIT_TOPOLOGY_SOURCE_KEY in row:
                raise ValueError(f"{name}: already stamped; restamp its unstamped source table")
            structure = unit_structure_from_profile(name, profile)
            new_stats[name] = {**row, UNIT_STRUCTURE_KEY: structure,
                               UNIT_TOPOLOGY_SOURCE_KEY: PROFILE_GRAMMAR_SOURCE}
            sources[PROFILE_GRAMMAR_SOURCE] += 1
        structures[structure] = structures.get(structure, 0) + 1
    summary = {"schema": RESTAMP_SCHEMA, "profile": getattr(profile, "name", type(profile).__name__),
               "sources": sources, "structures": dict(sorted(structures.items())),
               **({"input_sha256": input_sha256} if input_sha256 is not None else {})}
    result = dict(payload)
    provenance = dict(payload.get("provenance") or {})
    if "unit_topology_restamp" in provenance:
        raise ValueError("table already carries a unit topology restamp")
    provenance["unit_topology_restamp"] = summary
    result["stats"], result["provenance"] = new_stats, provenance
    return result, summary


def serving_scope_tp_degree(scope: Mapping) -> int:
    """Resolve the serving world. Legacy scopes without a degree mean TP1."""
    tp_degree = scope.get("tp_degree", 1)
    if type(tp_degree) is not int or tp_degree < 1:
        raise ValueError("Tessera serving scope requires a positive integer TP degree")
    return tp_degree


def reconcile_explicit_tp(*metadata: Mapping, requested: int | None = None) -> int | None:
    """Check explicit degrees before the caller applies its legacy default."""
    degrees = set()
    if requested is not None:
        degrees.add(serving_scope_tp_degree({"tp_degree": requested}))
    for block in metadata:
        scope = block.get("tessera_serving_scope", {})
        if not isinstance(scope, Mapping):
            raise ValueError("tessera_serving_scope must be an object")
        target = scope.get("target")
        units = scope.get("by_unit")
        if ((isinstance(target, Mapping) and "tp_degree" in target)
                or (isinstance(units, Mapping)
                    and any(isinstance(unit, Mapping) and "tp_degree" in unit for unit in units.values()))):
            raise ValueError("unsupported TP degree inside tessera_serving_scope target or unit context")
        degrees.update(serving_scope_tp_degree(part) for part in (block, scope) if "tp_degree" in part)
    if len(degrees) > 1:
        raise ValueError(f"conflicting Tessera TP degrees: {sorted(degrees)}")
    return next(iter(degrees), None)


def recipe_serving_metadata(payload: Mapping, *, base: Mapping | None = None, where: str = "recipe") -> dict:
    """Read serving fields from a recipe or envelope and reconcile an optional base recipe."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"{where}: expected a recipe object")
    validate_assignment_metadata_location(payload, where)
    reserved = payload.get(LAYER_CONFIG_META_KEY, {})
    if not isinstance(reserved, Mapping):
        raise ValueError(f"{where}: reserved metadata must be an object")
    for parent in ("assignment", "provenance", "meta", LAYER_CONFIG_META_KEY):
        block = reserved.get(LAYER_CONFIG_META_KEY) if parent == LAYER_CONFIG_META_KEY else payload.get(parent)
        while isinstance(block, Mapping):
            fields = RECIPE_SERVING_FIELDS & block.keys()
            if parent == "assignment":
                fields |= RECIPE_LANE_METADATA_FIELDS & block.keys()
                prefixes = layer_config_meta_prefixes()
                fields.update(key for key in block if isinstance(key, str) and key.startswith(prefixes))
            if fields:
                raise ValueError(f"{where}: unsupported TP degree or serving metadata in {parent}: {sorted(fields)}")
            block = block.get(LAYER_CONFIG_META_KEY)
    metadata = (payload, reserved, base or {})
    degree = reconcile_explicit_tp(*metadata)
    resolved = {}
    for key in ("export_container", "tessera_serving_scope"):
        for index, block in enumerate(metadata):
            if key not in block:
                continue
            value = block[key]
            if key == "tessera_serving_scope":
                value = {name: val for name, val in value.items() if name != "tp_degree"}
            if resolved.setdefault(key, value) != value:
                sources = "with the base assignment" if index == 2 else "between top-level and reserved metadata"
                raise ValueError(f"{where}: {key} conflicts {sources}")
    scope = resolved.get("tessera_serving_scope")
    if degree is not None and scope is None:
        raise ValueError(f"{where}: explicit TP degree requires tessera_serving_scope")
    _check_recipe_container(resolved, where=where)
    if scope is not None:
        if set(scope) != {"target", "by_unit"} or not all(isinstance(v, Mapping) for v in scope.values()):
            raise ValueError(f"{where}: tessera_serving_scope requires target and by_unit objects")
        try:
            ServingTarget(**scope["target"])
        except TypeError as exc:
            raise ValueError(f"{where}: invalid tessera_serving_scope target: {exc}") from exc
        if degree is not None:
            scope["tp_degree"] = degree
    return resolved


def _check_recipe_container(metadata: Mapping, *, where: str) -> None:
    if "tessera_serving_scope" in metadata and metadata.get("export_container", "tessera") != "tessera":
        raise ValueError(f"{where}: export_container conflicts with tessera_serving_scope")


def cost_input_tp_degree(payload: Mapping, *, requested: int | None = None) -> int:
    """Cost tables declare TP in provenance. The allocator CLI may also declare it."""
    sources = (payload, payload.get("meta"), payload.get("__prismaquant__"))
    if any(isinstance(block, Mapping) and RECIPE_SERVING_FIELDS & block.keys()
           for block in sources):
        raise ValueError("unsupported cost input TP degree or scope outside provenance")
    provenance = payload.get("provenance") or {}
    if not isinstance(provenance, Mapping):
        raise ValueError("cost input provenance must be an object")
    _check_recipe_container(provenance, where="cost input provenance")
    return reconcile_explicit_tp(provenance, requested=requested) or 1


def require_unit_serving_context(recorded, expected: ServingContext, *, unit: str, fmt: str) -> None:
    """Check that the recorded context agrees with the target and assigned format."""
    from .activation_operators import resolve_activation_contract, weight_format

    if not isinstance(recorded, Mapping):
        raise ValueError(f"{unit}: allocation is missing per-unit serving context")
    context = ServingContext(**recorded)
    operator = resolve_activation_contract(weight_format(fmt).rsplit("_R", 1)[0], expected.activation_contract)
    if (context.activation_contract not in (None, operator)
            or replace(context, activation_contract=expected.activation_contract) != expected):
        raise ValueError(
            f"{unit}: allocation context disagrees with the export target or source "
            f"structure: recorded={context.as_dict()}, expected={expected.as_dict()}")


def scope_provenance(target: ServingTarget | None,
                     contexts: Mapping[str, ServingContext] | None, *, tp_degree: int = 1) -> dict:
    if target is None:
        return {}
    return {"target": target.as_dict(),
            **({"tp_degree": tp_degree} if tp_degree != 1 else {}),
            "by_unit": {name: context.as_dict() for name, context in sorted((contexts or {}).items())}}
