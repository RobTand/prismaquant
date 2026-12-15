"""Recipe and cost-input serving metadata validation shared across core and lanes."""
from __future__ import annotations

from typing import Mapping

from .lane_declarations import layer_config_meta_prefixes
from .lane_eligibility import ServingContext, STRUCTURE_DENSE
from .schemas import (
    LAYER_CONFIG_META_KEY,
    RECIPE_LANE_METADATA_FIELDS,
    RECIPE_SERVING_FIELDS,
    validate_assignment_metadata_location,
)


def serving_scope_tp_degree(scope: Mapping) -> int:
    """Resolve the serving world. Legacy scopes without a degree mean TP1."""
    tp_degree = scope.get("tp_degree", 1)
    if type(tp_degree) is not int or tp_degree < 1:
        raise ValueError("Tessera serving scope requires a positive integer TP degree")
    return tp_degree


def serving_scope_world(scope: Mapping) -> int:
    """Resolve the served rank count: the TP degree, or ``world_size`` when an expert parallel scope names it."""
    tp_degree = serving_scope_tp_degree(scope)
    if not {"ep_degree", "world_size"} & scope.keys():
        return tp_degree
    ep, world = scope.get("ep_degree"), scope.get("world_size")
    if type(ep) is not int or ep < 1 or type(world) is not int or world != tp_degree * ep:
        raise ValueError("Tessera serving scope requires integer ep_degree >= 1 and world_size = tp_degree x ep_degree")
    return world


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


def _check_recipe_container(metadata: Mapping, *, where: str) -> None:
    if "tessera_serving_scope" in metadata and metadata.get("export_container", "tessera") != "tessera":
        raise ValueError(f"{where}: export_container conflicts with tessera_serving_scope")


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
        if (set(scope) - {"ep_degree", "world_size"} != {"target", "by_unit"}
                or not all(isinstance(scope[k], Mapping) for k in ("target", "by_unit"))):
            raise ValueError(f"{where}: tessera_serving_scope requires target and by_unit objects")
        target = scope["target"]
        required_target = {"platform", "runtime_image", "execution_mode", "residency"}
        if not (required_target <= set(target) <= (required_target | {"graph_mode"})):
            raise ValueError(f"{where}: invalid tessera_serving_scope target fields: {sorted(target)}")
        try:
            ServingContext(structure=STRUCTURE_DENSE, **target)
        except TypeError as exc:
            raise ValueError(f"{where}: invalid tessera_serving_scope target: {exc}") from exc
        if degree is not None:
            scope["tp_degree"] = degree
        serving_scope_world(scope)
    return resolved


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
