"""Resolve GLM ownership for the plugins in the installed lane declarations."""
import json
from functools import lru_cache
from importlib import import_module
from pathlib import Path

from .lane_declarations import declared_lane_specs, sole_lane_provider


_PROVIDERS = Path(__file__).resolve().parent / "lane_specs/glm_fused_ownership"


@lru_cache(maxsize=1)
def _ownership_modules():
    modules = {}
    for path in sorted(_PROVIDERS.glob("*.json")):
        try:
            declaration = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name} contains invalid provider JSON") from exc
        module = declaration.get("provider") if isinstance(declaration, dict) else None
        if not isinstance(module, str) or not module.strip():
            raise ValueError(f"{path.name} must declare a nonempty 'provider' module name")
        modules[path.stem] = module
    return modules


def glm_fused_ownership_provider():
    modules = _ownership_modules()
    found = [(spec.id, modules[spec.plugin]) for spec in declared_lane_specs() if spec.plugin in modules]
    owner = sole_lane_provider("glm_fused_sibling_group", found)
    if owner is None:
        raise LookupError("No declared lane provides GLM fused ownership")
    lane, module = owner
    provider = import_module(module)
    for hook in ("glm_fused_sibling_group", "glm_fused_sibling_leaf_mapping"):
        if not callable(getattr(provider, hook, None)):
            raise LookupError(f"lane {lane!r} declares {module!r} for GLM ownership but it lacks {hook!r}")
    return provider
