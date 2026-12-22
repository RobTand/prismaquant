"""Activation operator metadata and pricing keys."""
from functools import lru_cache
import math
import re
from typing import NamedTuple

LUT_SCALE_GROUP_K = (16, 32, 64, 128, 256)
MX_SCALE_GROUP_KS = (32, 64, 128, 256)
FP8_MX_SCALE_GROUP_KS = (128, 256)
_SCALE_GROUPS = {"TESSERA_E2M1_K2": LUT_SCALE_GROUP_K, "TESSERA_E4M3_K1": MX_SCALE_GROUP_KS}

# A raw BF16 lookup in pinned host RAM (Tessera C10). Both PACT format leaves import this name from here.
HOST_BF16_FORMAT = "BF16_HOST"
RAW_EMBEDDING_FORMATS = ("BF16", HOST_BF16_FORMAT)

# The E8 row-gather body of an input embedding (Tessera WIRE.md v1.4, MCW1). Only a lookup table may use it (D6).
MCW1_FAMILY = "TESSERA_MCW1"
MCW1_TILE_WEIGHTS = 2048
MCW1_BLOCK_WEIGHTS = 8
MCW1_GUARD_BYTES = 16
MCW1_K_MAX = 8
_MCW1 = re.compile(r"TESSERA_MCW1_K([1-9][0-9]*)(?:_([1-9][0-9]*)_S([1-9][0-9]*))?_(?:R([1-9][0-9]*)|NC(?:_A([1-9][0-9]*))?)")


class Mcw1Spec(NamedTuple):
    """kind 1 masks carries and fits ``q256 / 256`` bits per weight. kind 0 has no carries; its row scale is
    ``a256 / 256`` times the row RMS (``_NC`` is 1.0, ``_NC_A<a256>`` any other step of 1/256).

    A uniform body has ``k_hot == k_cold`` and ``split_row == 0``. Rows below ``split_row`` use ``k_hot``."""
    kind: int
    k_hot: int
    k_cold: int
    split_row: int
    q256: int | None
    a256: int | None = None

    @property
    def target_bpw(self):
        return None if self.q256 is None else self.q256 / 256

    @property
    def alpha(self):
        return None if self.a256 is None else self.a256 / 256

    def rate(self):
        """The one rate field of a plan entry, a manifest module and Tessera's encoder."""
        return dict(target_bpw=self.target_bpw) if self.kind else dict(alpha=self.alpha)

    def bands(self):
        """The band arguments of Tessera D12 (``mcw1_wire._bands``): ``k`` alone, or the three 2-band fields."""
        return dict(k_hot=self.k_hot, k_cold=self.k_cold, split_row=self.split_row) if self.split_row else dict(k=self.k_hot)


def is_mcw1_format(name) -> bool:
    """True for each name in the MCW1 family. ``parse_mcw1_format`` refuses a malformed one."""
    return isinstance(name, str) and name.startswith(MCW1_FAMILY)


def parse_mcw1_format(name) -> Mcw1Spec:
    match = _MCW1.fullmatch(name) if isinstance(name, str) else None
    if match is None or match[5] == "256":  # alpha 1.0 is spelled _NC
        raise ValueError(f"invalid MCW1 format {name!r}")
    k_hot, k_cold, split, q256, a256 = match.groups()
    spec = Mcw1Spec(int(q256 is not None), int(k_hot), int(k_cold or k_hot), int(split or 0),
                    None if q256 is None else int(q256), None if q256 else int(a256 or 256))
    if not (1 <= spec.k_hot <= MCW1_K_MAX and 1 <= spec.k_cold <= MCW1_K_MAX) or (k_cold and spec.k_hot == spec.k_cold):
        raise ValueError(f"invalid MCW1 format {name!r}: k is in 1..{MCW1_K_MAX} and two bands differ")
    return spec


def format_mcw1_name(spec: Mcw1Spec) -> str:
    if any(type(v) is not int for v in spec[:4]) or any(v is not None and type(v) is not int for v in spec[4:]):
        raise ValueError(f"MCW1 fields are integers, not {spec!r}")
    k = f"K{spec.k_hot}" + (f"_{spec.k_cold}_S{spec.split_row}" if spec.split_row else "")
    rate = f"R{spec.q256}" if spec.kind else "NC" + (f"_A{spec.a256}" if spec.a256 != 256 else "")
    name = f"{MCW1_FAMILY}_{k}_{rate}"
    if parse_mcw1_format(name) != spec:
        raise ValueError(f"invalid MCW1 format fields {spec!r}")
    return name


def _steps_of_256(value, name):
    if type(value) is not float or not math.isfinite(value) or value <= 0 or (value * 256) % 1:
        raise ValueError(f"MCW1 {name} must be a positive float in steps of 1/256, not {value!r}")
    return int(value * 256)


def mcw1_fields_format(*, kind, k_hot, k_cold, split_row, target_bpw=None, alpha=None) -> str:
    """The canonical format of explicit fields: kind 1 states target_bpw only, kind 0 states alpha only."""
    if (target_bpw is None) == (kind == 1) or (alpha is None) == (kind == 0):
        raise ValueError("an MCW1 kind 1 body states target_bpw and a kind 0 body states alpha, never both")
    rate = _steps_of_256(target_bpw, "target_bpw") if kind == 1 else None
    return format_mcw1_name(Mcw1Spec(kind, k_hot, k_cold, split_row, rate,
                                     None if kind == 1 else _steps_of_256(alpha, "alpha")))


def mcw1_plan_entry(name) -> dict:
    """The serving_plan.v1 entry: no grid, q256, passthrough or placement."""
    spec = parse_mcw1_format(name)
    k = dict(k_hot=spec.k_hot, k_cold=spec.k_cold, split_row=spec.split_row) if spec.split_row else dict(k=spec.k_hot)
    return dict(body="MCW1", kind=spec.kind, **k, **spec.rate(), tp_axis="column")


def mcw1_recipe_format(recipe) -> str:
    """The format of a C11 cached-unit recipe: body MCW1 with its band fields and one rate field."""
    if recipe.get("body") != "MCW1":
        raise ValueError(f"invalid MCW1 recipe {recipe!r}")
    return mcw1_fields_format(**{k: recipe.get(k) for k in ("kind", "k_hot", "k_cold", "split_row", "target_bpw", "alpha")})


def mcw1_entry_format(entry) -> str:
    """The MCW1 format of a plan entry that is exactly its ``mcw1_plan_entry``."""
    k = entry.get("k")
    name = mcw1_fields_format(kind=entry.get("kind"), k_hot=entry.get("k_hot", k), k_cold=entry.get("k_cold", k),
                              split_row=entry.get("split_row", 0), target_bpw=entry.get("target_bpw"),
                              alpha=entry.get("alpha"))
    if mcw1_plan_entry(name) != entry:
        raise ValueError(f"invalid MCW1 plan entry {entry!r}")
    return name


def has_variable_resident_bytes(name) -> bool:
    """Only the encoder knows the carry bytes of a kind 1 body."""
    return is_mcw1_format(name) and parse_mcw1_format(name).kind == 1

NVFP4_T2 = "e2m1_group16_ue4m3_dynamic_t2"
FP8_T2 = "e4m3_per_row_unfloored_t2"

TESSERA_QUANT_METHODS = ("tessera", "tessera_activation_v1")
ACTIVATION_OPERATORS = {}
for _name, _grouped, _terms, _row_scale, _scope in (
    ("e2m1_group16_ue4m3_static", True, 1, "fp32_static_per_module", "static_per_module"),
    ("fp8_per_token_dynamic", False, 1, "fp32_floored_dequant_multiplier", "per_row_rank_local_k"),
    (NVFP4_T2, True, 2, "fp32_quant_multiplier", "per_term_per_row_full_logical_k"),
    (FP8_T2, False, 2, "fp32_unfloored_dequant_multiplier", "per_term_per_row_full_logical_k"),
):
    ACTIVATION_OPERATORS[_name] = {
        "grid": "E2M1" if _grouped else "E4M3FN",
        "group_size": 16 if _grouped else None,
        "block_scale_dtype": "UE4M3" if _grouped else None,
        "row_scale": _row_scale,
        "scale_scope": _scope,
        "residual_dtype": "float32" if _terms == 2 else None,
        "num_terms": _terms,
        "term_policy": "all_active_rows",
        "requires_input_global_scale": _grouped and _terms == 1,
        "required_quant_method": TESSERA_QUANT_METHODS[_terms - 1],
    }


FAMILY_ACTIVATIONS = {
    "TESSERA_E2M1_K2": ("e2m1_group16_ue4m3_static", NVFP4_T2),
    "TESSERA_E4M3_K1": ("fp8_per_token_dynamic", FP8_T2),
    "TESSERA_BF16_K1": ("bf16_unquantized",),
}
FAMILY_ACTIVATIONS["TESSERA_E2M1_K1"] = FAMILY_ACTIVATIONS["TESSERA_E2M1_K2"][:1]
_GRID_FAMILIES = dict(zip(("E2M1x2", "E4M3", "BF16", "E2M1"), FAMILY_ACTIVATIONS))
@lru_cache(maxsize=1)
def _pact_rate_bounds():
    import json
    from importlib.resources import files

    formats = json.loads(files("tessera").joinpath("serving", "runtime_contract.json").read_bytes())["formats"]
    return {row["family"]: tuple(row["allowable_rungs"]["range_q256"])
            for row in formats if row.get("allowable_rungs")} | {"TESSERA_INT8_K1": (256, 2048)}


def validate_pact_rate(family: str, rate: int | None) -> None:
    """Check the published PACT tier interval for a format family."""
    bounds = _pact_rate_bounds()
    if family not in bounds:
        raise ValueError(f"unknown precision family {family!r}")
    low, high = bounds[family]
    if rate is not None and not low <= rate <= high:
        raise ValueError(f"{family} rate must be in [{low}, {high}]")


def resolve_activation_contract(family: str, operator: str | None = None) -> str:
    compatible = FAMILY_ACTIVATIONS[family]
    if operator is None:
        return compatible[0]
    if operator not in compatible:
        raise ValueError(f"activation_contract {operator!r} is invalid for {family}; expected {compatible}")
    return operator


def grid_family(grid: str) -> str:
    return _GRID_FAMILIES[grid]


def grid_activation_contract(grid: str, operator: str | None = None) -> str:
    return resolve_activation_contract(grid_family(grid), operator)


def requires_input_global_scale(operator: str) -> bool:
    return operator != "bf16_unquantized" and ACTIVATION_OPERATORS[operator]["requires_input_global_scale"]


def activation_quant_method(operator: str) -> str:
    if operator == "bf16_unquantized":
        return TESSERA_QUANT_METHODS[0]
    return ACTIVATION_OPERATORS[operator]["required_quant_method"]


def weight_format(name: str) -> str:
    """Return the recipe and rate key for the weight render."""
    return name.partition("@")[0] if name.startswith("TESSERA_") else name


def candidate_activation(name: str) -> str | None:
    return name.partition("@")[2] if name.startswith("TESSERA_") and "@" in name else None


def family_default_scale_group_k(family, lut_default=16):
    return lut_default if family == "TESSERA_E2M1_K2" else None


def candidate_scale_group_k(name: str) -> int | None:
    """Read the weight scale group. Activation groups are independent."""
    base = weight_format(name)
    if "_S" not in base or is_mcw1_format(base) or (not base.startswith(("TESSERA_", "INT8_"))
                                                     and not re.search(r"_S[0-9]+$", base)):
        return None
    match = re.fullmatch(r"(TESSERA_\w+)_R[1-9][0-9]*_S([1-9][0-9]*)", base)
    if not match or int(match[2]) not in _SCALE_GROUPS.get(match[1], ()):
        raise ValueError(f"invalid scale_group_k suffix in {name!r}")
    return int(match[2])


def base_rate_format(name: str) -> str:
    base = weight_format(name)
    return base if candidate_scale_group_k(base) is None else base.rsplit("_S", 1)[0]


def candidate_format(name: str, operator: str | None = None, *, scale_group_k: int | None = None) -> str:
    base = weight_format(name)
    k = candidate_scale_group_k(base)
    if scale_group_k is not None:
        if type(scale_group_k) is not int or k not in (None, scale_group_k):
            raise ValueError(f"{name}: conflicting scale_group_k {scale_group_k!r}")
        if k is None:
            base = f"{base}_S{scale_group_k}"
            candidate_scale_group_k(base)
    encoded = candidate_activation(name)
    if encoded is not None and operator is not None and operator != encoded:
        raise ValueError(f"{name}: conflicting activation_contract {operator!r}")
    operator = encoded if encoded is not None else operator
    if operator is None:
        return base
    selected = resolve_activation_contract(base_rate_format(base).rsplit("_R", 1)[0], operator)
    return base if activation_quant_method(selected) == TESSERA_QUANT_METHODS[0] else f"{base}@{selected}"


def checkpoint_method(operators) -> str:
    legacy, activation = TESSERA_QUANT_METHODS
    return activation if any(activation_quant_method(op) == activation for op in operators) else legacy


def nvfp4_static_scale_bytes(operator: str, *, experts: int | None = None) -> int:
    if not requires_input_global_scale(operator):
        return 0
    return 4 if experts is None else 12 * experts + 8


@lru_cache(maxsize=1)
def _tessera_e2m1_multiclass_capable() -> bool:
    """Inspect Tessera's producer source without importing torch or tessera.serving."""
    import ast
    from importlib.resources import files

    src = files("tessera").joinpath("export_serving.py").read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name == "_e2m1_stack_resident_bytes":
            return any(arg.arg == "expert_classes" for arg in (*node.args.args, *node.args.kwonlyargs))
    return False


def e2m1_multiclass_supported() -> bool:
    """True iff the installed Tessera package admits multi-class CUDA E2M1 routed stacks (#2736)."""
    return _tessera_e2m1_multiclass_capable()


@lru_cache(maxsize=1)
def e2m1_per_class_scale_group_k_supported() -> bool:
    """Check the producer API without loading the serving stack."""
    import ast
    from importlib.resources import files

    src = files("tessera").joinpath("expert_classes.py").read_text(encoding="utf-8")
    return any(isinstance(node, ast.FunctionDef) and node.name == "build_expert_metadata"
               and any(arg.arg == "scale_group_k" for arg in (*node.args.args, *node.args.kwonlyargs))
               for node in ast.parse(src).body)


def routed_scale_class(family, k):
    """Only compatible FP8 candidates can share a routed stack."""
    if family == "TESSERA_E4M3_K1" and k is not None:
        return "mx" if e2m1_per_class_scale_group_k_supported() else k


def require_routed_scale_groups(groups, family=None):
    groups = tuple(groups)
    if family and any(k is not None and (type(k) is not int or k not in _SCALE_GROUPS.get(family, ())) for k in groups):
        raise ValueError(f"invalid scale_group_k for {family}")
    groups = set(groups)
    if None in groups and len(groups) > 1:
        raise ValueError("cannot mix CHANNEL and MX scale planes within one routed MoE stack")
    if len(groups) > 1 and not e2m1_per_class_scale_group_k_supported():
        raise ValueError("Tessera does not support mixed scale_group_k within one routed stack")
    return groups


def validate_routed_formats(formats):
    if formats and formats[0].startswith("TESSERA_E4M3_K1_"):
        require_routed_scale_groups(map(candidate_scale_group_k, formats), "TESSERA_E4M3_K1")


def routed_expert_metadata(rates, groups, *, family=None, declared=False, **kwargs):
    """Keep CHANNEL metadata unchanged. Bind explicit groups when the producer accepts them."""
    from tessera.expert_classes import build_expert_metadata

    values = require_routed_scale_groups((k for rows in groups.values() for row in rows for k in row), family)
    if any(g != u for g, u in groups["w13"]):
        raise ValueError("gate and up must share one scale_group_k")
    declared = declared or family == "TESSERA_E4M3_K1"
    if None not in values and (len(values) > 1 or (declared and e2m1_per_class_scale_group_k_supported())):
        kwargs["scale_group_k"] = groups
    return build_expert_metadata(rates, **kwargs)
