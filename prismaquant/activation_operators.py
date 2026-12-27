"""Activation operator metadata and pricing keys."""
import re

LUT_SCALE_GROUP_K = (16, 32, 64, 128, 256)
MX_SCALE_GROUP_KS = (32, 64, 128, 256)
FP8_MX_SCALE_GROUP_KS = (128, 256)
_SCALE_GROUPS = {"PQ_FP4": LUT_SCALE_GROUP_K, "PQ_FP8": MX_SCALE_GROUP_KS}

HOST_BF16_FORMAT = "BF16_HOST"
RAW_EMBEDDING_FORMATS = ("BF16", HOST_BF16_FORMAT)

BF16_ACTIVATION_CONTRACT = "bf16_unquantized"
NVFP4_T2 = "e2m1_group16_ue4m3_dynamic_t2"
FP8_T2 = "e4m3_per_row_unfloored_t2"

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
    }


FAMILY_ACTIVATIONS = {
    "PQ_FP4": ("e2m1_group16_ue4m3_static", NVFP4_T2),
    "PQ_FP8": ("fp8_per_token_dynamic", FP8_T2),
    "PQ_BF16": (BF16_ACTIVATION_CONTRACT,),
}
FAMILY_ACTIVATIONS["PQ_FP4_K1"] = FAMILY_ACTIVATIONS["PQ_FP4"][:1]
_GRID_FAMILIES = dict(zip(("E2M1x2", "E4M3", "BF16", "E2M1"), FAMILY_ACTIVATIONS))


# Offline PACT search intervals in units of 1/256 bit. These give no device qualification.
_PACT_RATE_BOUNDS = {
    "PQ_BF16": (256, 3584), "PQ_FP8": (256, 2048),
    "PQ_FP4": (128, 1024), "PQ_INT8": (256, 2048),
}


def validate_pact_rate(family: str, rate: int | None) -> None:
    """Check the offline rate interval for a format family."""
    if family not in _PACT_RATE_BOUNDS:
        raise ValueError(f"unknown precision family {family!r}")
    low, high = _PACT_RATE_BOUNDS[family]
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
    return operator != BF16_ACTIVATION_CONTRACT and ACTIVATION_OPERATORS[operator]["requires_input_global_scale"]


def require_full_activation_k(target: str, operator: str, k_sharded: bool) -> None:
    if operator == BF16_ACTIVATION_CONTRACT:
        return  # no activation is quantized, so no K cut needs a collective
    if k_sharded and ACTIVATION_OPERATORS[operator]["scale_scope"] == "per_term_per_row_full_logical_k":
        raise ValueError(f"{target}: {operator} requires a full-logical-K TP collective "
                         "for K-sharded input. This collective is not implemented.")


def weight_format(name: str) -> str:
    """Return the recipe and rate key for the weight render."""
    return name.partition("@")[0] if name.startswith("PQ_") else name


def candidate_activation(name: str) -> str | None:
    return name.partition("@")[2] if name.startswith("PQ_") and "@" in name else None


def family_default_scale_group_k(family, lut_default=16):
    return lut_default if family == "PQ_FP4" else None


def candidate_scale_group_k(name: str) -> int | None:
    """Read the weight scale group. Activation groups are independent."""
    base = weight_format(name)
    if "_S" not in base or (not base.startswith(("PQ_", "INT8_")) and not re.search(r"_S[0-9]+$", base)):
        return None
    match = re.fullmatch(r"(PQ_\w+)_R[1-9][0-9]*_S([1-9][0-9]*)", base)
    if not match or int(match[2]) not in _SCALE_GROUPS.get(match[1], ()):
        raise ValueError(f"invalid scale_group_k suffix in {name!r}")
    return int(match[2])


FAMILY_ALIASES = {alias: family for family, aliases in (
    ("PQ_BF16", ("STOCK", "BF16", "PASSTHROUGH", "BF16_HOST")),
    ("PQ_FP8", ("FP8", "FP8_E4M3", "FP8_DYNAMIC", "E4M3")),
    ("PQ_FP4", ("NVFP4", "FP4", "E2M1X2")),
    ("PQ_FP4_K1", ("E2M1",)),
    ("PQ_INT8", ("INT8", "W8A8_INT8", "DP4A")),
) for alias in (family, *aliases)}
_SUFFIXES = {"PQ_BF16": (), "PQ_FP8": ("A8_DYN", "T2"), "PQ_FP4": ("A4_DYN", "T2")}
PACT_OPTION = re.compile(
    r"(PQ_(?:BF16|FP8|FP4(?:_K1)?|INT8))_(?:R([1-9][0-9]*)(?:_S([1-9][0-9]*))?|G(?:0|[1-9][0-9]*))"
    r"(?:(@|_ACT_|_)([a-zA-Z0-9_]+))?")


def format_operator(format_name: str) -> tuple[str, str | None]:
    """Keep the activation operator with the weight family, including legacy option names."""
    if isinstance(format_name, str):
        if format_name in FAMILY_ALIASES or format_name in ("stock", "E2M1x2"):
            family = FAMILY_ALIASES[format_name.upper()]
            return family, FAMILY_ACTIVATIONS.get(family, (None,))[0]
        match = PACT_OPTION.fullmatch(format_name)
        if match:
            family, rate, k, marker, suffix = match.groups()
            if k:
                candidate_scale_group_k(f"{family}_R{rate}_S{k}")
            validate_pact_rate(family, int(rate) if rate is not None else None)
            if marker is None:
                return family, FAMILY_ACTIVATIONS.get(family, (None,))[0]
            allowed = _SUFFIXES if marker == "_" else FAMILY_ACTIVATIONS
            if suffix in allowed.get(family, ()):
                return family, FAMILY_ACTIVATIONS[family][int(suffix == "T2")] if marker == "_" else suffix
    raise ValueError(f"unknown format {format_name!r}")


def format_family(format_name: str) -> str:
    return format_operator(format_name)[0]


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
    return f"{base}@{selected}" if selected in (FP8_T2, NVFP4_T2) else base


def nvfp4_static_scale_bytes(operator: str, *, experts: int | None = None) -> int:
    if not requires_input_global_scale(operator):
        return 0
    return 4 if experts is None else 12 * experts + 8


def routed_scale_class(family, k):
    """Only compatible FP8 candidates can share a routed stack."""
    if family == "PQ_FP8" and k is not None:
        return "mx"


def require_routed_scale_groups(groups, family=None):
    groups = tuple(groups)
    if family and any(k is not None and (type(k) is not int or k not in _SCALE_GROUPS.get(family, ())) for k in groups):
        raise ValueError(f"invalid scale_group_k for {family}")
    groups = set(groups)
    if None in groups and len(groups) > 1:
        raise ValueError("cannot mix CHANNEL and MX scale planes within one routed MoE stack")
    return groups


def validate_routed_formats(formats):
    if formats and formats[0].startswith("PQ_FP8_"):
        require_routed_scale_groups(map(candidate_scale_group_k, formats), "PQ_FP8")
