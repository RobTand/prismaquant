"""Precision families available to each PACT platform tier."""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
import re
from types import MappingProxyType

@dataclass(frozen=True)
class PlatformTier:
    name: str
    label: str
    allowed_families: frozenset[str]
    family_count: int
    hardware_targets: tuple[str, ...]
    description: str


_BF, _FP8, _FP4 = "TESSERA_BF16_K1", "TESSERA_E4M3_K1", "TESSERA_E2M1_K2"
_TIERS = (
    PlatformTier("a16", "W16A16", frozenset({_BF}), 1,
                 ("sm_80", "sm_86", "ampere", "gfx1100", "gfx1151", "rdna3", "rdna3.5", "apple-silicon", "m1", "m2", "m3", "m4"),
                 "BF16 weights and activations."),
    PlatformTier("fp8", "W8A8+W16A16", frozenset({_BF, _FP8}), 2,
                 ("sm_89", "ada", "sm_90", "hopper", "gfx1201", "rdna4", "gfx942", "cdna3", "m5"),
                 "FP8 and BF16 weights and activations."),
    PlatformTier("blackwell", "W4A4+W8A8+W16A16", frozenset({_BF, _FP8, _FP4}), 3,
                 ("sm_100", "sm_120", "sm_121", "blackwell", "gb10"),
                 "FP4, FP8, and BF16 weights and activations."),
)
PLATFORM_TIERS: Mapping[str, PlatformTier] = MappingProxyType({tier.name: tier for tier in _TIERS})
TIER_ORDER: tuple[str, ...] = tuple(PLATFORM_TIERS)
_TARGETS = {name: tier.name for tier in _TIERS for name in (tier.name, *tier.hardware_targets)}
_DEVICES = {"gb10": "sm_121", "ada": "sm_89", "hopper": "sm_90", "rdna4": "gfx1201",
            "rdna3": "gfx1100", "rdna3.5": "gfx1151", "cdna3": "gfx942"}
# On unified memory, GPU and host share one pool: a host copy frees 0 B. Editions name no memory topology.
_UMA = frozenset(("sm_121", "gb10", "gfx1151", "strix_halo", "strix-halo", "apple-silicon", "apple_silicon",
                  "m1", "m2", "m3", "m4", "m5", "metal", "mps"))
_DISCRETE = frozenset(("sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120", "ampere", "ada", "hopper",
                       "gfx1100", "gfx1201", "gfx942", "rdna3", "rdna4", "cdna3"))
_FAMILIES = {alias: family for family, aliases in (
    (_BF, ("STOCK", "BF16", "PASSTHROUGH", "BF16_HOST", "TESSERA_MCW1", "MCW1")), (_FP8, ("FP8", "FP8_E4M3", "FP8_DYNAMIC")),
    (_FP4, ("NVFP4", "FP4", "E2M1")), ("INT8", ("TESSERA_INT8_K1", "W8A8_INT8", "DP4A")),
) for alias in (family, *aliases)}
_SUFFIXES = {_BF: (), _FP8: ("A8_DYN", "T2"), _FP4: ("A4_DYN", "T2")}
_OPTION = re.compile(r"(TESSERA_[A-Z0-9]+_K[0-9]+)_(?:R([1-9][0-9]*)(?:_S([1-9][0-9]*))?|G(?:0|[1-9][0-9]*))"
                     r"(?:(@|_ACT_|_)([a-zA-Z0-9_]+))?")


def resolve_platform_tier(platform_or_tier: str) -> str:
    if isinstance(platform_or_tier, str):
        key = platform_or_tier.strip().lower()
        if key in _TARGETS:
            return _TARGETS[key]
    raise ValueError(f"unknown platform tier {platform_or_tier!r}")


def platform_memory_topology(target) -> bool | None:
    """True for a unified memory device, False for a discrete GPU, None for an edition or an unknown name."""
    key = _DEVICES.get(target.strip().lower(), target.strip().lower()) if isinstance(target, str) else None
    return True if key in _UMA else False if key in _DISCRETE else None


def is_unified_memory_platform(target) -> bool:
    """Tessera C10 attests a name that this table does not know."""
    known = platform_memory_topology(target)
    if known is not None or not isinstance(target, str) or target.strip().lower() in PLATFORM_TIERS:
        return known is True
    try:
        from tessera.resident_pricing import is_unified_memory_platform as attested
    except ImportError:
        return False
    return attested(target) is True


_TARGET_KEYS = ("platform_tier", "target_platform", "platform")


def resolve_unified_memory(docs, *targets) -> bool | None:
    """The deployment memory topology of campaign documents, checked against every target that they name.

    Without a declaration, a concrete unified memory target gives True and any other target gives None.
    Measurement hardware (a Stage 2 census on a Spark) is not a deployment target and is not read here."""
    targets = (*targets, *(doc.get(key) for doc in docs for key in _TARGET_KEYS))
    values = [doc["unified_memory"] for doc in docs if "unified_memory" in doc]
    if any(type(v) is not bool for v in values) or len(set(values)) > 1:
        raise ValueError("unified_memory must be one boolean in every campaign document")
    known = {True if is_unified_memory_platform(t) else platform_memory_topology(t) for t in targets} - {None}
    if values and known - {values[0]}:
        raise ValueError(f"unified_memory={values[0]} contradicts platform {[t for t in targets if t is not None]}")
    return values[0] if values else True if True in known else None


def host_lookup_problem(target, format_name):
    from .activation_operators import HOST_BF16_FORMAT

    if format_name == HOST_BF16_FORMAT and is_unified_memory_platform(target):
        return f"{target} has unified memory: {format_name} host offload frees 0 B of GPU memory"
    return None


def platform_tier(platform_or_tier: str) -> PlatformTier:
    return PLATFORM_TIERS[resolve_platform_tier(platform_or_tier)]


def tier_family_count(platform_or_tier: str) -> int:
    return platform_tier(platform_or_tier).family_count


def _canonical_family(family: str) -> str:
    if isinstance(family, str) and family.upper() in _FAMILIES:
        return _FAMILIES[family.upper()]
    raise ValueError(f"unknown precision family {family!r}")


def tier_admits_family(tier: str, family: str) -> bool:
    allowed = platform_tier(tier).allowed_families
    return _canonical_family(family) in allowed


def format_operator(format_name: str) -> tuple[str, str | None]:
    """Keep the activation operator with the weight family, including legacy option names."""
    from .activation_operators import (
        FAMILY_ACTIVATIONS, candidate_scale_group_k, is_mcw1_format, parse_mcw1_format, validate_pact_rate,
    )

    if is_mcw1_format(format_name):  # A weight-only BF16 lookup body; every tier gathers it (WIRE.md v1.4).
        parse_mcw1_format(format_name)
        return _BF, FAMILY_ACTIVATIONS[_BF][0]
    if isinstance(format_name, str):
        if format_name in _FAMILIES or format_name == "stock":
            family = _FAMILIES[format_name.upper()]
            return family, FAMILY_ACTIVATIONS.get(family, (None,))[0]
        match = _OPTION.fullmatch(format_name)
        if match:
            family, rate, k, marker, suffix = match.groups()
            if k:
                candidate_scale_group_k(f"{family}_R{rate}_S{k}")
            validate_pact_rate(family, int(rate) if rate is not None else None)
            if marker is None:
                return _FAMILIES[family], FAMILY_ACTIVATIONS.get(family, (None,))[0]
            allowed = _SUFFIXES if marker == "_" else FAMILY_ACTIVATIONS
            if suffix in allowed.get(family, ()):
                return family, FAMILY_ACTIVATIONS[family][int(suffix == "T2")] if marker == "_" else suffix
    raise ValueError(f"unknown format {format_name!r}")


def format_family(format_name: str) -> str:
    return format_operator(format_name)[0]


def device_platform(target: str) -> str | None:
    """Edition names and offline Apple selections make no vLLM device claim."""
    key = target.strip().lower()
    if key in PLATFORM_TIERS or key in ("apple-silicon", "m1", "m2", "m3", "m4", "m5"):
        return None
    return _DEVICES.get(key, key)


@lru_cache(maxsize=1)
def platform_contract():
    """Use the same bytes for the offline operator matrix and the selector's runtime pin."""
    import json
    from .tessera_contract_resource import contract_resource_path

    raw = contract_resource_path().read_bytes()
    platforms = json.loads(raw)["lane_eligibility"]["platforms"]
    supported = {}
    for device, row in sorted(platforms.items()):
        for family, operators in row["activation_contracts"].items():
            if row["executes"].get(family):
                for operator in operators:
                    supported.setdefault((family, operator), []).append(device)
    return raw, supported


def _mx_admitted(tier, family, fmt):
    from .activation_operators import FP8_MX_SCALE_GROUP_KS

    if family == _FP8 and resolve_platform_tier(tier) == "fp8" and "_S" in fmt:
        k = _OPTION.fullmatch(fmt)[3]
        return k is None or int(k) in FP8_MX_SCALE_GROUP_KS
    return True


def operator_problem(device, fmt):
    if problem := host_lookup_problem(device, fmt):
        return problem
    family, operator = format_operator(fmt)
    if device in _TARGETS and not _mx_admitted(device, family, fmt):
        return f"{device} excludes the MX scale group in {fmt}"
    supported = platform_contract()[1].get((family, operator), ())
    if device in supported:
        return None
    return f"{device} lacks verified support for {family} {operator} (requires {', '.join(supported) or 'a qualified device'})"


def tier_admits_format(tier: str, format_name: str) -> bool:
    family = format_family(format_name)
    if not tier_admits_family(tier, family) or not _mx_admitted(tier, family, format_name):
        return False
    if host_lookup_problem(tier, format_name):
        return False
    device = device_platform(tier)
    return device is None or operator_problem(device, format_name) is None


def allowed_formats_for_tier(tier: str, formats: Iterable[str]) -> tuple[str, ...]:
    resolve_platform_tier(tier)
    return tuple(dict.fromkeys(fmt for fmt in formats if tier_admits_format(tier, fmt)))


def tier_metadata(platform_or_tier: str) -> dict[str, object]:
    tier = platform_tier(platform_or_tier)
    return dict(tier=tier.name, label=tier.label, family_count=tier.family_count,
                allowed_families=sorted(tier.allowed_families), hardware_targets=list(tier.hardware_targets),
                description=tier.description)


_LAZY_PQX_EXPORTS = frozenset({
    "PQX_HARDWARE_PROFILES",
    "PqxHardwareProfile",
    "estimate_pqx_linear_ms",
    "pqx_candidate_menu",
    "pqx_dispatch_regime",
    "resolve_pqx_hardware_profile",
})


def __getattr__(name: str):
    if name in _LAZY_PQX_EXPORTS:
        from . import pqx_hardware_profiles
        return getattr(pqx_hardware_profiles, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
