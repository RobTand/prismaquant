"""Precision families available to each PACT platform tier."""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class PlatformTier:
    name: str
    label: str
    allowed_families: frozenset[str]
    family_count: int
    hardware_targets: tuple[str, ...]
    description: str


_BF, _FP8, _FP4 = "PQ_BF16", "PQ_FP8", "PQ_FP4"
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


def resolve_platform_tier(platform_or_tier: str) -> str:
    if isinstance(platform_or_tier, str):
        key = platform_or_tier.strip().lower()
        if key in _TARGETS:
            return _TARGETS[key]
    raise ValueError(f"unknown platform tier {platform_or_tier!r}")


def platform_memory_topology(target) -> bool | None:
    """True for a unified memory device, False for a discrete GPU, None for an edition or an unknown name."""
    if isinstance(target, str):
        key = target.strip().lower()
        key = _DEVICES.get(key, key)
        return True if key in _UMA else False if key in _DISCRETE else None
    # An explicit local worker device is the only reason to query this machine.
    if target is not None and type(target).__module__ == "torch":
        import torch
        from .memory_management import capability
        if isinstance(target, torch.device):
            return capability(target).unified
    return None


def is_unified_memory_platform(target) -> bool:
    return platform_memory_topology(target) is True


_TARGET_KEYS = ("platform_tier", "target_platform", "platform")


def resolve_unified_memory(docs, *targets) -> bool | None:
    """The deployment memory topology of campaign documents, checked against every target that they name.

    Without a declaration, a concrete unified memory target gives True and any other target gives None.
    Measurement hardware (a Stage 2 census on a Spark) is not a deployment target and is not read here."""
    docs = tuple(docs)
    targets = (*targets, *(doc.get(key) for doc in docs for key in _TARGET_KEYS))
    values = [doc["unified_memory"] for doc in docs if "unified_memory" in doc]
    if any(type(v) is not bool for v in values) or len(set(values)) > 1:
        raise ValueError("unified_memory must be one boolean in every campaign document")
    known = {platform_memory_topology(t) for t in targets} - {None}
    if len(known) > 1:
        raise ValueError("deployment targets disagree on unified_memory")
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


def tier_admits_family(tier: str, family: str) -> bool:
    from .activation_operators import FAMILY_ALIASES, validate_pact_rate

    allowed = platform_tier(tier).allowed_families
    if not isinstance(family, str) or family.upper() not in FAMILY_ALIASES:
        raise ValueError(f"unknown precision family {family!r}")
    canonical = FAMILY_ALIASES[family.upper()]
    validate_pact_rate(canonical, None)
    return canonical in allowed


def __getattr__(name):
    """Keep the tier table standalone until a caller asks for the format parser."""
    if name in ("format_operator", "format_family"):
        from . import activation_operators
        return getattr(activation_operators, name)
    raise AttributeError(name)


def device_platform(target: str) -> str | None:
    """Edition names and offline Apple selections make no vLLM device claim."""
    key = target.strip().lower()
    if key in PLATFORM_TIERS or key in ("apple-silicon", "m1", "m2", "m3", "m4", "m5"):
        return None
    return _DEVICES.get(key, key)


def _mx_admitted(tier, family, fmt):
    from .activation_operators import FP8_MX_SCALE_GROUP_KS, PACT_OPTION

    if family == _FP8 and resolve_platform_tier(tier) == "fp8" and "_S" in fmt:
        k = PACT_OPTION.fullmatch(fmt)[3]
        return k is None or int(k) in FP8_MX_SCALE_GROUP_KS
    return True


def _tier_operator_device(target, supported_operators):
    device = device_platform(target)
    if device is not None and not isinstance(supported_operators, Mapping):
        raise ValueError(f"{device} requires a caller-supplied supported_operators mapping")
    return device


def operator_problem(device, fmt, supported_operators=None):
    from .activation_operators import format_operator

    target = device.strip().lower()
    device = _tier_operator_device(target, supported_operators)
    if problem := host_lookup_problem(target, fmt):
        return problem
    family, operator = format_operator(fmt)
    if target in _TARGETS and not _mx_admitted(target, family, fmt):
        return f"{target} excludes the MX scale group in {fmt}"
    if device is None:
        return None
    supported = supported_operators.get((family, operator), ())
    if device in supported:
        return None
    return f"{device} lacks verified support for {family} {operator} (requires {', '.join(supported) or 'a qualified device'})"


def tier_admits_format(tier: str, format_name: str, supported_operators=None) -> bool:
    from .activation_operators import format_family

    return (operator_problem(tier, format_name, supported_operators) is None
            and tier_admits_family(tier, format_family(format_name)))


def allowed_formats_for_tier(tier: str, formats: Iterable[str], supported_operators=None) -> tuple[str, ...]:
    resolve_platform_tier(tier)
    _tier_operator_device(tier, supported_operators)
    return tuple(dict.fromkeys(fmt for fmt in formats if tier_admits_format(tier, fmt, supported_operators)))


def tier_metadata(platform_or_tier: str) -> dict[str, object]:
    tier = platform_tier(platform_or_tier)
    return dict(tier=tier.name, label=tier.label, family_count=tier.family_count,
                allowed_families=sorted(tier.allowed_families), hardware_targets=list(tier.hardware_targets),
                description=tier.description)
