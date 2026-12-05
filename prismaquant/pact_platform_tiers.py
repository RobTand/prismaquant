"""Precision families available to each PACT platform tier."""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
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
_FAMILIES = {alias: family for family, aliases in (
    (_BF, ("STOCK", "BF16", "PASSTHROUGH")), (_FP8, ("FP8", "FP8_E4M3", "FP8_DYNAMIC")),
    (_FP4, ("NVFP4", "FP4", "E2M1")), ("INT8", ("TESSERA_INT8_K1", "W8A8_INT8", "DP4A")),
) for alias in (family, *aliases)}
_ACTIVATIONS = {
    _BF: ("bf16_unquantized",),
    _FP8: ("fp8_per_token_dynamic", "e4m3_per_row_unfloored_t2"),
    _FP4: ("e2m1_group16_ue4m3_static", "e2m1_group16_ue4m3_dynamic_t2"),
}
_SUFFIXES = {_BF: (), _FP8: ("A8_DYN", "T2"), _FP4: ("A4_DYN", "T2")}
_RATE_BOUNDS = {_BF: (256, 3584), _FP8: (256, 2048), _FP4: (128, 1024), "TESSERA_INT8_K1": (256, 2048)}
_OPTION = re.compile(r"(TESSERA_[A-Z0-9]+_K[0-9]+)_(?:R([1-9][0-9]*)|G(?:0|[1-9][0-9]*))"
                     r"(?:(@|_ACT_|_)([a-zA-Z0-9_]+))?")


def resolve_platform_tier(platform_or_tier: str) -> str:
    if isinstance(platform_or_tier, str):
        key = platform_or_tier.strip().lower()
        if key in _TARGETS:
            return _TARGETS[key]
    raise ValueError(f"unknown platform tier {platform_or_tier!r}")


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


def format_family(format_name: str) -> str:
    """Map a fixed frame, family, rate, or group option to its precision family."""
    if isinstance(format_name, str):
        if format_name in _FAMILIES:
            return _FAMILIES[format_name]
        if format_name == "stock":
            return _BF
        match = _OPTION.fullmatch(format_name)
        if match:
            family, rate, marker, suffix = match.groups()
            if family not in _RATE_BOUNDS:
                raise ValueError(f"unknown precision family {family!r}")
            low, high = _RATE_BOUNDS[family]
            if rate is not None and not low <= int(rate) <= high:
                raise ValueError(f"{family} rate must be in [{low}, {high}]")
            if marker is None:
                return _FAMILIES[family]
            allowed = _SUFFIXES if marker == "_" else _ACTIVATIONS
            if suffix in allowed.get(family, ()):
                return family
    raise ValueError(f"unknown format {format_name!r}")


def tier_admits_format(tier: str, format_name: str) -> bool:
    return tier_admits_family(tier, format_family(format_name))


def allowed_formats_for_tier(tier: str, formats: Iterable[str]) -> tuple[str, ...]:
    tier = resolve_platform_tier(tier)
    return tuple(dict.fromkeys(fmt for fmt in formats if tier_admits_format(tier, fmt)))


def tier_metadata(platform_or_tier: str) -> dict[str, object]:
    tier = platform_tier(platform_or_tier)
    return dict(tier=tier.name, label=tier.label, family_count=tier.family_count,
                allowed_families=sorted(tier.allowed_families), hardware_targets=list(tier.hardware_targets),
                description=tier.description)
