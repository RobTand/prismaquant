"""Platform and role identities for the PACT checkpoint catalog."""

from functools import lru_cache
import re

from .activation_operators import candidate_format, grid_weight_family, resolve_activation_contract
from .digests import DIRECT_ASCII_STRICT as codec


EDITIONS = ("a16", "fp8", "blackwell")
_TARGETS = {
    "a16": "sm_80 sm_86 ampere gfx1100 gfx1151 rdna3 rdna3.5 apple-silicon m1 m2 m3 m4",
    "fp8": "sm_89 ada sm_90 hopper gfx1201 rdna4 gfx942 cdna3 m5",
    "blackwell": "sm_100 sm_120 sm_121 gb10",
}
_PLATFORMS = {target: tier for tier, aliases in _TARGETS.items() for target in (tier, *aliases.split())}
_FAMILIES = ("TESSERA_BF16_K1", "TESSERA_E4M3_K1", "TESSERA_E2M1_K2")
_FORMAT = re.compile(r"(TESSERA_(?:BF16_K1|E4M3_K1|E2M1_K2))_R([1-9][0-9]*)(?:@([a-z0-9_]+))?")
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def resolve_platform_tier(platform_or_tier: str) -> str:
    """Resolve a tier ID or a hardware target."""
    if isinstance(platform_or_tier, str):
        tier = _PLATFORMS.get(platform_or_tier.strip().lower())
        if tier is not None:
            return tier
    raise ValueError(f"unknown platform tier or target {platform_or_tier!r}")


@lru_cache(maxsize=4096)
def format_lane(fmt):
    match = _FORMAT.fullmatch(fmt) if isinstance(fmt, str) else None
    if match is None:
        raise ValueError(f"unknown Tessera catalog format {fmt!r}")
    family, q256, operator = match.groups()
    if candidate_format(fmt) != fmt:
        raise ValueError(f"noncanonical Tessera catalog format {fmt!r}")
    return family, resolve_activation_contract(family, operator), int(q256)


def format_rank(fmt):
    try:
        return _FAMILIES.index(format_lane(fmt)[0])
    except (TypeError, ValueError):
        return None


def tier_admits(edition, fmt, *, fixed=False):
    if fixed and fmt in ("BF16", "PASSTHROUGH"):
        return True
    rank = format_rank(fmt)
    return rank is not None and rank <= EDITIONS.index(edition)


def block_format_key(role_formats):
    """Use the format for uniform blocks and the role-map digest otherwise."""
    formats = set(role_formats.values())
    return next(iter(formats)) if len(formats) == 1 else codec.sha256(role_formats)


def routed_rungs(entries):
    experts = {}
    for expert, projection, q256 in entries:
        rates = experts.setdefault(expert, {})
        if type(expert) is not int or projection in rates:
            raise ValueError("invalid routed expert projection")
        rates[projection] = q256
    if not experts or experts.keys() != set(range(len(experts))) or any(
            row.keys() != set(PROJECTIONS) for row in experts.values()):
        raise ValueError("incomplete routed expert projections")
    return [tuple(experts[e][p] for p in PROJECTIONS) for e in range(len(experts))]


def validate_role_formats(role_formats, *, matrix=None):
    lanes = {format_lane(fmt)[:2] for fmt in role_formats.values()}
    if len(lanes) != 1:
        raise ValueError("block members must share one family and activation contract")
    if matrix is not None:
        if any(gate != up for gate, up, _ in matrix):
            raise ValueError("gate and up need the same q256")
        # Tessera e2m1_expert_rate_reason requires one schedule across experts.
        if next(iter(lanes))[0] == "TESSERA_E2M1_K2" and len(set(matrix)) != 1:
            raise ValueError("NVFP4 experts disagree on their rate schedule")


def manifest_role_formats(module, unit_by_tensor):
    """Bind manifest roles to their canonical assignment units."""
    from tessera.metadata import ROUTES, module_activation_contract

    family = module["family"]
    contract = module_activation_contract(family, module, "catalog frame")
    grid, = ROUTES[family]["grids"]
    weight = grid_weight_family(grid)
    formats = {}
    for role in module["roles"]:
        unit = unit_by_tensor[role["tensor"]]
        if role.get("family", family) != family or role.get("grid", grid) != grid:
            raise ValueError(f"manifest role changes the lane at {unit}")
        q256 = role["q256"]
        if type(q256) is not int or q256 <= 0:
            raise ValueError(f"invalid manifest q256 at {unit}")
        fmt = candidate_format(f"{weight}_R{q256}", contract)
        if formats.setdefault(unit, fmt) != fmt:
            raise ValueError(f"dense slices disagree on q256 at {unit}")
    matrix = (routed_rungs((r["expert"], r["role"], r["q256"]) for r in module["roles"])
              if module.get("structure") == "routed_moe" else None)
    validate_role_formats(formats, matrix=matrix)
    return formats, contract
