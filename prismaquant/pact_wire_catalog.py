"""Physical Tessera role records shared by campaign I/O and continuous pricing."""
from functools import lru_cache

from .activation_operators import weight_format
from .digests import is_sha256hex


def wire_roles(record):
    """A checkpoint tensor has one wire record or an ordered list of sliced records."""
    return record if isinstance(record, list) else [record]


def physical_identity(identity):
    """Tessera records the served scale on a dense slice after it derives the encoding inputs."""
    if "dense_slice" in identity and "input_global_scale" in identity:
        return {k: v for k, v in identity.items() if k != "input_global_scale"}
    return identity


@lru_cache(maxsize=64)
def _wire_formats(formats):
    by_weight = {}
    for fmt in formats:
        by_weight.setdefault(weight_format(fmt), []).append(fmt)
    return by_weight


def physical_wire_copies(catalog, fmt, unit):
    """Return the available copies of each ordered role, including separate legacy files."""
    variants = _wire_formats(tuple(catalog)).get(weight_format(fmt), ())
    copies = []
    for variant in variants:
        if unit not in catalog[variant]:
            continue
        roles = wire_roles(catalog[variant][unit])
        if not roles:
            raise ValueError(f"{unit}: empty wire record for {variant}")
        if not copies:
            copies = [[] for _ in roles]
        for alternatives, role in zip(copies, roles, strict=True):
            if (type(role.get("blob_bytes")) is not int or role["blob_bytes"] <= 0
                    or not is_sha256hex(role.get("blob_sha256")) or role["blob_sha256"] != role.get("source_wire_sha256")):
                raise ValueError(f"{unit}: invalid physical wire size or identity for {variant}")
            if alternatives:
                first = alternatives[0]
                if (any(role.get(k) != first.get(k) for k in ("blob_bytes", "blob_sha256", "weight_wire_key", "rank_blob_bytes"))
                        or physical_identity(role.get("identity", {})) != physical_identity(first.get("identity", {}))):
                    raise ValueError(f"{unit}: activation variants bind different weight wires for {fmt}")
            alternatives.append(role)
    return copies
