"""Physical wire role records shared by campaign I/O and continuous pricing."""
from copy import deepcopy
from functools import lru_cache

from .activation_operators import weight_format
from .digests import DIRECT_ASCII_STRICT as codec, is_sha256hex


class Wave2CRecords(dict):
    """The recorded Wave 2C producer reframed B2 wires for export under bare format keys."""

    def __init__(self, document):
        if document.get("schema") != "pact.lfm2_moe.wave2c.shared_export_cache.v1":
            raise ValueError("expected the recorded Wave 2C export catalog")
        super().__init__(document["catalog"])


def wire_roles(record):
    """A checkpoint tensor has one wire record or an ordered list of sliced records."""
    return record if isinstance(record, list) else [record]


def role_digest(digests):
    return digests[0] if len(digests) == 1 else codec.sha256(digests)


def physical_identity(identity):
    """The producer records the served scale on a dense slice after it derives the encoding inputs."""
    if "dense_slice" in identity and "input_global_scale" in identity:
        return {k: v for k, v in identity.items() if k != "input_global_scale"}
    return identity


def join_wire_catalogs(parts, *, roster=None, verify=None):
    """Join module catalogs in their given order. A unit that two parts encode in one format is refused.

    The activation aliases of one weight format must bind one physical wire. ``roster`` gives the exact planned units
    of each format. The joined records own their storage. ``verify`` reads the committed bytes."""
    catalog = {}
    for part in parts:
        for fmt, units in part.items():
            held = catalog.setdefault(fmt, {})
            if repeated := held.keys() & units.keys():
                raise ValueError(f"{fmt}: repeated wire units {sorted(repeated)[:3]}")
            held.update(deepcopy(units))
    if roster is not None and {fmt: units.keys() for fmt, units in catalog.items()} != roster:
        raise ValueError("joined wire catalogs differ from the planned format and unit roster")
    for fmt, units in catalog.items():
        for unit in units:
            physical_wire_copies(catalog, fmt, unit, verify=verify)
    return catalog


def producer_ref(role, producer):
    """Bind the original producer receipt to the encoded bytes, independent of the activation alias."""
    return codec.sha256([producer, role["weight_wire_key"], role["blob_sha256"], role["blob_bytes"]])


def check_origin(role, producers):
    origin = role.get("producer")
    if (origin not in producers or role.get("producer_receipt_sha256") != producer_ref(role, origin)):
        raise ValueError("wire role producer receipt differs")


def check_wire_origins(plan, shard, expected):
    """The shard authenticates the current job. A copy also carries the original receipt."""
    job = shard.get("producer")
    inputs = shard["inputs"]
    producers = allowed_producers(plan, inputs, job, expected)
    for group in shard["catalog"].values():
        for record in group.values():
            for role in wire_roles(record):
                if job is None:
                    if "producer" in role or "copied_by" in role:
                        raise ValueError("unauthenticated wire producer")
                    continue
                if "producer" not in role and "prior_catalog" not in inputs:
                    # Older direct encodes have only the authenticated shard receipt.
                    role.update(producer=job, producer_receipt_sha256=producer_ref(role, job))
                check_origin(role, producers)
                if "copied_by" in role:
                    if role["copied_by"] != job or "prior_catalog" not in inputs:
                        raise ValueError("wire copy job differs from producer receipt")
                elif role["producer"] != job:
                    raise ValueError("wire producer differs from encoding job")


def allowed_producers(plan, inputs, job, expected):
    images = (plan.get("environment") or {}).get("producers")
    if not images:
        return (job,) if job else ()
    return tuple(expected(plan, inputs | dict(producer_platform=p, image=image)) for p, image in images.items())


@lru_cache(maxsize=64)
def _wire_formats(formats):
    by_weight = {}
    for fmt in formats:
        by_weight.setdefault(weight_format(fmt), []).append(fmt)
    return by_weight


def stored_bytes(role):
    size = role.get("stored_blob_bytes", role["blob_bytes"])
    if type(size) is not int or size <= 0:
        raise ValueError("invalid stored blob size")
    return size


def physical_role(role):
    return (role["blob_bytes"], role["blob_sha256"], role["source_wire_sha256"],
            stored_bytes(role), role.get("stored_blob_sha256"), role.get("shared_alphabet_sha256"),
            role.get("rank_blob_bytes"), physical_identity(role.get("identity", {})))


def physical_wire_copies(catalog, fmt, unit, *, verify=None):
    """Return the available copies of each ordered role, including separate legacy files."""
    variants = _wire_formats(tuple(catalog)).get(weight_format(fmt), ())
    reframed = isinstance(catalog, Wave2CRecords)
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
                    or not is_sha256hex(role.get("blob_sha256")) or not is_sha256hex(role.get("source_wire_sha256"))
                    or (reframed and "weight_wire_key" in role)
                    or (not reframed and role["blob_sha256"] != role["source_wire_sha256"])):
                raise ValueError(f"{unit}: invalid physical wire size or identity for {variant}")
            if alternatives:
                first = alternatives[0]
                if (role.get("weight_wire_key") != first.get("weight_wire_key")
                        or physical_role(role) != physical_role(first)):
                    raise ValueError(f"{unit}: activation variants bind different weight wires for {fmt}")
            alternatives.append(role)
    if verify is not None:
        for alternatives in copies:
            alternatives[:] = [r for r in alternatives if verify(r["rel_path"], r["blob_bytes"], r["blob_sha256"])]
            if not alternatives:
                raise FileNotFoundError(f"{unit}: no physical copy for {fmt}")
    return copies


def catalog_record(catalog, fmt, unit, *, verify=None):
    """Select the evaluation receipt. Wave 2C stored only the bare weight format."""
    key = weight_format(fmt) if isinstance(catalog, Wave2CRecords) and fmt not in catalog else fmt
    record = catalog[key][unit]
    physical_wire_copies(catalog, fmt, unit, verify=verify)
    return record


def catalog_roles(catalog, fmt, unit, *, verify=None):
    return wire_roles(catalog_record(catalog, fmt, unit, verify=verify))
