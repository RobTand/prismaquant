"""Opt-in companion PLE manifest. The universal release keeps ``0 %`` of the PLE quantized.

``main`` ships the host PLE as BF16 and prices it at ``0 B`` resident (``pact_campaign_package``).
That stays the only default: mode ``none`` writes nothing, so a default export is byte-identical to
one made without this module. A companion is a separate, explicit request that adds one manifest,
``companion-ple.json``, inside the catalog revision, where the revision verifier hashes it:

* ``host_pinned_bf16``: the BF16 PLE shards stay unquantized. The manifest tells a serving plugin
  that it may map them onto pinned host RAM (a discrete GPU) or gather rows over RDMA; on unified
  memory it keeps them resident, because a host copy frees nothing there.
* ``compressed_companion``: a quantized PLE would move artifact bytes and need a serving route that
  the pinned runtime publishes in its contract. No such table exists, so the request is refused
  (principle 14), never written.
"""
import json
from pathlib import Path

from .digests import DIRECT_ASCII_STRICT as codec

SCHEMA = "prismaquant.companion_ple.v1"
FILENAME = "companion-ple.json"
MODES = ("none", "host_pinned_bf16", "compressed_companion")
DEFAULT_MODE = "none"
UNIVERSAL_DTYPE = "BF16"


class CompanionPleRefused(ValueError):
    pass


def parse_mode(value):
    mode = DEFAULT_MODE if value is None else value
    if mode not in MODES:
        raise CompanionPleRefused(f"companion_ple_mode must be one of {MODES}; got {value!r}")
    return mode


def quantized_fraction(headers):
    """The share of PLE elements whose dtype is not BF16; ``headers`` maps tensor name to ``{dtype, shape}``."""
    sizes = {name: _elements(row["shape"]) for name, row in headers.items()}
    total = sum(sizes.values())
    return sum(size for name, size in sizes.items() if headers[name]["dtype"] != UNIVERSAL_DTYPE) / total if total else 0.0


def _elements(shape):
    count = 1
    for dim in shape:
        count *= dim
    return count


def require_universal_ple(headers, where=""):
    """Refuse a PLE that is not entirely BF16: the universal release quantizes none of it."""
    if any(row["dtype"] != UNIVERSAL_DTYPE for row in headers.values()):  # a zero-element tensor counts too
        raise CompanionPleRefused(f"host PLE must be BF16 in the universal release{where}")


def manifest(mode, ple):
    """The companion manifest for ``ple`` (the catalog's ``components.ple``), or None for mode ``none``."""
    mode = parse_mode(mode)
    if mode == "none":
        return None
    if mode == "compressed_companion":
        raise CompanionPleRefused(
            "compressed_companion needs a serving route that the pinned runtime contract publishes; none does")
    if ple.get("resident_bytes") != 0 or not ple.get("shards"):
        raise CompanionPleRefused("a companion needs a host PLE with shards and 0 B of GPU resident bytes")
    return dict(schema=SCHEMA, mode=mode, dtype=UNIVERSAL_DTYPE, quantized_fraction=0, resident_bytes=0,
                params=ple["params"], shards=sorted(ple["shards"]),
                placement=dict(discrete_gpu=["pinned_host", "rdma_gather"], unified_memory="resident"))


def write_into(catalog_root, mode, ple):
    """Write ``companion-ple.json`` into the catalog revision before it is published; return the names written.

    Mode ``none`` writes nothing. The caller records each name's size and SHA-256 in the upload plan, so the
    revision verifier covers the file like every other catalog file.
    """
    record = manifest(mode, ple)
    if record is None:
        return ()
    (Path(catalog_root) / FILENAME).write_bytes(codec.encoded(record))
    return (FILENAME,)


def verify_published(catalog_root, files, ple):
    """Refuse a published companion manifest that is not the one the catalog's PLE component states."""
    if FILENAME not in files:
        return
    try:
        record = json.loads((Path(catalog_root) / FILENAME).read_bytes())
        expected = manifest(record["mode"], ple)
    except (ValueError, KeyError, TypeError) as error:
        raise CompanionPleRefused(f"unreadable companion PLE manifest: {error}") from error
    if record != expected:
        raise CompanionPleRefused("companion PLE manifest differs from the catalog's host PLE component")
