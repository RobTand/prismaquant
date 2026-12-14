"""Opt-in companion PLE manifest. The universal release keeps ``0 %`` of the PLE quantized.

File-backed tables retain their source dtypes and use ``0 B`` of resident GPU storage. The default PLE is BF16.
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
from math import prod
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


def _changed(headers, source_dtypes):
    if source_dtypes is None:
        source_dtypes = dict.fromkeys(headers, UNIVERSAL_DTYPE)
    if headers.keys() != source_dtypes.keys():
        raise CompanionPleRefused("host table roster differs from the source")
    return {name for name, row in headers.items() if row["dtype"] != source_dtypes[name]}


def quantized_fraction(headers, source_dtypes=None):
    """Count elements whose dtype differs from the source. The default source is BF16."""
    changed = _changed(headers, source_dtypes)
    total = sum(prod(row["shape"]) for row in headers.values())
    return sum(prod(headers[name]["shape"]) for name in changed) / total if total else 0.0


def require_universal_ple(headers, where="", *, source_dtypes=None):
    """Reject dtype changes even in zero-element tensors."""
    if _changed(headers, source_dtypes):
        if source_dtypes is not None:
            raise CompanionPleRefused(f"host table dtype differs from the source{where}")
        raise CompanionPleRefused(f"host PLE must be BF16 in the universal release{where}")


def manifest(mode, ple):
    """The companion manifest for ``ple`` (the catalog's ``components.ple``), or None for mode ``none``."""
    mode = parse_mode(mode)
    if mode == "none":
        return None
    if mode == "compressed_companion":
        raise CompanionPleRefused(
            "compressed_companion needs a serving route that the pinned runtime contract publishes; none does")
    if "payload_bytes" in ple:
        raise CompanionPleRefused("host_pinned_bf16 requires BF16 tables")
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
