"""Checkpoint shard discovery, stat fingerprints and streamed identity cache validation."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .dev_mode import dev_mode_enabled, seal_check
from .digests import is_sha256hex


STREAMED_MODEL_IDENTITY_SCHEMA = "prismaquant.streamed_model.identity.v1"

STREAMED_MODEL_IDENTITY_CACHE_SCHEMA = (
    "prismaquant.streamed_model.identity_cache.v1"
)
TENSOR_INDEX_ORIGIN = "whole_file_hash.v1"


def stat_fingerprint(path: str | Path, observed: os.stat_result) -> dict[str, object]:
    """The six-field stat record of one source shard, from a stat taken by the caller.

    One constructor for every cache that records or compares shard stats (the
    streamed identity cache, the capture owner's adoption, the producer's digest
    adoption), so the fields and their types cannot drift between them.
    """
    return {
        "path": str(path),
        "device": int(observed.st_dev),
        "inode": int(observed.st_ino),
        "size": int(observed.st_size),
        "mtime_ns": int(observed.st_mtime_ns),
        # Unlike mtime, ctime cannot be restored with utime after a same-size
        # rewrite.  Matching all six fields makes a previously computed
        # content SHA safe to reuse without rereading a multi-hundred-GB
        # checkpoint.
        "ctime_ns": int(observed.st_ctime_ns),
    }


def _local_checkpoint_shards(
    source_model: str | Path, *, loads=json.loads,
) -> tuple[dict[str, str] | None, list[Path] | None]:
    """Resolve the exact safetensors file set consumed by a local checkpoint.

    The streaming model omits auxiliary decoder namespaces it does not execute
    (DSv4's MTP towers are one example), while the exporter copies those
    tensors byte-verbatim.  The Hugging Face index, when present, is the
    authority for complete source-byte coverage.  A single-file checkpoint
    instead uses every tensor name in its validated safetensors header, not
    only ``context.weight_shard``.  Neither path reads tensor payloads here.
    """
    root = Path(source_model)
    if not root.is_dir():
        return None, None
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            from .staged_whole_file import read_source_metadata_text

            payload = loads(read_source_metadata_text(
                index_path, label="checkpoint index", encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"streamed model identity cannot read {index_path}"
            ) from exc
        weight_map = payload.get("weight_map") if isinstance(
            payload, dict
        ) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(
                f"streamed model identity requires a non-empty weight_map in "
                f"{index_path}"
            )
        canonical_map: dict[str, str] = {}
        shard_names: set[str] = set()
        for tensor_name, shard_name in weight_map.items():
            if not isinstance(tensor_name, str) or not tensor_name:
                raise RuntimeError(
                    f"streamed model identity found an invalid tensor name in "
                    f"{index_path}"
                )
            if (
                not isinstance(shard_name, str)
                or not shard_name
                or Path(shard_name).name != shard_name
            ):
                raise RuntimeError(
                    f"streamed model identity found an unsafe shard name "
                    f"{shard_name!r} in {index_path}"
                )
            canonical_map[tensor_name] = shard_name
            shard_names.add(shard_name)
        shard_paths = sorted(
            ((root / name).resolve() for name in shard_names), key=str
        )
        missing = [str(path) for path in shard_paths if not path.is_file()]
        if missing:
            raise RuntimeError(
                "streamed model identity checkpoint index references missing "
                f"shards: {missing[:8]}"
            )
        return dict(sorted(canonical_map.items())), shard_paths
    single = root / "model.safetensors"
    if single.is_file():
        from safetensors import SafetensorError
        from .checkpoint_read_scope import open_checkpoint_shard

        try:
            with open_checkpoint_shard(str(single), framework="pt", device="cpu") as handle:
                tensor_names = list(handle.keys())
        except (OSError, SafetensorError) as exc:
            raise RuntimeError(
                f"streamed model identity cannot read safetensors header {single}"
            ) from exc
        if not tensor_names or any(
            not isinstance(name, str) or not name for name in tensor_names
        ):
            raise RuntimeError(
                f"streamed model identity requires non-empty tensor names in {single}"
            )
        return {name: single.name for name in sorted(tensor_names)}, [single.resolve()]
    return None, None


def indexed_checkpoint_tensors(root: str | Path, prefixes: tuple[str, ...] = ("",)):
    """Group checkpoint keys by the shard selected in the index."""
    weight_map, _ = _local_checkpoint_shards(root)
    by_shard = {}
    for name, shard in (weight_map or {}).items():
        if name.startswith(prefixes):
            by_shard.setdefault(Path(root) / shard, []).append(name)
    return by_shard


#: The stat fields that prove the bytes did not change. ``device`` is
#: deliberately absent: it names the client's mount of a shared export, not
#: the file, and differs across hosts for identical shards (sparky/sparklina
#: NFS mounts of one export). Certified comparisons use the full six-field
#: fingerprint unless the file is on a filesystem whose device number is
#: client-local; dev-portable reuse compares on these five.
_REUSE_FINGERPRINT_FIELDS = ("path", "inode", "size", "mtime_ns", "ctime_ns")
_FINGERPRINT_FIELDS = _REUSE_FINGERPRINT_FIELDS + ("device",)

#: Filesystems whose ``st_dev`` is an anonymous number that the client
#: assigns to each mount, while ``st_ino`` is the server's file id. Measured
#: on the pool's NFS export: one shard read 64 on one mount and 66 on
#: another, with identical inode, size, mtime and ctime on all 120 shards
#: (PQ #1363). Other network filesystems are not listed because nothing has
#: been measured on them.
_CLIENT_LOCAL_DEVICE_FILESYSTEMS = frozenset({"nfs", "nfs4"})
_MOUNTINFO = Path("/proc/self/mountinfo")


def _mount_filesystem_type(path: str | Path) -> str | None:
    from .mount_facts import descriptor_mount_id, find_mount

    mount = find_mount(Path(path).resolve(), table=_MOUNTINFO, read_mount_id=descriptor_mount_id)
    return None if mount is None else mount.filesystem


def device_number_is_client_local(path: str | Path) -> bool:
    """Whether ``path``'s ``st_dev`` names the client mount, not the file."""
    return _mount_filesystem_type(path) in _CLIENT_LOCAL_DEVICE_FILESYSTEMS


def _well_formed_fingerprint(value: object) -> bool:
    """The exact six-field stat shape with typed values, nothing else.

    Both-missing and extra fields refuse: a missing field is not a match,
    and an extra field could carry mutation signal no comparison reads.
    """
    return (
        isinstance(value, dict)
        and set(value) == set(_FINGERPRINT_FIELDS)
        and isinstance(value.get("path"), str)
        and all(type(value.get(key)) is int
                for key in ("device", "inode", "size", "mtime_ns", "ctime_ns"))
    )


def stat_fingerprint_reuse(live: object, cached: object) -> str | None:
    """Strict own-byte/cache publication reuse; provenance callers may stamp drift.

    Inode, path, size and both times must match. Only the existing client-local
    NFS device rule and explicit dev device-only portability remain exceptions.
    This predicate never rebinds an old digest to a drifted object.
    """
    if not (_well_formed_fingerprint(live) and _well_formed_fingerprint(cached)):
        return None
    if live == cached:
        return 'exact'
    assert isinstance(live, dict) and isinstance(cached, dict)
    if not all(live[key] == cached[key] for key in _REUSE_FINGERPRINT_FIELDS):
        return None
    if device_number_is_client_local(live['path']):
        return 'mount'
    return 'dev' if dev_mode_enabled() else None




def stat_fingerprint_reusable(live: object, cached: object) -> bool:
    """Whether :func:`stat_fingerprint_reuse` admits the recorded digest."""
    return stat_fingerprint_reuse(live, cached) is not None


def _read_streamed_model_identity_cache(
    cache_path: Path,
    *,
    source_model: str,
    raw: bytes | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8")
                            if raw is None else raw.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(
            f"streamed model identity cache {cache_path} is corrupt; "
            "refusing identity reuse"
        ) from exc
    refusal = lambda: RuntimeError(
        f"streamed model identity cache {cache_path} does not bind source {source_model!r}")
    if not isinstance(cached, dict) or cached.get('schema') != STREAMED_MODEL_IDENTITY_CACHE_SCHEMA:
        raise refusal()
    seal_check('source cache path', cached.get('source'), str(source_model),
               where=str(cache_path), refusal=refusal)
    identity = validate_streamed_model_identity(
        cached.get("identity"), where="streamed model identity cache"
    )
    return cached, identity


def validate_streamed_model_identity(
    identity: object, *, where: str
) -> dict[str, object]:
    """Require a value-bearing full-checkpoint identity, never a name stamp."""
    from collections.abc import Mapping
    from prismaquant.cost_stage_checkpoint import (
        canonical_json,
        canonical_json_sha256,
    )

    if not isinstance(identity, Mapping):
        raise RuntimeError(
            f"{where} requires a full streamed model identity object"
        )
    if identity.get("schema") != STREAMED_MODEL_IDENTITY_SCHEMA:
        raise RuntimeError(
            f"{where} requires model identity schema "
            f"{STREAMED_MODEL_IDENTITY_SCHEMA!r}"
        )
    digest = str(identity.get("content_sha256", "")).lower()
    if not is_sha256hex(digest):
        raise RuntimeError(f"{where} requires exact model content_sha256")
    shards = identity.get("shards")
    if not isinstance(shards, list) or not shards:
        raise RuntimeError(f"{where} requires source shard content identities")
    for index, shard in enumerate(shards):
        if not isinstance(shard, Mapping):
            raise RuntimeError(f"{where} model shard {index} is malformed")
        shard_digest = str(shard.get("sha256", "")).lower()
        if not is_sha256hex(shard_digest):
            raise RuntimeError(
                f"{where} model shard {index} lacks content sha256"
            )
    canonical = canonical_json(identity, where=f"{where} model identity")
    value_bearing = {
        "config": canonical.get("config"),
        "weight_map": canonical.get("weight_map"),
        "shards": canonical.get("shards"),
    }
    if "checkpoint_weight_map" in canonical:
        checkpoint_weight_map = canonical.get("checkpoint_weight_map")
        if not isinstance(checkpoint_weight_map, dict) or not all(
            isinstance(name, str)
            and name
            and isinstance(shard, str)
            and shard
            for name, shard in checkpoint_weight_map.items()
        ):
            raise RuntimeError(
                f"{where} model checkpoint_weight_map is malformed"
            )
        value_bearing["checkpoint_weight_map"] = checkpoint_weight_map
    expected = canonical_json_sha256(
        value_bearing, where=f"{where} model content identity"
    )
    if digest != expected:
        raise RuntimeError(
            f"{where} model content_sha256 does not match its source shard "
            "identity"
        )
    return canonical
