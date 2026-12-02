"""Check the sealed files that admit a Stage A checkpoint for reuse."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .digests import bytes_sha256hex
from .joint_adjoint_slices import (
    ADJOINT_CHECKPOINT_SCHEMAS, checkpoint_cotangent_plane, checkpoint_is_referenced,
    checkpoint_seal_sha256,
)
from .joint_checkpoint_records import checkpoint_directory

RETIREMENT_NAME = 'stage-a-retired.json'


class BandRefused(RuntimeError):
    """The sealed sources do not reconstruct one checkpoint band."""


def retirement_record_path(space):
    return Path(space) / RETIREMENT_NAME


def refuse_retired_space(space, error=RuntimeError, *, what):
    path = retirement_record_path(space)
    if os.path.lexists(path):
        raise error(f'{path} retires this Stage A run: {what}')


def read_sealed_checkpoint(space: Path, boundary: int) -> tuple[dict, dict]:
    """The durable ``checkpoint.json`` for ``boundary``, self-seal verified.

    Returns the manifest record (the object Stage A's receipt lists under
    ``checkpoints``) and its file binding. Every entry must sit in the
    checkpoint's own ``entries`` directory with the size it declares; entry
    bytes stay the quantum reader's to verify.
    """
    directory = checkpoint_directory(space, boundary)
    path = directory / "checkpoint.json"
    raw = path.read_bytes()
    record = json.loads(raw)
    if (not isinstance(record, dict) or record.get("schema") not in ADJOINT_CHECKPOINT_SCHEMAS
            or record.get("boundary") != int(boundary)):
        raise BandRefused(f"{path} is not the sealed checkpoint of boundary {boundary}")
    if set(record) != {"schema", "boundary", "session", "activation_entries",
                       "shared_state_entries", "cotangent_sha256"}:
        raise BandRefused(f"{path} carries fields a sealed checkpoint does not")
    if record["cotangent_sha256"] != checkpoint_seal_sha256(record):
        raise BandRefused(f"{path} does not seal its own manifest")
    if record["session"].get("kind") != "adjoint_checkpoint":
        raise BandRefused(f"{path} is not an adjoint checkpoint session")
    expected_parent = directory / "entries"
    try:
        # PQ #1036: a referenced checkpoint's cotangent rows are the owner's
        # own entries at this boundary, in this generation's directory; the
        # helper holds them to that identity. Its shared states, like every
        # entry of a copied checkpoint, sit in the checkpoint's own entries.
        checkpoint_cotangent_plane(record)
    except ValueError as exc:
        raise BandRefused(f"{path}: {exc}") from exc
    own = (record["shared_state_entries"] if checkpoint_is_referenced(record)
           else record["activation_entries"] + record["shared_state_entries"])
    for entry in own:
        if Path(entry["path"]).parent != expected_parent:
            raise BandRefused(f"checkpoint entry {entry['name']} escaped {expected_parent}")
    for entry in record["activation_entries"] + record["shared_state_entries"]:
        entry_path = Path(entry["path"])
        try:
            size = entry_path.stat().st_size
        except OSError as exc:
            raise BandRefused(f"checkpoint entry {entry_path} is not durable") from exc
        if size != entry["file_bytes"]:
            raise BandRefused(f"checkpoint entry {entry_path} size differs from its manifest")
    return record, {"path": str(path), "sha256": bytes_sha256hex(raw)}
