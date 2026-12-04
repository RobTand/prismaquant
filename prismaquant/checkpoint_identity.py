"""Digest fields shared by engine-load checkpoint records."""
from __future__ import annotations

from collections.abc import Mapping

from .digests import is_sha256hex


CHECKPOINT_IDENTITY_FIELDS = (
    "model_sha", "weight_content_sha256", "tessera_serving_manifest_sha256",
)


def parse_checkpoint_identity(identity: object) -> dict[str, str]:
    """Require the model and weight digests, with a manifest digest when present."""
    if not isinstance(identity, Mapping):
        raise ValueError("missing checkpoint_identity")
    for name in CHECKPOINT_IDENTITY_FIELDS:
        if (name != "tessera_serving_manifest_sha256" or name in identity) and not is_sha256hex(identity.get(name)):
            raise ValueError(f"checkpoint_identity.{name} must be a lowercase SHA-256")
    if set(identity).difference(CHECKPOINT_IDENTITY_FIELDS):
        raise ValueError("unexpected checkpoint_identity fields")
    return dict(identity)


def snapshot_content_digests(snapshot: Mapping) -> dict[str, str]:
    manifest = snapshot.get("manifest_summary")
    fields = {
        "weight_content_sha256": snapshot.get("weight_content_sha256"),
        "tessera_serving_manifest_sha256": snapshot.get("manifest_sha256") or (
            manifest.get("manifest_sha256") if isinstance(manifest, Mapping) else None
        ),
    }
    return {name: value for name, value in fields.items() if value is not None}


def checkpoint_identity_from_snapshot(snapshot: Mapping) -> dict[str, str]:
    return parse_checkpoint_identity({"model_sha": snapshot.get("model_sha"), **snapshot_content_digests(snapshot)})
