"""Extracted fixtures from tests/test_streamed_boundary_artifacts.py (auto-split to avoid test-to-test imports)."""

from __future__ import annotations
from prismaquant.streamed_boundary_artifacts import BOUNDARY_STORAGE_SCHEMA


def _policy(path, *, window=2, cap=1280, aux=1 << 20, disk=1 << 24):
    return {"schema": BOUNDARY_STORAGE_SCHEMA, "directory": str(path),
            "max_resident_bytes": cap, "max_auxiliary_bytes": aux,
            "max_artifact_bytes": disk, "prefetch_batches": window}
