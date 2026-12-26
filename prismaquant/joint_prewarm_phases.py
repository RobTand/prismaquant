"""Pure, shared naming and validation for joint prepare ARC read frontiers."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from .digests import bytes_sha256hex


# Smaller than the storage role's 192 GiB nominal ARC budget even when a
# claimed window and another ready row share that budget. A boundary is placed
# only after a complete qualification unit, never in the middle of a read.
MAX_PHASE_BYTES = 32 * 1024**3

#: The first phase a joint prepare declares, and the only name every manifest
#: is required to carry (``load_prepare_read_set`` refuses one without it). It
#: covers everything the action does before the first layer part: the measured
#: anchor intake, source authentication and model construction. Named here,
#: beside the layer/part names, so the reporting side spells no phase of its
#: own (RobTand/prismaquant#678).
HEAD_PHASE = "head"


def phase_name(layer: int, part: int) -> str:
    return f"layer-{layer}-part-{part}"


def load_prepare_read_set(
    path: str, sha256: str, plan_sha256: str
) -> "tuple[dict[str, str], dict | None, tuple[str, ...]]":
    """Read a sealed phase table without replay annotations."""
    blob = Path(path).read_bytes()
    if bytes_sha256hex(blob) != sha256:
        raise RuntimeError("joint prepare data manifest changed after submission")
    decoded = gzip.decompress(blob) if path.endswith(".gz") else blob
    manifest = json.loads(decoded)
    annotations = manifest.get("annotations")
    if (not isinstance(annotations, dict)
            or annotations.get("entry_point") != "prismaquant.joint_aura:prepare"
            or annotations.get("plan_sha256") != plan_sha256):
        raise RuntimeError("joint prepare data manifest has a foreign plan or command")
    starts = annotations.get("phase_start_units")
    phases = annotations.get("phases")
    if not isinstance(starts, dict) or not isinstance(phases, list):
        raise RuntimeError("joint prepare data manifest has no read-frontier plan")
    declared = [row.get("name") for row in phases if isinstance(row, dict)]
    if len(declared) != len(phases) or len(declared) != len(set(declared)):
        raise RuntimeError("joint prepare data manifest has ambiguous phases")
    if any(not isinstance(unit, str) or not isinstance(phase, str)
           or phase not in declared for unit, phase in starts.items()):
        raise RuntimeError("joint prepare data manifest has invalid unit frontiers")
    if HEAD_PHASE not in declared or not starts:
        raise RuntimeError("joint prepare data manifest has incomplete frontiers")
    if any(key.startswith("replay_") for key in annotations):
        raise RuntimeError("replay annotations are retired")
    return starts, None, tuple(declared)
