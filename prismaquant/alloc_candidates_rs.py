"""Bridge to the ``rust/crates/pq-alloc-candidates-rs`` fused-group fold (PQ #5644).

``allocator_candidates._legacy_fused_frontier`` is the reference. The binary
must return its rows in its order; any refusal or malformed reply raises.
"""
from __future__ import annotations

import json
import os
import subprocess

ENV = "PQ_ALLOC_CANDIDATES_RS"
REQUEST = "prismaquant.alloc_candidates.fold.request.v1"
RESULT = "prismaquant.alloc_candidates.fold.result.v1"


def program() -> str | None:
    """The binary ``PQ_ALLOC_CANDIDATES_RS`` names, or None for the Python fold."""
    return os.environ.get(ENV) or None


def fold(program, menus, pareto, max_pairs, label):
    """``(frontier, sizes, refused)``; ``refused`` is the guard's two row counts or None.

    The reply is a JSON header line and native-endian arrays (``Fold::write``).
    """
    request = json.dumps({"schema": REQUEST, "pareto": pareto, "max_pairs": max_pairs,
                          "menus": [[[int(b), float(c), str(f)] for b, c, f in menu] for menu in menus]},
                         allow_nan=False, separators=(",", ":"))
    child = subprocess.run([program], input=request.encode(), capture_output=True, check=False)
    if child.returncode:
        raise ValueError(f"{label}: {program} exited {child.returncode}: "
                         f"{child.stderr.decode(errors='replace')[:2000]}")
    header, _, body = child.stdout.partition(b"\n")
    reply = json.loads(header)
    if reply.get("schema") != RESULT:
        raise ValueError(f"{label}: {program} answered schema {reply.get('schema')!r}")
    rows, width = reply["rows"], len(menus)
    if reply["members"] != width or len(body) != rows * (16 + 4 * width):
        raise ValueError(f"{label}: {program} sent {len(body)} body bytes for {rows} x {width}")
    # Native-endian columns from the same host: bytes, costs, then picks per member.
    view = memoryview(body)
    picks = view[16 * rows:].cast("I")
    names = [[menu[i][2] for i in picks[j * rows:(j + 1) * rows].tolist()]
             for j, menu in enumerate(menus)]
    frontier = list(zip(view[:8 * rows].cast("q").tolist(),
                        view[8 * rows:16 * rows].cast("d").tolist(), zip(*names)))
    return frontier, reply["sizes"], reply["refused"]
