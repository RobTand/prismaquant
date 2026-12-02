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
    """``(frontier, sizes, refused)``; ``refused`` is the guard's two row counts or None."""
    request = json.dumps({"schema": REQUEST, "pareto": pareto, "max_pairs": max_pairs,
                          "menus": [[[int(b), float(c), str(f)] for b, c, f in menu] for menu in menus]},
                         allow_nan=False, separators=(",", ":"))
    child = subprocess.run([program], input=request.encode(), capture_output=True, check=False)
    if child.returncode:
        raise ValueError(f"{label}: {program} exited {child.returncode}: "
                         f"{child.stderr.decode(errors='replace')[:2000]}")
    reply = json.loads(child.stdout)
    if reply.get("schema") != RESULT:
        raise ValueError(f"{label}: {program} answered schema {reply.get('schema')!r}")
    frontier = [(b, c, tuple(menu[i][2] for menu, i in zip(menus, picks, strict=True)))
                for b, c, picks in reply["frontier"]]
    return frontier, reply["sizes"], reply["refused"]
