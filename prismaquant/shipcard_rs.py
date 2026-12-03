"""Optional native engine for shipcard hashing (PQ #5649).

``PQ_SHIPCARD_RS`` names a ``rust/crates/pq-shipcard-rs`` binary. Unset, every
call runs the Python reference. Set, the engine answers, or declines input it
cannot prove it answers identically, and then the reference answers, including
with its own refusal. The engine never writes a refusal. A missing, failing or
malformed engine raises: a configured engine never falls back in silence.
``PQ_SHIPCARD_RS_MODE=compare`` runs both and raises on any difference.
``PQ_SHIPCARD_RS_THREADS`` bounds the engine's workers (default: this
process's CPU affinity). The binary is trusted as the venv's code is; it is
neither pinned nor sealed here.
"""
from __future__ import annotations

import json
import os
import subprocess
from typing import Any, Callable

ENGINE = "PQ_SHIPCARD_RS"


def native_or_reference(op: str, reference: Callable[[], Any], *, root: os.PathLike | str, **request: Any) -> Any:
    executable = os.environ.get(ENGINE)
    if not executable:
        return reference()
    threads = int(os.environ.get("PQ_SHIPCARD_RS_THREADS") or len(os.sched_getaffinity(0)))
    try:
        body = json.dumps({"op": op, "root": os.fspath(root), "threads": threads, **request},
                          ensure_ascii=False).encode()
    except UnicodeEncodeError:  # A surrogate-escaped name: the engine reads UTF-8 only.
        return reference()
    child = subprocess.run([executable], input=body, capture_output=True, check=False)
    if child.returncode:
        raise RuntimeError(f"{ENGINE} {op} exited {child.returncode}: "
                           f"{child.stderr.decode(errors='replace')[:2000]}")
    reply = json.loads(child.stdout)
    if reply.get("status") == "declined":
        return reference()
    if reply.get("status") != "ok" or set(reply) != {"status", "result"}:
        raise RuntimeError(f"{ENGINE} {op} returned a malformed reply")
    result = reply["result"]
    if os.environ.get("PQ_SHIPCARD_RS_MODE") == "compare":
        try:
            expected = reference()
        except Exception as exc:
            raise RuntimeError(f"{ENGINE} {op} accepted input the Python reference refuses") from exc
        if expected != result:
            raise RuntimeError(f"{ENGINE} {op} differs from the Python reference: {result!r} != {expected!r}")
    return result
