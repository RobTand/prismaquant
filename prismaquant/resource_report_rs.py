"""Optional Rust engine for the resource-report consumer.

``PQ_RESOURCE_REPORT_RS`` names the ``pq-resource-report-rs`` binary
(``rust/crates/pq-resource-report-rs``). Unset, Python decides everything and
this module does nothing. Set, the binary reads bytes whose digest Python
already checked and answers with a verdict, a refusal in Python's own words, or
``defer`` for anything it cannot decide exactly as Python would. ``defer`` and
an unset variable fall back to Python; a crash or a malformed reply raises.
"""
from __future__ import annotations

import json
import os
import subprocess
from typing import Any, Mapping

ENV = "PQ_RESOURCE_REPORT_RS"


def _json_native(value: Any) -> bool:
    kinds = (str, int, float, bool, type(None))
    if type(value) in kinds:
        return True
    if type(value) is list:
        return all(_json_native(item) for item in value)
    return type(value) is dict and all(type(k) is str and _json_native(v) for k, v in value.items())


def decide(mode: str, raw: bytes, expected: Mapping | None = None) -> dict | None:
    """The engine's outcome for ``mode`` (``read`` or ``consume``), or ``None``
    when Python must decide."""
    binary = os.environ.get(ENV)
    if not binary or (expected and not (type(expected) is dict and _json_native(expected))):
        return None
    try:
        line = json.dumps(expected or None, allow_nan=False)
    except ValueError:
        return None
    done = subprocess.run([binary, mode], input=line.encode() + b"\n" + raw,
                          capture_output=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{binary} {mode} exited {done.returncode}: {done.stderr.decode(errors='replace')}")
    outcome = json.loads(done.stdout)
    if outcome["outcome"] not in ("ok", "verdict", "refusal", "defer"):
        raise RuntimeError(f"{binary} {mode} answered {outcome['outcome']!r}")
    return None if outcome["outcome"] == "defer" else outcome
