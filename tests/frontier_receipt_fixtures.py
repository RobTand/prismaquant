"""Fixture receipts for selector tests with synthetic KL values."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from prismaquant.layer_config import RESOLVED_ASSIGNMENT_SCHEMA


def payload_sha256(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode()).hexdigest()


def fixture_kl_receipt(receipt, *, read_source=None, kl_scope="last_token"):
    """Add current measurement inputs to test rows that exercise ranking or publication."""
    read_source = read_source or (lambda path: json.loads(Path(path).read_text()))
    if not isinstance(receipt.get("results"), list):
        return receipt
    draw = "a" * 32
    checkpoint = {
        "schema": "prismaquant.source_checkpoint.identity.v1",
        "metadata": [],
        "shards": [{"name": "model.safetensors", "size": 32, "sha256": "b" * 64}],
    }
    evidence = {
        "kl_scope": kl_scope,
        "draw_digest": draw,
        "cache_sha256": "c" * 64,
        "render_files": [],
        "source_binding": {
            "schema": "prismaquant.source_model_binding.v1",
            "checkpoint": {**checkpoint, "content_sha256": payload_sha256(checkpoint)},
            "effective_dtype": "torch.bfloat16",
        },
    }
    rows = []
    for raw in receipt["results"]:
        row = dict(raw, kl_scope=kl_scope)
        resolved = row.get("resolved_assignment_payload")
        if isinstance(resolved, Mapping) and row.get("resolved_assignment_payload_sha256") == payload_sha256(resolved):
            resolved = dict(resolved, measurement_inputs=evidence)
        elif resolved is None and row.get("assignment_sha256"):
            source = read_source(row["path"])
            if any(field in owner for owner in (row, source, source.get("__prismaquant__", {}))
                   for field in ("tessera_serving_scope", "tp_degree")):
                rows.append(row)
                continue
            resolved = dict(source, schema=RESOLVED_ASSIGNMENT_SCHEMA,
                            assignment=source.get("assignment", source),
                            assignment_sha256=row["assignment_sha256"], measurement_inputs=evidence)
        else:
            rows.append(row)
            continue
        rows.append(dict(row, resolved_assignment_payload=resolved,
                         resolved_assignment_payload_sha256=payload_sha256(resolved)))
    return {**receipt, "calibration": {"kl_scope": kl_scope, "calib_hash": draw}, "results": rows}
