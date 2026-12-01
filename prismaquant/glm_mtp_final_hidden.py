"""Read the GLM MTP final hidden states that the capture published.

MTP pricing reads these states and does not run the capture. These functions
moved here from ``glm_mtp_capture`` so that ``glm_mtp_quantum`` can read them
without importing the capture and the campaign driver. ``glm_mtp_capture``
imports them back, so its callers keep the same names.
"""
from __future__ import annotations

import json
from pathlib import Path

from .digests import bytes_sha256hex


FINAL_HIDDEN_SCHEMA = "prismaquant.glm_mtp.final_hidden.v1"


def sequence_progress(label, total):
    """A reporter that prints about sixteen lines over ``total`` sequences.

    The MTP passes (capture, final hidden, pricing) each walk the whole
    calibration draw for minutes; this keeps them from running silent.
    """
    import time

    started = time.monotonic()
    step = max(1, int(total) // 16)

    def report(done):
        if done % step == 0 or done == total:
            print(f"{label} {done}/{total} sequences, {time.monotonic() - started:.0f} s",
                  flush=True)

    return report


def read_bound_json(path, expected_sha256):
    """``(document, sha256)`` of a JSON file whose bytes must hash as expected."""
    raw = Path(path).read_bytes()
    digest = bytes_sha256hex(raw)
    if digest != expected_sha256:
        raise RuntimeError(f"{path}: sha256 {digest} is not the bound {expected_sha256}")
    return json.loads(raw), digest


def require_final_hidden_source(manifest, canonical_capture, *, where):
    """Admit CLI hidden states under the canonical capture's source seal.

    Independent captures of the same checkpoint may have different draws,
    units or generations. Compare their bound source rosters, leaving the
    caller's calibration equality and each artifact's own integrity strict.
    """
    from . import tessera_calibration_cache as cc
    from .dev_mode import seal_check

    if manifest.get("schema") != FINAL_HIDDEN_SCHEMA:
        raise RuntimeError(f"{where}: not a GLM MTP final-hidden manifest")

    def source_files(binding):
        if not isinstance(binding, dict) or not {"path", "sha256"} <= binding.keys():
            raise RuntimeError(f"{where}: final-hidden source needs a bound canonical capture")
        capture, _ = read_bound_json(binding["path"], binding["sha256"])
        source = cc.validate_capture_contract(capture)["identity"]["source_files"]
        if not isinstance(source, dict):
            raise RuntimeError(f"{where}: canonical capture source roster is invalid")
        cc._require_sha256_roster(source, what="final-hidden canonical source")
        return source

    recorded = source_files((manifest.get("inputs") or {}).get("canonical_capture"))
    current = source_files(canonical_capture)
    return seal_check("MTP final-hidden source", recorded, current, where=where,
        refusal=lambda: RuntimeError(
            f"{where}: final hidden states were computed from another source model"))


def final_hidden_stream(manifest, n_sequences, *, read_ahead_bytes):
    """``read(index)`` over phase 1's entries, in order, hash-verified.

    Records are checked against their sequence before any read, and the
    stream refuses an index that is not the next one.
    """
    from .joint_adjoint_checkpoints import stream_exact_entry_tensors

    if manifest.get("schema") != FINAL_HIDDEN_SCHEMA:
        raise RuntimeError("not a GLM MTP final-hidden manifest")
    by_name = {record["name"]: record for record in manifest["records"]}
    ordered = []
    for index in range(int(n_sequences)):
        record = by_name.get(f"final-hidden-{index}")
        coordinates = ((record or {}).get("metadata") or {}).get("identity", {}).get("coordinates")
        if record is None or (coordinates or {}).get("batch") != index:
            raise RuntimeError(f"final-hidden manifest has no entry for sequence {index}")
        ordered.append(record)
    stream = stream_exact_entry_tensors(ordered, expected_session=manifest["session"],
                                        max_resident_bytes=read_ahead_bytes)
    state = {"next": 0}

    def read(index):
        if index != state["next"]:
            raise RuntimeError(f"final-hidden stream expected sequence {state['next']}, not {index}")
        record, tensor = next(stream)
        if record["name"] != f"final-hidden-{index}":
            raise RuntimeError(f"final-hidden stream yielded {record['name']} for sequence {index}")
        state["next"] += 1
        return tensor

    return read, stream
