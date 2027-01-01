"""Stage 8 Mode-A trusted pool verification for DSV4.1 unit pools."""
from __future__ import annotations

import os
from pathlib import Path
import re

from .contract_checks import Contract, strict_json_loads
from .dag_federated_contracts import resolve_mode_a_cell
from .dag_federated_protocol_v2 import EXPERT_ROLE_ORDER, ServerVerifiedReceipt, shipcard_eligible
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .io_engine import ordered_thread_map
from .pqx_dsv41_pool import routed_format

_check = Contract(ValueError, "DSV4.1: ")
_need = _check.require
_HEX = re.compile(r"[0-9a-f]{64}")


def _mode_a_pool_file(path):
    """Check the original components before any normalization can hide a link."""
    p = Path(path).absolute()
    canonical = Path(os.path.abspath(p))
    _need(all(not d.is_symlink() and d.is_dir() for d in reversed(p.parents))
          and not p.is_symlink() and p.is_file() and p.resolve() == canonical, f"missing or linked pool input {p}")
    return canonical


def _load_mode_a_json(path, sha256=None):
    raw = Path(path).read_bytes()
    sha = bytes_sha256hex(raw)
    _need(sha256 in (None, sha), f"{path}: SHA-256 {sha}, not {sha256}")
    return strict_json_loads(raw, duplicate=lambda k: ValueError(f"{path}: repeated key {k}"),
                             constant=lambda k: ValueError(f"{path}: {k}")), sha


def verify_mode_a_pool(manifest, seal, verifier_public_key, *, selection=None, experts=None):
    """Bind each selected expert to a sealed candidate receipt and a signed trusted wire."""
    mode = manifest["mode_a"]
    _need(not manifest.get("federated_candidate") and (mode["candidate_pool_id"], mode["candidate_manifest_sha256"]) ==
          (seal.candidate_pool_id, seal.candidate_manifest_sha256), "different Stage 8 candidate")
    candidate, _ = _load_mode_a_json(_mode_a_pool_file(Path(seal.candidate_pool_id) / "POOL_MANIFEST.json"),
                                     seal.candidate_manifest_sha256)
    trusted = mode.get("trusted_receipts")
    _need(isinstance(trusted, dict) and trusted, "missing trusted receipts")
    plan = manifest.get("plan", {})  # Only the seal of a sparse pool holds its plan.
    _need("codec_family" in plan or "mxl1_b2" not in manifest, "an MXL1 pool needs the codec_family of its plan")
    decisions = {cell: resolve_mode_a_cell(**facts) for cell, facts in mode["cells"].items()}

    def read_stage8_unit(item):
        root, name, sha = item
        _need(Path(name).name == name and name not in ("", ".", "..")
              and type(sha) is str and _HEX.fullmatch(sha) is not None, "invalid unit pin")
        return _load_mode_a_json(_mode_a_pool_file(Path(root) / name / "COMPLETE.json"), sha)[0]

    def records(root, doc):
        units = ((root, name, sha) for name, sha in doc["units"].items())
        return ordered_thread_map(read_stage8_unit, units, max_workers=8)

    sources, routed, admitted = {}, set(), set()
    for unit in records(seal.trusted_pool_id, manifest):
        _need("verified" not in unit, "volunteer candidate in a release unit")
        admitted.update(f"{leaf}|{routed_format(plan if '.experts.' in leaf else {}, rate, allow_v11=True)}"
                        for leaf, rate, ok in unit["cells"] if ok is True)
    for unit in records(seal.candidate_pool_id, candidate):
        receipts = unit.get("candidate_receipts", {})
        if "verified" in unit:
            _need(unit["verified"] == {k: codec.sha256(v) for k, v in receipts.items()}, "wrong candidate receipt pins")
        for cell, doc in receipts.items():
            routed.add(cell.partition("|")[0])
            if cell in trusted:
                _need(cell not in sources, "duplicate candidate receipt pin")
                sources[cell] = doc, "CANDIDATE" if "verified" in unit else "TRUSTED_FALLBACK_ENCODE"
    _need(sources.keys() == trusted.keys(), "unbound trusted receipts")
    leaves, roles = set(), set()
    for cell, (doc, kind) in sources.items():
        source, result = ServerVerifiedReceipt.parse(doc), ServerVerifiedReceipt.parse(trusted[cell])
        leaf, label = source.leaf_id, source.rate_label
        _need(cell == f"{leaf}|{label}" and leaf not in leaves and cell in admitted and cell in decisions
              and source.verification_mode == kind and source.authentic(verifier_public_key)
              and source.fp64_row_collapse_guard_passed is True and source.role == leaf.rsplit(".", 1)[-1]
              and source.wire_sha256 == mode["cells"][cell]["candidate_wire_sha256"]
              and (selection is None or selection.get(leaf) == label), "wrong selected candidate receipt")
        _need((result.worker_claim_sha256 is None or result.worker_claim_sha256 == source.worker_claim_sha256)
              and shipcard_eligible(result, verifier_public_key, manifest_sha256=source.manifest_sha256,
                  cell_id=source.cell_id, leaf_id=leaf, role=source.role, rate_label=label,
                  wire_sha256=decisions[cell].bound_wire_sha256), "wrong trusted leaf receipt")
        leaves.add(leaf)
        roles.add((source.manifest_sha256, source.cell_id, source.role))
    _need(leaves == routed and len(leaves) == len(roles), "incomplete selected expert receipts")
    if experts is not None:
        _need(roles == {(m.sha256, m.cell_id, role) for m in experts for role in EXPERT_ROLE_ORDER},
              "different expert manifest roster")
    return decisions
