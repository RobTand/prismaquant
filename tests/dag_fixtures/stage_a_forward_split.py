"""Extracted fixtures from tests/test_stage_a_forward_split.py (auto-split to avoid test-to-test imports)."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from prismaquant.joint_adjoint_checkpoints import adjoint_space, checkpoint_directory
from prismaquant.stage_a_chain_resume import chain_state_path
from tests.dag_fixtures.stage_a_chain_resume import _generation, _run
from tests.dag_fixtures.stage_a_chain_split import RANGES, _checkpoint_files, _members


def _forward():
    from prismaquant import stage_a_forward_split
    return stage_a_forward_split


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _entries(root, prefix="") -> dict:
    """Hash matching files in the run's generation entry directory."""
    directory = _generation(root).parent / "entries"
    paths = (path for path in directory.iterdir() if path.name.startswith(prefix))
    return {path.name: _sha(path) for path in sorted(paths) if path.is_file()}


def _forward_entries(root) -> dict:
    return _entries(root, "boundary-")


def _single_owner(root, monkeypatch, **kw) -> dict:
    """The single owner's full run: everything the forward split must reproduce."""
    identities = []
    receipt = _run(root, monkeypatch, identities=identities, **kw)
    space = adjoint_space(root)
    tail = receipt["checkpoints"][0]["boundary"]
    return {
        "receipt": receipt,
        "sources": {"bind_identity": identities[-1]},
        "chain_state": chain_state_path(space).read_bytes(),
        "forward_entries": _forward_entries(root),
        "entries": _entries(root),
        "checkpoints": {record["boundary"]: (
            json.loads((checkpoint_directory(space, record["boundary"])
                        / "checkpoint.json").read_text()),
            _checkpoint_files(root, record["boundary"]),
            _members(root, record["boundary"]))
            for record in receipt["checkpoints"]},
        "tail": tail,
    }


def _forward_prep(root, monkeypatch, ranges=RANGES, **kw):
    return _run(root, monkeypatch, forward_split={"role": "prep", "ranges": ranges}, **kw)


def _forward_quantum(root, monkeypatch, samples, **kw):
    return _run(root, monkeypatch, forward_split={"role": "quantum", "samples": samples},
                **kw)


def _forward_round(root, monkeypatch, *, ranges=RANGES, **kw):
    prep = _forward_prep(root, monkeypatch, ranges=ranges, **kw)
    receipts = [_forward_quantum(root, monkeypatch, samples, **kw) for samples in ranges]
    joined = _forward().join_forward_split(adjoint_space(root))
    return prep, receipts, joined
