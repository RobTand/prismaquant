"""Extracted fixtures from tests/test_stage_a_chain_split.py (auto-split to avoid test-to-test imports)."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from prismaquant.joint_adjoint_checkpoints import adjoint_space, checkpoint_directory, unpack_shared_states
from tests.dag_fixtures.stage_a_chain_resume import N_PROBES, _at, _interrupted, _resume, _run


N_BATCHES = 5


RANGES = [[0, 2], [2, 5]]


def join_split_checkpoint(*args, **kwargs):
    from prismaquant.stage_a_chain_split import join_split_checkpoint as join
    return join(*args, **kwargs)


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _checkpoint_files(root, boundary) -> dict:
    """Every byte a sealed checkpoint is: its own files and the entries it names."""
    directory = checkpoint_directory(adjoint_space(root), boundary)
    record = json.loads((directory / "checkpoint.json").read_text())
    files = {str(path.relative_to(root)): _sha(path)
             for path in sorted(directory.rglob("*")) if path.is_file()}
    for row in record["activation_entries"]:
        files[str(Path(row["path"]).relative_to(root))] = _sha(row["path"])
    return files


def _members(root, boundary) -> dict:
    directory = checkpoint_directory(adjoint_space(root), boundary)
    payload = (directory / "entries" / "shared-states.pack").read_bytes()
    return {name: bytes(member) for name, member in unpack_shared_states(payload)}


def _windowed(root, regime) -> dict:
    """One fixture invocation's keywords under ``regime``.

    A ``window`` key reads the calibration in windows of that many rows: the
    fixture's own execution, with its boundary policy's window and resident
    cap scaled the way ``test_stage_a_chain_resume`` scales them for two.
    """
    regime = dict(regime)
    window = regime.pop("window", None)
    if window is None:
        return regime
    from tests.dag_fixtures.joint_cost_quantum_runtime import _boundary_policy, _execution

    execution = _execution(root)
    policy = _boundary_policy(root / "boundaries", window=window)
    policy["max_resident_bytes"] = window * (1 + N_PROBES) * 256 + 256
    execution["boundary_storage"] = policy
    return {**regime, "execution": execution}


def _prep(root, monkeypatch, *, through=2, ranges=RANGES, resume_from=4, **kw):
    return _run(root, monkeypatch, chain_resume=_resume(root, resume_from=resume_from),
                chain_split={"role": "prep", "through": through, "ranges": ranges}, **kw)


def _quantum(root, monkeypatch, samples, *, through=2, resume_from=4, digest_layer=None,
             **kw):
    return _run(root, monkeypatch, chain_resume=_resume(root, resume_from=resume_from),
                chain_split={"role": "quantum", "through": through, "samples": samples,
                             "digest_layer": digest_layer}, **kw)


def _split_round(root, monkeypatch, *, regime, ranges=RANGES, writes=None):
    """Interrupt after checkpoint 4, prep, run both quanta, join at 2."""
    _interrupted(root, monkeypatch, interrupt=_at(3, 1, 2), **_windowed(root, regime))
    prep = _prep(root, monkeypatch, ranges=ranges, **_windowed(root, regime))
    receipts = [_quantum(root, monkeypatch, samples, writes=writes,
                         **_windowed(root, regime))
                for samples in ranges]
    record = join_split_checkpoint(adjoint_space(root), 2, n_probes=N_PROBES,
                                   n_batches=N_BATCHES)
    return prep, receipts, record
