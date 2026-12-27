"""Every GPU-row entry point refuses an uncovered source shard (PQ #1392).

#1374 (PR #1391) made ``build_streamed_model_identity`` refuse, before it
hashes a byte, when neither the identity cache nor the CPU-only identity
quantum's digest proof covers a shard -- but only the ``joint_aura``
reference pass passed the arguments. Stage A, Stage B and the sample-parallel
worker source cache still hashed the whole source under a GPU reservation.
Each now builds its identity through one shared helper
(``joint_statistics_replay.source_identity_proof_kwargs``). Per entry point:

* an uncovered source refuses with no payload byte hashed, and
* a covered source reproduces the identity a full hash produces.

The fixture shards are tiny local files; payload hashing is patched to refuse
or count, and nothing reads model bytes.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prismaquant import streamed_model_identity as cs_identity

REFUSAL = (r"would hash 196608 bytes across 2 shard\(s\).*"
           r"Run build_source_digest_cache on a CPU and bind the proof as source_digest_cache\.")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("identity-source")
    shards = []
    weight_map = {}
    for name, payload in (("model-00001-of-00002.safetensors", b"a" * 65536),
                          ("model-00002-of-00002.safetensors", b"b" * 131072)):
        path = root / name
        path.write_bytes(payload)
        shards.append((name, path))
        weight_map[f"{name[:14]}.weight"] = name
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}))
    (root / "config.json").write_text(json.dumps({"model_type": "fixture"}))
    return root, tuple(shards)


def _runner(shards):
    return SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(
            to_dict=lambda: {"model_type": "fixture"})),
        context=SimpleNamespace(
            weight_ckpt={},
            weight_shard={name: str(path) for name, path in shards}))


@pytest.fixture
def refuse_payload_hashes(monkeypatch):
    real = cs_identity._file_sha256

    def _hash(path):
        if str(path).endswith(".safetensors"):
            raise AssertionError(f"payload hash called for {path}")
        return real(path)
    monkeypatch.setattr(cs_identity, "_file_sha256", _hash)


@pytest.fixture(scope="module")
def source_proof(checkpoint, tmp_path_factory):
    from prismaquant.joint_statistics_replay import build_source_digest_cache
    root, _ = checkpoint
    out = tmp_path_factory.mktemp("identity-proof") / "digests.json"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PRISMAQUANT_DEV_MODE", "0")
        receipt = build_source_digest_cache(str(root), out)
    assert receipt["sha256"] == cs_identity._file_sha256(out)
    json.loads(out.read_bytes())
    return out


def _binding(path):
    return {"path": str(path), "sha256": cs_identity._file_sha256(path)}


@pytest.fixture(scope="module")
def reference_identity(checkpoint):
    root, shards = checkpoint
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PRISMAQUANT_DEV_MODE", "0")
        return json.dumps(cs_identity.build_streamed_model_identity(_runner(shards), str(root)))


# -- Stage A ----------------------------------------------------------------

def test_stage_a_refuses_an_uncovered_source_before_hashing(
        checkpoint, tmp_path, refuse_payload_hashes):
    from prismaquant.joint_cost_stage_a import _stage_a_source_identity
    root, shards = checkpoint
    with pytest.raises(RuntimeError, match=REFUSAL):
        _stage_a_source_identity(
            _runner(shards), {"model": str(root)}, tmp_path / "id.json")


def test_stage_a_covered_source_reproduces_the_full_hash_identity(
        checkpoint, tmp_path, source_proof, reference_identity, refuse_payload_hashes):
    from prismaquant.joint_cost_stage_a import _stage_a_source_identity
    root, shards = checkpoint
    identity = _stage_a_source_identity(
        _runner(shards),
        {"model": str(root), "source_digest_cache": _binding(source_proof)},
        tmp_path / "id.json")
    assert identity == json.loads(reference_identity)


def test_stage_a_refuses_a_digest_proof_whose_bytes_changed(
        checkpoint, tmp_path, source_proof, refuse_payload_hashes):
    from prismaquant.joint_cost_stage_a import _stage_a_source_identity
    root, shards = checkpoint
    digests = tmp_path / "digests.json"
    digests.write_bytes(source_proof.read_bytes())
    binding = _binding(digests)
    digests.write_bytes(digests.read_bytes() + b" ")
    with pytest.raises(Exception, match="(?i)sha256|digest|differ|mismatch"):
        _stage_a_source_identity(
            _runner(shards), {"model": str(root), "source_digest_cache": binding},
            tmp_path / "id.json")


# -- Stage B ----------------------------------------------------------------

def test_stage_b_refuses_an_uncovered_source_before_hashing(
        checkpoint, tmp_path, refuse_payload_hashes):
    from prismaquant.joint_cost_quantum import _build_quantum_source_identity
    root, shards = checkpoint
    with pytest.raises(RuntimeError, match=REFUSAL):
        _build_quantum_source_identity(
            _runner(shards), {"model": str(root)}, run_dir=tmp_path / "run")


def test_stage_b_covered_source_reproduces_the_full_hash_identity(
        checkpoint, tmp_path, source_proof, reference_identity, refuse_payload_hashes):
    from prismaquant.joint_cost_quantum import _build_quantum_source_identity
    root, shards = checkpoint
    identity = _build_quantum_source_identity(
        _runner(shards),
        {"model": str(root), "source_digest_cache": _binding(source_proof)},
        run_dir=tmp_path / "run")
    assert identity == json.loads(reference_identity)


def test_stage_b_head_slice_carries_the_proof_as_declared_bytes(
        checkpoint, tmp_path, source_proof, reference_identity, refuse_payload_hashes):
    """On the head-slice path the proof arrives as head-file bytes."""
    from prismaquant.joint_cost_quantum import _build_quantum_source_identity
    root, shards = checkpoint
    identity = _build_quantum_source_identity(
        _runner(shards), {"model": str(root)}, run_dir=tmp_path / "run",
        digest_cache_bytes=source_proof.read_bytes())
    assert identity == json.loads(reference_identity)
    # ... and without those bytes the same call refuses.
    with pytest.raises(RuntimeError, match=REFUSAL):
        _build_quantum_source_identity(
            _runner(shards), {"model": str(root)}, run_dir=tmp_path / "run2")


def test_stage_b_head_role_list_names_the_digest_proof():
    from prismaquant.joint_stage_b_head import HEAD_FILE_ROLES
    assert "source_digest_cache" in HEAD_FILE_ROLES


# -- sample-parallel worker -------------------------------------------------
