"""Actual admission/ownership regressions found by the independent review."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import json
from pathlib import Path

import pytest
import torch

import prismaquant.joint_adjoint_checkpoints as cp
from prismaquant.streamed_boundary_artifacts import BOUNDARY_STORAGE_SCHEMA, StreamedBoundaryArtifacts

BOUNDARY = 5


def _tensors():
    return {(0, 0): torch.arange(16, dtype=torch.float32).reshape(4, 4),
            (1, 0): torch.full((2, 2), 3.0)}


def _write_checkpoint(space, session, cotangents, **ownership):
    return cp.write_adjoint_checkpoint(
        space, boundary=BOUNDARY, session=session, cotangents=cotangents,
        shared_adjoint={(0, 0): {"w": torch.zeros(2)}, (1, 0): {"w": torch.ones(3)}},
        shared_pass={0: {"tag": "a"}}, **ownership)


@contextmanager
def _referenced(root):
    space = cp.adjoint_space(root)
    policy = dict(schema=BOUNDARY_STORAGE_SCHEMA, directory=str(cp.boundary_entry_directory(space)),
                  max_resident_bytes=1 << 22, max_auxiliary_bytes=1 << 20,
                  max_artifact_bytes=1 << 24, prefetch_batches=2)
    with StreamedBoundaryArtifacts(policy) as owner:
        owner.bind({"fixture": "referenced-checkpoint"}, n_probes=2)
        references = {(probe, batch): owner.write(tensor, batch_index=batch,
                      boundary_index=BOUNDARY, probe_index=probe)
                      for (probe, batch), tensor in _tensors().items()}
        session = dict(owner.session, kind="adjoint_checkpoint")
        yield space, _write_checkpoint(space, session, references, owner=owner, referenced=True)


@pytest.fixture(scope="module")
def referenced_manifest(tmp_path_factory):
    with _referenced(tmp_path_factory.mktemp("referenced")) as (_, record):
        yield cp.checkpoint_manifest_bytes(record)


@pytest.fixture(scope="module")
def copied_checkpoint(tmp_path_factory):
    space = cp.adjoint_space(tmp_path_factory.mktemp("copied"))
    session = dict(generation="a" * 32, kind="adjoint_checkpoint", run_identity_sha256="b" * 64)
    record = _write_checkpoint(space, session, _tensors())
    return space, cp.checkpoint_manifest_bytes(record)


@pytest.fixture
def writable_checkpoint(tmp_path):
    with _referenced(tmp_path) as checkpoint:
        yield checkpoint


@pytest.mark.parametrize("field", ["shape", "dtype", "tensor_bytes", "schema"])
def test_metadata_mismatch_refuses_at_construction(referenced_manifest, field):
    record = json.loads(referenced_manifest)
    metadata = record["activation_entries"][0]["metadata"]
    metadata[field] = {"shape": [1], "dtype": "torch.int8",
                       "tensor_bytes": 1, "schema": "unknown"}[field]
    with pytest.raises(ValueError):
        cp.CheckpointIncoming(record, n_probes=2, n_batches=1)


def test_valid_copied_checkpoint_retains_canonical_slots_and_exact_operands(copied_checkpoint):
    space, manifest = copied_checkpoint
    record = json.loads(manifest)
    incoming = cp.CheckpointIncoming(record, n_probes=2, n_batches=1)
    slots, tensors = [], _tensors()
    cp.load_adjoint_checkpoint(
        space, record, stream_incoming=True,
        cotangent_factory=lambda rows: slots.extend(rows) or {})
    assert [row["name"] for row in slots] == ["cotangent-0-0", "cotangent-1-0"]
    for probe in range(2):
        with incoming.open(probe, max_resident_bytes=128,
                           residency_check=lambda n: None) as stream:
            (value,) = stream.take([(probe, 0)])
            assert torch.equal(value, tensors[probe, 0])


@pytest.mark.parametrize("dev_mode", ["0", "1", None])
@pytest.mark.parametrize("field", ["slot", "kind", "coordinates"])
def test_copied_metadata_identity_refuses_before_payload(copied_checkpoint, monkeypatch,
                                                       field, dev_mode):
    # Dev mode must enforce identity within the record.
    if dev_mode is None:
        monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)
    else:
        monkeypatch.setenv("PRISMAQUANT_DEV_MODE", dev_mode)
    _, manifest = copied_checkpoint
    record = json.loads(manifest)
    row = record["activation_entries"][0]
    row["metadata"]["identity"][field] = {
        "slot": "foreign", "kind": "foreign", "coordinates": {"probe": 1, "batch": 0},
    }[field]
    with pytest.raises(ValueError):
        cp.CheckpointIncoming(record, n_probes=2, n_batches=1)


@pytest.mark.parametrize("exposure", ["record", "entries", "session"])
def test_validated_snapshot_cannot_be_redirected_after_construction(referenced_manifest, exposure):
    record = json.loads(referenced_manifest)
    incoming = cp.CheckpointIncoming(record, n_probes=2, n_batches=1)
    if exposure == "record":
        row = record["activation_entries"][0]
        row.clear()
        row.update(copy.deepcopy(record["activation_entries"][1]))
    elif exposure == "entries":
        row = incoming.entries(0)[0]
        row.clear()
        row.update(incoming.entries(1)[0])
    else:
        incoming.session["generation"] = "foreign"
    expected = _tensors()[0, 0]
    with incoming.open(0, max_resident_bytes=128, residency_check=lambda n: None) as stream:
        (value,) = stream.take([(0, 0)])
        assert torch.equal(value, expected), "validated row redirected to another operand"
        assert stream.layout((0, 0)) == (tuple(expected.shape), expected.dtype)


@pytest.mark.parametrize("dimension", ["float", "bool"])
@pytest.mark.parametrize("consumer", ["adapter", "loader"])
def test_metadata_dimensions_require_exact_positive_ints(writable_checkpoint, dimension, consumer):
    space, original = writable_checkpoint
    # A valid control must construct first: a generic serializer failure must
    # not accidentally qualify the rejection cases below.
    cp.CheckpointIncoming(original, n_probes=2, n_batches=1)
    record = copy.deepcopy(original)
    if dimension == "float":
        row = record["activation_entries"][0]
        row["metadata"]["shape"] = [float(n) for n in row["shape"]]
    else:
        row = record["activation_entries"][1]
        assert row["tensor_bytes"] == 16
        row["shape"] = [1, 4]
        row["metadata"]["shape"] = [True, 4]
    calls = []
    with pytest.raises((ValueError, RuntimeError)):
        if consumer == "adapter":
            cp.CheckpointIncoming(record, n_probes=2, n_batches=1)
        else:
            manifest = cp.checkpoint_manifest_entry(record)
            Path(manifest["path"]).write_bytes(cp.checkpoint_manifest_bytes(record))
            cp.load_adjoint_checkpoint(space, record, stream_incoming=True,
                                       cotangent_factory=lambda rows: calls.append(list(rows)) or {})
    assert calls == [], "non-integer metadata dimensions reached reservation"


@pytest.mark.parametrize("field", ["tensor_bytes", "metadata_shape"])
def test_standalone_stream_loader_refuses_before_factory_with_matching_manifest(writable_checkpoint, field):
    space, record = writable_checkpoint
    row = record["activation_entries"][0]
    if field == "tensor_bytes":
        row["tensor_bytes"] += 1
    else:
        row["metadata"]["shape"] = [1]
    # Update the manifest to match the altered receipt and reach row validation.
    manifest = cp.checkpoint_manifest_entry(record)
    Path(manifest["path"]).write_bytes(cp.checkpoint_manifest_bytes(record))
    calls = []
    with pytest.raises((ValueError, RuntimeError)):
        cp.load_adjoint_checkpoint(space, record, stream_incoming=True,
                                   cotangent_factory=lambda rows: calls.append(list(rows)) or {})
    assert calls == [], "invalid layout reached destination reservation"
