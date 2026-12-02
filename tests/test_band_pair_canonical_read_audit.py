"""Driver read accounting, with no live fleet or D32 admission claim.

The real consumer_role and shared whole-file refusal run. Original checkpoint
entries come from real checkpoint writers and a digest-checked bound Stage A
slice. Handoff authentication, reconstructed planes, progress, stage lookup and
final serving summary remain setup doubles. Both the old generation control and
the declared checkpoint target are watched for real canonical Path.read_bytes.
"""
import hashlib
import json
from pathlib import Path

import pytest
import torch

from tools import band_serial_handoff_live_pair as pair_driver
from prismaquant import calibration_data, joint_quantum_handoff
from prismaquant import residency_map, staged_whole_file
from prismaquant.staged_tier_policy import TierPolicyRefused
from prismaquant.joint_adjoint_slices import load_adjoint_slice
from prismaquant.joint_adjoint_checkpoints import exact_entry_record, write_adjoint_checkpoint
from prismaquant.joint_layer_quanta import (
    ADJOINT_CAPTURE_SCHEMA, adjoint_binding_fields, bind_adjoint_slice, layer_quanta,
)
from prismaquant.perturbed_x_cache import write_exact_activation_cache_entry

N_PROBES, N_BATCHES, PREFETCH_BATCHES = 2, 3, 2
STRIDED = [2, 4]
SESSION = {"generation": "fixture-gen-862", "run_identity_sha256": "cd" * 32}


def test_prepare_keeps_the_recorded_head_bytes(tmp_path, monkeypatch):
    import dispatch_joint_quanta as dispatch

    template = tmp_path / "template.json"
    template.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(dispatch, "handoff_template_path", lambda *args, **kwargs: template)
    root = tmp_path / "pair"
    pair = pair_driver.prepare(root, "nvme")
    first_frame = bytes.fromhex("d21b1f601332d4914f3969e0e289f02104d17c3de2f7d37e39df4a6e663d9fa0")
    assert Path(pair["head"]["path"]).read_bytes() == first_frame * 128
    assert pair["head"]["sha256"] == "5e92db1fc5bbfe5d722d6a0f2b576c7ce75e330414a9b44dbf0efd7217aec539"
    with pytest.raises(SystemExit, match="is not empty"):
        pair_driver.prepare(root, "nvme")


def _tiny_parent():
    entries = [{"path": "/fixture/model/shard-h.pt", "offset": 0,
                "bytes": 100, "sha256": None}]
    phases = [{"name": "head", "bytes": 100, "cumulative_bytes": 100}]
    total = 100
    for layer in range(4):
        entries.append({"path": f"/fixture/model/shard-l{layer}.pt",
                        "offset": 0, "bytes": 200, "sha256": None})
        total += 200
        phases.append({"name": f"layer-{layer}", "bytes": 200,
                       "cumulative_bytes": total})
    return {"schema": "prismaquant.prismabuild.data_manifest.v1",
            "mount_prefix": "/mnt/shared",
            "entries": entries, "entry_count": len(entries),
            "total_bytes": total,
            "annotations": {
                "campaign_scope": {"fixture": "exec-862"},
                "layers": list(range(4)),
                "phases": phases}}


def _tiny_records(tmp_path):
    """Actual layer_quanta records (with identity/chunks/read_set)."""
    parent = _tiny_parent()
    prepared = {"formats_by_qname": {
        f"model.layers.{layer}.mlp.gate_proj": {} for layer in range(4)}}
    out = layer_quanta(
        {"model": "/fixture/model", "output_root": str(tmp_path / "run"),
         "distributed_campaign": {}},
        prepared, parent, chunk_target_bytes=200, stride=2,
        output_root=str(tmp_path / "run"),
        plan_path=str(tmp_path / "plan.json"),
        plan_sha256="0" * 64, prepared_path=str(tmp_path / "prep.json"),
        prepared_sha256="1" * 64, parent_manifest_sha256="2" * 64,
        window_partition={"windows_by_layer": {str(n): 2 for n in range(4)}},
        ram_window_gib=160, max_resident_consumers=2)
    return {row["layer"]: row for row in out["records"]}


def _write_boundary(space, boundary, batch):
    ref = write_exact_activation_cache_entry(
        space / "entries",
        f"boundary-{batch}-{boundary}-at-{boundary}",
        torch.zeros(2, 4),
        identity={"session": dict(SESSION),
                  "slot": f"boundary-{batch}-{boundary}", "kind": "boundary",
                  "coordinates": {"batch": batch, "boundary": boundary,
                                  "probe": None}},
        max_tensor_bytes=1 << 20, max_file_bytes=1 << 20)
    return exact_entry_record(ref)


def _tiny_receipt(tmp_path, campaign):
    space = tmp_path / "adjoint"
    (space / "entries").mkdir(parents=True, exist_ok=True)
    boundary_entries = {}
    for boundary in (1, 2, 3):
        boundary_entries[str(boundary)] = [
            _write_boundary(space, boundary, batch)
            for batch in range(N_BATCHES)]
    checkpoints = []
    for boundary in STRIDED:
        checkpoints.append(write_adjoint_checkpoint(
            space, boundary=boundary,
            session={"generation": SESSION["generation"],
                     "kind": "adjoint_checkpoint",
                     "run_identity_sha256": SESSION["run_identity_sha256"]},
            cotangents={(p, b): torch.zeros(2, 4) for p in range(N_PROBES)
                        for b in range(N_BATCHES)},
            shared_adjoint={(p, b): {"scale": 1.0} for p in range(N_PROBES)
                            for b in range(N_BATCHES)},
            shared_pass={b: {"mask": [0, 1]} for b in range(N_BATCHES)}))
    return {
        "schema": ADJOINT_CAPTURE_SCHEMA,
        "run_identity": {"plan_sha256": campaign["plan_sha256"],
                         "prepared_sha256": campaign["prepared_sha256"],
                         "campaign_scope": campaign["campaign_scope"]},
        "stride": {"value": 2, "source": None, "boundaries": sorted(STRIDED, reverse=True),
                   "max_chain_layers": 1},
        "boundary_storage": {
            "session": dict(SESSION),
            "policy": {"prefetch_batches": PREFETCH_BATCHES},
            "directory": str(space / "entries")},
        "boundary_entries": boundary_entries,
        "checkpoints": checkpoints,
        "status": "complete",
    }


def _bind_slice(record, receipt, slice_dir, checkpoints=STRIDED):
    """Re-seal ``record`` bound to its stage-A slice (PQ #993).

    The slice file lands under ``slice_dir`` as its canonical bytes, where
    the dispatcher's slice gate reads it.
    """
    from prismaquant.joint_adjoint_slices import write_adjoint_slice
    from prismaquant.joint_layer_quanta import canonical_sha256
    campaign = record["campaign"]
    adjoint_slice, _ = bind_adjoint_slice(
        receipt, record["layer"], plan_sha256=campaign["plan_sha256"],
        prepared_sha256=campaign["prepared_sha256"],
        scope=campaign["campaign_scope"], checkpoints=checkpoints)
    slice_path = Path(slice_dir) / f"{record['quantum_id']}.json"
    write_adjoint_slice(slice_path, adjoint_slice, layer=record["layer"])
    adjoint = {key: value for key, value in record["adjoint"].items()
               if key != "receipt_sha256"}
    adjoint.update(adjoint_binding_fields(adjoint_slice, slice_path=str(slice_path)))
    record = {key: value for key, value in dict(record, adjoint=adjoint).items()
              if key != "identity_sha256"}
    record["identity_sha256"] = canonical_sha256(record, where="fixture")
    return record


@pytest.fixture(scope="module")
def checkpoint_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("band-pair-checkpoints")
    records = _tiny_records(root)
    return records, _tiny_receipt(root, records[2]["campaign"])


@pytest.fixture(autouse=True)
def owned_execution_context(monkeypatch):
    from prismaquant import native_results
    monkeypatch.setattr(native_results, "execution_context", lambda: {"fixture": "nonqualifying CPU control"})


@pytest.fixture
def observed_consumer(tmp_path, monkeypatch, checkpoint_inputs):
    head = tmp_path / "head.bin"
    head_bytes = b"independently bound setup head"
    head.write_bytes(head_bytes)
    handoff = tmp_path / "handoff.json"
    generation = tmp_path / "generation.json"
    generation.write_bytes(b'{"generation":"fixture-not-in-reader-manifest"}')
    records, receipt = checkpoint_inputs
    consumer = _bind_slice(records[2], receipt, tmp_path / "adjoint-slices")
    adjoint_slice = load_adjoint_slice(
        consumer["adjoint"]["slice_path"], consumer["adjoint"]["slice_sha256"],
        layer=2, checkpoint_boundary=4,
    )
    entry = adjoint_slice["checkpoint"]["activation_entries"][0]
    undeclared = Path(entry["path"])
    assert hashlib.sha256(undeclared.read_bytes()).hexdigest() == entry["sha256"]
    assert undeclared.stat().st_size == entry["file_bytes"]
    watched = {undeclared, generation}
    owners = tmp_path / "owners.pt"
    events = []
    read_bytes = Path.read_bytes

    def observe_read(path):
        if path in watched:
            events.append("canonical_payload_open")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", observe_read)

    class Resolver:
        def staged_read(self, path, **_kwargs):
            if Path(path) == head:
                return {"sha256": hashlib.sha256(head_bytes).hexdigest()}
            assert Path(path) in watched
            if Path(path) == undeclared:
                assert _kwargs["expected_sha256"] == entry["sha256"]
            events.append("strict_undeclared_lookup")
            return None

    monkeypatch.setattr(residency_map, "residency_resolver", lambda: Resolver())

    def head_entry(_resolver, path, _entry, *, label):
        assert Path(path) == head and label == "calibration"
        return head_bytes

    monkeypatch.setattr(staged_whole_file, "read_staged_entry", head_entry)
    monkeypatch.setattr(pair_driver, "_load", lambda _root: ({
        "head": {"path": str(head), "sha256": hashlib.sha256(head_bytes).hexdigest()},
        "n_probes": N_PROBES, "n_batches": N_BATCHES,
    }, {"consumer": consumer}))
    monkeypatch.setattr(pair_driver, "_slice", lambda _record: adjoint_slice)
    monkeypatch.setattr(pair_driver, "_bind_staged", lambda _digest: None)
    monkeypatch.setattr(joint_quantum_handoff, "load_quantum_handoff",
                        lambda *_args, **_kwargs: {"owner_states": {"path": str(owners)}})
    monkeypatch.setattr(joint_quantum_handoff, "require_band_serial_readset",
                        lambda *_args, **_kwargs: None)
    monkeypatch.setattr(joint_quantum_handoff, "load_handoff_inputs",
                        lambda *_args, **_kwargs: (
                            {(p, b): torch.full((2, 4), 10.0 * p + b)
                             for p in range(N_PROBES) for b in range(N_BATCHES)},
                            {(p, b): {"scale": float(p + b)}
                             for p in range(N_PROBES) for b in range(N_BATCHES)},
                            {b: {"mask": [0, 1]} for b in range(N_BATCHES)},
                        ))
    monkeypatch.setattr(joint_quantum_handoff, "handoff_read_entries",
                        lambda *_args: [{"path": str(owners)}])
    monkeypatch.setattr(pair_driver, "_serving", lambda paths: {
        "served": {str(path): ["stage"] for path in paths},
        "resolver": {"bytes_from_pool": 0}, "tier_bytes": 123, "read_bytes": 123,
    })
    return tmp_path, handoff, undeclared, entry["sha256"], events


def test_consumer_negative_control_never_opens_canonical_payload(
        observed_consumer, capsys):
    root, handoff, _undeclared, _digest, events = observed_consumer
    rc = pair_driver.consumer_role(root, "a" * 64, str(handoff), "b" * 64)
    payload = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert rc == 0 and payload["checks"]["undeclared_refused"] is True
    assert payload["checks"]["no_pool_bytes"] is True
    assert events.count("strict_undeclared_lookup") == 1
    assert "canonical_payload_open" not in events, events


def test_shared_reader_refuses_undeclared_path_before_canonical_open(observed_consumer):
    _root, _handoff, undeclared, digest, events = observed_consumer
    with pytest.raises(TierPolicyRefused, match="readset-not-staged"):
        calibration_data._read_calibration_payload(undeclared, expected_sha256=digest)
    assert events == ["strict_undeclared_lookup"]



_REAL_SLICE_READER = pair_driver._slice


@pytest.mark.parametrize("tampered", [False, True], ids=["authentic-slice", "altered-slice"])
def test_real_consumer_admits_only_the_bound_checkpoint_slice(
        observed_consumer, monkeypatch, capsys, tampered):
    from prismaquant.joint_adjoint_slices import AdjointSliceRefused

    root, handoff, _undeclared, _digest, events = observed_consumer
    consumer = pair_driver._load(root)[1]["consumer"]
    monkeypatch.setattr(pair_driver, "_slice", _REAL_SLICE_READER)
    if tampered:
        path = Path(consumer["adjoint"]["slice_path"])
        document = json.loads(path.read_bytes())
        entry = document["checkpoint"]["activation_entries"][0]
        original = entry["sha256"]
        entry["sha256"] = ("1" if original[0] == "0" else "0") + original[1:]
        path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
        with pytest.raises(AdjointSliceRefused, match="digest"):
            pair_driver.consumer_role(root, "a" * 64, str(handoff), "b" * 64)
        assert events == []
    else:
        assert pair_driver.consumer_role(root, "a" * 64, str(handoff), "b" * 64) == 0
        report = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert report["checks"]["undeclared_refused"] is True
        assert report["checks"]["no_pool_bytes"] is True


@pytest.mark.parametrize("tampered", [False, True], ids=["authentic-producer-slice", "altered-producer-slice"])
def test_real_producer_checks_slice_before_staged_work(
        tmp_path, monkeypatch, tampered, checkpoint_inputs):
    from prismaquant.joint_adjoint_slices import AdjointSliceRefused

    records, receipt = checkpoint_inputs
    producer = _bind_slice(records[3], receipt, tmp_path / "adjoint-slices")
    if tampered:
        path = Path(producer["adjoint"]["slice_path"])
        path.write_bytes(path.read_bytes() + b"\n")
    monkeypatch.setattr(pair_driver, "_load", lambda root: ({}, {"producer": producer}))
    reached = []

    class StagedWorkBoundary(Exception):
        pass

    def stop_before_staged_work(digest):
        reached.append(digest)
        raise StagedWorkBoundary

    monkeypatch.setattr(pair_driver, "_bind_staged", stop_before_staged_work)
    if tampered:
        with pytest.raises(AdjointSliceRefused, match="digest"):
            pair_driver.producer_role(tmp_path, "a" * 64)
        assert reached == []
    else:
        with pytest.raises(StagedWorkBoundary):
            pair_driver.producer_role(tmp_path, "a" * 64)
        assert reached == ["a" * 64]
