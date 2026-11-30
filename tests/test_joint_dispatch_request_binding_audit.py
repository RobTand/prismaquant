import hashlib
import json

import pytest

from prismaquant.cost_stage_checkpoint import canonical_json_sha256
from prismaquant.joint_adjoint_slices import stage_a_slice, write_adjoint_slice
from prismaquant.joint_campaign_ledger import new_quantum_record
from tools import dispatch_joint_quanta as dispatch


def _entry(path):
    return {"name": path.rsplit("/", 1)[-1].removesuffix(".pt"), "path": path,
            "sha256": hashlib.sha256(path.encode()).hexdigest(), "file_bytes": 4096}


@pytest.fixture(scope="module")
def receipt_json():
    assert dispatch.ADJOINT_SCHEMA == "prismaquant.joint_adjoint_capture.v1"
    generation = "fixture-generation"
    session = {"generation": generation, "run_identity_sha256": "ab" * 32}
    directory = "/fixture/adjoint/exact-boundaries"
    boundaries, checkpoints = [3, 2, 1], []
    for boundary in boundaries:
        entries = f"/fixture/adjoint/checkpoints/boundary-{boundary:03d}/entries"
        checkpoint = {
            "schema": "prismaquant.joint_adjoint_checkpoint.v1", "boundary": boundary,
            "session": dict(session, kind="adjoint_checkpoint"),
            "activation_entries": [_entry(f"{entries}/cotangent-{probe}-{batch}.pt")
                                   for probe in range(2) for batch in range(2)],
            "shared_state_entries": [_entry(f"{entries}/shared-{batch}.pt") for batch in range(2)],
        }
        checkpoint["cotangent_sha256"] = canonical_json_sha256(checkpoint, where="adjoint checkpoint")
        checkpoints.append(checkpoint)
    return json.dumps({
        "schema": dispatch.ADJOINT_SCHEMA, "status": "complete",
        "run_identity": {"plan_sha256": "a" * 64, "prepared_sha256": "b" * 64,
                         "campaign_scope": {"campaign": "dispatch-fixture", "layers": [0, 1, 2]}},
        "stride": {"value": 1, "source": None, "boundaries": boundaries, "max_chain_layers": 0},
        "boundary_storage": {"session": session, "policy": {"prefetch_batches": 1},
                             "directory": directory},
        "boundary_entries": {
            str(layer): [_entry(f"{directory}/{generation}/entries/boundary-{batch}-{layer}-at-{layer}.pt")
                         for batch in range(2)] for layer in range(3)},
        "checkpoints": checkpoints,
    })


def _write_records(tmp_path, receipt_json):
    proof = json.loads(receipt_json)
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    campaign = {**proof["run_identity"], "plan_path": str(plan),
                "prepared_path": "/fixture/prepare/prepared.json",
                "read_manifest_sha256": "d" * 64,
                "unit_roster_sha256": hashlib.sha256(b"roster\n").hexdigest()}
    records, slices = tmp_path / "records", tmp_path / "slices"
    records.mkdir()
    slices.mkdir()
    for layer in range(3):
        quantum = f"layer-{layer:03d}"
        size = 1024 * (layer + 1)
        manifest = slices / f"{quantum}.data-manifest.json"
        wire = json.dumps({"slice": quantum}).encode()
        manifest.write_bytes(wire)
        slice_path = tmp_path / "adjoint-slices" / f"{quantum}.json"
        slice_sha = write_adjoint_slice(slice_path, stage_a_slice(proof, layer), layer=layer)
        record = new_quantum_record(
            layer=layer, campaign=campaign,
            read_set={"manifest_path": str(manifest), "manifest_sha256": hashlib.sha256(wire).hexdigest(),
                      "source_phase": {"name": f"layer-{layer}", "start_bytes": 0, "end_bytes": size}},
            chunks=[{"name": f"{quantum}-chunk-000", "start_bytes": 0, "end_bytes": size}],
            windows=[{"window_index": 0, "names": []}],
            output_space={"root": f"layer-quanta/{quantum}"},
            adjoint={"checkpoint_boundary": layer + 1, "chain_layers": [],
                     "slice_path": str(slice_path), "slice_sha256": slice_sha})
        (records / f"{quantum}.json").write_text(json.dumps(record))
    return records


@pytest.mark.parametrize('changed', [False, True])
def test_terminal_reuse_binds_the_current_request(tmp_path, monkeypatch, receipt_json, changed):
    receipt = tmp_path / 'receipt.json'
    receipt.write_text(receipt_json)
    records_dir = _write_records(tmp_path, receipt_json)
    spec = tmp_path / 'spec.json'
    spec.write_text(json.dumps({"container": {"image": "sha256:" + "0" * 64}, "env": {}}))
    monkeypatch.setattr(dispatch, "SPEC_PATH", spec)
    argv = ["--timeout-s", "3600", "--records", str(records_dir),
            "--output-root", str(tmp_path / "out"), "--adjoint-receipt", str(receipt),
            "--force-unverified-pilot"]
    gateway = dispatch.FakeGateway(terminal=True)
    assert dispatch.main(argv, _gateway=gateway) == 0
    assert [entry["quantum_id"] for entry in gateway.submitted] == ["layer-002", "layer-001", "layer-000"]
    gateway.submitted.clear()
    if changed:
        path = records_dir / 'layer-000.json'
        record = json.loads(path.read_text())
        manifest = record['read_set']
        source = tmp_path / 'slices' / 'layer-000.data-manifest.json'
        source.write_text(json.dumps({'slice': 'layer-000', 'revision': 2}))
        manifest['manifest_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
        record.pop('identity_sha256')
        record['identity_sha256'] = canonical_json_sha256(record, where="revised request fixture")
        path.write_text(json.dumps(record))
    assert dispatch.main(argv, _gateway=gateway) == (3 if changed else 0)
    assert gateway.submitted == []
