"""Band-serial Stage B rows (PQ #996): the derived readset and the dispatch edge.

Four bound executable records on a two-band fixture (stride 2, checkpoints
2 and 4): band 4 holds layers 3 and 2, band 2 holds layers 1 and 0. Layer 3
hands its cotangent to layer 2, and layer 1 to layer 0.

The current dispatcher uses publication order: a producer row declares its
handoff as a produced output, and its consumer is published only after the
producer executed, reported complete and published a handoff the consumer
binds. Public origin-batch declarations are a separate integration contract;
this offline fixture does not establish that lifecycle. The consumer stages a readset
derived from its sealed chain manifest and that handoff, and the quantum
re-derives the same bytes before it reads.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for _entry in (ROOT, ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from prismaquant import joint_layer_quanta as jl  # noqa: E402
from prismaquant.streamed_boundary_artifacts import BOUNDARY_STORAGE_SCHEMA  # noqa: E402
from prismaquant.joint_adjoint_checkpoints import (  # noqa: E402
    exact_entry_record, write_adjoint_checkpoint)
from prismaquant.joint_quantum_handoff import (
    BAND_SERIAL_READSET_SCHEMA,
    HandoffEmitter,
    QuantumHandoffRefused,
    band_serial_manifest,
    band_serial_manifest_bytes,
    handoff_read_entries,
    load_quantum_handoff,
    require_band_serial_readset,
)
from prismaquant.joint_quantum_row import (HANDOFF_LOAD_PHASE)
from prismaquant.perturbed_x_cache import (  # noqa: E402
    write_exact_activation_cache_entry)
from test_quantum_executable_readset import (  # noqa: E402
    CALIB, N_BATCHES, N_PROBES, RENDER_PREREQ, SESSION, STRIDED,
    _bind_slice, _tiny_records,
)
from test_stageb_prepared_render_inputs import (  # noqa: E402
    _prepared_inputs, _render_files)
from staged_native_fixtures import native_staged_state
from prismaquant.joint_quantum_handoff import handoff_root
from prismaquant.readset_coverage import load_manifest  # noqa: E402

TIER = "ssd"
ARTIFACT_MAX = 1 << 24
PREFETCH = 2


@pytest.fixture(autouse=True)
def _offline_tier_policy(native_staged_state):
    """Own offline scientific fixture state without an executor SDK."""
    yield


@pytest.fixture(scope="module")
def band_inputs(tmp_path_factory):
    return _write_band_inputs(tmp_path_factory.mktemp("band-inputs"))


def _write_band_inputs(root):
    space = root / "adjoint"
    (space / "entries").mkdir(parents=True, exist_ok=True)
    zeros = torch.zeros(2, 4)
    boundary_entries = {}
    for boundary in (0, 1, 2, 3):
        rows = []
        for batch in range(N_BATCHES):
            reference = write_exact_activation_cache_entry(
                space / "entries", f"boundary-{batch}-{boundary}-at-{boundary}", zeros,
                identity={"session": dict(SESSION),
                          "slot": f"boundary-{batch}-{boundary}",
                          "kind": "boundary",
                          "coordinates": {"batch": batch, "boundary": boundary,
                                          "probe": None}},
                max_tensor_bytes=1 << 20, max_file_bytes=1 << 20)
            rows.append(exact_entry_record(reference))
        boundary_entries[str(boundary)] = rows
    checkpoints = [write_adjoint_checkpoint(
        space, boundary=boundary,
        session={"generation": SESSION["generation"],
                 "kind": "adjoint_checkpoint",
                 "run_identity_sha256": SESSION["run_identity_sha256"]},
        cotangents=dict.fromkeys(((p, b) for p in range(N_PROBES)
                                 for b in range(N_BATCHES)), zeros),
        shared_adjoint={(p, b): {"scale": 1.0} for p in range(N_PROBES)
                        for b in range(N_BATCHES)},
        shared_pass={b: {"mask": [0, 1]} for b in range(N_BATCHES)})
        for boundary in STRIDED]
    return _render_files(root), {
        "schema": jl.ADJOINT_CAPTURE_SCHEMA,
        "stride": {"value": 2, "source": None,
                   "boundaries": sorted(STRIDED, reverse=True),
                   "max_chain_layers": 1},
        "boundary_storage": {"session": dict(SESSION),
                             "policy": {"prefetch_batches": PREFETCH},
                             "directory": str(space / "entries")},
        "boundary_entries": boundary_entries,
        "checkpoints": checkpoints,
        "status": "complete",
    }


def _campaign(tmp_path, *, run_identity_extra=None, replay_mode=None, band_inputs=None):
    """Bound executable records for layers 0-3, with prepared inputs.

    ``replay_mode="spill"`` seals the records' read plans for the one-pass
    spill (PQ #1011), whose band-serial readset streams each probe's
    incoming plane in its spill phase (PQ #1143).
    """
    root = str(tmp_path / "run")
    records, parent = _tiny_records(tmp_path)
    files, original = band_inputs if band_inputs is not None else _write_band_inputs(tmp_path)
    receipt = copy.deepcopy(original)
    campaign = records[0]["campaign"]
    receipt["run_identity"] = {
        **{key: campaign[key] for key in ("plan_sha256", "prepared_sha256", "campaign_scope")},
        **(run_identity_extra or {}),
    }
    bound = {}
    production = None
    for record in records:
        record, _digest = _bind_slice(record, receipt, tmp_path / "adjoint-slices")
        if production is None:
            # Production capture files seal the campaign digests top-level
            # too; receipt-only fields, so the slice digest is unchanged.
            production = copy.deepcopy(receipt)
            production["plan_sha256"] = record["campaign"]["plan_sha256"]
            production["prepared_sha256"] = record["campaign"]["prepared_sha256"]
        prepared = _prepared_inputs(record, files)
        manifest = jl.build_quantum_executable_manifest(
            record, production, parent, strided_boundaries=STRIDED,
            n_probes=N_PROBES, calib=dict(CALIB),
            render_prerequisite=dict(RENDER_PREREQ), prepared_inputs=prepared,
            replay_mode=replay_mode)
        wire = jl.seal_manifest_bytes(manifest)
        path = Path(jl.bound_readset_directory(root)) / (
            f"{record['quantum_id']}.executable.json.gz")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(wire)
        bound[record["layer"]] = jl.bind_quantum_executable(
            record, production, parent, manifest=manifest,
            manifest_path=str(path),
            manifest_sha256=hashlib.sha256(wire).hexdigest(), output_root=root,
            strided_boundaries=STRIDED, n_probes=N_PROBES, calib=dict(CALIB),
            render_prerequisite=dict(RENDER_PREREQ), prepared_inputs=prepared,
            replay_mode=replay_mode)
    return bound, production


def _slice(record):
    return json.loads(Path(record["adjoint"]["slice_path"]).read_text())


def _sealed(record):
    block = record["executable_readset"]
    return json.loads(gzip.decompress(Path(block["manifest_path"]).read_bytes()))


class _Owner:
    def __init__(self, state):
        self.state = state

    def state_dict(self):
        return dict(self.state)


def _emit(record, *, shift=0.0, kernel=None):
    """Publish ``record``'s handoff as its final pass would (no PB owner).

    ``kernel`` names the KDA capture kernel of a kernel-mode producer
    (PQ #1214); its handoff then carries the kernel's name and identity.
    """
    emitter = HandoffEmitter(
        record=record, adjoint_slice=_slice(record),
        boundary_storage={"schema": BOUNDARY_STORAGE_SCHEMA,
                          "directory": "/unused", "max_resident_bytes": 1 << 24,
                          "max_auxiliary_bytes": 1 << 24,
                          "max_artifact_bytes": ARTIFACT_MAX,
                          "prefetch_batches": PREFETCH},
        capture_batch=1)
    plane = {(p, b): torch.full((2, 4), 10.0 * p + b + shift)
             for p in range(N_PROBES) for b in range(N_BATCHES)}
    owners = [[_Owner({"scale": float(p + b)}) for b in range(N_BATCHES)]
              for p in range(N_PROBES)]
    stamp = (None if kernel is None
             else {"name": kernel, "identity_sha256": "e" * 64})
    return emitter.emit(grad_plane=plane, cotangent_owners=owners,
                        n_probes=N_PROBES, n_batches=N_BATCHES,
                        kda_capture_kernel=stamp)


def _complete(record, published):
    """Write the producer's results and its complete status, as it would."""
    space = Path(record["output_space"]["root"])
    space.mkdir(parents=True, exist_ok=True)
    Path(record["output_space"]["results"]).write_text(json.dumps(
        {"quantum_id": record["quantum_id"], "passed": True,
         **({"handoff": published} if published is not None else {})}))
    (space / "status.json").write_text(json.dumps(
        {"quantum_id": record["quantum_id"],
         "identity_sha256": record["identity_sha256"], "status": "complete"}))


# -- the derived readset -----------------------------------------------------

def test_the_band_serial_readset_swaps_the_chain_for_the_handoff(tmp_path, band_inputs):
    bound, receipt = _campaign(tmp_path, band_inputs=band_inputs)
    published = _emit(bound[3])
    consumer = bound[2]
    handoff = load_quantum_handoff(published["path"], published["sha256"],
                                   record=consumer, adjoint_slice=_slice(consumer),
                                   kda_capture_kernel=None)
    sealed = _sealed(consumer)
    derived = band_serial_manifest(
        sealed, handoff, _slice(consumer)["checkpoint"],
        sealed_manifest_sha256=consumer["executable_readset"]["manifest_sha256"])

    names = [phase["name"] for phase in derived["read_plan"]["phases"]]
    sealed_names = [phase["name"] for phase in sealed["read_plan"]["phases"]]
    assert sealed_names[:4] == ["head", "checkpoint-load", "chain-003-source",
                                "chain-003-bound"]
    assert names == ["head", HANDOFF_LOAD_PHASE, *sealed_names[4:]]

    def rows(manifest, name):
        phase = next(p for p in manifest["read_plan"]["phases"] if p["name"] == name)
        return [manifest["entries"][index] for index in phase["entry_indices"]]

    # handoff-load stages exactly what load_handoff_inputs reads, in order.
    assert rows(derived, HANDOFF_LOAD_PHASE) == handoff_read_entries(
        handoff, _slice(consumer)["checkpoint"])
    # Bootstrap keeps the sealed rows, then stages its bound JSON record.
    record_path = Path(published["path"])
    assert rows(derived, "head") == [*rows(sealed, "head"), {
        "path": str(record_path), "offset": 0,
        "bytes": record_path.stat().st_size, "sha256": published["sha256"],
    }]
    # Every remaining kept phase stages the sealed bytes, unchanged.
    for name in sealed_names[4:]:
        assert rows(derived, name) == rows(sealed, name), name
    # No checkpoint cotangent and no chain boundary is staged any more.
    staged = {entry["path"] for entry in derived["entries"]}
    checkpoint_plane = {entry["path"] for entry in
                        _slice(consumer)["checkpoint"]["activation_entries"]}
    assert not staged & checkpoint_plane
    assert not staged & {entry["path"]
                         for entry in receipt["boundary_entries"]["3"]}
    assert staged >= {entry["path"] for entry in receipt["boundary_entries"]["2"]}
    # Prepared windows point at the same render files in the new index space.
    for sealed_window, window in zip(
            sealed["annotations"]["prepared_input"]["windows"],
            derived["annotations"]["prepared_input"]["windows"]):
        assert [derived["entries"][i] for i in window["entry_indices"]] == [
            sealed["entries"][i] for i in sealed_window["entry_indices"]]
    assert derived["annotations"]["band_serial"] == {
        "schema": BAND_SERIAL_READSET_SCHEMA,
        "sealed_manifest_sha256": consumer["executable_readset"]["manifest_sha256"],
        "handoff_sha256": handoff["handoff_sha256"],
        "producer": "layer-003",
        "generation": handoff["session"]["generation"],
        "replaced_phases": ["checkpoint-load", "chain-003-source",
                            "chain-003-bound"]}
    # Counts follow the entries; the chain annotations stay the record's.
    assert derived["annotations"]["chain_layers"] == [3]
    assert derived["entry_count"] == len(derived["entries"])
    assert derived["total_bytes"] == sum(e["bytes"] for e in derived["entries"])
    assert derived["read_plan"]["read_bytes"] == sum(
        phase["bytes"] for phase in derived["read_plan"]["phases"])
    assert len({(e["path"], e["offset"]) for e in derived["entries"]}) == len(
        derived["entries"])
    # Deterministic bytes: the dispatcher and the quantum derive the same wire.
    assert band_serial_manifest_bytes(
        consumer, handoff, _slice(consumer)["checkpoint"],
        output_root=tmp_path) == jl.seal_manifest_bytes(derived)


def test_the_quantum_refuses_a_staged_manifest_it_does_not_derive(tmp_path, band_inputs):
    bound, _receipt_doc = _campaign(tmp_path, band_inputs=band_inputs)
    published = _emit(bound[3])
    consumer = bound[2]
    checkpoint = _slice(consumer)["checkpoint"]
    handoff = load_quantum_handoff(published["path"], published["sha256"],
                                   record=consumer, adjoint_slice=_slice(consumer),
                                   kda_capture_kernel=None)
    wire = band_serial_manifest_bytes(consumer, handoff, checkpoint,
                                      output_root=tmp_path)
    require_band_serial_readset(
        consumer, handoff, checkpoint, output_root=tmp_path,
        data_manifest_sha256=hashlib.sha256(wire).hexdigest())
    for digest, match in (
            (None, "needs --data-manifest-sha256"),
            (consumer["executable_readset"]["manifest_sha256"],
             "not the band-serial readset"),
            (consumer["campaign"]["read_manifest_sha256"],
             "not the band-serial readset")):
        with pytest.raises(QuantumHandoffRefused, match=match):
            require_band_serial_readset(
                consumer, handoff, checkpoint, output_root=tmp_path,
                data_manifest_sha256=digest)
    legacy = {key: value for key, value in consumer.items()
              if key != "executable_readset"}
    with pytest.raises(QuantumHandoffRefused, match="executable rows"):
        band_serial_manifest_bytes(legacy, handoff, checkpoint,
                                   output_root=tmp_path)
    # A sealed manifest that no longer hashes to the record's digest.
    path = Path(consumer["executable_readset"]["manifest_path"])
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(QuantumHandoffRefused, match="does not hash"):
        band_serial_manifest_bytes(consumer, handoff, checkpoint,
                                   output_root=tmp_path)


def test_the_handoff_load_phase_stages_every_read_the_consumer_makes(
        tmp_path, band_inputs, monkeypatch):
    """Every file the consumer's head opens in handoff mode is staged in
    ``handoff-load``, in the order it is opened: a read outside the phase
    would open a pool path under a strict tier policy."""
    from prismaquant import joint_adjoint_checkpoints as checkpoints
    from prismaquant import joint_checkpoint_records
    from prismaquant.joint_quantum_handoff import load_handoff_inputs

    bound, _receipt_doc = _campaign(tmp_path, band_inputs=band_inputs)
    published = _emit(bound[3])
    consumer = bound[2]
    checkpoint = _slice(consumer)["checkpoint"]
    handoff = load_quantum_handoff(published["path"], published["sha256"],
                                   record=consumer, adjoint_slice=_slice(consumer),
                                   kda_capture_kernel=None)
    opened = []
    read_tensors = joint_checkpoint_records.read_exact_entry_tensors
    read_payload = checkpoints._read_shared_state_payload

    def spy_tensors(records, **kwargs):
        records = list(records)
        opened.extend(entry["path"] for entry in records)
        return read_tensors(records, **kwargs)

    def spy_payload(path, entry):
        opened.append(str(path))
        return read_payload(path, entry)

    monkeypatch.setattr(joint_checkpoint_records, "read_exact_entry_tensors", spy_tensors)
    monkeypatch.setattr(checkpoints, "_read_shared_state_payload", spy_payload)
    plane, owners, shared_pass = load_handoff_inputs(
        handoff, checkpoint, n_probes=N_PROBES, n_batches=N_BATCHES)
    assert sorted(plane) == sorted(owners) == [
        (p, b) for p in range(N_PROBES) for b in range(N_BATCHES)]
    assert sorted(shared_pass) == list(range(N_BATCHES))
    derived = json.loads(gzip.decompress(band_serial_manifest_bytes(
        consumer, handoff, checkpoint, output_root=tmp_path)))
    phase = next(p for p in derived["read_plan"]["phases"]
                 if p["name"] == HANDOFF_LOAD_PHASE)
    assert opened == [derived["entries"][index]["path"]
                      for index in phase["entry_indices"]]


def test_a_handoff_reads_the_checkpoint_plane_by_its_coordinates(tmp_path, band_inputs):
    """The consumer's plane check reads each checkpoint entry's sealed
    coordinates, never its name (the name is a writer convention)."""
    bound, _receipt_doc = _campaign(tmp_path, band_inputs=band_inputs)
    published = _emit(bound[3])
    consumer = bound[2]
    adjoint_slice = _slice(consumer)
    entries = adjoint_slice["checkpoint"]["activation_entries"]
    for index, entry in enumerate(entries):
        entry["name"] = f"renamed-{index}"
    load_quantum_handoff(published["path"], published["sha256"],
                         record=consumer, adjoint_slice=adjoint_slice,
                         kda_capture_kernel=None)
    repeated = copy.deepcopy(adjoint_slice)
    repeated["checkpoint"]["activation_entries"][1]["metadata"]["identity"][
        "coordinates"] = dict(entries[0]["metadata"]["identity"]["coordinates"])
    with pytest.raises(QuantumHandoffRefused, match="repeats probe"):
        load_quantum_handoff(published["path"], published["sha256"],
                             record=consumer, adjoint_slice=repeated,
                             kda_capture_kernel=None)
    entries[0]["metadata"]["identity"]["coordinates"] = {"probe": 0}
    with pytest.raises(QuantumHandoffRefused, match="carries no coordinates"):
        load_quantum_handoff(published["path"], published["sha256"],
                             record=consumer, adjoint_slice=adjoint_slice,
                             kda_capture_kernel=None)


# -- the dispatch edge --------------------------------------------------------

def _dispatch_layout(tmp_path, monkeypatch, *, run_identity_extra=None, band_inputs=None):
    import dispatch_joint_quanta as dispatch
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"container": {"image": "sha256:" + "0" * 64},
                                "env": {}}))
    monkeypatch.setattr(dispatch, "SPEC_PATH", spec)
    bound, receipt = _campaign(tmp_path, run_identity_extra=run_identity_extra, band_inputs=band_inputs)
    plan = Path(bound[0]["campaign"]["plan_path"])
    plan.write_text(json.dumps({"execution": {"boundary_storage": {
        "schema": BOUNDARY_STORAGE_SCHEMA, "directory": str(tmp_path / "exact"),
        "max_resident_bytes": 1 << 24, "max_auxiliary_bytes": 1 << 24,
        "max_artifact_bytes": ARTIFACT_MAX, "prefetch_batches": PREFETCH}}}))
    records = tmp_path / "records"
    records.mkdir()
    for layer, record in bound.items():
        (records / f"{record['quantum_id']}.json").write_text(json.dumps(record))
    receipt_path = tmp_path / "adjoint-capture.json"
    receipt_path.write_text(json.dumps(receipt))
    out = tmp_path / "out"
    out.mkdir()
    return dispatch, bound, records, receipt_path, out


def _main(dispatch, gateway, records, receipt_path, out, *extra):
    return dispatch.main(
        ["--timeout-s", "3600", "--records", str(records), "--output-root", str(out),
         "--adjoint-receipt", str(receipt_path),
         # Fake-gateway fixtures never run a producer to measure a pilot.
         # Use the existing recorded override, not invented pilot counters.
         # Producer-bound admission has its own test_joint_dispatch_pilot tests.
         "--force-unverified-pilot", *extra], _gateway=gateway,
        # The fixture model has no checkpoint; the source-read coverage gate
        # has its own tests (test_readset_coverage_1095).
        _coverage=lambda rows: [])


def _inner(argv):
    tail = argv["argv"]
    return tail[tail.index("--", tail.index("--spec")) + 1:]


def _by_id(gateway):
    return {row["quantum_id"]: row for row in gateway.submitted}


def test_control_plane_fixture_records_explicit_pilot_override(
        tmp_path, band_inputs, monkeypatch):
    dispatch, _, records, receipt_path, out = _dispatch_layout(
        tmp_path, monkeypatch, band_inputs=band_inputs)
    gateway = dispatch.FakeGateway()
    assert _main(dispatch, gateway, records, receipt_path, out,
                 "--band-serial", "--handoff-tier", TIER) == 0
    state = out / "layer-quanta" / dispatch.STATE_FILENAME
    submissions = [json.loads(line) for line in state.read_text().splitlines()]
    quanta = [event for event in submissions
              if event["event"] == "quantum-submitted"]
    assert len(quanta) == 2
    assert all(event["pilot_admission"]["mode"] == "override"
               and event["pilot_admission"]["fanout"] == 2 for event in quanta)


def test_band_serial_publishes_producers_then_their_consumers(
        tmp_path, band_inputs, monkeypatch, capsys):
    dispatch, bound, records, receipt_path, out = _dispatch_layout(
        tmp_path, monkeypatch, band_inputs=band_inputs)
    band = ("--band-serial", "--handoff-tier", TIER)

    # Run 1: the band tops publish and declare a handoff; their successors
    # wait until terminal producer evidence and the complete handoff exist.
    first = dispatch.FakeGateway()
    assert _main(dispatch, first, records, receipt_path, out, *band) == 0
    rows = _by_id(first)
    assert sorted(rows) == ["layer-001", "layer-003"]
    printed = capsys.readouterr().out
    assert '"band_serial_pending": "layer-002"' in printed
    assert '"band_serial_pending": "layer-000"' in printed
    for quantum_id, layer in (("layer-003", 3), ("layer-001", 1)):
        argv = rows[quantum_id]["row"]
        inner = _inner(argv)
        assert "--emit-adjoint-handoff" in inner
        assert "--adjoint-handoff" not in inner
        from prismaquant.stage_a_produced_output import DECLARATION_FLAG, DECLARATION_SHA_FLAG
        template_path = Path(argv["argv"][argv["argv"].index(DECLARATION_FLAG) + 1])
        assert hashlib.sha256(template_path.read_bytes()).hexdigest() == (
            argv["argv"][argv["argv"].index(DECLARATION_SHA_FLAG) + 1])
        assert "--produced-output-template" not in argv["argv"]
        template = json.loads(template_path.read_text())
        # The template names the producer's handoff directory under
        # --output-root, where the file itself lives (PQ #1200). The fixture
        # records name <tmp>/run; a quantum run under this root refuses them.
        from prismaquant.joint_quantum_handoff import handoff_root
        assert template["output_prefix"] == str(
            handoff_root(out / "layer-quanta" / quantum_id).resolve())
        assert template_path.parent == out / "layer-quanta" / "band-serial"
        assert template["durable_maxima"]["payload_max_bytes"] == ARTIFACT_MAX
        # Write-only (PQ #1075): the producer never reads its handoff back,
        # so it reserves no stage window and commits each group at origin.
        assert template["write_only"] is True
        assert template["window_groups"] == 0

    # Layer 3 executes, publishes its handoff and reports complete; layer 1
    # is still running.
    published = _emit(bound[3])
    _complete(bound[3], published)
    first.mark_terminal(rows["layer-003"]["job_id"])

    # Run 2 continues the same state file; the gateway keeps what it knows.
    second = first
    second.submitted = []
    assert _main(dispatch, second, records, receipt_path, out, *band) == 0
    rows2 = _by_id(second)
    assert sorted(rows2) == ["layer-001", "layer-002"]
    # A resubmitted producer is the same sealed action: identical argv.
    assert rows2["layer-001"]["row"] == rows["layer-001"]["row"]
    consumer = rows2["layer-002"]["row"]
    inner = _inner(consumer)
    assert inner[inner.index("--adjoint-handoff") + 1] == published["path"]
    assert inner[inner.index("--adjoint-handoff-sha256") + 1] == published["sha256"]
    assert "--emit-adjoint-handoff" not in inner  # layer 1 is another band
    staged, = (out / "layer-quanta" / "band-serial").glob("layer-002.*.executable.json.gz")
    digest = hashlib.sha256(staged.read_bytes()).hexdigest()
    assert inner[inner.index("--data-manifest-sha256") + 1] == digest
    assert staged.parent == out / "layer-quanta" / "band-serial"
    phases = [phase["name"] for phase in
              json.loads(gzip.decompress(staged.read_bytes()))["read_plan"]["phases"]]
    assert phases[:3] == ["head", HANDOFF_LOAD_PHASE, "own-002-source"]
    assert "checkpoint-load" not in phases
    assert not any(name.startswith("chain-") for name in phases)
    stamps = json.loads(inner[inner.index("--progress-grace-derivation") + 1])
    load = next(stamp for stamp in stamps if stamp.get("phase") == HANDOFF_LOAD_PHASE)
    assert load["grace_s"] == dispatch.HEAD_PROGRESS_GRACE_S
    # The quantum re-derives the staged bytes from what it is given.
    handoff = load_quantum_handoff(published["path"], published["sha256"],
                                   record=bound[2], adjoint_slice=_slice(bound[2]),
                                   kda_capture_kernel=None)
    require_band_serial_readset(bound[2], handoff, _slice(bound[2])["checkpoint"],
                                output_root=out, data_manifest_sha256=digest)
    events = [json.loads(line) for line in
              (out / "layer-quanta" / "campaign-state.json").read_text().splitlines()]
    event = [e for e in events if e.get("quantum_id") == "layer-002"][-1]
    assert event["cotangent_source"] == {
        "mode": "handoff", "path": published["path"],
        "sha256": published["sha256"], "producer": "layer-003",
        "handoff_sha256": handoff["handoff_sha256"]}
    assert event["data_manifest_sha256"] == digest
    assert event["handoff_template"] is None

    # Run 3 without --band-serial: in-flight rows keep the mode they were
    # submitted in, so a resubmission is never a second action.
    third = second
    third.submitted = []
    assert _main(dispatch, third, records, receipt_path, out) == 0
    rows3 = _by_id(third)
    assert rows3["layer-002"]["row"] == consumer
    assert rows3["layer-001"]["row"] == rows["layer-001"]["row"]
    assert "layer-000" in rows3  # never submitted, so plain chain mode
    assert "--adjoint-handoff" not in _inner(rows3["layer-000"]["row"])


@pytest.mark.parametrize("defect", ["not-executed", "gapped", "foreign-identity",
                                    "altered-handoff"])
def test_a_consumer_waits_until_its_producer_published_a_whole_handoff(
        tmp_path, band_inputs, monkeypatch, capsys, defect):
    dispatch, bound, records, receipt_path, out = _dispatch_layout(
        tmp_path, monkeypatch, band_inputs=band_inputs)
    band = ("--band-serial", "--handoff-tier", TIER)
    gateway = dispatch.FakeGateway()
    assert _main(dispatch, gateway, records, receipt_path, out, *band) == 0
    key = _by_id(gateway)["layer-003"]["job_id"]
    published = _emit(bound[3])
    _complete(bound[3], published)
    status = Path(bound[3]["output_space"]["root"]) / "status.json"
    if defect != "not-executed":
        gateway.mark_terminal(key)
    if defect == "gapped":
        status.write_text(json.dumps({"identity_sha256": bound[3]["identity_sha256"],
                                      "status": "gapped"}))
    elif defect == "foreign-identity":
        status.write_text(json.dumps({"identity_sha256": "f" * 64,
                                      "status": "complete"}))
    elif defect == "altered-handoff":
        path = Path(published["path"])
        path.write_bytes(path.read_bytes() + b" ")
    capsys.readouterr()
    gateway.submitted = []
    assert _main(dispatch, gateway, records, receipt_path, out, *band) == 0
    assert "layer-002" not in _by_id(gateway)
    assert '"band_serial_pending": "layer-002"' in capsys.readouterr().out


def test_a_fused_batch_one_regime_runs_band_serial(tmp_path, band_inputs, monkeypatch):
    """Probe fusion at a batch size of one keeps the per-sample arithmetic,
    so its rows run band-serial like the default regime's."""
    from prismaquant.joint_adjoint_slices import chain_regime_identity
    dispatch, bound, records, receipt_path, out = _dispatch_layout(
        tmp_path, monkeypatch, band_inputs=band_inputs, run_identity_extra={"chain_regime": chain_regime_identity(
            {"batch_size": 1, "probe_fusion": True})})
    gateway = dispatch.FakeGateway()
    assert _main(dispatch, gateway, records, receipt_path, out,
                 "--band-serial", "--handoff-tier", TIER) == 0
    rows = _by_id(gateway)
    assert sorted(rows) == ["layer-001", "layer-003"]
    assert all("--emit-adjoint-handoff" in _inner(row["row"]) for row in rows.values())


def test_a_producer_that_published_no_handoff_leaves_its_consumer_on_the_chain(
        tmp_path, band_inputs, monkeypatch):
    """A producer submitted in chain mode completes without a handoff; its
    consumer then rebuilds the chain, which gives the same bytes."""
    dispatch, bound, records, receipt_path, out = _dispatch_layout(
        tmp_path, monkeypatch, band_inputs=band_inputs)
    gateway = dispatch.FakeGateway()
    assert _main(dispatch, gateway, records, receipt_path, out) == 0
    key = _by_id(gateway)["layer-003"]["job_id"]
    assert "--emit-adjoint-handoff" not in _inner(_by_id(gateway)["layer-003"]["row"])
    _complete(bound[3], None)
    gateway.mark_terminal(key)
    gateway.submitted = []
    # layer-002 was submitted in chain mode in run 1, so it stays chain; a
    # fresh consumer of a handoff-less producer is chain as well.
    assert _main(dispatch, gateway, records, receipt_path, out,
                 "--band-serial", "--handoff-tier", TIER) == 0
    argv = _by_id(gateway)["layer-002"]["row"]
    assert "--adjoint-handoff" not in _inner(argv)


def test_a_fresh_consumer_of_a_handoff_less_producer_runs_the_chain(
        tmp_path, band_inputs, monkeypatch):
    dispatch, bound, records, receipt_path, out = _dispatch_layout(
        tmp_path, monkeypatch, band_inputs=band_inputs)
    state = out / "layer-quanta" / "campaign-state.json"
    # A native chain producer can precede a fresh band-serial consumer.
    gateway = dispatch.FakeGateway()
    assert _main(dispatch, gateway, records, receipt_path, out,
                 "--quantum", "layer-003") == 0
    producer = _by_id(gateway)["layer-003"]
    _complete(bound[3], None)
    gateway.mark_terminal(producer["job_id"])
    gateway.submitted.clear()
    assert _main(dispatch, gateway, records, receipt_path, out,
                 "--band-serial", "--handoff-tier", TIER) == 0
    rows = _by_id(gateway)
    assert "layer-003" not in rows
    assert "--adjoint-handoff" not in _inner(rows["layer-002"]["row"])


@pytest.mark.parametrize("case", ["no-tier", "legacy-rows", "batched-regime",
                                  "foreign-handoff"])
def test_band_serial_refuses_what_it_cannot_run(tmp_path, band_inputs, monkeypatch, capsys, case):
    from prismaquant.joint_adjoint_slices import chain_regime_identity
    extra = ({"chain_regime": chain_regime_identity(
        {"batch_size": 8, "probe_fusion": False})}
             if case == "batched-regime" else None)
    dispatch, bound, records, receipt_path, out = _dispatch_layout(
        tmp_path, monkeypatch, band_inputs=band_inputs, run_identity_extra=extra)
    flags = ["--band-serial"] + ([] if case == "no-tier" else ["--handoff-tier", TIER])
    if case == "legacy-rows":
        from prismaquant.joint_campaign_ledger import seal_quantum_record
        for path in records.glob("layer-*.json"):
            record = json.loads(path.read_text())
            del record["executable_readset"]
            path.write_text(json.dumps(seal_quantum_record(record)))
    gateway = dispatch.FakeGateway()
    if case == "foreign-handoff":
        assert _main(dispatch, gateway, records, receipt_path, out, *flags) == 0
        key = _by_id(gateway)["layer-003"]["job_id"]
        # Layer 1's handoff (band 2) named as layer 3's: layer 2 refuses it.
        _complete(bound[3], _emit(bound[1]))
        gateway.mark_terminal(key)
        gateway.submitted = []
    capsys.readouterr()
    assert _main(dispatch, gateway, records, receipt_path, out, *flags) == 3
    refusal = capsys.readouterr().err
    assert {"no-tier": "needs --handoff-tier",
            "legacy-rows": "executable rows only",
            "batched-regime": "batch size 8",
            "foreign-handoff": "refuses the handoff"}[case] in refusal
    assert gateway.submitted == []


@pytest.mark.parametrize("spec_kernel,producer_kernel",
                         [("kda_gram_v1", None), ("fallback", "kda_gram_v1")],
                         ids=["kernel-spec-fallback-producer",
                              "fallback-spec-kernel-producer"])
def test_a_band_runs_in_one_kda_kernel_mode(tmp_path, band_inputs, monkeypatch, capsys,
                                            spec_kernel, producer_kernel):
    """A consumer binds only a handoff produced in its own launch's mode (PQ #1214).

    One dispatch wraps every row in one spec, so a band dispatched once is in
    one mode. A band resumed under a spec that names the other mode is the
    case the handoff's stamp refuses, before the consumer is published. The
    refusal names the setting that binds it (PQ #1252).
    """
    dispatch, bound, records, receipt_path, out = _dispatch_layout(tmp_path, monkeypatch, band_inputs=band_inputs)
    flags = ("--band-serial", "--handoff-tier", TIER)
    gateway = dispatch.FakeGateway()
    assert _main(dispatch, gateway, records, receipt_path, out, *flags) == 0
    key = _by_id(gateway)["layer-003"]["job_id"]
    _complete(bound[3], _emit(bound[3], kernel=producer_kernel))
    gateway.mark_terminal(key)
    gateway.submitted = []
    spec = json.loads(Path(dispatch.SPEC_PATH).read_text())
    spec["env"] = ({} if spec_kernel is None
                   else {"PRISMAQUANT_STAGE_B_KDA_KERNEL": spec_kernel})
    Path(dispatch.SPEC_PATH).write_text(json.dumps(spec))
    capsys.readouterr()
    assert _main(dispatch, gateway, records, receipt_path, out, *flags) == 3
    refusal = capsys.readouterr().err
    assert "refuses the handoff" in refusal and "one mode" in refusal
    assert "PRISMAQUANT_STAGE_B_KDA_KERNEL unset to follow the producer" in refusal
    assert gateway.submitted == []


@pytest.mark.parametrize("producer_kernel", [None, "kda_gram_v1"],
                         ids=["fallback-producer", "kernel-producer"])
def test_an_unset_spec_binds_the_producers_mode(tmp_path, band_inputs, monkeypatch, producer_kernel):
    """With the setting unset, a consumer follows its producer's mode (PQ #1252).

    The default moved to the kernel, so a band already in flight on the
    fallback must not change mode: its consumer binds the fallback handoff.
    A band whose producer ran the kernel binds too.
    """
    dispatch, bound, records, receipt_path, out = _dispatch_layout(tmp_path, monkeypatch, band_inputs=band_inputs)
    flags = ("--band-serial", "--handoff-tier", TIER)
    gateway = dispatch.FakeGateway()
    spec = json.loads(Path(dispatch.SPEC_PATH).read_text())
    assert "PRISMAQUANT_STAGE_B_KDA_KERNEL" not in spec.get("env", {})
    assert _main(dispatch, gateway, records, receipt_path, out, *flags) == 0
    key = _by_id(gateway)["layer-003"]["job_id"]
    published = _emit(bound[3], kernel=producer_kernel)
    _complete(bound[3], published)
    gateway.mark_terminal(key)
    gateway.submitted = []
    assert _main(dispatch, gateway, records, receipt_path, out, *flags) == 0
    inner = _inner(_by_id(gateway)["layer-002"]["row"])
    assert inner[inner.index("--adjoint-handoff") + 1] == published["path"]


# --- moved from test_band_serial_dry_run_1200.py --------------------------------------
# A band-serial dry run publishes nothing; a template names ``--output-root`` (PQ #1200).
#
# ``dispatch_joint_quanta --dry-run --band-serial`` resolved each fresh row's
# band role before its ``--dry-run`` branch, and resolving it published the
# producer's handoff template and the consumer's band-serial readset. The
# template's ``output_prefix`` also came from the record's sealed output space
# while the file went under ``--output-root``, so a dispatch under another
# root filed a template under one root that named the other.
#
# The fixture is this module's two-band campaign, whose
# records name ``<tmp>/run`` while every dispatch here passes
# ``--output-root <tmp>/out``. The existing native application declaration
# validator is real. FakeGateway replaces only submission; these tests grant
# no native execution or production qualification.

BAND = ("--band-serial", "--handoff-tier", TIER)


def _layout(tmp_path, monkeypatch):
    return _dispatch_layout(tmp_path, monkeypatch)


def _run(dispatch, gateway, records, receipt_path, out, *extra, coverage=None):
    return dispatch.main(
        ["--timeout-s", "3600", "--records", str(records), "--output-root", str(out),
         "--adjoint-receipt", str(receipt_path),
         # FakeGateway does not execute a producer or measure pilot counters.
         # Record the existing override, including for simulated real runs;
         # production pilot admission is exercised by test_joint_dispatch_pilot.
         "--force-unverified-pilot", *BAND, *extra],
        _gateway=gateway,
        # The fixture model has no checkpoint to plan sources from; the
        # coverage gate has its own tests (test_readset_coverage_1095).
        _coverage=coverage or (lambda rows: []))


def _files(root: Path) -> dict[str, str]:
    """Every file under ``root`` and its digest."""
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()}


def _dry_rows(capsys) -> dict[str, dict]:
    printed = json.loads(capsys.readouterr().out)
    return {row["quantum_id"]: row for row in printed["rows"]
            if row["kind"] == "quantum"}


def test_a_dry_run_publishes_no_handoff_template(tmp_path, monkeypatch, capsys):
    dispatch, bound, records, receipt_path, out = _layout(tmp_path, monkeypatch)
    gateway = dispatch.FakeGateway()
    before = _files(tmp_path)
    capsys.readouterr()

    assert _run(dispatch, gateway, records, receipt_path, out, "--dry-run") == 0
    assert gateway.submitted == []
    # Nothing written anywhere: no template, no readset, no state.
    assert _files(tmp_path) == before
    rows = _dry_rows(capsys)
    assert sorted(rows) == ["layer-001", "layer-003"]
    band_serial = out / "layer-quanta" / dispatch.BAND_SERIAL_DIRECTORY
    for quantum_id, row in rows.items():
        # The template the real run would publish: its path, digest and body.
        path = Path(row["handoff_template"])
        assert path.parent == band_serial
        assert not path.exists()
        template = row["handoff_template_document"]
        payload = (json.dumps(template, sort_keys=True, indent=2) + "\n").encode()
        assert row["handoff_template_sha256"] == hashlib.sha256(payload).hexdigest()
        assert path.name == (f"{quantum_id}.handoff-template."
                             f"{row['handoff_template_sha256'][:16]}.json")
        # The prefix and the file derive from one root, --output-root, not
        # the <tmp>/run the record seals.
        assert template["output_prefix"] == str(
            handoff_root(out / "layer-quanta" / quantum_id).resolve())
        record_space = Path(bound[int(quantum_id[-3:])]["output_space"]["root"])
        assert not record_space.is_relative_to(out)

    # The real run publishes exactly what the dry run printed.
    capsys.readouterr()
    assert _run(dispatch, gateway, records, receipt_path, out) == 0
    submitted = _by_id(gateway)
    assert sorted(submitted) == sorted(rows)
    state = out / "layer-quanta" / dispatch.STATE_FILENAME
    quanta = [event for line in state.read_text().splitlines()
              if (event := json.loads(line))["event"] == "quantum-submitted"]
    assert len(quanta) == 2
    assert all(event["pilot_admission"]["mode"] == "override"
               and event["pilot_admission"]["fanout"] == 2 for event in quanta)
    for quantum_id, row in rows.items():
        path = Path(row["handoff_template"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == \
            row["handoff_template_sha256"]
        assert json.loads(path.read_text()) == row["handoff_template_document"]
        assert submitted[quantum_id]["row"] == row["row"]


def test_a_dry_run_derives_a_consumers_readset_without_publishing_it(
        tmp_path, monkeypatch, capsys):
    dispatch, bound, records, receipt_path, out = _layout(tmp_path, monkeypatch)
    gateway = dispatch.FakeGateway()
    assert _run(dispatch, gateway, records, receipt_path, out) == 0
    # Layer 3 executes and publishes its handoff: layer 2 is now publishable.
    _complete_producer(bound, gateway)
    gateway.submitted = []
    before = _files(tmp_path)
    capsys.readouterr()

    covered = []
    assert _run(dispatch, gateway, records, receipt_path, out, "--dry-run",
                coverage=lambda rows: covered.extend(rows) or []) == 0
    assert gateway.submitted == []
    assert _files(tmp_path) == before
    rows = _dry_rows(capsys)
    readset = rows["layer-002"]["band_serial_readset"]
    path = Path(readset["path"])
    assert path.parent == out / "layer-quanta" / dispatch.BAND_SERIAL_DIRECTORY
    assert not path.exists()
    assert rows["layer-002"]["manifest_sha256"] == readset["sha256"]
    # The source-coverage gate checks the derived bytes, which it is handed
    # because no file holds them.
    row = next(row for row in covered if row["record"]["quantum_id"] == "layer-002")
    assert row["manifest_path"] == str(path)
    manifest = load_manifest(row["manifest_path"], row["manifest_sha256"],
                             wire=row["manifest_wire"])
    assert [phase["name"] for phase in manifest["read_plan"]["phases"]][:2] == [
        "head", HANDOFF_LOAD_PHASE]

    # The real run publishes the readset the dry run printed, and submits
    # the argv it printed.
    capsys.readouterr()
    assert _run(dispatch, gateway, records, receipt_path, out) == 0
    assert hashlib.sha256(path.read_bytes()).hexdigest() == readset["sha256"]
    assert _by_id(gateway)["layer-002"]["row"] == rows["layer-002"]["row"]


def _complete_producer(bound, gateway):
    published = _emit(bound[3])
    _complete(bound[3], published)
    gateway.mark_terminal(_by_id(gateway)["layer-003"]["job_id"])


def test_a_manifest_handed_as_bytes_is_checked_against_its_digest(tmp_path):
    import gzip

    wire = gzip.compress(json.dumps({"entries": []}).encode())
    digest = hashlib.sha256(wire).hexdigest()
    absent = str(tmp_path / "never-published.json.gz")
    assert load_manifest(absent, digest, wire=wire) == {"entries": []}
    with pytest.raises(ValueError, match="does not hash"):
        load_manifest(absent, "0" * 64, wire=wire)
    with pytest.raises(OSError):
        load_manifest(absent, digest)


def test_source_read_gaps_reports_a_missing_installed_layer_phase():
    from prismaquant.readset_coverage import source_read_gaps

    shard = "weights.safetensors"
    phase = "own-002-source"
    manifest = {
        "entries": [{"path": shard, "offset": 0, "bytes": 16}],
        "read_plan": {"phases": [{"name": "head", "entry_indices": [0]}]},
    }
    source_plan = {
        "head_spans": [(shard, 0, 16)],
        "layer_spans": {2: [(shard, 32, 48)]},
        "span_tensors": {(shard, 32, 48): "layers.2.weight"},
    }

    assert source_read_gaps(
        manifest, source_plan, order=[2], prefetch_targets={2}, phase_of=lambda layer: phase,
    ) == [
        {"kind": "missing-phase", "phase": phase, "layer": 2},
        {"kind": "layer-source", "phase": phase, "layer": 2, "path": shard,
         "start": 32, "end": 48, "bytes": 16, "tensor": "layers.2.weight"},
    ]
