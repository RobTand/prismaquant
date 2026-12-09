"""Pilot admission tests mutate published QuantumCounters receipts.

Power/rate inputs are controlled CPU doubles, not GPU performance evidence.
"""
from __future__ import annotations

from functools import partial
import hashlib
import json
import time
from pathlib import Path

import pytest

from prismaquant.joint_adjoint_slices import (
    checkpoint_seal_sha256, stage_a_slice, write_adjoint_slice,
)
from prismaquant.joint_campaign_ledger import new_quantum_record, quantum_id, seal_quantum_record
from stage_a_spool_spec import stage_a_plan, with_spool
from tools.dispatch_joint_quanta import ADJOINT_SCHEMA, FakeGateway, main
from prismaquant.cost_stage_checkpoint import canonical_json_sha256
from tools import dispatch_joint_quanta as dispatch


@pytest.fixture(autouse=True)
def _pilot_spec(tmp_path, monkeypatch):
    from tools import dispatch_joint_quanta as dispatch

    # Minimal pilot spec, not a GLM copy; replay and KDA settings use defaults.
    document = with_spool({"container": {"image": "sha256:" + "0" * 64}, "env": {}})
    assert set(document) == {"container", "env"}
    assert set(document["container"]) == {"image", "mounts"}
    assert document["env"] == {}
    spec = tmp_path / "pilot-spec.json"
    spec.write_text(json.dumps(document))
    monkeypatch.setattr(dispatch, "SPEC_PATH", spec)


def _selection(directory, job_id):
    """A well-formed native result selection document for ``job_id`` (written under ``directory``).

    Returns (path, sha256, document). The gateway double only reads the job identity; the real
    authority checks of the same document are proved on real native records.
    """
    from prismaquant import native_results
    publication = {"path": str(directory / f"{job_id}.publication.json"), "sha256": "c" * 64, "bytes": 1}
    document = {"schema": native_results.SELECTION_SCHEMA, "job_id": job_id,
                "record_dir": str(directory / f"record-{job_id}"), "launch_sha256": "a" * 64,
                "publication": publication, "expected_launch": {}, "producer_id": "pilot",
                "inputs": {}, "runtime": {}, "max_publication_bytes": 1 << 20,
                "max_evidence_bytes": 1 << 20, "max_artifact_bytes": 1 << 20}
    wire = json.dumps(document, sort_keys=True).encode()
    path = directory / f"{job_id}.selection.json"
    path.write_bytes(wire)
    return path, hashlib.sha256(wire).hexdigest(), document


def _argv(records_dir, output_root, receipt, extra=()):
    # No implicit override: unlike legacy dispatcher behavior tests, these
    # calls exercise the production pilot gate.
    return ["--timeout-s", "3600", "--records", str(records_dir), "--output-root", str(output_root),
            "--adjoint-receipt", str(receipt), *extra]


def _row(path):
    return {"name": Path(path).stem, "path": path,
            "sha256": hashlib.sha256(path.encode()).hexdigest(), "file_bytes": 4096}


def _stage_a_proof(campaign):
    assert ADJOINT_SCHEMA == "prismaquant.joint_adjoint_capture.v1"
    layers = campaign["scope"]["layers"]
    boundaries = [layer + 1 for layer in reversed(layers)]
    root = "/mnt/shared/fixture/out/layer-quanta/adjoint"
    directory = f"{root}/exact-boundaries"
    session = {"generation": "fixture-generation", "run_identity_sha256": "ab" * 32}
    checkpoints = []
    for boundary in boundaries:
        entries = f"{root}/checkpoints/boundary-{boundary:03d}/entries"
        checkpoint = {
            "schema": "prismaquant.joint_adjoint_checkpoint.v1", "boundary": boundary,
            "session": {**session, "kind": "adjoint_checkpoint"},
            "activation_entries": [_row(f"{entries}/cotangent-{probe}-{batch}.pt")
                                   for probe in range(2) for batch in range(2)],
            "shared_state_entries": [_row(f"{entries}/shared-{batch}.pt") for batch in range(2)],
        }
        checkpoint["cotangent_sha256"] = checkpoint_seal_sha256(checkpoint)
        checkpoints.append(checkpoint)
    return {
        "schema": ADJOINT_SCHEMA, "status": "complete",
        "run_identity": {"plan_sha256": campaign["plan_sha256"],
                         "prepared_sha256": campaign["prepared_sha256"],
                         "read_manifest_sha256": "2" * 64, "implementation_sha256": "9" * 64,
                         "unit_roster_sha256": "8" * 64, "campaign_scope": campaign["scope"],
                         "n_probes": 2, "seed_base": 7, "calibration_shape": [2, 8],
                         "calibration_sha256": "7" * 64},
        "stride": {"value": 1, "source": None, "boundaries": boundaries, "max_chain_layers": 0},
        "boundary_storage": {"session": session, "policy": {"prefetch_batches": 1},
                             "directory": directory},
        "boundary_entries": {
            str(layer): [_row(f"{directory}/fixture-generation/entries/boundary-{batch}-{layer}-at-{layer}.pt")
                         for batch in range(2)] for layer in layers},
        "checkpoints": checkpoints, "retention": {"retained": True}, "telemetry": {"wall_s": 1.0},
    }


def _record(tmp_path, campaign, layer, adjoint):
    name = quantum_id(layer)
    manifest = tmp_path / f"slices/{name}.data-manifest.json"
    manifest.parent.mkdir(exist_ok=True)
    wire = json.dumps({"slice": name}).encode()
    manifest.write_bytes(wire)
    return new_quantum_record(
        layer=layer, campaign={
            **{key: campaign[key] for key in ("plan_sha256", "prepared_sha256", "plan_path",
                                             "prepared_path", "read_manifest_sha256")},
            "campaign_scope": campaign["scope"], "unit_roster_sha256": campaign["roster_sha256"],
        },
        read_set={"manifest_path": str(manifest), "manifest_sha256": hashlib.sha256(wire).hexdigest(),
                  "source_phase": {"name": f"layer-{layer}", "start_bytes": 0,
                                   "end_bytes": 1024 * (layer + 1)}},
        chunks=[{"name": f"{name}-chunk-000", "start_bytes": 0, "end_bytes": 1024 * (layer + 1)}],
        windows=[{"window_index": 0, "names": []}], adjoint=adjoint,
        output_space={"root": f"layer-quanta/{name}"})


def _ready(tmp_path, campaign, records_dir):
    proof = _stage_a_proof(campaign)
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(proof))
    for layer in campaign["scope"]["layers"]:
        name = quantum_id(layer)
        slice_path = tmp_path / "adjoint-slices" / f"{name}.json"
        digest = write_adjoint_slice(slice_path, stage_a_slice(proof, layer), layer=layer)
        adjoint = {"checkpoint_boundary": layer + 1, "chain_layers": [],
                   "slice_sha256": digest, "slice_path": str(slice_path)}
        path = records_dir / f"{name}.json"
        if path.is_file():
            record = seal_quantum_record({**json.loads(path.read_bytes()), "adjoint": adjoint})
        else:
            record = _record(tmp_path, campaign, layer, adjoint)
        path.write_text(json.dumps(record))
    return receipt


@pytest.fixture
def staged_campaign(tmp_path):
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(stage_a_plan(tmp_path, output_root=str(tmp_path / "campaign-root"))))
    campaign = {"scope": {"campaign": "dispatch-fixture", "layers": [0, 1, 2]},
                "plan_sha256": "a" * 64, "prepared_sha256": "b" * 64,
                "read_manifest_sha256": "d" * 64, "plan_path": str(plan_path),
                "prepared_path": "/fixture/prepare/prepared.json",
                "roster_sha256": hashlib.sha256(b"roster\n").hexdigest()}
    return records_dir, _ready(tmp_path, campaign, records_dir)


@pytest.fixture
def gateway():
    return FakeGateway()


@pytest.fixture
def dispatch_pilots(tmp_path, staged_campaign, gateway):
    records_dir, receipt = staged_campaign
    def run(extra=()):
        return main(_argv(records_dir, tmp_path / "out", receipt, extra=extra), _gateway=gateway)

    return run


@pytest.fixture
def publish_pilots(tmp_path, staged_campaign, monkeypatch, gateway):
    records_dir, _ = staged_campaign
    return partial(_published_pilots, tmp_path, records_dir, monkeypatch, gateway=gateway)


@pytest.mark.parametrize("dry_run", [False, True])
def test_fanout_without_a_measured_pilot_refuses_before_submission(
        capsys, dry_run, gateway, dispatch_pilots):
    assert dispatch_pilots(["--dry-run"] if dry_run else []) == 3
    assert not gateway.submitted
    assert "pilot" in capsys.readouterr().err


def test_one_quantum_can_produce_the_pilot(tmp_path, gateway, dispatch_pilots):
    assert dispatch_pilots(["--quantum", "layer-000"]) == 0
    assert len(gateway.submitted) == 1
    state = tmp_path / "out" / "layer-quanta" / "campaign-state.json"
    events = [json.loads(line) for line in state.read_text().splitlines()]
    assert events[-1]["pilot_admission"]["mode"] == "pilot"


class _Power:
    interval_s = 1.0

    def __init__(self, now):
        self.times = [now - 30 + i for i in range(31)]
        self.samples = [12.0] * 10 + [70.0] * 21

    def stop(self):
        return {"sample_count": len(self.samples), "gpu_joules": 100.0,
                "gpu_power_w_p50": 70.0, "gpu_power_w_p95": 70.0,
                "gpu_power_w_max": 70.0}


def _published_pilots(tmp_path, records_dir, monkeypatch, mutate=None, *,
                      disabled_kernel_profile=False, gateway=None,
                      mutate_completion=None, quantum_override=None):
    """Use the row's counters and publisher, then mutate their output bytes.

    Returns ``extra`` argv (``--pilot-counters``/``--pilot-selector``). With a
    ``gateway`` the helper also publishes one canned native result per pilot
    on that gateway, so the production admission path runs over a controlled double.
    """
    from tools import dispatch_joint_quanta as dispatch
    from prismaquant import joint_dispatch_pilot as pilot
    from prismaquant.joint_cost_quantum import (
        ChunkFrontier, QuantumCounters, publish_quantum_outputs,
        quantum_completion_record,
    )

    monkeypatch.setattr(dispatch, "_pilot_code_sha256", lambda: "f" * 64)
    args = []
    contract_refs = set()
    # The fixture's layers have distinct shapes (different layer/geometry), so
    # each row needs its own pilot job — exactly as a real fanout does when
    # shapes differ. Each pilot gets its own native job id so selectors stay
    # unique (PQ #1293).
    for ordinal, record_path in enumerate(sorted(records_dir.glob("layer-*.json"))):
        job_id = f"\u0192{ordinal + 2}"
        monkeypatch.setenv("FLUX_JOB_ID", job_id)
        wire = record_path.read_bytes()
        record = json.loads(wire)
        now = time.time()
        windows = [{**w, "render_file_upper_bound_bytes": 300}
                   for w in record["windows"]]
        frontier = ChunkFrontier(chunks=record["chunks"], windows=windows)
        counters = QuantumCounters(
            quantum_id=record["quantum_id"], identity_sha256=record["identity_sha256"],
            chunks=record["chunks"], frontier=frontier,
            sampler=_Power(now), started=now - 30,
            pilot_binding=pilot.pilot_binding(
                record, implementation_sha256="f" * 64,
                execution_plan_sha256=record["campaign"]["plan_sha256"],
                replay_regime=None, cotangent_source="chain", emits_handoff=False))
        if disabled_kernel_profile:
            from prismaquant.joint_adjoint_checkpoints import KernelTimeProfiler
            from prismaquant.joint_cost_quantum import KERNEL_PROFILE_NOT_MEASURED
            counters.kernel_block(KernelTimeProfiler(
                not_measured=KERNEL_PROFILE_NOT_MEASURED))
        counters.gpu_work_started_unix = now - 20
        counters.phases[0]["entered_unix"] = now - 15
        counters.exposed_wait.take("window-load", now - 8, now - 7, {
            "bytes": 300, "work_before_s": 1.0,
            "load_bytes_per_s": 100.0, "first_fill": False})
        block = counters.finish(units_done=1, units_total=1)
        root = tmp_path / f"pilot-{record['layer']}"
        outputs = {"root": str(root), "cost_payload": str(root / "cost.pkl"),
                   "counters": str(root / "counters.json"),
                   "results": str(root / "results.json")}
        publish_quantum_outputs(
            {**record, "output_space": outputs}, payload={"costs": {"unit": {}}},
            result={}, counters=block, units_total=1)
        path = root / "counters.json"
        counters_wire = path.read_bytes()
        if mutate is not None:
            document = json.loads(counters_wire)
            mutate(document)
            counters_wire = json.dumps(document).encode()
            path.write_bytes(counters_wire)
        digest = hashlib.sha256(counters_wire).hexdigest()
        selection_path, selection_sha, selection = _selection(tmp_path, job_id)
        args += ["--pilot-counters", str(path), digest,
                 "--pilot-selector", str(selection_path), selection_sha]
        sealed_sha = hashlib.sha256(wire).hexdigest()
        args += ["--pilot-quantum-record", str(record_path), sealed_sha]
        completion = quantum_completion_record(
            {"quantum_id": record["quantum_id"], "passed": True,
             "status": "complete", "units_done": 1, "units_total": 1,
             "counters": {"path": str(path), "sha256": digest, "bytes": len(counters_wire)}},
            record_path=record_path, record_bytes=wire)
        if quantum_override is not None:
            completion = quantum_override(completion) or completion
        if mutate_completion is not None:
            completion = mutate_completion(completion) or completion
        row_argv = dispatch.quantum_argv(record, timeout_s=3600, record_path=record_path, output_root=tmp_path / "out")
        command = row_argv["argv"]
        # This review input is supplied independently of the result and
        # counter bytes. Its source/entry/spec are the planned ones.
        contract = {"schema": pilot.PILOT_SOURCE_SCHEMA,
                    "source": {"commit": "7" * 40, "tree": "6" * 40},
                    "implementation_sha256": "f" * 64,
                    "launcher_argv": pilot.PILOT_LAUNCHER,
                    "quantum_argv": pilot.PILOT_ENTRY,
                    "container_spec": json.loads(command[command.index("--spec") + 1])}
        source_wire = json.dumps(contract, sort_keys=True).encode()
        source_sha = hashlib.sha256(source_wire).hexdigest()
        if source_sha not in contract_refs:
            source_path = tmp_path / (source_sha + ".pilot-source.json")
            source_path.write_bytes(source_wire)
            args += ["--pilot-source-contract", str(source_path), source_sha]
            contract_refs.add(source_sha)
        result = {
            "schema": dispatch.NATIVE_PILOT_RESULT_SCHEMA,
            "job_id": job_id, "launch_sha256": "a" * 64, "publication_sha256": "c" * 64,
            "argv": command,
            "source": {"checkout": "/fixture/source", "commit": "7" * 40, "tree": "6" * 40},
            "resources": {"cores": 2, "memory_gib": 8, "gpus": 0, "walltime_s": 300, "placement": "portable"},
            "execution": {"status": "succeeded", "payload_exit": 0},
            "payload": json.dumps(completion).encode() + b"\n",
            "counters_bytes": counters_wire}
        if gateway is not None:
            gateway.publish_result(dispatch.PilotSelector(selection), result)
    return args


def test_matching_producer_pilots_admit_and_stamp_the_fanout(
        tmp_path, gateway, publish_pilots, dispatch_pilots):
    pilot_args = publish_pilots()
    assert dispatch_pilots(pilot_args) == 0
    assert len(gateway.submitted) == 3
    state = tmp_path / "out" / "layer-quanta" / "campaign-state.json"
    events = [json.loads(line) for line in state.read_text().splitlines()]
    for event in events:
        admission = (event["metadata"] if event["event"] == "native-intent" else event)["pilot_admission"]
        assert admission["mode"] == "verified"
        assert admission["gpu_envelope_fraction"] == 0.5
        assert admission["job_id"].startswith("\u0192")
        assert len(admission["document"]["sha256"]) == 64
        assert admission["result"]["job_id"] == admission["job_id"]
        assert len(admission["result"]["publication_sha256"]) == 64
        assert admission["result"]["source"] == {"commit": "7" * 40, "tree": "6" * 40}


def test_optional_kernel_profile_does_not_invalidate_measured_wait(
        gateway, publish_pilots, dispatch_pilots):
    args = publish_pilots(disabled_kernel_profile=True)
    assert dispatch_pilots(args) == 0
    assert len(gateway.submitted) == 3


@pytest.mark.parametrize("field,value", [
    ("implementation_sha256", "0" * 64),
    ("replay_regime", {"capture_batch": 2, "accumulation": "per_invocation", "chunk_rows": None}),
    ("row_shape_sha256", "0" * 64),
])
def test_stale_binding_refuses_without_publishing(
        field, value, gateway, publish_pilots, dispatch_pilots):
    args = publish_pilots(mutate=lambda c: c["pilot"]["binding"].update({field: value}))
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted


def test_before_regime_wait_refuses_with_phase_excess_and_rates(
        capsys, gateway, publish_pilots, dispatch_pilots):
    def before(counters):
        take = counters["exposed_wait"]["bound"]["per_take"][0]
        take["wait_s"] = 6.0
        take["end_unix"] = take["start_unix"] + 6.0

    args = publish_pilots(mutate=before)
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted
    error = capsys.readouterr().err
    assert "layer-002-chunk-000" in error
    assert "excess" in error and "4" in error
    assert "load_bytes_per_s" in error and "100" in error


@pytest.mark.parametrize("defect", ["failed", "incomplete", "power", "rates", "unsampled", "unbounded-spill"])
def test_incomplete_measurement_never_certifies_a_pilot(
        defect, gateway, publish_pilots, dispatch_pilots):
    def break_receipt(c):
        if defect == "failed":
            c["outcome"]["status"] = "gapped"
        elif defect == "incomplete":
            c["units"] = [None, 1]
        elif defect == "power":
            c["gpu_sampler_samples"] = 0
        elif defect == "rates":
            c["exposed_wait"]["bound"]["per_take"][0]["load_bytes_per_s"] = None
        elif defect == "unsampled":
            c["exposed_wait"]["total"].update(unsampled_s=1.0, busy_band_s=0.0)
        else:
            total = c["exposed_wait"]["total"]
            total["by_kind"]["spill-reader"] = {"wait_s": 1.0, "count": 1}
            total.update(wait_s=2.0, busy_band_s=2.0)

    args = publish_pilots(mutate=break_receipt)
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted


def test_a_pilot_without_a_verified_result_refuses(gateway, publish_pilots, dispatch_pilots):
    """The counters naming a job with no readable verified result refuse."""
    args = publish_pilots(gateway=None)
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted


def test_a_missing_selector_refuses_unbound_counters(
        capsys, gateway, publish_pilots, dispatch_pilots):
    """Counters whose job has no --pilot-selector cannot certify the row."""
    args = publish_pilots()
    while "--pilot-selector" in args:
        start = args.index("--pilot-selector")
        del args[start:start + 3]
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted
    assert "unbound counter document" in capsys.readouterr().err


def test_a_duplicate_selector_refuses(gateway, publish_pilots, dispatch_pilots):
    """Two selectors naming one native job are ambiguous, never a merge."""
    args = publish_pilots()
    # The first row's selector repeated: same native job, a second pair.
    at = args.index("--pilot-selector")
    extra = args + ["--pilot-selector", args[at + 1], args[at + 2]]
    assert dispatch_pilots(extra) == 3
    assert not gateway.submitted


def test_a_substituted_quantum_record_refuses(
        tmp_path, capsys, gateway, publish_pilots, dispatch_pilots):
    """An explicit consumer copy with bytes outside the sealed digest refuses."""
    args = publish_pilots(
        quantum_override=lambda completion: {
            # Same declared length and digest, different bytes on disk: the
            # bound reader must reject the substitution, not the descriptor.
            **completion,
            "quantum_record": {**completion["quantum_record"],
                               "path": str(_tampered_copy(
                                   Path(completion["quantum_record"]["path"]),
                                   tmp_path, completion["quantum_id"]))}})
    for index, word in enumerate(args):
        if word == "--pilot-quantum-record":
            name = Path(args[index + 1]).stem
            args[index + 1] = str(tmp_path / f"{name}.tampered.json")
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted
    assert "do not match their digest" in capsys.readouterr().err


def test_a_completion_naming_another_quantum_refuses(
        capsys, gateway, publish_pilots, dispatch_pilots):
    args = publish_pilots(
        mutate_completion=lambda completion: {**completion, "quantum_id": "layer-999"})
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted
    assert "another quantum" in capsys.readouterr().err


def _tampered_copy(path: Path, tmp_path: Path, quantum_id: str) -> Path:
    """A same-length sibling file carrying different bytes."""
    raw = bytearray(path.read_bytes())
    raw[0] = raw[0] ^ 0x01
    sibling = tmp_path / f"{quantum_id}.tampered.json"
    sibling.write_bytes(bytes(raw))
    return sibling


def test_override_is_explicit_and_persistent(tmp_path, dispatch_pilots):
    assert dispatch_pilots(["--force-unverified-pilot"]) == 0
    state = tmp_path / "out" / "layer-quanta" / "campaign-state.json"
    events = [json.loads(line) for line in state.read_text().splitlines()]
    intents = [event for event in events if event["event"] == "native-intent"]
    submissions = [event for event in events if event["event"] == "quantum-submitted"]
    assert len(intents) == len(submissions) == 3
    assert all(event["metadata"]["pilot_admission"]["mode"] == "override" for event in intents)
    assert all(event["pilot_admission"]["mode"] == "override" for event in submissions)


@pytest.mark.parametrize("fault", ["entry", "plan", "prepared", "adjoint", "regime"])
def test_sealed_invocation_mismatch_refuses(fault, gateway, publish_pilots, dispatch_pilots):
    args = publish_pilots()
    for result in gateway.results.values():
        command = result["argv"]
        if fault == "entry":
            command[command.index("prismaquant.joint_cost_quantum")] = "foreign.module"
        elif fault == "regime":
            position = command.index("--spec") + 1
            spec = json.loads(command[position])
            spec["env"]["PRISMAQUANT_STAGE_B_REPLAY_REGIME"] = "capture_batch=4"
            command[position] = json.dumps(spec)
        else:
            flag = {"plan": "--plan-sha256", "prepared": "--prepared-sha256",
                    "adjoint": "--adjoint-slice-sha256"}[fault]
            command[command.index(flag) + 1] = "e" * 64
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted


def test_replaced_record_shape_refuses(tmp_path, gateway, publish_pilots, dispatch_pilots):
    from prismaquant.cost_stage_checkpoint import canonical_json_sha256
    from prismaquant.stage_inputs import read_bound

    args = publish_pilots()
    for result in gateway.results.values():
        completion = json.loads(result["payload"])
        entry = completion["quantum_record"]
        record = json.loads(read_bound({"path": entry["path"], "sha256": entry["sha256"]},
                                       "pilot completion quantum record"))
        record["chunks"][0]["end_bytes"] += 1
        del record["identity_sha256"]
        record["identity_sha256"] = canonical_json_sha256(record, where="altered record")
        wire = json.dumps(record).encode()
        altered = tmp_path / f"altered-{record['quantum_id']}.json"
        altered.write_bytes(wire)
        completion["quantum_record"] = {"path": str(altered),
                                        "sha256": hashlib.sha256(wire).hexdigest(),
                                        "bytes": len(wire)}
        command = result["argv"]
        command[command.index("--quantum-sha256") + 1] = completion["quantum_record"]["sha256"]
        position = args.index(entry["sha256"], args.index("--pilot-quantum-record"))
        args[position - 1:position + 1] = [str(altered), completion["quantum_record"]["sha256"]]
        result["payload"] = json.dumps(completion).encode()
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted


def test_a_foreign_launch_argv_is_not_the_supported_quantum_entry():
    from prismaquant.joint_dispatch_pilot import PilotRefused
    from tools import dispatch_joint_quanta as dispatch
    with pytest.raises(PilotRefused, match="not the supported containerized quantum entry"):
        dispatch._parse_pilot_invocation(["foreign"])


def test_legacy_unbound_result_refuses(gateway, publish_pilots, dispatch_pilots):
    args = publish_pilots()
    for result in gateway.results.values():
        result["payload"] = b'{"passed": true, "units_done": 1}\n'
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted


@pytest.mark.parametrize("fault", ["commit", "tree", "image"])
def test_resealed_unreviewed_source_refuses(fault, gateway, publish_pilots, dispatch_pilots):
    """The authenticated launch's commit/tree and container spec must match one reviewed contract;
    the counters' self-asserted code digest cannot replace review."""
    args = publish_pilots()
    for result in gateway.results.values():
        if fault in ("commit", "tree"):
            result["source"][fault] = "8" * 40
        else:
            command = result["argv"]
            spec = json.loads(command[4])
            spec["container"]["image"] = "sha256:" + "8" * 64
            command[4] = json.dumps(spec)
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted


def test_missing_independent_source_contract_refuses(gateway, publish_pilots, dispatch_pilots):
    args = publish_pilots()
    while "--pilot-source-contract" in args:
        start = args.index("--pilot-source-contract")
        del args[start:start + 3]
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted


def test_another_output_namespace_uses_only_the_authenticated_record(
        tmp_path, gateway, publish_pilots, dispatch_pilots):
    from prismaquant.cost_stage_checkpoint import canonical_json_sha256
    from prismaquant.stage_inputs import read_bound

    args = publish_pilots()
    for result in gateway.results.values():
        completion = json.loads(result["payload"])
        entry = completion["quantum_record"]
        record = json.loads(read_bound({"path": entry["path"], "sha256": entry["sha256"]},
                                       "pilot completion quantum record"))
        record["output_space"]["root"] = "/other-pilot-output/" + record["quantum_id"]
        del record["identity_sha256"]
        record["identity_sha256"] = canonical_json_sha256(record, where="pilot namespace")
        wire = json.dumps(record, indent=2).encode()
        moved = tmp_path / f"moved-{record['quantum_id']}.json"
        moved.write_bytes(wire)
        completion["quantum_record"] = {"path": str(moved),
                                        "sha256": hashlib.sha256(wire).hexdigest(),
                                        "bytes": len(wire)}
        command = result["argv"]
        command[command.index("--quantum") + 1] = "/absent-pilot-wire/" + record["quantum_id"]
        command[command.index("--quantum-sha256") + 1] = completion["quantum_record"]["sha256"]
        command[command.index("--output-root") + 1] = "/other-pilot-output"
        path = Path(completion["counters"]["path"])
        counters = json.loads(path.read_bytes())
        counters["identity_sha256"] = record["identity_sha256"]
        raw = json.dumps(counters).encode()
        path.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        completion["counters"].update(sha256=digest, bytes=len(raw))
        start = args.index(str(path))
        args[start + 1] = digest
        result["counters_bytes"] = raw
        position = args.index(entry["sha256"], args.index("--pilot-quantum-record"))
        args[position - 1:position + 1] = [str(moved), completion["quantum_record"]["sha256"]]
        result["payload"] = json.dumps(completion).encode()
    assert dispatch_pilots(args) == 0
    assert len(gateway.submitted) == 3


def test_foreign_selector_refuses(tmp_path, gateway, publish_pilots, dispatch_pilots):
    args = publish_pilots()
    foreign_path, foreign_sha, _ = _selection(tmp_path, "\u0192Z")
    args += ["--pilot-selector", str(foreign_path), foreign_sha]
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted


def test_original_wire_survives_a_distinct_producer_namespace(
        gateway, publish_pilots, dispatch_pilots):
    args = publish_pilots()
    for result in gateway.results.values():
        completion = json.loads(result["payload"])
        completion["quantum_record"]["path"] = "/workspace/producer-only/quantum.json"
        assert not Path(completion["quantum_record"]["path"]).exists()
        result["payload"] = json.dumps(completion).encode()
    assert dispatch_pilots(args) == 0
    assert len(gateway.submitted) == 3


@pytest.mark.parametrize("reference_fault", ["missing", "duplicate"])
def test_original_wire_reference_must_be_unique(
        capsys, reference_fault, gateway, publish_pilots, dispatch_pilots):
    args = publish_pilots()
    position = args.index("--pilot-quantum-record")
    reference = args[position:position + 3]
    if reference_fault == "missing":
        del args[position:position + 3]
    else:
        args += reference
    assert dispatch_pilots(args) == 3
    assert not gateway.submitted
    assert "one unique consumer reference" in capsys.readouterr().err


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
