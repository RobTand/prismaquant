"""Check the prepared-render route through the builder, binder and CLI (PQ #917).

The strict PWC tests use the real materializer and native resolver. They
check that each phase starts before file opens and serves bytes from stage.
They also check for pin IDs and verify that reader windows close after loads.
"""
from __future__ import annotations

from prismaquant import joint_quantum_row as quantum_row

import copy
import gzip
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import pytest

from prismaquant.joint_campaign_ledger import seal_quantum_record
import torch

ROOT = Path(__file__).resolve().parents[1]
for _entry in (ROOT, ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from prismaquant import io_engine
from prismaquant import joint_layer_quanta as jl
from test_quantum_executable_readset import (
    CALIB, N_BATCHES, N_PROBES, RENDER_PREREQ, STRIDED, _bound_inputs, _tiny_parent,
    _tiny_receipt, _write_boundary,
)
from prismaquant.staged_manifest import load_staged_manifest
from prismaquant.staged_tier_policy import staged_tier_policy_test_context
from staged_native_fixtures import bind, native_staged_state, publish_inputs
from prepared_input_fixtures import (
    LAYERS, FMT, SHAPE, WINDOWS_PER_LAYER, _qnames, _production_pkl, _execution,
    _render_files as _fixture_render_files,
)


@pytest.fixture(autouse=True)
def _native_policy(native_staged_state):
    with staged_tier_policy_test_context("ssd"):
        yield

WINDOW_PAIRS = (
    (0, (("unit-w00-a", "FMT-A"), ("unit-w00-b", "FMT-A"))),
    (1, (("unit-w01-a", "FMT-A"), ("unit-w01-b", "FMT-A"))),
)


@pytest.fixture(scope="module")
def sealed_checkpoint_inputs(tmp_path_factory):
    inputs = _bound_inputs(tmp_path_factory.mktemp("stageb"))
    Path(inputs[0]["campaign"]["plan_path"]).write_text("{}")
    return json.dumps(inputs)


@pytest.fixture
def bound_inputs(sealed_checkpoint_inputs):
    return json.loads(sealed_checkpoint_inputs)


def _render_files(tmp_path):
    """Real tiny serialized render files with real size/digest evidence."""
    files = {}
    for window, pairs in WINDOW_PAIRS:
        for name, fmt in pairs:
            path = tmp_path / "renders" / f"{name}.{fmt}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(torch.arange(8, dtype=torch.float32) + window, path)
            raw = path.read_bytes()
            files[(name, fmt)] = {
                "qname": name, "fmt": fmt, "path": str(path),
                "offset": 0, "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest()}
    return files


def _prepared_inputs(record, files):
    """The explicit prepared-input mode argument from sealed digests."""
    return {
        "schema": jl.PREPARED_INPUT_SCHEMA,
        "production_pkl_sha256": RENDER_PREREQ["production_pkl_sha256"],
        "unit_roster_sha256": RENDER_PREREQ["unit_roster_sha256"],
        "prepared_sha256": record["campaign"]["prepared_sha256"],
        "windows": [
            {"window_index": window,
             "members": [[name, fmt] for name, fmt in pairs],
             "entries": [dict(files[pair]) for pair in pairs]}
            for window, pairs in WINDOW_PAIRS],
    }


def _rebound_record_receipt(record, receipt):
    """A production-shaped receipt binds the same record (PQ #993).

    The tiny capture receipt carries campaign digests under run_identity
    only; production capture files seal them top-level too. Those are
    receipt-only fields outside every slice, so the record already bound to
    its slice of the tiny receipt is bound to the production-shaped one:
    the slice owner gives the same digest and nothing is re-sealed.
    """
    receipt = copy.deepcopy(receipt)
    campaign = record["campaign"]
    receipt["plan_sha256"] = campaign["plan_sha256"]
    receipt["prepared_sha256"] = campaign["prepared_sha256"]
    _slice, digest = jl.bind_adjoint_slice(
        receipt, record["layer"], plan_sha256=campaign["plan_sha256"],
        prepared_sha256=campaign["prepared_sha256"],
        scope=campaign["campaign_scope"], checkpoints=STRIDED)
    assert digest == record["adjoint"]["slice_sha256"]
    return record, receipt


#: The spill root a spill-sealed fixture row's spec declares.
SPILL_ROOT = "/home/rob/pb-scratch/stage-b-spill"


def _fixture_spill_bound():
    """A small, valid sealed spill bound (one dense target, batch 1)."""
    from prismaquant.joint_replay_spill import (
        SpillTarget, seal_spill_bound, spill_geometry)
    return seal_spill_bound(
        spill_geometry({"t": SpillTarget(8, 16)}, [("t",)], pending={"t"},
                       batch_tokens=[4], n_probes=N_PROBES, element_size=2,
                       experts_per_token=None),
        block=4096, capture_batch=1, element_dtype="bfloat16")


def _spill_spec(ceiling, *, regime=None):
    """A container spec declaring the Stage B spill with a spec ceiling."""
    env = {"PRISMAQUANT_STAGE_B_SPILL_ROOT": SPILL_ROOT,
           "PRISMAQUANT_STAGE_B_SPILL_MAX_BYTES": str(ceiling)}
    if regime is not None:
        env["PRISMAQUANT_STAGE_B_REPLAY_REGIME"] = regime
    return {"container": {"image": "sha256:" + "0" * 64,
                          "mounts": [{"source": SPILL_ROOT, "target": SPILL_ROOT,
                                      "readonly": False}]},
            "env": env}


def _bind_prepared(tmp_path, root, *, replay_mode=None, spill_bound=None,
                   inputs=None):
    """Real builder + real binder prepared-input sealing (no hand-seal)."""
    record, receipt, parent, _ = inputs or _bound_inputs(tmp_path, root=root)
    record, receipt = _rebound_record_receipt(record, receipt)
    files = _render_files(tmp_path)
    prepared = _prepared_inputs(record, files)
    manifest = jl.build_quantum_executable_manifest(
        record, receipt, parent, strided_boundaries=STRIDED,
        n_probes=N_PROBES, calib=dict(CALIB),
        render_prerequisite=dict(RENDER_PREREQ),
        prepared_inputs=prepared, replay_mode=replay_mode)
    wire = jl.seal_manifest_bytes(manifest)
    manifest_path = Path(jl.bound_readset_directory(root)) / "layer-002.executable.json.gz"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(wire)
    bound = jl.bind_quantum_executable(
        record, receipt, parent, manifest=manifest,
        manifest_path=str(manifest_path),
        manifest_sha256=hashlib.sha256(wire).hexdigest(),
        output_root=root, strided_boundaries=STRIDED, n_probes=N_PROBES,
        calib=dict(CALIB), render_prerequisite=dict(RENDER_PREREQ),
        prepared_inputs=prepared, replay_mode=replay_mode,
        spill_bound=spill_bound)
    return bound, receipt, parent, manifest, files, prepared


def _dispatch_prepared(tmp_path, monkeypatch, *, replay_mode=None,
                       spill_bound=None, inputs=None):
    """Normal-CLI dispatch layout around the binder-sealed row.

    A spill-sealed row seals ``spill_bound`` (a small valid one by default)
    under a spec that declares the spill, as the dispatcher requires.
    """
    import dispatch_joint_quanta as dispatch
    spec = tmp_path / "spec.json"
    if replay_mode == "spill":
        if spill_bound is None:
            spill_bound = _fixture_spill_bound()
        spec.write_text(json.dumps(_spill_spec(1 << 30)))
    else:
        spec.write_text(json.dumps(
            {"container": {"image": "sha256:" + "0" * 64}, "env": {}}))
    monkeypatch.setattr(dispatch, "SPEC_PATH", spec)
    root = str(tmp_path / "run")
    bound, receipt, _parent, manifest, _files, _prepared = _bind_prepared(
        tmp_path, root, replay_mode=replay_mode, spill_bound=spill_bound, inputs=inputs)
    plan = Path(bound["campaign"]["plan_path"])
    if not plan.exists():
        plan.write_text("{}")  # The dispatcher reads the plan before it publishes.
    records, receipt_path, out = _dispatch_layout(tmp_path, bound, receipt)
    return dispatch, bound, receipt, manifest, records, receipt_path, out


def _dispatch_layout(tmp_path, bound, receipt):
    records = tmp_path / "records"
    records.mkdir()
    (records / "layer-002.json").write_text(json.dumps(bound))
    receipt_path = tmp_path / "adjoint-capture.json"
    receipt_path.write_text(json.dumps(receipt))
    out = tmp_path / "out"
    out.mkdir()
    return records, receipt_path, out


# -- builder ---------------------------------------------------------------

def test_builder_declares_one_render_phase_per_retained_window(tmp_path, bound_inputs):
    record, receipt, parent, _ = bound_inputs
    files = _render_files(tmp_path)
    manifest = jl.build_quantum_executable_manifest(
        record, receipt, parent, strided_boundaries=STRIDED,
        n_probes=N_PROBES, calib=dict(CALIB),
        render_prerequisite=dict(RENDER_PREREQ),
        prepared_inputs=_prepared_inputs(record, files))
    names = [phase["name"] for phase in manifest["read_plan"]["phases"]]
    assert names == list(quantum_row.quantum_executable_phase_names(
        [3], 2, n_probes=N_PROBES, replay_windows=len(record["windows"]),
        render_phases=True))
    for window, _ in WINDOW_PAIRS:
        render = f"render-{window:02d}"
        replay = f"replay-{window:02d}-p0"
        assert names.index(render) + 1 == names.index(replay), (
            f"{render} is not sealed immediately before its replay phases")
    annotation = manifest["annotations"]["prepared_input"]
    assert annotation["schema"] == jl.PREPARED_INPUT_SCHEMA
    assert annotation["prepared_sha256"] == record["campaign"][
        "prepared_sha256"]
    assert [window["window_index"] for window in annotation["windows"]] == [
        window["window_index"] for window in record["windows"]]
    for window in annotation["windows"]:
        phase = next(phase for phase in manifest["read_plan"]["phases"]
                     if phase["name"] == f"render-{window['window_index']:02d}")
        assert phase["entry_indices"] == window["entry_indices"]
        assert len(window["members"]) == len(window["entry_indices"]) == 2


def test_builder_keeps_legacy_bytes_without_prepared_inputs(bound_inputs):
    record, receipt, parent, kwargs = bound_inputs
    manifest = jl.build_quantum_executable_manifest(
        record, receipt, parent, strided_boundaries=STRIDED,
        n_probes=N_PROBES, calib=dict(CALIB),
        render_prerequisite=dict(RENDER_PREREQ))
    assert "prepared_input" not in manifest["annotations"]
    assert [phase["name"] for phase in manifest["read_plan"]["phases"]] == (
        list(quantum_row.quantum_executable_phase_names(
            [3], 2, n_probes=N_PROBES,
            replay_windows=len(record["windows"]))))
    assert manifest == kwargs["manifest"]


def test_builder_refuses_foreign_prepared_roster(tmp_path, bound_inputs):
    record, receipt, parent, _ = bound_inputs
    files = _render_files(tmp_path)
    prepared = _prepared_inputs(record, files)
    prepared["unit_roster_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="foreign production pickle|foreign"):
        jl.build_quantum_executable_manifest(
            record, receipt, parent, strided_boundaries=STRIDED,
            n_probes=N_PROBES, calib=dict(CALIB),
            render_prerequisite=dict(RENDER_PREREQ),
            prepared_inputs=prepared)


def test_builder_refuses_uncovered_window(tmp_path, bound_inputs):
    record, receipt, parent, _ = bound_inputs
    files = _render_files(tmp_path)
    prepared = _prepared_inputs(record, files)
    prepared["windows"] = prepared["windows"][:1]
    with pytest.raises(ValueError, match="not the sealed retained windows"):
        jl.build_quantum_executable_manifest(
            record, receipt, parent, strided_boundaries=STRIDED,
            n_probes=N_PROBES, calib=dict(CALIB),
            render_prerequisite=dict(RENDER_PREREQ),
            prepared_inputs=prepared)


def test_binder_carries_prepared_membership_into_record(tmp_path, bound_inputs):
    root = str(tmp_path / "run")
    bound, _receipt, _parent, manifest, _files, _prepared = _bind_prepared(
        tmp_path, root, inputs=bound_inputs)
    block = bound["executable_readset"]
    announced = manifest["annotations"]["prepared_input"]
    carried = block["prepared_input"]
    for key in ("schema", "production_pkl_sha256", "unit_roster_sha256",
                "prepared_sha256"):
        assert carried[key] == announced[key]
    assert len(carried["windows"]) == len(announced["windows"])
    for carried_window, announced_window in zip(
            carried["windows"], announced["windows"]):
        for key in ("window_index", "members", "entry_indices"):
            assert carried_window[key] == announced_window[key]
        assert carried_window["entries"] == [
            {key: manifest["entries"][index][key]
             for key in ("path", "offset", "bytes", "sha256")}
            for index in announced_window["entry_indices"]]
        assert all(item["offset"] == 0 for item in
                   carried_window["entries"])
    assert block["phases"] == [phase["name"]
                               for phase in manifest["read_plan"]["phases"]]


def test_prepared_membership_against_resolved_windows():
    resolved = [
        {"window_index": 0, "names": ["unit-w00-a", "unit-w00-b"]},
        {"window_index": 1, "names": ["unit-w01-a", "unit-w01-b"]},
    ]
    sealed = [
        {"window_index": 0,
         "members": [["unit-w00-a", "FMT-A"], ["unit-w00-b", "FMT-A"]]},
        {"window_index": 1,
         "members": [["unit-w01-a", "FMT-A"], ["unit-w01-b", "FMT-A"]]},
    ]
    jl.check_prepared_windows_against_resolved(
        sealed, resolved, quantum_id="layer-002")
    foreign = copy.deepcopy(sealed)
    foreign[1]["members"] = [["unit-w01-a", "FMT-A"],
                             ["unit-evil", "FMT-A"]]
    with pytest.raises(ValueError, match="disagree with the sealed budget"):
        jl.check_prepared_windows_against_resolved(
            foreign, resolved, quantum_id="layer-002")
    with pytest.raises(ValueError, match="admits"):
        jl.check_prepared_windows_against_resolved(
            sealed[:1], resolved, quantum_id="layer-002")


# -- production dispatch ----------------------------------------------------

def test_dispatch_main_accepts_complete_prepared_input_contract(
        tmp_path, monkeypatch, capsys, bound_inputs):
    (dispatch, bound, _receipt, _manifest, records, receipt_path,
     out) = _dispatch_prepared(tmp_path, monkeypatch, inputs=bound_inputs)
    gateway = dispatch.FakeGateway()
    code = dispatch.main(
        ["--timeout-s", "3600", "--records", str(records), "--output-root", str(out),
         "--adjoint-receipt", str(receipt_path)], _gateway=gateway,
        # No checkpoint behind the fixture; coverage is tested on its own
        # (test_readset_coverage_1095).
        _coverage=lambda rows: [])
    refused = capsys.readouterr().err
    assert code == 0, (
        f"production main refuses the complete prepared-input contract "
        f"(exit {code}: {refused.strip()}); every executable row still "
        "refuses before submission")
    assert len(gateway.submitted) == 1
    application_row = gateway.submitted[0]["row"]
    argv = application_row["argv"]
    wire = Path(bound["executable_readset"]["manifest_path"]).read_bytes()
    digest = hashlib.sha256(wire).hexdigest()
    assert digest in " ".join(argv)


def test_dispatch_main_still_refuses_legacy_sequencing_row(
        tmp_path, monkeypatch, capsys, bound_inputs):
    import dispatch_joint_quanta as dispatch
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(
        {"container": {"image": "sha256:" + "0" * 64}, "env": {}}))
    monkeypatch.setattr(dispatch, "SPEC_PATH", spec)
    record, receipt, parent, kwargs = bound_inputs
    record, receipt = _rebound_record_receipt(record, receipt)
    manifest = jl.build_quantum_executable_manifest(
        record, receipt, parent, strided_boundaries=STRIDED,
        n_probes=N_PROBES, calib=dict(CALIB),
        render_prerequisite=dict(RENDER_PREREQ))
    wire = jl.seal_manifest_bytes(manifest)
    assert "prepared_input" not in manifest["annotations"]
    root = str(tmp_path / "run")
    manifest_path = Path(jl.bound_readset_directory(root)) / "layer-002.executable.json.gz"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(wire)
    bound = jl.bind_quantum_executable(record, receipt, parent, **dict(
        kwargs, manifest=manifest, manifest_path=str(manifest_path), output_root=root,
        manifest_sha256=hashlib.sha256(wire).hexdigest()))
    records, receipt_path, out = _dispatch_layout(tmp_path, bound, receipt)
    gateway = dispatch.FakeGateway()
    code = dispatch.main(
        ["--timeout-s", "3600", "--records", str(records), "--output-root", str(out),
         "--adjoint-receipt", str(receipt_path)], _gateway=gateway)
    refused = capsys.readouterr().err
    assert code == dispatch.EXIT_PRECONDITION_REFUSED
    assert "no accepted PB produced-output binding" in refused
    assert gateway.submitted == []


def test_dispatch_refuses_foreign_prepared_roster(
        tmp_path, monkeypatch, capsys, bound_inputs):
    (dispatch, bound, _receipt, manifest, records, receipt_path,
     out) = _dispatch_prepared(tmp_path, monkeypatch, inputs=bound_inputs)
    tampered = copy.deepcopy(manifest)
    tampered["annotations"]["prepared_input"][
        "production_pkl_sha256"] = "0" * 64
    wire = jl.seal_manifest_bytes(tampered)
    manifest_path = Path(bound["executable_readset"]["manifest_path"])
    manifest_path.write_bytes(wire)
    bound["executable_readset"]["manifest_sha256"] = hashlib.sha256(
        wire).hexdigest()
    (records / "layer-002.json").write_text(json.dumps(seal_quantum_record(bound)))
    gateway = dispatch.FakeGateway()
    code = dispatch.main(
        ["--timeout-s", "3600", "--records", str(records), "--output-root", str(out),
         "--adjoint-receipt", str(receipt_path)], _gateway=gateway)
    refused = capsys.readouterr().err
    assert code == dispatch.EXIT_PRECONDITION_REFUSED
    assert "foreign" in refused
    assert gateway.submitted == []


def test_dispatch_refuses_mover_reference_shaped_contract(
        tmp_path, monkeypatch, capsys, bound_inputs):
    """A valid-looking produced mover reference is not a read capability."""
    (dispatch, bound, _receipt, manifest, records, receipt_path,
     out) = _dispatch_prepared(tmp_path, monkeypatch, inputs=bound_inputs)
    impostor = copy.deepcopy(manifest)
    impostor["annotations"]["prepared_input"] = {
        "schema": "prismabuild.produced_output_batch.v1",
        "material": "f" * 64,
        "windows": impostor["annotations"]["prepared_input"]["windows"],
    }
    wire = jl.seal_manifest_bytes(impostor)
    manifest_path = Path(bound["executable_readset"]["manifest_path"])
    manifest_path.write_bytes(wire)
    bound["executable_readset"]["manifest_sha256"] = hashlib.sha256(
        wire).hexdigest()
    bound["executable_readset"]["prepared_input"] = copy.deepcopy(
        impostor["annotations"]["prepared_input"])
    (records / "layer-002.json").write_text(json.dumps(seal_quantum_record(bound)))
    gateway = dispatch.FakeGateway()
    code = dispatch.main(
        ["--timeout-s", "3600", "--records", str(records), "--output-root", str(out),
         "--adjoint-receipt", str(receipt_path)], _gateway=gateway)
    refused = capsys.readouterr().err
    assert code == dispatch.EXIT_PRECONDITION_REFUSED
    assert "sequencing-only" in refused
    assert gateway.submitted == []


# -- strict PWC acceptance (real leased stack, two retained windows) --------

def _leased_renders(tmp_path, monkeypatch, files):
    """Materialize declared renders through the existing native IO owner."""
    from prismaquant.production_weight_cache import ProductionWeightCache
    binding = publish_inputs(tmp_path, [Path(row["path"]) for row in files.values()])
    resolver = bind(monkeypatch, binding)
    weights = {(pair[0], pair[1]): files[pair]["path"] for pair in files}
    cache = ProductionWeightCache(weights=weights, levers={})
    cache.enable_lru(1 << 20)
    digests = {pair: files[pair]["sha256"] for pair in files}
    cache.require_file_load_sha256(
        digests,
        max_file_bytes=max(spec["bytes"] for spec in files.values()))
    return cache, resolver, binding


def test_strict_pwc_serves_two_windows_with_phase_order(
        tmp_path, monkeypatch):
    files = _render_files(tmp_path)
    cache, resolver, _binding = _leased_renders(
        tmp_path, monkeypatch, files)
    source_paths = {row["path"] for row in files.values()}
    source_opens = []

    def guard_source(open_file):
        def guarded(path, *args, **kwargs):
            if not isinstance(path, int) and os.fspath(path) in source_paths:
                source_opens.append(path)
                raise AssertionError("strict reader opened canonical source")
            return open_file(path, *args, **kwargs)
        return guarded

    monkeypatch.setattr(os, "open", guard_source(os.open))
    monkeypatch.setattr(Path, "open", guard_source(Path.open))
    order: list[str] = []
    current = {"phase": "none"}
    real_load = io_engine.load_file
    qname_by_path = {row["path"]: key[0] for key, row in files.items()}

    def recording_load(path, limit, **kwargs):
        # A retained window's renders are read by the IO engine (PQ #1294).
        order.append(f"open:{current['phase']}:{qname_by_path[str(path)]}")
        return real_load(path, limit, **kwargs)

    monkeypatch.setattr(io_engine, "load_file", recording_load)

    def enter_phase(name):
        current["phase"] = name
        order.append(f"phase:{name}")

    for window, pairs in WINDOW_PAIRS:
        keys = [(name, fmt) for name, fmt in pairs]
        name = f"render-{window:02d}"
        # Readiness at the window boundary with the existing API: check
        # every selected file without deserializing, before the phase is
        # entered and the loading pool reads.
        cache.plan_retained_window(
            keys, max_resident_bytes=1 << 20, max_workers=1,
            max_load_buffer_bytes=1 << 20)
        # This isolated PWC fixture announces its phase directly. The
        # generator/dispatcher and actual production readiness callback
        # are exercised by the PQ #917 bridge tests below.
        enter_phase(name)
        with cache.retained_window(
                keys, max_resident_bytes=1 << 20, max_workers=1,
                max_load_buffer_bytes=1 << 20) as _receipt:
            for key in keys:
                tensor = cache.get(*key)
                assert torch.equal(
                    tensor,
                    torch.arange(8, dtype=torch.float32) + window)
                receipt = cache.file_load_receipt(key, tensor)
                assert receipt["serving_tier"] == "stage"
    assert order.index("phase:render-00") < order.index(
        "open:render-00:unit-w00-a")
    assert order.index("phase:render-01") < order.index(
        "open:render-01:unit-w01-a")
    report = resolver.report()
    assert report["bytes_from_pool"] == 0
    assert report["bytes_from_stage"] > 0
    assert report["serving_tiers"] and all(
        tier["pin_id"] for tier in report["serving_tiers"])
    assert not source_opens
    assert resolver._windows == 0
    descriptors = [fd for fd, _signature in resolver._fds.values()]
    assert descriptors
    resolver.close()
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_strict_pwc_corrupt_staged_payload_fails_clear(
        tmp_path, monkeypatch):
    files = _render_files(tmp_path)
    cache, resolver, binding = _leased_renders(
        tmp_path, monkeypatch, files)
    pair = ("unit-w00-a", "FMT-A")
    manifest = load_staged_manifest(binding["path"], binding["sha256"])
    staged = next(Path(row.object_path) for row in manifest.extents
                  if row.source_path == files[pair]["path"])
    raw = bytearray(staged.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    staged.chmod(0o600)
    staged.write_bytes(bytes(raw))
    with pytest.raises(Exception):
        with cache.retained_window(
                [pair], max_resident_bytes=1 << 20, max_workers=1,
                max_load_buffer_bytes=1 << 20):
            cache.prefetch([pair], max_workers=1)
    assert resolver.report()["bytes_from_pool"] == 0
    assert resolver._windows == 0


def test_strict_pwc_undeclared_render_refuses(tmp_path, monkeypatch):
    files = _render_files(tmp_path)
    from prismaquant.production_weight_cache import ProductionWeightCache
    ghost = tmp_path / "renders" / "ghost.FMT-A.pt"
    torch.save(torch.arange(8, dtype=torch.float32), ghost)
    weights = {(pair[0], pair[1]): files[pair]["path"] for pair in files}
    weights[("ghost", "FMT-A")] = str(ghost)
    cache = ProductionWeightCache(weights=weights, levers={})
    cache.enable_lru(1 << 20)
    cache.require_file_load_sha256(
        {pair: files[pair]["sha256"] for pair in files} | {
            ("ghost", "FMT-A"): hashlib.sha256(
                ghost.read_bytes()).hexdigest()},
        max_file_bytes=max(
            [spec["bytes"] for spec in files.values()]
            + [ghost.stat().st_size]))
    # The ghost file is declared to PWC but staged NOWHERE: the strict
    # resolver must refuse before any pool byte serves.
    binding = publish_inputs(tmp_path, [Path(row["path"]) for row in files.values()])
    resolver = bind(monkeypatch, binding)
    with pytest.raises(Exception):
        cache.prefetch([("ghost", "FMT-A")], max_workers=1)
    assert resolver.report()["bytes_from_pool"] == 0
    assert resolver._windows == 0


def test_progress_reports_render_phases_without_pricing_units():
    from prismaquant.joint_cost_quantum import ChunkFrontier, QuantumProgress
    frontier = ChunkFrontier(
        chunks=[{"name": "layer-002-c000", "start_bytes": 0,
                 "end_bytes": 200}],
        windows=[{"render_file_upper_bound_bytes": 200}])
    progress = QuantumProgress(frontier=frontier, base_units=0,
                               log=lambda message: None)
    progress._phases = ["head", "checkpoint-load",
                        "chain-003-source", "chain-003-bound",
                        "own-002-source",
                        "render-00", "replay-00-p0", "replay-00-p1",
                        "render-01", "replay-01-p0", "replay-01-p1"]
    progress.enter_head(3)
    units = progress.units()
    progress.enter_read_phase("render-00")
    assert progress._phase == "render-00"
    assert progress.units() == units
    progress.enter_read_phase("replay-00-p0")
    assert progress._phase == "replay-00-p0"
    assert progress.units() == units


# Prepared-input derivation, dispatch and native immutable PWC route (PQ #917).
# The three completion requirements execute here against a tiny fixture with
# an ACTUAL prepared pickle (a real ProductionWeightCache with real render
# files and sealed verified cells, loaded once by the generator):
#
# 1. ``tools/regenerate_joint_quanta.py --executable-readsets`` derives each
#    layer's prepared contract from the pickle through the existing retained
#    planners (no forged annotations); the emitted manifests carry one render
#    phase per retained window.
# 2. The production ``before_window`` body (``prepare_retained_window_read``)
#    enters the render phase and then awaits the window's exact sealed entries
#    through the existing strict readiness API before the loading pool reads
#    its immutable inputs.
# 3. The integrated fixture runs normal generator CLI -> normal dispatcher CLI
#    (FakeGateway submission seam only, no private validator) -> immutable
#    staged inputs -> the production readiness body -> strict PWC reads, with
#    exact tensor bytes, reader closure and zero pool bytes. The separate
#    native bridge proof delays second-window warming and uses stock afterok
#    to exclude the consumer until publication.
#
# CPU/meta scope: model kernels are tiny synthetic tensors; no GPU campaign
# claim. Progress transport remains a separate migration obligation.

def _campaign_files(tmp_path, *, execution=None, model_config=None):
    """Plan/prepared/parent/derivation/partition/receipt files + digests.

    ``execution`` adds fields to the plan's execution block; ``model_config``
    writes the source ``config.json``.
    """
    files = _fixture_render_files(tmp_path)
    pkl_path = _production_pkl(tmp_path, files)
    pkl_sha = hashlib.sha256(pkl_path.read_bytes()).hexdigest()
    out_root = tmp_path / "run"
    model_dir = tmp_path / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    if model_config is not None:
        (model_dir / "config.json").write_text(json.dumps(model_config))
    calib = tmp_path / "calib.pt"
    torch.save(torch.arange(16, dtype=torch.float32), calib)
    plan = {
        "output_root": str(out_root),
        "model": str(model_dir),
        "execution": {**_execution(), **(execution or {})},
        "calibration_input": {
            "path": str(calib),
            "sha256": hashlib.sha256(calib.read_bytes()).hexdigest()},
        "distributed_campaign": {},
    }
    parent = _tiny_parent()
    parent["mount_prefix"] = str(tmp_path)
    for entry in parent["entries"]:
        entry["path"] = entry["path"].replace("/fixture/model", str(model_dir))
    prepared = {
        "formats_by_qname": {
            name: [FMT] for layer in LAYERS for name in _qnames(layer)},
        "production_cache": {"path": str(pkl_path), "sha256": pkl_sha},
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    prepared_path = tmp_path / "prepared.json"
    prepared_path.write_text(json.dumps(prepared))
    parent_path = tmp_path / "parent.json"
    parent_path.write_text(json.dumps(parent))
    derivation = {"chunk_target_bytes": 200, "stride": 2,
                  "ram_window_gib": 160, "max_resident_consumers": 2}
    derivation_path = tmp_path / "derivation.json"
    derivation_path.write_text(json.dumps(derivation))
    partition = {"windows_by_layer": {str(layer): WINDOWS_PER_LAYER
                                      for layer in LAYERS}}
    partition_path = tmp_path / "partition.json"
    partition_path.write_text(json.dumps(partition))
    campaign = {
        "plan_sha256": hashlib.sha256(
            plan_path.read_bytes()).hexdigest(),
        "prepared_sha256": hashlib.sha256(
            prepared_path.read_bytes()).hexdigest(),
        "campaign_scope": parent["annotations"]["campaign_scope"],
    }
    receipt = _tiny_receipt(tmp_path, campaign)
    receipt["boundary_entries"]["0"] = [
        _write_boundary(tmp_path / "adjoint", 0, batch)
        for batch in range(N_BATCHES)]
    receipt["plan_sha256"] = campaign["plan_sha256"]
    receipt["prepared_sha256"] = campaign["prepared_sha256"]
    receipt_path = tmp_path / "adjoint-capture.json"
    receipt_path.write_text(json.dumps(receipt))
    return {
        "files": files, "plan": plan, "prepared": prepared,
        "plan_path": plan_path, "prepared_path": prepared_path,
        "parent_path": parent_path, "derivation_path": derivation_path,
        "partition_path": partition_path, "receipt_path": receipt_path,
        "campaign": campaign,
        "parent_sha": hashlib.sha256(
            parent_path.read_bytes()).hexdigest(),
    }


def _run_regen(tmp_path, *extra, execution=None, model_config=None):
    """The normal generator CLI; returns (records_dir, out_root)."""
    import regenerate_joint_quanta as regen
    layout = _campaign_files(tmp_path, execution=execution,
                             model_config=model_config)
    records_out = tmp_path / "regen" / "records"
    code = regen.main([
        "--plan", str(layout["plan_path"]),
        "--plan-sha256", layout["campaign"]["plan_sha256"],
        "--prepared", str(layout["prepared_path"]),
        "--prepared-sha256", layout["campaign"]["prepared_sha256"],
        "--parent-manifest", str(layout["parent_path"]),
        "--parent-manifest-sha256", layout["parent_sha"],
        "--derivation", str(layout["derivation_path"]),
        "--partition", str(layout["partition_path"]),
        "--records-out", str(records_out),
        "--output-root", str(tmp_path / "run"),
        "--adjoint-receipt", str(layout["receipt_path"]),
        "--executable-readsets",
        *extra,
    ])
    assert code == 0, f"generator CLI refuses the bridge fixture: {code}"
    return layout, records_out


# -- requirement 1: real derivation -----------------------------------------

def test_regen_cli_derives_prepared_contracts(tmp_path):
    layout, records_out = _run_regen(tmp_path)
    paths = sorted(records_out.glob("layer-*.json"))
    assert len(paths) == len(LAYERS)
    for record_path in paths:
        record = json.loads(record_path.read_text())
        block = record["executable_readset"]
        prepared = block["prepared_input"]
        assert prepared["schema"] == jl.PREPARED_INPUT_SCHEMA
        assert prepared["production_pkl_sha256"] == layout[
            "prepared"]["production_cache"]["sha256"]
        assert prepared["prepared_sha256"] == layout["campaign"][
            "prepared_sha256"]
        assert [w["window_index"] for w in prepared["windows"]] == list(
            range(WINDOWS_PER_LAYER))
        manifest = json.loads(gzip.decompress(Path(block["manifest_path"]).read_bytes()))
        names = [p["name"] for p in manifest["read_plan"]["phases"]]
        for window in range(WINDOWS_PER_LAYER):
            assert names.index(f"render-{window:02d}") + 1 == names.index(
                f"replay-{window:02d}-p0")
        for window in prepared["windows"]:
            assert len(window["members"]) == 1
            assert len(window["entries"]) == 1
            entry = window["entries"][0]
            assert entry["offset"] == 0
            assert entry["bytes"] > 0
            assert Path(entry["path"]).stat().st_size == entry["bytes"]
            assert hashlib.sha256(
                Path(entry["path"]).read_bytes()).hexdigest() == entry[
                "sha256"]


# The spill bound (WS-SB4): 3 calibration rows of 8 tokens, one row per batch,
# captured 2 batches per pass -> groups of 16 and 8 tokens, 24 in all.
SPILL_EXECUTION = {"n_calib_samples": 3, "calib_seqlen": 8, "probe_microbatch": 1}
QWEN3_CONFIG = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}


@pytest.mark.parametrize("grid, reservation", [(None, 61440), (512, 18432)])
def test_regen_spill_mode_seals_the_spill_bound(tmp_path, grid, reservation):
    """``--replay-mode spill`` seals every record's spill bound.

    Each layer has two windows of one dense 16x32 target, so a token spills
    64 input and 32 gradient elements. In bf16 over 24 tokens that is
    3072 + 2 probes x 1536 = 6144 bytes, in (2 + 1) x 2 targets x 2 groups
    = 12 parts. The reservation adds 12 x (512 + grid) and rounds to the
    grid: 61440 on the default 4096-byte grid, 18432 on a 512-byte one.
    """
    from prismaquant.joint_replay_spill import check_spill_bound
    extra = ["--replay-mode", "spill", "--replay-regime", "capture_batch=2"]
    if grid is not None:
        extra += ["--spill-block-bytes", str(grid)]
    _layout, records_out = _run_regen(
        tmp_path, *extra, execution=SPILL_EXECUTION, model_config=QWEN3_CONFIG)
    paths = sorted(records_out.glob("layer-*.json"))
    assert len(paths) == len(LAYERS)
    for record_path in paths:
        bound = json.loads(record_path.read_text())[
            "executable_readset"]["spill_bound"]
        assert check_spill_bound(bound) == reservation
        assert bound["block"] == (grid or 4096)
        assert bound["capture_batch"] == 2
        assert bound["element_dtype"] == "bfloat16"
        geometry = bound["geometry"]
        assert geometry["tokens"] == 24
        assert geometry["max_batch_tokens"] == 16
        assert geometry["total_bytes"] == 6144
        assert geometry["max_parts"] == 12


def test_regen_windowed_mode_seals_no_spill_bound(tmp_path):
    _layout, records_out = _run_regen(tmp_path)
    for record_path in sorted(records_out.glob("layer-*.json")):
        assert "spill_bound" not in json.loads(
            record_path.read_text())["executable_readset"]


def test_regen_refuses_unadmittable_budget(tmp_path, capsys, monkeypatch):
    import regenerate_joint_quanta as regen

    # PQ #1049: the Stage A receipt and its run header bind the plan they
    # were captured under, so tightening a copy of the plan after the fact
    # refuses on the header's plan digest before the budget is ever
    # checked. Build the whole campaign under the tight plan instead.
    base_execution = _execution

    def tight_execution():
        execution = base_execution()
        execution["retained_operator_windows"]["budget"][
            "statistics_cap_bytes"] = 2048
        return execution

    monkeypatch.setattr(sys.modules[__name__], "_execution", tight_execution)
    layout = _campaign_files(tmp_path)
    plan_sha = layout["campaign"]["plan_sha256"]
    records_out = tmp_path / "regen-tight" / "records"
    capsys.readouterr()
    code = regen.main([
        "--plan", str(layout["plan_path"]), "--plan-sha256", plan_sha,
        "--prepared", str(layout["prepared_path"]),
        "--prepared-sha256", layout["campaign"]["prepared_sha256"],
        "--parent-manifest", str(layout["parent_path"]),
        "--parent-manifest-sha256", layout["parent_sha"],
        "--derivation", str(layout["derivation_path"]),
        "--partition", str(layout["partition_path"]),
        "--records-out", str(records_out),
        "--output-root", str(tmp_path / "run-tight"),
        "--adjoint-receipt", str(layout["receipt_path"]),
        "--executable-readsets",
    ])
    err = capsys.readouterr().err
    assert code != 0
    assert (f"plan {plan_sha} seals an operator-declared retained budget "
            "that does not admit layer") in err, err
    assert "derive_policy" in err, err
    assert list(records_out.glob("layer-*.json")) == []


def test_regen_refuses_tampered_production_pickle(tmp_path):
    import regenerate_joint_quanta as regen
    layout = _campaign_files(tmp_path)
    pkl_path = Path(layout["prepared"]["production_cache"]["path"])
    raw = bytearray(pkl_path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    pkl_path.write_bytes(bytes(raw))
    records_out = tmp_path / "regen-tampered" / "records"
    code = regen.main([
        "--plan", str(layout["plan_path"]),
        "--plan-sha256", layout["campaign"]["plan_sha256"],
        "--prepared", str(layout["prepared_path"]),
        "--prepared-sha256", layout["campaign"]["prepared_sha256"],
        "--parent-manifest", str(layout["parent_path"]),
        "--parent-manifest-sha256", layout["parent_sha"],
        "--derivation", str(layout["derivation_path"]),
        "--partition", str(layout["partition_path"]),
        "--records-out", str(records_out),
        "--output-root", str(tmp_path / "run-tampered"),
        "--adjoint-receipt", str(layout["receipt_path"]),
        "--executable-readsets",
    ])
    assert code != 0
    assert list(records_out.glob("layer-*.json")) == []


def test_derive_refuses_missing_verified_cell(tmp_path):
    from prismaquant.joint_cost_quantum import derive_layer_prepared_inputs
    files = _fixture_render_files(tmp_path)
    pkl_path = _production_pkl(tmp_path, files)
    cache = pickle.loads(pkl_path.read_bytes())
    victim = (_qnames(2)[0], FMT)
    del cache.metadata["verified_cells"][victim]
    formats = {name: [FMT] for name in _qnames(2)}
    record = {"layer": 2, "quantum_id": "layer-002",
              "windows": [{"window_index": 0}, {"window_index": 1}],
              "campaign": {"unit_roster_sha256": "0" * 64}}
    with pytest.raises(ValueError, match="no verified cell"):
        derive_layer_prepared_inputs(
            record, execution=_execution(),
            formats_by_qname=formats, production_cache=cache,
            prepared_sha256="1" * 64, production_pkl_sha256="8" * 64,
            unit_roster_sha256="0" * 64)


def test_check_rejects_nonzero_offset(tmp_path):
    record, receipt, parent, _kwargs = _tiny_parent_and_bound(tmp_path)
    files = _offset_files(tmp_path)
    prepared = {
        "schema": jl.PREPARED_INPUT_SCHEMA,
        "production_pkl_sha256": "8" * 64,
        "unit_roster_sha256": "7" * 64,
        "prepared_sha256": record["campaign"]["prepared_sha256"],
        "windows": [{"window_index": 0,
                     "members": [["unit-x", "FMT-A"]],
                     "entries": [files[0]]},
                    {"window_index": 1,
                     "members": [["unit-y", "FMT-A"]],
                     "entries": [files[1]]}],
    }
    with pytest.raises(ValueError, match="whole-file"):
        jl.check_prepared_input_windows(
            prepared, window_indices=range(2), where="prepared inputs")


def _tiny_parent_and_bound(tmp_path):
    from test_quantum_executable_readset import _bound_inputs
    record, receipt, parent, kwargs = _bound_inputs(tmp_path)
    return record, receipt, parent, kwargs


def _offset_files(tmp_path):
    import torch as _torch
    out = []
    for index, name in enumerate(("unit-x", "unit-y")):
        path = tmp_path / "renders" / f"{name}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        _torch.save(_torch.arange(8, dtype=_torch.float32), path)
        raw = path.read_bytes()
        out.append({"qname": name, "fmt": "FMT-A", "path": str(path),
                    "offset": 8 if index == 0 else 0, "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest()})
    return out


def _dispatch_bridge(tmp_path, monkeypatch):
    """Normal generator/dispatcher CLI, replacing only native submission."""
    import dispatch_joint_quanta as dispatch

    layout, records = _run_regen(tmp_path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"container": {"image": "sha256:" + "0" * 64},
                                "env": {}}))
    monkeypatch.setattr(dispatch, "SPEC_PATH", spec)
    gateway = dispatch.FakeGateway()
    # Four fake quanta and no pilot run: the explicit, recorded override
    # (production pilot admission is unchanged; PQ #1811 did the same).
    assert dispatch.main([
        "--timeout-s", "3600", "--records", str(records), "--output-root", str(tmp_path / "dispatch"),
        "--adjoint-receipt", str(layout["receipt_path"]),
        "--force-unverified-pilot"], _gateway=gateway,
        # No checkpoint behind the fixture; coverage is tested on its own
        # (test_readset_coverage_1095).
        _coverage=lambda rows: []) == 0
    assert len(gateway.submitted) == len(LAYERS)
    record = json.loads((records / "layer-002.json").read_text())
    block = record["executable_readset"]
    wire = Path(block["manifest_path"]).read_bytes()
    digest = hashlib.sha256(wire).hexdigest()
    submitted = next(row for row in gateway.submitted
                     if row["quantum_id"] == record["quantum_id"])
    application_row = submitted["row"]
    argv = application_row["argv"]
    assert argv[argv.index("--data-manifest-sha256") + 1] == digest
    phases = [phase["name"] for phase in json.loads(gzip.decompress(wire))["read_plan"]["phases"]]
    assert phases == block["phases"]
    return layout, record, phases


def _consume_bridge(layout, record, phases, resolver, monkeypatch):
    """Actual readiness and PWC byte/lifetime checks, also used by Flux proof."""
    from prismaquant.joint_cost_quantum import (
        ChunkFrontier, QuantumProgress, prepare_retained_window_read)
    from test_native_strict_reader_contract import _forbid_source

    windows = record["executable_readset"]["prepared_input"]["windows"]
    order = []
    sources = [_forbid_source(monkeypatch, Path(entry["path"]))
               for window in windows for entry in window["entries"]]
    assert resolver.declared_readset() == {
        entry["path"]: [(0, entry["bytes"])]
        for window in windows for entry in window["entries"]}
    progress = QuantumProgress(frontier=ChunkFrontier(chunks=[], windows=[]))
    # Local phase data is the actual dispatched roster. Progress transport is
    # deliberately not injected; its independent migration stays in slice4.
    progress._phases = tuple(phases)
    real_enter = progress.enter_read_phase

    def enter(phase):
        real_enter(phase)
        assert progress._phase == phase
        order.append(f"phase:{phase}")

    monkeypatch.setattr(progress, "enter_read_phase", enter)
    cache = pickle.loads(Path(layout["prepared"]["production_cache"][
        "path"]).read_bytes())
    cache.enable_lru(1 << 20)
    cache.require_file_load_sha256(
        {pair: row["sha256"] for pair, row in layout["files"].items()},
        max_file_bytes=max(Path(row["path"]).stat().st_size
                           for row in layout["files"].values()))
    real_load = io_engine.load_file

    def load_file(path, limit, **kwargs):
        # A retained window's renders are read by the IO engine (PQ #1294),
        # on its pool threads: record the phase each read opens in.
        order.append(f"open:{progress._phase}")
        return real_load(path, limit, **kwargs)

    monkeypatch.setattr(io_engine, "load_file", load_file)
    for window in windows:
        index = window["window_index"]
        keys = [tuple(pair) for pair in window["members"]]
        assert prepare_retained_window_read(
            index, record=record, progress=progress) == "ready"
        order.append(f"ready:{index}")
        with cache.retained_window(keys, max_resident_bytes=1 << 20,
                                   max_workers=1, max_load_buffer_bytes=1 << 20):
            for key in keys:
                actual = cache.get(*key)
                name_index = _qnames(2).index(key[0])
                expected = torch.arange(512, dtype=torch.float32).reshape(
                    *SHAPE) + 200 + name_index
                assert torch.equal(actual.view(torch.uint8),
                                   expected.view(torch.uint8))
                assert cache.file_load_receipt(key, actual)["serving_tier"] == "stage"
        for probe in range(N_PROBES):
            progress.enter_read_phase(f"replay-{index:02d}-p{probe}")
    for index in range(2):
        assert order.index(f"phase:render-{index:02d}") < order.index(f"ready:{index}")
        assert order.index(f"ready:{index}") < order.index(f"open:render-{index:02d}")
        assert order.index(f"open:render-{index:02d}") < order.index(
            f"phase:replay-{index:02d}-p0")
    report = resolver.report()
    assert report["bytes_from_pool"] == 0
    assert report["bytes_from_stage"] > 0
    assert report["serving_tiers"] and all(
        row["pin_id"] for row in report["serving_tiers"])
    assert all(not opened for opened in sources)
    assert resolver._windows == 0
    descriptors = [fd for fd, _signature in resolver._fds.values()]
    assert descriptors
    resolver.close()
    assert not resolver._fds and not resolver._pins
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)
    return {"order": order, "reads": report, "descriptors_closed": len(descriptors),
            "known_tensor_checks": 2, "canonical_payload_opens": 0}


def test_generator_dispatch_waits_for_delayed_leased_render(tmp_path, monkeypatch):
    """Generated declarations reach native readiness before strict pool loads.

    Native afterok/delayed-warm execution is proved separately with these same
    helpers; this test owns the application CLI, tensor and reader predicates.
    """
    layout, record, phases = _dispatch_bridge(tmp_path, monkeypatch)
    block = record["executable_readset"]
    entries = [entry for window in block["prepared_input"]["windows"]
               for entry in window["entries"]]
    binding = publish_inputs(tmp_path, [Path(entry["path"]) for entry in entries])
    resolver = bind(monkeypatch, binding)
    _consume_bridge(layout, record, phases, resolver, monkeypatch)
