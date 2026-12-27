"""Stage B consumes Stage A by checkpoint band (RobTand/prismaquant#993).

A quantum reads only its slice of Stage A. A band sealed from one durable
checkpoint must give every layer it serves the same slice, byte for byte, as
the complete receipt the run writes hours later. The runs below are the real
fixture Stage A (``run_adjoint_capture_core``), one resumed from a forward
recovery capsule (R12's shape) and one uninterrupted.
"""
import copy
from contextlib import nullcontext
import hashlib
import json
import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from prismaquant import native_results
from prismaquant.cost_stage_checkpoint import canonical_json_bytes, canonical_json_sha256
from prismaquant.cost_streaming import StreamedCausalLM
from prismaquant.joint_retained_window_plan import EXECUTION_SCHEMA, RetainedWindowBudget
from prismaquant.joint_statistics_replay import SCHEMA as OPERATOR_WINDOWS_SCHEMA
from prismaquant.model_profiles.default import DefaultProfile
from prismaquant.streamed_boundary_artifacts import LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA
from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA
from prismaquant.streaming_model import StreamingContext
from prismaquant.joint_adjoint_band import (
    BandRefused,
    band_summary,
    build_band_receipt,
    main as band_main,
    stage_a_argv,
)
from prismaquant.joint_adjoint_checkpoints import (
    STAGE_A_SLICE_FIELDS,
    AdjointSliceRefused,
    adjoint_slice_sha256,
    band_set,
    load_stage_a_receipt_like,
    missing_band_boundaries,
    stage_a_run_header,
    stage_a_slice,
    write_band_receipt,
)

from produced_native_fixtures import bound_file, recovery_publication, selected_publications

CAMPAIGN = {"plan_sha256": "b" * 64, "prepared_sha256": "c" * 64,
            "read_manifest_sha256": "d" * 64, "unit_roster_sha256": "a" * 64,
            "campaign_scope": None}
DIGESTS = {"plan_sha256": "b" * 64, "prepared_sha256": "c" * 64,
           "read_manifest_sha256": "d" * 64, "stride_value": 1, "stride_source": None}


class _FakeStreamingContext:
    """Logical one-layer residency context for exact CPU contract tests."""

    walk_layers = StreamingContext.walk_layers

    def __init__(self, model):
        self.model = model
        self.base_model = model.model
        self.layers = model.model.layers
        self.layers_prefix = "model.layers."
        self.num_layers = len(self.layers)
        self.device = torch.device("cpu")
        self.dtype = next(model.parameters()).dtype
        self.active: set[int] = set()

    def install(self, layer, *, require_prefetched=False, prefetch_following=True):
        self.active.add(int(layer))
        self.layers[int(layer)]._fixture_stream_resident = True
        return "fixture"

    def unload(self, layer):
        self.active.discard(int(layer))
        self.layers[int(layer)]._fixture_stream_resident = False
        return 0

    def schedule_prefetch(self, layer):
        return None

    def settle_prefetched_layers(self, layers):
        return None

    def observe_source_waits(self, sink):
        assert callable(sink)
        return nullcontext()

    def shutdown(self):
        self.active.clear()


class _DenseLayer(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, hidden_states, **_kwargs):
        assert getattr(self, "_fixture_stream_resident", False)
        return torch.tanh(self.proj(hidden_states))


def _runner():
    torch.manual_seed(85)
    model = nn.Module()
    model.model = nn.Module()
    model.model.config = SimpleNamespace(layer_types=())
    model.model.embed_tokens = nn.Embedding(23, 16)
    model.model.layers = nn.ModuleList(_DenseLayer() for _ in range(2))
    model.model.norm = nn.Identity()
    model.lm_head = nn.Linear(16, 23, bias=False)
    return StreamedCausalLM(_FakeStreamingContext(model.eval()), DefaultProfile(),
                            prefetch_lookahead=1, require_prefetched_residency=True)


def _model_identity():
    label = "joint-source"
    value = {"config": {"fixture": True}, "weight_map": {"fixture.weight": "fixture.weight"},
             "shards": [{"path": f"/fixture/{label}.safetensors", "size": 1,
                         "sha256": hashlib.sha256(label.encode()).hexdigest()}]}
    return {"schema": STREAMED_MODEL_IDENTITY_SCHEMA, "source": label, "resolved_commit": None,
            "content_sha256": canonical_json_sha256(value, where="fixture streamed model identity"),
            **value}


def _execution(path):
    boundary_storage = {
        "schema": LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA, "directory": str(path / "boundaries"),
        "capture_order": "layer_major", "prefetch_batches": 2,
        "max_resident_bytes": 1280, "max_auxiliary_bytes": 1 << 20, "max_artifact_bytes": 1 << 24,
    }
    operator_windows = dict(
        schema=OPERATOR_WINDOWS_SCHEMA, max_statistics_bytes=2048, max_candidate_bytes=1024,
        max_render_resident_bytes=1 << 20, max_load_buffer_bytes=1 << 20,
        workspace_reserve_bytes=1 << 20, max_replay_cotangent_bytes=1 << 20,
        prefetch_workers=min(2, len(os.sched_getaffinity(0))),
    )
    budget = RetainedWindowBudget(
        50 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20,
        1 << 20, 1024, 2048, 4 << 20, 4,
    )
    retained = dict(schema=EXECUTION_SCHEMA, budget=budget.as_dict(),
                    source_reserve_bytes=1 << 20, source_loading_reserve_bytes=2 << 20)
    return dict(n_probes=4, seed_base=7000, probe_microbatch=1, token_scope="all",
                temperature=1.0, production_act_scales="0", boundary_storage=boundary_storage,
                operator_windows=operator_windows, retained_operator_windows=retained,
                min_free_gib=0, device_envelope_bytes=None)


@pytest.fixture(scope="module")
def stage_a_runs(tmp_path_factory):
    completed = None

    def get():
        nonlocal completed
        if completed is None:
            with pytest.MonkeyPatch.context() as patch:
                completed = _build_runs(tmp_path_factory.mktemp("stage-a-runs"), patch)
        return completed

    return get


@pytest.fixture
def runs(stage_a_runs):
    return stage_a_runs()


def _build_runs(tmp_path, monkeypatch):
    """R9 contained after boundary 1, R10 resumed from its capsule, a baseline."""
    from prismaquant import joint_cost_stage_a as stage_a
    from prismaquant import joint_forward_resume as recovery_mod
    from prismaquant.streamed_boundary_artifacts import StreamedBoundaryArtifacts

    identities = []
    draw = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1], [2, 3, 4, 1], [3, 4, 1, 2], [1, 3, 2, 4]])
    bind = StreamedBoundaryArtifacts.bind

    def recorded(self, identity, **kw):
        identities.append(copy.deepcopy(identity))
        return bind(self, identity, **kw)

    monkeypatch.setattr(StreamedBoundaryArtifacts, "bind", recorded)

    def capture(path, implementation, bound=None, stop_after=None):
        retained = {}
        write = StreamedBoundaryArtifacts.write

        def interrupted(self, tensor, **kw):
            ref = write(self, tensor, **kw)
            if kw.get("probe_index") is None:
                retained[(kw["boundary_index"], kw["batch_index"])] = ref
                if kw["boundary_index"] == stop_after and kw["batch_index"] == len(draw) - 1:
                    raise InterruptedError("contained after a whole boundary")
            return ref

        runner = _runner()
        with monkeypatch.context() as patch:
            patch.setattr(StreamedBoundaryArtifacts, "write", interrupted)

            def run():
                return stage_a.run_adjoint_capture_core(
                    runner, draw, execution=_execution(path), output_root=path, stride=1,
                    source_model_identity=_model_identity(),
                    unit_roster_sha256="a" * 64, plan_sha256="b" * 64,
                    prepared_sha256="c" * 64, read_manifest_sha256="d" * 64,
                    implementation_sha256=implementation, forward_recovery=bound)
            if stop_after is None:
                return run(), retained
            with pytest.raises(InterruptedError):
                run()
        return None, retained

    _, first = capture(tmp_path / "r9", "1" * 64, stop_after=1)
    ref = first[0, 0]
    capsule = tmp_path / "r9-to-r10.json"
    specification = {
        "original_bind_identity": identities[-1], "campaign_identity": CAMPAIGN,
        "implementation_compatibility": {"original": "1" * 64, "recovery": "2" * 64,
                                         "scope": "forward-identical-memory-only"},
        "n_batches": len(draw), "entry_shape": list(ref.shape), "entry_dtype": ref.dtype}
    selection, _pub, _result = recovery_publication(tmp_path / "publication", first,
        specification, selected_publications(monkeypatch))
    recovery_mod.build_forward_recovery(selection=selection, specification=specification,
        output=capsule, frontier=1)
    bound = bound_file(capsule)
    resumed, _ = capture(tmp_path / "r10", "2" * 64, bound=bound)
    baseline, _ = capture(tmp_path / "baseline", "2" * 64)
    # The receipt a quantum reads is the sealed file, so compare JSON forms.
    return SimpleNamespace(
        root=tmp_path, capsule=bound, baseline_identity=identities[-1],
        selected_reader=native_results.read_selected_result,
        resumed=json.loads(json.dumps(resumed)), baseline=json.loads(json.dumps(baseline)))


def _band(runs, name, boundary, **overrides):
    sources = ({"forward_recovery": runs.capsule} if name == "r10" else
               {"bind_identity": runs.baseline_identity, "unit_roster_sha256": "a" * 64})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(native_results, "read_selected_result", runs.selected_reader)
        return build_band_receipt(output_root=runs.root / name, boundary=boundary,
                                  **{**DIGESTS, **sources, **overrides})


def test_band_slices_equal_the_complete_receipt_slices(runs, tmp_path):
    """Every band's slice of every layer it serves is the receipt's, byte for byte.

    Compared: the canonical bytes of the whole slice -- ``run_identity``,
    ``stride``, ``boundary_storage`` (``session``, ``policy``, ``directory``,
    ``forward_recovery``), the checkpoint record and every boundary entry
    record -- and its digest, for the recovered run (entries from the capsule
    chain) and the uninterrupted one (entries from the generation's files).
    """
    for name, receipt in (("r10", runs.resumed), ("baseline", runs.baseline)):
        assert receipt["stride"]["boundaries"] == [2, 1]
        served = []
        for boundary in receipt["stride"]["boundaries"]:
            band = _band(runs, name, boundary)
            path = tmp_path / "bands" / name / f"band-{boundary:03d}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            file_sha256 = write_band_receipt(path, band)
            assert write_band_receipt(path, band) == file_sha256, "re-sealing is a no-op"
            sealed = load_stage_a_receipt_like(path, file_sha256)
            assert stage_a_run_header(sealed) == stage_a_run_header(receipt)
            for layer in band["band"]["layers"]:
                from_band = stage_a_slice(sealed, layer)
                from_receipt = stage_a_slice(receipt, layer)
                assert set(from_band) == set(STAGE_A_SLICE_FIELDS)
                assert canonical_json_bytes(from_band, where="band slice") == \
                    canonical_json_bytes(from_receipt, where="receipt slice"), (name, layer)
                assert adjoint_slice_sha256(from_band) == adjoint_slice_sha256(from_receipt)
                served.append(layer)
            summary = band_summary(sealed, path=path, file_sha256=file_sha256)
            assert summary["slices"] == {
                str(layer): adjoint_slice_sha256(stage_a_slice(receipt, layer))
                for layer in band["band"]["layers"]}
        assert sorted(served) == [0, 1], "the bands serve every layer exactly once"
    recovery = runs.resumed["boundary_storage"]["forward_recovery"]
    assert _band(runs, "r10", 2)["boundary_storage"]["forward_recovery"] == recovery


def test_band_checkpoint_refuses_an_extra_manifest_field_without_changes(runs):
    from prismaquant.joint_adjoint_band import read_sealed_checkpoint
    from prismaquant.joint_adjoint_checkpoints import adjoint_space, checkpoint_directory, checkpoint_seal_sha256
    space = adjoint_space(runs.root / "baseline")
    path = checkpoint_directory(space, 2) / "checkpoint.json"
    original = path.read_bytes()
    try:
        record = json.loads(path.read_text())
        record["unexpected"] = True
        record["cotangent_sha256"] = checkpoint_seal_sha256(record)
        path.write_text(json.dumps(record))
        before = {p: p.read_bytes() for p in runs.root.rglob("*") if p.is_file()}
        with pytest.raises(BandRefused) as exc:
            read_sealed_checkpoint(space, 2)
        assert str(exc.value) == f'{path} carries fields a sealed checkpoint does not'
        assert {p: p.read_bytes() for p in runs.root.rglob("*") if p.is_file()} == before
    finally:
        path.write_bytes(original)



def test_band_refusals(runs):
    band_tail = _band(runs, "r10", 2)
    # A band for the wrong boundary: layer 0 reads checkpoint 1, not 2.
    with pytest.raises(AdjointSliceRefused, match="cannot serve layer 0"):
        stage_a_slice(band_tail, 0)
    # A band with a different run header: another generation's band.
    other = _band(runs, "baseline", 1)
    with pytest.raises(AdjointSliceRefused, match="another Stage A run header"):
        band_set([band_tail, other])
    # A band set with a missing stride checkpoint.
    assert missing_band_boundaries(band_set([band_tail])) == [1]
    assert missing_band_boundaries(band_set([band_tail, _band(runs, "r10", 1)])) == []
    # A header that does not answer for the generation that sealed the checkpoint.
    with pytest.raises(BandRefused, match="does not hash"):
        _band(runs, "baseline", 2,
              bind_identity={**runs.baseline_identity, "seed_base": 1})
    # A boundary that is no stride checkpoint of the run.
    with pytest.raises((BandRefused, OSError)):
        _band(runs, "r10", 3)
    # An edited checkpoint manifest no longer seals itself.
    from prismaquant.joint_adjoint_checkpoints import adjoint_space, checkpoint_directory
    manifest = checkpoint_directory(adjoint_space(runs.root / "baseline"), 1) / "checkpoint.json"
    original = manifest.read_bytes()
    try:
        record = json.loads(manifest.read_text())
        record["activation_entries"] = record["activation_entries"][1:]
        manifest.write_text(json.dumps(record))
        with pytest.raises(BandRefused, match="does not seal its own manifest"):
            _band(runs, "baseline", 1)
    finally:
        manifest.write_bytes(original)



def test_the_tool_never_writes_under_the_run_output_root(tmp_path):
    root = tmp_path / "run"
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"action_key": "f" * 64, "params": {"command": [
        "python3", "-m", "prismaquant.pact_campaign_container", "--spec", "{}", "--",
        "python3", "-m", "prismaquant.joint_adjoint_capture",
        "--plan", str(tmp_path / "plan.json"), "--plan-sha256", "b" * 64,
        "--prepared", str(tmp_path / "prepared.json"), "--prepared-sha256", "c" * 64,
        "--output-root", str(root), "--resume"]}}))
    assert stage_a_argv(json.loads(request.read_text())["params"]["command"])[
        "--output-root"] == str(root)
    inside = root / "layer-quanta" / "adjoint" / "band-045.json"
    assert band_main(["--request", str(request), "--boundary", "45",
                      "--output", str(inside)]) == 3
    assert not inside.exists()
