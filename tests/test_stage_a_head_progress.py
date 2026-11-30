"""Stage A records boundary-zero writes under the head phase."""
from types import SimpleNamespace

import pytest
import torch

from prismaquant.cost_stage_checkpoint import canonical_json_sha256
from prismaquant.joint_cost_stage_a import run_adjoint_capture_core, stage_a_forward_observer
from prismaquant.joint_quantum_row import adjoint_read_plan_phase_names
from prismaquant.joint_run_progress import JointRunProgress
from prismaquant.streamed_boundary_artifacts import LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA
from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA


class Clock:
    """A clock the test moves, so the cadence is tested and not the wall."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Recorder:
    def __init__(self):
        self.lines = []
        self.records = []

    def log(self, message):
        self.lines.append(message)

    def commit(self, phase, units):
        self.records.append((phase, units))
        return True


class StoppedBeforeForward(Exception):
    """The sentinel: the fake capture ends before any forward work."""


@pytest.fixture
def head_progress():
    recorder, clock = Recorder(), Clock()
    progress = JointRunProgress(
        layers=2, partitions=1, base_units=7,
        log=recorder.log, clock=clock, commit=recorder.commit,
        interval_s=60.0, phases=adjoint_read_plan_phase_names(2))
    return progress, recorder, clock


def test_the_core_reports_boundary_zero_under_head_before_forward_work(tmp_path, head_progress):
    """The real core counts two published entries on top of the head base."""
    progress, recorder, clock = head_progress
    wired = {}

    def capture(partitions, *, storage, source_phase):
        wired["observer"] = source_phase
        for batch in range(2):
            storage.write(torch.zeros(4), batch_index=batch,
                          boundary_index=0)
            clock.advance(61)
        raise StoppedBeforeForward("input boundary loop complete")

    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.zeros(23, 16))
    runner = SimpleNamespace(
        num_layers=2, device=model.weight.device, dtype=model.weight.dtype,
        model=model, _head=lambda: model, capture_layer_major_boundaries=capture)
    draw = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1], [2, 3, 4, 1], [3, 4, 1, 2], [1, 3, 2, 4]])
    content = {
        "config": {"fixture": True},
        "weight_map": {"fixture.weight": "fixture.weight"},
        "shards": [{"path": "/fixture/joint-source.safetensors", "size": 1, "sha256": "a" * 64}],
    }
    identity = dict(
        content, schema=STREAMED_MODEL_IDENTITY_SCHEMA, source="joint-source",
        resolved_commit=None, content_sha256=canonical_json_sha256(content, where="fixture model"))
    execution = dict(n_probes=4, seed_base=7000, probe_microbatch=1, boundary_storage=dict(
        schema=LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA, capture_order="layer_major",
        directory=str(tmp_path / "boundaries"), max_resident_bytes=1280,
        max_auxiliary_bytes=1 << 20, max_artifact_bytes=1 << 24, prefetch_batches=2))
    with pytest.raises(StoppedBeforeForward):
        run_adjoint_capture_core(
            runner, draw, execution=execution,
            output_root=tmp_path / "campaign", stride=2,
            source_model_identity=identity,
            unit_roster_sha256="a" * 64, plan_sha256="d" * 64,
            prepared_sha256="e" * 64, read_manifest_sha256="f" * 64,
            implementation_sha256="0" * 64, progress=progress)
    assert wired["observer"] is not None
    assert recorder.records == [("head", 9)]


def test_the_head_base_and_phases_alone_move_no_units(head_progress):
    """Entering head adds zero units to the committed base."""
    progress, recorder, clock = head_progress
    progress.enter("head")
    assert progress.units == 7
    clock.advance(120)
    progress.flush(force=True)
    assert recorder.records == [("head", 7)]
    progress.flush(force=True)
    assert recorder.records == [("head", 7)]      # replay commits nothing


def test_forward_zero_comes_only_from_the_source_observer(head_progress):
    progress, recorder, _ = head_progress
    progress.enter("head")
    observe = stage_a_forward_observer(progress)
    observe("source_loading", 0, 0)
    assert recorder.records == [("forward-000", 7)]
    observe("something_else", 1, 0)
    assert progress.phase == "forward-000"
