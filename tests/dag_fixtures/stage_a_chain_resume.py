"""Extracted fixtures from tests/test_stage_a_chain_resume.py (auto-split to avoid test-to-test imports)."""

from __future__ import annotations
import hashlib
import json
import shutil
from types import SimpleNamespace
import uuid
import pytest
import torch
from prismaquant import joint_cost_stage_a as stage_a
from prismaquant.streamed_boundary_artifacts import StreamedBoundaryArtifacts
from prismaquant.cost_streaming import StreamedCausalLM
from prismaquant.joint_adjoint_checkpoints import adjoint_space, checkpoint_directory
from prismaquant.model_profiles.default import DefaultProfile
from prismaquant.stage_a_chain_resume import chain_state_path
from tests.dag_fixtures.joint_cost_quantum_runtime import _boundary_policy, _execution
from tests.dag_fixtures.layer_major_boundary_capture import draw
from tests.dag_fixtures.streamed_cost_checkpoints import _DenseLayer, _DenseTinyLM, _FakeStreamingContext, _model_identity


ONE, TWO, THREE = "1" * 64, "2" * 64, "3" * 64


CAMPAIGN = {"unit_roster_sha256": "a" * 64, "plan_sha256": "b" * 64,
            "prepared_sha256": "c" * 64, "read_manifest_sha256": "d" * 64}


N_PROBES = 4


CAP = 2 * (1 + N_PROBES) * 256 + 256


@pytest.fixture(autouse=True)
def _offline_tier_policy():
    """Run with no staged-tier policy, as the runtime tests do (PQ #845)."""
    from prismaquant.staged_tier_policy import deactivate_staged_tier_policy_for_tests
    deactivate_staged_tier_policy_for_tests()
    yield
    deactivate_staged_tier_policy_for_tests()


class _Interrupted(Exception):
    """The fixture's stand-in for a killed or failed Stage A action."""


class _DeepTinyLM(_DenseTinyLM):
    def __init__(self):
        super().__init__()
        self.model.layers = torch.nn.ModuleList([_DenseLayer(16) for _ in range(5)])


def _dense_runner():
    torch.manual_seed(85)
    model = _DeepTinyLM().eval()
    for layer in model.model.layers:
        layer._fixture_requires_stream_residency = True
    context = _FakeStreamingContext(model)
    runner = StreamedCausalLM(context, DefaultProfile())
    return _streamed(runner, context)


def _shared_runner():
    from prismaquant.model_profiles.gemma4 import Gemma4Profile
    from tests.dag_fixtures.kv_cotangent_path import SHARED_SPECS, _ToyModel

    toy = _ToyModel(SHARED_SPECS, hidden=16, seed=91)
    toy.config = SimpleNamespace(layer_types=())
    model = torch.nn.Module()
    model.model = toy
    model.lm_head = toy.lm_head
    model.eval()
    context = _FakeStreamingContext(model)
    return _streamed(StreamedCausalLM(context, Gemma4Profile()), context)


def _streamed(runner, context):
    install = context.install
    context.install = lambda layer, *, require_prefetched=False, prefetch_following=True: \
        install(layer, require_prefetched=require_prefetched)
    context.settle_prefetched_layers = lambda *a, **kw: None
    runner.require_prefetched_residency = True
    runner.prefetch_lookahead = 1
    return runner


def _at(boundary, probe, batch):
    """Interrupt right after the rolled cotangent at these coordinates is written."""
    return lambda kw: (kw.get("probe_index"), kw["boundary_index"], kw["batch_index"]) == (
        probe, boundary, batch)


def _run(root, monkeypatch, *, model="dense", stride=2, implementation=ONE,
         chain_resume=None, interrupt=None, partial_at=None, writes=None,
         identities=None, campaign=None, calib=None, execution=None,
         generation=1001, forward_refs=None, runner_factory=None, **core):
    """One fixture Stage A invocation into ``root``; returns the receipt.

    ``interrupt`` raises after the write it matches; ``partial_at`` leaves a
    checkpoint directory half written at that boundary and raises. Every
    rolled cotangent the invocation writes is appended to ``writes`` as
    ``((boundary, probe, batch), sha256)``; every forward boundary reference
    lands in ``forward_refs`` by ``(boundary, batch)``. The generation id is
    pinned, so two runs into one path write equal bytes. ``runner_factory``
    builds the runner in place of the fixture's own.
    """
    if runner_factory is not None:
        runner = runner_factory()
    else:
        runner = _dense_runner() if model == "dense" else _shared_runner()
    if execution is None:
        execution = _execution(root)
        policy = _boundary_policy(root / "boundaries")
        policy["max_resident_bytes"] = CAP if model == "dense" else 1 << 16
        execution["boundary_storage"] = policy
    write = StreamedBoundaryArtifacts.write
    bind = StreamedBoundaryArtifacts.bind
    checkpoint = stage_a.write_checkpoint_with_snapshot

    def recorded(self, tensor, **kw):
        reference = write(self, tensor, **kw)
        if kw.get("probe_index") is None and forward_refs is not None:
            forward_refs[kw["boundary_index"], kw["batch_index"]] = reference
        if kw.get("probe_index") is not None and writes is not None:
            data = tensor.detach().to("cpu").contiguous()
            writes.append(((kw["boundary_index"], kw["probe_index"], kw["batch_index"]),
                           hashlib.sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest()))
        if interrupt is not None and interrupt(kw):
            raise _Interrupted(kw)
        return reference

    def bound(self, identity, **kw):
        if identities is not None:
            identities.append(json.loads(json.dumps(identity)))
        return bind(self, identity, **kw)

    at_death = []

    def partial(storage, space, *, boundary, **kw):
        if boundary == partial_at:
            # The roll has written the cotangents into the open checkpoint
            # (PQ #1002); the action is killed sealing it, with one file half
            # written. A kill runs no close, and the owner's close is what
            # disposes a failed attempt's directory, so the directory as it
            # is now is what a relaunch finds: kept aside and put back below.
            directory = checkpoint_directory(space, boundary)
            from prismaquant import cost_stage_checkpoint as checkpoint_io
            def die_sync(_descriptor):
                raise _Interrupted(f"died writing checkpoint {boundary}")
            with monkeypatch.context() as failed_writer:
                failed_writer.setattr(checkpoint_io.os, "fsync", die_sync)
                try:
                    checkpoint_io.atomic_write_bytes(directory / "checkpoint.json",
                        b"half written manifest", **kw['attempt']._writer_kwargs())
                finally:
                    kept = root.parent / f"{root.name}-boundary-{boundary}-at-death"
                    shutil.copytree(directory, kept)
                    at_death.append((kept, directory))
        return checkpoint(storage, space, boundary=boundary, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(StreamedBoundaryArtifacts, "write", recorded)
        patch.setattr(StreamedBoundaryArtifacts, "bind", bound)
        patch.setattr(stage_a, "write_checkpoint_with_snapshot", partial)
        patch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=generation))
        try:
            receipt = stage_a.run_adjoint_capture_core(
                runner, draw() if calib is None else calib, execution=execution,
                output_root=root, stride=stride,
                source_model_identity=_model_identity("joint-source"),
                implementation_sha256=implementation, chain_resume=chain_resume,
                **{**CAMPAIGN, **(campaign or {})}, **core)
        finally:
            for kept, directory in at_death:
                assert not directory.exists(), "the owner's close kept a failed attempt"
                kept.rename(directory)
    return json.loads(json.dumps(receipt))


def _interrupted(root, monkeypatch, **kw):
    with pytest.raises(_Interrupted):
        _run(root, monkeypatch, **kw)


def _state_sha256(root):
    return hashlib.sha256(chain_state_path(adjoint_space(root)).read_bytes()).hexdigest()


def _resume(root, *, declaration=None, resume_from=None, sha256=None):
    return {"chain_state_sha256": sha256 or _state_sha256(root),
            "declaration": declaration, "resume_from": resume_from}


def _generation(root):
    [path] = sorted((adjoint_space(root) / "exact-boundaries").glob("*/generation.json"))
    return path
