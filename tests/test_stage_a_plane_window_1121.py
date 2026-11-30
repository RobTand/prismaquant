"""A microbatched Stage A plan seals the two planes its capture writes (PQ #1121).

The capture splits its calibration rows into ``probe_microbatch``-row
batches, the last one partial, and writes one entry per batch into each
probe's cotangent plane (``joint_cost_stage_a.run_adjoint_capture_core``:
``row_offsets``, the tail's and the roll's ``storage.write(...,
batch_index=...)``). The Stage A spool window is two such planes, each entry
reserved at the full batch's tensor bound plus the 64 KiB envelope. The
dispatcher seals it (``stage_a_spool_window_bytes``) and the bind checks it
(``StreamedBoundaryArtifacts._require_local_window``). Both count batches,
not rows.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

#: The writer's per-entry envelope over the tensor bytes.
ENVELOPE = 65536
#: GLM's text config, as R12's plan reads it.
GLM = {"hidden_size": 4096, "hc_mult": 4, "dtype": "bfloat16"}
_DTYPE_NAMES = {torch.float32: "float32", torch.bfloat16: "bfloat16",
                torch.float16: "float16"}


def _campaign(root: Path, config: dict, **execution) -> dict:
    model = root / "model"
    model.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text(json.dumps(config))
    plan = root / "plan.json"
    plan.write_text(json.dumps({"model": str(model), "execution": execution}))
    return {"plan_path": str(plan)}


def test_a_microbatched_plan_seals_two_planes_of_its_batches_not_its_rows(tmp_path):
    """R12's shape at probe_microbatch 4: a plane is 128 four-row entries.

    The rows (512) are not the entry count; sealing them would reserve four
    times the window, 256 GiB where 64.06 GiB is needed.
    """
    from tools.dispatch_joint_quanta import stage_a_spool_window_bytes

    window = stage_a_spool_window_bytes(_campaign(
        tmp_path, {"text_config": GLM}, n_probes=4, n_calib_samples=512,
        calib_seqlen=512, probe_microbatch=4,
        boundary_storage={"prefetch_batches": 64}))
    entry = 4 * 512 * 4096 * 4 * 2 + ENVELOPE
    assert window == 2 * 4 * 128 * entry == 68_786_585_600


def test_a_partial_last_batch_is_one_more_entry_at_the_full_bound(tmp_path):
    """Ten rows at four per batch are three entries: 4, 4 and 2 rows.

    The declaration bounds every entry of a group at the bound entry size
    (``boundary_group_ceiling_bytes``), so the partial batch is priced as a
    full one.
    """
    from tools.dispatch_joint_quanta import stage_a_spool_window_bytes

    window = stage_a_spool_window_bytes(_campaign(
        tmp_path, {"hidden_size": 8, "dtype": "float32"}, n_probes=2,
        n_calib_samples=10, calib_seqlen=3, probe_microbatch=4,
        boundary_storage={"prefetch_batches": 2}))
    assert window == 2 * 2 * 3 * (4 * 3 * 8 * 4 + ENVELOPE)


# -- the dispatcher and the capture's own bind, on the real capture ---------


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(16, 16, bias=False)
        self.resident = False

    def forward(self, hidden_states, **kwargs):
        assert self.resident
        return torch.tanh(self.proj(hidden_states))


def _runner():
    from prismaquant.cost_streaming import StreamedCausalLM
    from prismaquant.model_profiles.default import DefaultProfile

    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(85)
        model = nn.Module()
        model.model = base = nn.Module()
        base.config = SimpleNamespace(layer_types=())
        base.embed_tokens = nn.Embedding(23, 16)
        base.layers = nn.ModuleList(_Layer() for _ in range(2))
        base.norm = nn.Identity()
        model.lm_head = nn.Linear(16, 23, bias=False)
        model.eval()
    context = SimpleNamespace(model=model, base_model=base, layers=base.layers,
                              layers_prefix="model.layers.", num_layers=2,
                              device="cpu", dtype=torch.float32, schedule_prefetch=lambda _: None,
                              install=lambda layer, **kw: setattr(base.layers[layer], "resident", True),
                              unload=lambda layer: setattr(base.layers[layer], "resident", False))
    return StreamedCausalLM(context, DefaultProfile(), prefetch_lookahead=1,
                           require_prefetched_residency=True)


def _policy(path, *, schema="prismaquant.aura.boundary_storage.v1", **extra):
    return {"schema": schema, "directory": str(path), "max_resident_bytes": 1 << 24,
            "max_auxiliary_bytes": 1 << 22, "max_artifact_bytes": 1 << 26,
            "prefetch_batches": 2, **extra}


def _capture(root: Path, runner, *, n_probes, probe_microbatch,
             produced_output=None):
    from prismaquant.joint_cost_stage_a import run_adjoint_capture_core
    from prismaquant.streamed_model_identity import _streamed_identity_record

    draw = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1], [2, 3, 4, 1], [3, 4, 1, 2], [1, 3, 2, 4]])
    identity = _streamed_identity_record(
        config_dict={"fixture": True}, mapping={"fixture.weight": "fixture.weight"},
        shards=[{"path": "/fixture/joint-source.safetensors", "size": 1,
                 "sha256": hashlib.sha256(b"joint-source").hexdigest()}],
        checkpoint_weight_map=None, source_model="joint-source", resolved_commit=None)
    return run_adjoint_capture_core(
        runner, draw, execution={
            "n_probes": n_probes, "seed_base": 7000,
            "probe_microbatch": probe_microbatch,
            "boundary_storage": _policy(root / "b", schema="prismaquant.aura.boundary_storage.v2",
                                        capture_order="layer_major")},
        output_root=root / "out", stride=8,
        source_model_identity=identity,
        unit_roster_sha256="a" * 64, plan_sha256="d" * 64,
        prepared_sha256="e" * 64, read_manifest_sha256="f" * 64,
        implementation_sha256="b" * 64, produced_output=produced_output)


def _written_planes(root: Path, monkeypatch, *, n_probes, probe_microbatch):
    """Every cotangent plane the capture writes: its entries and their bytes."""

    from prismaquant.streamed_boundary_artifacts import StreamedBoundaryArtifacts

    planes: dict = {}
    sizes: list = []
    real = StreamedBoundaryArtifacts.write

    def recording(self, tensor, **kwargs):
        if kwargs.get("probe_index") is not None:
            planes.setdefault((kwargs["probe_index"], kwargs["boundary_index"]),
                              set()).add(kwargs["batch_index"])
            sizes.append(int(tensor.numel()) * int(tensor.element_size()))
        return real(self, tensor, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(StreamedBoundaryArtifacts, "write", recording)
        _capture(root, _runner(), n_probes=n_probes,
                 probe_microbatch=probe_microbatch)
    return planes, sizes


class _Bound(Exception):
    """Stops the capture at its produced-output bind."""


def _capture_bind_arguments(root: Path, monkeypatch, runner, *, n_probes,
                            probe_microbatch) -> dict:
    """The arguments the real capture passes to its produced-output bind."""

    from prismaquant.streamed_boundary_artifacts import StreamedBoundaryArtifacts

    seen: dict = {}

    def recording(self, publication, **kwargs):
        seen.update(kwargs)
        raise _Bound

    from produced_native_fixtures import publication as make_publication
    publication = make_publication(root / 'launch')
    with monkeypatch.context() as patch:
        patch.setattr(StreamedBoundaryArtifacts, "bind_produced_output",
                      recording)
        with pytest.raises(_Bound):
            _capture(root, runner, n_probes=n_probes,
                     probe_microbatch=probe_microbatch,
                     produced_output=publication)
    return seen


def _bind_need(root: Path, monkeypatch, arguments: dict, *, n_probes,
               sealed: int) -> int:
    """The window the real bind derives from ``arguments``, against ``sealed``.

    The local spool stands in with PrismaBuild's sealed bound ``sealed`` and
    a root on this test's disk; the bind refuses a need above it
    (``ProducedWindowRefused``).
    """

    from prismaquant.streamed_boundary_artifacts import StreamedBoundaryArtifacts
    from produced_native_fixtures import publication as make_publication
    publication = make_publication(root, group_size=arguments['group_size'],
        tensor_bytes=arguments['max_entry_tensor_bytes'], spool_bytes=sealed)
    monkeypatch.setattr(publication, 'finalize', lambda *a, **k: None)
    storage = StreamedBoundaryArtifacts(_policy(Path(publication.output_prefix) / 'replay',
                                               max_resident_bytes=1280, max_auxiliary_bytes=1 << 20,
                                               max_artifact_bytes=1 << 24))
    storage.bind({"fixture": "replay"}, n_probes=n_probes, published=True)
    with storage:
        storage.bind_produced_output(publication, **arguments)
        return storage._produced_plan['local_window_bytes']


def test_the_dispatcher_and_the_capture_bind_agree_on_the_planes_it_writes(
        tmp_path, monkeypatch):
    """At probe_microbatch 4 the 5-row draw is two entries a plane: 4 and 1 rows.

    One run of the real capture counts the entries it writes; a second is
    stopped at its produced-output bind and the bind's own derivation is
    replayed with the arguments the capture passed. The dispatcher's seal,
    the bind's need and two planes of the written entries are one number.
    """

    from tools.dispatch_joint_quanta import stage_a_spool_window_bytes

    n_probes, microbatch = 2, 4
    planes, sizes = _written_planes(tmp_path / "plain", monkeypatch,
                                    n_probes=n_probes,
                                    probe_microbatch=microbatch)
    counts = {len(entries) for entries in planes.values()}
    assert counts == {2}, planes
    two_planes = 2 * n_probes * 2 * (max(sizes) + ENVELOPE)

    runner = _runner()
    config = {"hidden_size": int(runner.base_model.embed_tokens.weight.shape[1]),
              "dtype": _DTYPE_NAMES[runner.dtype]}
    sealed = stage_a_spool_window_bytes(_campaign(
        tmp_path / "plan", config, n_probes=n_probes, n_calib_samples=5,
        calib_seqlen=4, probe_microbatch=microbatch,
        boundary_storage={"prefetch_batches": 2}))
    arguments = _capture_bind_arguments(
        tmp_path / "bound", monkeypatch, runner, n_probes=n_probes,
        probe_microbatch=microbatch)
    need = _bind_need(tmp_path / "replay", monkeypatch, arguments,
                      n_probes=n_probes, sealed=sealed)
    assert (sealed, need) == (two_planes, two_planes), arguments
