"""An explicit recovery authority, never reuse of an unfinished generation."""
from contextlib import nullcontext
import copy
import hashlib
import json
import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from prismaquant import aura_provenance
from prismaquant.cost_stage_checkpoint import canonical_json_sha256
from prismaquant.cost_streaming import StreamedCausalLM
from prismaquant.joint_statistics_replay import SCHEMA as OPERATOR_WINDOW_SCHEMA
from prismaquant.model_profiles.default import DefaultProfile
from prismaquant.production_weight_cache import ProductionWeightCache
from prismaquant.streamed_boundary_artifacts import (
    BOUNDARY_STORAGE_SCHEMA, LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA, StreamedBoundaryArtifacts,
)
from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA
from prismaquant.streaming_model import StreamingContext
from produced_native_fixtures import bound_file as _bound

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
        self.max_active = 0
        self.install_calls = 0
        self.install_require_prefetched: list[bool] = []
        self.events: list[tuple[str, int]] = []

    def install(self, layer, *, require_prefetched=False, prefetch_following=True):
        self.install_calls += 1
        self.install_require_prefetched.append(bool(require_prefetched))
        self.events.append(("install", int(layer)))
        self.active.add(int(layer))
        self.layers[int(layer)]._fixture_stream_resident = True
        self.max_active = max(self.max_active, len(self.active))
        return "fixture"

    def unload(self, layer):
        self.events.append(("unload", int(layer)))
        self.active.discard(int(layer))
        self.layers[int(layer)]._fixture_stream_resident = False
        return 0

    def schedule_prefetch(self, layer):
        self.events.append(("prefetch", int(layer)))
        return None

    def observe_source_waits(self, sink):
        # This logical CPU fixture schedules no Futures and blocks on none.
        assert callable(sink)
        return nullcontext()

    def shutdown(self):
        self.active.clear()


class _DenseLayer(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, hidden_states, **_kwargs):
        if getattr(self, "_fixture_requires_stream_residency", False):
            assert getattr(self, "_fixture_stream_resident", False)
        return torch.tanh(self.proj(hidden_states))


class _DenseTinyLM(nn.Module):
    def __init__(self, layers=2, vocab=23, width=16):
        super().__init__()
        self.model = nn.Module()
        self.model.config = SimpleNamespace(layer_types=())
        self.model.embed_tokens = nn.Embedding(vocab, width)
        self.model.layers = nn.ModuleList([_DenseLayer(width) for _ in range(layers)])
        self.model.norm = nn.Identity()
        self.lm_head = nn.Linear(width, vocab, bias=False)

    def forward(self, input_ids):
        hidden = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(hidden)))


def _model_identity(label: str):
    shard_digest = hashlib.sha256(label.encode()).hexdigest()
    value = {
        "config": {"fixture": True},
        "weight_map": {"fixture.weight": "fixture.weight"},
        "shards": [{
            "path": f"/fixture/{label}.safetensors",
            "size": 1,
            "sha256": shard_digest,
        }],
    }
    return {
        "schema": STREAMED_MODEL_IDENTITY_SCHEMA,
        "source": label,
        "resolved_commit": None,
        "content_sha256": canonical_json_sha256(
            value, where="fixture streamed model identity"
        ),
        **value,
    }


def _fixture(layers=2):
    torch.manual_seed(85)
    model = _DenseTinyLM(layers=layers).eval()
    for layer in model.model.layers:
        layer._fixture_requires_stream_residency = True
    context = _FakeStreamingContext(model)
    runner = StreamedCausalLM(context, DefaultProfile())
    weights = {
        (name, fmt): module.weight.detach() + 0.03125
        for name, module in model.named_modules() if name.endswith(".proj")
        for fmt in ("FP8_E4M3", "NVFP4A16")
    }
    cache = ProductionWeightCache(weights=weights, levers={}, activation_max_abs={
        name: 1.0 for name, _ in weights
    })
    return model, context, runner, cache


def _policy(path, *, window=2, cap=1280, aux=1 << 20, disk=1 << 24):
    return {"schema": BOUNDARY_STORAGE_SCHEMA, "directory": str(path),
            "max_resident_bytes": cap, "max_auxiliary_bytes": aux,
            "max_artifact_bytes": disk, "prefetch_batches": window}


def policy(path, *, window=2, cap=None):
    return {**_policy(path, window=window, cap=cap or (2*window+1)*256),
            'schema': LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA, 'capture_order': 'layer_major'}


def owner(path, **kwargs):
    value = StreamedBoundaryArtifacts(policy(path, **kwargs))
    value.bind({'fixture': 'layer-major-source'}, n_probes=4)
    return value


def fixture(layers=2):
    model, context, runner, cache = _fixture(layers=layers)
    runner.require_prefetched_residency = True
    runner.prefetch_lookahead = 1
    return model, context, runner, cache


def draw():
    return torch.tensor([[1,2,3,4], [4,3,2,1], [2,3,4,1], [3,4,1,2], [1,3,2,4]])


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _budget():
    from prismaquant.joint_retained_window_plan import RetainedWindowBudget

    return RetainedWindowBudget(
        50 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20,
        1 << 20, 1 << 20, 1 << 20, 1 << 20, 1024,
        2048, 4 << 20, 4)


def _retained_execution():
    from prismaquant.joint_retained_window_plan import EXECUTION_SCHEMA

    return {"schema": EXECUTION_SCHEMA, "budget": _budget().as_dict(),
            "source_reserve_bytes": 1 << 20,
            "source_loading_reserve_bytes": 2 << 20}


def _execution(tmp_path, *, n_probes=4, seed_base=7000):
    return {
        "n_probes": n_probes,
        "seed_base": seed_base,
        "probe_microbatch": 1,
        "token_scope": "all",
        "temperature": 1.0,
        "production_act_scales": "0",
        "boundary_storage": policy(tmp_path / "boundaries"),
        "operator_windows": _operator_policy(),
        "retained_operator_windows": _retained_execution(),
        "min_free_gib": 0,
        "device_envelope_bytes": None,
    }


def _stage_a(tmp_path, monkeypatch, runner_seed=85, layers=2):
    torch.manual_seed(runner_seed)
    model, context, runner, cache = fixture(layers)
    context.settle_prefetch_layers = lambda layers: None
    return runner, cache


def _operator_policy():
    return dict(schema=OPERATOR_WINDOW_SCHEMA, max_statistics_bytes=2048, max_candidate_bytes=1024,
        max_render_resident_bytes=1024*1024, max_load_buffer_bytes=1024*1024,
        workspace_reserve_bytes=1024*1024, max_replay_cotangent_bytes=1024*1024,
        prefetch_workers=min(2, len(os.sched_getaffinity(0))))


def test_interrupted_forward_resumes_without_replaying_completed_layers(tmp_path):
    from prismaquant.joint_forward_resume import ForwardRecovery
    from prismaquant.joint_adjoint_checkpoints import exact_entry_record
    model, context, runner, _ = fixture()
    settings = owner(tmp_path / 'original')
    settings._published = True
    retained = {}
    original_write = settings.write
    def write(tensor, **kw):
        ref = original_write(tensor, **kw)
        retained[(kw['boundary_index'], kw['batch_index'])] = ref
        if kw['boundary_index'] == 1 and kw['batch_index'] == len(draw()) - 1:
            raise InterruptedError('simulated producer stop after full boundary')
        return ref
    settings.write = write
    with pytest.raises(InterruptedError), settings:
        runner.capture_layer_major_boundaries([r[None] for r in draw()], storage=settings)
    state = ForwardRecovery(1, len(draw()),
        {str(b): [exact_entry_record(retained[b, i]) for i in range(len(draw()))]
         for b in range(2)}, {'schema': 'fixture'})
    resumed = owner(tmp_path / 'resumed')
    with resumed:
        state.install(resumed)
        before = context.install_calls
        batches = runner.capture_layer_major_boundaries([r[None] for r in draw()],
            storage=resumed, forward_recovery=state)
        assert context.install_calls - before == runner.num_layers - 1
        with resumed.prefetch([b.activations_cpu[-1] for b in batches]) as window:
            actual = [digest(resumed.get(window, b.activations_cpu[-1])) for b in batches]
    with owner(tmp_path / 'uninterrupted', window=len(draw()), cap=10000) as baseline:
        batches = runner.capture_layer_major_boundaries([r[None] for r in draw()], storage=baseline)
        with baseline.prefetch([b.activations_cpu[-1] for b in batches]) as window:
            expected = [digest(baseline.get(window, b.activations_cpu[-1])) for b in batches]
    assert actual == expected
    assert all(__import__('pathlib').Path(r.path).exists() for r in retained.values())


def identity_document():
    from prismaquant.cost_stage_checkpoint import canonical_json_sha256
    old = {'producer_source_sha256': 'a' * 64, 'source_model': {'content': 'b' * 64},
           'calibration_sha256': 'c' * 64, 'calibration_shape': [5, 4],
           'calibration_dtype': 'torch.int64', 'n_probes': 4, 'seed_base': 7000,
           'temperature': 1.0, 'token_scope': 'all',
           'execution_partition': {'partition_count': 5}}
    current = {**old, 'producer_source_sha256': 'd' * 64}
    doc = {'schema': 'prismaquant.joint_forward_recovery.v2',
        'selection': {'job_id': '123', 'record_dir': '/fixture/record'},
        'checkpoint_exit': None, 'groups': [],
        'original_bind_identity': old, 'campaign_identity': {'plan': 'e' * 64},
        'implementation_compatibility': {'original': 'a' * 64, 'recovery': 'd' * 64,
                                        'scope': 'forward-identical-memory-only'},
        'session': {'generation': 'old', 'run_identity_sha256':
                    canonical_json_sha256(old, where='fixture')}, 'frontier': 1, 'n_batches': 5}
    return doc, current


def test_forward_recovery_refuses_a_batch_count_outside_the_bound_partition():
    from prismaquant.joint_forward_resume import validate_forward_state, ForwardRecoveryRefused
    doc, current = identity_document()
    doc['n_batches'] = 4
    saved_doc, saved_current = copy.deepcopy(doc), copy.deepcopy(current)
    with pytest.raises(ForwardRecoveryRefused) as exc:
        validate_forward_state(doc, bind_identity=current, campaign_identity=doc['campaign_identity'])
    assert str(exc.value) == 'forward coverage geometry differs'
    assert doc == saved_doc
    assert current == saved_current


@pytest.mark.parametrize('field,value', [('source_model', {'content': 'x'}),
    ('calibration_sha256', 'f' * 64), ('seed_base', 7001), ('n_probes', 3),
    ('temperature', 0.5), ('producer_source_sha256', 'f' * 64)])
def test_changed_scientific_or_implementation_identity_refuses(field, value):
    from prismaquant.joint_forward_resume import validate_forward_state, ForwardRecoveryRefused
    doc, current = identity_document()
    assert validate_forward_state(doc, bind_identity=current,
                                  campaign_identity=doc['campaign_identity']) == (1, 5)
    current[field] = value
    with pytest.raises(ForwardRecoveryRefused):
        validate_forward_state(doc, bind_identity=current, campaign_identity=doc['campaign_identity'])


def test_incomplete_boundary_and_duplicate_coordinates_refuse():
    from prismaquant.joint_forward_resume import _records, ForwardRecoveryRefused
    doc, _ = identity_document()
    doc.update(entry_shape=[1, 4, 8], entry_dtype='torch.float32')
    entries = [{'path': f'/old/entries/boundary-{i}-{b}-at-{b}.pt',
                'sha256': 'f' * 64, 'bytes': 1024}
               for b in range(2) for i in range(5)]
    assert len(_records(doc, entries)['1']) == 5
    for bad in (entries[:-1], entries + entries[:1]):
        with pytest.raises(ForwardRecoveryRefused):
            _records(doc, bad)


def test_hyperconnection_four_dimensional_boundary_geometry():
    from prismaquant.joint_forward_resume import _records
    doc, _ = identity_document()
    doc.update(entry_shape=[1, 512, 4, 4096], entry_dtype='torch.bfloat16')
    entries = [{'path': f'/old/entries/boundary-{i}-{b}-at-{b}.pt',
                'sha256': 'f' * 64, 'bytes': 16779369}
               for b in range(2) for i in range(5)]
    rows = _records(doc, entries)
    assert rows['1'][0]['shape'] == [1, 512, 4, 4096]
    assert rows['1'][0]['tensor_bytes'] == 16777216


def test_recovered_tail_and_reverse_checkpoints_equal_uninterrupted(tmp_path, monkeypatch):
    from prismaquant import joint_cost_stage_a as stage_a
    from prismaquant import joint_forward_resume as recovery_mod
    from prismaquant.streamed_boundary_artifacts import StreamedBoundaryArtifacts
    from prismaquant.joint_adjoint_checkpoints import exact_entry_record, load_adjoint_checkpoint, adjoint_space
    from produced_native_fixtures import selected_publications, recovery_publication
    import torch
    identities = []
    bind = StreamedBoundaryArtifacts.bind
    def recorded(self, identity, **kw):
        identities.append(copy.deepcopy(identity))
        return bind(self, identity, **kw)
    monkeypatch.setattr(StreamedBoundaryArtifacts, 'bind', recorded)
    def capture(path, bound=None):
        runner, _ = _stage_a(path, monkeypatch)
        runner.context.settle_prefetched_layers = lambda *a, **kw: None
        return stage_a.run_adjoint_capture_core(runner, draw(), execution=_execution(path),
            output_root=path, stride=1, source_model_identity=_model_identity('joint-source'),
            unit_roster_sha256='a'*64, plan_sha256='b'*64, prepared_sha256='c'*64,
            read_manifest_sha256='d'*64, implementation_sha256='e'*64,
            campaign_scope={'fixture': True}, forward_recovery=bound)
    retained = {}
    write = StreamedBoundaryArtifacts.write
    def interrupted(self, tensor, **kw):
        ref = write(self, tensor, **kw)
        if kw.get('probe_index') is None:
            retained[(kw['boundary_index'], kw['batch_index'])] = ref
            if kw['boundary_index'] == 1 and kw['batch_index'] == len(draw()) - 1:
                raise InterruptedError('complete forward prefix')
        return ref
    with monkeypatch.context() as patch:
        patch.setattr(StreamedBoundaryArtifacts, 'write', interrupted)
        with pytest.raises(InterruptedError):
            capture(tmp_path / 'interrupted')
    first = next(iter(retained.values()))
    specification = {'original_bind_identity': identities[-1],
        'campaign_identity': {'unit_roster_sha256': 'a'*64, 'plan_sha256': 'b'*64,
            'prepared_sha256': 'c'*64, 'read_manifest_sha256': 'd'*64,
            'campaign_scope': {'fixture': True}},
        'implementation_compatibility': {'original': 'e'*64, 'recovery': 'e'*64,
            'scope': 'forward-identical-memory-only'},
        'n_batches': len(draw()), 'entry_shape': list(first.shape), 'entry_dtype': first.dtype}
    selection, _pub, _result = recovery_publication(tmp_path / 'publication', retained,
        specification, selected_publications(monkeypatch))
    capsule_path = tmp_path / 'fixture-capsule.json'
    recovery_mod.build_forward_recovery(selection=selection, output=capsule_path,
        specification=specification, frontier=1)
    resumed = capture(tmp_path / 'resumed', _bound(capsule_path))
    baseline = capture(tmp_path / 'baseline')
    assert resumed['telemetry']['chain_backwards'] == baseline['telemetry']['chain_backwards']
    for new, old in zip(resumed['checkpoints'], baseline['checkpoints']):
        actual = load_adjoint_checkpoint(adjoint_space(tmp_path / 'resumed'), new)[0]
        expected = load_adjoint_checkpoint(adjoint_space(tmp_path / 'baseline'), old)[0]
        assert actual.keys() == expected.keys()
        assert all(torch.equal(actual[key], expected[key]) for key in actual)
    from prismaquant.joint_adjoint_slices import stage_a_run_header, stage_a_slice
    from prismaquant.joint_layer_quanta import check_adjoint_run_header
    from prismaquant.joint_adjoint_checkpoints import reference_from_record
    # The resumed run's sealed receipt answers for the campaign and gives
    # every layer its slice (PQ #993). The run seals a campaign scope: an
    # unset scope is never compared with an unset scope (PQ #1126).
    sealed = json.loads(json.dumps(resumed))
    assert check_adjoint_run_header(
        stage_a_run_header(sealed), plan_sha256='b'*64, prepared_sha256='c'*64,
        scope={'fixture': True},
        checkpoints=[c['boundary'] for c in resumed['checkpoints']])
    assert all(stage_a_slice(sealed, layer)['boundary_storage']['forward_recovery']
               == resumed['boundary_storage']['forward_recovery']
               for layer in range(max(sealed['stride']['boundaries'])))
    settings = dict(resumed['boundary_storage']['policy'])
    settings['directory'] = resumed['boundary_storage']['directory']
    attached = StreamedBoundaryArtifacts(settings)
    attached.attach(resumed['boundary_storage']['session'], n_probes=4,
                    forward_recovery=resumed['boundary_storage']['forward_recovery'])
    imported = reference_from_record(resumed['boundary_entries']['1'][0])
    with attached, attached.prefetch([imported]) as window:
        assert attached.get(window, imported).shape == imported.shape
        from dataclasses import replace
        with pytest.raises(RuntimeError, match='stale generation'):
            attached._entry_identity(replace(imported, sha256='f'*64))


@pytest.mark.parametrize('frontier', [1, 2])
def test_recovery_manifest_only_stages_boundaries_in_consuming_phases(tmp_path, monkeypatch, frontier):
    from tools.build_stagea_forward_recovery_package import recovery_manifest
    from pathlib import Path
    prior, top, _ = _chained_pair(tmp_path, monkeypatch)
    capsule = prior if frontier == 1 else top
    path = tmp_path / ('prior.json' if frontier == 1 else 'top.json')
    names = ['head', 'forward-000', 'forward-001', 'chain-001', 'chain-000']
    original = {'entries': [{'path': '/input/meta', 'offset': 0, 'bytes': 1, 'sha256': None},
                           {'path': '/input/layer0', 'offset': 0, 'bytes': 3, 'sha256': None},
                           {'path': '/input/layer1', 'offset': 0, 'bytes': 5, 'sha256': None}],
                'annotations': {}, 'read_plan': {'phases': [
                    {'name': n, 'entry_indices': [i], 'bytes': 0, 'cumulative_bytes': 0}
                    for n, i in zip(names, [0, 1, 2, 2, 1])]}}
    result = recovery_manifest(original, capsule, _bound(path))
    assert [p['name'] for p in result['read_plan']['phases']] == [
        'head', 'forward-001', 'chain-001', 'chain-000']
    for phase in result['read_plan']['phases']:
        paths = [result['entries'][i]['path'] for i in phase['entry_indices']]
        expected = (frontier if phase['name'].startswith('forward') else
                    int(phase['name'].split('-')[1]) if phase['name'].startswith('chain') else None)
        boundary_paths = [p for p in paths if 'boundary-' in p]
        assert len(boundary_paths) == (0 if expected is None else 5)
        assert all(f'-{expected}-at-{expected}.pt' in p for p in boundary_paths)


# --- Chained recovery: a resumed run that is itself contained mid-forward. ---



def test_two_hop_chained_recovery_equals_uninterrupted(tmp_path, monkeypatch):
    """R9 -> R10 -> R11: the second resume imports the first resume's prefix."""
    from prismaquant import joint_cost_stage_a as stage_a
    from prismaquant import joint_forward_resume as recovery_mod
    from prismaquant.streamed_boundary_artifacts import StreamedBoundaryArtifacts
    from prismaquant.joint_adjoint_checkpoints import (
        adjoint_space, load_adjoint_checkpoint, reference_from_record)
    from pathlib import Path
    import torch
    from produced_native_fixtures import selected_publications, recovery_publication
    register = selected_publications(monkeypatch)
    campaign = {'plan_sha256': 'b' * 64, 'prepared_sha256': 'c' * 64,
                'read_manifest_sha256': 'd' * 64, 'unit_roster_sha256': 'a' * 64,
                'campaign_scope': None}
    identities = []
    bind = StreamedBoundaryArtifacts.bind
    def recorded(self, identity, **kw):
        identities.append(copy.deepcopy(identity))
        return bind(self, identity, **kw)
    monkeypatch.setattr(StreamedBoundaryArtifacts, 'bind', recorded)

    def capture(path, implementation, bound=None, stop_after=None):
        retained = {}
        write = StreamedBoundaryArtifacts.write
        def interrupted(self, tensor, **kw):
            ref = write(self, tensor, **kw)
            if kw.get('probe_index') is None:
                retained[(kw['boundary_index'], kw['batch_index'])] = ref
                if kw['boundary_index'] == stop_after and kw['batch_index'] == len(draw()) - 1:
                    raise InterruptedError('contained after a whole boundary')
            return ref
        runner, _ = _stage_a(path, monkeypatch)
        runner.context.settle_prefetched_layers = lambda *a, **kw: None
        with monkeypatch.context() as patch:
            patch.setattr(StreamedBoundaryArtifacts, 'write', interrupted)
            run = lambda: stage_a.run_adjoint_capture_core(
                runner, draw(), execution=_execution(path), output_root=path, stride=1,
                source_model_identity=_model_identity('joint-source'),
                unit_roster_sha256='a' * 64, plan_sha256='b' * 64, prepared_sha256='c' * 64,
                read_manifest_sha256='d' * 64, implementation_sha256=implementation,
                forward_recovery=bound)
            if stop_after is None:
                return run(), retained
            with pytest.raises(InterruptedError):
                run()
        return None, retained

    # R9: contained after boundary 1; its prefix is recovered by an ordinary capsule.
    _, first = capture(tmp_path / 'r9', '1' * 64, stop_after=1)
    r9 = identities[-1]
    ref = first[0, 0]
    capsule = tmp_path / 'r9-to-r10.json'
    specification = {
        'original_bind_identity': r9, 'campaign_identity': campaign,
        'implementation_compatibility': {'original': '1' * 64, 'recovery': '2' * 64,
                                         'scope': 'forward-identical-memory-only'},
        'n_batches': len(draw()), 'entry_shape': list(ref.shape), 'entry_dtype': ref.dtype}
    selection, _pub, _selected = recovery_publication(tmp_path / 'r9-publication',
        first, specification, register, job_id='123')
    recovery_mod.build_forward_recovery(selection=selection, specification=specification,
        output=capsule, frontier=1)
    r9_to_r10 = _bound(capsule)

    # R10: resumes from that capsule and is contained after boundary 2.
    _, second = capture(tmp_path / 'r10', '2' * 64, bound=r9_to_r10, stop_after=2)
    assert {b for b, _ in second} == {2}, 'R10 wrote only the boundary it replayed'
    r10 = identities[-1]
    specification = {
        'original_bind_identity': r10, 'campaign_identity': campaign,
        'implementation_compatibility': {'original': '2' * 64, 'recovery': '3' * 64,
                                         'scope': 'forward-identical-memory-only'},
        'n_batches': len(draw()), 'entry_shape': list(ref.shape), 'entry_dtype': ref.dtype,
        'first_boundary': 2, 'imported': r9_to_r10}
    selection, _pub, _selected = recovery_publication(tmp_path / 'r10-publication',
        second, specification, register, job_id='456')
    capsule = tmp_path / 'r10-to-r11.json'
    recovery_mod.build_forward_recovery(selection=selection, specification=specification,
        output=capsule, frontier=2, imported=r9_to_r10)
    chained = json.loads(capsule.read_text())

    # R11: resumes from the chained capsule, reading two contained generations.
    resumed, _ = capture(tmp_path / 'r11', '3' * 64, bound=_bound(capsule))
    baseline, _ = capture(tmp_path / 'baseline', '3' * 64)
    assert resumed['boundary_storage']['forward_recovery']['producer'] == '456'
    for new, old in zip(resumed['checkpoints'], baseline['checkpoints'], strict=True):
        actual = load_adjoint_checkpoint(adjoint_space(tmp_path / 'r11'), new)[0]
        expected = load_adjoint_checkpoint(adjoint_space(tmp_path / 'baseline'), old)[0]
        assert actual.keys() == expected.keys()
        assert all(torch.equal(actual[key], expected[key]) for key in actual)
    assert all(Path(r.path).exists() for r in [*first.values(), *second.values()])

    # Stage B attaches through the same chain: one reference from each owner.
    # In this two-layer fixture R10's boundary 2 is the final forward boundary,
    # which only the tail reads, so the receipt names R9 entries only. The
    # attached owner still authorizes every chain reference; at GLM scale
    # Stage B reads R10's boundary 44 this way.
    settings = dict(resumed['boundary_storage']['policy'])
    settings['directory'] = resumed['boundary_storage']['directory']
    attached = StreamedBoundaryArtifacts(settings)
    attached.attach(resumed['boundary_storage']['session'], n_probes=4,
                    forward_recovery=resumed['boundary_storage']['forward_recovery'])
    older = reference_from_record(resumed['boundary_entries']['1'][0])
    newer = reference_from_record(recovery_mod.chain_records(chained)['2'][0])
    assert older.path == first[1, 0].path and newer.path == second[2, 0].path
    with attached, attached.prefetch([older, newer]) as window:
        assert attached.get(window, older).shape == older.shape
        assert attached.get(window, newer).shape == newer.shape

    # Every fresh attachment verifies native authority again; no capsule cache
    # can hide current producer/cleanup changes.
    reads = []
    real_read = recovery_mod._read
    def counted(path, *args, **kwargs):
        reads.append(str(path))
        return real_read(path, *args, **kwargs)
    monkeypatch.setattr(recovery_mod, '_read', counted)
    again = StreamedBoundaryArtifacts(settings)
    again.attach(resumed['boundary_storage']['session'], n_probes=4,
                 forward_recovery=resumed['boundary_storage']['forward_recovery'])
    assert str(capsule) in reads
    assert again._attached_forward_inputs == attached._attached_forward_inputs
    # The cache never skips the session check against the receipt's binding.
    changed = copy.deepcopy(resumed['boundary_storage']['forward_recovery'])
    changed['frontier'] += 1
    with pytest.raises(RuntimeError, match='session changed'):
        StreamedBoundaryArtifacts(settings).attach(
            resumed['boundary_storage']['session'], n_probes=4, forward_recovery=changed)
    monkeypatch.setattr(recovery_mod, '_read', real_read)

    # The freezer derives the same chained capsule from the spool and PB records.
    import prismaquant.aura_cost as aura_cost
    monkeypatch.setattr(aura_provenance, 'producer_package_sha256', lambda: '3' * 64)
    derived = tmp_path / 'r10-to-r11-derived.json'
    summary = recovery_mod.build_forward_recovery(
        imported=r9_to_r10, selection=selection, specification=specification,
        output=derived, frontier=2, bind_current_implementation=True)
    assert summary['entries'] == 3 * len(draw()) and summary['segments'] == 2
    assert json.loads(derived.read_text()) == json.loads(capsule.read_text())



def _chained_pair(tmp_path, monkeypatch):
    from pathlib import Path
    import hashlib
    from prismaquant.cost_stage_checkpoint import canonical_json_sha256
    from prismaquant.streamed_boundary_artifacts import _write_new_file
    from prismaquant import joint_forward_resume as recovery
    from produced_native_fixtures import selected_publications, recovery_publication
    register = selected_publications(monkeypatch)
    prior, _ = identity_document()
    prior.update(entry_shape=[1, 4, 8], entry_dtype='torch.float32')
    state = {key: prior[key] for key in recovery._STATE_KEYS}

    def capsule(name, state, generation, boundaries, frontier, job_id):
        session = {'generation': generation, 'run_identity_sha256': canonical_json_sha256(
            state['original_bind_identity'], where='fixture')}
        directory = tmp_path / generation / 'entries'; directory.mkdir(parents=True)
        refs = {}
        for boundary in boundaries:
            for batch in range(5):
                path = directory / f'boundary-{batch}-{boundary}-at-{boundary}.pt'
                raw = f'known byte fixture {generation} {boundary} {batch}'.encode()
                identity = _write_new_file(path, raw)
                refs[boundary, batch] = SimpleNamespace(path=str(path),
                    file_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                    writer_file_identity=identity,
                    metadata_json=json.dumps({'identity': {'session': session}}))
        selection, pub, selected = recovery_publication(tmp_path / name,
            refs, state, register, job_id=job_id)
        path = tmp_path / (name + '.json')
        recovery.build_forward_recovery(selection=selection, specification=state,
            frontier=frontier, imported=state.get('imported'), output=path)
        return json.loads(path.read_text()), _bound(path), selected

    prior, bound, _ = capsule('prior', state, 'old', range(2), 1, '123')
    top_state = copy.deepcopy(state)
    top_state['original_bind_identity']['producer_source_sha256'] = 'd' * 64
    top_state.update(first_boundary=2, imported=bound,
        implementation_compatibility={'original': 'd' * 64, 'recovery': '9' * 64,
            'scope': 'forward-identical-memory-only'})
    top, _, selected = capsule('top', top_state, 'new', [2], 2, '456')
    return prior, top, selected


def test_chain_links_each_segment_to_the_owner_that_imported_it(tmp_path, monkeypatch):
    from prismaquant.joint_forward_resume import chain_documents, chain_records
    prior, top, _ = _chained_pair(tmp_path, monkeypatch)
    assert [d['frontier'] for d in chain_documents(top)] == [2, 1]
    assert sorted(chain_records(top)) == ['0', '1', '2']


@pytest.mark.parametrize('mutate', [
    lambda top: top.update(first_boundary=3),
    lambda top: top.update(frontier=1, first_boundary=2),
    lambda top: top['imported'].update(sha256='0' * 64),
    lambda top: top.update(n_batches=4),
    lambda top: top['original_bind_identity'].update(seed_base=7001),
    lambda top: top['original_bind_identity'].update(producer_source_sha256='7' * 64),
    lambda top: top.update(campaign_identity={'plan': '0' * 64}),
    lambda top: top.pop('imported'),
])
def test_broken_chain_links_refuse(tmp_path, monkeypatch, mutate):
    from prismaquant.joint_forward_resume import chain_documents, ForwardRecoveryRefused
    _, top, _ = _chained_pair(tmp_path, monkeypatch)
    mutate(top)
    with pytest.raises(ForwardRecoveryRefused):
        chain_documents(top)


@pytest.mark.parametrize('mutate', [
    lambda argv: argv.__setitem__(argv.index('--forward-recovery') + 1, '/other/capsule.json'),
    lambda argv: argv.__setitem__(argv.index('--forward-recovery-sha256') + 1, '0' * 64),
    lambda argv: argv.extend(argv[-4:]),
])
def test_owner_that_did_not_import_the_prior_refuses(tmp_path, monkeypatch, mutate):
    from prismaquant.joint_forward_resume import chain_records, ForwardRecoveryRefused
    _, top, selected = _chained_pair(tmp_path, monkeypatch)
    assert len(chain_records(top)['2']) == 5
    mutate(selected.launch['argv'])
    with pytest.raises(ForwardRecoveryRefused, match='owner did not import'):
        chain_records(top)


def test_recovery_manifest_stages_every_segment_and_imported_capsule(tmp_path, monkeypatch):
    from tools.build_stagea_forward_recovery_package import recovery_manifest
    prior, top, _ = _chained_pair(tmp_path, monkeypatch)
    path = tmp_path / 'top.json'
    path.write_text(json.dumps(top))
    names = ['head', 'forward-000', 'forward-001', 'forward-002',
             'chain-002', 'chain-001', 'chain-000']
    original = {'entries': [{'path': f'/input/{n}', 'offset': 0, 'bytes': 1, 'sha256': None}
                            for n in names], 'annotations': {}, 'read_plan': {'phases': [
        {'name': n, 'entry_indices': [i], 'bytes': 0, 'cumulative_bytes': 0}
        for i, n in enumerate(names)]}}
    result = recovery_manifest(original, top, _bound(path))
    phases = {p['name']: [result['entries'][i]['path'] for i in p['entry_indices']]
              for p in result['read_plan']['phases']}
    assert list(phases) == ['head', 'forward-002', 'chain-002', 'chain-001', 'chain-000']
    assert str(path) in phases['head'] and top['imported']['path'] in phases['head']
    assert sum('/new/' in p for p in phases['forward-002']) == 5
    assert sum('/old/entries/boundary-' in p and '-1-at-1' in p for p in phases['chain-001']) == 5
