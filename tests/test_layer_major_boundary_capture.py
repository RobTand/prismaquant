"""Layer-major baseline capture preserves each original source batch exactly."""
from concurrent.futures import Future
from contextlib import nullcontext
import gc
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch
from torch import nn

from prismaquant import aura_cost
from prismaquant.cost_stage_checkpoint import canonical_json_sha256
from prismaquant.cost_streaming import StreamedCausalLM
from prismaquant.model_profiles.default import DefaultProfile
from prismaquant.production_weight_cache import ProductionWeightCache
from prismaquant.streamed_boundary_artifacts import (
    BOUNDARY_STORAGE_SCHEMA, LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA,
    StreamedBoundaryArtifacts, normalize_boundary_storage,
)
from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA
from prismaquant.streaming_model import StreamingContext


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


DTYPE = torch.float64


class _ToyAttention(nn.Module):
    """Mirrors `Gemma4TextAttention`: the sharing layer owns no k/v_proj and
    does an UNCONDITIONAL `shared_kv_states[kv_shared_layer_index]` lookup; the
    storing layer writes `shared_kv_states[layer_idx] = (k, v)` with no detach,
    gated by `store_full_length_kv` exactly as the real module is."""

    def __init__(self, layer_idx: int, hidden: int, *,
                 shares_from: int | None = None, stores: bool = False):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_kv_shared_layer = shares_from is not None
        self.kv_shared_layer_index = shares_from
        self.store_full_length_kv = stores
        self.q_proj = nn.Linear(hidden, hidden, bias=False, dtype=DTYPE)
        if not self.is_kv_shared_layer:
            self.k_proj = nn.Linear(hidden, hidden, bias=False, dtype=DTYPE)
            self.v_proj = nn.Linear(hidden, hidden, bias=False, dtype=DTYPE)
        self.o_proj = nn.Linear(hidden, hidden, bias=False, dtype=DTYPE)
        self.scaling = 1.0 / math.sqrt(hidden)

    def forward(self, hidden_states, shared_kv_states):
        q = self.q_proj(hidden_states)
        if self.is_kv_shared_layer:
            k, v = shared_kv_states[self.kv_shared_layer_index]
            # "Device of past layer may be different from current one" — the
            # real module's `.to(device)`, which is what keeps the cotangent
            # flowing back to a host-resident capture.
            k = k.to(q.device)
            v = v.to(q.device)
        else:
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states)
        if self.store_full_length_kv:
            shared_kv_states[self.layer_idx] = (k, v)
        scores = torch.softmax(q @ k.transpose(-1, -2) * self.scaling, dim=-1)
        return self.o_proj(scores @ v)


class _ToyLayer(nn.Module):
    def __init__(self, layer_idx: int, hidden: int, *,
                 shares_from: int | None = None, stores: bool = False):
        super().__init__()
        self.self_attn = _ToyAttention(layer_idx, hidden,
                                       shares_from=shares_from, stores=stores)
        self.mlp = nn.Linear(hidden, hidden, bias=False, dtype=DTYPE)

    def forward(self, *, hidden_states, shared_kv_states=None, **kw):
        # Defaulted exactly like `Gemma4TextDecoderLayer.forward`, so a profile
        # that declares no shared state can still call this layer.
        h = hidden_states + self.self_attn(hidden_states, shared_kv_states)
        return h + torch.tanh(self.mlp(h))


class _ToyModel(nn.Module):
    """`layer_specs` is a list of `(shares_from, stores)` per layer."""

    def __init__(self, layer_specs, *, hidden=16, vocab=11, seed=91):
        super().__init__()
        torch.manual_seed(seed)
        self.embed_tokens = nn.Embedding(vocab, hidden, dtype=DTYPE)
        self.layers = nn.ModuleList([
            _ToyLayer(i, hidden, shares_from=s, stores=st)
            for i, (s, st) in enumerate(layer_specs)
        ])
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False, dtype=DTYPE)
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=DTYPE)


SHARED_SPECS = [(None, False), (None, True), (1, False), (1, False)]


def _shared_run(path, *, aux=1 << 20, layer_major=False):
    from prismaquant.model_profiles.gemma4 import Gemma4Profile
    toy = _ToyModel(SHARED_SPECS)
    toy.config = SimpleNamespace(layer_types=())
    model = torch.nn.Module()
    model.model = toy
    model.lm_head = toy.lm_head
    context = _FakeStreamingContext(model)
    runner = StreamedCausalLM(context, Gemma4Profile())
    storage_policy = None if path is None else _policy(path, cap=4096, aux=aux)
    if layer_major:
        model.eval()
        runner.require_prefetched_residency = True
        runner.prefetch_lookahead = 1
        storage_policy.update(schema=LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA, capture_order='layer_major')
    weights = {(name, "NVFP4A16"): module.weight.detach() + 0.03125
               for name, module in model.named_modules()
               if isinstance(module, torch.nn.Linear) and ".layers." in name}
    cache = ProductionWeightCache(weights=weights, levers={})
    result = aura_cost.compute_aura_cost_streamed(runner,
        torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1], [2, 1, 4, 3]]),
        ["NVFP4A16", "BF16"], n_probes=4, probe_microbatch=1, seed_base=7000,
        min_free_gib=0, joint_activation=True, production_cache=cache,
        model_identity=_model_identity("shared-source"),
        boundary_storage=storage_policy)
    return result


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


def test_source_install_count_is_one_per_layer_for_the_full_draw(tmp_path):
    _, context, runner, _ = fixture()
    with owner(tmp_path) as storage:
        batches = runner.capture_layer_major_boundaries([row[None] for row in draw()], storage=storage)
        assert len(batches) == 5
        assert all(len(batch.activations_cpu) == runner.num_layers+1 for batch in batches)
    layers = range(runner.num_layers)
    assert context.install_calls == runner.num_layers
    # Each layer is speculated once ahead of its turn and re-asserted once,
    # immediately before its install, through the runner's idempotent
    # schedule_prefetch; nothing at or beyond num_layers is ever scheduled.
    prefetches = [layer for kind, layer in context.events if kind == 'prefetch']
    assert sorted(prefetches) == sorted([*layers, *layers])
    for layer in layers:
        install = context.events.index(('install', layer))
        assert context.events[install - 1] == ('prefetch', layer)
        assert ('prefetch', layer) in context.events[:install - 1]
    assert runner.layer_major_prefetch_retries == ()
    assert context.active == set()


class _RunnerResidency(_FakeStreamingContext):
    """Refuse install the way ensure_loaded does: resident or in flight, else refuse.

    schedule_prefetch mirrors the runner: None for a hot layer, the live read
    for an in-flight one, a fresh read otherwise. `defect` injects the two ways
    a speculative call leaves nothing behind for install to find: the layer
    was hot when speculated and the LRU evicted it before its turn, or the
    pressure floor refused the speculative read outright.
    """

    def __init__(self, model, *, defect):
        super().__init__(model)
        self.defect = defect
        self.resident = {1} if defect == 'evicted' else set()
        self.in_flight = {}
        self.refusals = 0
        self.reads = []

    def schedule_prefetch(self, layer):
        super().schedule_prefetch(layer)
        layer = int(layer)
        if layer in self.resident:
            return None
        if layer in self.in_flight:
            return self.in_flight[layer]
        if self.defect == 'refused' and layer == 1 and self.refusals == 0:
            self.refusals += 1
            return None
        read = object()
        self.in_flight[layer] = read
        self.reads.append(layer)
        return read

    def install(self, layer, *, require_prefetched=False, prefetch_following=True):
        layer = int(layer)
        if require_prefetched and layer not in self.resident and layer not in self.in_flight:
            raise RuntimeError(f'streamed layer {layer} is not resident after its required prefetch')
        self.in_flight.pop(layer, None)
        self.resident.add(layer)
        return super().install(layer, require_prefetched=require_prefetched)

    def unload(self, layer):
        released = super().unload(layer)
        if self.defect == 'evicted' and int(layer) == 0:
            self.resident.discard(1)
        return released


@pytest.mark.parametrize('defect', ['evicted', 'refused'])
def test_visitor_reasserts_speculation_the_runner_no_longer_holds(tmp_path, defect):
    torch.manual_seed(85)
    model = _DenseTinyLM().eval()
    for layer in model.model.layers:
        layer._fixture_requires_stream_residency = True
    context = _RunnerResidency(model, defect=defect)
    runner = StreamedCausalLM(context, DefaultProfile(), prefetch_lookahead=1,
                              require_prefetched_residency=True)
    with owner(tmp_path) as storage:
        batches = runner.capture_layer_major_boundaries([row[None] for row in draw()], storage=storage)
        assert len(batches) == 5
        assert all(len(batch.activations_cpu) == runner.num_layers+1 for batch in batches)
    assert context.install_calls == runner.num_layers
    assert context.install_require_prefetched == [True] * runner.num_layers
    assert runner.layer_major_prefetch_retries == (1,)
    assert context.reads.count(1) == 1
    assert context.active == set()


@pytest.mark.parametrize('window', [1, 2, 3])
def test_per_batch_source_tensors_costs_and_cotangents_are_exact(tmp_path, monkeypatch, window):
    written = []
    original_write = StreamedBoundaryArtifacts.write
    def write(self, tensor, **kwargs):
        coordinates = tuple(kwargs.get(key) for key in ('probe_index','batch_index','boundary_index'))
        written.append((coordinates, digest(tensor)))
        return original_write(self, tensor, **kwargs)
    monkeypatch.setattr(StreamedBoundaryArtifacts, 'write', write)
    def run(layer_major):
        written.clear()
        _, context, runner, cache = fixture()
        calls = []
        source = runner._call
        def call(layer, hidden, *, batch, pass_state):
            before = digest(hidden)
            output = source(layer, hidden, batch=batch, pass_state=pass_state)
            calls.append((tuple(batch.input_ids.flatten().tolist()), layer,
                          torch.is_grad_enabled(), before, digest(output)))
            return output
        runner._call = call
        settings = policy(tmp_path/str(layer_major), window=window)
        if not layer_major:
            settings = _policy(tmp_path/'baseline', window=window, cap=(2*window+1)*256)
        result = aura_cost.compute_aura_cost_streamed(runner, draw(),
            ['FP8_DYNAMIC','NVFP4A16','BF16'], n_probes=4, probe_microbatch=1,
            seed_base=7000, min_free_gib=0, production_cache=cache,
            joint_activation=True, collect_col_energy=True,
            model_identity=_model_identity('layer-major-source'), boundary_storage=settings)
        assert context.active == set()
        return result, calls, list(written), context.install_calls
    before, old_calls, old_written, old_installs = run(False)
    after, new_calls, new_written, new_installs = run(True)
    assert before['costs'] == after['costs']
    assert old_installs == 12 and new_installs == 4  # Capture plus unchanged reverse.
    assert [x for x in old_calls if x[2]] == [x for x in new_calls if x[2]]
    assert old_calls[:10] != new_calls[:10]  # Intentional global traversal change.
    for row in map(tuple, draw().tolist()):
        assert [x for x in old_calls if x[0] == row] == [x for x in new_calls if x[0] == row]
    assert dict(old_written) == dict(new_written)
    assert [x for x in old_written if x[0][0] is not None] == [x for x in new_written if x[0][0] is not None]
    for name, stats in after['stats'].items():
        assert stats['h_trace'] == before['stats'][name]['h_trace']
        assert torch.equal(stats['fisher_col'], before['stats'][name]['fisher_col'])
    assert after['provenance']['probe_identity'] == before['provenance']['probe_identity']


@pytest.mark.parametrize('stage', ['prepare', 'forward', 'new_pass', 'capture_pass'])
def test_layer_major_refuses_observed_torch_rng_consumption_and_cleans(tmp_path, stage):
    _, context, runner, _ = fixture()
    obj, name = {'prepare': (runner, '_prepare'), 'forward': (runner, '_call'),
                 'new_pass': (runner.profile, 'new_forward_pass_state'),
                 'capture_pass': (runner.profile, 'capture_forward_pass_state')}[stage]
    original = getattr(obj, name)
    def consuming(*args, **kwargs):
        torch.rand(1)
        return original(*args, **kwargs)
    setattr(obj, name, consuming)
    with pytest.raises(RuntimeError, match='RNG consumption'):
        with owner(tmp_path) as storage:
            runner.capture_layer_major_boundaries([draw()[0:1]], storage=storage)
    assert context.active == set()
    assert not list(tmp_path.rglob('*.pt'))


@pytest.mark.parametrize('defect', ['training', 'nonresident', 'window_budget', 'corrupt'])
def test_capture_refuses_invalid_execution_before_unchecked_forward(tmp_path, defect):
    model, context, runner, _ = fixture()
    storage = owner(tmp_path, cap=256 if defect == 'window_budget' else None)
    if defect == 'training':
        model.train()
    if defect == 'nonresident':
        runner.require_prefetched_residency = False
    if defect == 'corrupt':
        install = context.install
        def corrupt(*args, **kwargs):
            install(*args, **kwargs)
            Path(next(iter(storage._references.values())).path).unlink()
        context.install = corrupt
    with pytest.raises((RuntimeError, FileNotFoundError)):
        with storage:
            runner.capture_layer_major_boundaries([row[None] for row in draw()], storage=storage)
    assert context.active == set()
    assert not list(tmp_path.rglob('*.pt'))


@pytest.mark.parametrize('defect', ['missing', 'repeat', 'reorder'])
def test_existing_visitor_checks_apply_to_exact_windows(tmp_path, defect):
    _, context, runner, _ = fixture()
    ids = [row[None] for row in draw()]
    def visit(_layer, forward):
        selected = ids[:-1] if defect == 'missing' else ids+ids[:1] if defect == 'repeat' else ids[::-1]
        for batch in selected:
            forward(batch)
    with pytest.raises(RuntimeError, match='visitor'):
        with owner(tmp_path) as storage:
            runner.visit_layer_batches(ids, visit, boundary_storage=storage)
    assert context.active == set()


def test_v2_policy_is_closed_and_v1_default_cannot_change_order(tmp_path):
    good = policy(tmp_path)
    assert normalize_boundary_storage(good) == good
    for altered in ({**good, 'capture_order': 'batch_major'},
                    {key:value for key,value in good.items() if key != 'capture_order'},
                    {**_policy(tmp_path), 'capture_order': 'layer_major'}):
        with pytest.raises(ValueError):
            normalize_boundary_storage(altered)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA token-device regression')
def test_original_cpu_tokens_compare_with_prepared_cuda_tokens(tmp_path):
    _, context, runner, _ = fixture()
    prepare = runner._prepare
    def prepare_cuda_ids(ids):
        prepared, positions, hidden, embeddings, mask = prepare(ids)
        return prepared.cuda(), positions, hidden, embeddings, mask
    runner._prepare = prepare_cuda_ids
    with owner(tmp_path) as storage:
        batches = runner.capture_layer_major_boundaries([draw()[0:1]], storage=storage)
        assert len(batches) == 1
    assert context.active == set()


def test_actual_shared_state_profile_keeps_every_batch_and_shared_adjoint(tmp_path, monkeypatch):
    seen = []
    original_write = StreamedBoundaryArtifacts.write
    def write(self, tensor, **kwargs):
        if kwargs.get('probe_index') is not None:
            seen.append(((kwargs['probe_index'], kwargs['batch_index'], kwargs['boundary_index']), digest(tensor)))
        return original_write(self, tensor, **kwargs)
    monkeypatch.setattr(StreamedBoundaryArtifacts, 'write', write)
    before = _shared_run(tmp_path/'before')
    original = list(seen)
    seen.clear()
    after = _shared_run(tmp_path/'after', layer_major=True)
    assert after['costs'] == before['costs']
    assert seen == original
    telemetry = after['provenance']['streamed_boundary_storage']['telemetry']
    assert telemetry['peak_shared_cotangent_reservation_bytes'] > 0
    with pytest.raises(RuntimeError, match='auxiliary/shared-state'):
        _shared_run(tmp_path/'refused', layer_major=True, aux=1024)
    assert not list(tmp_path.rglob('*.pt'))


class _DeliveredFutures(_FakeStreamingContext):
    """schedule_prefetch hands out real delivered futures, dropped at install.

    This is the runner's ownership shape: `_prefetch_worker` returns the layer
    tensors as the future's result and `_claim_inflight` drops that future at
    install. Every reference the visitor keeps past that point is a second
    owner of the layer's source bytes.
    """

    def __init__(self, model):
        super().__init__(model)
        self.in_flight = {}
        self.refs = {}
        self.dead_at_install = []

    def schedule_prefetch(self, layer):
        super().schedule_prefetch(layer)
        layer = int(layer)
        if layer in self.in_flight:
            return self.in_flight[layer]
        future = Future()
        future.set_result({'weight': torch.zeros(4)})
        self.in_flight[layer] = future
        self.refs[layer] = weakref.ref(future)
        return future

    def install(self, layer, *, require_prefetched=False, prefetch_following=True):
        layer = int(layer)
        self.in_flight.pop(layer, None)
        gc.collect()
        self.dead_at_install.append(
            [index for index, ref in sorted(self.refs.items()) if index < layer and ref() is None])
        return super().install(layer, require_prefetched=require_prefetched)


def test_visitor_holds_no_reference_to_a_claimed_speculative_read(tmp_path):
    torch.manual_seed(85)
    model = _DenseTinyLM().eval()
    for layer in model.model.layers:
        layer._fixture_requires_stream_residency = True
    context = _DeliveredFutures(model)
    runner = StreamedCausalLM(context, DefaultProfile(), prefetch_lookahead=1,
                              require_prefetched_residency=True)
    with owner(tmp_path) as storage:
        batches = runner.capture_layer_major_boundaries([row[None] for row in draw()], storage=storage)
        assert len(batches) == 5
    # By the install of layer 1 the fake has claimed layer 0's future; the
    # visitor must not be the owner keeping its delivered tensors alive.
    assert context.dead_at_install == [[], [0]]
    assert runner.layer_major_prefetch_retries == ()
