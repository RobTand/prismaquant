"""Selected layers reuse canonical inputs without loading the whole source."""
import pytest

from capture_row_stream_fixtures import LOAD_POLICY

from prismaquant import campaign_rows as campaign_rows


@pytest.mark.parametrize('extra', [[], ['--calibration-cache', '/capture'],
    ['--calibration-cache-sha256', 'a'*64]])
def test_selected_source_requires_complete_hash_bound_capture_before_loading(tmp_path, extra):
    from prismaquant.calibration_capture import main
    with pytest.raises(SystemExit) as caught:
        main(['--model', '/missing', '--out', str(tmp_path/'out'),
            '--cache-dir', str(tmp_path/'cache'), '--streaming',
            '--units', '/units', *extra])
    assert caught.value.code == 2
    assert not (tmp_path/'cache').exists()


@pytest.fixture
def selected_runner(monkeypatch):
    import torch
    from types import SimpleNamespace
    from prismaquant.cost_streaming import StreamedCausalLM
    from prismaquant import routed_experts
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(4)])
    for layer in model.layers:
        layer.proj = torch.nn.Linear(4, 3, bias=False, device='meta')
    calls, pending = [], set()
    source = {i: torch.arange(12, dtype=torch.float32).reshape(3, 4)+i for i in range(4)}
    def schedule(layer):
        calls.append(('schedule', layer)); pending.add(layer)
    def install(layer, *, require_prefetched, prefetch_following):
        assert require_prefetched and not prefetch_following
        assert layer in pending
        pending.remove(layer)
        model.layers[layer].proj.weight = torch.nn.Parameter(source[layer])
        calls.append(('install', layer))
        return 'wait'
    def release(layer):
        model.layers[layer].proj.weight = torch.nn.Parameter(torch.empty(3, 4, device='meta'))
        calls.append(('release', layer))
    context = SimpleNamespace(model=model, base_model=model, layers=model.layers,
        layers_prefix='layers.', num_layers=4, device='cpu', dtype=torch.float32,
        max_cache_slots=2, schedule_prefetch=schedule, install=install,
        release_completed_layer=release)
    monkeypatch.setattr(routed_experts, 'profile_declared_packed_expert_projections', lambda *_: [])
    monkeypatch.setattr(routed_experts, 'refresh_packed_expert_projections', lambda *_: [])
    profile = SimpleNamespace(
        is_dense_parameter_owner=lambda _name, module: isinstance(module, torch.nn.Linear))
    runner = StreamedCausalLM(context, profile=profile,
        prefetch_lookahead=1, require_prefetched_residency=True)
    return runner, calls, source


def test_selected_source_prefetches_only_selected_layers_and_releases_them(selected_runner):
    import torch
    runner, calls, source = selected_runner
    values, receipt = runner.snapshot_selected_weights(['layers.3.proj', 'layers.1.proj'],
                                                       max_resident_bytes=96)
    assert [layer for kind, layer in calls if kind == 'schedule'] == [1, 3]
    assert [layer for kind, layer in calls if kind == 'release'] == [1, 3]
    assert receipt['resident_bytes'] == 96 and receipt['source_forward_count'] == 0
    for i in (1, 3):
        assert torch.equal(values[f'layers.{i}.proj'], source[i])
        assert values[f'layers.{i}.proj'].untyped_storage().data_ptr() != source[i].untyped_storage().data_ptr()
    assert all(p.is_meta for p in runner.model.parameters())


def test_selected_source_refuses_budget_before_any_source_read(selected_runner):
    runner, calls, _source = selected_runner
    with pytest.raises(RuntimeError, match='resident byte budget'):
        runner.snapshot_selected_weights(['layers.1.proj'], max_resident_bytes=47)
    assert calls == []


def test_selected_source_releases_layer_when_copy_guard_refuses(selected_runner):
    runner, calls, _source = selected_runner
    def refuse(*args, **kwargs):
        raise RuntimeError('budget refusal')
    with pytest.raises(RuntimeError, match='budget refusal'):
        runner.snapshot_selected_weights(['layers.1.proj'], max_resident_bytes=48,
                                         resource_check=refuse)
    assert calls[-1] == ('release', 1)
    assert all(p.is_meta for p in runner.model.parameters())


@pytest.mark.parametrize("policy", [None, LOAD_POLICY])
@pytest.mark.parametrize("selected", [True, False])
def test_selected_admission_charges_only_the_selected_capture_and_load_buffers(monkeypatch, policy, selected):
    shapes = {"layers.0.proj": [3, 4], "layers.3.proj": [3, 4]}

    def plan(model, **kwargs):
        assert kwargs["selected_source_units"] == (tuple(shapes) if selected else None)
        assert kwargs["unit_shapes"] == shapes
        assert kwargs["nsamples"] == kwargs["seqlen"] == 1
        return dict(terms=dict(layer_hessian_bytes=64, layer_prefix_bytes=32,
                               current_boundary_bytes=40, microbatch_transition_bytes=80,
                               masks_positions_bytes=16, nonbody_source_bytes=100,
                               declared_headroom_bytes=200),
                    full_hessian_bytes=128, full_prefix_bytes=64)

    monkeypatch.setattr(campaign_rows, "streamed_calibration_resources", plan)
    result = campaign_rows.selected_capture_resources(
        "/source", unit_shapes=shapes, capture_load_policy=policy, source_scope=None,
        source_snapshot_policy="selected-tensors-v1" if selected else "whole-layer-v1")
    terms = dict(nonbody_source_bytes=100, declared_headroom_bytes=200,
                 selected_hessian_bytes=128, selected_prefix_bytes=64)
    if policy:
        terms.update(capture_serialized_buffer_bytes=1024 ** 2,
                     capture_source_page_cache_bytes=1024 ** 2, capture_load_scratch_bytes=1024 ** 2)
    assert result["schema"] == "prismaquant.selected_capture_resources.v1"
    assert result["terms"] == terms
    assert result["memory_bytes"] == 492 + (3 * 1024 ** 2 if policy else 0)


def test_selected_guard_measures_its_own_process_floor(tmp_path, monkeypatch):
    """The floor a delta plan is admitted against is read, never assumed."""
    from prismaquant import memory_management as memory
    gib = 1024**3
    root = tmp_path/'cgroup'
    child = root/'job'
    child.mkdir(parents=True)
    (root/'memory.max').write_text(str(16*gib))
    (root/'memory.current').write_text(str(gib))
    (root/'memory.stat').write_text("anon 0\nfile 0\nshmem 0\nfile_dirty 0\nfile_writeback 0\n")  # no page cache (PQ #1157)
    (child/'memory.max').write_text('max')
    membership = tmp_path/'membership'
    membership.write_text('0::/job\n')
    monkeypatch.setattr(memory.torch.cuda, 'memory_reserved', lambda _device: 2*gib)
    monkeypatch.setattr(memory, '_host_memory_info', lambda: (20*gib, 32*gib))
    guard = memory.CaptureMemoryGuard('cuda', cgroup_root=root, membership=membership)
    with pytest.raises(RuntimeError, match='baseline is unmeasured'):
        guard.baseline_bytes()
    guard.check('before_selected_capture_identity')
    assert guard.baseline_bytes() == 3*gib
    (root/'memory.current').write_text(str(4*gib))
    guard.check('before_selected_prefetch:layers.0.proj')
    snapshot = guard.snapshot()
    # The floor stays the first reading; the peak moves and says where.
    assert snapshot['baseline'] == dict(label='before_selected_capture_identity',
        bytes=3*gib, measured_in_process=True, cgroup_current_bytes=gib,
        cuda_reserved_bytes=2*gib, committed_bytes=3*gib, cgroup_committed_bytes=gib)
    assert snapshot['peak_conservative_bytes'] == 6*gib
    assert snapshot['peak_checkpoint'] == 'before_selected_prefetch:layers.0.proj'
    assert snapshot['peak_by_checkpoint_prefix'] == {
        'before_selected_capture_identity': 3*gib,
        'before_selected_prefetch': 6*gib}


def test_selected_capture_cli_refuses_missing_capture_before_streamed_source(monkeypatch, tmp_path):
    from calibration_capture_fixtures import _main_fixture
    from prismaquant import cost_streaming
    from prismaquant.autoscale import BOUNDED_CAPTURE_ENV
    campaign, _, argv, _, _ = _main_fixture(monkeypatch, tmp_path)
    # On a CUDA host the CLI checks the bounded-capture release policy before
    # it reaches the streamed source; the dispatcher sets this for real runs.
    for name, value in BOUNDED_CAPTURE_ENV.items():
        monkeypatch.setenv(name, value)

    def build(*args, **kwargs):
        pytest.fail('source construction preceded complete-capture authentication')

    monkeypatch.setattr(cost_streaming, 'build_streamed_causal_lm', build)
    with pytest.raises(FileNotFoundError, match='capture_manifest.json'):
        campaign.main([*argv, '--streaming', '--units', str(tmp_path/'units.json'),
            '--calibration-census', str(tmp_path/'census.json'),
            '--calibration-cache', str(tmp_path/'capture_manifest.json'),
            '--calibration-cache-sha256', 'a'*64,
            '--attention-implementation', 'eager'])


@pytest.mark.parametrize('value', [-1, 1.5, '2147483648', True, None])
def test_a_malformed_process_baseline_reservation_refuses_before_any_row(
        tmp_path, value):
    """A reservation is a count of bytes or it is not a reservation.

    ``True`` is in this list on purpose: it passes ``isinstance(v, int)`` and
    would silently reserve one byte.
    """
    import json
    spec = dict(model='/source', campaign_argv=['--streaming'], cwd=str(tmp_path),
                python='python3', env={}, cpus=1, process_baseline_bytes=value)
    (tmp_path/'spec.json').write_text(json.dumps(spec))
    with pytest.raises(RuntimeError, match='process_baseline_bytes'):
        campaign_rows.load_spec(tmp_path/'spec.json')


def test_the_resident_source_branch_charges_the_same_reservation(monkeypatch, tmp_path):
    """A process floor exists whether or not the row streams.

    The resident-source branch of ``_row_memory_gb`` is a different expression
    with its own ``ceil`` and its own ``headroom_gb`` addend, so a term wired
    into the streaming branch alone would mean one thing on one path and
    nothing on the other, under one name.  Both terms outside the plan -- the
    process floor and the guard's margin -- are charged on both branches.
    """
    import math
    from prismaquant.memory_management import CaptureMemoryGuard
    gib = 1024 ** 3
    margin = CaptureMemoryGuard.MARGIN_BYTES
    monkeypatch.setattr(campaign_rows, '_model_bytes', lambda model: 10 * gib)
    census = dict(unit_shapes={'layers.0.proj': [4, 8]})
    spec = dict(model='/source', campaign_argv=['--max-act-rows', '2'], headroom_gb=3)
    hessian, rows = 8 ** 2 * 4, 8 * 2 * 4
    body = 10 * gib + hessian + rows

    default = campaign_rows.row_memory_gb(spec, ['layers.0.proj'], census)
    assert default == math.ceil(
        (body + campaign_rows.DEFAULT_PROCESS_BASELINE_BYTES + margin) / gib) + 3

    reserved = campaign_rows.row_memory_gb(
        {**spec, 'process_baseline_bytes': 2147483648}, ['layers.0.proj'], census)
    # Charged inside the same ceil as the body, so the demand covers
    # body + reservation + margin rather than rounding each of them up
    # separately.
    assert reserved == math.ceil((body + 2147483648 + margin) / gib) + 3

    # A declared zero opts out of the floor and of nothing else: the margin is
    # the guard's, not the spec's.
    assert campaign_rows.row_memory_gb(
        {**spec, 'process_baseline_bytes': 0}, ['layers.0.proj'],
        census) == math.ceil((body + margin) / gib) + 3

    # Headroom is untouched by the reservation: they are separate terms and
    # only one of them is inside ``memory_bytes``.
    assert campaign_rows.row_memory_gb(
        {**spec, 'headroom_gb': 9, 'process_baseline_bytes': 2147483648},
        ['layers.0.proj'], census) == reserved + 6

    with pytest.raises(RuntimeError, match='process_baseline_bytes'):
        campaign_rows.row_memory_gb({**spec, 'process_baseline_bytes': '2147483648'},
                                ['layers.0.proj'], census)
