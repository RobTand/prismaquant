"""Actual source-storage lifetime at the original forward/CPU-return boundary."""
import gc
import io
import json
import weakref

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from experiments.glm_layer_workspace import failed_collector_row_counts
from prismaquant.cost_streaming import build_streamed_causal_lm
from prismaquant.model_profiles.glm5_next import Glm5NextProfile
from prismaquant.routed_experts import profile_declared_packed_expert_projections
from prismaquant.tessera_calibration_forward import capture_activation_statistics
from test_glm_campaign_streaming import (  # noqa: F401
    _torch_only_causal_conv1d, glm_checkpoint,
)
from test_tessera_campaign_packed import _RoutedModel, _routed_tokens, EXPERT_PREFIX


def test_current_packed_storage_dies_before_cpu_return_and_next_stays_resident(
        glm_checkpoint, tmp_path, monkeypatch):
    reference, source = glm_checkpoint
    profile = Glm5NextProfile()
    targets = [m.qname for m in profile_declared_packed_expert_projections(reference, profile)]
    tokens = [torch.arange(257).remainder(126).add(2).reshape(1, -1) for _ in range(2)]
    expected = capture_activation_statistics(reference, targets, tokens, 7, 'cpu',
        want_hessian=True, profile=profile, shared_packed_inputs=True)
    runner = build_streamed_causal_lm(str(source), device=torch.device('cpu'),
        dtype=torch.float32, offload_folder=str(tmp_path/'release-offload'), profile=profile,
        max_cache_slots=2, prefetch_workers=1, prefetch_min_available_gb=0,
        cache_headroom_gb=0, prefetch_lookahead=1, require_prefetched_residency=True,
        attn_implementation='eager')
    captured = [{}, {}, {}, {}]
    callbacks, forwards = [], []
    original_call = runner._call

    def call(layer, *args, **kwargs):
        forwards.append(layer)
        return original_call(layer, *args, **kwargs)

    monkeypatch.setattr(runner, '_call', call)

    def visit(layer, forward):
        names = [n for n in targets if runner.layer_index_for_qname(n) == layer]
        current = [StorageWeakRef(p.untyped_storage()) for p in runner.layers[layer].parameters()]
        next_storage = []
        next_future = None
        if layer + 1 < runner.num_layers:
            next_future = runner.context._inflight[layer + 1]
            resident = next_future.result()
            next_storage = [StorageWeakRef(t.untyped_storage()) for t in resident.values()]
            del resident

        def completed():
            assert forwards.count(layer) == len(tokens)
            assert all(not module._forward_pre_hooks for module in runner.model.modules())
            before = runner.context.source_residency_snapshot(range(layer, runner.num_layers))
            json.dumps(before)
            runner.context.release_completed_layer(layer)
            after = runner.context.source_residency_snapshot(range(layer, runner.num_layers))
            json.dumps(after)
            assert all(ref.expired() for ref in current), 'old packed views still own current source'
            assert all(not ref.expired() for ref in next_storage)
            assert after['unique_storage_bytes'] < before['unique_storage_bytes']
            if next_future is not None:
                assert runner.context._inflight[layer + 1] is next_future
                assert [x for x in before['owners'] if x['layer'] == layer + 1] == [
                    x for x in after['owners'] if x['layer'] == layer + 1]
            assert layer not in runner.context.layer_cache._cache
            assert all(p.is_meta for p in runner.layers[layer].parameters())
            callbacks.append(layer)

        values = capture_activation_statistics(runner.model, names, tokens, 7, 'cpu',
            want_hessian=True, profile=profile, shared_packed_inputs=True,
            forward_batch=forward, on_forwards_complete=completed)
        for all_values, local in zip(captured, values):
            all_values.update(local)
        if layer + 1 < runner.num_layers:
            import prismaquant.streaming_model as streaming
            monkeypatch.setattr(streaming, '_read_layer_to_device',
                lambda *_args, **_kwargs: pytest.fail('next layer required a cold source read'))

    try:
        runner.visit_layer_batches(tokens, visit)
    finally:
        runner.shutdown()
    assert callbacks == [0, 1]
    assert captured[2:] == list(expected[2:])
    for actual, baseline in zip(captured[:2], expected[:2]):
        assert actual.keys() == baseline.keys()
        for name in actual:
            assert torch.equal(actual[name].view(torch.uint8), baseline[name].view(torch.uint8))


@pytest.mark.parametrize('shared', [False, True])
def test_callback_failure_drains_capture_owners_and_keeps_integer_rows(monkeypatch, shared):
    from experiments.glm_layer_workspace import failed_collector_row_counts
    model, tokens = model_and_tokens()
    refs, calls = [], []
    matmul = torch.Tensor.__matmul__

    def track(left, right):
        value = matmul(left, right)
        refs.append(weakref.ref(value))
        return value

    def completed():
        calls.append('completed')
        assert all(not module._forward_pre_hooks for module in model)
        raise RuntimeError('source-release callback failed')

    monkeypatch.setattr(torch.Tensor, '__matmul__', track)
    with pytest.raises(RuntimeError, match='source-release callback failed') as caught:
        capture_activation_statistics(model, ['0', '1'], tokens, 1, 'cpu', want_hessian=True,
            shared_packed_inputs=shared, on_forwards_complete=completed)
    assert calls == ['completed']
    assert len(refs) == 2 and all(ref() is None for ref in refs)
    assert failed_collector_row_counts(caught.value, capture_activation_statistics, ['0', '1'])['rows'] == {
        '0': 2, '1': 2}


@pytest.mark.parametrize('shared', [False, True])
def test_forward_failure_never_calls_successful_source_boundary(monkeypatch, shared):
    model, tokens = model_and_tokens()
    called = []
    refs = []
    original = torch.Tensor.__matmul__

    def matmul(left, right):
        value = original(left, right)
        refs.append(weakref.ref(value))
        return value

    def forward(batch):
        model(batch)
        raise RuntimeError('source forward failed')

    monkeypatch.setattr(torch.Tensor, '__matmul__', matmul)
    with pytest.raises(RuntimeError, match='source forward failed') as caught:
        capture_activation_statistics(model, ['0', '1'], tokens, 1, 'cpu', want_hessian=True,
            shared_packed_inputs=shared, forward_batch=forward,
            on_forwards_complete=lambda: called.append(True))
    assert called == []
    assert refs and all(ref() is None for ref in refs)


def test_callback_failure_releases_cuda_cache_without_resource_callback(monkeypatch):
    model, tokens = model_and_tokens()
    original_to = torch.Tensor.to
    released = []

    def cpu_to(tensor, *args, **kwargs):
        if args and args[0] == 'cuda':
            args = ('cpu', *args[1:])
        return original_to(tensor, *args, **kwargs)

    def completed():
        raise RuntimeError('source callback failed')

    monkeypatch.setattr(torch.Tensor, 'to', cpu_to)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: released.append(True))
    with pytest.raises(RuntimeError, match='source callback failed'):
        capture_activation_statistics(model, ['0', '1'], tokens, 1, 'cuda', want_hessian=True,
            on_forwards_complete=completed)
    assert released == [True]


@pytest.mark.parametrize('stop_at,groups_completed,qnames_completed', [
    ('after_hessian_cpu_transfer:model.layers.2.feed_forward.experts.0.w1', 0, 0),
    ('after_output_clone:model.layers.2.feed_forward.experts.0.w3', 0, 2),
    ('after_output_group:model.layers.2.feed_forward.experts.0.w1', 1, 2),
])
def test_exact_group_progress_survives_guard_refusal(stop_at, groups_completed, qnames_completed):
    from experiments.glm_layer_workspace import record_materialization_checkpoint
    from test_tessera_campaign_packed import _RoutedModel, _routed_tokens, EXPERT_PREFIX
    result = {}

    def check(label):
        record_materialization_checkpoint(result, label, {'time': 1.0, 'cuda_reserved_bytes': 123})
        if label == stop_at:
            raise RuntimeError('continuous guard already latched')

    with pytest.raises(RuntimeError, match='continuous guard already latched'):
        capture_activation_statistics(_RoutedModel(), packed_targets(), _routed_tokens(), 3, 'cpu',
            want_hessian=True, shared_packed_inputs=True, resource_check=check)
    progress = result['output_materialization_progress']
    assert progress['groups_started'] == 1
    assert progress['groups_completed'] == groups_completed
    assert progress['qnames_completed'] == qnames_completed
    assert progress['current_group'] == (None if groups_completed else f'{EXPERT_PREFIX}.0.w1')
    assert progress['last_checkpoint'] == stop_at
    assert len(progress['completed_groups']) == groups_completed
    assert len(progress['group_boundaries']) == 1 + groups_completed
    json.dumps(result)


def test_complete_group_counts_describe_independent_outputs():
    from experiments.glm_layer_workspace import record_materialization_checkpoint
    from test_tessera_campaign_packed import _RoutedModel, _routed_tokens
    result = {}
    values = capture_activation_statistics(_RoutedModel(), packed_targets(), _routed_tokens(), 3, 'cpu',
        want_hessian=True, shared_packed_inputs=True,
        resource_check=lambda label: record_materialization_checkpoint(result, label, {'time': 1.0}))
    progress = result['output_materialization_progress']
    assert progress['groups_started'] == progress['groups_completed'] == 4
    assert progress['qnames_completed'] == len(values[0]) == 6
    assert progress['current_group'] is None
    assert len(progress['group_boundaries']) == 8
    json.dumps(result)


# --- moved from test_collector_resource_check.py --------------------------------------
# CPU regression for cooperative guard enforcement during output materialization.

def model_and_tokens():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False),
                                torch.nn.Linear(4, 4, bias=False)).eval()
    with torch.no_grad():
        for module in model:
            module.weight.copy_(torch.eye(4))
    return model, [torch.arange(8, dtype=torch.float32).reshape(2, 4)]


@pytest.mark.parametrize('stop_at,expected_transfers', [
    ('before_output_materialization', 0),
    ('after_rows_concat:0', 0),
    ('before_hessian_cpu_transfer:0', 0),
    ('after_hessian_cpu_transfer:0', 1),
])
def test_guard_refuses_before_next_hessian_transfer_and_keeps_observed_rows(monkeypatch, stop_at, expected_transfers):
    model, tokens = model_and_tokens()
    transferred, hessians = [], []
    original_to = torch.Tensor.to
    original_matmul = torch.Tensor.__matmul__

    def matmul(left, right):
        value = original_matmul(left, right)
        if tuple(left.shape) == (4, 2) and tuple(right.shape) == (2, 4):
            hessians.append(weakref.ref(value))
        return value

    def to(tensor, *args, **kwargs):
        if kwargs.get('device') == 'cpu' and tuple(tensor.shape) == (4, 4):
            transferred.append(weakref.ref(tensor))
        return original_to(tensor, *args, **kwargs)

    def check(label):
        if label == stop_at:
            raise RuntimeError('memory guard latched')

    monkeypatch.setattr(torch.Tensor, 'to', to)
    monkeypatch.setattr(torch.Tensor, '__matmul__', matmul)
    with pytest.raises(RuntimeError, match='memory guard latched') as caught:
        capture_activation_statistics(model, ['0', '1'], tokens, 1, 'cpu',
                             want_hessian=True, resource_check=check)
    assert len(transferred) == expected_transfers
    assert all(ref() is None for ref in transferred)
    assert len(hessians) == 2 and all(ref() is None for ref in hessians)
    observed = failed_collector_row_counts(caught.value, capture_activation_statistics, ['0', '1'])
    assert observed['rows'] == {'0': 2, '1': 2}
    assert all(not module._forward_pre_hooks for module in model)


def test_successful_resource_checks_preserve_rows_hessians_counts_and_maxima():
    model, tokens = model_and_tokens()
    baseline = capture_activation_statistics(model, ['0', '1'], tokens, 1, 'cpu', want_hessian=True)
    labels = []
    checked = capture_activation_statistics(model, ['0', '1'], tokens, 1, 'cpu',
                                   want_hessian=True, resource_check=labels.append)
    for position in (0, 1):
        for name in ('0', '1'):
            torch.testing.assert_close(checked[position][name], baseline[position][name], rtol=0, atol=0)
    assert checked[2:] == baseline[2:]
    assert labels[0] == 'before_output_materialization'
    assert labels[-1] == 'after_output_materialization'
    assert [label for label in labels if 'hessian' in label] == [
        'before_hessian_cpu_transfer:0', 'after_hessian_cpu_transfer:0',
        'before_hessian_cpu_transfer:1', 'after_hessian_cpu_transfer:1',
    ]


def test_cuda_guard_failure_returns_cache_after_output_owners_clear(monkeypatch):
    model, tokens = model_and_tokens()
    original_to = torch.Tensor.to
    released = []

    def fake_cuda_to(tensor, *args, **kwargs):
        if args and args[0] == 'cuda':
            args = ('cpu', *args[1:])
        return original_to(tensor, *args, **kwargs)

    def check(label):
        if label == 'before_hessian_cpu_transfer:0':
            raise RuntimeError('guard')

    monkeypatch.setattr(torch.Tensor, 'to', fake_cuda_to)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: released.append('cache released'))
    with pytest.raises(RuntimeError, match='guard'):
        capture_activation_statistics(model, ['0', '1'], tokens, 1, 'cuda',
                             want_hessian=True, resource_check=check)
    assert released == ['cache released']


# --- moved from test_collector_shared_inputs.py ---------------------------------------
# Exact CPU contracts for the opt-in packed-input collector.

def packed_targets():
    return [f'{EXPERT_PREFIX}.{expert}.{projection}'
            for expert in range(2) for projection in ('w1', 'w3', 'w2')]


def test_legacy_duplicates_gate_up_gram_work(monkeypatch):
    """Before-change call-count evidence on actual routed tensors, no timing claim."""
    original = torch.Tensor.__matmul__
    calls = []

    def matmul(left, right):
        calls.append((tuple(left.shape), tuple(right.shape)))
        return original(left, right)

    monkeypatch.setattr(torch.Tensor, '__matmul__', matmul)
    capture_activation_statistics(_RoutedModel(), packed_targets(), _routed_tokens(), 3,
                         'cpu', want_hessian=True)
    assert len(calls) == 12  # Six qnames each batch; four unique routed inputs.


def assert_capture_exact(left, right):
    for position in (0, 1):
        assert left[position].keys() == right[position].keys()
        for name, expected in left[position].items():
            actual = right[position][name]
            if expected is None:
                assert actual is None
            else:
                assert torch.equal(actual.contiguous().view(torch.uint8),
                                   expected.contiguous().view(torch.uint8))
    assert left[2:] == right[2:]
    # Compare real serialized per-qname tensor payloads, including storage
    # offsets/sizes; an overallocated prefix must not leak unused rows.
    for name in left[0]:
        payloads = []
        for capture in (left, right):
            stream = io.BytesIO()
            torch.save({'X': capture[0][name], 'H': capture[1].get(name),
                        'count': capture[2][name], 'amax': capture[3][name]}, stream)
            payloads.append(stream.getvalue())
        assert payloads[0] == payloads[1]


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('max_rows', [0, 1, 3, 99])
@pytest.mark.parametrize('want_hessian', [False, True])
def test_shared_exact_full_rows_cap_order_and_dense(dtype, max_rows, want_hessian):
    targets = ['model.layers.0.attention', *packed_targets()]
    tokens = [x.to(dtype) for x in _routed_tokens()]
    model = _RoutedModel().to(dtype)
    before = capture_activation_statistics(model, targets, tokens, max_rows, 'cpu',
                                  want_hessian=want_hessian)
    after = capture_activation_statistics(model, targets, tokens, max_rows, 'cpu',
                                 want_hessian=want_hessian, shared_packed_inputs=True)
    assert_capture_exact(before, after)
    for row_dict in after[:2]:
        values = [v for v in row_dict.values() if v is not None]
        assert len({v.untyped_storage().data_ptr() for v in values}) == len(values)


@pytest.mark.parametrize('projections', [('w1',), ('w3',), ('w2',), ('w1', 'w3')])
def test_partial_siblings_share_only_selected_inputs(projections):
    targets = [f'{EXPERT_PREFIX}.1.{p}' for p in projections]
    model, tokens = _RoutedModel(), _routed_tokens()
    before = capture_activation_statistics(model, targets, tokens, 3, 'cpu', want_hessian=True)
    after = capture_activation_statistics(model, targets, tokens, 3, 'cpu', want_hessian=True,
                                 shared_packed_inputs=True)
    assert_capture_exact(before, after)


def test_shared_computes_one_gram_per_actual_input(monkeypatch):
    original = torch.Tensor.__matmul__
    calls = []

    def matmul(left, right):
        calls.append((tuple(left.shape), tuple(right.shape)))
        return original(left, right)

    monkeypatch.setattr(torch.Tensor, '__matmul__', matmul)
    capture_activation_statistics(_RoutedModel(), packed_targets(), _routed_tokens(), 3,
                         'cpu', want_hessian=True, shared_packed_inputs=True)
    assert len(calls) == 8


def test_returned_sibling_mutation_cannot_change_other_outputs():
    result = capture_activation_statistics(_RoutedModel(), packed_targets(), _routed_tokens(),
                                  3, 'cpu', want_hessian=True, shared_packed_inputs=True)
    left, right = f'{EXPERT_PREFIX}.0.w1', f'{EXPERT_PREFIX}.0.w3'
    for output in result[:2]:
        expected = {name: value.clone() for name, value in output.items() if name != left}
        output[left].fill_(-777)
        assert all(torch.equal(output[name], value) for name, value in expected.items())
        assert torch.equal(output[right], expected[right])


def test_zero_row_batches_do_not_cap_later_observations():
    tokens = [torch.ones(1, 2, 4), -torch.ones(1, 2, 4)]
    model = _RoutedModel()
    before = capture_activation_statistics(model, packed_targets(), tokens, 1, 'cpu', want_hessian=True)
    after = capture_activation_statistics(model, packed_targets(), tokens, 1, 'cpu', want_hessian=True,
                                 shared_packed_inputs=True)
    assert_capture_exact(before, after)
    assert all(count == 2 for count in after[2].values())


@pytest.mark.parametrize('want_hessian', [False, True])
def test_unobserved_group_still_refuses_and_removes_hooks(want_hessian):
    model = _RoutedModel()
    with pytest.raises(RuntimeError, match='no routed calibration rows'):
        capture_activation_statistics(model, packed_targets(), [torch.ones(1, 2, 4)], 1,
                             'cpu', want_hessian=want_hessian, shared_packed_inputs=True)
    assert not model.model.layers[2].feed_forward.experts._forward_pre_hooks


def test_nan_maximum_preserves_legacy_fmax_policy():
    tokens = _routed_tokens()
    tokens[1][0, :, 2] = float('nan')
    model = _RoutedModel()
    before = capture_activation_statistics(model, packed_targets(), tokens, 3, 'cpu', want_hessian=True)
    after = capture_activation_statistics(model, packed_targets(), tokens, 3, 'cpu', want_hessian=True,
                                 shared_packed_inputs=True)
    assert_capture_exact(before, after)


def test_private_scoring_prefix_survives_reused_mutable_source_buffer():
    model = torch.nn.Sequential(torch.nn.Identity())
    source = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    expected = source.clone()

    def forward(batch):
        model(batch)
        batch.fill_(-999)

    result = capture_activation_statistics(model, ['0'], [source], 3, 'cpu', forward_batch=forward,
                                  want_hessian=True, shared_packed_inputs=True)
    assert torch.equal(result[0]['0'], expected)
    assert torch.equal(result[1]['0'], expected.T @ expected)


@pytest.mark.parametrize('stop_at', [
    'before_output_materialization',
    f'after_rows_concat:{EXPERT_PREFIX}.0.w1',
    f'after_hessian_cpu_transfer:{EXPERT_PREFIX}.0.w1',
    f'before_output_clone:{EXPERT_PREFIX}.0.w3',
    f'after_output_clone:{EXPERT_PREFIX}.0.w3',
    'after_output_materialization',
])
def test_shared_guard_failure_releases_owned_tensors_despite_traceback(monkeypatch, stop_at):
    from experiments.glm_layer_workspace import failed_collector_row_counts

    refs = []
    original_mm, original_empty = torch.Tensor.__matmul__, torch.empty
    original_clone = torch.Tensor.clone

    def mm(left, right):
        value = original_mm(left, right)
        refs.append(weakref.ref(value))
        return value

    def empty(*args, **kwargs):
        value = original_empty(*args, **kwargs)
        if tuple(value.shape) == (3, 4):
            refs.append(weakref.ref(value))
        return value

    def clone(value, *args, **kwargs):
        result = original_clone(value, *args, **kwargs)
        if tuple(result.shape) in ((3, 4), (4, 4)):
            refs.append(weakref.ref(result))
        return result

    def check(label):
        if label == stop_at:
            raise RuntimeError('guard latched')

    monkeypatch.setattr(torch.Tensor, '__matmul__', mm)
    monkeypatch.setattr(torch, 'empty', empty)
    monkeypatch.setattr(torch.Tensor, 'clone', clone)
    model = _RoutedModel()
    with pytest.raises(RuntimeError, match='guard latched') as error:
        capture_activation_statistics(model, packed_targets(), _routed_tokens(), 3, 'cpu',
                             want_hessian=True, shared_packed_inputs=True, resource_check=check)
    gc.collect()
    assert refs and all(ref() is None for ref in refs)
    assert not model.model.layers[2].feed_forward.experts._forward_pre_hooks
    observed = failed_collector_row_counts(error.value, capture_activation_statistics, packed_targets())
    assert observed['rows'] == dict.fromkeys(packed_targets(), 4)


def test_shared_group_drains_before_sibling_clone_and_next_transfer():
    labels = []
    capture_activation_statistics(_RoutedModel(), packed_targets(), _routed_tokens(), 3, 'cpu',
                         want_hessian=True, shared_packed_inputs=True, resource_check=labels.append)
    owner, sibling, next_owner = (f'{EXPERT_PREFIX}.0.{p}' for p in ('w1', 'w3', 'w2'))
    assert labels.index(f'after_hessian_cpu_transfer:{owner}') < labels.index(f'before_output_clone:{sibling}')
    assert labels.index(f'after_output_clone:{sibling}') < labels.index(f'before_hessian_cpu_transfer:{next_owner}')
    assert f'before_hessian_cpu_transfer:{sibling}' not in labels


def test_shared_forward_failure_drops_accumulator_owners(monkeypatch):
    refs = []
    original = torch.Tensor.__matmul__

    def mm(left, right):
        result = original(left, right)
        refs.append(weakref.ref(result))
        return result

    model = _RoutedModel()

    def forward(batch):
        model(batch)
        raise RuntimeError('source forward failed')

    monkeypatch.setattr(torch.Tensor, '__matmul__', mm)
    with pytest.raises(RuntimeError, match='source forward failed'):
        capture_activation_statistics(model, packed_targets(), _routed_tokens(), 3, 'cpu',
                             want_hessian=True, shared_packed_inputs=True, forward_batch=forward)
    assert refs and all(ref() is None for ref in refs)
    assert not model.model.layers[2].feed_forward.experts._forward_pre_hooks


def test_signed_zero_rows_match_by_bytes_and_serialized_storage():
    model = torch.nn.Sequential(torch.nn.Identity())
    tokens = [torch.tensor([[-0.0, 0.0, -0.0, 1.0]])]
    before = capture_activation_statistics(model, ['0'], tokens, 5, 'cpu', want_hessian=True)
    after = capture_activation_statistics(model, ['0'], tokens, 5, 'cpu', want_hessian=True,
                                 shared_packed_inputs=True)
    assert_capture_exact(before, after)
    assert after[0]['0'].untyped_storage().nbytes() == 16
