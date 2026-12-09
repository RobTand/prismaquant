"""Independent residual and ownership gates for deferred joint contractions."""
import gc
import struct
import weakref

import pytest
import torch

from prismaquant import joint_aura
from test_joint_aura_projection import _assert_projection, _linear, _oracle, _spec


def _lease(modules, specs, budget=100000, candidate_budget=100000):
    return joint_aura.JointOperatorStatisticsLease(
        modules, specs, max_statistics_bytes=budget, max_candidate_bytes=candidate_budget)


def _fixture(candidates=12):
    generator = torch.Generator().manual_seed(1912)
    weight = torch.randn(4, 3, generator=generator)
    layer = _linear(weight)
    qdq = lambda x: torch.round(x * 2) / 2
    specs = {f'q{i}': _spec(f'q{i}', qdq) for i in range(candidates)}
    specs['identity'] = _spec('identity', lambda x: x, act_bits=None)
    draws = [(torch.randn(2, 3, generator=generator),
              torch.randn(2, 4, generator=generator)) for _ in range(3)]
    return layer, weight, specs, draws


def test_lease_phases_batch_scalar_reads():
    names = ('a', 'b', 'unrouted')
    layers = {name: _linear(torch.ones(1, 2)) for name in names}
    specs = {fmt: _spec(fmt, lambda x: x + 1) for fmt in ('q0', 'q1')}
    delta = torch.ones(1, 2)
    with _lease(layers, dict.fromkeys(names, specs)) as lease:
        lease.begin_probe()
        for name in names[:2]:
            layers[name](torch.ones(1, 2)).sum().backward()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            lease.finish_observations()
            diagnostics = lease.operator_diagnostics(collect_col_energy=False)
            for name in names:
                for fmt in specs:
                    lease.project({(name, fmt): delta})
            results = lease.finish_projections()
        assert [row['g_trace'] for row in diagnostics.values()] == [2., 2., 0.]
        assert results == {
            (name, fmt): dict(weight=value, activation=value, mixed=value, total=3 * value)
            for name, value in zip(names, (2., 2., 0.)) for fmt in specs}
    scalar_reads = sum(event.count for event in profile.key_averages()
                       if event.key == 'aten::_local_scalar_dense')
    assert scalar_reads == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='scalar transfer profile needs CUDA')
def test_cuda_phase_transfers_and_legacy_scalar_bits(tmp_path):
    device = torch.device('cuda')
    names = ('a', 'b', 'unrouted')
    source = torch.tensor([[.25, -.25]], device=device)
    x = torch.tensor([[.25, -.5]], device=device)
    g = torch.tensor([[-.125]], device=device)
    delta = torch.tensor([[-.5, 1.]], device=device)
    def quantize(value):
        return value + .25

    specs = {fmt: _spec(fmt, quantize) for fmt in ('q0', 'q1')}
    layers = {name: _linear(source).to(device) for name in names}
    negative_zero = torch.tensor(-0., device=device)
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]

    def legacy_terms():
        gw = g.T @ x
        ga = g.T @ (x + .25 - x)
        activation = [float((ga * source).sum()) for _ in names[:2]]
        traces = [float(gw.square().sum()) for _ in names[:2]]
        rows = []
        for index, name in enumerate(names):
            for fmt in specs:
                if name == 'unrouted':
                    assert bool(torch.isfinite(delta).all())
                    rows.append((0.,) * 4)
                    continue
                weight = float((gw * delta).sum())
                mixed = float((ga * delta).sum())
                active = activation[index]
                rows.append((weight, active, mixed, weight + active + mixed))
        return rows, [*traces, 0.]

    with torch.profiler.profile(activities=activities) as before:
        legacy = legacy_terms()
    with _lease(layers, dict.fromkeys(names, specs)) as lease:
        lease.begin_probe()
        for name in names[:2]:
            layers[name](x).backward(g)
        with torch.profiler.profile(activities=activities) as after:
            lease.finish_observations()
            traces = lease.operator_diagnostics(collect_col_energy=False)
            for name in names:
                for fmt in specs:
                    lease.project({(name, fmt): delta})
            terms = lease.finish_projections()

    before.export_chrome_trace(str(tmp_path / 'legacy-trace.json'))
    after.export_chrome_trace(str(tmp_path / 'batched-trace.json'))

    def bits(rows, traces):
        return [struct.pack('d', value) for row in [*rows, traces] for value in row]

    assert bits([tuple(row.values()) for row in terms.values()],
                [row['g_trace'] for row in traces.values()]) == bits(*legacy)
    assert struct.pack('d', joint_aura._materialize_scalars({'zero': negative_zero})['zero']) == (
        struct.pack('d', float(negative_zero))) == struct.pack('d', -0.)

    def transfers(profile):
        return sum(event.name.startswith('Memcpy DtoH') for event in profile.events())

    counts = transfers(before), transfers(after)
    print(f'CUDA device-to-host copies before and after batching: {counts}')
    assert counts == (14, 3)
    assert not any(event.name == 'aten::_local_scalar_dense' for event in after.events())


def test_many_candidates_reuse_two_operator_planes_and_match_fp64_residuals():
    layer, weight, specs, draws = _fixture()
    before = layer.weight.detach().clone()
    # 12 candidate deltas would use 576 bytes. One GW plus shared GA uses 96.
    with _lease({'u': layer}, {'u': specs}, budget=96) as lease:
        assert lease.statistics_capacity_bytes == 96
        lease.begin_probe()
        for x, g in draws:
            layer(x).backward(g)
        assert lease.resident_statistics_bytes == 96
        lease.finish_observations()
        assert lease.telemetry['qdq_calls'] == len(draws)
        references = {}
        for index, (fmt, spec) in enumerate(reversed(list(specs.items()))):
            delta = torch.full_like(weight, (index + 1) / 128)
            reference = {key: 0. for key in ('weight', 'activation', 'mixed', 'total')}
            for x, g in draws:
                terms = _oracle(weight, delta, x,
                    spec.activation_quantize_dequantize(x), g)
                for key, value in terms.items():
                    reference[key] += value
            references['u', fmt] = reference
            lease.project({('u', fmt): delta})
            ref = weakref.ref(delta)
            del delta
            assert ref() is None, 'candidate deltas must stay caller-owned'
        results = lease.finish_projections()
        assert results.keys() == references.keys()
        for key, reference in references.items():
            _assert_projection(results[key], reference)
        assert lease.resident_statistics_bytes == 0
    torch.testing.assert_close(layer.weight, before, rtol=0, atol=0)


def test_budget_is_enforced_before_observers_or_matrix_allocation():
    layer, _, specs, _ = _fixture()
    with pytest.raises(RuntimeError, match='statistics.*budget'):
        _lease({'u': layer}, {'u': specs}, budget=95)
    assert not layer._forward_hooks


def test_observation_release_drops_source_owners_before_candidate_projection():
    layer, _, specs, draws = _fixture(2)
    lease = _lease({'u': layer}, {'u': specs})
    with lease:
        lease.begin_probe()
        x, g = draws[0]
        layer(x).backward(g)
        ref = weakref.ref(layer.weight)
        lease.finish_observations()
        assert not layer._forward_hooks and not lease.modules
        del layer
        gc.collect()
        assert ref() is None
        lease.project({('u', fmt): torch.zeros(4, 3) for fmt in specs})
        lease.finish_projections()


def test_duplicate_unknown_and_late_projection_refuse():
    layer, _, specs, _ = _fixture(1)
    with _lease({'u': layer}, {'u': specs}) as lease:
        with pytest.raises(RuntimeError, match='ready'):
            lease.project({('u', 'q0'): torch.zeros(4, 3)})
        lease.begin_probe()
        lease.finish_observations()  # never-routed operators produce explicit zeros
        with pytest.raises(ValueError, match='unknown'):
            lease.project({('u', 'bogus'): torch.zeros(4, 3)})
        lease.project({('u', 'q0'): torch.zeros(4, 3)})
        with pytest.raises(ValueError, match='duplicate'):
            lease.project({('u', 'q0'): torch.zeros(4, 3)})
        lease.project({('u', 'identity'): torch.zeros(4, 3)})
        assert all(row['total'] == 0 for row in lease.finish_projections().values())
        with pytest.raises(RuntimeError, match='ready'):
            lease.project({('u', 'identity'): torch.zeros(4, 3)})


def test_incomplete_projection_seal_releases_queued_scalars_and_operators():
    layer, _, specs, draws = _fixture(1)
    with _lease({'u': layer}, {'u': specs}) as lease:
        lease.begin_probe()
        layer(draws[0][0]).backward(draws[0][1])
        lease.finish_observations()
        lease.project({('u', 'q0'): torch.zeros(4, 3)})
        with pytest.raises(RuntimeError, match='coverage'):
            lease.finish_projections()
        assert not lease._projection_scalars
        assert lease.resident_statistics_bytes == 0
        with pytest.raises(RuntimeError, match='ready'):
            lease.project({('u', 'identity'): torch.zeros(4, 3)})


def test_stack_failure_releases_scalars_with_retained_traceback(monkeypatch):
    layer, weight, specs, draws = _fixture(1)

    def fail_stack(batch):
        raise RuntimeError('stack failed')

    with _lease({'u': layer}, {'u': specs}) as lease:
        lease.begin_probe()
        layer(draws[0][0]).backward(draws[0][1])
        lease.finish_observations()
        lease.project({('u', fmt): torch.zeros_like(weight) for fmt in specs})
        owners = [weakref.ref(value) for row in lease._projection_scalars.values()
                  for value in row if value is not None]
        monkeypatch.setattr(torch, 'stack', fail_stack)
        with pytest.raises(RuntimeError, match='stack failed') as error:
            lease.finish_projections()
        assert error.value.__traceback__ is not None
        assert owners and all(ref() is None for ref in owners)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stream ordering needs CUDA')
def test_projection_seal_waits_for_the_candidate_stream(monkeypatch):
    layer = _linear(torch.ones(1, 2)).cuda()
    unrouted = _linear(torch.ones(1, 2)).cuda()
    specs = {fmt: _spec(fmt, lambda x: x, act_bits=None) for fmt in ('a', 'b')}
    reader = torch.cuda.default_stream()
    producer = torch.cuda.Stream()
    delta = torch.ones(1, 2, device='cuda')
    producer.wait_stream(reader)
    waits = []
    wait_event = torch.cuda.Stream.wait_event
    stack = torch.stack

    def record_wait(stream, event):
        waits.append(stream)
        return wait_event(stream, event)

    def check_wait(batch):
        assert waits == [producer, reader]
        return stack(batch)

    with _lease({'u': layer, 'unrouted': unrouted}, {'u': specs, 'unrouted': {'a': specs['a']}}) as lease:
        lease.begin_probe()
        layer(delta).sum().backward()
        lease.finish_observations()
        monkeypatch.setattr(torch.cuda.Stream, 'wait_event', record_wait)
        with torch.cuda.stream(producer):
            lease.project({('u', 'a'): delta})
            lease.project({('u', 'b'): delta * 2, ('unrouted', 'a'): delta})
        monkeypatch.setattr(torch, 'stack', check_wait)
        with torch.cuda.stream(reader):
            results = lease.finish_projections()
        assert [row['total'] for row in results.values()] == [2., 4., 0.]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stream ordering needs CUDA')
def test_observation_seal_waits_for_backward_stream(monkeypatch):
    layer = _linear(torch.ones(1, 2)).cuda()
    spec = _spec('a', lambda x: x, act_bits=None)
    delta = torch.ones(1, 2, device='cuda')
    reader = torch.cuda.default_stream()
    producer = torch.cuda.Stream()
    producer.wait_stream(reader)
    waits = []
    wait_event = torch.cuda.Stream.wait_event

    def record_wait(stream, event):
        waits.append(stream)
        return wait_event(stream, event)

    with _lease({'u': layer}, {'u': {'a': spec}}) as lease:
        lease.begin_probe()
        with torch.cuda.stream(producer):
            layer(delta).sum().backward()
        monkeypatch.setattr(torch.cuda.Stream, 'wait_event', record_wait)
        with torch.cuda.stream(reader):
            lease.finish_observations()
            assert waits == [reader]
            lease.project({('u', 'a'): delta})
            assert lease.finish_projections()[('u', 'a')]['total'] == 2.


@pytest.mark.skipif(not torch.cuda.is_available(), reason='stream ordering needs CUDA')
def test_diagnostics_wait_for_the_observation_seal(monkeypatch):
    layer = _linear(torch.ones(1, 2)).cuda()
    spec = _spec('a', lambda x: x, act_bits=None)
    delta = torch.ones(1, 2, device='cuda')
    producer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    producer.wait_stream(torch.cuda.default_stream())
    waits = []
    wait_event = torch.cuda.Stream.wait_event
    square = torch.Tensor.square

    def record_wait(stream, event):
        waits.append(stream)
        return wait_event(stream, event)

    def check_wait(operator):
        assert waits == [reader]
        return square(operator)

    with _lease({'u': layer}, {'u': {'a': spec}}) as lease:
        lease.begin_probe()
        with torch.cuda.stream(producer):
            layer(delta).sum().backward()
        lease.finish_observations()
        monkeypatch.setattr(torch.cuda.Stream, 'wait_event', record_wait)
        monkeypatch.setattr(torch.Tensor, 'square', check_wait)
        with torch.cuda.stream(reader):
            diagnostics = lease.operator_diagnostics(collect_col_energy=False)
        assert diagnostics['u']['g_trace'] == 2.


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='stream ordering needs CUDA'))])
def test_failed_observation_seal_releases_operators_with_retained_traceback(device):
    source = torch.ones(1, 2)
    layers = {name: _linear(source).to(device) for name in ('observed', 'changed')}
    spec = _spec('a', lambda x: x + 1)
    delta = source.to(device)
    with _lease(layers, {name: {'a': spec} for name in layers}) as lease:
        lease.begin_probe()
        if device == 'cuda':
            producer = torch.cuda.Stream()
            producer.wait_stream(torch.cuda.default_stream())
            with torch.cuda.stream(producer):
                layers['observed'](delta).sum().backward()
        else:
            layers['observed'](delta).sum().backward()
        owners = [weakref.ref(value) for value in lease._operators.values()]
        with torch.no_grad():
            layers['changed'].weight.add_(1)
        with pytest.raises(RuntimeError, match='source weight changed for changed') as error:
            lease.finish_observations()
        assert error.value.__traceback__ is not None
        assert len(owners) == 2 and all(ref() is None for ref in owners)


def test_unconsumed_backward_refuses_observation_seal_and_cleans_up():
    layer, _, specs, draws = _fixture(1)
    lease = _lease({'u': layer}, {'u': specs})
    with pytest.raises(RuntimeError, match='pending backward'):
        with lease:
            lease.begin_probe()
            output = layer(draws[0][0])
            lease.finish_observations()
    assert not layer._forward_hooks and lease.resident_statistics_bytes == 0
    with pytest.raises(RuntimeError, match='active'):
        output.sum().backward()


@pytest.mark.parametrize('when', ['before_forward', 'before_seal'])
def test_changed_source_weights_are_refused(when):
    layer, _, specs, draws = _fixture(1)
    with _lease({'u': layer}, {'u': specs}) as lease:
        lease.begin_probe()
        if when == 'before_seal':
            layer(draws[0][0]).backward(draws[0][1])
        with torch.no_grad():
            layer.weight.add_(1)
        with pytest.raises(RuntimeError, match='source.*changed'):
            if when == 'before_forward':
                layer(draws[0][0])
            else:
                lease.finish_observations()


def test_cancellation_preserves_three_signed_components_and_new_identity():
    weight, delta = torch.tensor([[0., -1.]]), torch.tensor([[1., 0.]])
    layer = _linear(weight)
    spec = _spec('cancel', lambda x: x + torch.tensor([0., 1.]))
    with _lease({'u': layer}, {'u': {'cancel': spec}}) as lease:
        lease.begin_probe()
        layer(torch.tensor([[1., 0.]])).sum().backward()
        lease.finish_observations()
        lease.project({('u', 'cancel'): delta})
        assert lease.finish_projections()[('u', 'cancel')] == {
            'weight': 1., 'activation': -1., 'mixed': 0., 'total': 0.}
        identity = lease.arithmetic_identity(torch.float32)
        assert identity != joint_aura.arithmetic_identity(torch.float32)
        assert identity['operator_accumulation'] == 'sum_fp32_matrices_in_backward_invocation_order'


def test_bad_candidate_quantum_is_atomic_and_never_retained(monkeypatch):
    layer, _, specs, draws = _fixture(1)
    with _lease({'u': layer}, {'u': specs}) as lease:
        lease.begin_probe()
        layer(draws[0][0]).backward(draws[0][1])
        lease.finish_observations()
        with pytest.raises(RuntimeError, match='shape'):
            lease.project({('u', 'q0'): torch.zeros(4, 3), ('u', 'identity'): torch.zeros(3, 4)})
        product_sum = lease._projection_product_sum
        failed_delta = torch.ones(4, 3)
        owners = []

        def fail_second_candidate(operator, delta):
            if delta is failed_delta:
                raise RuntimeError('projection backend failed')
            value = product_sum(operator, delta)
            owners.append(weakref.ref(value))
            return value

        with monkeypatch.context() as patch:
            patch.setattr(lease, '_projection_product_sum', fail_second_candidate)
            with pytest.raises(RuntimeError, match='backend failed') as error:
                lease.project({('u', 'q0'): torch.zeros(4, 3), ('u', 'identity'): failed_delta})
            assert error.value.__traceback__ is not None
            assert len(owners) == 2 and all(ref() is None for ref in owners)
        lease.project({('u', fmt): torch.zeros(4, 3) for fmt in specs})
        assert lease.finish_projections().keys() == {('u', fmt) for fmt in specs}


def test_distinct_dynamic_qdq_callables_are_charged_separately():
    layer = _linear(torch.ones(4, 3))
    def quantizer(offset):
        return lambda x: x + offset
    specs = {'a': _spec('a', quantizer(1)), 'b': _spec('b', quantizer(2))}
    # Both closures have the same named identity but different dynamic owners.
    with _lease({'u': layer}, {'u': specs}, budget=144) as lease:
        assert lease.statistics_capacity_bytes == 144
        lease.begin_probe()
        layer(torch.zeros(2, 3)).sum().backward()
        lease.finish_observations()
        lease.project({('u', fmt): torch.ones(4, 3) for fmt in specs})
        result = lease.finish_projections()
        assert result[('u', 'b')]['activation'] == 2 * result[('u', 'a')]['activation']


def test_invalid_qdq_leaves_no_matrix_owner_after_context_failure():
    layer = _linear(torch.ones(4, 3))
    spec = _spec('bad', lambda x: x.double())
    lease = _lease({'u': layer}, {'u': {'bad': spec}})
    with pytest.raises(RuntimeError, match='QDQ changed'):
        with lease:
            lease.begin_probe()
            layer(torch.ones(2, 3)).sum().backward()
    assert not layer._forward_hooks and lease.resident_statistics_bytes == 0
    with pytest.raises(RuntimeError, match='reenter'):
        lease.__enter__()


def test_second_backward_on_same_observation_refuses_double_counting():
    layer = _linear(torch.ones(4, 3))
    spec = _spec('id', lambda x: x, act_bits=None)
    with _lease({'u': layer}, {'u': {'id': spec}}) as lease:
        lease.begin_probe()
        output = layer(torch.ones(2, 3))
        output.sum().backward(retain_graph=True)
        with pytest.raises(RuntimeError, match='active observation'):
            output.sum().backward()


@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
@pytest.mark.parametrize('routed', [False, True])
def test_nonfinite_candidate_projection_cannot_publish_partial_quantum(bad, routed):
    layer, _, specs, draws = _fixture(1)
    with _lease({'u': layer}, {'u': specs}) as lease:
        lease.begin_probe()
        if routed:
            layer(draws[0][0]).backward(draws[0][1])
        lease.finish_observations()
        lease.project({('u', 'q0'): torch.zeros(4, 3), ('u', 'identity'): torch.full((4, 3), bad)})
        kind = 'signed projection' if routed else 'unrouted candidate'
        with pytest.raises(RuntimeError, match=rf"nonfinite {kind} for \('u', 'identity'\)"):
            lease.finish_projections()
        assert not lease._projection_scalars
        assert lease.resident_statistics_bytes == 0


def test_nonfinite_activation_projection_releases_operators():
    layer = _linear(torch.full((1, 2), float('inf')))
    with _lease({'u': layer}, {'u': {'q': _spec('q', lambda x: x + 1)}}) as lease:
        lease.begin_probe()
        layer(torch.ones(1, 2)).sum().backward()
        with pytest.raises(RuntimeError, match='nonfinite activation projection for u'):
            lease.finish_observations()
        assert not lease.modules and not layer._forward_hooks
        assert lease.resident_statistics_bytes == 0


def test_packed_source_slices_and_unrouted_experts_match_independent_outputs():
    from test_joint_aura_packed import _fixture as packed_fixture

    model, _, _, _, _, views = packed_fixture()
    layer = model.model.layers[0]
    selected = {member.qname: member for member in views
                if member.qname.startswith('model.layers.0.')}
    spec = _spec('synthetic', lambda x: torch.round(x * 8) / 8)
    specs = {name: {'synthetic': spec} for name in selected}
    source = {name: member.weight.detach().clone() for name, member in selected.items()}
    delta = {name: torch.full_like(weight, .03125) for name, weight in source.items()}
    layer.feed_forward.experts.captures = []
    expected = {name: {key: 0. for key in ('weight', 'activation', 'mixed', 'total')}
                for name in selected}
    with _lease(selected, specs) as lease:
        lease.begin_probe()
        x = torch.randn(1, 3, 16, requires_grad=True)
        layer(x).sum().backward()
        for expert, inputs, gate_up, hidden, down in layer.feed_forward.experts.captures:
            for role, value, gradient in [('w1', inputs, gate_up.grad[:, :16]),
                                          ('w3', inputs, gate_up.grad[:, 16:]),
                                          ('w2', hidden, down.grad)]:
                name = f'model.layers.0.feed_forward.experts.{expert}.{role}'
                terms = _oracle(source[name], delta[name], value,
                    spec.activation_quantize_dequantize(value), gradient)
                for key, number in terms.items():
                    expected[name][key] += number
        lease.finish_observations()
        assert lease.resident_statistics_bytes < lease.statistics_capacity_bytes
        for name in reversed(list(selected)):
            lease.project({(name, 'synthetic'): delta[name]})
        result = lease.finish_projections()
        for name, reference in expected.items():
            _assert_projection(result[(name, 'synthetic')], reference)
            if '.experts.2.' in name:
                assert result[(name, 'synthetic')] == {key: 0. for key in reference}


def test_candidate_budget_charges_full_storage_behind_small_views():
    layer, _, specs, _ = _fixture(1)
    with _lease({'u': layer}, {'u': specs}, candidate_budget=48) as lease:
        lease.begin_probe()
        lease.finish_observations()
        pool = torch.zeros(20, 4, 3)
        with pytest.raises(RuntimeError, match='candidate storage.*budget'):
            lease.project({('u', 'q0'): pool[0]})
        with pytest.raises(RuntimeError, match='candidate storage.*budget'):
            lease.project({('u', fmt): torch.zeros(4, 3) for fmt in specs})
        for fmt in specs:
            lease.project({('u', fmt): torch.zeros(4, 3)})
        lease.finish_projections()
        assert lease.telemetry['peak_candidate_storage_bytes'] == 48


@pytest.mark.skipif(not torch.cuda.is_available(), reason='native operator statistics needs CUDA')
@pytest.mark.parametrize('shape', [(2048, 4096), (4096, 2048)])
def test_native_glm_projection_shapes_match_independent_fp64_outputs(shape):
    # Synthetic dW and QDQ isolate contraction arithmetic at actual GLM expert
    # dimensions; they are not trained-model quality or format qualification.
    rows, columns = shape
    generator = torch.Generator().manual_seed(1907)
    weight = (torch.randn(shape, generator=generator) / columns**.5).to('cuda', torch.bfloat16)
    delta = torch.full(shape, .0009765625, device='cuda')
    module = torch.nn.Linear(columns, rows, bias=False, device='cuda', dtype=torch.bfloat16)
    with torch.no_grad():
        module.weight.copy_(weight)
    spec = _spec('synthetic', lambda x: torch.round(x * 8) / 8)
    expected = {key: 0. for key in ('weight', 'activation', 'mixed', 'total')}
    with _lease({'u': module}, {'u': {'synthetic': spec}},
                budget=rows * columns * 8, candidate_budget=rows * columns * 4) as lease:
        lease.begin_probe()
        for count in (1, 3):
            x = torch.randn(count, columns, generator=generator).to('cuda', torch.bfloat16)
            g = torch.randn(count, rows, generator=generator).to('cuda', torch.bfloat16)
            module(x).backward(g)
            terms = _oracle(weight, delta, x, spec.activation_quantize_dequantize(x), g)
            for key, value in terms.items():
                expected[key] += value
            module.zero_grad(set_to_none=True)
        lease.finish_observations()
        lease.project({('u', 'synthetic'): delta})
        actual = lease.finish_projections()[('u', 'synthetic')]
        _assert_projection(actual, expected)


def test_caught_backward_qdq_failure_poisoned_observation_cannot_be_retried():
    layer = _linear(torch.ones(4, 3))
    fail = True
    def qdq(x):
        if fail:
            raise RuntimeError('transient QDQ failure')
        return x + 1
    spec = _spec('transient', qdq)
    with _lease({'u': layer}, {'u': {'transient': spec}}) as lease:
        lease.begin_probe()
        output = layer(torch.ones(2, 3))
        with pytest.raises(RuntimeError, match='transient QDQ failure'):
            output.sum().backward(retain_graph=True)
        fail = False
        with pytest.raises(RuntimeError, match='active observation'):
            output.sum().backward()
        with pytest.raises(RuntimeError, match='not active'):
            lease.finish_observations()
        assert lease.resident_statistics_bytes == 0
        assert not layer._forward_hooks


@pytest.mark.parametrize('abort', [False, True])
def test_retained_output_does_not_retain_observer_input_after_consumption_or_abort(abort):
    observed = []
    def qdq(x):
        observed.append(weakref.ref(x))
        if abort:
            raise RuntimeError('abort observation')
        return x + 1
    layer = _linear(torch.ones(4, 3))
    spec = _spec('observed', qdq)
    with _lease({'u': layer}, {'u': {'observed': spec}}) as lease:
        lease.begin_probe()
        output = layer(torch.ones(2, 3))
        if abort:
            with pytest.raises(RuntimeError, match='abort observation'):
                output.sum().backward()
        else:
            output.sum().backward()
            lease.finish_observations()
        gc.collect()
        assert observed and observed[0]() is None
    assert output.shape == (2, 4)


class _CountingOperators(dict):
    """A lease's operator table that counts every walk over its held matrices."""

    walks = 0

    def values(self):
        type(self).walks += 1
        return super().values()

    def items(self):
        type(self).walks += 1
        return super().items()

    def __iter__(self):
        type(self).walks += 1
        return super().__iter__()


def test_accumulate_keeps_the_byte_count_without_walking_held_matrices():
    """PQ #1395: every observed invocation updates the peak telemetry.

    Summing every held matrix there made one hook O(held keys), and an MTP
    window holds hundreds (experts x projections x QDQ groups): 62% of the
    autograd thread's Python in the live GLM-5.3 M5 run. The count moves only
    on an insert, because ``add_`` never resizes a held matrix.
    """
    generator = torch.Generator().manual_seed(1393)
    qdq = lambda x: torch.round(x * 2) / 2
    layers = {f'u{i}': _linear(torch.randn(4, 3, generator=generator)) for i in range(16)}
    specs = {name: {'q': _spec('q', qdq), 'identity': _spec('identity', lambda x: x, act_bits=None)}
             for name in layers}
    draws = [(torch.randn(2, 3, generator=generator), torch.randn(2, 4, generator=generator))
             for _ in range(3)]
    with _lease(layers, specs) as lease:
        lease.begin_probe()
        lease._operators = _CountingOperators(lease._operators)
        _CountingOperators.walks = 0
        for x, g in draws:
            for layer in layers.values():
                layer(x).backward(g)
        assert _CountingOperators.walks == 0, 'an accumulate walked the held matrices'
        held = sum(value.numel() * value.element_size()
                   for value in dict.values(lease._operators))
        # One GW and one GA plane per Linear: 2 x 4 x 3 FP32 each.
        assert held == 16 * 2 * 4 * 3 * 4
        assert lease.resident_statistics_bytes == held
        # Inserts only ever grow the table, so the peak is the final count.
        assert lease.telemetry['peak_statistics_bytes'] == held
        lease.finish_observations()
        lease.project({(name, fmt): torch.zeros(4, 3) for name in layers for fmt in specs[name]})
        lease.finish_projections()
        assert lease.resident_statistics_bytes == 0
        assert lease.telemetry['peak_statistics_bytes'] == held


def test_a_failed_observation_zeroes_the_byte_count():
    layer, _, specs, draws = _fixture(1)
    lease = _lease({'u': layer}, {'u': specs})
    with lease:
        lease.begin_probe()
        x, g = draws[0]
        layer(x).backward(g)
        assert lease.resident_statistics_bytes == 96
        lease._fail_observation()
        assert lease.resident_statistics_bytes == 0 and not lease._operators


@pytest.mark.parametrize("deferred", [False, True])
def test_frozen_lookup_branches_price_every_projection(deferred):
    # Inputs depend only on token IDs. The loss also depends on a separate residual.
    names = ("ple.key_proj", "ple.value_proj")
    layers = {name: _linear(torch.tensor([[2., 3.]])).requires_grad_(False) for name in names}
    spec = _spec("q", lambda x: x + 1)
    specs = {name: {"q": spec} for name in names}
    deltas = {(name, "q"): torch.ones(1, 2) for name in names}
    lease = (_lease(layers, specs) if deferred else
             joint_aura.SignedJointProjectionLease(layers, specs, deltas))
    ids = torch.tensor([1])
    rows = torch.tensor([[0., 0.], [4., 5.]])[ids]
    residual = torch.tensor([1.], requires_grad=True)
    with lease:
        lease.begin_probe()
        (residual + layers[names[0]](rows) + 2 * layers[names[1]](rows)).sum().backward()
        if deferred:
            lease.finish_observations()
            lease.project(deltas)
            result = lease.finish_projections()
        else:
            result = lease.finish_probe()
    assert result == {(name, "q"): dict(weight=9 * g, activation=5 * g, mixed=2 * g, total=16 * g)
                      for name, g in zip(names, (1., 2.))}
    assert all(layer.weight.grad is None for layer in layers.values())


# Diagnostics reduce complete signed FP32 operators, without leaf gradients.
def test_diagnostics_match_complete_operator_and_do_not_own_it():
    layer, weight, specs, draws = _fixture(2)
    layer.weight.requires_grad_(False)
    expected = torch.zeros_like(weight)
    with _lease({'u': layer}, {'u': specs}) as lease:
        lease.begin_probe()
        for x, g in draws:
            layer(x.detach().requires_grad_(True)).backward(g)
            expected.add_(g.T @ x)
        assert layer.weight.grad is None
        lease.finish_observations()
        refs = [weakref.ref(tensor) for tensor in lease._operators.values()]
        result = lease.operator_diagnostics(collect_col_energy=True)
        assert result['u']['g_trace'] == float(expected.square().sum())
        torch.testing.assert_close(result['u']['col_energy'], expected.square().sum(0), rtol=0, atol=0)
        assert result['u']['col_energy'].device.type == 'cpu'
        assert result['u']['col_energy'].untyped_storage().nbytes() == 3 * 4
        assert not result['u']['col_energy'].requires_grad
        lease.project({('u', fmt): torch.zeros_like(weight) for fmt in specs})
        lease.finish_projections()
        assert all(ref() is None for ref in refs)
        assert result['u']['col_energy'].shape == (3,)


def test_cancelling_invocations_are_summed_before_diagnostic_square():
    layer, _, specs, draws = _fixture(1)
    x, g = draws[0]
    with _lease({'u': layer}, {'u': specs}) as lease:
        lease.begin_probe()
        layer(x).backward(g)
        layer(x).backward(-g)
        lease.finish_observations()
        result = lease.operator_diagnostics(collect_col_energy=True)['u']
        assert result['g_trace'] == 0
        assert torch.equal(result['col_energy'], torch.zeros(3))


def test_unrouted_diagnostics_are_explicit_zero_and_columns_are_optional():
    layer, _, specs, _ = _fixture(1)
    with _lease({'u': layer}, {'u': specs}) as lease:
        with pytest.raises(RuntimeError, match='ready'):
            lease.operator_diagnostics(collect_col_energy=False)
        lease.begin_probe()
        lease.finish_observations()
        assert lease.operator_diagnostics(collect_col_energy=False) == {
            'u': {'g_trace': 0.0, 'observed_tokens': 0, 'observed_calls': 0}}
        result = lease.operator_diagnostics(collect_col_energy=True)
        assert torch.equal(result['u']['col_energy'], torch.zeros(3))
    with pytest.raises(RuntimeError, match='ready'):
        lease.operator_diagnostics(collect_col_energy=False)


def test_nonfinite_operator_and_invalid_request_refuse():
    layer, _, specs, draws = _fixture(1)
    with _lease({'u': layer}, {'u': specs}) as lease:
        lease.begin_probe()
        layer(draws[0][0]).backward(draws[0][1])
        lease.finish_observations()
        with pytest.raises(ValueError, match='boolean'):
            lease.operator_diagnostics(collect_col_energy=1)
        lease._operators['u', None].fill_(float('inf'))
        with pytest.raises(RuntimeError, match='nonfinite'):
            lease.operator_diagnostics(collect_col_energy=True)
