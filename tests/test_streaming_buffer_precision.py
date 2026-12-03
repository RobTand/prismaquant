"""Checkpoint buffers retain their declared precision across source loads."""
from concurrent.futures import ThreadPoolExecutor
import json

import pytest
import torch
from torch import nn
from safetensors.torch import save_file

from prismaquant.layer_streaming import (
    LayerCache, _build_install_resolver, _materialize,
)
from prismaquant.streaming_model import StreamingContext


@pytest.fixture(scope='module')
def routing_checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp('routing-source') / 'source.safetensors'
    save_file({'layers.0.proj.weight': torch.eye(2),
               'layers.0.routing_bias': torch.tensor([0., 1 / 512], dtype=torch.float32),
               'layers.0.route_count': torch.tensor([2], dtype=torch.int64)}, str(path))
    return str(path)


def _source(path):
    model, layer = nn.Module(), nn.Module()
    layer.proj = nn.Linear(2, 2, bias=False, device='meta')
    layer.register_buffer('routing_bias', torch.empty(2, dtype=torch.float32, device='meta'))
    layer.register_buffer('route_count', torch.empty(1, dtype=torch.int64, device='meta'))
    model.layers = nn.ModuleList([layer])
    keys = {name: name for name in model.state_dict()}
    return model, dict.fromkeys(keys, path), keys


def _assert_routing_precision(model):
    layer = model.layers[0]
    assert layer.proj.weight.dtype == torch.bfloat16
    assert layer.routing_bias.dtype == torch.float32
    assert layer.route_count.dtype == torch.int64
    # All these values are exactly representable in BF16. Narrowing the
    # BUFFER still changes arithmetic: the BF16 sum rounds away the bias.
    scores = torch.tensor([[0.5, 0.5]], dtype=torch.bfloat16)
    corrected = scores + layer.routing_bias
    assert corrected[0, 1] > corrected[0, 0]
    assert corrected.argmax(-1).item() == 1


def test_resident_materialization_preserves_declared_buffer_precision(routing_checkpoint):
    model, shards, keys = _source(routing_checkpoint)
    assert _materialize(model, ['layers.0.'], shards, keys, torch.device('cpu'), torch.bfloat16) == 3
    _assert_routing_precision(model)


@pytest.mark.parametrize('prefetch', [False, True])
def test_streaming_cache_preserves_declared_buffer_precision(tmp_path, prefetch, routing_checkpoint):
    model, shards, keys = _source(routing_checkpoint)
    pool = ThreadPoolExecutor(max_workers=1)
    context = StreamingContext(model=model, base_model=model, layers=model.layers,
        layers_prefix='layers.', num_layers=1,
        install_resolvers=[_build_install_resolver(model, 'layers.0')],
        weight_shard=shards, weight_ckpt=keys,
        layer_cache=LayerCache(max_bytes=1024), prefetch_pool=pool,
        device=torch.device('cpu'), dtype=torch.bfloat16, offload_folder=str(tmp_path))
    try:
        if prefetch:
            context.schedule_prefetch(0)
        context.install(0, require_prefetched=prefetch)
        _assert_routing_precision(model)
        context.unload(0)
        context.install(0, require_prefetched=True)
        _assert_routing_precision(model)
    finally:
        context.shutdown()


@pytest.fixture(scope='module')
def strict_checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp('strict-source')
    save_file({f'layers.0.{name}.weight': torch.full((1, 1), 1.003, dtype=torch.float32)
               for name in ('strict', 'ordinary')}, str(root / 'model.safetensors'))
    (root / 'config.json').write_text(json.dumps(dict(model_type='llama',
        hidden_size=1, num_hidden_layers=1, num_attention_heads=1,
        num_key_value_heads=1, intermediate_size=1, vocab_size=8)))
    return root


@pytest.mark.parametrize('mode', ['resident', 'cold', 'prefetch', 'selected'])
def test_checkpoint_strict_fp32_parameters_keep_source_bytes(tmp_path, mode, monkeypatch, strict_checkpoint):
    from transformers import PreTrainedModel

    class PolicyModel(nn.Module):
        _get_dtype_plan = PreTrainedModel._get_dtype_plan
        _keep_in_fp32_modules = ['ordinary']
        _keep_in_fp32_modules_strict = ['strict']

    model = PolicyModel()
    layer = nn.Module()
    # This value loses bits in BF16, so an upcast after loading cannot pass.
    value = torch.tensor([[1.003]], dtype=torch.float32)
    layer.strict = nn.Linear(1, 1, bias=False, device='meta')
    layer.ordinary = nn.Linear(1, 1, bias=False, device='meta')
    model.layers = nn.ModuleList([layer])
    keys = {name: name for name in model.state_dict()}
    shards = dict.fromkeys(keys, str(strict_checkpoint / 'model.safetensors'))

    def check():
        assert layer.strict.weight.dtype == torch.float32
        assert torch.equal(layer.strict.weight, value)
        # HF's non-strict declaration applies only to FP16, not BF16.
        assert layer.ordinary.weight.dtype == torch.bfloat16

    if mode == 'resident':
        _materialize(model, ['layers.0.'], shards, keys, torch.device('cpu'), torch.bfloat16)
        check()
        return
    context = StreamingContext(model=model, base_model=model, layers=model.layers,
        layers_prefix='layers.', num_layers=1,
        install_resolvers=[_build_install_resolver(model, 'layers.0')],
        weight_shard=shards, weight_ckpt=keys,
        layer_cache=LayerCache(max_bytes=1024, max_entries=2), prefetch_pool=ThreadPoolExecutor(max_workers=1),
        device=torch.device('cpu'), dtype=torch.bfloat16, offload_folder=str(tmp_path))
    try:
        if mode == 'selected':
            from prismaquant import autoscale, model_profiles, streaming_skeleton
            from prismaquant.cost_streaming import StreamedCausalLM
            from prismaquant.model_profiles import DefaultProfile
            profile = DefaultProfile()
            monkeypatch.setattr(profile, 'body_layer_prefix', lambda: 'layers')
            monkeypatch.setattr(model_profiles, 'detect_profile', lambda _: profile)
            monkeypatch.setattr(streaming_skeleton, '_resolve_declared_model_cls', lambda *_: PolicyModel)
            shapes = {'layers.0.strict': [1, 1], 'layers.0.ordinary': [1, 1]}
            plan = autoscale.selected_anchor_resources(strict_checkpoint, unit_shapes=shapes,
                counts=dict.fromkeys(shapes, 1), max_act_rows=1, cache_slots=2,
                prefetch_workers=1, headroom_gb=0)
            assert plan['selected_source_weight_bytes'] == 6
            runner = StreamedCausalLM(context, profile, prefetch_lookahead=1,
                                     require_prefetched_residency=True)
            weights, receipt = runner.snapshot_selected_weights(
                ['layers.0.strict', 'layers.0.ordinary'],
                max_resident_bytes=plan['selected_source_weight_bytes'])
            assert receipt['resident_bytes'] == 6
            assert weights['layers.0.strict'].dtype == torch.float32
            assert torch.equal(weights['layers.0.strict'], value)
            assert weights['layers.0.ordinary'].dtype == torch.bfloat16
            assert all(parameter.is_meta for parameter in layer.parameters())
            return
        if mode == 'prefetch':
            context.schedule_prefetch(0)
        context.install(0, require_prefetched=mode == 'prefetch')
        check()
        context.unload(0)
        context.install(0, require_prefetched=True)
        check()
    finally:
        context.shutdown()
