"""Explicit streaming attention selection survives both HF construction routes."""
import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

import prismaquant.streaming_model as streaming
from prismaquant import streaming_skeleton
from typing import get_type_hints
from prismaquant import streaming_model


@pytest.mark.parametrize('resolved_class', [False, True])
@pytest.mark.parametrize('backend', [None, 'eager'])
def test_streaming_skeleton_preserves_requested_or_default_backend(tmp_path, monkeypatch, resolved_class, backend):
    config = Qwen2Config(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
        architectures=['Qwen2ForCausalLM'])
    source, stage = tmp_path / 'source', tmp_path / 'stage'
    config.save_pretrained(source)
    stage.mkdir()
    monkeypatch.setenv('PRISMAQUANT_TMPDIR', str(stage))
    expected = (AutoModelForCausalLM.from_config(config).config._attn_implementation
                if backend is None else backend)
    if resolved_class:
        monkeypatch.setattr(streaming_skeleton, '_skeleton_config_and_class',
            lambda cfg, **kwargs: (cfg, Qwen2ForCausalLM))
    class BuiltSkeleton(Exception):
        pass
    def stop_after_build(model):
        raise BuiltSkeleton(model.config._attn_implementation)
    monkeypatch.setattr(streaming, '_get_layer_list', stop_after_build)
    kwargs = {} if backend is None else {'attn_implementation': backend}
    with pytest.raises(BuiltSkeleton) as observed:
        streaming._build_streaming_context(str(source), device=torch.device('cpu'),
            dtype=torch.bfloat16, offload_folder=str(tmp_path / 'offload'), layers_per_shard=1, **kwargs)
    assert observed.value.args[0] == expected


# Moved from test_streaming_model_annotations (PQ #6031).
# Private streaming helper annotations resolve in their declaring module.
@pytest.mark.parametrize("name,parameter", [
    ("_init_rotary_inplace", "base_model"),
])
def test_streaming_module_annotation_resolves(name, parameter):
    hints = get_type_hints(getattr(streaming_model, name))
    assert hints[parameter] is torch.nn.Module
