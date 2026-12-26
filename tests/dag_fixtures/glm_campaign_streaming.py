"""Extracted fixtures from tests/test_glm_campaign_streaming.py (auto-split to avoid test-to-test imports)."""

import pytest
import torch
from tests.dag_fixtures.glm5_next_streamed_forward_parity import _build_tiny_model


def write_original_layout_checkpoint(model, source):
    model.save_pretrained(source, state_dict={}, save_original_format=False)
    # Exercise the same unpacked/legacy-name checkpoint bridge as the real
    # source, including expert fusion, KDA convolution and mHC renames.
    from safetensors.torch import save_file
    tensors = {}
    for name, value in model.state_dict().items():
        if name.endswith('.mlp.experts.gate_up_proj'):
            prefix = name.removesuffix('gate_up_proj')
            for expert, slab in enumerate(value):
                gate, up = slab.chunk(2, dim=0)
                tensors[f'{prefix}{expert}.gate_proj.weight'] = gate.clone().contiguous()
                tensors[f'{prefix}{expert}.up_proj.weight'] = up.clone().contiguous()
        elif name.endswith('.mlp.experts.down_proj'):
            prefix = name.removesuffix('down_proj')
            for expert, slab in enumerate(value):
                tensors[f'{prefix}{expert}.down_proj.weight'] = slab.clone().contiguous()
        elif name.endswith('.self_attn.conv1d.weight'):
            prefix = name.removesuffix('conv1d.weight')
            for label, slab in zip(('q', 'k', 'v'), value.chunk(3, dim=0)):
                tensors[f'{prefix}{label}_conv1d.weight'] = slab.clone().contiguous()
        else:
            key = name.replace('.self_attn.forget_gate.', '.self_attn.')
            key = key.replace('.attn_hc.', '.hc_attn_').replace('.ffn_hc.', '.hc_ffn_')
            tensors[key] = value.clone().contiguous()
    save_file(tensors, str(source/'model.safetensors'))


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    directory = tmp_path_factory.mktemp("glm-source")
    with torch.random.fork_rng(devices=[]):
        write_original_layout_checkpoint(_build_tiny_model(), directory)
    return directory
