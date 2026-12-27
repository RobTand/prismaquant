"""Check native source identity through the teacher, the wire producer and Stage 1."""
import pytest
import torch
from safetensors.torch import save_file

from prismaquant import layer_streaming, pact_campaign_wire as wire

FMT = "PQ_BF16_R1024"
STACK = "model.layers.0.mlp.experts"


def test_full_blocks_with_scales_in_the_weight_shard(tmp_path):
    key = STACK + ".1.down_proj.weight"
    tensors = {key: torch.full((128, 256), 1.125).to(torch.float8_e4m3fn),
               key + "_scale_inv": torch.tensor([[1.0038, 2.]])}
    save_file(tensors, tmp_path / "model.safetensors")
    config = dict(quantization_config=dict(quant_method="fp8", weight_block_size=[128, 128]))
    mapping = dict.fromkeys(tensors, "model.safetensors")
    scales = layer_streaming._build_fp8_scale_inv_map(str(tmp_path), raw_weight_map=mapping, config=config)
    weight = layer_streaming._read_layer_to_device(
        "model.layers.0.", {key: str(tmp_path / mapping[key])}, {key: key}, torch.bfloat16,
        torch.device("cpu"), fp8_scale_inv_map=scales)[key]
    assert weight.dtype == torch.bfloat16
    assert torch.all(weight[:, :128] == 1.1328125)
    assert torch.all(weight[:, 128:] == 2.25)

    renders, cells = wire.scored_wires({key: weight}, ["BF16"], tmp_path, {}, {}, {})
    assert torch.equal(renders[key, "BF16"], weight)
    assert cells[key]["BF16"] == {"shape": [128, 256], "render": "stock_quantizer"}


def test_stage_one_rejects_an_offline_price_without_a_pqx_wire(tmp_path):
    with pytest.raises(ValueError, match="requires PQX formats"):
        wire.scored_wires({}, [FMT], tmp_path, {}, {}, {})
