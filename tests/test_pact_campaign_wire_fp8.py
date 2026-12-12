"""Check native source identity through the teacher, the wire producer and Stage 1."""
import pytest
import torch
from safetensors.torch import save_file
from tessera.export import ActivationSource
from tessera.export_serving import MOE_SOURCE_UNPACKED, partition_members
from tessera.tensor_digest import tensor_identity

from prismaquant import layer_streaming, pact_campaign_wire as wire

FMT = "TESSERA_BF16_K1_R1024"
STACK = "model.layers.0.mlp.experts"


def encode(root, monkeypatch, kind, weight, scale, block=(128, 128)):
    routed = kind == "expert"
    name = STACK + ".0.gate_proj" if routed else "model.layers.0.qkv_proj"
    key, module = name + ".weight", STACK if routed else name
    rows, cols = weight.shape
    config = dict(model_type="toy", quantization_config=dict(quant_method="fp8", weight_block_size=list(block)))
    files = {key: "weight.safetensors"}
    save_file({key: weight}, root / files[key])
    if scale is not None:
        files[key + "_scale_inv"] = "scale.safetensors"
        save_file({key + "_scale_inv": scale}, root / "scale.safetensors")
    unit = dict(tensor=key, source_tensor=key, source_layout=MOE_SOURCE_UNPACKED,
                expert=0, projection="gate_proj", group="w13", rows=rows, cols=cols, source_slice=None)
    plan = dict(model=str(root), tensor_parallel=1, format_entries={}, source_keys={name: key},
                producer_modules={module: module}, runtime_modules={module: module},
                stacks={STACK: {}} if routed else {}, expert_units={name: unit} if routed else {})
    sizes = [64, rows - 64] if kind == "fused" else [rows]
    monkeypatch.setattr(wire, "_dense_partitions", lambda config, owner, runtime, shape, **kw:
                        partition_members(owner, [key], shape, sizes))
    activation = ActivationSource({name: torch.eye(cols)}, dict(text_sha256="a"*64, fit_tokens=1, fit_ids_sha256="b"*64))
    catalog = wire._encode_module(plan, {}, root, root, "cpu", module, [name], [FMT], activation, (config, files))
    return catalog, name, key, config, files


@pytest.mark.parametrize("kind", ["dense", "expert", "fused"])
def test_fp8_teacher_matches_wire(tmp_path, monkeypatch, kind):
    codes = torch.randn(160, 160, generator=torch.Generator().manual_seed(6259))
    codes[0, 0] = 1.125
    codes = codes.to(torch.float8_e4m3fn)
    scales = torch.tensor([[1.0038, 2.0], [0.5, 4.0]])
    catalog, name, key, config, files = encode(tmp_path, monkeypatch, kind, codes, scales)
    scale_map = layer_streaming._build_fp8_scale_inv_map(str(tmp_path), raw_weight_map=files, config=config)
    teacher = layer_streaming._read_layer_to_device(
        "model.layers.0.", {key: str(tmp_path / files[key])}, {key: key}, torch.bfloat16,
        torch.device("cpu"), fp8_scale_inv_map=scale_map)[key]
    assert teacher[0, 0] == 1.125  # BF16 rounds the scale before the product.
    assert torch.equal(teacher[128:, 128:], codes[128:, 128:].bfloat16() * 4)
    renders, _ = wire.scored_wires({name: teacher}, [FMT], tmp_path, catalog, {name: key}, {})
    assert renders[name, FMT].shape == teacher.shape
    roles = wire.wire_roles(catalog[FMT][name])
    expected = teacher.split([64, 96]) if kind == "fused" else [teacher]
    assert [r["identity"]["source"] for r in roles] == [tensor_identity(w) for w in expected]
    teacher[-1, -1] += 1
    with pytest.raises(ValueError, match="wire differs from native source"):
        wire.scored_wires({name: teacher}, [FMT], tmp_path, catalog, {name: key}, {})
