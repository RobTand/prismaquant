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


def encode(root, monkeypatch, kind, weight, scale, block=(128, 128), order=None):
    routed = kind == "expert"
    name = STACK + ".0.gate_proj" if routed else "model.layers.0.qkv_proj"
    key, module = name + ".weight", STACK if routed else name
    rows, cols = weight.shape
    config = dict(model_type="toy", quantization_config=dict(quant_method="fp8", weight_block_size=list(block)))
    if order:
        config["quantization_config"]["cast_multiply_order"] = order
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
@pytest.mark.parametrize("order,first", [(None, 1.1328125), ("bf16_before_multiply", 1.125)])
def test_fp8_teacher_matches_wire(tmp_path, monkeypatch, kind, order, first):
    codes = torch.randn(160, 160, generator=torch.Generator().manual_seed(6259))
    codes[0, 0] = 1.125
    codes = codes.to(torch.float8_e4m3fn)
    scales = torch.tensor([[1.0038, 2.0], [0.5, 4.0]])
    catalog, name, key, config, files = encode(tmp_path, monkeypatch, kind, codes, scales, order=order)
    scale_map = layer_streaming._build_fp8_scale_inv_map(str(tmp_path), raw_weight_map=files, config=config)
    teacher = layer_streaming._read_layer_to_device(
        "model.layers.0.", {key: str(tmp_path / files[key])}, {key: key}, torch.bfloat16,
        torch.device("cpu"), fp8_scale_inv_map=scale_map)[key]
    assert teacher[0, 0] == first
    assert torch.equal(teacher[128:, 128:], codes[128:, 128:].bfloat16() * 4)
    renders, _ = wire.scored_wires({name: teacher}, [FMT], tmp_path, catalog, {name: key}, {})
    assert renders[name, FMT].shape == teacher.shape
    roles = wire.wire_roles(catalog[FMT][name])
    expected = teacher.split([64, 96]) if kind == "fused" else [teacher]
    assert [r["identity"]["source"] for r in roles] == [tensor_identity(w) for w in expected]
    for role in roles:
        assert role["native_fp8"] == dict(weight=tensor_identity(codes), scale=tensor_identity(scales),
                                          scale_key=key + "_scale_inv", block=[128, 128],
                                          scale_direction="multiply", cast_multiply_order=order or "f32_before_cast")
    teacher[-1, -1] += 1
    with pytest.raises(ValueError, match="wire differs from native source"):
        wire.scored_wires({name: teacher}, [FMT], tmp_path, catalog, {name: key}, {})


@pytest.mark.parametrize("scale, error", [
    (None, "missing checkpoint tensor .*weight_scale_inv"),
    ([[1.0, 2.0]], "weight_scale_inv.*expected"),
    ([[1.0], [float("nan")]], "weight_scale_inv.*finite"),
    ([[float("inf")], [1.0]], "weight_scale_inv.*finite"),
])
def test_invalid_scale_refuses_before_publication(tmp_path, monkeypatch, scale, error):
    codes = torch.ones(160, 32).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match=error):
        encode(tmp_path, monkeypatch, "expert", codes, None if scale is None else torch.tensor(scale))
    assert not list(tmp_path.glob("*.tessera"))


def test_physical_sources_with_equal_bf16_values_keep_distinct_keys(tmp_path, monkeypatch):
    codes = torch.randn(32, 32, generator=torch.Generator().manual_seed(6259)).to(torch.float8_e4m3fn)

    def record(weight, scale=None, block=(128, 128)):
        catalog, name, *_ = encode(tmp_path, monkeypatch, "dense", weight, scale, block)
        return catalog[FMT][name]

    decoded = codes.bfloat16() * 2
    original = record(decoded)
    assert "native_fp8" not in original
    assert original["identity"]["source"] == tensor_identity(decoded)
    for dtype in (torch.float16, torch.float32):
        plain = record(decoded.to(dtype))
        assert "native_fp8" not in plain
        assert plain["identity"]["source"] == tensor_identity(decoded.to(dtype))
        assert plain["blob_sha256"] == original["blob_sha256"]
    keys = {original["weight_wire_key"]}
    for scale, block in [(2.0, 128), (2.002, 128), (2.0, 32)]:
        native = record(codes, torch.tensor([[scale]]), (block, block))
        assert native["identity"] == original["identity"]
        assert native["blob_sha256"] == original["blob_sha256"]
        assert native["weight_wire_key"] not in keys
        keys.add(native["weight_wire_key"])


def test_full_blocks_with_scales_in_the_weight_shard(tmp_path):
    key = STACK + ".1.down_proj.weight"
    tensors = {key: torch.full((128, 256), 1.125).to(torch.float8_e4m3fn),
               key + "_scale_inv": torch.tensor([[1.0038, 2.]])}
    save_file(tensors, tmp_path / "model.safetensors")
    config = dict(quantization_config=dict(weight_block_size=[128, 128]))
    with wire._wire_sources(tmp_path, (config, dict.fromkeys(tensors, "model.safetensors")), "cpu") as (read, _):
        weight, _ = read(key)
    assert weight.dtype == torch.bfloat16
    assert torch.all(weight[:, :128] == 1.1328125)
    assert torch.all(weight[:, 128:] == 2.25)


@pytest.mark.parametrize("packed_dtype", [torch.int8, torch.uint8])
def test_wire_and_teacher_load_mixed_planes(tmp_path, packed_dtype):
    expert, dense = STACK + ".2.up_proj", "model.layers.0.dense"
    key, other = expert + ".weight", dense + ".weight"
    config = dict(text_config=dict(quantization_config=dict(expert_dtype="fp4", weight_block_size=[32, 32])))
    weights = {key: torch.full((2, 16), 0xD1, dtype=torch.uint8).view(packed_dtype),
               other: torch.full((33, 64), 1.5).to(torch.float8_e4m3fn)}
    scales = {expert + ".scale": torch.tensor([[126], [128]], dtype=torch.uint8).view(torch.float8_e8m0fnu),
              dense + ".scale": torch.tensor([[127, 129], [128, 126]], dtype=torch.uint8).view(torch.float8_e8m0fnu)}
    save_file(weights, tmp_path / "w.safetensors")
    save_file(scales, tmp_path / "s.safetensors")
    files = dict.fromkeys(weights, "w.safetensors") | dict.fromkeys(scales, "s.safetensors")
    mapping = layer_streaming._build_fp8_scale_inv_map(str(tmp_path), raw_weight_map=files, config=config)
    teacher = layer_streaming._read_layer_to_device(
        "model.layers.0.", dict.fromkeys(weights, str(tmp_path / "w.safetensors")), {k: k for k in weights},
        torch.bfloat16, torch.device("cpu"), fp8_scale_inv_map=mapping)
    with wire._wire_sources(tmp_path, (config, files), "cpu") as (read, shape):
        assert tuple(shape(key)) == (2, 32)
        packed, receipt = read(key)
        assert receipt["native_mxfp4"]["scale"] == tensor_identity(scales[expert + ".scale"])
        assert torch.equal(packed, torch.tensor([[0.25, -1.5], [1., -6.]]).repeat(1, 16))
        full, _ = read(other)
        assert torch.equal(full[:32], torch.tensor([1.5, 6.]).repeat_interleave(32).repeat(32, 1))
        assert torch.equal(full[32], torch.tensor([3., 0.75]).repeat_interleave(32))
        assert torch.equal(teacher[key], packed) and torch.equal(teacher[other], full)


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8])
def test_wire_refuses_unpaired_integer(tmp_path, dtype):
    key = STACK + ".0.up_proj.weight"
    save_file({key: torch.ones(2, 16, dtype=dtype)}, tmp_path / "w.safetensors")
    with wire._wire_sources(tmp_path, ({}, {key: "w.safetensors"}), "cpu") as (read, _):
        with pytest.raises(ValueError, match="missing checkpoint tensor"):
            read(key)
