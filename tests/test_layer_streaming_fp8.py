"""FP8 block-dequant robustness (numerical audit 2026-07-02, §3.7).

a) A transposed `(in_blocks, out_blocks)` scale grid is numel-compatible
   with the dequant reshape and previously mis-scaled every block
   silently — it must now raise.
b) The dequant block size must come from the checkpoint-declared
   `quantization_config.weight_block_size` (previously hardcoded 128x128
   while the config value was checked for presence but never read), and
   missing/null declarations on fp8 checkpoints must hard-fail.
c) A float8 source tensor with no entry in the scale map must fail fast
   instead of silently casting raw codes to bf16 (the historical ±448
   range bug), with PRISMAQUANT_ALLOW_UNSCALED_FP8=1 as the explicit
   escape.
"""
import errno
import json
import os
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save, save_file

from prismaquant.layer_streaming import (
    Fp8ScaleInvMap,
    _apply_fp8_dequant_inplace,
    _apply_source_scale_values,
    _build_fp8_scale_inv_map,
    _dequant_fp8_block_weight,
    _read_layer_to_device,
    layer_read_threads,
    load_authenticated_source_weight,
)

CPU = torch.device("cpu")
FP8_NAME = "model.layers.0.mlp.down_proj"


def _fp8_codes(rows, columns):
    generator = torch.Generator().manual_seed(0)
    return torch.randn(rows, columns, generator=generator).to(torch.float8_e4m3fn)


def _fp8_shard(weight, scale_inv):
    return save({FP8_NAME + ".weight": weight, FP8_NAME + ".weight_scale_inv": scale_inv})


@pytest.fixture(scope="module")
def fp8_shard():
    return _fp8_shard(_fp8_codes(128, 128), torch.ones(1, 1))


def _write_fp8_checkpoint(tmp_path, shard, *, block_size):
    cfg = {"model_type": "toy", "architectures": ["ToyForCausalLM"]}
    if block_size != "omit-config-key":
        cfg["quantization_config"] = {
            "quant_method": "fp8",
            "weight_block_size": block_size,
        }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "model.safetensors").write_bytes(shard)


# ---------------------------------------------------------------------------
# a) transposed scale grid raises
# ---------------------------------------------------------------------------

def test_dequant_fp8_block_weight_rejects_transposed_scale():
    w = _fp8_codes(128, 256).to(torch.bfloat16)
    good = torch.ones(1, 2)   # (out_blocks, in_blocks)
    bad = torch.ones(2, 1)    # transposed — numel-compatible

    _dequant_fp8_block_weight(w, good)  # sanity: correct grid passes
    with pytest.raises(ValueError, match="transposed"):
        _dequant_fp8_block_weight(w, bad)


def test_dequant_fp8_block_weight_rejects_scalar_scale():
    w = _fp8_codes(128, 128).to(torch.bfloat16)
    with pytest.raises(ValueError, match="expected"):
        _dequant_fp8_block_weight(w, torch.tensor(2.0))


def test_apply_fp8_dequant_inplace_rejects_transposed_scale(tmp_path):
    w = _fp8_codes(128, 256)
    _write_fp8_checkpoint(tmp_path, _fp8_shard(w, torch.ones(2, 1)), block_size=[128, 128])
    fp8_map = _build_fp8_scale_inv_map(str(tmp_path))
    out = {FP8_NAME + ".weight": w.to(torch.bfloat16)}
    with pytest.raises(ValueError, match="transposed"):
        _apply_fp8_dequant_inplace(out, fp8_map, CPU)


# ---------------------------------------------------------------------------
# b) declared weight_block_size is read and used
# ---------------------------------------------------------------------------

def test_declared_block_size_64_dequants_correctly(tmp_path):
    out_dim, in_dim, blk = 128, 192, 64
    codes = _fp8_codes(out_dim, in_dim)
    # Power-of-two scales make the bf16 multiply exact vs the fp32
    # reference expansion.
    scale = torch.tensor(
        [[0.5, 2.0, 4.0], [1.0, 8.0, 0.25]], dtype=torch.float32)
    assert scale.shape == (out_dim // blk, in_dim // blk)
    _write_fp8_checkpoint(tmp_path, _fp8_shard(codes, scale), block_size=[64, 64])

    fp8_map = _build_fp8_scale_inv_map(str(tmp_path))
    assert fp8_map.block == (64, 64)
    key = FP8_NAME + ".weight"
    assert key in fp8_map

    shard = str(tmp_path / "model.safetensors")
    tensors = _read_layer_to_device(
        "model.layers.0.",
        {key: shard},
        {key: key},
        torch.bfloat16,
        CPU,
        fp8_scale_inv_map=fp8_map,
    )
    got = tensors[key]
    assert got.dtype == torch.bfloat16

    expanded = scale.repeat_interleave(blk, dim=0).repeat_interleave(
        blk, dim=1)
    ref = codes.to(torch.float32) * expanded
    torch.testing.assert_close(got.to(torch.float32), ref, rtol=0.0, atol=0.0)

    # A 128x128 assumption on this checkpoint would have produced a
    # (1, 2)-grid expectation; the declared-block map must instead
    # validate against the real (2, 3) grid — proven by the exact match
    # above and by the transposed test rejecting wrong grids.


def test_fp8_checkpoint_without_declared_block_size_fails(tmp_path, fp8_shard):
    _write_fp8_checkpoint(tmp_path, fp8_shard, block_size="omit-config-key")
    with pytest.raises(RuntimeError, match="weight_block_size"):
        _build_fp8_scale_inv_map(str(tmp_path))


def test_fp8_checkpoint_with_null_block_size_fails(tmp_path, fp8_shard):
    # Real case: Mistral-Medium-3.5 ships quant_method=fp8 with
    # weight_block_size: null and scalar per-tensor scales.
    _write_fp8_checkpoint(tmp_path, fp8_shard, block_size=None)
    with pytest.raises(RuntimeError, match="weight_block_size"):
        _build_fp8_scale_inv_map(str(tmp_path))


def test_fp8_checkpoint_with_malformed_block_size_fails(tmp_path, fp8_shard):
    _write_fp8_checkpoint(tmp_path, fp8_shard, block_size=[128, 128, 128])
    with pytest.raises(RuntimeError, match="unsupported"):
        _build_fp8_scale_inv_map(str(tmp_path))


def test_bf16_checkpoint_yields_empty_map_without_config_demands(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "toy"}))
    generator = torch.Generator().manual_seed(0)
    save_file(
        {"model.layers.0.proj.weight": torch.randn(8, 8, dtype=torch.bfloat16, generator=generator)},
        str(tmp_path / "model.safetensors"),
    )
    fp8_map = _build_fp8_scale_inv_map(str(tmp_path))
    assert fp8_map == {}
    assert fp8_map.block is None


# ---------------------------------------------------------------------------
# c) unmapped float8 tensors fail fast
# ---------------------------------------------------------------------------

def _unmapped_fp8_dir(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "toy"}))
    key = "model.layers.0.proj.weight"
    save_file(
        {key: _fp8_codes(8, 8)},
        str(tmp_path / "model.safetensors"),
    )
    return key, str(tmp_path / "model.safetensors")


def test_unmapped_fp8_tensor_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("PRISMAQUANT_ALLOW_UNSCALED_FP8", raising=False)
    key, shard = _unmapped_fp8_dir(tmp_path)
    with pytest.raises(RuntimeError, match="fp8_scale_inv_map"):
        _read_layer_to_device(
            "model.layers.0.", {key: shard}, {key: key},
            torch.bfloat16, CPU, fp8_scale_inv_map=None,
        )
    # Same guard with an EMPTY map (fp8-native checkpoint whose scale
    # scan found nothing).
    with pytest.raises(RuntimeError, match="scale"):
        _read_layer_to_device(
            "model.layers.0.", {key: shard}, {key: key},
            torch.bfloat16, CPU, fp8_scale_inv_map=Fp8ScaleInvMap(),
        )


def test_unmapped_fp8_tensor_escape_env_allows_raw_cast(tmp_path, monkeypatch):
    monkeypatch.setenv("PRISMAQUANT_ALLOW_UNSCALED_FP8", "1")
    key, shard = _unmapped_fp8_dir(tmp_path)
    tensors = _read_layer_to_device(
        "model.layers.0.", {key: shard}, {key: key},
        torch.bfloat16, CPU, fp8_scale_inv_map=None,
    )
    assert tensors[key].dtype == torch.bfloat16


def test_mapped_fp8_tensor_passes_the_guard(tmp_path, monkeypatch, fp8_shard):
    monkeypatch.delenv("PRISMAQUANT_ALLOW_UNSCALED_FP8", raising=False)
    _write_fp8_checkpoint(tmp_path, fp8_shard, block_size=[128, 128])
    fp8_map = _build_fp8_scale_inv_map(str(tmp_path))
    key = FP8_NAME + ".weight"
    shard = str(tmp_path / "model.safetensors")
    tensors = _read_layer_to_device(
        "model.layers.0.", {key: shard}, {key: key},
        torch.bfloat16, CPU, fp8_scale_inv_map=fp8_map,
    )
    assert tensors[key].dtype == torch.bfloat16


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('path_kind', ['batched-fp8', 'fallback-fp8', 'mxfp4'])
def test_dequant_copy_policy_preserves_disabled_and_original_arithmetic(
        tmp_path, enabled, path_kind):
    """CPU policy/arithmetic control; no CUDA or original-provider acceptance."""
    if path_kind == 'mxfp4':
        weight = torch.full((4, 128), 0x22, dtype=torch.int8)
        scales = torch.full((4, 8), 127, dtype=torch.uint8)
        block = (1, 1)
        declared = frozenset({'weight'})
        expected = torch.ones((4, 256), dtype=torch.bfloat16)
    else:
        block = (3, 3) if path_kind == 'fallback-fp8' else (1, 1)
        shape = (10, 22) if path_kind == 'fallback-fp8' else (4, 8)
        weight = torch.ones(shape, dtype=torch.bfloat16)
        scales = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        declared = frozenset()
        expected = scales.repeat_interleave(block[0], 0).repeat_interleave(block[1], 1)
        expected = expected[:shape[0], :shape[1]].to(torch.bfloat16)
    shard = tmp_path / 'scale.safetensors'
    save_file({'scale': scales}, str(shard))
    mapping = Fp8ScaleInvMap({'weight': (str(shard), 'scale')},
                            block=block, mxfp4_names=declared)
    calls = []
    retained = []

    class Copies:
        def retain(self, tensor):
            retained.append(tensor)

        def copy(self, tensor, **kwargs):
            calls.append(dict(kwargs))
            assert kwargs['non_blocking'] is enabled
            return tensor.to(device=CPU, **kwargs)

    copies = Copies()
    copies.enabled = enabled
    out = {'weight': weight}
    assert _apply_source_scale_values(out, mapping, CPU,
                                      source_authentication=None, copies=copies) == 1
    assert len(calls) == (1 if path_kind == 'fallback-fp8' else 2)
    assert retained and out['weight'].dtype == torch.bfloat16
    assert torch.equal(out['weight'], expected)


# ---------------------------------------------------------------------------
# d) the batched block decode runs in chunks, in place (FABLE-2 S4, T12)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("order", ["f32_before_cast", "bf16_before_multiply"])
@pytest.mark.parametrize("count", [1, 5, 6, 7])
def test_chunked_in_place_block_decode_is_bit_exact_and_bounds_each_launch(tmp_path, monkeypatch, count, order):
    """The old path stacked a whole shape bucket and multiplied it out of place: 5 B per element at its peak."""
    from prismaquant import layer_streaming as LS

    monkeypatch.setattr(LS, "_DECODE_CHUNK", 3)
    generator = torch.Generator().manual_seed(count)
    block, shapes = (4, 8), {"wide": (8, 32), "tall": (16, 8)}
    weights, scales = {}, {}
    for kind, (rows, cols) in shapes.items():
        for i in range(count):
            # Every finite FP8 code and both zeros, at scales that round in bf16.
            codes = torch.randint(0, 256, (rows, cols), generator=generator, dtype=torch.uint8)
            weights[f"{kind}{i}"] = codes.view(torch.float8_e4m3fn)
            scales[f"{kind}{i}"] = torch.rand(rows // block[0], cols // block[1], generator=generator) * 3 + 1e-3
    shard = tmp_path / "scale.safetensors"
    save_file(scales, str(shard))
    mapping = Fp8ScaleInvMap({name: (str(shard), name) for name in weights}, block=block,
                             config=dict(weight_block_size=block, cast_multiply_order=order))
    # Retain the original whole-bucket tile oracle, including its BF16 NaN words.
    # A contiguous elementwise product can canonicalize NaNs differently.
    dtype = torch.float32 if order == "f32_before_cast" else torch.bfloat16
    expected = {}
    for kind, (rows, cols) in shapes.items():
        names = [name for name in weights if name.startswith(kind)]
        codes = torch.stack([weights[n] for n in names]).to(dtype)
        factors = torch.stack([scales[n] for n in names]).to(dtype)
        product = codes.view(count, rows // 4, 4, cols // 8, 8) * factors[:, :, None, :, None]
        expected.update(zip(names, product.reshape_as(codes).bfloat16()))
    stacked, originals = [], {n: w.clone() for n, w in weights.items()}

    class Copies:
        enabled = False

        def retain(self, tensor):
            pass

        def copy(self, tensor, **kwargs):
            stacked.append(tensor.shape[0])
            return tensor.to(device=CPU, **kwargs)

    out = dict(weights)
    assert _apply_source_scale_values(out, mapping, CPU, source_authentication=None, copies=Copies()) == 2 * count
    for name, value in expected.items():
        assert out[name].dtype == torch.bfloat16 and out[name].shape == value.shape
        # Bit for bit, with NaN payloads and signed zeros: compare the stored words.
        assert torch.equal(out[name].view(torch.int16), value.view(torch.int16)), name
        expanded = scales[name].to(dtype).repeat_interleave(4, 0).repeat_interleave(8, 1)
        direct = (weights[name].to(dtype) * expanded).bfloat16()
        torch.testing.assert_close(out[name], direct, rtol=0, atol=0, equal_nan=True)
        assert torch.equal(originals[name].view(torch.uint8), weights[name].view(torch.uint8))  # inputs untouched
    chunks = -(-count // 3)
    assert len(stacked) == 2 * 2 * chunks and max(stacked) == min(count, 3)  # a weight and a scale stack per chunk


@pytest.mark.parametrize("mask, expected", [(set(range(6)), 3), ({0}, 1), (set(), 1)])
def test_layer_read_threads_follow_the_cpu_affinity_not_the_host_core_count(monkeypatch, mask, expected):
    monkeypatch.delenv("PRISMAQUANT_LAYER_READ_THREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: mask, raising=False)
    assert layer_read_threads() == expected


@pytest.mark.parametrize("failure", [None, OSError(errno.ENOSYS, "unavailable"), AttributeError])
@pytest.mark.parametrize("cpus, expected", [(6, 3), (128, 8), (None, 1)])
def test_layer_read_threads_when_affinity_is_unavailable(monkeypatch, failure, cpus, expected):
    monkeypatch.delenv("PRISMAQUANT_LAYER_READ_THREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    if failure is None:
        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    else:
        monkeypatch.setattr(os, "sched_getaffinity", Mock(side_effect=failure), raising=False)
    assert layer_read_threads() == expected


def test_declared_layouts_and_file_backed_table(tmp_path):
    from prismaquant.source_read_plan import declared_fp4_expert_dtype, source_descriptor

    expert, weight = "layers.0.ffn.experts.2.w1.weight", "a.weight"
    cfg = dict(quantization_config=dict(expert_dtype="fp4", weight_block_size=[32, 32]))
    header = {expert: dict(dtype="I8", shape=[33, 32]), "layers.0.ffn.experts.2.w1.scale": dict(dtype="F8_E8M0", shape=[33, 2]),
              weight: dict(dtype="F8_E4M3", shape=[33, 64]), "a.scale": dict(dtype="F8_E8M0", shape=[2, 2]),
              "b.weight": dict(dtype="BF16", shape=[3, 9])}
    for config in (cfg, {"text_config": cfg}):
        assert declared_fp4_expert_dtype(str(tmp_path), config=config)
        desc = source_descriptor(expert, header, config)
        assert (desc.physical_shape, desc.logical_shape, desc.block_shape) == ((33, 32), (33, 64), (1, 32))
        assert (desc.nibble_order, desc.packing_axis, desc.scale_dtype) == ("low_first", -1, "F8_E8M0")
        dense = source_descriptor(weight, header, config)
        assert (dense.block_shape, dense.scale_key, dense.scale_direction) == ((32, 32), "a.scale", "multiply")
    plain = source_descriptor("b.weight", header, cfg)
    assert plain.logical_shape == (3, 9) and plain.block_shape is plain.scale_key is None
    header["a.scale"]["shape"] = [33, 2]
    assert source_descriptor(weight, header, dict(weight_block_size=[1, 32])).block_shape == (1, 32)
    table = source_descriptor(weight, header, cfg, quantizable=False)
    assert not table.quantizable and table.block_shape == (1, 32)
    header["a.weight_scale_inv"] = dict(dtype="F32", shape=[1, 1])
    with pytest.raises(ValueError, match="ambiguous"):
        source_descriptor(weight, header, cfg)
    del header["a.scale"]
    desc = source_descriptor(weight, header, dict(weight_block_size=[128, 128]))
    assert (desc.scale_key, desc.scale_dtype, desc.cast_multiply_order) == ("a.weight_scale_inv", "F32", "f32_before_cast")


def test_fp8_cast_order_and_exponent_rails_preserve_inputs():
    codes = torch.full((32, 64), 1.125).to(torch.float8_e4m3fn)
    scales = torch.tensor([[1.0038, 2.]])
    raw = codes.view(torch.uint8).clone(), scales.clone()
    first = _dequant_fp8_block_weight(codes, scales, (32, 32))
    legacy = _dequant_fp8_block_weight(codes, scales, (32, 32), cast_multiply_order="bf16_before_multiply")
    assert first[:, :32].eq(1.1328125).all() and legacy[:, :32].eq(1.125).all()
    assert torch.equal(codes.view(torch.uint8), raw[0]) and torch.equal(scales, raw[1])
    exponents = torch.tensor([[0, 255]], dtype=torch.uint8)
    for plane in (exponents, exponents.view(torch.float8_e8m0fnu)):
        result = _dequant_fp8_block_weight(codes, plane, (32, 32))
        assert result[:, :32].float().eq(1.125 * 2.**-127).all() and result[:, 32:].isnan().all()
    assert exponents.tolist() == [[0, 255]]
    with pytest.raises(ValueError, match="cast_multiply_order"):
        _dequant_fp8_block_weight(codes, scales, (32, 32), cast_multiply_order="guess")



def test_authenticated_checkpoint_sources_match_the_streaming_decode(tmp_path):
    """Paired MXFP4 and partial-block FP8 planes decode to the same BF16 words as the streaming teacher."""
    from types import SimpleNamespace
    from prismaquant.digests import bytes_sha256hex

    gen = torch.Generator().manual_seed(4)
    expert, dense, plain = (f"model.layers.0.{n}.weight" for n in ("mlp.experts.0.w1", "attn.o_proj", "attn.q_proj"))
    tensors = {expert: torch.randint(-128, 128, (64, 64), generator=gen, dtype=torch.int8),
               dense: torch.randn(80, 72, generator=gen).mul(8).to(torch.float8_e4m3fn),
               plain: torch.randn(16, 32, generator=gen).bfloat16()}
    scales = {name.removesuffix("weight") + "scale": torch.randint(118, 130, shape, generator=gen, dtype=torch.uint8)
              .view(torch.float8_e8m0fnu) for name, shape in ((expert, (64, 4)), (dense, (3, 3)))}
    shard = str(tmp_path / "model.safetensors")
    save_file(tensors | scales, shard)
    mapping = Fp8ScaleInvMap({name: (shard, name.removesuffix("weight") + "scale") for name in (expert, dense)},
                             block=(32, 32), mxfp4_names=frozenset({expert}),
                             config=dict(quantization_config=dict(expert_dtype="fp4", weight_block_size=[32, 32])))
    teacher = {name: tensors[name] for name in (expert, dense)}
    copies = SimpleNamespace(enabled=False, retain=lambda tensor: None, copy=lambda tensor, **kwargs: tensor)
    assert _apply_source_scale_values(teacher, mapping, CPU, source_authentication=None, copies=copies) == 2
    digest = lambda tensor: bytes_sha256hex(tensor.contiguous().view(torch.uint8).numpy().tobytes())  # noqa: E731
    for name, expected in (teacher | {plain: tensors[plain]}).items():
        source = load_authenticated_source_weight(shard, name, scale_map=mapping, digest=digest)
        assert source.weight.dtype == torch.bfloat16 and source.logical_shape == tuple(expected.shape)
        assert torch.equal(source.weight.view(torch.int16), expected.view(torch.int16)), name


def test_load_authenticated_source_weight_honours_mxfp4_names_and_device_admission(tmp_path, monkeypatch):
    """Explicit ``mxfp4_names`` match the teacher, and qualified original owners refuse CUDA before any read."""
    from types import SimpleNamespace
    from prismaquant import layer_streaming
    from prismaquant.digests import bytes_sha256hex

    gen = torch.Generator().manual_seed(7)
    packed_key, scale_key = "p.weight", "p.scale"
    codes = torch.randint(-128, 128, (64, 64), generator=gen, dtype=torch.int8)
    scale = torch.randint(118, 130, (64, 4), generator=gen, dtype=torch.uint8)
    shard = str(tmp_path / "explicit.safetensors")
    save_file({packed_key: codes, scale_key: scale}, shard)
    mapping = Fp8ScaleInvMap({packed_key: (shard, scale_key)}, block=(1, 32), mxfp4_names=frozenset({packed_key}))
    teacher = {packed_key: codes}
    copies = SimpleNamespace(enabled=False, retain=lambda tensor: None, copy=lambda tensor, **kwargs: tensor)
    assert _apply_source_scale_values(teacher, mapping, CPU, source_authentication=None, copies=copies) == 1
    digest = lambda tensor: bytes_sha256hex(tensor.contiguous().view(torch.uint8).numpy().tobytes())  # noqa: E731
    src = load_authenticated_source_weight(shard, packed_key, scale_map=mapping, digest=digest)
    assert src.logical_shape == (64, 128) and torch.equal(src.weight.view(torch.int16), teacher[packed_key].view(torch.int16))
    opens = []
    monkeypatch.setattr(layer_streaming, "_source_safe_open", lambda *a, **kw: opens.append((a, kw)))
    owner = SimpleNamespace(
        is_qualified_original_material=True,
        require_material_device=lambda dev: (_ for _ in ()).throw(RuntimeError(f"refused {dev}")),
    )
    with pytest.raises(RuntimeError, match="refused cuda"):
        load_authenticated_source_weight(shard, packed_key, scale_map=mapping, digest=digest,
                                         device="cuda", source_authentication=owner)
    assert opens == []
