"""CPU only, fake encoder, one core and 1 GiB. Paired FP4 and FP8 planes reach the EXL3 encoder only as
authenticated BF16 matrices whose source id binds both planes, the decode rule, the Hessian and the cache key."""
from types import SimpleNamespace

import pytest
import torch

from prismaquant import exl3_cache, exl3_encode, memory_management, source_read_plan
from prismaquant.exl3_spec import MUL1_MULTIPLIER
from prismaquant.fp8_block_decode import (AuthenticatedSourceWeight, SharedSourceIdentity, authenticate_source_map,
                                          authenticate_source_weight, combine_source_ids, dequant_fp8_block_weight)
from prismaquant.mxfp4_widen import dequantize_mxfp4_source
from prismaquant.tensor_digests import tensor_sha256

FP4 = dict(quantization_config=dict(expert_dtype="fp4", scale_fmt="ue8m0", weight_block_size=[32, 32]))
W1, W3 = "layers.0.ffn.experts.0.w1.weight", "layers.0.ffn.experts.0.w3.weight"
DENSE = "layers.0.attn.wq_a.weight"
CPU = ["cpu"]
MARKER = torch.tensor(MUL1_MULTIPLIER - (1 << 32), dtype=torch.int32)


@pytest.fixture(autouse=True)
def one_cpu(monkeypatch):
    monkeypatch.setattr(memory_management, "capability", lambda device: SimpleNamespace(unified=False))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class FakeQuantize:
    """Deterministic stand-in for the exllamav3 quantizer. It records the dense weights it receives."""
    NO_SWAP = False

    def __init__(self):
        self.calls = []

    def finalize_capture_H(self, h_data, args, verbose=False):
        if not h_data.get("finalized"):
            h_data.update(finalized=True, q_fallback=False, L=h_data["H"].clone(), su=torch.ones(len(h_data["H"]), 1))

    def quantize_exl3_batch(self, weights, h_datas, args_list, kind="batch"):
        self.calls.append((kind, [w.clone() for w in weights]))
        for h_data, args in zip(h_datas, args_list):
            self.finalize_capture_H(h_data, args)
        return [(0.25, dict(suh=torch.ones(k, dtype=torch.half), svh=torch.ones(n, dtype=torch.half), mul1=MARKER,
                            trellis=torch.zeros(k // 16, n // 16, 16 * args["K"], dtype=torch.int16)))
                for (k, n), args in zip((w.shape for w in weights), args_list)]

    def quantize_exl3(self, weight, h_data, args, return_weight_q):
        return None, *self.quantize_exl3_batch([weight], [h_data], [args], kind="one")[0]


def hessian(n, seed=0):
    x = torch.randn(4 * n, n, generator=torch.Generator().manual_seed(seed))
    return dict(H=x.T @ x, count=4 * n, finalized=False)


def scale_of(key):
    return key.removesuffix("weight") + "scale"


def exponents(rows, cols, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(118, 130, (rows, cols), generator=gen, dtype=torch.uint8).view(torch.float8_e8m0fnu)


def mxfp4(seed=0, rows=128, cols=128, dtype=torch.int8):
    gen = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 256, (rows, cols // 2), generator=gen, dtype=torch.uint8).view(dtype)
    return codes, exponents(rows, cols // 32, seed + 1)


def fp8(seed=0, rows=128, cols=128):
    codes = torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed)).mul(8).to(torch.float8_e4m3fn)
    return codes, exponents(-(-rows // 32), -(-cols // 32), seed + 1)


def auth(key, weight, scale=None, config=FP4):
    return authenticate_source_weight(key, weight, scale, scale_key=None if scale is None else scale_of(key),
                                      config=config, digest=tensor_sha256)


def cache_key(source_id, encoded):
    return exl3_cache.CacheKey(unit="layers.0.ffn.experts.0.w1", rate=3, codebook="mul1", source_id=source_id,
                               cal_id="cal", exl3_version="1.7.4", sigma_reg=0.025, seed=0, out_scales_mode="auto",
                               precision=encoded.precision)


def first_byte(tensor, value=None):
    """Copy ``tensor`` with its first byte set to ``value``, or with its lowest bit flipped."""
    raw = tensor.view(torch.uint8).clone()
    raw.view(-1)[0] = raw.view(-1)[0] ^ 1 if value is None else value
    return raw.view(tensor.dtype)


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8])
def test_paired_mxfp4_decodes_exactly_and_binds_encode_and_cache(tmp_path, dtype):
    codes, scale = mxfp4(dtype=dtype)
    src = auth(W1, codes, scale)
    expected = dequantize_mxfp4_source(codes, scale, dtype=torch.bfloat16)
    assert src.weight.dtype == torch.bfloat16 and src.logical_shape == src.descriptor.logical_shape == (128, 128)
    assert torch.equal(src.weight.view(torch.int16), expected.view(torch.int16))
    assert (src.key, src.scale_key, src.authenticated) == (W1, scale_of(W1), True)
    backend = FakeQuantize()
    one = exl3_encode.encode_linear(src, hessian(128), 3, CPU, backend=backend)
    assert torch.equal(backend.calls[0][1][0], expected.float().t()) and one.source_id == src.source_id
    cache = exl3_cache.Exl3Cache(tmp_path)
    pin = cache.put_encoded(cache_key(src.source_id, one), one)
    assert cache.get(cache_key(src.source_id, one)) == pin


@pytest.mark.parametrize("rows, cols", [(128, 128), (100, 72)])
def test_paired_block_fp8_decodes_exactly_and_binds_the_cache(tmp_path, rows, cols):
    codes, scale = fp8(rows=rows, cols=cols)
    src = auth(DENSE, codes, scale)
    expected = dequant_fp8_block_weight(codes, scale, (32, 32))
    assert src.descriptor.block_shape == (32, 32)
    assert torch.equal(src.weight.view(torch.int16), expected.view(torch.int16))
    encoded = exl3_encode.encode_linear(src, hessian(cols), 3, CPU, backend=FakeQuantize())
    assert encoded.source_id == src.source_id
    assert exl3_cache.Exl3Cache(tmp_path).put_encoded(cache_key(src.source_id, encoded), encoded)


def test_scale_bit_flip_changes_the_id_and_invalidates_cache_and_hessian(tmp_path):
    codes, scale = mxfp4()
    src, mutated = auth(W1, codes, scale), auth(W1, codes, first_byte(scale))
    assert len({src.source_id, mutated.source_id, auth(W1, first_byte(codes), scale).source_id}) == 3
    assert auth(W1, codes, scale).source_id == src.source_id
    assert auth(W1, codes, scale, dict(FP4, cast_multiply_order="bf16_before_multiply")).source_id != src.source_id
    backend, h_data, cache = FakeQuantize(), hessian(128), exl3_cache.Exl3Cache(tmp_path)
    old = exl3_encode.encode_linear(src, h_data, 3, CPU, allow_mutate_h=True, backend=backend)
    assert h_data[exl3_encode.SOURCE_KEY] == src.source_id and h_data[exl3_encode.FACTOR_KEY][-1] == old.precision
    cache.put_encoded(cache_key(src.source_id, old), old)
    new = exl3_encode.encode_linear(mutated, hessian(128), 3, CPU, backend=backend)
    assert cache.get(cache_key(mutated.source_id, new)) is None
    with pytest.raises(ValueError, match="source_id"):
        cache.put_encoded(cache_key(src.source_id, old), new)
    with pytest.raises(ValueError, match="Hessian source"):
        exl3_encode.encode_linear(mutated, h_data, 4, CPU, allow_mutate_h=True, backend=backend)
    with pytest.raises(ValueError, match="Hessian source"):
        exl3_encode.encode_linear(mutated.weight, h_data, 4, CPU, allow_mutate_h=True, backend=backend)
    with pytest.raises(ValueError, match="differs from the authenticated"):
        exl3_encode.encode_linear(src, hessian(128), 3, CPU, source_id=mutated.source_id, backend=backend)


def test_shared_hessian_sibling_pair_keeps_unit_ids():
    w1, (c3, s3) = auth(W1, *mxfp4(0)), mxfp4(5)
    w3, w3_mut = auth(W3, c3, s3), auth(W3, c3, first_byte(s3))
    shared = combine_source_ids(w1.source_id, w3.source_id, digest=tensor_sha256)
    assert shared == combine_source_ids(w3.source_id, w1.source_id, digest=tensor_sha256)
    for bad in ((w1.source_id,), (w1.source_id, w1.source_id), (w1.source_id, "")):
        with pytest.raises(ValueError, match="distinct"):
            combine_source_ids(*bad, digest=tensor_sha256)
    h_data, backend = hessian(128), FakeQuantize()
    pair = [dict(weight=w, H_data=h_data, rate=3, devices=CPU, hessian_source_id=shared) for w in (w1, w3)]
    results = exl3_encode.encode_linear_batch(pair, backend=backend)
    assert [r.source_id for r in results] == [w1.source_id, w3.source_id] and backend.calls[0][0] == "batch"
    for change in (dict(hessian_source_id=w1.source_id), dict(hessian_source_id=None),
                   dict(hessian_source_id=shared.source_id)):
        with pytest.raises(ValueError, match="hessian_source_id"):
            exl3_encode.encode_linear_batch([pair[0], dict(pair[1], **change)], backend=backend)
    reused = exl3_encode.encode_linear_batch([dict(p, allow_mutate_h=True) for p in pair], backend=backend)
    assert h_data[exl3_encode.SOURCE_KEY] == shared.source_id
    assert [r.source_id for r in reused] == [w1.source_id, w3.source_id]
    with pytest.raises(ValueError, match="Hessian source"):
        exl3_encode.encode_linear(w1, h_data, 4, CPU, allow_mutate_h=True, backend=backend)
    with pytest.raises(ValueError, match="does not contain"):
        exl3_encode.encode_linear(w3_mut, h_data, 4, CPU, allow_mutate_h=True, hessian_source_id=shared, backend=backend)
    with pytest.raises(ValueError, match="does not contain"):
        exl3_encode.encode_linear_batch([dict(pair[0], allow_mutate_h=True),
                                         dict(pair[1], weight=w3_mut, allow_mutate_h=True)], backend=backend)
    for forged in (shared.source_id, SharedSourceIdentity(shared.source_id, frozenset({w1.source_id, w3_mut.source_id})),
                   SimpleNamespace(source_id=shared.source_id, member_ids=frozenset({w1.source_id, w3_mut.source_id}))):
        with pytest.raises(ValueError, match="hessian_source_id"):
            exl3_encode.encode_linear(w3_mut, h_data, 4, CPU, allow_mutate_h=True, hessian_source_id=forged,
                                      backend=backend)
    rebound = combine_source_ids(w1.source_id, w3_mut.source_id, digest=tensor_sha256)
    with pytest.raises(ValueError, match="Hessian source"):
        exl3_encode.encode_linear(w3_mut, h_data, 4, CPU, allow_mutate_h=True, hessian_source_id=rebound, backend=backend)


def test_authentication_refuses_unpaired_corrupt_or_unattested_planes(monkeypatch):
    codes, scale = mxfp4()
    fcodes, fscale = fp8()
    tcodes, tscale = fp8(rows=128, cols=64)
    backend = FakeQuantize()
    for dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.int8, torch.uint8):
        with pytest.raises(ValueError, match="Decode FP8 and packed sources"):
            exl3_encode.encode_linear(torch.ones(128, 128).to(dtype), hessian(128), 3, CPU, backend=backend)
    assert not backend.calls
    refusals = [
        (dict(tensors={DENSE: fcodes}), "missing checkpoint tensor"),
        (dict(tensors={W1: codes}), "missing checkpoint tensor"),
        (dict(tensors={DENSE: fcodes, scale_of(DENSE): fscale, "x.scale": fscale}), "orphan"),
        (dict(tensors={"b.weight": torch.ones(128, 128, dtype=torch.bfloat16), "b.scale": fscale}), "orphan"),
        (dict(tensors={DENSE: tcodes, scale_of(DENSE): tscale.view(torch.uint8).t().contiguous()}), "transposed"),
        (dict(tensors={DENSE: fcodes, scale_of(DENSE): first_byte(fscale, 0xFF)}), "finite and nonzero"),
        (dict(tensors={DENSE: first_byte(fcodes, 0x7F), scale_of(DENSE): fscale}), "finite"),
        (dict(tensors={DENSE: fcodes, scale_of(DENSE): torch.full((4, 4), 254, dtype=torch.uint8)}), "finite"),
        (dict(tensors={DENSE: fcodes, scale_of(DENSE): torch.zeros(4, 4)},
              config=dict(FP4, scale_direction="divide")), "finite and nonzero"),
        (dict(tensors={W1: codes, scale_of(W1): scale}, config=dict(FP4, scale_fmt="nvfp4")), "E8M0"),
        (dict(tensors={DENSE: fcodes, scale_of(DENSE): fscale}, config=dict(FP4, scale_direction="up")), "arithmetic"),
        (dict(tensors={"v.weight": torch.ones(128, dtype=torch.bfloat16)}), "matrix"),
        (dict(tensors={"n.weight": torch.full((4, 4), float("nan"), dtype=torch.bfloat16)}), "finite"),
    ]
    for kwargs, match in refusals:
        with pytest.raises(ValueError, match=match):
            authenticate_source_map(**(dict(config=FP4, digest=tensor_sha256) | kwargs))
    with pytest.raises(ValueError, match="together"):
        authenticate_source_weight(DENSE, fcodes, fscale, digest=tensor_sha256, config=FP4)
    with pytest.raises(ValueError, match="scale key must differ"):
        authenticate_source_weight(DENSE, fcodes, fscale, scale_key=DENSE, digest=tensor_sha256, config=FP4)
    with pytest.raises(ValueError, match="scale plane"):
        authenticate_source_map({DENSE: fcodes, scale_of(DENSE): torch.ones(4, 4)}, config=FP4,
                                selected_keys=[scale_of(DENSE)], digest=tensor_sha256)
    with pytest.raises(ValueError, match="SHA-256"):
        authenticate_source_weight(DENSE, fcodes, fscale, scale_key=scale_of(DENSE), config=FP4, digest=lambda t: "x")
    genuine = auth(W1, codes, scale)
    spoof = SimpleNamespace(authenticated=True, weight=torch.zeros(128, 128, dtype=torch.bfloat16),
                            source_id=genuine.source_id, logical_shape=(128, 128))
    unsealed = AuthenticatedSourceWeight(torch.zeros(128, 128, dtype=torch.bfloat16), genuine.source_id,
                                         genuine.descriptor)
    for bad_src in (spoof, unsealed):
        with pytest.raises(ValueError, match="authenticated source"):
            exl3_encode.encode_linear(bad_src, hessian(128), 3, CPU, backend=backend)
    genuine.weight[0, 0] = 0.0 if genuine.weight[0, 0] != 0.0 else 1.0
    with pytest.raises(ValueError, match="modified after authentication"):
        exl3_encode.encode_linear(genuine, hessian(128), 3, CPU, backend=backend)
    assert not backend.calls
    pair = source_read_plan.source_scale_key
    monkeypatch.setattr(source_read_plan, "source_scale_key",
                        lambda key, inv: pair(DENSE if key == "layers.0.attn.wo_a.weight" else key, inv))
    with pytest.raises(ValueError, match="reused source scales"):
        authenticate_source_map({DENSE: fcodes, scale_of(DENSE): fscale, "layers.0.attn.wo_a.weight": fcodes},
                                config=FP4, digest=tensor_sha256)
    h_data = dict(hessian(128), finalized=True, q_fallback=False, L=torch.eye(128), su=torch.ones(128, 1))
    h_data[exl3_encode.FACTOR_KEY] = (0.025, None, False, exl3_encode.precision_mode())
    with pytest.raises(ValueError, match="missing verified _pq_exl3_source_id"):
        exl3_encode.encode_linear(auth(W1, codes, scale), h_data, 3, CPU, allow_mutate_h=True, backend=FakeQuantize())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_unscaled_sources_encode_exactly_as_raw_tensors(dtype):
    weight = torch.randn(96, 128, generator=torch.Generator().manual_seed(9)).to(dtype)
    src = auth(DENSE, weight)
    assert src.weight is weight and src.scale_key is None and src.descriptor.weight_dtype in ("BF16", "F16")
    backend = FakeQuantize()
    raw, auth_out = (exl3_encode.encode_linear(w, hessian(128, 1), 3, CPU, backend=backend) for w in (weight, src))
    assert raw.source_id is None and auth_out.source_id == src.source_id
    assert torch.equal(backend.calls[0][1][0], backend.calls[1][1][0]) and raw.tensors.keys() == auth_out.tensors.keys()
    assert all(torch.equal(raw.tensors[k], auth_out.tensors[k]) for k in raw.tensors)
    col = torch.randn(1, 4, generator=torch.Generator().manual_seed(3), dtype=torch.bfloat16).t()
    assert col.stride(-1) == 4 and auth("col.weight", col).logical_shape == (4, 1)
