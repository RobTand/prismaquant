"""ATGQ1 encode adapter, pool keys and Stage 1 wire reads (T-ENC-1).

The backend is a stand-in with the frozen ``pqx_ext.encode`` ABI: its search returns the windows of a seeded random
stream (a consistent ring at every rate) and its packer is an independent port of the reference bit writer. The adapter's
tile order is therefore checked against the spec decoder, not against itself."""
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from prismaquant import atgq_encode, atgq_spec
from prismaquant.exl3_cache import Exl3Cache
from prismaquant.tensor_digests import token_ids_int32_sha256
from prismaquant.exl3_pool import CacheKey
from prismaquant.trace_disjointness import TraceDisjointnessError
from prismaquant.pact_campaign_wire import scored_wires
from prismaquant.pact_campaign_workspace import stage1_space


def _pack(windows, k2):
    """Append the low new bits of each window, most significant first; U32 words read from bit 31."""
    end = np.arange(1, 257) * k2 // 2
    width = np.diff(end, prepend=0)
    w = windows.astype(np.uint16).astype(np.int64)
    slot = np.repeat(np.arange(256), width)
    bits = (w[..., slot] >> (end[slot] - 1 - np.arange(end[-1]))) & 1
    return np.packbits(bits.astype(np.uint8), axis=-1).copy().view(">u4").astype("<u4").view("<i2")


def _disjoint(*tensors):
    spans = sorted((t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in tensors if t.numel())
    return all(a_end <= b_start for (_, a_end), (b_start, _) in zip(spans, spans[1:]))


class StreamBackend:
    """Enforces the C++ ABI checks of ``atgq_encode_host.cu``: dtypes, 2-D shapes, contiguity, workspace size and
    disjoint outputs. Its search ignores the targets and returns windows of a seeded random stream."""
    WORK_PER_TILE = 256 * 4

    def __init__(self, seed):
        self.gen, self.calls, self.precisions = torch.Generator().manual_seed(seed), 0, set()

    def atgq_trellis_search_workspace_bytes(self, tiles, k2):
        return tiles * self.WORK_PER_TILE

    def atgq_trellis_search(self, x, gain, k2, codes, values, work, *, prev=None, cut=0, affine=False):
        t = x.shape[0]
        for tensor, dtype in ((x, torch.float32), (gain, torch.float16), (codes, torch.int16), (values, torch.float32)):
            assert tensor.dtype == dtype and tensor.shape == (t, 256) and tensor.is_contiguous()
        assert work.dtype == torch.uint8 and work.ndim == 1 and work.is_contiguous()
        assert work.numel() >= self.atgq_trellis_search_workspace_bytes(t, k2)
        assert _disjoint(x, gain, codes, values, work) and prev is None and cut == 0
        self.calls += 1
        self.precisions.add(torch.backends.mkldnn.matmul.fp32_precision)
        stream = torch.randint(-2 ** 15, 2 ** 15, (t, 1, 8 * k2), generator=self.gen, dtype=torch.int16)
        windows = atgq_spec.atgq_windows(stream, k2 // 2 if k2 % 2 == 0 else k2 / 2).reshape(t, 256)
        codes.copy_(windows.to(torch.int16))
        values.copy_(atgq_spec.codeword_values(windows).float())

    def atgq_pack(self, windows, k2, out):
        t = windows.shape[0]
        assert windows.dtype == out.dtype == torch.int16 and windows.shape == (t, 256) and out.shape == (t, 8 * k2)
        assert windows.is_contiguous() and out.is_contiguous() and _disjoint(windows, out)
        out.copy_(torch.from_numpy(_pack(windows.numpy().view(np.uint16), k2).copy()))


class Refuse(StreamBackend):
    def atgq_trellis_search(self, *args, **kwargs):
        raise AssertionError("encoded before the row check")


def _inputs(seed):
    gen = torch.Generator().manual_seed(seed)
    weights = {"a": torch.randn(32, 48, generator=gen), "b": torch.randn(16, 32, generator=gen)}
    grams = {}
    for unit, w in weights.items():
        x = torch.randn(4 * w.shape[1], w.shape[1], generator=gen)
        grams[unit] = x.T @ x
    return weights, grams


IDENTITY = dict(source_id="src", encoder_version="pqx_ext-encode-v1")


def test_encoder_rows_are_disjoint_and_one_pool_identity_spans_every_rate():
    """T-ENC-1."""
    weights, grams = _inputs(1)
    encode_rows, fit_rows = torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([[7, 8, 9], [1, 2, 4]])
    with pytest.raises(TraceDisjointnessError, match="rows"):
        atgq_encode.encode_pool(weights, grams, (2,), encode_rows=encode_rows, fit_rows=torch.tensor([[4, 5, 6]]),
                                backend=Refuse(0), **IDENTITY)
    pool = atgq_encode.encode_pool(weights, grams, (2, 4.5, 6.5), encode_rows=encode_rows, fit_rows=fit_rows,
                                   backend=StreamBackend(2), **IDENTITY)
    assert sorted(pool) == sorted((u, atgq_spec.format_atgq_name(r)) for u in weights for r in (2, 4.5, 6.5))
    identity = {(k.source_id, k.cal_id, k.exl3_version, k.sigma_reg, k.seed, k.out_scales_mode, k.precision,
                 k.codebook, k.quant_format, k.scale_fit) for k, _ in pool.values()}
    cal_id = token_ids_int32_sha256([encode_rows])  # The encoder draw, by its token rows.
    assert identity == {("src", cal_id, "pqx_ext-encode-v1", 0.025, 19021, "refit_p2", "ieee_fp32", "atgq1_cubic",
                         "atgq1", "encoder")}
    assert len({k.path for k, _ in pool.values()}) == len(pool)


@pytest.mark.parametrize("rate", [2, 4.5, 6.5, 8])
def test_encoded_wire_decodes_to_the_operator_the_encoder_scored(rate):
    weights, grams = _inputs(3)
    encoded = atgq_encode.encode_atgq_linear(weights["a"], grams["a"], rate, backend=StreamBackend(4))
    t = encoded.tensors
    header = {k: dict(dtype={torch.int16: "I16", torch.int32: "I32", torch.float16: "F16", torch.bfloat16: "BF16"}[v.dtype],
                      shape=list(v.shape)) for k, v in t.items()}
    assert atgq_spec.check_atgq_tensors(header, rate, encoded.scale_dtype, [32, 48]).trellis_shape == (3, 2, 16 * rate)
    assert t["atgq1"].numpy().tobytes() == b"ATG1" and encoded.scale_dtype == "fp16"
    w_hat = atgq_spec.render_atgq1(t["ext.trellis"], t["su"], t["sv"], rate)
    h = atgq_encode.damped_gram(grams["a"])
    e = (weights["a"] - w_hat).T.contiguous()
    proxy = float((e * (h @ e)).sum(dtype=torch.float64))
    # One FP32 GEMM of K = 48 terms on each side: the relative difference is at most 2 K u < 1e-5.
    assert proxy == pytest.approx(encoded.proxy_error, rel=1e-5)


def test_scale_storage_balances_in_fp16_or_escalates_to_bf16():
    u, v = torch.tensor([2. ** -3, 3., 0.]), torch.tensor([2. ** 18, 5., 7.])
    su, sv, dtype = atgq_encode.store_scales(u, v)
    assert dtype == "fp16" and su.dtype == sv.dtype == torch.float16 and su[2] == 0
    product = su.double()[:, None] * sv.double()
    # Two FP16 roundings of relative size 2^-11 each.
    assert torch.allclose(product, u.double()[:, None] * v.double(), rtol=2 * 2 ** -11 + 2 ** -22, atol=0)
    su, sv, dtype = atgq_encode.store_scales(torch.tensor([2. ** -20, 2. ** 10]), torch.tensor([1., 1.]))
    assert dtype == "bf16" and su.dtype == torch.bfloat16
    assert atgq_spec.required_tokens(dtype) == {"atgq1", "custom_rotation", "bf16_scales"}
    assert atgq_spec.leaf_descriptor(4.5, dtype)["quant_format"] == "atgq1"
    with pytest.raises(ValueError, match="BF16 range"):
        atgq_encode.store_scales(torch.tensor([1e-300, 1.], dtype=torch.float64), torch.tensor([1., 1.]))


def test_backend_abi_is_required():
    class Partial:
        atgq_pack = staticmethod(lambda *a: None)
    with pytest.raises(ValueError, match="atgq_trellis_search"):
        atgq_encode.encoder_backend(Partial())


def test_cache_key_keeps_legacy_text_and_names_folds():
    strict = CacheKey("u", 3, "mul1", "s", "c", "v", 0.0, 0, "refit", "ieee_fp32")
    assert "scale_fit" not in strict.text() and strict.path == "u/EXL3_K3-ieee_fp32.safetensors"
    folded = replace(strict, scale_fit="kl_kfac_full")
    assert "kl_kfac_full" in folded.text() and folded.path == "u/EXL3_K3-kl_kfac_full-ieee_fp32.safetensors"
    atgq = CacheKey("u", 6.5, "atgq1_cubic", "s", "c", "v", 0.0, 0, "refit", "ieee_fp32", quant_format="atgq1")
    assert atgq.path == "u/ATGQ1_KA6_MAAAA_fp16-ieee_fp32.safetensors" and '"scale_fit"' in atgq.text()
    for bad in (dict(codebook="mul1"), dict(rate=7.5), dict(scale_fit="other"), dict(period16_mask=0xAAAA)):
        with pytest.raises(ValueError):
            replace(atgq, **bad)


def test_stage1_reads_and_renders_an_atgq1_pool_entry(tmp_path):
    weights, grams = _inputs(5)
    pool = atgq_encode.encode_pool({"a": weights["a"]}, grams, (4,), encode_rows=torch.tensor([[1]]),
                                   fit_rows=torch.tensor([[2]]), backend=StreamBackend(6), **IDENTITY)
    (key, encoded), = pool.values()
    cache = Exl3Cache(tmp_path)
    cache.put_tensors(key, encoded.tensors)
    pin = cache.get(key)
    fmt = atgq_spec.format_atgq_name(4)
    catalog = {fmt: {"a": dict(cache_key=asdict(key), file=key.path, size=pin["size"])}}
    space = stage1_space({"a": weights["a"].bfloat16()}, catalog[fmt], cuda=True, sigma_bytes=0, graph_bytes=0)
    renders, cells = scored_wires({"a": weights["a"]}, [fmt], tmp_path, catalog, {}, {})
    assert space.renders == renders["a", fmt].nbytes == 4 * 32 * 48
    assert space.decode >= 44 * 32 * 48 + atgq_spec.atgq_linear_bytes(48, 32, 4, has_bias=True).resident_bytes
    t = encoded.tensors
    expected = atgq_spec.render_atgq1(t["ext.trellis"], t["su"], t["sv"], 4)
    assert renders["a", fmt].dtype == torch.float32 and torch.equal(renders["a", fmt], expected)
    assert cells["a"][fmt]["cache_path"] == key.path
    wrong = {fmt: {"a": dict(catalog[fmt]["a"], cache_key=asdict(replace(key, rate=4.5)))}}
    with pytest.raises(ValueError):
        scored_wires({"a": weights["a"]}, [fmt], tmp_path, wrong, {}, {})
    with pytest.raises((ValueError, FileNotFoundError)):
        scored_wires({"a": weights["a"][:, :32]}, [fmt], tmp_path, catalog, {}, {})


def test_encoder_runs_at_ieee_fp32_and_matches_the_abi(monkeypatch):
    """P1-03: the fake refuses any dtype, shape, workspace or overlap that the C++ entry points refuse."""
    weights, grams = _inputs(9)
    backend = StreamBackend(1)
    encoded = atgq_encode.encode_atgq_linear(weights["a"], grams["a"], 2.5, backend=backend)
    assert backend.precisions == {"ieee"} and encoded.precision == "ieee_fp32" and encoded.candidate == "ldl"
    assert encoded.tensors["ext.trellis"].shape == (3, 2, 40)


def test_dead_channels_store_exact_zeros_and_live_ones_stay_normal():
    """P1-04: verified dead rows and columns store zero; an all-zero operator and an all-zero Gram encode."""
    weights, grams = _inputs(11)
    w = weights["a"].clone()
    w[:, 5] = 0  # input channel 5 is dead
    w[7] = 0  # output channel 7 is dead
    encoded = atgq_encode.encode_atgq_linear(w, grams["a"], 4, backend=StreamBackend(2))
    su, sv = encoded.tensors["su"], encoded.tensors["sv"]
    assert su[5] == 0 and sv[7] == 0 and (su[torch.arange(48) != 5] != 0).all() and (sv[torch.arange(32) != 7] != 0).all()
    assert (su[su != 0].abs().float() >= 2 ** -14).all()
    zero = atgq_encode.encode_atgq_linear(torch.zeros(32, 48), grams["a"], 4, backend=StreamBackend(3))
    assert not zero.tensors["su"].any() and not zero.tensors["sv"].any() and zero.proxy_error == 0
    silent = atgq_encode.encode_atgq_linear(weights["a"], torch.zeros(48, 48), 4, backend=StreamBackend(4))
    assert silent.metric == "identity" and silent.tensors["su"].all()


@pytest.mark.parametrize("change", ["nan_weight", "inf_gram", "asymmetric", "negative_diagonal"])
def test_invalid_inputs_fail_closed(change):
    weights, grams = _inputs(12)
    w, h = weights["a"].clone(), grams["a"].clone()
    if change == "nan_weight":
        w[0, 0] = float("nan")
    elif change == "inf_gram":
        h[1, 1] = float("inf")
    elif change == "asymmetric":
        h[0, 1] += 10.0
    else:
        h[2, 2] = -1.0
    with pytest.raises(ValueError, match="nonfinite weight or invalid Gram"):
        atgq_encode.encode_atgq_linear(w, h, 4, backend=StreamBackend(5))


def test_store_scales_refuses_unverified_zeros_and_sign_changes():
    live = torch.tensor([True, True])
    with pytest.raises(ValueError, match="unverified"):
        atgq_encode.store_scales(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0]), live, live)
    su, sv, dtype = atgq_encode.store_scales(torch.tensor([1.0, -2.0]), torch.tensor([3.0, 4.0]), live, live)
    assert dtype == "fp16" and su[1] < 0


def test_routed_candidate_covers_every_weight_and_records_its_choice():
    """P1-04 optional routed search: route-weighted Gram, p4/p6 choice, coverage floor, tile-max gain, zero clips."""
    gen = torch.Generator().manual_seed(13)
    w = torch.randn(32, 48, generator=gen)
    w[3, 4] = 40.0  # an outlier that a plain fit clips
    x, p = torch.randn(200, 48, generator=gen), torch.rand(200, generator=gen)
    h = atgq_encode.routed_gram(x, p)
    expected = torch.einsum("ti,tj,t->ij", x.double(), x.double(), p.double() ** 2)
    assert torch.allclose(h.double(), expected, rtol=0, atol=2 ** -20 * float(expected.abs().max()))  # one FP32 cast
    encoded = atgq_encode.encode_atgq_linear(w, h, 6, backend=StreamBackend(6), routed=True)
    assert encoded.candidate in ("routed_p4_cover_tile", "routed_p6_cover_tile") and encoded.metric == "routed_gram"
    book = atgq_spec.codeword_values(torch.arange(65536)).float()
    assert atgq_encode.clip_count(w.T, encoded.tensors["su"], encoded.tensors["sv"], book) == 0
