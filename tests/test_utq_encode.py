"""UTQ1 encode adapter, pool keys and Stage 1 wire reads (T-ENC-1).

The backend is a stand-in with the frozen ``pqx_ext.encode`` ABI: its search returns the windows of a seeded random
stream (a consistent ring at every rate) and its packer is an independent port of the reference bit writer. The adapter's
tile order is therefore checked against the spec decoder, not against itself."""
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from prismaquant import utq_encode, utq_spec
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
    """Enforces the C++ ABI checks of ``utq_encode_host.cu``: dtypes, 2-D shapes, contiguity, workspace size and
    disjoint outputs. Its search ignores the targets and returns windows of a seeded random stream."""
    WORK_PER_TILE = 256 * 4

    def __init__(self, seed):
        self.gen, self.calls, self.precisions = torch.Generator().manual_seed(seed), 0, set()

    def utq_trellis_search_workspace_bytes(self, tiles, k2):
        return tiles * self.WORK_PER_TILE

    def utq_trellis_search(self, x, gain, k2, codes, values, work, *, prev=None, cut=0, affine=False):
        t = x.shape[0]
        for tensor, dtype in ((x, torch.float32), (gain, torch.float16), (codes, torch.int16), (values, torch.float32)):
            assert tensor.dtype == dtype and tensor.shape == (t, 256) and tensor.is_contiguous()
        assert work.dtype == torch.uint8 and work.ndim == 1 and work.is_contiguous()
        assert work.numel() >= self.utq_trellis_search_workspace_bytes(t, k2)
        assert _disjoint(x, gain, codes, values, work) and prev is None and cut == 0
        self.calls += 1
        self.precisions.add(torch.backends.mkldnn.matmul.fp32_precision)
        stream = torch.randint(-2 ** 15, 2 ** 15, (t, 1, 8 * k2), generator=self.gen, dtype=torch.int16)
        windows = utq_spec.utq_windows(stream, k2 // 2 if k2 % 2 == 0 else k2 / 2).reshape(t, 256)
        codes.copy_(windows.to(torch.int16))
        values.copy_(utq_spec.codeword_values(windows).float())

    def utq_pack(self, windows, k2, out):
        t = windows.shape[0]
        assert windows.dtype == out.dtype == torch.int16 and windows.shape == (t, 256) and out.shape == (t, 8 * k2)
        assert windows.is_contiguous() and out.is_contiguous() and _disjoint(windows, out)
        out.copy_(torch.from_numpy(_pack(windows.numpy().view(np.uint16), k2).copy()))


class Refuse(StreamBackend):
    def utq_trellis_search(self, *args, **kwargs):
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
        utq_encode.encode_pool(weights, grams, (2,), encode_rows=encode_rows, fit_rows=torch.tensor([[4, 5, 6]]),
                                backend=Refuse(0), **IDENTITY)
    pool = utq_encode.encode_pool(weights, grams, (2, 4.5, 6.5), encode_rows=encode_rows, fit_rows=fit_rows,
                                   backend=StreamBackend(2), **IDENTITY)
    assert sorted(pool) == sorted((u, utq_spec.format_utq_name(r)) for u in weights for r in (2, 4.5, 6.5))
    identity = {(k.source_id, k.cal_id, k.exl3_version, k.sigma_reg, k.seed, k.out_scales_mode, k.precision,
                 k.codebook, k.quant_format, k.scale_fit) for k, _ in pool.values()}
    cal_id = token_ids_int32_sha256([encode_rows])  # The encoder draw, by its token rows.
    assert identity == {("src", cal_id, "pqx_ext-encode-v1", 0.025, 19021, "refit_p2", "ieee_fp32", "utq1_cubic",
                         "utq1", "encoder")}
    assert len({k.path for k, _ in pool.values()}) == len(pool)


@pytest.mark.parametrize("rate", [1, 1.5, 2, 4.5, 6.5, 8])
def test_encoded_wire_decodes_to_the_operator_the_encoder_scored(rate):
    weights, grams = _inputs(3)
    encoded = utq_encode.encode_utq_linear(weights["a"], grams["a"], rate, backend=StreamBackend(4))
    t = encoded.tensors
    header = {k: dict(dtype={torch.int16: "I16", torch.int32: "I32", torch.float16: "F16", torch.bfloat16: "BF16"}[v.dtype],
                      shape=list(v.shape)) for k, v in t.items()}
    assert utq_spec.check_utq_tensors(header, rate, encoded.scale_dtype, [32, 48]).trellis_shape == (3, 2, 16 * rate)
    assert t["utq1"].numpy().tobytes() == b"UTQ1" and encoded.scale_dtype == "fp16"
    w_hat = utq_spec.render_utq1(t["ext.trellis"], t["su"], t["sv"], rate)
    h = utq_encode.damped_gram(grams["a"])
    e = (weights["a"] - w_hat).T.contiguous()
    proxy = float((e * (h @ e)).sum(dtype=torch.float64))
    # One FP32 GEMM of K = 48 terms on each side: the relative difference is at most 2 K u < 1e-5.
    assert proxy == pytest.approx(encoded.proxy_error, rel=1e-5)


def test_scale_storage_balances_in_fp16_or_escalates_to_bf16():
    u, v = torch.tensor([2. ** -3, 3., 0.]), torch.tensor([2. ** 18, 5., 7.])
    su, sv, dtype = utq_encode.store_scales(u, v)
    assert dtype == "fp16" and su.dtype == sv.dtype == torch.float16 and su[2] == 0
    product = su.double()[:, None] * sv.double()
    # Two FP16 roundings of relative size 2^-11 each.
    assert torch.allclose(product, u.double()[:, None] * v.double(), rtol=2 * 2 ** -11 + 2 ** -22, atol=0)
    su, sv, dtype = utq_encode.store_scales(torch.tensor([2. ** -20, 2. ** 10]), torch.tensor([1., 1.]))
    assert dtype == "bf16" and su.dtype == torch.bfloat16
    assert utq_spec.required_tokens(dtype) == {"utq1", "custom_rotation", "bf16_scales"}
    assert utq_spec.leaf_descriptor(4.5, dtype)["quant_format"] == "utq1"
    with pytest.raises(ValueError, match="BF16 range"):
        utq_encode.store_scales(torch.tensor([1e-300, 1.], dtype=torch.float64), torch.tensor([1., 1.]))


def test_backend_abi_is_required():
    class Partial:
        utq_pack = staticmethod(lambda *a: None)
    with pytest.raises(ValueError, match="utq_trellis_search"):
        utq_encode.encoder_backend(Partial())


def test_cache_key_keeps_legacy_text_and_names_folds():
    strict = CacheKey("u", 3, "mul1", "s", "c", "v", 0.0, 0, "refit", "ieee_fp32")
    assert "scale_fit" not in strict.text() and strict.path == "u/EXL3_K3-ieee_fp32.safetensors"
    folded = replace(strict, scale_fit="kl_kfac_full")
    assert "kl_kfac_full" in folded.text() and folded.path == "u/EXL3_K3-kl_kfac_full-ieee_fp32.safetensors"
    utq = CacheKey("u", 6.5, "utq1_cubic", "s", "c", "v", 0.0, 0, "refit", "ieee_fp32", quant_format="utq1")
    assert utq.path == "u/UTQ1_KA6_MAAAA_fp16-ieee_fp32.safetensors" and '"scale_fit"' in utq.text()
    for bad in (dict(codebook="mul1"), dict(rate=7.5), dict(scale_fit="other"), dict(period16_mask=0xAAAA)):
        with pytest.raises(ValueError):
            replace(utq, **bad)


def test_stage1_reads_and_renders_an_utq1_pool_entry(tmp_path):
    weights, grams = _inputs(5)
    pool = utq_encode.encode_pool({"a": weights["a"]}, grams, (4,), encode_rows=torch.tensor([[1]]),
                                   fit_rows=torch.tensor([[2]]), backend=StreamBackend(6), **IDENTITY)
    (key, encoded), = pool.values()
    cache = Exl3Cache(tmp_path)
    cache.put_tensors(key, encoded.tensors)
    pin = cache.get(key)
    fmt = utq_spec.format_utq_name(4)
    catalog = {fmt: {"a": dict(cache_key=asdict(key), file=key.path, size=pin["size"])}}
    space = stage1_space({"a": weights["a"].bfloat16()}, catalog[fmt], cuda=True, sigma_bytes=0, graph_bytes=0)
    renders, cells = scored_wires({"a": weights["a"]}, [fmt], tmp_path, catalog, {}, {})
    assert space.renders == renders["a", fmt].nbytes == 4 * 32 * 48
    assert space.decode >= 44 * 32 * 48 + utq_spec.utq_linear_bytes(48, 32, 4, has_bias=True).resident_bytes
    t = encoded.tensors
    expected = utq_spec.render_utq1(t["ext.trellis"], t["su"], t["sv"], 4)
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
    encoded = utq_encode.encode_utq_linear(weights["a"], grams["a"], 2.5, backend=backend)
    assert backend.precisions == {"ieee"} and encoded.precision == "ieee_fp32" and encoded.candidate == "ldl"
    assert encoded.tensors["ext.trellis"].shape == (3, 2, 40)


def test_dead_channels_store_exact_zeros_and_live_ones_stay_normal():
    """P1-04: verified dead rows and columns store zero; an all-zero operator and an all-zero Gram encode."""
    weights, grams = _inputs(11)
    w = weights["a"].clone()
    w[:, 5] = 0  # input channel 5 is dead
    w[7] = 0  # output channel 7 is dead
    encoded = utq_encode.encode_utq_linear(w, grams["a"], 4, backend=StreamBackend(2))
    su, sv = encoded.tensors["su"], encoded.tensors["sv"]
    assert su[5] == 0 and sv[7] == 0 and (su[torch.arange(48) != 5] != 0).all() and (sv[torch.arange(32) != 7] != 0).all()
    assert (su[su != 0].abs().float() >= 2 ** -14).all()
    zero = utq_encode.encode_utq_linear(torch.zeros(32, 48), grams["a"], 4, backend=StreamBackend(3))
    assert not zero.tensors["su"].any() and not zero.tensors["sv"].any() and zero.proxy_error == 0
    silent = utq_encode.encode_utq_linear(weights["a"], torch.zeros(48, 48), 4, backend=StreamBackend(4))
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
        utq_encode.encode_utq_linear(w, h, 4, backend=StreamBackend(5))


def test_store_scales_refuses_unverified_zeros_and_sign_changes():
    live = torch.tensor([True, True])
    with pytest.raises(ValueError, match="unverified"):
        utq_encode.store_scales(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0]), live, live)
    su, sv, dtype = utq_encode.store_scales(torch.tensor([1.0, -2.0]), torch.tensor([3.0, 4.0]), live, live)
    assert dtype == "fp16" and su[1] < 0


def test_routed_candidate_covers_every_weight_and_records_its_choice():
    """P1-04 optional routed search: route-weighted Gram, p4/p6 choice, coverage floor, tile-max gain, zero clips."""
    gen = torch.Generator().manual_seed(13)
    w = torch.randn(32, 48, generator=gen)
    w[3, 4] = 40.0  # an outlier that a plain fit clips
    x, p = torch.randn(200, 48, generator=gen), torch.rand(200, generator=gen)
    h = utq_encode.routed_gram(x, p)
    expected = torch.einsum("ti,tj,t->ij", x.double(), x.double(), p.double() ** 2)
    assert torch.allclose(h.double(), expected, rtol=0, atol=2 ** -20 * float(expected.abs().max()))  # one FP32 cast
    encoded = utq_encode.encode_utq_linear(w, h, 6, backend=StreamBackend(6), routed=True)
    assert encoded.candidate in ("routed_p4_cover_tile", "routed_p6_cover_tile") and encoded.metric == "routed_gram"
    book = utq_spec.codeword_values(torch.arange(65536)).float()
    assert utq_encode.clip_count(w.T, encoded.tensors["su"], encoded.tensors["sv"], book) == 0


def test_nearmiss_gram_excludes_routed_rows_and_ranks_by_router_scores():
    gen = torch.Generator().manual_seed(17)
    z = torch.randn(10, 16, generator=gen)
    # Row 2 has the highest score/prob but is truly routed and must be excluded.
    # Rows 3 and 8 have higher raw router_scores than row 7 even though row 7 has higher softmax router_prob.
    p = torch.tensor([0.1, 0.5, 0.99, 0.2, 0.4, 0.5, 0.05, 0.85, 0.3, 0.02])
    scores = torch.tensor([-1.0, 0.5, 9.0, 2.5, 0.5, 0.5, -2.0, 1.0, 2.0, -3.0])
    routed_mask = torch.tensor([False, False, True, False, False, False, False, False, False, False])

    # Independent selection oracle: unrouted rows sorted descending by scores with stable tie-break:
    # row 3 (2.5), row 8 (2.0), row 7 (1.0), row 1 (0.5, before rows 4 & 5).
    h_scored = utq_encode.nearmiss_gram(z, p, routed_mask=routed_mask, router_scores=scores, top_m=4)
    chosen_scored = [3, 8, 7, 1]
    expected_scored = torch.einsum("ti,tj,t->ij", z[chosen_scored].double(), z[chosen_scored].double(), p[chosen_scored].double() ** 2)
    assert torch.allclose(h_scored.double(), expected_scored, rtol=0, atol=2 ** -20 * float(expected_scored.abs().max()))
    assert torch.equal(h_scored, h_scored.T)

    # Without router_scores, rank unrouted rows by router_prob: row 7 (0.85), row 1 (0.5), row 5 (0.5), row 4 (0.4).
    h_prob = utq_encode.nearmiss_gram(z, p, routed_mask=routed_mask, top_m=4)
    chosen_prob = [7, 1, 5, 4]
    expected_prob = torch.einsum("ti,tj,t->ij", z[chosen_prob].double(), z[chosen_prob].double(), p[chosen_prob].double() ** 2)
    assert torch.allclose(h_prob.double(), expected_prob, rtol=0, atol=2 ** -20 * float(expected_prob.abs().max()))
    assert not torch.allclose(h_scored, h_prob)

    for bad_z, bad_p, bad_mask, bad_m in (
        (torch.empty(0, 16), torch.empty(0), torch.empty(0, dtype=torch.bool), 4),
        (z, p.neg(), routed_mask, 4),
        (z, p, routed_mask, 0),
        (z, p, routed_mask, True),
        (z.bool(), p, routed_mask, 4),
        (z, p.bool(), routed_mask, 4),
        (z, p, routed_mask.int(), 4),
        (z, p, torch.ones(10, dtype=torch.bool), 4),
    ):
        with pytest.raises(ValueError, match="near-miss inputs"):
            utq_encode.nearmiss_gram(bad_z, bad_p, routed_mask=bad_mask, top_m=bad_m)
    with pytest.raises(ValueError, match="router_scores"):
        utq_encode.nearmiss_gram(z, p, routed_mask=routed_mask, router_scores=scores.bool(), top_m=4)


def test_shrink_cold_expert_gram_follows_empirical_bayes_and_fails_closed():
    gen = torch.Generator().manual_seed(19)
    k = 16
    a = torch.randn(8, k, generator=gen)
    b = torch.randn(32, k, generator=gen)
    h_obs, h_prior = (a.T @ a) * 3.0, (b.T @ b) * 0.25
    # Zero visits or silent observed Gram returns the prior exactly.
    assert torch.allclose(utq_encode.shrink_cold_expert_gram(h_obs, h_prior, 0), h_prior, atol=1e-6)
    assert torch.allclose(utq_encode.shrink_cold_expert_gram(torch.zeros(k, k), h_prior, 5), h_prior, atol=1e-6)
    # Silent prior preserves the observed Gram.
    assert torch.allclose(utq_encode.shrink_cold_expert_gram(h_obs, torch.zeros(k, k), 5), h_obs, atol=1e-6)
    # At n_observed == K, alpha = 0.5 exactly on trace-K normalized Grams.
    mid = utq_encode.shrink_cold_expert_gram(h_obs, h_prior, k)
    obs_norm = h_obs.double() * (k / float(h_obs.double().diagonal().sum()))
    prior_norm = h_prior.double() * (k / float(h_prior.double().diagonal().sum()))
    expected_mid = (0.5 * obs_norm + 0.5 * prior_norm).float()
    assert torch.allclose(mid, expected_mid, rtol=1e-6, atol=1e-6)
    assert float(mid.diagonal().sum()) == pytest.approx(float(k), rel=1e-5)
    assert torch.equal(mid, mid.T)
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="n_observed"):
            utq_encode.shrink_cold_expert_gram(h_obs, h_prior, bad)
    with pytest.raises(ValueError, match="shape mismatch"):
        utq_encode.shrink_cold_expert_gram(h_obs, torch.eye(8), 4)


def test_ffn_anticluster_permutation_spreads_hot_units_and_preserves_exact_ffn_output():
    n_tiles, tile = 6, 16
    width = n_tiles * tile
    # Six hot channels (1000.0) plus 90 linear cold channels: every tile must receive exactly one hot channel.
    importance = torch.linspace(1.0, 2.0, width)
    hot_indices = torch.tensor([0, 1, 2, 3, 4, 5])
    importance[hot_indices] = 1000.0
    perm = utq_encode.ffn_anticluster_permutation(importance, tile=tile)
    assert perm.dtype == torch.long and torch.equal(torch.sort(perm).values, torch.arange(width))
    tiled = importance[perm].reshape(n_tiles, tile)
    assert ((tiled >= 1000.0).sum(dim=1) == 1).all()
    # Snake reversal balances per-tile sums across tiles strictly tighter than un-snaked striding.
    linear = torch.arange(width, 0, -1, dtype=torch.float64)
    snake_sums = linear[utq_encode.ffn_anticluster_permutation(linear, tile=tile)].reshape(n_tiles, tile).sum(dim=1)
    assert float(snake_sums.max() - snake_sums.min()) == 0.0

    # Exact functional identity on gated SwiGLU FFN and Gram conjugation equivariance.
    gen = torch.Generator().manual_seed(23)
    h_dim = 32
    wg = torch.randn(width, h_dim, dtype=torch.float64, generator=gen)
    wu = torch.randn(width, h_dim, dtype=torch.float64, generator=gen)
    wd = torch.randn(h_dim, width, dtype=torch.float64, generator=gen)
    x = torch.randn(12, h_dim, dtype=torch.float64, generator=gen)
    wg_p, wu_p, wd_p = utq_encode.permute_gated_ffn(wg, wu, wd, perm)
    y_orig = torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x, wg)) * torch.nn.functional.linear(x, wu), wd)
    y_perm = torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x, wg_p)) * torch.nn.functional.linear(x, wu_p), wd_p)
    assert torch.allclose(y_perm, y_orig, rtol=1e-12, atol=1e-12)

    z = torch.randn(40, width, generator=gen)
    gram = (z.T @ z).float()
    assert torch.allclose(utq_encode.permute_gram(gram, perm), z[:, perm].T @ z[:, perm], rtol=1e-5, atol=1e-5)

    for bad_imp in (torch.ones(15), torch.tensor([-1.0] * 16), torch.tensor([float("nan")] * 16), torch.ones(16, dtype=torch.bool)):
        with pytest.raises(ValueError, match="anti-clustering"):
            utq_encode.ffn_anticluster_permutation(bad_imp, tile=16)
    bad_perm = perm.clone()
    bad_perm[1] = bad_perm[0]
    with pytest.raises(ValueError, match="bijection"):
        utq_encode.permute_gated_ffn(wg, wu, wd, bad_perm)
    bad_wg = wg.clone()
    bad_wg[0, 0] = float("nan")
    with pytest.raises(ValueError, match="gated FFN weight shapes"):
        utq_encode.permute_gated_ffn(bad_wg, wu, wd, perm)


def test_exact_omega_matches_direct_inverse_and_quadratic_error_identity():
    gen = torch.Generator().manual_seed(29)
    m = 48
    x = torch.randn(96, m, generator=gen, dtype=torch.float64)
    h = (x.T @ x + 0.05 * torch.eye(m, dtype=torch.float64)).float()
    chol, lower, piv = utq_encode._factors(h)

    # Exact boundaries: beta=0 -> diag(H), beta=1 -> block LDL pivot.
    assert torch.allclose(utq_encode.exact_omega(chol, lower, 0.0).flatten(), h.diagonal(), rtol=1e-5, atol=1e-5)
    assert torch.equal(utq_encode.exact_omega(chol, lower, 1.0), piv)

    # Independent FP64 inverse oracle and exact quadratic feedback identity err^T H err == delta^T (S S^T) delta.
    strict = lower.double().reshape(m // 16, 16, m // 16, 16).clone()
    idx = torch.arange(m // 16)
    strict[idx, :, idx, :] = 0.0
    strict = strict.reshape(m, m)
    eye = torch.eye(m, dtype=torch.float64)
    delta = torch.randn(m, 8, generator=gen, dtype=torch.float64)
    for beta in (0.25, 0.5, 0.75):
        s_mat = torch.linalg.inv(eye + beta * strict) @ chol.double()
        expected = (s_mat @ s_mat.T).diagonal().reshape(m, 1).float()
        actual = utq_encode.exact_omega(chol, lower, beta)
        assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-5)
        # Verify reverse-block feedback recursion (I + beta (L - I)^T) err = delta has loss tr(delta^T S S^T delta).
        err = torch.zeros_like(delta)
        for i in range(m - 16, -1, -16):
            rows = slice(i, i + 16)
            err[rows] = delta[rows] - beta * (strict[i + 16:, rows].T @ err[i + 16:])
        loss_from_err = float((err * (h.double() @ err)).sum())
        loss_from_s = float(((s_mat.T @ delta).square()).sum())
        assert loss_from_err == pytest.approx(loss_from_s, rel=1e-6)

    for bad_beta in (-0.1, 1.1, True, float("nan")):
        with pytest.raises(ValueError, match="beta"):
            utq_encode.exact_omega(chol, lower, bad_beta)
    with pytest.raises(ValueError, match="exact_omega"):
        utq_encode.exact_omega(torch.eye(15), torch.eye(15), 0.5)


def test_nk_schedule_bands_and_encode_pool_provenance():
    # Dense layer bands (cap beta=0.75, monotonic sigma).
    assert utq_encode.nk_schedule(48, 48) == (0.75, 1.0)
    assert utq_encode.nk_schedule(96, 48) == (0.75, 0.3)
    assert utq_encode.nk_schedule(192, 48) == (0.75, 0.1)
    assert utq_encode.nk_schedule(524288, 2048) == (0.75, utq_encode.SIGMA_REG)
    # Routed MoE expert bands (cap beta=0.5 across all regimes, strong crossing damping).
    assert utq_encode.nk_schedule(512, 512, is_moe_expert=True) == (0.5, 1.0)
    assert utq_encode.nk_schedule(4096, 512, is_moe_expert=True) == (0.5, 0.3)
    assert utq_encode.nk_schedule(65536, 512, is_moe_expert=True) == (0.5, utq_encode.SIGMA_REG)

    for bad in ((-1, 48, False), (True, 48, False), (48, 0, False), (48, 48, 1)):
        with pytest.raises(ValueError, match="nk_schedule"):
            utq_encode.nk_schedule(bad[0], bad[1], is_moe_expert=bad[2])

    class RecordingBackend(StreamBackend):
        def __init__(self, seed):
            super().__init__(seed)
            self.gains = []

        def utq_trellis_search(self, x, gain, k2, codes, values, work, *, prev=None, cut=0, affine=False):
            self.gains.append(gain.clone())
            return super().utq_trellis_search(x, gain, k2, codes, values, work, prev=prev, cut=cut, affine=affine)

    weights, grams = _inputs(37)
    rec_b0 = RecordingBackend(41)
    enc_b0 = utq_encode.encode_utq_linear(weights["a"], grams["a"], 4, backend=rec_b0, beta=0.0, sigma_reg=0.3)
    assert enc_b0.beta == 0.0 and enc_b0.sigma_reg == 0.3
    h_b0 = utq_encode.damped_gram(grams["a"], 0.3)
    w_hat = utq_spec.render_utq1(enc_b0.tensors["ext.trellis"], enc_b0.tensors["su"], enc_b0.tensors["sv"], 4)
    e = (weights["a"] - w_hat).T.contiguous()
    assert float((e * (h_b0 @ e)).sum(dtype=torch.float64)) == pytest.approx(enc_b0.proxy_error, rel=1e-5)

    # Check beta=0.75 vs beta=1.0 produce different normalized search gains via exact_omega.
    rec_b75, rec_b10 = RecordingBackend(41), RecordingBackend(41)
    utq_encode.encode_utq_linear(weights["a"], grams["a"], 4, backend=rec_b75, beta=0.75)
    utq_encode.encode_utq_linear(weights["a"], grams["a"], 4, backend=rec_b10, beta=1.0)
    assert not torch.equal(rec_b75.gains[1], rec_b10.gains[1])

    # Pool encoding records resolved (sigma_reg, beta) into CacheKey without colliding with legacy beta=1.0 keys.
    encode_rows, fit_rows = torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5, 6]])
    pool = utq_encode.encode_pool(
        weights, grams, (4,), encode_rows=encode_rows, fit_rows=fit_rows, backend=StreamBackend(43),
        sample_counts={"a": 48, "b": 512}, moe_units=("a",), **IDENTITY,
    )
    key_a, enc_a = pool["a", utq_spec.format_utq_name(4)]
    key_b, enc_b = pool["b", utq_spec.format_utq_name(4)]
    assert (enc_a.beta, enc_a.sigma_reg) == (0.5, 1.0)
    assert (key_a.sigma_reg, key_a.out_scales_mode) == (1.0, "refit_p2_b0.5")
    assert (enc_b.beta, enc_b.sigma_reg) == (0.75, utq_encode.SIGMA_REG)
    assert (key_b.sigma_reg, key_b.out_scales_mode) == (utq_encode.SIGMA_REG, "refit_p2_b0.75")

    with pytest.raises(ValueError, match="sample_counts"):
        utq_encode.encode_pool(weights, grams, (4,), encode_rows=encode_rows, fit_rows=fit_rows,
                               backend=StreamBackend(43), sample_counts={"a": 48}, **IDENTITY)
    with pytest.raises(ValueError, match="routed"):
        utq_encode.encode_utq_linear(weights["a"], grams["a"], 6, backend=StreamBackend(43), routed=True, beta=0.5)

    # P0-1 regression: closely spaced distinct beta values must produce distinct CacheKey serializations.
    pool_b1 = utq_encode.encode_pool({"a": weights["a"]}, grams, (4,), encode_rows=encode_rows, fit_rows=fit_rows,
                                     backend=StreamBackend(47), beta=0.7500001, **IDENTITY)
    pool_b2 = utq_encode.encode_pool({"a": weights["a"]}, grams, (4,), encode_rows=encode_rows, fit_rows=fit_rows,
                                     backend=StreamBackend(47), beta=0.7500002, **IDENTITY)
    key_b1 = pool_b1["a", utq_spec.format_utq_name(4)][0]
    key_b2 = pool_b2["a", utq_spec.format_utq_name(4)][0]
    assert key_b1.out_scales_mode == "refit_p2_b0.7500001"
    assert key_b2.out_scales_mode == "refit_p2_b0.7500002"
    assert key_b1.text() != key_b2.text()


class DeterministicTileBackend(StreamBackend):
    """Stateless per-tile search backend mirroring the pure tile-wise contract of ``utq_trellis_search``."""

    def __init__(self):
        super().__init__(seed=0)

    def utq_trellis_search(self, x, gain, k2, codes, values, work, *, prev=None, cut=0, affine=False):
        t = x.shape[0]
        for tensor, dtype in ((x, torch.float32), (gain, torch.float16), (codes, torch.int16), (values, torch.float32)):
            assert tensor.dtype == dtype and tensor.shape == (t, 256) and tensor.is_contiguous()
        assert work.dtype == torch.uint8 and work.ndim == 1 and work.is_contiguous()
        assert work.numel() >= self.utq_trellis_search_workspace_bytes(t, k2)
        assert _disjoint(x, gain, codes, values, work) and prev is None and cut == 0
        self.calls += 1
        self.precisions.add(torch.backends.mkldnn.matmul.fp32_precision)
        # Derive a deterministic valid bitstream purely from each tile's own quantized summary.
        seed_word = (x.mul(1024).round().to(torch.int64).sum(1) & 0x7FFF).to(torch.int16)
        base = torch.arange(8 * k2, dtype=torch.int64)[None, :]
        stream = (((seed_word.to(torch.int64)[:, None] * 1315423911 + base * 2654435761) & 0xFFFF) - 32768).to(torch.int16)
        windows = utq_spec.utq_windows(stream[:, None, :], k2 // 2 if k2 % 2 == 0 else k2 / 2).reshape(t, 256)
        codes.copy_(windows.to(torch.int16))
        values.copy_(utq_spec.codeword_values(windows).float())


def test_untied_lm_head_resident_delta_matches_qwen3_4b_exact_bytes():
    assert utq_encode.untied_lm_head_resident_delta(2560, 151936, 6) == 292_026_112
    assert utq_encode.untied_lm_head_resident_delta(2560, 151936, 6, has_bias=True) == 292_026_112 + 2 * 151936


@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_encode_utq_lm_head_is_chunk_invariant_and_decodes_to_scored_operator(beta):
    gen = torch.Generator().manual_seed(31)
    w = torch.randn(64, 32, generator=gen)  # [vocab=64, hidden=32]
    x = torch.randn(128, 32, generator=gen)
    h_raw = x.T @ x / 128.0
    p_col = torch.rand(64, generator=gen) + 0.1

    enc16 = utq_encode.encode_utq_lm_head(w, h_raw, 6, col_fisher=p_col, beta=beta, col_chunk=16, max_search_tiles=4,
                                          backend=DeterministicTileBackend())
    enc32 = utq_encode.encode_utq_lm_head(w, h_raw, 6, col_fisher=p_col, beta=beta, col_chunk=32, max_search_tiles=8,
                                          backend=DeterministicTileBackend())
    enc64 = utq_encode.encode_utq_lm_head(w, h_raw, 6, col_fisher=p_col, beta=beta, col_chunk=64, max_search_tiles=16,
                                          backend=DeterministicTileBackend())

    for other in (enc32, enc64):
        assert torch.equal(enc16.tensors["ext.trellis"], other.tensors["ext.trellis"])
        assert torch.equal(enc16.tensors["su"], other.tensors["su"])
        assert torch.equal(enc16.tensors["sv"], other.tensors["sv"])
        assert enc16.scale_dtype == other.scale_dtype
        assert enc16.proxy_error == other.proxy_error

    t = enc16.tensors
    header = {k: dict(dtype={torch.int16: "I16", torch.int32: "I32", torch.float16: "F16", torch.bfloat16: "BF16"}[v.dtype],
                      shape=list(v.shape)) for k, v in t.items()}
    assert utq_spec.check_utq_tensors(header, 6, enc16.scale_dtype, [64, 32]).trellis_shape == (2, 4, 96)
    w_hat = utq_spec.render_utq1(t["ext.trellis"], t["su"], t["sv"], 6)
    h0 = utq_encode.damped_gram(h_raw).double()
    p_eff = (0.9 * p_col + 0.1 * p_col.mean()).double()
    e = (w_hat - w).T.double()
    expected_proxy = float(((e * (h0 @ e)) * p_eff[None, :]).sum().item())
    assert enc16.proxy_error == pytest.approx(expected_proxy, rel=1e-10)


def test_encode_utq_lm_head_dead_channels_and_fail_closed():
    gen = torch.Generator().manual_seed(37)
    w = torch.randn(48, 32, generator=gen)
    w[:, 3] = 0.0  # dead input channel
    w[5, :] = 0.0  # dead vocab row
    x = torch.randn(96, 32, generator=gen)
    h = x.T @ x / 96.0

    enc = utq_encode.encode_utq_lm_head(w, h, 6, col_chunk=16, backend=DeterministicTileBackend())
    assert enc.tensors["su"][3] == 0 and enc.tensors["sv"][5] == 0
    assert (enc.tensors["su"][torch.arange(32) != 3] != 0).all()
    assert (enc.tensors["sv"][torch.arange(48) != 5] != 0).all()

    zero = utq_encode.encode_utq_lm_head(torch.zeros(32, 32), h, 6, col_chunk=16, backend=DeterministicTileBackend())
    assert not zero.tensors["su"].any() and not zero.tensors["sv"].any() and zero.proxy_error == 0.0

    silent = utq_encode.encode_utq_lm_head(w, torch.zeros(32, 32), 6, col_chunk=16, backend=DeterministicTileBackend())
    assert silent.metric == "identity"

    with pytest.raises(ValueError, match="col_chunk"):
        utq_encode.encode_utq_lm_head(w, h, 6, col_chunk=24, backend=DeterministicTileBackend())
    for bad_beta in (-0.1, 0.75, 1.0, 1.5):
        with pytest.raises(ValueError, match="beta"):
            utq_encode.encode_utq_lm_head(w, h, 6, beta=bad_beta, backend=DeterministicTileBackend())
    with pytest.raises(ValueError, match="col_fisher"):
        utq_encode.encode_utq_lm_head(w, h, 6, col_fisher=torch.full((48,), -1.0), backend=DeterministicTileBackend())


def test_encode_utq_lm_head_scale_equivariant_across_weight_magnitudes():
    """Multiplying ``weight`` by an exact power of 2 must choose the exact same trellis and scale proxy by s^2."""
    gen = torch.Generator().manual_seed(41)
    w = torch.randn(32, 32, generator=gen) * 0.25
    x = torch.randn(96, 32, generator=gen)
    h = x.T @ x / 96.0
    p_col = torch.rand(32, generator=gen) + 0.1

    enc_lo = utq_encode.encode_utq_lm_head(w, h, 6, col_fisher=p_col, col_chunk=16, backend=DeterministicTileBackend())
    enc_hi = utq_encode.encode_utq_lm_head(
        w * 16.0, h, 6, col_fisher=p_col, col_chunk=16, backend=DeterministicTileBackend()
    )
    assert torch.equal(enc_lo.tensors["ext.trellis"], enc_hi.tensors["ext.trellis"])
    assert enc_hi.proxy_error == pytest.approx(256.0 * enc_lo.proxy_error, rel=1e-4)


def test_encode_utq_lm_head_matches_measured_single_pass_reference():
    """Verify single-pass axis_p(6) scales + live_rms/book_rms grid match measured build_head6_ckpt.py."""
    import math

    gen = torch.Generator().manual_seed(53)
    w = torch.randn(48, 32, generator=gen)  # [vocab=48, hidden=32]
    x = torch.randn(96, 32, generator=gen)
    h = x.T @ x / 96.0
    p_col = torch.rand(48, generator=gen) + 0.1
    backend = DeterministicTileBackend()

    enc = utq_encode.encode_utq_lm_head(w, h, 6, col_fisher=p_col, order=6, beta=0.5, col_chunk=16, backend=backend)

    # Compute exact single-pass reference (build_head6_ckpt.py:98-169) on full matrix without chunking.
    w_t = w.T.float()  # [32, 48]
    v_ref = w_t.abs().pow(6).mean(0, keepdim=True).pow(1.0 / 6.0).clamp_min(1e-12)
    v_ref = v_ref / v_ref.mean()
    u_ref = (w_t / v_ref).abs().pow(6).double().mean(1, keepdim=True).pow(1.0 / 6.0).float().clamp_min(1e-12)
    rms_ref = math.sqrt(float((w_t / u_ref / v_ref).square().double().mean().item()))
    u_ref = u_ref * rms_ref
    h0 = utq_encode.damped_gram(h)
    d = h0.diagonal()
    blk_ord = d.view(2, 16).sum(1).argsort(descending=False, stable=True)
    inv_blk_ord = torch.argsort(blk_ord)
    row_ix = (blk_ord[:, None] * 16 + torch.arange(16)[None, :]).reshape(-1)
    inv_row_ix = torch.argsort(row_ix)
    _, lower, piv = utq_encode._factors(h0[row_ix][:, row_ix])
    piv_orig = piv.sqrt()[inv_row_ix]
    p_eff = (0.9 * p_col + 0.1 * p_col.mean()).view(1, 48)
    book = utq_spec.codeword_values(torch.arange(65536)).float()
    book_rms = float(book.square().mean().sqrt().item())
    gref = piv_orig * p_eff.sqrt()
    sample_tiles = utq_encode.pack_tiles(w_t / u_ref / v_ref)
    phys_tiles = utq_encode.pack_tiles(gref * u_ref * v_ref)
    grid = torch.tensor(utq_encode.GAINS, dtype=torch.float32)[:, None, None] * (rms_ref / book_rms)
    g_s = (phys_tiles / phys_tiles.amax(1, keepdim=True).clamp_min(1e-30)).clamp_min(1.0 / 256.0)
    y_s, _ = utq_encode._search(
        backend,
        (sample_tiles[None] / grid).reshape(-1, 256),
        g_s[None].expand(len(utq_encode.GAINS), -1, -1).reshape(-1, 256),
        12,
    )
    tile_err = ((sample_tiles[None] - y_s.view(len(utq_encode.GAINS), -1, 256) * grid) * phys_tiles[None]).double().square().sum(2)
    best_g = float(grid[tile_err.sum(1).argmin()].item())
    u_ref = u_ref * best_g

    wp = w_t[row_ix]
    up = u_ref[row_ix]
    phys_p = utq_encode.pack_tiles(gref[row_ix] * up * v_ref)
    b_p = (phys_p / phys_p.amax(1, keepdim=True).clamp_min(1e-30)).clamp_min(1.0 / 256.0).view(2, 3, 256)
    errors = torch.empty_like(wp)
    codes_p = torch.empty((2, 3, 256), dtype=torch.int16)
    for i in range(16, -1, -16):
        rows = slice(i, i + 16)
        t = wp[rows] + 0.5 * (lower[i + 16:, rows].T @ errors[i + 16:]) if i + 16 < 32 else wp[rows]
        y_st, c_st = utq_encode._search(backend, utq_encode.pack_tiles(t / up[rows] / v_ref), b_p[i // 16], 12)
        z_st = utq_encode.unpack_tiles(y_st, 16)
        codes_p[i // 16] = c_st.view(3, 256)
        errors[rows] = wp[rows] - z_st * up[rows] * v_ref
    trellis_ref = utq_encode._pack(backend, codes_p[inv_blk_ord].reshape(-1, 256).contiguous(), 12, 32, 48)
    assert torch.equal(enc.tensors["ext.trellis"], trellis_ref)


def test_nk_schedule_and_the_head_feedback_cap_compose():
    """nk_schedule gives a dense layer beta 0.75 and an expert 0.5. The chunked head refuses more than 0.5 and records the beta that it used."""
    g = torch.Generator().manual_seed(11)
    w, x = torch.randn(32, 32, generator=g), torch.randn(256, 32, generator=g)
    h = x.T @ x / 256
    dense, _ = utq_encode.nk_schedule(10_000, 32)
    expert, sigma = utq_encode.nk_schedule(10_000, 32, is_moe_expert=True)
    assert (dense, expert) == (0.75, 0.5)
    with pytest.raises(ValueError, match="beta"):
        utq_encode.encode_utq_lm_head(w, h, 6, beta=dense, backend=DeterministicTileBackend())
    enc = utq_encode.encode_utq_lm_head(w, h, 6, beta=expert, sigma_reg=sigma, backend=DeterministicTileBackend())
    assert (enc.beta, enc.sigma_reg) == (expert, sigma)
