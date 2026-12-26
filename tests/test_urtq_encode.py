"""The one URTQ1 encoder (``urtq_encode_fast``): its loop, its pool keys and the Stage 1 wire reads (T-ENC-1).

The backend is a stand-in with the frozen ``pqx_ext.encode`` ABI: its search returns valid rings that depend on each tile alone
(as the real search does), and its packer is an independent port of the reference bit writer. Its codes are not good codes, so
these tests check the arithmetic and the contracts around the search. ``tests/verify_m3_parity.py`` runs the real one."""
from dataclasses import asdict, replace
import math

import numpy as np
import pytest
import torch

from prismaquant import urtq_encode_fast as urtq_encode, urtq_spec
from prismaquant.pqx_cache import PqxCache
from prismaquant.pqx_pool import CacheKey
from prismaquant.pact_campaign_wire import pqx_wires, scored_wires
from prismaquant.pact_campaign_workspace import stage1_space
from prismaquant.tensor_digests import token_ids_int32_sha256
from prismaquant.trace_disjointness import TraceDisjointnessError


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


class TileBackend:
    """Enforces the C++ ABI checks of ``urtq_encode_host.cu``: dtypes, 2-D shapes, contiguity, workspace size and disjoint
    outputs. ``bits`` is the violation that its kernels report in the status word."""
    WORK_PER_TILE = 256 * 4

    def __init__(self, bits=0):
        self.bits, self.launches, self.gains, self.precisions = bits, [], [], set()

    def urtq_codeword_table(self, device):
        return torch.from_numpy(urtq_spec.codeword_table().copy())

    def urtq_trellis_search_workspace_bytes(self, tiles, k2):
        return tiles * self.WORK_PER_TILE

    def urtq_trellis_search(self, x, gain, k2, codes, values, work, *, prev=None, cut=0, affine=False, status=None):
        t = x.shape[0]
        for tensor, dtype in ((x, torch.float32), (gain, torch.float16), (codes, torch.int16), (values, torch.float32)):
            assert tensor.dtype == dtype and tensor.shape == (t, 256) and tensor.is_contiguous()
        assert work.dtype == torch.uint8 and work.ndim == 1 and work.is_contiguous()
        assert work.numel() >= self.urtq_trellis_search_workspace_bytes(t, k2) and status.dtype == torch.int32
        assert _disjoint(x, gain, codes, values, work, status) and prev is None and cut == 0 and torch.isfinite(x).all()
        self.launches.append(t)
        self.gains.append(gain.clone())
        self.precisions.add(torch.backends.mkldnn.matmul.fp32_precision)
        seed = x.mul(1024).round().to(torch.int64).sum(1) & 0x7FFF
        base = torch.arange(8 * k2, dtype=torch.int64)[None, :]
        stream = (((seed[:, None] * 1315423911 + base * 2654435761) & 0xFFFF) - 32768).to(torch.int16)
        windows = urtq_spec.urtq_windows(stream[:, None, :], k2 // 2 if k2 % 2 == 0 else k2 / 2).reshape(t, 256)
        codes.copy_(windows.to(torch.int16))
        values.copy_(urtq_spec.codeword_values(windows).float())
        status |= self.bits

    def urtq_pack(self, windows, k2, out, *, status=None):
        t = windows.shape[0]
        assert windows.dtype == out.dtype == torch.int16 and windows.shape == (t, 256) and out.shape == (t, 8 * k2)
        assert windows.is_contiguous() and out.is_contiguous() and _disjoint(windows, out)
        out.copy_(torch.from_numpy(_pack(windows.numpy().view(np.uint16), k2).copy()))


def _ctx(max_tiles=2048, **options):
    return urtq_encode.DeviceEncoderContext("cpu", backend=TileBackend(**options), max_tiles=max_tiles)


def _case(seed, n=32, k=48, rows=None):
    """A weight ``[N, K]``, its raw input Gram and an output Fisher diagonal."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(rows or 4 * k, k, generator=gen)
    return torch.randn(n, k, generator=gen) * 0.05, x.T @ x, torch.rand(n, generator=gen) + 0.1


def _same(a, b):
    for name in ("ext.trellis", "urtq1", "su", "sv"):
        assert torch.equal(a.tensors[name], b.tensors[name]), name
    assert (a.scale_dtype, a.proxy_error, a.guard, a.beta, a.sigma_reg, a.floored_rows) == (
        b.scale_dtype, b.proxy_error, b.guard, b.beta, b.sigma_reg, b.floored_rows)


def _render(encoded):
    t = encoded.tensors
    return urtq_spec.render_urtq1(t["ext.trellis"], t["su"], t["sv"], encoded.rate)


IDENTITY = dict(source_id="src", encoder_version="pqx_ext-encode-v1")


@pytest.mark.parametrize("rate", urtq_spec.RATES)
def test_encoded_wire_decodes_to_the_operator_the_encoder_scored(rate):
    w, hess, fisher = _case(3)
    ctx, factor = _ctx(), urtq_encode.factor_gram(hess, 192)
    encoded = urtq_encode.encode_urtq_linear(ctx, w, factor, rate, p_out=fisher)
    dtypes = {torch.int16: "I16", torch.int32: "I32", torch.float16: "F16", torch.bfloat16: "BF16"}
    header = {k: dict(dtype=dtypes[v.dtype], shape=list(v.shape)) for k, v in encoded.tensors.items()}
    assert urtq_spec.check_urtq_tensors(header, rate, encoded.scale_dtype, [32, 48]).trellis_shape == (3, 2, 16 * rate)
    assert urtq_spec.URTQ1_MARKER == 0x31515455 and encoded.tensors["urtq1"].numpy().tobytes() == urtq_spec.URTQ1_MARKER.to_bytes(4, "little") and ctx.backend.precisions == {"ieee"}
    w_hat, price = _render(encoded), 0.9 * fisher + 0.1 * fisher.mean()
    e = (w - w_hat).double()
    expected = float((price.double()[:, None] * e * (e @ urtq_encode.damped_gram(hess, factor.sigma_reg).double())).sum())
    # One FP32 GEMM of K = 48 terms: the relative difference is at most 2 K u < 1e-5.
    assert encoded.proxy_error == pytest.approx(expected, rel=1e-5)
    guard = urtq_encode.guard_render(w, w_hat, rate)
    assert encoded.guard == replace(guard, rel_frob=pytest.approx(guard.rel_frob, rel=1e-12),
                                    max_row_rel_frob=pytest.approx(guard.max_row_rel_frob, rel=1e-12))


@pytest.mark.parametrize("max_beta", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("n,k,rate,seeds", [(832, 128, 3, (1, 2)), (784, 64, 3, (4,)), (528, 16, 2.5, (21,))])
def test_a_result_does_not_depend_on_the_column_chunks(n, k, rate, seeds, max_beta):
    """WS-3b R3 A2: the seeds of the audit, whose proxies differed by one ULP between chunk widths, at zero feedback also."""
    for seed in seeds:
        w = torch.randn((n, k), generator=torch.Generator().manual_seed(seed)) * 0.05
        w[7], w[:, 3] = 0.0, 0.0
        factor = urtq_encode.factor_gram(torch.eye(k), 8 * k, max_beta=max_beta)
        whole = urtq_encode.encode_urtq_linear(_ctx(), w, factor, rate)
        assert whole.beta == min(0.75, max_beta)
        for chunk in (256, 512):
            _same(urtq_encode.encode_urtq_linear(_ctx(max_tiles=7), w, factor, rate, col_chunk=chunk, out_device="cpu"), whole)
    with pytest.raises(ValueError, match="multiple of 256"):
        urtq_encode.encode_urtq_linear(_ctx(), w, factor, rate, col_chunk=64)


def test_a_result_does_not_depend_on_the_batch_and_the_batch_adds_no_launch():
    cases = [_case(seed, n=64, k=64, rows=40 + 100 * seed) for seed in range(5)]
    cases[1][0].zero_()  # an expert of zero weights
    cases[2][1].zero_()  # an expert without activation energy
    cases[3][0][:, 5], cases[3][0][9] = 0.0, 0.0  # dead channels
    weights, grams, fishers = map(list, zip(*cases))
    fishers[4] = None
    factors = [urtq_encode.factor_gram(h, 40 + 100 * i, is_moe_expert=True) for i, h in enumerate(grams)]
    batched, single = _ctx(), _ctx()
    out = urtq_encode.encode_urtq_batch(batched, weights, factors, 2.5, p_outs=fishers)
    for w, f, p, got in zip(weights, factors, fishers, out, strict=True):
        _same(got, urtq_encode.encode_urtq_linear(single, w, f, 2.5, p_out=p))
    assert len(single.backend.launches) == 5 * len(batched.backend.launches)
    zero, silent, partly = out[1], out[2], out[3]
    assert not zero.tensors["su"].any() and not zero.tensors["sv"].any() and zero.proxy_error == 0 and not zero.guard.escape
    assert (silent.sigma_reg, silent.beta) == (0.0, 0.5) and silent.tensors["su"].all()
    su, sv = partly.tensors["su"], partly.tensors["sv"]
    assert su[5] == 0 and sv[9] == 0 and (su[torch.arange(64) != 5] != 0).all() and (sv[torch.arange(64) != 9] != 0).all()


def test_the_search_uses_the_exact_omega_of_the_scheduled_feedback():
    w, hess, fisher = _case(5, n=16, k=48)
    ctx, factor = _ctx(), urtq_encode.factor_gram(hess, 192)
    assert (factor.beta, factor.sigma_reg) == (0.75, 0.1)
    urtq_encode.encode_urtq_linear(ctx, w, factor, 4, p_out=fisher)
    h = urtq_encode.damped_gram(hess, 0.1)
    order = torch.argsort(hess.diagonal().view(3, 16).sum(1), stable=True)
    rows = (order[:, None] * 16 + torch.arange(16)).flatten()
    chol, lower, _ = urtq_encode._factors(h[rows][:, rows])
    omega = urtq_encode.exact_omega(chol, lower, 0.75)
    # The first search after the gain grid is the last encode position. Oracle: sqrt(omega p) u v over its tile maximum.
    wt = w.T.double()
    v = wt.pow(6).mean(0).pow(1 / 6)
    v = v / v.mean()
    u = (wt / v).pow(6).mean(1).pow(1 / 6)
    price = 0.9 * fisher.double() + 0.1 * fisher.double().mean()
    gain = omega[32:].double().sqrt() * u[rows[32:], None] * v * price.sqrt()
    expected = urtq_encode.pack_tiles((gain / gain.max()).clamp_min(2.0 ** -8).float()).view(1, 256)
    assert torch.allclose(ctx.backend.gains[1].float(), expected, rtol=2 ** -9, atol=0)


def test_a_cold_expert_blends_its_prior_and_a_dense_input_has_none():
    _, hess, _ = _case(8, k=32, rows=6)
    prior = _case(9, k=32)[1]
    blended = urtq_encode.factor_gram(hess, 6, is_moe_expert=True, prior=prior)
    expected = urtq_encode.damped_gram(urtq_encode.shrink_cold_expert_gram(hess, prior, 6))
    assert torch.equal(blended.h, expected) and (blended.beta, blended.sigma_reg) == (0.5, 0.025)
    assert urtq_encode.factor_gram(hess, 6, is_moe_expert=True).sigma_reg == 1.0
    with pytest.raises(ValueError, match="routed expert"):
        urtq_encode.factor_gram(hess, 6, prior=prior)


def test_the_head_caps_its_feedback_streams_and_stays_on_the_host():
    w, hess, fisher = _case(11, n=768, k=32, rows=640)
    head = urtq_encode.encode_urtq_lm_head(_ctx(), w, hess, 640, p_out=fisher, col_chunk=256)
    assert (head.rate, head.beta, head.sigma_reg) == (6, 0.5, 0.025)
    assert all(t.device.type == "cpu" for t in head.tensors.values())
    factor = urtq_encode.factor_gram(hess, 640, max_beta=0.5)
    _same(head, urtq_encode.encode_urtq_linear(_ctx(), w, factor, 6, p_out=fisher))
    assert urtq_spec.urtq_linear_bytes(2560, 151936, 6).resident_bytes == 292_026_112  # an untied Qwen3-4B head


def test_a_gated_ffn_encodes_in_the_anticlustered_basis():
    gen = torch.Generator().manual_seed(13)
    gate, up, down = (torch.randn(shape, generator=gen) for shape in ((64, 32), (64, 32), (32, 64)))
    hess_in, hess_down = _case(14, k=32)[1], _case(15, k=64)[1]
    p_gate, p_up = torch.rand(64, generator=gen), torch.rand(64, generator=gen)
    perm, *encoded = urtq_encode.encode_urtq_gated_ffn(_ctx(), gate, up, down, hess_in, hess_down, 192, 3, p_gate=p_gate, p_up=p_up)
    assert torch.equal(perm, urtq_encode.ffn_anticluster_permutation(p_gate / p_gate.mean() + p_up / p_up.mean()))
    shared = urtq_encode.factor_gram(hess_in, 192)
    _same(encoded[0], urtq_encode.encode_urtq_linear(_ctx(), gate[perm], shared, 3, p_out=p_gate[perm]))
    _same(encoded[1], urtq_encode.encode_urtq_linear(_ctx(), up[perm], shared, 3, p_out=p_up[perm]))
    inner = urtq_encode.factor_gram(hess_down[perm][:, perm], 192)
    _same(encoded[2], urtq_encode.encode_urtq_linear(_ctx(), down[:, perm], inner, 3))


def test_the_scales_stay_exact_where_a_sixth_power_underflows_fp32():
    w = torch.empty(32, 16)
    w[:, :8], w[:, 8:] = 2.0 ** -26, 2.0 ** -27
    encoded = urtq_encode.encode_urtq_linear(_ctx(), w, urtq_encode.factor_gram(torch.eye(16), 512), 2.5)
    assert torch.isfinite(_render(encoded)).all() and encoded.tensors["su"].all() and encoded.tensors["sv"].all()
    a, b = (urtq_encode.encode_urtq_linear(_ctx(), s * _case(2)[0], urtq_encode.factor_gram(_case(2)[1], 192), 6) for s in (1, 16))
    assert torch.equal(a.tensors["ext.trellis"], b.tensors["ext.trellis"]) and b.proxy_error == pytest.approx(256 * a.proxy_error, rel=1e-4)


def test_invalid_inputs_and_backend_violations_fail_closed():
    w, hess, _ = _case(12)
    factor = urtq_encode.factor_gram(hess, 192)
    with pytest.raises(ValueError, match="nonfinite weight"):
        urtq_encode.encode_urtq_linear(_ctx(), w.index_fill(0, torch.tensor([3]), math.nan), factor, 4)
    asymmetric, negative = hess.clone(), hess.clone()
    asymmetric[0, 1] += 10.0
    negative[2, 2] = -1.0
    for bad in (hess.index_fill(1, torch.tensor([1]), math.inf), asymmetric, negative):
        with pytest.raises(ValueError, match="input Gram"):
            urtq_encode.factor_gram(bad, 192)
    with pytest.raises(urtq_spec.UrtqUnalignedShard):
        urtq_encode.encode_urtq_linear(_ctx(), w[:24], factor, 4)
    with pytest.raises(ValueError, match="different input width"):
        urtq_encode.encode_urtq_linear(_ctx(), w[:, :32], factor, 4)
    with pytest.raises(ValueError, match="one factor"):
        urtq_encode.encode_urtq_batch(_ctx(), [w, w], [factor], 4)
    with pytest.raises(ValueError, match="URTQ1 rate"):
        urtq_encode.encode_urtq_linear(_ctx(), w, factor, 7.5)
    with pytest.raises(RuntimeError, match="status 0x2"):
        urtq_encode.encode_urtq_linear(_ctx(bits=2), w, factor, 4)

    class Partial(TileBackend):
        urtq_pack = None
    with pytest.raises(ValueError, match="urtq_pack"):
        urtq_encode.DeviceEncoderContext("cpu", backend=Partial())

    class Other(TileBackend):
        def urtq_codeword_table(self, device):
            return super().urtq_codeword_table(device) * 2
    with pytest.raises(RuntimeError, match="codeword table"):
        urtq_encode.DeviceEncoderContext("cpu", backend=Other())


def test_nk_schedule_bands():
    # Dense layer bands (cap beta=0.75, monotonic sigma).
    assert urtq_encode.nk_schedule(48, 48) == (0.75, 1.0)
    assert urtq_encode.nk_schedule(96, 48) == (0.75, 0.3)
    assert urtq_encode.nk_schedule(192, 48) == (0.75, 0.1)
    assert urtq_encode.nk_schedule(524288, 2048) == (0.75, urtq_encode.SIGMA_REG)
    # Routed MoE expert bands (cap beta=0.5 across all regimes, strong crossing damping).
    assert urtq_encode.nk_schedule(512, 512, is_moe_expert=True) == (0.5, 1.0)
    assert urtq_encode.nk_schedule(4096, 512, is_moe_expert=True) == (0.5, 0.3)
    assert urtq_encode.nk_schedule(65536, 512, is_moe_expert=True) == (0.5, urtq_encode.SIGMA_REG)
    for bad in ((-1, 48, False), (True, 48, False), (48, 0, False), (48, 48, 1)):
        with pytest.raises(ValueError, match="nk_schedule"):
            urtq_encode.nk_schedule(bad[0], bad[1], is_moe_expert=bad[2])


def _pool(seed, units, rates, **options):
    cases = {unit: _case(seed + i, *shape) for i, (unit, shape) in enumerate(units.items())}
    weights, grams, fishers = ({u: c[i] for u, c in cases.items()} for i in range(3))
    rows = dict(encode_rows=torch.tensor([[1, 2, 3], [4, 5, 6]]), fit_rows=torch.tensor([[7, 8, 9], [1, 2, 4]]))
    call = dict(sample_counts={u: 4 * shape[1] for u, shape in units.items()}, **rows, **IDENTITY) | options
    return weights, urtq_encode.encode_pool(_ctx(), weights, grams, rates, fishers=fishers, **call)


def test_encoder_rows_are_disjoint_and_one_pool_identity_spans_every_rate():
    """T-ENC-1."""
    units = {"a": (32, 48), "b": (16, 32)}
    with pytest.raises(TraceDisjointnessError, match="rows"):
        _pool(1, units, (2,), fit_rows=torch.tensor([[4, 5, 6]]))
    _, pool = _pool(1, units, (1, 1.5, 4.5, 6.5))
    assert sorted(pool) == sorted((u, urtq_spec.format_urtq_name(r)) for u in units for r in (1, 1.5, 4.5, 6.5))
    recipe = lambda k: k.out_scales_mode.rpartition("_")[0]  # The last part is the digest of the unit's statistics.
    identity = {(k.source_id, k.cal_id, k.encoder_version, k.sigma_reg, k.seed, recipe(k), k.precision,
                 k.codebook, k.quant_format, k.scale_fit) for k, _ in pool.values()}
    cal_id = token_ids_int32_sha256([torch.tensor([[1, 2, 3], [4, 5, 6]])])  # The encoder draw, by its token rows.
    assert identity == {("src", cal_id, "pqx_ext-encode-v1", 0.1, 0, "als2_b0.75_fisher_floor0.01", "ieee_fp32", "urtq1_cubic",
                         "urtq1", "encoder")}
    assert len({k.path for k, _ in pool.values()}) == len(pool)
    assert len({k.out_scales_mode for k, _ in pool.values()}) == len(units)  # One digest for each unit, at every rate.
    _, pool = _pool(1, units, (4,), sample_counts={"a": 48, "b": 512}, moe_units=("a",))
    keys = {u: k for (u, _), (k, _) in pool.items()}
    assert (keys["a"].sigma_reg, recipe(keys["a"])) == (1.0, "als2_b0.5_fisher_floor0.01")
    assert (keys["b"].sigma_reg, recipe(keys["b"])) == (0.025, "als2_b0.75_fisher_floor0.01")
    with pytest.raises(ValueError, match="sample_counts"):
        _pool(1, units, (4,), sample_counts={"a": 48})


def test_pool_key_names_the_gram_and_fisher_of_the_unit(tmp_path):
    """Two token scopes of the same encoder rows give other statistics: other keys, and no silent reuse of the first entry."""
    weight, gram, fisher = _case(1, 32, 48)[:3]
    rows = dict(encode_rows=torch.tensor([[1, 2, 3]]), fit_rows=torch.tensor([[7, 8, 9]]))

    def encode(gram, fisher, count=192):
        pool = urtq_encode.encode_pool(_ctx(), {"a": weight}, {"a": gram}, (4,), sample_counts={"a": count}, fishers={"a": fisher},
                                      **rows, **IDENTITY)
        return pool["a", urtq_spec.format_urtq_name(4)]

    key, encoded = encode(gram, fisher)
    assert encode(gram.clone(), fisher.clone())[0] == key
    others = [encode(gram, fisher.flip(0)), encode(gram * 1.5, fisher), encode(gram, fisher, count=193), encode(gram, None)]
    assert len({key, *(k for k, _ in others)}) == 5 and {k.cal_id for k, _ in others} == {key.cal_id}
    assert "_p1_" in others[-1][0].out_scales_mode and "_fisher_floor0.01_" in key.out_scales_mode
    cache = PqxCache(tmp_path)
    cache.put_tensors(key, encoded.tensors)
    for other, planes in others:
        with pytest.raises(ValueError, match="different PQX cache entry"):
            cache.put_tensors(other, planes.tensors)


def test_stage1_reads_renders_and_judges_an_urtq1_pool_entry(tmp_path):
    weights, pool = _pool(5, {"a": (32, 48)}, (4,))
    (key, encoded), = pool.values()
    cache = PqxCache(tmp_path)
    cache.put_tensors(key, encoded.tensors)
    pin = cache.get(key)
    fmt = urtq_spec.format_urtq_name(4)
    catalog = {fmt: {"a": dict(cache_key=asdict(key), file=key.path, size=pin["size"])}}
    space = stage1_space({"a": weights["a"].bfloat16()}, catalog[fmt], cuda=True, sigma_bytes=0, graph_bytes=0)
    renders, cells = pqx_wires(weights, [fmt], tmp_path, catalog)
    assert space.renders == renders["a", fmt].nbytes == 4 * 32 * 48
    assert space.decode >= 44 * 32 * 48 + urtq_spec.urtq_linear_bytes(48, 32, 4, has_bias=True).resident_bytes
    assert renders["a", fmt].dtype == torch.float32 and torch.equal(renders["a", fmt], _render(encoded))
    assert cells["a"][fmt]["cache_path"] == key.path
    # The verdict of the encoder and of Stage 1 is one: the stand-in codes are random, so this cell escapes. The render of an
    # absent expert is discarded, not its verdict.
    guard = cells["a"][fmt]["guard"]
    assert encoded.guard.escape and guard["reasons"] == list(encoded.guard.reasons)
    assert guard["rel_frob"] == pytest.approx(encoded.guard.rel_frob, rel=1e-12)
    assert pqx_wires({"a": weights["a"]}, [fmt], tmp_path, catalog, header_only=True) == ({}, cells)
    with pytest.raises(ValueError, match="wire health"):
        scored_wires(weights, [fmt], tmp_path, catalog, {}, {})
    # A 100% relative error with positive cosine still gets the independent Stage 3 escape verdict.
    escaped, records = scored_wires({"a": renders["a", fmt] / 2}, [fmt], tmp_path, catalog, {}, {})
    assert torch.equal(escaped["a", fmt], _render(encoded))
    assert records["a"][fmt] == cells["a"][fmt] | dict(guard=dict(rel_frob=1., max_row_rel_frob=1., reasons=["rel_frob"]))
    clean = scored_wires({"a": renders["a", fmt] * 1.01}, [fmt], tmp_path, catalog, {}, {})[1]["a"][fmt]["guard"]
    assert clean["reasons"] == [] and clean["rel_frob"] == pytest.approx(0.01 / 1.01, rel=1e-3)
    wrong = {fmt: {"a": dict(catalog[fmt]["a"], cache_key=asdict(replace(key, rate=4.5)))}}
    with pytest.raises(ValueError):
        scored_wires({"a": weights["a"]}, [fmt], tmp_path, wrong, {}, {})
    with pytest.raises((ValueError, FileNotFoundError)):
        scored_wires({"a": weights["a"][:, :32]}, [fmt], tmp_path, catalog, {}, {})


def test_scale_storage_balances_in_fp16_or_escalates_to_bf16():
    u, v = torch.tensor([2. ** -3, 3., 0.]), torch.tensor([2. ** 18, 5., 7.])
    su, sv, dtype = urtq_encode.store_scales(u, v)
    assert dtype == "fp16" and su.dtype == sv.dtype == torch.float16 and su[2] == 0
    product = su.double()[:, None] * sv.double()
    # Two FP16 roundings of relative size 2^-11 each.
    assert torch.allclose(product, u.double()[:, None] * v.double(), rtol=2 * 2 ** -11 + 2 ** -22, atol=0)
    su, sv, dtype = urtq_encode.store_scales(torch.tensor([2. ** -20, 2. ** 10]), torch.tensor([1., 1.]))
    assert dtype == "bf16" and su.dtype == torch.bfloat16
    assert urtq_spec.required_tokens(dtype) == {"urtq1", "custom_rotation", "bf16_scales"}
    assert urtq_spec.leaf_descriptor(4.5, dtype)["quant_format"] == "urtq1"
    with pytest.raises(ValueError, match="BF16 range"):
        urtq_encode.store_scales(torch.tensor([1e-300, 1.], dtype=torch.float64), torch.tensor([1., 1.]))


def test_cache_key_keeps_legacy_text_and_names_folds():
    strict = CacheKey("u", 3, "mul1", "s", "c", "v", 0.0, 0, "refit", "ieee_fp32")
    assert "scale_fit" not in strict.text() and strict.path == "u/EXL3_K3-ieee_fp32.safetensors"
    folded = replace(strict, scale_fit="kl_kfac_full")
    assert "kl_kfac_full" in folded.text() and folded.path == "u/EXL3_K3-kl_kfac_full-ieee_fp32.safetensors"
    urtq = CacheKey("u", 6.5, "urtq1_cubic", "s", "c", "v", 0.0, 0, "refit", "ieee_fp32", quant_format="urtq1")
    assert urtq.path == "u/URTQ1_KA6_MAAAA_fp16-ieee_fp32.safetensors" and '"scale_fit"' in urtq.text()
    for bad in (dict(codebook="mul1"), dict(rate=7.5), dict(scale_fit="other"), dict(period16_mask=0xAAAA)):
        with pytest.raises(ValueError):
            replace(urtq, **bad)


def test_store_scales_refuses_unverified_zeros_and_sign_changes():
    live = torch.tensor([True, True])
    with pytest.raises(ValueError, match="unverified"):
        urtq_encode.store_scales(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0]), live, live)
    su, sv, dtype = urtq_encode.store_scales(torch.tensor([1.0, -2.0]), torch.tensor([3.0, 4.0]), live, live)
    assert dtype == "fp16" and su[1] < 0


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
    h_scored = urtq_encode.nearmiss_gram(z, p, routed_mask=routed_mask, router_scores=scores, top_m=4)
    chosen_scored = [3, 8, 7, 1]
    expected_scored = torch.einsum("ti,tj,t->ij", z[chosen_scored].double(), z[chosen_scored].double(), p[chosen_scored].double() ** 2)
    assert torch.allclose(h_scored.double(), expected_scored, rtol=0, atol=2 ** -20 * float(expected_scored.abs().max()))
    assert torch.equal(h_scored, h_scored.T)

    # Without router_scores, rank unrouted rows by router_prob: row 7 (0.85), row 1 (0.5), row 5 (0.5), row 4 (0.4).
    h_prob = urtq_encode.nearmiss_gram(z, p, routed_mask=routed_mask, top_m=4)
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
            urtq_encode.nearmiss_gram(bad_z, bad_p, routed_mask=bad_mask, top_m=bad_m)
    with pytest.raises(ValueError, match="router_scores"):
        urtq_encode.nearmiss_gram(z, p, routed_mask=routed_mask, router_scores=scores.bool(), top_m=4)


def test_shrink_cold_expert_gram_follows_empirical_bayes_and_fails_closed():
    gen = torch.Generator().manual_seed(19)
    k = 16
    a = torch.randn(8, k, generator=gen)
    b = torch.randn(32, k, generator=gen)
    h_obs, h_prior = (a.T @ a) * 3.0, (b.T @ b) * 0.25
    # Zero visits or silent observed Gram returns the prior exactly.
    assert torch.allclose(urtq_encode.shrink_cold_expert_gram(h_obs, h_prior, 0), h_prior, atol=1e-6)
    assert torch.allclose(urtq_encode.shrink_cold_expert_gram(torch.zeros(k, k), h_prior, 5), h_prior, atol=1e-6)
    # Silent prior preserves the observed Gram.
    assert torch.allclose(urtq_encode.shrink_cold_expert_gram(h_obs, torch.zeros(k, k), 5), h_obs, atol=1e-6)
    # At n_observed == K, alpha = 0.5 exactly on trace-K normalized Grams.
    mid = urtq_encode.shrink_cold_expert_gram(h_obs, h_prior, k)
    obs_norm = h_obs.double() * (k / float(h_obs.double().diagonal().sum()))
    prior_norm = h_prior.double() * (k / float(h_prior.double().diagonal().sum()))
    expected_mid = (0.5 * obs_norm + 0.5 * prior_norm).float()
    assert torch.allclose(mid, expected_mid, rtol=1e-6, atol=1e-6)
    assert float(mid.diagonal().sum()) == pytest.approx(float(k), rel=1e-5)
    assert torch.equal(mid, mid.T)
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="n_observed"):
            urtq_encode.shrink_cold_expert_gram(h_obs, h_prior, bad)
    with pytest.raises(ValueError, match="shape mismatch"):
        urtq_encode.shrink_cold_expert_gram(h_obs, torch.eye(8), 4)


def test_ffn_anticluster_permutation_spreads_hot_units_and_preserves_exact_ffn_output():
    n_tiles, tile = 6, 16
    width = n_tiles * tile
    # Six hot channels (1000.0) plus 90 linear cold channels: every tile must receive exactly one hot channel.
    importance = torch.linspace(1.0, 2.0, width)
    hot_indices = torch.tensor([0, 1, 2, 3, 4, 5])
    importance[hot_indices] = 1000.0
    perm = urtq_encode.ffn_anticluster_permutation(importance, tile=tile)
    assert perm.dtype == torch.long and torch.equal(torch.sort(perm).values, torch.arange(width))
    tiled = importance[perm].reshape(n_tiles, tile)
    assert ((tiled >= 1000.0).sum(dim=1) == 1).all()
    # Snake reversal balances per-tile sums across tiles strictly tighter than un-snaked striding.
    linear = torch.arange(width, 0, -1, dtype=torch.float64)
    snake_sums = linear[urtq_encode.ffn_anticluster_permutation(linear, tile=tile)].reshape(n_tiles, tile).sum(dim=1)
    assert float(snake_sums.max() - snake_sums.min()) == 0.0

    # Exact functional identity on gated SwiGLU FFN and Gram conjugation equivariance.
    gen = torch.Generator().manual_seed(23)
    h_dim = 32
    wg = torch.randn(width, h_dim, dtype=torch.float64, generator=gen)
    wu = torch.randn(width, h_dim, dtype=torch.float64, generator=gen)
    wd = torch.randn(h_dim, width, dtype=torch.float64, generator=gen)
    x = torch.randn(12, h_dim, dtype=torch.float64, generator=gen)
    wg_p, wu_p, wd_p = urtq_encode.permute_gated_ffn(wg, wu, wd, perm)
    y_orig = torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x, wg)) * torch.nn.functional.linear(x, wu), wd)
    y_perm = torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x, wg_p)) * torch.nn.functional.linear(x, wu_p), wd_p)
    assert torch.allclose(y_perm, y_orig, rtol=1e-12, atol=1e-12)

    z = torch.randn(40, width, generator=gen)
    gram = (z.T @ z).float()
    assert torch.allclose(urtq_encode.permute_gram(gram, perm), z[:, perm].T @ z[:, perm], rtol=1e-5, atol=1e-5)

    for bad_imp in (torch.ones(15), torch.tensor([-1.0] * 16), torch.tensor([float("nan")] * 16), torch.ones(16, dtype=torch.bool)):
        with pytest.raises(ValueError, match="anti-clustering"):
            urtq_encode.ffn_anticluster_permutation(bad_imp, tile=16)
    bad_perm = perm.clone()
    bad_perm[1] = bad_perm[0]
    with pytest.raises(ValueError, match="bijection"):
        urtq_encode.permute_gated_ffn(wg, wu, wd, bad_perm)
    bad_wg = wg.clone()
    bad_wg[0, 0] = float("nan")
    with pytest.raises(ValueError, match="gated FFN weight shapes"):
        urtq_encode.permute_gated_ffn(bad_wg, wu, wd, perm)


def test_exact_omega_matches_direct_inverse_and_quadratic_error_identity():
    gen = torch.Generator().manual_seed(29)
    m = 48
    x = torch.randn(96, m, generator=gen, dtype=torch.float64)
    h = (x.T @ x + 0.05 * torch.eye(m, dtype=torch.float64)).float()
    chol, lower, piv = urtq_encode._factors(h)

    # Exact boundaries: beta=0 -> diag(H), beta=1 -> block LDL pivot.
    assert torch.allclose(urtq_encode.exact_omega(chol, lower, 0.0).flatten(), h.diagonal(), rtol=1e-5, atol=1e-5)
    assert torch.allclose(urtq_encode.exact_omega(chol, lower, 1.0), piv, rtol=1e-5, atol=0)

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
        actual = urtq_encode.exact_omega(chol, lower, beta)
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
            urtq_encode.exact_omega(chol, lower, bad_beta)
    with pytest.raises(ValueError, match="exact_omega"):
        urtq_encode.exact_omega(torch.eye(15), torch.eye(15), 0.5)
