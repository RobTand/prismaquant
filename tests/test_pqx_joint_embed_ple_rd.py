"""CPU lookup allocation. Each test needs one core and less than 1 GiB."""
from fractions import Fraction
from itertools import product
import json
import re

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from vllm_pqx import ring, runtime_contract as rc
from vllm_pqx.spec import load_and_validate_checkpoint

from prismaquant import mul1_ring_encode as enc, pact_embedding, pqx_spec as spec, pqx_tiered_solve as tier
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_campaign_io import read_pin, write
from prismaquant.pact_campaign_mixed import pqx_codec
from prismaquant.pact_campaign_prices import assemble_pqx_prices
from prismaquant.pact_v2_binder import WorkloadCaps, bind_pqx_problem, replay_pareto_v2, solve_and_publish_v2
from prismaquant.pqx_compile import compile_pqx_checkpoint
from prismaquant.pqx_embed_ple_pricing import (
    embed_tokens_candidate_menu, kl_surrogate_embed_tokens, kl_surrogate_ple, ple_candidate_menu,
    price_embed_tokens_unit, price_multi_ple_sidecar, price_ple_unit,
)
from prismaquant.pqx_native_encode import render_native_pqx_weight
from prismaquant.pqx_release_compiler import build_physical_owner_map
from prismaquant.pqx_schedule import pqx_assignment_payload_bytes, pqx_cohorts, pqx_schedule_info, validate_pqx_assignment
from prismaquant.pqx_topology import pool_roster_sha256
from prismaquant.urtq_spec import format_urtq_name, render_urtq1
from tests.pqx_dsv41_fixtures import campaign, make_plan, solve, source_tensors, text_config, write_source
from tests.pqx_release_fixtures import CONFIG, PRIVATE

EMBED, HOST = "model.embed_tokens", "BF16_HOST"
K4, K6, K8 = "MUL1_RING_K4", "MUL1_RING_K6", "MUL1_RING_K8"
UMA = ("BF16", K4, K6, K8)


def _independent_ple_decode(trellis: torch.Tensor, k: int, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent reference reader from packed I16 words without calling mul1_ring_encode's decoder."""
    raw = trellis.numpy().view(np.uint16)
    scales = raw[:, 0].view(np.float16).astype(np.float32)
    payload = raw[:, 1:]
    out_f16 = np.empty((len(raw), dim), dtype=np.float16)
    out_f32 = np.empty((len(raw), dim), dtype=np.float32)
    mask = (1 << k) - 1
    cb_scale = np.uint16(enc.CB_SCALE_FP16_BITS).view(np.float16).astype(np.float32)
    cb_bias = np.uint16(enc.CB_BIAS_FP16_BITS).view(np.float16).astype(np.float32)
    for r in range(len(raw)):
        words = payload[r]
        n_words = len(words)
        syms = []
        for i in range(dim):
            bit = i * k
            w0 = int(words[bit // 16])
            w1 = int(words[(bit // 16 + 1) % n_words])
            syms.append(((w0 | (w1 << 16)) >> (bit % 16)) & mask)
        for i in range(dim):
            state = 0
            for shift in range(0, 16, k):
                state |= syms[(i - shift // k) % dim] << shift
            state &= 0xFFFF
            h = (state * spec.MUL1_MULTIPLIER) & 0xFFFFFFFF
            z = (h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + (h >> 24)
            cw = np.float16(np.float32(1024 + z) * cb_scale + cb_bias)
            val = np.float32(cw) * scales[r]
            out_f32[r, i] = val
            out_f16[r, i] = np.float16(val)
    return torch.from_numpy(out_f16), torch.from_numpy(out_f32)


def test_names_and_menus():
    for key in ("HOST_BF16_FORMAT", "UMA_HOST_REFUSAL", "UNDECLARED_HOST_REFUSAL"):
        assert getattr(spec, key) == getattr(pact_embedding, key)
    assert pqx_codec(K4) == pqx_codec(K6 + "_STREAMED") == "mul1_ring"
    assert pqx_codec(HOST) == "bf16_host"
    for memory in (True, None, False):
        extra = (HOST,) if memory is False else ()
        assert embed_tokens_candidate_menu(unified_memory=memory) == ple_candidate_menu(unified_memory=memory) == UMA + extra
        assert embed_tokens_candidate_menu(unified_memory=memory, tied=True) == ("BF16",)
        assert ple_candidate_menu(unified_memory=memory, streamed=True) == tuple(f + "_STREAMED" for f in UMA[1:]) + extra
    for menu in (embed_tokens_candidate_menu, ple_candidate_menu):
        for formats in ([], [K6, K6], ["MUL1_RING_K9"], ["BF16_STREAMED"], ["FP8_E4M3"]):
            with pytest.raises(ValueError):
                menu(unified_memory=False, formats=formats)
        with pytest.raises(ValueError):
            menu(unified_memory=0)


@pytest.mark.parametrize("dim", (16, 48, 256))
@pytest.mark.parametrize("k", range(1, 9))
def test_ple_ring(k, dim):
    w = torch.randn(3, dim, generator=torch.Generator().manual_seed(k))
    w[1] *= 2 ** -20
    w[2] *= 2 ** -60
    t = enc.encode_mul1_ring_ple(w, k, chunk_rows=2)
    assert t[0].any() and 0 < t[1, 0] < 1024 and not t[2].any()
    for streamed in (False, True):
        fmt = spec.format_mul1_ring_name(k, streamed=streamed)
        assert spec.parse_mul1_ring_ple_format_name(fmt) == (k, streamed)
        p = spec.pqx_ngram_bytes(3, dim, k, streamed=streamed)
        assert p.disk_bytes == t.nbytes and p.resident_bytes == (0 if streamed else t.nbytes)
    ref_f16, ref_f32 = _independent_ple_decode(t, k, dim)
    assert torch.equal(enc.decode_mul1_ring_ple(t, k, dim, dtype=torch.half).view(torch.uint8), ref_f16.view(torch.uint8))
    assert torch.equal(enc.decode_mul1_ring_ple(t, k, dim), ref_f16.bfloat16())
    assert torch.equal(enc.decode_mul1_ring_ple(t, k, dim, dtype=torch.float32).view(torch.uint8), ref_f32.view(torch.uint8))


def test_ple_wrapped_join_and_scale_refit():
    """Exact circular K=8 optimum oracle on short widths kills warm-up=1 and single-iteration regressions."""
    book = enc._book().numpy()
    for dim, bound in ((16, 1.15), (32, 1.03)):
        w = torch.randn(2, dim, generator=torch.Generator().manual_seed(6582 + dim))
        t = enc.encode_mul1_ring_ple(w, 8)
        dec = enc.decode_mul1_ring_ple(t, 8, dim, dtype=torch.float32)
        scale = t[:, 0].view(torch.float16).float().numpy()
        # Exact all-start-state circular DP at the chosen FP16 scale (256 boundary states for K=8).
        for row in range(len(w)):
            y = (w[row].numpy() / scale[row]).astype(np.float32)
            # Transition matrix: dp[s0, s] = min cost starting at s0, currently at state s.
            dp = np.full((256, 256), np.inf, dtype=np.float64)
            np.fill_diagonal(dp, 0.0)
            for val in y:
                step = (book.reshape(256, 256) - val) ** 2
                dp = np.min(dp[:, :, None] + step[None, :, :], axis=1)
            opt_err = float(np.min(np.diag(dp)) * (scale[row] ** 2))
            got_err = float((dec[row] - w[row]).square().sum().item())
            assert got_err <= opt_err * bound + 1e-6
    # Verify scale_iters=2 strictly improves or matches scale_iters=1 on an outlier-heavy row.
    skew = torch.tensor([[6.0] + [0.05] * 31], dtype=torch.float32)
    e1 = (enc.decode_mul1_ring_ple(enc.encode_mul1_ring_ple(skew, 4, scale_iters=1), 4, 32, dtype=torch.float32) - skew).square().sum()
    e2 = (enc.decode_mul1_ring_ple(enc.encode_mul1_ring_ple(skew, 4, scale_iters=2), 4, 32, dtype=torch.float32) - skew).square().sum()
    assert e2 < e1


def test_quadratic_errors_in_nats_per_token():
    g = torch.Generator().manual_seed(9)
    a, b = torch.randn(2, 3, 16, generator=g, dtype=torch.double)
    p = torch.tensor([0.5, 0.375, 0.125], dtype=torch.double)
    x = torch.randn(5, 16, generator=g, dtype=torch.double)
    f = torch.rand(3, 16, generator=g, dtype=torch.double)
    for fn, hits in ((kl_surrogate_embed_tokens, p), (kl_surrogate_embed_tokens, p * 2.4),
                     (kl_surrogate_ple, p * 1.4), (kl_surrogate_ple, p * 2.3),
                     (kl_surrogate_ple, p * 14.4), (kl_surrogate_ple, p / 4)):
        assert fn(a, a, hits, hessian=x.T @ x) == fn(a, a, hits, diag_fisher=f) == 0.
        for args, mats in [(dict(hessian=x.T @ x), [x.T @ x] * 3), (dict(diag_fisher=f[0]), [f[0].diag()] * 3),
                           (dict(diag_fisher=f), [row.diag() for row in f])]:
            expected = sum(q * (d @ h @ d) for q, d, h in zip(hits, b - a, mats)) / 2
            assert abs(fn(a, b, hits, **args) - expected.item()) < 1e-12


def test_completion_masked_exact_kl_large_chunk_and_sparse_active():
    """Exact Gaussian KL with completion masking (24 input positions / 10 scored targets), >2^20 chunking, and 0-hit skip."""
    g = torch.Generator().manual_seed(65820)
    # 24 input positions feed 10 scored targets -> total hits per scored target = 2.4 (embed) and 14.4 (6-head PLE).
    vocab, dim, n_pos, n_scored = 8, 16, 24, 10
    toks = torch.randint(0, vocab, (n_pos,), generator=g)
    counts = torch.bincount(toks, minlength=vocab).double()
    hits_per_scored = counts / n_scored
    assert abs(hits_per_scored.sum().item() - 2.4) < 1e-12
    # Each position independently maps embedding e_t -> Gaussian mean A e_t (unit variance), so exact KL per scored target
    # is (1 / n_scored) * sum_{pos} 0.5 * ||A (e'_pos - e_pos)||^2 = 0.5 * sum_v hits_per_scored[v] * d_v^T (A^T A) d_v.
    a_mat = torch.randn(6, dim, generator=g, dtype=torch.double) / 4
    w0 = torch.randn(vocab, dim, generator=g, dtype=torch.double)
    w1 = w0 + 1e-2 * torch.randn(vocab, dim, generator=g, dtype=torch.double)
    exact_kl = sum(0.5 * (a_mat @ (w1[t] - w0[t])).square().sum().item() for t in toks) / n_scored
    got_embed = kl_surrogate_embed_tokens(w0, w1, hits_per_scored, hessian=a_mat.T @ a_mat)
    assert abs(got_embed - exact_kl) < 1e-12
    got_ple = kl_surrogate_ple(w0, w1, hits_per_scored * 6, hessian=a_mat.T @ a_mat)
    assert abs(got_ple - 6 * exact_kl) < 1e-12

    # > 2^20 elements (4100 * 256 = 1,049,600) where only row 4099 (second chunk) differs.
    big0 = torch.zeros(4100, 256, dtype=torch.bfloat16)
    big1 = big0.clone()
    big1[4099] = 1.0
    big_p = torch.full((4100,), 1.0 / 4100, dtype=torch.double)
    expected_big = 0.5 * (1.0 / 4100) * 256.0
    assert abs(kl_surrogate_embed_tokens(big0, big1, big_p, diag_fisher=torch.ones(256)) - expected_big) < 1e-12

    # Sparse hits: only 3 of 10 rows hit -> pricing skips unhit rows (even ones above FP16_MAX) and matches active rows bit-for-bit.
    w_emb = (torch.randn(10, 256, generator=g) / 8).bfloat16()
    w_emb_guarded = w_emb.clone()
    w_emb_guarded[0] = 1e5  # finite in BF16, exceeds FP16_MAX if encoded -> proves unhit row 0 is never encoded
    sparse_p = torch.zeros(10, dtype=torch.double)
    sparse_p[[1, 4, 8]] = torch.tensor([1.0, 0.8, 0.6], dtype=torch.double)
    seen_embed = []

    def count_backend(norm, k):
        seen_embed.append(len(norm))
        return enc._viterbi(norm, k)

    _, p_sparse = price_embed_tokens_unit(EMBED, w_emb_guarded, unified_memory=True, formats=[K6], seed=7,
                                          token_probs=sparse_p, diag_fisher=torch.ones(256), backend=count_backend)
    assert 3 <= sum(seen_embed) <= 6
    _, full_planes = enc.encode_mul1_ring_embedding(w_emb, 6, seed=7)
    full_kl = kl_surrogate_embed_tokens(w_emb, enc.decode_mul1_ring_embedding(**full_planes, k=6),
                                        sparse_p, diag_fisher=torch.ones(256))
    assert p_sparse[K6]["b2"] == full_kl

    w_ple = (torch.randn(10, 32, generator=g) / 8).bfloat16()
    w_ple_guarded = w_ple.clone()
    w_ple_guarded[0] = 1e5
    seen_ple = []

    def count_ple(norm, k):
        seen_ple.append(len(norm))
        return enc._viterbi(norm, k)

    _, ple_sparse = price_ple_unit("ple_s", w_ple_guarded, unified_memory=True, formats=[K6],
                                   row_hits=sparse_p, diag_fisher=torch.ones(10, 32), backend=count_ple)
    assert 3 <= sum(seen_ple) <= 6
    full_ple_kl = kl_surrogate_ple(w_ple, enc.decode_mul1_ring_ple(enc.encode_mul1_ring_ple(w_ple, 6), 6, 32),
                                   sparse_p, diag_fisher=torch.ones(10, 32))
    assert ple_sparse[K6]["b2"] == full_ple_kl


def test_invalid_surrogate_and_prices():
    a, p, f = torch.zeros(2, 16), torch.ones(2) / 2, torch.ones(16)
    asym_small = torch.zeros(16, 16, dtype=torch.double)
    asym_small[0, 1] = 5e-9
    for args in ({}, dict(hessian=torch.eye(16), diag_fisher=f), dict(hessian=-torch.eye(16)),
                 dict(hessian=-1e-10 * torch.eye(16, dtype=torch.double)), dict(hessian=asym_small),
                 dict(hessian=torch.eye(16).roll(1, 0)), dict(diag_fisher=-f), dict(diag_fisher=f * torch.inf),
                 dict(hessian=torch.eye(2)), dict(diag_fisher=f[1:])):
        with pytest.raises(ValueError):
            kl_surrogate_embed_tokens(a, a, p, **args)
    for probs in (p * 0, torch.tensor([-1., 2.]), p * torch.nan, p * torch.inf, p[:1]):
        with pytest.raises(ValueError):
            kl_surrogate_embed_tokens(a, a, probs, diag_fisher=f)
    for b in (a * torch.nan, a[:1], a[0]):
        with pytest.raises(ValueError):
            kl_surrogate_ple(a, b, p, diag_fisher=f)
    for hits in (p * 0, -p, p * torch.inf, p * torch.nan):
        with pytest.raises(ValueError, match="row_hits"):
            kl_surrogate_ple(a, a, hits, diag_fisher=f)
    # Non-BF16 FP16/FP32 sources refuse lossless BF16/BF16_HOST, but allow ring formats.
    for dt in (torch.float16, torch.float32):
        non_bf16 = torch.randn(2, 32, generator=torch.Generator().manual_seed(3), dtype=dt)
        assert not torch.equal(non_bf16, non_bf16.bfloat16().to(dt))
        for fmt in ("BF16", HOST):
            with pytest.raises(ValueError, match="exact BF16"):
                price_ple_unit("t", non_bf16, unified_memory=False, formats=[fmt])
        _, ring_only = price_ple_unit("t", non_bf16, unified_memory=True, formats=[K4], row_hits=p, diag_fisher=torch.ones(32))
        assert ring_only[K4]["b2"] > 0
    for dim in (17, 272):
        with pytest.raises(ValueError, match="PLE"):
            price_ple_unit("t", torch.ones(1, dim), unified_memory=None, formats=["BF16"])
    with pytest.raises(ValueError, match="256"):
        price_embed_tokens_unit(EMBED, a, unified_memory=None)
    for prices in ({K4: 0}, {"BF16": 1, K4: 0}, {"BF16": 0, K4: -1}, {"BF16": 0, K4: float("inf")}):
        with pytest.raises(ValueError, match="measured_kl"):
            price_ple_unit("t", a, unified_memory=None, formats=["BF16", K4], measured_kl=prices)
    with pytest.raises(ValueError, match="measured_kl"):
        price_ple_unit("t", a, unified_memory=None, formats=[K4], measured_kl={K4: 1}, row_hits=p, diag_fisher=f)


def _assemble(root, units, prices, **fields):
    ref = write(root, "costs.json", codec.encoded(dict(per_unit=prices)))
    plan = dict(units=units, compat_profile="extended", sensitivity=[ref], **fields)
    result = assemble_pqx_prices(plan, root, root)
    return read_pin(root, read_pin(root, result)["schedule"])


def _solve(root, schedule, cap):
    ref = write(root, "arm.json", codec.encoded(schedule))
    inputs = tier._case(root, ref, dict(resident_caps=[cap]))
    doc = solve_and_publish_v2(**inputs)
    assert doc["status"] == "complete"
    raw = codec.encoded(doc)
    assert codec.encoded(solve_and_publish_v2(**inputs)) == raw
    check, = replay_pareto_v2(doc, raw, codec.sha256(doc), point_id=None, **inputs)
    point, = doc["points"]
    assert check.point_id == point["point_id"] and check.frontier_sha256 == codec.sha256(doc)
    info = pqx_schedule_info(schedule, verify_options=True)
    assert pqx_assignment_payload_bytes(point["assignment"], info) == point["wire_bytes"]
    return doc, point


@pytest.mark.parametrize("fixed", [dict(unified_memory=True), dict(unified_memory=None), {}])
@pytest.mark.parametrize("kind,name,menu", [("embed_tokens", EMBED, embed_tokens_candidate_menu), ("ple", "p", ple_candidate_menu)])
def test_host_needs_declared_discrete_memory(tmp_path, kind, name, menu, fixed):
    memory = fixed.get("unified_memory")
    msg = re.escape(spec.UMA_HOST_REFUSAL if memory else spec.UNDECLARED_HOST_REFUSAL)
    units = {name: dict(structure=kind, out_features=64, in_features=256)}
    prices = {name: {HOST: dict(b2=0., shape=[64, 256])}}
    with pytest.raises(ValueError, match=msg):
        menu(unified_memory=memory, formats=[HOST])
    with pytest.raises(ValueError, match=msg):
        validate_pqx_assignment({name: HOST}, units, {}, True, 1, unified_memory=memory)
    with pytest.raises(ValueError, match=msg):
        _assemble(tmp_path / "bad", units, prices, **fixed)
    doc = _assemble(tmp_path, units, prices, unified_memory=False)
    doc["fixed"] = fixed
    with pytest.raises(ValueError, match=msg):
        bind_pqx_problem(doc, WorkloadCaps(None, (1024,), None, None))


def test_tied_and_invalid_lookups(tmp_path):
    w = torch.zeros(64, 256, dtype=torch.bfloat16)
    for memory in (True, False, None):
        unit, prices = price_embed_tokens_unit(EMBED, w, unified_memory=memory, tied=True)
        assert list(prices) == ["BF16"] and prices["BF16"]["b2"] == 0
    for fmt in (K4, HOST):
        with pytest.raises(ValueError, match="tie_word_embeddings"):
            embed_tokens_candidate_menu(unified_memory=False, tied=True, formats=[fmt])
        with pytest.raises(ValueError, match="tie_word_embeddings"):
            price_embed_tokens_unit(EMBED, w, unified_memory=False, tied=True, formats=[fmt])
        with pytest.raises(ValueError, match="tie_word_embeddings"):
            _assemble(tmp_path / f"tied_{fmt}", {EMBED: unit}, {EMBED: {fmt: dict(b2=0, shape=[64, 256])}},
                      unified_memory=False)
    for name, fmt, change in [(EMBED, K4, {}), (EMBED, HOST, {}), ("other", "BF16", {}), (EMBED, "BF16", dict(tp_axis="row")),
                              (EMBED, "BF16", dict(has_bias=True)), (EMBED, K6 + "_STREAMED", dict(tied=False)),
                              ("p", K4, dict(structure="ple", tp_axis="column")), ("p", "URTQ1_KA4_M0000", dict(structure="ple"))]:
        with pytest.raises(ValueError):
            validate_pqx_assignment({name: fmt}, {name: unit | change}, {}, True, 1, unified_memory=False)
    with pytest.raises(ValueError, match="fused"):
        pqx_cohorts({EMBED: unit, "p": dict(structure="ple")}, True, fused=[(EMBED, "p")])


def test_tied_bytes_charge_the_cap_but_stay_out_of_bpp(tmp_path):
    unit, prices = price_embed_tokens_unit(EMBED, torch.zeros(64, 256, dtype=torch.bfloat16), unified_memory=None, tied=True)
    units = {EMBED: unit, "proj": dict(structure="dense", in_features=256, out_features=16)}
    schedule = _assemble(tmp_path, units, {EMBED: prices, "proj": {"BF16": dict(b2=0)}}, unified_memory=None)
    doc, point = _solve(tmp_path, schedule, 40960)
    assert point["wire_bytes"] == 40960 and point["resident_by_rank"] == [40960]
    result = tier.arm_result(doc, dict(units=units, quantizable_params=4096), dict(envelope=None, bytes_outside_weights=[0]))
    assert result["bpp"] == "16" and result["embed_tokens"] == {EMBED: "BF16"} and "ple" not in result


def test_streamed_rows_and_explicit_owners(tmp_path):
    w = torch.ones(4, 48, dtype=torch.bfloat16)
    u, prices = price_ple_unit("t", w, unified_memory=True, formats=["BF16", K4, K4 + "_STREAMED"],
                               row_hits=torch.full((4,), 0.25), diag_fisher=torch.ones(48), ranks=[0, 2])
    assert prices[K4]["b2"] == prices[K4 + "_STREAMED"]["b2"] > 0
    assert validate_pqx_assignment({"t": K4}, {"t": u}, {}, True, 3) == (104, (104, 0, 104))
    for fmt, size in (("BF16", 384), (K4, 104)):
        assert validate_pqx_assignment({"t": fmt}, {"t": u | dict(streamed=True)}, {}, True, 3) == (size, (0, 0, 0))
    for i, change in enumerate((dict(shape=[4, 16]), dict(b2=-1), dict(b2=True), dict(disk_bytes=0),
                                dict(pricing_basis="invented"))):
        with pytest.raises(ValueError, match="B2"):
            _assemble(tmp_path / str(i), {"t": u}, {"t": {K4: prices[K4] | change}}, fixed_resident=[0] * 3)
    with pytest.raises(ValueError, match="B2"):
        _assemble(tmp_path / "bf16_loss", {"t": u}, {"t": {"BF16": dict(b2=0.01, shape=[4, 48])}}, fixed_resident=[0] * 3)
    # Lookup guard reasons record an escape rather than silently pricing the row.
    guarded = _assemble(tmp_path / "guard", {"t": u},
                        {"t": {"BF16": prices["BF16"], K4: prices[K4] | dict(guard=dict(reasons=["bad_row"]))}},
                        fixed_resident=[0] * 3)
    assert pqx_schedule_info(guarded, verify_options=True).escaped_formats == {K4}
    for ranks in ([0, 0], [True], [-1], []):
        with pytest.raises(ValueError, match="owner"):
            price_ple_unit("t", w, unified_memory=True, formats=["BF16"], ranks=ranks)


def test_partition_streaming_and_double_counts(tmp_path):
    units = {EMBED: dict(structure="embed_tokens", rank=0, in_features=256, out_features=64),
             "layers.1.p": dict(structure="ple", rank=1, in_features=48, out_features=8)}
    part = dict(stages=[dict(layers=[0]), dict(layers=[1], lm_head=True)])
    prices = {EMBED: {"BF16": dict(b2=0, shape=[64, 256])},
              "layers.1.p": {K6 + "_STREAMED": dict(b2=0.1, shape=[8, 48]), K4: dict(wire_health="bad")}}
    doc = _assemble(tmp_path, units, prices, partition=part, fixed_resident=[0, 0])
    info = pqx_schedule_info(doc, verify_options=True)
    assert info.escaped_formats == {K4} and not info.roles
    assert validate_pqx_assignment({EMBED: "BF16", "layers.1.p": K6 + "_STREAMED"}, units, {}, True, 2) == (33072, (32768, 0))
    # A lookup cannot share a PQX block with another unit.
    bad_block = doc | dict(blocks=[[dict(assignment={EMBED: "BF16", "layers.1.p": K6 + "_STREAMED"},
                                         loss=1, wire_bytes=33072, resident_by_rank=[32768, 0],
                                         phase_ms=dict(capacity=0))]])
    with pytest.raises(ValueError, match="own PQX block"):
        pqx_schedule_info(bad_block)
    # Two embed_tokens units cannot coexist.
    with pytest.raises(ValueError, match="at most one embed_tokens"):
        spec.check_lookup_ownership({EMBED: units[EMBED], "embed": units[EMBED]}, {})
    for name in units:
        with pytest.raises(ValueError, match="partition rank"):
            spec.pqx_check_partition(part, units | {name: units[name] | dict(rank=1 - units[name]["rank"])}, 2)
    for extra in [dict(embedding=dict(vocab_size=64, hidden_size=256)), dict(ngram=dict(rows=8, dim=48, bits=6)),
                  dict(tables=[dict(kind="embedding", tier="local_nvme", vocab_size=64, hidden_size=256, tensor="x")]),
                  dict(tables=[dict(kind="ngram", tier="local_nvme", rows=8, dim=48, bits=6)]),
                  dict(tables=[dict(kind="raw", tier="local_nvme", disk_bytes=2)]),
                  *(dict(tables=[dict(kind="raw", tier="local_nvme", tensor=n, disk_bytes=2)])
                    for n in (EMBED + ".weight", "embed.weight", "language_model.model.embed_tokens.weight",
                              "layers.1.p", "layers.1.p.weight", "layers.1.p.trellis"))]:
        with pytest.raises(ValueError, match="duplicate fixed"):
            pqx_schedule_info(doc | dict(fixed=doc["fixed"] | extra))


@pytest.mark.parametrize("vocab,tp", [(6, 2), (100, 1), (100, 2)])
def test_vocabulary_shards_replicate_signs_and_pad_64(monkeypatch, vocab, tp):
    """Exact 0 B match against PqxRingEmbeddingMethod and pact_embedding.lookup_bytes for padded vocab shards."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    w = torch.randn(vocab, 512, generator=torch.Generator().manual_seed(vocab + tp))
    _, planes = enc.encode_mul1_ring_embedding(w, 6)
    t, s = planes["trellis"], planes["signs"]
    layout = ring.validate_embed_ring_spec(EMBED, t.shape, "I16", s.shape, "F16", 512)
    units = {EMBED: dict(structure="embed_tokens", tp_axis="column" if tp > 1 else "replicated",
                         in_features=512, out_features=vocab)}
    local = []
    for r in range(tp):
        width, start, end = pact_embedding.embedding_partition(vocab, tp, r)
        layer = torch.nn.Module()
        layer.num_embeddings_per_partition, layer.vocab_start_index = width, start
        method = ring.PqxRingEmbeddingMethod(layout)
        method.create_weights(layer, 512, [width], 512, vocab, torch.bfloat16)
        for name, param in layer.named_parameters():
            param.weight_loader(param, planes[name])
        method.process_weights_after_loading(layer)
        assert torch.equal(layer.signs, s)
        assert torch.equal(layer.trellis[:end - start], t[start:end])
        assert not layer.trellis[end - start:].any()
        local.append(sum(p.nbytes for p in layer.parameters()))
    assert validate_pqx_assignment({EMBED: K6}, units, {}, True, tp) == (t.nbytes + s.nbytes, tuple(local))
    assert validate_pqx_assignment({EMBED: "BF16"}, units, {}, True, tp) == (
        2 * vocab * 512, tuple(pact_embedding.lookup_bytes("BF16", (vocab, 512), tp)))
    with pytest.raises(ValueError, match="uneven"):
        validate_pqx_assignment({EMBED: K6}, {EMBED: units[EMBED] | dict(tp_axis="column")}, {}, True, 256)


def _decoder(g):
    """Two layers. Gaussian outputs with unit variance give KL equal to half the squared change in the mean."""
    units, costs = {}, {}
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        name = prefix + ".attn.q_proj"
        w = (torch.randn(64, 256, generator=g) / 16).bfloat16()
        x = torch.randn(64, 256, generator=g).double()
        delta = render_native_pqx_weight("FP8_E4M3", w).double() - w.double()
        units[name] = dict(structure="dense", in_features=256, out_features=64)
        costs[name] = {"FP8_E4M3": dict(b2=(x @ delta.T).square().sum().item() / 128), "BF16": dict(b2=0.)}
        for expert, role in product(range(2), ("gate", "up", "down")):
            name = f"{prefix}.mlp.experts.{expert}.{role}_proj"
            i, o = (16, 256) if role == "down" else (256, 16)
            units[name] = dict(structure="routed_moe", in_features=i, out_features=o)
            t = torch.randint(-32768, 32768, (i // 16, o // 16, 32), generator=g, dtype=torch.int16)
            y = render_urtq1(t, torch.full((i,), i ** -0.5).half(), torch.ones(o).half(), 2)
            x = torch.randn(32, i, generator=g).double()
            loss = (x @ (y.double() - y.bfloat16().double()).T).square().sum().item() / 128
            costs[name] = {format_urtq_name(2): dict(b2=loss, guard=dict(reasons=[]))}
    return units, costs


def test_joint_frontier(tmp_path):
    g = torch.Generator().manual_seed(6582)
    units, costs = _decoder(g)
    decoder = codec.encoded(costs)
    w = (torch.randn(64, 256, generator=g) / 16).bfloat16()
    units[EMBED], costs[EMBED] = price_embed_tokens_unit(
        EMBED, w, unified_memory=False, token_probs=torch.full((64,), 1 / 64, dtype=torch.double), diag_fisher=torch.ones(256))
    tables = {f"ple_{i}": dict(weight=(torch.randn(64, 64, generator=g) / 8).bfloat16(), row_hits=torch.full((64,), hits / 64))
              for i, hits in enumerate((1., 1 / 8))}
    side, prices = price_multi_ple_sidecar(tables, unified_memory=False, diag_fisher=torch.ones(64))
    assert decoder == codec.encoded({n: costs[n] for n in units if n != EMBED})
    units.update(side)
    costs.update(prices)
    for n in (EMBED, *side):
        row = costs[n]
        assert row[K4]["b2"] > row[K6]["b2"] > row[K8]["b2"] > row["BF16"]["b2"] == row[HOST]["b2"] == 0
        assert row[HOST]["resident_bytes"] == 0

    # Independent inventory: 12 routed planesets, 2 expert maps, 2 FP8 linears (64x256), BF16 input (64x256) and 2 K4 PLEs (64x64).
    routed = 12 * sum(map(rc.aligned_slab_slot, (1024, 512, 32))) + 2 * rc.urtq1_moe_table_bytes(2, 3, 2)
    cap = routed + 2 * (16384 + 256) + 64 * 512 + 2 * 64 * 34
    losses, points = {}, {}
    for label in ("BF16", K8, "joint", "discrete"):
        root = tmp_path / label
        menus = {n: {f: v for f, v in row.items() if label == "discrete" or f != HOST} for n, row in costs.items()}
        if label in ("BF16", K8):
            menus[EMBED] = {label: menus[EMBED][label]}
        schedule = _assemble(root, units, menus, unified_memory=label != "discrete", runtime="vllm-pqx",
                             must_understand=["per_expert_mixed_k"])
        info = pqx_schedule_info(schedule)
        experts, _, grouped, _ = tier.routed_menus(schedule, info, (512,))
        arm = tier.pin_routed_rungs(schedule, experts, grouped, [512] * len(experts))
        doc, point = _solve(root, arm, cap)
        picks = point["assignment"]

        def size(n, f):
            if n in side or n == EMBED:
                return costs[n][f]["resident_bytes"]
            return 0 if n in info.roles else 32768 if f == "BF16" else 16640

        feasible = [(sum(Fraction(menus[n][f]["b2"]) for n, f in zip(menus, choice)), resident)
                    for choice in product(*menus.values())
                    if (resident := routed + sum(size(n, f) for n, f in zip(menus, choice))) <= cap]
        loss = Fraction(point["loss"], doc["loss_scale"])
        assert (loss, point["resident_by_rank"][0]) == min(feasible)
        assert loss == sum(Fraction(costs[n][f]["b2"]) for n, f in picks.items())
        losses[label], points[label] = loss, point
        print(label, "nats/token", float(loss), loss, "cap", cap, "resident", point["resident_by_rank"][0],
              "wire", point["wire_bytes"], "choices", {n: f for n, f in picks.items() if n not in info.roles})
    assert losses["discrete"] < losses["joint"] < min(losses["BF16"], losses[K8])
    joint_comp = tier.extract_component_choices(points["joint"]["assignment"], units)
    assert joint_comp["embed_tokens"] == {EMBED: K6}
    assert joint_comp["ple"]["ple_0"] != joint_comp["ple"]["ple_1"]
    assert all(points["discrete"]["assignment"][n] == HOST for n in (EMBED, *side))
    for base, better in (("BF16", "joint"), (K8, "joint"), ("joint", "discrete")):
        print(base, "to", better, "gain_percent", float(100 * (1 - losses[better] / losses[base])))


def test_solver_checkpoint_and_compiler_seed(tmp_path):
    g = torch.Generator().manual_seed(72)
    w = torch.randn(64, 256, generator=g).bfloat16()
    unit, prices = price_embed_tokens_unit(EMBED, w, unified_memory=True, seed=23,
                                           token_probs=torch.full((64,), 1 / 64), diag_fisher=torch.ones(256))
    units = {EMBED: unit, "lm_head": dict(structure="dense", in_features=256, out_features=64)}
    schedule = _assemble(tmp_path, units, {EMBED: prices, "lm_head": {"BF16": dict(b2=0)}},
                         runtime="vllm-pqx", unified_memory=True)
    _, point = _solve(tmp_path, schedule, 32768 + 64 * 194 + 512)
    source, out = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    save_file({EMBED + ".weight": w, "lm_head.weight": torch.ones_like(w)}, source / "model.safetensors")
    (source / "config.json").write_text(json.dumps(dict(CONFIG, tie_word_embeddings=False, vocab_size=64, hidden_size=256)))
    allocation = tier.compile_allocation_for_components(point["assignment"], units, seed=23)
    assert allocation == {EMBED: dict(format=K6, seed=23)}
    with pytest.raises(ValueError, match="seed"):
        tier.compile_allocation_for_components(point["assignment"], units, seed=24)
    unseeded = {EMBED: {k: v for k, v in unit.items() if k != "seed"}}
    with pytest.raises(ValueError, match="seed"):
        tier.compile_allocation_for_components(point["assignment"], unseeded, seed=99)
    with pytest.raises(ValueError, match="BF16_HOST"):
        tier.compile_allocation_for_components({EMBED: HOST}, units)
    with pytest.raises(ValueError, match="PLE sidecar"):
        tier.compile_allocation_for_components({EMBED: "BF16", "p": K6}, units | {"p": dict(structure="ple", in_features=32, out_features=8)})
    allocation["lm_head"] = dict(format="BF16")
    compile_pqx_checkpoint(source, tmp_path / "pool", allocation, out, private=PRIVATE)
    assert load_and_validate_checkpoint(out).leaves[EMBED].is_ring_embedding
    tensors = load_file(out / "model.safetensors")
    assert sum(t.nbytes for t in tensors.values()) == point["wire_bytes"] == point["resident_by_rank"][0]
    decoded = enc.decode_mul1_ring_embedding(tensors[EMBED + ".trellis"], tensors[EMBED + ".signs"], 6)
    assert prices[K6]["b2"] == (decoded.double() - w.double()).square().sum().item() / 128
    assert tier.compile_allocation_for_components({EMBED: "BF16"}, units) == {EMBED: dict(format="BF16")}


def test_linear_only_baseline(tmp_path):
    """The canonical schedule, scope, point and summary of the parent commit efa710fb."""
    units = {"proj": dict(structure="dense", in_features=256, out_features=64)}
    schedule = _assemble(tmp_path, units, {"proj": {"BF16": dict(b2=0), "FP8_E4M3": dict(b2=0.125)}})
    assert codec.sha256(schedule) == "188fa88c50c9236ad5f673ff91e085db36dc5995cd5e6b365884aac96d4906a6"
    assert pqx_schedule_info(schedule).scope_digest == "fc20815124fd489877fbc73fc6f6602e98d826768e85a250b9877c9db8407fe6"
    doc, point = _solve(tmp_path, schedule, 20000)
    assert point["assignment"] == {"proj": "FP8_E4M3"}
    assert point["point_id"] == "029cb0050ef9d2aa18ef181fb7e00f6646349b832b5fa9039d793000b43751d9"
    result = tier.arm_result(doc, dict(units=units, quantizable_params=16384), dict(envelope=None, bytes_outside_weights=[0]))
    assert result == dict(status="complete", loss=1, loss_scale=8, wire_bytes=16640, resident_by_rank=[16640],
                          bpp="65/8", payload_bpp=8.125, dense_mix="other", required_mem_available_bytes=[16640])


def _mutate_plan_files(tmp_path, plan, topology, decision, docs):
    plan["topology_sha256"] = codec.sha256(topology)
    plan["roster_sha256"] = pool_roster_sha256(
        *(plan[k] for k in ("config_sha256", "index_sha256", "units", "source_keys", "source_rows", "expert_units")),
        {b["module"]: [f for _, f in b["candidate_formats"]] for b in topology["blocks"]})
    decision["plans"]["tp1"] = codec.sha256(plan)
    decision["evidence"]["roster_sha256"] = plan["roster_sha256"]
    for d in docs:
        d["evidence"] = decision["evidence"]
    for path, doc in ((tmp_path / "plan/plan_inputs.json", plan), (tmp_path / "plan/topology.json", topology),
                      (tmp_path / "decision.json", decision)):
        path.write_bytes(codec.encoded(doc))


def test_approved_pool_plus_lookup_prices_and_verified_arm(tmp_path, monkeypatch):
    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    cfg = text_config(hidden_size=256)
    plan, docs = campaign(tmp_path, text=cfg)
    directory = tmp_path / "plan"
    topology = json.loads((directory / "topology.json").read_bytes())
    decision = json.loads((tmp_path / "decision.json").read_bytes())
    method = decision["evidence"]["b2"]
    prices = {}
    plan["lookup_prices"] = dict(per_unit=prices, fit_ids_sha256=method["draw_sha256"], completion_mask_sha256=method["mask_sha256"])
    name = "layers.0.engram.embed"
    for n, fn, shape in (("embed", price_embed_tokens_unit, (256, 256)), (name, price_ple_unit, (cfg["engram_num_embeddings"][0], 32))):
        plan["units"][n], prices[n] = fn(n, torch.zeros(shape, dtype=torch.bfloat16), unified_memory=True,
                                         formats=[K4, K6], measured_kl={K4: 0.01, K6: 0.001})
        plan["tables"] = [t for t in plan["tables"] if t["tensor"] != n + ".weight"]
        plan["quantizable_params"] += shape[0] * shape[1]
        topology["blocks"].append(dict(module=n, members=[n], candidate_formats=[[K4, K4], [K6, K6]]))
    _mutate_plan_files(tmp_path, plan, topology, decision, docs)
    summary = solve(tmp_path, docs, target_rungs=[336], uniform_rungs=[])
    arm, assignment = tier.verify_arm(summary, tmp_path / "solved", plan, "tier-336")
    assert arm["embed_tokens"] == {"embed": K6} and arm["ple"] == {name: K6}
    assert assignment[name] == assignment["embed"] == K6 and arm["dense_mix"] == "envelope"
    assert arm["use"] == "experiment"
    # export-arm / build_physical_owner_map fails closed on lookup plans.
    with pytest.raises(ValueError, match="invalid PQX plan"):
        build_physical_owner_map(plan, {})
    arm["ple"][name] = K4
    with pytest.raises(ValueError, match="summary row"):
        tier.verify_arm(summary, tmp_path / "solved", plan, "tier-336")

    # Guard mutations on price_campaign: stale quantizable_params, wrong draw/mask digests, decoder pool overlap, fixed_source_bytes.
    spec_doc = summary["inputs"]
    for i, (mutate, msg) in enumerate([
        (lambda p: p.__setitem__("quantizable_params", p["quantizable_params"] - 1), "quantizable_params"),
        (lambda p: p["lookup_prices"].__setitem__("fit_ids_sha256", "0" * 64), "draw or completion mask"),
        (lambda p: p["lookup_prices"].__setitem__("completion_mask_sha256", "0" * 64), "draw or completion mask"),
        (lambda p: p["source_keys"].__setitem__("embed", "embed.weight"), "decoder pool"),
        (lambda p: p["fixed_source_bytes"].__setitem__("embed.weight", 131072), "fixed_source_bytes"),
    ]):
        bad = json.loads(codec.encoded(plan))
        mutate(bad)
        bad["roster_sha256"] = pool_roster_sha256(
            *(bad[k] for k in ("config_sha256", "index_sha256", "units", "source_keys", "source_rows", "expert_units")),
            {b["module"]: [f for _, f in b["candidate_formats"]] for b in topology["blocks"]})
        with pytest.raises(ValueError, match=msg):
            tier.price_campaign(spec_doc, tmp_path, tmp_path / f"bad_out_{i}", bad)


@pytest.mark.parametrize("topology", ("tp2", "ep2", "pp2"))
def test_fixed_base_embedding_double_count_refused(tmp_path, topology):
    """TP2/EP2/PP2 planner plans keep embed.weight in fixed_source_bytes; scheduling embed without removing it must fail."""
    cfg = text_config(hidden_size=256)
    write_source(tmp_path / "source", cfg, source_tensors(cfg))
    plan, topo = make_plan(tmp_path, topology, cfg)
    assert "embed.weight" in plan["fixed_source_bytes"]
    plan["units"]["embed"], _ = price_embed_tokens_unit("embed", torch.zeros(256, 256, dtype=torch.bfloat16),
                                                        unified_memory=True, formats=[K6], measured_kl={K6: 0.001})
    topo["blocks"].append(dict(module="embed", members=["embed"], candidate_formats=[[K6, K6]]))
    plan["quantizable_params"] += 256 * 256
    plan["topology_sha256"] = codec.sha256(topo)
    plan["roster_sha256"] = pool_roster_sha256(
        *(plan[k] for k in ("config_sha256", "index_sha256", "units", "source_keys", "source_rows", "expert_units")),
        {b["module"]: [f for _, f in b["candidate_formats"]] for b in topo["blocks"]})
    (tmp_path / "plan/topology.json").write_bytes(codec.encoded(topo))
    spec_doc = dict(topology=dict(path="plan/topology.json", sha256=codec.sha256(topo)),
                    plan_inputs=dict(path="plan/plan_inputs.json", sha256=codec.sha256(plan)),
                    b2_pool=dict(path="decision.json", sha256="0" * 64))
    with pytest.raises(ValueError, match="fixed_source_bytes"):
        tier.price_campaign(spec_doc, tmp_path, tmp_path / "out", plan)
