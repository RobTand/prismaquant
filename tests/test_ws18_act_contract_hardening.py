"""WS-18 activation-precision contract guards and prefill-only B2 dx (Opus 5.6 Audit B §1.6)."""
from __future__ import annotations

import math
import pytest
import torch

from prismaquant.format_registry import get_format
from prismaquant.pact_act_contract_guard import (
    CONTRACT_EXECUTABLE_ACT_BITS,
    joint_wa_gram_loss,
    joint_wa_sample_loss,
    monotonic_activation_losses,
    monotonic_joint_wa_losses,
)
from prismaquant.pact_campaign_probe import _projection_scores, measure_b2
from prismaquant.pact_planning_contracts import stage1_decode_always_a16
from prismaquant.perturbed_x_cache import _activation_qdq


def test_opus56_single_weight_non_monotone_counterexample():
    """Exact Opus 5.6 §1.6(a) counterexample: w=1, w_hat=0.9, x=1, x_hat=1.1.

    Raw L(a) = (0.9 * 1.1 - 1.0)^2 = 0.0001 whereas A16 gives (0.9 * 1.0 - 1.0)^2 = 0.0100 (100x worse).
    Monotonic upper-envelope pricing raises effective_loss(a) to 0.0100 == L(A16), and cross-term
    flooring drops the negative -0.022 cross term.
    """
    w = torch.tensor([[1.0]], dtype=torch.float64)
    w_hat = torch.tensor([[0.9]], dtype=torch.float64)
    x = torch.tensor([[1.0]], dtype=torch.float64)
    x_hat = torch.tensor([[1.1]], dtype=torch.float64)

    res = joint_wa_sample_loss(w, w_hat, x, x_hat)
    assert res.weight_term == pytest.approx(0.01 * 1.21, rel=0, abs=1e-12)
    assert res.cross_term == pytest.approx(2.0 * (-0.1) * 0.11 * 1.0, rel=0, abs=1e-12)
    assert res.act_term == pytest.approx(0.01, rel=0, abs=1e-12)
    assert res.raw_loss == pytest.approx(0.0001, rel=0, abs=1e-12)
    assert res.a16_loss == pytest.approx(0.0100, rel=0, abs=1e-12)
    assert res.a16_loss / res.raw_loss == pytest.approx(100.0, rel=1e-9)

    assert res.upper_envelope_loss == pytest.approx(0.0100, rel=0, abs=1e-12)
    assert res.loss == pytest.approx(0.0100, rel=0, abs=1e-12)

    floored = joint_wa_sample_loss(w, w_hat, x, x_hat, floor_negative_cross=True)
    assert floored.floored_loss == pytest.approx(0.0121 + 0.0100, rel=0, abs=1e-12)
    assert floored.loss == pytest.approx(0.0221, rel=0, abs=1e-12)
    assert floored.loss >= floored.a16_loss

    envelope = monotonic_activation_losses({4: res.raw_loss, 8: res.raw_loss, 16: res.a16_loss})
    assert envelope == {
        4: pytest.approx(0.0100, rel=0, abs=1e-12),
        8: pytest.approx(0.0100, rel=0, abs=1e-12),
        16: pytest.approx(0.0100, rel=0, abs=1e-12),
    }

    # Default executable ladder (4, 8, 16) requires intermediate A8 above A4; omitting A8 fails closed.
    with pytest.raises(ValueError, match="missing executable higher activation precision"):
        monotonic_activation_losses({4: res.raw_loss, 16: res.a16_loss})
    with pytest.raises(ValueError, match="missing executable higher activation precision"):
        monotonic_joint_wa_losses(w, w_hat, x, {4: x_hat})

    # Forged A16 entry (passing quantized x_hat under key 16) MUST fail closed rather than discarding exact A16.
    with pytest.raises(ValueError, match="must equal unquantized x"):
        monotonic_joint_wa_losses(w, w_hat, x, {4: x_hat, 8: x_hat, 16: x_hat})

    # With intermediate A8 supplied (or explicit 2-rung platform executable_bits=(4, 16)), A16 anchors automatically.
    auto_3 = monotonic_joint_wa_losses(w, w_hat, x, {4: x_hat, 8: x_hat})
    assert set(auto_3) == {4, 8, 16}
    assert auto_3[4] == pytest.approx(0.0100, rel=0, abs=1e-12)
    assert auto_3[8] == pytest.approx(0.0100, rel=0, abs=1e-12)
    assert auto_3[16] == pytest.approx(0.0100, rel=0, abs=1e-12)

    auto_2 = monotonic_joint_wa_losses(w, w_hat, x, {4: x_hat}, executable_bits=(4, 16))
    assert set(auto_2) == {4, 16}
    assert auto_2[4] == pytest.approx(0.0100, rel=0, abs=1e-12)
    assert auto_2[16] == pytest.approx(0.0100, rel=0, abs=1e-12)

    # An A8 spike dominating both A4 and A16 must lift A4 up to L(A8) while leaving A16 untouched.
    x_hat_8_spike = torch.tensor([[1.5]], dtype=torch.float64)  # (0.9 * 1.5 - 1.0)^2 = 0.1225
    spiked = monotonic_joint_wa_losses(w, w_hat, x, {4: x_hat, 8: x_hat_8_spike})
    assert spiked[16] == pytest.approx(0.0100, rel=0, abs=1e-12)
    assert spiked[8] == pytest.approx(0.1225, rel=0, abs=1e-12)
    assert spiked[4] == pytest.approx(0.1225, rel=0, abs=1e-12)


def test_upper_envelope_protects_shrinkage_where_cross_flooring_alone_underprices():
    """When quantization shrinks ||x_hat|| < ||x||, cross-term flooring alone can stay below A16;
    the monotonic upper envelope still guarantees effective_loss(a) >= L(A16)."""
    w = torch.tensor([[0.001]], dtype=torch.float64)
    w_hat = torch.tensor([[1.0]], dtype=torch.float64)
    x = torch.tensor([[1.0]], dtype=torch.float64)
    x_hat = torch.tensor([[0.5]], dtype=torch.float64)

    res = joint_wa_sample_loss(w, w_hat, x, x_hat, floor_negative_cross=True)
    assert res.floored_loss < res.a16_loss
    assert res.upper_envelope_loss == pytest.approx(res.a16_loss, rel=0, abs=1e-12)
    assert res.loss == pytest.approx(res.a16_loss, rel=0, abs=1e-12)

    mono = monotonic_joint_wa_losses(w, w_hat, x, {4: x_hat, 8: x_hat}, floor_negative_cross=True)
    assert mono[4] == pytest.approx(res.a16_loss, rel=0, abs=1e-12)
    assert mono[8] == pytest.approx(res.a16_loss, rel=0, abs=1e-12)
    assert mono[16] == pytest.approx(res.a16_loss, rel=0, abs=1e-12)


def test_gram_loss_matches_direct_residual_and_per_row_cross_flooring():
    gen = torch.Generator().manual_seed(42)
    w = torch.randn(4, 6, generator=gen, dtype=torch.float64)
    w_hat = w + 0.15 * torch.randn(4, 6, generator=gen, dtype=torch.float64)
    x = torch.randn(10, 6, generator=gen, dtype=torch.float64)
    x_hat = x + 0.1 * torch.randn(10, 6, generator=gen, dtype=torch.float64)
    fisher = torch.tensor([0.5, 2.0, 1.25, 0.75], dtype=torch.float64)
    scale = 0.25

    dx = x_hat - x
    gram = joint_wa_gram_loss(
        w,
        w_hat,
        x_hat.T @ x_hat,
        x_hat.T @ dx,
        dx.T @ dx,
        fisher_diag=fisher,
        scale=scale,
    )
    direct = scale * ((fisher * ((x_hat @ w_hat.T - x @ w.T) ** 2).sum(dim=0)).sum().item())
    assert gram.raw_loss == pytest.approx(direct, rel=1e-11, abs=1e-12)

    # Row 0 has negative cross term (-0.022), row 1 has positive cross term (+0.022):
    # total signed cross cancels to 0, yet per-row flooring preserves +0.022 from row 1.
    w2 = torch.tensor([[1.0], [1.0]], dtype=torch.float64)
    wh2 = torch.tensor([[0.9], [1.1]], dtype=torch.float64)
    x2 = torch.tensor([[1.0]], dtype=torch.float64)
    xh2 = torch.tensor([[1.1]], dtype=torch.float64)
    g2 = joint_wa_gram_loss(w2, wh2, xh2.T @ xh2, xh2.T @ (xh2 - x2), (xh2 - x2).T @ (xh2 - x2), floor_negative_cross=True)
    assert g2.cross_term == pytest.approx(0.0, abs=1e-12)
    assert g2.floored_loss > g2.raw_loss
    assert g2.floored_loss - g2.raw_loss == pytest.approx(0.022, abs=1e-12)


def test_monotonic_activation_losses_rules_and_fail_closed():
    # Already monotone: unchanged.
    assert monotonic_activation_losses({4: 0.0421, 8: 0.0018, 16: 0.0004}) == {
        4: 0.0421,
        8: 0.0018,
        16: 0.0004,
    }
    # Non-monotone A8 < A16 lifted to A16, while A4 > A16 stays at A4.
    assert monotonic_activation_losses({4: 0.025, 8: 0.002, 16: 0.010}) == {
        4: 0.025,
        8: 0.010,
        16: 0.010,
    }
    assert CONTRACT_EXECUTABLE_ACT_BITS == (4, 8, 16)
    # Fail closed on missing A16 anchor, missing intermediate A8, unknown bit-width, empty, negative, NaN/inf, or bool.
    with pytest.raises(ValueError, match="A16"):
        monotonic_activation_losses({4: 0.01, 8: 0.005})
    with pytest.raises(ValueError, match="missing executable higher activation precision"):
        monotonic_activation_losses({4: 0.01, 16: 0.005})
    with pytest.raises(ValueError, match="not in executable_bits"):
        monotonic_activation_losses({6: 0.01, 8: 0.008, 16: 0.005})
    with pytest.raises(ValueError, match="non-empty"):
        monotonic_activation_losses({})
    with pytest.raises(ValueError, match="non-negative"):
        monotonic_activation_losses({4: -0.01, 8: 0.01, 16: 0.01})
    with pytest.raises(ValueError, match="finite"):
        monotonic_activation_losses({4: math.nan, 8: 0.01, 16: 0.01})
    with pytest.raises(ValueError, match="finite"):
        monotonic_activation_losses({True: 0.01, 8: 0.01, 16: 0.01})
    with pytest.raises(ValueError, match="finite"):
        monotonic_activation_losses({4: True, 8: 0.01, 16: 0.01})


def _oracle_b2(weight, rendered, spec, xs, grads, masks, probes):
    """Independent reference B2 calculator with exact prefill-only dx masking."""
    dw = (rendered - weight).float()
    wh = rendered.float()
    total = 0.0
    for x, g, mask in zip(xs, grads, masks, strict=True):
        rows = x.reshape(-1, x.shape[-1]).float()
        qx = _activation_qdq(x, spec, {}, "layer.proj", fp32=True).reshape_as(rows).float()
        dx = qx - rows
        if mask is not None:
            dx = dx.masked_fill(mask.reshape(-1, 1), 0.0)
        y_err = rows @ dw.T + dx @ wh.T
        z = torch.einsum("ptk,tk->p", g.squeeze(0).float(), y_err)
        total += float((z.double().square().sum() / (2 * probes)).item())
    return total


@pytest.mark.parametrize("batch", [1, 2])
def test_measure_b2_decode_always_a16_zeros_dx_only_on_completion_tokens(batch):
    gen = torch.Generator().manual_seed(123)
    probes, seqs, seq_len, in_dim, out_dim = 3, 2, 8, 16, 12
    fmt = "FP8_E4M3"
    spec = get_format(fmt)
    assert spec.act_quant_changes_input

    weight = torch.randn(out_dim, in_dim, generator=gen, dtype=torch.bfloat16)
    rendered = spec.quantize_dequantize(weight).to(torch.bfloat16)
    # Give decode tokens strong outlier scale so activation error is unmistakable if unmasked.
    xs = [
        torch.randn(1, seq_len, in_dim, generator=gen, dtype=torch.bfloat16) * 3.0,
        torch.randn(1, seq_len, in_dim, generator=gen, dtype=torch.bfloat16) * 3.0,
    ]
    grads = [
        torch.randn(1, probes, seq_len, out_dim, generator=gen, dtype=torch.bfloat16),
        torch.randn(1, probes, seq_len, out_dim, generator=gen, dtype=torch.bfloat16),
    ]
    fit_ids = torch.arange(seqs * seq_len, dtype=torch.long).reshape(seqs, seq_len)
    completion_mask = torch.tensor(
        [
            [False, False, False, True, True, True, True, True],
            [False, False, False, False, False, True, True, True],
        ],
        dtype=torch.bool,
    )
    name = "layer.proj"
    dense = {name: torch.nn.Linear(in_dim, out_dim, bias=False)}
    renders = {(name, fmt): rendered}
    windows = [[((name,), x, (weight,), g)] for x, g in zip(xs, grads, strict=True)]

    full_scores, _ = measure_b2(
        fit_ids, dense, renders, [fmt], {}, probes, windows=windows, batch=batch, decode_always_a16=False
    )
    masked_scores, _ = measure_b2(
        fit_ids,
        dense,
        renders,
        [fmt],
        {},
        probes,
        windows=windows,
        batch=batch,
        decode_always_a16=True,
        completion_mask=completion_mask,
    )

    expected_full = _oracle_b2(weight, rendered, spec, xs, grads, [None, None], probes)
    all_decode = torch.ones_like(completion_mask)
    expected_weight_only = _oracle_b2(weight, rendered, spec, xs, grads, [all_decode[0], all_decode[1]], probes)
    expected_masked_raw = _oracle_b2(weight, rendered, spec, xs, grads, [completion_mask[0], completion_mask[1]], probes)
    expected_masked = max(expected_masked_raw, expected_weight_only)
    assert full_scores[name, fmt] == pytest.approx(expected_full, rel=1e-5, abs=1e-6)
    assert masked_scores[name, fmt] == pytest.approx(expected_masked, rel=1e-5, abs=1e-6)
    assert abs(full_scores[name, fmt] - masked_scores[name, fmt]) > 1e-3

    # All-decode mask (every token True) must match exact weight-only (dx == 0) loss.
    all_decode_scores, _ = measure_b2(
        fit_ids,
        dense,
        renders,
        [fmt],
        {},
        probes,
        windows=windows,
        batch=batch,
        decode_always_a16=True,
        completion_mask=all_decode,
    )
    assert all_decode_scores[name, fmt] == pytest.approx(expected_weight_only, rel=1e-5, abs=1e-6)

    # All-prompt mask (every token False) with decode_always_a16=True applies the A16 monotonic upper envelope.
    all_prompt = torch.zeros_like(completion_mask)
    all_prompt_scores, _ = measure_b2(
        fit_ids,
        dense,
        renders,
        [fmt],
        {},
        probes,
        windows=windows,
        batch=batch,
        decode_always_a16=True,
        completion_mask=all_prompt,
    )
    assert all_prompt_scores[name, fmt] == pytest.approx(max(expected_full, expected_weight_only), rel=1e-5, abs=1e-6)


def test_projection_scores_shared_deltas_cache_does_not_collide_across_decode_masks():
    gen = torch.Generator().manual_seed(7)
    probes, seq_len, in_dim, out_dim = 2, 6, 16, 8
    fmt = "FP8_E4M3"
    spec = get_format(fmt)
    name = "layer.proj"
    weight = torch.randn(out_dim, in_dim, generator=gen, dtype=torch.bfloat16)
    rendered = spec.quantize_dequantize(weight).to(torch.bfloat16)
    x = torch.randn(1, seq_len, in_dim, generator=gen, dtype=torch.bfloat16) * 3.0
    rows = x.reshape(-1, in_dim).float()
    g = torch.randn(probes, seq_len, out_dim, generator=gen, dtype=torch.bfloat16)
    contracts = {("fp8", 8, None, None, None): (spec, [fmt])}
    renders = {(name, fmt): rendered}

    shared_deltas = {}
    mask_a = torch.tensor([False, False, False, True, True, True], dtype=torch.bool)
    mask_b = torch.tensor([True, True, True, True, True, True], dtype=torch.bool)

    z_unmasked = _projection_scores(name, weight, g, x, rows, renders, contracts, {}, deltas=shared_deltas)[fmt]
    z_a = _projection_scores(name, weight, g, x, rows, renders, contracts, {}, deltas=shared_deltas, decode_mask=mask_a)[fmt]
    z_b = _projection_scores(name, weight, g, x, rows, renders, contracts, {}, deltas=shared_deltas, decode_mask=mask_b)[fmt]
    z_unmasked_again = _projection_scores(name, weight, g, x, rows, renders, contracts, {}, deltas=shared_deltas)[fmt]

    assert torch.allclose(z_unmasked, z_unmasked_again, rtol=0, atol=0)
    assert not torch.allclose(z_unmasked, z_a, rtol=1e-4, atol=1e-4)
    assert not torch.allclose(z_a, z_b, rtol=1e-4, atol=1e-4)


def test_projection_scores_grouped_linear_expands_per_token_decode_mask():
    gen = torch.Generator().manual_seed(99)
    probes, seq_len, groups, in_dim, width = 2, 6, 2, 16, 4
    out_dim = groups * width
    fmt = "FP8_E4M3"
    spec = get_format(fmt)
    name = "layer.grouped"
    weight = torch.randn(out_dim, in_dim, generator=gen, dtype=torch.bfloat16)
    rendered = spec.quantize_dequantize(weight).to(torch.bfloat16)
    x = torch.randn(1, seq_len, groups, in_dim, generator=gen, dtype=torch.bfloat16) * 3.0
    rows = x.reshape(-1, in_dim).float()
    g = torch.randn(probes, seq_len * groups, width, generator=gen, dtype=torch.bfloat16)
    contracts = {("fp8", 8, None, None, None): (spec, [fmt])}
    renders = {(name, fmt): rendered}
    mask = torch.tensor([False, False, True, True, True, True], dtype=torch.bool)

    got = _projection_scores(name, weight, g, x, rows, renders, contracts, {}, groups=groups, decode_mask=mask)[fmt]

    # Independent grouped oracle: expand per-token mask by groups, zero dx on decode rows, sum groups.
    row_mask = mask.repeat_interleave(groups)
    qx = _activation_qdq(x, spec, {}, name, fp32=True).reshape_as(rows).float()
    dx = (qx - rows).masked_fill(row_mask.unsqueeze(-1), 0.0)
    dw = (rendered - weight).float()
    wh = rendered.float()
    expected = torch.zeros(probes, dtype=torch.float32)
    for i in range(groups):
        part = slice(i * width, (i + 1) * width)
        y_err = rows[i::groups] @ dw[part].T + dx[i::groups] @ wh[part].T
        expected = expected + torch.einsum("ptw,tw->p", g[:, i::groups, :].float(), y_err)
    assert torch.allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_measure_b2_decode_always_a16_fail_closed_validation():
    gen = torch.Generator().manual_seed(11)
    fit_ids = torch.arange(8, dtype=torch.long).reshape(2, 4)
    weight = torch.randn(8, 16, generator=gen, dtype=torch.bfloat16)
    rendered = weight.clone()
    x = torch.randn(1, 4, 16, generator=gen, dtype=torch.bfloat16)
    g = torch.randn(1, 2, 4, 8, generator=gen, dtype=torch.bfloat16)
    name = "layer.proj"
    dense = {name: torch.nn.Linear(16, 8, bias=False)}
    windows = [[((name,), x, (weight,), g)], [((name,), x, (weight,), g)]]

    # Missing completion_mask fails closed.
    with pytest.raises(ValueError, match="completion_mask"):
        measure_b2(
            fit_ids, dense, {(name, "FP8_E4M3"): rendered}, ["FP8_E4M3"], {}, 2,
            windows=windows, decode_always_a16=True, completion_mask=None,
        )
    # Wrong shape fails closed.
    with pytest.raises(ValueError, match="completion_mask"):
        measure_b2(
            fit_ids, dense, {(name, "FP8_E4M3"): rendered}, ["FP8_E4M3"], {}, 2,
            windows=windows, decode_always_a16=True, completion_mask=torch.zeros(2, 3, dtype=torch.bool),
        )
    # Non-bool mask fails closed.
    with pytest.raises(ValueError, match="completion_mask"):
        measure_b2(
            fit_ids, dense, {(name, "FP8_E4M3"): rendered}, ["FP8_E4M3"], {}, 2,
            windows=windows, decode_always_a16=True, completion_mask=torch.zeros(2, 4, dtype=torch.int64),
        )
    # Non-bool decode_always_a16 fails closed.
    with pytest.raises(ValueError, match="decode_always_a16 must be a bool"):
        measure_b2(
            fit_ids, dense, {(name, "FP8_E4M3"): rendered}, ["FP8_E4M3"], {}, 2,
            windows=windows, decode_always_a16=1, completion_mask=torch.zeros(2, 4, dtype=torch.bool),
        )
    # Activation-quantized routed_moe fails closed (routed rows lack per-token alignment).
    with pytest.raises(ValueError, match="routed_moe"):
        measure_b2(
            fit_ids, {}, {(name, "FP8_E4M3"): rendered}, ["FP8_E4M3"], {}, 2,
            structures={name: "routed_moe"}, windows=windows,
            decode_always_a16=True, completion_mask=torch.zeros(2, 4, dtype=torch.bool),
        )
    # Weight-only routed_moe (BF16) succeeds under decode_always_a16=True because dx is unused.
    scores, seen = measure_b2(
        fit_ids, {}, {(name, "BF16"): rendered}, ["BF16"], {}, 2,
        structures={name: "routed_moe"}, windows=windows,
        decode_always_a16=True, completion_mask=torch.ones(2, 4, dtype=torch.bool),
    )
    assert scores[name, "BF16"] == 0.0
    assert seen[name] == 2


def test_measure_b2_enforces_monotonic_upper_envelope_for_a8_and_a4_in_production(monkeypatch):
    """Production measure_b2(..., decode_always_a16=True) lifts cancelling A4/A8 scores up to max(L(a), L(A8), L(A16))."""
    import prismaquant.perturbed_x_cache as pxc

    name = "layer.proj"
    in_dim, out_dim, seq_len, probes = 16, 1, 2, 1
    # Exact 1-weight 100x counterexample placed in channel 0: w=1.0, w_hat=0.9, x=1.0 (prompt token 0).
    weight = torch.zeros(out_dim, in_dim, dtype=torch.float32)
    weight[0, 0] = 1.0
    rendered = torch.zeros(out_dim, in_dim, dtype=torch.float32)
    rendered[0, 0] = 0.9
    x = torch.zeros(1, seq_len, in_dim, dtype=torch.float32)
    x[0, 0, 0] = 1.0  # prompt token
    x[0, 1, 0] = 0.0  # decode token
    g = torch.ones(1, probes, seq_len, out_dim, dtype=torch.float32)
    fit_ids = torch.arange(seq_len, dtype=torch.long).reshape(1, seq_len)
    completion_mask = torch.tensor([[False, True]], dtype=torch.bool)
    dense = {name: torch.nn.Linear(in_dim, out_dim, bias=False)}
    windows = [[((name,), x, (weight,), g)]]

    # Case 1 (A8 cancellation): q(x) = 1.1 -> raw L(A8) = 0.5*(0.9*1.1 - 1.0)^2 = 0.00005, L(A16) = 0.5*(0.9 - 1.0)^2 = 0.005.
    def fake_qdq_cancel(tensor, spec, maxima, qname, fp32=True):
        out = tensor.float().clone()
        out[..., 0] = out[..., 0] * 1.1
        return out

    monkeypatch.setattr(pxc, "_activation_qdq", fake_qdq_cancel)
    raw_scores, _ = measure_b2(
        fit_ids, dense, {(name, "FP8_E4M3"): rendered}, ["FP8_E4M3"], {}, probes,
        windows=windows, decode_always_a16=False,
    )
    guarded_scores, _ = measure_b2(
        fit_ids, dense, {(name, "FP8_E4M3"): rendered}, ["FP8_E4M3"], {}, probes,
        windows=windows, decode_always_a16=True, completion_mask=completion_mask,
    )
    assert raw_scores[name, "FP8_E4M3"] == pytest.approx(0.00005, rel=1e-5, abs=1e-8)
    assert guarded_scores[name, "FP8_E4M3"] == pytest.approx(0.005, rel=1e-5, abs=1e-8)

    # Case 2 (A4 with A8 spike dominating both A4 and A16):
    # A4 -> q(x) = 1.1 (L=0.00005), A8 -> q(x) = 1.5 (L=0.5*(0.9*1.5-1)^2=0.06125), A16 -> (L=0.005).
    def fake_qdq_a8_spike(tensor, spec, maxima, qname, fp32=True):
        out = tensor.float().clone()
        mult = 1.1 if int(spec.act_bits) == 4 else 1.5
        out[..., 0] = out[..., 0] * mult
        return out

    monkeypatch.setattr(pxc, "_activation_qdq", fake_qdq_a8_spike)
    nv_raw, _ = measure_b2(
        fit_ids, dense, {(name, "NVFP4"): rendered}, ["NVFP4"], {}, probes,
        windows=windows, decode_always_a16=False,
    )
    nv_guarded, _ = measure_b2(
        fit_ids, dense, {(name, "NVFP4"): rendered}, ["NVFP4"], {}, probes,
        windows=windows, decode_always_a16=True, completion_mask=completion_mask,
    )
    assert nv_raw[name, "NVFP4"] == pytest.approx(0.00005, rel=1e-5, abs=1e-8)
    assert nv_guarded[name, "NVFP4"] == pytest.approx(0.06125, rel=1e-5, abs=1e-8)


def test_stage1_decode_always_a16_identity_binding_across_join_and_prices(tmp_path):
    """decode_always_a16 is bound across stage1_decode_always_a16, join_stage1, and assemble_pqx_prices."""
    import json
    from safetensors.torch import save
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pact_campaign_io import write
    from prismaquant.pact_campaign_jobs import join_stage1
    from prismaquant.pact_campaign_prices import assemble_pqx_prices

    # 1. stage1_decode_always_a16 helper validation.
    assert stage1_decode_always_a16({}, False) is False
    assert stage1_decode_always_a16({"decode_always_a16": False}, False) is False
    assert stage1_decode_always_a16({"decode_always_a16": True}, True) is True
    with pytest.raises(ValueError, match="completion_mask"):
        stage1_decode_always_a16({"decode_always_a16": True}, False)
    with pytest.raises(ValueError, match="invalid Stage 1 decode_always_a16"):
        stage1_decode_always_a16({"decode_always_a16": 1}, True)

    # 2. assemble_pqx_prices refuses mixed decode_always_a16 shards and records decode_always_a16=True in schedule.
    u0, u1 = "model.layers.0.mlp.down_proj", "model.layers.1.mlp.down_proj"
    units = {
        u0: dict(structure="dense", in_features=128, out_features=128),
        u1: dict(structure="dense", in_features=128, out_features=128),
    }
    row = dict(b2=1.25, shape=[128, 128])
    s0_a16 = write(tmp_path, "s0_a16.json", codec.encoded(dict(
        token_scope="completion", decode_always_a16=True, per_unit={u0: {"EXL3_K3": row}},
    )))
    s1_a16 = write(tmp_path, "s1_a16.json", codec.encoded(dict(
        token_scope="completion", decode_always_a16=True, per_unit={u1: {"EXL3_K3": row}},
    )))
    s1_raw = write(tmp_path, "s1_raw.json", codec.encoded(dict(
        token_scope="completion", per_unit={u1: {"EXL3_K3": row}},
    )))
    s1_false = write(tmp_path, "s1_false.json", codec.encoded(dict(
        token_scope="completion", decode_always_a16=False, per_unit={u1: {"EXL3_K3": row}},
    )))
    out_ok = tmp_path / "prices_ok"
    assemble_pqx_prices(dict(units=units, sensitivity=[s0_a16, s1_a16], decode_always_a16=True), tmp_path, out_ok)
    sched = json.loads((out_ok / "schedule.json").read_bytes())
    assert sched["decode_always_a16"] is True

    with pytest.raises(ValueError, match="different PQX B2 draw"):
        assemble_pqx_prices(dict(units=units, sensitivity=[s0_a16, s1_raw]), tmp_path, tmp_path / "prices_mix")
    with pytest.raises(ValueError, match="invalid B2 decode_always_a16"):
        assemble_pqx_prices(dict(units=units, sensitivity=[s0_a16, s1_false]), tmp_path, tmp_path / "prices_false")
    with pytest.raises(ValueError, match="different B2 decode_always_a16"):
        assemble_pqx_prices(dict(units=units, sensitivity=[s0_a16, s1_a16], decode_always_a16=False),
                             tmp_path, tmp_path / "prices_spec_mismatch")

    # 3. join_stage1 binds decode_always_a16 in draw_identity, sensitivity.json validation, and stage1_inputs.
    jroot = tmp_path / "join_test"
    jroot.mkdir()
    fit_ref = write(jroot, "fit_ids.safetensors", save({
        "input_ids": torch.arange(8, dtype=torch.long).reshape(2, 4),
        "completion_mask": torch.tensor([[False, False, True, True], [False, True, True, True]], dtype=torch.bool),
    }))
    src_ref = write(jroot, "sources.json", codec.encoded({"model.safetensors": "1" * 64}))
    topo = dict(blocks=[
        dict(layer=0, module="m0", members=[u0], candidate_formats=[["URTQ1_KA3_M0000", "URTQ1_KA3_M0000"]]),
        dict(layer=1, module="m1", members=[u1], candidate_formats=[["URTQ1_KA3_M0000", "URTQ1_KA3_M0000"]]),
    ])
    topo_ref = write(jroot, "topo.json", codec.encoded(topo))
    plan = dict(topology_sha256=topo_ref["sha256"], fixed_members={}, stacks={})
    plan_ref = write(jroot, "plan.json", codec.encoded(plan))
    blob_bytes = b"wire-payload-bytes"
    blob_ref = write(jroot, "wire.bin", blob_bytes)

    def make_shard(tag, block_name, unit_name, *, input_flag=False, sens_flag=False):
        sdir = jroot / tag
        sdir.mkdir()
        wblob = write(sdir, "w.bin", blob_bytes)
        wrec = dict(file="w.bin", blob_sha256=wblob["sha256"], source_wire_sha256=wblob["sha256"],
                    blob_bytes=len(blob_bytes))
        cache_ref = write(sdir, "cache.json", codec.encoded(dict(catalog={"URTQ1_KA3_M0000": {unit_name: wrec}})))
        sens_doc = dict(
            plan_inputs_sha256=plan_ref["sha256"],
            weights_sha256="1" * 64,
            routing_traces_sha256=None,
            fit_ids_sha256=fit_ref["sha256"],
            token_scope="completion",
            completion_tokens=5,
            total_seqs=2,
            seq_len=4,
            k_probes=2,
            seed_base=0,
            temperature=1.0,
            gate_estimator="swiglu_finite_delta_v1", probe_distribution="rademacher",
            components=["W", "A", "WA"],
            weight_delta_contract="fp32_render_and_delta_with_fp32_accumulation",
            per_unit={unit_name: {"URTQ1_KA3_M0000": dict(b2=1.0, wire_sha256=wblob["sha256"], shape=[128, 128])}},
            **({"decode_always_a16": True} if sens_flag else {}),
        )
        sens_ref = write(sdir, "sensitivity.json", codec.encoded(sens_doc))
        inputs = dict(
            topology=topo_ref, plan_inputs=plan_ref, fit_ids=fit_ref, source_files=src_ref,
            block=block_name, start=0, end=1, k_probes=2, seed_base=0, token_scope="completion",
            **({"decode_always_a16": True} if input_flag else {}),
        )
        shard_doc = dict(block=block_name, start=0, end=1, inputs=inputs, cache=cache_ref, sensitivity=sens_ref)
        ref = write(sdir, "shard.json", codec.encoded(shard_doc))
        return dict(ref, path=f"{tag}/shard.json")

    sh0_on = make_shard("sh0_on", "m0", u0, input_flag=True, sens_flag=True)
    sh1_on = make_shard("sh1_on", "m1", u1, input_flag=True, sens_flag=True)
    sh0_off = make_shard("sh0_off", "m0", u0, input_flag=False, sens_flag=False)
    sh1_off = make_shard("sh1_off", "m1", u1, input_flag=False, sens_flag=False)
    sh1_tamper = make_shard("sh1_tamper", "m1", u1, input_flag=True, sens_flag=False)
    base_spec = dict(topology=topo_ref, plan_inputs=plan_ref, allow_historical_replay=True)

    # Matching decode_always_a16=True shards join cleanly with distinct stage1_draw_sha256 and recorded stage1_inputs.
    j_on, j_off = jroot / "joined_on", jroot / "joined_off"
    join_stage1(base_spec | dict(shards=[sh0_on, sh1_on], decode_always_a16=True), jroot, j_on)
    join_stage1(base_spec | dict(shards=[sh0_off, sh1_off]), jroot, j_off)
    cat_on = json.loads((j_on / "catalog.json").read_bytes())
    cat_off = json.loads((j_off / "catalog.json").read_bytes())
    assert cat_on["stage1_inputs"]["decode_always_a16"] is True
    assert "decode_always_a16" not in cat_off["stage1_inputs"]
    assert cat_on["stage1_draw_sha256"] != cat_off["stage1_draw_sha256"]

    # Mixing decode_always_a16=True and False shards fails closed.
    with pytest.raises(ValueError, match="shards used different Stage 1 decode_always_a16"):
        join_stage1(base_spec | dict(shards=[sh0_on, sh1_off]), jroot, jroot / "bad_mix")
    # Join spec disagreeing with shard decode_always_a16 fails closed.
    with pytest.raises(ValueError, match="join decode_always_a16 differs"):
        join_stage1(base_spec | dict(shards=[sh0_on, sh1_on], decode_always_a16=False), jroot, jroot / "bad_spec")
    # Sensitivity.json omitting decode_always_a16 when shard inputs enabled it fails closed.
    with pytest.raises(ValueError, match="wrong B2 measurement scope or protocol"):
        join_stage1(base_spec | dict(shards=[sh0_on, sh1_tamper]), jroot, jroot / "bad_sens")

    # 4. cost_table refuses mixing decode_always_a16 shards, invalid False in doc, and spec mismatch.
    from types import SimpleNamespace
    from prismaquant.pact_campaign_prices import cost_table

    receipt = SimpleNamespace(
        scope=SimpleNamespace(profile_sha256=plan_ref["sha256"], checkpoint_sha256="1" * 64,
                              routing_trace_sha256=None),
        evidence={"fit_ids": SimpleNamespace(sha256=fit_ref["sha256"])},
    )
    ct_base = dict(
        plan_inputs_sha256=plan_ref["sha256"], weights_sha256="1" * 64, routing_traces_sha256=None,
        fit_ids_sha256=fit_ref["sha256"], token_scope="completion", completion_tokens=5,
        total_seqs=2, seq_len=4, k_probes=2, seed_base=0, temperature=1.0,
        gate_estimator="swiglu_finite_delta_v1", probe_distribution="rademacher", components=["W", "A", "WA"],
    )
    ct_fmt = "TESSERA_BF16_K1_R768"
    c0_on = write(jroot, "c0_on.json", codec.encoded(
        ct_base | dict(decode_always_a16=True, per_unit={u0: {ct_fmt: dict(b2=0.0)}})))
    c1_on = write(jroot, "c1_on.json", codec.encoded(
        ct_base | dict(decode_always_a16=True, per_unit={u1: {ct_fmt: dict(b2=0.0)}})))
    c1_off = write(jroot, "c1_off.json", codec.encoded(
        ct_base | dict(per_unit={u1: {ct_fmt: dict(b2=0.0)}})))
    c1_false = write(jroot, "c1_false.json", codec.encoded(
        ct_base | dict(decode_always_a16=False, per_unit={u1: {ct_fmt: dict(b2=0.0)}})))

    got_ct = cost_table(dict(sensitivity=[c0_on, c1_on], decode_always_a16=True), jroot, receipt)
    assert set(got_ct) == {u0, u1}
    with pytest.raises(ValueError, match="different probes"):
        cost_table(dict(sensitivity=[c0_on, c1_off]), jroot, receipt)
    with pytest.raises(ValueError, match="invalid B2 decode_always_a16"):
        cost_table(dict(sensitivity=[c0_on, c1_false]), jroot, receipt)
    with pytest.raises(ValueError, match="B2 decode_always_a16 differs from spec"):
        cost_table(dict(sensitivity=[c0_on, c1_on], decode_always_a16=False), jroot, receipt)


def test_measure_b2_decode_always_a16_sequence_rows_exact_replay(monkeypatch):
    """P1 #4: B2Rows committed under decode_always_a16=True must match the guarded scalar bit-for-bit."""
    import prismaquant.perturbed_x_cache as pxc
    from prismaquant.pact_b2_rows import B2Rows, joint_b2, ordered_sum, sequence_tails

    name = "layer.proj"
    in_dim, out_dim, seq_len, probes = 16, 1, 2, 1
    weight = torch.zeros(out_dim, in_dim, dtype=torch.float32)
    weight[0, 0] = 1.0
    rendered = torch.zeros(out_dim, in_dim, dtype=torch.float32)
    rendered[0, 0] = 0.9
    x = torch.zeros(1, seq_len, in_dim, dtype=torch.float32)
    x[0, 0, 0] = 1.0  # prompt token
    x[0, 1, 0] = 0.0  # decode token
    g = torch.ones(1, probes, seq_len, out_dim, dtype=torch.float32)
    fit_ids = torch.arange(seq_len, dtype=torch.long).reshape(1, seq_len)
    completion_mask = torch.tensor([[False, True]], dtype=torch.bool)
    dense = {name: torch.nn.Linear(in_dim, out_dim, bias=False)}
    windows = [[((name,), x, (weight,), g)]]

    # 1. A8 cancellation -> A16 wins (0.005 vs raw 0.00005).
    def fake_qdq_cancel(tensor, spec, maxima, qname, fp32=True):
        out = tensor.float().clone()
        out[..., 0] = out[..., 0] * 1.1
        return out

    monkeypatch.setattr(pxc, "_activation_qdq", fake_qdq_cancel)
    rows_a8 = B2Rows(1, probes)
    guarded_a8, _ = measure_b2(
        fit_ids, dense, {(name, "FP8_E4M3"): rendered}, ["FP8_E4M3"], {}, probes,
        windows=windows, decode_always_a16=True, completion_mask=completion_mask, sequence_rows=rows_a8,
    )
    out_a8 = rows_a8.result()[name, "FP8_E4M3"]
    assert guarded_a8[name, "FP8_E4M3"] == pytest.approx(0.005, rel=1e-5, abs=1e-8)
    assert ordered_sum(out_a8["b2_seq"].tolist()) == guarded_a8[name, "FP8_E4M3"]
    assert joint_b2({(name, "FP8_E4M3"): out_a8["z"]}, {name: "FP8_E4M3"}, probes) == guarded_a8[name, "FP8_E4M3"]
    assert out_a8["b2_seq"][0].item() == guarded_a8[name, "FP8_E4M3"]

    # 2. A4 cancellation with A8 spike -> A8 wins (0.06125 vs A4 0.00005 and A16 0.005).
    def fake_qdq_a8_spike(tensor, spec, maxima, qname, fp32=True):
        out = tensor.float().clone()
        mult = 1.1 if int(spec.act_bits) == 4 else 1.5
        out[..., 0] = out[..., 0] * mult
        return out

    monkeypatch.setattr(pxc, "_activation_qdq", fake_qdq_a8_spike)
    rows_a4 = B2Rows(1, probes)
    guarded_a4, _ = measure_b2(
        fit_ids, dense, {(name, "NVFP4"): rendered}, ["NVFP4"], {}, probes,
        windows=windows, decode_always_a16=True, completion_mask=completion_mask, sequence_rows=rows_a4,
    )
    out_a4 = rows_a4.result()[name, "NVFP4"]
    assert guarded_a4[name, "NVFP4"] == pytest.approx(0.06125, rel=1e-5, abs=1e-8)
    assert ordered_sum(out_a4["b2_seq"].tolist()) == guarded_a4[name, "NVFP4"]
    assert joint_b2({(name, "NVFP4"): out_a4["z"]}, {name: "NVFP4"}, probes) == guarded_a4[name, "NVFP4"]
    assert out_a4["b2_seq"][0].item() == guarded_a4[name, "NVFP4"]

    # 3. Multi-sequence, multi-probe, mixed formats (BF16 weight-only + FP8_E4M3 -> A16 + NVFP4 -> A8) with batch=2.
    # For u_cancel: A8/A4 mult=1.1 cancels so A16 wins.
    # For u_spike: A4 mult=1.1 cancels while paired A8 mult=4.0 spikes strictly above A16 on all 3 sequences.
    def fake_qdq_multi(tensor, spec, maxima, qname, fp32=True):
        out = tensor.float().clone()
        mult = 1.1 if int(spec.act_bits) == 4 else (4.0 if qname == "layer.spike" else 1.1)
        out[..., 0] = out[..., 0] * mult
        return out

    monkeypatch.setattr(pxc, "_activation_qdq", fake_qdq_multi)
    seqs, multi_probes, multi_len = 3, 2, 3
    fit_multi = torch.arange(seqs * multi_len, dtype=torch.long).reshape(seqs, multi_len)
    mask_multi = torch.tensor(
        [[False, False, True], [False, True, True], [False, False, True]],
        dtype=torch.bool,
    )
    # Build two units in the same draw: layer.cancel (FP8_E4M3 -> A16 wins) and layer.spike (NVFP4 -> A8 wins).
    u_cancel, u_spike = "layer.cancel", "layer.spike"
    xs_multi = []
    gs_multi = []
    for s_idx, scale in enumerate((1.0, 2.0, 0.5)):
        xs_s = torch.zeros(1, multi_len, in_dim, dtype=torch.float32)
        xs_s[0, 0, 0] = scale
        xs_s[0, 1, 0] = 0.25 * scale
        xs_s[0, 2, 0] = 5.0  # decode token (masked out by completion_mask)
        gs_s = torch.zeros(1, multi_probes, multi_len, out_dim, dtype=torch.float32)
        gs_s[0, 0, :, 0] = 1.0 + 0.3 * s_idx
        gs_s[0, 1, :, 0] = -0.7 - 0.2 * s_idx
        xs_multi.append(xs_s)
        gs_multi.append(gs_s)
    windows_multi = [
        [((u_cancel,), xs_s, (weight,), gs_s), ((u_spike,), xs_s.clone(), (weight,), gs_s)]
        for xs_s, gs_s in zip(xs_multi, gs_multi, strict=True)
    ]
    dense_multi = {
        u_cancel: torch.nn.Linear(in_dim, out_dim, bias=False),
        u_spike: torch.nn.Linear(in_dim, out_dim, bias=False),
    }
    renders_multi = {
        (u_cancel, "BF16"): rendered,
        (u_cancel, "FP8_E4M3"): rendered,
        (u_cancel, "NVFP4"): rendered,
        (u_spike, "BF16"): rendered,
        (u_spike, "FP8_E4M3"): rendered,
        (u_spike, "NVFP4"): rendered,
    }
    rows_multi = B2Rows(seqs, multi_probes)
    scores_multi, _ = measure_b2(
        fit_multi, dense_multi, renders_multi, ["BF16", "FP8_E4M3", "NVFP4"], {}, multi_probes,
        windows=windows_multi, batch=2, decode_always_a16=True, completion_mask=mask_multi,
        sequence_rows=rows_multi,
    )
    res_multi = rows_multi.result()
    z_map = {k: v["z"] for k, v in res_multi.items()}
    seq_map = {k: v["b2_seq"] for k, v in res_multi.items()}
    for key in renders_multi:
        unit_name, fmt = key
        assert ordered_sum(seq_map[key].tolist()) == scores_multi[key]
        assert joint_b2(z_map, {unit_name: fmt}, multi_probes) == scores_multi[key]
    # BF16 (weight-only) and lifted FP8_E4M3 (A16 wins) must have identical winning rows on u_cancel!
    assert torch.equal(seq_map[u_cancel, "FP8_E4M3"], seq_map[u_cancel, "BF16"])
    assert torch.equal(z_map[u_cancel, "FP8_E4M3"], z_map[u_cancel, "BF16"])
    # NVFP4 on u_spike lifts to A8 (strictly larger than weight-only BF16 on the same x/g/w, matching FP8_E4M3).
    assert scores_multi[u_spike, "NVFP4"] == scores_multi[u_spike, "FP8_E4M3"]
    assert scores_multi[u_spike, "NVFP4"] > scores_multi[u_spike, "BF16"]
    assert torch.equal(seq_map[u_spike, "NVFP4"], seq_map[u_spike, "FP8_E4M3"])
    assert torch.equal(z_map[u_spike, "NVFP4"], z_map[u_spike, "FP8_E4M3"])
    # R9 sequence_tails uses the lifted per-sequence rows, not the cancelled raw A4 rows.
    counts = torch.tensor([1, 2, 1], dtype=torch.long)
    tails = sequence_tails(seq_map, {u_spike: "NVFP4"}, counts)
    expected_kl = seq_map[u_spike, "NVFP4"] * counts.sum() / counts
    assert torch.equal(tails["kl_hat"], expected_kl)
    assert tails["kl_max_pred"] == float(expected_kl.max())

    # 4. No-lift case (raw A8 already strictly larger than A16): raw z retained identically.
    rows_nolift = B2Rows(1, probes)
    scores_nolift, _ = measure_b2(
        fit_ids, {u_spike: torch.nn.Linear(in_dim, out_dim, bias=False)},
        {(u_spike, "FP8_E4M3"): rendered}, ["FP8_E4M3"], {}, probes,
        windows=[[((u_spike,), x, (weight,), g)]],
        decode_always_a16=True, completion_mask=completion_mask, sequence_rows=rows_nolift,
    )
    out_nolift = rows_nolift.result()[u_spike, "FP8_E4M3"]
    assert scores_nolift[u_spike, "FP8_E4M3"] == pytest.approx(0.5 * (0.9 * 4.0 - 1.0) ** 2, rel=1e-5, abs=1e-8)
    assert ordered_sum(out_nolift["b2_seq"].tolist()) == scores_nolift[u_spike, "FP8_E4M3"]
    assert joint_b2({(u_spike, "FP8_E4M3"): out_nolift["z"]}, {u_spike: "FP8_E4M3"}, probes) == scores_nolift[u_spike, "FP8_E4M3"]


def test_assemble_prices_unconditionally_cross_checks_joined_catalog_and_binds_schedule_identity(tmp_path):
    """P1 #3: Ordinary (non-adaptive) assemble_prices unconditionally cross-checks joined catalog
    sensitivity_shards_sha256 and stage1_inputs.decode_always_a16 even when spec omits decode_always_a16,
    and binds decode_always_a16=True into schedule.json identity and PhysicalSchedule.read()."""
    from safetensors.torch import save
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.model_profiles import profile_from_config
    from prismaquant.pact_campaign_io import campaign_json, pin, write
    from prismaquant.pact_campaign_plan import format_entry
    from prismaquant.pact_campaign_prices import assemble_prices, sensitivity_shards_digest
    from prismaquant.pact_campaign_receipt import assemble_stage2
    from prismaquant.pact_campaign_report import file_ref
    from prismaquant.pact_v2_binder import PhysicalSchedule
    from prismaquant.tessera_runtime_contract import installed_runtime_snapshot
    from tests.pact_v2_fixtures import BF, QWEN4_ARCH, QWEN4_CODE, QWEN4_IMAGE

    def put(name, value):
        return write(tmp_path, name, codec.encoded(value))

    fmt, moe = BF + "_R1024", "model.layers.0.mlp.experts"
    roles = [dict(expert=e, role=f"{p}_proj", tensor=f"{moe}.{e}.{p}_proj.weight", rows=256, cols=256, q256=1024,
                  group="w2" if p == "down" else "w13", storage_expert=e, wire=f"{moe}.{e}.{p}_proj.wire",
                  cached_blob_sha256=f"{e}{i}" * 32, blob_bytes=40 + 3 * e + i)
             for e in range(2) for i, p in enumerate(("gate", "up", "down"))]
    units = [r["tensor"].removesuffix(".weight") for r in roles]
    block = dict(layer_index=0, module=moe, members=units, group_name=moe, operator_suffix=moe, input_alias="input",
                 candidate_formats=[[fmt, fmt]])
    topo = put("topology", dict(blocks=[block], edges=[], fixed_wire_manifest={}, fixed_resident=[5, 5]))
    plan = dict(tensor_parallel=1, expert_parallel=2, stacks={moe: dict(layer=0, experts=2, source=moe)},
                engine_options=dict(enable_expert_parallel=True), shared_files={}, topology_sha256=topo["sha256"],
                architectures=[QWEN4_ARCH], fixed_members={}, source_keys={}, producer_modules={},
                expert_units={u: dict(tensor=u + ".weight") for u in units}, format_entries={fmt: format_entry(fmt)})
    plan["runtime_modules"] = {moe: profile_from_config(plan).to_vllm_internal_name(moe)}
    files = put("files", {"model": "1" * 64})
    inputs = dict(plan_inputs=put("plan", plan), topology=topo, source_files=files, image=QWEN4_IMAGE,
                  fit_ids=write(tmp_path, "fit", save({
                      "input_ids": torch.tensor([[1, 2]]),
                      "completion_mask": torch.tensor([[False, True]]),
                  })),
                  gate_ids=write(tmp_path, "gate", save({"input_ids": torch.tensor([[2]])})))
    traces = write(tmp_path, "traces", save({"fit.layers.0.topk_ids": torch.tensor([[[0, 1], [0, 1]]])}))
    capture = put("capture", dict(inputs=inputs, routing_traces=traces))
    measurement = dict(source_files_sha256=files["sha256"], split="fit", ids_sha256=inputs["fit_ids"]["sha256"],
                       routing_sha256=traces["sha256"], route_capture_sha256=capture["sha256"],
                       plan_inputs_sha256=inputs["plan_inputs"]["sha256"], reps=8,
                       phases={"decode": dict(windows=[0], context_length=1)})
    runtime = dict(**QWEN4_CODE, tp=1, ep=2, ep_size=2, world_size=2, flags={}, packages={}, execution_mode="eager",
                   decode_once="0", contract_sha256=installed_runtime_snapshot().sha256,
                   image_digest=QWEN4_IMAGE.split("@")[1])
    container = sum(r["blob_bytes"] for r in roles)
    fit = dict(tp_size=1, ep_size=2, ranks=[dict(rank=0), dict(rank=1)])
    manifest = put("manifest", dict(modules={moe: dict(family="TESSERA_BF16", roles=roles, container_bytes=container,
                                                       source_layout="unpacked_per_expert")},
                                    totals=dict(per_rank=fit, on_disk_bytes=container)))
    frames = [{moe: {r["wire"]: dict(bytes=r["blob_bytes"]) for r in roles if r["expert"] == e}} for e in range(2)]
    local = [{moe: [e]} for e in range(2)]
    ranks = [dict(rank=r, tp_rank=0, ep_rank=r, local_expert_ids=local[r], rank_frames_sha256=codec.sha256(frames[r]))
             for r in range(2)]
    export = put("export", dict(manifest_sha256=manifest["sha256"], plan_inputs_sha256=measurement["plan_inputs_sha256"],
                                source_files_sha256=files["sha256"], rank_frames=frames,
                                parallelism=dict(tp_size=1, ep_size=2, world_size=2, ranks=ranks)))
    arm = dict(manifest=manifest, export_binding=export, census=[], trials=[])
    launch = dict(symbol="kernel", decoder="decoder", platform="sm_121", contract="bf16_unquantized",
                  policy="TESSERA_BF16:resident", shape="M1:N512:K256", state="served", reason=None)
    wire_bytes = [sum(f["bytes"] for f in frame[moe].values()) for frame in frames]
    for rank in range(2):
        prefix = "rank1/" if rank else ""
        key = f"{prefix}{fmt}/{moe}"
        op = dict(rank=rank, modules=[moe], family=BF, structure="routed_moe", activation_contract="bf16_unquantized",
                  quantizer="bf16_unquantized", role_order=units, role_rows=[256] * 6, columns=256,
                  reference_rungs=[1024] * 6, alias="input", launches={"decode": ["kernel", "decoder"]})
        backings = [dict(rank=rank, backing=name, byte_count=size, owners=[dict(operator=owner, module=name, tensor="weight")])
                    for name, size, owner in [("norm", 5, prefix + "stock"), (moe, 10 + rank, key)]]
        worker = dict(world_size=2, world_rank=rank, tp_size=1, tp_rank=0, ep_size=2, ep_rank=rank, host=f"worker-{rank}",
                      global_expert_order={moe: [0, 1]}, local_expert_ids=local[rank],
                      local_expert_map_sha256=codec.sha256(local[rank]))
        census = put(f"census-{rank}", dict(
            worker, rank=rank, runtime=runtime, graph_mode="none", peak_memory_bytes=20 + rank, arm="fit",
            measurement=measurement, placement=dict(layout="uniform"), isolated_stream_prime_cycles=1000,
            operators={key: op}, fixed_modules=["norm"], backings=backings, resident_cuda_bytes=15 + rank,
            export_binding_sha256=export["sha256"], checkpoint_manifest_sha256=manifest["sha256"],
            rank_frames_sha256=codec.sha256(frames[rank]), rank_wire_bytes={moe: wire_bytes[rank]},
            wire_container_bytes={moe: container}, launch_records={"decode": {moe: launch}},
            native_extensions={"fixture.so": "b" * 64}, collective_bytes=0))
        arm["census"].append(census)
        draw = dict(isolated={moe: 4 + rank}, whole=4 + rank, left={}, right={}, joined={})
        rows = [dict(phase="decode", rep=i, order=[moe], A=draw, B=draw) for i in range(8)]
        arm["trials"].append(put(f"trial-{rank}", dict(census_sha256=census["sha256"], prime_cycles=1000,
                                                       measurement=measurement, rows=rows)))
    out_s2 = tmp_path / "stage2"
    assemble_stage2(dict(inputs, routing_traces=traces, route_capture=capture, capture_image=QWEN4_IMAGE,
                         arms={"fit": arm}, scope=dict(checkpoint_kind="checkpoint", ep=2)), tmp_path, out_s2)
    receipt = campaign_json((out_s2 / "commingling_penalties.json").read_bytes())

    cat_body = {fmt: {u: dict(blob_sha256=r["cached_blob_sha256"], blob_bytes=r["blob_bytes"],
                              source_wire_sha256=r["cached_blob_sha256"])
                      for u, r in zip(units, roles)}}
    b2_body = dict(
        plan_inputs_sha256=inputs["plan_inputs"]["sha256"], weights_sha256="1" * 64,
        routing_traces_sha256=traces["sha256"], fit_ids_sha256=inputs["fit_ids"]["sha256"],
        total_seqs=1, k_probes=1, seed_base=42, seq_len=2, token_scope="completion", completion_tokens=1,
        gate_estimator="swiglu_finite_delta_v1", probe_distribution="fixture", temperature=1, components=["W", "A", "WA"],
        per_unit={u: {fmt: dict(b2=i, shape=[256, 256], wire_sha256=r["cached_blob_sha256"])}
                  for i, (u, r) in enumerate(zip(units, roles))},
    )
    b2_on = put("b2_on", b2_body | {"decode_always_a16": True})
    b2_off = put("b2_off", b2_body)

    cat_on = put("cat_on", dict(
        catalog=cat_body,
        stage1_draw_sha256="a" * 64,
        sensitivity_shards_sha256=sensitivity_shards_digest([b2_on]),
        stage1_inputs=dict(decode_always_a16=True),
    ))
    cat_off = put("cat_off", dict(
        catalog=cat_body,
        stage1_draw_sha256="b" * 64,
        sensitivity_shards_sha256=sensitivity_shards_digest([b2_off]),
        stage1_inputs={},
    ))
    cat_on_forged_digest = put("cat_on_forged", dict(
        catalog=cat_body,
        stage1_draw_sha256="a" * 64,
        sensitivity_shards_sha256=sensitivity_shards_digest([b2_off]),
        stage1_inputs=dict(decode_always_a16=True),
    ))
    cat_off_forged_digest = put("cat_off_forged", dict(
        catalog=cat_body,
        stage1_draw_sha256="b" * 64,
        sensitivity_shards_sha256=sensitivity_shards_digest([b2_on]),
        stage1_inputs={},
    ))
    cat_stripped = put("cat_stripped", dict(catalog=cat_body))
    cat_bad_flag = put("cat_bad_flag", dict(
        catalog=cat_body,
        stage1_draw_sha256="c" * 64,
        sensitivity_shards_sha256=sensitivity_shards_digest([b2_off]),
        stage1_inputs=dict(decode_always_a16=False),
    ))

    # Note: spec intentionally OMITS "decode_always_a16" (ordinary non-adaptive assemble_prices call).
    base_spec = dict(
        plan_inputs=inputs["plan_inputs"], topology=topo, receipt=file_ref(out_s2 / "commingling_penalties.json"),
        scope=put("scope", receipt["scope"]), image=QWEN4_IMAGE,
        runtime_contract=write(tmp_path, "contract", installed_runtime_snapshot().raw), trial_evidence="trace",
    )

    def qualify(*args, **kwargs):
        return dict(agreement=dict(agrees=True), problems=[], platform="sm_121")

    # 1. Joined guarded catalog + unguarded sensitivity shards -> fails closed on shard digest.
    with pytest.raises(ValueError, match="prices differ from joined sensitivity shards"):
        assemble_prices(base_spec | dict(catalog=cat_on, sensitivity=[b2_off]), tmp_path, tmp_path / "fail_digest",
                        qualify, lambda info: None)
    assert not (tmp_path / "fail_digest" / "schedule.json").exists()

    # 2. Joined guarded catalog with forged shard digest + unguarded shards -> fails closed on stage1_inputs flag.
    with pytest.raises(ValueError, match="B2 decode_always_a16 differs from joined catalog"):
        assemble_prices(base_spec | dict(catalog=cat_on_forged_digest, sensitivity=[b2_off]),
                        tmp_path, tmp_path / "fail_forged_on", qualify, lambda info: None)
    assert not (tmp_path / "fail_forged_on" / "schedule.json").exists()

    # 3. Joined unguarded catalog with forged shard digest + guarded shards -> fails closed on stage1_inputs flag.
    with pytest.raises(ValueError, match="B2 decode_always_a16 differs from joined catalog"):
        assemble_prices(base_spec | dict(catalog=cat_off_forged_digest, sensitivity=[b2_on]),
                        tmp_path, tmp_path / "fail_forged_off", qualify, lambda info: None)

    # 4. Stripped catalog (no stage1_inputs) + guarded shards -> fails closed.
    with pytest.raises(ValueError, match="B2 decode_always_a16 differs from joined catalog"):
        assemble_prices(base_spec | dict(catalog=cat_stripped, sensitivity=[b2_on]),
                        tmp_path, tmp_path / "fail_stripped", qualify, lambda info: None)

    # 5. Invalid non-True stage1_inputs.decode_always_a16 -> fails closed.
    with pytest.raises(ValueError, match="invalid catalog stage1_inputs decode_always_a16"):
        assemble_prices(base_spec | dict(catalog=cat_bad_flag, sensitivity=[b2_off]),
                        tmp_path, tmp_path / "fail_bad_flag", qualify, lambda info: None)

    # 6. Matching guarded joined catalog + guarded shards -> succeeds, binds schedule.json & prices.json identity,
    #    and parses cleanly through PhysicalSchedule.read().
    out_on, out_off = tmp_path / "prices_on", tmp_path / "prices_off"
    assemble_prices(base_spec | dict(catalog=cat_on, sensitivity=[b2_on]), tmp_path, out_on, qualify, lambda info: None)
    assemble_prices(base_spec | dict(catalog=cat_off, sensitivity=[b2_off]), tmp_path, out_off, qualify, lambda info: None)

    prices_on = campaign_json((out_on / "prices.json").read_bytes())
    prices_off = campaign_json((out_off / "prices.json").read_bytes())
    sched_on = campaign_json((out_on / "schedule.json").read_bytes())
    sched_off = campaign_json((out_off / "schedule.json").read_bytes())

    assert prices_on["decode_always_a16"] is True
    assert sched_on["decode_always_a16"] is True
    assert "decode_always_a16" not in prices_off
    assert "decode_always_a16" not in sched_off
    assert prices_on["schedule"]["sha256"] != prices_off["schedule"]["sha256"]

    parsed_on = PhysicalSchedule.read(pin(out_on, prices_on["schedule"]))
    parsed_off = PhysicalSchedule.read(pin(out_off, prices_off["schedule"]))
    assert parsed_on.decode_always_a16 is True
    assert parsed_off.decode_always_a16 is False

    # 7. PhysicalSchedule.read() accepts bool False (round-tripping asdict(PhysicalSchedule)) and refuses non-bool.
    false_sched_ref = write(tmp_path, "false_sched.json", codec.encoded(sched_off | {"decode_always_a16": False}))
    assert PhysicalSchedule.read(pin(tmp_path, false_sched_ref)).decode_always_a16 is False
    bad_sched_ref = write(tmp_path, "bad_sched.json", codec.encoded(sched_off | {"decode_always_a16": 1}))
    with pytest.raises(ValueError, match="decode_always_a16 must be a bool"):
        PhysicalSchedule.read(pin(tmp_path, bad_sched_ref))
