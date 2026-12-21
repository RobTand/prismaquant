"""Stage 1 B2 precision and per-sequence rows (T-B2-1..3, T-TAIL-1, T-JOINT-1)."""
import itertools

import numpy as np
import pytest
import torch

from prismaquant.pact_b2_rows import B2Rows, joint_b2, sequence_tails
from prismaquant.pact_campaign_probe import measure_b2

A4, A2 = "ATGQ1_KA4_M0000", "ATGQ1_KA2_M0000"
U = 2.0 ** -24  # FP32 unit roundoff


def _sequential(values):
    total = 0.0
    for value in values:  # Python 3.12 sum() compensates; B2 accumulates left to right.
        total += value
    return total


def _b2(renders, windows, probes, fmts=(A4,), rows=None):
    fit = torch.zeros(len(windows), 1, dtype=torch.long)
    return measure_b2(fit, {}, renders, list(fmts), {}, probes, windows=windows, sequence_rows=rows)[0]


def test_all_sign_vectors_give_the_exact_quadratic_form():
    """T-B2-1: with all 16 sign vectors, B2 = 1/2 vec(dW)^T ((x x^T) kron J^T J) vec(dW) exactly."""
    j = torch.tensor([[2., -1, 0, 1], [1, 3, -2, 0], [0, 1, 1, -1], [-1, 0, 2, 2]])
    dw, x = torch.tensor([[1.], [-2.], [3.], [1.]]), torch.tensor([[3.]])
    signs = torch.tensor(list(itertools.product((-1., 1.), repeat=4)))
    g = (signs @ j).reshape(16, 1, 4)
    b2 = _b2({("p", A4): dw}, [[(("p",), x, (torch.zeros(4, 1),), g)]], 16)[("p", A4)]
    f = torch.kron(x.double() @ x.double().T, j.double().T @ j.double())
    assert b2 == 0.5 * float(dw.double().reshape(-1) @ f @ dw.double().reshape(-1))


def test_bf16_source_is_scored_against_the_fp32_render_without_bf16_rounding():
    """258 - (1 + 2^-7) is exact in FP32 and not representable in BF16."""
    source, rendered = torch.tensor([[1 + 2 ** -7]], dtype=torch.bfloat16), torch.tensor([[258.]])
    b2 = _b2({("p", A4): rendered}, [[(("p",), torch.ones(1, 1, dtype=torch.bfloat16), (source,), torch.ones(1, 1, 1))]], 1)
    assert b2[("p", A4)] == (258 - (1 + 2 ** -7)) ** 2 / 2
    b2 = _b2({("p", A4): rendered.bfloat16()}, [[(("p",), torch.ones(1, 1), (source,), torch.ones(1, 1, 1))]], 1)
    assert b2[("p", A4)] == (258 - (1 + 2 ** -7)) ** 2 / 2


def _case(seed, sequences=5, probes=3, tokens=4, k=8, n=6, skip=(2,)):
    gen = torch.Generator().manual_seed(seed)
    weight = torch.randn(n, k, generator=gen).bfloat16()
    renders = {("p", f): (weight.float() + 0.1 * torch.randn(n, k, generator=gen)) for f in (A4, A2)}
    xs = [torch.randn(tokens, k, generator=gen).bfloat16() for _ in range(sequences)]
    gs = [torch.randn(probes, tokens, n, generator=gen) for _ in range(sequences)]
    windows = [[] if s in skip else [(("p",), xs[s], (weight,), gs[s])] for s in range(sequences)]
    return weight, renders, xs, gs, windows


def _bound(k, t, n):
    """Relative FP32 bound fixed before the run: one K-term GEMM, one T*N-term reduction and one rounding of dW."""
    return 2 * (k + t * n + 1) * U


def test_per_sequence_rows_sum_to_b2_bit_for_bit():
    """T-B2-2, and the signed rows and the online gradient against an FP64 brute force."""
    weight, renders, xs, gs, windows = _case(11)
    rows = B2Rows(5, 3)
    b2 = _b2(renders, windows, 3, (A4, A2), rows)
    out, b, live = rows.result(), _bound(8, 4, 6), (0, 1, 3, 4)
    for fmt in (A4, A2):
        row = out["p", fmt]
        assert _sequential(row["b2_seq"].tolist()) == b2["p", fmt] and row["b2_seq"][2] == 0 and not row["z"][2].any()
        w_hat, dw = renders["p", fmt].double(), renders["p", fmt].double() - weight.double()
        grad, slack = torch.zeros(6, dtype=torch.float64), torch.zeros(6, dtype=torch.float64)
        for s in live:
            x, g = xs[s].double(), gs[s].double()
            z, z_abs = (torch.einsum("ptn,tn->p", a, c) for a, c in ((g, x @ dw.T), (g.abs(), x.abs() @ dw.abs().T)))
            v, v_abs = (torch.einsum("ptn,tn->pn", a, c) for a, c in ((g, x @ w_hat.T), (g.abs(), x.abs() @ w_hat.abs().T)))
            assert ((row["z"][s] - z).abs() <= b * z_abs).all()
            grad += z @ v / 3
            slack += (z.abs() @ (b * v_abs) + (b * z_abs) @ v.abs() + (b * z_abs) @ (b * v_abs)) / 3
        assert ((row["b2_grad_out"] - grad).abs() <= slack).all()


def test_out_fold_score_equals_the_explicitly_rendered_folded_weight():
    """T-B2-3. Both scores carry the ``_bound`` error of their own GEMMs, and the explicit render adds one FP32
    rounding of each folded weight: |z_fold - z_explicit| <= 2 b sum |g| |x| (|dW'| + |W_hat'|)."""
    weight, renders, xs, gs, windows = _case(23, skip=())
    alpha = 0.05 * torch.randn(6, generator=torch.Generator().manual_seed(5))
    rows = B2Rows(5, 3, folds={("p", A4): alpha})
    _b2({("p", A4): renders["p", A4]}, windows, 3, (A4,), rows)
    folded = (renders["p", A4].double() * (1 + alpha.double())[:, None]).float()
    explicit = B2Rows(5, 3)
    _b2({("p", A4): folded}, windows, 3, (A4,), explicit)
    got, want = rows.result()["p", A4], explicit.result()["p", A4]
    dw_abs = (folded.double() - weight.double()).abs() + folded.double().abs()
    delta = torch.stack([2 * _bound(8, 4, 6) * torch.einsum("ptn,tn->p", g.double().abs(), x.double().abs() @ dw_abs.T)
                         for g, x in zip(gs, xs)])
    z_fold = torch.stack([got["z"][s] + got_v for s, got_v in enumerate(
        torch.einsum("ptn,tn->pn", g.double(), x.double() @ renders["p", A4].double().T) @ alpha.double()
        for g, x in zip(gs, xs))])
    assert ((z_fold - want["z"]).abs() <= delta).all()
    bound = float(((2 * want["z"].abs() * delta + delta ** 2) / 6).sum())
    assert abs(got["b2_fold"] - _sequential(want["b2_seq"].tolist())) <= bound
    assert torch.allclose(got["b2_fold_seq"], want["b2_seq"], rtol=0, atol=bound)


def test_rows_refuse_an_early_stopped_or_incomplete_draw():
    weight, renders, xs, gs, windows = _case(3)
    with pytest.raises(ValueError, match="every window"):
        _b2(renders, windows, 3, (A4,), B2Rows(4, 3))
    with pytest.raises(ValueError, match="every window"):
        _b2(renders, windows, 3, (A4,), B2Rows(5, 2))


def test_predicted_tails_equal_a_per_sequence_brute_force():
    """T-TAIL-1 on the R9 basis: one value per sequence, scaled by T_total / T_n; empty sequences are excluded."""
    gen = torch.Generator().manual_seed(7)
    seq = {(u, f): torch.rand(9, generator=gen, dtype=torch.float64) for u in ("a", "b") for f in (A4, A2)}
    counts = torch.tensor([3, 0, 5, 2, 7, 1, 4, 4, 6])
    for cell in seq.values():
        cell[1] = 0
    assignment = {"a": A2, "b": A4}
    got = sequence_tails(seq, assignment, counts)
    brute = [(seq["a", A2][n].item() + seq["b", A4][n].item()) * 32 / int(counts[n]) for n in range(9) if counts[n]]
    assert got["kl_max_pred"] == max(brute) and got["kl_hat"].tolist() == brute
    assert got["kl_p95_pred"] == pytest.approx(float(np.quantile(brute, 0.95)), rel=4 * 2 ** -52)
    seq["a", A2][1] = 1.0
    with pytest.raises(ValueError, match="targets or costs"):
        sequence_tails(seq, assignment, counts)


def test_joint_b2_keeps_the_cross_terms_and_reduces_to_b2_for_one_unit():
    """T-JOINT-1: brute force over squared probe sums; one unit gives its own B2 exactly."""
    gen = torch.Generator().manual_seed(9)
    z = {(u, f): torch.randn(4, 3, generator=gen, dtype=torch.float64) for u in ("a", "b") for f in (A4, A2)}
    brute = sum(float((z["a", A4][n, p] + z["b", A2][n, p]) ** 2) for n in range(4) for p in range(3)) / 6
    assert joint_b2(z, {"a": A4, "b": A2}, 3) == pytest.approx(brute, rel=8 * 2 ** -52)
    one = _sequential((z["a", A4][n].square().sum() / 6).item() for n in range(4))
    assert joint_b2(z, {"a": A4}, 3) == one
