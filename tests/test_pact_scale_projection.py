"""Closed-form scale projection and held-out recovery (T-PROJ-1..4).

Oracles: a dense FP64 least-squares solve of the vectorized ``(N K) x (N + K)`` problem with an explicit Kronecker
metric, planted tangent and orthogonal errors, per-row one-dimensional minimizers, and augmented least squares for
each held-out ridge fold. FP64 GEMMs isolate the algebra; the tolerance is fixed from FP64 roundoff and the
condition number of the planted problem."""
import pytest
import torch

from prismaquant.pact_scale_projection import codec_health, heldout_recovery, kronecker_loss, project_scales

F64 = torch.float64
REL = 1e-9


def _problem(seed, n=5, k=4):
    gen = torch.Generator().manual_seed(seed)
    w_hat = torch.randn(n, k, generator=gen, dtype=F64)
    weight = w_hat + 0.1 * torch.randn(n, k, generator=gen, dtype=F64)
    x = torch.randn(3 * k, k, generator=gen, dtype=F64)
    h = torch.rand(n, generator=gen, dtype=F64) + 0.5
    return weight, w_hat, x.T @ x, h


def _dense_least_squares(weight, w_hat, hess, h):
    """Rows ``sqrt(h_o) D_o L`` of every output, with ``H = L L^T``: the explicit metric."""
    n, k = weight.shape
    root = torch.linalg.cholesky(hess)
    blocks, rhs = [], []
    for o in range(n):
        s = h[o].sqrt()
        cols = [torch.zeros(k, dtype=F64) for _ in range(n)]
        cols[o] = s * (w_hat[o] @ root)
        beta = [s * (w_hat[o, i] * torch.eye(k, dtype=F64)[i]) @ root for i in range(k)]
        blocks.append(torch.stack(cols + beta, 1))
        rhs.append(-s * ((w_hat[o] - weight[o]) @ root))
    a, b = torch.cat(blocks), torch.cat(rhs)
    theta = torch.linalg.lstsq(a, b, driver="gelsd").solution
    reduction = 0.5 * float(b @ b - (b - a @ theta) @ (b - a @ theta))
    return theta[:n], theta[n:], reduction


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_full_projection_matches_dense_least_squares_up_to_the_gauge(seed):
    """T-PROJ-1."""
    weight, w_hat, hess, h = _problem(seed)
    fold = project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=F64)
    alpha, beta, reduction = _dense_least_squares(weight, w_hat, hess, h)
    shift = fold.alpha - alpha
    assert torch.allclose(shift, shift.mean().expand_as(shift), rtol=0, atol=REL)
    assert torch.allclose(fold.beta - beta, -shift.mean().expand_as(beta), rtol=0, atol=REL)
    assert fold.predicted["recoverable_linear"] == pytest.approx(reduction, rel=REL)
    assert abs(float(fold.beta.sum())) <= REL  # the rank-one term fixes 1^T beta = 0
    total = kronecker_loss(w_hat - weight, hess, h)
    assert fold.predicted["total"] == pytest.approx(total, rel=REL)
    gn = kronecker_loss(w_hat * (1 + fold.alpha)[:, None] * (1 + fold.beta) - weight, hess, h)
    assert fold.diagnostics["clamp_fraction"] == 0 and fold.predicted["irreducible"] <= gn * (1 + REL)


def test_planted_tangent_and_orthogonal_errors():
    """T-PROJ-2: an error inside the tangent is recovered; a metric-orthogonal one is not."""
    _, w_hat, hess, h = _problem(4)
    a0 = torch.tensor([0.05, -0.1, 0.02, 0.0, 0.08], dtype=F64)
    b0 = torch.tensor([-0.03, 0.06, 0.0, -0.05], dtype=F64)
    inside = w_hat - (a0[:, None] * w_hat + w_hat * b0)
    fold = project_scales(inside, w_hat, hess, h, sigma="full", gemm_dtype=F64)
    assert fold.predicted["recoverable_linear"] == pytest.approx(fold.predicted["total"], rel=REL)
    out = project_scales(w_hat * (1 - a0)[:, None], w_hat, hess, h, sigma="out", gemm_dtype=F64)
    assert out.predicted["irreducible"] <= REL * out.predicted["total"]
    weight = _problem(5)[0]
    first = project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=F64)
    orthogonal = weight - (first.alpha[:, None] * w_hat + w_hat * first.beta)
    again = project_scales(orthogonal, w_hat, hess, h, sigma="full", gemm_dtype=F64)
    assert abs(again.predicted["recoverable_linear"]) <= REL * again.predicted["total"]


def test_gauge_and_dead_channels():
    """T-PROJ-3: the null direction leaves the tangent unchanged; dead rows and columns get zero."""
    weight, w_hat, hess, h = _problem(6, n=6, k=5)
    fold = project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=F64)
    tangent = fold.alpha[:, None] * w_hat + w_hat * fold.beta
    shifted = (fold.alpha + 0.37)[:, None] * w_hat + w_hat * (fold.beta - 0.37)
    assert torch.allclose(tangent, shifted, rtol=0, atol=1e-14)
    h[2] = 0
    hess[3], hess[:, 3] = 0, 0
    w_hat[:, 1] = 0
    dead = project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=F64)
    assert dead.alpha[2] == 0 and dead.beta[1] == 0 and dead.beta[3] == 0
    assert (dead.diagnostics["dead_rows"], dead.diagnostics["dead_cols"]) == (1, 2)
    assert torch.isfinite(dead.alpha).all() and torch.isfinite(dead.beta).all()


def test_out_projection_is_the_per_row_minimizer_and_ignores_output_weights():
    """T-PROJ-4."""
    weight, w_hat, hess, h = _problem(7)
    fold = project_scales(weight, w_hat, hess, h, sigma="out", gemm_dtype=F64)
    dw = w_hat - weight
    expected = torch.stack([-(dw[o] @ hess @ w_hat[o]) / (w_hat[o] @ hess @ w_hat[o]) for o in range(5)])
    assert torch.allclose(fold.alpha, expected, rtol=REL, atol=0) and not fold.beta.any()
    rescaled = project_scales(weight, w_hat, hess, h * torch.tensor([3., .5, 7., 1., 2.], dtype=F64), sigma="out",
                              gemm_dtype=F64)
    assert torch.allclose(rescaled.alpha, fold.alpha, rtol=REL, atol=0)
    assert fold.predicted["irreducible"] == pytest.approx(
        fold.predicted["total"] - fold.predicted["recoverable_linear"], rel=REL)


def test_default_fp32_gemms_agree_with_fp64():
    weight, w_hat, hess, h = _problem(8)
    exact = project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=F64)
    fp32 = project_scales(weight.float(), w_hat.float(), hess.float(), h.float(), sigma="full")
    # FP32 GEMMs carry K u = 2.4e-7 relative error; dW = W_hat - W cancels about 10x (noise 0.1 on weights near 1),
    # and the inputs round once more: 1e-5 bounds the total with margin, fixed before the run.
    assert fp32.predicted["total"] == pytest.approx(exact.predicted["total"], rel=1e-5)


def test_trust_region_clips_and_reports():
    weight, w_hat, hess, h = _problem(9)
    fold = project_scales(w_hat * 1.6, w_hat, hess, h, sigma="out", gemm_dtype=F64)
    assert fold.diagnostics["clamp_fraction"] == 5 / 9 and torch.equal(fold.out_scale, torch.full((5,), 1.25, dtype=F64))
    assert fold.predicted["irreducible"] > 0


def _augmented(a, z, rho):
    """Independent ridge oracle: ``min |z + A h|^2 + rho |h|^2`` as one least-squares solve."""
    m = a.shape[1]
    lhs = torch.cat((a, rho ** 0.5 * torch.eye(m, dtype=F64)))
    rhs = torch.cat((-z, torch.zeros(m, dtype=F64)))
    return torch.linalg.lstsq(lhs, rhs, driver="gelsd").solution


@pytest.mark.parametrize("outputs", [3, 40])
def test_heldout_ridge_matches_augmented_least_squares(outputs):
    """Both the primal (S P > N) and the dual Woodbury (S P <= N) paths."""
    gen = torch.Generator().manual_seed(outputs)
    s, p = 6, 2
    z = torch.randn(s, p, generator=gen, dtype=F64)
    v = torch.randn(s, p, outputs, generator=gen, dtype=F64)
    folds, counts = torch.tensor([0, 0, 1, 1, 2, 2]), torch.tensor([4, 3, 5, 2, 6, 1])
    got = heldout_recovery(z, v, folds, counts, ridge=0.5, max_norm=0.2)
    pred = torch.empty(s, p, dtype=F64)
    for fit in got["fits"]:
        train = folds != fit["fold"]
        a, zt = v[train].reshape(-1, outputs), z[train].reshape(-1)
        step = _augmented(a, zt, fit["rho"])
        assert step.norm() <= 0.2 * (1 + 1e-10) and fit["step_norm"] == pytest.approx(float(step.norm()), rel=1e-8)
        assert fit["rho"] == max(0.5 * p * int(counts[train].sum()) / 21, float(zt @ zt) / (4 * 0.2 ** 2))
        pred[~train] = z[~train] + v[~train] @ step
    held = float((pred.square().mean(1) / 2).sum())
    assert got["heldout_b2"] == pytest.approx(held, rel=1e-8)
    assert got["gain"] == pytest.approx(float((z.square().mean(1) / 2).sum()) - held, rel=1e-8, abs=1e-12)


def test_codec_health_reports_clipping_range_and_escalation():
    weight = torch.tensor([[0.5, 3.0], [-0.2, 0.1]], dtype=F64)
    w_hat = torch.tensor([[0.5, 1.0], [-0.2, 0.1]], dtype=F64)
    su, sv = torch.tensor([1.0, 1.0], dtype=F64), torch.tensor([1.0, 1.0], dtype=F64)
    health = codec_health(weight, w_hat, su, sv, (-1.0, 1.0), torch.eye(2, dtype=F64), torch.ones(2, dtype=F64), b2_raw=1.0)
    assert health["clip_frac"] == 0.25 and health["clip_energy_frac"] == 1.0 and health["b2_kfac_ratio"] == 0.5
    assert health["fp16_margin_log2"] == 14 and health["bf16_escalation"] is False
    wide = codec_health(weight, w_hat, torch.tensor([2. ** -20, 2. ** 10]), torch.tensor([1., 1.]), (-1.0, 1.0),
                        torch.eye(2, dtype=F64), torch.ones(2, dtype=F64))
    assert wide["bf16_escalation"] is True and wide["fp16_margin_log2"] < 0
