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
    assert fp32.diagnostics["gemm_dtype"] == "float32" and fp32.diagnostics["fp64_retry"] is False
    assert exact.diagnostics["gemm_dtype"] == "float64" and exact.diagnostics["fp64_retry"] is False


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


def test_zero_fisher_is_a_null_metric_and_returns_the_unchanged_render():
    weight, w_hat, hess, h = _problem(21)
    fold = project_scales(weight, w_hat, hess, torch.zeros_like(h), sigma="full", gemm_dtype=F64)
    assert fold.diagnostics["status"] == "null_metric" and not fold.alpha.any() and not fold.beta.any()
    assert torch.equal(fold.out_scale, torch.ones(5, dtype=F64)) and torch.equal(fold.in_scale, torch.ones(4, dtype=F64))


def test_identity_render_and_gram_have_no_input_curvature_after_elimination():
    """W_hat = H = I: the Schur matrix is zero, every column is a pure gauge, and the row refit is exact."""
    gen = torch.Generator().manual_seed(22)
    eye = torch.eye(6, dtype=F64)
    weight = eye + 0.1 * torch.randn(6, 6, generator=gen, dtype=F64)
    h = torch.rand(6, generator=gen, dtype=F64) + 0.5
    fold = project_scales(weight, eye, eye, h, sigma="full", gemm_dtype=F64)
    assert not fold.beta.any() and fold.diagnostics["status"] == "solved"
    dw = eye - weight
    assert torch.allclose(fold.alpha, -(dw * eye).sum(1), rtol=REL, atol=0)  # alpha_o = -dW_oo / 1
    assert fold.predicted["recoverable_linear"] == pytest.approx(0.5 * float((h * dw.diagonal() ** 2).sum()), rel=REL)


def test_disconnected_blocks_each_get_their_own_gauge():
    """Two independent blocks: the joint solve equals the two separate solves (each gauge-fixed to sum zero)."""
    parts = [_problem(s, n=4, k=4) for s in (23, 24)]
    weight = torch.block_diag(parts[0][0], parts[1][0])
    w_hat = torch.block_diag(parts[0][1], parts[1][1])
    hess = torch.block_diag(parts[0][2], parts[1][2])
    h = torch.cat((parts[0][3], parts[1][3]))
    joint = project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=F64)
    assert joint.diagnostics["components"] == 2
    for i, part in enumerate(parts):
        alone = project_scales(*part, sigma="full", gemm_dtype=F64)
        assert torch.allclose(joint.alpha[4 * i:4 * i + 4], alone.alpha, rtol=0, atol=1e-9)
        assert torch.allclose(joint.beta[4 * i:4 * i + 4], alone.beta, rtol=0, atol=1e-9)


def test_ill_conditioned_gram_solves_or_fails_closed_and_records_conditioning():
    gen = torch.Generator().manual_seed(25)
    basis, _ = torch.linalg.qr(torch.randn(8, 8, generator=gen, dtype=F64))
    hess = basis @ torch.diag(torch.logspace(-10, 0, 8, dtype=F64)) @ basis.T
    hess = (hess + hess.T) / 2
    w_hat = torch.randn(6, 8, generator=gen, dtype=F64)
    weight = w_hat + 0.05 * torch.randn(6, 8, generator=gen, dtype=F64)
    fold = project_scales(weight, w_hat, hess, torch.ones(6, dtype=F64), sigma="full", gemm_dtype=F64)
    assert torch.isfinite(fold.alpha).all() and torch.isfinite(fold.beta).all()
    assert fold.diagnostics["cond_pivot_ratio"] > 1 and fold.diagnostics["rank"] >= 6


@pytest.mark.parametrize("bad", ["nan", "asymmetric", "indefinite", "negative_fisher", "shape"])
@pytest.mark.parametrize("gemm_dtype", [None, F64])
def test_invalid_metrics_fail_closed(bad, gemm_dtype):
    weight, w_hat, hess, h = _problem(26)
    if bad == "nan":
        weight = weight.clone()
        weight[0, 0] = float("nan")
    elif bad == "asymmetric":
        hess = hess.clone()
        hess[0, 1] += 1.0
    elif bad == "indefinite":
        hess = hess - 2 * torch.linalg.eigvalsh(hess).max() * torch.eye(4, dtype=F64)
    elif bad == "negative_fisher":
        h = h.clone()
        h[0] = -1.0
    else:
        h = h[:3]
    with pytest.raises(ValueError, match="invalid scale projection") as exc_info:
        project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=gemm_dtype)
    assert type(exc_info.value) is ValueError


def test_every_allocation_follows_the_input_device(monkeypatch):
    """Every tensor factory in the solve names the input's device, so a GPU input never meets a CPU temporary."""
    weight, w_hat, hess, h = _problem(27)
    z, v = torch.randn(4, 2, dtype=F64), torch.randn(4, 2, 5, dtype=F64)
    folds, counts = torch.tensor([0, 0, 1, 1]), torch.tensor([3, 2, 4, 1])
    calls = []
    for name in ("zeros", "ones", "eye", "empty", "full", "tensor", "arange"):
        real = getattr(torch, name)

        def factory(*args, _real=real, _name=name, **kwargs):
            calls.append(_name)
            assert "device" in kwargs, f"torch.{_name} without a device"
            return _real(*args, **kwargs)
        monkeypatch.setattr(torch, name, factory)
    fold = project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=F64)
    held = heldout_recovery(z, v, folds, counts, ridge=0.5, max_norm=0.2)
    assert calls and fold.diagnostics["status"] == "solved" and held["fits"]


def test_lone_positive_diagonal_column_keeps_full_newton_step_while_null_block_stays_regularized():
    """Audit B §1.7: lone S_ii > 0 columns are not null blocks and must not be damped, while true null blocks are."""
    from prismaquant.pact_scale_projection import _gauged_solve

    eps = torch.finfo(F64).eps
    # Block 0: lone positive-diagonal column (S_00 = 4.0, no null vector).
    # Block 1: genuine 3x3 gauge null block (S_1 @ 1 = 0).
    null_block = torch.tensor(
        [[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0]], dtype=F64
    )
    s_k = torch.block_diag(torch.tensor([[4.0]], dtype=F64), null_block)
    rhs = torch.tensor([1.2, 0.3, -0.9, 0.6], dtype=F64)  # null block rhs sums to 0
    d_ref = s_k.diagonal().clone()

    beta, status = _gauged_solve(s_k.clone(), rhs, d_ref, eps)
    # Lone column keeps full Newton step -1.2 / 4.0 = -0.3 (NOT halved to -0.15).
    assert float(beta[0]) == pytest.approx(-0.3, rel=1e-12, abs=1e-14)
    # Genuine gauge null block stays gauge-fixed (1^T beta_block == 0) and exact on its range.
    assert abs(float(beta[1:].sum())) <= 1e-12
    assert torch.allclose(null_block @ beta[1:], -rhs[1:], rtol=0, atol=1e-12)
    assert status["components"] == 1 and status["rank"] == 3 and status["jitter"] is False

    # Purely diagonal positive-definite Schur system has zero null blocks and keeps full Newton steps everywhere.
    diag_s = torch.diag(torch.tensor([2.0, 5.0, 8.0], dtype=F64))
    diag_rhs = torch.tensor([0.4, -1.5, 2.4], dtype=F64)
    diag_beta, diag_status = _gauged_solve(diag_s.clone(), diag_rhs, diag_s.diagonal().clone(), eps)
    assert torch.allclose(diag_beta, -diag_rhs / diag_s.diagonal(), rtol=0, atol=1e-13)
    assert diag_status["components"] == 0 and diag_status["rank"] == 3 and diag_status["jitter"] is False


def test_weakly_coupled_path_laplacian_keeps_single_gauge_and_exact_newton_step():
    """Weakly coupled 4-column path Laplacian [1, 2^-22, 1] under FP32 eps stays 1 gauge (rank 3), never split."""
    from prismaquant.pact_scale_projection import _coupled_components, _gauged_solve

    eps_f32 = torch.finfo(torch.float32).eps
    w_mid = 2.0 ** -22
    chain = torch.tensor(
        [
            [1.0, -1.0, 0.0, 0.0],
            [-1.0, 1.0 + w_mid, -w_mid, 0.0],
            [0.0, -w_mid, 1.0 + w_mid, -1.0],
            [0.0, 0.0, -1.0, 1.0],
        ],
        dtype=F64,
    )
    d_ref = 2.0 * chain.diagonal()
    # Relative-displacement vector across the weak bridge (orthogonal to 1): exact Newton step must recover v.
    v = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=F64)
    rhs = -(chain @ v)

    beta, status = _gauged_solve(chain.clone(), rhs, d_ref, eps_f32)
    assert status["components"] == 1 and status["rank"] == 3 and status["jitter"] is False
    assert abs(float(beta.sum())) <= 1e-12
    assert torch.allclose(beta, v, rtol=1e-7, atol=1e-7)
    assert torch.allclose(chain @ beta, -rhs, rtol=0, atol=1e-12)

    # Combine the 4-column weakly-coupled chain with a genuinely disconnected 2x2 null block: 2 components, rank 4.
    pair = torch.tensor([[3.0, -3.0], [-3.0, 3.0]], dtype=F64)
    combo = torch.block_diag(chain, pair)
    combo_ref = 2.0 * combo.diagonal()
    v_combo = torch.tensor([1.0, 1.0, -1.0, -1.0, 0.5, -0.5], dtype=F64)
    rhs_combo = -(combo @ v_combo)
    beta_combo, status_combo = _gauged_solve(combo.clone(), rhs_combo, combo_ref, eps_f32)
    assert status_combo["components"] == 2 and status_combo["rank"] == 4 and status_combo["jitter"] is False
    assert torch.allclose(beta_combo, v_combo, rtol=1e-7, atol=1e-7)

    # Even when an ultra-weak bridge falls below FP64 couple_tol and splits _coupled_components into two halves,
    # full-row _null_block_mask rejects both halves and merges them into one exact null block.
    w_ultra = 1e-14
    ultra = torch.tensor(
        [
            [1.0, -1.0, 0.0, 0.0],
            [-1.0, 1.0 + w_ultra, -w_ultra, 0.0],
            [0.0, -w_ultra, 1.0 + w_ultra, -1.0],
            [0.0, 0.0, -1.0, 1.0],
        ],
        dtype=F64,
    )
    d_ultra = torch.full((4,), 1e4, dtype=F64)
    couple_tol = 4 * torch.finfo(F64).eps
    lab = _coupled_components(
        ultra.abs() > couple_tol * (d_ultra[:, None] * d_ultra[None, :]).sqrt(),
        torch.ones(4, dtype=torch.bool),
    )
    assert len(lab.unique()) == 2
    beta_u, status_u = _gauged_solve(ultra.clone(), -(ultra @ v), d_ultra, torch.finfo(F64).eps)
    assert status_u["components"] == 1 and status_u["rank"] == 3 and status_u["jitter"] is False
    assert torch.allclose(beta_u, v, rtol=1e-1, atol=1e-1)
    assert torch.allclose(ultra @ beta_u, ultra @ v, rtol=0, atol=1e-14)



def test_stored_fold_is_invariant_to_the_multiplicative_gauge():
    from dataclasses import replace
    from prismaquant.pact_scale_projection import stored_fold

    weight, w_hat, hess, h = _problem(28)
    fold = project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=F64)
    su, sv = torch.rand(4, dtype=F64) + 0.5, torch.rand(5, dtype=F64) + 0.5
    shifted = replace(fold, out_scale=fold.out_scale * 2.0, in_scale=fold.in_scale / 2.0)
    a, b = stored_fold(su, sv, fold), stored_fold(su, sv, shifted)
    assert a[2] == b[2] == "fp16" and torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_rank1_gram_fp32_schur_failure_auto_retries_fp64_and_matches_exact():
    """Issue #6519: an exact rank-1 Gram (H = x x^T) breaks FP32 Schur Cholesky via rounding; default retries FP64."""
    gen = torch.Generator().manual_seed(7)
    n, k = 256, 64
    x = torch.randn(k, generator=gen, dtype=F64)
    hess = torch.outer(x, x)
    w_hat = torch.randn(n, k, generator=gen, dtype=F64)
    weight = w_hat + 0.05 * torch.randn(n, k, generator=gen, dtype=F64)
    h = torch.rand(n, generator=gen, dtype=F64) + 0.5

    # Explicit FP32 fails closed without retry on the real rank-1 cancellation bug.
    with pytest.raises(ValueError, match="Schur system is not positive definite") as exc_info:
        project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=torch.float32)
    assert type(exc_info.value) is ValueError

    # Default gemm_dtype=None auto-retries exact FP64 and matches explicit FP64 bit-for-bit.
    retried = project_scales(weight, w_hat, hess, h, sigma="full")
    exact = project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=F64)
    assert retried.diagnostics["fp64_retry"] is True and retried.diagnostics["gemm_dtype"] == "float64"
    assert exact.diagnostics["fp64_retry"] is False and exact.diagnostics["gemm_dtype"] == "float64"
    assert retried.diagnostics["status"] == "solved" and retried.diagnostics["jitter"] is False
    assert retried.diagnostics["rank"] == n and not retried.beta.any()
    for field in ("alpha", "beta", "out_scale", "in_scale"):
        assert torch.equal(getattr(retried, field), getattr(exact, field))
    assert retried.predicted == exact.predicted
    # Independent analytical rank-1 oracle: S_K = 0 identically, so alpha_o = -((w_hat_o - w_o) . x) / (w_hat_o . x).
    expected_alpha = -((w_hat - weight) @ x) / (w_hat @ x)
    assert torch.allclose(retried.alpha, expected_alpha, rtol=1e-10, atol=1e-12)


def test_near_rank1_gram_fp32_schur_failure_auto_retries_fp64_and_matches_dense_oracle():
    """Issue #6519: near-rank-1 full-rank Gram fails FP32 Schur Cholesky, retries FP64, and matches dense LS."""
    gen = torch.Generator().manual_seed(42)
    n, k = 16, 16
    x = torch.randn(k, generator=gen, dtype=F64)
    y = torch.randn(k, k, generator=gen, dtype=F64)
    hess = torch.outer(x, x) + 1e-8 * (y.T @ y) / k
    hess = (hess + hess.T) / 2
    w_hat = torch.randn(n, k, generator=gen, dtype=F64)
    weight = w_hat + 0.05 * torch.randn(n, k, generator=gen, dtype=F64)
    h = torch.ones(n, dtype=F64)

    with pytest.raises(ValueError, match="Schur system is not positive definite") as exc_info:
        project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=torch.float32)
    assert type(exc_info.value) is ValueError

    retried = project_scales(weight, w_hat, hess, h, sigma="full")
    exact = project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=F64)
    assert retried.diagnostics["fp64_retry"] is True and retried.diagnostics["gemm_dtype"] == "float64"
    assert exact.diagnostics["fp64_retry"] is False and exact.diagnostics["gemm_dtype"] == "float64"
    assert retried.diagnostics["status"] == "solved" and retried.diagnostics["jitter"] is False
    assert retried.diagnostics["rank"] == n + k - 1 and retried.beta.any()
    for field in ("alpha", "beta", "out_scale", "in_scale"):
        assert torch.equal(getattr(retried, field), getattr(exact, field))
    assert retried.predicted == exact.predicted
    # Independent dense FP64 least-squares oracle (conditioned at ~1e9, so 1e-6 bounds FP64 lstsq vs Schur).
    alpha, beta, reduction = _dense_least_squares(weight, w_hat, hess, h)
    shift = retried.alpha - alpha
    assert torch.allclose(shift, shift.mean().expand_as(shift), rtol=0, atol=1e-6)
    assert torch.allclose(retried.beta - beta, -shift.mean().expand_as(beta), rtol=0, atol=1e-6)
    assert retried.predicted["recoverable_linear"] == pytest.approx(reduction, rel=1e-6)


def test_rank1_extreme_cancellation_fails_closed_when_fp64_also_fails():
    """Issue #6519: if exact FP64 also fails Cholesky PD, fail closed with ValueError (never degrade to sigma='out')."""
    gen = torch.Generator().manual_seed(42)
    n, k = 16, 16
    x = torch.randn(k, generator=gen, dtype=F64)
    x = x / x.norm()
    hess = torch.outer(x, x)
    w_hat = torch.randn(n, k, generator=gen, dtype=F64)
    u = torch.randn(k, generator=gen, dtype=F64)
    u = u - (u @ x) * x
    u = u / u.norm()
    w_hat[0] = 1e3 * u + x
    weight = w_hat + 0.05 * torch.randn(n, k, generator=gen, dtype=F64)
    h = torch.ones(n, dtype=F64)

    for gemm_dtype in (torch.float32, F64, None):
        with pytest.raises(ValueError, match="Schur system is not positive definite") as exc_info:
            project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=gemm_dtype)
        assert type(exc_info.value) is ValueError


def test_alternating_pass_fp32_failure_auto_retries_fp64_and_explicit_fp32_does_not(monkeypatch):
    """Issue #6519: alternating input-scale Cholesky failure under FP32 retries in FP64 only when gemm_dtype is None."""
    import inspect

    from prismaquant import pact_scale_projection as psp

    weight, w_hat, hess, h = _problem(31)
    exact = project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=F64)

    real_once = psp._project_scales_once
    real_cholesky_ex = torch.linalg.cholesky_ex
    state = {"attempt": 0, "alt_failures": 0}

    def tracked_once(*args, **kwargs):
        state["attempt"] += 1
        return real_once(*args, **kwargs)

    def fail_first_alternating(mat, *args, **kwargs):
        caller = inspect.currentframe().f_back.f_code.co_name
        if state["attempt"] == 1 and caller == "_project_scales_once":
            state["alt_failures"] += 1
            return torch.empty_like(mat), torch.tensor(1, dtype=torch.int32, device=mat.device)
        return real_cholesky_ex(mat, *args, **kwargs)

    monkeypatch.setattr(psp, "_project_scales_once", tracked_once)
    monkeypatch.setattr(torch.linalg, "cholesky_ex", fail_first_alternating)
    retried = project_scales(weight, w_hat, hess, h, sigma="full")
    assert state["attempt"] == 2 and state["alt_failures"] == 2
    assert retried.diagnostics["fp64_retry"] is True and retried.diagnostics["gemm_dtype"] == "float64"
    for field in ("alpha", "beta", "out_scale", "in_scale"):
        assert torch.equal(getattr(retried, field), getattr(exact, field))
    assert retried.predicted == exact.predicted

    # Explicit gemm_dtype=torch.float32 must NOT retry when the alternating pass fails.
    state["attempt"] = state["alt_failures"] = 0
    with pytest.raises(ValueError, match="alternating input-scale solve failed") as exc_info:
        project_scales(weight, w_hat, hess, h, sigma="full", gemm_dtype=torch.float32)
    assert type(exc_info.value) is ValueError and state["attempt"] == 1 and state["alt_failures"] == 2


def test_fp64_retry_releases_failed_fp32_matrices_before_second_attempt(monkeypatch):
    """P2-1: failed FP32 attempt's exception traceback and KxK/NxK matrices are freed before FP64 retry runs."""
    import gc
    import inspect
    import weakref

    from prismaquant import pact_scale_projection as psp

    gen = torch.Generator().manual_seed(42)
    n, k = 16, 16
    x = torch.randn(k, generator=gen, dtype=F64)
    y = torch.randn(k, k, generator=gen, dtype=F64)
    hess = torch.outer(x, x) + 1e-8 * (y.T @ y) / k
    hess = (hess + hess.T) / 2
    w_hat = torch.randn(n, k, generator=gen, dtype=F64)
    weight = w_hat + 0.05 * torch.randn(n, k, generator=gen, dtype=F64)
    h = torch.ones(n, dtype=F64)

    real_gauged = psp._gauged_solve
    real_once = psp._project_scales_once
    real_cholesky_ex = torch.linalg.cholesky_ex
    refs = []
    alive_at_retry_entry = []
    in_first_attempt = {"flag": False}

    def track_gauged(s_k, s, d_ref, eps, *, dim_scale=None):
        if in_first_attempt["flag"]:
            refs.append(weakref.ref(s_k))
        return real_gauged(s_k, s, d_ref, eps, dim_scale=dim_scale)

    def track_cholesky(mat, *args, **kwargs):
        if in_first_attempt["flag"] and inspect.currentframe().f_back.f_code.co_name == "_gauged_solve":
            refs.append(weakref.ref(mat))
        return real_cholesky_ex(mat, *args, **kwargs)

    def track_once(*args, **kwargs):
        if kwargs.get("fp64_retry"):
            in_first_attempt["flag"] = False
            gc.collect()
            alive_at_retry_entry.append(sum(r() is not None for r in refs))
        else:
            in_first_attempt["flag"] = True
        return real_once(*args, **kwargs)

    monkeypatch.setattr(psp, "_gauged_solve", track_gauged)
    monkeypatch.setattr(torch.linalg, "cholesky_ex", track_cholesky)
    monkeypatch.setattr(psp, "_project_scales_once", track_once)
    fold = project_scales(weight, w_hat, hess, h, sigma="full")
    assert fold.diagnostics["fp64_retry"] is True
    assert len(refs) >= 2 and alive_at_retry_entry == [0]


@pytest.mark.parametrize("sigma", ["out", "full"])
def test_fp32_curvature_overflow_auto_retries_fp64(sigma):
    """P3-1: finite FP64 Gram exceeding FP32 range overflows FP32 curvature and auto-retries in exact FP64."""
    weight, w_hat, hess, h = _problem(33)
    huge_hess = hess * 1e40  # Valid finite FP64 PSD Gram; overflows FP32 (> 3.4e38) in _ieee_gemm(..., float32).

    with pytest.raises(ValueError, match="nonfinite curvature") as exc_info:
        project_scales(weight, w_hat, huge_hess, h, sigma=sigma, gemm_dtype=torch.float32)
    assert type(exc_info.value) is ValueError

    retried = project_scales(weight, w_hat, huge_hess, h, sigma=sigma)
    exact = project_scales(weight, w_hat, huge_hess, h, sigma=sigma, gemm_dtype=F64)
    unscaled = project_scales(weight, w_hat, hess, h, sigma=sigma, gemm_dtype=F64)
    assert retried.diagnostics["fp64_retry"] is True and retried.diagnostics["gemm_dtype"] == "float64"
    for field in ("alpha", "beta", "out_scale", "in_scale"):
        assert torch.equal(getattr(retried, field), getattr(exact, field))
    # Homogeneous scaling of H leaves the scale projection direction invariant.
    assert torch.allclose(retried.alpha, unscaled.alpha, rtol=REL, atol=REL)
    assert torch.allclose(retried.beta, unscaled.beta, rtol=REL, atol=REL)
