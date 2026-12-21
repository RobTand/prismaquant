"""Closed-form scale projection of one linear, for every scale-bearing codec (RTQ1/mul1 and ATGQ1 alike).

A scale-bearing render is ``W_hat = diag(a) M diag(b)`` with the scales outermost. Its log-scale tangent is
``diag(alpha) W_hat + W_hat diag(beta)``, with the null direction ``(1_N, -1_K)``. Under the Kronecker metric
``q(D) = 1/2 sum_o h_o D_o H D_o^T`` (``H`` the undamped input Gram, ``h`` the completion-masked output Fisher
diagonal) the least-squares step is exact: a diagonal block in ``alpha`` and one ``K x K`` Schur complement in
``beta``, solved by FP64 Cholesky with the rank-one gauge term ``tr(S_K)/K^2 1 1^T``. No constant is tuned: the only
one is the FP32 unit roundoff used as Cholesky jitter.

The metric chooses a direction. Measured B2 of the folded render decides whether a fold ships, so this module prices
nothing. ``heldout_recovery`` is the WS0 dual-Woodbury held-out diagnostic on signed probe rows; it is a receipt
field, never a discount.
"""
import math
from dataclasses import dataclass

from .exl3_spec import FP16_MAX, FP16_NORMAL_MIN, balance_fp16_scales

#: Stage 4 clamps every multiplicative scale change to this interval.
TRUST_REGION = (0.8, 1.25)
_EPS = 2.0 ** -24


def _require(ok, where):
    if not ok:
        raise ValueError(f"invalid scale projection: {where}")


@dataclass(frozen=True)
class ScaleFold:
    """``out_scale`` and ``in_scale`` multiply ``sv`` and ``su``. ``alpha``/``beta`` are the linear step."""
    sigma: str
    alpha: object
    beta: object
    out_scale: object
    in_scale: object
    predicted: dict
    diagnostics: dict


def kronecker_loss(d, hess, h):
    """``q(D) = 1/2 sum_o h_o D_o H D_o^T``."""
    return 0.5 * float((h * ((d @ hess) * d).sum(1)).sum())


def _gemm(a, b, dtype):
    import torch
    from .exl3_qad import ieee_matmul_ctx

    with ieee_matmul_ctx():
        return (a.to(dtype) @ b.to(dtype)).double()


def project_scales(weight, w_hat, hess, h, *, sigma="full", gemm_dtype=None):
    """Project ``dW = W_hat - W`` onto the scale tangent. ``weight``/``w_hat`` are ``[N, K]``.

    ``P = dW H``, ``Q = W_hat H`` and ``W_hat^T diag(h) W_hat`` are FP32 GEMMs at IEEE precision by default; the
    Schur complement and its Cholesky factor are FP64. ``sigma = "out"`` is exact (the fold is linear in alpha).
    ``sigma = "full"`` takes the Gauss-Newton step and then one exact alternating pass on the bilinear fold."""
    import torch

    _require(sigma in ("out", "full"), f"sigma {sigma!r}")
    dtype = torch.float32 if gemm_dtype is None else gemm_dtype
    n, k = weight.shape
    _require(w_hat.shape == (n, k) and hess.shape == (k, k) and h.shape == (n,), "shapes")
    w, wh, hd = weight.double(), w_hat.double(), h.double()
    dw = wh - w
    p, q = _gemm(dw, hess, dtype), _gemm(wh, hess, dtype)
    total = 0.5 * float((hd * (p * dw).sum(1)).sum())
    a = hd * (q * wh).sum(1)
    r_a = hd * (p * wh).sum(1)
    rows = a > 0
    cols = (torch.diagonal(hess) > 0) & (wh != 0).any(0)
    alpha, beta = torch.zeros(n, dtype=torch.float64), torch.zeros(k, dtype=torch.float64)
    alpha[rows] = -r_a[rows] / a[rows]
    diagnostics = dict(dead_rows=int((~rows).sum()), dead_cols=int((~cols).sum()), cond_SK=None, jitter=False)
    if sigma == "full" and cols.any():
        c = (hd[:, None] * wh * q)[rows][:, cols]
        hw = hd[:, None] * wh
        d = _gemm(wh.T, hw, dtype)[cols][:, cols] * hess.double()[cols][:, cols]
        r_b = (hw * p).sum(0)[cols]
        inv_a = 1 / a[rows]
        s_k = d - c.T @ (inv_a[:, None] * c)
        s = r_b - c.T @ (inv_a * r_a[rows])
        m = len(s)
        gauged = s_k + (torch.trace(s_k) / m ** 2) * torch.ones(m, m, dtype=torch.float64)
        factor, info = torch.linalg.cholesky_ex(gauged)
        if info:
            diagnostics["jitter"] = True
            gauged = gauged + _EPS * m * torch.diagonal(s_k).mean() * torch.eye(m, dtype=torch.float64)
            factor = torch.linalg.cholesky(gauged)
        b = torch.cholesky_solve(-s[:, None], factor)[:, 0]
        beta[cols] = b
        alpha[rows] = -inv_a * (r_a[rows] + c @ b)
        eig = torch.linalg.eigvalsh(gauged)
        diagnostics["cond_SK"] = float(eig[-1] / eig[0])
    linear = -0.5 * float(alpha @ r_a + beta @ ((hd[:, None] * wh * p).sum(0)))
    out_scale, in_scale = 1 + alpha, 1 + beta
    if sigma == "full":
        # One exact alternating pass: rows given the input factor, then the input factor given the rows.
        out_scale = _row_refit(w, wh * in_scale, hess, rows, dtype)
        wa = wh * out_scale[:, None]
        hw = hd[:, None] * wa
        d = _gemm(wa.T, hw, dtype)[cols][:, cols] * hess.double()[cols][:, cols]
        rhs = (hw * _gemm(w, hess, dtype)).sum(0)[cols]
        factor, info = torch.linalg.cholesky_ex(d)
        if not info:
            in_scale = in_scale.clone()
            in_scale[cols] = torch.cholesky_solve(rhs[:, None], factor)[:, 0]
    lo, hi = TRUST_REGION
    clipped = torch.cat((out_scale, in_scale))
    diagnostics["clamp_fraction"] = float(((clipped < lo) | (clipped > hi)).double().mean())
    out_scale, in_scale = out_scale.clamp(lo, hi), in_scale.clamp(lo, hi)
    irreducible = kronecker_loss(wh * out_scale[:, None] * in_scale - w, hess.double(), hd)
    predicted = dict(total=total, recoverable=total - irreducible, irreducible=irreducible, recoverable_linear=linear)
    return ScaleFold(sigma, alpha, beta, out_scale, in_scale, predicted, diagnostics)


def _row_refit(w, wb, hess, rows, dtype):
    """Per-row least squares of ``(1 + alpha_o) wb_o`` to ``w_o`` under ``H``. ``h_o`` cancels."""
    import torch

    q = _gemm(wb, hess, dtype)
    num, den = (q * w).sum(1), (q * wb).sum(1)
    return torch.where(rows, num / torch.where(rows, den, 1.0), torch.ones_like(num))


def codec_health(weight, w_hat, su, sv, extrema, hess, h, *, b2_raw=None):
    """Range diagnostics of a stored render: the price row ``health`` fields. None enters the DP.

    ``extrema`` are the smallest and largest unscaled code values. An entry clips when the source weight lies outside
    the interval its two scales and the code extrema span (signed scales can reverse the endpoints)."""
    import torch

    w, wh, u, v = weight.double(), w_hat.double(), su.double(), sv.double()
    lo, hi = map(float, extrema)
    _require(lo < 0 < hi and u.shape == (w.shape[1],) and v.shape == (w.shape[0],), "health inputs")
    scale = v[:, None] * u[None, :]
    ends = torch.stack((scale * lo, scale * hi))
    outside = (w < ends.min(0).values) | (w > ends.max(0).values)
    dw = wh - w
    total = kronecker_loss(dw, hess.double(), h.double())
    live = torch.cat((u[u != 0], v[v != 0])).abs()
    margin = math.log2(min(float(live.min()) / FP16_NORMAL_MIN, FP16_MAX / float(live.max()))) if live.numel() else None
    extreme = [None if not len(t) else (float(t.min()), float(t.max())) for t in (u[u != 0].abs(), v[v != 0].abs())]
    balance = balance_fp16_scales(*(extreme[0] or (None, None)), *(extreme[1] or (None, None)))
    return dict(clip_frac=float(outside.double().mean()),
                clip_energy_frac=kronecker_loss(dw * outside, hess.double(), h.double()) / total if total else 0.0,
                fp16_margin_log2=margin, bf16_escalation=not balance.feasible,
                b2_kfac_ratio=None if b2_raw is None or not total else b2_raw / total)


def _tails(cost, counts):
    import torch

    live = counts > 0
    _require(not cost[~live].any(), "a sequence without targets carries cost")
    per = cost[live] * counts.sum() / counts[live]
    return dict(zip(("b2_p95", "b2_p99", "b2_max"), torch.quantile(per, torch.tensor([.95, .99, 1.], dtype=per.dtype)).tolist()))


def heldout_recovery(z, v, folds, counts, *, ridge, max_norm):
    """Held-out SVH-only recovery of signed rows ``z [S, P]`` and ``v [S, P, N]`` (``pact_b2_rows``).

    For each document fold, a ridge step ``h = -(A^T A + rho I)^{-1} A^T z`` fits on the other folds, with
    ``rho = max(ridge P C_train / C, |z_train|^2 / (4 B^2))`` so that ``|h| <= B``. The dual (Woodbury) form solves
    the ``S P x S P`` probe Gram when it is the smaller one. ``gain = raw_b2 - heldout_b2`` keeps its sign."""
    import torch

    z, v, folds, counts = z.double(), v.double(), torch.as_tensor(folds), torch.as_tensor(counts)
    s, p = z.shape
    _require(v.shape[:2] == (s, p) and folds.shape == (s,) == counts.shape and not folds.is_floating_point()
             and not counts.is_floating_point() and len(folds.unique()) >= 2 and 0 < ridge < math.inf
             and 0 < max_norm < 1 and torch.isfinite(z).all() and torch.isfinite(v).all(), "held-out inputs")
    a, zf = v.reshape(s * p, -1), z.reshape(-1)
    gram = a @ a.T if len(zf) <= a.shape[1] else None
    pred, fits = torch.empty_like(zf), []
    for fold in folds.unique().tolist():
        train = folds != fold
        tokens = int(counts[train].sum())
        _require(0 < tokens < int(counts.sum()), "every fold needs completion targets")
        active = train.repeat_interleave(p)
        y = -zf[active]
        rho = max(ridge * p * tokens / int(counts.sum()), float(y @ y) / (4 * max_norm ** 2))
        if gram is None:
            b = a[active]
            step = torch.linalg.solve(b.T @ b + rho * torch.eye(b.shape[1], dtype=b.dtype), b.T @ y)
        else:
            g = gram[active][:, active]
            step = a[active].T @ torch.linalg.solve(g + rho * torch.eye(len(g), dtype=g.dtype), y)
        norm = float(step.norm())
        _require(norm <= max_norm * (1 + 1e-10), "the ridge step exceeds its bound")
        pred[~active] = zf[~active] + a[~active] @ step
        fits.append(dict(fold=fold, train_tokens=tokens, rho=rho, step_norm=norm))
    raw = z.square().mean(1) / 2
    held = pred.reshape(s, p).square().mean(1) / 2
    return dict(mode="svh", raw_b2=float(raw.sum()), heldout_b2=float(held.sum()), gain=float((raw - held).sum()),
                raw_tail=_tails(raw, counts), heldout_tail=_tails(held, counts), fits=fits)
