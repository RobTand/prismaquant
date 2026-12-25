"""Closed-form scale projection of one linear, for every scale-bearing codec (RTQ1/mul1 and URTQ1 alike).

A scale-bearing render is ``W_hat = diag(a) M diag(b)`` with the scales outermost. Its log-scale tangent is
``diag(alpha) W_hat + W_hat diag(beta)``, with the null direction ``(1_N, -1_K)``. Under the Kronecker metric
``q(D) = 1/2 sum_o h_o D_o H D_o^T`` (``H`` the undamped input Gram, ``h`` the completion-masked output Fisher
diagonal) the least-squares step is exact: a diagonal block in ``alpha`` and one ``K x K`` Schur complement in
``beta``, solved by FP64 Cholesky with the rank-one gauge term ``tr(S_K)/K^2 1 1^T``. No constant is tuned: the only
one is the FP32 unit roundoff used as Cholesky jitter.

The metric chooses a direction. Measured B2 of the folded render decides whether a fold ships, so this module prices
nothing. ``heldout_recovery`` is the dual-Woodbury held-out diagnostic on signed probe rows; it is a receipt
field, never a discount.
"""
import math
from dataclasses import dataclass

from .pqx_spec import FP16_MAX, FP16_NORMAL_MIN, balance_fp16_scales

#: Stage 4 clamps every multiplicative scale change to this interval.
TRUST_REGION = (0.8, 1.25)
_EPS = 2.0 ** -24


class _ProjectionNumericFailure(ValueError):
    """Internal Cholesky/finiteness failure eligible for exact FP64 GEMM retry when gemm_dtype is default."""


def _check_projection(ok, where):
    if not ok:
        raise ValueError(f"invalid scale projection: {where}")


def _check_numeric(ok, where):
    if not ok:
        raise _ProjectionNumericFailure(f"invalid scale projection: {where}")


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
    dh = d @ hess
    prod = dh.mul_(d) if dh.dtype == d.dtype else dh * d
    return 0.5 * float((h * prod.sum(1)).sum())


def _ieee_gemm(a, b, dtype):
    import torch
    from .ieee_matmul import ieee_matmul_ctx

    with ieee_matmul_ctx():
        return (a.to(dtype) @ b.to(dtype)).double()


def _validate_metric(weight, w_hat, hess, h):
    """Finite operands, a symmetric PSD Gram and a nonnegative Fisher diagonal, all on one device."""
    import torch

    n, k = weight.shape
    _check_projection(w_hat.shape == (n, k) and hess.shape == (k, k) and h.shape == (n,), "shapes")
    _check_projection(len({t.device for t in (weight, w_hat, hess, h)}) == 1, "operands on different devices")
    _check_projection(all(bool(torch.isfinite(t).all()) for t in (weight, w_hat, hess, h)), "nonfinite operand")
    _check_projection(bool((h >= 0).all()), "negative output Fisher")
    hd = hess.double()
    scale = float(hd.diagonal().abs().max()) if k else 0.0
    tol = k * torch.finfo(hess.dtype).eps * max(scale, 1.0)
    _check_projection(bool(torch.allclose(hd, hd.T, rtol=0, atol=tol)), "asymmetric Gram")
    if scale:
        _, info = torch.linalg.cholesky_ex(hd + tol * torch.eye(k, dtype=torch.float64, device=hd.device))
        _check_projection(not int(info), "the Gram is not positive semidefinite")


def _coupled_components(coupling, live_cols):
    """Connected components of the live columns of a bipartite coupling ``[rows, cols]`` by label propagation."""
    import torch

    k = coupling.shape[1]
    big = k + 1
    labels = torch.where(live_cols, torch.arange(k, device=coupling.device), big)
    while True:
        rows = torch.where(coupling, labels[None, :], big).amin(1)
        new = torch.minimum(labels, torch.where(coupling, rows[:, None], big).amin(0))
        new = torch.where(live_cols, new, big)
        if torch.equal(new, labels):
            return labels
        labels = new


def _null_block_mask(sub, ref, basis, sizes, null_tol):
    """True for each candidate column block ``c`` in ``basis`` that is a genuine gauge null block (``S 1_c = 0``).

    Checks ALL rows of ``sub @ basis`` (not only rows inside the candidate block), so any cross-block coupling
    yields an O(1) relative residual on the outside row and disqualifies a split half from acting as its own gauge.
    """
    import torch

    row_sum = (sub @ basis).abs()
    row_abs = sub.abs() @ basis
    bound = null_tol * torch.maximum(row_abs, ref[:, None] * basis)
    return (sizes > 1) & (row_sum <= bound).all(0)


def _gauged_solve(s_k, s, d_ref, eps, *, dim_scale=None):
    """Solve ``S_K beta = -s`` on its live columns with one rank-one gauge term per true gauge null block.

    Tolerances scale with the curvature ``D_ii`` before elimination and the GEMM dtype: a column whose Schur diagonal
    is below ``m eps D_ii`` has no curvature left (a pure gauge, beta = 0). Component adjacency uses FP64 machine
    precision (``m eps_f64 sqrt(D_ii D_jj)``) so weakly coupled real chains stay connected instead of splitting into
    spurious sub-blocks, and a component ``c`` is regularized only if it passes the exact full-row null-block check
    ``S 1_c = 0`` within linear dtype rounding tolerance (never ``sqrt(eps)``); components that fail individually are
    merged and tested together as one block. Cholesky runs in FP64; a failure retries once with
    ``eps * m * mean(diag)`` on the live system, then fails closed."""
    import torch

    tol = len(s) * eps
    curved = s_k.diagonal() > tol * d_ref
    idx = curved.nonzero().flatten()
    beta = torch.zeros_like(s)
    status = dict(rank=0, components=0, cond_pivot_ratio=None, jitter=False)
    if not len(idx):
        return beta, status
    sub = s_k if len(idx) == len(s) else s_k[idx][:, idx]
    del s_k
    sub = (sub + sub.T) / 2
    rhs, ref = s[idx], d_ref[idx]
    sub_diag = sub.diagonal().clone()
    couple_tol = len(idx) * torch.finfo(sub.dtype).eps
    lab = _coupled_components(sub.abs() > couple_tol * (ref[:, None] * ref[None, :]).sqrt(),
                      torch.ones(len(idx), dtype=torch.bool, device=sub.device))
    groups = lab.unique()
    onehot = (lab[:, None] == groups[None, :]).to(sub.dtype)
    sizes = onehot.sum(0)
    scale_dim = len(idx) if dim_scale is None else max(int(dim_scale), len(idx))
    null_tol = min(0.01, 16.0 * scale_dim * eps)
    is_null = _null_block_mask(sub, ref, onehot, sizes, null_tol)
    null_basis = onehot[:, is_null]
    failed = ~is_null
    if bool(failed.any()):
        merged = onehot[:, failed].sum(1, keepdim=True)
        merged_size = merged.sum(0)
        if bool(_null_block_mask(sub, ref, merged, merged_size, null_tol).item()):
            null_basis = torch.cat((null_basis, merged), dim=1)
    n_null = int(null_basis.shape[1])
    if n_null:
        null_sizes = null_basis.sum(0)
        trace = (null_basis * sub_diag[:, None]).sum(0)
        scaled = null_basis * (trace / null_sizes ** 2)
        gauged = sub.addmm(scaled, null_basis.T)
        del scaled
    else:
        gauged = sub.clone()
    del onehot, null_basis, sub
    factor, info = torch.linalg.cholesky_ex(gauged)
    if int(info):
        status["jitter"] = True
        gauged.diagonal().add_(eps * len(idx) * sub_diag.mean())
        factor, info = torch.linalg.cholesky_ex(gauged)
        _check_numeric(not int(info), "the Schur system is not positive definite after the gauge and the dtype jitter")
    del gauged
    solved = torch.cholesky_solve(-rhs[:, None], factor)[:, 0]
    _check_numeric(bool(torch.isfinite(solved).all()), "nonfinite Schur solve")
    beta[idx] = solved
    pivots = factor.diagonal().square()
    status.update(rank=len(idx) - n_null, components=n_null,
                  cond_pivot_ratio=float(pivots.max() / pivots.min()))
    return beta, status


def _project_scales_once(w, wh, hess, hs, hd, *, sigma, dtype, fp64_retry):
    import torch

    eps = torch.finfo(dtype).eps
    h_gemm = hs if dtype == torch.float64 else hess
    n, k = w.shape
    dw = wh - w
    p = _ieee_gemm(dw, h_gemm, dtype)
    total = 0.5 * float((hd * (p * dw).sum(1)).sum())
    del dw
    q = _ieee_gemm(wh, h_gemm, dtype)
    a = hd * (q * wh).sum(1)
    r_a = hd * (p * wh).sum(1)
    hw = hd[:, None] * wh
    hwp = (hw * p).sum(0)
    del p
    d = _ieee_gemm(wh.T, hw, dtype) * hs
    d = (d + d.T) / 2
    _check_numeric(bool(torch.isfinite(a).all() and torch.isfinite(d.diagonal()).all()), "nonfinite curvature")
    rows, cols = a > 0, d.diagonal() > 0
    alpha, beta = torch.zeros_like(r_a), torch.zeros(k, dtype=torch.float64, device=wh.device)
    alpha[rows] = -r_a[rows] / a[rows]
    diagnostics = dict(dead_rows=int((~rows).sum()), dead_cols=int((~cols).sum()), rank=int(rows.sum()),
                       components=None, cond_pivot_ratio=None, jitter=False,
                       gemm_dtype=str(dtype).removeprefix("torch."), fp64_retry=fp64_retry, status="solved")
    if not rows.any() and not cols.any():
        diagnostics["status"] = "null_metric"
        ones = torch.ones_like(alpha), torch.ones_like(beta)
        return ScaleFold(sigma, alpha, beta, *ones, dict(total=total, recoverable=0.0, irreducible=total,
                                                         recoverable_linear=0.0), diagnostics)
    if sigma == "full" and cols.any() and rows.any():
        c = hw * q
        del hw, q
        if not bool(rows.all()):
            c = c[rows]
        if not bool(cols.all()):
            c = c[:, cols]
        inv_a = 1 / a[rows]
        s = hwp[cols] - c.T @ (inv_a * r_a[rows])
        d_ref = d.diagonal()[cols].clone()
        s_k = (d if bool(cols.all()) else d[cols][:, cols]) - c.T @ (inv_a[:, None] * c)
        del d
        b, status = _gauged_solve(s_k, s, d_ref, eps, dim_scale=max(n, k))
        del s_k
        beta[cols] = b
        alpha[rows] = -inv_a * (r_a[rows] + c @ b)
        del c
        diagnostics.update(status, rank=int(rows.sum()) + status["rank"])
    else:
        del hw, q, d
    linear = -0.5 * float(alpha @ r_a + beta @ hwp)
    out_scale, in_scale = 1 + alpha, 1 + beta
    if sigma == "full" and cols.any():
        # One exact alternating pass: rows given the input factor, then the input factor given the rows.
        out_scale = _row_refit(w, wh * in_scale, h_gemm, rows, dtype)
        wa = wh * out_scale[:, None]
        hwa = hd[:, None] * wa
        dd = _ieee_gemm(wa.T, hwa, dtype) * hs
        del wa
        if not bool(cols.all()):
            dd = dd[cols][:, cols]
        dd = (dd + dd.T) / 2
        rhs = (hwa * _ieee_gemm(w, h_gemm, dtype)).sum(0)[cols]
        del hwa
        factor, info = torch.linalg.cholesky_ex(dd)
        if int(info):
            diagnostics["jitter"] = True
            dd.diagonal().add_(eps * len(dd) * dd.diagonal().mean())
            factor, info = torch.linalg.cholesky_ex(dd)
        _check_numeric(not int(info), "the alternating input-scale solve failed")
        del dd
        in_scale = in_scale.clone()
        in_scale[cols] = torch.cholesky_solve(rhs[:, None], factor)[:, 0]
        del factor
    _check_numeric(bool(torch.isfinite(in_scale).all() and torch.isfinite(out_scale).all()), "nonfinite fold")
    lo, hi = TRUST_REGION
    clipped = torch.cat((out_scale, in_scale))
    diagnostics["clamp_fraction"] = float(((clipped < lo) | (clipped > hi)).double().mean())
    out_scale, in_scale = out_scale.clamp(lo, hi), in_scale.clamp(lo, hi)
    res = wh * out_scale[:, None]
    res.mul_(in_scale)
    res.sub_(w)
    irreducible = kronecker_loss(res, hs, hd)
    del res
    predicted = dict(total=total, recoverable=total - irreducible, irreducible=irreducible, recoverable_linear=linear)
    return ScaleFold(sigma, alpha, beta, out_scale, in_scale, predicted, diagnostics)


def project_scales(weight, w_hat, hess, h, *, sigma="full", gemm_dtype=None):
    """Project ``dW = W_hat - W`` onto the scale tangent. ``weight``/``w_hat`` are ``[N, K]``.

    ``P = dW H``, ``Q = W_hat H`` and ``W_hat^T diag(h) W_hat`` are FP32 GEMMs at IEEE precision by default; the
    Schur complement and its Cholesky factor are FP64, on the device of the inputs. When ``gemm_dtype`` is omitted
    and FP32 GEMM rounding still breaks Cholesky positive-definiteness after dtype jitter or produces nonfinite
    curvature or fold outputs (e.g. on a rank-1 or severely ill-conditioned expert Gram), the projection releases the
    failed attempt's temporaries and retries once with exact FP64 GEMMs (``diagnostics["fp64_retry"]``) before failing
    closed. Explicit ``gemm_dtype`` honors the requested precision without fallback. Rows without
    curvature (``a_o = 0``) and columns without curvature (``D_ii = 0``) keep a zero step; each connected component
    of the coupling has its own gauge. A null metric returns the unchanged render. ``sigma = "out"`` is exact;
    ``sigma = "full"`` takes the Gauss-Newton step and then one exact alternating pass on the bilinear fold."""
    import torch

    _check_projection(sigma in ("out", "full"), f"sigma {sigma!r}")
    _validate_metric(weight, w_hat, hess, h)
    w, wh, hd, hs = weight.double(), w_hat.double(), h.double(), hess.double()
    attempts = ((torch.float32, False), (torch.float64, True)) if gemm_dtype is None else ((gemm_dtype, False),)
    failure = None
    for dtype, retry in attempts:
        try:
            return _project_scales_once(w, wh, hess, hs, hd, sigma=sigma, dtype=dtype, fp64_retry=retry)
        except _ProjectionNumericFailure as exc:
            failure = str(exc)
    raise ValueError(failure)


def _row_refit(w, wb, hess, rows, dtype):
    """Per-row least squares of ``(1 + alpha_o) wb_o`` to ``w_o`` under ``H``. ``h_o`` cancels."""
    import torch

    q = _ieee_gemm(wb, hess, dtype)
    num, den = (q * w).sum(1), (q * wb).sum(1)
    return torch.where(rows, num / torch.where(rows, den, 1.0), torch.ones_like(num))


def stored_fold(su, sv, fold):
    """The stored scales of a fold: ``su * in_scale`` and ``sv * out_scale`` balanced and cast by the PQX 6.3 rule."""
    from .urtq_encode_fast import store_scales

    return store_scales(su.double() * fold.in_scale, sv.double() * fold.out_scale, su != 0, sv != 0)


def codec_health(weight, w_hat, su, sv, extrema, hess, h, *, b2_raw=None):
    """Range diagnostics of a stored render: the price row ``health`` fields. None enters the DP.

    ``extrema`` are the smallest and largest unscaled code values. An entry clips when the source weight lies outside
    the interval its two scales and the code extrema span (signed scales can reverse the endpoints). A rotated code
    (``extrema=None``) has no such interval for one entry, so its clip fields are None."""
    import torch

    w, wh, u, v = weight.double(), w_hat.double(), su.double(), sv.double()
    _check_projection((extrema is None or extrema[0] < 0 < extrema[1]) and u.shape == (w.shape[1],) and v.shape == (w.shape[0],),
             "health inputs")
    dw = wh - w
    total = kronecker_loss(dw, hess.double(), h.double())
    clip_frac = clip_energy_frac = None
    if extrema is not None:
        scale = v[:, None] * u[None, :]
        ends = torch.stack((scale * float(extrema[0]), scale * float(extrema[1])))
        outside = (w < ends.min(0).values) | (w > ends.max(0).values)
        clip_frac = float(outside.double().mean())
        clip_energy_frac = kronecker_loss(dw * outside, hess.double(), h.double()) / total if total else 0.0
    live = torch.cat((u[u != 0], v[v != 0])).abs()
    margin = math.log2(min(float(live.min()) / FP16_NORMAL_MIN, FP16_MAX / float(live.max()))) if live.numel() else None
    extreme = [None if not len(t) else (float(t.min()), float(t.max())) for t in (u[u != 0].abs(), v[v != 0].abs())]
    balance = balance_fp16_scales(*(extreme[0] or (None, None)), *(extreme[1] or (None, None)))
    return dict(clip_frac=clip_frac, clip_energy_frac=clip_energy_frac, fp16_margin_log2=margin,
                bf16_escalation=not balance.feasible, b2_kfac_ratio=None if b2_raw is None or not total else b2_raw / total)


def _tails(cost, counts):
    import torch

    live = counts > 0
    _check_projection(not cost[~live].any(), "a sequence without targets carries cost")
    per = cost[live] * counts.sum() / counts[live]
    return dict(zip(("b2_p95", "b2_p99", "b2_max"),
                    torch.quantile(per, torch.tensor([.95, .99, 1.], dtype=per.dtype, device=per.device)).tolist()))


def heldout_recovery(z, v, folds, counts, *, ridge, max_norm):
    """Held-out SVH-only recovery of signed rows ``z [S, P]`` and ``v [S, P, N]`` (``pact_b2_rows``).

    For each document fold, a ridge step ``h = -(A^T A + rho I)^{-1} A^T z`` fits on the other folds, with
    ``rho = max(ridge P C_train / C, |z_train|^2 / (4 B^2))`` so that ``|h| <= B``. The dual (Woodbury) form solves
    the ``S P x S P`` probe Gram when it is the smaller one. ``gain = raw_b2 - heldout_b2`` keeps its sign."""
    import torch

    z, v, folds, counts = z.double(), v.double(), torch.as_tensor(folds), torch.as_tensor(counts)
    s, p = z.shape
    _check_projection(v.shape[:2] == (s, p) and folds.shape == (s,) == counts.shape and not folds.is_floating_point()
             and not counts.is_floating_point() and len(folds.unique()) >= 2 and 0 < ridge < math.inf
             and 0 < max_norm < 1 and torch.isfinite(z).all() and torch.isfinite(v).all(), "held-out inputs")
    a, zf = v.reshape(s * p, -1), z.reshape(-1)
    gram = a @ a.T if len(zf) <= a.shape[1] else None
    pred, fits = torch.empty_like(zf), []
    for fold in folds.unique().tolist():
        train = folds != fold
        tokens = int(counts[train].sum())
        _check_projection(0 < tokens < int(counts.sum()), "every fold needs completion targets")
        active = train.repeat_interleave(p)
        y = -zf[active]
        rho = max(ridge * p * tokens / int(counts.sum()), float(y @ y) / (4 * max_norm ** 2))
        if gram is None:
            b = a[active]
            step = torch.linalg.solve(b.T @ b + rho * torch.eye(b.shape[1], dtype=b.dtype, device=b.device), b.T @ y)
        else:
            g = gram[active][:, active]
            step = a[active].T @ torch.linalg.solve(g + rho * torch.eye(len(g), dtype=g.dtype, device=g.device), y)
        norm = float(step.norm())
        _check_projection(norm <= max_norm * (1 + 1e-10), "the ridge step exceeds its bound")
        pred[~active] = zf[~active] + a[~active] @ step
        fits.append(dict(fold=fold, train_tokens=tokens, rho=rho, step_norm=norm))
    raw = z.square().mean(1) / 2
    held = pred.reshape(s, p).square().mean(1) / 2
    return dict(mode="svh", raw_b2=float(raw.sum()), heldout_b2=float(held.sum()), gain=float((raw - held).sum()),
                raw_tail=_tails(raw, counts), heldout_tail=_tails(held, counts), fits=fits)
