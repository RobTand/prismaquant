"""Closed-form Dual Gauss-Newton and Woodbury Dual Gauss-Newton scale fit for URTQ1 (Layer 2).

Replaces multi-LR AdamW scale fitting with exact closed-form linear solves in dual probe space
(``M = S * P`` rows, e.g. ``512 x 512`` regardless of parameter count ``D``):

1. ``dual_gn_solve`` (Opus 5.6 Rank 10 exact dual form):
   Solves ``theta = -V^T (V V^T + rho I)^-1 z`` in FP64 with exact K-fold cross-validation
   over the probe Gram ``G = V V^T`` to choose ``rho`` with zero learning rates.
2. ``woodbury_dual_gn_steps`` (Exact-Gradient Woodbury Dual GN):
   Combines the exact deterministic KL gradient ``b = (1/ST) J^T (pi_s - pi_t)`` with the
   unbiased student-Fisher probe curvature ``G = (1/M) V V^T`` via one eigendecomposition:
       ``theta(lam) = -(1/lam) [ b - (1/M) V^T (G + lam I)^-1 (V b) ]``.

Every candidate scale update preserves dead channels (``0 -> 0``), respects optional Q/K output
scale freezing (``freeze_qk_sv``), and delegates storage balancing/casting to
``urtq_encode_fast.store_scales`` (PQX 6.3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Callable, Iterable, Mapping, Sequence

import torch
from torch import Tensor

from .pact_scale_projection import TRUST_REGION
from .urtq_encode_fast import store_scales

DEFAULT_TRUST_CLIP = math.log(TRUST_REGION[1])
DEFAULT_DUAL_REL_GRID = tuple(10.0 ** (-2.0 + 0.25 * i) for i in range(29))
DEFAULT_WOODBURY_REL_GRID = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0)
Evaluator = Callable[[Sequence[tuple[int, dict[str, Tensor], dict[str, Tensor]]]], Iterable[tuple[int, float]]]
DEFAULT_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)


def _check_dual(ok: object, where: str) -> None:
    if not ok:
        raise ValueError(f"invalid URTQ dual Gauss-Newton input: {where}")


def _is_qk_key(key: str) -> bool:
    leaf = key.rsplit(".", 1)[-1]
    return leaf in ("q_proj", "k_proj")


@dataclass(frozen=True)
class DualGnStep:
    """Closed-form solution of ``theta = -V^T (V V^T + rho I)^-1 z``."""

    theta: Tensor
    rho: float
    rho_rel_diag: float
    raw_z_mse: float
    cv_mse: float
    mean_diag: float


@dataclass(frozen=True)
class ScaleSlice:
    """Parameter offsets of one Linear leaf inside the flattened log-scale vector."""

    start: int
    mid: int
    end: int
    freeze_sv: bool


def build_scale_slices(
    model: torch.nn.Module,
    keys: Sequence[str],
    *,
    freeze_qk_sv: bool = False,
) -> tuple[dict[str, ScaleSlice], int]:
    """Map each Linear leaf key to its ``(u, v)`` spans in the joint log-scale vector."""
    slices: dict[str, ScaleSlice] = {}
    offset = 0
    for key in keys:
        mod = model.get_submodule(key)
        _check_dual(isinstance(mod, torch.nn.Linear), f"{key} is not a Linear module")
        in_f = int(mod.in_features)
        freeze_v = bool(freeze_qk_sv and _is_qk_key(key))
        out_f = 0 if freeze_v else int(mod.out_features)
        slices[key] = ScaleSlice(offset, offset + in_f, offset + in_f + out_f, freeze_v)
        offset += in_f + out_f
    _check_dual(offset > 0, "empty leaf list")
    return slices, offset


def probe_gram_fp64(v_rows: Tensor, *, chunk_cols: int = 65536, device: torch.device | str | None = None) -> Tensor:
    """Exact symmetric FP64 Gram ``G = V V^T`` accumulated in column chunks."""
    _check_dual(isinstance(v_rows, Tensor) and v_rows.ndim == 2 and v_rows.numel() > 0, "v_rows shape")
    _check_dual(bool(torch.isfinite(v_rows).all()), "nonfinite v_rows")
    _check_dual(type(chunk_cols) is int and chunk_cols > 0, "chunk_cols")
    m, d = v_rows.shape
    work_dev = v_rows.device if device is None else torch.device(device)
    gram = torch.zeros((m, m), dtype=torch.float64, device=work_dev)
    for c0 in range(0, d, chunk_cols):
        c1 = min(d, c0 + chunk_cols)
        vc = v_rows[:, c0:c1].to(device=work_dev, dtype=torch.float64)
        gram.addmm_(vc, vc.T)
    gram = 0.5 * (gram + gram.T)
    return gram.cpu()


def dual_gn_solve(
    v_rows: Tensor,
    residuals: Tensor,
    folds: Sequence[int] | Tensor,
    *,
    rel_grid: Sequence[float] = DEFAULT_DUAL_REL_GRID,
    chunk_cols: int = 65536,
    gram_device: torch.device | str | None = None,
) -> DualGnStep:
    """Solve ``theta = -V^T (V V^T + rho I)^-1 z`` in FP64 with K-fold CV ridge selection.

    Parameters
    ----------
    v_rows:
        ``[M, D]`` Jacobian probe rows (CPU or GPU tensor).
    residuals:
        ``[M]`` signed probe residuals ``z``.
    folds:
        ``[M]`` integer fold assignment per probe row (at least 2 distinct folds; all probes
        from the same calibration sequence should share one fold id).
    """
    _check_dual(isinstance(v_rows, Tensor) and v_rows.ndim == 2 and v_rows.numel() > 0, "v_rows")
    m, _ = v_rows.shape
    z = torch.as_tensor(residuals, dtype=torch.float64, device="cpu")
    fold_t = torch.as_tensor(folds, device="cpu")
    _check_dual(z.shape == (m,) and bool(torch.isfinite(z).all()), "residuals")
    _check_dual(
        fold_t.shape == (m,) and not fold_t.is_floating_point() and fold_t.dtype != torch.bool,
        "folds must be integer 1-D",
    )
    unique_folds = torch.unique(fold_t).tolist()
    _check_dual(len(unique_folds) >= 2, "need at least 2 CV folds")
    _check_dual(
        len(rel_grid) > 0 and all(isinstance(r, (int, float)) and math.isfinite(r) and r > 0 for r in rel_grid),
        "positive finite rel_grid",
    )

    gram = probe_gram_fp64(v_rows, chunk_cols=chunk_cols, device=gram_device)
    mean_diag = float(gram.diagonal().mean().item())
    _check_dual(math.isfinite(mean_diag) and mean_diag >= 0.0, "nonfinite Gram diagonal")
    raw_z_mse = float(0.5 * z.square().mean().item())
    if mean_diag == 0.0:
        return DualGnStep(
            theta=torch.zeros(v_rows.shape[1], dtype=torch.float64),
            rho=0.0,
            rho_rel_diag=0.0,
            raw_z_mse=raw_z_mse,
            cv_mse=raw_z_mse,
            mean_diag=0.0,
        )

    best_rho: float | None = None
    best_cv = float("inf")
    fold_indices = []
    for fid in unique_folds:
        va = (fold_t == fid).nonzero(as_tuple=False).flatten()
        tr = (fold_t != fid).nonzero(as_tuple=False).flatten()
        _check_dual(va.numel() > 0 and tr.numel() > 0, "empty CV fold")
        fold_indices.append((tr, va))

    for rel in rel_grid:
        rho = float(rel) * mean_diag
        pred_sq = 0.0
        ok_rho = True
        for tr, va in fold_indices:
            g_tt = gram[tr][:, tr].clone()
            g_tt.diagonal().add_(rho)
            l_f, info = torch.linalg.cholesky_ex(g_tt)
            if int(info.item()) != 0:
                ok_rho = False
                break
            c_tr = torch.cholesky_solve(-z[tr, None], l_f)[:, 0]
            r_va = z[va] + gram[va][:, tr] @ c_tr
            pred_sq += float(r_va.square().sum().item())
        if ok_rho:
            cv_val = 0.5 * pred_sq / float(m)
            if cv_val < best_cv:
                best_cv = cv_val
                best_rho = rho

    _check_dual(best_rho is not None, "no positive-definite ridge value succeeded in Cholesky")
    g_full = gram.clone()
    g_full.diagonal().add_(best_rho)
    l_full, info_full = torch.linalg.cholesky_ex(g_full)
    _check_dual(int(info_full.item()) == 0, "full Gram Cholesky failed")
    c_full = torch.cholesky_solve(-z[:, None], l_full)[:, 0]
    v_cpu = v_rows.detach().to(device="cpu", dtype=torch.float64)
    theta = c_full @ v_cpu
    _check_dual(bool(torch.isfinite(theta).all()), "nonfinite dual GN step")
    return DualGnStep(
        theta=theta,
        rho=best_rho,
        rho_rel_diag=best_rho / mean_diag,
        raw_z_mse=raw_z_mse,
        cv_mse=best_cv,
        mean_diag=mean_diag,
    )


def woodbury_dual_gn_steps(
    grad: Tensor,
    v_rows: Tensor,
    rel_grid: Sequence[float] = DEFAULT_WOODBURY_REL_GRID,
    *,
    chunk_cols: int = 65536,
    gram_device: torch.device | str | None = None,
) -> tuple[dict[float, Tensor], float]:
    """Evaluate exact Woodbury damped Gauss-Newton steps across a damping grid with ONE eigendecomposition.

    Solves ``( (1/M) V^T V + lam I ) theta = -b`` via the exact dual identity:
        ``theta(lam) = -(1/lam) * [ b - (1/M) V^T Q diag(1 / (e + lam)) Q^T (V b) ]``
    where ``(1/M) V V^T = Q diag(e) Q^T`` is an ``M x M`` eigendecomposition in FP64.

    Damping values ``lam = rel * top_eig`` are scaled by ``top_eig = max(max_eig, mean_diag, 1e-12)``
    matching the measured WS-22 ``ws22_eval_lib.fit_woodbury_dual_gn`` search.

    Returns ``(steps_by_lam, top_eig)``.
    """
    _check_dual(isinstance(v_rows, Tensor) and v_rows.ndim == 2 and v_rows.numel() > 0, "v_rows")
    m, d = v_rows.shape
    b = torch.as_tensor(grad, dtype=torch.float64, device="cpu")
    _check_dual(b.shape == (d,) and bool(torch.isfinite(b).all()), "grad")
    _check_dual(
        len(rel_grid) > 0 and all(isinstance(r, (int, float)) and math.isfinite(r) and r > 0 for r in rel_grid),
        "positive finite rel_grid",
    )

    gram_scaled = probe_gram_fp64(v_rows, chunk_cols=chunk_cols, device=gram_device) / float(m)
    mean_diag = float(gram_scaled.diagonal().mean().item())
    _check_dual(math.isfinite(mean_diag) and mean_diag >= 0.0, "nonfinite scaled Gram diagonal")
    if mean_diag == 0.0:
        return {}, 0.0

    evals, evecs = torch.linalg.eigh(gram_scaled)
    evals = evals.clamp_min(0.0)
    top_eig = max(float(evals[-1].item()), mean_diag, 1e-12)

    v_cpu = v_rows.detach().to(device="cpu", dtype=torch.float64)
    vb = v_cpu @ b  # [M]
    qtvb = evecs.T @ vb  # [M]

    steps: dict[float, Tensor] = {}
    inv_m = 1.0 / float(m)
    for rel in rel_grid:
        lam = float(rel) * top_eig
        coeff = evecs @ (qtvb / (evals + lam))  # [M]
        vt_coeff = coeff @ v_cpu  # [D]
        theta = -(b - inv_m * vt_coeff) / lam
        _check_dual(bool(torch.isfinite(theta).all()), f"nonfinite Woodbury step at lam={lam}")
        steps[lam] = theta
    return steps, top_eig


def apply_log_scale_update(
    keys: Sequence[str],
    su0s: Mapping[str, Tensor],
    sv0s: Mapping[str, Tensor],
    slices: Mapping[str, ScaleSlice],
    theta: Tensor,
    *,
    alpha: float = 1.0,
    trust_clip: float = DEFAULT_TRUST_CLIP,
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, str]]:
    """Apply a log-scale step ``theta`` and balance/cast every leaf via ``urtq_encode_fast.store_scales``.

    Verified dead channels (``su0 == 0`` or ``sv0 == 0``) remain exact zero. Leaves with
    ``slices[k].freeze_sv == True`` preserve ``sv0`` verbatim before balancing.
    """
    _check_dual(math.isfinite(alpha), "alpha")
    _check_dual(math.isfinite(trust_clip) and trust_clip > 0.0, "trust_clip")
    theta_d = torch.as_tensor(theta, dtype=torch.float64, device="cpu")
    _check_dual(theta_d.ndim == 1 and bool(torch.isfinite(theta_d).all()), "theta")

    out_su: dict[str, Tensor] = {}
    out_sv: dict[str, Tensor] = {}
    out_dtypes: dict[str, str] = {}
    for key in keys:
        sl = slices[key]
        u0 = su0s[key].detach().to(device="cpu", dtype=torch.float64).flatten()
        v0 = sv0s[key].detach().to(device="cpu", dtype=torch.float64).flatten()
        live_in = u0 != 0
        live_out = v0 != 0
        du = (alpha * theta_d[sl.start:sl.mid]).clamp(-trust_clip, trust_clip)
        u_new = torch.where(live_in, u0 * du.exp(), torch.zeros_like(u0))
        if sl.freeze_sv:
            v_new = v0.clone()
        else:
            dv = (alpha * theta_d[sl.mid:sl.end]).clamp(-trust_clip, trust_clip)
            v_new = torch.where(live_out, v0 * dv.exp(), torch.zeros_like(v0))
        su, sv, dtype = store_scales(u_new, v_new, live_in, live_out)
        out_su[key] = su
        out_sv[key] = sv
        out_dtypes[key] = dtype
    return out_su, out_sv, out_dtypes


def _attach_scale_hooks(
    model: torch.nn.Module,
    keys: Sequence[str],
    slices: Mapping[str, ScaleSlice],
    device: torch.device,
) -> tuple[list[torch.nn.Parameter], list[torch.utils.hooks.RemovableHandle]]:
    params: list[torch.nn.Parameter] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []
    for key in keys:
        mod = model.get_submodule(key)
        sl = slices[key]
        pu = torch.nn.Parameter(torch.zeros(mod.in_features, dtype=torch.float32, device=device))
        params.append(pu)
        handles.append(
            mod.register_forward_pre_hook(lambda _m, inp, p=pu: (inp[0] * p.exp()).to(inp[0].dtype))
        )
        if not sl.freeze_sv:
            pv = torch.nn.Parameter(torch.zeros(mod.out_features, dtype=torch.float32, device=device))
            params.append(pv)
            handles.append(
                mod.register_forward_hook(lambda _m, _inp, out, p=pv: (out * p.exp()).to(out.dtype))
            )
    return params, handles


def _collect_dual_probes(
    model: torch.nn.Module,
    keys: Sequence[str],
    slices: Mapping[str, ScaleSlice],
    total_d: int,
    train_ids: Tensor,
    teacher_hidden: Tensor,
    *,
    n_probes: int,
    seed: int,
    device: torch.device,
    forward_hidden: Callable[[torch.nn.Module, Tensor], Tensor],
    head_weight: Tensor,
    gscale: float = 256.0,
) -> tuple[Tensor, Tensor]:
    """Collect teacher-Fisher Rademacher probe residuals ``z [S*P]`` and Jacobians ``V [S*P, D]``."""
    _check_dual(
        train_ids.ndim == 2 and train_ids.shape[0] > 0 and train_ids.shape[1] >= 2,
        "train_ids must be [S, L] with L >= 2",
    )
    _check_dual(teacher_hidden.shape[0] == train_ids.shape[0], "teacher_hidden batch mismatch")
    s_count, seq_len = train_ids.shape
    t_tok = seq_len - 1
    m = s_count * n_probes
    params, handles = _attach_scale_hooks(model, keys, slices, device)
    v_cpu = torch.empty((m, total_d), dtype=torch.float32)
    v_seq = torch.empty((n_probes, total_d), dtype=torch.float32, device=device)
    z_vec, z_seq = torch.zeros(m, dtype=torch.float64), torch.empty(n_probes, dtype=torch.float64, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    inv_sqrt_t = 1.0 / math.sqrt(float(t_tok))
    inv_g = 1.0 / gscale
    try:
        for s_i in range(s_count):
            h_s = forward_hidden(model, train_ids[s_i:s_i + 1])
            with torch.no_grad():
                logits_t = torch.nn.functional.linear(teacher_hidden[s_i], head_weight).float()
                logits_s = torch.nn.functional.linear(h_s.detach(), head_weight).float()
                pi = logits_t.softmax(dim=-1)
                sqrt_pi = pi.sqrt()
                delta = logits_s - logits_t
            for p_i in range(n_probes):
                with torch.no_grad():
                    xi = torch.randint(0, 2, pi.shape, generator=gen, device=device, dtype=torch.int8)
                    u = sqrt_pi * (xi.float().mul_(2.0).sub_(1.0))
                    g = (u - pi * u.sum(dim=-1, keepdim=True)).mul_(inv_sqrt_t)
                    z_seq[p_i] = (g * delta).sum(dtype=torch.float64)
                    g_h = g.mul_(gscale).to(head_weight.dtype) @ head_weight
                for p_var in params:
                    p_var.grad = None
                h_s.backward(g_h, retain_graph=(p_i < n_probes - 1))
                torch.cat([p_var.grad.detach() for p_var in params], out=v_seq[p_i]).mul_(inv_g)
            rows = slice(s_i * n_probes, (s_i + 1) * n_probes)  # One device read for each sequence.
            v_cpu[rows].copy_(v_seq)
            z_vec[rows].copy_(z_seq)
    finally:
        for handle in handles:
            handle.remove()
    return v_cpu, z_vec


def _collect_woodbury_grad_and_probes(
    model: torch.nn.Module,
    keys: Sequence[str],
    slices: Mapping[str, ScaleSlice],
    total_d: int,
    train_ids: Tensor,
    teacher_hidden: Tensor,
    *,
    n_probes: int,
    seed: int,
    device: torch.device,
    forward_hidden: Callable[[torch.nn.Module, Tensor], Tensor],
    head_weight: Tensor,
    gscale_exact: float = 4096.0,
    gscale_probe: float = 256.0,
) -> tuple[Tensor, Tensor]:
    """Collect exact deterministic KL gradient ``b [D]`` and student-Fisher probe rows ``V [S*P, D]``."""
    _check_dual(
        train_ids.ndim == 2 and train_ids.shape[0] > 0 and train_ids.shape[1] >= 2,
        "train_ids must be [S, L] with L >= 2",
    )
    _check_dual(teacher_hidden.shape[0] == train_ids.shape[0], "teacher_hidden batch mismatch")
    s_count, seq_len = train_ids.shape
    t_tok = seq_len - 1
    m = s_count * n_probes
    params, handles = _attach_scale_hooks(model, keys, slices, device)
    b_acc = torch.zeros(total_d, dtype=torch.float64, device=device)
    v_cpu = torch.empty((m, total_d), dtype=torch.float32)
    v_seq = torch.empty((n_probes, total_d), dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    inv_sqrt_t = 1.0 / math.sqrt(float(t_tok))
    inv_st = 1.0 / float(s_count * t_tok)
    inv_g_exact = 1.0 / gscale_exact
    inv_g_probe = 1.0 / gscale_probe
    try:
        for s_i in range(s_count):
            h_s = forward_hidden(model, train_ids[s_i:s_i + 1])
            with torch.no_grad():
                pi_t = torch.nn.functional.linear(teacher_hidden[s_i], head_weight).float().softmax(dim=-1)
                pi_s = torch.nn.functional.linear(h_s.detach(), head_weight).float().softmax(dim=-1)
                g_exact = (pi_s - pi_t).mul_(inv_st * gscale_exact).to(head_weight.dtype) @ head_weight
                sqrt_pi_s = pi_s.sqrt()
            for p_var in params:
                p_var.grad = None
            h_s.backward(g_exact, retain_graph=(n_probes > 0))
            b_acc.add_(torch.cat([p_var.grad.detach() for p_var in params]).double(), alpha=inv_g_exact)

            for p_i in range(n_probes):
                with torch.no_grad():
                    xi = torch.randint(0, 2, pi_s.shape, generator=gen, device=device, dtype=torch.int8)
                    u = sqrt_pi_s * (xi.float().mul_(2.0).sub_(1.0))
                    g = (u - pi_s * u.sum(dim=-1, keepdim=True)).mul_(inv_sqrt_t)
                    g_h = g.mul_(gscale_probe).to(head_weight.dtype) @ head_weight
                for p_var in params:
                    p_var.grad = None
                h_s.backward(g_h, retain_graph=(p_i < n_probes - 1))
                torch.cat([p_var.grad.detach() for p_var in params], out=v_seq[p_i]).mul_(inv_g_probe)
            v_cpu[s_i * n_probes:(s_i + 1) * n_probes].copy_(v_seq)
    finally:
        for handle in handles:
            handle.remove()
    return b_acc.cpu(), v_cpu


def _held_out_kl(value) -> float:
    """A finite real KL. A value that is not one refuses the fit: it must never win or lose a line search."""
    if isinstance(value, Tensor) and value.numel() == 1:
        value = value.item()
    _check_dual(isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value),
                f"a held-out KL must be a finite real number, not {value!r}")
    return float(value)


def _best_candidate(keys, su, sv, slices, steps, best_kl, trust_clip, evaluate):
    """Score each ``(label, theta, alpha)`` of ``steps`` and keep the first of least KL that beats ``best_kl``.

    ``evaluate`` gets an iterator of candidates ``(index, su, sv)`` with the stored scales and gives one ``(index, KL)`` for
    each, in order. The iterator makes a candidate when it is asked for, so an evaluator that scores in turn holds one.
    A step of ``alpha`` 0 changes nothing: it takes the KL of the best scales so far. Returns
    ``(index or None, su, sv, KL, KLs by label)``."""
    waiting, scores, chosen, least = {}, {}, None, best_kl

    def candidates():
        for i, (_, theta, alpha) in enumerate(steps):
            if alpha != 0.0:
                try:
                    waiting[i] = apply_log_scale_update(keys, su, sv, slices, theta, alpha=alpha, trust_clip=trust_clip)[:2]
                except ValueError:
                    continue
                yield i, *waiting[i]

    best, offered = (su, sv), candidates()
    for score in evaluate(offered):
        _check_dual(waiting and isinstance(score, tuple) and len(score) == 2 and score[0] == next(iter(waiting)),
                    "one (index, held-out KL) for each candidate, in order")
        i, kl = score[0], _held_out_kl(score[1])
        scales, scores[i] = waiting.pop(i), kl
        if kl < least:
            chosen, least, best = i, kl, scales
    _check_dual(not waiting and next(offered, None) is None, "one (index, held-out KL) for each candidate, in order")
    kls = {}
    for i, (label, _, alpha) in enumerate(steps):
        kls[label] = best_kl if alpha == 0.0 else scores.get(i)
        best_kl = min(best_kl, scores.get(i, best_kl))
    return chosen, *best, least, kls


def _evaluator(evaluate, render_fn, eval_select_kl):
    """Give a caller's evaluator all candidates of a step in a list, or score them in turn on the one live model."""
    if evaluate is not None:
        return lambda candidates: evaluate(list(candidates))

    def in_turn(candidates):
        for i, su, sv in candidates:
            render_fn(su, sv)
            yield i, eval_select_kl()
    return in_turn


def fit_urtq_dual_gn(
    model: torch.nn.Module,
    keys: Sequence[str],
    su0s: Mapping[str, Tensor],
    sv0s: Mapping[str, Tensor],
    train_ids: Tensor,
    teacher_hidden: Tensor,
    *,
    render_fn: Callable[[Mapping[str, Tensor], Mapping[str, Tensor]], None],
    eval_select_kl: Callable[[], float],
    forward_hidden: Callable[[torch.nn.Module, Tensor], Tensor],
    head_weight: Tensor,
    n_probes: int = 16,
    n_folds: int = 4,
    n_steps: int = 2,
    seed: int = 20261221,
    trust_clip: float = DEFAULT_TRUST_CLIP,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    rel_grid: Sequence[float] = DEFAULT_DUAL_REL_GRID,
    freeze_qk_sv: bool = False,
    evaluate: Evaluator | None = None,
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict]:
    """Run whole-model closed-form Dual Gauss-Newton scale fit with held-out line search. See ``_best_candidate`` for ``evaluate``."""
    score = _evaluator(evaluate, render_fn, eval_select_kl)
    _check_dual(n_probes >= 1 and n_folds >= 2 and n_steps >= 1, "n_probes/n_folds/n_steps")
    s_count = int(train_ids.shape[0])
    _check_dual(s_count >= n_folds, "need at least n_folds training sequences")
    device = head_weight.device
    slices, total_d = build_scale_slices(model, keys, freeze_qk_sv=freeze_qk_sv)

    cur_su = {k: su0s[k].detach().cpu().clone() for k in keys}
    cur_sv = {k: sv0s[k].detach().cpu().clone() for k in keys}
    render_fn(cur_su, cur_sv)
    best_kl = _held_out_kl(eval_select_kl())
    row_folds = torch.repeat_interleave(torch.arange(s_count) * n_folds // s_count, n_probes)

    step_reports = []
    for step_idx in range(n_steps):
        render_fn(cur_su, cur_sv)
        v_cpu, z_vec = _collect_dual_probes(
            model, keys, slices, total_d, train_ids, teacher_hidden,
            n_probes=n_probes, seed=seed + step_idx * 1009, device=device,
            forward_hidden=forward_hidden, head_weight=head_weight,
        )
        sol = dual_gn_solve(v_cpu, z_vec, row_folds, rel_grid=rel_grid, gram_device=device)
        steps = [("0.0" if alpha == 0.0 else str(alpha), sol.theta, float(alpha)) for alpha in alphas]
        chosen, cur_su, cur_sv, best_kl, select_kls = _best_candidate(
            keys, cur_su, cur_sv, slices, steps, best_kl, trust_clip, score)
        if evaluate is not None and chosen is not None:
            render_fn(cur_su, cur_sv)
            _check_dual(_held_out_kl(eval_select_kl()) == best_kl, "winning KL differs on the live model")
        chosen_alpha = 0.0 if chosen is None else steps[chosen][2]
        step_reports.append(dict(
            step=step_idx,
            rho_cv=sol.rho,
            rho_rel_diag=sol.rho_rel_diag,
            raw_z_mse=sol.raw_z_mse,
            cv_mse=sol.cv_mse,
            theta_l2=float(sol.theta.norm().item()),
            theta_linf=float(sol.theta.abs().max().item()),
            chosen_alpha=chosen_alpha,
            select_kls=select_kls,
            best_select_kl=best_kl,
        ))
        if chosen_alpha == 0.0:
            break

    render_fn(cur_su, cur_sv)
    return cur_su, cur_sv, dict(
        method="dual_gn",
        n_probes=n_probes,
        n_folds=n_folds,
        n_steps=n_steps,
        freeze_qk_sv=freeze_qk_sv,
        final_select_kl=best_kl,
        steps=step_reports,
    )


def fit_urtq_woodbury_gn(
    model: torch.nn.Module,
    keys: Sequence[str],
    su0s: Mapping[str, Tensor],
    sv0s: Mapping[str, Tensor],
    train_ids: Tensor,
    teacher_hidden: Tensor,
    *,
    render_fn: Callable[[Mapping[str, Tensor], Mapping[str, Tensor]], None],
    eval_select_kl: Callable[[], float],
    forward_hidden: Callable[[torch.nn.Module, Tensor], Tensor],
    head_weight: Tensor,
    n_probes: int = 8,
    n_steps: int = 2,
    seed: int = 20261221,
    trust_clip: float = DEFAULT_TRUST_CLIP,
    rel_grid: Sequence[float] = DEFAULT_WOODBURY_REL_GRID,
    freeze_qk_sv: bool = False,
    evaluate: Evaluator | None = None,
) -> tuple[dict[str, Tensor], dict[str, Tensor], dict]:
    """Run whole-model Exact-Gradient Woodbury Dual Gauss-Newton scale fit. See ``_best_candidate`` for ``evaluate``."""
    score = _evaluator(evaluate, render_fn, eval_select_kl)
    _check_dual(n_probes >= 1 and n_steps >= 1, "n_probes/n_steps")
    device = head_weight.device
    slices, total_d = build_scale_slices(model, keys, freeze_qk_sv=freeze_qk_sv)

    cur_su = {k: su0s[k].detach().cpu().clone() for k in keys}
    cur_sv = {k: sv0s[k].detach().cpu().clone() for k in keys}
    render_fn(cur_su, cur_sv)
    best_kl = _held_out_kl(eval_select_kl())

    step_reports = []
    for step_idx in range(n_steps):
        render_fn(cur_su, cur_sv)
        grad_cpu, v_cpu = _collect_woodbury_grad_and_probes(
            model, keys, slices, total_d, train_ids, teacher_hidden,
            n_probes=n_probes, seed=seed + step_idx * 1009, device=device,
            forward_hidden=forward_hidden, head_weight=head_weight,
        )
        steps_by_lam, top_eig = woodbury_dual_gn_steps(grad_cpu, v_cpu, rel_grid, gram_device=device)
        steps = [(f"{lam / top_eig:.0e}" if top_eig > 0.0 else f"{lam:.4g}", theta, 1.0) for lam, theta in steps_by_lam.items()]
        chosen, cur_su, cur_sv, best_kl, select_kls = _best_candidate(
            keys, cur_su, cur_sv, slices, steps, best_kl, trust_clip, score)
        if evaluate is not None and chosen is not None:
            render_fn(cur_su, cur_sv)
            _check_dual(_held_out_kl(eval_select_kl()) == best_kl, "winning KL differs on the live model")
        chosen_lam = None if chosen is None else list(steps_by_lam)[chosen]
        step_reports.append(dict(
            step=step_idx,
            grad_l2=float(grad_cpu.norm().item()),
            top_eig=top_eig,
            chosen_lam=chosen_lam,
            chosen_lam_rel=(chosen_lam / top_eig) if (chosen_lam is not None and top_eig > 0.0) else None,
            select_kls=select_kls,
            best_select_kl=best_kl,
        ))
        if chosen_lam is None:
            break

    render_fn(cur_su, cur_sv)
    return cur_su, cur_sv, dict(
        method="woodbury_dual_gn",
        n_probes=n_probes,
        n_steps=n_steps,
        freeze_qk_sv=freeze_qk_sv,
        final_select_kl=best_kl,
        steps=step_reports,
    )
