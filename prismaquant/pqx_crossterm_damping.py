"""Cold expert damping, ridge compensation and the Stage 1b scale decision."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from .contract_checks import Contract
from .pact_scale_projection import project_scales, stored_fold
from .pqx_a8_fake_quant import A8UrtqLinear
from .urtq_encode_fast import SIGMA_REG, nk_schedule

_require = Contract(prefix="URTQ1: ").require


@dataclass(frozen=True)
class ColdNearmissDampingPolicy:
    max_nearmiss_nk: float = 4.5
    min_cold_sigma: float = 0.30
    obs_sigma_retain_frac: float = 0.50
    prior_sample_discount: float = 0.25
    prior_weight_cap: float = 0.50
    sigma_reg_floor: float = SIGMA_REG

    def __post_init__(self):
        _require(all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in asdict(self).values())
                 and self.max_nearmiss_nk <= 16 and 0 < self.sigma_reg_floor <= .3
                 and self.obs_sigma_retain_frac <= 1 and self.prior_sample_discount <= 1
                 and self.prior_weight_cap <= 1, "invalid damping policy")


@dataclass(frozen=True)
class Damping:
    n_observed: int
    k: int
    sigma_obs: float
    used_prior: bool
    prior_ess: float
    nk_obs: float
    nk_eff: float
    prior_share: float
    sigma_final: float


def kish_ess(weights) -> float:
    w = torch.as_tensor(weights, dtype=torch.float64)
    _require(w.ndim == 1 and w.isfinite().all() and (w >= 0).all(), "invalid prior weights")
    if not w.numel() or not w.any():
        return 0.
    w = w / w.max()
    return float(w.sum().square() / w.square().sum())


def resolve_cold_nearmiss_damping(n_observed, k, *, is_moe_expert: bool = True, prior_weights=None, prior_samples=None,
                                   policy=ColdNearmissDampingPolicy()) -> Damping:
    def schedule(count, width):
        _, sigma = nk_schedule(count, width, is_moe_expert=is_moe_expert)
        return policy.sigma_reg_floor if sigma == SIGMA_REG else max(sigma, policy.sigma_reg_floor)

    sigma = schedule(n_observed, k)
    _require(prior_weights is None or prior_samples is None, "supply weights or a prior count")
    _require(prior_samples is None or type(prior_samples) is int and prior_samples >= 0, "invalid prior count")
    ess = kish_ess(prior_weights) if prior_weights is not None else float(prior_samples or 0)
    nk = n_observed / k
    credit = ess * policy.prior_sample_discount
    share = 0.
    if nk < policy.max_nearmiss_nk and credit > 0 and policy.prior_weight_cap:
        share = min(policy.prior_weight_cap, credit / (credit + n_observed)) if n_observed else 1.
    effective = nk + (credit / k if share else 0.)
    final = sigma
    if share:
        # Bound the drop by the schedule at the cutoff, even for a shorter prior window.
        scheduled = schedule(*min(effective, policy.max_nearmiss_nk).as_integer_ratio())
        final = min(sigma, max(scheduled, policy.min_cold_sigma, policy.obs_sigma_retain_frac * sigma))
    return Damping(n_observed, k, sigma, share > 0, ess, nk, effective, share, final)


@dataclass(frozen=True)
class DampedGramResult(Damping):
    H_damped: Tensor
    L: Tensor
    jitter: float


def _matrix(x, name, shape=None):
    _require(isinstance(x, Tensor) and x.ndim == 2 and x.is_floating_point() and x.numel()
             and (shape is None or x.shape == shape) and x.isfinite().all(), f"invalid {name}")
    return x.double()


def _gram(x, k, name):
    a = _matrix(x, name, (k, k))
    _require(torch.allclose(a, a.T) and (a.diagonal() >= 0).all(), f"invalid {name} Gram")
    return (a + a.T) * .5


@torch.no_grad()
def factor_damped_gram(H, *, n_observed, k, is_moe_expert: bool = True, prior=None, prior_weights=None, prior_samples=None,
                       policy=ColdNearmissDampingPolicy(), min_sigma=0.) -> DampedGramResult:
    """Preserve the observed trace so the cross moment and the Gram have the same units."""
    h = _gram(H, k, "observed")
    _require(prior is not None or prior_weights is prior_samples is None, "missing prior Gram")
    _require(math.isfinite(min_sigma) and min_sigma >= 0, "invalid minimum sigma")
    if prior is not None:
        p = _gram(prior, k, "prior")
        _require(p.device == h.device, "prior device")
        if prior_samples is prior_weights is None:
            prior_samples = k
    audit = resolve_cold_nearmiss_damping(n_observed, k, is_moe_expert=is_moe_expert,
                                         prior_weights=prior_weights, prior_samples=prior_samples, policy=policy)
    if audit.used_prior and (not p.trace() or n_observed and not h.trace()):
        audit = resolve_cold_nearmiss_damping(n_observed, k, is_moe_expert=is_moe_expert, policy=policy)
    if audit.used_prior:
        h = p if not n_observed else h.lerp(p * (h.trace() / p.trace()), audit.prior_share)
    sigma = max(audit.sigma_final, min_sigma)
    h.diagonal().add_(sigma * h.diagonal().mean())
    L, info = torch.linalg.cholesky_ex(h)
    jitter = 0.
    if int(info):
        jitter = torch.finfo(h.dtype).eps * k * (float(h.diagonal().max()) or 1.)
        h.diagonal().add_(jitter)
        L, info = torch.linalg.cholesky_ex(h)
    _require(not int(info) and L.isfinite().all(), "invalid damped Gram")
    return DampedGramResult(**(asdict(audit) | dict(sigma_final=sigma)), H_damped=h, L=L, jitter=jitter)


@dataclass(frozen=True)
class CrossTermResult:
    weight: Tensor
    accepted: bool
    reason: str
    rel_delta: float
    eval_before: float | None
    eval_after: float | None
    damping: Damping


@torch.no_grad()
def ridge_cross_term_compensation(W, H_qq, C_dq, *, n_observed, is_moe_expert: bool = True, max_rel_delta=.35,
                                  H_eval=None, C_eval=None, X_ref_eval=None, X_q_eval=None,
                                  prior=None, prior_samples=None, prior_weights=None,
                                  policy=ColdNearmissDampingPolicy()) -> CrossTermResult:
    """C_dq is (X_ref - X_q).T @ X_q. Gram-only scores omit the common residual constant."""
    w = _matrix(W, "weight")
    k = w.shape[1]
    c = _matrix(C_dq, "cross moment", (k, k))
    _require(math.isfinite(max_rel_delta) and max_rel_delta > 0, "invalid trust region")
    _require((H_eval is None) == (C_eval is None) and (X_ref_eval is None) == (X_q_eval is None)
             and (H_eval is None or X_q_eval is None), "ambiguous or incomplete evaluation")
    if H_eval is not None:
        h_eval = _gram(H_eval, k, "evaluation")
        c_eval = _matrix(C_eval, "evaluation cross moment", (k, k))
    if X_q_eval is not None:
        q = _matrix(X_q_eval, "evaluation inputs")
        _require(q.shape[1] == k, "evaluation width")
        ref = _matrix(X_ref_eval, "reference inputs", q.shape)
    f = factor_damped_gram(H_qq, n_observed=n_observed, k=k, prior=prior, prior_samples=prior_samples,
                           prior_weights=prior_weights, policy=policy, is_moe_expert=is_moe_expert)
    audit = Damping(**{key: getattr(f, key) for key in Damping.__annotations__})
    if not H_qq.diagonal().any() or not n_observed and not f.used_prior:
        reason = "unobserved" if not n_observed else "zero_energy"
        return CrossTermResult(W, False, reason, 0., None, None, audit)
    delta = w @ torch.cholesky_solve(c.T, f.L).T
    _require(delta.isfinite().all(), "nonfinite compensation")
    norm = float(w.norm())
    rel = float(delta.norm()) / norm if norm else 0.
    if rel > max_rel_delta:
        delta.mul_(max_rel_delta / rel)
    candidate = (w + delta).to(W.dtype)
    _require(candidate.isfinite().all(), "nonfinite candidate")
    d = candidate.double() - w
    # Round toward the original weight if the storage cast crossed the trust boundary.
    if float(d.norm()) > max_rel_delta * norm:
        candidate = torch.where(d.abs() > delta.abs(), torch.nextafter(candidate, W), candidate)
        d = candidate.double() - w
    rel = float(d.norm()) / norm if norm else 0.
    before = after = None
    if H_eval is not None:
        before = 0.
        after = float(((d @ h_eval - 2 * (w @ c_eval)) * d).sum())
    if X_q_eval is not None:
        residual = (ref - q) @ w.T
        before = float(residual.square().sum())
        after = float((residual - q @ d.T).square().sum())
    if before is not None:
        _require(math.isfinite(before) and math.isfinite(after), "nonfinite evaluation")
        if after > before:
            return CrossTermResult(W, False, "heldout_regression", 0., before, after, audit)
    return CrossTermResult(candidate, True, "accepted", rel, before, after, audit)


@dataclass(frozen=True)
class FoldGateConfig:
    gate_mode: str = "heldout"
    min_rel_improvement: float = 1e-4
    max_row_loss_ratio: float = 1.5
    min_fold_gate_sigma: float = .30

    def __post_init__(self):
        _require(self.gate_mode in ("heldout", "damped_only") and 0 <= self.min_rel_improvement < 1
                 and 1 <= self.max_row_loss_ratio < math.inf and 0 < self.min_fold_gate_sigma < math.inf,
                 "invalid fold gate")


@dataclass(frozen=True)
class Stage1bFoldDecision:
    accepted: bool
    reason: str
    su: Tensor
    sv: Tensor
    raw_fit_loss: float
    fold_fit_loss: float | None
    raw_eval_loss: float
    fold_eval_loss: float | None
    row_regressions: int
    sigma_final: float


@torch.no_grad()
def select_stage1b_fold(weight, c_kn, su, sv, H_fit, *, n_observed, is_moe_expert: bool = True, H_eval=None, h_out=None,
                        prior=None, prior_weights=None, prior_samples=None, policy=ColdNearmissDampingPolicy(),
                        config=FoldGateConfig(), fold_fn=project_scales) -> Stage1bFoldDecision:
    """Fit on the damped Gram. Score the actual stored FP16 words on independent rows."""
    w = _matrix(weight, "weight")
    n, k = w.shape
    _require(c_kn.shape == (k, n) and c_kn.isfinite().all(), "invalid codewords")
    h = w.new_ones(n) if h_out is None else h_out.double()
    _require(su.shape == (k,) and sv.shape == h.shape == (n,) and su.isfinite().all() and sv.isfinite().all()
             and h.isfinite().all() and (h >= 0).all(), "invalid scales or output Fisher")
    heldout = config.gate_mode == "heldout"
    _require(not heldout or H_eval is not None, "heldout gate needs H_eval")
    floor = config.min_fold_gate_sigma if not heldout and n_observed < 16 * k else 0.
    f = factor_damped_gram(H_fit, k=k, n_observed=n_observed, prior=prior, prior_weights=prior_weights,
                           prior_samples=prior_samples, policy=policy, min_sigma=floor, is_moe_expert=is_moe_expert)
    fit = f.H_damped
    evaluation = _matrix(H_eval, "heldout", (k, k)) if heldout else fit
    if heldout and evaluation.trace() > 0:
        evaluation = _gram(evaluation, k, "heldout")

    def render(u, v):
        return (c_kn.float() * u.float()[:, None] * v.float()).T

    def scores(rendered):
        err = rendered.double() - w
        rows = ((err @ evaluation) * err).sum(1)
        fit_rows = ((err @ fit) * err).sum(1) if heldout else rows
        _require(rows.isfinite().all() and fit_rows.isfinite().all(), "nonfinite fold loss")
        return float(.5 * (fit_rows @ h)), float(.5 * (rows @ h)), rows

    raw = render(su, sv)
    raw_fit, raw_eval, rows = scores(raw)

    def reject(reason):
        return Stage1bFoldDecision(False, reason, su, sv, raw_fit, None, raw_eval, None, 0, f.sigma_final)

    if heldout and evaluation.trace() <= 0:
        return reject("zero_heldout_energy")
    if not heldout and not f.used_prior and float(H_fit.trace()) <= 0:
        return reject("zero_fit_energy")
    fold = fold_fn(weight, raw, fit, h)
    for scale, original in ((fold.in_scale, su), (fold.out_scale, sv)):
        if scale.shape != original.shape or not (scale.isfinite() & (scale > 0)).all():
            return reject("unsafe_scales")
    try:
        u, v, dtype = stored_fold(su, sv, fold)
    except ValueError:
        return reject("unsafe_scales")
    if dtype != "fp16":
        return reject("unsafe_scales")
    fold_fit, fold_eval, new_rows = scores(render(u, v))
    active = h > 0
    row_tol = 1e-12 * max(float(rows[active].mean()), 1e-12) if active.any() else 0.
    regressions = int((new_rows[active] > (config.max_row_loss_ratio * rows[active]).clamp_min(row_tol)).sum())
    reason = ("fit_regression" if fold_fit > raw_fit else
              "insufficient_improvement" if fold_eval >= raw_eval * (1 - config.min_rel_improvement) else
              "row_collapse" if regressions else "accepted")
    accepted = reason == "accepted"
    return Stage1bFoldDecision(accepted, reason, u if accepted else su, v if accepted else sv,
                               raw_fit, fold_fit, raw_eval, fold_eval, regressions, f.sigma_final)


def build_a8_in_loop_linear(leaf_name, c_kn, su, sv, act_mode="fp8_e4m3", bias=None):
    """Use the stored scales verbatim during sequential propagation."""
    return A8UrtqLinear(c_kn, su, sv, act_mode, bias, leaf_name=leaf_name, fp16_ste=False).requires_grad_(False)
