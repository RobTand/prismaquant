"""Exact tiered per-expert rate allocation for routed MoE stacks sharing a rank budget.

The integer-slot DP spends exactly ``experts * target_q256`` per owner (or builds the full exact slot table
for joint dense+routed optimization). One rung covers the gate, up and down projections of an expert. A cell
that the row-collapse guard refused is never a choice.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import sys

import numpy as np

from .contract_checks import Contract

DEFAULT_TIER_RUNGS = (512, 640, 768)
DEFAULT_MIN_RUNG_Q256 = 512
DEFAULT_ROUTING_PRIOR_BETA = 0.15
ROUTING_PRIOR_SCHEMA = "prismaquant.pqx_routing_prior.v2"
ROUTING_PRIOR_SOURCE = "buhlmann_straub_rate_shape"
ROUTING_EVIDENCE_SCHEMA = "prismaquant.pqx_routing_evidence.v2"
ROUTING_EVIDENCE_KIND = "contributing_row_probe"


check = Contract(ValueError)


def _tier_slots(tier_rungs):
    check.require(isinstance(tier_rungs, tuple) and len(tier_rungs) >= 2
             and all(type(q) is int and q > 0 for q in tier_rungs)
             and all(a < b for a, b in zip(tier_rungs, tier_rungs[1:])),
             "tier_rungs must be at least two strictly increasing positive integers")
    step = math.gcd(*(q - tier_rungs[0] for q in tier_rungs[1:]))
    return step, tuple((q - tier_rungs[0]) // step for q in tier_rungs)


@dataclass(frozen=True)
class TieredDPConfig:
    tier_rungs: tuple[int, ...] = DEFAULT_TIER_RUNGS
    min_rung_q256: int = DEFAULT_MIN_RUNG_Q256

    def __post_init__(self):
        _tier_slots(self.tier_rungs)
        check.require(type(self.min_rung_q256) is int and self.min_rung_q256 > 0, "min_rung_q256 must be a positive integer")
        check.require(self.tier_rungs[0] >= self.min_rung_q256,
                 f"tier rung R{self.tier_rungs[0]} is below the min_rung_q256 floor R{self.min_rung_q256}")


@dataclass(frozen=True)
class BuhlmannStraubMoments:
    """Closed-form Bühlmann–Straub Empirical-Bayes moments derived from multi-span stack evidence."""
    experts: int
    active_experts: int
    zero_exposure_experts: int
    spans: int
    df_w: int
    total_exposure: float
    mode: str
    k: float | None
    w: float
    t: float


def _numeric_array(values, ndim, name, *, strictly_positive=False):
    try:
        cells = np.asarray(values, dtype=object)
        value = np.asarray(values)
    except ValueError as error:
        raise ValueError(f"{name} must be a rectangular numeric array") from error
    check.require(not any(isinstance(x, (bool, np.bool_)) for x in cells.flat), f"{name} must not hold booleans")
    check.require(value.ndim == ndim and value.size and value.dtype.kind in "iuf" and np.isfinite(value).all()
                  and ((value > 0).all() if strictly_positive else (value >= 0).all()),
                  f"{name} must hold finite {'positive' if strictly_positive else 'non-negative'} numbers")
    return value.astype(np.float64)


def _moments_from_exact_fractions(
    v_f, b_f, experts: int, e_act: int, n_spans: int, df_w: int,
) -> BuhlmannStraubMoments:
    """Compute exact rational Bühlmann–Straub moments from weighted span totals ``b_f`` and exposures ``v_f``."""
    v_e_f = [sum((v_f[r][e] for r in range(n_spans)), Fraction(0)) for e in range(experts)]
    b_e_f = [sum((b_f[r][e] for r in range(n_spans)), Fraction(0)) for e in range(experts)]
    total_v_f = sum(v_e_f, Fraction(0))
    total_b_f = sum(b_e_f, Fraction(0))
    m_f = total_b_f / total_v_f
    s_e_f = [b_e_f[e] / v_e_f[e] if v_e_f[e] > 0 else Fraction(0) for e in range(experts)]

    ss_w_f = Fraction(0)
    for r in range(n_spans):
        for e in range(experts):
            if v_f[r][e] > 0:
                diff = b_f[r][e] / v_f[r][e] - s_e_f[e]
                ss_w_f += v_f[r][e] * diff * diff
    within_f = ss_w_f / df_w
    q_b_f = sum((v_e_f[e] * (s_e_f[e] - m_f) ** 2 for e in range(experts) if v_e_f[e] > 0), Fraction(0))
    c_f = total_v_f - sum((ve * ve for ve in v_e_f), Fraction(0)) / total_v_f
    between_f = (q_b_f - (e_act - 1) * within_f) / c_f

    try:
        total_v = float(total_v_f)
        w_raw = float(within_f)
        t_raw = float(between_f)
    except OverflowError as error:
        raise ValueError("Bühlmann-Straub variance overflows float64") from error
    check.require(math.isfinite(total_v) and math.isfinite(w_raw) and math.isfinite(t_raw),
                  "Bühlmann-Straub variance overflows float64")

    if between_f <= 0:
        mode, k = "full_pool", None
    else:
        try:
            k_val = float(within_f / between_f)
        except OverflowError:
            k_val = math.inf
        if math.isfinite(k_val) and k_val >= 0.0:
            mode, k = "eb", k_val
        else:
            mode, k = "full_pool", None

    return BuhlmannStraubMoments(
        experts=experts, active_experts=e_act, zero_exposure_experts=experts - e_act,
        spans=n_spans, df_w=df_w, total_exposure=total_v, mode=mode, k=k, w=w_raw, t=t_raw,
    )


def _exact_fraction(x) -> Fraction:
    return Fraction(x.item() if isinstance(x, np.generic) else x)


def _exact_rate_shape_moments(
    cell_span_exposure, cell_span_b2, span_weights,
    n_cells: int, experts: int, e_act: int, n_spans: int, df_w: int,
) -> BuhlmannStraubMoments:
    """Recompute rate-shape normalization ``P_c``, ``Y_{se}``, ``v_bar_{se}`` and moments from original rational inputs."""
    w_f = [_exact_fraction(span_weights[r]) for r in range(n_spans)]
    total_w_f = sum(w_f)
    a_f = [wf / total_w_f for wf in w_f]
    v_cse = [
        [[_exact_fraction(cell_span_exposure[c][r][e]) for e in range(experts)] for r in range(n_spans)]
        for c in range(n_cells)
    ]
    b_cse = [
        [[_exact_fraction(cell_span_b2[c][r][e]) for e in range(experts)] for r in range(n_spans)]
        for c in range(n_cells)
    ]
    p_f = []
    for c in range(n_cells):
        num = sum((a_f[r] * b_cse[c][r][e] for r in range(n_spans) for e in range(experts)), Fraction(0))
        den = sum((v_cse[c][r][e] for r in range(n_spans) for e in range(experts)), Fraction(0))
        check.require(den > 0 and num > 0, f"cell {c}: non-positive exact exposure or pooled B2")
        p_f.append(num / den)
    v_f = [[sum((v_cse[c][r][e] for c in range(n_cells)), Fraction(0)) / n_cells for e in range(experts)] for r in range(n_spans)]
    b_f = [
        [a_f[r] * sum((b_cse[c][r][e] / p_f[c] for c in range(n_cells)), Fraction(0)) / n_cells for e in range(experts)]
        for r in range(n_spans)
    ]
    return _moments_from_exact_fractions(v_f, b_f, experts, e_act, n_spans, df_w)


def _buhlmann_straub_moments_impl(
    raw_v: np.ndarray, raw_b2: np.ndarray, weights: np.ndarray, exposure_divisor: int, exact_fallback,
) -> BuhlmannStraubMoments:
    v = raw_v / float(exposure_divisor) if exposure_divisor != 1 else raw_v
    n_spans, experts = v.shape
    check.require(raw_b2.shape == v.shape and weights.shape == (n_spans,),
                  "span_exposure, span_b2 and span_weights shapes disagree")
    check.require(n_spans >= 2, f"Bühlmann-Straub requires at least 2 spans (got {n_spans})")
    check.require(experts >= 2, f"Bühlmann-Straub requires at least 2 experts (got {experts})")
    check.require(not np.any((v == 0.0) & (raw_b2 > 0.0)), "zero-exposure span cell has nonzero B2")

    total_w = float(weights.sum())
    b = (weights[:, None] / total_w) * raw_b2
    v_e = v.sum(axis=0)
    total_v = float(v_e.sum())
    pos = v > 0.0
    act = v_e > 0.0
    e_act = int(act.sum())
    df_w = int(pos.sum()) - e_act
    check.require(math.isfinite(total_v) and total_v > 0.0 and e_act >= 2,
                  f"Bühlmann-Straub requires at least 2 active experts (got {e_act})")
    check.require(df_w > 0, f"Bühlmann-Straub requires positive within-expert degrees of freedom (got {df_w})")

    v_scale = float(v[pos].max())
    v_n = v / v_scale
    v_e_n = v_n.sum(axis=0)
    total_v_n = float(v_e_n.sum())

    # Exact cancellation-free form of N - sum(v_e^2) / N on normalized exposures to avoid v^2 overflow.
    top = int(np.argmax(v_e_n))
    other = np.delete(v_e_n, top)
    rest = float(other.sum())
    c_denom_n = float((2.0 * float(v_e_n[top]) * rest + float(np.sum(other * (rest - other)))) / total_v_n)
    check.require(math.isfinite(c_denom_n) and c_denom_n > 0.0, "between-expert exposure denominator must be positive")

    b_max = float(b[pos].max())
    if b_max == 0.0:
        return BuhlmannStraubMoments(
            experts=experts, active_experts=e_act, zero_exposure_experts=experts - e_act,
            spans=n_spans, df_w=df_w, total_exposure=total_v, mode="full_pool", k=None, w=0.0, t=0.0,
        )

    b_n = b / b_max

    s_n = np.zeros_like(b_n)
    with np.errstate(over="ignore"):
        s_n[pos] = b_n[pos] / v_n[pos]
    s_n_max = float(s_n[pos].max())
    check.require(math.isfinite(s_n_max) and s_n_max > 0.0, "normalized span sensitivity overflows float64")

    s_hat = s_n / s_n_max
    b_e_n = b_n.sum(axis=0)
    total_b_n = float(b_e_n.sum())
    s_e_hat = np.zeros(experts, dtype=np.float64)
    s_e_hat[act] = (b_e_n[act] / v_e_n[act]) / s_n_max
    m_hat = (total_b_n / total_v_n) / s_n_max

    diff_w = np.where(pos, s_hat - s_e_hat[None, :], 0.0)
    w_hat = float(np.sum(v_n * diff_w * diff_w)) / df_w
    q_b_hat = 0.0 if float(s_e_hat[act].min()) == float(s_e_hat[act].max()) else float(
        np.sum(v_e_n[act] * (s_e_hat[act] - m_hat) ** 2)
    )
    t_hat = (q_b_hat - (e_act - 1) * w_hat) / c_denom_n

    scale_q = max(q_b_hat, (e_act - 1) * w_hat, float(np.sum(v_e_n[act] * s_e_hat[act] ** 2)))
    if w_hat <= 1e-12 * scale_q or q_b_hat <= 1e-12 * scale_q or abs(t_hat * c_denom_n) <= 1e-10 * scale_q:
        return exact_fallback(experts, e_act, n_spans, df_w)

    with np.errstate(over="ignore", under="ignore"):
        s_scale = (b_max / v_scale) * s_n_max
        w_raw = float((w_hat * s_scale) * (v_scale * s_scale))
        t_raw = float((t_hat * s_scale) * s_scale)
    check.require(math.isfinite(w_raw) and math.isfinite(t_raw), "Bühlmann-Straub variance overflows float64")

    if t_hat <= 0.0:
        mode, k = "full_pool", None
    else:
        with np.errstate(over="ignore"):
            k_val = float(v_scale * (w_hat / t_hat))
        if math.isfinite(k_val) and k_val >= 0.0:
            mode, k = "eb", k_val
        else:
            mode, k = "full_pool", None

    return BuhlmannStraubMoments(
        experts=experts, active_experts=e_act, zero_exposure_experts=experts - e_act,
        spans=n_spans, df_w=df_w, total_exposure=total_v, mode=mode, k=k, w=w_raw, t=t_raw,
    )


def buhlmann_straub_rate_shape_moments(
    cell_span_exposure, cell_span_b2, span_weights,
) -> BuhlmannStraubMoments:
    """Closed-form rate-shape Bühlmann–Straub moments across common admitted positive-pool cells ``C``.

    Normalizes each common cell ``c`` by its pooled sensitivity ``P_c = sum_{s, e} a_s B_{c, s, e} / sum_{s, e} v_{c, s, e}``
    into visit-unit span totals ``Y_{s, e} = mean_c(B_{c, s, e} / P_c)`` paired with matching unweighted cell-mean
    exposures ``v_bar_{s, e} = mean_c(v_{c, s, e})``. At near-zero variance or sign-flip cancellation boundaries,
    recomputes ``P_c``, ``Y_{s, e}``, ``v_bar_{s, e}`` and moments from the original raw inputs in exact ``Fraction``
    arithmetic so floating-point normalization roundoff cannot corrupt ``k`` or ``mode``.
    """
    raw_v = _numeric_array(cell_span_exposure, 3, "cell_span_exposure")
    raw_b = _numeric_array(cell_span_b2, 3, "cell_span_b2")
    weights = _numeric_array(span_weights, 1, "span_weights", strictly_positive=True)
    n_cells, n_spans, experts = raw_v.shape
    check.require(raw_b.shape == raw_v.shape and weights.shape == (n_spans,),
                  "cell_span_exposure, cell_span_b2 and span_weights shapes disagree")
    check.require(n_cells >= 1, "rate-shape Bühlmann-Straub requires at least 1 common cell")
    check.require(n_spans >= 2, f"Bühlmann-Straub requires at least 2 spans (got {n_spans})")
    check.require(experts >= 2, f"Bühlmann-Straub requires at least 2 experts (got {experts})")
    check.require(not np.any((raw_v == 0.0) & (raw_b > 0.0)), "zero-exposure span cell has nonzero B2")

    a = weights / float(weights.sum())
    y_se = np.zeros((n_spans, experts), dtype=np.float64)
    for c in range(n_cells):
        v_c_sum = float(raw_v[c].sum())
        check.require(math.isfinite(v_c_sum) and v_c_sum > 0.0, f"cell {c}: zero total exposure")
        b_c_max = float(raw_b[c].max())
        check.require(b_c_max > 0.0, f"cell {c}: non-positive pooled B2 cannot normalize rate shape")
        b_c_norm = raw_b[c] / b_c_max
        p_c_norm = float(np.sum(a[:, None] * b_c_norm)) / v_c_sum
        check.require(math.isfinite(p_c_norm) and p_c_norm > 0.0,
                      f"cell {c}: pooled sensitivity overflows or underflows float64")
        y_se += b_c_norm / p_c_norm
    y_se /= float(n_cells)
    check.require(np.isfinite(y_se).all(), "normalized rate-shape span totals overflow float64")
    v_sum_se = raw_v.sum(axis=0)
    return _buhlmann_straub_moments_impl(
        v_sum_se, y_se, weights, n_cells,
        lambda e_cnt, e_act, s_cnt, df_w: _exact_rate_shape_moments(
            cell_span_exposure, cell_span_b2, span_weights, n_cells, e_cnt, e_act, s_cnt, df_w,
        ),
    )


def apply_buhlmann_straub_prior(
    exposure,
    b2_raw,
    *,
    k: float | None,
    beta: float = DEFAULT_ROUTING_PRIOR_BETA,
    available_mask=None,
):
    """Apply Bühlmann–Straub Empirical-Bayes shrinkage in both terms of the ``beta``-uniform mixture to one cohort.

    For each expert ``e`` with exposure ``v[e]`` (total ``N = sum(v)`` across all ``E`` experts) and format ``j``
    offered by active experts ``A_j = {e : v[e] > 0 and avail[e, j]}``:

        s_pool[j]    = sum_{e in A_j} B[e, j] / sum_{e in A_j} v[e]
        s_eb[e, j]   = s_pool[j]                                   if k is None or (k == 0 and v[e] == 0)
                     = (B[e, j] + k * s_pool[j]) / (v[e] + k)      otherwise
        planned[e,j] = ((1 - beta) * v[e] + beta * N / E) * s_eb[e, j]

    Returns ``(pf, s_pool, s_eb, planned_b2)``. Preserves full-cohort ``N`` and ``E`` across mixed menus while
    pooling each format strictly over active experts that offer it.
    """
    check.require(type(beta) in (int, float) and math.isfinite(beta) and 0.0 <= beta <= 1.0,
                  "routing_prior_beta must lie in [0, 1]")
    check.require(k is None or (type(k) in (int, float) and math.isfinite(k) and k >= 0.0),
                  "Bühlmann-Straub k must be None or a finite non-negative number")
    v = _numeric_array(exposure, 1, "exposure")
    experts = len(v)
    total_v = float(v.sum())
    check.require(experts >= 2 and total_v > 0.0, "exposure needs at least two experts and a positive total")
    b2 = _numeric_array(b2_raw, 2, "b2_raw")
    check.require(b2.shape[0] == experts and b2.shape[1] >= 1, "b2_raw must be experts x formats")
    if available_mask is None:
        avail = np.ones(b2.shape, dtype=bool)
    else:
        try:
            mask_cells = np.asarray(available_mask, dtype=object)
            avail = np.asarray(available_mask)
        except ValueError as error:
            raise ValueError("available_mask must be a rectangular boolean array") from error
        check.require(avail.shape == b2.shape and all(isinstance(x, (bool, np.bool_)) for x in mask_cells.flat),
                      "available_mask must be a boolean array matching b2_raw shape")
        avail = avail.astype(bool)

    active = v > 0.0
    check.require(not np.any((~active)[:, None] & avail & (b2 > 0.0)), "zero-exposure routed expert has nonzero B2")
    pf = v / total_v
    plan_exposure = (1.0 - beta) * v + beta * (total_v / experts)
    expect_pos_exp = active | (beta > 0.0)
    s_pool = np.zeros(b2.shape[1], dtype=np.float64)
    s_eb = np.zeros_like(b2)
    planned = np.zeros_like(b2)

    for j in range(b2.shape[1]):
        avail_j = avail[:, j]
        active_j = active & avail_j
        unseen_j = (~active) & avail_j
        check.require(bool(active_j.any()), f"no active routed expert offers format column {j}")
        v_offer = float(v[active_j].sum())
        numer = float(b2[active_j, j].sum())
        check.require(math.isfinite(numer), f"pooled B2 overflows float64 at column {j}")
        sp = numer / v_offer
        check.require(math.isfinite(sp) and (numer == 0.0 or sp > 0.0),
                      f"pooled sensitivity overflows or underflows float64 at column {j}")
        s_pool[j] = sp
        if sp == 0.0:
            check.require(not bool(unseen_j.any()),
                          f"cannot derive nonzero routing prior at column {j} when all active siblings have zero B2")
            continue
        if k is None:
            s_eb[avail_j, j] = sp
        else:
            s_eb[active_j, j] = (b2[active_j, j] + k * sp) / (v[active_j] + k)
            s_eb[unseen_j, j] = sp
        planned[avail_j, j] = plan_exposure[avail_j] * s_eb[avail_j, j]
        expect_pos_s = np.ones(experts, dtype=bool) if (k is None or k > 0.0) else ((~active) | (b2[:, j] > 0.0))
        expect_pos_planned = avail_j & expect_pos_exp & expect_pos_s
        check.require(not np.any(expect_pos_planned & (planned[:, j] == 0.0)),
                      f"planned routing prior B2 underflows float64 at column {j}")

    check.require(np.isfinite(s_eb).all() and np.isfinite(planned).all(), "planned routing prior B2 overflows float64")
    return pf, s_pool, s_eb, planned


def apply_buhlmann_straub_rate_shape_prior(
    proj_exposure,
    cell_b2_raw,
    cell_proj_index,
    common_cell_indices,
    *,
    k: float | None,
    beta: float = DEFAULT_ROUTING_PRIOR_BETA,
    available_mask=None,
):
    """Apply the 2-level rate-shape Bühlmann–Straub Empirical-Bayes prior across all cells of one MoE stack.

    1. Fit one shared scalar expert sensitivity ``theta[e]`` over common admitted positive-pool cells ``C`` by passing
       visit-unit totals ``Y[e] = mean_{c in C}(B[c, e] / P_c)`` and matching exposures ``v_bar[e] = mean_{c in C}(v[p(c), e])``
       into ``apply_buhlmann_straub_prior(..., k=k, beta=beta)`` (pooled sensitivity ``= 1``; unseen experts ``theta[e] = 1``).
    2. Reconstruct each cell's guard-escape-unbiased rate shape over active offering experts ``A_c``:
           s_pool[c]      = sum_{e in A_c} B[c, e] / sum_{e in A_c} (v[p(c), e] * theta[e])
           planned[c, e]  = ((1 - beta) * v[p(c), e] + beta * N_{p(c)} / E) * theta[e] * s_pool[c]

    Returns ``(theta, s_pool, planned)``. Preserves individual ``available_mask`` entries and never clips non-monotone steps.
    """
    check.require(type(beta) in (int, float) and math.isfinite(beta) and 0.0 <= beta <= 1.0,
                  "routing_prior_beta must lie in [0, 1]")
    check.require(k is None or (type(k) in (int, float) and math.isfinite(k) and k >= 0.0),
                  "Bühlmann-Straub k must be None or a finite non-negative number")
    v_pe = _numeric_array(proj_exposure, 2, "proj_exposure")
    n_proj, experts = v_pe.shape
    check.require(n_proj >= 1 and experts >= 2, "proj_exposure needs at least 1 projection and 2 experts")
    b2 = _numeric_array(cell_b2_raw, 2, "cell_b2_raw")
    n_cells, b2_experts = b2.shape
    check.require(n_cells >= 1 and b2_experts == experts, "cell_b2_raw must be cells x experts")
    check.require(isinstance(cell_proj_index, (list, tuple)) and len(cell_proj_index) == n_cells
                  and all(type(p) is int and 0 <= p < n_proj for p in cell_proj_index),
                  "cell_proj_index must hold one valid projection index per cell")
    check.require(isinstance(common_cell_indices, (list, tuple)) and bool(common_cell_indices)
                  and all(type(c) is int and 0 <= c < n_cells for c in common_cell_indices)
                  and len(set(common_cell_indices)) == len(common_cell_indices),
                  "common_cell_indices must be non-empty unique cell indices")
    if available_mask is None:
        avail = np.ones(b2.shape, dtype=bool)
    else:
        try:
            mask_cells = np.asarray(available_mask, dtype=object)
            avail = np.asarray(available_mask)
        except ValueError as error:
            raise ValueError("available_mask must be a rectangular boolean array") from error
        check.require(avail.shape == b2.shape and all(isinstance(x, (bool, np.bool_)) for x in mask_cells.flat),
                      "available_mask must be a boolean array matching cell_b2_raw shape")
        avail = avail.astype(bool)

    for c in range(n_cells):
        p = cell_proj_index[c]
        active_p = v_pe[p] > 0.0
        check.require(not np.any((~active_p) & avail[c] & (b2[c] > 0.0)),
                      f"zero-exposure routed expert has nonzero B2 at cell {c}")
        check.require(bool((active_p & avail[c]).any()), f"no active routed expert offers cell {c}")

    y_e = np.zeros(experts, dtype=np.float64)
    v_bar_e = np.zeros(experts, dtype=np.float64)
    common_pos_b2 = np.zeros(experts, dtype=bool)
    for c in common_cell_indices:
        p = cell_proj_index[c]
        active_p = v_pe[p] > 0.0
        check.require(bool(avail[c, active_p].all()), f"common cell {c} is not admitted by all active experts")
        b_c_max = float(b2[c, active_p].max())
        check.require(b_c_max > 0.0, f"common cell {c} has zero pooled B2")
        b_c_norm = b2[c] / b_c_max
        p_c_norm = float(b_c_norm[active_p].sum()) / float(v_pe[p, active_p].sum())
        check.require(math.isfinite(p_c_norm) and p_c_norm > 0.0,
                      f"common cell {c}: pooled sensitivity overflows or underflows float64")
        y_e += np.where(active_p, b_c_norm / p_c_norm, 0.0)
        v_bar_e += v_pe[p]
        common_pos_b2 |= active_p & (b2[c] > 0.0)
    y_e /= float(len(common_cell_indices))
    v_bar_e /= float(len(common_cell_indices))
    check.require(np.isfinite(y_e).all() and np.isfinite(v_bar_e).all(),
                  "normalized rate-shape totals overflow float64")
    any_active = np.any(v_pe > 0.0, axis=0)
    check.require(bool(np.array_equal(v_bar_e > 0.0, any_active)),
                  "active routed expert has zero exposure on common rate-shape cells")

    _, s_pool_y, s_eb_y, _ = apply_buhlmann_straub_prior(v_bar_e, y_e[:, None], k=k, beta=beta)
    check.require(math.isclose(float(s_pool_y[0]), 1.0, rel_tol=1e-11, abs_tol=1e-11),
                  f"normalized rate-shape pooled sensitivity must equal 1 (got {s_pool_y[0]})")
    theta = s_eb_y[:, 0]
    expect_pos_theta = np.ones(experts, dtype=bool) if (k is None or k > 0.0) else ((~any_active) | common_pos_b2)

    s_pool = np.zeros(n_cells, dtype=np.float64)
    planned = np.zeros_like(b2)
    plan_v_by_proj = [(1.0 - beta) * v_pe[p] + beta * (float(v_pe[p].sum()) / experts) for p in range(n_proj)]
    for c in range(n_cells):
        p = cell_proj_index[c]
        avail_c = avail[c]
        active_c = (v_pe[p] > 0.0) & avail_c
        unseen_c = (v_pe[p] == 0.0) & avail_c
        numer = float(b2[c, active_c].sum())
        check.require(math.isfinite(numer), f"cell {c}: pooled B2 overflows float64")
        if numer == 0.0:
            check.require(not bool(unseen_c.any()),
                          f"cannot derive nonzero routing prior at cell {c} when all active siblings have zero B2")
            continue
        denom = float(np.sum(v_pe[p, active_c] * theta[active_c]))
        check.require(math.isfinite(denom) and denom > 0.0,
                      f"cell {c}: non-positive theta-weighted exposure")
        sp = numer / denom
        check.require(math.isfinite(sp) and sp > 0.0,
                      f"pooled rate shape overflows or underflows float64 at cell {c}")
        s_pool[c] = sp
        planned[c, avail_c] = plan_v_by_proj[p][avail_c] * theta[avail_c] * sp
        expect_pos_planned = avail_c & ((v_pe[p] > 0.0) | (beta > 0.0)) & expect_pos_theta
        check.require(not np.any(expect_pos_planned & (planned[c] == 0.0)),
                      f"planned rate-shape routing prior B2 underflows float64 at cell {c}")

    check.require(np.isfinite(theta).all() and np.isfinite(s_pool).all() and np.isfinite(planned).all(),
                  "planned rate-shape routing prior B2 overflows float64")
    return theta, s_pool, planned


def pooled_objective(spec, *, sparse=False):
    """An explicit zero selects pooled B2. Omission preserves the recorded per-rate estimator."""
    if "flip_mu" not in spec:
        return None
    mu = spec["flip_mu"]
    check.require(type(mu) in (float, int) and 0 <= mu <= sys.float_info.max, "flip_mu must be finite and nonnegative")
    return dict(schema="prismaquant.pqx_pooled_objective.v2", mu=float(mu),
                exposure="unit_visits / stack_unit_visits / stack_count",
                weight_error="(1.145 if R <= 1 else 1.17) * 4^-R" + (" for URTQ1, fitted cost / sensitivity for MXL1" if sparse else ""),
                sensitivity="frozen anchors and panel, URTQ1 normalization" if sparse else "EB of common positive B2 ratios with reference-format k",
                rate_shape=("paired URTQ1 span gains and fitted MXL1 costs" if sparse else
                            "B2 / theta-weighted visits of offering experts, cumulative minimum over admitted rates"),
                loss="dense B2 + pooled routed B2 + mu * sum(exposure * weight_error)")


def rate_distortion(rate):
    """Common URTQ1 distortion curve in relative squared error units."""
    return (1.145 if rate <= 1 else 1.17) * 4.0 ** -rate


def reference_moments(exposure, scores, weights):
    """Use the mean visits and the sum of projection losses at the common reference rate (#6650)."""
    v = np.sum(exposure, axis=0)
    b = [[float(sum(map(Fraction, col))) for col in zip(*rows, strict=True)] for rows in zip(*scores, strict=True)]

    def exact(*counts):
        visits = [[Fraction(int(x), len(exposure)) for x in row] for row in v]
        totals = [[Fraction(w, sum(weights)) * Fraction(x) for x in row] for w, row in zip(weights, b)]
        return _moments_from_exact_fractions(visits, totals, *counts)

    return _buhlmann_straub_moments_impl(v, _numeric_array(b, 2, "reference B2"), np.asarray(weights), len(exposure), exact)


def pooled_rate_prices(exposure, raw_cells, mask_cells, projections, rates, *, k, beta, mu, stacks):
    """Fit in projection, expert, rate order. Keep the arithmetic order of the Wave 1 estimator."""
    v = _numeric_array(exposure, 2, "projection exposure")
    rungs, columns = np.unique(rates, return_inverse=True)
    raw = np.zeros((*v.shape, len(rungs)))
    mask = np.zeros_like(raw, dtype=bool)
    raw[projections, :, columns] = raw_cells
    mask[projections, :, columns] = mask_cells
    visits = v[..., None]
    active = visits > 0
    check.require(np.all((active & mask).any(1) | ~mask.any(1)), "rate without an active offering expert")
    totals = raw.sum(1)
    p, j = np.nonzero((mask | ~active).all(1) & (totals > 0))
    check.require(len(p) and np.isfinite(totals).all(), "need common positive finite B2 to fit a rate shape")
    y = (raw[p, :, j] / totals[p, j, None] * v[p].sum(1, keepdims=True)).mean(0)
    v_bar = v[p].mean(0)
    check.require(np.array_equal(v_bar > 0, active.any(0)[:, 0]), "active expert absent from common rates")
    theta = apply_buhlmann_straub_prior(v_bar, y[:, None], k=k, beta=beta)[2][:, 0]
    denom = (mask * visits * theta[None, :, None]).sum(1)
    check.require(np.isfinite(denom).all() and np.all((totals == 0) | (denom > 0)), "invalid theta-weighted exposure")
    shape = np.divide(totals, denom, out=np.zeros_like(totals), where=denom > 0)
    curve = np.minimum.accumulate(np.where(mask, shape[:, None, :], np.inf), axis=2)
    check.require(not np.any(mask & ~active & (curve == 0)), "cannot derive nonzero routing prior for unseen expert")
    planned = ((1 - beta) * v + beta * v.mean(1, keepdims=True)) * theta
    penalty = mu * (visits / v.sum() / stacks) * np.array([rate_distortion(float(r)) for r in rungs])
    prices = planned[..., None] * np.where(mask, curve, 0) + np.where(mask, penalty, 0)
    check.require(np.isfinite(prices).all(), "pooled objective overflow")
    return shape[projections, columns], prices[projections, :, columns]


def pareto_rungs(losses, available):
    """Keep the first attainable loss and each strict improvement in increasing byte order."""
    keep = available.copy()
    for row, mask in zip(losses, keep, strict=True):
        best = None
        for j in np.flatnonzero(mask):
            if best is None or row[j] < best:
                best = row[j]
            else:
                mask[j] = False
    return keep


def tier_table(cells, experts, tier_rungs, roles):
    """``(losses, available)``, both experts x rungs, from ``(expert, projections, rung, loss)`` cells. A loss of ``None`` is a
    guard escape. Each expert states each of ``roles`` once at every rung. A missing, repeated or nonfinite cell is refused. The losses
    are exact fractions."""
    seen, column = {}, {q: k for k, q in enumerate(tier_rungs)}
    losses, available = np.full((experts, len(column)), Fraction(0), dtype=object), np.ones((experts, len(column)), dtype=bool)
    for expert, projections, rung, loss in cells:
        where = f"expert {expert} {'/'.join(projections)} R{rung}"
        check.require(type(expert) is int and 0 <= expert < experts and rung in column and set(projections) <= set(roles),
                      f"{where}: unknown tier cell")
        check.require(loss is None or not isinstance(loss, bool) and math.isfinite(loss) and loss >= 0, f"{where}: nonfinite or negative loss")
        for p in projections:
            check.require((expert, p, rung) not in seen, f"{where}: duplicate tier cell")
            seen[expert, p, rung] = True
        if loss is None:
            available[expert, column[rung]] = False
        else:
            losses[expert, column[rung]] += Fraction(loss)
    missing = next(((e, p, q) for e in range(experts) for p in roles for q in column if (e, p, q) not in seen), None)
    check.require(roles and experts and missing is None, f"missing tier cell {missing}")
    stuck = np.flatnonzero(~available.any(1))
    check.require(not stuck.size, f"experts {stuck[:5].tolist()} have no admitted tier rung")
    losses[~available] = Fraction(0)
    return losses, available


#: Bits of one int64 limb of an exact objective. The sum of two limbs and a carry stays below 2**63.
_LIMB_BITS = 62


def _objective_limbs_scaled(objective):
    """``(exact fractions, scale, unit, int64 limbs [experts, rungs, n])``, low limb first. All cells share one integer
    scale, and ``n`` limbs hold the largest possible sum over the experts, so no addition or comparison rounds or overflows."""
    exact = [[Fraction(v) for v in row] for row in objective]
    scale = math.lcm(*{v.denominator for row in exact for v in row})
    whole = [[v.numerator * (scale // v.denominator) for v in row] for row in exact]
    unit = math.gcd(*(v for row in whole for v in row)) or 1
    n = (len(whole) * max(map(max, whole)) // unit).bit_length() // _LIMB_BITS + 1
    mask = (1 << _LIMB_BITS) - 1
    return exact, scale, unit, np.array([[[v // unit >> _LIMB_BITS * i & mask for i in range(n)] for v in row] for row in whole], dtype=np.int64)


def _objective_limbs(objective):
    exact, _, _, limbs = _objective_limbs_scaled(objective)
    return exact, limbs


def _exact_dp_table(objective, costs, slots, available=None):
    """Run one exact multi-limb forward DP pass up to ``slots``. On equal objective the lower tier index wins."""
    exact, scale, unit, limbs = _objective_limbs_scaled(objective)
    experts, n = len(limbs), limbs.shape[2]
    dp = np.zeros((n, slots + 1), dtype=np.int64)
    reach = np.zeros(slots + 1, dtype=bool)
    reach[0] = True
    back = np.zeros((experts, slots + 1), dtype=np.min_scalar_type(len(costs) - 1))
    for e in range(experts):
        current, live = np.zeros_like(dp), np.zeros(slots + 1, dtype=bool)
        top = min(slots, (e + 1) * max(costs))  # No earlier expert reaches a higher slot.
        for k, c in enumerate(costs):
            if c > top or available is not None and not available[e, k]:
                continue
            here, source = slice(c, top + 1), reach[:top + 1 - c]
            candidate, held = dp[:, :top + 1 - c] + limbs[e, k][:, None], current[:, here]
            for i in range(n - 1):
                candidate[i + 1] += candidate[i] >> _LIMB_BITS
                candidate[i] &= (1 << _LIMB_BITS) - 1
            less = candidate[0] < held[0]
            for i in range(1, n):
                less = (candidate[i] < held[i]) | (candidate[i] == held[i]) & less
            better = source & (~live[here] | less)
            np.copyto(held, candidate, where=better)
            back[e, here][better] = k
            live[here] |= source
        dp, reach = current, live
    return exact, scale, unit, dp, reach, back


def _backtrack_dp(back, exact, costs, total):
    choice, u = [0] * len(exact), total
    for e in range(len(exact) - 1, -1, -1):
        choice[e] = int(back[e, u])
        u -= costs[choice[e]]
    check.require(u == 0, "tiered DP backtrack lost slots")
    return choice, sum(exact[e][k] for e, k in enumerate(choice))


def _limbs_fraction(col, unit, scale):
    val = 0
    for i in range(len(col) - 1, -1, -1):
        val = (val << _LIMB_BITS) + int(col[i])
    return Fraction(val * unit, scale)


def _exact_dp(objective, costs, totals, available=None, *, skip_unreachable=False):
    """``[(choice, exact loss)]`` that spends exactly each slot count of ``totals``, from one forward table. On equal objective the
    lower tier index wins. The comparison is exact. A choice outside ``available`` does not exist."""
    exact, _, _, _, reach, back = _exact_dp_table(objective, costs, max(totals), available)
    out = []
    for total in totals:
        if skip_unreachable and not reach[total]:
            out.append(None)
            continue
        check.require(reach[total], "target is not reachable with these tier rungs")
        out.append(_backtrack_dp(back, exact, costs, total))
    return out


def _target_slots(experts, target_q256, rungs):
    step, costs = _tier_slots(rungs)
    check.require(type(target_q256) is int and rungs[0] <= target_q256 <= rungs[-1]
             and (experts * (target_q256 - rungs[0])) % step == 0,
             f"target R{target_q256} is not an exact slot total of {rungs} over {experts} experts")
    return experts * (target_q256 - rungs[0]) // step, costs


class OwnerTierTables:
    """Reusable exact per-owner routed DP tables supporting both Pareto curve extraction and exact backtracking."""

    def __init__(self, owners, rungs, costs, tables):
        self._owners = owners
        self._rungs = rungs
        self._costs = costs
        self._tables = tables

    def curve(self, owner, u_hi, u_floor=-1):
        """Exact Pareto-undominated ``((u, exact_loss), ...)`` up to ``u_hi``, collapsing ``u <= u_floor`` to its optimum."""
        _, _, scale, unit, dp, reach, _ = self._tables[owner]
        check.require(type(u_hi) is int and 0 <= u_hi < len(reach), f"owner {owner}: u_hi {u_hi} out of DP range")
        out, best_floor, best_loss = [], None, None
        for u in range(u_hi + 1):
            if not reach[u]:
                continue
            loss_f = _limbs_fraction(dp[:, u], unit, scale)
            if u <= u_floor:
                if best_floor is None or loss_f < best_floor[1]:
                    best_floor = (u, loss_f)
            else:
                if best_floor is not None and not out:
                    out.append(best_floor)
                    best_loss = best_floor[1]
                if best_loss is None or loss_f < best_loss:
                    best_loss = loss_f
                    out.append((u, loss_f))
        if best_floor is not None and not out:
            out.append(best_floor)
        return tuple(out)

    def backtrack(self, chosen_u):
        """Reconstruct ``(rung_per_expert, exact_total_loss)`` for one slot total per owner."""
        picks, total = [0] * len(self._owners), Fraction(0)
        for owner, (rows, exact, scale, unit, dp, reach, back) in self._tables.items():
            u = chosen_u[owner]
            check.require(type(u) is int and 0 <= u < len(reach) and reach[u], f"owner {owner}: slot {u} is unreachable")
            choice, loss = _backtrack_dp(back, exact, self._costs, u)
            check.require(loss == _limbs_fraction(dp[:, u], unit, scale), f"owner {owner}: DP loss mismatch at slot {u}")
            total += loss
            for e, k in zip(rows, choice):
                picks[e] = self._rungs[k]
        return tuple(picks), total


def build_owner_tier_tables(losses, available, owners, max_slots_by_owner, config) -> OwnerTierTables:
    """Compute one exact DP table per owner up to ``max_slots_by_owner[owner]`` for joint dense+routed solves."""
    check.require(len(losses) == len(available) == len(owners), "owner tier tables need one owner per expert")
    rungs = config.tier_rungs
    _, costs = _tier_slots(rungs)
    tables = {}
    for owner in sorted(set(owners)):
        rows = [e for e, o in enumerate(owners) if o == owner]
        u_hi = max_slots_by_owner[owner]
        check.require(type(u_hi) is int and u_hi >= 0, f"owner {owner}: max_slots must be a non-negative integer")
        exact, scale, unit, dp, reach, back = _exact_dp_table(losses[rows], costs, u_hi, available[rows])
        tables[owner] = (rows, exact, scale, unit, dp, reach, back)
    return OwnerTierTables(owners, rungs, costs, tables)


def solve_owner_tiers(losses, available, owners, target_rungs, config):
    """``[(rung of each expert, loss)]`` for each target, over experts of many stacks. The experts of one owner share one budget and
    have the target as their mean rate, so each rank holds the same planned share. ``losses`` are final planned prices. Each loss is exact."""
    check.require(len(losses) == len(available) == len(owners) and target_rungs, "owner tiers need one owner for each expert and a target")
    rungs, picks, totals = config.tier_rungs, [[0] * len(owners) for _ in target_rungs], [Fraction(0)] * len(target_rungs)
    for owner in sorted(set(owners)):
        rows = [e for e, o in enumerate(owners) if o == owner]
        slots = [_target_slots(len(rows), t, rungs) for t in target_rungs]
        for i, (choice, loss) in enumerate(_exact_dp(losses[rows], slots[0][1], [n for n, _ in slots], available[rows])):
            totals[i] += loss
            for e, k in zip(rows, choice):
                picks[i][e] = rungs[k]
    return [(tuple(p), loss) for p, loss in zip(picks, totals)]
