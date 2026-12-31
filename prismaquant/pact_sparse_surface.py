"""Fit the Wave 0 rate surface and price acquired expert cells."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Mapping, Sequence

import numpy as np

from .pact_selective_manifest import (
    MXFP4_Q256, PRICE_MODES, PRICE_MODE_FROZEN_RANK1, PRICE_MODE_POST_THETA, _check_nonneg_int,
    _check_nonneg_strictly_increasing_ints, _check_pos_int, _check_positive_strictly_increasing_ints,
    check, native_anchor_rungs,
)
from .pact_routed_tiered_dp import (
    BuhlmannStraubMoments, DEFAULT_ROUTING_PRIOR_BETA, apply_buhlmann_straub_prior, buhlmann_straub_rate_shape_moments,
)

DEFAULT_PANEL_CERTAINTY = 16
DEFAULT_PANEL_RANDOM = 16
DEFAULT_B2_PROBES = 1
DEFAULT_MIN_DEPTH_EB_LAYERS = 4

_VAR_LOG_FLOOR = 1e-5
_DEPTH_EB_RIDGE = 1e-8
_DEPTH_EB_TAU2_FLOOR = 1e-4


def _float_array(values, ndim: int, name: str, *, allow_nan: bool = False) -> np.ndarray:
    try:
        cells = np.asarray(values, dtype=object)
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"sparse PACT: {name} must be a rectangular numeric array") from error
    check.require(not any(isinstance(x, (bool, np.bool_)) for x in cells.flat), f"{name} must not hold booleans")
    check.require(arr.ndim == ndim and arr.size > 0, f"{name} must be a non-empty {ndim}D numeric array")
    if not allow_nan:
        check.require(bool(np.isfinite(arr).all() and (arr >= 0.0).all()), f"{name} must hold finite non-negative numbers")
    return arr


def _bool_array(values, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        cells = np.asarray(values, dtype=object)
        arr = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"sparse PACT: {name} must be a rectangular boolean array") from error
    check.require(arr.shape == shape and all(isinstance(x, (bool, np.bool_)) for x in cells.flat),
                  f"{name} must be a boolean array with shape {shape}")
    return arr.astype(bool)


@dataclass(frozen=True)
class SparsePanelConfig:
    """Configuration for Wave-0 panel selection, depth-EB surface fitting, and executable pricing."""

    anchor_rungs: tuple[int, ...]
    panel_certainty: int = DEFAULT_PANEL_CERTAINTY
    panel_random: int = DEFAULT_PANEL_RANDOM
    seed: int = 0
    routing_prior_beta: float = DEFAULT_ROUTING_PRIOR_BETA
    use_depth_eb: bool = True
    price_mode: str = PRICE_MODE_POST_THETA
    b2_probes: int = DEFAULT_B2_PROBES

    def __post_init__(self) -> None:
        _check_positive_strictly_increasing_ints(self.anchor_rungs, "anchor_rungs", min_len=1)
        _check_nonneg_int(self.panel_certainty, "panel_certainty")
        _check_nonneg_int(self.panel_random, "panel_random")
        check.require(self.panel_certainty + self.panel_random >= 1, "panel_certainty + panel_random must be at least 1")
        check.require(type(self.seed) is int, "seed must be an integer")
        beta = self.routing_prior_beta
        check.require(type(beta) in (int, float) and math.isfinite(beta) and 0.0 < beta < 1.0,
                      "routing_prior_beta must lie in (0, 1)")
        check.require(type(self.use_depth_eb) is bool, "use_depth_eb must be a bool")
        check.require(self.price_mode in PRICE_MODES, f"price_mode must be one of {PRICE_MODES}")
        _check_pos_int(self.b2_probes, "b2_probes")


@dataclass(frozen=True)
class Wave0LayerEvidence:
    """Leak-free Wave-0 observation payload for one routed MoE layer.

    Only cells inside ``observed_mask`` (Wave-0 anchors union stratified panel) are ever read. Unobserved cells
    may hold ``NaN`` so any accidental leakage fails closed immediately.
    """

    layer: int
    projections: tuple[str, ...]
    experts: tuple[int, ...]
    span_weights: tuple[int, ...]
    span_exposure: np.ndarray  # (P, R, E) non-negative finite
    common_anchor_cells: tuple[tuple[str, int], ...]  # frozen C_0: (proj, rung_q256) pairs
    anchor_span_b2: np.ndarray  # (len(C_0), R, E) non-negative finite
    observed_b2: np.ndarray  # (P, E, K) finite non-negative where observed & admitted; NaN permitted elsewhere
    observed_mask: np.ndarray  # (E, K) bool; must match Wave-0 panel mask exactly
    admitted_mask: np.ndarray  # (P, E, K) bool; guard admission on observed cells
    panel_certainty: tuple[int, ...]
    panel_random: tuple[int, ...]
    native_rungs: tuple[int, ...] = ()


@dataclass(frozen=True)
class Wave0Surface:
    """Frozen Wave-0 hierarchical rate surface derived strictly from Wave-0 evidence."""

    layers: tuple[int, ...]
    projections: tuple[str, ...]
    experts_by_layer: dict[int, tuple[int, ...]]
    tier_rungs: tuple[int, ...]
    anchor_rungs: tuple[int, ...]
    routing_prior_beta: float
    depth_eb_degree: int
    k_by_layer: dict[int, float | None]
    moments_by_layer: dict[int, BuhlmannStraubMoments]
    theta_wave0: dict[int, np.ndarray]  # layer -> (E,)
    s_hat: dict[int, np.ndarray]  # layer -> (P, K)
    var_log_s: dict[int, np.ndarray]  # layer -> (P, K)
    s_tilde: dict[int, np.ndarray]  # layer -> (P, K)
    sampled_ok: dict[int, np.ndarray]  # layer -> (P, K) bool
    frozen_planned_by_proj: dict[int, np.ndarray]  # layer -> (P, E, K)
    frozen_planned_b2: dict[int, np.ndarray]  # layer -> (E, K)


def _depth_design_matrix(layers: Sequence[int], degree: int) -> np.ndarray:
    """Centered, unit-scaled polynomial design matrix over sorted layer indices."""
    ls = np.asarray(layers, dtype=np.float64)
    if degree <= 0:
        return np.ones((len(layers), 1), dtype=np.float64)
    lo, hi = float(ls.min()), float(ls.max())
    span = max(hi - lo, 1.0)
    z = 2.0 * (ls - lo) / span - 1.0
    cols = [np.ones_like(z)]
    for d in range(1, degree + 1):
        cols.append(z ** d)
    return np.column_stack(cols)


def _depth_eb_degree(n_observed_layers: int, use_depth_eb: bool) -> int:
    if not use_depth_eb or n_observed_layers < 2:
        return -1
    if n_observed_layers >= DEFAULT_MIN_DEPTH_EB_LAYERS:
        return 2
    if n_observed_layers == 3:
        return 1
    return 0


def _nearest_anchor_index(rung_q256: int, anchor_indices: Sequence[int], tier_rungs: Sequence[int]) -> int:
    return min(anchor_indices, key=lambda ai: (abs(tier_rungs[ai] - rung_q256), tier_rungs[ai]))


def _depth_predictions(design, observed, target, variance):
    """Fit ridge WLS with exact binary fractions. Round only the predictions that enter the price."""
    exact = np.frompyfunc(Fraction, 1, 1)
    x = exact(design)
    rows = x[observed]
    # Each layer contributes w x [x, y] to the augmented normal equations. Subtract it once per fold.
    weighted = rows * exact(1.0 / variance)[:, None]
    terms = weighted[:, :, None] * np.column_stack((rows, exact(target)))[:, None, :]
    system = terms.sum(axis=0)
    system[np.diag_indices(len(system))] += Fraction(_DEPTH_EB_RIDGE)

    def solve(a):
        # The ridge keeps all pivots positive, even with one remaining layer.
        for i, row in enumerate(a):
            row /= row[i]
            for j, other in enumerate(a):
                if i != j:
                    other -= row * other[i]
        return a[:, -1]

    loo = [row @ solve(system - term) for row, term in zip(rows, terms, strict=True)]
    return np.asarray(loo, dtype=float), np.asarray(x @ solve(system), dtype=float)


def fit_wave0_surface(
    layer_evidences: Sequence[Wave0LayerEvidence],
    tier_rungs: Sequence[int],
    config: SparsePanelConfig,
) -> Wave0Surface:
    """Fit the frozen Wave-0 hierarchical rate surface strictly from Wave-0 observations.

    1. Validates that each layer's ``observed_mask`` matches its exact Wave-0 ``(anchors U panel)`` cells so no
       Wave-1 or unobserved ground-truth B2 can ever leak into population parameters ``(s_tilde, k_L, theta_wave0)``.
    2. Fits exact span-level Bühlmann–Straub moments ``k_L`` and expert scalar ``theta_wave0`` strictly over the
       frozen common anchor set ``C_0`` using ``pact_routed_tiered_dp``.
    3. Estimates guard-unbiased Horvitz–Thompson ratio rate shapes ``s_hat[L, p, r] = T_y / T_x`` and exact
       finite-population random-stratum variance ``var_log_s[L, p, r]``.
    4. Applies leave-one-layer-out cross-fitted depth Empirical Bayes shrinkage across layers (quadratic for
       ``>= 4`` layers, linear for ``3``, constant for ``2``).
    """
    rungs = _check_positive_strictly_increasing_ints(tier_rungs, "tier_rungs", min_len=2)
    check.require(
        set(config.anchor_rungs) <= set(rungs),
        f"anchor_rungs {config.anchor_rungs} must be a subset of tier_rungs {rungs}",
    )
    check.require(bool(layer_evidences), "layer_evidences must be non-empty")

    by_layer: dict[int, Wave0LayerEvidence] = {}
    for ev in layer_evidences:
        check.require(isinstance(ev, Wave0LayerEvidence), "layer_evidences must hold Wave0LayerEvidence records")
        _check_nonneg_int(ev.layer, "layer")
        check.require(ev.layer not in by_layer, f"duplicate layer {ev.layer} in layer_evidences")
        by_layer[ev.layer] = ev

    layers = tuple(sorted(by_layer))
    first = by_layer[layers[0]]
    projections = tuple(first.projections)
    check.require(
        bool(projections) and all(isinstance(p, str) and bool(p) for p in projections)
        and len(set(projections)) == len(projections),
        "projections must be non-empty unique strings",
    )
    n_proj = len(projections)
    n_rungs = len(rungs)
    proj_idx = {p: i for i, p in enumerate(projections)}
    rung_idx = {q: i for i, q in enumerate(rungs)}
    anchor_set = set(config.anchor_rungs)
    native = first.native_rungs
    check.require(native in ((), (MXFP4_Q256,)) and set(native) <= anchor_set, "invalid native MXFP4 anchor")
    anchor_indices = tuple(rung_idx[q] for q in config.anchor_rungs if q not in native)
    check.require(anchor_indices, "rate-shape fitting needs a positive-loss anchor")

    experts_by_layer: dict[int, tuple[int, ...]] = {}
    k_by_layer: dict[int, float | None] = {}
    moments_by_layer: dict[int, BuhlmannStraubMoments] = {}
    theta_wave0: dict[int, np.ndarray] = {}
    s_hat_by_layer: dict[int, np.ndarray] = {}
    var_log_by_layer: dict[int, np.ndarray] = {}
    sampled_ok_by_layer: dict[int, np.ndarray] = {}
    exact_census_by_layer: dict[int, bool] = {}
    v_pe_by_layer: dict[int, np.ndarray] = {}

    for layer in layers:
        ev = by_layer[layer]
        check.require(tuple(ev.projections) == projections, f"layer {layer}: projections differ from layer {layers[0]}")
        experts = _check_nonneg_strictly_increasing_ints(ev.experts, f"layer {layer} experts", min_len=2)
        n_experts = len(experts)
        e_pos = {e: i for i, e in enumerate(experts)}
        experts_by_layer[layer] = experts

        # Validate panel membership and exact Wave-0 observation mask (leak-freedom fence).
        cert_set = set(ev.panel_certainty)
        rand_set = set(ev.panel_random)
        check.require(
            len(cert_set) == len(ev.panel_certainty)
            and len(rand_set) == len(ev.panel_random)
            and cert_set.isdisjoint(rand_set)
            and (cert_set | rand_set) <= set(experts)
            and bool(cert_set | rand_set),
            f"layer {layer}: invalid or overlapping Wave-0 panel_certainty / panel_random",
        )
        expected_obs = np.zeros((n_experts, n_rungs), dtype=bool)
        check.require(ev.native_rungs == native, "native anchors differ across layers")
        for q in config.anchor_rungs:
            expected_obs[:, rung_idx[q]] = True
        for e in cert_set | rand_set:
            expected_obs[e_pos[e], :] = True
        obs_mask = _bool_array(ev.observed_mask, (n_experts, n_rungs), f"layer {layer} observed_mask")
        check.require(
            bool(np.array_equal(obs_mask, expected_obs)),
            f"layer {layer}: observed_mask does not match exact Wave-0 (anchors U panel) mask",
        )
        adm_mask = _bool_array(ev.admitted_mask, (n_proj, n_experts, n_rungs), f"layer {layer} admitted_mask")
        check.require(
            not bool(np.any(adm_mask & (~obs_mask)[None, :, :])),
            f"layer {layer}: admitted_mask cannot be True on unobserved cells",
        )
        obs_b2 = _float_array(ev.observed_b2, 3, f"layer {layer} observed_b2", allow_nan=True)
        check.require(obs_b2.shape == (n_proj, n_experts, n_rungs), f"layer {layer}: observed_b2 shape mismatch")
        # Validate observed admitted cells are finite non-negative; never touch unobserved entries!
        if bool(adm_mask.any()):
            vals_adm = obs_b2[adm_mask]
            check.require(
                bool(np.isfinite(vals_adm).all() and (vals_adm >= 0.0).all()),
                f"layer {layer}: observed admitted B2 holds non-finite or negative value",
            )

        # Validate span weights, exposure, and frozen C_0 anchor span B2.
        check.require(
            isinstance(ev.span_weights, (tuple, list))
            and len(ev.span_weights) >= 2
            and all(type(w) is int and w > 0 for w in ev.span_weights),
            f"layer {layer}: span_weights must be at least 2 positive integers",
        )
        n_spans = len(ev.span_weights)
        span_exp = _float_array(ev.span_exposure, 3, f"layer {layer} span_exposure")
        check.require(span_exp.shape == (n_proj, n_spans, n_experts), f"layer {layer}: span_exposure shape mismatch")
        v_pe = span_exp.sum(axis=1)  # (P, E)
        v_pe_by_layer[layer] = v_pe

        check.require(
            isinstance(ev.common_anchor_cells, (tuple, list))
            and bool(ev.common_anchor_cells)
            and len(set(ev.common_anchor_cells)) == len(ev.common_anchor_cells),
            f"layer {layer}: common_anchor_cells C_0 must be non-empty unique (proj, rung) pairs",
        )
        for cp, cq in ev.common_anchor_cells:
            check.require(cp in proj_idx and cq in anchor_set, f"layer {layer}: C_0 cell {(cp, cq)!r} outside anchors")
        anchor_span_b2 = _float_array(ev.anchor_span_b2, 3, f"layer {layer} anchor_span_b2")
        check.require(
            anchor_span_b2.shape == (len(ev.common_anchor_cells), n_spans, n_experts),
            f"layer {layer}: anchor_span_b2 shape mismatch",
        )

        # Reconcile C_0 span_b2 against observed_b2 and enforce zero-exposure -> zero B2.
        total_w = sum(ev.span_weights)
        w_fracs = [Fraction(w, total_w) for w in ev.span_weights]
        c_span_exp = []
        y_e = np.zeros(n_experts, dtype=np.float64)
        v_bar_e = np.zeros(n_experts, dtype=np.float64)
        for ci, (cp, cq) in enumerate(ev.common_anchor_cells):
            pi, ri = proj_idx[cp], rung_idx[cq]
            v_p = v_pe[pi]
            act = v_p > 0.0
            check.require(bool(act.any()), f"layer {layer}.{cp}: no active expert")
            check.require(
                bool(adm_mask[pi, act, ri].all()),
                f"layer {layer}.{cp}/R{cq}: common anchor cell is not admitted by all active experts",
            )
            check.require(
                not bool(np.any((span_exp[pi] == 0.0) & (anchor_span_b2[ci] > 0.0))),
                f"layer {layer}.{cp}/R{cq}: zero-exposure span cell has nonzero B2",
            )
            for ei in range(n_experts):
                if v_p[ei] == 0.0:
                    check.require(
                        bool((anchor_span_b2[ci, :, ei] == 0.0).all()),
                        f"layer {layer}.{cp}/R{cq} expert {experts[ei]}: zero-exposure anchor span B2 nonzero",
                    )
                    if adm_mask[pi, ei, ri]:
                        check.require(
                            obs_b2[pi, ei, ri] == 0.0,
                            f"layer {layer}.{cp}/R{cq} expert {experts[ei]}: zero-exposure observed B2 nonzero",
                        )
                    continue
                reconciled = float(sum(w_fracs[s] * Fraction(float(anchor_span_b2[ci, s, ei])) for s in range(n_spans)))
                got_b2 = float(obs_b2[pi, ei, ri])
                check.require(
                    math.isclose(reconciled, got_b2, rel_tol=1e-12, abs_tol=1e-15),
                    f"layer {layer}.{cp}/R{cq} expert {experts[ei]}: weighted anchor_span_b2 ({reconciled}) disagrees with observed_b2 ({got_b2})",
                )
            c_span_exp.append(span_exp[pi])
            b_c = np.where(act, obs_b2[pi, :, ri], 0.0)
            b_c_max = float(b_c[act].max())
            check.require(b_c_max > 0.0, f"layer {layer}.{cp}/R{cq}: common anchor cell has zero pooled B2")
            b_c_norm = b_c / b_c_max
            p_c_norm = float(b_c_norm[act].sum()) / float(v_p[act].sum())
            check.require(math.isfinite(p_c_norm) and p_c_norm > 0.0, f"layer {layer}.{cp}/R{cq}: invalid pooled sensitivity")
            y_e += np.where(act, b_c_norm / p_c_norm, 0.0)
            v_bar_e += v_p

        y_e /= float(len(ev.common_anchor_cells))
        v_bar_e /= float(len(ev.common_anchor_cells))
        any_active = np.any(v_pe > 0.0, axis=0)
        check.require(
            bool(np.array_equal(v_bar_e > 0.0, any_active)),
            f"layer {layer}: active expert has zero exposure on common anchor cells",
        )

        # 1. Exact #6631 span-level Bühlmann–Straub moments over frozen C_0 ONLY.
        moments = buhlmann_straub_rate_shape_moments(c_span_exp, anchor_span_b2, ev.span_weights)
        moments_by_layer[layer] = moments
        k_by_layer[layer] = moments.k

        # 2. Shared scalar expert sensitivity theta_wave0[L] via apply_buhlmann_straub_prior.
        _, s_pool_y, s_eb_y, _ = apply_buhlmann_straub_prior(
            v_bar_e, y_e[:, None], k=moments.k, beta=config.routing_prior_beta,
        )
        check.require(
            math.isclose(float(s_pool_y[0]), 1.0, rel_tol=1e-11, abs_tol=1e-11),
            f"layer {layer}: normalized C_0 pooled sensitivity must equal 1 (got {s_pool_y[0]})",
        )
        theta_l = s_eb_y[:, 0]
        theta_wave0[layer] = theta_l

        # Check zero-exposure -> zero B2 on ALL observed admitted cells (not just C_0).
        for pi in range(n_proj):
            zero_e = v_pe[pi] == 0.0
            for ri in range(n_rungs):
                bad_zero = zero_e & adm_mask[pi, :, ri]
                if bool(bad_zero.any()):
                    check.require(
                        bool((obs_b2[pi, bad_zero, ri] == 0.0).all()),
                        f"layer {layer}.{projections[pi]}/R{rungs[ri]}: zero-exposure expert has nonzero observed B2",
                    )

        # 3. Horvitz–Thompson ratio s_hat[L, p, r] = T_y / T_x + linearized log-ratio variance with exact FPC.
        # Population strata are defined strictly over active experts (positive exposure) so unseen experts neither
        # inflate random-stratum weights nor consume panel slots, and every non-certainty active expert has
        # positive inclusion probability.
        active_set = {experts[i] for i in range(n_experts) if bool(any_active[i])}
        check.require(bool(active_set), f"layer {layer}: no active expert with positive exposure")
        # The panel comes from capture. Conditional on the surviving draw count,
        # the random sample remains uniform over the B2-active stratum.
        cert_idx = np.array([e_pos[e] for e in ev.panel_certainty if e in active_set], dtype=np.int64)
        rand_idx = np.array([e_pos[e] for e in ev.panel_random if e in active_set], dtype=np.int64)
        n_active = len(active_set)
        n_rand_pop = n_active - len(cert_idx)
        m_rand = len(rand_idx)
        if n_rand_pop > 0:
            check.require(
                m_rand >= 1,
                f"layer {layer}: {n_rand_pop} non-certainty active experts have zero random draws "
                "(zero inclusion probability)",
            )
        exact_census = (n_rand_pop == m_rand)
        exact_census_by_layer[layer] = exact_census
        w_rand = (float(n_rand_pop) / float(m_rand)) if m_rand > 0 else 0.0

        s_hat = np.zeros((n_proj, n_rungs), dtype=np.float64)
        var_log = np.zeros((n_proj, n_rungs), dtype=np.float64)
        s_ok = np.zeros((n_proj, n_rungs), dtype=bool)

        for pi in range(n_proj):
            v_p = v_pe[pi]
            for ri, q in enumerate(rungs):
                if q in native:
                    check.require(adm_mask[pi, :, ri].all() and (obs_b2[pi, :, ri] == 0).all(),
                                  f"layer {layer}: native anchor must be lossless and complete")
                    s_ok[pi, ri] = True
                    continue
                if q in anchor_set:
                    adm = adm_mask[pi, :, ri] & (v_p > 0.0)
                    check.require(bool(adm.any()), f"layer {layer}.{projections[pi]}/R{q}: no active admitted expert at anchor")
                    t_y = float(obs_b2[pi, adm, ri].sum())
                    t_x = float(np.sum(v_p[adm] * theta_l[adm]))
                    check.require(math.isfinite(t_y) and t_y > 0.0 and math.isfinite(t_x) and t_x > 0.0,
                                  f"layer {layer}.{projections[pi]}/R{q}: non-positive anchor Horvitz-Thompson ratio")
                    s_hat[pi, ri] = t_y / t_x
                    var_log[pi, ri] = 0.0
                    s_ok[pi, ri] = True
                else:
                    if len(cert_idx) > 0:
                        adm_c = adm_mask[pi, cert_idx, ri] & (v_p[cert_idx] > 0.0)
                        n_usable_c = int(adm_c.sum())
                        y_c = np.where(adm_c, obs_b2[pi, cert_idx, ri], 0.0)
                        x_c = np.where(adm_c, v_p[cert_idx] * theta_l[cert_idx], 0.0)
                        t_yc = float(y_c.sum())
                        t_xc = float(x_c.sum())
                    else:
                        n_usable_c = 0
                        t_yc = 0.0
                        t_xc = 0.0

                    if m_rand > 0:
                        adm_r = adm_mask[pi, rand_idx, ri] & (v_p[rand_idx] > 0.0)
                        n_usable_r = int(adm_r.sum())
                        y_r = np.where(adm_r, obs_b2[pi, rand_idx, ri], 0.0)
                        x_r = np.where(adm_r, v_p[rand_idx] * theta_l[rand_idx], 0.0)
                        t_yr = float(y_r.sum())
                        t_xr = float(x_r.sum())
                    else:
                        n_usable_r = 0
                        y_r = np.empty(0, dtype=np.float64)
                        x_r = np.empty(0, dtype=np.float64)
                        t_yr = 0.0
                        t_xr = 0.0

                    t_y = t_yc + w_rand * t_yr
                    t_x = t_xc + w_rand * t_xr
                    if t_x > 0.0 and t_y > 0.0 and math.isfinite(t_y) and math.isfinite(t_x):
                        sh = t_y / t_x
                        s_hat[pi, ri] = sh
                        if exact_census:
                            var_log[pi, ri] = 0.0
                        elif m_rand > 1 and n_rand_pop > m_rand and n_usable_r >= 1 and not (n_usable_r == 1 and n_usable_c == 0):
                            u_r = y_r - sh * x_r
                            s2_u = float(np.var(u_r, ddof=1))
                            fpc = 1.0 - float(m_rand) / float(n_rand_pop)
                            var_ty = (float(n_rand_pop) ** 2) * fpc * s2_u / float(m_rand)
                            var_log[pi, ri] = max(0.0, var_ty / (t_y * t_y))
                        else:
                            # Unestimated variance: single random draw, zero usable random draws (all escaped or
                            # zero exposure), or single usable draw overall where linearized residuals vanish.
                            var_log[pi, ri] = 1.0
                        s_ok[pi, ri] = True
                    else:
                        s_ok[pi, ri] = False

        s_hat_by_layer[layer] = s_hat
        var_log_by_layer[layer] = var_log
        sampled_ok_by_layer[layer] = s_ok

    # 4. Cross-fitted depth Empirical Bayes shrinkage across layers.
    n_layers = len(layers)
    overall_degree = _depth_eb_degree(n_layers, config.use_depth_eb)
    s_tilde_by_layer = {layer: s_hat_by_layer[layer].copy() for layer in layers}

    for pi in range(n_proj):
        for ri, q in enumerate(rungs):
            if q in anchor_set:
                continue
            ref_ri = _nearest_anchor_index(q, anchor_indices, rungs)
            obs_idx = [i for i, layer in enumerate(layers) if sampled_ok_by_layer[layer][pi, ri]]
            check.require(
                bool(obs_idx),
                f"{projections[pi]}/R{q}: no layer had a positive Horvitz-Thompson Wave-0 sample",
            )
            obs_layers = [layers[i] for i in obs_idx]
            n_obs = len(obs_idx)
            deg = _depth_eb_degree(n_obs, config.use_depth_eb)
            if deg < 0:
                # Single layer (or depth-EB disabled): every layer must have been directly sampled.
                check.require(
                    n_obs == n_layers,
                    f"{projections[pi]}/R{q}: unsampled layer without depth-EB cross-layer borrowing",
                )
                continue

            y_obs = np.array(
                [math.log(s_hat_by_layer[layer][pi, ri]) - math.log(s_hat_by_layer[layer][pi, ref_ri]) for layer in obs_layers],
                dtype=np.float64,
            )
            v_obs = np.array(
                [max(float(var_log_by_layer[layer][pi, ri]), _VAR_LOG_FLOOR) for layer in obs_layers],
                dtype=np.float64,
            )
            m_cv, m_full = _depth_predictions(_depth_design_matrix(layers, deg), obs_idx, y_obs, v_obs)

            resid2 = (y_obs - m_cv) ** 2
            tau2 = max(_DEPTH_EB_TAU2_FLOOR, float(np.mean(resid2 - v_obs)))

            obs_pos = {idx: j for j, idx in enumerate(obs_idx)}
            for i, layer in enumerate(layers):
                s_ref = float(s_hat_by_layer[layer][pi, ref_ri])
                if i in obs_pos:
                    j = obs_pos[i]
                    if exact_census_by_layer[layer]:
                        # Exact census (fpc == 0): zero sampling variance -> keep exact s_hat.
                        s_tilde_by_layer[layer][pi, ri] = s_hat_by_layer[layer][pi, ri]
                    else:
                        v_eff = max(float(var_log_by_layer[layer][pi, ri]), _VAR_LOG_FLOOR)
                        lam_eb = tau2 / (tau2 + v_eff)
                        log_post = lam_eb * float(y_obs[j]) + (1.0 - lam_eb) * float(m_cv[j])
                        s_tilde_by_layer[layer][pi, ri] = s_ref * math.exp(log_post)
                else:
                    s_tilde_by_layer[layer][pi, ri] = s_ref * math.exp(m_full[i])

    # 5. Compute frozen Wave-0 planned B2 using exact beta-uniform mixture exposure.
    beta = float(config.routing_prior_beta)
    frozen_by_proj: dict[int, np.ndarray] = {}
    frozen_total: dict[int, np.ndarray] = {}
    for layer in layers:
        v_pe = v_pe_by_layer[layer]
        n_experts = v_pe.shape[1]
        theta_l = theta_wave0[layer]
        s_t = s_tilde_by_layer[layer]
        planned_p = np.zeros((n_proj, n_experts, n_rungs), dtype=np.float64)
        for pi in range(n_proj):
            v_p = v_pe[pi]
            plan_v = (1.0 - beta) * v_p + beta * (float(v_p.sum()) / float(n_experts))
            planned_p[pi] = (plan_v * theta_l)[:, None] * s_t[pi, None, :]
        check.require(bool(np.isfinite(planned_p).all()), f"layer {layer}: frozen planned B2 overflows float64")
        frozen_by_proj[layer] = planned_p
        frozen_total[layer] = planned_p.sum(axis=0)

    return Wave0Surface(
        layers=layers,
        projections=projections,
        experts_by_layer=experts_by_layer,
        tier_rungs=rungs,
        anchor_rungs=config.anchor_rungs,
        routing_prior_beta=beta,
        depth_eb_degree=overall_degree,
        k_by_layer=k_by_layer,
        moments_by_layer=moments_by_layer,
        theta_wave0=theta_wave0,
        s_hat=s_hat_by_layer,
        var_log_s=var_log_by_layer,
        s_tilde=s_tilde_by_layer,
        sampled_ok=sampled_ok_by_layer,
        frozen_planned_by_proj=frozen_by_proj,
        frozen_planned_b2=frozen_total,
    )


def build_executable_sparse_prices(surface: Wave0Surface, *args, **kwargs):
    """Every expert needs at least one measured, admitted rate before a solve."""
    result = estimate_sparse_prices(surface, *args, **kwargs)
    for layer, mask in result[1].items():
        stuck = np.flatnonzero(~mask.any(axis=1))
        experts = surface.experts_by_layer[layer]
        check.require(not stuck.size, f"layer {layer}: experts {[experts[int(i)] for i in stuck[:5]]} have no acquired admitted rung")
    return result


def estimate_sparse_prices(
    surface: Wave0Surface,
    observed_b2_by_layer: Mapping[int, np.ndarray],
    acquired_mask_by_layer: Mapping[int, np.ndarray],
    admitted_mask_by_layer: Mapping[int, np.ndarray],
    exposure_by_layer: Mapping[int, np.ndarray],
    *,
    price_mode: str = PRICE_MODE_POST_THETA,
    fill_mask_by_layer: Mapping[int, np.ndarray] | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Return projected B2 (E, K), availability (E, K) and sensitivity (E,) for each layer.

    A rate needs all acquired projections to pass the guard. Other rates have NaN loss.
    An expert can have no rate before guard recovery. Wave 1 keeps the Wave 0 shape and k.
    Only admitted observations outside the fill set update the expert sensitivity
    ``theta_e = (mean(B / s_tilde) + k_L) / (mean(v) + k_L)``.
    """
    check.require(price_mode in PRICE_MODES, f"price_mode must be one of {PRICE_MODES}")
    n_proj = len(surface.projections)
    n_rungs = len(surface.tier_rungs)
    beta = surface.routing_prior_beta

    planned_out: dict[int, np.ndarray] = {}
    avail_out: dict[int, np.ndarray] = {}
    theta_out: dict[int, np.ndarray] = {}

    for layer in surface.layers:
        experts = surface.experts_by_layer[layer]
        n_experts = len(experts)
        check.require(layer in acquired_mask_by_layer, f"acquired_mask_by_layer missing layer {layer}")
        check.require(layer in admitted_mask_by_layer, f"admitted_mask_by_layer missing layer {layer}")
        check.require(layer in exposure_by_layer, f"exposure_by_layer missing layer {layer}")

        acq = _bool_array(acquired_mask_by_layer[layer], (n_experts, n_rungs), f"layer {layer} acquired_mask")
        adm = _bool_array(admitted_mask_by_layer[layer], (n_proj, n_experts, n_rungs), f"layer {layer} admitted_mask")
        check.require(
            not bool(np.any(adm & (~acq)[None, :, :])),
            f"layer {layer}: admitted_mask cannot be True on unacquired cells",
        )
        v_pe = _float_array(exposure_by_layer[layer], 2, f"layer {layer} exposure")
        check.require(v_pe.shape == (n_proj, n_experts), f"layer {layer}: exposure shape mismatch")

        avail_e = acq & adm.all(axis=0)
        avail_out[layer] = avail_e

        if fill_mask_by_layer is not None and layer in fill_mask_by_layer:
            fill_mask = _bool_array(fill_mask_by_layer[layer], (n_experts, n_rungs), f"layer {layer} fill_mask")
            check.require(not bool(np.any(fill_mask & (~acq))), f"layer {layer}: fill_mask outside acquired_mask")
        else:
            fill_mask = np.zeros((n_experts, n_rungs), dtype=bool)

        if price_mode == PRICE_MODE_FROZEN_RANK1:
            theta_l = surface.theta_wave0[layer].copy()
            planned_l = np.where(avail_e, surface.frozen_planned_b2[layer], np.nan)
            theta_out[layer] = theta_l
            planned_out[layer] = planned_l
            continue

        # price_mode == PRICE_MODE_POST_THETA
        check.require(layer in observed_b2_by_layer, f"observed_b2_by_layer missing layer {layer}")
        obs_b2 = _float_array(observed_b2_by_layer[layer], 3, f"layer {layer} observed_b2", allow_nan=True)
        check.require(obs_b2.shape == (n_proj, n_experts, n_rungs), f"layer {layer}: observed_b2 shape mismatch")

        k_l = surface.k_by_layer[layer]
        s_t = surface.s_tilde[layer]  # (P, K) frozen Wave-0 population rate shape!
        theta_l = np.ones(n_experts, dtype=np.float64)

        fit_acq = acq & (~fill_mask)
        if k_l is not None:
            for ei in range(n_experts):
                y_sum = 0.0
                v_sum = 0.0
                count = 0
                for ri in range(n_rungs):
                    if not fit_acq[ei, ri]:
                        continue
                    for pi in range(n_proj):
                        if not adm[pi, ei, ri]:
                            continue
                        val = float(obs_b2[pi, ei, ri])
                        check.require(
                            math.isfinite(val) and val >= 0.0,
                            f"layer {layer}.{surface.projections[pi]} expert {experts[ei]} R{surface.tier_rungs[ri]}: invalid acquired B2",
                        )
                        v_i = float(v_pe[pi, ei])
                        if v_i == 0.0:
                            check.require(
                                val == 0.0,
                                f"layer {layer}.{surface.projections[pi]} expert {experts[ei]}: zero-exposure nonzero B2",
                            )
                            continue
                        st_pr = float(s_t[pi, ri])
                        if st_pr > 0.0:
                            y_sum += val / st_pr
                            v_sum += v_i
                            count += 1
                if count > 0 and v_sum > 0.0:
                    y_bar = y_sum / float(count)
                    v_bar = v_sum / float(count)
                    theta_l[ei] = (y_bar + k_l) / (v_bar + k_l)

        planned_l = np.zeros((n_experts, n_rungs), dtype=np.float64)
        for pi in range(n_proj):
            v_p = v_pe[pi]
            plan_v = (1.0 - beta) * v_p + beta * (float(v_p.sum()) / float(n_experts))
            planned_l += (plan_v * theta_l)[:, None] * s_t[pi, None, :]
        check.require(bool(np.isfinite(planned_l).all()), f"layer {layer}: post_theta planned B2 overflows float64")
        theta_out[layer] = theta_l
        planned_out[layer] = np.where(avail_e, planned_l, np.nan)

    return planned_out, avail_out, theta_out
