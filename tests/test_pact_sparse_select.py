"""Tests for target-driven sparse interpolated PACT selection, manifest packing, and masked replay (#6635)."""
from __future__ import annotations

import copy
from fractions import Fraction
from itertools import combinations
import json
import math

import numpy as np
import pytest

from prismaquant.pact_routed_tiered_dp import (
    DEFAULT_ROUTING_PRIOR_BETA,
    ROUTING_EVIDENCE_KIND,
    ROUTING_EVIDENCE_SCHEMA,
    ROUTING_PRIOR_SCHEMA,
    ROUTING_PRIOR_SOURCE,
    apply_buhlmann_straub_rate_shape_prior,
    buhlmann_straub_rate_shape_moments,
)
from prismaquant.pact_sparse_select import (
    MANIFEST_SCHEMA,
    PRICE_MODE_FROZEN_RANK1,
    PRICE_MODE_POST_THETA,
    PackerConfig,
    SparsePanelConfig,
    Wave0LayerEvidence,
    apply_guard_fallback,
    build_executable_sparse_prices,
    build_selective_encode_manifest,
    extract_fill_mask_by_layer,
    fit_wave0_surface,
    manifest_sha256,
    plan_wave1_winners,
    select_wave0_panel,
    validate_selective_encode_manifest,
)
from prismaquant.urtq_names import format_urtq_name
from tools.pact_sparse_replay import (
    REPORT_SCHEMA,
    MaskedReplayOracle,
    ReplayTarget,
    load_replay_target,
    main as replay_main,
    run_masked_replay,
)

PROJS = ("down", "gate", "up")
RUNGS4 = (256, 384, 512, 768)
RUNGS6 = (256, 384, 512, 640, 768, 896)


def _synthetic_world(
    *,
    n_layers: int = 6,
    n_experts: int = 16,
    rungs: tuple[int, ...] = RUNGS4,
    span_weights: tuple[int, ...] = (100, 120, 80),
    beta: float = 0.15,
    seed: int = 17,
    noise_sigma: float = 0.04,
    unseen_experts: tuple[int, ...] = (15,),
    escaped_cells: tuple[tuple[int, int, int, int], ...] = (),
):
    """Build a noiseless-or-noisy rank-1 synthetic routed MoE world with exact span reconciliation."""
    rng = np.random.default_rng(seed)
    n_proj = len(PROJS)
    n_spans = len(span_weights)
    n_rungs = len(rungs)
    total_w = sum(span_weights)
    w_fracs = [Fraction(w, total_w) for w in span_weights]

    # Smooth quadratic depth log-rate curve across layers.
    layers = tuple(range(n_layers))
    ls = np.arange(n_layers, dtype=np.float64)
    z = 2.0 * (ls - ls.min()) / max(float(ls.max() - ls.min()), 1.0) - 1.0 if n_layers > 1 else np.zeros(1)

    base_rates = np.array([1.8 / (q / 256.0) ** 1.65 for q in rungs], dtype=np.float64)
    proj_mult = np.array([1.25, 0.9, 1.0], dtype=np.float64)

    span_exposure = {}
    span_cell_b2 = {}
    raw_b2 = {}
    admitted = {}
    truth_s = {}
    truth_theta = {}

    for layer in layers:
        # Exposure per projection, span, expert (positive ints; 0 for unseen experts).
        se = np.zeros((n_proj, n_spans, n_experts), dtype=np.int64)
        base_v = np.linspace(180, 18, n_experts)
        for ei in range(n_experts):
            if ei in unseen_experts:
                continue
            for pi in range(n_proj):
                counts = np.maximum(1, np.round(base_v[ei] * rng.uniform(0.75, 1.25, size=n_spans) / n_spans).astype(np.int64))
                se[pi, :, ei] = counts
        v_pe = se.sum(axis=1).astype(np.float64)  # (P, E)

        # True expert sensitivity theta_true[e] with genuine between-expert variance.
        th = np.exp(rng.normal(0.0, 0.45, size=n_experts))
        for ei in unseen_experts:
            th[ei] = 1.0
        truth_theta[layer] = th

        # True rate shape s_true[p, r] with quadratic depth drift in log space.
        s_l = np.zeros((n_proj, n_rungs), dtype=np.float64)
        for pi in range(n_proj):
            for ri in range(n_rungs):
                drift = (0.12 * z[layer] - 0.08 * (z[layer] ** 2)) * (ri / max(n_rungs - 1, 1))
                s_l[pi, ri] = proj_mult[pi] * base_rates[ri] * math.exp(drift)
        truth_s[layer] = s_l

        adm = np.ones((n_proj, n_experts, n_rungs), dtype=bool)
        for esc_l, esc_p, esc_e, esc_r in escaped_cells:
            if esc_l == layer:
                adm[esc_p, esc_e, esc_r] = False

        cell_map = {}
        b_arr = np.zeros((n_proj, n_experts, n_rungs), dtype=np.float64)
        for pi in range(n_proj):
            for ri in range(n_rungs):
                sb = np.zeros((n_spans, n_experts), dtype=np.float64)
                for ei in range(n_experts):
                    if not adm[pi, ei, ri] or v_pe[pi, ei] == 0.0:
                        continue
                    for s in range(n_spans):
                        if se[pi, s, ei] == 0:
                            continue
                        mult = math.exp(float(rng.normal(0.0, noise_sigma))) if noise_sigma > 0.0 else 1.0
                        sb[s, ei] = float(se[pi, s, ei]) * th[ei] * s_l[pi, ri] * mult
                    # Exact Fraction reconciliation matching pact_campaign_prices / pqx_b2_pool.
                    b_arr[pi, ei, ri] = float(sum(w_fracs[s] * Fraction(float(sb[s, ei])) for s in range(n_spans)))
                cell_map[(pi, ri)] = sb

        span_exposure[layer] = se.astype(np.float64)
        span_cell_b2[layer] = cell_map
        raw_b2[layer] = b_arr
        admitted[layer] = adm

    experts_by_layer = {layer: tuple(range(n_experts)) for layer in layers}
    oracle = MaskedReplayOracle(
        layers=layers,
        projections=PROJS,
        experts_by_layer=experts_by_layer,
        tier_rungs=rungs,
        beta=beta,
        span_weights_by_layer={layer: span_weights for layer in layers},
        span_exposure_by_layer=span_exposure,
        span_cell_b2_by_layer=span_cell_b2,
        raw_b2_by_layer=raw_b2,
        admitted_proj_by_layer=admitted,
    )
    return oracle, truth_s, truth_theta


def _build_replay_target_from_oracle(
    oracle: MaskedReplayOracle,
    *,
    name: str,
    n_ranks: int,
    cap_per_rank: int,
    bytes_per_rung_slot: int = 1024,
    base_bytes: int = 4096,
) -> ReplayTarget:
    """Construct a ground-truth ``ReplayTarget`` priced with exact #6631 rate-shape prior over all rungs."""
    rungs = oracle.tier_rungs
    n_k = len(rungs)
    step = math.gcd(*(q - rungs[0] for q in rungs[1:]))
    slots = [(q - rungs[0]) // step for q in rungs]

    truth_loss = {}
    res_bytes = {}
    owners = {}
    admitted_e = {}

    for layer in oracle.layers:
        experts = oracle.experts_by_layer[layer]
        n_e = len(experts)
        v_pe = oracle._exposure[layer]
        b_raw = oracle._raw_b2[layer]
        adm_p = oracle._admitted_proj[layer]

        # Exact #6631 full-grid rate-shape prior as the ground-truth schedule loss!
        c_span_exp, c_span_b2, all_cells, cell_proj_idx, cell_b2, avail_mask = [], [], [], [], [], []
        common_indices = []
        for pi, proj in enumerate(oracle.projections):
            act = v_pe[pi] > 0.0
            for ri in range(n_k):
                ci = len(all_cells)
                all_cells.append((pi, ri))
                cell_proj_idx.append(pi)
                avail_mask.append(adm_p[pi, :, ri].tolist())
                cell_b2.append(np.where(adm_p[pi, :, ri], b_raw[pi, :, ri], 0.0).tolist())
                if bool(adm_p[pi, act, ri].all()) and float(b_raw[pi, act, ri].sum()) > 0.0:
                    common_indices.append(ci)
                    c_span_exp.append(oracle._span_exposure[layer][pi])
                    c_span_b2.append(oracle._span_cell_b2[layer][(pi, ri)])

        moments = buhlmann_straub_rate_shape_moments(c_span_exp, c_span_b2, oracle._span_weights[layer])
        _, _, planned = apply_buhlmann_straub_rate_shape_prior(
            v_pe, cell_b2, cell_proj_idx, common_indices,
            k=moments.k, beta=oracle.beta, available_mask=avail_mask,
        )
        l_mat = np.zeros((n_e, n_k), dtype=np.float64)
        for ci, (pi, ri) in enumerate(all_cells):
            l_mat[:, ri] += planned[ci]

        adm_ex = adm_p.all(axis=0)
        b_mat = np.zeros((n_e, n_k, n_ranks), dtype=np.int64)
        ex_owners = []
        for ei in range(n_e):
            if n_ranks == 1:
                own = (0,)
            else:
                # EP-style split: lower half on rank 0, upper half on rank 1.
                own = (0,) if ei < n_e // 2 else (1,)
            ex_owners.append(own)
            for ri, sl in enumerate(slots):
                sz = base_bytes + sl * bytes_per_rung_slot
                for rk in own:
                    b_mat[ei, ri, rk] = sz

        truth_loss[layer] = np.where(adm_ex, l_mat, 0.0)
        res_bytes[layer] = b_mat
        owners[layer] = tuple(ex_owners)
        admitted_e[layer] = adm_ex

    # One replicated dense block to exercise joint dense+routed solving in both exact and lagrangian modes.
    dense_raw = [
        [
            dict(assignment={"dense.0": "URTQ1_KA2_M0000"}, loss="0.05", resident_bytes=[2048] * n_ranks),
            dict(assignment={"dense.0": "URTQ1_KA3_M0000"}, loss="0.01", resident_bytes=[4096] * n_ranks),
        ]
    ]
    dense_blocks = (
        (
            np.array([[2048] * n_ranks, [4096] * n_ranks], dtype=np.int64),
            np.array([0.05, 0.01], dtype=np.float64),
        ),
    )

    return ReplayTarget(
        name=name,
        n_ranks=n_ranks,
        caps=(cap_per_rank,) * n_ranks,
        fixed_resident=(1024,) * n_ranks,
        layers=oracle.layers,
        experts_by_layer=oracle.experts_by_layer,
        tier_rungs=rungs,
        routed_truth_loss=truth_loss,
        routed_resident_bytes=res_bytes,
        routed_owners=owners,
        routed_admitted_truth=admitted_e,
        dense_blocks=dense_blocks,
        dense_raw_blocks=tuple(dense_raw),
        scope_digest="0" * 64,
        allow_v11=False,
        routing_prior_beta=oracle.beta,
    )


def test_select_wave0_panel_deterministic_order_invariant_and_edge_cases():
    exposures = {
        0: np.array([10.0, 50.0, 50.0, 5.0, 0.0, 20.0]),
        1: np.array([[1.0, 9.0, 3.0, 7.0], [1.0, 9.0, 3.0, 7.0]]),
    }
    cfg = SparsePanelConfig(anchor_rungs=(384,), panel_certainty=2, panel_random=2, seed=42)
    p_fwd = select_wave0_panel(exposures, RUNGS4, cfg)
    p_rev = select_wave0_panel({1: exposures[1], 0: exposures[0]}, RUNGS4, cfg)
    assert p_fwd == p_rev
    # Layer 0 top-2 by exposure are experts 1 and 2 (tied at 50.0, deterministic ID tiebreak).
    assert p_fwd.certainty_experts[0] == (1, 2)
    assert len(p_fwd.random_experts[0]) == 2
    assert set(p_fwd.certainty_experts[0]).isdisjoint(p_fwd.random_experts[0])
    # Layer 1 has only 4 experts total -> certainty 2 + random 2 covers all 4 experts (exact census).
    assert set(p_fwd.certainty_experts[1]) | set(p_fwd.random_experts[1]) == {0, 1, 2, 3}

    # Edge case: E <= panel_certainty -> empty random stratum.
    small_cfg = SparsePanelConfig(anchor_rungs=(384,), panel_certainty=8, panel_random=4, seed=7)
    p_small = select_wave0_panel({0: np.array([3.0, 1.0, 2.0])}, RUNGS4, small_cfg)
    assert p_small.certainty_experts[0] == (0, 1, 2)
    assert p_small.random_experts[0] == ()


def test_structural_leak_freedom_poisoned_unobserved_cells():
    """Poisoning every unobserved cell with NaN / 1e300 must not alter Wave-0 or executable prices."""
    oracle, _, _ = _synthetic_world(n_layers=5, n_experts=12, rungs=RUNGS4, noise_sigma=0.05, unseen_experts=(11,))
    cfg = SparsePanelConfig(anchor_rungs=(384,), panel_certainty=3, panel_random=3, seed=99)
    panel = select_wave0_panel(oracle.layer_exposures(), RUNGS4, cfg)
    ev_nan = oracle.reveal_wave0(panel)

    # Create a second evidence set where every unobserved entry is poisoned with 1e300 (instead of NaN).
    ev_huge = []
    for ev in ev_nan:
        poisoned = np.where(ev.observed_mask[None, :, :], ev.observed_b2, 1e300)
        ev_huge.append(Wave0LayerEvidence(**(ev.__dict__ | {"observed_b2": poisoned})))

    surf_nan = fit_wave0_surface(ev_nan, RUNGS4, cfg)
    surf_huge = fit_wave0_surface(ev_huge, RUNGS4, cfg)
    for layer in panel.layers:
        assert surf_nan.k_by_layer[layer] == surf_huge.k_by_layer[layer]
        assert np.array_equal(surf_nan.theta_wave0[layer], surf_huge.theta_wave0[layer])
        assert np.array_equal(surf_nan.s_tilde[layer], surf_huge.s_tilde[layer])
        assert np.array_equal(surf_nan.frozen_planned_b2[layer], surf_huge.frozen_planned_b2[layer])

    # Tampering observed_mask to include an extra non-Wave-0 cell must fail closed.
    bad_mask = ev_nan[0].observed_mask.copy()
    unobs_pos = tuple(int(x) for x in np.argwhere(~bad_mask)[0])
    bad_mask[unobs_pos] = True
    bad_ev = [Wave0LayerEvidence(**(ev_nan[0].__dict__ | {"observed_mask": bad_mask})), *ev_nan[1:]]
    with pytest.raises(ValueError, match="observed_mask does not match"):
        fit_wave0_surface(bad_ev, RUNGS4, cfg)

    # Poisoning unacquired cells in build_executable_sparse_prices must yield bit-identical post_theta prices.
    winners = [{layer: (512,) * 12 for layer in panel.layers}]
    acq, _ = plan_wave1_winners(panel, winners)
    obs_nan, adm = oracle.reveal_acquired(acq)
    obs_huge = {layer: np.where(acq[layer][None, :, :], obs_nan[layer], 1e300) for layer in panel.layers}

    p_nan, av_nan, th_nan = build_executable_sparse_prices(
        surf_nan, obs_nan, acq, adm, oracle.layer_exposures(), price_mode=PRICE_MODE_POST_THETA,
    )
    p_huge, av_huge, th_huge = build_executable_sparse_prices(
        surf_nan, obs_huge, acq, adm, oracle.layer_exposures(), price_mode=PRICE_MODE_POST_THETA,
    )
    for layer in panel.layers:
        assert np.array_equal(p_nan[layer], p_huge[layer])
        assert np.array_equal(av_nan[layer], av_huge[layer])
        assert np.array_equal(th_nan[layer], th_huge[layer])


def test_horvitz_thompson_exact_fraction_oracle_and_design_unbiasedness():
    """Verify HT s_hat and finite-population variance against an exact Fraction oracle + all-subsets unbiasedness."""
    # Single layer, 7 experts: 2 certainty + 3 random out of N_rand = 5 -> C(5, 3) = 10 exact samples!
    oracle, _, _ = _synthetic_world(
        n_layers=1, n_experts=7, rungs=RUNGS4, noise_sigma=0.06,
        unseen_experts=(6,), escaped_cells=((0, 0, 4, 2),),
    )
    v_pe = oracle._exposure[0]
    b_raw = oracle._raw_b2[0]
    adm_p = oracle._admitted_proj[0]
    exposures = oracle.layer_exposures()

    # Run fit_wave0_surface on one sample and verify exact Fraction match for s_hat & var_log_s.
    cfg = SparsePanelConfig(anchor_rungs=(384,), panel_certainty=2, panel_random=3, seed=5, use_depth_eb=False)
    panel = select_wave0_panel(exposures, RUNGS4, cfg)
    surf = fit_wave0_surface(oracle.reveal_wave0(panel), RUNGS4, cfg)

    cert = list(panel.certainty_experts[0])
    rand = list(panel.random_experts[0])
    n_rand_pop = 7 - len(cert)
    m_rand = len(rand)
    w_rand = Fraction(n_rand_pop, m_rand)
    theta_f = [Fraction(float(x)) for x in surf.theta_wave0[0]]

    for pi in range(len(PROJS)):
        for ri in (0, 2, 3):  # non-anchor rungs
            yc = [Fraction(float(b_raw[pi, e, ri])) if adm_p[pi, e, ri] and v_pe[pi, e] > 0 else Fraction(0) for e in cert]
            xc = [Fraction(float(v_pe[pi, e])) * theta_f[e] if adm_p[pi, e, ri] and v_pe[pi, e] > 0 else Fraction(0) for e in cert]
            yr = [Fraction(float(b_raw[pi, e, ri])) if adm_p[pi, e, ri] and v_pe[pi, e] > 0 else Fraction(0) for e in rand]
            xr = [Fraction(float(v_pe[pi, e])) * theta_f[e] if adm_p[pi, e, ri] and v_pe[pi, e] > 0 else Fraction(0) for e in rand]
            ty = sum(yc, Fraction(0)) + w_rand * sum(yr, Fraction(0))
            tx = sum(xc, Fraction(0)) + w_rand * sum(xr, Fraction(0))
            sh = ty / tx
            u_r = [y - sh * x for y, x in zip(yr, xr, strict=True)]
            u_bar = sum(u_r, Fraction(0)) / m_rand
            s2_u = sum((u - u_bar) ** 2 for u in u_r) / (m_rand - 1)
            fpc = Fraction(n_rand_pop - m_rand, n_rand_pop)
            var_log_exact = (Fraction(n_rand_pop * n_rand_pop) * fpc * s2_u / m_rand) / (ty * ty)
            assert math.isclose(float(surf.s_hat[0][pi, ri]), float(sh), rel_tol=1e-12, abs_tol=1e-15)
            assert math.isclose(float(surf.var_log_s[0][pi, ri]), float(var_log_exact), rel_tol=1e-11, abs_tol=1e-15)

    # Enumerate ALL C(5, 3) = 10 random samples on rung 2 (which has a guard escape at expert 4, proj 0!)
    # and prove E[Ty] == exact full-population Ty and E[Tx] == exact full-population Tx!
    rem = [e for e in range(7) if e not in cert]
    pi, ri = 0, 2
    true_ty = sum(Fraction(float(b_raw[pi, e, ri])) for e in range(7) if adm_p[pi, e, ri] and v_pe[pi, e] > 0)
    true_tx = sum(Fraction(float(v_pe[pi, e])) * theta_f[e] for e in range(7) if adm_p[pi, e, ri] and v_pe[pi, e] > 0)
    mean_ty, mean_tx = Fraction(0), Fraction(0)
    samples = list(combinations(rem, m_rand))
    for sub in samples:
        ty_s = sum(Fraction(float(b_raw[pi, e, ri])) for e in cert if adm_p[pi, e, ri] and v_pe[pi, e] > 0) + w_rand * sum(
            Fraction(float(b_raw[pi, e, ri])) for e in sub if adm_p[pi, e, ri] and v_pe[pi, e] > 0
        )
        tx_s = sum(Fraction(float(v_pe[pi, e])) * theta_f[e] for e in cert if adm_p[pi, e, ri] and v_pe[pi, e] > 0) + w_rand * sum(
            Fraction(float(v_pe[pi, e])) * theta_f[e] for e in sub if adm_p[pi, e, ri] and v_pe[pi, e] > 0
        )
        mean_ty += ty_s
        mean_tx += tx_s
    assert mean_ty / len(samples) == true_ty
    assert mean_tx / len(samples) == true_tx


def test_full_census_matches_6631_rate_shape_prior_and_depth_eb_degrees():
    """When panel covers all experts, Wave-0 matches #6631 exactly; depth-EB degrades degree cleanly below 4 layers."""
    oracle, _, _ = _synthetic_world(n_layers=5, n_experts=8, rungs=RUNGS4, noise_sigma=0.0, unseen_experts=(7,))
    cfg_census = SparsePanelConfig(anchor_rungs=(384,), panel_certainty=4, panel_random=4, seed=1, use_depth_eb=True)
    panel = select_wave0_panel(oracle.layer_exposures(), RUNGS4, cfg_census)
    surf = fit_wave0_surface(oracle.reveal_wave0(panel), RUNGS4, cfg_census)
    assert surf.depth_eb_degree == 2

    # Exact census (fpc == 0) must keep exact s_hat and match #6631 apply_buhlmann_straub_rate_shape_prior!
    for layer in panel.layers:
        assert np.all(surf.var_log_s[layer] == 0.0)
        assert np.array_equal(surf.s_tilde[layer], surf.s_hat[layer])
        v_pe = oracle._exposure[layer]
        b_raw = oracle._raw_b2[layer]
        all_cells, proj_idx, b2_rows = [], [], []
        common = []
        for pi in range(len(PROJS)):
            for ri, q in enumerate(RUNGS4):
                ci = len(all_cells)
                all_cells.append((pi, ri))
                proj_idx.append(pi)
                b2_rows.append(b_raw[pi, :, ri])
                if q == 384:
                    common.append(ci)
        th_6631, sp_6631, plan_6631 = apply_buhlmann_straub_rate_shape_prior(
            v_pe, b2_rows, proj_idx, common, k=surf.k_by_layer[layer], beta=oracle.beta,
        )
        assert np.allclose(surf.theta_wave0[layer], th_6631, rtol=1e-12, atol=1e-14)
        for ci, (pi, ri) in enumerate(all_cells):
            assert math.isclose(float(surf.s_hat[layer][pi, ri]), float(sp_6631[ci]), rel_tol=1e-12, abs_tol=1e-14)
            assert np.allclose(surf.frozen_planned_by_proj[layer][pi, :, ri], plan_6631[ci], rtol=1e-12, atol=1e-14)

    # Check depth-EB degree fallback for 4, 3, 2, and 1 layers.
    for n_l, expected_deg in ((4, 2), (3, 1), (2, 0), (1, -1)):
        o_l, _, _ = _synthetic_world(n_layers=n_l, n_experts=10, rungs=RUNGS4, noise_sigma=0.04, unseen_experts=(9,))
        c_l = SparsePanelConfig(anchor_rungs=(384,), panel_certainty=2, panel_random=3, seed=3, use_depth_eb=True)
        p_l = select_wave0_panel(o_l.layer_exposures(), RUNGS4, c_l)
        s_l = fit_wave0_surface(o_l.reveal_wave0(p_l), RUNGS4, c_l)
        assert s_l.depth_eb_degree == expected_deg


def test_post_theta_freezes_population_excludes_fill_and_handles_full_pool():
    """Verify post_theta freezes (s_tilde, k_L), computes exact theta_e, excludes fill cells, and handles k=None."""
    oracle, _, _ = _synthetic_world(n_layers=4, n_experts=10, rungs=RUNGS4, noise_sigma=0.05, unseen_experts=(9,))
    cfg = SparsePanelConfig(anchor_rungs=(384,), panel_certainty=2, panel_random=2, seed=11)
    panel = select_wave0_panel(oracle.layer_exposures(), RUNGS4, cfg)
    surf = fit_wave0_surface(oracle.reveal_wave0(panel), RUNGS4, cfg)

    s_tilde_before = {l: surf.s_tilde[l].copy() for l in panel.layers}
    k_before = dict(surf.k_by_layer)

    winners = [{l: (512,) * 10 for l in panel.layers}]
    acq, _ = plan_wave1_winners(panel, winners)
    obs, adm = oracle.reveal_acquired(acq)

    # Add a synthetic fill cell on expert 5 at rung 768 (index 3) where it was not acquired.
    layer0 = 0
    non_panel_e = next(e for e in range(9) if e not in panel.certainty_experts[layer0] and e not in panel.random_experts[layer0])
    acq_with_fill = {l: m.copy() for l, m in acq.items()}
    fill_masks = {l: np.zeros_like(m) for l, m in acq.items()}
    acq_with_fill[layer0][non_panel_e, 3] = True
    fill_masks[layer0][non_panel_e, 3] = True
    obs_fill, adm_fill = oracle.reveal_acquired(acq_with_fill)

    _, _, theta_no_fill = build_executable_sparse_prices(
        surf, obs, acq, adm, oracle.layer_exposures(), price_mode=PRICE_MODE_POST_THETA,
    )
    planned_fill, avail_fill, theta_with_fill = build_executable_sparse_prices(
        surf, obs_fill, acq_with_fill, adm_fill, oracle.layer_exposures(),
        price_mode=PRICE_MODE_POST_THETA, fill_mask_by_layer=fill_masks,
    )

    # 1. Population parameters are untouched.
    for l in panel.layers:
        assert np.array_equal(surf.s_tilde[l], s_tilde_before[l])
        assert surf.k_by_layer[l] == k_before[l]

    # 2. Fill cell is available to the solver, but EXCLUDED from theta_e (exact packing invariance!).
    assert bool(avail_fill[layer0][non_panel_e, 3])
    assert np.array_equal(theta_no_fill[layer0], theta_with_fill[layer0])

    # 3. Unseen expert 9 holds theta_e == 1.0.
    assert theta_no_fill[layer0][9] == 1.0

    # 4. Exact formula verification for non_panel_e.
    k0 = surf.k_by_layer[layer0]
    assert k0 is not None
    v_pe = oracle.layer_exposures()[layer0]
    s_t = surf.s_tilde[layer0]
    ratios, vs = [], []
    for ri in range(len(RUNGS4)):
        if acq[layer0][non_panel_e, ri]:
            for pi in range(len(PROJS)):
                ratios.append(float(obs[layer0][pi, non_panel_e, ri]) / float(s_t[pi, ri]))
                vs.append(float(v_pe[pi, non_panel_e]))
    expected_theta = (sum(ratios) / len(ratios) + k0) / (sum(vs) / len(vs) + k0)
    assert math.isclose(float(theta_no_fill[layer0][non_panel_e]), expected_theta, rel_tol=1e-12)

    # 5. Full-pool mode (k = None) holds theta_e == 1.0 for every expert.
    surf_fp = copy.copy(surf)
    object.__setattr__(surf_fp, "k_by_layer", {l: None for l in panel.layers})
    _, _, theta_fp = build_executable_sparse_prices(
        surf_fp, obs, acq, adm, oracle.layer_exposures(), price_mode=PRICE_MODE_POST_THETA,
    )
    assert np.all(theta_fp[layer0] == 1.0)
    assert planned_fill[layer0][non_panel_e, 3] > 0.0


def test_guard_fallback_deterministic_and_fail_closed():
    """Stuck expert whose anchor and Wave-1 winner both escape gets lowest higher admitted rung (or lowest admitted)."""
    panel = select_wave0_panel(
        {0: np.array([10.0, 8.0, 6.0, 4.0])},
        RUNGS4,
        SparsePanelConfig(anchor_rungs=(384,), panel_certainty=1, panel_random=1, seed=1),
    )
    # Find a non-panel expert so it only has anchor (idx 1 = 384) and Wave-1 winner (idx 2 = 512).
    non_panel = next(e for e in range(4) if e not in panel.certainty_experts[0] and e not in panel.random_experts[0])
    winners = [{0: (512,) * 4}]
    acq, kinds = plan_wave1_winners(panel, winners)

    # Case A: anchor (384) and winner (512) both escape; higher rung 768 (idx 3) is admitted -> picks 768!
    adm = np.ones((4, 4), dtype=bool)
    adm[non_panel, 1] = False
    adm[non_panel, 2] = False
    acq2, kinds2, added = apply_guard_fallback(panel, acq, kinds, {0: adm})
    assert added == [(0, non_panel, 768)]
    assert bool(acq2[0][non_panel, 3])
    assert kinds2[0][(non_panel, 768)] == "guard_fallback"

    # Case B: higher rung 768 also escapes, only lower rung 256 (idx 0) is admitted -> falls back to 256!
    adm[non_panel, 3] = False
    acq3, kinds3, added3 = apply_guard_fallback(panel, acq, kinds, {0: adm})
    assert added3 == [(0, non_panel, 256)]
    assert kinds3[0][(non_panel, 256)] == "guard_fallback"

    # Case C: ALL rungs escape -> fail closed!
    adm[non_panel, 0] = False
    with pytest.raises(ValueError, match="no admitted rung exists for guard fallback"):
        apply_guard_fallback(panel, acq, kinds, {0: adm})


def test_selective_encode_manifest_packing_fill_and_fail_closed_validation():
    """Verify predicted-seconds packing, soft multiple-of-8 splitting, fill accounting, and negative validation."""
    exposures = {0: np.linspace(100.0, 10.0, 40), 1: np.linspace(90.0, 5.0, 40)}
    cfg = SparsePanelConfig(anchor_rungs=(384, 768), panel_certainty=4, panel_random=4, seed=13)
    panel = select_wave0_panel(exposures, RUNGS6, cfg)

    packer = PackerConfig(
        max_unit_seconds=555.0,
        base_overhead_seconds=15.0,
        seconds_per_expert_rung=10.0,
        max_experts_per_unit=16,
        preferred_expert_multiple=8,
        allow_fill=False,
    )
    w0_req = {layer: panel.cell_kind_map(layer) for layer in panel.layers}
    m0 = build_selective_encode_manifest(wave=0, panel=panel, requested_cells_by_layer=w0_req, packer=packer)
    validate_selective_encode_manifest(m0)
    assert m0["schema"] == MANIFEST_SCHEMA
    assert len(manifest_sha256(m0)) == 64

    # Check soft multiple-of-8 & host cap <= 16 & predicted_seconds <= 555s & 3x leaf-cell accounting.
    cs0 = m0["cost_summary"]
    assert cs0["total_grid_expert_rungs"] == 2 * 40 * 6
    assert cs0["total_grid_leaf_cells"] == 3 * cs0["total_grid_expert_rungs"]
    assert cs0["fill_expert_rungs"] == 0
    assert cs0["charged_expert_rungs"] == cs0["selected_expert_rungs"]
    assert cs0["charged_leaf_cells"] == 3 * cs0["charged_expert_rungs"]
    for u in m0["units"]:
        assert len(u["experts"]) <= 16
        assert u["experts"] == sorted(set(u["experts"]))
        assert u["predicted_seconds"] <= 555.0
        # 8 panel experts at 6 rates -> 15 + 8*60 = 495s (exact multiple of 8!); 32 non-panel at 2 rates -> two chunks of 16!
        assert len(u["experts"]) % 8 == 0

    # Wave 1 with allow_fill=True coalesces small distinct rate groups and labels/charges fill cells explicitly.
    non_panel_0 = [e for e in range(40) if e not in panel.certainty_experts[0] and e not in panel.random_experts[0]]
    w1_req = {
        0: {
            (non_panel_0[0], 256): "winner",
            (non_panel_0[1], 512): "winner",
            (non_panel_0[2], 640): "winner",
        },
        1: {},
    }
    packer_fill = PackerConfig(
        max_unit_seconds=555.0, base_overhead_seconds=15.0, seconds_per_expert_rung=10.0,
        max_experts_per_unit=16, preferred_expert_multiple=8, allow_fill=True,
    )
    m1 = build_selective_encode_manifest(wave=1, panel=panel, requested_cells_by_layer=w1_req, packer=packer_fill)
    validate_selective_encode_manifest(m1)
    cs1 = m1["cost_summary"]
    # 3 experts coalesced onto 3 rates = 9 box cells: 3 selected winners + 6 fill cells!
    assert cs1["selected_expert_rungs"] == 3
    assert cs1["fill_expert_rungs"] == 6
    assert cs1["charged_expert_rungs"] == 9
    assert cs1["charged_leaf_cells"] == 27
    assert cs1["cell_counts_expert_rungs"]["winner"] == 3
    assert cs1["cell_counts_expert_rungs"]["fill"] == 6
    fill_masks = extract_fill_mask_by_layer(m1, panel)
    assert int(fill_masks[0].sum()) == 6 and int(fill_masks[1].sum()) == 0

    # Fail-closed validation checks on tampered manifests.
    bad_time = copy.deepcopy(m0)
    bad_time["units"][0]["predicted_seconds"] = 600.0
    with pytest.raises(ValueError, match="exceeds max_unit_seconds"):
        validate_selective_encode_manifest(bad_time)

    bad_cap = copy.deepcopy(m0)
    bad_cap["packer"]["max_experts_per_unit"] = 4
    with pytest.raises(ValueError, match="exceeds max_experts_per_unit"):
        validate_selective_encode_manifest(bad_cap)

    bad_leaf = copy.deepcopy(m0)
    bad_leaf["units"][0]["leaf_cells"] += 1
    with pytest.raises(ValueError, match="leaf_cells mismatch"):
        validate_selective_encode_manifest(bad_leaf)

    bad_dup = copy.deepcopy(m0)
    dup_u = copy.deepcopy(bad_dup["units"][0])
    dup_u["unit_id"] = dup_u["unit_id"] + "-dup"
    bad_dup["units"].append(dup_u)
    with pytest.raises(ValueError, match="duplicate cell"):
        validate_selective_encode_manifest(bad_dup)

    bad_fill_cost = copy.deepcopy(m1)
    bad_fill_cost["cost_summary"]["charged_expert_rungs"] = 3
    with pytest.raises(ValueError, match="cost_summary disagrees"):
        validate_selective_encode_manifest(bad_fill_cost)


@pytest.mark.parametrize("solver", ("exact", "lagrangian"))
def test_masked_replay_multi_target_tp1_and_ep2_both_solvers(solver):
    """End-to-end leak-free replay on synthetic TP1 + EP2 targets with both exact and lagrangian solvers."""
    oracle, _, _ = _synthetic_world(
        n_layers=4, n_experts=12, rungs=RUNGS4, noise_sigma=0.03, unseen_experts=(11,),
    )
    # 4 layers * 12 experts = 48 experts. Mean slot ~1.5 -> ~5500 B/expert.
    # TP1 (1 rank): fixed 1024 + dense 4096 + 48 * 5500 ~= 269_120 -> set cap = 265_000 (nontrivial mixed rates!).
    # EP2 (2 ranks, 24 experts/rank): fixed 1024 + dense 4096 + 24 * 6000 ~= 149_120 -> set cap = 152_000.
    tp1 = _build_replay_target_from_oracle(oracle, name="tp1", n_ranks=1, cap_per_rank=265_000)
    ep2 = _build_replay_target_from_oracle(oracle, name="ep2", n_ranks=2, cap_per_rank=152_000)

    report = run_masked_replay(
        oracle,
        [tp1, ep2],
        anchor_rungs=(384,),
        panel_certainty=3,
        panel_random=3,
        seeds=(101, 202),
        price_modes=(PRICE_MODE_POST_THETA, PRICE_MODE_FROZEN_RANK1),
        use_depth_eb=True,
        solver=solver,
        max_charged_fraction=0.90,
        max_regret_pct=5.0,
    )
    assert report["schema"] == REPORT_SCHEMA
    assert report["cost_gate"]["passed"] is True
    assert len(report["seeds"]) == 2

    for sd_row in report["seeds"]:
        cost = sd_row["cost"]
        assert cost["charged_leaf_cells"] == 3 * cost["charged_expert_rungs"]
        assert cost["total_grid_leaf_cells"] == 3 * cost["total_grid_expert_rungs"]
        assert 0.0 < cost["charged_fraction"] < 0.90
        for t in (tp1, ep2):
            # Strict rank-cap feasibility for menu and both executable modes!
            assert all(r <= c for r, c in zip(sd_row["menu_regret"][t.name]["resident_by_rank"], t.caps, strict=True))
            for mode in (PRICE_MODE_POST_THETA, PRICE_MODE_FROZEN_RANK1):
                row_m = sd_row["executable_regret"][mode][t.name]
                assert all(r <= c for r, c in zip(row_m["resident_by_rank"], t.caps, strict=True))
                # Under the exact solver, menu regret is an exact lower bound on executable regret and >= 0.
                if solver == "exact":
                    assert sd_row["menu_regret"][t.name]["regret_pct"] >= -1e-9
                    assert row_m["regret_pct"] + 1e-9 >= sd_row["menu_regret"][t.name]["regret_pct"]
                else:
                    # Lagrangian is a fast primal heuristic; greedy polish keeps any small-grid duality gap tiny.
                    assert row_m["regret_pct"] + 0.5 >= sd_row["menu_regret"][t.name]["regret_pct"]


def test_masked_replay_cli_end_to_end_from_json_files(tmp_path):
    """Exercise tools/pact_sparse_replay.py CLI directly on schema-exact sensitivity.json + schedule.json."""
    from prismaquant.pqx_schedule import PQX_BYTE_SCOPE, pqx_cohorts, validate_pqx_assignment

    oracle, _, _ = _synthetic_world(n_layers=4, n_experts=8, rungs=RUNGS4, noise_sigma=0.02, unseen_experts=(7,))
    rungs = RUNGS4
    fmts = [format_urtq_name(q // 256 if q % 256 == 0 else q / 256, allow_v11=False) for q in rungs]
    proj_suffix = {"down": "w2", "gate": "w1", "up": "w3"}
    clean = dict(rel_frob=0.1, max_row_rel_frob=1.0, reasons=[])

    # Serialize sensitivity.json with exact routing_evidence matching pqx_b2_pool.
    per_unit = {}
    unit_exposure = {}
    stacks_ev = {}
    units_meta = {
        "model.layers.0.self_attn.q_proj": dict(
            structure="dense", in_features=128, out_features=128, tp_axis="replicated",
        )
    }

    for layer in oracle.layers:
        stack = f"model.layers.{layer}.mlp.experts"
        se = oracle._span_exposure[layer]
        sw = list(oracle._span_weights[layer])
        cells_meta, span_cell_b2 = [], []
        for pi, proj in enumerate(PROJS):
            for ri, fmt in enumerate(fmts):
                cells_meta.append([proj, fmt])
                span_cell_b2.append(oracle._span_cell_b2[layer][(pi, ri)].tolist())
        stacks_ev[stack] = dict(
            projections=list(PROJS),
            experts=list(range(8)),
            spans=[[0, 1], [1, 2], [2, 3]],
            span_weights=sw,
            span_exposure=se.astype(int).tolist(),
            cells=cells_meta,
            span_cell_b2=span_cell_b2,
        )
        for ei in range(8):
            for pi, proj in enumerate(PROJS):
                uk = f"{stack}.{ei}.{proj_suffix[proj]}"
                unit_exposure[uk] = int(oracle._exposure[layer][pi, ei])
                units_meta[uk] = dict(
                    structure="routed_moe",
                    in_features=128,
                    out_features=128,
                    moe_role=[stack, ei, proj],
                    tp_axis="replicated",
                )
                per_unit[uk] = {
                    fmt: dict(b2=float(oracle._raw_b2[layer][pi, ei, ri]), guard=clean)
                    for ri, fmt in enumerate(fmts)
                }

    must_understand = ["per_expert_mixed_k"]
    _, roles = pqx_cohorts(units_meta, True, compat_profile="extended", must_understand=must_understand)
    blocks = []

    # 1 dense block priced with exact validate_pqx_assignment bytes.
    dense_opts = []
    for ri, fmt in enumerate(fmts):
        asgn = {"model.layers.0.self_attn.q_proj": fmt}
        w_b, r_b = validate_pqx_assignment(
            asgn, units_meta, roles, True, 1, compat_profile="extended", must_understand=must_understand,
        )
        dense_opts.append(
            dict(assignment=asgn, loss=str(Fraction(0.05 * (4 - ri))), wire_bytes=w_b, resident_bytes=list(r_b))
        )
    blocks.append(dense_opts)

    # Realistic DSV4.1 cohort layout: (gate, up) block + (down,) block per expert, exact validated bytes.
    for layer in oracle.layers:
        stack = f"model.layers.{layer}.mlp.experts"
        for ei in range(8):
            for grp_projs in (("gate", "up"), ("down",)):
                grp_opts = []
                for ri, fmt in enumerate(fmts):
                    asgn = {f"{stack}.{ei}.{proj_suffix[p]}": fmt for p in grp_projs}
                    loss_val = sum(float(oracle._raw_b2[layer][PROJS.index(p), ei, ri]) for p in grp_projs)
                    w_b, r_b = validate_pqx_assignment(
                        asgn, units_meta, roles, True, 1, compat_profile="extended", must_understand=must_understand,
                    )
                    grp_opts.append(
                        dict(assignment=asgn, loss=str(Fraction(loss_val)), wire_bytes=w_b, resident_bytes=list(r_b))
                    )
                blocks.append(grp_opts)

    sens_path = tmp_path / "sensitivity.json"
    sens_path.write_text(
        json.dumps(
            dict(
                per_unit=per_unit,
                routing_evidence=dict(
                    schema=ROUTING_EVIDENCE_SCHEMA,
                    evidence_kind=ROUTING_EVIDENCE_KIND,
                    unit_exposure=unit_exposure,
                    stacks=stacks_ev,
                ),
            )
        ),
        encoding="utf-8",
    )

    schedule_doc = dict(
        lane="pqx",
        byte_scope=PQX_BYTE_SCOPE,
        gated=True,
        compat_profile="extended",
        must_understand=must_understand,
        fixed=dict(fixed_wire=1024, fixed_resident=[1024]),
        fixed_resident=[1024],
        fixed_wire=1024,
        units=units_meta,
        blocks=blocks,
        routing_prior=dict(
            schema=ROUTING_PRIOR_SCHEMA,
            source=ROUTING_PRIOR_SOURCE,
            evidence_kind=ROUTING_EVIDENCE_KIND,
            beta=DEFAULT_ROUTING_PRIOR_BETA,
            stacks={},
        ),
    )
    sched_path = tmp_path / "schedule.json"
    sched_path.write_text(json.dumps(schedule_doc), encoding="utf-8")

    # Compute exact feasible midpoint resident cap (between all-min and all-max rungs) via load_replay_target.
    probe_t = load_replay_target("tp1", schedule_doc, [10_000_000])
    min_b = probe_t.fixed_resident[0] + int(probe_t.dense_blocks[0][0][:, 0].min()) + sum(
        int(probe_t.routed_resident_bytes[l][:, 0, 0].sum()) for l in probe_t.layers
    )
    max_b = probe_t.fixed_resident[0] + int(probe_t.dense_blocks[0][0][:, 0].max()) + sum(
        int(probe_t.routed_resident_bytes[l][:, -1, 0].sum()) for l in probe_t.layers
    )
    mid_cap = (min_b + max_b) // 2
    assert min_b < mid_cap < max_b

    for solver in ("lagrangian", "exact"):
        out_path = tmp_path / f"replay_report_{solver}.json"
        rc = replay_main(
            [
                "--sensitivity", str(sens_path),
                "--target", f"tp1={sched_path}:{mid_cap}",
                "--anchors", "384",
                "--panel-certainty", "2",
                "--panel-random", "2",
                "--seeds", "11,22",
                "--price-mode", "both",
                "--solver", solver,
                "--output", str(out_path),
            ]
        )
        assert rc == 0
        rep = json.loads(out_path.read_text(encoding="utf-8"))
        assert rep["schema"] == REPORT_SCHEMA
        assert rep["cost_gate"]["passed"] is True
        assert set(rep["aggregate"]["executable_regret_pct"]) == {PRICE_MODE_POST_THETA, PRICE_MODE_FROZEN_RANK1}
        assert "tp1" in rep["aggregate"]["menu_regret_pct"]
        assert probe_t.tier_rungs == RUNGS4 and probe_t.layers == (0, 1, 2, 3)
