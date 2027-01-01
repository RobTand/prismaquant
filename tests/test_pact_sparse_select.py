"""Tests for target-driven sparse interpolated PACT selection, manifest packing, and masked replay (#6635)."""
from __future__ import annotations

import copy
from dataclasses import replace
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
    MAX_EXPERTS_PER_UNIT_CEILING,
    MAX_UNIT_SECONDS_CEILING,
    PRICE_MODE_FROZEN_RANK1,
    PRICE_MODE_POST_THETA,
    PackerConfig,
    SparsePanelConfig,
    Wave0LayerEvidence,
    Wave0Panel,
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
from prismaquant.urtq_names import MXL1_TOKEN, format_urtq_name
from tools.pact_sparse_replay import (
    ORACLE_REFERENCE_BASIS,
    REPORT_SCHEMA,
    MaskedReplayOracle,
    ReplayTarget,
    load_replay_target,
    main as replay_main,
    run_masked_replay,
    solve_target,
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
    truth_loss_exact = {}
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

        l_clean = np.where(adm_ex, l_mat, 0.0)
        l_exact = np.empty((n_e, n_k), dtype=object)
        for ei in range(n_e):
            for ri in range(n_k):
                l_exact[ei, ri] = Fraction(float(l_clean[ei, ri])) if adm_ex[ei, ri] else Fraction(0)
        truth_loss[layer] = l_clean
        truth_loss_exact[layer] = l_exact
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
    dense_loss_exact = ((Fraction("0.05"), Fraction("0.01")),)

    return ReplayTarget(
        name=name,
        n_ranks=n_ranks,
        caps=(cap_per_rank,) * n_ranks,
        fixed_resident=(1024,) * n_ranks,
        layers=oracle.layers,
        experts_by_layer=oracle.experts_by_layer,
        tier_rungs=rungs,
        routed_truth_loss=truth_loss,
        routed_truth_loss_exact=truth_loss_exact,
        routed_resident_bytes=res_bytes,
        routed_owners=owners,
        routed_admitted_truth=admitted_e,
        dense_blocks=dense_blocks,
        dense_loss_exact=dense_loss_exact,
        dense_raw_blocks=tuple(dense_raw),
        scope_digest="0" * 64,
        allow_v11=False,
        routing_prior_beta=oracle.beta,
    )


def test_select_wave0_panel_active_only_deterministic_and_inclusion_checks():
    exposures = {
        0: np.array([10.0, 50.0, 50.0, 5.0, 0.0, 20.0]),  # expert 4 has zero exposure!
        1: np.array([[1.0, 9.0, 3.0, 7.0], [1.0, 9.0, 3.0, 7.0]]),
    }
    cfg = SparsePanelConfig(anchor_rungs=(384,), panel_certainty=2, panel_random=2, seed=42)
    p_fwd = select_wave0_panel(exposures, RUNGS4, cfg)
    p_rev = select_wave0_panel({1: exposures[1], 0: exposures[0]}, RUNGS4, cfg)
    assert p_fwd == p_rev
    # Layer 0 top-2 active experts are 1 and 2 (tied at 50.0); expert 4 (zero exposure) NEVER enters panel!
    assert p_fwd.certainty_experts[0] == (1, 2)
    assert len(p_fwd.random_experts[0]) == 2
    assert 4 not in p_fwd.certainty_experts[0] and 4 not in p_fwd.random_experts[0]
    assert set(p_fwd.certainty_experts[0]).isdisjoint(p_fwd.random_experts[0])
    # Layer 1 has 4 active experts -> certainty 2 + random 2 covers all 4 active experts (exact census).
    assert set(p_fwd.certainty_experts[1]) | set(p_fwd.random_experts[1]) == {0, 1, 2, 3}

    # Edge case: exact active census with panel_random=0 is valid (unseen expert excluded from active strata).
    census_cfg = SparsePanelConfig(anchor_rungs=(384,), panel_certainty=3, panel_random=0, seed=7)
    p_small = select_wave0_panel({0: np.array([3.0, 1.0, 2.0, 0.0])}, RUNGS4, census_cfg)
    assert p_small.certainty_experts[0] == (0, 1, 2)
    assert p_small.random_experts[0] == ()

    # Non-census with panel_random=0 must fail closed (zero inclusion probability for remaining active experts).
    bad_cfg = SparsePanelConfig(anchor_rungs=(384,), panel_certainty=2, panel_random=0, seed=7)
    with pytest.raises(ValueError, match="positive inclusion probability"):
        select_wave0_panel({0: np.array([3.0, 1.0, 2.0, 0.5, 0.0])}, RUNGS4, bad_cfg)

    # A capture hit can have zero B2 exposure. It must not count as a random draw.
    oracle, _, _ = _synthetic_world(n_layers=1, n_experts=6, rungs=RUNGS4, noise_sigma=0.04, unseen_experts=(5,))
    capture_panel = Wave0Panel(
        layers=(0,),
        experts_by_layer={0: (0, 1, 2, 3, 4, 5)},
        certainty_experts={0: (0, 1)},
        random_experts={0: (2, 5)},  # unseen expert 5!
        tier_rungs=RUNGS4,
        anchor_rungs=(384,),
        seed=1,
    )
    cfg = SparsePanelConfig(anchor_rungs=(384,), panel_certainty=2, panel_random=2, seed=1, use_depth_eb=False)
    active = replace(capture_panel, random_experts={0: (2,)})
    expected = fit_wave0_surface(oracle.reveal_wave0(active), RUNGS4, cfg)
    for panel in (capture_panel, replace(active, certainty_experts={0: (0, 1, 5)})):
        got = fit_wave0_surface(oracle.reveal_wave0(panel), RUNGS4, cfg)
        np.testing.assert_array_equal(got.s_tilde[0], expected.s_tilde[0])
        np.testing.assert_array_equal(got.frozen_planned_b2[0], expected.frozen_planned_b2[0])
    with pytest.raises(ValueError, match="zero inclusion probability"):
        fit_wave0_surface(oracle.reveal_wave0(replace(active, random_experts={0: (5,)})), RUNGS4, cfg)

    no_rand_panel = Wave0Panel(
        layers=(0,),
        experts_by_layer={0: (0, 1, 2, 3, 4, 5)},
        certainty_experts={0: (0, 1)},
        random_experts={0: ()},
        tier_rungs=RUNGS4,
        anchor_rungs=(384,),
        seed=1,
    )
    with pytest.raises(ValueError, match="zero inclusion probability"):
        fit_wave0_surface(
            oracle.reveal_wave0(no_rand_panel),
            RUNGS4,
            SparsePanelConfig(anchor_rungs=(384,), panel_certainty=2, panel_random=0, seed=1, use_depth_eb=False),
        )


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
        assert (~av_nan[layer]).any() and np.isnan(p_nan[layer][~av_nan[layer]]).all()
        np.testing.assert_array_equal(p_nan[layer], p_huge[layer])
        assert np.array_equal(av_nan[layer], av_huge[layer])
        assert np.array_equal(th_nan[layer], th_huge[layer])


def test_horvitz_thompson_exact_fraction_oracle_all_subsets_and_false_zero_var_guard():
    """Verify HT s_hat and variance against exact Fractions across ALL active subsets via fit_wave0_surface."""
    # Single layer, 8 experts: 7 active + 1 unseen (expert 7); 2 certainty + 3 random out of N_rand_active = 5 -> C(5, 3) = 10.
    oracle, _, _ = _synthetic_world(
        n_layers=1, n_experts=8, rungs=RUNGS4, noise_sigma=0.06,
        unseen_experts=(7,), escaped_cells=((0, 0, 4, 2),),
    )
    v_pe = oracle._exposure[0]
    b_raw = oracle._raw_b2[0]
    adm_p = oracle._admitted_proj[0]
    exposures = oracle.layer_exposures()

    cfg = SparsePanelConfig(anchor_rungs=(384,), panel_certainty=2, panel_random=3, seed=5, use_depth_eb=False)
    panel = select_wave0_panel(exposures, RUNGS4, cfg)
    cert = list(panel.certainty_experts[0])
    assert 7 not in cert and 7 not in panel.random_experts[0]
    rem_active = [e for e in range(7) if e not in cert]
    assert len(rem_active) == 5
    n_rand_pop, m_rand = 5, 3
    w_rand = Fraction(n_rand_pop, m_rand)

    # Call fit_wave0_surface directly on EVERY ONE of the C(5, 3) = 10 active random subsets!
    pi_check, ri_check = 0, 2  # contains guard escape at expert 4!
    mean_ty, mean_tx = Fraction(0), Fraction(0)
    theta_ref = None
    subsets = list(combinations(rem_active, m_rand))
    for sub in subsets:
        p_sub = Wave0Panel(
            layers=(0,),
            experts_by_layer={0: tuple(range(8))},
            certainty_experts={0: tuple(cert)},
            random_experts={0: tuple(sub)},
            tier_rungs=RUNGS4,
            anchor_rungs=(384,),
            seed=5,
        )
        surf_sub = fit_wave0_surface(oracle.reveal_wave0(p_sub), RUNGS4, cfg)
        theta_f = [Fraction(float(x)) for x in surf_sub.theta_wave0[0]]
        if theta_ref is None:
            theta_ref = theta_f
        else:
            assert theta_f == theta_ref  # C_0 anchor theta_wave0 is invariant to random panel draw!

        for pi in range(len(PROJS)):
            for ri in (0, 2, 3):
                yc = [Fraction(float(b_raw[pi, e, ri])) if adm_p[pi, e, ri] and v_pe[pi, e] > 0 else Fraction(0) for e in cert]
                xc = [Fraction(float(v_pe[pi, e])) * theta_f[e] if adm_p[pi, e, ri] and v_pe[pi, e] > 0 else Fraction(0) for e in cert]
                yr = [Fraction(float(b_raw[pi, e, ri])) if adm_p[pi, e, ri] and v_pe[pi, e] > 0 else Fraction(0) for e in sub]
                xr = [Fraction(float(v_pe[pi, e])) * theta_f[e] if adm_p[pi, e, ri] and v_pe[pi, e] > 0 else Fraction(0) for e in sub]
                ty = sum(yc, Fraction(0)) + w_rand * sum(yr, Fraction(0))
                tx = sum(xc, Fraction(0)) + w_rand * sum(xr, Fraction(0))
                sh = ty / tx
                u_r = [y - sh * x for y, x in zip(yr, xr, strict=True)]
                u_bar = sum(u_r, Fraction(0)) / m_rand
                s2_u = sum((u - u_bar) ** 2 for u in u_r) / (m_rand - 1)
                fpc = Fraction(n_rand_pop - m_rand, n_rand_pop)
                var_log_exact = (Fraction(n_rand_pop * n_rand_pop) * fpc * s2_u / m_rand) / (ty * ty)
                assert math.isclose(float(surf_sub.s_hat[0][pi, ri]), float(sh), rel_tol=1e-12, abs_tol=1e-15)
                assert math.isclose(float(surf_sub.var_log_s[0][pi, ri]), float(var_log_exact), rel_tol=1e-11, abs_tol=1e-15)
                if pi == pi_check and ri == ri_check:
                    mean_ty += ty
                    mean_tx += tx

    true_ty = sum(Fraction(float(b_raw[pi_check, e, ri_check])) for e in range(7) if adm_p[pi_check, e, ri_check])
    true_tx = sum(Fraction(float(v_pe[pi_check, e])) * theta_ref[e] for e in range(7) if adm_p[pi_check, e, ri_check])
    assert mean_ty / len(subsets) == true_ty
    assert mean_tx / len(subsets) == true_tx

    # False-zero-variance guard (Opus P2-1):
    # (a) All random draws escaped on (proj 0, rung 2) -> certainty-only estimate must get var_log = 1.0, NOT 0.0!
    esc_all_rand = tuple((0, 0, e, 2) for e in panel.random_experts[0])
    o_a, _, _ = _synthetic_world(n_layers=1, n_experts=8, rungs=RUNGS4, noise_sigma=0.04, unseen_experts=(7,), escaped_cells=esc_all_rand)
    p_a = select_wave0_panel(o_a.layer_exposures(), RUNGS4, cfg)
    assert p_a.random_experts[0] == panel.random_experts[0]
    s_a = fit_wave0_surface(o_a.reveal_wave0(p_a), RUNGS4, cfg)
    assert bool(s_a.sampled_ok[0][0, 2])
    assert s_a.var_log_s[0][0, 2] == 1.0

    # (b) All certainty draws escaped AND only 1 random draw admitted on (proj 0, rung 2) -> var_log = 1.0, NOT 0.0!
    esc_single = tuple((0, 0, e, 2) for e in (*panel.certainty_experts[0], *panel.random_experts[0][1:]))
    o_b, _, _ = _synthetic_world(n_layers=1, n_experts=8, rungs=RUNGS4, noise_sigma=0.04, unseen_experts=(7,), escaped_cells=esc_single)
    p_b = select_wave0_panel(o_b.layer_exposures(), RUNGS4, cfg)
    s_b = fit_wave0_surface(o_b.reveal_wave0(p_b), RUNGS4, cfg)
    assert bool(s_b.sampled_ok[0][0, 2])
    assert s_b.var_log_s[0][0, 2] == 1.0


def test_depth_predictions_match_exact_weighted_line_in_either_order():
    from prismaquant.pact_sparse_surface import _depth_predictions

    # At depths -1, 0 and 1 the weights 1, 2 and 1 give orthogonal columns.
    x = np.array([[1., -1.], [1., 0.], [1., .5], [1., 1.]])
    r = Fraction(1e-8)
    intercept, slope = 12 / (4 + r), 2 / (2 + r)
    full = [float(intercept + z * slope) for z in (-1, 0, Fraction(1, 2), 1)]
    # Each end fold has determinant (3 + r)(1 + r) - 1. The middle fold is symmetric.
    det = (3 + r) * (1 + r) - 1
    loo = [float((10 + 8*r) / det), float(4 / (2 + r)), float((14 + 8*r) / det)]
    for step in (1, -1):
        cv, fitted = _depth_predictions(x, [0, 1, 3][::step], np.array([1., 4., 3.])[::step], np.array([1., .5, 1.]))
        np.testing.assert_array_equal(cv, loo[::step])
        np.testing.assert_array_equal(fitted, full)


def test_depth_eb_independent_numerical_oracle_and_imputation():
    """Independently verify LOO WLS trend, tau2, EB shrinkage, and unsampled-layer imputation to 1e-12."""
    # First discover layer 2's Wave-0 panel experts so we can escape ALL of them on (proj 0, rung 2) to trigger imputation.
    cfg = SparsePanelConfig(anchor_rungs=(384,), panel_certainty=2, panel_random=3, seed=23, use_depth_eb=True)
    o_probe, _, _ = _synthetic_world(n_layers=5, n_experts=12, rungs=RUNGS4, noise_sigma=0.06, unseen_experts=(11,))
    p_probe = select_wave0_panel(o_probe.layer_exposures(), RUNGS4, cfg)
    l2_panel = tuple(sorted(set(p_probe.certainty_experts[2]) | set(p_probe.random_experts[2])))
    esc_l2 = tuple((2, 0, e, 2) for e in l2_panel)

    oracle, _, _ = _synthetic_world(
        n_layers=5, n_experts=12, rungs=RUNGS4, noise_sigma=0.06, unseen_experts=(11,), escaped_cells=esc_l2,
    )
    panel = select_wave0_panel(oracle.layer_exposures(), RUNGS4, cfg)
    assert tuple(sorted(set(panel.certainty_experts[2]) | set(panel.random_experts[2]))) == l2_panel
    surf = fit_wave0_surface(oracle.reveal_wave0(panel), RUNGS4, cfg)
    assert surf.depth_eb_degree == 2
    assert not bool(surf.sampled_ok[2][0, 2])  # layer 2 unsampled on (proj 0, rung 2) -> imputed!

    # Independent quadratic depth-EB numerical oracle on (proj 0, rung 2) with nearest anchor rung 1 (384).
    layers = list(panel.layers)
    z = 2.0 * (np.array(layers, dtype=np.float64) - 0.0) / 4.0 - 1.0
    x_all = np.column_stack([np.ones_like(z), z, z ** 2])
    obs_idx = [0, 1, 3, 4]
    y_obs = np.array([math.log(surf.s_hat[l][0, 2]) - math.log(surf.s_hat[l][0, 1]) for l in obs_idx], dtype=np.float64)
    v_obs = np.array([max(float(surf.var_log_s[l][0, 2]), 1e-5) for l in obs_idx], dtype=np.float64)
    x_obs = x_all[obs_idx]
    ridge = 1e-8 * np.eye(3)

    m_cv = np.zeros(len(obs_idx))
    for j in range(len(obs_idx)):
        keep = [k for k in range(len(obs_idx)) if k != j]
        w = 1.0 / v_obs[keep]
        b = np.linalg.solve((x_obs[keep].T * w) @ x_obs[keep] + ridge, (x_obs[keep].T * w) @ y_obs[keep])
        m_cv[j] = float(x_obs[j] @ b)
    w_all = 1.0 / v_obs
    b_full = np.linalg.solve((x_obs.T * w_all) @ x_obs + ridge, (x_obs.T * w_all) @ y_obs)
    tau2 = max(1e-4, float(np.mean((y_obs - m_cv) ** 2 - v_obs)))

    for j, l in enumerate(obs_idx):
        lam = tau2 / (tau2 + v_obs[j])
        want = float(surf.s_hat[l][0, 1]) * math.exp(lam * y_obs[j] + (1.0 - lam) * m_cv[j])
        assert math.isclose(float(surf.s_tilde[l][0, 2]), want, rel_tol=1e-12, abs_tol=1e-15)
    want_l2 = float(surf.s_hat[2][0, 1]) * math.exp(float(x_all[2] @ b_full))
    assert math.isclose(float(surf.s_tilde[2][0, 2]), want_l2, rel_tol=1e-12, abs_tol=1e-15)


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


def test_guard_fallback_iterative_acquire_charge_and_fail_closed():
    """Guard fallback must iteratively acquire, charge, and probe every attempted rung in deterministic order."""
    panel = select_wave0_panel(
        {0: np.array([10.0, 8.0, 6.0, 4.0])},
        RUNGS6,
        SparsePanelConfig(anchor_rungs=(384,), panel_certainty=1, panel_random=1, seed=1),
    )
    non_panel = next(e for e in range(4) if e not in panel.certainty_experts[0] and e not in panel.random_experts[0])
    winners = [{0: (512,) * 4}]
    acq, kinds = plan_wave1_winners(panel, winners)
    # Only acquired cells can be True in admitted_acquired_by_layer; unmasked full-grid table must fail closed!
    with pytest.raises(ValueError, match="cannot be True on unacquired cells"):
        apply_guard_fallback(panel, acq, kinds, {0: np.ones((4, 6), dtype=bool)}, lambda _l, _e, _q: True)

    adm_acq = acq[0].copy()
    adm_acq[non_panel, 1] = False  # anchor 384 escaped
    adm_acq[non_panel, 2] = False  # winner 512 escaped

    # Case A: 640 escapes too, 768 passes -> BOTH 640 and 768 are probed, acquired, and charged!
    probed_a: list[tuple[int, int, int]] = []

    def probe_a(layer: int, ex: int, q: int) -> bool:
        probed_a.append((layer, ex, q))
        return q == 768

    acq2, kinds2, added_a = apply_guard_fallback(panel, acq, kinds, {0: adm_acq}, probe_a)
    assert probed_a == [(0, non_panel, 640), (0, non_panel, 768)]
    assert added_a == [(0, non_panel, 640), (0, non_panel, 768)]
    assert bool(acq2[0][non_panel, 3]) and bool(acq2[0][non_panel, 4])
    assert not bool(acq2[0][non_panel, 5])  # never probes 896 after 768 succeeds
    assert kinds2[0][(non_panel, 640)] == "guard_fallback"
    assert kinds2[0][(non_panel, 768)] == "guard_fallback"

    # Case B: all higher rungs (640, 768, 896) escape, lower rung 256 passes -> all 4 attempts charged in order!
    probed_b: list[tuple[int, int, int]] = []

    def probe_b(layer: int, ex: int, q: int) -> bool:
        probed_b.append((layer, ex, q))
        return q == 256

    acq3, kinds3, added_b = apply_guard_fallback(panel, acq, kinds, {0: adm_acq}, probe_b)
    assert probed_b == [(0, non_panel, 640), (0, non_panel, 768), (0, non_panel, 896), (0, non_panel, 256)]
    assert added_b == probed_b
    assert all(kinds3[0][(non_panel, q)] == "guard_fallback" for q in (640, 768, 896, 256))
    assert bool(acq3[0][non_panel, 0])

    # Case C: ALL unacquired rungs escape -> fails closed!
    with pytest.raises(ValueError, match="no admitted rung exists for guard fallback"):
        apply_guard_fallback(panel, acq, kinds, {0: adm_acq}, lambda _l, _e, _q: False)


def test_selective_encode_manifest_packing_fill_and_fail_closed_validation():
    """Verify ceilings, recomputed timing, cells_by_kind provenance, Wave-0 completeness, and fill accounting."""
    with pytest.raises(ValueError, match="exceeds hard ceiling"):
        PackerConfig(max_unit_seconds=MAX_UNIT_SECONDS_CEILING + 1.0)
    with pytest.raises(ValueError, match="exceeds hard ceiling"):
        PackerConfig(max_experts_per_unit=MAX_EXPERTS_PER_UNIT_CEILING + 1)

    exposures = {0: np.linspace(100.0, 10.0, 40), 1: np.linspace(90.0, 5.0, 40)}
    cfg = SparsePanelConfig(anchor_rungs=(384, 768), panel_certainty=4, panel_random=4, seed=13)
    panel = select_wave0_panel(exposures, RUNGS6, cfg)

    rate_model = {256: 6.0, 384: 7.0, 512: 8.0, 640: 9.0, 768: 10.0, 896: 12.0}
    packer = PackerConfig(
        max_unit_seconds=555.0,
        base_overhead_seconds=15.0,
        seconds_per_expert_rung=rate_model,
        max_experts_per_unit=16,
        preferred_expert_multiple=8,
        allow_fill=False,
    )
    w0_req = {layer: panel.cell_kind_map(layer) for layer in panel.layers}
    m0 = build_selective_encode_manifest(wave=0, panel=panel, requested_cells_by_layer=w0_req, packer=packer)
    validate_selective_encode_manifest(m0)
    assert m0["schema"] == MANIFEST_SCHEMA
    assert len(manifest_sha256(m0)) == 64
    assert m0["packer"]["seconds_per_expert_rung"] == {str(q): float(s) for q, s in rate_model.items()}
    assert m0["panel"]["0"]["expert_ids"] == list(range(40))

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
        assert len(u["experts"]) % 8 == 0
        assert sum(len(v) for v in u["cells_by_kind"].values()) == u["expert_rungs"]

    # Wave 1 with allow_fill=True coalesces small distinct rate groups and labels/charges fill cells explicitly.
    non_panel_0 = [e for e in range(40) if e not in panel.certainty_experts[0] and e not in panel.random_experts[0]]
    w1_req = {
        0: {
            (non_panel_0[0], 256): "winner",
            (non_panel_0[1], 512): "winner",
            (non_panel_0[2], 640): "guard_fallback",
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
    assert cs1["selected_expert_rungs"] == 3
    assert cs1["fill_expert_rungs"] == 6
    assert cs1["charged_expert_rungs"] == 9
    assert cs1["charged_leaf_cells"] == 27
    assert cs1["cell_counts_expert_rungs"]["winner"] == 2
    assert cs1["cell_counts_expert_rungs"]["guard_fallback"] == 1
    assert cs1["cell_counts_expert_rungs"]["fill"] == 6
    assert m1["units"][0]["cells_by_kind"]["guard_fallback"] == [[non_panel_0[2], 640]]
    fill_masks = extract_fill_mask_by_layer(m1, panel)
    assert int(fill_masks[0].sum()) == 6 and int(fill_masks[1].sum()) == 0

    # extract_fill_mask_by_layer must reject panel mismatch (seed / layer / expert_ids).
    other_panel = select_wave0_panel(
        exposures, RUNGS6, SparsePanelConfig(anchor_rungs=(384, 768), panel_certainty=4, panel_random=4, seed=99),
    )
    with pytest.raises(ValueError, match="panel_seed disagrees"):
        extract_fill_mask_by_layer(m1, other_panel)

    # Fail-closed validation checks on tampered manifests:
    # 1. Hard ceilings above 555s or 16 experts rejected even in manifest packer header.
    bad_ceil_sec = copy.deepcopy(m0)
    bad_ceil_sec["packer"]["max_unit_seconds"] = 600.0
    with pytest.raises(ValueError, match="exceeds hard ceiling"):
        validate_selective_encode_manifest(bad_ceil_sec)

    bad_ceil_exp = copy.deepcopy(m0)
    bad_ceil_exp["packer"]["max_experts_per_unit"] = 32
    with pytest.raises(ValueError, match="exceeds hard ceiling"):
        validate_selective_encode_manifest(bad_ceil_exp)

    # 2. Spoofed low predicted_seconds with matching cost_summary totals MUST fail recomputation check!
    spoof_time = copy.deepcopy(m1)
    spoof_time["units"][0]["predicted_seconds"] = 1.0
    spoof_time["cost_summary"]["total_predicted_seconds"] = 1.0
    spoof_time["cost_summary"]["max_unit_predicted_seconds"] = 1.0
    with pytest.raises(ValueError, match="disagrees with recomputed"):
        validate_selective_encode_manifest(spoof_time)

    # 3. Incomplete Wave-0 coverage must fail closed!
    bad_incomplete = copy.deepcopy(m0)
    dropped = bad_incomplete["units"].pop()
    bad_incomplete["cost_summary"]["unit_count"] -= 1
    bad_incomplete["cost_summary"]["selected_expert_rungs"] -= dropped["expert_rungs"]
    bad_incomplete["cost_summary"]["charged_expert_rungs"] -= dropped["expert_rungs"]
    with pytest.raises(ValueError, match="Wave-0 manifest covers"):
        validate_selective_encode_manifest(bad_incomplete)

    # 4. Swapped non-fill provenance in Wave-0 must fail closed!
    bad_prov = copy.deepcopy(m0)
    u0 = next(u for u in bad_prov["units"] if "anchor" in u["cells_by_kind"] and "panel_certainty" in u["cells_by_kind"])
    a_cell = u0["cells_by_kind"]["anchor"][0]
    p_cell = u0["cells_by_kind"]["panel_certainty"][0]
    u0["cells_by_kind"]["anchor"] = sorted([p_cell, *u0["cells_by_kind"]["anchor"][1:]])
    u0["cells_by_kind"]["panel_certainty"] = sorted([a_cell, *u0["cells_by_kind"]["panel_certainty"][1:]])
    with pytest.raises(ValueError, match="Wave-0 cell .* labeled"):
        validate_selective_encode_manifest(bad_prov)

    # 5. Wave-1 overlapping a Wave-0 anchor cell must fail closed!
    w1_overlap = copy.deepcopy(m1)
    u1 = w1_overlap["units"][0]
    u1["rates_q256"] = sorted({*u1["rates_q256"], 384})
    added_pairs = [[ex, 384] for ex in u1["experts"]]
    u1["cells_by_kind"]["winner"] = sorted([*u1["cells_by_kind"].get("winner", []), *added_pairs])
    u1["cell_counts_by_kind"]["winner"] = len(u1["cells_by_kind"]["winner"])
    u1["expert_rungs"] = len(u1["experts"]) * len(u1["rates_q256"])
    u1["leaf_cells"] = u1["expert_rungs"] * w1_overlap["projections_per_expert"]
    with pytest.raises(ValueError, match="overlaps Wave-0"):
        validate_selective_encode_manifest(w1_overlap)

    # 6. Unknown expert ID outside panel.expert_ids must fail closed!
    bad_ex = copy.deepcopy(m1)
    bad_ex["units"][0]["experts"][-1] = 999
    with pytest.raises(ValueError, match="outside panel"):
        validate_selective_encode_manifest(bad_ex)

    # 7. Mismatched leaf_cells / duplicate cells / tampered cost_summary fail closed.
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


def test_masked_replay_multi_target_tp1_and_ep2_exact_and_lagrangian_comparison():
    """Compare exact vs lagrangian directly on identical TP1+EP2 seeds with zero tolerance slack on exact invariants."""
    oracle, _, _ = _synthetic_world(
        n_layers=4, n_experts=12, rungs=RUNGS4, noise_sigma=0.03, unseen_experts=(11,),
    )
    tp1 = _build_replay_target_from_oracle(oracle, name="tp1", n_ranks=1, cap_per_rank=265_000)
    ep2 = _build_replay_target_from_oracle(oracle, name="ep2", n_ranks=2, cap_per_rank=152_000)

    rep_exact = run_masked_replay(
        oracle,
        [tp1, ep2],
        anchor_rungs=(384,),
        panel_certainty=3,
        panel_random=3,
        seeds=(101, 202),
        price_modes=(PRICE_MODE_POST_THETA, PRICE_MODE_FROZEN_RANK1),
        use_depth_eb=True,
        solver="exact",
        oracle_solver="exact",
        max_charged_fraction=0.90,
        max_regret_pct=5.0,
    )
    rep_lag = run_masked_replay(
        oracle,
        [tp1, ep2],
        anchor_rungs=(384,),
        panel_certainty=3,
        panel_random=3,
        seeds=(101, 202),
        price_modes=(PRICE_MODE_POST_THETA, PRICE_MODE_FROZEN_RANK1),
        use_depth_eb=True,
        solver="lagrangian",
        oracle_solver="exact",
        max_charged_fraction=0.90,
        max_regret_pct=5.0,
    )

    for rep in (rep_exact, rep_lag):
        assert rep["schema"] == REPORT_SCHEMA
        assert rep["provenance"]["oracle_reference_basis"] == ORACLE_REFERENCE_BASIS
        assert rep["cost_gate"]["status"] == "PASS"
        assert rep["cost_gate"]["passed"] is True
        assert len(rep["seeds"]) == 2
        assert rep["config"]["oracle_solver"] == "exact"

    # Both runs share the exact same full-grid exact oracle baseline!
    for t in (tp1, ep2):
        assert rep_exact["oracle"][t.name]["truth_loss"] == rep_lag["oracle"][t.name]["truth_loss"]
        assert rep_exact["oracle"][t.name]["resident_by_rank"] == rep_lag["oracle"][t.name]["resident_by_rank"]

    for sd_e, sd_l in zip(rep_exact["seeds"], rep_lag["seeds"], strict=True):
        assert sd_e["cost"]["charged_leaf_cells"] == 3 * sd_e["cost"]["charged_expert_rungs"]
        assert sd_l["cost"]["charged_leaf_cells"] == 3 * sd_l["cost"]["charged_expert_rungs"]
        for t in (tp1, ep2):
            assert all(r <= c for r, c in zip(sd_e["menu_regret"][t.name]["resident_by_rank"], t.caps, strict=True))
            assert all(r <= c for r, c in zip(sd_l["menu_regret"][t.name]["resident_by_rank"], t.caps, strict=True))
            # Exact solver mathematical invariants: menu >= 0 and exec >= menu (to floating-point rounding 1e-9).
            assert sd_e["menu_regret"][t.name]["regret_pct"] >= -1e-9
            # Lagrangian menu/exec truth losses cannot beat the exact full-grid oracle!
            assert sd_l["menu_regret"][t.name]["regret_pct"] >= -1e-9
            for mode in (PRICE_MODE_POST_THETA, PRICE_MODE_FROZEN_RANK1):
                row_e = sd_e["executable_regret"][mode][t.name]
                row_l = sd_l["executable_regret"][mode][t.name]
                assert all(r <= c for r, c in zip(row_e["resident_by_rank"], t.caps, strict=True))
                assert all(r <= c for r, c in zip(row_l["resident_by_rank"], t.caps, strict=True))
                assert row_e["regret_pct"] + 1e-9 >= sd_e["menu_regret"][t.name]["regret_pct"]
                assert row_l["regret_pct"] >= -1e-9


def test_replay_gates_identity_checks_non_affine_and_zero_loss_regret():
    """Verify exact-oracle gate requirement, thresholds_unset status, identity checks, non-affine refusal, and zero-loss inf."""
    oracle, _, _ = _synthetic_world(n_layers=2, n_experts=6, rungs=RUNGS4, noise_sigma=0.02, unseen_experts=(5,))
    tp1 = _build_replay_target_from_oracle(oracle, name="tp1", n_ranks=1, cap_per_rank=80_000)

    # 1. max_regret_pct with heuristic oracle_solver='lagrangian' must fail closed!
    with pytest.raises(ValueError, match="requires oracle_solver='exact'"):
        run_masked_replay(
            oracle, [tp1], anchor_rungs=(384,), panel_certainty=2, panel_random=2,
            seeds=(1,), solver="lagrangian", oracle_solver="lagrangian", max_regret_pct=5.0,
        )

    # 2. Omitting both thresholds reports status='thresholds_unset', never vacuous 'PASS'.
    rep_unset = run_masked_replay(
        oracle, [tp1], anchor_rungs=(384,), panel_certainty=2, panel_random=2, seeds=(1,), solver="exact",
    )
    assert rep_unset["cost_gate"]["status"] == "thresholds_unset"
    assert rep_unset["cost_gate"]["passed"] is True

    # 3. Duplicate target names fail closed.
    with pytest.raises(ValueError, match="duplicate target name"):
        run_masked_replay(oracle, [tp1, tp1], anchor_rungs=(384,), panel_certainty=2, panel_random=2, seeds=(1,))

    # 4. Mismatched experts_by_layer fails closed.
    bad_ex_t = ReplayTarget(**(tp1.__dict__ | {"experts_by_layer": {0: (10, 11, 12, 13, 14, 15), 1: tp1.experts_by_layer[1]}}))
    with pytest.raises(ValueError, match="experts_by_layer differs"):
        run_masked_replay(oracle, [bad_ex_t], anchor_rungs=(384,), panel_certainty=2, panel_random=2, seeds=(1,))

    # 5. Mismatched b2_probes against oracle sensitivity metadata fails closed.
    oracle_p2 = copy.copy(oracle)
    oracle_p2.b2_probes = 2
    with pytest.raises(ValueError, match="disagrees with sensitivity metadata"):
        run_masked_replay(oracle_p2, [tp1], anchor_rungs=(384,), panel_certainty=2, panel_random=2, seeds=(1,), b2_probes=1)

    # 6. Mismatched schedule guard admission mask fails closed.
    bad_adm = {l: m.copy() for l, m in tp1.routed_admitted_truth.items()}
    bad_adm[0][0, 0] = False
    bad_adm_t = ReplayTarget(**(tp1.__dict__ | {"routed_admitted_truth": bad_adm}))
    with pytest.raises(ValueError, match="guard-admission mask differs"):
        run_masked_replay(oracle, [bad_adm_t], anchor_rungs=(384,), panel_certainty=2, panel_random=2, seeds=(1,))

    # 7. Exact solver refuses non-uniform and non-affine resident bytes (shared check_owner_slot_affine parity!).
    nonunif_bytes = {l: b.copy() for l, b in tp1.routed_resident_bytes.items()}
    nonunif_bytes[0][:, 2, 0] += 137  # layer 0 diverges from layer 1 at slot 2
    nonunif_t = ReplayTarget(**(tp1.__dict__ | {"routed_resident_bytes": nonunif_bytes}))
    with pytest.raises(ValueError, match="non-uniform expert bytes"):
        solve_target(nonunif_t, nonunif_t.routed_truth_loss_exact, nonunif_t.routed_admitted_truth, solver="exact")

    nonaff_bytes = {l: b.copy() for l, b in tp1.routed_resident_bytes.items()}
    for l in nonaff_bytes:
        nonaff_bytes[l][:, 2, 0] += 137  # uniform across experts, but breaks affine linearity across slots!
    nonaff_t = ReplayTarget(**(tp1.__dict__ | {"routed_resident_bytes": nonaff_bytes}))
    with pytest.raises(ValueError, match="non-affine|not linear"):
        solve_target(nonaff_t, nonaff_t.routed_truth_loss_exact, nonaff_t.routed_admitted_truth, solver="exact")

    # 8. Zero-loss oracle baseline: positive loss yields +inf regret and fails max_regret_pct!
    # Make rung 0 (256) zero-loss on truth + dense opt 1 zero-loss, while Wave-0 predictions prefer rung 3 (768).
    zero_exact = {}
    zero_float = {}
    for l in oracle.layers:
        le = np.empty((6, 4), dtype=object)
        for ei in range(6):
            for ri in range(4):
                le[ei, ri] = Fraction(0) if ri == 0 else Fraction(1, 10)
        zero_exact[l] = le
        zero_float[l] = np.array([[float(le[ei, ri]) for ri in range(4)] for ei in range(6)], dtype=np.float64)
    dense_raw_z = [
        [
            dict(assignment={"dense.0": "URTQ1_KA2_M0000"}, loss="0.05", resident_bytes=[2048]),
            dict(assignment={"dense.0": "URTQ1_KA3_M0000"}, loss="0", resident_bytes=[4096]),
        ]
    ]
    zero_t = ReplayTarget(
        **(
            tp1.__dict__
            | {
                "caps": (1_000_000,),
                "routed_truth_loss": zero_float,
                "routed_truth_loss_exact": zero_exact,
                "dense_blocks": ((np.array([[2048], [4096]], dtype=np.int64), np.array([0.05, 0.0], dtype=np.float64)),),
                "dense_loss_exact": ((Fraction("0.05"), Fraction(0)),),
                "dense_raw_blocks": tuple(dense_raw_z),
            }
        )
    )
    rep_zero = run_masked_replay(
        oracle, [zero_t], anchor_rungs=(384,), panel_certainty=2, panel_random=2,
        seeds=(1,), solver="exact", oracle_solver="exact", max_regret_pct=5.0,
    )
    assert rep_zero["oracle"]["tp1"]["truth_loss"] == 0.0
    assert math.isinf(rep_zero["seeds"][0]["executable_regret"][PRICE_MODE_POST_THETA]["tp1"]["regret_pct"])
    assert rep_zero["cost_gate"]["status"] == "FAIL"
    assert rep_zero["cost_gate"]["passed"] is False


def test_wave1_planning_excludes_wave0_observed_escape():
    """A cell observed to escape in Wave 0 must be excluded from Wave-1 winner planning."""
    # Find a non-panel active expert in layer 0 for seed=1 with anchor_rungs=(384, 768).
    cfg = SparsePanelConfig(anchor_rungs=(384, 768), panel_certainty=2, panel_random=2, seed=1)
    o_probe, _, _ = _synthetic_world(n_layers=2, n_experts=8, rungs=RUNGS4, noise_sigma=0.02, unseen_experts=(7,))
    p_probe = select_wave0_panel(o_probe.layer_exposures(), RUNGS4, cfg)
    non_panel = next(e for e in range(7) if e not in p_probe.certainty_experts[0] and e not in p_probe.random_experts[0])

    # Escape anchor rung 768 (idx 3) on non_panel in layer 0 -> observed in Wave 0!
    # Under huge cap, Wave-0 predictions strictly prefer rung 768; excluding the known Wave-0 escape
    # forces Wave-1 to acquire rung 512 (next best!) for non_panel instead of picking escaped 768.
    oracle, _, _ = _synthetic_world(
        n_layers=2, n_experts=8, rungs=RUNGS4, noise_sigma=0.02, unseen_experts=(7,),
        escaped_cells=((0, 0, non_panel, 3),),
    )
    tp1 = _build_replay_target_from_oracle(oracle, name="tp1", n_ranks=1, cap_per_rank=1_000_000)
    rep = run_masked_replay(
        oracle, [tp1], anchor_rungs=(384, 768), panel_certainty=2, panel_random=2,
        seeds=(1,), solver="exact", oracle_solver="exact",
    )
    # Wave-1 must have acquired exactly 1 extra cell: (layer 0, non_panel, 512)!
    cost = rep["seeds"][0]["cost"]
    assert cost["wave1_charged_expert_rungs"] == 1
    assert cost["guard_fallback_expert_rungs"] == 0
    assert rep["seeds"][0]["menu_regret"]["tp1"]["regret_pct"] <= 1e-9


def test_exact_solver_pp2_rank_partitioned_and_production_parity():
    """Verify shared solve_joint_from_curves PP2 rank-partitioned path against brute-force enumeration."""
    oracle, _, _ = _synthetic_world(n_layers=2, n_experts=4, rungs=RUNGS4, noise_sigma=0.02, unseen_experts=())
    rungs = RUNGS4
    step = math.gcd(*(q - rungs[0] for q in rungs[1:]))
    slots = [(q - rungs[0]) // step for q in rungs]

    # PP2 topology: layer 0 on rank 0, layer 1 on rank 1; one single-rank dense block per rank!
    truth_exact, truth_f, res_bytes, owners, adm = {}, {}, {}, {}, {}
    for layer in (0, 1):
        own = (layer,)
        owners[layer] = (own,) * 4
        adm[layer] = np.ones((4, 4), dtype=bool)
        le = np.empty((4, 4), dtype=object)
        b_mat = np.zeros((4, 4, 2), dtype=np.int64)
        for ei in range(4):
            for ri, sl in enumerate(slots):
                le[ei, ri] = Fraction(10 + 3 * layer + ei, 100 * (ri + 1))
                b_mat[ei, ri, layer] = 4096 + sl * 1024
        truth_exact[layer] = le
        truth_f[layer] = np.array([[float(le[ei, ri]) for ri in range(4)] for ei in range(4)], dtype=np.float64)
        res_bytes[layer] = b_mat

    dense_raw = [
        [
            dict(assignment={"dense.r0": "URTQ1_KA2_M0000"}, loss="3/50", resident_bytes=[2048, 0]),
            dict(assignment={"dense.r0": "URTQ1_KA3_M0000"}, loss="1/100", resident_bytes=[4096, 0]),
        ],
        [
            dict(assignment={"dense.r1": "URTQ1_KA2_M0000"}, loss="7/100", resident_bytes=[0, 2048]),
            dict(assignment={"dense.r1": "URTQ1_KA3_M0000"}, loss="1/50", resident_bytes=[0, 4096]),
        ],
    ]
    pp2 = ReplayTarget(
        name="pp2",
        n_ranks=2,
        caps=(25_600, 27_648),  # distinct per-rank caps!
        fixed_resident=(1024, 1024),
        layers=(0, 1),
        experts_by_layer={0: (0, 1, 2, 3), 1: (0, 1, 2, 3)},
        tier_rungs=rungs,
        routed_truth_loss=truth_f,
        routed_truth_loss_exact=truth_exact,
        routed_resident_bytes=res_bytes,
        routed_owners=owners,
        routed_admitted_truth=adm,
        dense_blocks=(
            (np.array([[2048, 0], [4096, 0]], dtype=np.int64), np.array([0.06, 0.01], dtype=np.float64)),
            (np.array([[0, 2048], [0, 4096]], dtype=np.int64), np.array([0.07, 0.02], dtype=np.float64)),
        ),
        dense_loss_exact=((Fraction(3, 50), Fraction(1, 100)), (Fraction(7, 100), Fraction(1, 50))),
        dense_raw_blocks=tuple(dense_raw),
        scope_digest="1" * 64,
        allow_v11=False,
        routing_prior_beta=0.15,
    )
    sol = solve_target(pp2, pp2.routed_truth_loss_exact, pp2.routed_admitted_truth, solver="exact")

    # Independent brute-force exact optimum over all 2 * 4^4 = 512 combinations per rank!
    best_per_rank = []
    for r in (0, 1):
        best_l = None
        for dj in (0, 1):
            db = int(pp2.dense_blocks[r][0][dj, r])
            dl = pp2.dense_loss_exact[r][dj]
            for k0 in range(4):
                for k1 in range(4):
                    for k2 in range(4):
                        for k3 in range(4):
                            ks = (k0, k1, k2, k3)
                            rb = pp2.fixed_resident[r] + db + sum(int(res_bytes[r][ei, ks[ei], r]) for ei in range(4))
                            if rb <= pp2.caps[r]:
                                tot = dl + sum((truth_exact[r][ei, ks[ei]] for ei in range(4)), Fraction(0))
                                if best_l is None or tot < best_l:
                                    best_l = tot
        best_per_rank.append(best_l)
    exact_bf_loss = float(best_per_rank[0] + best_per_rank[1])
    assert math.isclose(sol.predicted_loss, exact_bf_loss, rel_tol=1e-12, abs_tol=1e-15)
    assert sol.resident_by_rank[0] <= pp2.caps[0] and sol.resident_by_rank[1] <= pp2.caps[1]


@pytest.mark.parametrize("family", [dict(codec_family={"256": "URTQ1", "512": "URTQ1"}), {}])
def test_replay_refuses_a_schedule_that_can_hold_two_codecs(family):
    """Its options pay the 148-byte table entry of each expert, and a layer can keep two maps. The replay has no such account.
    The schedule reader accepts the MXL1 token without a codec_family, and then the replay charged both maps of a URTQ1 layer."""
    from prismaquant.pqx_schedule import PQX_BYTE_SCOPE, pqx_schedule_info, urtq1_moe_plan_tables

    fixed = dict(fixed_wire=0, fixed_resident=[0])
    names = [[f"layers.0.ffn.experts.{e}.w{p}" for p in (1, 2, 3)] for e in range(2)]
    units = {n: dict(structure="routed_moe", in_features=128, out_features=128) for expert in names for n in expert}

    def schedule(entry, tokens, **extra):
        blocks = [[dict(assignment=dict.fromkeys(expert, format_urtq_name(k)), loss=str(3 - k), wire_bytes=3*(2048*k + 516),
                        resident_bytes=[3*(2048*k + 512) + entry]) for k in (1, 2)] for expert in names]
        return dict(lane="pqx", byte_scope=PQX_BYTE_SCOPE, compat_profile="extended", must_understand=["per_expert_mixed_k", *tokens],
                    units=units, blocks=blocks, fixed=fixed, **fixed, **extra)

    plain, lattice = schedule(0, []), schedule(148, [MXL1_TOKEN], **family)
    assert load_replay_target("urtq1", plain, [1]).fixed_resident == (2*148 + 8*2,)
    info = pqx_schedule_info(lattice, verify_options=True)  # A valid schedule. Each of its two maps of the layer takes 8 B for each expert.
    tables = urtq1_moe_plan_tables(info.units, info.roles, True, 1, must_understand=info.must_understand)["layers.0.ffn.experts"]
    assert list(tables.values()) == [(0, (8*2,))] * 2
    with pytest.raises(ValueError, match="mixed: mixed native/trellis MoE and MXL1 not supported"):
        load_replay_target("mixed", lattice, [1])


def test_masked_replay_cli_geometry_escape_and_summary_digest_pin(tmp_path):
    """Exercise CLI on production-schema JSONs with whole-layer escape geometry bytes, routing_prior stacks, and digest pins."""
    import hashlib
    from prismaquant.pqx_schedule import PQX_BYTE_SCOPE, pqx_cohorts, validate_pqx_assignment
    from prismaquant.pqx_tiered_solve import _plan_joint_arms, routed_menus
    from prismaquant.pact_routed_tiered_dp import TieredDPConfig, tier_table

    # Escape rung 0 (256) on ALL 8 experts of layer 0 (down proj) -> tests geometry-derived bytes (no sibling!)
    # AND tests Wave-1 planning exclusion of Wave-0 observed escapes!
    layer0_all_esc = tuple((0, 0, e, 0) for e in range(8))
    oracle, _, _ = _synthetic_world(
        n_layers=4, n_experts=8, rungs=RUNGS4, noise_sigma=0.02, unseen_experts=(7,), escaped_cells=layer0_all_esc,
    )
    rungs = RUNGS4
    fmts = [format_urtq_name(q // 256 if q % 256 == 0 else q / 256, allow_v11=False) for q in rungs]
    proj_suffix = {"down": "w2", "gate": "w1", "up": "w3"}
    clean = dict(rel_frob=0.1, max_row_rel_frob=1.0, reasons=[])
    esc_guard = dict(rel_frob=0.9, max_row_rel_frob=5.0, reasons=["row_collapse"])

    per_unit = {}
    unit_exposure = {}
    stacks_ev = {}
    prior_stacks = {}
    escapes_doc: dict[str, dict[str, list[str]]] = {}
    units_meta = {
        "model.layers.0.self_attn.q_proj": dict(
            structure="dense", in_features=128, out_features=128, tp_axis="replicated",
        )
    }

    for layer in oracle.layers:
        stack = f"model.layers.{layer}.mlp.experts"
        se = oracle._span_exposure[layer]
        sw = list(oracle._span_weights[layer])
        v_pe = oracle._exposure[layer]
        adm_p = oracle._admitted_proj[layer]
        cells_meta, span_cell_b2 = [], []
        c_se, c_sb, all_cells, c_proj, c_b2, c_avail, common_idx = [], [], [], [], [], [], []
        for pi, proj in enumerate(PROJS):
            act = v_pe[pi] > 0.0
            for ri, fmt in enumerate(fmts):
                if not bool((act & adm_p[pi, :, ri]).any()):
                    continue
                ci = len(all_cells)
                all_cells.append((pi, ri))
                c_proj.append(pi)
                c_avail.append(adm_p[pi, :, ri].tolist())
                c_b2.append(np.where(adm_p[pi, :, ri], oracle._raw_b2[layer][pi, :, ri], 0.0).tolist())
                if bool(adm_p[pi, act, ri].all()):
                    cells_meta.append([proj, fmt])
                    span_cell_b2.append(oracle._span_cell_b2[layer][(pi, ri)].tolist())
                    common_idx.append(ci)
                    c_se.append(se[pi])
                    c_sb.append(oracle._span_cell_b2[layer][(pi, ri)])

        moments = buhlmann_straub_rate_shape_moments(c_se, c_sb, sw)
        theta_l, _, planned = apply_buhlmann_straub_rate_shape_prior(
            v_pe, c_b2, c_proj, common_idx, k=moments.k, beta=DEFAULT_ROUTING_PRIOR_BETA, available_mask=c_avail,
        )
        prior_stacks[stack] = dict(
            mode="eb" if moments.k is not None else "full_pool",
            k=moments.k,
            experts=8,
            unseen_experts=1,
            common_cells=len(common_idx),
            monotonicity_inversions=0,
        )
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
                unit_exposure[uk] = int(v_pe[pi, ei])
                units_meta[uk] = dict(
                    structure="routed_moe",
                    in_features=128,
                    out_features=128,
                    moe_role=[stack, ei, proj],
                    tp_axis="replicated",
                )
                per_unit[uk] = {}
                for ri, fmt in enumerate(fmts):
                    if adm_p[pi, ei, ri]:
                        per_unit[uk][fmt] = dict(b2=float(oracle._raw_b2[layer][pi, ei, ri]), guard=clean)
                    else:
                        per_unit[uk][fmt] = dict(b2=None, guard=esc_guard)
                        escapes_doc.setdefault(uk, {})[fmt] = ["row_collapse"]

        # Store planned #6631 prior losses back for schedule block construction.
        prior_stacks[stack]["_planned"] = {all_cells[ci]: planned[ci] for ci in range(len(all_cells))}

    must_understand = ["per_expert_mixed_k"]
    _, roles = pqx_cohorts(units_meta, True, compat_profile="extended", must_understand=must_understand)
    blocks = []

    dense_opts = []
    for ri, fmt in enumerate(fmts):
        asgn = {"model.layers.0.self_attn.q_proj": fmt}
        w_b, r_b = validate_pqx_assignment(
            asgn, units_meta, roles, True, 1, compat_profile="extended", must_understand=must_understand,
        )
        dense_opts.append(
            dict(assignment=asgn, loss=str(Fraction(5 * (4 - ri), 100)), wire_bytes=w_b, resident_bytes=list(r_b))
        )
    blocks.append(dense_opts)

    for layer in oracle.layers:
        stack = f"model.layers.{layer}.mlp.experts"
        planned_map = prior_stacks[stack].pop("_planned")
        adm_p = oracle._admitted_proj[layer]
        for ei in range(8):
            for grp_projs in (("gate", "up"), ("down",)):
                grp_opts = []
                for ri, fmt in enumerate(fmts):
                    if not all(adm_p[PROJS.index(p), ei, ri] for p in grp_projs):
                        continue
                    asgn = {f"{stack}.{ei}.{proj_suffix[p]}": fmt for p in grp_projs}
                    loss_val = sum((Fraction(float(planned_map[(PROJS.index(p), ri)][ei])) for p in grp_projs), Fraction(0))
                    w_b, r_b = validate_pqx_assignment(
                        asgn, units_meta, roles, True, 1, compat_profile="extended", must_understand=must_understand,
                    )
                    grp_opts.append(
                        dict(assignment=asgn, loss=str(loss_val), wire_bytes=w_b, resident_bytes=list(r_b))
                    )
                blocks.append(grp_opts)

    sens_doc = dict(
        k_probes=1,
        evidence=dict(b2=dict(probes=1)),
        per_unit=per_unit,
        routing_evidence=dict(
            schema=ROUTING_EVIDENCE_SCHEMA,
            evidence_kind=ROUTING_EVIDENCE_KIND,
            unit_exposure=unit_exposure,
            stacks=stacks_ev,
        ),
    )
    sens_path = tmp_path / "sensitivity.json"
    sens_raw = json.dumps(sens_doc).encode("utf-8")
    sens_path.write_bytes(sens_raw)
    sens_sha = hashlib.sha256(sens_raw).hexdigest()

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
        row_collapse_escapes=escapes_doc,
        routing_prior=dict(
            schema=ROUTING_PRIOR_SCHEMA,
            source=ROUTING_PRIOR_SOURCE,
            evidence_kind=ROUTING_EVIDENCE_KIND,
            beta=DEFAULT_ROUTING_PRIOR_BETA,
            stacks=prior_stacks,
        ),
    )
    sched_path = tmp_path / "schedule.json"
    sched_raw = json.dumps(schedule_doc).encode("utf-8")
    sched_path.write_bytes(sched_raw)
    sched_sha = hashlib.sha256(sched_raw).hexdigest()

    # 1. Verify geometry-derived bytes for layer 0 rung 256 (ALL 8 experts escaped — zero sibling bytes!).
    probe_t = load_replay_target("tp1", schedule_doc, [10_000_000], schedule_sha256=sched_sha)
    assert not bool(probe_t.routed_admitted_truth[0][:, 0].any())
    assert bool((probe_t.routed_resident_bytes[0][:, 0, 0] > 0).all())
    assert np.array_equal(probe_t.routed_resident_bytes[0][:, 0, 0], probe_t.routed_resident_bytes[1][:, 0, 0])

    min_b = probe_t.fixed_resident[0] + int(probe_t.dense_blocks[0][0][:, 0].min()) + sum(
        int(probe_t.routed_resident_bytes[l][:, 1 if l == 0 else 0, 0].sum()) for l in probe_t.layers
    )
    max_b = probe_t.fixed_resident[0] + int(probe_t.dense_blocks[0][0][:, 0].max()) + sum(
        int(probe_t.routed_resident_bytes[l][:, -1, 0].sum()) for l in probe_t.layers
    )
    mid_cap = (min_b + max_b) // 2
    assert min_b < mid_cap < max_b

    # 2. Verify exact solver production parity directly against pqx_tiered_solve._plan_joint_arms!
    from prismaquant.pqx_schedule import pqx_schedule_info
    sched_info = pqx_schedule_info(schedule_doc, verify_options=True)
    p_experts, p_owners, p_menus, p_cells = routed_menus(schedule_doc, sched_info, RUNGS4)
    p_losses, p_avail = tier_table(p_cells, len(p_experts), RUNGS4, ("gate", "up", "down"))
    prod_picks = _plan_joint_arms(
        [("pact-cap", (mid_cap,))], schedule_doc, sched_info, p_experts, p_owners, p_menus,
        p_losses, p_avail, TieredDPConfig(tier_rungs=RUNGS4, min_rung_q256=RUNGS4[0]),
    )["pact-cap"]
    t_mid = load_replay_target("tp1", schedule_doc, [mid_cap], schedule_sha256=sched_sha)
    replay_exact_assign = solve_target(t_mid, t_mid.routed_truth_loss_exact, t_mid.routed_admitted_truth, solver="exact")
    flat_replay_picks = tuple(q for l in t_mid.layers for q in replay_exact_assign.routed_rungs_by_layer[l])
    assert flat_replay_picks == tuple(prod_picks)

    # 3. Write pinned prices.json and tiered_frontier.json to test --target-from-summary + SHA-256 verification!
    prices_doc = dict(
        lane="pqx",
        inputs=dict(sensitivity=[dict(path="sensitivity.json", sha256=sens_sha, byte_count=len(sens_raw))]),
        schedule=dict(path="schedule.json", sha256=sched_sha, byte_count=len(sched_raw)),
    )
    prices_path = tmp_path / "prices.json"
    prices_raw = json.dumps(prices_doc).encode("utf-8")
    prices_path.write_bytes(prices_raw)
    prices_sha = hashlib.sha256(prices_raw).hexdigest()

    tf_path = tmp_path / "tiered_frontier.json"
    tf_path.write_text(
        json.dumps(dict(resident_caps=[mid_cap], prices=dict(path="prices.json", sha256=prices_sha, byte_count=len(prices_raw)))),
        encoding="utf-8",
    )

    out_path = tmp_path / "replay_report_summary.json"
    rc = replay_main(
        [
            "--sensitivity", str(sens_path),
            "--target-from-summary", f"tp1={tf_path}",
            "--anchors", "384",
            "--panel-certainty", "2",
            "--panel-random", "2",
            "--seeds", "11,22",
            "--price-mode", "both",
            "--solver", "exact",
            "--oracle-solver", "exact",
            "--max-charged-fraction", "0.95",
            "--max-regret-pct", "5.0",
            "--output", str(out_path),
        ]
    )
    assert rc == 0
    rep = json.loads(out_path.read_text(encoding="utf-8"))
    assert rep["schema"] == REPORT_SCHEMA
    assert rep["cost_gate"]["status"] == "PASS"
    assert rep["cost_gate"]["passed"] is True
    assert rep["provenance"]["sensitivity_sha256"] == sens_sha
    assert rep["provenance"]["targets"]["tp1"]["schedule_sha256"] == sched_sha
    assert rep["provenance"]["oracle_reference_basis"] == ORACLE_REFERENCE_BASIS
    assert set(rep["aggregate"]["executable_regret_pct"]) == {PRICE_MODE_POST_THETA, PRICE_MODE_FROZEN_RANK1}

    # 4. Tampering with pinned schedule.json must fail closed on --target-from-summary!
    bad_tf_dir = tmp_path / "tampered"
    bad_tf_dir.mkdir()
    (bad_tf_dir / "sensitivity.json").write_bytes(sens_raw)
    (bad_tf_dir / "schedule.json").write_bytes(sched_raw + b" ")
    (bad_tf_dir / "prices.json").write_bytes(prices_raw)
    (bad_tf_dir / "tiered_frontier.json").write_text(tf_path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        replay_main(
            [
                "--sensitivity", str(bad_tf_dir / "sensitivity.json"),
                "--target-from-summary", f"tp1={bad_tf_dir / 'tiered_frontier.json'}",
                "--anchors", "384",
                "--panel-certainty", "2",
                "--panel-random", "2",
                "--seeds", "11",
            ]
        )
