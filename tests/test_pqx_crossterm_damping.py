"""Deterministic CPU tests. One worker, two native threads, under 2 GiB."""
from types import SimpleNamespace

import pytest
import torch

from prismaquant.pqx_crossterm_damping import (
    ColdNearmissDampingPolicy, FoldGateConfig, build_a8_in_loop_linear, factor_damped_gram,
    kish_ess, resolve_cold_nearmiss_damping, ridge_cross_term_compensation, select_stage1b_fold,
)


def test_kish_ess_and_sample_credit():
    assert kish_ess([]) == kish_ess([0., 0.]) == 0.
    for scale in (1e-200, 1., 1e200):
        assert kish_ess([scale, scale, 2 * scale]) == pytest.approx(8 / 3)
    d = resolve_cold_nearmiss_damping(4, 2, prior_weights=torch.ones(20))
    assert d.used_prior and d.nk_obs == 2 and d.prior_ess == 20 and d.nk_eff == 4.5
    assert d.prior_share == .5 and d.sigma_obs == 1 and d.sigma_final == .5
    assert resolve_cold_nearmiss_damping(4, 1, prior_samples=2).sigma_final == .5
    assert resolve_cold_nearmiss_damping(0, 2, prior_samples=4).prior_share == 1
    for weights in ([-1], [float("nan")], [float("inf")], [[1]]):
        with pytest.raises(ValueError, match="weights"):
            kish_ess(weights)


@pytest.mark.parametrize("cut", [1, 4.5, 10, 16])
@pytest.mark.parametrize("expert", [False, True])
def test_observed_schedule_is_monotone_even_across_prior_cutoff(cut, expert):
    policy = ColdNearmissDampingPolicy(max_nearmiss_nk=cut)
    previous = 1.
    for n in range(70):
        d = resolve_cold_nearmiss_damping(n, 4, is_moe_expert=expert, prior_samples=1024, policy=policy)
        if expert:
            expected = 1 if n < 18 else .3 if n < 64 else .025
        else:
            expected = 1 if n < 6 else .3 if n < 10 else .1 if n < 24 else .025
        assert d.sigma_obs == expected and d.used_prior == (n < cut * 4)
        assert d.sigma_final <= min(previous, expected)
        if d.used_prior:
            assert d.sigma_final >= min(expected, max(.3, .5 * expected))
        else:
            assert d.sigma_final == expected
        previous = d.sigma_final


def test_dense_factor_ridge_and_fold_use_dense_regularization():
    eye = torch.eye(2, dtype=torch.double)
    kwargs = dict(n_observed=6, is_moe_expert=False, prior=torch.zeros_like(eye))
    factor = factor_damped_gram(eye, k=2, **kwargs)
    assert not factor.used_prior and factor.sigma_obs == factor.sigma_final == .1
    torch.testing.assert_close(factor.H_damped, eye * 1.1)
    ridge = ridge_cross_term_compensation(eye, eye, .11 * eye, **kwargs)
    torch.testing.assert_close(ridge.weight, 1.1 * eye)
    fold = select_stage1b_fold(1.125 * eye, eye, torch.ones(2), torch.ones(2), eye, H_eval=eye, **kwargs)
    assert fold.accepted and fold.sigma_final == .1 and fold.raw_fit_loss == pytest.approx(1.1 * .125 ** 2)
    policy = ColdNearmissDampingPolicy(min_cold_sigma=0., obs_sigma_retain_frac=0.)
    dense = resolve_cold_nearmiss_damping(1, 2, is_moe_expert=False, prior_samples=16, policy=policy)
    assert dense.sigma_final == .1


@pytest.mark.parametrize("args", [dict(prior_samples=-1), dict(prior_weights=[1], prior_samples=3)])
def test_bad_prior(args):
    with pytest.raises(ValueError):
        resolve_cold_nearmiss_damping(3, 2, **args)


def test_prior_is_trace_normalized_and_damping_is_isotropic():
    h = torch.diag(torch.tensor([4., 0.]))
    p = torch.diag(torch.tensor([0., 50.]))
    f = factor_damped_gram(h, k=2, n_observed=1, prior=p, prior_samples=64)
    assert f.used_prior and f.sigma_final == .5
    expected = torch.eye(2, dtype=torch.double) * 3
    torch.testing.assert_close(f.H_damped, expected)
    torch.testing.assert_close(f.L @ f.L.T, expected)
    assert h[0, 0] == 4 and h[1, 1] == 0
    empty = torch.zeros_like(h)
    assert not factor_damped_gram(h, k=2, n_observed=1, prior=empty).used_prior
    cold = factor_damped_gram(empty, k=2, n_observed=0, prior=p)
    assert cold.used_prior and cold.H_damped[1, 1] == 75
    assert factor_damped_gram(empty, k=2, n_observed=0).jitter > 0


@pytest.mark.parametrize("bad", [torch.ones(3), torch.ones(3, 3), torch.tensor([[1., 1.], [0., 1.]]),
                                 torch.full((2, 2), torch.inf), torch.full((2, 2), torch.nan)])
def test_fail_closed_on_invalid_grams(bad):
    for h, prior in ((bad, None), (torch.eye(2), bad)):
        with pytest.raises(ValueError):
            factor_damped_gram(h, k=2, n_observed=1, prior=prior)


def test_ridge_on_rotated_inputs_recovers_the_direction_and_rejects_reverse_shift():
    q = torch.eye(2, dtype=torch.double)
    ref = torch.tensor([[1., .1025], [0., 1.]], dtype=torch.double)
    c = (ref - q).T @ q
    args = dict(n_observed=32, X_ref_eval=ref, X_q_eval=q)
    result = ridge_cross_term_compensation(q, q, c, **args)
    assert result.accepted
    torch.testing.assert_close(result.weight, torch.tensor([[1., 0.], [.1, 1.]], dtype=torch.double))
    assert result.eval_before == pytest.approx(.1025 ** 2) and result.eval_after == pytest.approx(.0025 ** 2)
    for held in (args, dict(n_observed=32, H_eval=q, C_eval=c)):
        bad = ridge_cross_term_compensation(q, q, -c, **held)
        assert not bad.accepted and bad.reason == "heldout_regression" and bad.eval_before < bad.eval_after
        assert torch.equal(bad.weight, q)


def test_ridge_trust_bound_and_no_observations():
    w = torch.eye(2)
    result = ridge_cross_term_compensation(w, w, w * 100, n_observed=1, prior=w, prior_samples=1024)
    assert result.rel_delta == pytest.approx(.35) and result.damping.sigma_final == .5
    assert (result.weight.double() - w).norm() <= .35 * w.double().norm()
    torch.testing.assert_close(result.weight, 1.35 * w)
    for h, n, reason in [(w, 0, "unobserved"), (0 * w, 1, "zero_energy")]:
        got = ridge_cross_term_compensation(w, h, w, n_observed=n)
        assert not got.accepted and got.reason == reason and torch.equal(got.weight, w)
    for kwargs in (dict(H_eval=w), dict(X_q_eval=w), dict(X_q_eval=w, X_ref_eval=w * torch.nan)):
        with pytest.raises(ValueError):
            ridge_cross_term_compensation(w, w, w, n_observed=3, **kwargs)
    with pytest.raises(ValueError):
        ridge_cross_term_compensation(w, w, w * torch.inf, n_observed=2)


def test_projection_uses_damped_fit_and_scores_stored_scales():
    eye = torch.eye(2)
    v = torch.ones(2).half()
    decision = select_stage1b_fold(1.125 * eye, eye, v, v, eye, n_observed=1, H_eval=2 * eye)
    assert decision.accepted and decision.raw_fit_loss == decision.raw_eval_loss == .125 ** 2 * 2
    assert decision.su.dtype == decision.sv.dtype == torch.float16
    actual = decision.su.float() * decision.sv.float()
    assert decision.fold_eval_loss == pytest.approx(float((actual.double() - 1.125).square().sum()))
    assert decision.fold_eval_loss < 1e-6


def _fold(weight, out, **kwargs):
    def projection(w, raw, h, fisher):
        torch.testing.assert_close(h, 2 * torch.eye(2, dtype=torch.double))
        return SimpleNamespace(in_scale=torch.ones(2), out_scale=torch.tensor(out))

    return select_stage1b_fold(torch.tensor(weight), torch.ones(2, 2), torch.ones(2), torch.ones(2),
                               torch.eye(2), n_observed=1, fold_fn=projection, **kwargs)


def test_overfit_fit_regression_and_row_collapse():
    focus = torch.diag(torch.tensor([0., 1.]))
    weight = [[1.5, 1.], [1.5, 1.]]
    overfit = _fold(weight, [1.25, 1.25], H_eval=focus)
    assert not overfit.accepted and overfit.fold_fit_loss < overfit.raw_fit_loss
    assert overfit.fold_eval_loss > overfit.raw_eval_loss and torch.equal(overfit.sv, torch.ones(2))
    worse_fit = _fold([[.5, 1.1]] * 2, [1.1, 1.1], H_eval=focus)
    assert not worse_fit.accepted and worse_fit.reason == "fit_regression"
    collapse = _fold([[1.5, 1.5], [1.01, 1.01]], [1.25, .9], H_eval=torch.eye(2))
    assert collapse.fold_eval_loss < collapse.raw_eval_loss
    assert not collapse.accepted and collapse.reason == "row_collapse" and collapse.row_regressions == 1


def test_zero_fisher_and_roundoff_on_an_exact_row_do_not_veto_a_fold():
    eye = torch.eye(2)
    ignored = _fold([[1.25, 1.25], [1., 1.]], [1.25, .9], H_eval=eye, h_out=torch.tensor([1., 0.]))
    assert ignored.accepted and ignored.row_regressions == 0 and ignored.fold_eval_loss < 1e-6
    c = torch.diag(torch.tensor([1., 2. ** -27]))
    weight = c.clone()
    weight[0, 0] = 1.25
    decision = select_stage1b_fold(weight, c, torch.ones(2), torch.ones(2), eye, n_observed=1, H_eval=eye,
                                   fold_fn=lambda *args: SimpleNamespace(in_scale=torch.ones(2),
                                                                          out_scale=torch.tensor([1.25, .875])))
    noise = c[1, 1] * decision.su[1].float() * decision.sv[1].float() - weight[1, 1]
    assert 0 < noise.square() < 1e-17
    assert decision.accepted and decision.row_regressions == 0 and decision.fold_eval_loss < 1e-6


def test_damped_only_requires_fit_energy_or_a_live_prior():
    eye = torch.eye(2)
    empty = torch.zeros_like(eye)
    args = (1.1 * eye, eye, torch.ones(2), torch.ones(2), empty)
    cfg = FoldGateConfig(gate_mode="damped_only")
    for prior in (None, empty):
        result = select_stage1b_fold(*args, n_observed=0, config=cfg, prior=prior)
        assert not result.accepted and result.reason == "zero_fit_energy"
    assert select_stage1b_fold(*args, n_observed=0, config=cfg, prior=eye).accepted


def test_missing_or_empty_heldout_and_unsafe_scales():
    w = [[1.1, 1.1]] * 2
    with pytest.raises(ValueError, match="H_eval"):
        _fold(w, [1.1] * 2)
    for empty in (torch.zeros(2, 2), -torch.eye(2)):
        zero = _fold(w, [1.1] * 2, H_eval=empty)
        assert not zero.accepted and zero.reason == "zero_heldout_energy"
    for bad in (float("nan"), 0., 1e20):
        unsafe = _fold(w, [bad, 1.1], H_eval=torch.eye(2))
        assert not unsafe.accepted and unsafe.reason == "unsafe_scales"
    flat = _fold(w, [1., 1.], H_eval=torch.eye(2))
    assert not flat.accepted and flat.reason == "insufficient_improvement"


def test_damped_only_honors_its_own_floor():
    eye = torch.eye(2)
    config = FoldGateConfig(gate_mode="damped_only", min_fold_gate_sigma=.6)
    d = select_stage1b_fold(1.1 * eye, eye, torch.ones(2), torch.ones(2), eye, n_observed=10, config=config)
    assert d.accepted and d.sigma_final == .6 and d.raw_fit_loss == d.raw_eval_loss


@pytest.mark.parametrize("mode", ["fp8_e4m3", "int8"])
def test_sequential_propagation_protects_heads_and_experts(mode):
    x, c, v = torch.tensor([[.3123, .91]]), torch.eye(2), torch.ones(2)
    for name in ("lm_head", "model.layers.0.mlp.experts.5.gate_proj", "model.layers.0.attn.wo_a.g0"):
        layer = build_a8_in_loop_linear(name, c, v, v, mode)
        assert layer.act_mode == "a16" and torch.equal(layer(x), x)
    dense = build_a8_in_loop_linear("q_proj", c, v, v, mode)
    assert dense.act_mode == mode and not torch.equal(dense(x), x)
    with pytest.raises(ValueError):
        build_a8_in_loop_linear("lm_head", c, v, v, "other")


def test_low_precision_compensation_respects_bound_after_storage_rounding():
    w = torch.eye(2, dtype=torch.bfloat16)
    r = ridge_cross_term_compensation(w, torch.eye(2), torch.eye(2) * 100, n_observed=5)
    relative = float((r.weight.double() - w).norm() / w.double().norm())
    assert .34 < relative <= .35 and r.rel_delta == relative


def test_zero_weight_cap_cannot_cause_a_jump_at_first_observation():
    policy = ColdNearmissDampingPolicy(prior_weight_cap=0.)
    for n in (0, 1):
        d = resolve_cold_nearmiss_damping(n, 16, prior_samples=10000, policy=policy)
        assert d.sigma_final == d.sigma_obs == 1. and not d.used_prior
