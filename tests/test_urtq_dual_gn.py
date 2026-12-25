"""Deterministic unit tests for closed-form Dual Gauss-Newton and Woodbury Dual GN (Rank 10)."""
from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from prismaquant import urtq_dual_gn


def test_dual_gn_solve_matches_primal_ridge_to_fp64_precision():
    gen = torch.Generator().manual_seed(42)
    m, d = 16, 48
    v = torch.randn(m, d, generator=gen, dtype=torch.float64)
    theta_true = 0.05 * torch.randn(d, generator=gen, dtype=torch.float64)
    z = -(v @ theta_true) + 0.01 * torch.randn(m, generator=gen, dtype=torch.float64)
    folds = torch.repeat_interleave(torch.arange(4), 4)

    sol = urtq_dual_gn.dual_gn_solve(v.float(), z, folds, rel_grid=(0.01, 0.1, 1.0, 10.0))
    # Verify exact primal-dual equivalence at the chosen ridge rho.
    v_f = v.float().double()
    primal = -torch.linalg.solve(v_f.T @ v_f + sol.rho * torch.eye(d, dtype=torch.float64), v_f.T @ z)
    assert torch.allclose(sol.theta, primal, rtol=1e-10, atol=1e-12)
    assert sol.cv_mse < sol.raw_z_mse
    assert sol.rho > 0 and sol.mean_diag > 0


def test_dual_gn_solve_handles_zero_jacobian_and_rejects_invalid_inputs():
    v_zero = torch.zeros(8, 12, dtype=torch.float32)
    z = torch.ones(8, dtype=torch.float64)
    folds = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    sol = urtq_dual_gn.dual_gn_solve(v_zero, z, folds)
    assert torch.equal(sol.theta, torch.zeros(12, dtype=torch.float64))
    assert sol.rho == 0.0 and sol.cv_mse == sol.raw_z_mse

    v = torch.randn(8, 12)
    with pytest.raises(ValueError, match="at least 2 CV folds"):
        urtq_dual_gn.dual_gn_solve(v, z, torch.zeros(8, dtype=torch.int64))
    v_nan = v.clone()
    v_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        urtq_dual_gn.dual_gn_solve(v_nan, z, folds)
    with pytest.raises(ValueError, match="positive finite rel_grid"):
        urtq_dual_gn.dual_gn_solve(v, z, folds, rel_grid=(-1.0, 1.0))


def test_woodbury_dual_gn_matches_exact_primal_newton_across_damping_grid():
    assert urtq_dual_gn.DEFAULT_WOODBURY_REL_GRID == (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0)
    gen = torch.Generator().manual_seed(1337)
    m, d = 12, 40
    v = torch.randn(m, d, generator=gen, dtype=torch.float32)
    b = torch.randn(d, generator=gen, dtype=torch.float64)
    rel_grid = urtq_dual_gn.DEFAULT_WOODBURY_REL_GRID

    steps, top_eig = urtq_dual_gn.woodbury_dual_gn_steps(b, v, rel_grid, chunk_cols=16)
    assert len(steps) == len(rel_grid) and top_eig > 0
    vd = v.double()
    hess = (vd.T @ vd) / float(m)
    gram_scaled = (vd @ vd.T) / float(m)
    expected_top_eig = max(float(torch.linalg.eigvalsh(gram_scaled)[-1].item()), float(gram_scaled.diagonal().mean().item()), 1e-12)
    assert top_eig == pytest.approx(expected_top_eig, rel=1e-12)
    for rel, (lam, theta) in zip(rel_grid, steps.items()):
        assert lam == pytest.approx(rel * top_eig, rel=1e-12)
        primal = -torch.linalg.solve(hess + lam * torch.eye(d, dtype=torch.float64), b)
        assert torch.allclose(theta, primal, rtol=1e-10, atol=1e-11)


def test_apply_log_scale_update_preserves_dead_channels_and_qk_freeze():
    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 6, bias=False)
            self.o_proj = nn.Linear(6, 8, bias=False)

    model = TinyBlock()
    keys = ("q_proj", "o_proj")
    slices, total_d = urtq_dual_gn.build_scale_slices(model, keys, freeze_qk_sv=True)
    # q_proj freezes sv (len 6 omitted), o_proj keeps both u (6) and v (8): 8 + 6 + 8 = 22.
    assert total_d == 22
    assert slices["q_proj"].freeze_sv and not slices["o_proj"].freeze_sv

    su0 = {"q_proj": torch.tensor([1., 0., -2., 1., 1., 1., 1., 1.], dtype=torch.float16),
           "o_proj": torch.tensor([1., 1., 0., 1., 1., 1.], dtype=torch.float16)}
    sv0 = {"q_proj": torch.tensor([2., 3., 4., 0., -5., 6.], dtype=torch.float16),
           "o_proj": torch.tensor([1., 2., 3., 4., 5., 6., 7., 0.], dtype=torch.float16)}
    theta = torch.full((total_d,), 5.0, dtype=torch.float64)  # Exceeds trust clip intentionally.

    su, sv, dtypes = urtq_dual_gn.apply_log_scale_update(
        keys, su0, sv0, slices, theta, alpha=1.0, trust_clip=math.log(1.25),
    )
    assert dtypes == {"q_proj": "fp16", "o_proj": "fp16"}
    # Dead channels stay exact zero.
    assert su["q_proj"][1] == 0 and sv["q_proj"][3] == 0
    assert su["o_proj"][2] == 0 and sv["o_proj"][7] == 0
    # Signs are preserved.
    assert su["q_proj"][2] < 0 and sv["q_proj"][4] < 0
    # Product on frozen q_proj scales by exact exp(trust_clip) = 1.25 (since u scaled by 1.25 and v stayed fixed).
    prod_q0 = su0["q_proj"].double()[:, None] * sv0["q_proj"].double()[None, :]
    prod_q1 = su["q_proj"].double()[:, None] * sv["q_proj"].double()[None, :]
    assert torch.allclose(prod_q1, 1.25 * prod_q0, rtol=3e-3, atol=0)
    # Product on unfrozen o_proj scales by exact 1.25 * 1.25 = 1.5625.
    prod_o0 = su0["o_proj"].double()[:, None] * sv0["o_proj"].double()[None, :]
    prod_o1 = su["o_proj"].double()[:, None] * sv["o_proj"].double()[None, :]
    assert torch.allclose(prod_o1, (1.25 ** 2) * prod_o0, rtol=3e-3, atol=0)


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 24, dim: int = 16, seed: int = 7):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.embed = nn.Embedding(vocab, dim)
        self.embed.weight.data.copy_(0.3 * torch.randn(vocab, dim, generator=gen))
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.q_proj.weight.data.copy_(0.25 * torch.randn(dim, dim, generator=gen))
        self.o_proj.weight.data.copy_(0.25 * torch.randn(dim, dim, generator=gen))
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.lm_head.weight.data.copy_(0.3 * torch.randn(vocab, dim, generator=gen))

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)[0, :-1]
        return x + self.o_proj(torch.nn.functional.silu(self.q_proj(x)))


@pytest.mark.parametrize("method", ["dual_gn", "woodbury"])
def test_end_to_end_dual_and_woodbury_reduce_heldout_kl_deterministically(method):
    teacher = _TinyLM(seed=11).eval().requires_grad_(False)
    gen = torch.Generator().manual_seed(19)
    train_ids = torch.randint(0, 24, (8, 10), generator=gen)
    select_ids = torch.randint(0, 24, (4, 10), generator=gen)

    with torch.no_grad():
        teacher_train_h = torch.stack([teacher.hidden(train_ids[i:i + 1]) for i in range(len(train_ids))])
        teacher_sel_h = torch.stack([teacher.hidden(select_ids[i:i + 1]) for i in range(len(select_ids))])
        teacher_sel_lp = torch.stack([
            teacher.lm_head(teacher_sel_h[i]).float().log_softmax(-1) for i in range(len(select_ids))
        ])

    keys = ("q_proj", "o_proj")
    # Build a synthetic quantized student whose scales are perturbed away from teacher.
    student = _TinyLM(seed=11).eval().requires_grad_(False)
    base_z = {k: student.get_submodule(k).weight.detach().T.clone().float() for k in keys}
    su0 = {k: (1.0 + 0.15 * torch.randn(16, generator=gen)).half() for k in keys}
    sv0 = {k: (1.0 + 0.15 * torch.randn(16, generator=gen)).half() for k in keys}

    def render_fn(su_map, sv_map):
        with torch.no_grad():
            for k in keys:
                w = (base_z[k] * su_map[k].float()[:, None] * sv_map[k].float()[None, :]).T
                student.get_submodule(k).weight.data.copy_(w)

    def eval_select_kl() -> float:
        with torch.no_grad():
            kl_sum = 0.0
            for i in range(len(select_ids)):
                lp = student.lm_head(student.hidden(select_ids[i:i + 1])).float().log_softmax(-1)
                t_lp = teacher_sel_lp[i]
                kl_sum += float((t_lp.exp() * (t_lp - lp)).sum(-1).mean().item())
            return kl_sum / len(select_ids)

    render_fn(su0, sv0)
    kl_before = eval_select_kl()
    assert kl_before > 1e-4

    fit_fn = urtq_dual_gn.fit_urtq_dual_gn if method == "dual_gn" else urtq_dual_gn.fit_urtq_woodbury_gn
    kwargs = dict(
        render_fn=render_fn,
        eval_select_kl=eval_select_kl,
        forward_hidden=lambda m, ids: m.hidden(ids),
        head_weight=student.lm_head.weight.detach(),
        n_probes=4,
        n_steps=2,
        seed=20261221,
        freeze_qk_sv=True,
    )
    su1, sv1, rep1 = fit_fn(student, keys, su0, sv0, train_ids, teacher_train_h, **kwargs)
    kl_after = eval_select_kl()
    assert kl_after < kl_before
    assert rep1["final_select_kl"] == pytest.approx(kl_after, rel=1e-12)
    assert rep1["freeze_qk_sv"] is True
    # q_proj output scale ratio must be a uniform balancing scalar (zero per-channel sv drift).
    q_sv_ratio = sv1["q_proj"].double() / sv0["q_proj"].double()
    assert torch.allclose(q_sv_ratio, q_sv_ratio.mean().expand_as(q_sv_ratio), rtol=3e-3, atol=0)

    # Repeatability: identical seed produces bit-exact identical scales.
    su2, sv2, _ = fit_fn(student, keys, su0, sv0, train_ids, teacher_train_h, **kwargs)
    for k in keys:
        assert torch.equal(su1[k], su2[k]) and torch.equal(sv1[k], sv2[k])
