"""RCO CPU tests. One worker, one torch thread, 2 GiB including native solvers."""
import json
import time
import weakref
from itertools import product

import pytest
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from prismaquant import pact_rco as rco
from prismaquant import pact_rco_runner as runner
from prismaquant.digests import bytes_sha256hex

D = torch.float64


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def test_masked_bytes_every_adam_step():
    rng = torch.Generator().manual_seed(741)
    costs = torch.tensor([[1e7, 2e9, torch.nan], [torch.inf, 5e9, 9e9], [7e9, 3e9, 6e9],
                          [torch.nan, 1e9, torch.inf]], dtype=D)
    valid = costs.isfinite()
    a = torch.randn(costs.shape, generator=rng, dtype=D)
    a[2, 1] = a.max() + 1
    a.requires_grad_()
    opt = rco.RCOOptimizer(a, costs, 12e9, valid=valid, fixed_groups={2}, rtol=1e-12)
    for _ in range(50):
        a.grad = torch.randn(a.shape, generator=rng, dtype=D)
        step = opt.step()
        p = a.softmax(1)
        measured = (costs[valid] * p[valid]).sum()
        assert abs(measured - 12e9) <= .012000001
        torch.testing.assert_close(step.expected_cost, measured, atol=1e-5, rtol=0)
        assert not p[~valid].any() and p[2, 1] == p[3, 1] == 1
        assert (a.amax(1) == 0).all() and a[~valid].isneginf().all()
        for v in (a.grad, opt.adam.state[a]["exp_avg"]):
            assert not v[~valid].any() and not v[2:].any()


def test_warm_start_extremes_and_rejections():
    c = torch.tensor([[1., 3., 3.], [5., 2., 1.]], dtype=D)
    mask = torch.ones_like(c, dtype=torch.bool)
    a = rco.init_logits_from_assignment([0, 0], mask, c, 4., sharpness=1.)
    assert abs((a.softmax(1) * c).sum() - 4) < 6e-9
    for target, rows in [(2., [[1, 0, 0], [0, 0, 1]]), (8., [[0, .5, .5], [1, 0, 0]])]:
        z = torch.zeros_like(a)
        rco.retraction(z, c, target)
        assert torch.equal(z.softmax(1), torch.tensor(rows, dtype=D))
    for b in [True, float("nan"), 1., 9., torch.tensor([True])]:
        with pytest.raises(ValueError, match="RCO refused"):
            rco.retraction(a, c, b)
    for bad in (mask & False, mask.float(), mask[:, :1]):
        with pytest.raises(ValueError):
            rco.retraction(a, c, 4, valid=bad)
    for bad in (a * torch.nan, a + torch.inf):
        with pytest.raises(ValueError):
            rco.expected_cost(bad, c)
        with pytest.raises(ValueError):
            rco.expected_cost(a, bad)
    for chosen in ([True, 0], [0, 3], [0], [0, 2]):
        with pytest.raises(ValueError):
            rco.init_logits_from_assignment(chosen, c != 1, c, 4)
    with pytest.raises(ValueError, match="infeasible"):
        rco.retraction(a, c * 0, 1)


def test_bytes_and_latency_dual_and_rank():
    c = torch.tensor([[[1e9, .003], [9e9, .004], [3e9, .002]],
                      [[2e9, .004], [4e9, .002], [7e9, .001]]], dtype=D)
    goal = torch.tensor([10e9, .005], dtype=D)
    a = torch.tensor([[1., .4, -.6], [.2, .5, .1]], dtype=D, requires_grad=True)
    tol = torch.tensor([.02, 1e-14], dtype=D)
    opt = rco.RCOOptimizer(a, c, goal, atol=tol, rtol=0)
    rng = torch.Generator().manual_seed(141)
    for _ in range(12):
        a.grad = torch.randn(a.shape, generator=rng, dtype=D)
        assert rco.project_gradient(a, c).rank == 2
        normal = rco.budget_normal(a, c).flatten(0, 1)
        normal = normal / normal.norm(dim=0)
        assert (normal.T @ a.grad.flatten()).norm() < 1e-11
        opt.step()
        assert (((a.softmax(1)[..., None] * c).sum((0, 1)) - goal).abs() <= tol).all()
    dep = torch.stack((c[..., 0], c[..., 0] * 1e-13), dim=-1)
    assert rco.project_gradient(a, dep).rank == 1
    rco.retraction(a, dep, torch.tensor([8e9, .0008], dtype=D), atol=tol, rtol=0)
    with pytest.raises(ValueError, match="infeasible|stalled"):
        rco.retraction(a, dep, torch.tensor([8e9, .001], dtype=D))


def test_masked_jacobian_matches_independent_autograd():
    a = torch.tensor([[-2., -.5, 0.], [8., .2, 1.]], dtype=D, requires_grad=True)
    c = torch.tensor([[[4., 5.], [1., 3.], [torch.inf, torch.nan]],
                      [[torch.inf, torch.nan], [2., 1.], [torch.inf, torch.nan]]], dtype=D)
    valid = c.isfinite().all(-1)

    def direct(z):
        return z[0, :2].softmax(0) @ c[0, :2] + c[1, 1]

    torch.testing.assert_close(rco.expected_cost(a, c, valid=valid), direct(a))
    jac = torch.autograd.functional.jacobian(direct, a).movedim(0, -1)
    torch.testing.assert_close(rco.budget_normal(a, c, valid=valid), jac, atol=1e-14, rtol=0)
    torch.testing.assert_close(rco.budget_normal(a, c[..., 1], valid=valid), jac[..., 1], atol=1e-14, rtol=0)


def test_shared_sample_and_mean_window_gradient():
    a = torch.zeros((1, 3), dtype=D, requires_grad=True)
    valid = torch.tensor([[True, False, True]])
    opt = rco.RCOOptimizer(a, torch.ones_like(a), 1., valid=valid)
    draws = []

    def forward(p, indices):
        draws.append((p, indices))
        return p[0, 0] * len(draws)

    step = rco.RCOSearchStep(opt, forward, grad_accum_steps=2, generator=torch.Generator().manual_seed(3))
    stats = step.step(.5)
    p, idx = draws[0]
    assert p is draws[1][0] and idx is draws[1][1]
    assert p[0, 1] == 0 and idx.item() == p.argmax().item()
    assert stats.kl == pytest.approx(1.5 * p[0, 0].item())
    assert a.grad[0, 0].item() == pytest.approx(3 * (p[0, 0] * p[0, 2]).item())
    assert a.grad[0, 1] == 0


def test_large_manifold_and_owned_momentum():
    rng = torch.Generator().manual_seed(914)
    a = torch.randn((10240, 6), generator=rng, dtype=D, requires_grad=True)
    c = torch.randint(10**7, 10**10, a.shape, generator=rng).double()
    valid = c > 1e9
    valid[:, :2] = True
    target = c[:, :2].mean(1).sum().item()
    other = torch.ones(2, dtype=D, requires_grad=True)
    opt = torch.optim.Adam([a, other])
    a.grad = torch.randn(a.shape, generator=rng, dtype=D)
    other.grad = torch.ones_like(other)
    opt.step()
    unrelated = opt.state[other]["exp_avg"].clone()
    square = opt.state[a]["exp_avg_sq"].clone()
    start = time.perf_counter()
    rco.project_gradient(a, c, valid=valid)
    rco.retraction(a, c, target, valid=valid, rtol=1e-12)
    rco.vector_transport(opt, a, c, valid=valid)
    print("manifold ms", (time.perf_counter() - start) * 1000)
    assert abs((a.softmax(1) * c).sum() - target) < 100.
    v = opt.state[a]["exp_avg"]
    n = rco.budget_normal(a, c, valid=valid)
    assert a[valid].isfinite().all() and v.isfinite().all() and not v[~valid].any()
    assert abs((v * n).sum() / n.norm()) < 1e-11
    assert torch.equal(square, opt.state[a]["exp_avg_sq"])
    assert torch.equal(unrelated, opt.state[other]["exp_avg"])


class CountingProvider:
    def __init__(self, weights):
        self.weights = weights
        self.calls = []
        self.live = self.peak = 0

    def release(self):
        self.live -= 1

    def materialize(self, group_id, candidate_idx, device, dtype):
        self.calls.append((group_id, candidate_idx))
        w = self.weights[group_id][candidate_idx].to(device=device, dtype=dtype, copy=True)
        self.live += 1
        self.peak = max(self.peak, self.live)
        weakref.finalize(w, self.release)
        return w


@pytest.mark.parametrize("m,hard,needs_x", product((2, 8), (False, True), (False, True)))
def test_streamed_gradients(m, hard, needs_x):
    rng = torch.Generator().manual_seed(42)
    x, weights, bias, dy = [torch.randn(shape, generator=rng, dtype=D)
                            for shape in [(1, m, 4), (3, 5, 4), (5,), (1, m, 5)]]
    valid = torch.tensor([[True, False, True]])
    a = torch.tensor([[.2, 50., -.3]], dtype=D, requires_grad=True)
    probs, idx = rco.sample_gumbel_ste(a, valid, generator=rng)
    k, p = idx.item(), probs[0]
    assert k in (0, 2) and p[1] == 0 and not idx.requires_grad
    provider = CountingProvider({"g": weights})
    bias.requires_grad_()
    x.requires_grad_(needs_x)
    y = rco.rco_linear(x, p, valid[0], "g", provider, bias=bias, hard=hard, selected_idx=k)
    calls = [("g", j) for j in (0, 2)]
    assert provider.calls == ([("g", k)] if hard else calls)
    assert provider.live == 0
    provider.calls.clear()
    inputs = (p, bias, x) if needs_x else (p, bias)
    grads = torch.autograd.grad(y, inputs, dy)
    assert provider.calls == calls and provider.peak == 1 and provider.live == 0
    if hard:
        ref = F.linear(x, weights[k], bias)
        dp = torch.stack([((dy @ w) * x).sum() for w in weights]).masked_fill(~valid[0], 0.)
        expected = (dp, dy.sum((0, 1)), dy @ weights[k])[:len(inputs)]
    else:
        ref = F.linear(x, p[0] * weights[0] + p[2] * weights[2], bias)
        expected = torch.autograd.grad(ref, inputs, dy)
    for got, want in zip((y, *grads), (ref, *expected)):
        torch.testing.assert_close(got, want, rtol=1e-11, atol=1e-11)


def test_checkpoint_sparse_and_frozen():
    w = torch.tensor([[[3., 2.]], [[1., 4.]]], dtype=D)
    provider = CountingProvider({0: w})
    x = torch.tensor([[1., 2.]], dtype=D, requires_grad=True)
    a = torch.zeros(2, 2, dtype=D, requires_grad=True)
    valid = torch.ones_like(a, dtype=torch.bool)
    p, _ = rco.sample_gumbel_ste(a, valid, gumbel_noise=False)

    def apply(x, p):
        return rco.rco_grouped_linear({0: x, 1: x}, p, valid, [0, 1], provider, active_groups=[0],
                                      selected_indices=[1, 0])[0]

    y = checkpoint(apply, x, p, use_reentrant=False)
    grads = torch.autograd.grad(y.sum(), (x, a), retain_graph=True)
    expected = torch.autograd.grad(apply(x, p).sum(), (x, a))
    assert all(torch.equal(g, e) for g, e in zip(grads, expected))
    assert y.item() == 9 and not grads[1][1].any() and grads[1][0].abs().sum() > 0
    assert all(g == 0 for g, _ in provider.calls) and provider.peak == 1
    provider.calls.clear()
    apply(x, p.detach()).sum().backward()
    assert provider.calls == [(0, 1), (0, 1)] and torch.equal(x.grad, w[1])
    with pytest.raises(ValueError):
        rco.rco_linear(x, p[0], ~valid[0], 0, provider)
    with pytest.raises(ValueError):
        rco.rco_linear(x, p[0], valid[0], 0, provider, selected_idx=-1)


def test_joint_kl_finds_cancellation_at_same_budget():
    small = [1., 1., -1., -1.]
    errors = torch.tensor([[small, [3., -3., 0., 0.]], [small, [-3., 3., 0., 0.]]], dtype=D)
    costs = torch.tensor([[1., 3.], [3., 1.]], dtype=D)
    mask = torch.ones_like(costs, dtype=torch.bool)
    additive, cost = rco.round_assignment_dp(-errors.square().sum(2), costs, mask, 4)
    assert additive == [0, 0] and cost == 4
    provider = CountingProvider(errors[..., None])
    x = torch.ones(1, 1, dtype=D)
    teacher = torch.zeros(1, 4, dtype=D)

    def forward(p, indices):
        logits = sum(rco.rco_linear(x, p[i], mask[i], i, provider, hard=False) for i in range(2))
        return logits, teacher, None

    result = runner.run_rco_search(["a", "b"], ["small", "large"], costs, mask, 4, forward,
                                   warm_start={"a": "small", "b": "small"},
                                   config=runner.RCOConfig(steps=24, lr=.2, hard=False, gumbel_noise=False))
    assert result.assignment == {"a": "large", "b": "large"} and result.hard_dp_cost == cost
    joint = [rco.rco_kl_loss(errors[:, k].sum(0, keepdim=True), teacher) for k in (0, 1)]
    assert joint[1] == 0 < joint[0]


def test_full_cached_and_collapsed_tail_kl():
    rng = torch.Generator().manual_seed(8)
    s, t = torch.randn((2, 2, 3, 5), generator=rng, dtype=D)
    mask = torch.tensor([[False, True, True], [True, False, True]])
    q, p = (s / 2).softmax(-1), (t / 2).softmax(-1)

    def kl(p, q):
        return 4 * (p * (p / q).log()).sum(-1)[mask].mean()

    expected = kl(p, q)
    for ref, cached in ((t, False), (p.log(), True)):
        loss = rco.rco_kl_loss(s, ref, mask=mask, temperature=2, teacher_is_log_probs=cached)
        torch.testing.assert_close(loss, expected, rtol=1e-12, atol=1e-12)
    top, idx = p.topk(2)
    tail = 1 - top.sum(-1)
    ref = rco.RCOTopKTeacher(idx, top.log(), tail, 2.)
    reduced = q.gather(-1, idx)
    expected = kl(top, reduced) + kl(tail[..., None], 1 - reduced.sum(-1, keepdim=True))
    loss = rco.rco_kl_loss(s, ref, mask=mask, temperature=2)
    torch.testing.assert_close(loss, expected, rtol=1e-12, atol=1e-12)
    for bad in (dict(temperature=0), dict(mask=mask & False), dict(mask=mask.long())):
        with pytest.raises(ValueError):
            rco.rco_kl_loss(s, t, **bad)
    for bad in (t.long(), t * torch.nan, t[..., :-1], ref, rco.RCOTopKTeacher(idx * 0, top.log(), tail)):
        with pytest.raises(ValueError):
            rco.rco_kl_loss(s, bad)


def test_exact_and_ceiling_rounding():
    scores = torch.tensor([[0., 7., 20.], [0., 8., torch.nan]], dtype=D)
    c = torch.tensor([[1., 4., 9.], [2., 6., torch.inf]], dtype=D)
    valid = c.isfinite()
    for cap, bins, choice, cost in [(10, 7, [1, 1], 10), (10, 2, [0, 1], 7), (3, 1, [0, 0], 3)]:
        chosen, total = rco.round_assignment_dp(scores, c, valid, cap, max_bins=bins)
        assert chosen == choice and total == cost
    with pytest.raises(ValueError, match="score"):
        rco.round_assignment_dp(scores, torch.zeros_like(c), None, 3)
    huge = torch.tensor([[2**53, 2**53 + 1]])
    chosen, cost = rco.round_assignment_dp(scores[:1, :2], huge, None, 2**53)
    assert chosen == [0] and cost == 2**53
    # A fractional relaxation exists but neither whole option fits.
    with pytest.raises(ValueError, match="infeasible"):
        rco.round_assignment_dp(scores[:1, :2], torch.tensor([[[1, 3], [3, 1]]]), None, torch.tensor([2, 2]))


def _factory(spec, base, catalog):
    def forward(p, selected):
        return p, torch.tensor([[1., 0.], [0., 1.], [2., -2.]], dtype=D), None
    return forward


@pytest.mark.parametrize("multi", [False, True])
def test_pinned_round_trip(tmp_path, multi):
    def pin(name, data):
        raw = json.dumps(data).encode()
        (tmp_path / name).write_bytes(raw)
        return {"path": name, "sha256": bytes_sha256hex(raw)}

    costs = [[[1, 3], [3, 1]], [[1, 1], [3, 3]], [[1, 1], [3, 3]]]
    if not multi:
        costs = [[x for x, _ in row] for row in costs]
    catalog = dict(groups=["a", "b", "c"], candidate_formats=["left", "right"], costs=costs,
                   valid=[[True, True]] * 3)
    warm = {"a": "left", "b": "right", "c": "right"}
    spec = dict(catalog=pin("catalog.json", catalog), warm_start=pin("warm.json", warm), fixed_groups=["c"],
                target=[7, 8] if multi else 7, forward_factory=f"{__name__}:_factory",
                config=dict(steps=3, grad_accum_steps=2, gumbel_noise=False, seed=43))
    out = tmp_path / "out"
    result = runner.run_rco_campaign(spec, tmp_path, out, forward_factory=_factory)
    assert result.assignment == ({"a": "left", "b": "left", "c": "right"} if multi else warm)
    assert result.final_probs[2, 1] == 1
    assert result.hard_dp_cost.tolist() == ([5., 7.] if multi else 7.)
    cli = tmp_path / "cli"
    runner.main([str(tmp_path / pin("spec.json", spec)["path"]), str(cli)])
    for name in ("assignment.json", "rco_receipt.json"):
        assert (out / name).read_bytes() == (cli / name).read_bytes()
    assert json.loads((out / "assignment.json").read_bytes()) == result.assignment
    receipt = json.loads((out / "rco_receipt.json").read_bytes())
    assert receipt["schema"] == "prismaquant.pact_rco.receipt.v1"
    assert receipt["pins"] == {key: spec[key] for key in ("catalog", "warm_start")}
    assert receipt["hard_dp_cost"] == receipt["telemetry"][-1]["hard_dp_cost"] == result.hard_dp_cost.tolist()
    assert [row["tau"] for row in receipt["telemetry"]] == [1., .75, .5]
    for row in receipt["telemetry"]:
        assert {"step", "kl", "retraction_iters", "grad_raw_norm", "grad_proj_norm"} <= row.keys()
        assert row["expected_cost"] == pytest.approx(spec["target"])
    (tmp_path / "warm.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        runner.run_rco_campaign(spec, tmp_path, tmp_path / "bad")


@pytest.mark.parametrize("bad", [dict(steps=True), dict(lr=0), dict(tau_end=float("nan")), dict(seed=-1),
                                 dict(hard=1), dict(sharpness=-1), dict(max_dp_bins=0), dict(temperature=False)])
def test_strict_config(bad):
    with pytest.raises(ValueError, match="RCO refused"):
        runner.RCOConfig(**bad)
