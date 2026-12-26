"""RCO CPU tests. One worker, one torch thread, 2 GiB including native solvers."""
import json
import weakref
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from itertools import product

import pytest
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from prismaquant import pact_campaign_io
from prismaquant import pact_exact_v2 as pact
from prismaquant import pact_rco as rco
from prismaquant import pact_rco_runner as runner
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex

D = torch.float64
_SCALES = dict(ticks_per_ms=1_000_000, loss_scale=37)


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
    rco.project_gradient(a, c, valid=valid)
    rco.retraction(a, c, target, valid=valid, rtol=1e-12)
    rco.vector_transport(opt, a, c, valid=valid)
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


@pytest.mark.parametrize("m,hard,needs_x", list(product((2, 8), (False, True), (False, True))))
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
    x.requires_grad_(needs_x)
    y = rco.rco_linear(x, p, valid[0], "g", provider, bias=bias.requires_grad_(), hard=hard, selected_idx=k)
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

    result = runner.run_rco_search(["a", "b"], ["small", "large"], costs, mask, 4, lambda valid: forward,
                                   warm_start={"a": "small", "b": "small"},
                                   config=runner.RCOConfig(steps=24, lr=.2, hard=False, gumbel_noise=False))
    assert result.assignment == {"a": "large", "b": "large"} and result.hard_dp_cost == cost
    joint = [rco.rco_kl_loss(errors[:, k].sum(0, keepdim=True), teacher) for k in (0, 1)]
    assert joint[1] == 0 < joint[0]
    # The lowest budget sets the other logit to -inf. Rounding uses only the finite support.
    saturated = runner.run_rco_search(["a"], ["small", "large"], costs[:1], None, 1, lambda valid: lambda p, i: p[0, 1],
                                      config=runner.RCOConfig(steps=1))
    assert saturated.assignment == {"a": "small"} and saturated.final_alpha[0, 1].isneginf()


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
    # Two bins choose [0, 1] and leave 3 of 7 free units. The exact fill spends them on group 0.
    for cap, bins, choice, cost, mode, before in [(10, 7, [1, 1], 10, "exact_single_dp", 0),
                                                  (10, 2, [1, 1], 10, "binned_single_dp_greedy_fill", 3),
                                                  (3, 1, [0, 0], 3, "exact_single_dp", 0)]:
        r = rco.round_assignment_dp_detailed(scores, c, valid, cap, max_bins=bins)
        assert (r.chosen, r.cost, r.rounding_mode, r.unused_budget, r.dp_unused_budget) == (
            choice, cost, mode, cap - cost, before)
        assert rco.round_assignment_dp(scores, c, valid, cap, max_bins=bins) == (r.chosen, r.cost)
    with pytest.raises(ValueError, match="score"):
        rco.round_assignment_dp(scores, torch.zeros_like(c), None, 3)
    huge = torch.tensor([[2**53, 2**53 + 1]])
    chosen, cost = rco.round_assignment_dp(scores[:1, :2], huge, None, 2**53)
    assert chosen == [0] and cost == 2**53
    # A fractional relaxation exists but neither whole option fits.
    with pytest.raises(ValueError, match="infeasible"):
        rco.round_assignment_dp(scores[:1, :2], torch.tensor([[[1, 3], [3, 1]]]), None, torch.tensor([2, 2]))


def _factory(spec, base, catalog, valid):
    assert valid.dtype == torch.bool and valid[:2].all() and valid[2].tolist() == [False, True]

    def forward(p, selected):
        return p, torch.tensor([[1., 0.], [0., 1.], [2., -2.]], dtype=D), None
    return forward


@pytest.mark.parametrize("multi", [False, True])
def test_pinned_round_trip(tmp_path, monkeypatch, multi):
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
                factory_pins=dict(teacher=dict(path="teacher.json", sha256="0" * 64)),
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
    assert receipt["schema"] == "prismaquant.pact_rco.receipt.v2"
    assert receipt["rounding_mode"] == ("exact_multi_dp" if multi else "exact_single_dp")
    assert receipt["unused_budget"] == receipt["dp_unused_budget"] == ([2., 1.] if multi else 0.)
    assert receipt["factory_name"] == f"{__name__}:_factory" and receipt["factory_pins"] == spec["factory_pins"]
    assert (receipt["device"], receipt["torch_version"]) == ("cpu", torch.__version__)
    assert receipt["git_commit"] is None or len(receipt["git_commit"]) in (40, 64)
    monkeypatch.setenv("PRISMAQUANT_IDENTITY_GIT_COMMIT", "c" * 40)
    runner.run_rco_campaign(spec, tmp_path, tmp_path / "container", forward_factory=_factory)
    assert json.loads((tmp_path / "container" / "rco_receipt.json").read_bytes())["git_commit"] == "c" * 40
    assert not receipt["repricing_verified"] and receipt["repriced_totals"] is None
    assert receipt["catalog_scope_digest"] is receipt["plan_scope_digest"] is receipt["plan_caps"] is None
    assert receipt["plan_ticks_per_ms"] is receipt["plan_loss_scale"] is receipt["plan_sha256"] is None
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


def test_ten_thousand_groups_spend_the_binned_remainder():
    rng = torch.Generator().manual_seed(6472)
    params = torch.randint(10**5, 10**7, (10_000, 1), generator=rng)
    # Tenths of a bit per weight for three formats, plus odd bytes so that no common unit fits 16,384 bins.
    costs = params * torch.tensor([[45, 60, 85]]) + torch.randint(0, 7, (10_000, 3), generator=rng)
    scores = torch.randn(costs.shape, generator=rng, dtype=D).sort(1).values
    low, high = costs[:, 0].sum().item(), costs[:, 2].sum().item()
    target = low + (high - low) * 2 // 5
    r = rco.round_assignment_dp_detailed(scores, costs, None, target)
    total = costs.gather(1, torch.tensor(r.chosen)[:, None]).sum().item()
    assert r.rounding_mode == "binned_single_dp_greedy_fill"
    assert total <= target and r.cost == total and r.unused_budget == target - total
    assert r.unused_budget < .01 * (target - low) and 100 * r.unused_budget < r.dp_unused_budget


def test_v89_rungs_leave_less_than_one_upgrade_unused():
    rng = torch.Generator().manual_seed(89)
    # The v89 expert rungs differ by a 3-byte header, so the common unit is one byte.
    costs = torch.randint(10**6, 10**7, (10_000, 1), generator=rng) + torch.tensor([[0, 393_220, 786_443]])
    scores = torch.randn(costs.shape, generator=rng, dtype=D).sort(1).values
    target = costs[:, 0].sum().item() + 4_000 * 786_443
    r = rco.round_assignment_dp_detailed(scores, costs, None, target)
    total = costs.gather(1, torch.tensor(r.chosen)[:, None]).sum().item()
    assert r.rounding_mode == "binned_single_dp_greedy_fill" and total == r.cost <= target
    assert r.unused_budget == target - total < 393_220 < r.dp_unused_budget


def test_fixed_groups_see_the_mask_and_skip_candidate_gradients():
    weights = torch.randn((3, 3, 2, 2), generator=torch.Generator().manual_seed(5), dtype=D)
    provider = CountingProvider(dict(zip("abc", weights)))
    x = torch.ones(1, 2, dtype=D)
    seen = []

    def make_forward(valid):
        seen.append(valid)

        def forward(p, selected):
            return sum(rco.rco_linear(x, p[i], valid[i], g, provider, selected_idx=selected[i]).square().sum()
                       for i, g in enumerate("abc"))
        return forward

    def search(fixed):
        return runner.run_rco_search(list("abc"), ["x", "y", "z"], torch.tensor([[1., 2., 3.]] * 3, dtype=D),
                                     None, 7., make_forward, warm_start=dict(a="y", b="y", c="z"),
                                     fixed_groups=fixed, config=runner.RCOConfig(steps=2, grad_accum_steps=2))

    result = search(["c"])
    assert seen[0][2].tolist() == [False, False, True] and seen[0][:2].all()
    calls = Counter(provider.calls)
    # Forward only for the fixed group: two steps of two windows. Free groups also stream every candidate back.
    assert {key: n for key, n in calls.items() if key[0] == "c"} == {("c", 2): 4}
    assert {k for g, k in calls if g == "a"} == {0, 1, 2} and sum(n for (g, _), n in calls.items() if g == "a") == 16
    assert result.assignment["c"] == "z" and result.final_probs[2, 2] == 1
    seen.clear()
    with pytest.raises(ValueError, match="every group is fixed"):
        search(list("abc"))
    assert not seen


@pytest.mark.parametrize("hard", [True, False])
def test_bf16_candidate_gradient_multiplies_in_fp32(hard):
    rng = torch.Generator().manual_seed(17)
    x, dy = (torch.randn(shape, generator=rng).bfloat16() for shape in [(64, 32), (64, 48)])
    weights = torch.randn((2, 48, 32), generator=rng).bfloat16()
    p = torch.tensor([.25, .75], dtype=D, requires_grad=True)
    x.requires_grad_(not hard)  # Soft mode with an input gradient takes the dy @ w path.
    y = rco.rco_linear(x, p, torch.ones(2, dtype=torch.bool), 0, CountingProvider({0: weights}), hard=hard)
    dp = torch.autograd.grad(y, (p, x) if not hard else p, dy)[0]
    pairs = [(dy.T @ x, w) for w in weights] if hard else [(dy @ w, x) for w in weights]
    wide = torch.stack([(a.float() * b.float()).sum(dtype=D) for a, b in pairs])
    narrow = torch.stack([(a * b).sum(dtype=D) for a, b in pairs])
    assert torch.equal(dp, wide) and not torch.equal(dp, narrow)


def _plan(menus, *, first_use=(), fixed=(), scratch=0):
    """One rank and one phase. Each menu maps a format to (wire, resident, needs)."""
    lane = (("rco", "option"),)
    blocks = tuple(tuple(pact.PricedBlockOption(((g, f),), 0, wire, (resident,), (scratch,), (0,), frozenset(needs),
                                                (0,), lane, lane) for f, (wire, resident, needs) in menu.items())
                   for g, menu in menus.items())
    edges = tuple(pact.EdgeFactor(0, str(i), i - 1, i, {}, equivalent_zero=True) for i in range(1, len(blocks)))
    return pact.PricedExecutionPlan(blocks, edges, frozenset(fixed), dict(first_use), {frozenset(): (0,)}, 2, (2,),
                                    pact.PlacementRule((0,)), (Fraction(1),), "scope")


def _scalar_factory(spec, base, catalog, valid):
    return lambda p, selected: (p * torch.arange(3.)).sum()


def _unexpected_factory(*args):
    pytest.fail("factory called before input checks completed")


def test_pact_catalog_and_exact_repricing(tmp_path, monkeypatch):
    embed, table = ("table", 0, "embed"), ("table", 0, "L1.codebook")
    groups = {"L0.E3.w13": dict(NVFP4=(4, 4, ()), FP8=(8, 8, ())),
              "L0.E3.w2": dict(NVFP4=(4, 4, ()), FP8=(8, 8, ()), BF16=(16, 16, ())),
              "L1.E3.w13": dict(FP8=(8, 8, (table,)))}
    prices = {embed: (5, (5,)), table: (3, (3,))}

    def plan(**kw):
        return _plan(groups, first_use=prices, fixed=[embed], **kw)

    catalog = rco.catalog_from_plan(plan(), columns=("wire", "resident"))
    assert catalog == dict(groups=list(groups), candidate_formats=["BF16", "FP8", "NVFP4"],
                           costs=[[[0, 0], [8, 8], [4, 4]], [[16, 16], [8, 8], [4, 4]], [[0, 0], [11, 11], [0, 0]]],
                           valid=[[False, True, True], [True] * 3, [False, True, False]], offset=[7, 7],
                           scope_digest="scope")
    assert rco.catalog_from_plan(plan())["costs"] == [[0, 8, 4], [16, 8, 4], [0, 11, 0]]
    with pytest.raises(ValueError, match="shared item"):
        rco.catalog_from_plan(_plan(dict(groups, **{"L0.E3.w13": dict(FP8=(8, 8, (table,)))}), first_use=prices))
    with pytest.raises(ValueError, match="unknown catalog column"):
        rco.catalog_from_plan(plan(), columns=("bytes",))
    lane = (("rco", "option"),)
    coupled = pact.PricedBlockOption((("a", "FP8"), ("b", "FP8")), 0, 1, (1,), (0,), (0,), frozenset(), (0,),
                                     lane, lane)
    with pytest.raises(ValueError, match="couples several members"):
        rco.catalog_from_plan(pact.PricedExecutionPlan(((coupled,),), (), frozenset(), {}, {frozenset(): (0,)}, 0,
                                                       (0,), pact.PlacementRule((0,)), (Fraction(1),), "s"))
    pick = {"L0.E3.w13": "NVFP4", "L0.E3.w2": "FP8", "L1.E3.w13": "FP8"}
    assert rco.reprice_on_plan(plan(), pact.Caps(30, (30,), None, 0), pick).wire == 2 + 5 + 4 + 8 + 11
    for caps, assignment, match in [(pact.Caps(29, None, None, 0), pick, "exceeds PACT caps"),
                                    (pact.Caps(30, None, None, 0), dict(pick, **{"L1.E3.w13": "NVFP4"}), "re-pricing"),
                                    (pact.Caps(30, None, None, 0), {"L0.E3.w13": "NVFP4"}, "re-pricing")]:
        with pytest.raises(ValueError, match=f"RCO refused: .*{match}"):
            rco.reprice_on_plan(plan(), caps, assignment)

    raw = json.dumps(rco.catalog_from_plan(plan(scratch=100), columns=("resident",))).encode()
    (tmp_path / "catalog.json").write_bytes(raw)
    spec = dict(catalog=dict(path="catalog.json", sha256=bytes_sha256hex(raw)), target=27 - 7, config=dict(steps=2))

    def run(name, placement, fixed_wire=2):
        return runner.run_rco_campaign(spec, tmp_path, tmp_path / name, forward_factory=_scalar_factory,
                                       plan=replace(plan(scratch=100), fixed_wire=fixed_wire),
                                       caps=pact.Caps(10**6, None, (placement,), 0))

    # Exact rounding gives 19 of 20 catalog bytes plus 7 fixed. The 100-byte scratch peak is not additive.
    with pytest.raises(ValueError, match="RCO refused: re-priced assignment exceeds PACT caps"):
        run("over", 125)
    run("fits", 127)
    receipt = json.loads((tmp_path / "fits" / "rco_receipt.json").read_bytes())
    assert receipt["plan_scope_digest"] == receipt["catalog_scope_digest"] == "scope"
    assert receipt["plan_caps"] == dict(wire=10**6, resident=None, placement=[127], latency=0, ticks_per_ms=1)
    assert receipt["plan_ticks_per_ms"] == receipt["plan_loss_scale"] == 1
    assert receipt["plan_sha256"] == codec.sha256(rco.priced_plan_to_json(plan(scratch=100), ticks_per_ms=1, loss_scale=1))
    run("other", 127, fixed_wire=3)
    other = json.loads((tmp_path / "other" / "rco_receipt.json").read_bytes())
    assert other["plan_scope_digest"] == "scope" and other["plan_sha256"] != receipt["plan_sha256"]
    assert receipt["pins"] == {"catalog": spec["catalog"]}
    assert receipt["repricing_verified"] and receipt["hard_dp_cost"] == 19 and receipt["repriced_totals"] == dict(
        loss=0, wire=26, resident_by_rank=[26], placement_by_rank=[126], workload_ticks=0)
    real = pact_campaign_io.write

    def crash(root, name, data):
        if name != "assignment.json":
            raise OSError("disk full")
        return real(root, name, data)

    monkeypatch.setattr(pact_campaign_io, "write", crash)
    with pytest.raises(OSError, match="disk full"):
        run("crash", 127)
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "keep").write_text("")
    with pytest.raises(ValueError, match="absent or empty"):
        run("full", 127)
    # Short rank-cap vectors must be refused rather than silently dropping a placement overrun.
    for bad_caps in (pact.Caps(10**6, (), (125,), 0), pact.Caps(10**6, (10**6,), (), 0)):
        with pytest.raises(ValueError, match="RCO refused: PACT re-pricing"):
            rco.reprice_on_plan(plan(scratch=100), bad_caps, pick)
        with pytest.raises(ValueError, match="RCO refused: PACT re-pricing"):
            runner.run_rco_campaign(spec, tmp_path, tmp_path / "bad_caps", forward_factory=_unexpected_factory,
                                    plan=plan(scratch=100), caps=bad_caps)
    # Converter validates the PACT plan up front (rejecting unpriced needs and duplicate bindings).
    missing_item = ("table", 0, "unpriced")
    with pytest.raises(ValueError, match="RCO refused: invalid PACT plan"):
        rco.catalog_from_plan(_plan({"a": dict(FP8=(4, 4, (missing_item,)))}, first_use={}))
    dup = pact.PricedBlockOption((("a", "FP8"),), 0, 1, (1,), (0,), (0,), frozenset(), (0,), lane, lane)
    with pytest.raises(ValueError, match="RCO refused: invalid PACT plan"):
        rco.catalog_from_plan(pact.PricedExecutionPlan(((dup, dup),), (), frozenset(), {}, {frozenset(): (0,)}, 0,
                                                       (0,), pact.PlacementRule((0,)), (Fraction(1),), "s"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["catalog.json", "fits", "full", "other"]


@pytest.mark.parametrize("mutation", ["setup", "window", "clear"])
def test_factory_mutation_cannot_alter_assignment_or_receipt(tmp_path, mutation):
    # Both free choices fit. The warm start and the loss strictly prefer candidate 1.
    catalog = dict(groups=["g0", "g1"], candidate_formats=["left", "right"], costs=[[2, 2], [1, 3]],
                   scope_digest="original")
    raw = json.dumps(catalog).encode()
    (tmp_path / "cat.json").write_bytes(raw)
    warm_raw = json.dumps({"g0": "right", "g1": "left"}).encode()
    (tmp_path / "warm.json").write_bytes(warm_raw)
    spec = dict(catalog=dict(path="cat.json", sha256=bytes_sha256hex(raw)),
                warm_start=dict(path="warm.json", sha256=bytes_sha256hex(warm_raw)),
                target=3, fixed_groups=["g1"], factory_pins=dict(teacher=dict(path="t0", sha256="a"*64, byte_count=0)),
                config=dict(steps=2, gumbel_noise=False))
    original = json.loads(json.dumps(spec))

    def mutating_factory(sp, base, cat, valid):
        cat["scope_digest"] = "tampered"
        cat["candidate_formats"].reverse()
        cat["groups"].reverse()
        assert valid.tolist() == [[True, True], [True, False]]
        if mutation == "setup":
            valid[0, 1] = False
        sp["target"] = 999
        sp["factory_pins"]["teacher"]["path"] = "tampered"
        sp["catalog"]["sha256"] = "0" * 64

        def forward(p, selected):
            cat["candidate_formats"].append("bogus")
            valid[1, 1] = True
            if mutation == "clear":
                valid[0].fill_(False)
            else:
                valid[0, 1] = False
            sp["factory_pins"]["teacher"]["sha256"] = "b"*64
            return -p[0, 1]
        return forward

    result = runner.run_rco_campaign(spec, tmp_path, tmp_path / "out", forward_factory=mutating_factory)
    assert result.assignment == {"g0": "right", "g1": "left"}
    assert result.final_probs[0, 1] > result.final_probs[0, 0]
    assert result.final_probs[1].tolist() == [1., 0.]
    receipt = json.loads((tmp_path / "out" / "rco_receipt.json").read_bytes())
    assert receipt["target"] == 3 and receipt["factory_pins"] == original["factory_pins"]
    assert receipt["catalog_scope_digest"] == "original"
    assert receipt["pins"]["catalog"]["sha256"] == bytes_sha256hex(raw)
    assert spec == original


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_fixed_only_window_in_mixed_search(order):
    weights = torch.randn((2, 2, 2, 2), generator=torch.Generator().manual_seed(11), dtype=D)
    provider = CountingProvider({0: weights[0], 1: weights[1]})
    x = torch.ones(1, 2, dtype=D)  # frozen input, no bias
    turn = iter(order)

    def make_forward(valid):
        def forward(p, selected):
            i = next(turn)
            return rco.rco_linear(x, p[i], valid[i], i, provider, selected_idx=selected[i]).square().sum()
        return forward

    result = runner.run_rco_search(["fixed", "free"], ["a", "b"], torch.tensor([[1., 2.], [1., 2.]], dtype=D),
                                   None, 2.5, make_forward, warm_start={"fixed": "a", "free": "a"},
                                   fixed_groups=["fixed"], config=runner.RCOConfig(steps=1, grad_accum_steps=2))
    assert result.assignment["fixed"] == "a"
    calls = Counter(provider.calls)
    # Fixed group runs in forward only (once); free group runs forward (once) + backward (both candidates).
    assert {k: n for k, n in calls.items() if k[0] == 0} == {(0, 0): 1}
    assert {c for g, c in calls if g == 1} == {0, 1}


def test_greedy_fill_extreme_binary_fraction_no_overflow():
    costs = torch.tensor([[0., 4.], [0., 4.], [0., 2.**-1022]], dtype=D)
    scores = torch.tensor([[0., 2.], [0., 1.], [0., 0.]], dtype=D)
    r = rco.round_assignment_dp_detailed(scores, costs, None, 8., max_bins=1)
    assert r.chosen == [1, 1, 0] and r.cost == 8. and r.unused_budget == 0.
    assert r.dp_unused_budget == 4. and r.rounding_mode == "binned_single_dp_greedy_fill"


def _priced_example():
    family, shared = ("family", None, "base"), ("table", None, "shared")
    fixed, local = ("table", 0, "fixed"), ("table", 1, "local")
    first = {local: (3, (0, 7)), fixed: (2, (4, 0)), shared: (5, (0, 0)), family: (0, (0, 0))}
    lanes = (("x", "in"), ("y", "in"))
    menu = tuple(pact.PricedBlockOption((("a", name),), -9, wire, (3, 2), (5, 6), (3, 4), frozenset([local]),
                                       (6, 10), lanes, (("x", "out"), ("y", "out")))
                 for name, wire in (("left", 1), ("right", 3)))
    edges = (pact.EdgeFactor(0, "load", "start", 0, {(("stock", "start"), lanes[0]): 3}, multiplicity=2),
             pact.EdgeFactor(1, "finish", 0, "end", {}, equivalent_zero=True))
    rule = pact.PlacementRule((1, 2), True, (0, 8), (4, 6), (1, 2), (1, 1))
    return pact.PricedExecutionPlan((menu,), edges, frozenset([family, shared, fixed]), first,
                                    {frozenset([family]): (-3, 5)}, 2, (2, 3), rule,
                                    (Fraction(1, 3), Fraction(2, 5)), "two-rank", 17)


def test_priced_plan_json_exact_round_trip():
    plan = _priced_example()
    doc = rco.priced_plan_to_json(plan, **_SCALES)
    assert doc["schema"] == "prismaquant.pact_priced_plan.v1"
    assert doc["phase_weights"] == [[1, 3], [2, 5]]
    assert rco.priced_plan_from_json(json.loads(json.dumps(doc))) == plan
    assert rco.priced_plan_with_scales_from_json(doc) == (plan, 37, 1_000_000)
    reordered = replace(plan, first_use=dict(reversed(plan.first_use.items())))
    assert json.dumps(rco.priced_plan_to_json(reordered, **_SCALES)) == json.dumps(doc)
    for caps in (pact.Caps(13, (9, 12), (20, 27), 9), pact.Caps(2**70, None, None, -3)):
        raw = json.loads(json.dumps(rco.caps_to_json(caps, ticks_per_ms=1_000_000)))
        assert rco.caps_with_scale_from_json(raw) == (caps, 1_000_000)
        assert rco.caps_from_json(raw) == rco.caps_from_json(dict(raw, schema="prismaquant.pact_caps.v1")) == caps


@pytest.mark.parametrize("change", [
    lambda d: d.update(schema="unknown"), lambda d: d.pop("tuple_extensions"),
    lambda d: d.update(fixed_resident=None), lambda d: d.update(fixed_wire=False),
    lambda d: d.update(phase_weights=[[1, True], [2, 5]]), lambda d: d.update(phase_weights=[[1, 0]]),
    lambda d: d.update(phase_weights=[0.1, 0.5]), lambda d: d.update(scope_digest=""),
    lambda d: d["edges"][0].pop("multiplicity"), lambda d: d["edges"][0].update(phase=False),
    lambda d: d["edges"][1].update(equivalent_zero=1), lambda d: d["edges"][0].update(ticks=[]),
    lambda d: d["edges"][0]["ticks"].extend(d["edges"][0]["ticks"]),
    lambda d: d["placement"].update(extra=0), lambda d: d["placement"].update(charge_activation=1),
    lambda d: d["blocks"][0][0].update(needs=[["table", True, "local"]]),
    lambda d: d["blocks"][0][0].update(wire=1.0), lambda d: d["blocks"][0][0].pop("entry"),
    lambda d: d["blocks"][0][0].update(block_ticks=[1, 10]), lambda d: d.update(blocks=[]),
    lambda d: d["first_use"].extend(d["first_use"]), lambda d: d["fixed_ids"].extend(d["fixed_ids"]),
    lambda d: d["checkpoint_ticks"].extend(d["checkpoint_ticks"]), lambda d: d.update(checkpoint_ticks={}),
])
def test_priced_plan_refuses_invalid_json(change):
    doc = rco.priced_plan_to_json(_priced_example(), **_SCALES)
    change(doc)
    with pytest.raises(ValueError, match="RCO refused"):
        rco.priced_plan_from_json(doc)


@pytest.mark.parametrize("change", [dict(schema=None), dict(extra=1), dict(wire=True), dict(latency=0.0),
                                    dict(resident=[False]), dict(placement=[-1]), dict(resident=[]),
                                    dict(placement=[1, 2]), dict(resident="1")])
def test_caps_refuse_invalid_json(change):
    caps = dict(wire=10, resident=[1], placement=[1], latency=0, ticks_per_ms=1)
    for doc in (caps | change, {"wire": 10, "latency": 0, "ticks_per_ms": 1}):
        with pytest.raises(ValueError, match="RCO refused"):
            rco.caps_from_json(doc)


def _prefer_left(spec, base, catalog, valid):
    return lambda p, selected: p[0, 1]


@pytest.fixture
def pricing(tmp_path):
    def pin(name, value):
        return pact_campaign_io.write(tmp_path, name, json.dumps(value).encode())

    plan = _priced_example()
    limits = dict(wire=13, resident=[9, 12], placement=[20, 27], latency=9, ticks_per_ms=1_000_000)
    spec = dict(catalog=pin("catalog", rco.catalog_from_plan(plan)), target=5, config=dict(steps=1, gumbel_noise=False),
                forward_factory=f"{__name__}:_prefer_left")
    return spec, pin("plan", rco.priced_plan_to_json(plan, **_SCALES)), pin("caps", limits), limits


@pytest.mark.parametrize("mode", ["files", "flags", "spec", "inline", "mixed"])
def test_runner_cli_repricing(tmp_path, pricing, mode):
    spec, plan, caps, limits = pricing
    pins = dict(catalog=spec["catalog"], plan=plan)
    args = []
    if mode in ("files", "flags", "mixed"):
        args += ["--plan", "plan", "--plan-sha256", plan["sha256"]]
        pins["plan"] = dict(path="plan", sha256=plan["sha256"])
    else:
        spec["plan"] = plan
    if mode == "files":
        args += ["--caps", "caps", "--caps-sha256", caps["sha256"]]
        pins["caps"] = dict(path="caps", sha256=caps["sha256"])
    elif mode == "flags":
        args += ["--wire-cap-bytes", "13", "--resident-cap-bytes", "9,12", "--placement-cap-bytes", "20,27",
                 "--latency-cap-ticks", "9", "--ticks-per-ms", "1000000"]
    elif mode == "inline":
        spec["caps"] = limits
    else:
        spec["caps"] = pins["caps"] = caps
    path, out = tmp_path / "spec", tmp_path / "out"
    path.write_text(json.dumps(spec))
    runner.main([str(path), str(out), *args])
    assert json.loads((out / "assignment.json").read_text()) == {"a": "left"}
    receipt = json.loads((out / "rco_receipt.json").read_text())
    assert receipt["repricing_verified"] is True
    assert receipt["plan_scope_digest"] == receipt["catalog_scope_digest"] == "two-rank"
    assert (receipt["plan_loss_scale"], receipt["plan_ticks_per_ms"]) == (37, 1_000_000)
    assert receipt["plan_sha256"] == codec.sha256(json.loads((tmp_path / "plan").read_bytes()))
    assert receipt["plan_caps"] == limits and receipt["pins"] == pins
    assert receipt["repriced_totals"] == dict(loss=-9, wire=13, resident_by_rank=[9, 12],
                                               placement_by_rank=[20, 27], workload_ticks=9)


@pytest.mark.parametrize("case", [
    "plan", "plan-sha256", "caps", "caps-sha256", "plan-only", "caps-only", "extra-plan", "extra-caps",
    "bad-plan", "bad-caps", "double-caps", "partial-caps", "no-ticks", "repeat-plan", "rank-width", "over-budget",
])
def test_runner_cli_refuses_ambiguous_or_invalid_pricing(tmp_path, pricing, case, capsys):
    spec, plan, caps, limits = pricing
    p = ["--plan", "plan", "--plan-sha256", plan["sha256"]]
    c = ["--caps", "caps", "--caps-sha256", caps["sha256"]]
    match = "RCO refused"
    if case in ("plan", "plan-sha256", "caps", "caps-sha256"):
        flags = p if case.startswith("plan") else c
        i = flags.index("--" + case)
        del flags[i:i+2]
    elif case == "plan-only":
        c = []
    elif case == "caps-only":
        p = []
    elif case == "extra-plan":
        spec["plan"] = plan
    elif case == "extra-caps":
        spec["caps"] = limits
    elif case in ("bad-plan", "bad-caps"):
        (p if case == "bad-plan" else c)[-1] = "0" * 64
        match = "SHA-256 mismatch"
    elif case == "double-caps":
        c += ["--wire-cap-bytes", "13", "--latency-cap-ticks", "9", "--ticks-per-ms", "1000000"]
        match = "conflicts with explicit caps"
    elif case == "no-ticks":
        c = ["--wire-cap-bytes", "13", "--latency-cap-ticks", "9"]
        match = "--ticks-per-ms"
    elif case == "partial-caps":
        c = ["--latency-cap-ticks", "9"]
    elif case == "repeat-plan":
        p += ["--plan", "plan"]
    else:
        c = []
        spec["caps"] = dict(limits, resident=[9], placement=None) if case == "rank-width" else dict(limits, latency=8)
        match = "wrong vector width" if case == "rank-width" else "exceeds PACT caps"
    path, out = tmp_path / "spec", tmp_path / "out"
    path.write_text(json.dumps(spec))
    with pytest.raises(SystemExit) as error:
        runner.main([str(path), str(out), *p, *c])
    assert error.value.code == 2 and match in capsys.readouterr().err
    assert not out.exists()


_TEACHER_PIN = dict(path="teacher/file", sha256="a"*64)


@pytest.mark.parametrize("pins", [
    None, [], "t0", 7, False, {"": _TEACHER_PIN}, {1: _TEACHER_PIN},
    *(dict(teacher=v) for v in ("t0", 0, [], False, None, {}, {"path": "file"}, {"sha256": "a"*64})),
    *(dict(teacher=dict(_TEACHER_PIN, **change)) for change in (
        dict(extra=0), dict(sha256="A"*64), dict(sha256="a"*63), dict(sha256="g"*64), dict(sha256=0),
        dict(byte_count=True), dict(byte_count=-1), dict(byte_count=1.0),
        *(dict(path=p) for p in ("", "x\0y", "a/../b", "../x", "a/..", " x", "x ", False,
                                 "x\x7fy", "x\x85y", "x\u2028y", "x\u2029y", "x\u202ey", "x\u2066y")))),
])
def test_factory_pins_are_strict(tmp_path, pricing, pins):
    spec, *_ = pricing
    with pytest.raises(ValueError, match="RCO refused: .*factory_pins"):
        runner.run_rco_campaign(dict(spec, factory_pins=pins), tmp_path, tmp_path / "out")


@pytest.mark.parametrize("key", ["catalog", "warm_start", "plan", "caps"])
@pytest.mark.parametrize("change", [dict(extra="untrusted"), dict(byte_count=0)])
def test_receipt_rejects_invalid_pin(tmp_path, pricing, key, change):
    spec, plan, caps, _ = pricing
    spec.update(plan=plan, caps=caps)
    spec[key] = spec.get(key, spec["catalog"]) | change
    expected = f"invalid {key} pin fields" if "extra" in change else f"{key} byte_count differs"
    with pytest.raises(ValueError, match=f"RCO refused: {expected}"):
        runner.run_rco_campaign(spec, tmp_path, tmp_path / "out", forward_factory=_unexpected_factory)


def test_repricing_checks_scope_and_sources_before_factory(tmp_path, pricing):
    spec, plan, caps, limits = pricing
    spec.pop("forward_factory")
    obj = _priced_example()
    budget = rco.caps_from_json(limits)
    out = tmp_path / "out"
    for key, pin in (("plan", plan), ("caps", caps)):
        with pytest.raises(ValueError, match=f"duplicate {key}"):
            runner.run_rco_campaign(spec | {key: pin}, tmp_path, out, plan=obj, caps=budget)
    for scope in (None, "", 1):
        with pytest.raises(ValueError, match="RCO refused: .*scope"):
            runner.run_rco_campaign(spec, tmp_path, out, plan=replace(obj, scope_digest=scope), caps=budget)
    for i, change in enumerate(({}, dict(scope_digest="other"), dict(scope_digest=None), dict(scope_digest=""),
                                dict(scope_digest=True))):
        pin = pact_campaign_io.write(tmp_path, f"wrong-{i}", json.dumps(change).encode())
        with pytest.raises(ValueError, match="RCO refused: .*scope_digest"):
            runner.run_rco_campaign(dict(spec, catalog=pin, plan=plan, caps=caps), tmp_path, out)
        if i >= 2:
            with pytest.raises(ValueError, match="RCO refused: .*scope_digest"):
                runner.run_rco_campaign(dict(spec, catalog=pin), tmp_path, out)
    assert not out.exists()


@pytest.mark.parametrize("key", ["loss_scale", "ticks_per_ms"])
@pytest.mark.parametrize("value", [None, False, True, 0, -1, 1.0, "1"])
def test_pricing_requires_positive_integer_scales(key, value):
    plan, caps = _priced_example(), pact.Caps(13, None, None, 9)
    scales = _SCALES | {key: value}
    with pytest.raises(ValueError, match=key):
        rco.priced_plan_to_json(plan, **scales)
    with pytest.raises(ValueError, match="RCO refused"):
        rco.reprice_on_plan(plan, caps, {"a": "left"}, **scales)
    docs = [(rco.priced_plan_from_json, rco.priced_plan_to_json(plan, **_SCALES))]
    if key == "ticks_per_ms":
        with pytest.raises(ValueError, match=key):
            rco.caps_to_json(caps, ticks_per_ms=value)
        docs.append((rco.caps_from_json, rco.caps_to_json(caps, ticks_per_ms=1)))
    for read, doc in docs:
        doc[key] = value
        if value is None:
            del doc[key]
        with pytest.raises(ValueError, match=key):
            read(doc)


def test_python_pricing_sources(tmp_path, pricing):
    spec, pin, caps, limits = pricing
    plan = _priced_example()
    out = tmp_path / "out"
    for source, budget, scales in ((pin, caps, dict(loss_scale=1)), (pin, caps, dict(ticks_per_ms=1)),
                                   (plan, caps, {}), (plan, limits, dict(ticks_per_ms=1)),
                                   (plan, rco.caps_from_json(limits), dict(ticks_per_ms=True))):
        with pytest.raises(ValueError, match="RCO refused: .*([tT]icks|loss_scale)"):
            runner.run_rco_campaign(spec, tmp_path, out, plan=source, caps=budget, **scales,
                                    forward_factory=_unexpected_factory)
    runner.run_rco_campaign(spec, tmp_path, out, plan=plan, caps=caps, **_SCALES)
    receipt = json.loads((out / "rco_receipt.json").read_bytes())
    assert (receipt["plan_loss_scale"], receipt["plan_ticks_per_ms"]) == (37, 1_000_000)
    assert receipt["plan_caps"] == limits and "plan" not in receipt["pins"]


@pytest.mark.parametrize("costs,offset,target", [
    ([[[3, 9], [3, 9]]], [6, 3], [3, 9]),
    ([[[4, 3, 9], [6, 3, 9]]], [9, 6, 3], [5, 3, 9]),
])
def test_search_with_pins_and_two_rank_prices(tmp_path, pricing, costs, offset, target):
    _, plan, caps, _ = pricing
    result = runner.run_rco_search(["a"], ["left", "right"], torch.tensor(costs), None, torch.tensor(target),
        lambda mask: lambda p, i: p[0, 1], config=runner.RCOConfig(steps=1, gumbel_noise=False),
        base=tmp_path, plan=plan, caps=caps, offset=offset, **_SCALES)
    assert result.assignment == {"a": "left"} and result.repriced.resident_by_rank == (9, 12)


@pytest.mark.parametrize("flag,value", [
    ("--wire-cap-bytes", "0_6"), ("--latency-cap-ticks", "+6"), ("--resident-cap-bytes", " 6"),
    ("--placement-cap-bytes", "2,٦"), ("--wire-cap-bytes", "-1"), ("--ticks-per-ms", "0"),
    ("--ticks-per-ms", "+6"), ("--latency-cap-ticks", "-٦"), ("--resident-cap-bytes", "1,,2"),
])
def test_strict_cli_integers(capsys, flag, value):
    with pytest.raises(SystemExit) as error:
        runner.main(["spec", "out", flag, value])
    message = capsys.readouterr().err
    assert error.value.code == 2 and f"argument {flag}: expected" in message and "<lambda>" not in message


def test_runner_preserves_factory_errors_and_checks_spec_keys(tmp_path, pricing, monkeypatch):
    spec, *_ = pricing
    for key in ("Plan", "cap"):
        with pytest.raises(ValueError, match=f"unknown spec fields.*{key}"):
            runner.run_rco_campaign(spec | {key: {}}, tmp_path, tmp_path / "out", forward_factory=_unexpected_factory)

    def broken(spec, *args):
        assert spec["factory_config"] == {"model": "fixture"}
        raise RuntimeError("factory failed")

    monkeypatch.setitem(globals(), "_prefer_left", broken)
    path = tmp_path / "spec"
    path.write_text(json.dumps(dict(spec, factory_config={"model": "fixture"})))
    with pytest.raises(RuntimeError, match="factory failed"):
        runner.main([str(path), str(tmp_path / "out")])


def _two_groups():
    return _plan(dict(a=dict(left=(2, 6, ()), right=(4, 10, ())),
                      b=dict(left=(6, 2, ()), right=(10, 4, ()))))


@pytest.mark.parametrize("columns,target,expected", [
    (("wire",), 11, 8), (("resident",), 11, 8), (("wire", "resident"), [11, 11], [8, 8]),
])
def test_reordered_catalog_matches_one_projection(columns, target, expected):
    plan = _two_groups()
    catalog = rco.catalog_from_plan(plan, columns=columns)
    costs = torch.tensor(catalog["costs"]).flip(0)
    costs[0] = costs[0].flip(0)
    result = runner.run_rco_search(["b", "a"], [["right", "left"], ["left", "right"]], costs, None,
        torch.tensor(target) if isinstance(target, list) else target, lambda mask: lambda p, i: p[0, 0] + p[1, 1],
        plan=plan, caps=pact.Caps(20, (20,), None, 0), offset=catalog["offset"],
        config=runner.RCOConfig(steps=1, gumbel_noise=False))
    assert result.assignment == {"a": "left", "b": "left"}
    assert result.hard_dp_cost.tolist() == expected and result.repriced.wire == 10


@pytest.mark.parametrize("change,reason", [
    (dict(groups=["a", "other"]), "groups"), (dict(groups=["a"], costs=[[2, 4]], valid=[[True, True]]), "groups"),
    (dict(candidate_formats=["left", "unknown"]), "format"), (dict(costs=[[1, 2], [3, 5]]), "prices"),
    (dict(costs=[[2, 4], [2, 4]]), "prices"), (dict(offset=[1]), "offset"), (dict(offset=None), "offset"),
])
def test_invalid_catalog_refused_before_factory(tmp_path, change, reason):
    plan = _two_groups()
    catalog = rco.catalog_from_plan(plan) | change
    pin = pact_campaign_io.write(tmp_path, "catalog", codec.encoded(catalog))
    with pytest.raises(ValueError, match=f"RCO refused: .*{reason}"):
        runner.run_rco_campaign(dict(catalog=pin, target=11), tmp_path, tmp_path / "out", plan=plan,
                                caps=pact.Caps(20, None, None, 0), forward_factory=_unexpected_factory)


def test_wire_bound_uses_fixed_items_and_effective_mask():
    fixed = ("table", None, "fixed")
    plan = replace(_two_groups(), fixed_ids=frozenset([fixed]), first_use={fixed: (3, (0,))})
    with pytest.raises(ValueError, match="minimum wire bytes 15 exceed cap 14"):
        runner.run_rco_search(["a", "b"], ["left", "right"], torch.tensor([[2, 4], [6, 10]]), None, 12,
            _unexpected_factory, warm_start={"a": "right", "b": "left"}, fixed_groups=["a"],
            plan=plan, caps=pact.Caps(14, None, None, 0))
    signed = _plan(dict(a=dict(left=(-2, 1, ()), right=(2, 1, ()))))
    assert rco.minimum_wire_bytes(signed, ["a"], [["left", "right"]], torch.tensor([[True, True]])) == 0


def test_coupled_blocks_require_a_joint_option_before_factory():
    template = _two_groups()
    options = tuple(replace(o, assignment=(("a", fmt), ("b", fmt)))
                    for o, fmt in zip(template.blocks[0], ("left", "right")))
    plan = replace(template, blocks=(options,), edges=())
    for menu, reason in ((["left", "right"], "no valid joint option"), (["left", "other"], "format")):
        with pytest.raises(ValueError, match=f"RCO refused: .*{reason}"):
            runner.run_rco_search(["a", "b"], menu, torch.tensor([[1, 3], [1, 3]]),
                torch.tensor([[True, False], [False, True]]), 4, _unexpected_factory,
                plan=plan, caps=pact.Caps(100, None, None, 0))
