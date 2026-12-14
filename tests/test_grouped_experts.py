"""CPU oracle for routed cotangents. One worker uses two experts and 12 projection rows."""
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextExperts

from prismaquant import grouped_experts


def stack():
    config = SimpleNamespace(num_experts=2, moe_intermediate_size=1, hidden_size=2, hidden_act="silu",
                             _experts_implementation="eager")
    module = Qwen4ExpTextExperts(config).requires_grad_(False)
    module.gate_up_proj.copy_(torch.eye(2))
    module.down_proj.copy_(torch.tensor([[[1.], [2.]], [[-1.], [0.5]]]))
    return module


@pytest.mark.parametrize("tapped", [False, True])
@pytest.mark.parametrize("limit,pre", [(None, False), (0., False), (10., False), (10., True), (None, True)])
def test_grouped_matches_eager_at_and_beyond_clamps(limit, pre, tapped):
    module = stack()
    module.swiglu_limit, module.pre_down_routing_weight = limit, pre
    assert grouped_experts.supports(module)
    hidden = torch.tensor([[-12., 3.], [-10., -10.], [10., 10.], [12., 2.], [3., -11.], [4., 11.]], requires_grad=True)
    ids = torch.tensor([[1, 0], [0, 1]] * 3)
    weights = torch.tensor([[0.25, 0.75], [0.625, 0.375]] * 3, requires_grad=True)
    upstream = torch.arange(1., 13.).view_as(hidden)
    want = torch.zeros_like(hidden)
    gates, downs, inputs, rows = [], [], [], []
    for expert in (0, 1):
        slot, token = torch.where(ids.T == expert)
        rows.append(token)
        gates.append(F.linear(hidden[token], module.gate_up_proj[expert]))
        gate, up = gates[-1].chunk(2, -1)
        if limit:
            gate, up = gate.clamp_max(10.), up.clamp(-10., 10.)
        mid = F.silu(gate) * up
        scale = weights[token, slot, None]
        inputs.append(mid * scale if pre else mid)
        downs.append(F.linear(inputs[-1], module.down_proj[expert]))
        want = want.index_add(0, token, downs[-1] if pre else downs[-1] * scale)
    dh, dw, ga, gb, da, db = torch.autograd.grad(want, (hidden, weights, *gates, *downs), upstream)
    record = {} if tapped else None
    got = grouped_experts.experts(module, hidden, ids, weights, record)
    gradients = torch.autograd.grad(got, (hidden, weights, *(record["taps"] if tapped else ())), upstream)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    expected = [dh, dw]
    if tapped:
        expected.extend([torch.cat((ga, gb)), torch.cat((da, db))])
        assert torch.equal(record["rows"], torch.cat(rows))
        assert torch.equal(record["gate_up_proj"], hidden[torch.cat(rows)])
        assert torch.equal(record["down_proj"], torch.cat(inputs))
        assert record["ends"].tolist() == [6, 12]
    for actual, target in zip(gradients, expected, strict=True):
        torch.testing.assert_close(actual, target, atol=0, rtol=0)


def test_pre_down_rounds_only_after_routing():
    module = stack().bfloat16()
    module.pre_down_routing_weight = True
    module.swiglu_limit = 10.
    x = torch.tensor([[2.125, 3.375]], dtype=torch.bfloat16, requires_grad=True)
    w = torch.tensor([[0.3391]], requires_grad=True)
    mid = (w * (F.silu(x[:, :1].float()) * x[:, 1:].float())).bfloat16()
    target = F.linear(mid, module.down_proj[0]).float()
    record = {}
    actual = grouped_experts.experts(module, x, torch.tensor([[0]]), w, record)
    assert torch.equal(record["down_proj"], mid) and torch.equal(actual, target)
    expected = torch.autograd.grad(target.sum(), (x, w))
    for got, want in zip(torch.autograd.grad(actual.sum(), (x, w)), expected, strict=True):
        assert torch.equal(got, want)


@pytest.mark.parametrize("attribute,value", [
    ("swiglu_limit", x) for x in [True, "10", -1, float("nan"), float("inf")]
] + [("pre_down_routing_weight", x) for x in [0, 1, "true", None]])
def test_invalid_expert_options(attribute, value):
    module = stack()
    assert grouped_experts.supports(module)
    setattr(module, attribute, value)
    assert not grouped_experts.supports(module)
