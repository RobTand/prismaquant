"""One CPU, 2 GiB including Torch. The toy model has seven experts and two mHC streams."""

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from torch import nn

from prismaquant import dsv41_route_ablation as ab


class Gate(nn.Module):
    gate_temp = 1
    route_scale = 1.5

    def __init__(self):
        super().__init__()
        self.weight = torch.eye(7)

    def forward(self, x):
        scores = torch.nn.functional.softplus(x).sqrt()
        ids = scores.topk(6).indices
        return torch.nn.functional.normalize(scores.gather(1, ids), p=1) * self.route_scale, ids


def block(i=0):
    return NS(layer_id=i, ffn=NS(gate=Gate()), attn=NS(indexer=nn.Identity() if i == 6 else None),
              hc_pre=lambda h, mix: h.mean(2))


@pytest.mark.parametrize("mode,flip,index", [("fixed", False, 7), ("live_router", True, 7), ("live_both", True, 8)])
def test_discrete_controls_preserve_live_mass_and_restore_hooks(mode, flip, index):
    b = block(6)
    shared = NS(candidates=torch.tensor([True, False]))
    x = torch.tensor([[6., 5., 4., 3., 2., 1., 0.]])
    with ab.decisions(b, shared) as teacher:
        b.ffn.gate(x)
        b.attn.indexer(torch.tensor([[7, -1]]))
    shared.candidates = torch.tensor([False, True])
    x[0, 0], x[0, 6] = 10, 8
    with ab.decisions(b, shared, teacher=teacher, mode=mode) as obs:
        w, ids = b.ffn.gate(x)
        selected = b.attn.indexer(torch.tensor([[8, -1]]))
    assert set(ids[0].tolist()) == {0, 1, 2, 3, 4, 6 if flip else 5}
    assert (w.sum().item(), selected[0, 0].item()) == pytest.approx((1.5, index))
    assert torch.equal(obs.indices, selected)
    assert bool(shared.candidates[0]) == (index == 7)
    assert w[0, 0] > teacher.routes[0][0, 0]
    assert 6 in b.ffn.gate(x)[1]
    assert b.attn.indexer(torch.tensor([[9]])).item() == 9


def test_except_does_not_leave_a_frozen_gate_or_index():
    b = block(6)
    with pytest.raises(RuntimeError, match="stop"):
        with ab.decisions(b, NS(), teacher=ab.Choices(), mode="fixed"):
            raise RuntimeError("stop")
    assert b.ffn.gate(torch.arange(7.).reshape(1, 7))[1].tolist() == [[6, 5, 4, 3, 2, 1]]
    assert b.attn.indexer(torch.tensor([[42]])).item() == 42
    with pytest.raises(ValueError, match="missing route"):
        with ab.decisions(b, NS()):
            pass


def test_set_metrics_ignore_order_padding_and_unscored_tokens():
    weights = torch.full((3, 6), 0.25)
    a = torch.arange(6).repeat(3, 1)
    b = a.flip(1)
    b[1:, 0] = 6
    teacher = ab.Choices((weights, a), torch.tensor([[[4, 5, -1], [2, -1, -1], [0, 1, 2]]]))
    actual = ab.Choices((weights, b), torch.tensor([[[5, 8, -1], [2, -1, -1], [3, 4, 5]]]))
    clean = torch.zeros(1, 3, 2, 1)
    live = torch.tensor([[[[3.], [0.]], [[0.], [4.]], [[999.], [999.]]]])
    x = ab.measure(clean, live, teacher, actual, torch.tensor([[True, True, False]]))
    first, second = ab.summarize({0: x, 1: torch.cat((x[:5], x[5:] * 4))})
    assert first["route_set_flip_rate"] == 0.5
    assert first["normalized_weight_l1"] == pytest.approx(1 / 6)
    assert first["sparse_index_overlap"] == 2 / 3
    assert first["mhc_stream_l2"] == [3, 4]
    assert second["mhc_amplification"] == 2


class Toy:
    batch, device = 3, "cpu"
    cfg = NS(index_source_layers=[6], n_layers=8)

    def start(self, tokens):
        return [ab.qm.State(torch.zeros(len(t), 2, 2, 1), None, NS(candidates=None), None)
                for t in torch.as_tensor(tokens).split(self.batch)]

    def output(self):
        return nn.Identity(), torch.tensor([[1.], [0.]])

    def blocks(self, states):
        return map(block, range(8))

    def step(self, layer, state):
        x = torch.arange(6., -1., -1).repeat(state.h.size(0) * 2, 1)
        x[:, -1] = state.h[:, :, 0, 0].flatten() * 10
        _, ids = layer.ffn.gate(x)
        h = state.h
        if layer.layer_id == 0:
            h = h + layer.perturbation
        if layer.layer_id == 1:
            h = h + (ids == 6).any(-1).reshape(-1, 2, 1, 1)
        if layer.layer_id == 6:
            index = layer.attn.indexer((h[:, :, 0] > 1).long())
            h = h + 2 * index.unsqueeze(-1)
        state.h = h * 2 if layer.layer_id == 7 else h

    def match_source(self, layer):
        layer.perturbation = 0

    def install(self, layer):
        layer.perturbation = 1


def test_causal_paths_are_independent_and_continue_through_last_layer():
    toy = Toy()
    pack = NS(tokens=np.zeros((10, 2)), mask=np.ones((10, 1)),
              rows=[dict(domain=str(i), scored_tokens=1) for i in range(10)])
    result = ab.run_modes(toy, pack, 0, toy)
    # KL(uniform || softmax([x, 0])) = log(cosh(x / 2)).
    for mode, x in zip(ab.MODES, (1, 2, 4), strict=True):
        assert result["modes_1_to_3"][mode]["macro_kl"] == pytest.approx(math.log(math.cosh(x / 2)), abs=1e-14)
        assert result["mode_4"][mode]["macro_kl"] == pytest.approx(math.log(math.cosh(x)), abs=1e-14)
        assert result["layers"][mode][-1]["mhc_amplification"] == pytest.approx(2 * x)
    assert result["layers"]["fixed"][1]["route_set_flip_rate"] == 0
    assert result["layers"]["live_router"][1]["route_set_flip_rate"] == 1
    assert result["layers"]["live_router"][6]["sparse_index_overlap"] == 1
    assert result["layers"]["live_both"][6]["sparse_index_overlap"] == 0
    assert result["layers"]["live_both"][5]["sparse_index_overlap"] is None
