"""Extracted fixtures from tests/test_calibration_campaign_packed.py (auto-split to avoid test-to-test imports)."""

from types import SimpleNamespace
import pytest


torch = pytest.importorskip("torch")


class Lfm2MoeExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.arange(64.).reshape(2, 8, 4) / 64)
        self.down_proj = torch.nn.Parameter(torch.arange(32.).reshape(2, 4, 4) / 32)
        self.num_experts = 2
        self.act_fn = torch.nn.functional.silu
        self.observed = {0: {"gate_up": [], "down": []},
                         1: {"gate_up": [], "down": []}}

    def forward(self, hidden, indices, weights):
        output = torch.zeros_like(hidden)
        for expert in range(self.num_experts):
            tokens, positions = torch.where(indices == expert)
            x = hidden[tokens]
            gate, up = torch.nn.functional.linear(
                x, self.gate_up_proj[expert]).chunk(2, dim=-1)
            down = self.act_fn(gate) * up
            self.observed[expert]["gate_up"].append(x.detach().clone())
            self.observed[expert]["down"].append(down.detach().clone())
            output.index_add_(0, tokens, torch.nn.functional.linear(
                down, self.down_proj[expert]) * weights[tokens, positions, None])
        return output


class _Router(torch.nn.Module):
    def forward(self, hidden):
        return torch.stack((hidden[:, 0], -hidden[:, 0]), dim=-1)


class _RoutedBlock(torch.nn.Module):
    def __init__(self, experts=None):
        super().__init__()
        self.gate = _Router()
        self.experts = Lfm2MoeExperts() if experts is None else experts

    def route_tokens_to_experts(self, logits):
        values, indices = torch.softmax(logits, dim=-1).topk(1, dim=-1)
        return indices, values / values.sum(dim=-1, keepdim=True)

    def forward(self, hidden):
        indices, weights = self.route_tokens_to_experts(self.gate(hidden))
        return self.experts(hidden, indices, weights)


class _RoutedModel(torch.nn.Module):
    def __init__(self, width=4, experts=None):
        super().__init__()
        self.config = SimpleNamespace(model_type="lfm2_moe", architectures=[])
        self.model = _mixed_model(width, _RoutedBlock(experts)).model

    def forward(self, hidden):
        hidden = hidden.reshape(-1, hidden.shape[-1])
        self.model.layers[0].attention(hidden)
        return self.model.layers[2].feed_forward(hidden)


EXPERT_PREFIX = "model.layers.2.feed_forward.experts"


def _mixed_model(width=4, feed_forward=None):
    net = torch.nn.Module()
    net.model = torch.nn.Module()
    net.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(3)])
    net.model.layers[0].attention = torch.nn.Linear(width, width, bias=False)
    if feed_forward is None:
        feed_forward = torch.nn.Module()
        feed_forward.experts = Lfm2MoeExperts()
    net.model.layers[2].feed_forward = feed_forward
    return net
