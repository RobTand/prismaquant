"""Remaining KL consumers preserve their local reductions under one owner.

The old per-token recipes are independent oracles. Tests exercise each real
consumer, including weight restoration and replay pairing, with CPU operands.
The tiny fork runner supplies deterministic boundaries without source/GPU IO.
"""
from __future__ import annotations

from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from prismaquant import expert_empirical_cost as ec
from prismaquant.kl_fisher import forward_kl_per_token
from prismaquant.model_profiles.deepseek_v4 import DeepseekV4Profile
from prismaquant.streaming_model import StreamingContext
from prismaquant.vendored.dsv4_probe_experts import DeepseekV4ExpertMLP_PerExpert


def _raw(value):
    return value.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _old_tokens(student, teacher):
    return (teacher.exp() * (teacher - student)).sum(-1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(2, 3, 7), (2, 0, 7), (2, 3, 0)])
def test_owner_retains_raw_bits_for_strided_broadcast_and_empty_operands(dtype, shape):
    n = shape[0] * shape[1] * shape[2]
    student = ((torch.arange(n * 2) % 19 - 9) / 8).reshape(*shape[:-1], shape[-1] * 2)[..., ::2].to(dtype)
    teacher = student[:1].flip(-1)
    expected = _old_tokens(student, teacher)
    actual = forward_kl_per_token(student, teacher)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert _raw(actual) == _raw(expected)


def test_owner_retains_nonfinite_outcomes_and_native_shape_refusal():
    teacher = torch.tensor([[0., -float("inf"), float("nan")]])
    student = torch.tensor([[-1., -float("inf"), -2.]])
    assert _raw(forward_kl_per_token(student, teacher)) == _raw(_old_tokens(student, teacher))
    with pytest.raises(RuntimeError) as old:
        _old_tokens(torch.zeros(2, 3), torch.zeros(2, 4))
    with pytest.raises(RuntimeError) as new:
        forward_kl_per_token(torch.zeros(2, 3), torch.zeros(2, 4))
    assert str(new.value) == str(old.value)


def _record_owner(monkeypatch, module):
    calls = []

    def record(student, teacher):
        expected = _old_tokens(student, teacher)
        actual = forward_kl_per_token(student, teacher)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert _raw(actual) == _raw(expected)
        calls.append(actual.detach().clone())
        return actual

    monkeypatch.setattr(module, "forward_kl_per_token", record, raising=False)
    return calls


class _PackedExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(2, 32, 16))
        self.down_proj = nn.Parameter(torch.randn(2, 16, 16))

    def forward(self, x, expert_id):
        gate, up = F.linear(x, self.gate_up_proj[expert_id]).chunk(2, dim=-1)
        return F.linear(F.silu(gate) * up, self.down_proj[expert_id])


class _TinyCausal(nn.Module):
    def __init__(self, unpacked):
        super().__init__()
        self.embed = nn.Embedding(32, 16)
        self.head = nn.Linear(16, 32, bias=False)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        mlp = self.model.layers[0].mlp = nn.Module()
        if unpacked:
            mlp.experts = nn.ModuleList([
                DeepseekV4ExpertMLP_PerExpert(16, 32, float("inf"), nn.SiLU()) for _ in range(2)
            ])
        else:
            mlp.gate = nn.Linear(16, 2, bias=False)
            mlp.experts = _PackedExperts()

    def forward(self, input_ids):
        hidden = self.embed(input_ids)
        mlp = self.model.layers[0].mlp
        packed = isinstance(mlp.experts, _PackedExperts)
        routes = mlp.gate(hidden).argmax(-1) if packed else input_ids.remainder(2)
        out = torch.zeros_like(hidden)
        for i in range(2):
            selected = routes == i
            x = hidden[selected]
            out[selected] = mlp.experts(x, i) if packed else mlp.experts[i](x)
        return SimpleNamespace(logits=self.head(out if packed else hidden + out))


@pytest.fixture
def expert_case(unpacked):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1303)
        model = _TinyCausal(unpacked).eval()
    return model, DeepseekV4Profile() if unpacked else None


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("unpacked", [False, True])
def test_expert_consumers_route_the_metric_and_restore_weights(monkeypatch, batch_size, expert_case):
    monkeypatch.setenv("PRISMAQUANT_EXPERT_CALIB_BATCH", str(batch_size))
    model, profile = expert_case
    calib = (torch.arange(3 * 5).reshape(3, 5) * 7) % 32
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    calls = _record_owner(monkeypatch, ec)
    _, costs, units = ec.measure_expert_unit_costs(
        model, profile, calib, ["NVFP4", "BF16"], expert_chunk=1, progress=False,
    )
    assert len(calls) == (3 + batch_size - 1) // batch_size
    expected = sum(float(tokens.sum().item()) for tokens in calls) / sum(tokens.numel() for tokens in calls)
    (unit,) = units.values()
    assert unit["NVFP4"] == expected
    assert sum(row["NVFP4"]["predicted_dloss"] for row in costs.values()) == pytest.approx(expected)
    for name, param in model.named_parameters():
        assert _raw(param) == _raw(before[name])


@pytest.mark.parametrize("unpacked", [False, True])
def test_expert_consumer_restores_weights_when_metric_refuses(monkeypatch, expert_case):
    model, profile = expert_case
    before = {name: param.detach().clone() for name, param in model.named_parameters()}

    def refuse(*args):
        raise RuntimeError("metric owner refused")

    monkeypatch.setattr(ec, "forward_kl_per_token", refuse, raising=False)
    with pytest.raises(RuntimeError, match="metric owner refused"):
        ec.measure_expert_unit_costs(
            model, profile, torch.arange(10).reshape(2, 5), ["NVFP4"], progress=False,
        )
    for name, param in model.named_parameters():
        assert _raw(param) == _raw(before[name])


def test_forked_expert_consumer_routes_each_window_and_keeps_token_mean(monkeypatch):
    baseline = (torch.arange(3 * 4 * 7).reshape(3, 4, 7) % 17 - 8).float() / 4
    student = baseline.flip(-1) + torch.arange(7).float() / 8
    qname = "model.layers.0.mlp.experts"
    events = []
    context = SimpleNamespace(
        schedule_prefetch=lambda layer: events.append(("prefetch", layer)),
        install=lambda layer, **kwargs: events.append(("install", layer)),
        unload=lambda layer: events.append(("unload", layer)),
    )
    context.walk_layers = MethodType(StreamingContext.walk_layers, context)
    batch = SimpleNamespace(input_ids=None, position_ids=None, position_embeddings=None,
                            attention_mask=None, shared_pass_state=None,
                            activations_cpu=[baseline, baseline])
    runner = SimpleNamespace(
        model=torch.nn.Module(), device=torch.device("cpu"), num_layers=1,
        prefetch_lookahead=1, require_prefetched_residency=True, context=context,
        layer_index_for_qname=lambda name: 0, capture_boundaries=lambda ids: batch,
        tail_logits=lambda batch, hidden: hidden,
    )
    profile = SimpleNamespace(new_forward_pass_state=lambda: {})
    monkeypatch.setattr(ec, "resolve_routed_expert_profile", lambda model, profile: profile)
    monkeypatch.setattr(ec, "_streamed_expert_unit_records", lambda *a, **k: (
        [("packed", qname, None)], []))

    def fork(*args, rows_meta, **kwargs):
        rows_meta[qname] = {"n_params_unit": 6, "members": [
            (qname + ".weight", 6, 3, 2, {})]}
        return student

    monkeypatch.setattr(ec, "_fork_quantized_unit", fork)
    calls = _record_owner(monkeypatch, ec)
    _, costs, units = ec.measure_expert_unit_costs_forked(
        runner, profile, torch.zeros(3, 4, dtype=torch.int64),
        ["NVFP4", "BF16"], progress=False,
        boundaries=ec.capture_expert_boundaries(runner, profile, torch.zeros(3, 4, dtype=torch.int64)),
    )
    assert len(calls) == 3
    expected = sum(float(tokens.sum().item()) for tokens in calls) / sum(tokens.numel() for tokens in calls)
    assert units[qname]["NVFP4"] == expected
    assert costs[qname + ".weight"]["NVFP4"]["predicted_dloss"] == expected
    assert events.count(("install", 0)) == events.count(("unload", 0)) == 1
