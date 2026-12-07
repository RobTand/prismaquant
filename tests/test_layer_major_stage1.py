"""Layer-major Stage 1 gives the full-model Stage 1 windows and B2 bit for bit."""
from contextlib import ExitStack
from functools import partial
from itertools import chain
import re

import pytest
import torch

from prismaquant.hardware_tiers import Capability, planes, scratch_tiers
from prismaquant.layer_major import LayerMajor
from prismaquant.layer_streaming import _get_layer_list
from prismaquant.pact_campaign_probe import (
    _b2_windows, _stage1_route_at, _trace_unrouted, capture_routes, measure_b2, projection_taps)
from tests.priced_model_screen import priced_model_screen  # noqa: F401

FP8 = "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2"
PROBES, SEED = 3, 5920


def tiny(family):
    from prismaquant.model_runtime import genuine_weight_initialization

    with torch.random.fork_rng(devices=[]), genuine_weight_initialization():
        torch.manual_seed(5920)
        if family == "qwen3_moe":
            from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
            from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

            model = Qwen3MoeForCausalLM(Qwen3MoeConfig(
                vocab_size=64, hidden_size=16, intermediate_size=32, moe_intermediate_size=12, num_hidden_layers=3,
                num_attention_heads=2, num_key_value_heads=1, head_dim=8, num_experts=4, num_experts_per_tok=2,
                attn_implementation="eager", experts_implementation="eager"))
        else:
            from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
            from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

            model = Qwen4ExpForCausalLM(Qwen4ExpTextConfig(
                vocab_size=64, hidden_size=16, num_hidden_layers=3, hc_count=4, hc_lowrank=4, moe_intermediate_size=12,
                shared_expert_intermediate_size=20, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
                linear_num_value_heads=2, num_experts=4, num_experts_per_tok=2,
                layer_types=["linear_attention", "full_attention", "linear_attention"], indexer_n_heads=2,
                indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4, indexer_compress_ratio=2,
                ple_layer_ids=[1, 3], ngram_size=2, heads_per_ngram=2, ngram_vocab_size_base=29,
                make_ngram_vocab_size_divisible_by=2, eos_token_id=2,
                rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 2]),
                attn_implementation="eager", experts_implementation="eager"))
        fit = torch.randint(3, 64, (3, 9))
    return model.eval().to(torch.bfloat16).requires_grad_(False), fit


def priced(model, fit):
    """Every Linear that reaches the logits, every routed expert, and their routes."""
    layers = _get_layer_list(model)[1]
    dense = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "index" not in n}
    stacks, weights = {}, {n: m.weight for n, m in dense.items()}
    for at, layer in enumerate(layers):
        experts, groups = layer.mlp.experts, {}
        for parent, roles in (("gate_up_proj", ("gate", "up")), ("down_proj", ("down",))):
            for e in range(experts.num_experts):
                names = tuple(f"layers.{at}.experts.{e}.{role}" for role in roles)
                groups.setdefault(parent, {})[e] = names
                weights.update(zip(names, getattr(experts, parent)[e].chunk(len(roles))))
        stacks[at] = experts, groups, at
    captured = capture_routes(model, {at: stack[0] for at, stack in stacks.items()}, {"fit": fit})
    traces = {at: {k: captured[f"fit.layers.{at}.{k}"] for k in ("topk_ids", "topk_weights")} for at in stacks}
    return dense, stacks, weights, traces


def layer_of(name, count):
    found = re.search(r"layers\.(\d+)\.", name)
    return int(found[1]) if found else count


def run_full(model, fit, dense, stacks, weights, traces):
    packed = [(module, groups, partial(_stage1_route_at, traces[at])) for module, groups, at in stacks.values()]
    windows = list(_b2_windows(model, fit, dense, packed, PROBES, SEED))
    b2 = measure_b2(model, fit, dense, packed, None, {(n, FP8): w * 0.875 for n, w in weights.items()},
                    dict.fromkeys(weights, (FP8,)), {}, PROBES, SEED, _trace_unrouted(stacks, traces), windows=windows)
    return {(s, names): (x, g) for s, window in enumerate(windows) for names, x, _, g in window}, b2


def run_layer_major(model, fit, dense, stacks, weights, traces, place, waves=1, **residency):
    sweep = LayerMajor(model, fit, 0, PROBES, SEED, place, **residency)
    sweep.forward()
    taps, b2, seen = {}, {}, {}
    for layer in sweep.reverse():
        dense_at = {n: m for n, m in dense.items() if layer_of(n, sweep.count) == layer}
        stacks_at = [stack for stack in stacks.values() if stack[2] == layer]
        names = [n for n in weights if layer_of(n, sweep.count) == layer]

        def tap(s, observe, dense_at=dense_at, stacks_at=stacks_at):
            return projection_taps(dense_at, [(m, g, partial(_stage1_route_at, traces[at], s)) for m, g, at in stacks_at],
                                   observe)
        for wave in range(waves):
            windows = []
            for window in sweep.windows(layer, tap, expected=dense_at.keys(), propagate=wave == 0):
                windows.append(window)
                taps.update(((len(windows) - 1, n), (x, g)) for n, x, _, g in window)
            scores, counts = measure_b2(None, fit, dense_at, None, None, {(n, FP8): weights[n] * 0.875 for n in names},
                                        dict.fromkeys(names, (FP8,)), {}, PROBES, SEED,
                                        _trace_unrouted({at: s for at, s in stacks.items() if at == layer}, traces),
                                        windows=windows)
            assert seen.setdefault(layer, counts) == counts
            b2.update(scores)
    return taps, (b2, {n: c for counts in seen.values() for n, c in counts.items()})


def resident_planes(scope):
    return planes(scratch_tiers(Capability("cpu", True, 0), [], admits_device=lambda n: True, admits_host=None), scope)


@pytest.mark.parametrize("family", ["qwen3_moe", "qwen4_exp"])
@pytest.mark.parametrize("tier", ["memory", "disk"])
def test_layer_major_equals_full_model_stage1(family, tier, tmp_path):
    model, fit = tiny(family)
    dense, stacks, weights, traces = priced(model, fit)
    full_taps, full_b2 = run_full(model, fit, dense, stacks, weights, traces)
    with ExitStack() as scope:
        place = (resident_planes(scope) if tier == "memory" else
                 planes(scratch_tiers(Capability("cpu", True, 0), [dict(path=str(tmp_path))],
                                      admits_device=lambda n: False, admits_host=None), scope))
        taps, b2 = run_layer_major(model, fit, dense, stacks, weights, traces, place, waves=2)
    assert len(full_taps) > 3 * len(dense) and full_taps.keys() == taps.keys()
    for key, (x, g) in full_taps.items():
        assert torch.equal(x, taps[key][0]) and torch.equal(g, taps[key][1]), key
    assert b2 == full_b2
    assert sum(value > 0 for value in b2[0].values()) > len(dense)


def test_layer_major_keeps_one_decoder_layer_resident():
    model, fit = tiny("qwen4_exp")
    dense, stacks, weights, traces = priced(model, fit)
    full_taps, full_b2 = run_full(model, fit, dense, stacks, weights, traces)
    layers = _get_layer_list(model)[1]
    tensors = [[t for t in chain(layer.parameters(), layer.buffers()) if t.is_floating_point()] for layer in layers]
    kept = [[t.clone() for t in group] for group in tensors]
    resident, observed = set(), []

    def install(i):
        for t, source in zip(tensors[i], kept[i], strict=True):
            t.copy_(source)
        resident.add(i)

    def release(i):
        # A released layer holds NaN. Any read of it would reach the taps.
        for t in tensors[i]:
            t.fill_(float("nan"))
        resident.discard(i)

    for i in range(len(layers)):
        release(i)
        # The MLP runs only when the decoder layer itself computes.
        layers[i].mlp.register_forward_pre_hook(lambda _m, _a, i=i: observed.append((i, sorted(resident))))
    with ExitStack() as scope:
        taps, b2 = run_layer_major(model, fit, dense, stacks, weights, traces, resident_planes(scope),
                                   install=install, release=release)
    assert observed and all(layers_resident == [i] for i, layers_resident in observed)
    assert sorted({i for i, _ in observed}) == list(range(len(layers))) and not resident
    assert full_taps.keys() == taps.keys()
    assert all(torch.equal(x, taps[k][0]) and torch.equal(g, taps[k][1]) for k, (x, g) in full_taps.items())
    assert b2 == full_b2


def test_layer_major_refuses_state_carried_across_layers():
    from prismaquant.layer_major import layer_call

    class Layer(torch.nn.Module):
        def forward(self, hidden, shared):
            shared.setdefault("kv", hidden)
            return hidden

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([Layer(), Layer()])

        def forward(self, input_ids, use_cache):
            hidden, shared = input_ids.float(), {}
            for layer in self.model.layers:
                hidden = layer(hidden, shared=shared)

    with pytest.raises(ValueError, match="state besides its hidden input"):
        layer_call(Model(), torch.tensor([1, 2]), 1)
