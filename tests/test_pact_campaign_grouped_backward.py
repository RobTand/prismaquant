"""The grouped expert pullback keeps the native forward and reproduces its cotangents."""
from functools import partial

import pytest
import torch

from prismaquant import pact_campaign_probe as probe
from prismaquant.model_runtime import genuine_weight_initialization
from tests.pact_v2_fixtures import FP8
from tests.priced_model_screen import priced_model_screen  # noqa: F401

DYNAMIC_FP8 = FP8 + "_R1024@e4m3_per_row_unfloored_t2"
ROLES = (("gate_up_proj", ("gate", "up")), ("down_proj", ("down",)))


def tiny(arch, dtype=torch.float32, backend="eager"):
    if arch == "qwen4":
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig as Config
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM as Model
        extra = dict(
            hc_count=4, hc_lowrank=4, shared_expert_intermediate_size=20, linear_conv_kernel_dim=4,
            linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
            layer_types=["linear_attention", "full_attention"], indexer_n_heads=2, indexer_kv_heads=1,
            indexer_head_dim=8, indexer_budget=4, indexer_compress_ratio=2, ple_layer_ids=[1], ngram_size=2,
            heads_per_ngram=2, ngram_vocab_size_base=29, make_ngram_vocab_size_divisible_by=2, eos_token_id=2,
            rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 2]))
    else:
        from transformers import Qwen3MoeConfig as Config, Qwen3MoeForCausalLM as Model
        extra = dict(intermediate_size=32, decoder_sparse_step=1, mlp_only_layers=[])
    config = Config(vocab_size=64, hidden_size=16, num_hidden_layers=2, moe_intermediate_size=32,
                    num_attention_heads=2, num_key_value_heads=1, head_dim=8, num_experts=8, num_experts_per_tok=4,
                    attn_implementation="eager", experts_implementation=backend, **extra)
    with torch.random.fork_rng(), genuine_weight_initialization():
        torch.manual_seed(123)
        return Model(config).eval().to(dtype).requires_grad_(False)


def expert_groups(layer, roles=ROLES):
    return {parent: {e: tuple(f"{layer}.{e}.{r}" for r in names) for e in range(8)} for parent, names in roles}


def test_grouped_pullback_matches_eager_autograd_with_unrouted_experts():
    stack = tiny("qwen4").model.layers[0].mlp.experts
    assert probe._grouped_backward_stack(stack)
    generator = torch.Generator().manual_seed(3)
    ids = torch.stack([torch.randperm(7, generator=generator)[:4] for _ in range(9)])
    ids[ids == 3] = 7  # expert 3 receives no row
    ids[0] = torch.tensor([0, 1, 2, 4])
    hidden = torch.randn(9, 16, generator=generator, requires_grad=True)
    weights = torch.rand(9, 4, generator=generator, requires_grad=True)
    cotangent = torch.randn(3, 9, 16, generator=generator)
    groups = expert_groups(0)

    reference = {}
    def observe(names, x, _weights, out):
        reference[names] = x.detach(), out
    with probe._packed_forward_tap(stack, groups, observe, lambda: (ids, weights.detach())):
        eager = stack(hidden, ids, weights)
    outs = [out for _, out in reference.values()]
    expected = [torch.autograd.grad(eager, [hidden, weights, *outs], g, retain_graph=True) for g in cotangent]

    taps = []
    with probe._grouped_backward_tap(stack, groups, lambda tap, parts: taps.append((tap, parts)),
                                     lambda: (ids, weights.detach())):
        grouped = stack(hidden, ids, weights)
    assert torch.equal(grouped, eager)
    leaves = [tap for tap, _ in taps]
    batched = list(zip(*(torch.autograd.grad(grouped, [hidden, weights, *leaves], g, retain_graph=True)
                         for g in cotangent)))
    parts = [(names, x, span, i) for i, (_, rows) in enumerate(taps) for names, x, _, span in rows]
    assert {names for names, *_ in parts} == reference.keys()
    assert not any(n.startswith("0.3.") for names in reference for n in names)
    for p, want in enumerate(expected):
        torch.testing.assert_close(batched[0][p], want[0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(batched[1][p], want[1], rtol=1e-5, atol=1e-6)
        for names, x, span, i in parts:
            assert torch.equal(x, reference[names][0])
            want_g = want[2 + list(reference).index(names)]
            torch.testing.assert_close(batched[2 + i][p][slice(*span)], want_g, rtol=1e-5, atol=1e-6)


def scores(model, fit, tapped, routes, **options):
    dense = {"lm_head": model.lm_head}
    packed, renders = [], {("lm_head", DYNAMIC_FP8): model.lm_head.weight * 0.875}
    for layer in tapped:
        stack = model.model.layers[layer].mlp.experts
        trace = {k: routes[f"fit.layers.{layer}.{k}"] for k in ("topk_ids", "topk_weights")}
        # Plan member order may list the down projection first.
        packed.append((stack, expert_groups(layer, ROLES[::-1]), partial(probe._stage1_route_at, trace)))
        for parent, experts in expert_groups(layer).items():
            for e, names in experts.items():
                for name, w in zip(names, getattr(stack, parent)[e].chunk(len(names), 0), strict=True):
                    renders[name, DYNAMIC_FP8] = w * 0.875
    windows = probe._b2_windows(model, fit, dense, packed, 4, 7, **options)
    unrouted = probe._trace_unrouted({l: (model.model.layers[l].mlp.experts, expert_groups(l), l) for l in tapped},
                                     {l: {"topk_ids": routes[f"fit.layers.{l}.topk_ids"]} for l in tapped})
    return probe.measure_b2(model, fit, dense, packed, None, renders, (DYNAMIC_FP8,), {}, 4, 7, unrouted,
                            windows=windows)


@pytest.mark.parametrize("arch", ["qwen4", "qwen3_moe"])
@pytest.mark.parametrize("tapped", [[0], [1], [0, 1]])
def test_b2_grouped_pullback_matches_native_scores(arch, tapped, monkeypatch):
    applied = []
    original = probe._grouped_backward()
    monkeypatch.setattr(probe, "_grouped_backward", lambda: applied.append(1) or original)
    fit = torch.randint(0, 64, (3, 17), generator=torch.Generator().manual_seed(5))
    for dtype, tolerance in ((torch.float32, 1e-6), (torch.bfloat16, 2e-2)):
        model = tiny(arch, dtype)
        stacks = {i: layer.mlp.experts for i, layer in enumerate(model.model.layers)}
        assert all(map(probe._grouped_backward_stack, stacks.values()))
        routes = probe.capture_routes(model, stacks, {"fit": fit})
        native, seen = scores(model, fit, tapped, routes)
        assert not applied
        grouped, grouped_seen = scores(model, fit, tapped, routes, grouped_backward=True)
        assert len(applied) == 2 and grouped_seen == seen and grouped.keys() == native.keys()
        assert grouped == pytest.approx(native, rel=tolerance, abs=1e-12)
        if dtype == torch.float32:
            assert sorted(native, key=native.get) == sorted(grouped, key=grouped.get)
        applied.clear()


@pytest.mark.parametrize("arch", ["qwen4", "qwen3_moe"])
def test_grouped_teacher_taps_hold_stock_grouped_routes_and_scores(arch):
    fit = torch.randint(0, 64, (3, 17), generator=torch.Generator().manual_seed(5))
    for dtype in (torch.float32, torch.bfloat16):
        model = tiny(arch, dtype, "grouped_mm")
        stack = model.model.layers[0].mlp.experts
        generator = torch.Generator().manual_seed(11)
        hidden = torch.randn(17, 16, generator=generator).to(dtype)
        ids = torch.stack([torch.randperm(8, generator=generator)[:4] for _ in range(17)])
        weights = torch.rand(17, 4, generator=generator).to(dtype)
        assert torch.equal(probe._grouped_forward(stack, hidden, ids, weights, {}), stack(hidden, ids, weights))
        stacks = {i: layer.mlp.experts for i, layer in enumerate(model.model.layers)}
        routes = probe.capture_routes(model, stacks, {"fit": fit})
        grouped = scores(model, fit, [0, 1], routes, grouped_backward=True)
        if dtype == torch.float32:
            eager = tiny(arch, dtype)
            eager_routes = probe.capture_routes(eager, {i: l.mlp.experts for i, l in enumerate(eager.model.layers)},
                                                {"fit": fit})
            native = scores(eager, fit, [0, 1], eager_routes)
            assert grouped[1] == native[1] and grouped[0] == pytest.approx(native[0], rel=1e-5, abs=1e-12)


def test_grouped_windows_round_trip_through_spill_tiers(tmp_path):
    from types import SimpleNamespace

    model = tiny("qwen4")
    fit = torch.randint(0, 64, (2, 17), generator=torch.Generator().manual_seed(5))
    stacks = {i: layer.mlp.experts for i, layer in enumerate(model.model.layers)}
    routes = probe.capture_routes(model, stacks, {"fit": fit})
    trace = {k: routes[f"fit.layers.0.{k}"] for k in ("topk_ids", "topk_weights")}
    args = (model, fit, {"lm_head": model.lm_head}, [(stacks[0], expert_groups(0), partial(probe._stage1_route_at, trace))], 3, 7)
    expected = list(probe._b2_windows(*args, grouped_backward=True))
    weights = {name: w for window in expected for names, _, ws, _ in window for name, w in zip(names, ws)}
    guard = SimpleNamespace(check=lambda *a, **kw: True)
    with probe._B2Replay(weights, guard, "cpu", [probe.SpillTier(str(tmp_path), reserve=0)]) as replay:
        for window in probe._b2_windows(*args, defer_logits=True, grouped_backward=True):
            replay.write(window)
        replay.finish()
        for got, want in zip(replay, expected, strict=True):
            assert [n for n, *_ in got] == [n for n, *_ in want]
            for (_, x, _, g), (_, wx, _, wg) in zip(got, want, strict=True):
                assert torch.equal(x, wx) and torch.equal(g, wg)


def test_grouped_pullback_drops_sentinel_experts_like_the_stock_grouped_forward():
    stack = tiny("qwen4", backend="grouped_mm").model.layers[0].mlp.experts
    generator = torch.Generator().manual_seed(13)
    ids = torch.stack([torch.randperm(8, generator=generator)[:4] for _ in range(9)])
    ids[::3, 0] = 8  # expert-parallel sentinel
    hidden = torch.randn(9, 16, generator=generator, requires_grad=True)
    weights = torch.rand(9, 4, generator=generator, requires_grad=True)
    cotangent = torch.randn(9, 16, generator=generator)
    stock = stack(hidden, ids, weights)
    expected = torch.autograd.grad(stock, [hidden, weights], cotangent)
    with probe._grouped_backward_tap(stack, {}, None):
        grouped = stack(hidden, ids, weights)
    assert torch.equal(grouped, stock)
    for got, want in zip(torch.autograd.grad(grouped, [hidden, weights], cotangent), expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
