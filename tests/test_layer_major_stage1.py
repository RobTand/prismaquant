"""Layer-major Stage 1 gives the full-model Stage 1 windows and B2 bit for bit."""
from contextlib import ExitStack
from functools import partial
from itertools import chain
import re

import pytest
import torch

from prismaquant import grouped_experts
from prismaquant.hardware_tiers import Capability, planes, scratch_tiers
from prismaquant.layer_major import LayerMajor
from prismaquant.layer_streaming import _get_layer_list
from prismaquant.pact_campaign_probe import _stage1_route_at, _trace_unrouted, capture_routes, measure_b2, projection_taps
from tests.full_model_b2 import full_model_windows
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


EXPERT_ROLES = (("gate_up_proj", ("gate", "up")), ("down_proj", ("down",)))


def weights_of(model):
    """The live weight of every priced projection: a streamed layer has new storage at each install."""
    weights = {n: m.weight for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "index" not in n}
    for at, layer in enumerate(_get_layer_list(model)[1]):
        for parent, roles in EXPERT_ROLES:
            for e, packed in enumerate(getattr(layer.mlp.experts, parent)):
                weights.update(zip((f"layers.{at}.experts.{e}.{role}" for role in roles), packed.chunk(len(roles))))
    return weights


def priced(model, fit, routes=None, experts=True):
    """Every Linear that reaches the logits, every routed expert, and their routes."""
    dense = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "index" not in n}
    stacks = {at: (layer.mlp.experts, {parent: {e: tuple(f"layers.{at}.experts.{e}.{role}" for role in roles)
                                                for e in range(layer.mlp.experts.num_experts)}
                                       for parent, roles in EXPERT_ROLES}, at)
              for at, layer in enumerate(_get_layer_list(model)[1]) if experts}
    if routes is None:
        routes = capture_routes(model, {at: stack[0] for at, stack in stacks.items()}, {"fit": fit})
    captured = routes
    traces = {at: {k: captured[f"fit.layers.{at}.{k}"] for k in ("topk_ids", "topk_weights")} for at in stacks}
    weights = weights_of(model)
    return dense, stacks, {n: w for n, w in weights.items() if experts or n in dense}, traces, captured


def layer_of(name, count):
    found = re.search(r"layers\.(\d+)\.", name)
    return int(found[1]) if found else count


def run_full(model, fit, dense, stacks, weights, traces):
    packed = [(module, groups, partial(_stage1_route_at, traces[at])) for module, groups, at in stacks.values()]
    windows = list(full_model_windows(model, fit, dense, packed, PROBES, SEED))
    b2 = measure_b2(fit, dense, {(n, FP8): w * 0.875 for n, w in weights.items()},
                    dict.fromkeys(weights, (FP8,)), {}, PROBES, _trace_unrouted(stacks, traces), windows=windows)
    return {(s, names): (x, g) for s, window in enumerate(windows) for names, x, _, g in window}, b2


def run_layer_major(model, fit, dense, stacks, traces, place, waves=1, attest=None, **residency):
    sweep = LayerMajor(model, fit, 0, PROBES, SEED, place, **residency)
    sweep.forward()
    assert attest is None or attest()["status"] == "completed"
    taps, b2, seen = {}, {}, {}
    for layer in sweep.reverse():
        dense_at = {n: m for n, m in dense.items() if layer_of(n, sweep.count) == layer}
        stacks_at = [stack for stack in stacks.values() if stack[2] == layer]
        weights = {n: w for n, w in weights_of(model).items() if layer_of(n, sweep.count) == layer
                   and (n in dense or stacks)}

        def tap(s, observe, dense_at=dense_at, stacks_at=stacks_at):
            return projection_taps(dense_at, [(m, g, partial(_stage1_route_at, traces[at], s)) for m, g, at in stacks_at],
                                   observe)
        for wave in range(waves):
            windows, wave_taps = [], {}
            for window in sweep.windows(layer, tap, expected=dense_at.keys(), propagate=wave == waves - 1):
                windows.append(window)
                wave_taps.update(((len(windows) - 1, n), (x, g)) for n, x, _, g in window)
            # Each wave reads the same output cotangents: only the last wave writes over them.
            assert all(torch.equal(g, taps[key][1]) for key, (_, g) in wave_taps.items() if key in taps)
            taps.update(wave_taps)
            scores, counts = measure_b2(fit, dense_at, {(n, FP8): w * 0.875 for n, w in weights.items()},
                                        dict.fromkeys(weights, (FP8,)), {}, PROBES,
                                        _trace_unrouted({at: s for at, s in stacks.items() if at == layer}, traces),
                                        windows=windows)
            assert seen.setdefault(layer, counts) == counts
            b2.update(scores)
    return taps, (b2, {n: c for counts in seen.values() for n, c in counts.items()})


def resident_planes(scope):
    return planes(scratch_tiers(Capability("cpu", True, 0), [], fits=lambda **charge: True), scope,
                  "cpu")


@pytest.mark.parametrize("family", ["qwen3_moe", "qwen4_exp"])
@pytest.mark.parametrize("tier", ["memory", "disk"])
def test_layer_major_equals_full_model_stage1(family, tier, tmp_path):
    model, fit = tiny(family)
    dense, stacks, weights, traces, _ = priced(model, fit)
    full_taps, full_b2 = run_full(model, fit, dense, stacks, weights, traces)
    with ExitStack() as scope:
        place = (resident_planes(scope) if tier == "memory" else
                 planes(scratch_tiers(Capability("cpu", True, 0), [dict(path=str(tmp_path))],
                                      fits=lambda cpu_bytes, device_bytes: not device_bytes), scope, "cpu"))
        taps, b2 = run_layer_major(model, fit, dense, stacks, traces, place, waves=2)
    assert len(full_taps) > 3 * len(dense) and full_taps.keys() == taps.keys()
    for key, (x, g) in full_taps.items():
        assert torch.equal(x, taps[key][0]) and torch.equal(g, taps[key][1]), key
    assert b2 == full_b2
    assert sum(value > 0 for value in b2[0].values()) > len(dense)


def test_layer_major_masked_b2_equals_the_whole_model_autograd_reference(monkeypatch):
    """#6450: a completion position mask gives the whole-model autograd windows and B2 bit for bit."""
    from prismaquant.kl_fisher import fisher_probe_scalar
    from tests import full_model_b2

    model, fit = tiny("qwen3_moe")
    dense, stacks, weights, routes, _ = priced(model, fit)
    completion = torch.zeros_like(fit, dtype=torch.bool)
    completion[0, 5:], completion[1, 1:3], completion[2] = True, True, True
    logit_mask = torch.zeros_like(completion)
    logit_mask[:, :-1] = completion[:, 1:]
    active = int(logit_mask.sum())

    def autograd_draws(logits, probes, seed, row, tokens):
        for s in range(seed, seed + probes):
            leaf = logits.detach().requires_grad_(True)
            scalar = fisher_probe_scalar(leaf, seed=s, token_scope="all", distribution="rademacher", global_row_offset=row,
                                         token_count_override=active, position_mask=logit_mask[row:row + 1])
            yield torch.autograd.grad(scalar, leaf)[0]

    plain = run_full(model, fit, dense, stacks, weights, routes)[1]
    monkeypatch.setattr(full_model_b2, "probe_draws", autograd_draws)
    full_taps, full_b2 = run_full(model, fit, dense, stacks, weights, routes)
    with ExitStack() as scope:
        taps, b2 = run_layer_major(model, fit, dense, stacks, routes, resident_planes(scope), position_mask=logit_mask)
    assert full_taps.keys() == taps.keys()
    for key, (x, g) in full_taps.items():
        assert torch.equal(x, taps[key][0]) and torch.equal(g, taps[key][1]), key
    assert b2 == full_b2 and b2[0] != plain[0]
    top = max(int(n.split(".")[2]) for n in dense if ".layers." in n)
    for (row, names), (_, g) in full_taps.items():
        if names[0] not in dense:
            continue
        assert g.shape[:2] == (PROBES, fit.shape[1])
        if row == 1:
            assert not g[:, 2:].any(), names  # Positions after the last completion logit of the row.
        if row == 0 and names[0].rpartition(".")[0] == f"model.layers.{top}.self_attn":
            # In the top layer a prompt position's query reaches only its own masked logit; its key and value reach
            # the later completion logits.
            moved = g[:, :4].abs().sum()
            if names[0].endswith(("q_proj", "k_proj", "v_proj")):
                assert (moved == 0) == names[0].endswith("q_proj"), names


@pytest.mark.parametrize("case", ["top", "trailing"])
def test_masked_b2_prices_an_expert_that_no_scored_logit_reads_at_zero(monkeypatch, case):
    """#6450: an expert that a masked draw routes only where no scored logit reads it gets an exact zero cotangent,
    its measured zero B2: in the top layer at unscored logits, below it after the last scored logit of each row.
    Every other owner, dense or routed, still needs a nonzero cotangent."""
    from prismaquant.layer_major import probe_draws
    from prismaquant.pact_campaign_probe import _causally_unscored
    from tests import full_model_b2

    model, fit = tiny("qwen3_moe")
    dense, stacks, weights, traces, _ = priced(model, fit)
    at = max(stacks) if case == "top" else min(stacks)
    routed = traces[at]["topk_ids"].reshape(*fit.shape, -1)

    def before_first_visit(e):  # Each row scores only the logits before the expert's first visit in that row.
        hit = (routed == e).any(-1)
        return torch.arange(fit.shape[1]) < torch.where(hit.any(1), hit.int().argmax(1), fit.shape[1])[:, None]

    visited = [e for e in range(4) if (routed == e).any() and not (routed == e).any(-1).all()]
    if case == "top":
        expert = visited[0]
        logit_mask = ~(routed == expert).any(-1)  # Score every logit except where the top layer routes to the expert.
    else:
        expert = max(visited, key=lambda e: int(before_first_visit(e).sum()))
        logit_mask = before_first_visit(expert)
    active = int(logit_mask.sum())
    unscored = _causally_unscored(stacks, traces, logit_mask, model.config.num_hidden_layers)
    members = [n for n in weights if n.startswith(f"layers.{at}.experts.{expert}.")]
    assert active and members and set(members) <= unscored and unscored.isdisjoint(dense)
    monkeypatch.setattr(full_model_b2, "probe_draws", lambda logits, probes, seed, row, tokens: probe_draws(
        logits, probes, seed, row, active, position_mask=logit_mask[row:row + 1]))
    with pytest.raises(ValueError, match="no nonzero cotangent"):
        run_full(model, fit, dense, stacks, weights, traces)
    packed = [(module, groups, partial(_stage1_route_at, traces[at])) for module, groups, at in stacks.values()]
    windows = list(full_model_b2.full_model_windows(model, fit, dense, packed, PROBES, SEED))
    renders, menus = {(n, FP8): w * 0.875 for n, w in weights.items()}, dict.fromkeys(weights, (FP8,))
    b2, seen = measure_b2(fit, dense, renders, menus, {}, PROBES, _trace_unrouted(stacks, traces), windows=windows,
                          unscored=unscored)
    assert all(b2[n, FP8] == 0.0 and seen[n] == 0 for n in members) and all(seen[n] > 0 for n in dense)
    heard = next(n for n in weights if n not in dense and n not in unscored and seen[n])
    with pytest.raises(ValueError, match="causally unscored expert received a nonzero cotangent"):
        measure_b2(fit, dense, renders, menus, {}, PROBES, _trace_unrouted(stacks, traces), windows=windows,
                   unscored=unscored | {heard})


def test_masked_b2_never_excuses_a_silent_dense_projection_or_embedding():
    """#6450: only a routed expert can be causally unscored. A dense projection or an embedding needs a nonzero
    cotangent under any position mask."""
    ids, expert = torch.tensor([[1, 2, 3]]), frozenset({"layers.0.experts.0.gate"})
    proj, lookup = torch.nn.Linear(4, 4, bias=False), torch.nn.Embedding(5, 4)
    fmt = "TESSERA_BF16_K1_R1024"
    for name, module, structures in (("proj", proj, None), ("embed", lookup, {"embed": "embedding"})):
        x = ids if structures else torch.ones(1, 3, 4)
        window = [((name,), x, (module.weight,), torch.zeros(PROBES, 3, 4))]
        args = (ids, {name: module}, {(name, fmt): module.weight * 2}, [fmt], {}, PROBES)
        with pytest.raises(ValueError, match="no nonzero cotangent"):
            measure_b2(*args, structures=structures, windows=[window], unscored=expert)
        with pytest.raises(ValueError, match="dense owner marked unrouted or causally unscored"):
            measure_b2(*args, structures=structures, windows=[window], unscored=frozenset({name}))


def test_layer_major_keeps_one_decoder_layer_resident():
    model, fit = tiny("qwen4_exp")
    dense, stacks, weights, traces, _ = priced(model, fit)
    full_taps, full_b2 = run_full(model, fit, dense, stacks, weights, traces)
    layers = _get_layer_list(model)[1]
    tensors = [[t for t in chain(layer.parameters(), layer.buffers()) if t.is_floating_point()] for layer in layers]
    kept = [[t.clone() for t in group] for group in tensors]
    resident, observed = set(), []

    def install(i, ahead=None):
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
        taps, b2 = run_layer_major(model, fit, dense, stacks, traces, resident_planes(scope),
                                   install=install, release=release)
    assert observed and all(layers_resident == [i] for i, layers_resident in observed)
    assert sorted({i for i, _ in observed}) == list(range(len(layers))) and not resident
    assert full_taps.keys() == taps.keys()
    assert all(torch.equal(x, taps[k][0]) and torch.equal(g, taps[k][1]) for k, (x, g) in full_taps.items())
    assert b2 == full_b2


def image_indexer(tokens):
    """The model's own per-query loop (transformers 5.16.1 has it in ``forward``) behind the method of the campaign
    image's build, and the inputs that the model gives it for ``tokens`` keys, one of them padded."""
    model, _ = tiny("qwen4_exp")
    indexer = model.model.layers[1].self_attn.indexer
    seen = []
    indexer.register_forward_hook(lambda _m, args, out: seen.append((args, out)))
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(tokens)
        ids = torch.randint(3, 64, (2, tokens))
        model(input_ids=ids, attention_mask=torch.ones_like(ids).index_fill_(1, torch.tensor([0]), 0), use_cache=False)
    (hidden, (cos, sin), mask, cache), stock = seen[-1]

    class TextQSAIndexer(torch.nn.Module):
        token_budget, compress_ratio, block_topk = indexer.token_budget, indexer.compress_ratio, indexer.block_topk
        loops, real = 0, True

        def _select_tokens(self, hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, **kwargs):
            self.loops += 1
            if not self.real:
                return "loop"
            selected = indexer(hidden_states, (full_cos, full_sin), attention_mask, cache)
            return selected if selected.dtype == torch.bool else selected == 0

    return model, indexer, TextQSAIndexer, (hidden, None, None, cos, sin), mask, stock == 0


@pytest.mark.parametrize("tokens", [3, 4, 5, 9])
def test_key_selection_without_the_loop_equals_the_models_own_loop(tokens):
    """Up to the token budget (4 here), the indexer's per-query loop selects the visible mask; past it, the loop runs."""
    from prismaquant.model_profiles import profile_from_config

    model, indexer, Image, args, mask, stock = image_indexer(tokens)
    image, past = Image(), tokens > indexer.token_budget
    profile_from_config({"model_type": "deepseek_v41"}).prepare_teacher_model(image)
    assert "_select_tokens" not in vars(image)
    profile = profile_from_config({"model_type": "qwen4_exp"})
    profile.prepare_teacher_model(image)
    assert stock.any() and not stock.all()
    selected = image._select_tokens(*args, mask)
    assert selected.dtype == torch.bool and torch.equal(selected, stock) and image.loops == past
    # By keyword, and with a keyword that the loop ignores: no caller can move the budget.
    assert torch.equal(image._select_tokens(*args, attention_mask=mask, budget=1 << 20), stock) and image.loops == 2 * past
    # A boolean mask with more than one channel: the loop reads channel 0, and the result is not a view of the mask.
    visible = (mask == 0).expand(-1, 3, -1, -1).contiguous()
    selected = image._select_tokens(*args, visible)
    assert torch.equal(selected, stock) and selected.data_ptr() != visible.data_ptr() and image.loops == 3 * past
    profile.prepare_teacher_model(model)  # this build has its loop in forward: nothing to replace
    assert "_select_tokens" not in vars(indexer)


def test_key_selection_keeps_the_loop_for_every_call_it_cannot_prove():
    from prismaquant.model_profiles.qwen4_exp import select_visible_keys

    _, indexer, Image, args, mask, _ = image_indexer(4)
    first, second = Image(), Image()
    both = torch.nn.ModuleList([first, second])
    select_visible_keys(both)
    replaced = first._select_tokens
    select_visible_keys(both)  # a second call changes nothing, and each indexer keeps its own loop
    assert first._select_tokens is replaced is not second._select_tokens
    first.real = False
    torch.set_default_dtype(torch.float16)  # the loop joins its key indices through the default float dtype
    try:
        assert first._select_tokens(*args, mask) == "loop"
    finally:
        torch.set_default_dtype(torch.float32)
    for other in (None, mask[0, 0], mask[:1], mask[:, :, :-1], mask[:, :0]):  # no mask, 2D, other batch, other queries
        assert first._select_tokens(*args, other) == "loop"
    assert (first.loops, second.loops) == (6, 0)

    class OtherTextQSAIndexer(Image):
        def _select_tokens(self, hidden_states, q, raw_keys, full_cos, full_sin, mask, **kwargs):
            return "loop"

    refused = [OtherTextQSAIndexer(), Image(), Image(), Image(), Image()]
    refused[1].block_topk += 1
    refused[2].compress_ratio = 0
    refused[3].token_budget = True
    refused[4]._select_tokens = None
    for image in refused:
        select_visible_keys(image)
    assert not any(callable(getattr(vars(image).get("_select_tokens"), "loop", None)) for image in refused)


def _indexer_with(loop):
    _, _, Image, args, mask, _ = image_indexer(4)
    return type("ShapedTextQSAIndexer", (Image,), {"_select_tokens": loop})(), args, mask


@pytest.mark.parametrize("loop", [
    lambda self, hidden_states, q, raw_keys, full_cos, full_sin, attention_mask: (hidden_states, attention_mask),
    lambda self, hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, **kwargs: (hidden_states, attention_mask),
])
def test_key_selection_replaces_a_loop_that_takes_the_six_arguments_by_position(loop):
    from prismaquant.model_profiles.qwen4_exp import select_visible_keys

    image, args, mask = _indexer_with(loop)
    select_visible_keys(image)
    assert image._select_tokens.loop.__func__ is loop
    other = mask[:, :0]  # a call that the replacement cannot prove goes to the loop, by position
    hidden, received = image._select_tokens(*args, other)
    assert hidden is args[0] and received is other


@pytest.mark.parametrize("loop", [
    lambda self, hidden_states, q, raw_keys, full_cos, full_sin, *, attention_mask: "loop",
    lambda self, hidden_states, q, raw_keys, full_cos, full_sin, *, attention_mask, **kwargs: "loop",
    lambda self, hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, /: "loop",
    lambda self, hidden_states, /, q, raw_keys, full_cos, full_sin, attention_mask: "loop",
    lambda self, hidden_states, q, raw_keys, full_cos, full_sin, attention_mask=None: "loop",
    lambda self, hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, *extra: "loop",
    lambda self, hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, *, budget=4: "loop",
], ids=["keyword_only", "keyword_only_kwargs", "positional_only", "positional_only_first", "default",
        "var_positional", "keyword_only_extra"])
def test_key_selection_keeps_a_loop_with_another_parameter_kind_or_default(loop):
    from prismaquant.model_profiles.qwen4_exp import select_visible_keys

    image, _, _ = _indexer_with(loop)
    select_visible_keys(image)
    assert "_select_tokens" not in vars(image)  # the class loop stays, with its own calling convention


@pytest.mark.parametrize(("signature", "error"), [(0, TypeError), (None, ValueError)])
def test_key_selection_keeps_a_loop_without_a_readable_signature(signature, error):
    import inspect

    from prismaquant.model_profiles.qwen4_exp import select_visible_keys

    class Unreadable:
        @property
        def __signature__(self):
            if signature is None:
                raise ValueError("no signature found")
            return signature

        def __call__(self, *args, **kwargs):
            return "loop"

    image, args, mask = _indexer_with(None)
    loop = image._select_tokens = Unreadable()
    with pytest.raises(error):
        inspect.signature(loop)
    select_visible_keys(image)
    assert image._select_tokens is loop and loop(*args, mask) == "loop"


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


@pytest.mark.parametrize("batch", [1, 2])
def test_plane_writes_and_reads_overlap_the_neighbouring_group(batch):
    """Every write of group 0 finishes after group 1 starts; a read of group 1 starts before group 0."""
    from collections import Counter
    from threading import Event

    model, fit = tiny("qwen3_moe")
    layers = _get_layer_list(model)[1]
    second, ahead, observed, calls = Event(), Event(), [], Counter()

    class Boundary(dict):
        def __setitem__(self, key, value):
            if key[0] == 3 and key[1] < batch:  # layer 0 outputs of group 0: none of them holds the layer's thread
                observed.append(("write of 0 waited for 1", second.wait(60)))
            super().__setitem__(key, value)

        def __getitem__(self, key):
            if key == (3, batch):
                ahead.set()
            return super().__getitem__(key)

    def count(layer, *_):
        calls[layer] += 1
        if layer == 0 and calls[0] == 2:
            second.set()
        if layer == 1 and calls[1] == 1:
            observed.append(("read of 1 ran ahead of 0", ahead.wait(60)))

    for i in (0, 1):
        layers[i].mlp.register_forward_pre_hook(partial(count, i))
    LayerMajor(model, fit, 0, PROBES, SEED, lambda name, *_: Boundary() if name == "boundary" else {},
               batch=batch).forward()
    assert observed == [("write of 0 waited for 1", True)] * batch + [("read of 1 ran ahead of 0", True)]


def test_reverse_sweep_reads_ahead_and_writes_behind():
    """In a reverse layer, the cotangent read of sequence 1 runs ahead of sequence 0 and its write behind it."""
    from collections import Counter
    from contextlib import nullcontext
    from threading import Event

    model, fit = tiny("qwen3_moe")
    layers = _get_layer_list(model)[1]
    last = len(layers) - 1
    second, ahead, observed, calls = Event(), Event(), [], Counter()

    class Cotangent(dict):
        def __setitem__(self, key, value):
            calls[key] += 1
            if key == (0, 0) and calls[key] == 2:  # the head wrote this slot first; the layer writes over it
                observed.append(("write of 0 waited for 1", second.wait(60)))
            super().__setitem__(key, value)

        def __getitem__(self, key):
            if key == (0, 1):
                ahead.set()
            return super().__getitem__(key)

    def count(*_):
        # The forward sweep calls the last layer once per sequence; then the reverse sweep recomputes it.
        calls[0] += 1
        if calls[0] == len(fit) + 1:
            observed.append(("read of 1 ran ahead of 0", ahead.wait(60)))
        if calls[0] == len(fit) + 2:
            second.set()

    layers[last].mlp.register_forward_pre_hook(count)
    sweep = LayerMajor(model, fit, last, PROBES, SEED, lambda name, *_: Cotangent() if name == "cotangent" else {})
    sweep.forward()
    for layer in sweep.reverse():
        for _ in sweep.windows(layer, lambda s, observe: nullcontext(), propagate=True):
            pass
    assert observed == [("read of 1 ran ahead of 0", True), ("write of 0 waited for 1", True)]


@pytest.mark.parametrize("room", [True, False])
def test_streamed_teacher_equals_resident_teacher_with_one_layer_installed(tmp_path, monkeypatch, capsys, room):
    from prismaquant import streaming_model
    from tests.native_source_contract_fixtures import producer_cpu_guard, producer_source

    # Four layers, two of them GDN, so the walk turns after more than one layer.
    root, _ = producer_source(tmp_path, num_hidden_layers=4, layer_types=["linear_attention", "full_attention"] * 2)
    guard = producer_cpu_guard(tmp_path, monkeypatch)
    check, probe = guard.check, guard.reservation_probe
    if not room:
        # GB10 f76CFnqT6md: no room for a prefetch beside the installed layer. Its admission refused and ended the run.
        def check(label, **charge):
            if "ahead_of_layer" in label:
                raise RuntimeError(f"capture physical memory refusal: {label}")
            return guard.check(label, **charge)

        def probe():
            fits = guard.reservation_probe()
            return lambda label, **charge: "ahead_of_layer" not in label and fits(label, **charge)
    load = dict(device=torch.device("cpu"), dtype=torch.bfloat16, resource_check=guard.check,
                attn_implementation="eager")
    resident = streaming_model.load_resident_source_model(str(root), offload_folder=str(tmp_path / "resident"), **load)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5920)
        fit = torch.randint(3, min(64, resident.config.vocab_size), (2, 7))
    # The loader fixture's constant weights leave gates and experts without cotangent. Its output
    # projections and head carry the residual stream's; the rest still run.
    def outputs(dense):
        return {n: m for n, m in dense.items() if n.endswith(("o_proj", "out_proj")) or n == "lm_head"}
    dense, stacks, weights, traces, routes = priced(resident, fit, experts=False)
    dense = outputs(dense)
    weights = {n: weights[n] for n in dense}
    full_taps, full_b2 = run_full(resident, fit, dense, stacks, weights, traces)
    del resident, dense, stacks, weights
    with ExitStack() as scope:
        model, install, release, attest, _, _ = scope.enter_context(streaming_model.streamed_source_model(
            str(root), offload_folder=str(tmp_path / "streamed"), **load | dict(resource_check=check),
            resource_probe=probe))
        layers = _get_layer_list(model)[1]
        installed = []
        for layer in layers:
            layer.mlp.register_forward_pre_hook(lambda *_: installed.append(
                sum(not any(p.is_meta for p in each.parameters()) for each in layers)))
        dense, stacks, _, traces, _ = priced(model, fit, routes, experts=False)
        dense = outputs(dense)
        taps, b2 = run_layer_major(model, fit, dense, stacks, traces, resident_planes(scope), attest=attest,
                                   install=install, release=release)
    assert installed and set(installed) == {1}
    # Each skipped prefetch loads at its own install, and the bytes do not change.
    assert ("no room to prefetch layer" in capsys.readouterr().out) == (not room)
    assert full_taps.keys() == taps.keys()
    assert all(torch.equal(x, taps[k][0]) and torch.equal(g, taps[k][1]) for k, (x, g) in full_taps.items())
    assert b2 == full_b2


@pytest.mark.parametrize("family", ["qwen3_moe", "qwen4_exp"])
def test_streaming_call_layer_equals_the_model_forward(family, tmp_path):
    """The streamed runner's own layer calls give the boundaries and logits of the model forward."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from prismaquant.cost_streaming import StreamedCausalLM
    from prismaquant.model_profiles import detect_profile

    model, fit = tiny(family)
    base, layers = _get_layer_list(model)

    class Block(SimpleNamespace):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    @contextmanager
    def walk_layers(order, **_):
        yield (Block(layer=layer) for layer in order)

    context = SimpleNamespace(model=model, base_model=base, layers=layers, layers_prefix="model.layers.",
                              num_layers=len(layers), device=torch.device("cpu"), dtype=torch.bfloat16,
                              walk_layers=walk_layers)
    runner = StreamedCausalLM(context, detect_profile(str(tmp_path), config=model.config.to_dict()))
    boundaries = []
    for layer in layers:
        layer.register_forward_pre_hook(lambda _m, args, kwargs: boundaries.append(
            (args[0] if args else kwargs["hidden_states"]).clone()), with_kwargs=True)
    with torch.no_grad():
        for ids in fit:
            boundaries.clear()
            logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits
            expected = [*boundaries]
            streamed = runner.capture_boundaries(ids.unsqueeze(0)).activations_cpu
            assert len(streamed) == len(layers) + 1
            for i, (want, got) in enumerate(zip(expected, streamed)):
                assert torch.equal(want, got), f"{family} boundary {i}"
            assert torch.equal(runner(ids.unsqueeze(0)).logits, logits), family


def test_layer_major_refuses_a_layer_input_from_an_earlier_layer():
    """A tensor skip passes the type check; only the boundary measurement catches it."""
    from types import SimpleNamespace
    from prismaquant.layer_major import verify_boundary

    class Layer(torch.nn.Module):
        def forward(self, hidden, skip):
            return hidden + skip

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([Layer(), Layer(), Layer()])

        def forward(self, input_ids, use_cache):
            hidden, first = input_ids.float(), None
            for layer in self.model.layers:
                out = layer(hidden, skip=hidden if first is None else first)
                first, hidden = out if first is None else first, out
            return SimpleNamespace(logits=hidden)

    with pytest.raises(ValueError, match="value that an earlier layer computes"):
        verify_boundary(Model(), torch.tensor([1, 2]))


def test_sweep_errors_stay_primary_and_plane_io_ends_before_the_planes_close():
    from collections import Counter
    from threading import Event

    model, fit = tiny("qwen3_moe")
    layers = _get_layer_list(model)[1]
    go, order, calls = Event(), [], Counter()

    class Boundary(dict):
        def __setitem__(self, key, value):
            if key == (3, 0):  # layer 0 output of sequence 0: still running when the sweep fails
                go.wait(60)
                order.append("write ended")
                raise OSError("write refused")
            super().__setitem__(key, value)

    def fail(*_):
        calls[0] += 1
        if calls[0] == 2:
            go.set()
            raise RuntimeError("primary")

    layers[0].mlp.register_forward_pre_hook(fail)
    with pytest.raises(RuntimeError, match="primary"):
        with ExitStack() as scope:
            scope.callback(order.append, "planes closed")
            with LayerMajor(model, fit, 0, PROBES, SEED,
                            lambda name, *_: Boundary() if name == "boundary" else {}) as sweep:
                sweep.forward()
    assert order == ["write ended", "planes closed"]

    class Refusing(dict):
        def __setitem__(self, key, value):
            raise OSError("write refused")

    calls[0] = 3  # the hook no longer fails
    with pytest.raises(OSError, match="write refused"):
        with LayerMajor(model, fit, 0, PROBES, SEED, lambda name, *_: Refusing()) as sweep:
            sweep.forward()


def test_priced_expert_stacks_must_compute_through_f_linear():
    from prismaquant.pact_campaign_probe import _require_tappable_experts

    experts = tiny("qwen3_moe")[0].model.layers[0].mlp.experts
    experts.config._experts_implementation = "grouped_mm"
    with pytest.raises(ValueError, match="grouped_mm backend, which no Stage 1 tap can observe"):
        _require_tappable_experts({"stack": (experts, {}, 0)})
    experts.config._experts_implementation = "eager"
    _require_tappable_experts({"stack": (experts, {}, 0)})
    _require_tappable_experts({"stack": (tiny("qwen4_exp")[0].model.layers[0].mlp.experts, {}, 0)})


def test_boundary_perturbation_moves_every_bf16_value():
    """hidden + 1 rounds back to 4096 in BF16; the sign flip still exposes the skip."""
    from types import SimpleNamespace
    from prismaquant.layer_major import verify_boundary

    class Layer(torch.nn.Module):
        def forward(self, hidden, skip):
            return hidden + skip

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([Layer(), Layer(), Layer()])

        def forward(self, input_ids, use_cache):
            hidden, first = torch.full(input_ids.shape, 4096.0, dtype=torch.bfloat16), None
            assert torch.equal(hidden + 1, hidden)
            for layer in self.model.layers:
                out = layer(hidden, skip=hidden if first is None else first)
                first, hidden = out if first is None else first, out
            return SimpleNamespace(logits=hidden)

    with pytest.raises(ValueError, match="value that an earlier layer computes"):
        verify_boundary(Model(), torch.tensor([1, 2]))


def test_one_cotangent_slot_per_sequence_and_the_propagating_pass_is_the_last():
    from contextlib import nullcontext

    model, fit = tiny("qwen3_moe")
    placed = {}
    sweep = LayerMajor(model, fit, 0, PROBES, SEED, lambda name, shape, dtype, keys: placed.setdefault(name, keys) and {})
    assert placed["cotangent"] == [(0, s) for s in range(len(fit))]
    sweep.forward()

    def run(layer, propagate):
        for _ in sweep.windows(layer, lambda s, observe: nullcontext(), propagate=propagate):
            pass
    refusal = pytest.raises(RuntimeError, match=f"not of layer {sweep.count}")
    with refusal:
        run(sweep.count - 1, False)  # the head did not write its input cotangents yet
    layers = sweep.reverse()
    run(next(layers), True)
    layer = next(layers)
    run(layer, False)  # an earlier wave reads the layer's output cotangents and leaves them
    run(layer, True)
    with refusal:
        run(layer, False)
    layer = next(layers)
    torn = sweep.windows(layer, lambda s, observe: nullcontext(), propagate=True)
    next(torn)
    torn.close()  # a propagating pass that stops after one group leaves a plane that no layer can read
    for reader in (layer, layer - 1):
        with pytest.raises(RuntimeError, match="input cotangents of layer None"):
            run(reader, False)


def test_a_written_group_is_free_when_its_write_ends():
    """The write-behind record keeps the keys of a group, not its tensors: 1 GB of cotangents for each Qwen4 group."""
    import gc
    from threading import Event
    from time import monotonic
    from weakref import ref
    from prismaquant.layer_major import _Overlap

    written = Event()

    class Plane(dict):
        def __setitem__(self, key, tensor):
            super().__setitem__(key, tensor.clone())
            written.set()

    io, plane, tensor = _Overlap(torch.device("cpu")), Plane(), torch.ones(4)
    held = ref(tensor)
    io.put(plane, {(0, 0): tensor})
    del tensor
    assert written.wait(60)
    limit = monotonic() + 60  # the pool thread drops its work item just after the write returns
    while held() is not None and monotonic() < limit:
        gc.collect()
    assert held() is None and torch.equal(io.get(plane, (0, 0)), torch.ones(4))


def test_a_yielded_window_is_free_before_the_next_forward():
    from contextlib import nullcontext
    from weakref import ref

    model, fit = tiny("qwen3_moe")
    dense, stacks, weights, traces, _ = priced(model, fit)
    sweep = LayerMajor(model, fit, 0, PROBES, SEED, lambda *_: {})
    sweep.forward()
    layer = next(iter(sweep.reverse()))
    held, alive = [], []
    model.register_forward_pre_hook(lambda *_: alive.append(any(r() is not None for r in held)))
    tap = partial(projection_taps, {n: m for n, m in dense.items() if layer_of(n, sweep.count) == layer}, [])
    for window in sweep.windows(layer, lambda s, observe: tap(observe), propagate=True):
        held[:] = [ref(t) for _, x, _, g in window for t in (x, g)]
        del window
    assert held and alive and not any(alive)


def grouped(family, fit_rows=5):
    model, fit = tiny(family)
    model = grouped_experts.use(model.float())
    fit = torch.cat([fit, fit.flip(1)])[:fit_rows]
    return model, fit


def sweep(model, fit, batch):
    stacks = {at: layer.mlp.experts for at, layer in enumerate(model.model.layers)}
    routes = capture_routes(model, stacks, {"fit": fit}, batch=batch)
    dense, stacks, _, traces, _ = priced(model, fit, routes)
    with ExitStack() as scope:
        return run_layer_major(model, fit, dense, stacks, traces, resident_planes(scope), batch=batch)


@pytest.mark.parametrize("family", ["qwen3_moe", "qwen4_exp"])
def test_batched_sweep_matches_one_sequence_per_call(family):
    model, fit = grouped(family)
    one_taps, (one_b2, one_seen) = sweep(model, fit, 1)
    for batch in (2, 5):
        taps, (b2, seen) = sweep(model, fit, batch)
        assert taps.keys() == one_taps.keys() and seen == one_seen
        for key, (x, g) in one_taps.items():
            torch.testing.assert_close(taps[key][0], x, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(taps[key][1], g, rtol=1e-4, atol=1e-6)
        assert b2.keys() == one_b2.keys()
        assert b2 == pytest.approx(one_b2, rel=1e-4, abs=1e-12)


def test_the_head_runs_one_sequence_per_call_at_every_batch():
    """On the same boundary plane the head pass is the same at each batch, bit for bit; a decoder layer keeps its batch."""
    from contextlib import nullcontext

    model, fit = grouped("qwen4_exp", 4)
    count = len(model.model.layers)
    head = {n: m for n, m in priced(model, fit, experts=False)[0].items() if layer_of(n, count) == count}
    logit_rows = []
    model.lm_head.register_forward_hook(lambda _module, _args, out: logit_rows.append(out.numel() // out.shape[-1]))
    sweeps = {batch: LayerMajor(model, fit, 0, PROBES, SEED, lambda *_: {}, batch=batch) for batch in (4, 1)}
    sweeps[4].forward()
    sweeps[1].hidden = sweeps[4].hidden  # one boundary plane: a batched forward may round differently

    def run(sweep, layer, dense):
        calls = []

        def taps(sequences, observe):
            calls.append(len(sequences))
            return projection_taps(dense, [], observe) if dense else nullcontext()
        windows = list(sweep.windows(layer, taps, expected=dense.keys(), propagate=True))
        sweep.io.drain()
        b2 = measure_b2(fit, dense, {(n, FP8): m.weight * 0.875 for n, m in dense.items()}, dict.fromkeys(dense, (FP8,)),
                        {}, PROBES, frozenset(), windows=windows) if dense else None
        return calls, windows, dict(sweep.grads), b2

    (calls, windows, grads, b2), (one_calls, one_windows, one_grads, one_b2) = (
        run(sweeps[batch], sweeps[batch].count, head) for batch in (4, 1))
    assert "lm_head" in head and calls == one_calls == [1] * len(fit)
    assert logit_rows == [fit.shape[1]] * 2 * len(fit), "each head forward holds the logits of one sequence"
    assert b2 == one_b2 and grads.keys() == one_grads.keys() and all(torch.equal(grads[k], one_grads[k]) for k in grads)
    for window, one_window in zip(windows, one_windows, strict=True):
        assert [names for names, *_ in window] == [names for names, *_ in one_window]
        assert all(torch.equal(x, y) and torch.equal(g, h) for (_, x, _, g), (_, y, _, h) in zip(window, one_window))
    assert run(sweeps[4], sweeps[4].count - 1, {})[0] == [len(fit)], "a decoder layer call takes the whole batch"


def test_the_guard_charges_the_head_for_one_sequence_and_a_decoder_layer_for_its_batch():
    from types import SimpleNamespace
    from prismaquant.pact_campaign_probe import _stage1_layer_bytes

    config = SimpleNamespace(num_hidden_layers=2, hidden_size=16, vocab_size=64, num_attention_heads=2, head_dim=8,
                             layer_types=())
    taps = {2: {"lm_head": SimpleNamespace(out_features=64)}, 1: {"layers.1.proj": SimpleNamespace(out_features=16)}}

    def charge(layer, batch):
        return _stage1_layer_bytes(config, layer, 9, 16, taps[layer], [], {}, PROBES, 9 * 16 * 2, batch)
    assert charge(2, 8) == charge(2, 1) > 0 and charge(1, 8) == 8 * charge(1, 1) > 0


def test_a_head_only_job_charges_the_forward_sweep_at_its_batch():
    """The head runs one sequence per call, but the forward sweep below it runs every decoder layer at the batch."""
    from types import SimpleNamespace
    from prismaquant.pact_campaign_probe import _stage1_layer_bytes, _stage1_sweep_bytes

    config = SimpleNamespace(num_hidden_layers=2, hidden_size=16, vocab_size=64, num_attention_heads=2, head_dim=8,
                             layer_types=())
    tokens, boundary = 2048, 2048 * 16 * 2
    head = _stage1_layer_bytes(config, 2, tokens, 16, {"lm_head": SimpleNamespace(out_features=64)}, [], {}, PROBES, boundary, 8)
    forward = _stage1_sweep_bytes(config, tokens, boundary, 1, {2: 0})
    # 2 heads * 2048 * 2048 scores at 8 bytes in a full-attention layer: more than the head's 64-wide rows.
    assert forward > 2 * tokens * tokens * 8 and 8 * forward > head
    assert _stage1_sweep_bytes(config, tokens, boundary, 8, {2: head}) == 8 * forward
    assert _stage1_sweep_bytes(config, 9, 9 * 16 * 2, 1, {2: head}) == head, "a larger recompute keeps its charge"


def test_grouped_expert_taps_split_rows_per_sequence():
    model, fit = grouped("qwen4_exp", 3)
    taps, _ = sweep(model, fit, 3)
    experts = [key for key in taps if "experts" in key[1][0]]
    assert experts and {s for s, _ in experts} == {0, 1, 2}
    for (s, names), (x, g) in taps.items():
        assert g.shape[:2] == (PROBES, x.reshape(-1, x.shape[-1]).shape[0])


def test_batched_sweep_refuses_eager_expert_taps():
    model, fit = tiny("qwen4_exp")
    dense, stacks, _, traces, _ = priced(model, fit)
    with ExitStack() as scope, pytest.raises(ValueError, match="needs grouped expert taps"):
        run_layer_major(model, fit, dense, stacks, traces, resident_planes(scope), batch=2)


def test_grouped_backend_routes_are_a_campaign_property():
    model, fit = tiny("qwen4_exp")
    stacks = {at: layer.mlp.experts for at, layer in enumerate(model.model.layers)}
    eager = capture_routes(model, stacks, {"fit": fit})
    grouped_experts.use(model)
    assert all(grouped_experts.active(stack) for stack in stacks.values())
    routes = capture_routes(model, stacks, {"fit": fit})
    assert routes.keys() == eager.keys()
    assert all(routes[k].shape == eager[k].shape for k in routes)


def test_campaign_experts_default_new_plans_to_grouped_batches_and_pinned_plans_to_eager():
    from prismaquant.pact_campaign_io import NEW_CAMPAIGN_EXPERTS, campaign_experts

    assert campaign_experts({"experts": NEW_CAMPAIGN_EXPERTS}) == ("prismaquant_grouped", 8)
    assert campaign_experts({}) == ("eager", 1)
    for bad in ({"implementation": "eager", "sequence_batch": 2}, {"implementation": "grouped_mm", "sequence_batch": 1},
                {"implementation": "prismaquant_grouped", "sequence_batch": 0}, {"implementation": "eager"}):
        with pytest.raises(ValueError, match="invalid campaign experts"):
            campaign_experts({"experts": bad})


def test_fit_hessians_bind_the_expert_backend_and_batch(monkeypatch):
    from prismaquant import pact_campaign_io as io
    from prismaquant.pact_campaign_io import NEW_CAMPAIGN_EXPERTS
    from prismaquant.tensor_digests import token_ids_int32_sha256

    fit = torch.tensor([[1, 2, 3]])
    pinned = dict(text_sha256="a" * 64, fit_tokens=3, fit_ids_sha256=token_ids_int32_sha256(fit))
    monkeypatch.setattr(io, "read_pin", lambda _base, _ref: dict(pinned))
    monkeypatch.setattr(io, "read_tensors", lambda _base, _ref: {"input_ids": fit})
    spec = {key: {"sha256": key} for key in ("calibration", "fit_ids", "source_files")}
    batched = dict(config_sha256="c", index_sha256=None, stacks={}, experts=NEW_CAMPAIGN_EXPERTS)
    legacy = {k: v for k, v in batched.items() if k != "experts"}
    old, new = (io.campaign_fit_draw(plan, spec, None)[1] for plan in (legacy, batched))
    assert old.keys() == new.keys() - {"experts_implementation", "sequence_batch"}, "a pinned identity stays unchanged"
    assert (new["experts_implementation"], new["sequence_batch"]) == ("prismaquant_grouped", 8)
    io.require_fit_calibration(legacy, old, old)  # a capture without the binding is eager, one sequence per forward
    io.require_fit_calibration(batched, new, new)
    for plan, provenance, calibration in ((legacy, new, old), (batched, old, new), (batched, dict(new, sequence_batch=1), new)):
        with pytest.raises(ValueError, match="calibration differ"):
            io.require_fit_calibration(plan, provenance, calibration)
    pinned.update(experts_implementation="prismaquant_grouped", sequence_batch=8)
    with pytest.raises(ValueError, match="conflicts with campaign bindings"):
        io.campaign_fit_draw(legacy, spec, None)  # an eager B1 run never publishes a B8 calibration
    assert io.campaign_fit_draw(batched, spec, None)[1] == new


def test_lookup_pullback_matches_full_qwen4_probe_with_repeated_ids():
    model, fit = tiny("qwen4_exp")
    fit[:, 2] = fit[:, 0]
    name = "model.embed_tokens"
    lookup = model.get_input_embeddings()
    dense = {name: lookup}
    source = lookup.weight
    fmt = "TESSERA_BF16_K1_R1024"
    candidate = source.roll(1, 0)
    expected = 0.
    reference = list(full_model_windows(model, fit, dense, [], PROBES, SEED))
    for ids, [(_, _, _, g)] in zip(fit, reference, strict=True):
        delta = candidate[ids].float() - source[ids].float()
        expected += (g.float() * delta).sum((1, 2)).double().square().sum().item() / (2 * PROBES)

    class ActiveRows:
        def index_select(self, dim, ids):
            assert dim == 0 and ids.numel() == fit.shape[1]
            return candidate[ids]

    with ExitStack() as scope:
        sweep = scope.enter_context(LayerMajor(model, fit, -1, PROBES, SEED, resident_planes(scope)))
        sweep.forward()
        for layer in sweep.reverse():
            def taps(group, observe):
                return projection_taps(dense if layer == -1 else {}, [], observe)
            windows = list(sweep.windows(layer, taps, propagate=layer >= 0))
    assert layer == -1
    for actual, direct in zip(windows, reference, strict=True):
        assert torch.equal(actual[0][-1], direct[0][-1])
    scores, seen = measure_b2(fit, dense, {(name, fmt): ActiveRows()}, {name: [fmt, "BF16"]}, {}, PROBES,
                              structures={name: "embedding"}, windows=windows)
    assert seen == {name: len(fit)}
    assert scores[name, "BF16"] == 0 and expected > 0
    assert scores[name, fmt] == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("probes", [1, 3])
def test_grouped_projection_scores_sum_before_squaring(probes):
    from prismaquant.model_profiles import profile_from_config
    from tests.deepseek_v41_fixtures import boundary_draw

    model, fit, dense, _ = boundary_draw()
    name, fmt = "model.layers.0.attn.wo_a", "TESSERA_BF16_K1_R1024"
    module = dense[name]
    rng = torch.Generator().manual_seed(6379)
    x = torch.randint(-2, 3, (1, 8, 2, 32), generator=rng).float()
    g = torch.randint(-2, 3, (probes, 16, 16), generator=rng).float()
    w = torch.zeros_like(module.weight)
    rendered = torch.randint(-2, 3, w.shape, generator=rng).float()
    delta = torch.func.functional_call(module, {"weight": rendered}, (x,))
    z = (delta.reshape(16, 16) * g).sum((1, 2))
    expected = z.double().square().sum().item() / (2 * probes)
    scores, counts = measure_b2(fit[:1], {name: module}, {(name, fmt): rendered}, [fmt], {}, probes,
                                windows=[[((name,), x, (w,), g)]], profile=profile_from_config(model.config.text_config))
    assert counts == {name: 1} and scores[name, fmt] == expected > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_grouped", [False, True])
@pytest.mark.parametrize("first", [0, -1])
def test_cross_layer_taps_match_whole_model_and_include_skip_consumers(tmp_path, monkeypatch, dtype, use_grouped, first):
    _cross_layer_sweep(tmp_path, monkeypatch, dtype, use_grouped, first)


def _cross_layer_sweep(tmp_path, monkeypatch, dtype, use_grouped, first, logit_mask=None):
    """One worker, four eight-token sequences. Compare every probe on the same two-sequence decoder calls."""
    from dataclasses import replace
    import json
    import os
    from prismaquant.layer_major import probe_draws
    from tests.deepseek_v41_fixtures import boundary_draw

    model, fit, dense, stacks = boundary_draw(dtype, use_grouped)
    routes = capture_routes(model, {i: m for i, (m, _) in stacks.items()}, {"fit": fit}, batch=2)
    if first == -1:
        dense["model.embed_tokens"] = model.model.embed_tokens
    owners = {n: -1 if n == "model.embed_tokens" else layer_of(n, 6) for n in dense}

    def taps(group, observe, layer=None):
        selected = {n: m for n, m in dense.items() if layer is None or owners[n] == layer}
        packed, eager_rows = [], {}
        for i, (module, groups) in stacks.items():
            if layer is not None and i != layer:
                continue
            ids, weights = (routes[f"fit.layers.{i}.{k}"][group.start:group.stop].reshape(-1, 2)
                            for k in ("topk_ids", "topk_weights"))
            packed.append((module, groups, lambda ids=ids, weights=weights: (ids, weights)))
            if not use_grouped:
                # The native loop visits slot then token. Supply its row owners explicitly for this B2 oracle.
                for units in groups.values():
                    for e, names in units.items():
                        eager_rows[names] = torch.where(ids.T == e)[1]

        def indexed(names, x, w, out, **kw):
            if names in eager_rows:
                kw = dict(rows=(0, len(x)), tokens=eager_rows[names])
            observe(names, x, w, out, **kw)
        return projection_taps(selected, packed, indexed)

    def direct(truncate=False):
        result = {}
        for start in (0, 2):
            group = range(start, start + 2)
            records = []

            def collect(names, x, w, out, rows=None, tokens=None):
                records.append((names, out.requires_grad_(), rows, tokens))

            def cut(_, args, out):
                return replace(out, attention=replace(out.attention, compress_kv=out.attention.compress_kv.detach()))

            with ExitStack() as scope:
                if truncate:
                    for i in (1, 3):
                        scope.enter_context(model.model.layers[i].register_forward_hook(cut))
                scope.enter_context(taps(group, collect))
                logits = model(fit[start:start + 2]).logits
            outputs = list(dict.fromkeys(t for _, t, *_ in records))
            draws = [probe_draws(row[None], PROBES, SEED, s, count, position_mask=mask if mask is None else mask[s:s + 1])
                     for row, s in zip(logits, group, strict=True)]
            grads = [torch.autograd.grad(logits, outputs, torch.cat([next(draw) for draw in draws]),
                                         retain_graph=p + 1 < PROBES) for p in range(PROBES)]
            by_output = dict(zip(outputs, map(torch.stack, zip(*grads, strict=True)), strict=True))
            for names, t, rows, tokens in records:
                g = by_output[t]
                for b, s in enumerate(group):
                    if rows is None:
                        result[s, names] = g.reshape(PROBES, 2, -1, t.size(-1))[:, b]
                    elif (keep := tokens // fit.size(1) == b).any():
                        result[s, names] = g[:, slice(*rows)][:, keep]
        return result

    mask, count = logit_mask, fit.numel() if logit_mask is None else int(logit_mask.sum())
    reference, cut = direct(), direct(True)
    monkeypatch.setenv("PRISMAQUANT_SCRATCH_TIERS", json.dumps([dict(path=str(tmp_path))]))
    tiers = scratch_tiers(Capability("cpu", True, 0), json.loads(os.environ["PRISMAQUANT_SCRATCH_TIERS"]),
                          fits=lambda cpu_bytes, device_bytes: not device_bytes)
    actual, stored = {}, []
    with ExitStack() as scope:
        allocate = planes(tiers, scope, "cpu", stages=4)

        def place(name, shape, dtype, keys):
            stored.append((name, shape, tuple(keys)))
            return allocate(name, shape, dtype, keys)

        with LayerMajor(model, fit, first, PROBES, SEED, place, batch=2, position_mask=logit_mask) as sweep:
            sweep.forward()
            for layer in sweep.reverse():
                required = {n for n in dense if owners[n] == layer}
                windows = sweep.windows(layer, partial(taps, layer=layer), expected=required, propagate=layer > first)
                for s, window in enumerate(windows):
                    actual.update(((s, names), g) for names, _, _, g in window)
    assert actual.keys() == reference.keys() and len(actual) > 4 * len(dense)
    assert [shape for name, shape, _ in stored if name == "head boundary"] == [(1, 8, 32)]
    assert [keys for name, _, keys in stored if name == "boundary.attention.compress_kv"] == [
        tuple((i, s) for s in range(4)) for i in (2, 4)]
    assert sorted(n for n, _, _ in stored if n.startswith("cotangent.")) == [
        "cotangent.attention.compress_kv", "cotangent.pre_mix"]
    errors = {key: (g.float() - reference[key].float()).abs().max().item() for key, g in actual.items()}
    assert max(errors.values()) == 0, max(errors, key=errors.get)
    deltas = []
    for i in (1, 3):
        name = (f"model.layers.{i}.attn.compressor.wkv",)
        delta = max((actual[s, name].float() - cut[s, name].float()).abs().max().item() for s in range(4))
        assert delta > 1e-5
        deltas.append(delta)
    print(f"A3 {dtype} grouped={use_grouped} first={first} windows={len(actual)} max_error={max(errors.values())} "
          f"skip_deltas={deltas}")
    return model, fit, stacks, routes, actual


def test_masked_cross_layer_sweep_carries_bundled_decoder_states(tmp_path, monkeypatch):
    """#6450: a position-masked reverse sweep over DeepSeek-V4.1 decoder layers, which return a bundled ``LayerState``,
    equals the whole-model autograd taps. The experts with an exact zero cotangent are the causally unscored ones."""
    from prismaquant.pact_campaign_probe import _causally_unscored
    from tests.deepseek_v41_fixtures import boundary_draw

    model, fit, _, stacks = boundary_draw()
    routed = capture_routes(model, {i: m for i, (m, _) in stacks.items()}, {"fit": fit}, batch=2)["fit.layers.0.topk_ids"]
    # Each row prices only the logits before the first layer-0 visit of one expert, so that expert is unscored.
    cuts = [torch.where(hit.any(1), hit.int().argmax(1), fit.shape[1]) for hit in ((routed == e).any(-1) for e in range(4))]
    expert = max(range(4), key=lambda e: int(cuts[e].sum()) if int(cuts[e].min()) < fit.shape[1] else -1)
    logit_mask = torch.arange(fit.shape[1]) < cuts[expert][:, None]
    model, fit, stacks, routes, actual = _cross_layer_sweep(tmp_path, monkeypatch, torch.float32, True, 0, logit_mask)
    tapped = {n for _, names in actual for n in names if n.count(".") == 2}  # The expert taps: "layer.expert.role".
    heard = {n for (_, names), g in actual.items() if g.any() for n in names}
    traces = {i: {"topk_ids": routes[f"fit.layers.{i}.topk_ids"]} for i in stacks}
    unscored = _causally_unscored({i: (m, g, i) for i, (m, g) in stacks.items()}, traces, logit_mask,
                                  model.config.text_config.num_hidden_layers)
    assert {f"0.{expert}.gate", f"0.{expert}.up", f"0.{expert}.down"} <= unscored & tapped == tapped - heard


def test_boundary_bundle_rejects_state_mutation_invalid_leaves_and_missing_tap():
    from contextlib import nullcontext
    from dataclasses import dataclass
    from types import SimpleNamespace
    from prismaquant.layer_major import verify_boundary

    @dataclass
    class Mutable:
        h: torch.Tensor

    @dataclass(frozen=True)
    class Frozen:
        h: torch.Tensor
        extra: tuple

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

        def forward(self, input_ids, use_cache):
            x = self.wrap(input_ids.float())
            x = self.model.layers[0](x)
            if self.mutate:
                x.h.add_(1)
            extra = x.extra[1] if self.leak else None
            x = self.model.layers[1](x, extra) if self.leak else self.model.layers[1](x)
            return SimpleNamespace(logits=torch.stack((x.h, x.extra[1]), -1))

    fit = torch.tensor([[1, 2], [3, 4]])
    teacher = Teacher()
    teacher.mutate = teacher.leak = False
    for wrap in (Mutable, lambda h: Frozen(h, (object(),)), lambda h: Frozen(h, (h.repeat(2, 1),))):
        teacher.wrap = wrap
        with pytest.raises(ValueError, match="decoder boundary"):
            verify_boundary(teacher, fit[0])
    teacher.wrap = lambda h: Frozen(h, (None, h + 1, h.long(), h[:, :0]))
    teacher.mutate = True
    with pytest.raises(ValueError, match="changed the decoder boundary"):
        verify_boundary(teacher, fit[0])
    teacher.mutate, teacher.leak = False, True
    with pytest.raises(ValueError, match="earlier layer computes"):
        verify_boundary(teacher, fit[0])
    teacher.leak = False
    with LayerMajor(teacher, fit, 0, 1, SEED, lambda *_: {}) as sweep:
        sweep.forward()
        list(sweep.windows(2, lambda *_: nullcontext(), propagate=True))

        def missing(group, observe):
            observe(("unused",), fit, (), torch.ones(1))
            return nullcontext()

        with pytest.raises(ValueError, match="priced projection has no gradient"):
            list(sweep.windows(1, missing, propagate=True))


def test_streamed_routes_and_collapsed_head_match_native_prefill():
    from contextlib import contextmanager
    from prismaquant.layer_major import auxiliary_bytes, prelude_hidden, tail_logits, verify_boundary
    from tests.deepseek_v41_fixtures import boundary_draw

    model, fit, _, stacks = boundary_draw()
    experts = {i: m for i, (m, _) in stacks.items()}
    verify_boundary(model, fit[0])
    ids = fit[:2]
    h = prelude_hidden(model, ids)
    assert h.shape == (2, 8, 4, 32)
    saved = []
    with model.model.layers[-1].register_forward_hook(lambda m, a, out: saved.extend((out, a[0]))):
        expected = model(ids).logits
    assert saved[0].shape == (2, 8, 32)
    assert torch.equal(tail_logits(model, ids, saved[0]), expected)
    last = saved[1].attention
    assert auxiliary_bytes(model.config.text_config, 8, 4, itemsize=4) == (
        saved[1].pre_mix[0].nbytes + last.compress_kv[0].nbytes,
        last.index_k[0].nbytes + last.topk_idxs[0].nbytes + last.candidates[0].nbytes)
    native = capture_routes(model, experts, {"fit": fit}, batch=2)

    @contextmanager
    def stream(i, ahead):
        with ExitStack() as scope:
            for j, module in experts.items():
                if i != j:
                    scope.enter_context(module.register_forward_pre_hook(lambda *_: pytest.fail("unloaded layer")))
            yield

    actual = capture_routes(model, experts, {"fit": fit}, batch=2, stream=stream)
    assert len(native) == 12 and actual.keys() == native.keys()
    assert all(torch.equal(actual[k], v) for k, v in native.items())


def test_tuple_view_reuses_the_producer_and_adds_both_consumer_gradients():
    from types import SimpleNamespace

    class Block(torch.nn.Module):
        def __init__(self, i):
            super().__init__()
            self.i = i

        def forward(self, h):
            if self.i == 0:
                return h, (h * 2, None)
            x, (skip, _) = h
            return (x + skip, (skip.view_as(skip), None)) if self.i == 1 else x + 3 * skip

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList(Block(i) for i in range(3))
            self.lookup = torch.nn.Embedding.from_pretrained(torch.eye(3) / 8)

        def forward(self, input_ids, use_cache):
            h = self.lookup(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return SimpleNamespace(logits=h)

    model, fit = Teacher(), torch.tensor([[1, 2], [0, 2]])
    dense, placed = {"lookup": model.lookup}, []
    reference = list(full_model_windows(model, fit, dense, [], PROBES, SEED))
    with LayerMajor(model, fit, -1, PROBES, SEED, lambda name, *_: placed.append(name) or {}, batch=2) as sweep:
        sweep.forward()
        for i in sweep.reverse():
            def tap(group, observe):
                return projection_taps(dense if i == -1 else {}, [], observe)
            windows = list(sweep.windows(i, tap, expected=dense.keys() if i == -1 else frozenset(), propagate=i >= 0))
    assert placed.count("boundary.1.0") == 1
    for actual, expected in zip(windows, reference, strict=True):
        assert torch.equal(actual[0][-1], expected[0][-1]) and actual[0][-1].any()


def test_lfm2_moe_swiglu_matches_the_module_without_act_fn():
    from types import SimpleNamespace
    from prismaquant.pact_campaign_probe import _swiglu_taps
    from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoeMLP

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6363)
        block = Lfm2MoeMLP(SimpleNamespace(hidden_size=1, intermediate_size=1)).requires_grad_(False)
    for layer, value in zip((block.w1, block.w3, block.w2), (-8., 3., 2.)):
        layer.weight.fill_(value)
    gate = "mlp.w1"
    dense = {gate: block.w1}
    pairs = _swiglu_taps(dense, [], dict(block.named_modules(prefix="mlp")), {gate})
    x = torch.ones(1, 1, requires_grad=True)
    taps = []
    with projection_taps(dense, [], lambda *t: taps.append(t)):
        before = block(x)
    grads = torch.autograd.grad(before.sum(), [t[-1] for t in taps])
    window = [(*t[:-1], g[None]) for t, g in zip(taps, grads)]
    render = torch.tensor([[4.]])
    scores, _ = measure_b2(x.detach(), dense, {(gate, "BF16"): render}, {gate: ["BF16"]}, {}, 1,
                           windows=[window], swiglu=pairs)
    block.w1.weight.copy_(render)
    assert scores[gate, "BF16"] == pytest.approx(float((block(x.detach()) - before.detach()).square() / 2))
