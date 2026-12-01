"""Streaming include lists own packed render scope as well as dense scope."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from prismaquant import production_weight_cache as pwc
from prismaquant.activation_index import ActivationIndex
from prismaquant.model_profiles import DefaultProfile
from prismaquant.streaming_production_cache import run_streaming_render

HIDDEN = 32
NUM_LAYERS = 2
NUM_EXPERTS = 4


class _Experts(nn.Module):
    num_experts = NUM_EXPERTS

    def __init__(self):
        super().__init__()
        self.act_fn = nn.functional.silu
        self.gate_up_proj = nn.Parameter(torch.randn(NUM_EXPERTS, 2 * HIDDEN, HIDDEN) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(NUM_EXPERTS, HIDDEN, HIDDEN) * 0.1)


class _RecipeAliasProfile(DefaultProfile):
    def live_to_recipe_name(self, name):
        return name.replace("model.layers.", "model.text.layers.", 1)


@pytest.fixture(scope="module")
def act_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("act")
    inputs = torch.arange(4 * HIDDEN, dtype=torch.float32).reshape(4, HIDDEN) / 128
    for layer in range(NUM_LAYERS):
        qname = f"model.layers.{layer}.mlp.experts"
        torch.save({"name": qname, "inputs": inputs}, directory / (qname.replace(".", "__") + ".pt"))
    return directory


def _fixture(act_dir, monkeypatch, *, alias):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        layers = nn.ModuleList()
        for _ in range(NUM_LAYERS):
            gate = nn.Linear(HIDDEN, NUM_EXPERTS, bias=False)
            gate.top_k = 1
            attention = nn.ModuleDict({
                name: nn.Linear(HIDDEN, HIDDEN, bias=False)
                for name in ("q_proj", "k_proj", "v_proj", "o_proj")
            })
            layers.append(nn.ModuleDict({
                "self_attn": attention,
                "mlp": nn.ModuleDict({"gate": gate, "experts": _Experts()}),
            }))
        model = nn.ModuleDict({"model": nn.ModuleDict({"layers": layers})}).eval()
    profile = _RecipeAliasProfile() if alias else DefaultProfile()
    live_names = [
        f"model.layers.{layer}.mlp.experts.{projection}"
        for layer in range(NUM_LAYERS)
        for projection in ("gate_up_proj", "down_proj")
    ]
    assignment = {
        profile.live_to_recipe_name(name): "FP8_E4M3" for name in live_names
    }
    rendered = []

    def render(weight, fmt, *, qname, **kwargs):
        rendered.append(qname.rsplit(".e", 1)[0])
        return weight.clone()

    monkeypatch.setattr(pwc, "render_production_weight", render)

    def build(include_qnames, layer_range=None):
        return run_streaming_render(
            model,
            layers_prefix="model.layers.",
            num_layers=NUM_LAYERS,
            render_assignment=assignment,
            act_index=ActivationIndex(act_dir, []),
            formats=("FP8_E4M3",),
            levers={"gptq": False},
            cache_dir_path=None,
            profile=profile,
            skip_tokens=(),
            device=torch.device("cpu"),
            include_qnames=include_qnames,
            layer_range=layer_range,
            progress=False,
        )

    return profile, live_names, rendered, build


@pytest.mark.parametrize("alias", [False, True])
def test_disjoint_include_lists_render_disjoint_packed_scopes(
    act_dir, monkeypatch, alias,
):
    profile, live_names, rendered, build = _fixture(act_dir, monkeypatch, alias=alias)
    observed = []
    for layer in range(NUM_LAYERS):
        selected = {name for name in live_names if f".layers.{layer}." in name}
        cache = build([profile.live_to_recipe_name(name) for name in sorted(selected)])
        assert set(cache.weights) == {(name, "FP8_E4M3") for name in selected}
        assert set(rendered) == selected
        assert cache.metadata["requested_entries"] == len(selected)
        observed.append(set(cache.weights))
        rendered.clear()
    assert observed[0].isdisjoint(observed[1])
    assert set.union(*observed) == {(name, "FP8_E4M3") for name in live_names}


@pytest.mark.parametrize("alias", [False, True])
def test_include_list_can_select_one_packed_projection(act_dir, monkeypatch, alias):
    profile, live_names, rendered, build = _fixture(act_dir, monkeypatch, alias=alias)
    selected = live_names[0]
    cache = build([profile.live_to_recipe_name(selected)])
    assert set(cache.weights) == {(selected, "FP8_E4M3")}
    assert set(rendered) == {selected}
    assert cache.metadata["requested_entries"] == 1


@pytest.mark.parametrize("include_qnames", [[], ["model.layers.0.self_attn.o_proj"]])
def test_include_without_packed_entries_does_not_render_packed_assignments(
    act_dir, monkeypatch, include_qnames,
):
    _profile, _live_names, rendered, build = _fixture(act_dir, monkeypatch, alias=False)
    cache = build(include_qnames)
    assert not cache.weights
    assert not rendered
    assert cache.metadata["requested_entries"] == 0


def test_absent_include_list_preserves_complete_packed_assignment(act_dir, monkeypatch):
    _profile, live_names, rendered, build = _fixture(act_dir, monkeypatch, alias=False)
    cache = build(None)
    assert set(cache.weights) == {(name, "FP8_E4M3") for name in live_names}
    assert set(rendered) == set(live_names)
    assert cache.metadata["requested_entries"] == len(live_names)


@pytest.mark.parametrize("alias", [False, True])
def test_layer_ranges_match_single_render(act_dir, monkeypatch, alias):
    _profile, _names, rendered, build = _fixture(act_dir, monkeypatch, alias=alias)
    expected = build(None)
    rendered.clear()
    units = [build(None, (layer, layer + 1)) for layer in (1, 0)]
    assert set(units[0].weights).isdisjoint(units[1].weights)
    assert set().union(*(cache.weights for cache in units)) == set(expected.weights)
    for cache in units:
        assert cache.metadata["requested_entries"] == len(cache)
        for key in cache.weights:
            assert torch.equal(cache.get(*key), expected.get(*key))
            assert cache.activation_max_abs[key[0]] == expected.activation_max_abs[key[0]]


@pytest.mark.parametrize("bounds", [(-1, 1), (1, 1), (0, 3)])
def test_render_refuses_invalid_layer_range(act_dir, monkeypatch, bounds):
    _profile, _names, rendered, build = _fixture(act_dir, monkeypatch, alias=False)
    with pytest.raises(ValueError, match="invalid layer range"):
        build(None, bounds)
    assert not rendered
