"""Check allocator main with synthetic probe rows and real BF16 headers (#1921, #2809)."""
from __future__ import annotations

import json
import pickle
from types import MappingProxyType, SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from prismaquant import allocator
from prismaquant.layer_config import load_assignment
from prismaquant.model_profiles.registry import detect_profile


BODY = (
    "model.layers.0.self_attn.o_proj",
    "model.layers.0.mlp.experts.0.down_proj",
    "model.layers.0.mlp.shared_expert.down_proj",
)
FORMATS = ("NVFP4", "FP8_DYNAMIC")
CASES = (
    ("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration",
     ("model.visual.blocks.0.attn.qkv", "model.visual.merger.mlp.0"),
     {"num_hidden_layers": 2, "vision_config": {"depth": 6, "num_hidden_layers": 6}}),
    ("gemma4", "Gemma4ForConditionalGeneration",
     ("model.vision_tower.vision_model.encoder.layers.0.attn.qkv",
      "model.embed_vision.projection"), {"vision_config": {"num_hidden_layers": 1}}),
)


@pytest.fixture(scope="module")
def source_checkpoints(tmp_path_factory):
    checkpoints = {}
    for kind, architecture, visuals, config in CASES:
        model = tmp_path_factory.mktemp(kind)
        (model / "config.json").write_text(json.dumps(
            dict(config, model_type=kind, architectures=[architecture])))
        tensors = {name + ".weight": torch.zeros((64, 64), dtype=torch.bfloat16, device="cpu")
                   for name in (*BODY, *visuals)}
        assert all(weight.dtype == torch.bfloat16 for weight in tensors.values())
        source = model / "model.safetensors"
        save_file(tensors, str(source))
        # Gemma uses the index. Qwen discovers the single shard.
        if kind == "gemma4":
            (model / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": dict.fromkeys(tensors, source.name)}))
        checkpoints[kind] = str(model), visuals
    return MappingProxyType(checkpoints)


@pytest.fixture(params=[case[0] for case in CASES])
def synthetic_cpu_inputs(tmp_path, monkeypatch, request, source_checkpoints):
    model, visuals = source_checkpoints[request.param]
    vision, merger = visuals
    stats = {name: dict(n_params=64 * 64, in_features=64, out_features=64,
                        router_path=None, expert_id=None) for name in (*BODY, *visuals)}
    stats[BODY[1]].update(router_path="model.layers.0.mlp.gate", expert_id="0")
    stats[vision]["type"], stats[merger]["type"] = "vis_attn_qkv", "merger_fc1"
    probe = {"stats": stats, "meta": {"model": model}}
    prices = dict.fromkeys(BODY, (4e-4, 1e-5)) | {vision: (1e-5, 4e-4), merger: (8e-4, 2e-5)}
    cost = {"costs": {
        name: {fmt: dict(predicted_dloss=loss, weight_mse=loss / 2)
               for fmt, loss in zip(FORMATS, losses)}
        for name, losses in prices.items()
    }, "formats": list(FORMATS), "provenance": {"cost_mode": "aura"}}

    profile = detect_profile(model)
    roots = profile.visual_root_prefixes()
    assert roots, "this integration fixture must exercise declared profile roots"
    assert all(any(name.startswith(root + ".") for root in roots)
               for name in visuals)
    # The dtype stub includes both visual units. The visual census reads real headers.
    names = tuple(stats)
    monkeypatch.setattr(allocator, "_scan_source_dtype_manifest",
                        lambda _model, _profile=None: dict.fromkeys(names, "bf16"))
    source_stats = allocator.discover_visual_linear_stats_from_source(
        model, strict=True, profile=profile)
    assert set(source_stats) == {vision, merger}
    for name in visuals:
        for field in ("n_params", "in_features", "out_features"):
            assert source_stats[name][field] == stats[name][field]

    return SimpleNamespace(root=tmp_path, output=tmp_path / "layer.json", probe=probe,
                           cost=cost, visuals=visuals, attribution=tmp_path / "attribution.json")


def _allocate(case, probe, *, visual_format="BF16", bits="16"):
    probe_path, cost_path = case.root / "probe.pkl", case.root / "cost.pkl"
    probe_path.write_bytes(pickle.dumps(probe))
    cost_path.write_bytes(pickle.dumps(case.cost))
    allocator.main([
        "--probe", str(probe_path), "--costs", str(cost_path),
        "--formats", ",".join(FORMATS), "--target-bits", bits, "--pareto-targets", bits,
        "--bit-precision", "0.1", "--layer-config", str(case.output),
        "--pareto-csv", str(case.root / "pareto.csv"),
        "--no-fused-aggregation", "--no-packed-aggregation", "--visual-format", visual_format,
        "--bit-attribution-json", str(case.attribution),
        "--bit-attribution-csv", str(case.root / "attribution.csv"),
    ])
    return load_assignment(case.output)


@pytest.mark.parametrize("control", ["explicit_uniform", "text_only_source_census"])
def test_synthetic_cpu_main_retains_explicit_uniform_and_text_only_controls(
        synthetic_cpu_inputs, control):
    case = synthetic_cpu_inputs
    stats = dict(case.probe["stats"])
    if control == "explicit_uniform":
        # An incomplete visual cost population still takes the uniform format.
        del case.cost["costs"][case.visuals[1]]
    else:
        # No visual probe OR cost rows: real source headers must supply both
        # roots' fixed entries, including Gemma's separate embed_vision root.
        for name in case.visuals:
            del stats[name]
            del case.cost["costs"][name]
    assignment = _allocate(case, dict(case.probe, stats=stats))
    assert all(assignment[name] == "BF16" for name in case.visuals)
    assert set(assignment) == set(case.probe["stats"])
    attribution = json.loads(case.attribution.read_text())
    body = {name: entry for name, entry in case.probe["stats"].items()
            if name not in case.visuals}
    assert attribution["n_body_linears"] == len(body)
    assert attribution["body_quantizable_params"] == sum(
        entry["n_params"] for entry in body.values())


@pytest.mark.parametrize("visual_format", ["BF16", "NVFP4"])
def test_body_plan_is_the_same_with_and_without_vision(
        synthetic_cpu_inputs, visual_format):
    # PQ #2575 criterion 6: visual rows stay outside the body DP. A binding
    # target gives the body a format mix, so a visual row in the DP moves it.
    # The second run has no visual probe or cost rows; the source census still
    # fixes both visual Linears at the uniform format.
    case = synthetic_cpu_inputs
    with_vision = _allocate(case, case.probe, visual_format=visual_format, bits="6")
    stats = dict(case.probe["stats"])
    for name in case.visuals:
        del stats[name]
        del case.cost["costs"][name]
    without_vision = _allocate(case, dict(case.probe, stats=stats),
                               visual_format=visual_format, bits="6")
    body = set(case.probe["stats"]) - set(case.visuals)
    assert {name: with_vision[name] for name in body} == {
        name: without_vision[name] for name in body}
    assert len({with_vision[name] for name in body}) > 1
    assert all(with_vision[name] == visual_format for name in case.visuals)
