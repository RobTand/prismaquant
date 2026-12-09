"""Declared Gemma visual namespaces must reach the real allocator policy."""
import json

import pytest
import torch
from safetensors.torch import save_file

from prismaquant import allocator
from prismaquant.layer_config import load_assignment
from prismaquant.model_profiles.registry import detect_profile
from test_visual_shard_coverage import CASES, _config
import copy
import pickle
import sys
from types import MappingProxyType, SimpleNamespace

VISION = "model.vision_tower.vision_model.encoder.layers.0.attn.qkv"
PROJECTOR = "model.embed_vision.projection"


def _gemma_inputs(tmp_path, monkeypatch):
    # Reuse the existing measured-row/contract control and change only the
    # declared profile/visual names. No measured production inputs are invented.
    output, probe = _inputs(tmp_path, monkeypatch, vision=VISION, merger=PROJECTOR)
    (tmp_path / "model/config.json").write_text(json.dumps({
        "model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"],
        "vision_config": {"num_hidden_layers": 1}}))
    return output, probe


def test_gemma_uniform_control_excludes_visual_rows_from_decision_accounting(tmp_path, monkeypatch):
    output, _ = _gemma_inputs(tmp_path, monkeypatch)
    allocator.main()
    assignment = load_assignment(output)
    assert assignment[VISION] == assignment[PROJECTOR] == "BF16"
    attribution = json.loads((tmp_path / "attribution.json").read_text())
    assert attribution["n_body_linears"] == 3


@pytest.mark.parametrize("case", CASES, ids=[case[0] for case in CASES])
def test_visual_classifier_uses_declared_roots_and_existing_model_alias(tmp_path, case):
    model_type, architecture, block_prefix, extras = case
    profile = detect_profile(_config(tmp_path, model_type, architecture))
    for name in (f"{block_prefix}.0.attn.qkv", *extras):
        assert allocator._is_visual_linear(name, profile)
        assert allocator._is_visual_linear(name.removeprefix("model."), profile)
    for name in ("model.layers.0.mlp.up_proj", "model.audio_tower.projection",
                 "model.embed_audio.projection", "model.visual_extra.projection",
                 "model.vision_tower_extra.projection", "vis_attn_qkv", "merger_fc1"):
        # vis_*/merger_* are role tags, not declared module namespaces.
        assert not allocator._is_visual_linear(name, profile)


@pytest.mark.parametrize("indexed", [False, True])
def test_gemma_source_header_census_covers_both_roots_and_exact_shapes(tmp_path, indexed):
    profile = detect_profile(_config(tmp_path, "gemma4", "Gemma4ForConditionalGeneration"))
    tensors = {
        VISION + ".weight": torch.zeros((12, 4), dtype=torch.bfloat16),
        PROJECTOR + ".weight": torch.zeros((6, 4), dtype=torch.bfloat16),
        "model.vision_tower.vision_model.pos_embed.weight": torch.zeros((8, 4)),
        "model.vision_tower.vision_model.norm.weight": torch.zeros((4,)),
        "model.vision_tower.vision_model.patch_conv.weight": torch.zeros((4, 3, 2, 2)),
        "model.embed_audio.projection.weight": torch.zeros((6, 4)),
        "model.layers.0.mlp.up_proj.weight": torch.zeros((6, 4)),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    if indexed:
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {name: "model.safetensors" for name in tensors}}))
    stats = allocator.discover_visual_linear_stats_from_source(str(tmp_path), strict=True,
                                                               profile=profile)
    assert set(stats) == {VISION, PROJECTOR}
    assert (stats[VISION]["out_features"], stats[VISION]["in_features"]) == (12, 4)
    assert stats[PROJECTOR]["n_params"] == 24
    assert allocator.discover_visual_linears_from_source(str(tmp_path), profile=profile) == sorted(stats)


def test_visual_census_refuses_a_missing_indexed_shard_without_changes(tmp_path):
    profile = detect_profile(_config(tmp_path, "gemma4", "Gemma4ForConditionalGeneration"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {VISION + ".weight": "missing.safetensors"}}))
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    assert not (tmp_path / "missing.safetensors").exists()
    with pytest.raises(RuntimeError) as exc:
        allocator.discover_visual_linear_stats_from_source(str(tmp_path), strict=True, profile=profile)
    assert str(exc.value) == "exact visual source discovery was incomplete: missing indexed shard 'missing.safetensors' for ['model.vision_tower.vision_model.encoder.layers.0.attn.qkv.weight']"
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


# --- moved from test_visual_allocator_units_1936.py -----------------------------------------
# Visual/merger rows in the probe take the uniform --visual-format (#1936).
#
# Synthetic CPU candidate/contract evidence only; no production vision serving
# qualification is inferred.

QWEN_VISION = 'model.visual.blocks.0.attn.qkv'
QWEN_MERGER = 'model.visual.merger.mlp.0'
SYNTHETIC_BODY = {
    'model.layers.0.self_attn.o_proj': dict(router_path=None, expert_id=None),
    'model.layers.0.mlp.experts.0.down_proj': dict(router_path='model.layers.0.mlp.gate',
                                                   expert_id='0'),
    'model.layers.0.mlp.shared_expert.down_proj': dict(router_path=None, expert_id=None),
}
SYNTHETIC_FORMATS = ('NVFP4', 'FP8_DYNAMIC')


def _row(**extra):
    return dict(n_params=64 * 64, in_features=64, out_features=64, **extra)


def _cost(nvfp4, fp8):
    return {'NVFP4': {'predicted_dloss': nvfp4, 'weight_mse': nvfp4 / 2},
            'FP8_DYNAMIC': {'predicted_dloss': fp8, 'weight_mse': fp8 / 2}}


def _inputs(tmp_path, monkeypatch, *, vision=QWEN_VISION, merger=QWEN_MERGER):
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text(json.dumps({
        'model_type': 'qwen3_moe', 'architectures': ['Qwen3MoeForCausalLM']}))
    probe = {'stats': {name: _row(**row) for name, row in SYNTHETIC_BODY.items()},
             'meta': {'model': str(model)}}
    costs = {name: _cost(4e-4, 1e-5) for name in SYNTHETIC_BODY}
    for name, role in ((vision, 'vis_attn_qkv'), (merger, 'merger_fc1')):
        probe['stats'][name] = _row(router_path=None, expert_id=None, type=role)
        # Nonzero AURA prices that disagree per row: an allocation would split
        # the two visual rows, so a uniform result comes from --visual-format.
        costs[name] = _cost(1e-5, 4e-4) if name == vision else _cost(8e-4, 2e-5)
    probe_path = tmp_path / 'probe.pkl'
    cost_path = tmp_path / 'cost.pkl'
    probe_path.write_bytes(pickle.dumps(probe))
    cost_path.write_bytes(pickle.dumps({'costs': costs, 'formats': list(SYNTHETIC_FORMATS),
                                        'provenance': {'cost_mode': 'aura'}}))
    # Source-header census is synthetic too: exercise the late
    # uniform-restamping path without real weights.
    source_stats = {name: {**probe['stats'][name], 'source_dtype': 'bf16'}
                    for name in (vision, merger)}
    monkeypatch.setattr(allocator, 'discover_visual_linear_stats_from_source',
                        lambda _model, **_kwargs: copy.deepcopy(source_stats))
    monkeypatch.setattr(sys, 'argv', [
        'allocator', '--probe', str(probe_path), '--costs', str(cost_path),
        '--formats', ','.join(SYNTHETIC_FORMATS), '--target-bits', '16', '--pareto-targets', '16',
        '--bit-precision', '0.1', '--layer-config', str(tmp_path / 'layer.json'),
        '--pareto-csv', str(tmp_path / 'pareto.csv'),
        '--no-fused-aggregation', '--no-packed-aggregation', '--visual-format', 'BF16',
        '--bit-attribution-json', str(tmp_path / 'attribution.json'),
        '--bit-attribution-csv', str(tmp_path / 'attribution.csv'),
    ])
    return tmp_path / 'layer.json', probe


def test_explicit_uniform_mode_preserves_the_source_precision_control(tmp_path, monkeypatch):
    output, _ = _inputs(tmp_path, monkeypatch)
    allocator.main()
    assignment = load_assignment(output)
    assert assignment[QWEN_VISION] == assignment[QWEN_MERGER] == 'BF16'
    attribution = json.loads((tmp_path / 'attribution.json').read_text())
    assert attribution['n_body_linears'] == 3


# --- moved from test_vision_alloc_failclosed_1921.py ----------------------------------------
# Check allocator main with synthetic probe rows and real BF16 headers (#1921, #2809).

FAILCLOSED_BODY = (
    "model.layers.0.self_attn.o_proj",
    "model.layers.0.mlp.experts.0.down_proj",
    "model.layers.0.mlp.shared_expert.down_proj",
)
FAILCLOSED_FORMATS = ("NVFP4", "FP8_DYNAMIC")
FAILCLOSED_CASES = (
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
    for kind, architecture, visuals, config in FAILCLOSED_CASES:
        model = tmp_path_factory.mktemp(kind)
        (model / "config.json").write_text(json.dumps(
            dict(config, model_type=kind, architectures=[architecture])))
        tensors = {name + ".weight": torch.zeros((64, 64), dtype=torch.bfloat16, device="cpu")
                   for name in (*FAILCLOSED_BODY, *visuals)}
        assert all(weight.dtype == torch.bfloat16 for weight in tensors.values())
        source = model / "model.safetensors"
        save_file(tensors, str(source))
        # Gemma uses the index. Qwen discovers the single shard.
        if kind == "gemma4":
            (model / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": dict.fromkeys(tensors, source.name)}))
        checkpoints[kind] = str(model), visuals
    return MappingProxyType(checkpoints)


@pytest.fixture(params=[case[0] for case in FAILCLOSED_CASES])
def synthetic_cpu_inputs(tmp_path, monkeypatch, request, source_checkpoints):
    model, visuals = source_checkpoints[request.param]
    vision, merger = visuals
    stats = {name: dict(n_params=64 * 64, in_features=64, out_features=64,
                        router_path=None, expert_id=None) for name in (*FAILCLOSED_BODY, *visuals)}
    stats[FAILCLOSED_BODY[1]].update(router_path="model.layers.0.mlp.gate", expert_id="0")
    stats[vision]["type"], stats[merger]["type"] = "vis_attn_qkv", "merger_fc1"
    probe = {"stats": stats, "meta": {"model": model}}
    prices = dict.fromkeys(FAILCLOSED_BODY, (4e-4, 1e-5)) | {vision: (1e-5, 4e-4), merger: (8e-4, 2e-5)}
    cost = {"costs": {
        name: {fmt: dict(predicted_dloss=loss, weight_mse=loss / 2)
               for fmt, loss in zip(FAILCLOSED_FORMATS, losses)}
        for name, losses in prices.items()
    }, "formats": list(FAILCLOSED_FORMATS), "provenance": {"cost_mode": "aura"}}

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
        "--formats", ",".join(FAILCLOSED_FORMATS), "--target-bits", bits, "--pareto-targets", bits,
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
