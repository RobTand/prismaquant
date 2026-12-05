"""Check that native export and KL use the same source owners."""
import json
from unittest.mock import patch

import pytest
import torch

from prismaquant import export_native_compressed as enc
from native_export_fixtures import lfm_source, untied_gemma4_source


def test_sparse_lfm_recipe_requires_final_norm(tmp_path, lfm_source):
    from safetensors.torch import save_file

    src, tensors = lfm_source
    del tensors["model.embedding_norm.weight"]
    save_file(tensors, src / "model.safetensors")
    recipe, out = tmp_path / "recipe", tmp_path / "out"
    recipe.write_text('{"model.layers.0.self_attn.out_proj":"FP8_E4M3"}')
    with pytest.raises(ValueError, match=r"missing source slots.*model\.embedding_norm\.weight"):
        enc.main(["--model", str(src), "--layer-config", str(recipe), "--output", str(out)])
    assert not out.exists()


@pytest.mark.parametrize("stamp_suffix", ["", ".weight"])
def test_native_budget_binds_producer_spelling(tmp_path, lfm_source, stamp_suffix):
    from prismaquant.footprint import whole_artifact_budget_stamp
    from safetensors.torch import load_file

    src, _ = lfm_source
    owner = "model.layers.0.self_attn.out_proj"
    key = owner + ".weight"
    recipe, out = tmp_path / "recipe", tmp_path / "out"
    recipe.write_text(json.dumps({
        "schema": "prismaquant.allocator.pareto_assignment.v2",
        "assignment": {key: "FP8_E4M3"},
        "whole_artifact_budget": whole_artifact_budget_stamp(
            budget_bytes=2_000_000, selection_tensor_payload_bytes=16_384,
            selection_non_tensor_reserve_bytes=500_000,
            selection_assignment={owner + stamp_suffix: "FP8_E4M3"},
        ),
    }))
    argv = ["--model", str(src), "--layer-config", str(recipe), "--output", str(out)]
    if stamp_suffix:
        enc.main(argv)
        assert load_file(out / "model.safetensors")[key].dtype == torch.float8_e4m3fn
    else:
        with pytest.raises(ValueError, match="budget was priced for assignment"):
            enc.main(argv)
        assert not out.exists()


@pytest.mark.parametrize("policy", ["default", "lift", "ignore"])
def test_lfm_export_and_strict_kl_share_pin_policy(tmp_path, lfm_source, monkeypatch, policy):
    import pickle

    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from prismaquant import validate_assignments_kl as kl
    from prismaquant.fixed_head import remaining_profile_pins
    from prismaquant.model_profiles import detect_profile
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant.streamed_model_identity import build_source_model_binding

    src, source = lfm_source
    fmt, body = "FP8_E4M3", "model.layers.0.self_attn.out_proj"
    fixed, toggle = (f"model.layers.1.conv.{leaf}" for leaf in ("in_proj", "out_proj"))
    lift = policy != "default"
    allow = "conv.out_proj" if lift else ""
    pins = remaining_profile_pins(detect_profile(str(src)), allow_pinned=allow)
    if policy == "ignore":
        pins = (*pins, body + ".weight")
    embedding = source["model.embed_tokens.weight"].float() + 0.000123456
    source["model.embed_tokens.weight"] = embedding
    save_file(source, src / "model.safetensors")
    recipe, out, probe, cache_path, receipt = (tmp_path / name for name in ("recipe", "out", "probe", "cache", "kl"))
    recipe.write_text(json.dumps(dict.fromkeys((body, fixed, toggle), fmt)))
    enc.main(["--model", str(src), "--layer-config", str(recipe), "--output", str(out), "--ignore", *pins])
    written = load_file(out / "model.safetensors")
    selected = {"default": (body,), "lift": (body, toggle), "ignore": (toggle,)}[policy]
    weights = {(name + ".weight", fmt): (written[name + ".weight"].float() * written[name + ".weight_scale"]).bfloat16()
               for name in selected}
    cache = ProductionWeightCache(weights=weights, levers={}, metadata={
        "source_binding": build_source_model_binding(src, dtype=torch.bfloat16)})
    cache_path.write_bytes(pickle.dumps(cache))
    probe.write_bytes(pickle.dumps({"stats": {name: {"n_params": 16384, "in_features": 128, "out_features": 128}
                                              for name in selected}}))
    actual_loader = AutoModelForCausalLM.from_pretrained
    loaded = []

    def load_model(*args, **kwargs):
        model, loading = actual_loader(*args, **kwargs)
        loaded.append(model)
        return model, loading

    monkeypatch.setenv("PRISMAQUANT_STRICT_PRODUCTION_CACHE", "1")
    monkeypatch.setattr(kl, "require_cuda_hot_path", lambda *_: torch.device("cpu"))
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load_model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(kl.calibration_data, "load_validation_calibration",
                        lambda *_: kl.calibration_data.CalibrationDraw((torch.tensor([[1, 2, 3]]),)))
    ignore = ["--ignore", *pins] if policy == "ignore" else []
    assert kl.main(["--model", str(src), "--probe", str(probe), "--base-assignment", str(recipe),
                    "--assignment", str(recipe), "--allow-pinned", allow, "--output", str(receipt),
                    *ignore,
                    "--production-weight-cache", str(cache_path), "--source-prefetch", "off",
                    "--production-cache-prefetch", "off", "--work-dir", str(tmp_path / "work")]) == 0
    row, = json.loads(receipt.read_text())["results"]
    assert row["profile_pins"] == sorted(pins)
    assert row["bpp_quantizable_params"] == 16384 * len(selected)
    assert row["production_cache_diagnostics"]["cache_hit_count"] == len(selected)
    torch.testing.assert_close(loaded[0].get_output_embeddings().weight, embedding, rtol=0, atol=0)
    if policy == "ignore":
        torch.testing.assert_close(loaded[0].get_submodule(body).weight, written[body + ".weight"], rtol=0, atol=0)
    for name in selected:
        replay = loaded[0].get_submodule(name).weight
        torch.testing.assert_close(replay, weights[name + ".weight", fmt].to(replay.dtype), rtol=0, atol=0)
    for name in (fixed,) if lift else (fixed, toggle):
        module = loaded[0].get_submodule(name)
        original = source[name + ".weight"]
        torch.testing.assert_close(module.weight, original, rtol=0, atol=0)
        x = torch.arange(128, dtype=torch.bfloat16).view(1, -1) / 128
        torch.testing.assert_close(module(x), torch.nn.functional.linear(x.float(), original).bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("untied_gemma4_source", [128], indirect=True)
def test_gemma_probe_resolves_checkpoint_alias(tmp_path, untied_gemma4_source, monkeypatch):
    from transformers import AutoTokenizer

    from prismaquant import validate_assignments_kl as kl

    src, _ = untied_gemma4_source("lm_head")
    recipe = tmp_path / "recipe"
    body = "model.layers.0.self_attn.o_proj"
    owner = "model.per_layer_model_projection"
    disk = "model.language_model.per_layer_model_projection"
    recipe.write_text(json.dumps(dict.fromkeys((body, disk), "FP8_E4M3")))
    stats = {key: {"n_params": 4096, "in_features": 32, "out_features": 128}
             for key in (body, owner)}
    monkeypatch.setattr(kl, "require_cuda_hot_path", lambda *_: torch.device("cpu"))
    monkeypatch.setattr(kl, "_load_probe_stats", lambda *args, **kwargs: stats)
    argv = ["--model", str(src), "--probe", str(tmp_path / "probe"), "--base-assignment", str(recipe),
            "--assignment", str(recipe), "--output", str(tmp_path / "receipt"), "--work-dir", str(tmp_path / "work")]
    with patch.object(AutoTokenizer, "from_pretrained", side_effect=StopIteration("probe stats admitted")):
        with pytest.raises(StopIteration, match="probe stats admitted"):
            kl.main(argv)
        stats[disk + ".weight"] = stats[owner]
        with pytest.raises(ValueError, match="probe stats: ambiguous aliases"):
            kl.main(argv)


@pytest.mark.parametrize("head", [{}, {"lm_head": "BF16"}])
def test_untied_gemma_export_requires_head(tmp_path, untied_gemma4_source, head):
    src, _ = untied_gemma4_source()
    recipe = tmp_path / "recipe"
    recipe.write_text(json.dumps({"model.layers.0.self_attn.o_proj": "FP8_E4M3", **head}))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"missing source slots.*lm_head\.weight"):
        enc.main(["--model", str(src), "--layer-config", str(recipe), "--output", str(out)])
    assert not out.exists()


def test_untied_export_requires_input_embedding(tmp_path, untied_gemma4_source):
    from safetensors.torch import load_file, save_file

    src, _ = untied_gemma4_source("lm_head")
    shard = src / "model.safetensors"
    tensors = load_file(shard)
    del tensors["model.language_model.embed_tokens.weight"]
    save_file(tensors, shard)
    recipe = tmp_path / "recipe"
    recipe.write_text('{"lm_head": "BF16"}')
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"missing source slots.*embed_tokens\.weight"):
        enc.main(["--model", str(src), "--layer-config", str(recipe), "--output", str(out)])
    assert not out.exists()


def test_gemma_teacher_refuses_missing_text_weight(tmp_path, untied_gemma4_source, monkeypatch):
    import pickle

    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer

    from prismaquant import validate_assignments_kl as kl

    src, _ = untied_gemma4_source("lm_head")
    shard = src / "model.safetensors"
    tensors = load_file(shard)
    name = "model.layers.0.self_attn.o_proj"
    missing = "model.language_model.layers.0.mlp.down_proj.weight"
    del tensors[missing]
    save_file(tensors, shard)
    recipe, probe, out = (tmp_path / filename for filename in ("recipe", "probe", "kl"))
    recipe.write_text(json.dumps({name: "BF16"}))
    probe.write_bytes(pickle.dumps({"stats": {name: {"n_params": 1024}}}))
    monkeypatch.setattr(kl, "require_cuda_hot_path", lambda *_: torch.device("cpu"))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: object())
    monkeypatch.setattr(kl.calibration_data, "load_validation_calibration",
                        lambda *_: kl.calibration_data.CalibrationDraw((torch.tensor([[1, 2, 3]]),)))
    with pytest.raises(ValueError, match=r"KL teacher .*model\.layers\.0\.mlp\.down_proj\.weight"):
        kl.main(["--model", str(src), "--probe", str(probe), "--base-assignment", str(recipe),
                 "--assignment", str(recipe), "--output", str(out), "--source-prefetch", "off",
                 "--work-dir", str(tmp_path / "work")])
    assert not out.exists()
