"""Check that native export and KL use the same source owners."""
import json
from unittest.mock import patch

import pytest
import torch

from prismaquant import export_native_compressed as enc
from native_export_fixtures import lfm_source, untied_gemma4_source


@pytest.mark.parametrize("lift", [False, True])
def test_lfm_export_and_strict_kl_share_pin_policy(tmp_path, lfm_source, monkeypatch, lift):
    import pickle

    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from prismaquant import validate_assignments_kl as kl
    from prismaquant.fixed_head import remaining_profile_pins
    from prismaquant.model_profiles import detect_profile
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant.streamed_model_identity import build_source_model_binding

    src, source = lfm_source
    fmt, body = "FP8_E4M3", "model.layers.0.self_attn.out_proj"
    fixed, toggle = (f"model.layers.1.conv.{leaf}" for leaf in ("in_proj", "out_proj"))
    allow = "conv.out_proj" if lift else ""
    pins = remaining_profile_pins(detect_profile(str(src)), allow_pinned=allow)
    recipe, out, probe, cache_path, receipt = (tmp_path / name for name in ("recipe", "out", "probe", "cache", "kl"))
    recipe.write_text(json.dumps(dict.fromkeys((body, fixed, toggle), fmt)))
    enc.main(["--model", str(src), "--layer-config", str(recipe), "--output", str(out), "--ignore", *pins])
    written = load_file(out / "model.safetensors")
    selected = (body, toggle) if lift else (body,)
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
        loaded.append(actual_loader(*args, **kwargs))
        return loaded[-1]

    monkeypatch.setenv("PRISMAQUANT_STRICT_PRODUCTION_CACHE", "1")
    monkeypatch.setattr(kl, "require_cuda_hot_path", lambda *_: torch.device("cpu"))
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load_model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(kl.calibration_data, "load_validation_calibration",
                        lambda *_: kl.calibration_data.CalibrationDraw((torch.tensor([[1, 2, 3]]),)))
    assert kl.main(["--model", str(src), "--probe", str(probe), "--base-assignment", str(recipe),
                    "--assignment", str(recipe), "--allow-pinned", allow, "--output", str(receipt),
                    "--production-weight-cache", str(cache_path), "--source-prefetch", "off",
                    "--production-cache-prefetch", "off", "--work-dir", str(tmp_path / "work")]) == 0
    row, = json.loads(receipt.read_text())["results"]
    assert row["profile_pins"] == sorted(pins)
    assert row["bpp_quantizable_params"] == 16384 * len(selected)
    assert row["production_cache_diagnostics"]["cache_hit_count"] == len(selected)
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
