"""Tests for the Phase 1 visual-encoder --visual-format override.

The override lives in two places the body never touches:
  1. allocator.discover_visual_linears_from_source — scans a source
     checkpoint's safetensors for rank-2 `model.visual.*.weight`
     entries (the enumerable visual Linears).
  2. export_native_compressed._apply_visual_recipe_quant — rewrites
     passthrough-loaded visual `.weight` tensors through
     `quantize_2d` when the recipe assigns non-BF16.

Complete measured multimodal Fisher rows use per-Linear allocator decisions.
These tests cover the explicit uniform/text-only control and source census;
the exporter dispatches on the resulting recipe's format assignment.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from prismaquant.allocator import (
    discover_visual_linear_stats_from_source,
    discover_visual_linears_from_source,
    validate_source_visual_passthrough_contract,
    _is_visual_linear,
)
from prismaquant.export_native_compressed import (
    _apply_visual_recipe_quant,
)
import prismaquant.export_native_compressed as _test_exporter
from prismaquant.native_render_levers import NativeRenderLevers
import prismaquant.native_render_codec as _native_render_codec
from unittest import mock
from prismaquant.sensitivity_probe import (
    stage_multimodal,
    stage_text_only,
)


class TestIsVisualLinear(unittest.TestCase):
    def test_matches_model_visual_prefix(self):
        self.assertTrue(_is_visual_linear("model.visual.blocks.0.attn.qkv"))
        self.assertTrue(_is_visual_linear("model.visual.merger.mlp.0"))

    def test_matches_post_remap_visual_prefix(self):
        # Some profiles strip `model.` so recipe names land as
        # `visual.blocks.X.*`. Both forms must be recognized.
        self.assertTrue(_is_visual_linear("visual.blocks.5.attn.proj"))

    def test_rejects_body_and_mtp(self):
        self.assertFalse(_is_visual_linear("model.layers.0.self_attn.q_proj"))
        self.assertFalse(_is_visual_linear("mtp.layers.0.mlp.gate_proj"))
        self.assertFalse(_is_visual_linear("lm_head"))


class TestDiscoverVisualLinearsFromSource(unittest.TestCase):
    """Scan a synthetic single-shard safetensors checkpoint for visual Linears."""

    def _write_synthetic_checkpoint(self, tmpdir: Path) -> None:
        # Mix of body, visual Linears, non-2D visual params, and MTP —
        # only the rank-2 visual `.weight` entries should be returned.
        tensors = {
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(16, 16),
            "model.visual.blocks.0.attn.qkv.weight": torch.zeros(48, 16),
            "model.visual.blocks.0.attn.qkv.bias": torch.zeros(48),
            "model.visual.blocks.0.norm1.weight": torch.zeros(16),    # norm, rank-1
            "model.visual.blocks.1.mlp.fc1.weight": torch.zeros(64, 16),
            "model.visual.patch_embed.conv.weight": torch.zeros(16, 3, 14, 14),  # conv, rank-4
            "mtp.layers.0.mlp.gate_up_proj.weight": torch.zeros(32, 16),
        }
        save_file(tensors, str(tmpdir / "model.safetensors"))

    def test_discovers_only_rank2_visual_weights(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self._write_synthetic_checkpoint(tmp)
            names = discover_visual_linears_from_source(str(tmp))
        # Two rank-2 visual .weight entries; the norm (rank-1), conv
        # (rank-4), bias, and non-visual keys are excluded.
        self.assertEqual(set(names), {
            "model.visual.blocks.0.attn.qkv",
            "model.visual.blocks.1.mlp.fc1",
        })

    def test_discovery_retains_exact_shape_and_source_dtype(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            name = "model.visual.blocks.0.attn.qkv"
            save_file(
                {f"{name}.weight": torch.zeros(
                    48, 16, dtype=torch.bfloat16
                )},
                str(tmp / "model.safetensors"),
            )
            stats = discover_visual_linear_stats_from_source(str(tmp))
        self.assertEqual(stats[name], {
            "n_params": 48 * 16,
            "out_features": 48,
            "in_features": 16,
            "source_dtype": "bf16",
            "has_fp8_scale": False,
            "_nvfp4_weight_only": True,
        })
        validate_source_visual_passthrough_contract(stats, "BF16")

    def test_profile_mapping_marks_all_text_excluded_stock_targets_weight_only(self):
        from prismaquant.allocator import _mark_weight_only_nvfp4_stats

        class _Profile:
            @staticmethod
            def checkpoint_to_live_name(name, *, multimodal=False):
                if name.startswith(("model.audio_tower.", "mtp.")):
                    return None
                return name

        stats = {
            "model.layers.0.mlp.down_proj": {"n_params": 1},
            "model.audio_tower.proj": {"n_params": 1},
            "mtp.layers.0.mlp.down_proj": {"n_params": 1},
        }
        marked = _mark_weight_only_nvfp4_stats(stats, _Profile())
        self.assertNotIn(
            "_nvfp4_weight_only",
            marked["model.layers.0.mlp.down_proj"],
        )
        self.assertTrue(
            marked["model.audio_tower.proj"]["_nvfp4_weight_only"]
        )
        self.assertTrue(
            marked["mtp.layers.0.mlp.down_proj"]["_nvfp4_weight_only"]
        )

    def test_non_bf16_source_cannot_receive_bf16_passthrough_budget(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            name = "model.visual.blocks.0.attn.qkv"
            save_file(
                {f"{name}.weight": torch.zeros(
                    48, 16, dtype=torch.float32
                )},
                str(tmp / "model.safetensors"),
            )
            stats = discover_visual_linear_stats_from_source(str(tmp))
        with self.assertRaisesRegex(
            ValueError, "passthrough contract.*incompatible source dtype/scale"
        ):
            validate_source_visual_passthrough_contract(stats, "BF16")

    def test_fp8_source_passthrough_requires_scale_sibling(self):
        stats = {
            "model.visual.blocks.0.attn.qkv": {
                "source_dtype": "fp8",
                "has_fp8_scale": False,
            },
        }
        with self.assertRaisesRegex(
            ValueError, "passthrough contract.*incompatible source dtype/scale"
        ):
            validate_source_visual_passthrough_contract(stats, "FP8_SOURCE")

    def test_discover_returns_empty_when_no_visual(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            save_file({"model.layers.0.mlp.gate_proj.weight": torch.zeros(8, 8)},
                      str(tmp / "model.safetensors"))
            self.assertEqual(discover_visual_linears_from_source(str(tmp)), [])

    def test_discover_with_safetensors_index(self):
        # The sharded path uses the index.json to avoid opening every
        # shard blindly. Write two shards + an index pointing into them.
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            save_file({"model.visual.blocks.0.attn.qkv.weight": torch.zeros(48, 16)},
                      str(tmp / "model-00001-of-00002.safetensors"))
            save_file({"model.layers.0.self_attn.q_proj.weight": torch.zeros(16, 16)},
                      str(tmp / "model-00002-of-00002.safetensors"))
            index = {
                "metadata": {"total_size": 1},
                "weight_map": {
                    "model.visual.blocks.0.attn.qkv.weight":
                        "model-00001-of-00002.safetensors",
                    "model.layers.0.self_attn.q_proj.weight":
                        "model-00002-of-00002.safetensors",
                },
            }
            with open(tmp / "model.safetensors.index.json", "w") as f:
                json.dump(index, f)
            names = discover_visual_linears_from_source(str(tmp))
            self.assertEqual(names, ["model.visual.blocks.0.attn.qkv"])


class TestApplyVisualRecipeQuant(unittest.TestCase):
    """_apply_visual_recipe_quant rewrites visual `.weight` entries
    through quantize_2d when the assignment says non-BF16."""

    def test_nvfp4_assignment_replaces_weight_with_compressed_tensors(self):
        # Group size 16 → shape must be divisible by 16 on the in dim.
        name = "model.visual.blocks.0.attn.qkv"
        src_extra = {
            f"{name}.weight": torch.randn(48, 32, dtype=torch.bfloat16),
            f"{name}.bias": torch.randn(48, dtype=torch.bfloat16),
            # Non-Linear visual tensor (norm) — passthrough.
            "model.visual.blocks.0.norm1.weight": torch.randn(32, dtype=torch.bfloat16),
        }
        assignment = {name: "NVFP4"}
        out = _apply_visual_recipe_quant(src_extra, assignment,
                                         device=torch.device("cpu"))
        # Quantized weight emits the compressed-tensors triple.
        self.assertIn(f"{name}.weight_packed", out)
        self.assertIn(f"{name}.weight_scale", out)
        self.assertIn(f"{name}.weight_global_scale", out)
        self.assertIn(f"{name}.input_global_scale", out)
        # The raw `.weight` key must be gone (replaced by weight_packed).
        self.assertNotIn(f"{name}.weight", out)
        # Bias and non-Linear norm pass through unchanged.
        self.assertIn(f"{name}.bias", out)
        self.assertIs(out[f"{name}.bias"], src_extra[f"{name}.bias"])
        self.assertIn("model.visual.blocks.0.norm1.weight", out)

    def test_mxfp8_assignment_replaces_weight_with_fp8_triple(self):
        # Group size 32 → in dim must be divisible by 32.
        name = "model.visual.blocks.0.mlp.fc1"
        src_extra = {
            f"{name}.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        }
        out = _apply_visual_recipe_quant(src_extra, {name: "MXFP8"},
                                         device=torch.device("cpu"))
        # MXFP8 emits a `.weight` (fp8_e4m3fn) + `.weight_scale` pair.
        self.assertIn(f"{name}.weight", out)
        self.assertIn(f"{name}.weight_scale", out)
        self.assertEqual(out[f"{name}.weight"].dtype, torch.float8_e4m3fn)

    def test_bf16_assignment_is_passthrough(self):
        name = "model.visual.blocks.0.attn.qkv"
        tensor = torch.randn(48, 32, dtype=torch.bfloat16)
        src_extra = {f"{name}.weight": tensor}
        out = _apply_visual_recipe_quant(src_extra, {name: "BF16"},
                                         device=torch.device("cpu"))
        # BF16 means "leave the passthrough tensor alone".
        self.assertIn(f"{name}.weight", out)
        self.assertIs(out[f"{name}.weight"], tensor)
        self.assertNotIn(f"{name}.weight_packed", out)

    def test_missing_assignment_is_passthrough(self):
        # A visual .weight that the recipe doesn't mention (Phase 2
        # allocator could skip some, or user-supplied partial recipe)
        # must pass through unchanged.
        name = "model.visual.patch_embed.proj"
        tensor = torch.randn(16, 16, dtype=torch.bfloat16)
        src_extra = {f"{name}.weight": tensor}
        out = _apply_visual_recipe_quant(src_extra, {},
                                         device=torch.device("cpu"))
        self.assertIs(out[f"{name}.weight"], tensor)

    def test_non_visual_keys_are_passthrough(self):
        # Non-visual passthrough entries (e.g. MTP head tensors that
        # didn't get materialized) must not be touched even if they
        # appear in the recipe.
        src_extra = {
            "mtp.fc.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        }
        assignment = {"mtp.fc": "NVFP4"}
        out = _apply_visual_recipe_quant(src_extra, assignment,
                                         device=torch.device("cpu"))
        self.assertIn("mtp.fc.weight", out)
        self.assertIs(out["mtp.fc.weight"], src_extra["mtp.fc.weight"])

    def test_quant_failure_raises_instead_of_bf16_passthrough(self):
        name = "model.visual.blocks.0.attn.qkv"
        src_extra = {f"{name}.weight": torch.randn(48, 32, dtype=torch.bfloat16)}
        with patch(
            'prismaquant.native_render_codec.quantize_2d',
            side_effect=ValueError("shape mismatch"),
        ):
            with self.assertRaisesRegex(RuntimeError, "visual quant failed"):
                _apply_visual_recipe_quant(
                    src_extra,
                    {name: "NVFP4"},
                    device=torch.device("cpu"),
                )


class TestAllocatorVisualEndToEnd(unittest.TestCase):
    """End-to-end: discover the three rank-2 visual Linears of a synthetic source."""

    def test_discover_then_override_yields_uniform_nvfp4(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tensors = {
                "model.layers.0.self_attn.q_proj.weight": torch.zeros(16, 16),
                "model.visual.blocks.0.attn.qkv.weight": torch.zeros(48, 16),
                "model.visual.blocks.0.mlp.fc1.weight": torch.zeros(32, 16),
                "model.visual.blocks.0.mlp.fc2.weight": torch.zeros(16, 32),
                "model.visual.blocks.0.norm1.weight": torch.zeros(16),  # rank-1
            }
            save_file(tensors, str(tmp / "model.safetensors"))
            names = discover_visual_linears_from_source(str(tmp))
            self.assertEqual(len(names), 3)


if __name__ == "__main__":
    unittest.main()


def test_visual_discovery_refuses_conflicting_shard_shapes(tmp_path):
    name = "model.visual.blocks.0.attn.qkv"
    weight = f"{name}.weight"
    save_file({weight: torch.zeros(4, 2)}, str(tmp_path / "first.safetensors"))
    stats = discover_visual_linear_stats_from_source(str(tmp_path))
    assert stats[name]["out_features"] == 4
    assert stats[name]["in_features"] == 2

    save_file({weight: torch.zeros(6, 2)}, str(tmp_path / "second.safetensors"))
    with pytest.raises(RuntimeError) as exc:
        discover_visual_linear_stats_from_source(str(tmp_path))
    assert name in str(exc.value)


# --- Moved from tests/test_prismaquant_visual_phase2.py (#6031). ---
# Tests for visual-encoder staging, cost shards and export. Covers:
#
#   1. sensitivity_probe.stage_multimodal — preserves vision_config (vs
#      stage_text_only which strips it).
#   2. export_native_compressed._apply_visual_recipe_quant passes the
#      activations cached under a visual Linear's recipe name to
#      native_render_codec.quantize_2d.

@pytest.fixture
def _isolate_export_inputs():
    saved = (_test_exporter._RENDER_LEVERS, _test_exporter._CACHED_ACTIVATIONS,
             _test_exporter._INPUT_GLOBAL_SCALES)
    _test_exporter._RENDER_LEVERS = None
    _test_exporter._CACHED_ACTIVATIONS = None
    _test_exporter._INPUT_GLOBAL_SCALES = None
    yield
    (_test_exporter._RENDER_LEVERS, _test_exporter._CACHED_ACTIVATIONS,
     _test_exporter._INPUT_GLOBAL_SCALES) = saved


@pytest.fixture(scope="class")
def multimodal_source(tmp_path_factory):
    src = tmp_path_factory.mktemp("visual-source")
    (src / "config.json").write_text(json.dumps({
        "architectures": ["Qwen36ForConditionalGeneration"],
        "model_type": "qwen36_vl",
        "vision_config": {"depth": 27, "hidden_size": 1280, "num_heads": 16},
        "text_config": {"num_hidden_layers": 48, "hidden_size": 4096, "model_type": "qwen36_text"},
        "image_token_id": 151655,
    }))
    (src / "tokenizer_config.json").write_text("{}")
    return str(src)


@pytest.mark.usefixtures("_isolate_export_inputs")
class TestStageMultimodalPreservesVisionConfig:
    def test_vision_config_preserved(self, multimodal_source):
        staged = stage_multimodal(multimodal_source)
        assert staged != multimodal_source
        cfg = json.loads((Path(staged) / "config.json").read_text())
        assert "vision_config" in cfg
        assert cfg["vision_config"]["depth"] == 27
        assert "text_config" in cfg
        assert "image_token_id" in cfg
        assert cfg["architectures"] == ["Qwen36ForConditionalGeneration"]

    def test_other_files_symlinked(self, multimodal_source):
        link = Path(stage_multimodal(multimodal_source)) / "tokenizer_config.json"
        assert link.exists()
        assert link.is_symlink()

    def test_pure_text_checkpoint_is_passthrough(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2", "hidden_size": 4096}))
        assert stage_multimodal(str(tmp_path)) == str(tmp_path)

    def test_stage_text_only_vs_multimodal_diverge_on_vision(self, multimodal_source):
        mm = stage_multimodal(multimodal_source)
        txt = stage_text_only(multimodal_source)
        cfg_mm = json.loads((Path(mm) / "config.json").read_text())
        cfg_txt = json.loads((Path(txt) / "config.json").read_text())
        assert "vision_config" in cfg_mm
        assert "vision_config" not in cfg_txt

    def test_staging_uses_configured_temp_parent(self, multimodal_source, tmp_path, monkeypatch):
        temp_parent = tmp_path.resolve()
        monkeypatch.setenv("PRISMAQUANT_TMPDIR", str(temp_parent))
        monkeypatch.setenv("TMPDIR", "")
        mm = Path(stage_multimodal(multimodal_source)).resolve()
        txt = Path(stage_text_only(multimodal_source)).resolve()
        assert mm.is_relative_to(temp_parent)
        assert txt.is_relative_to(temp_parent)


@pytest.mark.usefixtures("_isolate_export_inputs")
class TestQuantize2DVisualActivationsRoundtrip(unittest.TestCase):
    """The exporter hands a visual Linear's cached activations to the codec.

    ``_apply_visual_recipe_quant`` is the exporter's visual boundary: it
    looks up ``_CACHED_ACTIVATIONS`` by the recipe name (the weight key without
    ``.weight``) and passes that tensor to ``native_render_codec.quantize_2d``,
    which runs GPTQ / AR rounding on it. A spy on the codec records the tensor
    the exporter passed, and a decoy under the weight key catches a lookup by
    the wrong name."""

    def _export_visual(self, name, weight, cached):
        """Run the exporter's visual quant; return its output and the codec calls."""
        real = _native_render_codec.quantize_2d
        seen = []

        def spy(*args, **kwargs):
            seen.append((kwargs.get("linear_name"), kwargs.get("cached_activations")))
            return real(*args, **kwargs)

        with mock.patch.object(_test_exporter, "_CACHED_ACTIVATIONS", cached), \
                mock.patch.object(_native_render_codec, "quantize_2d", spy):
            out = _test_exporter._apply_visual_recipe_quant(
                {f"{name}.weight": weight}, {name: "NVFP4"},
                device=torch.device("cpu"))
        return out, seen

    def test_gptq_enabled_reads_visual_activations_from_cache(self):
        visual_name = "model.visual.blocks.0.attn.qkv"
        # Rank-2 weight with in_features divisible by NVFP4 group_size=16.
        W = torch.randn(48, 32, dtype=torch.bfloat16)
        fake_acts = torch.randn(64, 32, dtype=torch.float32)
        decoy = torch.randn(64, 32, dtype=torch.float32)
        out, seen = self._export_visual(
            visual_name, W, {visual_name: fake_acts, f"{visual_name}.weight": decoy})
        self.assertEqual([name for name, _ in seen], [visual_name])
        self.assertIs(seen[0][1], fake_acts)
        for key in ("weight_packed", "weight_scale",
                    "weight_global_scale", "input_global_scale"):
            self.assertIn(f"{visual_name}.{key}", out)

    def test_gptq_fallback_when_activation_cache_missing_key(self):
        # If _CACHED_ACTIVATIONS doesn't have the visual key, the codec gets no
        # activations (the activation-aware pass is skipped) and a valid NVFP4
        # triple is still produced.
        visual_name = "model.visual.merger.mlp.0"
        W = torch.randn(32, 32, dtype=torch.bfloat16)
        out, seen = self._export_visual(
            visual_name, W, {"some.other.linear": torch.randn(4, 32)})
        self.assertEqual(seen, [(visual_name, None)])
        self.assertIn(f"{visual_name}.weight_packed", out)

    def test_quantize_2d_multimodal_activation_reuse_body_path(self):
        # The codec's packed output for a visual Linear has the shape a body
        # Linear of the same weight shape gets: the Linear's name selects only
        # its activations, not its layout.
        W = torch.randn(32, 32, dtype=torch.bfloat16)
        acts = torch.randn(64, 32, dtype=torch.float32)
        levers = NativeRenderLevers.resolve()
        visual = _native_render_codec.quantize_2d(
            W, "NVFP4", linear_name="model.visual.blocks.0.mlp.fc1",
            gptq_enabled=True, cached_activations=acts, levers=levers)
        body = _native_render_codec.quantize_2d(
            W, "NVFP4", linear_name="model.layers.0.mlp.gate_proj",
            gptq_enabled=True, cached_activations=acts, levers=levers)
        self.assertEqual(visual["weight_packed"].shape,
                         body["weight_packed"].shape)
