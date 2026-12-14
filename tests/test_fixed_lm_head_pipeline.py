from __future__ import annotations

import json
from pathlib import Path

import pytest
from safetensors.torch import save_file
import torch

from prismaquant.output_head import is_lm_head_name, native_output_head_formats
from prismaquant.model_profiles import detect_profile
from prismaquant.model_profiles.deepseek_v4 import DeepseekV4Profile
from prismaquant.model_profiles.structure import load_structure_spec


ROOT = Path(__file__).resolve().parents[1]
PROFILE_SPECS = ROOT / "prismaquant" / "model_profiles" / "specs"


def test_profiles_leave_the_output_head_unpinned():
    specs = {p.stem: load_structure_spec(p.stem) for p in PROFILE_SPECS.glob("*.json")}
    assert set(specs) == {
        "deepseek_v3", "deepseek_v4", "deepseek_v41", "gemma4", "glm5_next", "hy_v3", "kimi_k2",
        "laguna", "lfm2", "lfm2_moe", "llama", "minimax_m2", "qwen3", "qwen3_5", "qwen3_5_dense", "qwen4_exp",
    }
    assert {name for name, spec in specs.items() if spec.pinned_names} == {
        "deepseek_v3", "deepseek_v41", "glm5_next", "kimi_k2", "lfm2_moe", "qwen4_exp",
    }
    for spec in specs.values():
        assert not {"lm_head", "head"}.intersection(spec.pinned_names)


def test_deepseek_names_only_the_root_head():
    profile = DeepseekV4Profile()
    assert is_lm_head_name("head.weight", profile)
    assert is_lm_head_name("lm_head", profile)
    assert not is_lm_head_name("mtp.2.markov_head.head.weight", profile)


@pytest.mark.parametrize("model_type,architectures,tied,admitted", [
    ("qwen3", ["Qwen3ForCausalLM"], False, True),
    ("qwen3", ["Qwen3MoeForCausalLM"], False, True),
    ("qwen3", ["DFlashDraftModel"], False, False),
    ("qwen3", ["Qwen3ForCausalLM", "DFlashDraftModel"], False, False),
    ("qwen3", None, False, False),
    ("qwen3", ["Qwen3ForCausalLM"], None, False),
    ("qwen3", ["Qwen3ForCausalLM"], True, False),
    ("lfm2_moe", ["Lfm2MoeForCausalLM"], False, False),
])
def test_native_head_admission_checks_the_checkpoint(tmp_path, model_type, architectures, tied, admitted):
    from prismaquant.output_head import independent_output_head

    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": model_type,
        **({"architectures": architectures} if architectures is not None else {}),
        **({"tie_word_embeddings": tied} if tied is not None else {}),
    }))
    save_file({"lm_head.weight": torch.zeros((64, 32), dtype=torch.bfloat16)},
              tmp_path / "model.safetensors")
    profile = detect_profile(str(tmp_path))
    assert profile.name == model_type
    assert (independent_output_head(tmp_path, profile) is not None) == (tied is False)
    expected = {"FP8_E4M3", "BF16"} if admitted else frozenset()
    assert native_output_head_formats(tmp_path, profile) == expected


@pytest.mark.parametrize("text", [{}, {"tie_word_embeddings": False}])
@pytest.mark.parametrize("nested", [False, True])
def test_native_wrapper_needs_an_exact_untied_text_head(tmp_path, text, nested):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"],
        "tie_word_embeddings": False, "text_config": text,
    }))
    key = "model.language_model.lm_head.weight" if nested else "lm_head.weight"
    save_file({key: torch.zeros(64, 32)}, tmp_path / "model.safetensors")
    expected = {"FP8_E4M3", "BF16"} if text and not nested else frozenset()
    assert native_output_head_formats(tmp_path, detect_profile(str(tmp_path))) == expected


def test_cache_filters_the_head_menu_and_rejects_a_tied_render():
    from prismaquant.output_head import filter_output_head_render_menu
    from prismaquant.model_profiles.qwen3 import Qwen3Profile

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(64, 32)
            self.lm_head = torch.nn.Linear(32, 64, bias=False)

        def get_input_embeddings(self):
            return self.embed

        def get_output_embeddings(self):
            return self.lm_head

    model = Model()
    profile = Qwen3Profile()
    menu = {"lm_head": ("NVFP4", "FP8_E4M3"), "model.layers.0.mlp.down_proj": ("NVFP4",)}
    admitted = frozenset(("FP8_E4M3", "BF16"))
    assert filter_output_head_render_menu(menu, model, profile, admitted, strict=False) == {
        "lm_head": ("FP8_E4M3",), "model.layers.0.mlp.down_proj": ("NVFP4",),
    }
    model.lm_head.weight = torch.nn.Parameter(model.embed.weight.detach())
    with pytest.raises(ValueError, match="output head format has no serving route"):
        filter_output_head_render_menu({"lm_head": ("FP8_E4M3",)}, model, profile, admitted, strict=True)


class _LegacyProfile(DeepseekV4Profile):
    def pinned_names(self):
        return ("lm_head", "head", "router")


def test_exporter_reads_historical_head_metadata():
    from prismaquant.export_native_compressed import _bf16_passthrough_for_assignment

    profile = _LegacyProfile()
    assert _bf16_passthrough_for_assignment(None, profile, {}) == {"lm_head", "head", "router"}
    assert _bf16_passthrough_for_assignment(
        None, profile, {"lm_head_mode": "fixed", "lm_head_format": "FP8_E4M3"},
    ) == {"router"}
    assert _bf16_passthrough_for_assignment(
        None, profile, {"lm_head_mode": "dp", "lm_head_format": "BF16"},
    ) == {"router"}
    assert _bf16_passthrough_for_assignment(
        ["head", "router"], profile, {"lm_head_mode": "fixed", "lm_head_format": "FP8_E4M3"},
    ) == {"head", "router"}


def test_stage_identity_binds_the_resolved_head_menu():
    from prismaquant.pipeline import STAGE_SETTINGS_KEYS

    for stage in ("probe", "base-cost", "aura-cost", "aura-hybrid-cost", "frontier-cache",
                  "frontier-recache", "production-cache-recached", "production-cache-raw"):
        sources = {source for _manifest, source in STAGE_SETTINGS_KEYS[stage]}
        assert "OUTPUT_HEAD_FORMATS" in sources
        assert "LM_HEAD_FORMAT" not in sources
