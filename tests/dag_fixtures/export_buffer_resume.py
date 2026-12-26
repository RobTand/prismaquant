"""Extracted fixtures from tests/test_export_buffer_resume.py (auto-split to avoid test-to-test imports)."""

from types import SimpleNamespace
import pytest
import torch
from torch import nn
from safetensors.torch import load_file, save_file
from prismaquant import export_native_compressed as export
from prismaquant import sensitivity_probe, streaming_model, streaming_skeleton


@pytest.fixture(scope="module")
def export_sources(tmp_path_factory):
    expected = torch.tensor([0.5, 0.5 + 2.0 ** -12], dtype=torch.float32)
    sources = {}
    for layers, width in ((1, 2), (2, 32)):
        source = tmp_path_factory.mktemp("export-source")
        save_file({
            key: tensor for i in range(layers) for key, tensor in {
                f"model.layers.{i}.expert_bias": expected.clone(),
                f"model.layers.{i}.proj.weight": torch.eye(width, dtype=torch.bfloat16),
            }.items()
        }, str(source / "model.safetensors"))
        sources[layers] = source, width
    return sources, expected


def _export_fixture(tmp_path, monkeypatch, export_sources, layers=1):
    """Replace architecture construction only. Source reads and emission are real."""
    sources, expected = export_sources
    source, width = sources[layers]

    class Skeleton:
        @staticmethod
        def _from_config(config):
            model = nn.Module()
            model.model = nn.Module()
            model.model.layers = nn.ModuleList([nn.Module() for _ in range(layers)])
            for layer in model.model.layers:
                layer.proj = nn.Linear(width, width, bias=False, device="meta")
                layer.register_buffer("expert_bias", torch.empty(2, device="meta", dtype=torch.float32))
            return model

    profile = SimpleNamespace(
        requires_multimodal_skeleton=lambda: False,
        concat_merge_groups=lambda: (),
        live_to_recipe_name=lambda name: name,
        packed_expert_param_names=lambda: (),
    )
    from transformers import AutoConfig
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(sensitivity_probe, "stage_text_only", lambda path: path)
    monkeypatch.setattr(streaming_skeleton, "_skeleton_config_and_class",
                        lambda config, **kw: (config, Skeleton))
    monkeypatch.setattr(streaming_model, "_init_rotary_inplace", lambda *a: None)
    monkeypatch.setattr(export, "_PRODUCTION_WEIGHT_CACHE", None)

    def run(cache=None, layer_range=None, assignment=None):
        emitted = {}
        def sink(tensors):
            emitted.update(tensors)
        _, run.hist = export.materialize_tensors_streaming(
            str(source), assignment or {}, profile=profile, bf16_passthrough=set(),
            device=torch.device("cpu"), tensor_sink=sink,
            export_cache_dir=None if cache is None else str(cache), layer_range=layer_range)
        path = tmp_path / "emitted.safetensors"
        save_file(emitted, str(path))
        return load_file(str(path))
    return run, expected
