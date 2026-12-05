"""Source-aware CLIs bind independent producer caches before using their weights."""
from __future__ import annotations

import json
import pickle
import shutil
from functools import cache
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from prismaquant import build_production_cache as builder
from prismaquant import export_native_compressed as exporter
from prismaquant import model_profiles
from prismaquant import validate_assignments_kl as validator
from prismaquant.model_profiles import DefaultProfile


class _TinyChain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(4, 32, device="meta")
        self.l1 = torch.nn.Linear(32, 32, bias=False, device="meta")
        self.l2 = torch.nn.Linear(32, 32, bias=False, device="meta")

    def forward(self, input_ids, use_cache=False):
        return self.l2(self.l1(self.embed(input_ids)))


CASES = ("unchanged", "relocated", "changed_weights", "changed_config", "dtype_mismatch", "missing_binding", "hf_id")


class _ReachedAttachment(Exception):
    pass


def _build(directory, model_dir, assignment, dtype):
    def load_model(path, **kwargs):
        model = _TinyChain().eval()
        model.load_state_dict(load_file(str(Path(path) / "model.safetensors")), assign=True)
        assert kwargs["output_loading_info"] is True
        return model.to(dtype=kwargs["torch_dtype"]), {
            "missing_keys": [], "mismatched_keys": [], "error_msgs": [],
        }

    output = directory / "cache.pkl"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())
        patch.setattr(AutoModelForCausalLM, "from_pretrained", load_model)
        patch.setattr(builder, "detect_profile_with_warning", lambda *args, **kwargs: DefaultProfile())
        patch.setattr(builder, "require_cuda_hot_path", lambda *args: torch.device("cpu"))
        patch.setattr(builder, "_load_cache_calibration", lambda *args: torch.tensor([[0, 1]]))
        patch.setattr(model_profiles, "detect_profile", lambda *args, **kwargs: DefaultProfile())
        assert builder.main([
            "--model", str(model_dir), "--output", str(output),
            "--cache-dir", str(directory / "weights"),
            "--render-scope", "assignment", "--render-layer-config", str(assignment),
            "--formats", "FP8_E4M3", "--enable", "none", "--dtype", dtype, "--max-act-rows", "8",
        ]) == 0
    return output


@pytest.fixture(scope="module")
def cache_source(tmp_path_factory):
    root = tmp_path_factory.mktemp("cache-source")
    model_dir = root / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "test", "hidden_size": 32}))
    embed = torch.zeros(4, 32)
    embed[0, 0], embed[1, 1] = 1, 2
    save_file({"embed.weight": embed, "l1.weight": torch.eye(32), "l2.weight": torch.ones(32, 32)},
              str(model_dir / "model.safetensors"))
    assignment = root / "layer_config.json"
    assignment.write_text(json.dumps({"l1": "FP8_E4M3"}))

    @cache
    def produced(dtype):
        return _build(root / dtype, model_dir, assignment, dtype)

    return model_dir, assignment, produced


def _check_independent_attachment(tmp_path, monkeypatch, case, cache_source, *, validation):
    model_dir, assignment, producer = cache_source
    monkeypatch.setattr(exporter, "_CACHED_ACTIVATIONS", None)
    monkeypatch.setattr(exporter, "_PRODUCTION_WEIGHT_CACHE", None)
    monkeypatch.setattr(exporter, "_ALLOCATOR_TARGET_PROFILE", "research")
    monkeypatch.setenv("PRISMAQUANT_TARGET_PROFILE", "research")
    if case in {"changed_weights", "changed_config"}:
        model_dir = shutil.copytree(model_dir, tmp_path / "model")
        produced = _build(tmp_path / "produced", model_dir, assignment, "bf16")
    else:
        produced = producer("fp16" if case == "dtype_mismatch" else "bf16")
    cache = pickle.loads(produced.read_bytes())
    monkeypatch.setattr(exporter, "_PRODUCTION_WEIGHT_CACHE", cache)
    original = exporter._pack_production_cached_2d(
        "l1", "FP8_E4M3", device=torch.device("cpu"),
    )
    assert original is not None
    original = {name: value.clone() for name, value in original.items()}
    attach_source = model_dir
    snapshot_calls = []
    if case == "relocated":
        attach_source = tmp_path / "same_bytes_elsewhere"
        shutil.copytree(model_dir, attach_source)
    elif case == "changed_weights":
        checkpoint = model_dir / "model.safetensors"
        tensors = load_file(str(checkpoint))
        tensors["l1.weight"].mul_(2)
        checkpoint.write_bytes(save(tensors))
        fresh = pickle.loads(_build(tmp_path / "fresh_changed", model_dir, assignment, "bf16").read_bytes())
        monkeypatch.setattr(exporter, "_PRODUCTION_WEIGHT_CACHE", fresh)
        fresh_packed = exporter._pack_production_cached_2d(
            "l1", "FP8_E4M3", device=torch.device("cpu"),
        )
        assert any(not torch.equal(fresh_packed[name], value) for name, value in original.items())
    elif case == "changed_config":
        (model_dir / "config.json").write_text(
            json.dumps({"model_type": "test", "hidden_size": 32, "source_revision": 2}))
    elif case == "missing_binding":
        cache.metadata.pop("source_binding", None)
        produced = tmp_path / "unbound.pkl"
        produced.write_bytes(pickle.dumps(cache))
    elif case == "hf_id":
        import huggingface_hub

        def snapshot_download(*, repo_id, local_files_only=False):
            assert repo_id == "audit/source"
            assert local_files_only is validation
            assert not snapshot_calls, "the consumer resolved its remote checkpoint twice"
            snapshot_calls.append(repo_id)
            return str(model_dir)

        monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
        attach_source = "audit/source"

    expected_source = model_dir if case == "hf_id" else attach_source

    def detect_profile(path):
        from prismaquant.checkpoint_read_scope import bound_checkpoint_for

        assert Path(path).resolve() == Path(expected_source).resolve()
        source = bound_checkpoint_for(Path(path) / "config.json")
        assert source.metadata["config.json"] == (Path(expected_source) / "config.json").read_bytes()
        assert source.weight_map == dict.fromkeys(("embed.weight", "l1.weight", "l2.weight"), "model.safetensors")
        return DefaultProfile()

    monkeypatch.setattr(model_profiles, "detect_profile", detect_profile)

    packed = {}
    argv = ["--model", str(attach_source), "--production-weight-cache", str(produced),
            "--production-cache-lru-gb", "0"]
    if validation:
        from prismaquant import streaming_skeleton

        monkeypatch.setattr(streaming_skeleton, "load_streaming_auto_config", lambda *a, **k: None)
        monkeypatch.setattr(streaming_skeleton, "build_streaming_skeleton", lambda *a, **k: _TinyChain())

        def validated_source(path):
            assert Path(path) == Path(expected_source)
            raise _ReachedAttachment

        monkeypatch.setattr(validator, "require_cuda_hot_path", lambda *args: torch.device("cpu"))
        monkeypatch.setattr(validator, "stage_multimodal", validated_source)
        probe = tmp_path / "probe.pkl"
        probe.write_bytes(pickle.dumps({"stats": {"l1": {
            "n_params": 1024, "out_features": 32, "in_features": 32, "h_trace": 1.0}}}))
        base_assignment = tmp_path / "base_assignment.json"
        base_assignment.write_text("{}")
        main = validator.main
        argv += ["--probe", str(probe), "--base-assignment", str(base_assignment),
                 "--assignment", str(assignment), "--formats", "FP8_E4M3,BF16", "--dtype", "bf16",
                 "--local-files-only", "--output", str(tmp_path / "validation.json")]
    else:
        def observe_attached_cache(actual_cache, *, profile=None):
            assert actual_cache is exporter._PRODUCTION_WEIGHT_CACHE
            result = exporter._pack_production_cached_2d("l1", "FP8_E4M3", device=torch.device("cpu"))
            assert result is not None
            packed.update({name: value.clone() for name, value in result.items()})
            raise _ReachedAttachment

        monkeypatch.setattr(exporter, "_production_cache_scales", observe_attached_cache)
        main = exporter.main
        argv += ["--layer-config", str(assignment), "--output", str(tmp_path / "exported"),
                 "--no-gptq", "--no-scale-sweep"]

    if case in {"unchanged", "relocated", "hf_id"}:
        with pytest.raises(_ReachedAttachment):
            main(argv)
    else:
        with pytest.raises((RuntimeError, ValueError), match=r"source|dtype|identity|binding"):
            main(argv)
    if packed:
        assert packed.keys() == original.keys()
        assert all(torch.equal(packed[name], value) for name, value in original.items())
    if case == "hf_id":
        assert snapshot_calls == ["audit/source"]


@pytest.mark.parametrize("case", CASES)
def test_native_main_checks_source_before_independent_cache_attachment(tmp_path, monkeypatch, case, cache_source):
    _check_independent_attachment(tmp_path, monkeypatch, case, cache_source, validation=False)


@pytest.mark.parametrize("case", CASES)
def test_validation_main_checks_source_before_model_or_cache_use(tmp_path, monkeypatch, case, cache_source):
    _check_independent_attachment(tmp_path, monkeypatch, case, cache_source, validation=True)
