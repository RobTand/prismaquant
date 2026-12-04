"""A failed serving declaration cannot become an empty coupling roster."""
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from prismaquant.allocator_solver import promote_serving_units
from prismaquant import native_render_codec
from prismaquant.name_projection import fused_sibling_group_key
import prismaquant.export_native_compressed as exporter
from prismaquant.native_render_levers import NativeRenderLevers
from prismaquant.model_profiles.default import DefaultProfile
from prismaquant.model_profiles import vllm_registry


class DeclarationFailed(RuntimeError):
    pass


class FailedProfile(DefaultProfile):
    def fused_sibling_group(self, name):
        raise DeclarationFailed("fused declaration unavailable")

    def fused_sibling_leaf_mapping(self):
        raise DeclarationFailed("fused declaration unavailable")


@pytest.mark.parametrize("consumer", [
    lambda profile: native_render_codec.compute_nvfp4_joint_global(
        torch.nn.Sequential(torch.nn.Linear(16, 16, bias=False)), {"0": "NVFP4"}, profile=profile,
        group_key=fused_sibling_group_key,
        levers=NativeRenderLevers()),
    lambda profile: exporter._unify_input_global_scales_across_fused_siblings(
        {"model.layers.0.self_attn.q_proj": 1.0}, profile=profile),
])
def test_failed_fused_declaration_propagates_to_every_render_consumer(consumer):
    with pytest.raises(DeclarationFailed, match="unavailable"):
        consumer(FailedProfile())


def test_failed_packed_declaration_cannot_skip_allocator_coupling():
    class Profile(DefaultProfile):
        def packed_expert_format_group(self, name):
            raise DeclarationFailed("packed declaration unavailable")
    with pytest.raises(DeclarationFailed, match="packed"):
        promote_serving_units({"a": "NVFP4", "b": "BF16"},
                              {"NVFP4": 4, "BF16": 16}, profile=Profile())


def test_registry_load_failure_cannot_be_cached_as_absent(monkeypatch):
    def fail(*args):
        raise DeclarationFailed("registered model cannot load")
    model_registry = SimpleNamespace(
        get_supported_archs=lambda: ["Qwen3ForCausalLM"], resolve_model_cls=fail)
    module = ModuleType("vllm.model_executor.models")
    module.registry = SimpleNamespace(ModelRegistry=model_registry)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models", module)
    profile = DefaultProfile()
    profile._architectures = ["Qwen3ForCausalLM"]
    for _ in range(2):
        with pytest.raises(DeclarationFailed, match="cannot load"):
            profile.fused_sibling_leaf_mapping()


def test_unregistered_architecture_remains_an_explicit_absence(monkeypatch):
    module = ModuleType("vllm.model_executor.models")
    module.registry = SimpleNamespace(ModelRegistry=SimpleNamespace(
        get_supported_archs=lambda: ["Registered"],
        resolve_model_cls=lambda names: pytest.fail("unknown architecture was loaded")))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models", module)
    assert vllm_registry.vllm_class_for_architecture("Unregistered") is None


def test_registry_metadata_loader_does_not_require_runtime_model_config(monkeypatch):
    class QwenMetadata:
        packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    entry = SimpleNamespace(load_model_cls=lambda: QwenMetadata)
    def runtime_resolution(architectures, model_config):
        pytest.fail("metadata discovery initialized a runtime model config")
    module = ModuleType("vllm.model_executor.models")
    module.registry = SimpleNamespace(ModelRegistry=SimpleNamespace(
        get_supported_archs=lambda: ["Qwen3ForCausalLM"],
        models={"Qwen3ForCausalLM": entry},
        resolve_model_cls=runtime_resolution))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models", module)
    resolved = vllm_registry.vllm_class_for_architecture("Qwen3ForCausalLM")
    assert vllm_registry.packed_modules_mapping_from_class(resolved) == {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"]}


def test_default_profile_preserves_declared_runtime_fused_groups(monkeypatch):
    class RuntimeMetadata:
        packed_modules_mapping = {"custom_fused": ["left_proj", "right_proj"]}

    monkeypatch.setattr(vllm_registry, "vllm_class_for_architecture", lambda _: RuntimeMetadata)
    profile = DefaultProfile(["RuntimeMetadata"])
    assert profile.fused_sibling_leaf_mapping() == {
        "custom_fused": ("left_proj", "right_proj")}
    assert profile.fused_sibling_group("model.block.left_proj") == "model.block.custom_fused"
    assert profile.fused_sibling_group("model.block.right_proj") == "model.block.custom_fused"
    assert profile.fused_sibling_group("model.block.q_proj") is None
    assert RuntimeMetadata.packed_modules_mapping == {
        "custom_fused": ["left_proj", "right_proj"]}


def test_registered_metadata_loader_refuses_an_empty_result(monkeypatch):
    entry = SimpleNamespace(load_model_cls=lambda: None)
    entries = {"Qwen3ForCausalLM": entry}
    module = ModuleType("vllm.model_executor.models")
    module.registry = SimpleNamespace(ModelRegistry=SimpleNamespace(
        get_supported_archs=lambda: ["Qwen3ForCausalLM"], models=entries))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models", module)
    profile = DefaultProfile()
    profile._architectures = ["Qwen3ForCausalLM"]
    for _ in range(2):
        with pytest.raises(RuntimeError) as raised:
            profile.fused_sibling_leaf_mapping()
        assert str(raised.value) == (
            "registered vLLM architecture 'Qwen3ForCausalLM' loaded no model class")
        assert entries == {"Qwen3ForCausalLM": entry}
        assert entries["Qwen3ForCausalLM"] is entry


def test_registered_metadata_loader_failure_propagates(monkeypatch):
    def fail():
        raise DeclarationFailed("registered metadata cannot load")
    module = ModuleType("vllm.model_executor.models")
    module.registry = SimpleNamespace(ModelRegistry=SimpleNamespace(
        get_supported_archs=lambda: ["Qwen3ForCausalLM"],
        models={"Qwen3ForCausalLM": SimpleNamespace(load_model_cls=fail)}))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models", module)
    with pytest.raises(DeclarationFailed, match="metadata cannot load"):
        vllm_registry.vllm_class_for_architecture("Qwen3ForCausalLM")
