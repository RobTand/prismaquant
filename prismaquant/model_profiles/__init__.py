"""Public model profile types and detection functions."""
from importlib import import_module

_EXPORTS = {
    "ModelProfile": ".base",
    "DeadVendoredOverrideError": ".registry",
    "DefaultProfile": ".default",
    "DeepseekV4Profile": ".deepseek_v4",
    "Qwen3Profile": ".qwen3",
    "Qwen3_5Profile": ".qwen3_5",
    "Qwen3_5DenseProfile": ".qwen3_5_dense",
    "Gemma4Profile": ".gemma4",
    "HyV3Profile": ".hy_v3",
    "LagunaProfile": ".laguna",
    "Lfm2MoeProfile": ".lfm2_moe",
    "detect_profile": ".registry",
    "detect_profile_with_warning": ".registry",
    "profile_from_config": ".registry",
    "profile_from_model": ".registry",
    "register_profile": ".registry",
    "ModelGraph": ".structure",
    "ModelStructureSpec": ".structure",
    "ModelTensor": ".structure",
    "OptimizationUnit": ".structure",
    "build_model_graph": ".registry",
    "load_structure_spec": ".structure",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module, __name__), name)
