"""Vendored modeling code for architecture gaps and local compatibility fixes.

Currently:
- transformers_deepseek_v4/ — from transformers PR #45643 (Arthur Zucker's
  add-deepseek-v4 branch, vendored 2026-04-27). Required because DSv4 is
  the test target for the prismaquant DSv4-Flash-Base run.
- transformers_qwen3/ — local Qwen3 copy with RoPE cos/sin precomputed at
  init time to avoid deterministic cuBLAS NaNs in per-forward RoPE matmul.

Registering a vendored class is *verified*, never assumed. A registration that
silently fails to apply runs the probe on upstream modelling code — a numerical
change with no symptom — so every registration here re-resolves what the auto
classes will actually build and raises `VendoredOverrideError` if it is not the
vendored class. See `_force_auto_causal_lm_override`.
"""
from importlib import import_module

_EXPORTS = {
    "OVERRIDE_ERRORS": ".registration",
    "VendoredOverrideError": ".registration",
    "register_qwen3": ".registration",
    "register_deepseek_v4": ".registration",
    "register_deepseek_v41": ".registration",
    "registered_vendored_roots": ".registration",
    "_resolve_auto_causal_lm": ".registration",
    "_force_auto_causal_lm_override": ".registration",
    "_QWEN3_REGISTERED": ".registration",
}

__all__ = ["register_qwen3", "register_deepseek_v4", "register_deepseek_v41", "registered_vendored_roots",
           "OVERRIDE_ERRORS", "VendoredOverrideError"]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_EXPORTS[name], __name__), name)


def _make_config_shim(config_cls: type) -> type:
    """A PrismaQuant-owned subclass of `config_cls`, stable across calls.

    Same `__name__` as the parent (`AutoModelForCausalLM.register` requires the
    model's `config_class.__name__` to match, and `_LazyAutoMapping` resolves
    every *other* auto mapping by config-class name, so tokenizer/base-model
    lookups keep working) but a `prismaquant.vendored` `__module__`, which is
    what transformers >= 5.13.0 filters on. Bound into this module's globals so
    configs of this class stay picklable (probe.pkl carries model metadata).
    """
    shim_qualname = f"_{config_cls.__name__}Shim"
    cached = globals().get(shim_qualname)
    if isinstance(cached, type) and cached.__bases__ == (config_cls,):
        return cached
    shim = type(
        config_cls.__name__,
        (config_cls,),
        {
            "__module__": __name__,
            "__qualname__": shim_qualname,
            "__doc__": (
                f"PrismaQuant subclass of {config_cls.__module__}."
                f"{config_cls.__name__}. Behaviourally identical; exists only so "
                "the vendored model class can be registered against a config "
                "class that transformers will accept as an override key."
            ),
        },
    )
    globals()[shim_qualname] = shim
    return shim
