"""Load the streaming config and build the model on the meta device."""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

from .model_profiles.structure import structural_passthrough_tensors
from .recipe_names import recipe_owner_name

try:
    from accelerate import init_empty_weights
except ModuleNotFoundError:
    @contextmanager
    def init_empty_weights():
        with torch.device("meta"):
            yield


def build_mtp_wrapper(config, profile) -> nn.Module:
    inner = profile.build_mtp_module(getattr(config, "text_config", config))
    if inner is None:
        raise RuntimeError(f"profile {profile.name!r} declares MTP but does not build an MTP module")
    wrapper = nn.Module()
    wrapper.add_module("mtp", inner)
    return wrapper


def visual_recipe_prefixes(profile) -> tuple[str, ...]:
    roots = getattr(profile, "visual_root_prefixes", tuple)()
    return tuple(prefix + "." for root in roots or ("model.visual",)
                 for prefix in (root, root.removeprefix("model.")))


def require_source_shapes(expected, geometry, *, where):
    """Check that the index supplies every expected slot at its live shape."""
    missing = expected.keys() - geometry.keys()
    if missing:
        raise ValueError(f"{where} missing source slots: {sorted(missing)[:8]}")
    for name, shape in expected.items():
        actual = tuple(geometry[name].shape)
        if actual != shape:
            raise ValueError(f"{where} {name} source shape {actual} != {shape}")


def assignment_structure(model_path, model, profile, assignment_names=None, *,
                         sidecar_shapes=None, check_sidecar_sources=None) -> set[str]:
    """Classify structural owners on the body, visual, and MTP skeletons."""
    structural = set()

    def under(prefixes):
        roots = {prefix.rstrip(".") for prefix in prefixes}
        return {name for name in assignment_names or ()
                if name in roots or name.startswith(prefixes)}

    def classify(skeleton, assigned, *, sidecar=False):
        tensors = structural_passthrough_tensors(skeleton, profile)
        fixed = {recipe_owner_name(name, profile) for name in tensors}
        slots = {name: tuple(param.shape)
                  for name, param in skeleton.named_parameters(remove_duplicate=False)
                  if name not in tensors and recipe_owner_name(name, profile) in assigned}
        shapes = {recipe_owner_name(name, profile): shape for name, shape in slots.items()}
        missing = assigned - fixed - shapes.keys()
        if missing:
            raise ValueError(f"assigned auxiliary projection absent from model skeleton: {sorted(missing)}")
        structural.update(fixed)
        if sidecar and sidecar_shapes is not None:
            sidecar_shapes.update(shapes)
        return slots

    resident = tuple(recipe_owner_name(prefix.rstrip("."), profile) + "."
                     for prefix in profile.head_resident_extra_prefixes(model))
    classify(model, under(resident))
    visual_prefixes = visual_recipe_prefixes(profile)
    visual = under(visual_prefixes)
    mtp = under(("mtp.",))
    classify_mtp = profile.has_mtp() and (mtp or assignment_names is None)
    if mtp and not classify_mtp:
        raise ValueError(f"assigned auxiliary projection absent from model profile: {sorted(mtp)}")
    if visual or classify_mtp:
        config = load_streaming_auto_config(model_path, model_path, trust_remote_code=profile.trust_remote_code)
        if visual:
            has_visual = any(name.startswith(visual_prefixes) for name, _ in model.named_modules())
            visual_model = model if has_visual else build_streaming_skeleton(
                config, multimodal=True, log_prefix="[assignment-structure]")
            slots = classify(visual_model, visual, sidecar=True)
            if check_sidecar_sources is not None:
                check_sidecar_sources(visual_model, slots, visual_prefixes)
        if classify_mtp:
            with torch.device("meta"):
                wrapper = build_mtp_wrapper(config, profile)
                classify(wrapper, mtp, sidecar=True)
                if check_sidecar_sources is not None and mtp:
                    check_sidecar_sources(wrapper.mtp, None, (profile.mtp_source_prefix(),))
    return structural


@contextmanager
def _mask_cuda_queries_during_meta_init(log_prefix: str):
    """Keep HF meta-skeleton construction from probing CUDA.

    `init_empty_weights()` should be a pure Python/meta-tensor path. Some model
    constructors or optional attention backends still ask `torch.cuda` whether
    a device exists while choosing implementation details. On systems with a
    wedged or slow UVM/NVML path that can burn CPU or hang before PrismaQuant
    reaches its own streaming loader. The skeleton does not need CUDA, so make
    those availability checks return "no CUDA" for this short block without
    initializing CUDA or changing the requested runtime device.
    """
    enabled = os.environ.get(
        "PRISMAQUANT_MASK_CUDA_DURING_META_INIT", "1"
    ).lower() not in {"0", "false", "no"}
    if not enabled or torch.cuda.is_initialized():
        yield
        return

    # Prime transformers' lru_cached fla / causal-conv1d availability checks
    # with CUDA visible BEFORE masking it. Several modeling files
    # (Qwen3.5/3.6 MoE, Qwen3-Next, OLMo-hybrid) bind their gated-delta-rule
    # FAST PATH at *module import time* behind
    # `if is_flash_linear_attention_available():`. That check is
    # `@lru_cache`d and CUDA-gated, so if the module is first imported inside
    # this mask it caches `False`, the fla ops are never imported, and the
    # fast path is silently lost for the whole process — falling back to the
    # slow torch gated-delta-rule path (issue #4). Re-priming the caches here
    # pins them to the real CUDA state so the subsequent masked import still
    # binds the fast path. No-op when the packages aren't installed; the
    # availability call is a lightweight `torch.cuda.is_available()` (set
    # PRISMAQUANT_MASK_CUDA_DURING_META_INIT=0 to skip the mask entirely on a
    # pathologically-wedged UVM where even that probe is slow).
    try:
        from transformers.utils import import_utils as _tiu
        for _avail in ("is_flash_linear_attention_available",
                       "is_causal_conv1d_available"):
            _f = getattr(_tiu, _avail, None)
            if _f is None:
                continue
            if hasattr(_f, "cache_clear"):
                _f.cache_clear()
            _f()  # prime with CUDA visible (result cached for the process)
    except Exception:
        pass

    # Pin fla's OWN module-level device detection too. fla.utils computes
    # `device`/`device_platform`/`device_torch_lib` from triton's driver target
    # at import; if that first import lands inside this mask it caches CPU and
    # the gated-delta-rule autocast wrapper later crashes on `torch.cpu.device`
    # (the linear-attn fast path on Qwen3.5/3.6). Import it here, CUDA visible,
    # so the detection caches the real device for the process. Needs a writable
    # TRITON_CACHE_DIR — /home/rob/.triton/cache can be root-owned from docker
    # runs, which makes triton's compile cache unwritable and silently rolls fla
    # back to CPU; point TRITON_CACHE_DIR at a user-owned dir if so.
    try:
        import fla.utils  # noqa: F401  (device detection cached at import)
    except Exception:
        pass

    old_is_available = torch.cuda.is_available
    old_device_count = torch.cuda.device_count
    old_current_device = torch.cuda.current_device
    torch.cuda.is_available = lambda: False  # type: ignore[assignment]
    torch.cuda.device_count = lambda: 0  # type: ignore[assignment]
    torch.cuda.current_device = lambda: 0  # type: ignore[assignment]
    try:
        print(f"{log_prefix} masking torch.cuda queries during meta init",
              flush=True)
        yield
    finally:
        torch.cuda.is_available = old_is_available  # type: ignore[assignment]
        torch.cuda.device_count = old_device_count  # type: ignore[assignment]
        torch.cuda.current_device = old_current_device  # type: ignore[assignment]


def _resolve_declared_model_cls(config, default_cls):
    """Return the transformers class named by `config.architectures[0]`
    if importable, else `default_cls`. Used to bypass
    `AutoModelForCausalLM`'s silent text-only downgrade for multimodal
    umbrella configs (e.g. Qwen3_5MoeConfig → Qwen3_5MoeForCausalLM
    text-only, which drops `model.visual.*`)."""
    from prismaquant.model_runtime import initialize_model_runtime
    initialize_model_runtime()
    try:
        import transformers
        arch_names = getattr(config, "architectures", None) or []
        if arch_names and hasattr(transformers, arch_names[0]):
            return getattr(transformers, arch_names[0])
    except Exception:
        pass
    return default_cls


def _auto_causal_lm_can_resolve(config) -> bool:
    """Would `AutoModelForCausalLM.from_config(config)` find a class?

    Asks the same two questions `_BaseAutoModelClass.from_config` asks
    itself (transformers 5.6, `auto_factory.py`): is there remote code
    (`config.auto_map["AutoModelForCausalLM"]`), or is `type(config)` a
    key of `AutoModelForCausalLM._model_mapping`? Deriving the answer
    from the mapping the call itself consults — rather than from a list
    of known-wrapper class names — means anything PrismaQuant registered
    (`prismaquant/vendored`) or any config class transformers gains later
    is handled without an edit here.

    Config-only: resolves nothing and instantiates nothing.
    """
    from transformers import AutoModelForCausalLM

    auto_map = getattr(config, "auto_map", None) or {}
    if "AutoModelForCausalLM" in auto_map:
        # from_config takes its dynamic-module branch; the static mapping
        # is irrelevant there.
        return True
    try:
        # `_model_mapping` is `MODEL_FOR_CAUSAL_LM_MAPPING`; going through
        # the class attribute is what `from_config` does, so the answer
        # cannot drift from the call.
        return type(config) in AutoModelForCausalLM._model_mapping
    except Exception:
        return False


def _config_rebuilt_as(config_cls, config):
    """Rebuild `config_cls` from the TOP-LEVEL keys of a staged config.

    `stage_text_only` lifts every `text_config` key to the top level,
    drops the nested multimodal sub-configs, and rewrites
    `architectures`; after it runs, the top level *is* the text model's
    authoritative schema (that lift is exactly why `Gemma4TextConfig`
    loads correctly for the families whose profile promotes the inner
    `model_type`). The nested sub-config object still hanging off a
    wrapper config at that point is *default-constructed* and must not be
    used as a value source — verified on an Ovis2-shaped staged config,
    where `config.text_config.hidden_size` reads 4096 (the class default)
    while the checkpoint's real 64 sits at the top level.

    Remove the wrapper's declared sub-configs and model type. Pass the
    remaining top-level values to the target config class.
    """
    raw = config.to_dict()
    for sub_key in set(getattr(type(config), "sub_configs", None) or {}):
        raw.pop(sub_key, None)
    raw.pop("model_type", None)
    return config_cls.from_dict(raw)


def _resolve_text_only_skeleton(config, *, log_prefix: str = "[streaming]"):
    """Return `(config, model_cls)` for a top-level config that
    `AutoModelForCausalLM` cannot resolve — i.e. a vision-language
    *wrapper* config on the TEXT-ONLY path (issue #12: MiniMax-M3's
    `MiniMaxM3VLConfig` is rejected while the accepted list in the very
    same error names `MiniMaxM3VLTextConfig`).

    Preference order, and why:

    1. **The config's own text sub-config class.** Text-only means we
       want the body and nothing else: building the declared VL
       architecture here would wire a tower of never-materialized meta
       tensors into the module tree — which the "head buffers left on
       meta" sweep in `_build_streaming_context` is right to reject —
       and would cost tower memory the moment anything did materialize
       it. The text sub-config produces exactly the module tree the
       plain-text path produces.
    2. **The declared architecture** (`config.architectures[0]`, the
       mechanism the multimodal construction already trusts), built against
       *its own* `config_class` rather than the wrapper config. This is
       the answer when staging's `ForConditionalGeneration →
       ForCausalLM` rewrite lands on a real text-only class that simply
       is not registered under the wrapper config class. Note it is
       frequently a dead end for VL wrappers, because the rewritten name
       does not exist (`Ovis2ForCausalLM`, verified absent from
       transformers 5.6) — which is the second reason it is not first.

    A registered `ModelProfile` can pre-empt all of this at staging time
    by promoting the inner `model_type`
    (`stage_text_only_promote_inner_model_type`, as Gemma 4 does), in
    which case `AutoConfig` hands back the text config class directly and
    this function is never reached.

    Raises `RuntimeError` naming every attempt when nothing resolves.
    """
    from transformers import AutoModelForCausalLM

    wrapper = type(config).__name__
    tried: list[str] = []

    # 1. text sub-config class
    text_cfg_cls = None
    try:
        sub = config.get_text_config()
        if sub is not None and sub is not config:
            text_cfg_cls = type(sub)
    except Exception as e:  # get_text_config() raises on ambiguity
        tried.append(f"{wrapper}.get_text_config() raised {e!r}")
    if text_cfg_cls is None:
        text_cfg_cls = (getattr(type(config), "sub_configs", None)
                        or {}).get("text_config")
    if text_cfg_cls is None:
        tried.append(f"{wrapper} exposes no text sub-config")
    else:
        try:
            text_cfg = _config_rebuilt_as(text_cfg_cls, config)
        except Exception as e:
            tried.append(f"rebuilding {text_cfg_cls.__name__} from the "
                         f"staged top-level config raised {e!r}")
        else:
            if _auto_causal_lm_can_resolve(text_cfg):
                print(f"{log_prefix} {wrapper} is not a CausalLM config; "
                      f"building the text-only skeleton from its text "
                      f"sub-config {text_cfg_cls.__name__} "
                      f"(no visual tower on the text-only path)",
                      flush=True)
                return text_cfg, AutoModelForCausalLM
            tried.append(f"text sub-config {text_cfg_cls.__name__} is also "
                         "absent from AutoModelForCausalLM's mapping")

    # 2. declared architecture, built against its own config class
    declared = _resolve_declared_model_cls(config, None)
    if declared is None:
        tried.append("declared architectures "
                     f"{list(getattr(config, 'architectures', None) or [])} "
                     "are not importable from transformers")
    else:
        decl_cfg_cls = getattr(declared, "config_class", None)
        if decl_cfg_cls is None or isinstance(config, decl_cfg_cls):
            decl_cfg = config
        else:
            try:
                decl_cfg = _config_rebuilt_as(decl_cfg_cls, config)
            except Exception as e:
                tried.append(f"rebuilding {decl_cfg_cls.__name__} for "
                             f"declared {declared.__name__} raised {e!r}")
                decl_cfg = None
        if decl_cfg is not None:
            print(f"{log_prefix} {wrapper} is not a CausalLM config; "
                  f"building the text-only skeleton from declared "
                  f"architecture {declared.__name__} "
                  f"(config {type(decl_cfg).__name__})", flush=True)
            return decl_cfg, declared

    raise RuntimeError(
        f"{log_prefix} cannot build a text-only skeleton: "
        f"AutoModelForCausalLM has no model class for {wrapper} "
        f"(model_type={getattr(config, 'model_type', None)!r}), and no "
        "fallback resolved either. Tried: " + "; ".join(tried) + ". "
        "Fix by registering a ModelProfile whose "
        "stage_text_only_promote_inner_model_type()/"
        "stage_text_only_strip_keys() stage a config this transformers "
        "build can load as a text CausalLM.")


def _skeleton_config_and_class(config, *, multimodal: bool,
                               log_prefix: str = "[streaming]"):
    """Pick the `(config, model_cls)` pair `_build_streaming_context`
    instantiates the empty skeleton from.

    `model_cls is AutoModelForCausalLM` means "let the auto class
    resolve it" — the historical path, returned unchanged (same config
    object) for every config the auto class can resolve, which is every
    plain text model.
    """
    from transformers import AutoModelForCausalLM

    if multimodal:
        # Declared arch so the visual tower materializes — unchanged.
        return config, _resolve_declared_model_cls(config,
                                                   AutoModelForCausalLM)
    if _auto_causal_lm_can_resolve(config):
        return config, AutoModelForCausalLM
    # Text-only path, wrapper (e.g. vision-language) top-level config.
    return _resolve_text_only_skeleton(config, log_prefix=log_prefix)


def load_streaming_auto_config(source_model: str, staged_model: str, *,
                               local_files_only: bool = False, trust_remote_code: bool = True,
                               source_authentication=None):
    """Keep stock HF config loading behind one streaming input boundary."""
    from .checkpoint_read_scope import bound_checkpoint_for
    from prismaquant.model_runtime import initialize_model_runtime
    initialize_model_runtime()
    from transformers import AutoConfig

    options = {"local_files_only": True} if local_files_only else {}
    from prismaquant.staged_tier_policy import active_policy

    config_path = Path(source_model) / "config.json"
    if source_authentication is not None:
        if Path(source_model).resolve() != Path(staged_model).resolve():
            raise RuntimeError("authenticated AutoConfig cannot reread a separate staged directory")
        raw = json.dumps(source_authentication.read_json(config_path)).encode("utf-8")
        return load_streaming_config_from_bytes(source_model, raw, trust_remote_code=trust_remote_code)
    owner = bound_checkpoint_for(config_path)
    if owner is not None:
        staged_config = Path(staged_model) / "config.json"
        raw = (owner.metadata["config.json"] if bound_checkpoint_for(staged_config) is owner
               else staged_config.read_bytes())
        return load_streaming_config_from_bytes(staged_model, raw, trust_remote_code=trust_remote_code)
    if active_policy() is None or Path(source_model).resolve() != Path(staged_model).resolve():
        return AutoConfig.from_pretrained(
            staged_model, trust_remote_code=trust_remote_code, **options)

    from prismaquant.staged_whole_file import read_staged_source_metadata_bytes

    raw = read_staged_source_metadata_bytes(
        config_path, label="streaming AutoConfig input")
    return load_streaming_config_from_bytes(source_model, raw)


def load_streaming_config_from_bytes(source_model, raw, *, reserve_bytes=None, trust_remote_code=False):
    """The existing stock AutoConfig adapter over verified config bytes."""
    from .checkpoint_read_scope import require_single_checkpoint_config
    from prismaquant.model_runtime import initialize_model_runtime
    initialize_model_runtime()
    from transformers import AutoConfig
    from tempfile import NamedTemporaryFile

    if not isinstance(raw, bytes):
        raise ValueError("streaming AutoConfig requires immutable config bytes")
    config_dict = json.loads(raw)
    require_single_checkpoint_config(config_dict)
    auto_map = config_dict.get("auto_map", {})
    if not trust_remote_code and isinstance(auto_map, dict) and auto_map.get("AutoConfig"):
        raise RuntimeError("undeclared dynamic AutoConfig execution is unsupported")

    if reserve_bytes is not None:
        reserve_bytes(len(raw))
    if config_dict.get("model_type") == "kimi_k2" and config_dict.get("architectures") == ["DeepseekV3ForCausalLM"]:
        # Transformers has no K2 AutoConfig entry. Its checkpoint declares the stock DeepSeek decoder.
        from transformers import DeepseekV3Config
        return DeepseekV3Config.from_dict(config_dict)
    with NamedTemporaryFile(suffix=".json") as config:
        config.write(raw)
        config.flush()
        return AutoConfig.from_pretrained(
            source_model, trust_remote_code=trust_remote_code, local_files_only=True,
            _configuration_file=config.name)


def _streaming_auto_model_options(config):
    """The input execution policy for the stock streaming auto-class route."""
    from .staged_tier_policy import active_policy

    if active_policy() is None:
        from .model_profiles import profile_from_config
        return {"trust_remote_code": profile_from_config(config).trust_remote_code}
    auto_map = getattr(config, "auto_map", None) or {}
    if "AutoModelForCausalLM" in auto_map:
        raise RuntimeError(
            "undeclared dynamic AutoModelForCausalLM execution is unsupported")
    return {"trust_remote_code": False}


def build_streaming_skeleton(config, *, multimodal: bool,
                             log_prefix: str = "[streaming]",
                             attn_implementation: str | None = None):
    """Construct the actual streaming model on meta, without loading weights."""
    from prismaquant.model_runtime import initialize_model_runtime
    initialize_model_runtime()
    from transformers import AutoModelForCausalLM

    config, model_cls = _skeleton_config_and_class(
        config, multimodal=multimodal, log_prefix=log_prefix)
    attention_kwargs = ({"attn_implementation": attn_implementation}
                        if attn_implementation is not None else {})
    if getattr(config, "model_type", None) in {"qwen4_moe", "qwen4_moe_text", "deepseek_v3", "kimi_k2"}:
        # The capture hooks identify each expert by its F.linear weight view.
        attention_kwargs["experts_implementation"] = "eager"
    auto_options = (_streaming_auto_model_options(config)
                    if model_cls is AutoModelForCausalLM else {})
    with _mask_cuda_queries_during_meta_init(log_prefix):
        with init_empty_weights():
            if model_cls is AutoModelForCausalLM:
                return AutoModelForCausalLM.from_config(
                    config, **auto_options, **attention_kwargs)
            return model_cls._from_config(config, **attention_kwargs)
