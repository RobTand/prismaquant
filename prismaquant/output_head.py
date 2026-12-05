"""Checkpoint identity and selectable formats for the output head."""
from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .recipe_names import recipe_owner_name

GLM5_NEXT_CHECKPOINT_HEAD = "lm_head"
GLM5_NEXT_SERVING_HEAD = "language_model.lm_head"


def is_glm5_next(model_type, architectures) -> bool:
    return model_type in ("glm5_next", "glm5_next_text") or any(
        arch.startswith("Glm5Next") for arch in architectures or ())


def _cfg_sections(cfg: Any) -> list[Any]:
    """The config and its text sub-config (VL wrappers declare the tie on
    both, but some declare it only on the text config)."""
    out = [cfg]
    if isinstance(cfg, dict):
        sub = cfg.get("text_config")
    else:
        sub = getattr(cfg, "text_config", None)
    if sub is not None:
        out.append(sub)
    return out


def config_declares_tied_embeddings(cfg: Any) -> bool:
    """True when `tie_word_embeddings` is declared on the config or on its
    `text_config`. Accepts an HF config object or the raw config dict."""
    for section in _cfg_sections(cfg):
        if isinstance(section, dict):
            value = section.get("tie_word_embeddings")
        else:
            value = getattr(section, "tie_word_embeddings", None)
        if value is True:
            return True
    return False


def checkpoint_config(model_path) -> dict:
    from .checkpoint_read_scope import bound_checkpoint_for

    path = Path(model_path) / "config.json"
    owner = bound_checkpoint_for(path)
    try:
        config = json.loads(path.read_text() if owner is None else owner.metadata.get(path.name, b"{}"))
        return config if isinstance(config, dict) else {}
    except (OSError, ValueError):
        return {}


def output_head_aliases(profile) -> frozenset[str]:
    names = getattr(profile, "output_head_names", None)
    if names is not None:
        return names()
    source_name = getattr(profile, "lm_head_name", lambda: "lm_head")()
    return frozenset((source_name, "lm_head"))


def is_lm_head_name(name: object, profile) -> bool:
    return str(name).removesuffix(".weight") in output_head_aliases(profile)


def parse_allow_pinned(value: str | Iterable[str] | None) -> tuple[str, ...]:
    """Normalize the comma-separated profile pin lift syntax."""
    if value is None:
        return ()
    raw = value.split(",") if isinstance(value, str) else value
    return tuple(str(item).strip() for item in raw if str(item).strip())


def remaining_profile_pins(profile, *, allow_pinned=None) -> tuple[str, ...]:
    tokens = parse_allow_pinned(allow_pinned)
    return tuple(dict.fromkeys(
        pin for pin in (name.removesuffix(".weight") for name in profile.pinned_names())
        if not any(token in pin for token in tokens)
    ))


def assignment_profile_pins(explicit_ignore, profile, allocator_meta, *, allow_pinned=None) -> set[str]:
    """Read profile pins and the historical recipe's output head policy."""
    meta = allocator_meta or {}
    if "profile_pins" in meta:
        pins = meta["profile_pins"]
        if not isinstance(pins, list) or any(not isinstance(pin, str) or not pin for pin in pins):
            raise ValueError("Recipe profile_pins must contain nonempty strings")
        if explicit_ignore is not None:
            measured = {recipe_owner_name(pin, profile) for pin in pins}
            if {recipe_owner_name(pin, profile) for pin in explicit_ignore} != measured:
                raise ValueError("Explicit ignore differs from the measured profile pins")
        return set(pins)
    if explicit_ignore is not None:
        return set(explicit_ignore)
    if profile is None:
        return set()
    if allow_pinned is not None:
        return set(remaining_profile_pins(profile, allow_pinned=allow_pinned))
    mode = str(meta.get("lm_head_mode") or "")
    fmt = str(meta.get("lm_head_format") or "BF16").strip().upper()
    lift_head = mode == "dp" or (mode == "fixed" and fmt != "BF16")
    return {name.removesuffix(".weight") for name in profile.pinned_names()
            if not (lift_head and is_lm_head_name(name, profile))}


def source_head_shards(model_path, profile) -> dict[str, list[str]]:
    """Read the source inventory for the exact output-head aliases."""
    src = Path(model_path)
    index = src / "model.safetensors.index.json"
    shards: dict[str, list[str]] = {}
    if index.is_file():
        for name, shard in json.loads(index.read_text())["weight_map"].items():
            if name.endswith(".weight") and is_lm_head_name(name, profile):
                shards.setdefault(shard, []).append(name)
    else:
        from safetensors import safe_open

        for shard in sorted(src.glob("*.safetensors")):
            with safe_open(str(shard), framework="pt") as sf:
                names = [name for name in sf.keys()
                         if name.endswith(".weight") and is_lm_head_name(name, profile)]
            if names:
                shards[shard.name] = names
    return shards


def independent_output_head(model_path, profile):
    if model_path is None:
        return None
    config = checkpoint_config(model_path)
    text = config.get("text_config", config)
    if (not isinstance(text, dict) or text.get("tie_word_embeddings") is not False
            or config.get("tie_word_embeddings", False) is not False):
        return None
    shards = source_head_shards(model_path, profile)
    if sum(map(len, shards.values())) != 1:
        return None
    return config, shards


def native_output_head_formats(model_path, profile) -> frozenset[str]:
    head = independent_output_head(model_path, profile)
    if head is not None and profile.compressed_tensors_output_head_reachable(head[0]):
        return frozenset(("BF16", "FP8_E4M3"))
    return frozenset()


def output_head_shares_storage(model) -> bool:
    get_out = getattr(model, "get_output_embeddings", None)
    get_in = getattr(model, "get_input_embeddings", None)
    out = getattr(get_out(), "weight", None) if callable(get_out) else None
    inp = getattr(get_in(), "weight", None) if callable(get_in) else None
    return out is not None and (out is inp or (
        inp is not None and not out.is_meta and not inp.is_meta
        and out.untyped_storage().data_ptr() == inp.untyped_storage().data_ptr()))


def filter_output_head_render_menu(formats_by_unit, model, profile, head_formats, *, strict):
    """Remove illegal head renders before building a cache or reading activations."""
    if head_formats is None:
        return formats_by_unit
    admissible = frozenset() if output_head_shares_storage(model) else head_formats
    result = {}
    for name, formats in formats_by_unit.items():
        if is_lm_head_name(name, profile):
            legal = tuple(fmt for fmt in formats if fmt in admissible)
            if strict and formats != legal:
                raise ValueError(f"{name}: requested output head format has no serving route: {formats}")
            formats = legal
        if formats:
            result[name] = formats
    return result
