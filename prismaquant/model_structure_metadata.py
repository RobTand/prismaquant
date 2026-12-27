"""Read and match the declarative checkpoint profiles."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from fnmatch import fnmatchcase
from functools import cache, lru_cache
import json
import os
import re
from typing import Any

from .contract_checks import Contract, _optional_str
from .dag_federated_contracts import VendoredPromptEncoderPin

_SPEC_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "model_profiles/specs")
_DEFAULT_SPEC_DIR = _SPEC_DIR


def read_structure_document(profile_name: str) -> str | None:
    try:
        with open(os.path.join(_SPEC_DIR, f"{profile_name}.json"), encoding="utf-8") as source:
            return source.read()
    except FileNotFoundError:
        return None


def structure_spec_ids() -> tuple[str, ...]:
    return tuple(sorted(name.removesuffix(".json") for name in os.listdir(_SPEC_DIR)
                        if name.endswith(".json") and not name.startswith("_")))


MATCH_KEYS = frozenset({
    "model_type",             # exact strings
    "model_type_exclude",
    "architectures",          # fnmatch globs (an exact name is a valid glob)
    "architectures_exclude",  # fnmatch globs; any hit vetoes the whole match
})

# `priority` orders detection: LOWER is consulted first, like a sort rank.
# Built-in profiles declare 100..199 in `registry.py`'s historical list order;
# `ModelProfile.priority` defaults to 0 so a third-party `register_profile()`
# still wins outright (the documented insert-at-front contract).  A spec that
# declares no priority resolves after every Python profile.
SPEC_DEFAULT_PRIORITY = 1000


def _load_documents():
    docs = (json.loads(read_structure_document(name)) for name in structure_spec_ids())
    return tuple((SpecMatch.from_dict(doc.get("match")), doc)
                 for doc in sorted(docs, key=lambda value: value.get("priority", SPEC_DEFAULT_PRIORITY)))


_default_documents = cache(_load_documents)


def _documents():
    return _default_documents() if os.fspath(_SPEC_DIR) == _DEFAULT_SPEC_DIR else _load_documents()


def vendored_prompt_encoder_pin(document: Mapping[str, Any]) -> VendoredPromptEncoderPin:
    """Only the installed profile can supply a source pin."""
    check = Contract(prefix="vendored_prompt_encoder: ")
    pin = check.exact_mapping(document.get("vendored_prompt_encoder"), where="pin",
                              keys={"vendored_module_path", "upstream_sha256"})
    return VendoredPromptEncoderPin(document["id"], document["prompt_encoder"]["module_path"], **pin)


def structure_match(profile_name):
    return next(match for match, doc in _documents() if doc.get("id") == profile_name)


def checkpoint_structure_document(config, text):
    """Select a profile document using only the authenticated config."""
    for match, doc in _documents():
        if not match.claims(config.get("model_type"), config.get("architectures")):
            continue
        if all(
            (not value.get("model_type") or match.claims(value["model_type"], ()))
            and all(match.claims(None, (arch,)) for arch in value.get("architectures") or ())
            for value in (config, text)
        ):
            from copy import deepcopy
            return deepcopy(doc)
        break
    return None


@dataclass(frozen=True)
class SpecMatch:
    """Declarative detection predicate — the spec form of ``matches()``.

    Verdict: an ``architectures_exclude`` hit vetoes unconditionally; otherwise
    the profile claims the config when ``model_type`` matches exactly OR any
    declared architecture glob matches any declared architecture.
    """

    model_type: tuple[str, ...] = ()
    architectures: tuple[str, ...] = ()
    architectures_exclude: tuple[str, ...] = ()
    model_type_exclude: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> "SpecMatch":
        payload = payload or {}
        unknown = sorted(set(payload) - MATCH_KEYS)
        if unknown:
            raise ValueError(
                f"unsupported model-structure match keys: {unknown}; "
                f"vocabulary is {sorted(MATCH_KEYS)}"
            )
        return cls(
            model_type=tuple(str(v) for v in payload.get("model_type", ())),
            model_type_exclude=tuple(payload.get("model_type_exclude", ())),
            architectures=tuple(str(v) for v in payload.get("architectures", ())),
            architectures_exclude=tuple(
                str(v) for v in payload.get("architectures_exclude", ())
            ),
        )

    @property
    def declared(self) -> bool:
        return bool(self.model_type or self.architectures)

    def claims(
        self,
        model_type: str | None,
        architectures: Iterable[str] | None,
    ) -> bool:
        archs = [str(a) for a in (architectures or ())]
        if any(fnmatchcase(model_type or "", pattern) for pattern in self.model_type_exclude):
            return False
        for pattern in self.architectures_exclude:
            if any(fnmatchcase(arch, pattern) for arch in archs):
                return False
        if model_type and str(model_type) in self.model_type:
            return True
        for pattern in self.architectures:
            if any(fnmatchcase(arch, pattern) for arch in archs):
                return True
        return False


@dataclass(frozen=True)
class ServingSpec:
    text_only_engine_args: tuple[str, ...] | None = None
    vision_architectures: tuple[str, ...] = ()
    mtp_speculative_tokens: int = 1
    require_tokenizer_mode_hf: bool = False
    require_engram_disk_offload_on_cuda: bool = False
    require_mtp_wire_lookup: bool = False


@dataclass(frozen=True)
class LoaderAssetsSpec:
    require_native_processor: bool = True
    require_video_preprocessor: bool = False


def _capability_block(cls, payload, key):
    check = Contract(prefix=f"{key}.")
    values = dict(check.mapping(payload.get(key, {}), where=key))
    check.require(values.keys() <= {f.name for f in fields(cls)}, f"unsupported {key} keys")
    for name, value in values.items():
        if name == "mtp_speculative_tokens":
            check.integer(value, where=name, minimum=1)
        elif name in ("text_only_engine_args", "vision_architectures"):
            check.require(isinstance(value, list), f"{name} must be a list")
            values[name] = tuple(check.string(v, where=name) for v in value)
        else:
            check.require(type(value) is bool, f"{name} must be a boolean")
    return cls(**values)


@dataclass(frozen=True, kw_only=True)
class CheckpointCapabilities:
    """The subset of the structure spec that the catalog can read without torch."""

    serving: ServingSpec = ServingSpec()
    loader_assets: LoaderAssetsSpec = LoaderAssetsSpec()
    optional_components: tuple[tuple[str, tuple[str, ...]], ...] | None = None
    lm_head_name: str | None = None
    embedding_name: str | None = None
    reference_impl_files: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, payload):
        check = Contract()
        files = payload.get("reference_impl_files", [])
        check.require(isinstance(files, list), "reference_impl_files must be an array")
        for name in files:
            check.absolute_posix_path("/" + check.string(name, where="reference_impl_files"), where="reference_impl_files")
        check.require(len(files) == len(set(files)), "duplicate reference_impl_files")
        shards = payload.get("shard_regexes", {})
        components = None
        if "optional_components" in shards:
            groups = check.mapping(shards["optional_components"], where="optional_components")
            check.require(groups.keys() <= {"vision", "mtp"}, "unknown optional_components")
            seen = []
            for name, prefixes in groups.items():
                check.require(isinstance(prefixes, list) and prefixes, f"invalid optional_components.{name}")
                for prefix in prefixes:
                    check.string(prefix, where=name)
                    check.require(not any(p.startswith(prefix) or prefix.startswith(p) for p in seen),
                                  "overlapping optional_components")
                    seen.append(prefix)
            components = tuple((name, tuple(prefixes)) for name, prefixes in groups.items())
        return cls(reference_impl_files=tuple(files), serving=_capability_block(ServingSpec, payload, "serving"),
                   loader_assets=_capability_block(LoaderAssetsSpec, payload, "loader_assets"),
                   optional_components=components, lm_head_name=_optional_str(shards.get("lm_head_name")),
                   embedding_name=_optional_str(shards.get("embedding_name")))


def checkpoint_capabilities(config):
    """Cache results by checkpoint identity for the shipped profiles."""
    text = config.get("text_config", config)
    resolve = _default_capabilities if os.fspath(_SPEC_DIR) == _DEFAULT_SPEC_DIR else _capabilities
    return resolve(config.get("model_type"), tuple(config.get("architectures") or ()),
                   text.get("model_type"), tuple(text.get("architectures") or ()))


def _capabilities(model_type, architectures, text_type, text_architectures):
    doc = checkpoint_structure_document(dict(model_type=model_type, architectures=architectures),
                                        dict(model_type=text_type, architectures=text_architectures))
    return CheckpointCapabilities.from_dict(doc or {})


_default_capabilities = lru_cache(maxsize=128)(_capabilities)


def _declared_capabilities():
    return tuple(CheckpointCapabilities.from_dict(doc) for _, doc in _documents())


_default_declared_capabilities = cache(_declared_capabilities)


def declared_checkpoint_capabilities():
    if os.fspath(_SPEC_DIR) == _DEFAULT_SPEC_DIR:
        return _default_declared_capabilities()
    return _declared_capabilities()


@dataclass(frozen=True)
class NameRewriteRule:
    """One declarative name rewrite.

    Supported forms:
      - exact replacement: ``{"exact": "lm_head", "replace": "head"}``
      - prefix replacement: ``{"prefix": "model.", "replace": ""}``
      - strip/add prefix: ``{"strip_prefix": "a.", "add_prefix": "b."}``
      - regex substitution: ``{"regex": "...", "replace": "..."}``

    Rules are applied in file order.  ``stop`` ends the rule chain after a
    match, which is useful for top-level names that should not flow through
    later generic regexes.
    """

    exact: str | None = None
    prefix: str | None = None
    strip_prefix: str | None = None
    regex: str | None = None
    replace: str = ""
    add_prefix: str = ""
    stop: bool = False

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "NameRewriteRule":
        return cls(
            exact=_optional_str(payload.get("exact")),
            prefix=_optional_str(payload.get("prefix")),
            strip_prefix=_optional_str(payload.get("strip_prefix")),
            regex=_optional_str(payload.get("regex")),
            replace=str(payload.get("replace", "")),
            add_prefix=str(payload.get("add_prefix", "")),
            stop=bool(payload.get("stop", False)),
        )

    def apply(self, name: str) -> tuple[str, bool]:
        if self.exact is not None:
            if name != self.exact:
                return name, False
            return self.replace, True
        if self.prefix is not None:
            if not name.startswith(self.prefix):
                return name, False
            return self.replace + name[len(self.prefix):], True
        if self.strip_prefix is not None:
            if not name.startswith(self.strip_prefix):
                return name, False
            return self.add_prefix + name[len(self.strip_prefix):], True
        if self.regex is not None:
            new_name, n_subs = re.subn(self.regex, self.replace, name)
            return new_name, n_subs > 0
        return name, False


def apply_name_rewrites(name: str, rules: Iterable[NameRewriteRule]) -> str:
    out = str(name)
    for rule in rules:
        out_next, matched = rule.apply(out)
        out = out_next
        if matched and rule.stop:
            break
    return out
