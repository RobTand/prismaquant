"""Read and match the declarative checkpoint profiles."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
import json
from pathlib import Path
import re
from typing import Any

from .contract_checks import _optional_str

_SPEC_DIR = Path(__file__).resolve().parent / "model_profiles/specs"


def read_structure_document(profile_name: str) -> str | None:
    try:
        return (_SPEC_DIR / f"{profile_name}.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


def structure_spec_ids() -> tuple[str, ...]:
    return tuple(sorted(path.name.removesuffix(".json") for path in _SPEC_DIR.iterdir()
                        if path.name.endswith(".json") and not path.name.startswith("_")))


MATCH_KEYS = frozenset({
    "model_type",             # exact strings
    "architectures",          # fnmatch globs (an exact name is a valid glob)
    "architectures_exclude",  # fnmatch globs; any hit vetoes the whole match
})

# `priority` orders detection: LOWER is consulted first, like a sort rank.
# Built-in profiles declare 100..199 in `registry.py`'s historical list order;
# `ModelProfile.priority` defaults to 0 so a third-party `register_profile()`
# still wins outright (the documented insert-at-front contract).  A spec that
# declares no priority resolves after every Python profile.
SPEC_DEFAULT_PRIORITY = 1000


def checkpoint_structure_document(config, text):
    """Select a profile document using only the authenticated config."""
    docs = (json.loads(read_structure_document(name)) for name in structure_spec_ids())
    for doc in sorted(docs, key=lambda value: value.get("priority", SPEC_DEFAULT_PRIORITY)):
        match = SpecMatch.from_dict(doc.get("match"))
        if not match.claims(config.get("model_type"), config.get("architectures")):
            continue
        if all(
            (not value.get("model_type") or match.claims(value["model_type"], ()))
            and all(match.claims(None, (arch,)) for arch in value.get("architectures") or ())
            for value in (config, text)
        ):
            return doc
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
