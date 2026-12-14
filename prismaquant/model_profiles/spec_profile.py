"""Use the JSON match, naming and fusion rules when no Python profile owns the spec."""
from __future__ import annotations

from collections.abc import Iterable
from fnmatch import fnmatchcase
import json
from pathlib import Path

from .base import ModelProfile
from .structure import ModelStructureSpec, apply_name_rewrites


class SpecMatchProfile(ModelProfile):
    """A concrete profile whose predicate and structure both come from JSON."""

    def __init__(self, spec: ModelStructureSpec) -> None:
        super().__init__()
        self._spec = spec
        # The spec is already in hand: short-circuit the name-keyed lookup in
        # `ModelProfile.structure_spec()` so this profile cannot bind a
        # different file than the one it was constructed from.
        self._structure_spec = spec
        self._structure_spec_loaded = True
        self.priority = int(spec.priority)
        self.file_backed_tables = spec.file_backed_tables

    def register_vendored_modeling(self) -> None:
        from ..vendored.registration import PROFILE_REGISTRATIONS

        if register := PROFILE_REGISTRATIONS.get(self.name):
            register()
            self.trust_remote_code = False

    # ------------------------------------------------------------
    # Identity + match
    # ------------------------------------------------------------
    @classmethod
    def matches(cls, model_type: str, architectures: list[str]) -> bool:
        """Never claims at class level.

        The predicate belongs to an *instance's* spec, so there is no
        meaningful class-level answer. Registry resolution asks instances via
        :meth:`claims`; returning False here keeps the abstract contract
        honest instead of guessing.
        """
        return False

    def claims(
        self,
        model_type: str | None,
        architectures: Iterable[str] | None,
    ) -> bool:
        """Evaluate this spec's `match` block against an HF config."""
        return self._spec.match.claims(model_type, architectures)

    def _declare_config_document(self, config: dict | None) -> None:
        super()._declare_config_document(config)
        if not config or not self._spec.pact.declared:
            return
        text = config.get("text_config", config)
        dense = text.get("first_k_dense_replace")
        if dense is not None and (type(dense) is not int or dense != self.pact_dense_layer_end()):
            raise ValueError(f"{self.name}: first_k_dense_replace differs from the PACT scope")
        if "num_hidden_layers" not in text:
            return
        prefix = self._spec.mtp_source_prefix
        depth = text.get("num_nextn_predict_layers", 0)
        appended = prefix and prefix.startswith(self.body_layer_prefix() + ".")
        if type(depth) is not int or (depth < 1 if prefix else depth != 0) or (appended and depth != 1):
            raise ValueError(f"{self.name}: num_hidden_layers and num_nextn_predict_layers conflict with the draft scope")
        if prefix and (prefix not in self._spec.passthrough_prefixes or not prefix.endswith(".")
                       or appended and prefix != f"{self.body_layer_prefix()}.{self.pact_layer_count(config)}."):
            raise ValueError(f"{self.name}: num_hidden_layers conflicts with draft prefix {prefix}")

    def checkpoint_to_live_name(self, ckpt_key: str, *, multimodal: bool = False) -> str | None:
        if self._spec.mtp_source_prefix and ckpt_key.startswith(self._spec.mtp_source_prefix):
            return None
        if not multimodal and (ckpt_key.endswith(self._spec.text_only_strip_suffixes)
                               or any(ckpt_key.startswith(prefixes) for _, prefixes in self._spec.optional_components or ())):
            return None
        name = super().checkpoint_to_live_name(ckpt_key, multimodal=multimodal)
        if name is None:
            return None
        suffix = self._spec.scale_suffix
        if suffix and name.endswith(suffix) and not self._file_backed(name.removesuffix(suffix)):
            return None
        return apply_name_rewrites(name, self._spec.checkpoint_to_live)

    def _file_backed(self, name):
        return any(fnmatchcase(name, pattern) for pattern in self.file_backed_tables or ())

    def live_output_head_name(self):
        return self.checkpoint_to_live_name(self.lm_head_name() + ".weight").removesuffix(".weight")

    def fp8_scale_pairs(self, model_path, *, raw_weight_map=None):
        suffix = self._spec.scale_suffix
        if not suffix:
            return None
        if raw_weight_map is None:
            index = Path(model_path) / "model.safetensors.index.json"
            single = Path(model_path) / "model.safetensors"
            if index.exists():
                raw_weight_map = json.loads(index.read_bytes())["weight_map"]
            else:
                from safetensors import safe_open
                with safe_open(single, framework="pt", device="cpu") as reader:
                    raw_weight_map = dict.fromkeys(reader.keys(), single.name)
        pairs = {}
        for key, shard in raw_weight_map.items():
            if key.endswith(suffix) and not self._file_backed(stem := key.removesuffix(suffix)):
                if live := self.checkpoint_to_live_name(stem + ".weight"):
                    if stem + ".weight" not in raw_weight_map:
                        raise ValueError(f"{key} has no weight sibling")
                    pairs[live] = str(Path(model_path) / shard), key
        return pairs

    @property
    def spec(self) -> ModelStructureSpec:
        """The bound spec (registry re-instantiates from it per resolution)."""
        return self._spec

    @property
    def name(self) -> str:
        return self._spec.id

    def vllm_architecture_class(self) -> str | None:
        # Tier 1 (vLLM `packed_modules_mapping` / `hf_to_vllm_mapper`
        # auto-derivation) is not spec-expressible; a spec-only architecture
        # declares `fused_groups` and `naming` instead.
        return None

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"SpecMatchProfile({self._spec.id!r}, priority={self.priority})"
