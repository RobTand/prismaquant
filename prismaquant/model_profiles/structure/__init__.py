"""Declarative model-structure specs and graph extraction.

This module is the bridge between architecture-specific profile knowledge and
the format/cache/allocator core.  It intentionally does not replace
``ModelProfile`` yet; instead it records the name/decomposition contract in a
portable shape and can build a typed graph from an already-loaded model.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from importlib import import_module
from typing import Any

import torch.nn as nn

from ...contract_checks import Contract, _optional_str
from ...model_structure_metadata import (
    SPEC_DEFAULT_PRIORITY, CheckpointCapabilities, NameRewriteRule, SpecMatch, apply_name_rewrites,
)
from ...recipe_names import recipe_owner_entries, recipe_owner_name
from ..spec_documents import read_structure_document, structure_spec_ids


SCHEMA = "prismaquant.model_structure.v1"

# ---------------------------------------------------------------------------
# Export lanes (EXPORT_CONTAINER vocabulary)
# ---------------------------------------------------------------------------
EXPORT_LANES = ("compressed-tensors", "gguf", "tessera", "pqx")
# "nvfp4_cb" was a lane until 2026-09-02, when the Gridbook codebook lane was
# retired (archive/gridbook_lane_2026-09-02/). A spec that still names it now
# fails to load, loudly, which is the intent: a lane declaration is a promise
# that a runtime serves those bytes, and none does.
#
# "tessera" is the third sanctioned container (Rob, 2026-09-02: the sanctioned
# lanes are compressed-tensors, GGUF and Tessera). The removal commit left it
# out on the grounds that this tuple is the EXPORT_CONTAINER vocabulary and
# `run-pipeline.sh` had no tessera arm; that arm now exists (the
# `EXPORT_CONTAINER=tessera` block, which drives the pinned Tessera release's
# own plan translator and exporter rather than vendoring either), so the
# vocabulary and the driver agree again.
#
# Being IN this vocabulary is not permission to build: `require_lane_supported`
# still refuses an architecture that does not DECLARE the lane, and the tessera
# arm additionally refuses unless the installed Tessera IS the pinned commit
# and its packaged contract hashes to the pinned digest (RobTand/tessera#17).
# What this entry buys is that the refusal is the pin's, spoken where an
# operator can act on it, instead of "unknown export lane" from a vocabulary
# check three layers up.
#: Lanes that WERE in the vocabulary and are not any more, each with the wall
#: its code went behind.  Named so a retirement is a fact a test can read
#: rather than a literal re-typed into one: the property is "a retired lane is
#: refused", and the retired set is the roster it is refused from.  Adding a
#: lane to :data:`EXPORT_LANES` never touches this, and retiring one moves a
#: name from there to here in a single edit.
RETIRED_EXPORT_LANES: dict[str, str] = {
    # Rob, 2026-09-02: the Gridbook codebook lane was retired by decision, not
    # by defect, and Tessera took its place among the sanctioned three.
    "nvfp4_cb": "archive/gridbook_lane_2026-09-02/",
}

DEFAULT_EXPORT_LANE = "compressed-tensors"
# The serving-profile side spells the native lane with an underscore
# (`serving_profile_specs/vllm_packed_moe.json` -> export_lane.id
# "compressed_tensors"); EXPORT_CONTAINER uses the hyphen. One alias, declared.
_EXPORT_LANE_ALIASES = {"compressed_tensors": "compressed-tensors"}


def canonical_export_lane(name: str) -> str:
    """Canonical EXPORT_CONTAINER spelling for a lane id.

    Raises on an unknown lane: a typo in a spec must fail at parse time, not
    silently declare an architecture eligible for a lane that does not exist.
    """
    lane = _EXPORT_LANE_ALIASES.get(str(name), str(name))
    if lane not in EXPORT_LANES:
        wall = RETIRED_EXPORT_LANES.get(lane)
        retired = (
            f" — {lane!r} was RETIRED and its code is at {wall}"
            if wall else ""
        )
        raise ValueError(
            f"unknown export lane {name!r}; known lanes: {list(EXPORT_LANES)}"
            f"{retired}"
        )
    return lane


@dataclass(frozen=True)
class FusedGroupSpec:
    target_suffix: str
    member_suffixes: tuple[str, ...]

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FusedGroupSpec":
        members = payload.get("members") or ()
        return cls(
            target_suffix=str(payload["target"]),
            member_suffixes=tuple(str(member) for member in members),
        )


@dataclass(frozen=True)
class ConcatMergeSpec:
    """One N->1 source-tensor concatenation the live module expects.

    Some checkpoints store a live parameter as several separate tensors that
    the modelling code concatenates on load — the transformers conversion
    table's ``Concatenate(dim=...)`` merges. ``checkpoint_to_live_name`` is a
    1:1-or-drop contract and cannot express that, so the merge is declared
    here and executed by the streaming loader's concat bridge
    (``layer_streaming._merge_concat_sources``).

    Suffixes, like :class:`FusedGroupSpec`: ``target_suffix`` and each entry of
    ``source_suffixes`` are matched against the tail of a live-namespace key,
    so one declaration covers every layer. ``source_suffixes`` order **is** the
    concatenation order and is load-bearing — it must match what the modelling
    code's own conversion mapping declares.

    This is deliberately NOT ``fused_groups``: a fused group is a claim about
    what a *serving runtime* fuses (principle 14, attested or refused), while a
    concat merge is a fact about the checkpoint's own on-disk layout versus the
    HF modelling class, readable from the conversion table.
    """

    target_suffix: str
    source_suffixes: tuple[str, ...]
    dim: int = 0

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ConcatMergeSpec":
        unknown = sorted(set(payload) - {"target", "sources", "dim"})
        if unknown:
            raise ValueError(
                f"unsupported concat_merges keys: {unknown}; "
                "vocabulary is ['target', 'sources', 'dim']"
            )
        target = str(payload["target"])
        sources = tuple(str(v) for v in (payload.get("sources") or ()))
        if len(sources) < 2:
            raise ValueError(
                f"concat_merges[{target!r}] declares {len(sources)} source(s); "
                "a concat merge needs at least two (a 1:1 rename belongs in "
                "`naming`)"
            )
        if len(set(sources)) != len(sources):
            raise ValueError(
                f"concat_merges[{target!r}] repeats a source suffix: {sources}"
            )
        if target in sources:
            raise ValueError(
                f"concat_merges[{target!r}] lists its own target as a source"
            )
        return cls(
            target_suffix=target,
            source_suffixes=sources,
            dim=int(payload.get("dim", 0)),
        )






@dataclass(frozen=True)
class PackageRequirement:
    module: str
    package: str

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PackageRequirement":
        return cls(
            module=str(payload["module"]),
            package=str(payload.get("package") or payload["module"]),
        )
@dataclass(frozen=True)
class PackedExpertSpec:
    param_names: tuple[str, ...] = ()
    module_class_names: tuple[str, ...] = ()
    split_for_formats: tuple[str, ...] = ()
    projection_splits: tuple[tuple[str, tuple[str, ...]], ...] = ()
    format_groups: tuple[tuple[str, ...], ...] = ()
    declared: bool = False

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        declared: bool = False,
    ) -> "PackedExpertSpec":
        return cls(
            param_names=tuple(str(v) for v in payload.get("param_names", ())),
            module_class_names=tuple(
                str(v) for v in payload.get("module_class_names", ())
            ),
            split_for_formats=tuple(
                str(v) for v in payload.get("split_for_formats", ())
            ),
            projection_splits=tuple(
                (str(param_name), tuple(str(v) for v in projections))
                for param_name, projections in (
                    payload.get("projection_splits") or {}
                ).items()
            ),
            format_groups=tuple(
                tuple(str(member) for member in group)
                for group in payload.get("format_groups", ())
            ),
            declared=declared,
        )


@dataclass(frozen=True)
class PromptEncoderSpec:
    kind: str
    module_path: str
    encode_function: str
    tokenize_function: str
    identity_paths: tuple[str, ...]
    default_thinking_mode: str
    enabled_thinking_mode: str
    default_reasoning_effort: int
    require_completions_backend: bool

    @classmethod
    def from_dict(cls, payload):
        check = Contract(prefix="prompt_encoder.")
        check.exact_mapping(payload, keys=frozenset(f.name for f in fields(cls)), where="encoder")
        check.require(payload["kind"] == "module_tokenize_prompt", "unknown kind")
        module = check.string(payload["module_path"], where="module_path")
        paths = payload["identity_paths"]
        check.require(isinstance(paths, list) and module in paths and module.endswith(".py"),
                      "identity_paths must include the Python module_path")
        for path in paths:
            check.absolute_posix_path("/" + check.string(path, where="identity_paths"), where="identity_paths")
        check.require(len(paths) == len(set(paths)), "duplicate identity_paths")
        for key in ("encode_function", "tokenize_function"):
            check.string(payload[key], where=key, pattern=re.compile("[A-Za-z_][A-Za-z_0-9]*"))
        check.require(payload["default_thinking_mode"] == "chat" and payload["enabled_thinking_mode"] == "thinking",
                      "invalid thinking modes")
        check.integer(payload["default_reasoning_effort"], where="default_reasoning_effort", minimum=1, maximum=100)
        check.require(payload["require_completions_backend"] is True, "require_completions_backend must be true")
        return cls(**dict(payload, identity_paths=tuple(paths)))


@dataclass(frozen=True)
class ReleaseSpec:
    """What a served PQX release changes against the source checkpoint, and how its ranks split it (``pqx_topology``).

    ``leaf_names`` renames linears, and ``grouped_linears`` names the config field with the group count of a grouped linear: each
    group is one leaf ``<linear>.g<i>``. ``tp_axes`` gives the shard axis of a leaf at tensor parallel 2 (row: input, column: output);
    other leaves are on every rank. ``fixed_split`` lists the fixed tensors that split on their first dimension, and
    ``table_files`` gives the file of each table that the runtime reads outside the model shards, by tensor name pattern. ``memory`` has the free
    floor of a host, the engine settings of the measurement and, for each measured topology, the bytes outside the weights, the dense rates and the routed rates that
    the release may use. ``measured_q256`` of a context lists the routed means that ran there."""

    architecture: str
    leaf_names: Mapping[str, str]
    grouped_linears: Mapping[str, str]
    tp_axes: Mapping[str, str]
    fixed_names: tuple[tuple[str, str], ...]
    table_files: tuple[tuple[str, str], ...]
    fixed_split: tuple[str, ...]
    kv_source_layers: str
    kv_record_bytes: tuple[int, int]
    moe_boundaries: Mapping[str, str]
    memory: Mapping[str, Any]

    @classmethod
    def from_dict(cls, payload):
        check = Contract(prefix="release.")
        check.require(payload.keys() == {f.name for f in fields(cls)}, "keys differ from the ReleaseSpec fields")
        maps = {k: check.mapping(payload[k], where=k) for k in ("leaf_names", "grouped_linears", "tp_axes", "fixed_names", "table_files", "moe_boundaries", "memory")}
        check.require(set(maps["tp_axes"].values()) <= {"row", "column"}, "tp_axes takes row or column")
        latent, key = payload["kv_record_bytes"]
        return cls(**payload | maps | dict(fixed_names=tuple(maps["fixed_names"].items()), table_files=tuple(maps["table_files"].items()), fixed_split=tuple(payload["fixed_split"]),
                   kv_record_bytes=(check.integer(latent, where="kv_record_bytes", minimum=1), check.integer(key, where="kv_record_bytes", minimum=1))))


@dataclass(frozen=True)
class PactScopeSpec:
    """Declared PACT measurement scope for one architecture family.

    The scope states which layer ranges the frontier prices and which
    TP cuts each role shards on. It carries no measurement values:
    calibration rows and teacher payloads stay explicit inputs.
    An absent scope is a refusal, never a fallback to another
    architecture.
    """

    declared: bool = False
    dense_layer_end: int | None = None
    band_width: int | None = None
    tp_splits: tuple[tuple[str, int], ...] = ()
    hidden_streams: int | None = None
    supports_layer_replay: bool = False

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any] | None,
    ) -> "PactScopeSpec":
        if payload is None:
            return cls()
        unknown = sorted(set(payload) - {
            "dense_layer_end", "band_width", "tp_splits", "hidden_streams", "supports_layer_replay",
        })
        if unknown:
            raise ValueError(f"unsupported pact keys: {unknown}")
        replay = payload.get("supports_layer_replay", False)
        if type(replay) is not bool:
            raise ValueError("pact.supports_layer_replay must be a boolean")
        splits = payload.get("tp_splits") or {}
        if not isinstance(splits, Mapping):
            raise ValueError("pact.tp_splits must be a mapping of role to split count")
        parsed_splits = []
        for role, count in splits.items():
            if type(count) is not int or count < 1:
                raise ValueError(
                    f"pact.tp_splits[{role!r}] is {count!r}, not a positive integer"
                )
            parsed_splits.append((str(role), count))
        dense_end = payload.get("dense_layer_end")
        if dense_end is not None and (type(dense_end) is not int or dense_end < 0):
            raise ValueError(
                f"pact.dense_layer_end is {dense_end!r}, not a non-negative integer"
            )
        band_width = payload.get("band_width")
        if band_width is not None and (type(band_width) is not int or band_width < 1):
            raise ValueError(
                f"pact.band_width is {band_width!r}, not a positive integer"
            )
        hidden_streams = payload.get("hidden_streams")
        if hidden_streams is not None and (
            type(hidden_streams) is not int or hidden_streams < 1
        ):
            raise ValueError(
                f"pact.hidden_streams is {hidden_streams!r}, not a positive integer"
            )
        return cls(
            declared=bool(set(payload) - {"supports_layer_replay"}),
            supports_layer_replay=replay,
            dense_layer_end=dense_end,
            band_width=band_width,
            tp_splits=tuple(parsed_splits),
            hidden_streams=hidden_streams,
        )

    def tp_splits_for_role(self, role: str) -> int | None:
        """Split count for one role, or None when the scope states none."""
        for name, count in self.tp_splits:
            if name == str(role):
                return count
        return None


@dataclass(frozen=True)
class NamingVariant:
    """A naming block that applies only to some of a family's architectures.

    Several families ship a multimodal wrapper class and a text-only carve-out
    that share every structural rule *except* the namespace their serving
    runtime uses.  Qwen3.5/3.6 is the canonical case: the wrapper builds the
    body under `language_model.model.` and the head at `language_model.lm_head`,
    while `Qwen3_5ForCausalLM` builds `model.` and a bare `lm_head` (its
    `hf_to_vllm_mapper` strips `model.language_model.` instead of adding it).
    One `naming` block cannot be right for both, and picking the wrong one
    emits `config_groups` targets that match no module: the unit loads
    unquantized and its orphaned scale kills the load.

    Only the keys a variant declares are overridden; the rest inherit the base
    `naming` block, so a variant states the difference and nothing else.
    """

    when: SpecMatch = field(default_factory=SpecMatch)
    live_to_recipe: tuple[NameRewriteRule, ...] | None = None
    recipe_to_source: tuple[NameRewriteRule, ...] | None = None
    recipe_to_vllm: tuple[NameRewriteRule, ...] | None = None

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "NamingVariant":
        unknown = sorted(set(payload) - {"when", "naming"})
        if unknown:
            raise ValueError(
                f"unsupported naming_variants keys: {unknown}; "
                "vocabulary is ['when', 'naming']"
            )
        when = SpecMatch.from_dict(payload.get("when"))
        if not when.declared:
            raise ValueError(
                "a naming variant must declare `when.model_type` or "
                "`when.architectures`; an unconditional variant is just `naming`"
            )
        naming = payload.get("naming") or {}
        unknown_naming = sorted(
            set(naming) - {"live_to_recipe", "recipe_to_source", "recipe_to_vllm"}
        )
        if unknown_naming:
            raise ValueError(
                f"unsupported naming keys in a variant: {unknown_naming}"
            )
        if not naming:
            raise ValueError("a naming variant must declare at least one map")
        return cls(
            when=when,
            live_to_recipe=(
                _rules(naming["live_to_recipe"])
                if "live_to_recipe" in naming else None
            ),
            recipe_to_source=(
                _rules(naming["recipe_to_source"])
                if "recipe_to_source" in naming else None
            ),
            recipe_to_vllm=(
                _rules(naming["recipe_to_vllm"])
                if "recipe_to_vllm" in naming else None
            ),
        )


@dataclass(frozen=True)
class ModelStructureSpec(CheckpointCapabilities):
    """Declarative model decomposition contract for one architecture family."""

    id: str
    schema: str = SCHEMA
    match: SpecMatch = field(default_factory=SpecMatch)
    priority: int = SPEC_DEFAULT_PRIORITY
    supported_lanes: tuple[str, ...] = ()
    preferred_lane: str | None = None
    file_backed_tables: tuple[str, ...] | None = None
    checkpoint_to_live: tuple[NameRewriteRule, ...] = ()
    scale_suffix: str | None = None
    live_to_recipe: tuple[NameRewriteRule, ...] = ()
    recipe_to_source: tuple[NameRewriteRule, ...] = ()
    recipe_to_vllm: tuple[NameRewriteRule, ...] = ()
    naming_variants: tuple[NamingVariant, ...] = ()
    fused_groups: tuple[FusedGroupSpec, ...] = ()
    concat_merges: tuple[ConcatMergeSpec, ...] = ()
    packed_experts: PackedExpertSpec = field(default_factory=PackedExpertSpec)
    unpacked_expert_projection_names: tuple[str, ...] = ()
    linear_leaves: tuple[str, ...] = ()
    per_expert_moe_regex: str | None = None
    per_expert_mtp_regex: str | None = None
    default_serving_profile: str | None = None
    bypass_hf_fp8_module_rewrite: bool = False
    fast_kernel_requirements: tuple[PackageRequirement, ...] = ()
    probe_skip_module_class_names: tuple[str, ...] = ()
    probe_grouped_module_class_names: tuple[str, ...] = ()
    passthrough_prefixes: tuple[str, ...] = ()
    pinned_names: tuple[str, ...] = ()
    stage_text_only_strip_keys: tuple[str, ...] | None = None
    text_only_strip_suffixes: tuple[str, ...] = ()
    stage_text_only_promote_inner_model_type: bool | None = None
    body_layer_prefix: str | None = None
    mtp_layer_prefix: str | None = None
    mtp_source_prefix: str | None = None
    mtp_extra_linear_names: tuple[str, ...] = ()
    visual_layer_prefix: str | None = None
    visual_config_key: str | None = None
    visual_root_prefixes: tuple[str, ...] = ()
    pact: PactScopeSpec = field(default_factory=PactScopeSpec)
    prompt_encoder: PromptEncoderSpec | None = None
    release: ReleaseSpec | None = None

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ModelStructureSpec":
        schema = str(payload.get("schema", SCHEMA))
        if schema != SCHEMA:
            raise ValueError(f"unsupported model-structure schema: {schema!r}")
        naming = payload.get("naming") or {}
        moe = payload.get("moe") or {}
        packed_payload = payload.get("packed_experts")
        merges = tuple(ConcatMergeSpec.from_dict(entry) for entry in payload.get("concat_merges", ()))
        if packed_payload and merges:
            # A numbered expert merge belongs to the 3-D packer. Its sources
            # must never enter the ordinary 1:1 dense dependency map.
            splits = dict(packed_payload.get("projection_splits", {}))
            for merge in merges:
                if merge.target_suffix in packed_payload.get("param_names", ()):
                    if merge.dim or merge.target_suffix in splits:
                        raise ValueError("packed concat needs one row order on dimension zero")
                    splits[merge.target_suffix] = [s.removesuffix(".weight") for s in merge.source_suffixes]
            packed_payload = dict(packed_payload, projection_splits=splits)
            merges = tuple(m for m in merges if m.target_suffix not in splits)
        runtime = payload.get("runtime_requirements") or {}
        probe = payload.get("probe") or {}
        staging = payload.get("staging") or {}
        shard_regexes = payload.get("shard_regexes") or {}
        visual_roots = shard_regexes.get("visual_root_prefixes", ())
        if not isinstance(visual_roots, (list, tuple)) or any(
            not isinstance(root, str) or re.fullmatch(r"\w+(?:\.\w+)*", root) is None
            for root in visual_roots
        ):
            raise ValueError("visual_root_prefixes must be nonempty dotted namespace strings without trailing dots")
        for root in visual_roots:
            if root in ("vis", "merger") or root.startswith(("vis_", "merger_")):
                raise ValueError(
                    "visual_root_prefixes must name module namespaces, not census "
                    f"role tags (vis_*/merger_*): {root!r}"
                )
        visual_layer_prefix = _optional_str(shard_regexes.get("visual_layer_prefix"))
        if visual_roots and (not visual_layer_prefix or not any(
            visual_layer_prefix == root or visual_layer_prefix.startswith(root + ".")
            for root in visual_roots
        )):
            raise ValueError("visual_root_prefixes must contain the visual_layer_prefix namespace")
        supported_lanes = tuple(
            canonical_export_lane(v) for v in payload.get("supported_lanes", ())
        )
        preferred_lane = _optional_str(payload.get("preferred_lane"))
        if preferred_lane is not None:
            preferred_lane = canonical_export_lane(preferred_lane)
            if supported_lanes and preferred_lane not in supported_lanes:
                raise ValueError(
                    f"{payload['id']}: preferred_lane {preferred_lane!r} is not "
                    f"in supported_lanes {list(supported_lanes)}"
                )
        return cls(
            id=str(payload["id"]),
            schema=schema,
            match=SpecMatch.from_dict(payload.get("match")),
            priority=int(payload.get("priority", SPEC_DEFAULT_PRIORITY)),
            supported_lanes=supported_lanes,
            preferred_lane=preferred_lane,
            file_backed_tables=_optional_str_tuple(payload.get("file_backed_tables")),
            checkpoint_to_live=_rules(naming.get("checkpoint_to_live")),
            scale_suffix=_optional_str(naming.get("scale_suffix")),
            live_to_recipe=_rules(naming.get("live_to_recipe")),
            recipe_to_source=_rules(naming.get("recipe_to_source")),
            recipe_to_vllm=_rules(naming.get("recipe_to_vllm")),
            naming_variants=tuple(
                NamingVariant.from_dict(entry)
                for entry in payload.get("naming_variants", ())
            ),
            fused_groups=tuple(
                FusedGroupSpec.from_dict(entry)
                for entry in payload.get("fused_groups", ())
            ),
            concat_merges=merges,
            packed_experts=PackedExpertSpec.from_dict(
                packed_payload or {},
                declared=packed_payload is not None,
            ),
            unpacked_expert_projection_names=tuple(
                str(v) for v in moe.get("unpacked_expert_projection_names", ())
            ),
            linear_leaves=tuple(str(v) for v in payload.get("linear_leaves", ())),
            per_expert_moe_regex=_optional_str(moe.get("per_expert_regex")),
            per_expert_mtp_regex=_optional_str(moe.get("per_expert_mtp_regex")),
            default_serving_profile=_optional_str(payload.get("default_serving_profile")),
            bypass_hf_fp8_module_rewrite=bool(
                staging.get("bypass_hf_fp8_module_rewrite", False)
            ),
            fast_kernel_requirements=tuple(
                PackageRequirement.from_dict(entry)
                for entry in runtime.get("fast_kernel_packages", ())
            ),
            probe_skip_module_class_names=tuple(
                str(v) for v in probe.get("skip_module_class_names", ())
            ),
            probe_grouped_module_class_names=tuple(
                str(v) for v in probe.get("grouped_module_class_names", ())
            ),
            passthrough_prefixes=tuple(
                str(v) for v in payload.get("passthrough_prefixes", ())
            ),
            pinned_names=tuple(str(v) for v in payload.get("pinned_names", ())),
            text_only_strip_suffixes=_optional_str_tuple(staging.get("text_only_strip_suffixes")) or (),
            stage_text_only_strip_keys=_optional_str_tuple(
                staging.get("text_only_strip_keys")
                if "text_only_strip_keys" in staging else None
            ),
            stage_text_only_promote_inner_model_type=(
                bool(staging["promote_inner_model_type"])
                if "promote_inner_model_type" in staging else None
            ),
            body_layer_prefix=_optional_str(shard_regexes.get("body_layer_prefix")),
            mtp_layer_prefix=_optional_str(shard_regexes.get("mtp_layer_prefix")),
            mtp_source_prefix=_optional_str(shard_regexes.get("mtp_source_prefix")),
            mtp_extra_linear_names=tuple(
                str(v) for v in shard_regexes.get("mtp_extra_linear_names", ())
            ),
            visual_layer_prefix=visual_layer_prefix,
            visual_config_key=_optional_str(shard_regexes.get("visual_config_key")),
            visual_root_prefixes=tuple(visual_roots),
            **vars(CheckpointCapabilities.from_dict(payload)),
            pact=PactScopeSpec.from_dict(payload.get("pact")),
            prompt_encoder=PromptEncoderSpec.from_dict(payload["prompt_encoder"]) if "prompt_encoder" in payload else None,
            release=ReleaseSpec.from_dict(payload["release"]) if "release" in payload else None,
        )

    def for_config(
        self,
        model_type: str | None,
        architectures: Iterable[str] | None,
    ) -> "ModelStructureSpec":
        """Return the spec specialized to one checkpoint's declared config.

        The first variant whose `when` claims the config wins.
        Specs without a matching variant return `self`.
        """
        if not self.naming_variants:
            return self
        for variant in self.naming_variants:
            if not variant.when.claims(model_type, architectures):
                continue
            overrides: dict[str, Any] = {}
            for attr in ("live_to_recipe", "recipe_to_source", "recipe_to_vllm"):
                rules = getattr(variant, attr)
                if rules is not None:
                    overrides[attr] = rules
            return replace(self, naming_variants=(), **overrides)
        return self

    def rewrite_live_to_recipe(self, name: str) -> str:
        return apply_name_rewrites(name, self.live_to_recipe)

    def rewrite_recipe_to_source(self, name: str) -> str:
        return apply_name_rewrites(name, self.recipe_to_source)

    def rewrite_recipe_to_vllm(self, name: str) -> str:
        return apply_name_rewrites(name, self.recipe_to_vllm)

    def fused_group_for(self, linear_qname: str) -> str | None:
        for group in self.fused_groups:
            for member in group.member_suffixes:
                if linear_qname == member:
                    return group.target_suffix
                if linear_qname.endswith("." + member):
                    return (
                        linear_qname[: -len(member)]
                        + group.target_suffix
                    )
        return None

    def split_packed_experts_for_format(self, fmt: str) -> bool | None:
        rules = self.packed_experts.split_for_formats
        if not rules:
            return None
        fmt_upper = str(fmt).upper()
        return any(rule == "*" or rule.upper() == fmt_upper for rule in rules)

    def packed_expert_projection_names(self, param_name: str) -> tuple[str, ...]:
        for packed_name, projections in self.packed_experts.projection_splits:
            if packed_name == param_name:
                return projections
        return (str(param_name),)

    def packed_expert_parent_for_projection(self, projection_name: str) -> str | None:
        for packed_name, projections in self.packed_experts.projection_splits:
            if projection_name in projections:
                return packed_name
        packed_names = set(self.packed_experts.param_names)
        if projection_name in packed_names:
            return projection_name
        return None

    def packed_expert_format_group(self, qname: str) -> str | None:
        """Return the serving-format group key for a packed expert tensor.

        ``format_groups`` describes projection names that the serving runtime
        must load under one quantization scheme.  The matcher handles both the
        packed recipe form (``...experts.gate_up_proj``) and the split
        per-expert export form (``...experts.7.gate_proj``).
        """
        groups = self.packed_experts.format_groups
        if not groups:
            return None
        parts = str(qname).split(".")
        try:
            experts_idx = len(parts) - 1 - list(reversed(parts)).index("experts")
        except ValueError:
            return None
        tail = parts[experts_idx + 1:]
        split_per_expert = False
        if len(tail) == 1:
            leaf = tail[0]
            parent = ".".join(parts[:experts_idx + 1])
        elif len(tail) == 2 and tail[0].isdigit():
            leaf = tail[1]
            parent = ".".join(parts[:experts_idx + 1])
            split_per_expert = True
        else:
            return None
        for group in groups:
            if leaf in group:
                if not self._packed_expert_group_matches_representation(
                    group,
                    split_per_expert=split_per_expert,
                ):
                    continue
                return f"{parent}::__packed_format__:{','.join(group)}"
        return None

    def _packed_expert_group_matches_representation(
        self,
        group: tuple[str, ...],
        *,
        split_per_expert: bool,
    ) -> bool:
        packed_names = set(self.packed_experts.param_names)
        if split_per_expert:
            return not any(
                member in packed_names
                and self.packed_expert_projection_names(member) != (member,)
                for member in group
            )
        return not any(
            member not in packed_names
            and self.packed_expert_parent_for_projection(member) is not None
            for member in group
        )


@dataclass(frozen=True)
class ModelTensor:
    """One named tensor as seen by the model/pipeline/export boundary."""

    role: str
    live_name: str
    recipe_name: str
    source_name: str
    vllm_name: str
    export_name: str
    shape: tuple[int, ...]
    block: str | None = None
    group: str | None = None
    quantizable: bool = False
    pinned: bool = False
    constraints: tuple[str, ...] = ()


@dataclass(frozen=True)
class OptimizationUnit:
    """An independently optimizable unit in the model graph.

    A unit can be a single Linear, a fused-sibling group that must share a
    serving format, or a packed expert group whose projections should be
    optimized together.
    """

    id: str
    scope: str
    members: tuple[str, ...]
    constraints: tuple[str, ...] = ()
    block: str | None = None


@dataclass(frozen=True)
class ModelGraph:
    """Resolved model structure consumed by pipeline stages."""

    profile_name: str
    tensors: tuple[ModelTensor, ...]
    spec_id: str | None = None

    def __post_init__(self) -> None:
        _assert_unique("recipe_name", (t.recipe_name for t in self.tensors))
        _assert_unique("live_name", (t.live_name for t in self.tensors))

    def quantizable_tensors(self) -> tuple[ModelTensor, ...]:
        return tuple(t for t in self.tensors if t.quantizable and not t.pinned)

    def by_recipe_name(self) -> dict[str, ModelTensor]:
        return {t.recipe_name: t for t in self.tensors}

    def by_live_name(self) -> dict[str, ModelTensor]:
        return {t.live_name: t for t in self.tensors}

    def optimization_units(
        self,
        *,
        include_pinned: bool = False,
    ) -> tuple[OptimizationUnit, ...]:
        grouped: dict[str, list[ModelTensor]] = {}
        scopes: dict[str, str] = {}
        for tensor in self.tensors:
            if not tensor.quantizable:
                if not include_pinned:
                    continue
                if not tensor.pinned:
                    continue
            unit_id, scope = _optimization_unit_key(tensor)
            grouped.setdefault(unit_id, []).append(tensor)
            scopes[unit_id] = scope

        units: list[OptimizationUnit] = []
        for unit_id, tensors in grouped.items():
            constraints = tuple(sorted({
                constraint
                for tensor in tensors
                for constraint in tensor.constraints
                if constraint != "pinned" or include_pinned
            }))
            blocks = {tensor.block for tensor in tensors if tensor.block is not None}
            units.append(OptimizationUnit(
                id=unit_id,
                scope=scopes[unit_id],
                members=_ordered_unit_members(scopes[unit_id], tensors),
                constraints=constraints,
                block=next(iter(blocks)) if len(blocks) == 1 else None,
            ))
        units.sort(key=lambda unit: unit.id)
        return tuple(units)


def load_structure_spec(profile_name: str) -> ModelStructureSpec | None:
    """Load ``model_profiles/specs/<profile_name>.json`` if it exists."""

    text = read_structure_document(profile_name)
    return None if text is None else ModelStructureSpec.from_dict(json.loads(text))


def iter_structure_specs() -> tuple[ModelStructureSpec, ...]:
    """Load every shipped structure spec, sorted by id."""

    specs = []
    for spec_id in structure_spec_ids():
        spec = load_structure_spec(spec_id)
        if spec is not None:
            specs.append(spec)
    return tuple(specs)


def graph_for_profile(model, profile, *, spec: ModelStructureSpec | None = None) -> ModelGraph:
    """Extract the tensors and optimization units for a known profile."""
    if spec is None:
        spec = load_structure_spec(profile.name)

    packed_names = set(profile.packed_expert_param_names())
    pinned_names = set(profile.pinned_names())
    modules_by_qname = dict(model.named_modules())
    tensors: list[ModelTensor] = []
    for full_name, param in model.named_parameters():
        shape = tuple(int(dim) for dim in getattr(param, "shape", ()))
        qname, attr = _split_param_name(full_name)
        owner = modules_by_qname.get(qname)
        recipe_qname = profile.live_to_recipe_name(qname)
        live_param_name = full_name
        recipe_param_name = f"{recipe_qname}.{attr}" if attr else recipe_qname
        source_name = profile.source_tensor_name(live_param_name)
        export_name = profile.export_tensor_name(recipe_param_name)
        vllm_name = profile.to_vllm_internal_name(recipe_qname)
        group = profile.fused_sibling_group(recipe_qname)
        role = _infer_role(attr, shape, qname, owner, packed_names)
        pinned = _is_pinned(recipe_qname, recipe_param_name, pinned_names)
        quantizable = role in {"linear_weight", "packed_expert_weight"} and not pinned
        constraints = _constraints_for(role, group, pinned)
        if attr and not vllm_name.endswith(f".{attr}"):
            vllm_param_name = f"{vllm_name}.{attr}"
        else:
            vllm_param_name = vllm_name
        tensors.append(
            ModelTensor(
                role=role,
                live_name=live_param_name,
                recipe_name=recipe_param_name,
                source_name=source_name,
                vllm_name=vllm_param_name,
                export_name=export_name,
                shape=shape,
                block=_block_id(recipe_qname),
                group=group,
                quantizable=quantizable,
                pinned=pinned,
                constraints=constraints,
            )
        )

    tensors.sort(key=lambda t: t.recipe_name)
    return ModelGraph(
        profile_name=str(profile.name),
        spec_id=spec.id if spec is not None else None,
        tensors=tuple(tensors),
    )


def _rules(payload: object) -> tuple[NameRewriteRule, ...]:
    if not payload:
        return ()
    if not isinstance(payload, list):
        raise ValueError("name rewrite rules must be a list")
    return tuple(NameRewriteRule.from_dict(entry) for entry in payload)


def _optional_str_tuple(value: object) -> tuple[str, ...] | None:
    if value is None:
        return None
    return tuple(str(v) for v in value)


def _assert_unique(label: str, values: Iterable[str]) -> None:
    seen: set[str] = set()
    dupes: set[str] = set()
    for value in values:
        if value in seen:
            dupes.add(value)
        seen.add(value)
    if dupes:
        sample = ", ".join(sorted(dupes)[:5])
        raise ValueError(f"model graph has duplicate {label}: {sample}")


def structural_passthrough_tensors(model: nn.Module, profile) -> set[str]:
    """Return live tensor names outside the Linear and packed expert weights."""
    packed_names = set(profile.packed_expert_param_names())
    modules = dict(model.named_modules())
    names = {name for name, _ in model.named_buffers(remove_duplicate=False)}
    for name, param in model.named_parameters(remove_duplicate=False):
        qname, attr = _split_param_name(name)
        role = _infer_role(attr, tuple(param.shape), qname, modules.get(qname), packed_names)
        if role not in {"linear_weight", "packed_expert_weight"}:
            names.add(name)
    return names


def recipe_keeps_source(name, profile, *, structural_passthrough=(), pins=None) -> bool:
    if structural_passthrough and recipe_owner_name(name, profile) in structural_passthrough:
        return True
    match_pin = getattr(profile, "is_pinned_name", None)
    return bool(match_pin and (match_pin(name) if pins is None else match_pin(name, pins=pins)))


def resolve_effective_assignment(
    assignment: Mapping[str, str], profile, *, structural_passthrough=(), pins=None, normalize_names=True,
) -> tuple[dict[str, str], set[str]]:
    """Resolve recipe aliases and keep immutable tensors at source precision."""
    canonical = recipe_owner_entries(assignment, profile, where="assignment")
    entries = canonical if normalize_names else assignment
    immutable = {name for name in entries if recipe_keeps_source(
        name, profile, structural_passthrough=structural_passthrough, pins=pins)}
    return dict(entries, **dict.fromkeys(immutable, "BF16")), immutable


def _split_param_name(full_name: str) -> tuple[str, str]:
    if "." not in full_name:
        return full_name, ""
    qname, attr = full_name.rsplit(".", 1)
    return qname, attr


def _infer_role(
    attr: str,
    shape: tuple[int, ...],
    qname: str,
    owner: nn.Module | None,
    packed_names: set[str],
) -> str:
    leaf = qname.rsplit(".", 1)[-1]
    if attr in packed_names and len(shape) == 3:
        return "packed_expert_weight"
    if isinstance(owner, nn.Linear) and attr == "weight" and len(shape) == 2:
        return "linear_weight"
    if isinstance(owner, nn.Embedding) and attr == "weight":
        return "embedding_weight"
    if leaf in packed_names and len(shape) == 3:
        return "packed_expert_weight"
    if attr == "bias":
        return "bias"
    return "parameter"


def _is_pinned(qname: str, full_name: str, pinned_names: set[str]) -> bool:
    candidates = {qname, full_name}
    return any(name in candidates or qname.endswith("." + name) for name in pinned_names)


def _constraints_for(role: str, group: str | None, pinned: bool) -> tuple[str, ...]:
    out: list[str] = []
    if pinned:
        out.append("pinned")
    if group is not None:
        out.append("fused_sibling_format")
    if role == "packed_expert_weight":
        out.append("packed_expert_decomposition")
    return tuple(out)


def _block_id(qname: str) -> str | None:
    parts = qname.split(".")
    for idx, part in enumerate(parts[:-1]):
        if part == "layers" and idx + 1 < len(parts):
            try:
                int(parts[idx + 1])
            except ValueError:
                continue
            return ".".join(parts[:idx + 2])
    return None


def _optimization_unit_key(tensor: ModelTensor) -> tuple[str, str]:
    if tensor.group is not None:
        return f"fused:{tensor.group}", "fused_sibling_group"
    if "packed_expert_decomposition" in tensor.constraints:
        parent = tensor.recipe_name.rsplit(".", 1)[0]
        return f"packed_expert:{parent}", "packed_expert_group"
    return f"tensor:{tensor.recipe_name}", "tensor"


def _ordered_unit_members(
    scope: str,
    tensors: list[ModelTensor],
) -> tuple[str, ...]:
    if scope != "packed_expert_group":
        return tuple(sorted(t.recipe_name for t in tensors))
    priority = {
        "gate_up_proj": 0,
        "gate_proj": 0,
        "w1": 0,
        "up_proj": 1,
        "w3": 1,
        "down_proj": 2,
        "w2": 2,
    }

    def key(tensor: ModelTensor) -> tuple[int, str]:
        leaf = tensor.recipe_name.rsplit(".", 1)[-1]
        return priority.get(leaf, 99), tensor.recipe_name

    return tuple(t.recipe_name for t in sorted(tensors, key=key))


# Profile detection needs the registry. Load it only for the public graph builder.
_EXPORTS = {"build_model_graph": "..registry"}
__all__ = [name for name in globals() if not name.startswith("_")] + list(_EXPORTS)


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module, __name__), name)
