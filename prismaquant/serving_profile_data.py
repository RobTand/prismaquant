"""Read serving profile metadata without loading exporters or runtime validators."""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .contract_checks import _optional_str
from .digests import DIRECT_ASCII_LAX


SCHEMA = "prismaquant.serving_profile.v1"
_RUNTIME_VERSION: str | None = None


def serving_runtime_version() -> str:
    """The pinned serving release the ``fused_mid_m`` lane keys are read at.

    It resolved the Gridbook producer pin until 2026-09-02, when that lane was
    retired (``archive/gridbook_lane_2026-09-02/``) and its pin file went with
    it. There is no producer-side pin behind this key any more, so it answers
    ``""`` — which matches no declared version and therefore backs nothing,
    the same fail-closed answer an unreadable pin always produced.

    This is NOT the Tessera lane's version. Tessera's route is attested from
    the contract its own installed plugin packages and gated by
    ``tessera_serving_runtime_pin``; it never travels through a
    ``fused_mid_m_rungs_by_runtime_version`` table.
    """
    global _RUNTIME_VERSION
    if _RUNTIME_VERSION is None:
        _RUNTIME_VERSION = ""
    return _RUNTIME_VERSION


@dataclass(frozen=True)
class NameCondition:
    contains: str | None = None
    not_contains: str | None = None
    prefix: str | None = None
    regex: str | None = None
    not_regex: str | None = None

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "NameCondition":
        return cls(
            contains=_optional_str(payload.get("contains")),
            not_contains=_optional_str(payload.get("not_contains")),
            prefix=_optional_str(payload.get("prefix")),
            regex=_optional_str(payload.get("regex")),
            not_regex=_optional_str(payload.get("not_regex")),
        )

    def matches(self, name: str) -> bool:
        if self.contains is not None and self.contains not in name:
            return False
        if self.not_contains is not None and self.not_contains in name:
            return False
        if self.prefix is not None and not name.startswith(self.prefix):
            return False
        if self.regex is not None and re.search(self.regex, name) is None:
            return False
        if self.not_regex is not None and re.search(self.not_regex, name) is not None:
            return False
        return True


@dataclass(frozen=True)
class TensorParallelRule:
    """One qname pattern and the way tensor parallelism cuts it.

    ENUMERATED, never inferred.  "Fused implies column-parallel" is wrong for
    several units PrismaQuant already allocates -- MLA's ``q_a_proj`` and
    ``kv_a_proj_with_mqa`` are replicated, a router ``gate`` is replicated, and
    Qwen3.5's fused DeltaNet ``in_proj_qkvz`` is not head-sharded -- so the
    mapping is declared per profile and an unmatched qname is ``none``, which
    makes the gate a no-op rather than a guess.
    """

    id: str
    when: NameCondition
    kind: str

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TensorParallelRule":
        kind = str(payload.get("kind", "none"))
        if kind not in ("column", "row", "none"):
            raise ValueError(
                f"tensor_parallel rule {payload.get('id')!r}: kind must be "
                f"one of column|row|none, got {kind!r}")
        return cls(
            id=str(payload.get("id", "")),
            when=NameCondition.from_dict(payload.get("when", {}) or {}),
            kind=kind,
        )


@dataclass(frozen=True)
class TensorParallelSpec:
    """The TP degree an artifact built under this profile will be SERVED at.

    A declaration, and therefore a legality input: at ``world_size`` N a
    column-parallel Linear is N units of ``out_features/N`` rows and a
    row-parallel one is N units of ``in_features/N`` columns, and a format
    whose layout has a shard granularity (a trellis body period, a block scale
    plane) may be legal on the whole tensor and illegal on a shard of it.
    Default 1, which is what every profile in the tree served at before this
    field existed, so an undeclared profile keeps its behaviour exactly.

    This is the PRODUCER's target, not a claim about the runtime.  The runtime
    publishes its own per-format ceiling in the pinned contract's
    ``tensor_parallel`` table (``max_world_size``, ``shard_admission``); the two
    are compared, never conflated (principle 14).
    """

    world_size: int = 1
    rules: tuple[TensorParallelRule, ...] = ()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TensorParallelSpec":
        size = int(payload.get("world_size", 1))
        if size < 1:
            raise ValueError(f"tensor_parallel.world_size must be >= 1, got {size}")
        return cls(
            world_size=size,
            rules=tuple(
                TensorParallelRule.from_dict(entry)
                for entry in payload.get("rules", ())
            ),
        )

    def kind_for(self, qname: str | None) -> str:
        """How TP cuts this Linear.  First matching rule wins; default none."""
        name = qname or ""
        for rule in self.rules:
            if rule.when.matches(name):
                return rule.kind
        return "none"


@dataclass(frozen=True)
class ResolvedServingLane:
    """One format's concrete serving route, resolved against the pinned
    runtime version.

    ``fused_mid_m_backed`` is the P5b question the allocator could not ask
    before: does the consumer's fused mid-M kernel actually instantiate THIS
    rung, or does the rung fall to expand+GEMM? The retired codebook lane's
    K1.2 was the same defect seen from the runtime end — its published 27B
    artifact shipped an 8-rung K36..K47 ladder of which five rungs had no
    fused mid-M instantiation — so recording the answer per selected unit is
    what stops either repo from pricing an unbacked fast path.
    """

    lane_id: str
    format: str
    activation_contract: str
    fallback_route: str
    fused_mid_m_backed: bool
    fused_mid_m_rungs: tuple[int, ...]
    fused_mid_m_range: tuple[int, int] | None
    runtime_version: str
    rungs_source: str
    rung: int | None = None
    detail: str = ""
    # --- Structured route status (campaign rule R3, principle 9). ----------
    # Principle 9 requires route status in a STRUCTURED field a gate can read,
    # never in prose. These three carry it. Their values are RESOLVED from the
    # pinned serving release's packaged contract, never written into
    # a spec file: a hand-typed verdict is an assertion, and principle 14 takes
    # assertions about another runtime as refusals.
    #
    # ``route_status`` adds two values to principle 9's lane enum, both of
    # which say "this is not a verdict":
    #   ``unattested``     the pinned release publishes no eligibility table,
    #                      so no claim is made. NOT a zero and NOT a pass.
    #   ``unit_dependent`` the table's rules for this lane predicate on facts
    #                      that only exist per unit at export (role split,
    #                      out_features), so the verdict is the export gate's
    #                      the export gate's, not this lane's.
    route_status: str = "unattested"
    requires_serve_flags: tuple[str, ...] = ()
    route_status_source: str = ""
    serving_context: "ServingContext | None" = None
    # The pinned runtime's own statement that this rung's route depends on a
    # serving context. Deliberately absent from ``as_dict``: it is a gate
    # input for callers that lack a context, not part of the route identity.
    requires_serving_context: bool = False

    def as_dict(self) -> dict:
        payload = {
            "lane_id": self.lane_id,
            "format": self.format,
            "rung": self.rung,
            "activation_contract": self.activation_contract,
            "route_status": self.route_status,
            "requires_serve_flags": list(self.requires_serve_flags),
            "route_status_source": self.route_status_source,
            "fused_mid_m_backed": bool(self.fused_mid_m_backed),
            "fused_mid_m_rungs": list(self.fused_mid_m_rungs),
            "fused_mid_m_range": (
                list(self.fused_mid_m_range)
                if self.fused_mid_m_range is not None else None
            ),
            "fallback_route": self.fallback_route,
            "runtime_version": self.runtime_version,
            "fused_mid_m_rungs_source": self.rungs_source,
            "detail": self.detail,
        }
        if self.serving_context is not None:
            payload["serving_context"] = self.serving_context.as_dict()
        return payload

    def route_key(self) -> str:
        """Stable one-line identity for candidate/provenance comparison."""
        payload = {
            "lane": self.lane_id,
            "act": self.activation_contract,
            "fused_mid_m": bool(self.fused_mid_m_backed),
            "runtime": self.runtime_version,
            "route_status": self.route_status,
        }
        if self.serving_context is not None:
            payload["serving_context"] = self.serving_context.as_dict()
        return DIRECT_ASCII_LAX.text(payload)


def validate_serving_profile_schema(schema: str) -> None:
    if schema != SCHEMA:
        raise ValueError(f"unsupported serving-profile schema: {schema!r}")


def read_serving_profile_spec(profile_id: str) -> dict[str, Any]:
    resource = Path(__file__).resolve().parent / "serving_profile_specs" / f"{profile_id}.json"
    payload = json.loads(resource.read_text(encoding="utf-8"))
    validate_serving_profile_schema(str(payload.get("schema", SCHEMA)))
    return payload


def merge_tensor_parallel(local: TensorParallelSpec, bases: Iterable[TensorParallelSpec]) -> TensorParallelSpec:
    # A derived profile that declares no tensor_parallel inherits the
    # first base that does. A scalar omitted from this merge silently
    # drops to the default on every derived profile, which for a TP
    # degree would mean an artifact allocated for TP=1 legality and
    # served at TP=8.
    if local.world_size != 1 or local.rules:
        return local
    return next((base for base in bases if base.world_size != 1 or base.rules), local)


@dataclass(frozen=True)
class ServingProfileMetadata:
    id: str
    extends: tuple[str, ...]
    emulation_only: bool
    tensor_parallel: TensorParallelSpec

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ServingProfileMetadata:
        return cls(str(payload["id"]), tuple(str(v) for v in payload.get("extends", ())),
                   bool(payload.get("emulation_only", False)),
                   TensorParallelSpec.from_dict(payload.get("tensor_parallel", {}) or {}))


_METADATA_CACHE: dict[str, ServingProfileMetadata] = {}


def load_serving_profile_metadata(profile_id: str | None) -> ServingProfileMetadata:
    name = str(profile_id or "research")
    if name not in _METADATA_CACHE:
        local = ServingProfileMetadata.from_dict(read_serving_profile_spec(name))
        bases = tuple(load_serving_profile_metadata(base).tensor_parallel for base in local.extends)
        _METADATA_CACHE[name] = replace(local, tensor_parallel=merge_tensor_parallel(local.tensor_parallel, bases))
    return _METADATA_CACHE[name]
