"""Shared field checks, evidence readers, and per-rank records for measured runtime prices."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from .contract_checks import strict_json_loads
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex, is_sha256hex


class DispatchTableError(ValueError):
    """The dispatch table failed schema or provenance validation."""


class RuntimePriceError(DispatchTableError):
    """Missing, malformed, stale, or mismatched measured proposal evidence."""


identity_sha256 = DIRECT_ASCII_STRICT.sha256

#: The placement budget includes the larger of the step charge and the off-step peak.
#: Older tables omit the peak when the producer did not price it.
OFF_STEP_FIELD = "non_step_transient_peak_bytes"

RANK_RESOURCES_SCHEMA = "prismaquant.runtime_rank_resources.v1"
RANK_FIELDS = ("rank", "resident_bytes", "peak_scratch_bytes",
               "activation_bytes", "workspace_resident_bytes", "workspace_sha256",
               "bound_sha256")
RANK_VECTOR_FIELDS = ("schema", "world_size", "timing_rule", "prefill_ms", "decode_ms",
                      "rank_medians_ms", "wire_bytes", "wire_sha256", "ranks")
#: Each rank's whole-owner timing includes the collective. The row prices the slowest rank.
RANK_TIMING_RULE = "slowest_rank_median_of_one_whole_owner_apply"
RANK_ADDITIVE_TERMS = ("resident_bytes", "workspace_resident_bytes")
RANK_PEAK_TERMS = ("peak_scratch_bytes", "activation_bytes")

#: Which recomputed term carries the evidence for each declared fixed field.
#:
#: ``serialized_bytes`` has no entry: the serialized-byte partition is its own
#: rule in the design and this schema version emits no observation for it.
#: Neither ``prefill_ms`` nor ``decode_ms`` has one either -- the report has no
#: timing term at all -- and both refuse by name below, which is why wiring
#: this gate cannot by itself open the prefill axis.
#:
#: The candidate transients are deliberately absent as well. A native row's
#: scratch charge includes its returned output, while the full-engine
#: partition classifies bytes by lifetime inside the unit interval; the two are
#: differently bounded, so an equality between them would either refuse every
#: real report on a definitional gap or agree by coincidence. They are compared
#: under the versioned boundary instead (``transient_charge_boundary``, D37):
#: an identity of ownership on the one measured assignment, never a value.
FIXED_TERM_FIELDS = {"fixed_resident": "resident_bytes",
                     "fixed_activation": "activation_bytes",
                     "fixed_scratch": "peak_scratch_bytes",
                     "fixed_kv": "kv_bytes"}
#: The partition does not measure timings or serialized bytes. Admission requires zero for these fields.
UNOBSERVED_FIXED_FIELDS = ("prefill_ms", "decode_ms", "serialized_bytes")


def exact_price_fields(value: Any, fields: tuple[str, ...], where: str, *, optional=()) -> Mapping:
    required = set(fields)
    if not isinstance(value, Mapping) or not required <= value.keys() <= required.union(optional):
        raise RuntimePriceError(f"{where}: expected exactly fields {sorted(fields)}" +
                                (f" with optional fields {sorted(optional)}" if optional else ""))
    return value


def price_string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise RuntimePriceError(f"{where}: expected a nonempty trimmed string")
    return value


def price_sha256(value: Any, where: str) -> str:
    if not is_sha256hex(value):
        raise RuntimePriceError(f"{where}: expected lowercase SHA-256")
    return value


def price_integer(value: Any, where: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise RuntimePriceError(f"{where}: expected integer >= {minimum}")
    return value


def price_number(value: Any, where: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise RuntimePriceError(f"{where}: expected finite {'positive' if positive else 'nonnegative'} number")
    return float(value)


def evidence_equal(actual, expected, where):
    # Python otherwise considers True == 1, including inside nested dicts.
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        if set(actual) != set(expected):
            raise RuntimePriceError(f"{where}: evidence mismatch")
        for key in expected:
            evidence_equal(actual[key], expected[key], where + " " + str(key))
    elif isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(actual) != len(expected):
            raise RuntimePriceError(f"{where}: evidence mismatch")
        for left, right in zip(actual, expected):
            evidence_equal(left, right, where)
    elif ((type(actual) is not type(expected) and isinstance(expected, (bool, int)))
            or actual != expected):
        raise RuntimePriceError(f"{where}: evidence mismatch")


def evidence_mapping(value, where):
    if not isinstance(value, Mapping):
        raise RuntimePriceError(f"{where}: expected an object")
    return value


def parse_artifact_json(raw, path, where):
    """Read a producer JSON object. Reject duplicate keys and nonfinite numbers."""
    try:
        value = strict_json_loads(
            raw, duplicate=lambda key: RuntimePriceError(f"{where}: duplicate JSON key {key!r}"),
            constant=lambda value: ValueError("nonfinite JSON number " + value))
    except (ValueError, UnicodeError) as exc:
        raise RuntimePriceError(f"{where}: invalid JSON artifact {path}: {exc}") from exc
    return evidence_mapping(value, where)


@dataclass
class ArtifactReader:
    root: Path

    def bytes(self, reference, where, *, max_bytes=None):
        reference = evidence_mapping(reference, where)
        # A reference can bind both the byte count and the digest. Verify both when supplied.
        exact_price_fields(reference, ("path", "sha256") if "bytes" not in reference
                           else ("path", "bytes", "sha256"), where)
        path = Path(price_string(reference["path"], where + " path"))
        if not path.is_absolute():
            path = self.root / path
        if max_bytes is not None:
            max_bytes = price_integer(max_bytes, where + " byte cap", 1)
            if "bytes" in reference and price_integer(reference["bytes"], where + " bytes", 1) > max_bytes:
                raise RuntimePriceError(f"{where}: declared artifact exceeds its byte cap")
        try:
            if max_bytes is None:
                raw = path.read_bytes()
            else:
                with path.open("rb") as handle:
                    raw = handle.read(max_bytes + 1)
        except OSError as exc:
            raise RuntimePriceError(f"{where}: cannot read artifact {path}: {exc}") from exc
        if max_bytes is not None and len(raw) > max_bytes:
            raise RuntimePriceError(f"{where}: artifact exceeds its byte cap")
        if "bytes" in reference:
            evidence_equal(len(raw), price_integer(reference["bytes"], where + " bytes", 1),
                           where + " artifact byte length")
        evidence_equal(bytes_sha256hex(raw), price_sha256(reference["sha256"], where),
                       where + " artifact SHA-256")
        return path, raw

    def json(self, reference, where):
        path, raw = self.bytes(reference, where)
        return path, parse_artifact_json(raw, path, where)


@dataclass(frozen=True)
class RankResources:
    """One rank's resident bytes and phase peaks. The workspace digest identifies storage shared by rows."""

    rank: int
    resident_bytes: int
    peak_scratch_bytes: int
    activation_bytes: int
    workspace_resident_bytes: int
    workspace_sha256: str
    #: Digest of this rank's resource record before the producer attached the roster.
    bound_sha256: str

    def __post_init__(self):
        price_integer(self.rank, "per-rank resource rank")
        for name in RANK_ADDITIVE_TERMS + RANK_PEAK_TERMS:
            price_integer(getattr(self, name), name)
        price_sha256(self.workspace_sha256, "workspace_sha256")
        price_sha256(self.bound_sha256, "bound_sha256")

    def as_dict(self) -> dict:
        return {name: getattr(self, name)
                for name in ("rank",) + RANK_ADDITIVE_TERMS + RANK_PEAK_TERMS
                + ("workspace_sha256", "bound_sha256")}

    @classmethod
    def from_dict(cls, payload: Mapping, *, where: str = "per-rank resources") -> "RankResources":
        return cls(**exact_price_fields(payload, RANK_FIELDS, where))


@dataclass(frozen=True)
class RuntimeRankResources:
    """A complete ordered rank roster and the slowest rank's median for each priced phase."""

    prefill_ms: float
    decode_ms: float | None
    world_size: int
    #: ``{"prefill": [...], "decode": [...]}``, one median per rank in rank
    #: order. ``prefill_ms``/``decode_ms`` are the slowest rank's entry.
    rank_medians_ms: Mapping[str, tuple[float, ...]]
    #: Each rank reads the same wire artifact. The vector charges its extent once.
    wire_bytes: int
    wire_sha256: str
    ranks: tuple[RankResources, ...]

    def __post_init__(self):
        price_number(self.prefill_ms, "prefill_ms")
        if self.decode_ms is not None:
            price_number(self.decode_ms, "decode_ms")
        price_integer(self.wire_bytes, "wire_bytes")
        price_sha256(self.wire_sha256, "wire_sha256")
        price_integer(self.world_size, "world_size", 1)
        if not isinstance(self.ranks, tuple) or len(self.ranks) != self.world_size:
            size = len(self.ranks) if isinstance(self.ranks, (tuple, list)) else "no"
            raise RuntimePriceError(
                f"per-rank resources must carry exactly one record per rank: world_size "
                f"{self.world_size} against {size} records")
        for entry in self.ranks:
            if not isinstance(entry, RankResources):
                raise RuntimePriceError("per-rank resources must be RankResources records")
        covered = tuple(entry.rank for entry in self.ranks)
        if covered != tuple(range(self.world_size)):
            raise RuntimePriceError(
                f"per-rank resources must cover ranks 0..{self.world_size - 1} once each and "
                f"in order, and they cover {list(covered)}")
        if (not isinstance(self.rank_medians_ms, Mapping)
                or set(self.rank_medians_ms) != {"prefill", "decode"}):
            raise RuntimePriceError(
                "per-rank resources carry one prefill and one decode median for every rank")
        medians = {}
        for phase in ("prefill", "decode"):
            values = self.rank_medians_ms[phase]
            if (not isinstance(values, (tuple, list)) or len(values) != self.world_size):
                raise RuntimePriceError(
                    f"per-rank {phase} medians must name every rank of this world")
            if phase == "decode" and self.decode_ms is None:
                # A row that measured no decode carries no rank median either:
                # an explicit absence, never a zero a reader could price.
                if any(value is not None for value in values):
                    raise RuntimePriceError(
                        "a per-rank row with no priced decode carries no rank decode median")
                medians[phase] = tuple(None for _ in values)
            else:
                medians[phase] = tuple(price_number(value, f"rank {phase} median") for value in values)
        object.__setattr__(self, "rank_medians_ms", MappingProxyType(medians))
        for phase, priced in (("prefill", self.prefill_ms), ("decode", self.decode_ms)):
            if priced is not None and priced != max(medians[phase]):
                raise RuntimePriceError(
                    f"a per-rank row prices the slowest rank's {phase} median, and this row "
                    f"prices {priced} against {max(medians[phase])}")

    def rank(self, index: int) -> RankResources:
        if type(index) is not int or not 0 <= index < self.world_size:
            raise RuntimePriceError(f"rank {index!r} is outside this row's world of {self.world_size}")
        return self.ranks[index]

    def as_dict(self) -> dict:
        return {"schema": RANK_RESOURCES_SCHEMA, "world_size": self.world_size,
                "timing_rule": RANK_TIMING_RULE,
                "prefill_ms": self.prefill_ms, "decode_ms": self.decode_ms,
                "rank_medians_ms": {phase: list(values)
                                    for phase, values in self.rank_medians_ms.items()},
                "wire_bytes": self.wire_bytes, "wire_sha256": self.wire_sha256,
                "ranks": [entry.as_dict() for entry in self.ranks]}

    @classmethod
    def from_dict(cls, payload: Mapping, *, tensor_parallel: int,
                  where: str = "row resources") -> "RuntimeRankResources":
        fields = exact_price_fields(payload, RANK_VECTOR_FIELDS, where)
        if fields["schema"] != RANK_RESOURCES_SCHEMA:
            raise RuntimePriceError(
                f"{where}: unknown per-rank resource schema {fields['schema']!r}")
        if fields["timing_rule"] != RANK_TIMING_RULE:
            raise RuntimePriceError(
                f"{where}: unknown per-rank timing rule {fields['timing_rule']!r}; a rank whose "
                "timing rule is not this one priced something else")
        if fields["world_size"] != tensor_parallel:
            raise RuntimePriceError(
                f"{where}: per-rank resources cover a world of {fields['world_size']!r} where "
                f"this table's context declares tensor_parallel {tensor_parallel}")
        ranks = fields["ranks"]
        if not isinstance(ranks, (list, tuple)):
            raise RuntimePriceError(f"{where}: per-rank resources must be an explicit ordered list")
        medians = fields["rank_medians_ms"]
        if not isinstance(medians, Mapping):
            raise RuntimePriceError(f"{where}: per-rank medians must be an explicit mapping")
        return cls(fields["prefill_ms"], fields["decode_ms"], fields["world_size"],
                   {phase: medians[phase] for phase in ("prefill", "decode") if phase in medians},
                   fields["wire_bytes"], fields["wire_sha256"],
                   tuple(RankResources.from_dict(entry, where=f"{where} rank record")
                         for entry in ranks))


@dataclass(frozen=True)
class RankFixedCharge:
    """The fixed charge and supporting evidence recomputed from each rank's sealed capture."""

    world_size: int
    charge_per_rank: tuple[int, ...]
    per_rank_terms: tuple
    evidence: Mapping
    partition_sha256: str


# Preserve the public class paths that pickles and recorded errors use.
DispatchTableError.__module__ = "prismaquant.serve_dispatch_table"
RuntimePriceError.__module__ = "prismaquant.measured_runtime_prices"
RankResources.__module__ = RuntimeRankResources.__module__ = RuntimePriceError.__module__
ArtifactReader.__module__ = RankFixedCharge.__module__ = "prismaquant.runtime_provenance"

# Existing schema readers import these field checks by their original names.
_object = exact_price_fields
_string = price_string
_sha = price_sha256
_integer = price_integer
_number = price_number
_equal = evidence_equal
_mapping = evidence_mapping
_strict_json = parse_artifact_json
