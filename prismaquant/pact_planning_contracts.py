"""Share the numeric identity and boundary capacity between PACT plans and workers."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Literal

from .contract_checks import Contract


_check = Contract()
_Doc = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class NumericClass:
    device_arch: str
    dtype_contract: str
    grouped_backend: str
    image_digest: str

    def __post_init__(self) -> None:
        for name, value in self.to_dict().items():
            _check.string(value, where=f"numeric_class.{name}")
        digest = _check.sha256(self.image_digest.lower().removeprefix("sha256:"), where="numeric_class.image_digest")
        object.__setattr__(self, "image_digest", "sha256:" + digest)

    def to_dict(self) -> dict[str, str]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, value: object) -> NumericClass:
        keys = frozenset(f.name for f in fields(cls))
        doc: _Doc = _check.exact_mapping(value, keys=keys, where="numeric_class")
        return cls(**doc)


@dataclass(frozen=True, slots=True)
class CampaignNumericScope:
    capture: NumericClass
    serving: NumericClass

    def __post_init__(self) -> None:
        if not isinstance(self.capture, NumericClass) or not isinstance(self.serving, NumericClass):
            raise ValueError("capture and serving must each be a NumericClass")

    @classmethod
    def from_dict(cls, value: object) -> CampaignNumericScope:
        doc = _check.exact_mapping(value, keys=frozenset(("capture", "serving")), where="numeric_scope")
        return cls(NumericClass.from_dict(doc["capture"]), NumericClass.from_dict(doc["serving"]))


def expected_numeric_class(*records: _Doc, lane: Literal["capture", "serving"] = "capture") -> NumericClass | None:
    """Resolve campaign and job requirements. Only the worker can supply an observation."""
    expected: set[NumericClass] = set()
    for record in records:
        if "numeric_scope" in record:
            scope = record["numeric_scope"]
            if not isinstance(scope, CampaignNumericScope):
                scope = CampaignNumericScope.from_dict(scope)
            expected.add(scope.capture if lane == "capture" else scope.serving)
        for key in ("expected_numeric_class", "numeric_class"):
            if key in record:
                value = record[key]
                expected.add(value if isinstance(value, NumericClass) else NumericClass.from_dict(value))
    if len(expected) > 1:
        raise ValueError(f"conflicting numeric_class requirements for {lane}")
    return next(iter(expected), None)


def check_numeric_class_compat(expected: NumericClass, observed: NumericClass) -> None:
    if not isinstance(expected, NumericClass) or not isinstance(observed, NumericClass):
        raise ValueError("expected and observed must both be NumericClass")
    for name, value in expected.to_dict().items():
        actual = getattr(observed, name)
        if value != actual:
            raise ValueError(f"numeric_class.{name} mismatch, expected {value!r}, observed {actual!r}")


def layer_major_slot_count(layer_count: int, first_layer: int) -> int:
    """Count inputs 1..L. A head-only pass reserves both rolling slots and the head."""
    if (type(layer_count) is not int or type(first_layer) is not int
            or layer_count < 1 or not 0 <= first_layer <= layer_count):
        raise ValueError("invalid LayerMajor layer count or first layer")
    return 3 if first_layer == layer_count else min(layer_count, layer_count - first_layer + 3)
