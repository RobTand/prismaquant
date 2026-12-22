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


def stage1_token_scope(spec: _Doc, has_completion_mask: bool) -> str:
    """The B2 token scope of a Stage 1 draw: ``completion`` when its ``fit_ids`` file carries ``completion_mask``,
    else ``all``. ``spec["token_scope"]`` may name ``all`` to score every target; another request fails closed."""
    scope = spec.get("token_scope", "completion" if has_completion_mask else "all")
    if scope not in ("all", "completion") or (scope == "completion" and not has_completion_mask):
        raise ValueError(f"invalid Stage 1 token_scope {scope!r}")
    return scope


def stage1_decode_always_a16(spec: _Doc, has_completion_mask: bool) -> bool:
    """Whether Stage 1 B2 zeroes decode activation error (Invariant 2) and applies the monotonic upper envelope
    (Invariant 1). Fails closed on non-bool values or when enabled without a ``completion_mask`` on ``fit_ids``."""
    flag = spec.get("decode_always_a16", False)
    if type(flag) is not bool:
        raise ValueError(f"invalid Stage 1 decode_always_a16 {flag!r}")
    if flag and not has_completion_mask:
        raise ValueError("Stage 1 decode_always_a16 requires a completion_mask on fit_ids")
    return flag


def completion_logit_mask(completion_mask, shape):
    """The B2 logit positions of a completion-masked fit draw of token ids ``shape``: logit ``t`` of a row predicts
    token ``t + 1``, so it is priced iff that token is a sampled completion token. A row's last logit predicts none."""
    import torch

    if (not isinstance(completion_mask, torch.Tensor) or completion_mask.dtype != torch.bool
            or completion_mask.ndim != 2 or completion_mask.shape != shape):
        raise ValueError("completion_mask must be a bool tensor shaped like the fit ids")
    logit_mask = torch.zeros_like(completion_mask)
    logit_mask[:, :-1] = completion_mask[:, 1:]
    if not bool(logit_mask.any()):
        raise ValueError("completion_mask has no completion target")
    return logit_mask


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
