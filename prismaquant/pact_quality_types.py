"""The prices and gaps that PACT supplies to the allocator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Protocol, TypeGuard, TypeVar

Scope = TypeVar("Scope")
_VALIDATED_MEASUREMENT = object()


@dataclass(frozen=True, slots=True)
class QualityGap:
    unit: str
    target: str
    coordinate: str
    reason: str
    scope_digest: str
    proposed_anchor: str | None = None
    diagnostics: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class QualityPrice(Generic[Scope]):
    source: Literal["measured", "second_moment"]
    row: Mapping[str, Any]
    scope: Scope
    anchor_refs: tuple[str, ...]
    loo_ref: str | None
    moments: Mapping[str, float] | None = None
    diagnostics: Mapping[str, Any] | None = None
    _validated_token: object = field(default=None, init=False, repr=False, compare=False)

    @property
    def max_abs_log2_error(self) -> float | None:
        """Largest absolute log2 error on held-out anchors in this fit's scope."""
        loo = (self.diagnostics or {}).get("loo")
        return None if loo is None else loo["max_abs_log2_error"]


class QualityResolver(Protocol[Scope]):
    @property
    def ucb_z(self) -> float: ...
    @property
    def compose_tuples(self) -> Any: ...

    def names(self, unit: str, scope: Scope | None = None) -> tuple[str, ...]: ...
    def resolve(self, unit: str, fmt: str, scope: Scope | None = None) -> QualityPrice[Scope] | QualityGap: ...


def is_measured_witness(price: QualityPrice[Scope] | QualityGap | None) -> TypeGuard[QualityPrice[Scope]]:
    return (isinstance(price, QualityPrice) and price.source == "measured"
            and price._validated_token is _VALIDATED_MEASUREMENT)
