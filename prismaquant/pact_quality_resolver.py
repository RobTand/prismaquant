"""Price a scoped menu from validated Joint AURA anchors. All fits are read-only."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from math import fsum, isfinite
from types import MappingProxyType
from typing import Any

from .activation_operators import FP8_T2, NVFP4_T2, candidate_activation, candidate_format, format_operator, validate_pact_rate
from .digests import canonical_json_sha256
from .joint_aura_rows import JOINT_CURRENCY, PER_SEQUENCE, validate_joint_aura_entry
from .pact_quality_types import (
    QualityGap, QualityPrice, QualityResolver, _VALIDATED_MEASUREMENT, is_measured_witness,
)

_MODEL = "prismaquant.pact.second_moment.v1"


def _default_route_contract(family, rung):
    validate_pact_rate(family, rung)
    if family in ("PQ_FP4", "PQ_FP4_K1"):
        return "w4a4-nvfp4-e2m1-group16-ue4m3"
    if family == "PQ_FP8":
        return "w8a8-dynamic-e4m3-channel"
    if family == "PQ_BF16":
        return "w16a16-bf16-channel"
    raise ValueError(f"no default activation route for {family}")


def _quality_digest(value):
    return canonical_json_sha256(value, where="PACT quality evidence")


@dataclass(frozen=True, slots=True)
class QualityScopeKey:
    unit: str
    source_weight: str
    family: str
    served_structure: str
    served_recipe: str
    layout: str
    activation_contract: str
    activation_identity: str
    calibration: str
    teacher: str
    estimator: str
    probe_identity: str
    probe_ids: tuple[int, ...]
    sequence_attribution: str | None

    def candidate(self, rung):
        operator = self.activation_contract if self.activation_contract in (FP8_T2, NVFP4_T2) else None
        return candidate_format(f"{self.family}_R{rung}", operator)

    @property
    def digest(self) -> str:
        return _quality_digest(asdict(self))

    @classmethod
    def from_validated_row(cls, row, *, family=None, served_structure=None, served_recipe=None,
                           layout=None, activation_contract=None):
        """Bind the measured cell and its probe coordinates to the admitted recipe."""
        from .pact_campaign_roles import format_lane

        for name, value in (("family", family), ("served_structure", served_structure), ("layout", layout)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"missing_{name}")
        if not (isinstance(served_recipe, Mapping) and served_recipe
                or isinstance(served_recipe, str) and served_recipe.strip()):
            raise ValueError("missing_served_recipe")
        if "error" in row or not validate_joint_aura_entry(row):
            raise ValueError("not_measured_joint_aura")
        operator, probe = row["joint_operator_identity"], row["probe_identity"]
        actual_family, _, rung = format_lane(operator["format"])
        if actual_family != family:
            raise ValueError("anchor_scope_mismatch")
        selected = candidate_activation(operator["format"])
        contract = selected or _default_route_contract(family, rung)
        if operator["activation"].get("activation_contract") != selected:
            raise ValueError("activation_contract_mismatch")
        if activation_contract is not None and activation_contract != contract:
            raise ValueError("activation_contract_mismatch")
        if selected is not None:
            from .format_registry import get_format
            from .joint_aura import activation_identity
            from .joint_served_activation import ROW_TERM_BINDINGS_KEY, require_row_term_binding

            binding = operator["activation"].get("row_terms_v1")
            require_row_term_binding(operator["format"], binding)
            expected = activation_identity(get_format(operator["format"]),
                {ROW_TERM_BINDINGS_KEY: {selected: binding}}, operator["qname"])
            if _quality_digest(operator["activation"]) != _quality_digest(expected):
                raise ValueError("T2 activation identity differs from the selected operator")
            if row.get("input_global_scale") is not None or operator.get("served_activation_policy") is not None:
                raise ValueError("dynamic activation has a donor-scale policy or static scale")
        ids = tuple(row["probe_ids"])
        if any(type(v) is not int for v in ids):
            raise ValueError("probe_coordinates_mismatch")
        estimator = operator["arithmetic"]["aggregation"]
        attribution = None
        if estimator == PER_SEQUENCE:
            sidecar = row.get("sequence_attribution")
            if sidecar is None:
                attribution = _quality_digest({"single_sequence": probe["calibration_shape"]})
            else:
                identity = {k: sidecar[k] for k in ("schema", "scope", "block_geometry", "arithmetic_scope")}
                identity.update({k: sidecar["reconciliation"][k] for k in ("gate_method", "gate_relative")})
                attribution = _quality_digest(identity)
        activation = (operator["activation"], operator.get("served_activation_policy"))
        recipe = dict(served_recipe) if isinstance(served_recipe, Mapping) else served_recipe
        return cls(operator["qname"], _quality_digest(operator["source_weight"]), family,
                   served_structure, _quality_digest(recipe), layout, contract, _quality_digest(activation),
                   probe["calibration_sha256"], probe["source_model"]["content_sha256"], estimator,
                   row["probe_identity_sha256"], ids, attribution)


def _fit_scoped_surface(scope, rates, rows):
    from .rate_surface import SecondMomentRateSurface, RateSurfaceError, second_moment_probe_stats

    if len(rates) < 2:
        raise ValueError("insufficient_anchors")
    activation = None
    energies, crosses, losses, angular = [], [], [], []
    probe_count = len(scope.probe_ids)
    for q in rates:
        row = rows[q]
        if scope.estimator == PER_SEQUENCE and row["probe_identity"]["calibration_shape"][0] > 1:
            components = [c for draw in row["sequence_attribution"]["components_per_probe"] for c in draw]
        else:
            components = row["signed_components_per_probe"]
        values = tuple(c["activation"] for c in components)
        residual = tuple(c["total"] - a for c, a in zip(components, values))
        try:
            energy, cross, loss, ang = second_moment_probe_stats(values, residual, divisor=probe_count)
        except RateSurfaceError as exc:
            raise ValueError("nonfinite_anchor_moments") from exc
        if not (isfinite(energy) and isfinite(cross) and isfinite(loss) and isfinite(ang)):
            raise ValueError("nonfinite_anchor_moments")
        if activation is not None and activation != values:
            raise ValueError("activation_vectors_mismatch")
        activation = values
        energies.append(energy)
        crosses.append(cross)
        losses.append(loss)
        angular.append(ang)
    # Per-sequence squares sum within a draw. Only the independent probes divide the loss.
    # The surface checks the arithmetic operator. The scope binds the served route.
    _, activation_operator = format_operator(scope.candidate(rates[0]))
    return SecondMomentRateSurface(
        scope.unit, scope.family, scope.layout, JOINT_CURRENCY, activation_operator,
        probe_count, fsum(a * a for a in activation), rates, tuple(energies), tuple(crosses),
        tuple(rows[q]["predicted_dloss_stderr"] for q in rates), tuple(losses), tuple(angular),
    )


class ScopedSecondMomentResolver:
    """Resolve one admitted family and recipe. The caller keeps the measured rows immutable.

    An optional campaign ceiling limits the largest absolute log2 holdout error.
    It applies only to predictions. Each prediction names its bracket and the full scoped fit.
    """

    scope_from_row = staticmethod(QualityScopeKey.from_validated_row)

    @property
    def ucb_z(self) -> float:
        return self._ucb_z

    def __init__(self, scope: QualityScopeKey, validated_rows: Mapping[int, Mapping[str, Any]], *,
                 anchor_contexts: Mapping[int, Mapping[str, Any]], admitted_rungs: Iterable[int],
                 ucb_z: float = 0.0, max_loo_abs_log2_error: float | None = None):
        self._scope, self._ucb_z = scope, ucb_z
        if isinstance(ucb_z, bool) or not isfinite(ucb_z) or ucb_z < 0:
            raise ValueError("ucb_z must be finite and nonnegative")
        if max_loo_abs_log2_error is not None and (
                isinstance(max_loo_abs_log2_error, bool) or not isfinite(max_loo_abs_log2_error)
                or max_loo_abs_log2_error < 0):
            raise ValueError("max_loo_abs_log2_error must be finite and nonnegative")
        rates = tuple(admitted_rungs)
        if any(type(rate) is not int for rate in (*rates, *validated_rows)):
            raise ValueError("q256 coordinates must be exact integers")
        self._menu = {scope.candidate(q): q for q in sorted(set(rates))}
        self._rates = tuple(sorted(validated_rows))
        self._measured: dict[int, QualityPrice | QualityGap] = {}
        self._fit_error = self._loo_error = self._loo = self._loo_ref = None
        self._scope_digest = scope.digest
        refs = {}
        for q in self._rates:
            row = validated_rows[q]
            fmt = scope.candidate(q)
            try:
                if q not in anchor_contexts:
                    raise ValueError("missing_anchor_context")
                actual = self.scope_from_row(row, **anchor_contexts[q])
                if actual.sequence_attribution != scope.sequence_attribution:
                    raise ValueError("sequence_attribution_mismatch")
                if actual.probe_ids != scope.probe_ids or actual.probe_identity != scope.probe_identity:
                    raise ValueError("probe_coordinates_mismatch")
                if actual != scope or row["joint_operator_identity"]["format"] != fmt:
                    raise ValueError("anchor_scope_mismatch")
                evidence = {k: row[k] for k in ("joint_operator_identity_sha256", "signed_components_per_probe",
                                                "predicted_dloss", "predicted_dloss_stderr")}
                refs[q] = _quality_digest((self._scope_digest, evidence, row.get("sequence_attribution")))
            except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
                self._measured[q] = self._gap(fmt, str(exc))
                self._fit_error = str(exc)

        moments = {}
        if self._fit_error is None:
            try:
                self._surface = _fit_scoped_surface(scope, self._rates, validated_rows)
                moments = {q: MappingProxyType(self._surface.predict_components(q)) for q in self._rates}
                observed = {q: validated_rows[q]["predicted_dloss"] for q in self._rates}
                self._prepare_loo(tuple(refs.values()), observed, max_loo_abs_log2_error)
            except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
                self._fit_error = str(exc)
        for q, ref in refs.items():
            row = validated_rows[q]
            uncertainty = {"probe_se": row["predicted_dloss_stderr"], "row_se": row.get("row_standard_error")}
            price = QualityPrice("measured", row, scope, (ref,), None, moments.get(q), MappingProxyType(uncertainty))
            object.__setattr__(price, "_validated_token", _VALIDATED_MEASUREMENT)
            self._measured[q] = price

    def _prepare_loo(self, refs, observed, ceiling):
        from .rate_surface import leave_one_anchor_out

        report = leave_one_anchor_out(self._surface, observed_dloss=observed)
        if not report["interior_anchors"]:
            self._loo_error = "loo_requires_interior_anchor"
            return
        bound = report["max_abs_log2_error"]
        if not isfinite(bound):
            self._loo_error = "nonfinite_loo_band"
            return
        holdouts = tuple((r["q256"], r["true_dloss"], r["predicted_dloss"], r["log2_error"])
                         for r in report["per_anchor"])
        loo = {"model": _MODEL, "scope_digest": self._scope_digest, "per_anchor": holdouts,
               "anchor_refs": refs, "max_abs_log2_error": bound}
        self._loo, self._loo_ref = MappingProxyType(loo), _quality_digest(loo)
        if ceiling is not None and bound > ceiling:
            self._loo_error = "loo_error_exceeds_limit"

    def _gap(self, fmt, reason, **evidence):
        return QualityGap(self._scope.unit, fmt, "quality", reason, self._scope_digest, **evidence)

    def names(self, unit: str, scope: QualityScopeKey | None = None) -> tuple[str, ...]:
        return tuple(self._menu) if unit == self._scope.unit and scope in (None, self._scope) else ()

    def resolve(self, unit: str, fmt: str, scope: QualityScopeKey | None = None) -> QualityPrice | QualityGap:
        scope = self._scope if scope is None else scope
        if scope != self._scope or unit != scope.unit:
            return QualityGap(unit, fmt, "quality", "scope_mismatch", scope.digest)
        if fmt not in self._menu:
            return self._gap(fmt, "rung_not_admitted")
        q = self._menu[fmt]
        if q in self._measured:
            return self._measured[q]
        i = bisect_left(self._rates, q)
        if not 0 < i < len(self._rates):
            return self._gap(fmt, "outside_measured_envelope")
        if self._fit_error:
            return self._gap(fmt, self._fit_error)
        lo, hi = self._rates[i - 1:i + 1]
        bracket = (self._measured[lo], self._measured[hi])
        try:
            selected = candidate_activation(fmt)
            contract = selected or _default_route_contract(scope.family, q)
            if contract != scope.activation_contract:
                return self._gap(fmt, "activation_contract_mismatch")
            moments = self._surface.predict_components(q)
        except (ValueError, ArithmeticError) as exc:
            return self._gap(fmt, str(exc))
        loss = moments["predicted_dloss"]
        refs = tuple(anchor.anchor_refs[0] for anchor in bracket)
        diagnostics = {"model": _MODEL, "bracket_q256": (lo, hi), "anchor_refs": refs, "loo": self._loo,
                       "anchor_uncertainty": tuple(a.diagnostics for a in bracket)}
        if self._loo_error:
            diagnostics["loo_error"] = self._loo_error
        if all(loss < a.row["predicted_dloss"] for a in bracket):
            return self._gap(fmt, "unmeasured_interior_minimum", proposed_anchor=fmt,
                             diagnostics={**diagnostics, "moments": moments, "loo_ref": self._loo_ref})
        if self._ucb_z:
            return self._gap(fmt, "ucb_requires_paired_signed_probes")
        if self._loo_error:
            return self._gap(fmt, self._loo_error, diagnostics=diagnostics)
        row = {"predicted_dloss": loss, "cost_source": "second_moment", "cost_currency": JOINT_CURRENCY}
        return QualityPrice("second_moment", MappingProxyType(row), scope, refs, self._loo_ref,
                            MappingProxyType(moments), MappingProxyType(diagnostics))
