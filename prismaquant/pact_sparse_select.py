"""Target-driven sparse interpolated PACT selection for routed URTQ1 campaigns (#6635).

Extends the two-level rate-shape Bühlmann–Straub hierarchical prior (``pact_routed_tiered_dp``) with:
1. Deterministic stratified Wave-0 panel selection (certainty top-K + seeded uniform-without-replacement random
   stratum strictly over active experts with positive exposure) paired with frozen full-layer anchor rung(s) ``C_0``.
2. Exact Wave-0 surface fitting: span-level Bühlmann–Straub moments strictly on ``C_0``, Horvitz–Thompson ratio
   rate shapes ``s_hat[L, p, r] = T_y / T_x`` (design-unbiased totals ``T_y, T_x``) with Taylor-linearized
   log-ratio variance under exact finite-population correction (and unestimated-variance guard when usable random
   draws vanish), and leave-one-layer-out cross-fitted depth Empirical Bayes (quadratic for ``>= 4`` layers,
   linear for ``3``, constant for ``2``).
3. Strictly separated Wave-1 winners-only acquisition (zero expected improvement) plus iterative acquire-and-charge
   deterministic guard fallback, and executable sparse-only pricing (``post_theta`` default: frozen Wave-0
   ``(s_tilde, k_L)`` with updated per-expert scalar ``theta_e`` over non-fill acquired admitted cells; or
   ``frozen_rank1``).
4. Predicted-seconds work-unit packing and fail-closed ``prismaquant.selective_encode_manifest.v1`` construction
   and validation enforcing hard ceilings (``<= 555s``, ``<= 16`` experts), recomputed per-unit timing from the
   recorded rate model, per-cell provenance ``cells_by_kind``, exact Wave-0 coverage, both expert-rung (``1x``)
   and leaf-cell (``P x``) cost accounting, and explicit labeling, charging, and exclusion of ``fill`` padding cells
   from population and ``theta_e`` fits.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Callable, Mapping, Sequence

import numpy as np

from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT as codec
from .pact_routed_tiered_dp import (
    BuhlmannStraubMoments,
    DEFAULT_ROUTING_PRIOR_BETA,
    apply_buhlmann_straub_prior,
    buhlmann_straub_rate_shape_moments,
)

MANIFEST_SCHEMA = "prismaquant.selective_encode_manifest.v1"
NATIVE_MXFP4 = "MXFP4_NATIVE"
MXFP4_Q256 = 1088  # Two 4-bit codes per byte and one scale byte per 32 weights.
PRICE_MODE_POST_THETA = "post_theta"
PRICE_MODE_FROZEN_RANK1 = "frozen_rank1"
PRICE_MODES = (PRICE_MODE_POST_THETA, PRICE_MODE_FROZEN_RANK1)
CELL_KINDS = ("anchor", "panel_certainty", "panel_random", "winner", "guard_fallback", "fill")
WAVE0_NON_FILL_KINDS = frozenset({"anchor", "panel_certainty", "panel_random"})
WAVE1_NON_FILL_KINDS = frozenset({"winner", "guard_fallback"})

MAX_UNIT_SECONDS_CEILING = 555.0
MAX_EXPERTS_PER_UNIT_CEILING = 16

DEFAULT_PANEL_CERTAINTY = 16
DEFAULT_PANEL_RANDOM = 16
DEFAULT_MAX_UNIT_SECONDS = MAX_UNIT_SECONDS_CEILING
DEFAULT_BASE_OVERHEAD_SECONDS = 12.0
DEFAULT_SECONDS_PER_EXPERT_RUNG = 8.0
DEFAULT_HOST_MAX_EXPERTS = MAX_EXPERTS_PER_UNIT_CEILING
DEFAULT_PREFERRED_EXPERT_MULTIPLE = 8
DEFAULT_B2_PROBES = 1
DEFAULT_MIN_DEPTH_EB_LAYERS = 4

_VAR_LOG_FLOOR = 1e-5
_DEPTH_EB_RIDGE = 1e-8
_DEPTH_EB_TAU2_FLOOR = 1e-4

check = Contract(ValueError, "sparse PACT: ")


def _check_positive_strictly_increasing_ints(values: Sequence[int], name: str, *, min_len: int = 1) -> tuple[int, ...]:
    check.require(
        isinstance(values, (tuple, list))
        and len(values) >= min_len
        and all(type(v) is int and v > 0 for v in values)
        and all(a < b for a, b in zip(values, values[1:])),
        f"{name} must be at least {min_len} strictly increasing positive integer(s)",
    )
    return tuple(values)


def _check_nonneg_strictly_increasing_ints(values: Sequence[int], name: str, *, min_len: int = 1) -> tuple[int, ...]:
    check.require(
        isinstance(values, (tuple, list))
        and len(values) >= min_len
        and all(type(v) is int and v >= 0 for v in values)
        and all(a < b for a, b in zip(values, values[1:])),
        f"{name} must be at least {min_len} strictly increasing non-negative integer(s)",
    )
    return tuple(values)


def _check_nonneg_int(value: int, name: str) -> int:
    check.require(type(value) is int and value >= 0, f"{name} must be a non-negative integer")
    return value


def _check_pos_int(value: int, name: str) -> int:
    check.require(type(value) is int and value > 0, f"{name} must be a positive integer")
    return value


def _check_finite_number(value: float, name: str, *, strictly_positive: bool = False) -> float:
    check.require(
        type(value) in (int, float)
        and math.isfinite(value)
        and (value > 0.0 if strictly_positive else value >= 0.0),
        f"{name} must be a finite {'positive' if strictly_positive else 'non-negative'} number",
    )
    return float(value)


def _float_array(values, ndim: int, name: str, *, allow_nan: bool = False) -> np.ndarray:
    try:
        cells = np.asarray(values, dtype=object)
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"sparse PACT: {name} must be a rectangular numeric array") from error
    check.require(
        not any(isinstance(x, (bool, np.bool_)) for x in cells.flat),
        f"{name} must not hold booleans",
    )
    check.require(arr.ndim == ndim and arr.size > 0, f"{name} must be a non-empty {ndim}D numeric array")
    if not allow_nan:
        check.require(bool(np.isfinite(arr).all() and (arr >= 0.0).all()), f"{name} must hold finite non-negative numbers")
    return arr


def _bool_array(values, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        cells = np.asarray(values, dtype=object)
        arr = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"sparse PACT: {name} must be a rectangular boolean array") from error
    check.require(
        arr.shape == shape and all(isinstance(x, (bool, np.bool_)) for x in cells.flat),
        f"{name} must be a boolean array with shape {shape}",
    )
    return arr.astype(bool)


@dataclass(frozen=True)
class SparsePanelConfig:
    """Configuration for Wave-0 panel selection, depth-EB surface fitting, and executable pricing."""

    anchor_rungs: tuple[int, ...]
    panel_certainty: int = DEFAULT_PANEL_CERTAINTY
    panel_random: int = DEFAULT_PANEL_RANDOM
    seed: int = 0
    routing_prior_beta: float = DEFAULT_ROUTING_PRIOR_BETA
    use_depth_eb: bool = True
    price_mode: str = PRICE_MODE_POST_THETA
    b2_probes: int = DEFAULT_B2_PROBES

    def __post_init__(self) -> None:
        _check_positive_strictly_increasing_ints(self.anchor_rungs, "anchor_rungs", min_len=1)
        _check_nonneg_int(self.panel_certainty, "panel_certainty")
        _check_nonneg_int(self.panel_random, "panel_random")
        check.require(
            self.panel_certainty + self.panel_random >= 1,
            "panel_certainty + panel_random must be at least 1",
        )
        check.require(type(self.seed) is int, "seed must be an integer")
        check.require(
            type(self.routing_prior_beta) in (int, float)
            and math.isfinite(self.routing_prior_beta)
            and 0.0 < self.routing_prior_beta < 1.0,
            "routing_prior_beta must lie in (0, 1)",
        )
        check.require(type(self.use_depth_eb) is bool, "use_depth_eb must be a bool")
        check.require(self.price_mode in PRICE_MODES, f"price_mode must be one of {PRICE_MODES}")
        _check_pos_int(self.b2_probes, "b2_probes")


@dataclass(frozen=True)
class Wave0Panel:
    """Deterministic stratified Wave-0 observation plan across routed MoE layers."""

    layers: tuple[int, ...]
    experts_by_layer: dict[int, tuple[int, ...]]
    certainty_experts: dict[int, tuple[int, ...]]
    random_experts: dict[int, tuple[int, ...]]
    tier_rungs: tuple[int, ...]
    anchor_rungs: tuple[int, ...]
    seed: int

    def layer_observation_mask(self, layer: int) -> np.ndarray:
        """Boolean ``(E, K)`` mask of cells observed in Wave 0 for ``layer``."""
        check.require(layer in self.experts_by_layer, f"unknown layer {layer}")
        experts = self.experts_by_layer[layer]
        e_idx = {e: i for i, e in enumerate(experts)}
        rung_idx = {q: r for r, q in enumerate(self.tier_rungs)}
        mask = np.zeros((len(experts), len(self.tier_rungs)), dtype=bool)
        for q in self.anchor_rungs:
            mask[:, rung_idx[q]] = True
        for e in self.certainty_experts[layer]:
            mask[e_idx[e], :] = True
        for e in self.random_experts[layer]:
            mask[e_idx[e], :] = True
        return mask

    def cell_kind_map(self, layer: int) -> dict[tuple[int, int], str]:
        """Exact Wave-0 provenance label for every Wave-0 observed ``(expert_id, rung_q256)`` cell."""
        check.require(layer in self.experts_by_layer, f"unknown layer {layer}")
        anchors = set(self.anchor_rungs)
        cert = set(self.certainty_experts[layer])
        rand = set(self.random_experts[layer])
        kinds: dict[tuple[int, int], str] = {}
        for e in self.experts_by_layer[layer]:
            for q in self.tier_rungs:
                if q in anchors:
                    kinds[(e, q)] = "anchor"
                elif e in cert:
                    kinds[(e, q)] = "panel_certainty"
                elif e in rand:
                    kinds[(e, q)] = "panel_random"
        return kinds


@dataclass(frozen=True)
class Wave0LayerEvidence:
    """Leak-free Wave-0 observation payload for one routed MoE layer.

    Only cells inside ``observed_mask`` (Wave-0 anchors union stratified panel) are ever read. Unobserved cells
    may hold ``NaN`` so any accidental leakage fails closed immediately.
    """

    layer: int
    projections: tuple[str, ...]
    experts: tuple[int, ...]
    span_weights: tuple[int, ...]
    span_exposure: np.ndarray  # (P, R, E) non-negative finite
    common_anchor_cells: tuple[tuple[str, int], ...]  # frozen C_0: (proj, rung_q256) pairs
    anchor_span_b2: np.ndarray  # (len(C_0), R, E) non-negative finite
    observed_b2: np.ndarray  # (P, E, K) finite non-negative where observed & admitted; NaN permitted elsewhere
    observed_mask: np.ndarray  # (E, K) bool; must match Wave-0 panel mask exactly
    admitted_mask: np.ndarray  # (P, E, K) bool; guard admission on observed cells
    panel_certainty: tuple[int, ...]
    panel_random: tuple[int, ...]
    native_rungs: tuple[int, ...] = ()


@dataclass(frozen=True)
class Wave0Surface:
    """Frozen Wave-0 hierarchical rate surface derived strictly from Wave-0 evidence."""

    layers: tuple[int, ...]
    projections: tuple[str, ...]
    experts_by_layer: dict[int, tuple[int, ...]]
    tier_rungs: tuple[int, ...]
    anchor_rungs: tuple[int, ...]
    routing_prior_beta: float
    depth_eb_degree: int
    k_by_layer: dict[int, float | None]
    moments_by_layer: dict[int, BuhlmannStraubMoments]
    theta_wave0: dict[int, np.ndarray]  # layer -> (E,)
    s_hat: dict[int, np.ndarray]  # layer -> (P, K)
    var_log_s: dict[int, np.ndarray]  # layer -> (P, K)
    s_tilde: dict[int, np.ndarray]  # layer -> (P, K)
    sampled_ok: dict[int, np.ndarray]  # layer -> (P, K) bool
    frozen_planned_by_proj: dict[int, np.ndarray]  # layer -> (P, E, K)
    frozen_planned_b2: dict[int, np.ndarray]  # layer -> (E, K)


@dataclass(frozen=True)
class PackerConfig:
    """Predicted-seconds work-unit packer constraints for selective encode manifests."""

    max_unit_seconds: float = DEFAULT_MAX_UNIT_SECONDS
    base_overhead_seconds: float = DEFAULT_BASE_OVERHEAD_SECONDS
    seconds_per_expert_rung: float | Mapping[int, float] = DEFAULT_SECONDS_PER_EXPERT_RUNG
    max_experts_per_unit: int = DEFAULT_HOST_MAX_EXPERTS
    preferred_expert_multiple: int = DEFAULT_PREFERRED_EXPERT_MULTIPLE
    allow_fill: bool = False

    def __post_init__(self) -> None:
        _check_finite_number(self.max_unit_seconds, "max_unit_seconds", strictly_positive=True)
        check.require(
            self.max_unit_seconds <= MAX_UNIT_SECONDS_CEILING,
            f"max_unit_seconds {self.max_unit_seconds} exceeds hard ceiling {MAX_UNIT_SECONDS_CEILING}",
        )
        _check_finite_number(self.base_overhead_seconds, "base_overhead_seconds", strictly_positive=False)
        check.require(
            self.base_overhead_seconds < self.max_unit_seconds,
            "base_overhead_seconds must be strictly less than max_unit_seconds",
        )
        if isinstance(self.seconds_per_expert_rung, Mapping):
            check.require(bool(self.seconds_per_expert_rung), "seconds_per_expert_rung mapping must be non-empty")
            for q, sec in self.seconds_per_expert_rung.items():
                _check_pos_int(q, "seconds_per_expert_rung key")
                _check_finite_number(sec, f"seconds_per_expert_rung[{q}]", strictly_positive=True)
        else:
            _check_finite_number(self.seconds_per_expert_rung, "seconds_per_expert_rung", strictly_positive=True)
        _check_pos_int(self.max_experts_per_unit, "max_experts_per_unit")
        check.require(
            self.max_experts_per_unit <= MAX_EXPERTS_PER_UNIT_CEILING,
            f"max_experts_per_unit {self.max_experts_per_unit} exceeds hard ceiling {MAX_EXPERTS_PER_UNIT_CEILING}",
        )
        _check_pos_int(self.preferred_expert_multiple, "preferred_expert_multiple")
        check.require(type(self.allow_fill) is bool, "allow_fill must be a bool")

    def rung_seconds(self, rung_q256: int) -> float:
        if isinstance(self.seconds_per_expert_rung, Mapping):
            check.require(
                rung_q256 in self.seconds_per_expert_rung,
                f"seconds_per_expert_rung lacks rung R{rung_q256}",
            )
            return float(self.seconds_per_expert_rung[rung_q256])
        return float(self.seconds_per_expert_rung)

    def unit_seconds(self, n_experts: int, rates_q256: Sequence[int]) -> float:
        return self.base_overhead_seconds + float(n_experts) * sum(self.rung_seconds(q) for q in rates_q256)


def select_wave0_panel(
    layer_exposures: Mapping[int, np.ndarray],
    tier_rungs: Sequence[int],
    config: SparsePanelConfig,
    *,
    experts_by_layer: Mapping[int, Sequence[int]] | None = None,
) -> Wave0Panel:
    """Select deterministic stratified Wave-0 panels (certainty top-K + seeded random stratum).

    ``layer_exposures[L]`` may be either ``(E,)`` per-expert exposure or ``(P, E)`` per-projection exposure
    (averaged across projections for certainty ranking). Per-layer RNG seeds derive from ``(config.seed, layer)``
    via ``np.random.SeedSequence``, so the panel is invariant to dict iteration order.
    """
    rungs = _check_positive_strictly_increasing_ints(tier_rungs, "tier_rungs", min_len=2)
    check.require(
        set(config.anchor_rungs) <= set(rungs),
        f"anchor_rungs {config.anchor_rungs} must be a subset of tier_rungs {rungs}",
    )
    check.require(bool(layer_exposures), "layer_exposures must be non-empty")
    layers = _check_nonneg_strictly_increasing_ints(sorted(layer_exposures), "layers", min_len=1)

    resolved_experts: dict[int, tuple[int, ...]] = {}
    certainty: dict[int, tuple[int, ...]] = {}
    random_stratum: dict[int, tuple[int, ...]] = {}

    for layer in layers:
        raw = layer_exposures[layer]
        arr = np.asarray(raw, dtype=np.float64)
        check.require(
            arr.ndim in (1, 2) and arr.size > 0 and bool(np.isfinite(arr).all() and (arr >= 0.0).all()),
            f"layer {layer}: exposure must be a non-empty 1D or 2D finite non-negative array",
        )
        v_tot = arr.mean(axis=0) if arr.ndim == 2 else arr
        n_experts = int(v_tot.shape[0])
        check.require(n_experts >= 2, f"layer {layer}: need at least 2 experts (got {n_experts})")

        if experts_by_layer is not None:
            check.require(layer in experts_by_layer, f"experts_by_layer missing layer {layer}")
            ex_ids = _check_nonneg_strictly_increasing_ints(list(experts_by_layer[layer]), f"layer {layer} experts", min_len=2)
            check.require(len(ex_ids) == n_experts, f"layer {layer}: experts length differs from exposure")
        else:
            ex_ids = tuple(range(n_experts))
        resolved_experts[layer] = ex_ids

        # Partition strictly over active experts (positive exposure); zero-exposure experts never enter panel strata.
        active_pos = [i for i in range(n_experts) if float(v_tot[i]) > 0.0]
        check.require(bool(active_pos), f"layer {layer}: no active expert with positive exposure")
        order = sorted(active_pos, key=lambda i: (-float(v_tot[i]), ex_ids[i]))
        k_cert = min(config.panel_certainty, len(order))
        cert_pos = order[:k_cert]
        rem_pos = order[k_cert:]
        if rem_pos:
            check.require(
                config.panel_random >= 1,
                f"layer {layer}: {len(rem_pos)} non-certainty active experts require panel_random >= 1 "
                "for positive inclusion probability",
            )
        k_rand = min(config.panel_random, len(rem_pos))
        if k_rand > 0:
            # Normalize signed integer seed into non-negative words for SeedSequence.
            seed_words = [1 if config.seed < 0 else 0, abs(config.seed), layer]
            rng = np.random.default_rng(np.random.SeedSequence(seed_words))
            chosen = rng.choice(len(rem_pos), size=k_rand, replace=False)
            rand_pos = [rem_pos[int(i)] for i in chosen]
        else:
            rand_pos = []

        certainty[layer] = tuple(sorted(ex_ids[i] for i in cert_pos))
        random_stratum[layer] = tuple(sorted(ex_ids[i] for i in rand_pos))

    return Wave0Panel(
        layers=layers,
        experts_by_layer=resolved_experts,
        certainty_experts=certainty,
        random_experts=random_stratum,
        tier_rungs=rungs,
        anchor_rungs=config.anchor_rungs,
        seed=config.seed,
    )


def _depth_design_matrix(layers: Sequence[int], degree: int) -> np.ndarray:
    """Centered, unit-scaled polynomial design matrix over sorted layer indices."""
    ls = np.asarray(layers, dtype=np.float64)
    if degree <= 0:
        return np.ones((len(layers), 1), dtype=np.float64)
    lo, hi = float(ls.min()), float(ls.max())
    span = max(hi - lo, 1.0)
    z = 2.0 * (ls - lo) / span - 1.0
    cols = [np.ones_like(z)]
    for d in range(1, degree + 1):
        cols.append(z ** d)
    return np.column_stack(cols)


def _depth_eb_degree(n_observed_layers: int, use_depth_eb: bool) -> int:
    if not use_depth_eb or n_observed_layers < 2:
        return -1
    if n_observed_layers >= DEFAULT_MIN_DEPTH_EB_LAYERS:
        return 2
    if n_observed_layers == 3:
        return 1
    return 0


def _nearest_anchor_index(rung_q256: int, anchor_indices: Sequence[int], tier_rungs: Sequence[int]) -> int:
    return min(anchor_indices, key=lambda ai: (abs(tier_rungs[ai] - rung_q256), tier_rungs[ai]))


def fit_wave0_surface(
    layer_evidences: Sequence[Wave0LayerEvidence],
    tier_rungs: Sequence[int],
    config: SparsePanelConfig,
) -> Wave0Surface:
    """Fit the frozen Wave-0 hierarchical rate surface strictly from Wave-0 observations.

    1. Validates that each layer's ``observed_mask`` matches its exact Wave-0 ``(anchors U panel)`` cells so no
       Wave-1 or unobserved ground-truth B2 can ever leak into population parameters ``(s_tilde, k_L, theta_wave0)``.
    2. Fits exact span-level Bühlmann–Straub moments ``k_L`` and expert scalar ``theta_wave0`` strictly over the
       frozen common anchor set ``C_0`` using ``pact_routed_tiered_dp``.
    3. Estimates guard-unbiased Horvitz–Thompson ratio rate shapes ``s_hat[L, p, r] = T_y / T_x`` and exact
       finite-population random-stratum variance ``var_log_s[L, p, r]``.
    4. Applies leave-one-layer-out cross-fitted depth Empirical Bayes shrinkage across layers (quadratic for
       ``>= 4`` layers, linear for ``3``, constant for ``2``).
    """
    rungs = _check_positive_strictly_increasing_ints(tier_rungs, "tier_rungs", min_len=2)
    check.require(
        set(config.anchor_rungs) <= set(rungs),
        f"anchor_rungs {config.anchor_rungs} must be a subset of tier_rungs {rungs}",
    )
    check.require(bool(layer_evidences), "layer_evidences must be non-empty")

    by_layer: dict[int, Wave0LayerEvidence] = {}
    for ev in layer_evidences:
        check.require(isinstance(ev, Wave0LayerEvidence), "layer_evidences must hold Wave0LayerEvidence records")
        _check_nonneg_int(ev.layer, "layer")
        check.require(ev.layer not in by_layer, f"duplicate layer {ev.layer} in layer_evidences")
        by_layer[ev.layer] = ev

    layers = tuple(sorted(by_layer))
    first = by_layer[layers[0]]
    projections = tuple(first.projections)
    check.require(
        bool(projections) and all(isinstance(p, str) and bool(p) for p in projections)
        and len(set(projections)) == len(projections),
        "projections must be non-empty unique strings",
    )
    n_proj = len(projections)
    n_rungs = len(rungs)
    proj_idx = {p: i for i, p in enumerate(projections)}
    rung_idx = {q: i for i, q in enumerate(rungs)}
    anchor_set = set(config.anchor_rungs)
    native = first.native_rungs
    check.require(native in ((), (MXFP4_Q256,)) and set(native) <= anchor_set, "invalid native MXFP4 anchor")
    anchor_indices = tuple(rung_idx[q] for q in config.anchor_rungs if q not in native)
    check.require(anchor_indices, "rate-shape fitting needs a positive-loss anchor")

    experts_by_layer: dict[int, tuple[int, ...]] = {}
    k_by_layer: dict[int, float | None] = {}
    moments_by_layer: dict[int, BuhlmannStraubMoments] = {}
    theta_wave0: dict[int, np.ndarray] = {}
    s_hat_by_layer: dict[int, np.ndarray] = {}
    var_log_by_layer: dict[int, np.ndarray] = {}
    sampled_ok_by_layer: dict[int, np.ndarray] = {}
    exact_census_by_layer: dict[int, bool] = {}
    v_pe_by_layer: dict[int, np.ndarray] = {}

    for layer in layers:
        ev = by_layer[layer]
        check.require(tuple(ev.projections) == projections, f"layer {layer}: projections differ from layer {layers[0]}")
        experts = _check_nonneg_strictly_increasing_ints(ev.experts, f"layer {layer} experts", min_len=2)
        n_experts = len(experts)
        e_pos = {e: i for i, e in enumerate(experts)}
        experts_by_layer[layer] = experts

        # Validate panel membership and exact Wave-0 observation mask (leak-freedom fence).
        cert_set = set(ev.panel_certainty)
        rand_set = set(ev.panel_random)
        check.require(
            len(cert_set) == len(ev.panel_certainty)
            and len(rand_set) == len(ev.panel_random)
            and cert_set.isdisjoint(rand_set)
            and (cert_set | rand_set) <= set(experts)
            and bool(cert_set | rand_set),
            f"layer {layer}: invalid or overlapping Wave-0 panel_certainty / panel_random",
        )
        expected_obs = np.zeros((n_experts, n_rungs), dtype=bool)
        check.require(ev.native_rungs == native, "native anchors differ across layers")
        for q in config.anchor_rungs:
            expected_obs[:, rung_idx[q]] = True
        for e in cert_set | rand_set:
            expected_obs[e_pos[e], :] = True
        obs_mask = _bool_array(ev.observed_mask, (n_experts, n_rungs), f"layer {layer} observed_mask")
        check.require(
            bool(np.array_equal(obs_mask, expected_obs)),
            f"layer {layer}: observed_mask does not match exact Wave-0 (anchors U panel) mask",
        )
        adm_mask = _bool_array(ev.admitted_mask, (n_proj, n_experts, n_rungs), f"layer {layer} admitted_mask")
        check.require(
            not bool(np.any(adm_mask & (~obs_mask)[None, :, :])),
            f"layer {layer}: admitted_mask cannot be True on unobserved cells",
        )
        obs_b2 = _float_array(ev.observed_b2, 3, f"layer {layer} observed_b2", allow_nan=True)
        check.require(obs_b2.shape == (n_proj, n_experts, n_rungs), f"layer {layer}: observed_b2 shape mismatch")
        # Validate observed admitted cells are finite non-negative; never touch unobserved entries!
        if bool(adm_mask.any()):
            vals_adm = obs_b2[adm_mask]
            check.require(
                bool(np.isfinite(vals_adm).all() and (vals_adm >= 0.0).all()),
                f"layer {layer}: observed admitted B2 holds non-finite or negative value",
            )

        # Validate span weights, exposure, and frozen C_0 anchor span B2.
        check.require(
            isinstance(ev.span_weights, (tuple, list))
            and len(ev.span_weights) >= 2
            and all(type(w) is int and w > 0 for w in ev.span_weights),
            f"layer {layer}: span_weights must be at least 2 positive integers",
        )
        n_spans = len(ev.span_weights)
        span_exp = _float_array(ev.span_exposure, 3, f"layer {layer} span_exposure")
        check.require(span_exp.shape == (n_proj, n_spans, n_experts), f"layer {layer}: span_exposure shape mismatch")
        v_pe = span_exp.sum(axis=1)  # (P, E)
        v_pe_by_layer[layer] = v_pe

        check.require(
            isinstance(ev.common_anchor_cells, (tuple, list))
            and bool(ev.common_anchor_cells)
            and len(set(ev.common_anchor_cells)) == len(ev.common_anchor_cells),
            f"layer {layer}: common_anchor_cells C_0 must be non-empty unique (proj, rung) pairs",
        )
        for cp, cq in ev.common_anchor_cells:
            check.require(cp in proj_idx and cq in anchor_set, f"layer {layer}: C_0 cell {(cp, cq)!r} outside anchors")
        anchor_span_b2 = _float_array(ev.anchor_span_b2, 3, f"layer {layer} anchor_span_b2")
        check.require(
            anchor_span_b2.shape == (len(ev.common_anchor_cells), n_spans, n_experts),
            f"layer {layer}: anchor_span_b2 shape mismatch",
        )

        # Reconcile C_0 span_b2 against observed_b2 and enforce zero-exposure -> zero B2.
        total_w = sum(ev.span_weights)
        w_fracs = [Fraction(w, total_w) for w in ev.span_weights]
        c_span_exp = []
        y_e = np.zeros(n_experts, dtype=np.float64)
        v_bar_e = np.zeros(n_experts, dtype=np.float64)
        for ci, (cp, cq) in enumerate(ev.common_anchor_cells):
            pi, ri = proj_idx[cp], rung_idx[cq]
            v_p = v_pe[pi]
            act = v_p > 0.0
            check.require(bool(act.any()), f"layer {layer}.{cp}: no active expert")
            check.require(
                bool(adm_mask[pi, act, ri].all()),
                f"layer {layer}.{cp}/R{cq}: common anchor cell is not admitted by all active experts",
            )
            check.require(
                not bool(np.any((span_exp[pi] == 0.0) & (anchor_span_b2[ci] > 0.0))),
                f"layer {layer}.{cp}/R{cq}: zero-exposure span cell has nonzero B2",
            )
            for ei in range(n_experts):
                if v_p[ei] == 0.0:
                    check.require(
                        bool((anchor_span_b2[ci, :, ei] == 0.0).all()),
                        f"layer {layer}.{cp}/R{cq} expert {experts[ei]}: zero-exposure anchor span B2 nonzero",
                    )
                    if adm_mask[pi, ei, ri]:
                        check.require(
                            obs_b2[pi, ei, ri] == 0.0,
                            f"layer {layer}.{cp}/R{cq} expert {experts[ei]}: zero-exposure observed B2 nonzero",
                        )
                    continue
                reconciled = float(sum(w_fracs[s] * Fraction(float(anchor_span_b2[ci, s, ei])) for s in range(n_spans)))
                got_b2 = float(obs_b2[pi, ei, ri])
                check.require(
                    math.isclose(reconciled, got_b2, rel_tol=1e-12, abs_tol=1e-15),
                    f"layer {layer}.{cp}/R{cq} expert {experts[ei]}: weighted anchor_span_b2 ({reconciled}) disagrees with observed_b2 ({got_b2})",
                )
            c_span_exp.append(span_exp[pi])
            b_c = np.where(act, obs_b2[pi, :, ri], 0.0)
            b_c_max = float(b_c[act].max())
            check.require(b_c_max > 0.0, f"layer {layer}.{cp}/R{cq}: common anchor cell has zero pooled B2")
            b_c_norm = b_c / b_c_max
            p_c_norm = float(b_c_norm[act].sum()) / float(v_p[act].sum())
            check.require(math.isfinite(p_c_norm) and p_c_norm > 0.0, f"layer {layer}.{cp}/R{cq}: invalid pooled sensitivity")
            y_e += np.where(act, b_c_norm / p_c_norm, 0.0)
            v_bar_e += v_p

        y_e /= float(len(ev.common_anchor_cells))
        v_bar_e /= float(len(ev.common_anchor_cells))
        any_active = np.any(v_pe > 0.0, axis=0)
        check.require(
            bool(np.array_equal(v_bar_e > 0.0, any_active)),
            f"layer {layer}: active expert has zero exposure on common anchor cells",
        )

        # 1. Exact #6631 span-level Bühlmann–Straub moments over frozen C_0 ONLY.
        moments = buhlmann_straub_rate_shape_moments(c_span_exp, anchor_span_b2, ev.span_weights)
        moments_by_layer[layer] = moments
        k_by_layer[layer] = moments.k

        # 2. Shared scalar expert sensitivity theta_wave0[L] via apply_buhlmann_straub_prior.
        _, s_pool_y, s_eb_y, _ = apply_buhlmann_straub_prior(
            v_bar_e, y_e[:, None], k=moments.k, beta=config.routing_prior_beta,
        )
        check.require(
            math.isclose(float(s_pool_y[0]), 1.0, rel_tol=1e-11, abs_tol=1e-11),
            f"layer {layer}: normalized C_0 pooled sensitivity must equal 1 (got {s_pool_y[0]})",
        )
        theta_l = s_eb_y[:, 0]
        theta_wave0[layer] = theta_l

        # Check zero-exposure -> zero B2 on ALL observed admitted cells (not just C_0).
        for pi in range(n_proj):
            zero_e = v_pe[pi] == 0.0
            for ri in range(n_rungs):
                bad_zero = zero_e & adm_mask[pi, :, ri]
                if bool(bad_zero.any()):
                    check.require(
                        bool((obs_b2[pi, bad_zero, ri] == 0.0).all()),
                        f"layer {layer}.{projections[pi]}/R{rungs[ri]}: zero-exposure expert has nonzero observed B2",
                    )

        # 3. Horvitz–Thompson ratio s_hat[L, p, r] = T_y / T_x + linearized log-ratio variance with exact FPC.
        # Population strata are defined strictly over active experts (positive exposure) so unseen experts neither
        # inflate random-stratum weights nor consume panel slots, and every non-certainty active expert has
        # positive inclusion probability.
        active_set = {experts[i] for i in range(n_experts) if bool(any_active[i])}
        check.require(bool(active_set), f"layer {layer}: no active expert with positive exposure")
        check.require(
            (cert_set | rand_set) <= active_set,
            f"layer {layer}: zero-exposure experts cannot belong to Wave-0 certainty or random panel",
        )
        cert_idx = np.array([e_pos[e] for e in ev.panel_certainty], dtype=np.int64)
        rand_idx = np.array([e_pos[e] for e in ev.panel_random], dtype=np.int64)
        n_active = len(active_set)
        n_rand_pop = n_active - len(cert_idx)
        m_rand = len(rand_idx)
        if n_rand_pop > 0:
            check.require(
                m_rand >= 1,
                f"layer {layer}: {n_rand_pop} non-certainty active experts have zero random draws "
                "(zero inclusion probability)",
            )
        exact_census = (n_rand_pop == m_rand)
        exact_census_by_layer[layer] = exact_census
        w_rand = (float(n_rand_pop) / float(m_rand)) if m_rand > 0 else 0.0

        s_hat = np.zeros((n_proj, n_rungs), dtype=np.float64)
        var_log = np.zeros((n_proj, n_rungs), dtype=np.float64)
        s_ok = np.zeros((n_proj, n_rungs), dtype=bool)

        for pi in range(n_proj):
            v_p = v_pe[pi]
            for ri, q in enumerate(rungs):
                if q in native:
                    check.require(adm_mask[pi, :, ri].all() and (obs_b2[pi, :, ri] == 0).all(),
                                  f"layer {layer}: native anchor must be lossless and complete")
                    s_ok[pi, ri] = True
                    continue
                if q in anchor_set:
                    adm = adm_mask[pi, :, ri] & (v_p > 0.0)
                    check.require(bool(adm.any()), f"layer {layer}.{projections[pi]}/R{q}: no active admitted expert at anchor")
                    t_y = float(obs_b2[pi, adm, ri].sum())
                    t_x = float(np.sum(v_p[adm] * theta_l[adm]))
                    check.require(math.isfinite(t_y) and t_y > 0.0 and math.isfinite(t_x) and t_x > 0.0,
                                  f"layer {layer}.{projections[pi]}/R{q}: non-positive anchor Horvitz-Thompson ratio")
                    s_hat[pi, ri] = t_y / t_x
                    var_log[pi, ri] = 0.0
                    s_ok[pi, ri] = True
                else:
                    if len(cert_idx) > 0:
                        adm_c = adm_mask[pi, cert_idx, ri] & (v_p[cert_idx] > 0.0)
                        n_usable_c = int(adm_c.sum())
                        y_c = np.where(adm_c, obs_b2[pi, cert_idx, ri], 0.0)
                        x_c = np.where(adm_c, v_p[cert_idx] * theta_l[cert_idx], 0.0)
                        t_yc = float(y_c.sum())
                        t_xc = float(x_c.sum())
                    else:
                        n_usable_c = 0
                        t_yc = 0.0
                        t_xc = 0.0

                    if m_rand > 0:
                        adm_r = adm_mask[pi, rand_idx, ri] & (v_p[rand_idx] > 0.0)
                        n_usable_r = int(adm_r.sum())
                        y_r = np.where(adm_r, obs_b2[pi, rand_idx, ri], 0.0)
                        x_r = np.where(adm_r, v_p[rand_idx] * theta_l[rand_idx], 0.0)
                        t_yr = float(y_r.sum())
                        t_xr = float(x_r.sum())
                    else:
                        n_usable_r = 0
                        y_r = np.empty(0, dtype=np.float64)
                        x_r = np.empty(0, dtype=np.float64)
                        t_yr = 0.0
                        t_xr = 0.0

                    t_y = t_yc + w_rand * t_yr
                    t_x = t_xc + w_rand * t_xr
                    if t_x > 0.0 and t_y > 0.0 and math.isfinite(t_y) and math.isfinite(t_x):
                        sh = t_y / t_x
                        s_hat[pi, ri] = sh
                        if exact_census:
                            var_log[pi, ri] = 0.0
                        elif m_rand > 1 and n_rand_pop > m_rand and n_usable_r >= 1 and not (n_usable_r == 1 and n_usable_c == 0):
                            u_r = y_r - sh * x_r
                            s2_u = float(np.var(u_r, ddof=1))
                            fpc = 1.0 - float(m_rand) / float(n_rand_pop)
                            var_ty = (float(n_rand_pop) ** 2) * fpc * s2_u / float(m_rand)
                            var_log[pi, ri] = max(0.0, var_ty / (t_y * t_y))
                        else:
                            # Unestimated variance: single random draw, zero usable random draws (all escaped or
                            # zero exposure), or single usable draw overall where linearized residuals vanish.
                            var_log[pi, ri] = 1.0
                        s_ok[pi, ri] = True
                    else:
                        s_ok[pi, ri] = False

        s_hat_by_layer[layer] = s_hat
        var_log_by_layer[layer] = var_log
        sampled_ok_by_layer[layer] = s_ok

    # 4. Cross-fitted depth Empirical Bayes shrinkage across layers.
    n_layers = len(layers)
    overall_degree = _depth_eb_degree(n_layers, config.use_depth_eb)
    s_tilde_by_layer = {layer: s_hat_by_layer[layer].copy() for layer in layers}

    for pi in range(n_proj):
        for ri, q in enumerate(rungs):
            if q in anchor_set:
                continue
            ref_ri = _nearest_anchor_index(q, anchor_indices, rungs)
            obs_idx = [i for i, layer in enumerate(layers) if sampled_ok_by_layer[layer][pi, ri]]
            check.require(
                bool(obs_idx),
                f"{projections[pi]}/R{q}: no layer had a positive Horvitz-Thompson Wave-0 sample",
            )
            obs_layers = [layers[i] for i in obs_idx]
            n_obs = len(obs_idx)
            deg = _depth_eb_degree(n_obs, config.use_depth_eb)
            if deg < 0:
                # Single layer (or depth-EB disabled): every layer must have been directly sampled.
                check.require(
                    n_obs == n_layers,
                    f"{projections[pi]}/R{q}: unsampled layer without depth-EB cross-layer borrowing",
                )
                continue

            x_all = _depth_design_matrix(layers, deg)
            n_cols = x_all.shape[1]
            ridge = _DEPTH_EB_RIDGE * np.eye(n_cols, dtype=np.float64)

            y_obs = np.array(
                [math.log(s_hat_by_layer[layer][pi, ri]) - math.log(s_hat_by_layer[layer][pi, ref_ri]) for layer in obs_layers],
                dtype=np.float64,
            )
            v_obs = np.array(
                [max(float(var_log_by_layer[layer][pi, ri]), _VAR_LOG_FLOOR) for layer in obs_layers],
                dtype=np.float64,
            )
            x_obs = x_all[obs_idx]

            # Leave-one-layer-out cross-fitted trend m_cv for observed layers.
            m_cv = np.zeros(n_obs, dtype=np.float64)
            for j in range(n_obs):
                keep = [idx for idx in range(n_obs) if idx != j]
                w_k = 1.0 / v_obs[keep]
                xk = x_obs[keep]
                beta_w = np.linalg.solve((xk.T * w_k) @ xk + ridge, (xk.T * w_k) @ y_obs[keep])
                m_cv[j] = float(x_obs[j] @ beta_w)

            # Full WLS fit for any layer where panel sample had zero positive Tx (imputed with lam_eb = 0).
            w_all = 1.0 / v_obs
            beta_full = np.linalg.solve((x_obs.T * w_all) @ x_obs + ridge, (x_obs.T * w_all) @ y_obs)

            resid2 = (y_obs - m_cv) ** 2
            tau2 = max(_DEPTH_EB_TAU2_FLOOR, float(np.mean(resid2 - v_obs)))

            obs_pos = {idx: j for j, idx in enumerate(obs_idx)}
            for i, layer in enumerate(layers):
                s_ref = float(s_hat_by_layer[layer][pi, ref_ri])
                if i in obs_pos:
                    j = obs_pos[i]
                    if exact_census_by_layer[layer]:
                        # Exact census (fpc == 0): zero sampling variance -> keep exact s_hat.
                        s_tilde_by_layer[layer][pi, ri] = s_hat_by_layer[layer][pi, ri]
                    else:
                        v_eff = max(float(var_log_by_layer[layer][pi, ri]), _VAR_LOG_FLOOR)
                        lam_eb = tau2 / (tau2 + v_eff)
                        log_post = lam_eb * float(y_obs[j]) + (1.0 - lam_eb) * float(m_cv[j])
                        s_tilde_by_layer[layer][pi, ri] = s_ref * math.exp(log_post)
                else:
                    log_imp = float(x_all[i] @ beta_full)
                    s_tilde_by_layer[layer][pi, ri] = s_ref * math.exp(log_imp)

    # 5. Compute frozen Wave-0 planned B2 using exact beta-uniform mixture exposure.
    beta = float(config.routing_prior_beta)
    frozen_by_proj: dict[int, np.ndarray] = {}
    frozen_total: dict[int, np.ndarray] = {}
    for layer in layers:
        v_pe = v_pe_by_layer[layer]
        n_experts = v_pe.shape[1]
        theta_l = theta_wave0[layer]
        s_t = s_tilde_by_layer[layer]
        planned_p = np.zeros((n_proj, n_experts, n_rungs), dtype=np.float64)
        for pi in range(n_proj):
            v_p = v_pe[pi]
            plan_v = (1.0 - beta) * v_p + beta * (float(v_p.sum()) / float(n_experts))
            planned_p[pi] = (plan_v * theta_l)[:, None] * s_t[pi, None, :]
        check.require(bool(np.isfinite(planned_p).all()), f"layer {layer}: frozen planned B2 overflows float64")
        frozen_by_proj[layer] = planned_p
        frozen_total[layer] = planned_p.sum(axis=0)

    return Wave0Surface(
        layers=layers,
        projections=projections,
        experts_by_layer=experts_by_layer,
        tier_rungs=rungs,
        anchor_rungs=config.anchor_rungs,
        routing_prior_beta=beta,
        depth_eb_degree=overall_degree,
        k_by_layer=k_by_layer,
        moments_by_layer=moments_by_layer,
        theta_wave0=theta_wave0,
        s_hat=s_hat_by_layer,
        var_log_s=var_log_by_layer,
        s_tilde=s_tilde_by_layer,
        sampled_ok=sampled_ok_by_layer,
        frozen_planned_by_proj=frozen_by_proj,
        frozen_planned_b2=frozen_total,
    )


def plan_wave1_winners(
    panel: Wave0Panel,
    target_assignments: Sequence[Mapping[int, Sequence[int]]],
) -> tuple[dict[int, np.ndarray], dict[int, dict[tuple[int, int], str]]]:
    """Build the winners-only Wave-1 acquisition mask and cell provenance map (zero EI).

    ``target_assignments`` is a non-empty sequence of per-target winner maps ``{layer: [rung_q256 for each expert]}``.
    Returns ``(acquired_mask_by_layer, cell_kinds_by_layer)`` where ``acquired_mask_by_layer[L]`` is the union
    of Wave-0 observed cells and all target winners, and ``cell_kinds_by_layer[L][(expert_id, rung_q256)]`` records
    the exact provenance (``anchor``, ``panel_certainty``, ``panel_random``, or ``winner``).
    """
    check.require(bool(target_assignments), "target_assignments must be non-empty")
    rung_idx = {q: i for i, q in enumerate(panel.tier_rungs)}
    acquired: dict[int, np.ndarray] = {}
    kinds_by_layer: dict[int, dict[tuple[int, int], str]] = {}

    for layer in panel.layers:
        experts = panel.experts_by_layer[layer]
        mask = panel.layer_observation_mask(layer)
        kinds = panel.cell_kind_map(layer)
        for t_idx, assign in enumerate(target_assignments):
            check.require(layer in assign, f"target assignment {t_idx} missing layer {layer}")
            picks = assign[layer]
            check.require(
                len(picks) == len(experts),
                f"target assignment {t_idx} layer {layer}: expected {len(experts)} expert rungs (got {len(picks)})",
            )
            for ei, (ex_id, q) in enumerate(zip(experts, picks, strict=True)):
                check.require(q in rung_idx, f"target assignment {t_idx} layer {layer} expert {ex_id}: unknown rung R{q}")
                ri = rung_idx[q]
                if not mask[ei, ri]:
                    mask[ei, ri] = True
                    kinds[(ex_id, q)] = "winner"
        acquired[layer] = mask
        kinds_by_layer[layer] = kinds

    return acquired, kinds_by_layer


def apply_guard_fallback(
    panel: Wave0Panel,
    acquired_mask_by_layer: Mapping[int, np.ndarray],
    cell_kinds_by_layer: Mapping[int, Mapping[tuple[int, int], str]],
    admitted_acquired_by_layer: Mapping[int, np.ndarray],
    probe_admitted: Callable[[int, int, int], bool],
) -> tuple[dict[int, np.ndarray], dict[int, dict[tuple[int, int], str]], list[tuple[int, int, int]]]:
    """Iterative, leak-free deterministic guard fallback for experts with zero admitted acquired cells.

    ``admitted_acquired_by_layer[L]`` is a boolean ``(E, K)`` array restricted strictly to already-acquired cells
    (must be ``False`` outside ``acquired_mask_by_layer[L]``). For any stuck expert, iterates unacquired candidate
    rungs in deterministic order (ascending above the highest acquired rung, then ascending below it), acquires and
    charges EVERY attempted rung (labeled ``guard_fallback``) before invoking ``probe_admitted(layer, expert_id, q)``,
    and stops at the first admitted rung. Fails closed if every candidate rung escapes.
    """
    rungs = panel.tier_rungs
    out_masks: dict[int, np.ndarray] = {}
    out_kinds: dict[int, dict[tuple[int, int], str]] = {}
    added: list[tuple[int, int, int]] = []

    for layer in panel.layers:
        experts = panel.experts_by_layer[layer]
        n_e, n_k = len(experts), len(rungs)
        acq = _bool_array(acquired_mask_by_layer[layer], (n_e, n_k), f"layer {layer} acquired_mask").copy()
        adm_acq = _bool_array(admitted_acquired_by_layer[layer], (n_e, n_k), f"layer {layer} admitted_acquired")
        check.require(
            not bool(np.any(adm_acq & (~acq))),
            f"layer {layer}: admitted_acquired_by_layer cannot be True on unacquired cells",
        )
        kinds = dict(cell_kinds_by_layer[layer])

        for ei, ex_id in enumerate(experts):
            if bool((acq[ei] & adm_acq[ei]).any()):
                continue
            # Expert is stuck: iteratively acquire, charge, and probe unacquired candidates in deterministic order.
            acq_cols = np.flatnonzero(acq[ei])
            hi_acq = int(acq_cols.max()) if acq_cols.size else -1
            candidates = [k for k in range(hi_acq + 1, n_k) if not acq[ei, k]] + [
                k for k in range(0, hi_acq) if not acq[ei, k]
            ]
            found = False
            for k in candidates:
                q = rungs[k]
                acq[ei, k] = True
                kinds[(ex_id, q)] = "guard_fallback"
                added.append((layer, ex_id, q))
                ok = probe_admitted(layer, ex_id, q)
                check.require(type(ok) is bool, f"layer {layer} expert {ex_id} R{q}: probe_admitted must return bool")
                if ok:
                    found = True
                    break
            check.require(
                found,
                f"layer {layer} expert {ex_id}: no admitted rung exists for guard fallback",
            )

        out_masks[layer] = acq
        out_kinds[layer] = kinds

    return out_masks, out_kinds, added


def build_executable_sparse_prices(
    surface: Wave0Surface,
    observed_b2_by_layer: Mapping[int, np.ndarray],
    acquired_mask_by_layer: Mapping[int, np.ndarray],
    admitted_mask_by_layer: Mapping[int, np.ndarray],
    exposure_by_layer: Mapping[int, np.ndarray],
    *,
    price_mode: str = PRICE_MODE_POST_THETA,
    fill_mask_by_layer: Mapping[int, np.ndarray] | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Build executable sparse-only prices strictly from frozen Wave-0 population + acquired cells.

    Returns ``(planned_b2_by_layer, available_mask_by_layer, theta_by_layer)`` where:
    - ``planned_b2_by_layer[L]`` has shape ``(E, K)`` (summed over projections; ``0.0`` where unavailable).
    - ``available_mask_by_layer[L]`` has shape ``(E, K)`` bool: True iff acquired AND admitted across all projections.
    - ``theta_by_layer[L]`` has shape ``(E,)`` expert scalar sensitivities used for executable pricing.

    Contract guarantees (P0-1):
    - Population parameters ``(surface.s_tilde, surface.k_by_layer)`` are NEVER modified by Wave-1 observations.
      ``s_tilde`` retains the `#6631` scale convention ``s_hat = sum(B) / sum(v * theta_wave0)`` while ``post_theta``
      shrinks updated per-expert ``theta_e = (mean(B / s_tilde) + k_L) / (mean(v) + k_L)`` toward ``1.0`` (note that
      on ``C_0`` with finite ``k_L``, ``sum(v * theta_wave0) == sum(v)`` holds up to floating-point tolerance).
    - Acquired Wave-1 cells are NEVER priced at raw ``k=1`` B2.
    - Cells outside ``acquired_mask`` are NEVER read (may hold ``NaN``).
    - ``fill`` padding cells (when supplied in ``fill_mask_by_layer``) are excluded from ``theta_e`` updates so
      packing choices never perturb solver prices.
    """
    check.require(price_mode in PRICE_MODES, f"price_mode must be one of {PRICE_MODES}")
    n_proj = len(surface.projections)
    n_rungs = len(surface.tier_rungs)
    beta = surface.routing_prior_beta

    planned_out: dict[int, np.ndarray] = {}
    avail_out: dict[int, np.ndarray] = {}
    theta_out: dict[int, np.ndarray] = {}

    for layer in surface.layers:
        experts = surface.experts_by_layer[layer]
        n_experts = len(experts)
        check.require(layer in acquired_mask_by_layer, f"acquired_mask_by_layer missing layer {layer}")
        check.require(layer in admitted_mask_by_layer, f"admitted_mask_by_layer missing layer {layer}")
        check.require(layer in exposure_by_layer, f"exposure_by_layer missing layer {layer}")

        acq = _bool_array(acquired_mask_by_layer[layer], (n_experts, n_rungs), f"layer {layer} acquired_mask")
        adm = _bool_array(admitted_mask_by_layer[layer], (n_proj, n_experts, n_rungs), f"layer {layer} admitted_mask")
        check.require(
            not bool(np.any(adm & (~acq)[None, :, :])),
            f"layer {layer}: admitted_mask cannot be True on unacquired cells",
        )
        v_pe = _float_array(exposure_by_layer[layer], 2, f"layer {layer} exposure")
        check.require(v_pe.shape == (n_proj, n_experts), f"layer {layer}: exposure shape mismatch")

        avail_e = acq & adm.all(axis=0)
        stuck = np.flatnonzero(~avail_e.any(axis=1))
        check.require(
            not stuck.size,
            f"layer {layer}: experts {[experts[int(i)] for i in stuck[:5]]} have no acquired admitted rung",
        )
        avail_out[layer] = avail_e

        if fill_mask_by_layer is not None and layer in fill_mask_by_layer:
            fill_mask = _bool_array(fill_mask_by_layer[layer], (n_experts, n_rungs), f"layer {layer} fill_mask")
            check.require(not bool(np.any(fill_mask & (~acq))), f"layer {layer}: fill_mask outside acquired_mask")
        else:
            fill_mask = np.zeros((n_experts, n_rungs), dtype=bool)

        if price_mode == PRICE_MODE_FROZEN_RANK1:
            theta_l = surface.theta_wave0[layer].copy()
            planned_l = np.where(avail_e, surface.frozen_planned_b2[layer], 0.0)
            theta_out[layer] = theta_l
            planned_out[layer] = planned_l
            continue

        # price_mode == PRICE_MODE_POST_THETA
        check.require(layer in observed_b2_by_layer, f"observed_b2_by_layer missing layer {layer}")
        obs_b2 = _float_array(observed_b2_by_layer[layer], 3, f"layer {layer} observed_b2", allow_nan=True)
        check.require(obs_b2.shape == (n_proj, n_experts, n_rungs), f"layer {layer}: observed_b2 shape mismatch")

        k_l = surface.k_by_layer[layer]
        s_t = surface.s_tilde[layer]  # (P, K) frozen Wave-0 population rate shape!
        theta_l = np.ones(n_experts, dtype=np.float64)

        fit_acq = acq & (~fill_mask)
        if k_l is not None:
            for ei in range(n_experts):
                y_sum = 0.0
                v_sum = 0.0
                count = 0
                for ri in range(n_rungs):
                    if not fit_acq[ei, ri]:
                        continue
                    for pi in range(n_proj):
                        if not adm[pi, ei, ri]:
                            continue
                        val = float(obs_b2[pi, ei, ri])
                        check.require(
                            math.isfinite(val) and val >= 0.0,
                            f"layer {layer}.{surface.projections[pi]} expert {experts[ei]} R{surface.tier_rungs[ri]}: invalid acquired B2",
                        )
                        v_i = float(v_pe[pi, ei])
                        if v_i == 0.0:
                            check.require(
                                val == 0.0,
                                f"layer {layer}.{surface.projections[pi]} expert {experts[ei]}: zero-exposure nonzero B2",
                            )
                            continue
                        st_pr = float(s_t[pi, ri])
                        if st_pr > 0.0:
                            y_sum += val / st_pr
                            v_sum += v_i
                            count += 1
                if count > 0 and v_sum > 0.0:
                    y_bar = y_sum / float(count)
                    v_bar = v_sum / float(count)
                    theta_l[ei] = (y_bar + k_l) / (v_bar + k_l)

        planned_l = np.zeros((n_experts, n_rungs), dtype=np.float64)
        for pi in range(n_proj):
            v_p = v_pe[pi]
            plan_v = (1.0 - beta) * v_p + beta * (float(v_p.sum()) / float(n_experts))
            planned_l += (plan_v * theta_l)[:, None] * s_t[pi, None, :]
        check.require(bool(np.isfinite(planned_l).all()), f"layer {layer}: post_theta planned B2 overflows float64")
        theta_out[layer] = theta_l
        planned_out[layer] = np.where(avail_e, planned_l, 0.0)

    return planned_out, avail_out, theta_out


def _max_experts_for_rates(rates_q256: Sequence[int], packer: PackerConfig) -> int:
    rate_sum = sum(packer.rung_seconds(q) for q in rates_q256)
    budget = packer.max_unit_seconds - packer.base_overhead_seconds
    cap_by_time = int(math.floor((budget + 1e-12) / rate_sum))
    cap = min(packer.max_experts_per_unit, cap_by_time)
    check.require(
        cap >= 1,
        f"rates {list(rates_q256)} exceed max_unit_seconds={packer.max_unit_seconds} even for 1 expert "
        f"(predicted {packer.unit_seconds(1, rates_q256):.2f}s)",
    )
    return cap


def _split_experts_soft_multiple(experts: list[int], max_chunk: int, multiple: int) -> list[list[int]]:
    """Split sorted experts into chunks ``<= max_chunk``, preferring multiples of ``multiple``."""
    n = len(experts)
    if n <= max_chunk:
        return [experts]
    # Prefer the largest multiple of `multiple` that fits inside max_chunk when available.
    pref_chunk = (max_chunk // multiple) * multiple
    chunk_size = pref_chunk if pref_chunk >= 1 else max_chunk
    return [experts[i:i + chunk_size] for i in range(0, n, chunk_size)]


def native_anchor_rungs(codec_family, tier_rungs, anchor_rungs):
    """Only the unchanged DSV4.1 routed MXFP4 source has a known zero loss."""
    check.require(isinstance(codec_family, Mapping) and codec_family.keys() == {str(q) for q in tier_rungs}
                  and all(type(f) is str and f.strip() == f and f for f in codec_family.values()),
                  "codec_family must identify each rung")
    native = tuple(q for q in tier_rungs if codec_family[str(q)] == NATIVE_MXFP4)
    check.require(not native or (native == (MXFP4_Q256,) and MXFP4_Q256 in anchor_rungs),
                  "native MXFP4 must be a 4.25 bpw anchor")
    return native


def _selective_unit_id(layer: int, wave: int, rates: Sequence[int], batch: int) -> str:
    return f"L{layer:02d}-w{wave}-r{'_'.join(map(str, rates))}-b{batch:03d}"


def build_selective_encode_manifest(
    *,
    wave: int,
    panel: Wave0Panel,
    requested_cells_by_layer: Mapping[int, Mapping[tuple[int, int], str]],
    packer: PackerConfig,
    projections_per_expert: int = 3,
    price_mode: str = PRICE_MODE_POST_THETA,
    b2_probes: int = DEFAULT_B2_PROBES,
    codec_family: Mapping[int, str] | None = None,
) -> dict:
    """Pack requested ``(expert_id, rung_q256) -> kind`` cells into a validated ``selective_encode_manifest.v1``.

    Groups experts within each layer by exact requested rate set (or coalesces small tail groups when
    ``packer.allow_fill=True``), packs explicit sorted expert lists under ``packer.max_unit_seconds`` and
    ``packer.max_experts_per_unit`` with soft multiple-of-``preferred_expert_multiple`` splitting, labels every
    padding cell ``fill``, and accounts for both expert-rungs (``1x``) and leaf-cells (``projections_per_expert x``).
    """
    _check_nonneg_int(wave, "wave")
    _check_pos_int(projections_per_expert, "projections_per_expert")
    check.require(price_mode in PRICE_MODES, f"price_mode must be one of {PRICE_MODES}")
    _check_pos_int(b2_probes, "b2_probes")

    valid_non_fill = set(CELL_KINDS) - {"fill"}
    rung_set = set(panel.tier_rungs)
    check.require(codec_family is None or (isinstance(codec_family, Mapping) and codec_family.keys() == rung_set
                  and all(type(q) is int for q in codec_family)), "codec_family needs integer tier rungs")
    families = ({str(q): "URTQ1" for q in panel.tier_rungs} if codec_family is None
                else {str(q): name for q, name in codec_family.items()})
    native = native_anchor_rungs(families, panel.tier_rungs, panel.anchor_rungs)
    check.require(set(requested_cells_by_layer) <= set(panel.layers), "unknown layer in requested cells")

    units: list[dict] = []
    counts_by_kind_er = {k: 0 for k in CELL_KINDS}
    total_grid_er = sum(len(panel.experts_by_layer[layer]) * (len(panel.tier_rungs) - len(native)) for layer in panel.layers)

    for layer in panel.layers:
        valid_experts = set(panel.experts_by_layer[layer])
        layer_req = requested_cells_by_layer.get(layer, {})
        by_expert: dict[int, dict[int, str]] = defaultdict(dict)
        for (ex_id, q), kind in layer_req.items():
            check.require(ex_id in valid_experts, f"layer {layer}: unknown expert {ex_id}")
            check.require(q in rung_set, f"layer {layer}: unknown rung R{q}")
            check.require(kind in valid_non_fill, f"layer {layer}: invalid requested cell kind {kind!r}")
            if q in native:
                check.require(wave == 0 and kind == "anchor", "native anchor cannot require encoding")
                continue
            by_expert[ex_id][q] = kind

        if not by_expert:
            continue

        # Group experts by their exact requested rate tuple.
        groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for ex_id in sorted(by_expert):
            rate_key = tuple(sorted(by_expert[ex_id]))
            groups[rate_key].append(ex_id)

        # Optional fill coalescing: merge small groups (< preferred_expert_multiple) when allow_fill=True,
        # the union rate set fits within max_unit_seconds, and no fill cell overlaps Wave-0 anchor/panel cells.
        panel_ex_set = set(panel.certainty_experts[layer]) | set(panel.random_experts[layer])
        anchor_r_set = set(panel.anchor_rungs)
        packed_groups: list[tuple[tuple[int, ...], list[int]]] = []
        if packer.allow_fill:
            small: list[tuple[tuple[int, ...], list[int]]] = []
            for rate_key in sorted(groups):
                ex_list = groups[rate_key]
                if len(ex_list) < packer.preferred_expert_multiple:
                    small.append((rate_key, ex_list))
                else:
                    packed_groups.append((rate_key, ex_list))
            # Greedily coalesce small groups in deterministic sorted order while keeping unit legal.
            cur_rates: set[int] = set()
            cur_experts: list[int] = []
            for rate_key, ex_list in small:
                cand_rates = sorted(cur_rates | set(rate_key))
                cand_experts = sorted(cur_experts + ex_list)
                fill_ok = not any(
                    (q not in by_expert[e]) and (q in anchor_r_set or e in panel_ex_set)
                    for e in cand_experts
                    for q in cand_rates
                )
                if (
                    cur_experts
                    and fill_ok
                    and len(cand_experts) <= packer.max_experts_per_unit
                    and packer.unit_seconds(len(cand_experts), cand_rates) <= packer.max_unit_seconds + 1e-12
                ):
                    cur_rates = set(cand_rates)
                    cur_experts = cand_experts
                else:
                    if cur_experts:
                        packed_groups.append((tuple(sorted(cur_rates)), cur_experts))
                    cur_rates = set(rate_key)
                    cur_experts = list(ex_list)
            if cur_experts:
                packed_groups.append((tuple(sorted(cur_rates)), cur_experts))
            packed_groups.sort(key=lambda item: (item[0], item[1]))
        else:
            packed_groups = [(rate_key, groups[rate_key]) for rate_key in sorted(groups)]

        # Split each group into predicted-seconds-compliant chunks; handle rate sets that exceed time cap by splitting rates.
        batch_counter_by_rates: dict[tuple[int, ...], int] = defaultdict(int)
        for rate_key, ex_list in packed_groups:
            # If even 1 expert at all rates exceeds max_unit_seconds, split rates deterministically.
            rate_chunks: list[tuple[int, ...]] = []
            if packer.unit_seconds(1, rate_key) <= packer.max_unit_seconds + 1e-12:
                rate_chunks.append(rate_key)
            else:
                cur_r: list[int] = []
                for q in rate_key:
                    check.require(
                        packer.unit_seconds(1, [q]) <= packer.max_unit_seconds + 1e-12,
                        f"layer {layer}: single rung R{q} exceeds max_unit_seconds={packer.max_unit_seconds}",
                    )
                    if cur_r and packer.unit_seconds(1, [*cur_r, q]) > packer.max_unit_seconds + 1e-12:
                        rate_chunks.append(tuple(cur_r))
                        cur_r = [q]
                    else:
                        cur_r.append(q)
                if cur_r:
                    rate_chunks.append(tuple(cur_r))

            for r_chunk in rate_chunks:
                max_e = _max_experts_for_rates(r_chunk, packer)
                for ex_chunk in _split_experts_soft_multiple(sorted(ex_list), max_e, packer.preferred_expert_multiple):
                    b_idx = batch_counter_by_rates[r_chunk]
                    batch_counter_by_rates[r_chunk] += 1
                    unit_id = _selective_unit_id(layer, wave, r_chunk, b_idx)

                    fill_cells: list[list[int]] = []
                    unit_cells_by_kind: dict[str, list[list[int]]] = defaultdict(list)
                    unit_kind_counts: dict[str, int] = defaultdict(int)
                    for ex_id in ex_chunk:
                        for q in r_chunk:
                            kind = by_expert[ex_id].get(q)
                            if kind is None:
                                fill_cells.append([ex_id, q])
                                unit_cells_by_kind["fill"].append([ex_id, q])
                                unit_kind_counts["fill"] += 1
                                counts_by_kind_er["fill"] += 1
                            else:
                                unit_cells_by_kind[kind].append([ex_id, q])
                                unit_kind_counts[kind] += 1
                                counts_by_kind_er[kind] += 1

                    er_count = len(ex_chunk) * len(r_chunk)
                    fill_er = len(fill_cells)
                    pred_sec = round(packer.unit_seconds(len(ex_chunk), r_chunk), 6)
                    units.append(
                        dict(
                            unit_id=unit_id,
                            wave=wave,
                            layer=layer,
                            experts=ex_chunk,
                            rates_q256=list(r_chunk),
                            expert_rungs=er_count,
                            leaf_cells=er_count * projections_per_expert,
                            fill_cells=fill_cells,
                            fill_expert_rungs=fill_er,
                            fill_leaf_cells=fill_er * projections_per_expert,
                            cells_by_kind={
                                k: sorted(unit_cells_by_kind[k])
                                for k in CELL_KINDS
                                if unit_cells_by_kind[k]
                            },
                            cell_counts_by_kind={k: unit_kind_counts[k] for k in CELL_KINDS if unit_kind_counts[k] > 0},
                            predicted_seconds=pred_sec,
                        )
                    )

    units.sort(key=lambda u: (u["wave"], u["layer"], u["rates_q256"], u["experts"]))
    fill_total_er = counts_by_kind_er["fill"]
    selected_total_er = sum(counts_by_kind_er[k] for k in CELL_KINDS if k != "fill")
    charged_total_er = selected_total_er + fill_total_er
    total_pred_sec = round(sum(u["predicted_seconds"] for u in units), 6)
    max_pred_sec = max((u["predicted_seconds"] for u in units), default=0.0)
    serialized_rate_sec: float | dict[str, float] = (
        {str(q): float(packer.rung_seconds(q)) for q in panel.tier_rungs if q not in native}
        if isinstance(packer.seconds_per_expert_rung, Mapping)
        else float(packer.seconds_per_expert_rung)
    )

    manifest = dict(
        schema=MANIFEST_SCHEMA,
        wave=wave,
        projections_per_expert=projections_per_expert,
        tier_rungs=list(panel.tier_rungs),
        codec_family=families,
        anchor_rungs=list(panel.anchor_rungs),
        b2_probes=b2_probes,
        panel_seed=panel.seed,
        price_mode=price_mode,
        packer=dict(
            max_unit_seconds=packer.max_unit_seconds,
            base_overhead_seconds=packer.base_overhead_seconds,
            seconds_per_expert_rung=serialized_rate_sec,
            max_experts_per_unit=packer.max_experts_per_unit,
            preferred_expert_multiple=packer.preferred_expert_multiple,
            allow_fill=packer.allow_fill,
        ),
        panel={
            str(layer): dict(
                experts=len(panel.experts_by_layer[layer]),
                expert_ids=list(panel.experts_by_layer[layer]),
                certainty=list(panel.certainty_experts[layer]),
                random=list(panel.random_experts[layer]),
            )
            for layer in panel.layers
        },
        cost_summary=dict(
            total_grid_expert_rungs=total_grid_er,
            total_grid_leaf_cells=total_grid_er * projections_per_expert,
            selected_expert_rungs=selected_total_er,
            selected_leaf_cells=selected_total_er * projections_per_expert,
            fill_expert_rungs=fill_total_er,
            fill_leaf_cells=fill_total_er * projections_per_expert,
            charged_expert_rungs=charged_total_er,
            charged_leaf_cells=charged_total_er * projections_per_expert,
            charged_fraction=charged_total_er / float(total_grid_er) if total_grid_er > 0 else 0.0,
            cell_counts_expert_rungs=dict(counts_by_kind_er),
            cell_counts_leaf_cells={k: v * projections_per_expert for k, v in counts_by_kind_er.items()},
            unit_count=len(units),
            total_predicted_seconds=total_pred_sec,
            max_unit_predicted_seconds=max_pred_sec,
        ),
        units=units,
    )
    validate_selective_encode_manifest(manifest)
    return manifest


_MANIFEST_TOP_KEYS = frozenset({
    "schema", "wave", "projections_per_expert", "tier_rungs", "anchor_rungs",
    "b2_probes", "panel_seed", "price_mode", "packer", "panel", "cost_summary", "units",
})
_PACKER_KEYS = frozenset({
    "max_unit_seconds", "base_overhead_seconds", "seconds_per_expert_rung",
    "max_experts_per_unit", "preferred_expert_multiple", "allow_fill",
})
_UNIT_KEYS = frozenset({
    "unit_id", "wave", "layer", "experts", "rates_q256", "expert_rungs", "leaf_cells",
    "fill_cells", "fill_expert_rungs", "fill_leaf_cells", "cells_by_kind", "cell_counts_by_kind", "predicted_seconds",
})
_COST_SUMMARY_KEYS = frozenset({
    "total_grid_expert_rungs", "total_grid_leaf_cells",
    "selected_expert_rungs", "selected_leaf_cells",
    "fill_expert_rungs", "fill_leaf_cells",
    "charged_expert_rungs", "charged_leaf_cells",
    "charged_fraction", "cell_counts_expert_rungs", "cell_counts_leaf_cells",
    "unit_count", "total_predicted_seconds", "max_unit_predicted_seconds",
})


def _parse_manifest_rung_seconds(raw, tier_rungs: tuple[int, ...]) -> Callable[[int], float]:
    if isinstance(raw, Mapping):
        want_keys = {str(q) for q in tier_rungs}
        check.require(
            set(raw.keys()) == want_keys,
            "packer.seconds_per_expert_rung mapping must specify every tier rung exactly once",
        )
        per_q = {
            q: _check_finite_number(raw[str(q)], f"packer.seconds_per_expert_rung[{q}]", strictly_positive=True)
            for q in tier_rungs
        }
        return lambda q: per_q[q]
    scalar = _check_finite_number(raw, "packer.seconds_per_expert_rung", strictly_positive=True)
    return lambda _q: scalar


def validate_selective_encode_manifest(manifest: Mapping) -> None:
    """Fail-closed validation of a ``prismaquant.selective_encode_manifest.v1`` document."""
    check.require(
        isinstance(manifest, Mapping) and set(manifest) in (_MANIFEST_TOP_KEYS, _MANIFEST_TOP_KEYS | {"codec_family"}),
        "invalid selective encode manifest top-level keys",
    )
    check.require(manifest["schema"] == MANIFEST_SCHEMA, f"unsupported manifest schema {manifest['schema']!r}")
    wave = _check_nonneg_int(manifest["wave"], "manifest.wave")
    proj_mult = _check_pos_int(manifest["projections_per_expert"], "manifest.projections_per_expert")
    tier_rungs = _check_positive_strictly_increasing_ints(manifest["tier_rungs"], "manifest.tier_rungs", min_len=2)
    anchor_rungs = _check_positive_strictly_increasing_ints(manifest["anchor_rungs"], "manifest.anchor_rungs", min_len=1)
    check.require(set(anchor_rungs) <= set(tier_rungs), "manifest.anchor_rungs must be a subset of tier_rungs")
    native = native_anchor_rungs(manifest["codec_family"], tier_rungs, anchor_rungs) if "codec_family" in manifest else ()
    encode_rungs = tuple(q for q in tier_rungs if q not in native)
    _check_pos_int(manifest["b2_probes"], "manifest.b2_probes")
    check.require(type(manifest["panel_seed"]) is int, "manifest.panel_seed must be an integer")
    check.require(manifest["price_mode"] in PRICE_MODES, f"invalid manifest.price_mode {manifest['price_mode']!r}")

    packer = manifest["packer"]
    check.require(isinstance(packer, Mapping) and set(packer.keys()) == _PACKER_KEYS, "invalid manifest.packer keys")
    max_sec = _check_finite_number(packer["max_unit_seconds"], "packer.max_unit_seconds", strictly_positive=True)
    check.require(
        max_sec <= MAX_UNIT_SECONDS_CEILING,
        f"packer.max_unit_seconds {max_sec} exceeds hard ceiling {MAX_UNIT_SECONDS_CEILING}",
    )
    base_sec = _check_finite_number(packer["base_overhead_seconds"], "packer.base_overhead_seconds")
    check.require(base_sec < max_sec, "packer.base_overhead_seconds must be < max_unit_seconds")
    rung_sec = _parse_manifest_rung_seconds(packer["seconds_per_expert_rung"], encode_rungs)
    max_exp = _check_pos_int(packer["max_experts_per_unit"], "packer.max_experts_per_unit")
    check.require(
        max_exp <= MAX_EXPERTS_PER_UNIT_CEILING,
        f"packer.max_experts_per_unit {max_exp} exceeds hard ceiling {MAX_EXPERTS_PER_UNIT_CEILING}",
    )
    _check_pos_int(packer["preferred_expert_multiple"], "packer.preferred_expert_multiple")
    allow_fill = packer["allow_fill"]
    check.require(type(allow_fill) is bool, "packer.allow_fill must be a bool")

    panel_doc = manifest["panel"]
    check.require(isinstance(panel_doc, Mapping) and bool(panel_doc), "manifest.panel must be a non-empty dict")
    panel_layers: dict[int, tuple[set[int], set[int], set[int]]] = {}
    expected_w0_kinds: dict[tuple[int, int, int], str] = {}
    total_grid_er = 0
    anchor_set = set(anchor_rungs)
    for l_str, prec in panel_doc.items():
        check.require(isinstance(l_str, str) and l_str.isdecimal() and str(int(l_str)) == l_str, f"invalid manifest.panel layer key {l_str!r}")
        layer = int(l_str)
        check.require(
            isinstance(prec, Mapping) and set(prec.keys()) == {"experts", "expert_ids", "certainty", "random"},
            f"layer {layer}: invalid panel record",
        )
        n_e = _check_pos_int(prec["experts"], f"panel[{layer}].experts")
        check.require(n_e >= 2, f"panel[{layer}].experts must be >= 2")
        expert_ids = _check_nonneg_strictly_increasing_ints(prec["expert_ids"], f"panel[{layer}].expert_ids", min_len=2)
        check.require(len(expert_ids) == n_e, f"panel[{layer}].expert_ids length differs from experts")
        expert_id_set = set(expert_ids)
        cert = prec["certainty"]
        rand = prec["random"]
        check.require(
            isinstance(cert, list) and isinstance(rand, list)
            and all(type(x) is int and x >= 0 for x in cert)
            and all(type(x) is int and x >= 0 for x in rand)
            and cert == sorted(set(cert))
            and rand == sorted(set(rand))
            and set(cert).isdisjoint(set(rand))
            and (set(cert) | set(rand)) <= expert_id_set
            and bool(cert or rand),
            f"panel[{layer}]: invalid certainty/random expert lists",
        )
        cert_set, rand_set = set(cert), set(rand)
        panel_layers[layer] = (expert_id_set, cert_set, rand_set)
        total_grid_er += n_e * len(encode_rungs)
        for ex_id in expert_ids:
            for q in encode_rungs:
                if q in anchor_set:
                    expected_w0_kinds[(layer, ex_id, q)] = "anchor"
                elif ex_id in cert_set:
                    expected_w0_kinds[(layer, ex_id, q)] = "panel_certainty"
                elif ex_id in rand_set:
                    expected_w0_kinds[(layer, ex_id, q)] = "panel_random"

    units = manifest["units"]
    check.require(isinstance(units, list), "manifest.units must be a list")
    seen_ids: set[str] = set()
    seen_cells: set[tuple[int, int, int]] = set()
    seen_w0_non_fill: dict[tuple[int, int, int], str] = {}
    agg_kinds = {k: 0 for k in CELL_KINDS}
    sum_pred_sec = 0.0
    max_pred_sec = 0.0
    rung_set = set(encode_rungs)
    batches = defaultdict(int)

    for u in units:
        check.require(isinstance(u, Mapping) and set(u.keys()) == _UNIT_KEYS, "invalid manifest unit keys")
        uid = u["unit_id"]
        check.require(isinstance(uid, str) and bool(uid) and uid not in seen_ids, f"invalid or duplicate unit_id {uid!r}")
        seen_ids.add(uid)
        check.require(type(u["wave"]) is int and u["wave"] == wave, f"{uid}: unit wave disagrees with manifest wave")
        layer = u["layer"]
        check.require(type(layer) is int and layer in panel_layers, f"{uid}: unknown layer {layer!r}")
        expert_id_set, cert_set, rand_set = panel_layers[layer]
        panel_set = cert_set | rand_set
        experts = _check_nonneg_strictly_increasing_ints(u["experts"], f"{uid}.experts", min_len=1)
        check.require(set(experts) <= expert_id_set, f"{uid}: experts outside panel[{layer}].expert_ids")
        check.require(len(experts) <= max_exp, f"{uid}: experts count {len(experts)} exceeds max_experts_per_unit={max_exp}")
        rates = _check_positive_strictly_increasing_ints(u["rates_q256"], f"{uid}.rates_q256", min_len=1)
        check.require(set(rates) <= rung_set, f"{uid}: rates_q256 outside tier_rungs")
        check.require(f"w{wave}" in uid and f"L{layer:02d}" in uid, f"{uid}: unit_id must encode layer and wave")

        er = len(experts) * len(rates)
        check.require(u["expert_rungs"] == er, f"{uid}: expert_rungs mismatch")
        check.require(u["leaf_cells"] == er * proj_mult, f"{uid}: leaf_cells mismatch")

        fill_cells = u["fill_cells"]
        check.require(isinstance(fill_cells, list), f"{uid}: fill_cells must be a list")
        if not allow_fill:
            check.require(not fill_cells, f"{uid}: fill_cells present while packer.allow_fill is False")
        seen_fill: set[tuple[int, int]] = set()
        ex_set, rt_set = set(experts), set(rates)
        for pair in fill_cells:
            check.require(
                isinstance(pair, list) and len(pair) == 2 and type(pair[0]) is int and type(pair[1]) is int,
                f"{uid}: invalid fill_cells entry {pair!r}",
            )
            f_ex, f_q = pair[0], pair[1]
            check.require(f_ex in ex_set and f_q in rt_set, f"{uid}: fill cell {pair} outside unit box")
            check.require((f_ex, f_q) not in seen_fill, f"{uid}: duplicate fill cell {pair}")
            check.require(
                f_q not in anchor_set and f_ex not in panel_set,
                f"{uid}: fill cell {pair} overlaps Wave-0 anchor or panel population fit cell",
            )
            seen_fill.add((f_ex, f_q))
        check.require(fill_cells == sorted(fill_cells), f"{uid}: fill_cells must be canonically sorted")
        check.require(u["fill_expert_rungs"] == len(fill_cells), f"{uid}: fill_expert_rungs mismatch")
        check.require(u["fill_leaf_cells"] == len(fill_cells) * proj_mult, f"{uid}: fill_leaf_cells mismatch")

        for ex_id in experts:
            for q in rates:
                key = (layer, ex_id, q)
                check.require(key not in seen_cells, f"{uid}: duplicate cell {key} across manifest units")
                seen_cells.add(key)

        cbk = u["cells_by_kind"]
        check.require(
            isinstance(cbk, Mapping) and set(cbk.keys()) <= set(CELL_KINDS) and bool(cbk),
            f"{uid}: invalid cells_by_kind mapping",
        )
        box_cells = {(ex_id, q) for ex_id in experts for q in rates}
        partition_cells: set[tuple[int, int]] = set()
        for kind, pairs in cbk.items():
            check.require(isinstance(pairs, list) and bool(pairs), f"{uid}: cells_by_kind[{kind!r}] must be non-empty list")
            kind_seen: set[tuple[int, int]] = set()
            for pair in pairs:
                check.require(
                    isinstance(pair, list) and len(pair) == 2 and type(pair[0]) is int and type(pair[1]) is int,
                    f"{uid}: invalid cells_by_kind[{kind!r}] entry {pair!r}",
                )
                c_ex, c_q = pair[0], pair[1]
                check.require((c_ex, c_q) in box_cells, f"{uid}: cells_by_kind[{kind!r}] cell {pair} outside unit box")
                check.require((c_ex, c_q) not in partition_cells, f"{uid}: cell {pair} assigned to multiple kinds")
                kind_seen.add((c_ex, c_q))
                partition_cells.add((c_ex, c_q))
                g_key = (layer, c_ex, c_q)
                if wave == 0:
                    if kind == "fill":
                        check.require(g_key not in expected_w0_kinds, f"{uid}: Wave-0 fill cell overlaps required Wave-0 cell")
                    else:
                        check.require(kind in WAVE0_NON_FILL_KINDS, f"{uid}: invalid Wave-0 cell kind {kind!r}")
                        check.require(
                            expected_w0_kinds.get(g_key) == kind,
                            f"{uid}: Wave-0 cell {g_key} labeled {kind!r}, expected {expected_w0_kinds.get(g_key)!r}",
                        )
                        seen_w0_non_fill[g_key] = kind
                else:
                    check.require(
                        kind == "fill" or kind in WAVE1_NON_FILL_KINDS,
                        f"{uid}: Wave-{wave} manifest cannot carry Wave-0 kind {kind!r}",
                    )
                    check.require(
                        g_key not in expected_w0_kinds,
                        f"{uid}: Wave-{wave} cell {g_key} overlaps Wave-0 anchor or panel population",
                    )
            check.require(pairs == sorted(pairs), f"{uid}: cells_by_kind[{kind!r}] must be canonically sorted")
        check.require(partition_cells == box_cells, f"{uid}: cells_by_kind does not partition unit box")
        check.require(cbk.get("fill", []) == fill_cells, f"{uid}: cells_by_kind['fill'] disagrees with fill_cells")
        if "codec_family" in manifest:
            check.require(uid == _selective_unit_id(layer, wave, rates, batches[layer, rates]), f"{uid}: invalid packed unit ID")
            batches[layer, rates] += 1

        ukinds = u["cell_counts_by_kind"]
        expected_ukinds = {k: len(v) for k, v in cbk.items()}
        check.require(
            isinstance(ukinds, Mapping) and dict(ukinds) == expected_ukinds,
            f"{uid}: cell_counts_by_kind disagrees with cells_by_kind",
        )
        for k, v in ukinds.items():
            agg_kinds[k] += v

        pred_sec = _check_finite_number(u["predicted_seconds"], f"{uid}.predicted_seconds", strictly_positive=True)
        expected_sec = base_sec + float(len(experts)) * sum(rung_sec(q) for q in rates)
        check.require(
            math.isclose(pred_sec, expected_sec, rel_tol=1e-9, abs_tol=1e-5),
            f"{uid}: predicted_seconds {pred_sec} disagrees with recomputed {expected_sec:.6f}",
        )
        check.require(
            pred_sec <= MAX_UNIT_SECONDS_CEILING and expected_sec <= max_sec,
            f"{uid}: predicted_seconds {expected_sec} exceeds max_unit_seconds {max_sec}",
        )
        sum_pred_sec += pred_sec
        max_pred_sec = max(max_pred_sec, pred_sec)

    if wave == 0:
        check.require(
            seen_w0_non_fill == expected_w0_kinds,
            f"Wave-0 manifest covers {len(seen_w0_non_fill)}/{len(expected_w0_kinds)} required Wave-0 cells",
        )

    cs = manifest["cost_summary"]
    check.require(isinstance(cs, Mapping) and set(cs.keys()) == _COST_SUMMARY_KEYS, "invalid manifest.cost_summary keys")
    fill_er = agg_kinds["fill"]
    sel_er = sum(v for k, v in agg_kinds.items() if k != "fill")
    charged_er = sel_er + fill_er
    expected_frac = charged_er / float(total_grid_er) if total_grid_er > 0 else 0.0
    check.require(
        cs["total_grid_expert_rungs"] == total_grid_er
        and cs["total_grid_leaf_cells"] == total_grid_er * proj_mult
        and cs["selected_expert_rungs"] == sel_er
        and cs["selected_leaf_cells"] == sel_er * proj_mult
        and cs["fill_expert_rungs"] == fill_er
        and cs["fill_leaf_cells"] == fill_er * proj_mult
        and cs["charged_expert_rungs"] == charged_er
        and cs["charged_leaf_cells"] == charged_er * proj_mult
        and math.isclose(float(cs["charged_fraction"]), expected_frac, rel_tol=1e-12, abs_tol=1e-15)
        and cs["cell_counts_expert_rungs"] == agg_kinds
        and cs["cell_counts_leaf_cells"] == {k: v * proj_mult for k, v in agg_kinds.items()}
        and cs["unit_count"] == len(units)
        and math.isclose(float(cs["total_predicted_seconds"]), sum_pred_sec, rel_tol=1e-9, abs_tol=1e-5)
        and math.isclose(float(cs["max_unit_predicted_seconds"]), max_pred_sec, rel_tol=1e-9, abs_tol=1e-5),
        "manifest.cost_summary disagrees with packed units",
    )


def manifest_sha256(manifest: Mapping) -> str:
    """Canonical SHA-256 digest of a validated ``selective_encode_manifest.v1``."""
    validate_selective_encode_manifest(manifest)
    return codec.sha256(manifest)


def extract_fill_mask_by_layer(manifest: Mapping, panel: Wave0Panel) -> dict[int, np.ndarray]:
    """Build per-layer ``(E, K)`` boolean fill masks from a validated ``selective_encode_manifest.v1``."""
    validate_selective_encode_manifest(manifest)
    check.require(tuple(manifest["tier_rungs"]) == panel.tier_rungs, "manifest tier_rungs disagrees with panel")
    check.require(tuple(manifest["anchor_rungs"]) == panel.anchor_rungs, "manifest anchor_rungs disagrees with panel")
    check.require(manifest["panel_seed"] == panel.seed, "manifest panel_seed disagrees with panel")
    manifest_layers = tuple(sorted(int(k) for k in manifest["panel"]))
    check.require(manifest_layers == panel.layers, "manifest panel layers disagree with panel")
    for layer in panel.layers:
        prec = manifest["panel"][str(layer)]
        check.require(
            tuple(prec["expert_ids"]) == panel.experts_by_layer[layer]
            and tuple(prec["certainty"]) == panel.certainty_experts[layer]
            and tuple(prec["random"]) == panel.random_experts[layer],
            f"manifest panel[{layer}] disagrees with Wave0Panel",
        )

    rung_idx = {q: i for i, q in enumerate(panel.tier_rungs)}
    masks = {
        layer: np.zeros((len(panel.experts_by_layer[layer]), len(panel.tier_rungs)), dtype=bool)
        for layer in panel.layers
    }
    e_pos_by_layer = {
        layer: {e: i for i, e in enumerate(panel.experts_by_layer[layer])}
        for layer in panel.layers
    }
    for u in manifest["units"]:
        layer = u["layer"]
        e_pos = e_pos_by_layer[layer]
        for ex_id, q in u["fill_cells"]:
            masks[layer][e_pos[ex_id], rung_idx[q]] = True
    return masks

