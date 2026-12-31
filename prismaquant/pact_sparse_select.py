"""Select Wave 0 panels, choose Wave 1 encodes and pack selective manifests for routed URTQ1."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Callable, Mapping, Sequence

import numpy as np

from .pact_selective_manifest import (
    CELL_KINDS, MANIFEST_SCHEMA, MAX_EXPERTS_PER_UNIT_CEILING, MAX_UNIT_SECONDS_CEILING,
    MXFP4_Q256, NATIVE_MXFP4, PRICE_MODES, PRICE_MODE_FROZEN_RANK1, PRICE_MODE_POST_THETA,
    _check_finite_number, _check_nonneg_int, _check_nonneg_strictly_increasing_ints,
    _check_pos_int, _check_positive_strictly_increasing_ints, _selective_unit_id,
    check, manifest_sha256, native_anchor_rungs, validate_selective_encode_manifest,
)
from .pact_sparse_surface import (
    DEFAULT_B2_PROBES, DEFAULT_PANEL_CERTAINTY, DEFAULT_PANEL_RANDOM, SparsePanelConfig, Wave0LayerEvidence,
    Wave0Surface, _bool_array, build_executable_sparse_prices, estimate_sparse_prices, fit_wave0_surface,
)

DEFAULT_MAX_UNIT_SECONDS = MAX_UNIT_SECONDS_CEILING
DEFAULT_BASE_OVERHEAD_SECONDS = 12.0
DEFAULT_SECONDS_PER_EXPERT_RUNG = 8.0
DEFAULT_HOST_MAX_EXPERTS = MAX_EXPERTS_PER_UNIT_CEILING
DEFAULT_PREFERRED_EXPERT_MULTIPLE = 8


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
        for e in (*self.certainty_experts[layer], *self.random_experts[layer]):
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
    if not counts_by_kind_er["boundary"]:
        del counts_by_kind_er["boundary"]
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
