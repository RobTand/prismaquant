#!/usr/bin/env python3
"""Leak-free discrete masked replay for target-driven sparse interpolated PACT (#6635).

Evaluates Wave-0 stratified panel + depth-EB rate surface + Wave-1 winners-only acquisition and
executable sparse-only pricing (``post_theta`` vs ``frozen_rank1``) on real PQX schedules and
per-rank resident byte caps across independent RNG seeds.

Strict leak-freedom:
- ``MaskedReplayOracle`` keeps full-grid B2 private.
- ``reveal_wave0(panel)`` fills all unobserved entries with ``NaN`` and ``admitted=False``.
- ``reveal_wave1(acquired)`` fills all unacquired entries with ``NaN`` and ``admitted=False``.
- Reports **menu regret** (truth-priced discrete optimum on acquired cells vs full-grid oracle)
  and **actual discrete assignment regret** (executable sparse-priced discrete assignment evaluated
  on ground truth vs full-grid oracle) separately, plus the Section 8 cost gate in both expert-rungs
  (``1x``) and leaf-cells (``P x``).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys
from typing import Mapping, Sequence

import numpy as np

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prismaquant.contract_checks import Contract
from prismaquant.digests import DIRECT_ASCII_INDENT2_LAX, DIRECT_ASCII_STRICT
from prismaquant.pact_routed_tiered_dp import (
    DEFAULT_ROUTING_PRIOR_BETA,
    TieredDPConfig,
    _tier_slots,
    build_owner_tier_tables,
)
from prismaquant.pact_sparse_select import (
    DEFAULT_B2_PROBES,
    DEFAULT_BASE_OVERHEAD_SECONDS,
    DEFAULT_HOST_MAX_EXPERTS,
    DEFAULT_MAX_UNIT_SECONDS,
    DEFAULT_PANEL_CERTAINTY,
    DEFAULT_PANEL_RANDOM,
    DEFAULT_PREFERRED_EXPERT_MULTIPLE,
    DEFAULT_SECONDS_PER_EXPERT_RUNG,
    PRICE_MODE_FROZEN_RANK1,
    PRICE_MODE_POST_THETA,
    PackerConfig,
    SparsePanelConfig,
    Wave0LayerEvidence,
    Wave0Panel,
    apply_guard_fallback,
    build_executable_sparse_prices,
    build_selective_encode_manifest,
    extract_fill_mask_by_layer,
    fit_wave0_surface,
    manifest_sha256,
    plan_wave1_winners,
    select_wave0_panel,
)
from prismaquant.pqx_schedule import pqx_schedule_info, urtq1_moe_plan_tables
from prismaquant.pqx_spec import pqx_owner_ranks
from prismaquant.pqx_tiered_solve import _solve_joint_subproblem
from prismaquant.urtq_names import allows_v11
from prismaquant.urtq_spec import quantized_format_q256

REPORT_SCHEMA = "prismaquant.pact_sparse_replay.v1"
SOLVERS = ("lagrangian", "exact")
check = Contract(ValueError, "sparse replay: ")

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_EXPERT_RE = re.compile(r"\.experts\.(\d+)\.")


def _parse_loss(value) -> Fraction:
    check.require(not isinstance(value, bool), "boolean loss value")
    if isinstance(value, str):
        return Fraction(value)
    if isinstance(value, (int, float)):
        check.require(math.isfinite(float(value)) and float(value) >= 0.0, f"invalid numeric loss {value!r}")
        return Fraction(value)
    raise ValueError(f"sparse replay: unsupported loss value {value!r}")


def _layer_index_from_stack(stack: str) -> int:
    m = _LAYER_RE.search(stack)
    check.require(m is not None, f"cannot parse layer index from routed stack {stack!r}")
    return int(m.group(1))


def _resolve_proj_unit_map(per_unit: Mapping[str, Mapping], stack: str, experts: Sequence[int], projections: Sequence[str]) -> dict[tuple[int, str], str]:
    """Map ``(expert_id, proj_role)`` to its unit key in ``per_unit``."""
    suffix_aliases = {
        "gate": ("w1", "gate_proj", "gate"),
        "down": ("w2", "down_proj", "down"),
        "up": ("w3", "up_proj", "up"),
    }
    resolved: dict[tuple[int, str], str] = {}
    for ex_id in experts:
        prefix = f"{stack}.{ex_id}."
        for proj in projections:
            found = None
            for cand in (proj, *suffix_aliases.get(proj, ())):
                key = prefix + cand
                if key in per_unit:
                    found = key
                    break
            check.require(found is not None, f"cannot find sensitivity unit for {stack}.{ex_id}.{proj}")
            resolved[(ex_id, proj)] = found
    return resolved


@dataclass(frozen=True)
class ReplayTarget:
    """One discrete target operating point (schedule geometry + ground-truth losses + per-rank caps)."""

    name: str
    n_ranks: int
    caps: tuple[int, ...]  # per-rank resident weight byte cap
    fixed_resident: tuple[int, ...]
    layers: tuple[int, ...]
    experts_by_layer: dict[int, tuple[int, ...]]
    tier_rungs: tuple[int, ...]
    routed_truth_loss: dict[int, np.ndarray]  # layer -> (E, K) float64 ground-truth loss
    routed_resident_bytes: dict[int, np.ndarray]  # layer -> (E, K, R) int64
    routed_owners: dict[int, tuple[tuple[int, ...], ...]]  # layer -> tuple of owner rank tuples per expert
    routed_admitted_truth: dict[int, np.ndarray]  # layer -> (E, K) bool
    dense_blocks: tuple[tuple[np.ndarray, np.ndarray], ...]  # each (bytes[O, R] int64, loss[O] float64)
    dense_raw_blocks: tuple[list[dict], ...]  # preserved for exact Rust joint solver
    scope_digest: str
    allow_v11: bool
    routing_prior_beta: float | None


def load_replay_target(
    name: str,
    schedule: Mapping,
    caps: Sequence[int],
    *,
    tier_rungs: Sequence[int] | None = None,
) -> ReplayTarget:
    """Parse one PQX schedule into a structured ``ReplayTarget``."""
    info = pqx_schedule_info(schedule, verify_options=True)
    n_ranks = info.degree
    check.require(len(caps) == n_ranks and all(type(c) is int and c > 0 for c in caps),
                  f"target {name}: caps must have {n_ranks} positive integer rank limits")
    caps_t = tuple(caps)
    v11 = allows_v11(schedule)

    # Discover routed formats -> q256 rungs from schedule blocks.
    routed_blocks_by_key: dict[tuple[int, int], list[list[dict]]] = {}
    dense_raw: list[list[dict]] = []
    seen_rungs: set[int] = set()
    escapes = schedule.get("row_collapse_escapes", {})

    for blk in schedule["blocks"]:
        members = list(blk[0]["assignment"])
        if members[0] in info.roles:
            owners_set = {info.roles[m][:2] for m in members}
            check.require(len(owners_set) == 1, f"target {name}: per-expert schedule block expected")
            stack, ex_id = owners_set.pop()
            layer = _layer_index_from_stack(stack)
            routed_blocks_by_key.setdefault((layer, ex_id), []).append((stack, members, blk))
            for opt in blk:
                fmt = next(iter(opt["assignment"].values()))
                q = quantized_format_q256(fmt, allow_v11=v11)
                if q is not None:
                    seen_rungs.add(q)
            for m in members:
                for fmt in escapes.get(m, ()):
                    q = quantized_format_q256(fmt, allow_v11=v11)
                    if q is not None:
                        seen_rungs.add(q)
        else:
            dense_raw.append(blk)

    check.require(bool(routed_blocks_by_key), f"target {name}: schedule has no routed MoE blocks")
    rungs = tuple(sorted(tier_rungs)) if tier_rungs is not None else tuple(sorted(seen_rungs))
    check.require(len(rungs) >= 2, f"target {name}: need at least 2 tier rungs (got {rungs})")
    rung_idx = {q: i for i, q in enumerate(rungs)}

    layers = tuple(sorted({layer for layer, _ in routed_blocks_by_key}))
    experts_by_layer: dict[int, tuple[int, ...]] = {}
    truth_loss: dict[int, np.ndarray] = {}
    res_bytes: dict[int, np.ndarray] = {}
    admitted: dict[int, np.ndarray] = {}
    owners_by_layer: dict[int, tuple[tuple[int, ...], ...]] = {}

    for layer in layers:
        ex_ids = tuple(sorted(ex for ly, ex in routed_blocks_by_key if ly == layer))
        experts_by_layer[layer] = ex_ids
        n_e, n_k = len(ex_ids), len(rungs)
        l_arr = np.zeros((n_e, n_k), dtype=np.float64)
        b_arr = np.zeros((n_e, n_k, n_ranks), dtype=np.int64)
        a_arr = np.ones((n_e, n_k), dtype=bool)
        ex_owners: list[tuple[int, ...]] = []

        for ei, ex_id in enumerate(ex_ids):
            blks = routed_blocks_by_key[(layer, ex_id)]
            present_rungs: set[int] | None = None
            stack0, members0, _ = blks[0]
            owner_ranks = pqx_owner_ranks(info.units[members0[0]], n_ranks, (stack0, ex_id)) or tuple(range(n_ranks))
            for _, _, blk in blks:
                blk_seen: set[int] = set()
                for opt in blk:
                    fmt = next(iter(opt["assignment"].values()))
                    q = quantized_format_q256(fmt, allow_v11=v11)
                    if q is None or q not in rung_idx:
                        continue
                    ri = rung_idx[q]
                    blk_seen.add(ri)
                    l_arr[ei, ri] += float(_parse_loss(opt["loss"]))
                    rb = opt["resident_bytes"]
                    for rk in range(n_ranks):
                        b_arr[ei, ri, rk] += int(rb[rk])
                present_rungs = blk_seen if present_rungs is None else (present_rungs & blk_seen)
            for ri in range(n_k):
                if present_rungs is None or ri not in present_rungs:
                    a_arr[ei, ri] = False
                    l_arr[ei, ri] = 0.0
            ex_owners.append(owner_ranks)

        # Backfill resident bytes for escaped rungs from sibling experts on same owner (needed for Wave-1 planning
        # before knowing whether an unobserved cell escapes!).
        for ri in range(n_k):
            by_owner_bytes: dict[tuple[int, ...], np.ndarray] = {}
            for ei in range(n_e):
                if a_arr[ei, ri]:
                    by_owner_bytes.setdefault(ex_owners[ei], b_arr[ei, ri].copy())
            for ei in range(n_e):
                if not a_arr[ei, ri] and ex_owners[ei] in by_owner_bytes:
                    b_arr[ei, ri] = by_owner_bytes[ex_owners[ei]]

        truth_loss[layer] = l_arr
        res_bytes[layer] = b_arr
        admitted[layer] = a_arr
        owners_by_layer[layer] = tuple(ex_owners)

    dense_blocks: list[tuple[np.ndarray, np.ndarray]] = []
    for blk in dense_raw:
        b_mat = np.array([[int(x) for x in opt["resident_bytes"]] for opt in blk], dtype=np.int64)
        l_vec = np.array([float(_parse_loss(opt["loss"])) for opt in blk], dtype=np.float64)
        dense_blocks.append((b_mat, l_vec))

    # Match pqx_tiered_solve._plan_joint_arms fixed resident accounting (fixed_resident + MoE metadata tables).
    tables = urtq1_moe_plan_tables(info.units, info.roles, info.gated, n_ranks, info.runtime, must_understand=info.must_understand)
    table_res = [sum(v[1][r] for t in tables.values() for v in t.values()) for r in range(n_ranks)]
    fixed_res = tuple(info.fixed_resident[r] + table_res[r] for r in range(n_ranks))
    check.require(len(fixed_res) == n_ranks, f"target {name}: fixed_resident rank count mismatch")
    prior = schedule.get("routing_prior")
    sched_beta = float(prior["beta"]) if isinstance(prior, Mapping) and "beta" in prior else None

    return ReplayTarget(
        name=name,
        n_ranks=n_ranks,
        caps=caps_t,
        fixed_resident=fixed_res,
        layers=layers,
        experts_by_layer=experts_by_layer,
        tier_rungs=rungs,
        routed_truth_loss=truth_loss,
        routed_resident_bytes=res_bytes,
        routed_owners=owners_by_layer,
        routed_admitted_truth=admitted,
        dense_blocks=tuple(dense_blocks),
        dense_raw_blocks=tuple(dense_raw),
        scope_digest=info.scope_digest,
        allow_v11=v11,
        routing_prior_beta=sched_beta,
    )


class MaskedReplayOracle:
    """Private ground-truth store enforcing structural leak-freedom during sparse replay.

    All unobserved entries returned by ``reveal_wave0`` and ``reveal_wave1`` are explicitly set to ``NaN``
    and ``admitted=False`` so any accidental out-of-mask read raises immediately.
    """

    def __init__(
        self,
        *,
        layers: tuple[int, ...],
        projections: tuple[str, ...],
        experts_by_layer: dict[int, tuple[int, ...]],
        tier_rungs: tuple[int, ...],
        beta: float,
        span_weights_by_layer: dict[int, tuple[int, ...]],
        span_exposure_by_layer: dict[int, np.ndarray],
        span_cell_b2_by_layer: dict[int, dict[tuple[int, int], np.ndarray]],
        raw_b2_by_layer: dict[int, np.ndarray],
        admitted_proj_by_layer: dict[int, np.ndarray],
    ) -> None:
        self.layers = layers
        self.projections = projections
        self.experts_by_layer = experts_by_layer
        self.tier_rungs = tier_rungs
        self.beta = float(beta)
        self._span_weights = span_weights_by_layer
        self._span_exposure = span_exposure_by_layer
        self._span_cell_b2 = span_cell_b2_by_layer
        self._raw_b2 = raw_b2_by_layer
        self._admitted_proj = admitted_proj_by_layer
        self._exposure = {layer: span_exposure_by_layer[layer].sum(axis=1) for layer in layers}

    @classmethod
    def from_sensitivity_doc(
        cls,
        sensitivity: Mapping,
        tier_rungs: Sequence[int],
        *,
        allow_v11: bool = False,
        beta_override: float | None = None,
    ) -> MaskedReplayOracle:
        """Build a leak-free oracle directly from a PQX ``sensitivity.json`` document."""
        check.require("routing_evidence" in sensitivity and "per_unit" in sensitivity,
                      "sensitivity.json must contain routing_evidence and per_unit")
        rev = sensitivity["routing_evidence"]
        stacks_ev = rev["stacks"]
        uexp = rev["unit_exposure"]
        per_unit = sensitivity["per_unit"]
        beta = float(beta_override if beta_override is not None else rev.get("beta", DEFAULT_ROUTING_PRIOR_BETA))

        rungs = tuple(sorted(tier_rungs))
        rung_idx = {q: i for i, q in enumerate(rungs)}

        stack_by_layer: dict[int, tuple[str, Mapping]] = {}
        for stack, srec in stacks_ev.items():
            layer = _layer_index_from_stack(stack)
            check.require(layer not in stack_by_layer, f"duplicate routed layer {layer} in routing_evidence")
            stack_by_layer[layer] = (stack, srec)
        layers = tuple(sorted(stack_by_layer))
        check.require(bool(layers), "routing_evidence has no routed stacks")

        first_projs = tuple(stack_by_layer[layers[0]][1]["projections"])
        n_proj = len(first_projs)
        n_rungs = len(rungs)

        experts_by_layer: dict[int, tuple[int, ...]] = {}
        span_weights: dict[int, tuple[int, ...]] = {}
        span_exposure: dict[int, np.ndarray] = {}
        span_cell_b2: dict[int, dict[tuple[int, int], np.ndarray]] = {}
        raw_b2: dict[int, np.ndarray] = {}
        admitted_proj: dict[int, np.ndarray] = {}

        for layer in layers:
            stack, srec = stack_by_layer[layer]
            projs = tuple(srec["projections"])
            check.require(projs == first_projs, f"layer {layer}: projections differ from layer {layers[0]}")
            p_map = {p: i for i, p in enumerate(projs)}
            experts = tuple(int(e) for e in srec["experts"])
            experts_by_layer[layer] = experts
            span_weights[layer] = tuple(int(w) for w in srec["span_weights"])
            se = np.asarray(srec["span_exposure"], dtype=np.float64)
            span_exposure[layer] = se

            cell_map: dict[tuple[int, int], np.ndarray] = {}
            for ci, (p, fmt) in enumerate(srec["cells"]):
                q = quantized_format_q256(fmt, allow_v11=allow_v11)
                if q is not None and q in rung_idx:
                    cell_map[(p_map[p], rung_idx[q])] = np.asarray(srec["span_cell_b2"][ci], dtype=np.float64)
            span_cell_b2[layer] = cell_map

            unit_map = _resolve_proj_unit_map(per_unit, stack, experts, projs)
            b_arr = np.zeros((n_proj, len(experts), n_rungs), dtype=np.float64)
            a_arr = np.zeros((n_proj, len(experts), n_rungs), dtype=bool)
            for ei, ex_id in enumerate(experts):
                for pi, proj in enumerate(projs):
                    uk = unit_map[(ex_id, proj)]
                    check.require(
                        math.isclose(float(se[pi, :, ei].sum()), float(uexp[uk]), rel_tol=0.0, abs_tol=1e-9),
                        f"{uk}: span_exposure sum disagrees with unit_exposure",
                    )
                    menu = per_unit[uk]
                    for fmt, row in menu.items():
                        q = quantized_format_q256(fmt, allow_v11=allow_v11)
                        if q is None or q not in rung_idx:
                            continue
                        ri = rung_idx[q]
                        guard_reasons = row.get("guard", {}).get("reasons")
                        if guard_reasons or row.get("b2") is None:
                            a_arr[pi, ei, ri] = False
                        else:
                            a_arr[pi, ei, ri] = True
                            b_arr[pi, ei, ri] = float(row["b2"])
            raw_b2[layer] = b_arr
            admitted_proj[layer] = a_arr

        return cls(
            layers=layers,
            projections=first_projs,
            experts_by_layer=experts_by_layer,
            tier_rungs=rungs,
            beta=beta,
            span_weights_by_layer=span_weights,
            span_exposure_by_layer=span_exposure,
            span_cell_b2_by_layer=span_cell_b2,
            raw_b2_by_layer=raw_b2,
            admitted_proj_by_layer=admitted_proj,
        )

    def layer_exposures(self) -> dict[int, np.ndarray]:
        """Public capture/routing exposure counts ``(P, E)`` known before any encoding."""
        return {layer: self._exposure[layer].copy() for layer in self.layers}

    def reveal_wave0(self, panel: Wave0Panel) -> list[Wave0LayerEvidence]:
        """Reveal strictly Wave-0 anchor and panel observations; poison all unobserved cells with NaN."""
        rung_idx = {q: i for i, q in enumerate(self.tier_rungs)}
        evidences: list[Wave0LayerEvidence] = []
        for layer in panel.layers:
            obs_mask = panel.layer_observation_mask(layer)  # (E, K)
            adm_full = self._admitted_proj[layer]  # (P, E, K)
            adm_masked = np.where(obs_mask[None, :, :], adm_full, False)
            obs_b2 = np.where(adm_masked, self._raw_b2[layer], np.nan)

            v_pe = self._exposure[layer]
            c_cells: list[tuple[str, int]] = []
            c_span_b2: list[np.ndarray] = []
            for q in panel.anchor_rungs:
                ri = rung_idx[q]
                for pi, proj in enumerate(self.projections):
                    act = v_pe[pi] > 0.0
                    if (pi, ri) in self._span_cell_b2[layer] and bool(adm_masked[pi, act, ri].all()):
                        c_cells.append((proj, q))
                        c_span_b2.append(self._span_cell_b2[layer][(pi, ri)].copy())
            check.require(bool(c_cells), f"layer {layer}: no common admitted anchor cell for C_0")

            evidences.append(
                Wave0LayerEvidence(
                    layer=layer,
                    projections=self.projections,
                    experts=panel.experts_by_layer[layer],
                    span_weights=self._span_weights[layer],
                    span_exposure=self._span_exposure[layer].copy(),
                    common_anchor_cells=tuple(c_cells),
                    anchor_span_b2=np.stack(c_span_b2, axis=0),
                    observed_b2=obs_b2,
                    observed_mask=obs_mask,
                    admitted_mask=adm_masked,
                    panel_certainty=panel.certainty_experts[layer],
                    panel_random=panel.random_experts[layer],
                )
            )
        return evidences

    def reveal_acquired(
        self,
        acquired_mask_by_layer: Mapping[int, np.ndarray],
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        """Reveal strictly cells inside ``acquired_mask_by_layer``; poison all unacquired cells with NaN."""
        obs_out: dict[int, np.ndarray] = {}
        adm_out: dict[int, np.ndarray] = {}
        for layer in self.layers:
            acq = np.asarray(acquired_mask_by_layer[layer], dtype=bool)
            adm_masked = np.where(acq[None, :, :], self._admitted_proj[layer], False)
            obs_out[layer] = np.where(adm_masked, self._raw_b2[layer], np.nan)
            adm_out[layer] = adm_masked
        return obs_out, adm_out

    def guard_admitted_by_expert(self) -> dict[int, np.ndarray]:
        """Expert-level guard admission ``(E, K)`` used strictly by ``apply_guard_fallback`` for stuck experts."""
        return {layer: self._admitted_proj[layer].all(axis=0).copy() for layer in self.layers}


@dataclass(frozen=True)
class DiscreteAssignment:
    """One feasible discrete integer-rung assignment for a target operating point."""

    routed_rungs_by_layer: dict[int, tuple[int, ...]]
    dense_indices: tuple[int, ...]
    resident_by_rank: tuple[int, ...]
    predicted_loss: float


def _bisect_scalar_routed(
    b_sub: np.ndarray,
    bytes_sub: np.ndarray,
    cap_r: int,
) -> tuple[np.ndarray, float]:
    """Bisect a single rank's routed Lagrangian multiplier to fit ``cap_r``."""
    n_sub = b_sub.shape[0]
    ar = np.arange(n_sub)
    idx0 = np.argmin(b_sub, axis=1)
    if int(bytes_sub[ar, idx0].sum()) <= cap_r:
        return idx0, 0.0
    min_idx = np.argmin(np.where(np.isfinite(b_sub), bytes_sub, np.inf), axis=1)
    b_f = bytes_sub.astype(np.float64)
    lo, hi = 0.0, 1e-13
    best_idx = None
    best_lam = hi
    while hi < 1e6:
        idx = np.argmin(b_sub + hi * b_f, axis=1)
        if int(bytes_sub[ar, idx].sum()) <= cap_r:
            best_idx = idx
            best_lam = hi
            break
        lo = hi
        hi *= 4.0
    if best_idx is None:
        return min_idx, hi
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        idx = np.argmin(b_sub + mid * b_f, axis=1)
        if int(bytes_sub[ar, idx].sum()) <= cap_r:
            hi = mid
            best_idx = idx
            best_lam = mid
        else:
            lo = mid
    return best_idx, best_lam


def _solve_lagrangian(
    target: ReplayTarget,
    routed_losses: Mapping[int, np.ndarray],
    routed_avail: Mapping[int, np.ndarray],
) -> DiscreteAssignment:
    """Fast discrete Lagrangian solver with per-rank EP/PP refinement and greedy gap polish."""
    n_ranks = target.n_ranks
    caps = np.array(target.caps, dtype=np.int64)
    fixed = np.array(target.fixed_resident, dtype=np.int64)
    rungs = target.tier_rungs
    n_k = len(rungs)

    loss_parts = []
    bytes_parts = []
    owners_flat: list[tuple[int, ...]] = []
    layer_slices: list[tuple[int, int, int]] = []
    cursor = 0
    for layer in target.layers:
        n_e = len(target.experts_by_layer[layer])
        l_mat = np.asarray(routed_losses[layer], dtype=np.float64)
        a_mat = np.asarray(routed_avail[layer], dtype=bool)
        check.require(l_mat.shape == (n_e, n_k) and a_mat.shape == (n_e, n_k), f"layer {layer}: shape mismatch")
        check.require(bool(a_mat.any(axis=1).all()), f"layer {layer}: expert has no available rung")
        loss_parts.append(np.where(a_mat, l_mat, np.inf))
        bytes_parts.append(target.routed_resident_bytes[layer])
        owners_flat.extend(target.routed_owners[layer])
        layer_slices.append((layer, cursor, cursor + n_e))
        cursor += n_e

    b_eff = np.concatenate(loss_parts, axis=0)  # (N, K)
    bytes_r = np.concatenate(bytes_parts, axis=0)  # (N, K, R)
    bytes_sum = bytes_r.sum(axis=2).astype(np.float64)  # (N, K)
    n_total = b_eff.shape[0]
    ar = np.arange(n_total)

    # Check minimum-byte feasibility first.
    min_r_idx = np.argmin(np.where(np.isfinite(b_eff), bytes_sum, np.inf), axis=1)
    min_rb = bytes_r[ar, min_r_idx, :].sum(axis=0) + fixed
    min_d_idx = []
    for b_mat, _ in target.dense_blocks:
        j = int(np.argmin(b_mat.sum(axis=1)))
        min_rb = min_rb + b_mat[j]
        min_d_idx.append(j)
    check.require(
        bool((min_rb <= caps).all()),
        f"target {target.name}: minimum-byte available assignment {min_rb.tolist()} exceeds caps {caps.tolist()}",
    )

    def eval_lam(lam: float):
        idx = np.argmin(b_eff + lam * bytes_sum, axis=1)
        rb = bytes_r[ar, idx, :].sum(axis=0) + fixed
        rl = float(b_eff[ar, idx].sum())
        d_idx = []
        dl = 0.0
        for b_mat, l_vec in target.dense_blocks:
            j = int(np.argmin(l_vec + lam * b_mat.sum(axis=1).astype(np.float64)))
            rb = rb + b_mat[j]
            dl += float(l_vec[j])
            d_idx.append(j)
        feasible = bool((rb <= caps).all())
        return feasible, rb, rl + dl, idx, d_idx

    ok0, rb0, loss0, idx0, didx0 = eval_lam(0.0)
    if ok0:
        best = (rb0, loss0, idx0.copy(), list(didx0))
    else:
        lo, hi = 0.0, 1e-13
        best = None
        while hi < 1e6:
            ok, rb, loss_v, idx_r, idx_d = eval_lam(hi)
            if ok:
                best = (rb, loss_v, idx_r.copy(), list(idx_d))
                break
            lo = hi
            hi *= 4.0
        if best is None:
            rl_min = float(b_eff[ar, min_r_idx].sum())
            dl_min = sum(float(l_vec[j]) for (_, l_vec), j in zip(target.dense_blocks, min_d_idx, strict=True))
            best = (min_rb.copy(), rl_min + dl_min, min_r_idx.copy(), list(min_d_idx))
        else:
            for _ in range(56):
                mid = 0.5 * (lo + hi)
                ok, rb, loss_v, idx_r, idx_d = eval_lam(mid)
                if ok:
                    hi = mid
                    best = (rb, loss_v, idx_r.copy(), list(idx_d))
                else:
                    lo = mid

    rb_f, loss_f, idx_r_f, idx_d_f = best

    # Per-rank independent multiplier refinement for disjoint single-rank owners (e.g. EP2, PP2).
    if n_ranks > 1 and all(len(o) == 1 for o in owners_flat):
        rank_rows = [np.array([i for i, o in enumerate(owners_flat) if o[0] == r], dtype=np.int64) for r in range(n_ranks)]
        cur_d_idx = list(idx_d_f)
        for _ in range(2):
            dense_rb = np.zeros(n_ranks, dtype=np.int64)
            dense_loss = 0.0
            for (b_mat, l_vec), j in zip(target.dense_blocks, cur_d_idx, strict=True):
                dense_rb += b_mat[j]
                dense_loss += float(l_vec[j])
            rem_caps = caps - fixed - dense_rb
            if bool((rem_caps >= 0).all()):
                cand_r_idx = idx_r_f.copy()
                lam_vec = np.zeros(n_ranks, dtype=np.float64)
                feasible_all = True
                for r in range(n_ranks):
                    rows = rank_rows[r]
                    if rows.size == 0:
                        continue
                    sub_b = bytes_r[rows, :, r]
                    min_sub = int(np.min(np.where(np.isfinite(b_eff[rows]), sub_b, np.iinfo(np.int64).max), axis=1).sum())
                    if min_sub > int(rem_caps[r]):
                        feasible_all = False
                        break
                    sub_idx, lam_r = _bisect_scalar_routed(b_eff[rows], sub_b, int(rem_caps[r]))
                    cand_r_idx[rows] = sub_idx
                    lam_vec[r] = lam_r
                if feasible_all:
                    cand_rb = bytes_r[ar, cand_r_idx, :].sum(axis=0) + fixed + dense_rb
                    cand_loss = float(b_eff[ar, cand_r_idx].sum()) + dense_loss
                    if bool((cand_rb <= caps).all()) and cand_loss <= loss_f:
                        rb_f, loss_f, idx_r_f, idx_d_f = cand_rb, cand_loss, cand_r_idx, list(cur_d_idx)
                    # Re-price dense blocks under per-rank multipliers for the next coordinate pass.
                    next_d = [
                        int(np.argmin(l_vec + (b_mat.astype(np.float64) @ lam_vec)))
                        for b_mat, l_vec in target.dense_blocks
                    ]
                    if next_d == cur_d_idx:
                        break
                    cur_d_idx = next_d
                else:
                    break
            else:
                break

    # Deterministic greedy single-step upgrade polish to tighten discrete duality slack.
    for _ in range(128):
        slack = caps - rb_f
        if bool((slack <= 0).all()):
            break
        cur_loss = b_eff[ar, idx_r_f]  # (N,)
        cur_bytes = bytes_r[ar, idx_r_f, :]  # (N, R)
        dl = cur_loss[:, None] - b_eff  # (N, K) positive means strictly better loss
        db = bytes_r - cur_bytes[:, None, :]  # (N, K, R)
        fits = (dl > 0.0) & np.isfinite(b_eff) & (db <= slack[None, None, :]).all(axis=2)
        if not bool(fits.any()):
            break
        db_pos = np.maximum(db.sum(axis=2).astype(np.float64), 1.0)
        score = np.where(fits, dl / db_pos, -1.0)
        flat_best = int(np.argmax(score))
        best_e, best_k = divmod(flat_best, n_k)
        if score[best_e, best_k] <= 0.0:
            break
        rb_f = rb_f + db[best_e, best_k]
        loss_f -= float(dl[best_e, best_k])
        idx_r_f[best_e] = best_k

    check.require(bool((rb_f <= caps).all()), f"target {target.name}: solver returned infeasible resident bytes")
    routed_picks = {
        layer: tuple(rungs[int(idx_r_f[i])] for i in range(start, end))
        for layer, start, end in layer_slices
    }
    return DiscreteAssignment(
        routed_rungs_by_layer=routed_picks,
        dense_indices=tuple(int(j) for j in idx_d_f),
        resident_by_rank=tuple(int(x) for x in rb_f),
        predicted_loss=float(loss_f),
    )


def _solve_exact(
    target: ReplayTarget,
    routed_losses: Mapping[int, np.ndarray],
    routed_avail: Mapping[int, np.ndarray],
) -> DiscreteAssignment:
    """Exact joint dense+routed solver via ``build_owner_tier_tables`` + ``_solve_joint_subproblem``."""
    rungs = target.tier_rungs
    n_ranks = target.n_ranks
    config = TieredDPConfig(tier_rungs=rungs, min_rung_q256=rungs[0])
    _, costs = _tier_slots(rungs)

    flat_losses = []
    flat_avail = []
    flat_owners: list[tuple[int, ...]] = []
    flat_bytes = []
    layer_slices: list[tuple[int, int, int]] = []
    cursor = 0
    for layer in target.layers:
        n_e = len(target.experts_by_layer[layer])
        l_mat = np.asarray(routed_losses[layer], dtype=np.float64)
        a_mat = np.asarray(routed_avail[layer], dtype=bool)
        for ei in range(n_e):
            flat_losses.append([Fraction(float(l_mat[ei, k])) if a_mat[ei, k] else Fraction(0) for k in range(len(rungs))])
            flat_avail.append(a_mat[ei].tolist())
            flat_bytes.append(target.routed_resident_bytes[layer][ei])
        flat_owners.extend(target.routed_owners[layer])
        layer_slices.append((layer, cursor, cursor + n_e))
        cursor += n_e

    losses_obj = np.array(flat_losses, dtype=object)
    avail_arr = np.array(flat_avail, dtype=bool)
    bytes_arr = np.array(flat_bytes, dtype=np.int64)  # (N, K, R)
    owner_list = sorted(set(flat_owners))

    dense_min = [sum(int(b_mat[:, r].min()) for b_mat, _ in target.dense_blocks) for r in range(n_ranks)]
    dense_max = [sum(int(b_mat[:, r].max()) for b_mat, _ in target.dense_blocks) for r in range(n_ranks)]

    owner_meta = {}
    max_dp_slots = {}
    for o in owner_list:
        rows = [e for e, ow in enumerate(flat_owners) if ow == o]
        by_slot: dict[int, tuple[int, ...]] = {}
        for e in rows:
            for k, slot in enumerate(costs):
                if not avail_arr[e, k]:
                    continue
                res = tuple(int(bytes_arr[e, k, r]) for r in range(n_ranks))
                if slot in by_slot:
                    check.require(by_slot[slot] == res, f"exact solver: non-uniform expert bytes at slot {slot}")
                else:
                    by_slot[slot] = res
        slots = sorted(by_slot)
        if len(slots) == 1:
            base_res, step_res = by_slot[slots[0]], (0,) * n_ranks
        else:
            c0, c1 = slots[0], slots[1]
            dc = c1 - c0
            step_res = tuple((by_slot[c1][r] - by_slot[c0][r]) // dc for r in range(n_ranks))
            base_res = tuple(by_slot[c0][r] - c0 * step_res[r] for r in range(n_ranks))
        min_u = sum(min(costs[k] for k in range(len(costs)) if avail_arr[e, k]) for e in rows)
        max_u = sum(max(costs[k] for k in range(len(costs)) if avail_arr[e, k]) for e in rows)
        base_total = tuple(len(rows) * base_res[r] for r in range(n_ranks))
        owner_meta[o] = dict(rows=rows, base_total=base_total, step_res=step_res, min_u=min_u, max_u=max_u)

    bounds = {}
    for o in owner_list:
        meta = owner_meta[o]
        other_min = [
            target.fixed_resident[r] + dense_min[r] + sum(
                owner_meta[o2]["base_total"][r] + owner_meta[o2]["min_u"] * owner_meta[o2]["step_res"][r]
                for o2 in owner_list if o2 != o
            )
            for r in range(n_ranks)
        ]
        other_max = [
            target.fixed_resident[r] + dense_max[r] + sum(
                owner_meta[o2]["base_total"][r] + owner_meta[o2]["max_u"] * owner_meta[o2]["step_res"][r]
                for o2 in owner_list if o2 != o
            )
            for r in range(n_ranks)
        ]
        pos_ranks = [r for r in range(n_ranks) if meta["step_res"][r] > 0]
        if not pos_ranks:
            u_hi = u_floor = meta["max_u"]
        else:
            u_hi = min([meta["max_u"], *((target.caps[r] - other_min[r] - meta["base_total"][r]) // meta["step_res"][r] for r in pos_ranks)])
            u_floor = min([meta["max_u"], *((target.caps[r] - other_max[r] - meta["base_total"][r]) // meta["step_res"][r] for r in pos_ranks)])
        check.require(u_hi >= meta["min_u"], f"target {target.name}: exact solver infeasible for owner {o}")
        bounds[o] = (u_hi, u_floor)
        max_dp_slots[o] = u_hi

    dp_tables = build_owner_tier_tables(losses_obj, avail_arr, flat_owners, max_dp_slots, config)
    disjoint_owners = len({r for o in owner_list for r in o}) == sum(len(o) for o in owner_list)
    symmetric_dense = all(len(set(o["resident_bytes"])) == 1 for m in target.dense_raw_blocks for o in m)

    def _project_1d(blocks, r):
        return [[dict(assignment=o["assignment"], loss=o["loss"], resident_bytes=[o["resident_bytes"][r]]) for o in m] for m in blocks]

    curves = {}
    for o in owner_list:
        meta = owner_meta[o]
        u_hi, u_floor = bounds[o]
        raw = dp_tables.curve(o, u_hi, u_floor)
        curves[o] = [
            (u, loss_f, tuple(meta["base_total"][r] + u * meta["step_res"][r] for r in range(n_ranks)))
            for u, loss_f in raw
        ]
    check.require(all(curves.values()), f"target {target.name}: empty routed Pareto curve within feasible slot bounds")

    chosen_u = None
    if len(owner_list) == 1:
        o = owner_list[0]
        if symmetric_dense and all(len(set(res)) == 1 for _, _, res in curves[o]) and len(set(target.fixed_resident)) == 1:
            opts = [(str(u), loss_f, (res[0],)) for u, loss_f, res in curves[o]]
            sol = _solve_joint_subproblem(
                _project_1d(target.dense_raw_blocks, 0),
                [("__routed__", opts)],
                (target.fixed_resident[0],),
                (min(target.caps),),
                target.scope_digest,
            )
        else:
            opts = [(str(u), loss_f, res) for u, loss_f, res in curves[o]]
            sol = _solve_joint_subproblem(
                list(target.dense_raw_blocks),
                [("__routed__", opts)],
                target.fixed_resident,
                target.caps,
                target.scope_digest,
            )
        check.require(sol is not None, f"target {target.name}: exact joint subproblem infeasible")
        chosen_u = {o: int(sol["__routed__"])}
    elif disjoint_owners and symmetric_dense:
        rank_d_cap = min(target.caps[r] - target.fixed_resident[r] for r in range(n_ranks))
        allow_by_owner = {
            o: [(u, loss_f, min(rank_d_cap, *(target.caps[r] - target.fixed_resident[r] - res[r] for r in o))) for u, loss_f, res in curves[o]]
            for o in owner_list
        }
        d_breaks = sorted({d for rows_o in allow_by_owner.values() for _, _, d in rows_o if d >= dense_min[0]})
        check.require(bool(d_breaks), f"target {target.name}: no feasible symmetric-dense breakpoint")
        max_d = d_breaks[-1]
        seen_tags, combined = set(), []
        for d_cap in d_breaks:
            picks_o = []
            for o in owner_list:
                ok = [entry for entry in allow_by_owner[o] if entry[2] >= d_cap]
                if not ok:
                    picks_o = None
                    break
                picks_o.append(ok[-1])
            if picks_o is None:
                continue
            tag = ",".join(str(p[0]) for p in picks_o)
            if tag in seen_tags:
                continue
            seen_tags.add(tag)
            tightest_d = min(p[2] for p in picks_o)
            combined.append((tag, sum((p[1] for p in picks_o), Fraction(0)), (max_d - tightest_d,)))
        check.require(bool(combined), f"target {target.name}: empty combined symmetric-dense curve")
        sol = _solve_joint_subproblem(
            _project_1d(target.dense_raw_blocks, 0),
            [("__routed__", combined)],
            (0,),
            (max_d,),
            target.scope_digest,
        )
        check.require(sol is not None, f"target {target.name}: exact joint subproblem infeasible")
        chosen_u = {o: int(tok) for o, tok in zip(owner_list, sol["__routed__"].split(","), strict=True)}
    else:
        routed_blocks = [(f"__routed_{i}__", [(str(u), loss_f, res) for u, loss_f, res in curves[o]]) for i, o in enumerate(owner_list)]
        sol = _solve_joint_subproblem(list(target.dense_raw_blocks), routed_blocks, target.fixed_resident, target.caps, target.scope_digest)
        check.require(sol is not None, f"target {target.name}: exact joint subproblem infeasible")
        chosen_u = {o: int(sol[f"__routed_{i}__"]) for i, o in enumerate(owner_list)}

    picks_flat, routed_loss_f = dp_tables.backtrack(chosen_u)

    dense_indices = []
    dense_loss_f = Fraction(0)
    rb = list(target.fixed_resident)
    for blk in target.dense_raw_blocks:
        matched_j = None
        for j, opt in enumerate(blk):
            if all(sol[u] == f for u, f in opt["assignment"].items()):
                matched_j = j
                dense_loss_f += _parse_loss(opt["loss"])
                for r in range(n_ranks):
                    rb[r] += int(opt["resident_bytes"][r])
                break
        check.require(matched_j is not None, f"target {target.name}: exact solver dense option mismatch")
        dense_indices.append(matched_j)

    rung_idx = {q: i for i, q in enumerate(rungs)}
    for e, q in enumerate(picks_flat):
        ri = rung_idx[q]
        for r in range(n_ranks):
            rb[r] += int(bytes_arr[e, ri, r])
    check.require(all(rb[r] <= target.caps[r] for r in range(n_ranks)), f"target {target.name}: exact solver cap violation")

    routed_picks = {
        layer: tuple(picks_flat[start:end])
        for layer, start, end in layer_slices
    }
    return DiscreteAssignment(
        routed_rungs_by_layer=routed_picks,
        dense_indices=tuple(dense_indices),
        resident_by_rank=tuple(rb),
        predicted_loss=float(routed_loss_f + dense_loss_f),
    )


def solve_target(
    target: ReplayTarget,
    routed_losses: Mapping[int, np.ndarray],
    routed_avail: Mapping[int, np.ndarray],
    *,
    solver: str = "lagrangian",
) -> DiscreteAssignment:
    check.require(solver in SOLVERS, f"solver must be one of {SOLVERS}")
    if solver == "exact":
        return _solve_exact(target, routed_losses, routed_avail)
    return _solve_lagrangian(target, routed_losses, routed_avail)


def evaluate_assignment_truth(target: ReplayTarget, assignment: DiscreteAssignment) -> tuple[float, tuple[int, ...]]:
    """Evaluate an actual discrete assignment against the unmasked ground-truth schedule."""
    rung_idx = {q: i for i, q in enumerate(target.tier_rungs)}
    rb = np.array(target.fixed_resident, dtype=np.int64)
    total_loss = 0.0
    for layer in target.layers:
        picks = assignment.routed_rungs_by_layer[layer]
        l_truth = target.routed_truth_loss[layer]
        a_truth = target.routed_admitted_truth[layer]
        b_truth = target.routed_resident_bytes[layer]
        for ei, q in enumerate(picks):
            ri = rung_idx[q]
            check.require(bool(a_truth[ei, ri]), f"target {target.name} layer {layer} expert {ei}: picked escaped rung R{q}")
            total_loss += float(l_truth[ei, ri])
            rb += b_truth[ei, ri]
    for (b_mat, l_vec), j in zip(target.dense_blocks, assignment.dense_indices, strict=True):
        total_loss += float(l_vec[j])
        rb += b_mat[j]
    rb_t = tuple(int(x) for x in rb)
    check.require(
        all(rb_t[r] <= target.caps[r] for r in range(target.n_ranks)),
        f"target {target.name}: assignment resident_by_rank {rb_t} exceeds caps {target.caps}",
    )
    return total_loss, rb_t


def run_masked_replay(
    oracle: MaskedReplayOracle,
    targets: Sequence[ReplayTarget],
    *,
    anchor_rungs: Sequence[int],
    panel_certainty: int = DEFAULT_PANEL_CERTAINTY,
    panel_random: int = DEFAULT_PANEL_RANDOM,
    seeds: Sequence[int] = (101, 202, 303, 404, 505),
    price_modes: Sequence[str] = (PRICE_MODE_POST_THETA,),
    use_depth_eb: bool = True,
    solver: str = "lagrangian",
    packer: PackerConfig | None = None,
    b2_probes: int = DEFAULT_B2_PROBES,
    max_charged_fraction: float | None = None,
    max_regret_pct: float | None = None,
) -> dict:
    """Execute leak-free multi-seed discrete masked replay across all ``targets``."""
    check.require(bool(targets), "at least one replay target is required")
    check.require(bool(seeds), "at least one seed is required")
    check.require(bool(price_modes) and all(m in (PRICE_MODE_POST_THETA, PRICE_MODE_FROZEN_RANK1) for m in price_modes),
                  "invalid price_modes")
    packer_cfg = packer if packer is not None else PackerConfig()
    tier_rungs = oracle.tier_rungs
    n_proj = len(oracle.projections)

    for t in targets:
        check.require(t.layers == oracle.layers, f"target {t.name}: layers differ from oracle")
        check.require(t.tier_rungs == tier_rungs, f"target {t.name}: tier_rungs differ from oracle")

    # Full-grid oracle baseline per target (truth-priced, unmasked admitted grid).
    oracle_baselines: dict[str, dict] = {}
    for t in targets:
        assign_o = solve_target(t, t.routed_truth_loss, t.routed_admitted_truth, solver=solver)
        loss_o, rb_o = evaluate_assignment_truth(t, assign_o)
        oracle_baselines[t.name] = dict(
            truth_loss=loss_o,
            resident_by_rank=list(rb_o),
            caps=list(t.caps),
        )

    exposures = oracle.layer_exposures()
    full_avail_for_planning = {
        layer: np.ones((len(oracle.experts_by_layer[layer]), len(tier_rungs)), dtype=bool)
        for layer in oracle.layers
    }

    seed_rows = []
    for sd in seeds:
        cfg = SparsePanelConfig(
            anchor_rungs=tuple(sorted(anchor_rungs)),
            panel_certainty=panel_certainty,
            panel_random=panel_random,
            seed=int(sd),
            routing_prior_beta=oracle.beta,
            use_depth_eb=use_depth_eb,
            price_mode=price_modes[0],
            b2_probes=b2_probes,
        )
        # Wave 0: panel selection + manifest + leak-free reveal + surface fit.
        panel = select_wave0_panel(exposures, tier_rungs, cfg, experts_by_layer=oracle.experts_by_layer)
        w0_req = {layer: panel.cell_kind_map(layer) for layer in panel.layers}
        w0_manifest = build_selective_encode_manifest(
            wave=0,
            panel=panel,
            requested_cells_by_layer=w0_req,
            packer=packer_cfg,
            projections_per_expert=n_proj,
            price_mode=price_modes[0],
            b2_probes=b2_probes,
        )
        w0_ev = oracle.reveal_wave0(panel)
        surface = fit_wave0_surface(w0_ev, tier_rungs, cfg)

        # Wave 1: winners-only planning on frozen Wave-0 predictions (zero EI!).
        target_winners = []
        for t in targets:
            plan_assign = solve_target(t, surface.frozen_planned_b2, full_avail_for_planning, solver=solver)
            target_winners.append(plan_assign.routed_rungs_by_layer)
        acq_mask, cell_kinds = plan_wave1_winners(panel, target_winners)

        # Reveal Wave-1 cells; apply deterministic guard fallback only if any expert has 0 admitted cells.
        obs_acq, adm_acq = oracle.reveal_acquired(acq_mask)
        need_fallback = any(
            not bool((acq_mask[layer] & adm_acq[layer].all(axis=0)).any(axis=1).all())
            for layer in panel.layers
        )
        fallback_added: list[tuple[int, int, int]] = []
        if need_fallback:
            acq_mask, cell_kinds, fallback_added = apply_guard_fallback(
                panel, acq_mask, cell_kinds, oracle.guard_admitted_by_expert(),
            )
            obs_acq, adm_acq = oracle.reveal_acquired(acq_mask)

        # Build Wave-1 delta manifest (cells newly acquired after Wave 0).
        w1_delta_req = {
            layer: {
                cell: kind
                for cell, kind in cell_kinds[layer].items()
                if cell not in w0_req[layer]
            }
            for layer in panel.layers
        }
        w1_manifest = build_selective_encode_manifest(
            wave=1,
            panel=panel,
            requested_cells_by_layer=w1_delta_req,
            packer=packer_cfg,
            projections_per_expert=n_proj,
            price_mode=price_modes[0],
            b2_probes=b2_probes,
        )
        fill_masks = extract_fill_mask_by_layer(w1_manifest, panel)

        # Account for fill cells in acquired pool for menu evaluation, while excluding fill from theta_e fit!
        acq_with_fill = {layer: acq_mask[layer] | fill_masks[layer] for layer in panel.layers}
        if any(bool(fill_masks[layer].any()) for layer in panel.layers):
            obs_acq, adm_acq = oracle.reveal_acquired(acq_with_fill)
        avail_e = {layer: acq_with_fill[layer] & adm_acq[layer].all(axis=0) for layer in panel.layers}

        # Evaluate menu regret (best truth-priced discrete assignment on acquired & admitted cells).
        menu_regret: dict[str, dict] = {}
        for t in targets:
            m_assign = solve_target(t, t.routed_truth_loss, avail_e, solver=solver)
            m_loss, m_rb = evaluate_assignment_truth(t, m_assign)
            o_loss = oracle_baselines[t.name]["truth_loss"]
            reg_pct = ((m_loss / o_loss) - 1.0) * 100.0 if o_loss > 0.0 else 0.0
            menu_regret[t.name] = dict(
                truth_loss=m_loss,
                regret_pct=reg_pct,
                resident_by_rank=list(m_rb),
            )

        # Evaluate executable sparse-only discrete assignment regret for each requested price_mode.
        exec_regret: dict[str, dict[str, dict]] = {}
        for mode in price_modes:
            planned_sparse, avail_sparse, _ = build_executable_sparse_prices(
                surface,
                obs_acq,
                acq_with_fill,
                adm_acq,
                exposures,
                price_mode=mode,
                fill_mask_by_layer=fill_masks,
            )
            exec_regret[mode] = {}
            for t in targets:
                s_assign = solve_target(t, planned_sparse, avail_sparse, solver=solver)
                s_loss, s_rb = evaluate_assignment_truth(t, s_assign)
                o_loss = oracle_baselines[t.name]["truth_loss"]
                reg_pct = ((s_loss / o_loss) - 1.0) * 100.0 if o_loss > 0.0 else 0.0
                exec_regret[mode][t.name] = dict(
                    truth_loss=s_loss,
                    predicted_loss=s_assign.predicted_loss,
                    regret_pct=reg_pct,
                    resident_by_rank=list(s_rb),
                )

        # Combined Section 8 cost accounting (Wave 0 + Wave 1, including fill!).
        cs0 = w0_manifest["cost_summary"]
        cs1 = w1_manifest["cost_summary"]
        total_grid_er = cs0["total_grid_expert_rungs"]
        charged_er = cs0["charged_expert_rungs"] + cs1["charged_expert_rungs"]
        fill_er = cs0["fill_expert_rungs"] + cs1["fill_expert_rungs"]
        selected_er = cs0["selected_expert_rungs"] + cs1["selected_expert_rungs"]
        charged_frac = charged_er / float(total_grid_er) if total_grid_er > 0 else 0.0
        cost = dict(
            projections_per_expert=n_proj,
            b2_probes=b2_probes,
            total_grid_expert_rungs=total_grid_er,
            total_grid_leaf_cells=total_grid_er * n_proj,
            wave0_charged_expert_rungs=cs0["charged_expert_rungs"],
            wave0_charged_leaf_cells=cs0["charged_leaf_cells"],
            wave1_charged_expert_rungs=cs1["charged_expert_rungs"],
            wave1_charged_leaf_cells=cs1["charged_leaf_cells"],
            selected_expert_rungs=selected_er,
            selected_leaf_cells=selected_er * n_proj,
            fill_expert_rungs=fill_er,
            fill_leaf_cells=fill_er * n_proj,
            charged_expert_rungs=charged_er,
            charged_leaf_cells=charged_er * n_proj,
            charged_fraction=charged_frac,
            encode_reduction_x=(total_grid_er / float(charged_er)) if charged_er > 0 else 0.0,
            guard_fallback_expert_rungs=len(fallback_added),
            guard_fallback_leaf_cells=len(fallback_added) * n_proj,
            total_units=cs0["unit_count"] + cs1["unit_count"],
            total_predicted_seconds=round(cs0["total_predicted_seconds"] + cs1["total_predicted_seconds"], 6),
            max_unit_predicted_seconds=max(cs0["max_unit_predicted_seconds"], cs1["max_unit_predicted_seconds"]),
            wave0_manifest_sha256=manifest_sha256(w0_manifest),
            wave1_manifest_sha256=manifest_sha256(w1_manifest),
        )

        seed_rows.append(
            dict(
                seed=int(sd),
                depth_eb_degree=surface.depth_eb_degree,
                menu_regret=menu_regret,
                executable_regret=exec_regret,
                cost=cost,
            )
        )

    def _agg(vals: Sequence[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return dict(mean=float(arr.mean()), std=float(arr.std()), max=float(arr.max()), min=float(arr.min()))

    agg_menu = {
        t.name: _agg([row["menu_regret"][t.name]["regret_pct"] for row in seed_rows])
        for t in targets
    }
    agg_exec = {
        mode: {
            t.name: _agg([row["executable_regret"][mode][t.name]["regret_pct"] for row in seed_rows])
            for t in targets
        }
        for mode in price_modes
    }
    agg_cost = dict(
        charged_fraction=_agg([row["cost"]["charged_fraction"] for row in seed_rows]),
        charged_expert_rungs=_agg([row["cost"]["charged_expert_rungs"] for row in seed_rows]),
        charged_leaf_cells=_agg([row["cost"]["charged_leaf_cells"] for row in seed_rows]),
        fill_expert_rungs=_agg([row["cost"]["fill_expert_rungs"] for row in seed_rows]),
        fill_leaf_cells=_agg([row["cost"]["fill_leaf_cells"] for row in seed_rows]),
        encode_reduction_x=_agg([row["cost"]["encode_reduction_x"] for row in seed_rows]),
        total_predicted_seconds=_agg([row["cost"]["total_predicted_seconds"] for row in seed_rows]),
        max_unit_predicted_seconds=max(row["cost"]["max_unit_predicted_seconds"] for row in seed_rows),
    )

    # Section 8 cost-gate verdict.
    gate_failures: list[str] = []
    if agg_cost["max_unit_predicted_seconds"] > packer_cfg.max_unit_seconds + 1e-9:
        gate_failures.append(
            f"max_unit_predicted_seconds={agg_cost['max_unit_predicted_seconds']:.2f}s > {packer_cfg.max_unit_seconds:.2f}s"
        )
    if max_charged_fraction is not None and agg_cost["charged_fraction"]["max"] > max_charged_fraction:
        gate_failures.append(
            f"max charged_fraction={agg_cost['charged_fraction']['max']:.4f} > {max_charged_fraction:.4f}"
        )
    primary_mode = price_modes[0]
    if max_regret_pct is not None:
        for t in targets:
            worst = agg_exec[primary_mode][t.name]["max"]
            if worst > max_regret_pct:
                gate_failures.append(f"{primary_mode} {t.name} max regret={worst:.3f}% > {max_regret_pct:.3f}%")

    return dict(
        schema=REPORT_SCHEMA,
        config=dict(
            tier_rungs=list(tier_rungs),
            anchor_rungs=list(sorted(anchor_rungs)),
            panel_certainty=panel_certainty,
            panel_random=panel_random,
            seeds=[int(s) for s in seeds],
            price_modes=list(price_modes),
            use_depth_eb=use_depth_eb,
            routing_prior_beta=oracle.beta,
            solver=solver,
            b2_probes=b2_probes,
            packer=dict(
                max_unit_seconds=packer_cfg.max_unit_seconds,
                base_overhead_seconds=packer_cfg.base_overhead_seconds,
                max_experts_per_unit=packer_cfg.max_experts_per_unit,
                preferred_expert_multiple=packer_cfg.preferred_expert_multiple,
                allow_fill=packer_cfg.allow_fill,
            ),
        ),
        oracle=oracle_baselines,
        aggregate=dict(
            menu_regret_pct=agg_menu,
            executable_regret_pct=agg_exec,
            cost=agg_cost,
        ),
        cost_gate=dict(
            passed=not gate_failures,
            failures=gate_failures,
            thresholds=dict(
                max_unit_seconds=packer_cfg.max_unit_seconds,
                max_charged_fraction=max_charged_fraction,
                max_regret_pct=max_regret_pct,
            ),
        ),
        seeds=seed_rows,
    )


def _parse_int_csv(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    check.require(bool(parts), f"expected non-empty comma-separated ints (got {raw!r})")
    return [int(p) for p in parts]


def _parse_target_spec(spec: str) -> tuple[str, Path, list[int]]:
    check.require("=" in spec and ":" in spec, f"invalid --target {spec!r}; expected NAME=SCHEDULE_JSON:CAP_BYTES")
    name, rest = spec.split("=", 1)
    path_str, cap_str = rest.rsplit(":", 1)
    caps = _parse_int_csv(cap_str)
    return name.strip(), Path(path_str), caps


def _load_target_from_summary(spec: str, tier_rungs: Sequence[int] | None) -> ReplayTarget:
    check.require("=" in spec, f"invalid --target-from-summary {spec!r}; expected NAME=TIERED_FRONTIER_JSON")
    name, path_str = spec.split("=", 1)
    summary_path = Path(path_str)
    root = summary_path.parent
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    caps = [int(c) for c in summary["resident_caps"]]
    prices_doc = json.loads((root / summary["prices"]["path"]).read_text(encoding="utf-8"))
    schedule = json.loads((root / prices_doc["schedule"]["path"]).read_text(encoding="utf-8"))
    return load_replay_target(name.strip(), schedule, caps, tier_rungs=tier_rungs)


def _format_summary_text(report: Mapping) -> str:
    cfg = report["config"]
    agg = report["aggregate"]
    cost = agg["cost"]
    lines = [
        f"Sparse PACT Masked Replay ({cfg['solver']}, anchors={cfg['anchor_rungs']}, "
        f"panel={cfg['panel_certainty']}+{cfg['panel_random']}, depth_eb={cfg['use_depth_eb']}, "
        f"seeds={len(cfg['seeds'])})",
        f"  Cost: {cost['charged_fraction']['mean']*100:.2f}% (±{cost['charged_fraction']['std']*100:.2f}%) | "
        f"expert-rungs={cost['charged_expert_rungs']['mean']:.0f} "
        f"(fill={cost['fill_expert_rungs']['mean']:.0f}) | "
        f"leaf-cells={cost['charged_leaf_cells']['mean']:.0f} "
        f"(fill={cost['fill_leaf_cells']['mean']:.0f}) | "
        f"reduction={cost['encode_reduction_x']['mean']:.2f}x | "
        f"max_unit={cost['max_unit_predicted_seconds']:.1f}s",
    ]
    menu_parts = [
        f"{t}={d['mean']:+.2f}% (±{d['std']:.2f}%, max {d['max']:+.2f}%)"
        for t, d in agg["menu_regret_pct"].items()
    ]
    lines.append("  Menu regret      : " + " | ".join(menu_parts))
    for mode, by_t in agg["executable_regret_pct"].items():
        parts = [
            f"{t}={d['mean']:+.2f}% (±{d['std']:.2f}%, max {d['max']:+.2f}%)"
            for t, d in by_t.items()
        ]
        lines.append(f"  Exec {mode:12s}: " + " | ".join(parts))
    gate = report["cost_gate"]
    lines.append(f"  Cost gate        : {'PASS' if gate['passed'] else 'FAIL (' + '; '.join(gate['failures']) + ')'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity", type=Path, required=True, help="Pinned PQX sensitivity.json with routing_evidence.")
    parser.add_argument("--target", action="append", default=[],
                        help="Target schedule spec NAME=SCHEDULE_JSON:CAP_BYTES (or comma-separated per-rank caps).")
    parser.add_argument("--target-from-summary", action="append", default=[],
                        help="Target summary spec NAME=TIERED_FRONTIER_JSON.")
    parser.add_argument("--tier-rungs", type=str, default=None,
                        help="Optional comma-separated q256 tier rungs (auto-detected from schedules if omitted).")
    parser.add_argument("--anchors", type=str, required=True, help="Comma-separated Wave-0 anchor q256 rungs (e.g. 384,768).")
    parser.add_argument("--panel-certainty", type=int, default=DEFAULT_PANEL_CERTAINTY)
    parser.add_argument("--panel-random", type=int, default=DEFAULT_PANEL_RANDOM)
    parser.add_argument("--seeds", type=str, default="101,202,303,404,505")
    parser.add_argument("--price-mode", choices=(PRICE_MODE_POST_THETA, PRICE_MODE_FROZEN_RANK1, "both"),
                        default=PRICE_MODE_POST_THETA)
    parser.add_argument("--no-depth-eb", action="store_true")
    parser.add_argument("--beta", type=float, default=None, help="Override routing_prior_beta (default: from sensitivity).")
    parser.add_argument("--solver", choices=SOLVERS, default="lagrangian")
    parser.add_argument("--max-unit-seconds", type=float, default=DEFAULT_MAX_UNIT_SECONDS)
    parser.add_argument("--base-overhead-seconds", type=float, default=DEFAULT_BASE_OVERHEAD_SECONDS)
    parser.add_argument("--seconds-per-expert-rung", type=float, default=DEFAULT_SECONDS_PER_EXPERT_RUNG)
    parser.add_argument("--max-experts-per-unit", type=int, default=DEFAULT_HOST_MAX_EXPERTS)
    parser.add_argument("--preferred-expert-multiple", type=int, default=DEFAULT_PREFERRED_EXPERT_MULTIPLE)
    parser.add_argument("--allow-fill", action="store_true")
    parser.add_argument("--b2-probes", type=int, default=DEFAULT_B2_PROBES)
    parser.add_argument("--max-charged-fraction", type=float, default=None)
    parser.add_argument("--max-regret-pct", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON report path.")
    args = parser.parse_args(argv)

    explicit_rungs = _parse_int_csv(args.tier_rungs) if args.tier_rungs else None
    anchors = _parse_int_csv(args.anchors)
    seeds = _parse_int_csv(args.seeds)

    targets: list[ReplayTarget] = []
    for raw_t in args.target:
        name, sched_path, caps = _parse_target_spec(raw_t)
        sched = json.loads(sched_path.read_text(encoding="utf-8"))
        n_ranks = len(sched["fixed_resident"])
        if len(caps) == 1 and n_ranks > 1:
            caps = caps * n_ranks
        targets.append(load_replay_target(name, sched, caps, tier_rungs=explicit_rungs))
    for raw_s in args.target_from_summary:
        targets.append(_load_target_from_summary(raw_s, explicit_rungs))
    check.require(bool(targets), "must provide at least one --target or --target-from-summary")

    allow_v11_flag = any(t.allow_v11 for t in targets)
    sched_betas = {t.routing_prior_beta for t in targets if t.routing_prior_beta is not None}
    check.require(len(sched_betas) <= 1, f"target schedules disagree on routing_prior.beta: {sorted(sched_betas)}")
    resolved_beta = args.beta if args.beta is not None else (next(iter(sched_betas)) if sched_betas else None)

    tier_rungs = targets[0].tier_rungs
    sens = json.loads(args.sensitivity.read_text(encoding="utf-8"))
    oracle = MaskedReplayOracle.from_sensitivity_doc(
        sens, tier_rungs, allow_v11=allow_v11_flag, beta_override=resolved_beta,
    )
    modes = (PRICE_MODE_POST_THETA, PRICE_MODE_FROZEN_RANK1) if args.price_mode == "both" else (args.price_mode,)
    packer = PackerConfig(
        max_unit_seconds=args.max_unit_seconds,
        base_overhead_seconds=args.base_overhead_seconds,
        seconds_per_expert_rung=args.seconds_per_expert_rung,
        max_experts_per_unit=args.max_experts_per_unit,
        preferred_expert_multiple=args.preferred_expert_multiple,
        allow_fill=args.allow_fill,
    )
    report = run_masked_replay(
        oracle,
        targets,
        anchor_rungs=anchors,
        panel_certainty=args.panel_certainty,
        panel_random=args.panel_random,
        seeds=seeds,
        price_modes=modes,
        use_depth_eb=not args.no_depth_eb,
        solver=args.solver,
        packer=packer,
        b2_probes=args.b2_probes,
        max_charged_fraction=args.max_charged_fraction,
        max_regret_pct=args.max_regret_pct,
    )
    print(_format_summary_text(report))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(DIRECT_ASCII_INDENT2_LAX.text(report) + "\n", encoding="utf-8")
        print(f"Wrote report ({DIRECT_ASCII_STRICT.sha256(report)[:12]}): {args.output}")
    return 0 if report["cost_gate"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
