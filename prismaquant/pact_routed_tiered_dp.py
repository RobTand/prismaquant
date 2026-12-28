"""Exact tiered per-expert rate allocation for one routed MoE stack, or for all stacks that share a rank budget.

Inputs are fit-only: the fit routing mass of each expert and its Stage 1 B2 loss at each tier rung.
The integer-slot DP spends exactly ``experts * target_q256``, so the mean rate is the target. One rung covers the
gate, up and down projections of an expert. A cell that the row-collapse guard refused is never a choice.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
import math
import sys

import numpy as np

from .contract_checks import Contract

DEFAULT_TIER_RUNGS = (512, 640, 768)
DEFAULT_MIN_RUNG_Q256 = 512
DEFAULT_PRIOR_BETA = 0.15
TIER_MODES = ("full", "routing_only")
DEFAULT_EPS_MASS = 1e-12
#: Default targets are multiples of 32 q256 (0.125 bpw) above the lowest tier, at most 16 per stack.
TARGET_SPACING_Q256 = 32
MAX_DEFAULT_TARGETS = 16


check = Contract(ValueError)


def _real(value):
    return type(value) in (int, float) and math.isfinite(value)


def _tier_slots(tier_rungs):
    check.require(isinstance(tier_rungs, tuple) and len(tier_rungs) >= 2
             and all(type(q) is int and q > 0 for q in tier_rungs)
             and all(a < b for a, b in zip(tier_rungs, tier_rungs[1:])),
             "tier_rungs must be at least two strictly increasing positive integers")
    step = math.gcd(*(q - tier_rungs[0] for q in tier_rungs[1:]))
    return step, tuple((q - tier_rungs[0]) // step for q in tier_rungs)


@dataclass(frozen=True)
class TieredDPConfig:
    tier_rungs: tuple[int, ...] = DEFAULT_TIER_RUNGS
    tier_mode: str = "full"
    prior_beta: float = DEFAULT_PRIOR_BETA
    min_rung_q256: int = DEFAULT_MIN_RUNG_Q256
    max_cold_p95_mult: float | None = None
    eps_mass: float = DEFAULT_EPS_MASS

    def __post_init__(self):
        _tier_slots(self.tier_rungs)
        check.require(type(self.min_rung_q256) is int and self.min_rung_q256 > 0, "min_rung_q256 must be a positive integer")
        check.require(self.tier_rungs[0] >= self.min_rung_q256,
                 f"tier rung R{self.tier_rungs[0]} is below the min_rung_q256 floor R{self.min_rung_q256}")
        check.require(self.tier_mode in TIER_MODES, f"tier_mode must be one of {TIER_MODES}")
        check.require(_real(self.prior_beta) and 0 <= self.prior_beta <= 1, "prior_beta must be a number in [0, 1]")
        check.require(self.max_cold_p95_mult is None or _real(self.max_cold_p95_mult) and self.max_cold_p95_mult >= 1,
                 "max_cold_p95_mult must be null or a number >= 1")
        check.require(_real(self.eps_mass) and self.eps_mass >= 0, "eps_mass must be a non-negative number")


@dataclass(frozen=True)
class TieredAllocationResult:
    target_q256: int
    expert_rungs: tuple[int, ...]
    tier_counts: dict[int, int]
    #: The minimized DP objective: the sum of each expert's planned loss at its chosen rung.
    expected_loss: float
    cold_p95_mult: float | None
    passed_cold_guardrail: bool
    effective_avg_q256: Fraction


def _reachable(costs, experts):
    """``reach[u]`` is True when ``experts`` choices of ``costs`` sum to exactly ``u`` slots."""
    width = experts * max(costs) + 1
    reach = np.zeros(width, dtype=bool)
    reach[0] = True
    for _ in range(experts):
        step = np.zeros_like(reach)
        for c in costs:
            step[c:] |= reach[:width - c]
        reach = step
    return reach


def default_target_rungs(tier_rungs, num_experts) -> tuple[int, ...]:
    """Interior targets that the slot grid and the tier costs reach exactly: interior tiers plus an even grid."""
    tier_rungs = tuple(tier_rungs)
    step, costs = _tier_slots(tier_rungs)
    check.require(type(num_experts) is int and num_experts >= 2, "num_experts must be an integer >= 2")
    lo, hi = tier_rungs[0], tier_rungs[-1]
    reach = _reachable(costs, num_experts)

    def exact(t):
        return (num_experts * (t - lo)) % step == 0 and reach[num_experts * (t - lo) // step]

    grain = step // math.gcd(step, num_experts)
    base = math.lcm(grain, TARGET_SPACING_Q256)
    if not any(map(exact, range(lo + base, hi, base))):
        base = grain
    interior = {t for t in tier_rungs[1:-1] if exact(t)}
    spacing = base
    while True:
        targets = sorted(interior.union(filter(exact, range(lo + spacing, hi, spacing))))
        if len(targets) <= MAX_DEFAULT_TARGETS or spacing >= hi - lo:
            break
        spacing += base
    check.require(len(targets) <= MAX_DEFAULT_TARGETS, "too many interior tier rungs for a default target menu")
    return tuple(targets)


def apply_zero_visit_prior(
    routing_mass,
    b2_raw,
    *,
    prior_beta: float = DEFAULT_PRIOR_BETA,
    eps_mass: float = DEFAULT_EPS_MASS,
    tier_mode: str = "full",
    available_mask=None, skip_unavailable=False,
):
    """Apply the ``beta``-uniform mixture + layer-median conditional sensitivity prior to a routed cohort.

    Returns ``(pf, conditional, objective, scale, planned_b2)``. ``objective`` is in units of ``scale``
    (the largest active B2) so finite B2 cannot overflow ``B2 / pf``; ``planned_b2`` restores raw B2 units
    (``objective * scale`` when ``scale > 0`` else ``objective``) so zero-visit experts receive
    ``(prior_beta / E) * median_active(b2 / pf)`` instead of ``0.0``. When ``available_mask`` (bool ``[E, R]``)
    is supplied for a mixed-menu cohort, ``pf`` and ``(1 - beta) * pf + beta / E`` always preserve the full
    layer cohort mass and expert count ``E`` while restricting each column's conditional sensitivity median to
    active experts that offer that column.
    """
    def array(values, ndim, name):
        try:
            cells = np.asarray(values, dtype=object)
            value = np.asarray(values)
        except ValueError as error:
            raise ValueError(f"{name} must be a rectangular numeric array") from error
        check.require(not any(isinstance(x, (bool, np.bool_)) for x in cells.flat), f"{name} must not hold booleans")
        check.require(value.ndim == ndim and value.size and value.dtype.kind in "iuf" and np.isfinite(value).all()
                 and (value >= 0).all(), f"{name} must hold finite non-negative numbers")
        return value.astype(np.float64)

    check.require(type(prior_beta) in (int, float) and math.isfinite(prior_beta) and 0.0 <= prior_beta <= 1.0,
                  "prior_beta must lie in [0, 1]")
    check.require(type(eps_mass) in (int, float) and math.isfinite(eps_mass) and eps_mass >= 0.0,
                  "eps_mass must be finite and non-negative")
    check.require(tier_mode in TIER_MODES, f"tier_mode must be one of {TIER_MODES}")
    mass = array(routing_mass, 1, "routing_mass")
    experts = len(mass)
    check.require(experts >= 2 and mass.max() > 0, "routing_mass needs at least two experts and a positive total")
    b2 = array(b2_raw, 2, "b2_raw")
    check.require(b2.shape[0] == experts and b2.shape[1] >= 1, "b2_raw must be experts x rates")
    if available_mask is None:
        avail = np.ones(b2.shape, dtype=bool)
    else:
        try:
            mask_cells = np.asarray(available_mask, dtype=object)
            avail = np.asarray(available_mask)
        except ValueError as error:
            raise ValueError("available_mask must be a rectangular boolean array") from error
        check.require(avail.shape == b2.shape and all(isinstance(x, (bool, np.bool_)) for x in mask_cells.flat),
                      "available_mask must be a boolean array matching b2_raw shape")
        avail = avail.astype(bool)
    mass = mass / mass.max()
    pf = mass / mass.sum()
    active = pf > eps_mass
    check.require(active.any(), "no routed expert has fit mass above eps_mass")
    active_avail = active[:, None] & avail
    for j in range(b2.shape[1]):
        check.require(bool(active_avail[:, j].any()) or skip_unavailable and not avail[:, j].any(),
                      f"no active routed expert offers column {j} above eps_mass")
    scale = float(b2[active_avail].max())
    sensitivity = np.zeros_like(b2)
    with np.errstate(over="ignore"):
        scaled_b2 = b2 / scale if scale > 0 else b2
        rows, cols = np.nonzero(active_avail)
        sensitivity[rows, cols] = scaled_b2[rows, cols] / pf[rows]
    check.require(np.isfinite(sensitivity[active_avail]).all(), "B2 / pf overflows float64")
    median = np.empty(b2.shape[1], dtype=np.float64)
    for j in range(b2.shape[1]):
        median[j] = float(np.median(sensitivity[active_avail[:, j], j])) if avail[:, j].any() else 0.
        # An expert without fit mass keeps the layer's median conditional sensitivity (zero if every active B2 is zero).
        sensitivity[(~active) & avail[:, j], j] = median[j]
    plan = (1.0 - prior_beta) * pf + prior_beta / experts
    conditional = sensitivity if tier_mode == "full" else np.where(avail, median[None, :], 0.0)
    objective = plan[:, None] * conditional
    check.require(np.isfinite(objective).all(), "planned tier objective overflows float64")
    planned_b2 = objective * scale if scale > 0 else objective
    check.require(np.isfinite(planned_b2).all(), "planned prior B2 overflows float64")
    return pf, conditional, objective, scale, planned_b2


def tier_table(cells, experts, tier_rungs, roles):
    """``(losses, available)``, both experts x rungs, from ``(expert, projections, rung, loss)`` cells. A loss of ``None`` is a
    guard escape. Each expert states each of ``roles`` once at every rung. A missing, repeated or nonfinite cell is refused. The losses
    are exact fractions."""
    seen, column = {}, {q: k for k, q in enumerate(tier_rungs)}
    losses, available = np.full((experts, len(column)), Fraction(0), dtype=object), np.ones((experts, len(column)), dtype=bool)
    for expert, projections, rung, loss in cells:
        where = f"expert {expert} {'/'.join(projections)} R{rung}"
        check.require(type(expert) is int and 0 <= expert < experts and rung in column and set(projections) <= set(roles),
                      f"{where}: unknown tier cell")
        check.require(loss is None or not isinstance(loss, bool) and math.isfinite(loss) and loss >= 0, f"{where}: nonfinite or negative loss")
        for p in projections:
            check.require((expert, p, rung) not in seen, f"{where}: duplicate tier cell")
            seen[expert, p, rung] = True
        if loss is None:
            available[expert, column[rung]] = False
        else:
            losses[expert, column[rung]] += Fraction(loss)
    missing = next(((e, p, q) for e in range(experts) for p in roles for q in column if (e, p, q) not in seen), None)
    check.require(roles and experts and missing is None, f"missing tier cell {missing}")
    stuck = np.flatnonzero(~available.any(1))
    check.require(not stuck.size, f"experts {stuck[:5].tolist()} have no admitted tier rung")
    losses[~available] = Fraction(0)
    return losses, available


def _planned_objective(routing_mass, b2_raw, config, available=None, *, skip_unavailable=False):
    """Return (pf, guard sensitivity, objective, scale). The objective is in units of ``scale``, the largest active B2,
    so a finite B2 cannot overflow ``B2 / pf``. Both "full" and "routing_only" guard with the sensitivity they plan by."""
    check.require(isinstance(config, TieredDPConfig), "config must be a TieredDPConfig")
    try:
        b2 = np.asarray(b2_raw)
    except ValueError as error:
        raise ValueError("b2_raw must be a rectangular numeric array") from error
    check.require(b2.ndim == 2 and b2.shape[1] == len(config.tier_rungs), "b2_raw must be experts x tier rungs")
    return apply_zero_visit_prior(
        routing_mass, b2_raw, prior_beta=config.prior_beta, eps_mass=config.eps_mass, tier_mode=config.tier_mode,
        available_mask=available, skip_unavailable=skip_unavailable,
    )[:4]


#: Bits of one int64 limb of an exact objective. The sum of two limbs and a carry stays below 2**63.
_LIMB_BITS = 62


def _objective_limbs_scaled(objective):
    """``(exact fractions, scale, unit, int64 limbs [experts, rungs, n])``, low limb first. All cells share one integer
    scale, and ``n`` limbs hold the largest possible sum over the experts, so no addition or comparison rounds or overflows."""
    exact = [[Fraction(v) for v in row] for row in objective]
    scale = math.lcm(*{v.denominator for row in exact for v in row})
    whole = [[v.numerator * (scale // v.denominator) for v in row] for row in exact]
    unit = math.gcd(*(v for row in whole for v in row)) or 1
    n = (len(whole) * max(map(max, whole)) // unit).bit_length() // _LIMB_BITS + 1
    mask = (1 << _LIMB_BITS) - 1
    return exact, scale, unit, np.array([[[v // unit >> _LIMB_BITS * i & mask for i in range(n)] for v in row] for row in whole], dtype=np.int64)


def _objective_limbs(objective):
    exact, _, _, limbs = _objective_limbs_scaled(objective)
    return exact, limbs


def _exact_dp_table(objective, costs, slots, available=None):
    """Run one exact multi-limb forward DP pass up to ``slots``. On equal objective the lower tier index wins."""
    exact, scale, unit, limbs = _objective_limbs_scaled(objective)
    experts, n = len(limbs), limbs.shape[2]
    dp = np.zeros((n, slots + 1), dtype=np.int64)
    reach = np.zeros(slots + 1, dtype=bool)
    reach[0] = True
    back = np.zeros((experts, slots + 1), dtype=np.min_scalar_type(len(costs) - 1))
    for e in range(experts):
        current, live = np.zeros_like(dp), np.zeros(slots + 1, dtype=bool)
        top = min(slots, (e + 1) * max(costs))  # No earlier expert reaches a higher slot.
        for k, c in enumerate(costs):
            if c > top or available is not None and not available[e, k]:
                continue
            here, source = slice(c, top + 1), reach[:top + 1 - c]
            candidate, held = dp[:, :top + 1 - c] + limbs[e, k][:, None], current[:, here]
            for i in range(n - 1):
                candidate[i + 1] += candidate[i] >> _LIMB_BITS
                candidate[i] &= (1 << _LIMB_BITS) - 1
            less = candidate[0] < held[0]
            for i in range(1, n):
                less = (candidate[i] < held[i]) | (candidate[i] == held[i]) & less
            better = source & (~live[here] | less)
            np.copyto(held, candidate, where=better)
            back[e, here][better] = k
            live[here] |= source
        dp, reach = current, live
    return exact, scale, unit, dp, reach, back


def _backtrack_dp(back, exact, costs, total):
    choice, u = [0] * len(exact), total
    for e in range(len(exact) - 1, -1, -1):
        choice[e] = int(back[e, u])
        u -= costs[choice[e]]
    check.require(u == 0, "tiered DP backtrack lost slots")
    return choice, sum(exact[e][k] for e, k in enumerate(choice))


def _limbs_fraction(col, unit, scale):
    val = 0
    for i in range(len(col) - 1, -1, -1):
        val = (val << _LIMB_BITS) + int(col[i])
    return Fraction(val * unit, scale)


def _exact_dp(objective, costs, totals, available=None, *, skip_unreachable=False):
    """``[(choice, exact loss)]`` that spends exactly each slot count of ``totals``, from one forward table. On equal objective the
    lower tier index wins. The comparison is exact. A choice outside ``available`` does not exist."""
    exact, _, _, _, reach, back = _exact_dp_table(objective, costs, max(totals), available)
    out = []
    for total in totals:
        if skip_unreachable and not reach[total]:
            out.append(None)
            continue
        check.require(reach[total], "target is not reachable with these tier rungs")
        out.append(_backtrack_dp(back, exact, costs, total))
    return out


def _target_slots(experts, target_q256, rungs):
    step, costs = _tier_slots(rungs)
    check.require(type(target_q256) is int and rungs[0] <= target_q256 <= rungs[-1]
             and (experts * (target_q256 - rungs[0])) % step == 0,
             f"target R{target_q256} is not an exact slot total of {rungs} over {experts} experts")
    return experts * (target_q256 - rungs[0]) // step, costs


class OwnerTierTables:
    """Reusable exact per-owner routed DP tables supporting both Pareto curve extraction and exact backtracking."""

    def __init__(self, owners, rungs, costs, tables):
        self._owners = owners
        self._rungs = rungs
        self._costs = costs
        self._tables = tables

    def curve(self, owner, u_hi, u_floor=-1):
        """Exact Pareto-undominated ``((u, exact_loss), ...)`` up to ``u_hi``, collapsing ``u <= u_floor`` to its optimum."""
        _, _, scale, unit, dp, reach, _ = self._tables[owner]
        check.require(type(u_hi) is int and 0 <= u_hi < len(reach), f"owner {owner}: u_hi {u_hi} out of DP range")
        out, best_floor, best_loss = [], None, None
        for u in range(u_hi + 1):
            if not reach[u]:
                continue
            loss_f = _limbs_fraction(dp[:, u], unit, scale)
            if u <= u_floor:
                if best_floor is None or loss_f < best_floor[1]:
                    best_floor = (u, loss_f)
            else:
                if best_floor is not None and not out:
                    out.append(best_floor)
                    best_loss = best_floor[1]
                if best_loss is None or loss_f < best_loss:
                    best_loss = loss_f
                    out.append((u, loss_f))
        if best_floor is not None and not out:
            out.append(best_floor)
        return tuple(out)

    def backtrack(self, chosen_u):
        """Reconstruct ``(rung_per_expert, exact_total_loss)`` for one slot total per owner."""
        picks, total = [0] * len(self._owners), Fraction(0)
        for owner, (rows, exact, scale, unit, dp, reach, back) in self._tables.items():
            u = chosen_u[owner]
            check.require(type(u) is int and 0 <= u < len(reach) and reach[u], f"owner {owner}: slot {u} is unreachable")
            choice, loss = _backtrack_dp(back, exact, self._costs, u)
            check.require(loss == _limbs_fraction(dp[:, u], unit, scale), f"owner {owner}: DP loss mismatch at slot {u}")
            total += loss
            for e, k in zip(rows, choice):
                picks[e] = self._rungs[k]
        return tuple(picks), total


def build_owner_tier_tables(losses, available, owners, max_slots_by_owner, config) -> OwnerTierTables:
    """Compute one exact DP table per owner up to ``max_slots_by_owner[owner]`` for joint dense+routed solves."""
    check.require(len(losses) == len(available) == len(owners), "owner tier tables need one owner per expert")
    rungs = config.tier_rungs
    _, costs = _tier_slots(rungs)
    tables = {}
    for owner in sorted(set(owners)):
        rows = [e for e, o in enumerate(owners) if o == owner]
        u_hi = max_slots_by_owner[owner]
        check.require(type(u_hi) is int and u_hi >= 0, f"owner {owner}: max_slots must be a non-negative integer")
        exact, scale, unit, dp, reach, back = _exact_dp_table(losses[rows], costs, u_hi, available[rows])
        tables[owner] = (rows, exact, scale, unit, dp, reach, back)
    return OwnerTierTables(owners, rungs, costs, tables)


def solve_owner_tiers(losses, available, owners, target_rungs, config):
    """``[(rung of each expert, loss)]`` for each target, over experts of many stacks. The experts of one owner share one budget and
    have the target as their mean rate, so each rank holds the same planned share. ``losses`` are final planned prices. Each loss is exact."""
    check.require(len(losses) == len(available) == len(owners) and target_rungs, "owner tiers need one owner for each expert and a target")
    rungs, picks, totals = config.tier_rungs, [[0] * len(owners) for _ in target_rungs], [Fraction(0)] * len(target_rungs)
    for owner in sorted(set(owners)):
        rows = [e for e, o in enumerate(owners) if o == owner]
        slots = [_target_slots(len(rows), t, rungs) for t in target_rungs]
        for i, (choice, loss) in enumerate(_exact_dp(losses[rows], slots[0][1], [n for n, _ in slots], available[rows])):
            totals[i] += loss
            for e, k in zip(rows, choice):
                picks[i][e] = rungs[k]
    return [(tuple(p), loss) for p, loss in zip(picks, totals)]


def _linear_quantile(values, q):
    """Linear interpolation between order statistics; an infinite upper neighbor stays infinite."""
    values = sorted(values)
    position = (len(values) - 1) * q / 100
    lo = math.floor(position)
    hi = min(lo + 1, len(values) - 1)
    fraction = position - lo
    if fraction == 0 or values[lo] == values[hi]:
        return float(values[lo])
    return float(values[lo] + fraction * (values[hi] - values[lo]))


def _solve_targets(prepared, targets, config, available=None, *, skip_unreachable=False):
    slots = [_target_slots(len(prepared[0]), t, config.tier_rungs) for t in targets]
    results = _exact_dp(prepared[2], slots[0][1], [n for n, _ in slots], available, skip_unreachable=skip_unreachable)
    return tuple(filter(None, (_tier_result(prepared, t, config, available, *found, skip_unreachable=skip_unreachable)
                               for t, found in zip(targets, results, strict=True) if found is not None)))


def _tier_result(prepared, target_q256, config, available, choice, loss, *, skip_unreachable=False):
    pf, sensitivity, _, scale = prepared
    experts, rungs = len(pf), config.tier_rungs
    loss = loss * Fraction(scale) if scale > 0 else loss
    check.require(loss <= sys.float_info.max, "tiered DP expected loss overflows float64")
    expert_rungs = tuple(rungs[k] for k in choice)
    check.require(sum(expert_rungs) == experts * target_q256, "tiered DP did not conserve the bit budget")
    i = bisect_left(rungs, target_q256)
    around = (i,) if rungs[i] == target_q256 else (i - 1, i)
    if len(around) == 1:
        reference = sensitivity[:, i]
    else:
        weight = (target_q256 - rungs[i - 1]) / (rungs[i] - rungs[i - 1])
        reference = (1 - weight) * sensitivity[:, i - 1] + weight * sensitivity[:, i]
    # The cold half: the ceil(E / 2) experts first in (fit mass, index) order. An expert tied at the cut is out.
    cold = sorted(range(experts), key=lambda e: (pf[e], e))[:math.ceil(experts / 2)]
    # An expert with an escaped reference cell has no reference, so a capped solve refuses it.
    known = [e for e in cold if available is None or available[e, list(around)].all()]
    if config.max_cold_p95_mult is not None and len(known) != len(cold):
        if skip_unreachable:
            return None
        raise ValueError("max_cold_p95_mult needs the reference cells of the cold half")
    ratios = []
    for e in known:
        chosen = sensitivity[e, choice[e]]
        ratios.append(chosen / reference[e] if reference[e] > 0 else 1.0 if chosen == 0 else math.inf)
    p95 = _linear_quantile(ratios, 95) if ratios else None
    return TieredAllocationResult(
        target_q256, expert_rungs, {q: n for q in rungs if (n := expert_rungs.count(q))}, float(loss), p95,
        config.max_cold_p95_mult is None or p95 <= config.max_cold_p95_mult, Fraction(sum(expert_rungs), experts))


def solve_tiered_per_expert_dp(routing_mass, b2_raw, target_q256, config=TieredDPConfig(), available=None) -> TieredAllocationResult:
    return _solve_targets(_planned_objective(routing_mass, b2_raw, config, available), (target_q256,), config, available)[0]


def solve_tiered_frontier(routing_mass, b2_raw, target_rungs=None, config=TieredDPConfig(), available=None,
                          *, skip_unreachable=False) -> tuple[TieredAllocationResult, ...]:
    masked = skip_unreachable and available is not None
    if masked:
        # A rung without an active expert cannot supply the zero-visit prior.
        mass = np.asarray(routing_mass)
        mask = np.asarray(available)
        available = mask & mask[mass > config.eps_mass * mass.sum()].any(0)
        if not available.any(1).all():
            return ()
    prepared = _planned_objective(routing_mass, b2_raw, config, available, skip_unavailable=masked)
    if target_rungs is None:
        check.require(available is None, "a menu with escaped cells needs explicit target_rungs")
        target_rungs = default_target_rungs(config.tier_rungs, len(prepared[0]))
    else:
        check.require(isinstance(target_rungs, (tuple, list)) and target_rungs
                 and all(type(t) is int for t in target_rungs)
                 and all(a < b for a, b in zip(target_rungs, target_rungs[1:])),
                 "target_rungs must be a strictly increasing nonempty integer array")
    return _solve_targets(prepared, target_rungs, config, available, skip_unreachable=masked) if target_rungs else ()
