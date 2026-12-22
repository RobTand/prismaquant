"""Exact tiered per-expert rate allocation for one routed MoE stack.

Inputs are fit-only: the fit routing mass of each expert and its Stage 1 B2 loss at each tier rung.
The integer-slot DP spends exactly ``experts * target_q256``, so the stack's mean rate is the target.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
import math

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
    available_mask=None,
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
        check.require(bool(active_avail[:, j].any()),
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
        median[j] = float(np.median(sensitivity[active_avail[:, j], j]))
        # An expert without fit mass keeps the layer's median conditional sensitivity (zero if every active B2 is zero).
        sensitivity[(~active) & avail[:, j], j] = median[j]
    plan = (1.0 - prior_beta) * pf + prior_beta / experts
    conditional = sensitivity if tier_mode == "full" else np.where(avail, median[None, :], 0.0)
    objective = plan[:, None] * conditional
    check.require(np.isfinite(objective).all(), "planned tier objective overflows float64")
    planned_b2 = objective * scale if scale > 0 else objective
    check.require(np.isfinite(planned_b2).all(), "planned prior B2 overflows float64")
    return pf, conditional, objective, scale, planned_b2


def _planned_objective(routing_mass, b2_raw, config):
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
    )[:4]


def _exact_dp(objective, costs, slots):
    """Spend exactly ``slots``; on equal objective the lower tier index wins. Unreachable is not overflow."""
    experts = len(objective)
    dp = np.full(slots + 1, np.inf)
    dp[0] = 0.0
    reach = np.zeros(slots + 1, dtype=bool)
    reach[0] = True
    back = np.zeros((experts, slots + 1), dtype=np.int16)
    for e in range(experts):
        current, live = np.full(slots + 1, np.inf), np.zeros(slots + 1, dtype=bool)
        for k, c in enumerate(costs):
            if c > slots:
                continue
            source = reach[:slots + 1 - c]
            with np.errstate(over="ignore"):
                candidate = dp[:slots + 1 - c] + objective[e, k]
            check.require(np.isfinite(candidate[source]).all(), "tiered DP objective sum overflows float64")
            better = source & (~live[c:] | (candidate < current[c:]))
            current[c:][better] = candidate[better]
            back[e, c:][better] = k
            live[c:] |= source
        dp, reach = current, live
    check.require(reach[slots], "target is not reachable with these tier rungs")
    choice, u = [0] * experts, slots
    for e in range(experts - 1, -1, -1):
        choice[e] = int(back[e, u])
        u -= costs[choice[e]]
    check.require(u == 0, "tiered DP backtrack lost slots")
    return choice, float(dp[slots])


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


def _solve_target(prepared, target_q256, config):
    pf, sensitivity, objective, scale = prepared
    experts = len(pf)
    rungs = config.tier_rungs
    step, costs = _tier_slots(rungs)
    check.require(type(target_q256) is int and rungs[0] <= target_q256 <= rungs[-1]
             and (experts * (target_q256 - rungs[0])) % step == 0,
             f"target R{target_q256} is not an exact slot total of {rungs} over {experts} experts")
    choice, loss = _exact_dp(objective, costs, experts * (target_q256 - rungs[0]) // step)
    loss = loss * scale if scale > 0 else loss
    check.require(math.isfinite(loss), "tiered DP expected loss overflows float64")
    expert_rungs = tuple(rungs[k] for k in choice)
    check.require(sum(expert_rungs) == experts * target_q256, "tiered DP did not conserve the bit budget")
    i = bisect_left(rungs, target_q256)
    if rungs[i] == target_q256:
        reference = sensitivity[:, i]
    else:
        weight = (target_q256 - rungs[i - 1]) / (rungs[i] - rungs[i - 1])
        reference = (1 - weight) * sensitivity[:, i - 1] + weight * sensitivity[:, i]
    # The cold half: the ceil(E / 2) experts first in (fit mass, index) order. An expert tied at the cut is out.
    cold = sorted(range(experts), key=lambda e: (pf[e], e))[:math.ceil(experts / 2)]
    ratios = []
    for e in cold:
        chosen = sensitivity[e, choice[e]]
        ratios.append(chosen / reference[e] if reference[e] > 0 else 1.0 if chosen == 0 else math.inf)
    p95 = _linear_quantile(ratios, 95)
    return TieredAllocationResult(
        target_q256, expert_rungs, {q: n for q in rungs if (n := expert_rungs.count(q))}, loss, p95,
        config.max_cold_p95_mult is None or p95 <= config.max_cold_p95_mult, Fraction(sum(expert_rungs), experts))


def solve_tiered_per_expert_dp(routing_mass, b2_raw, target_q256, config=TieredDPConfig()) -> TieredAllocationResult:
    return _solve_target(_planned_objective(routing_mass, b2_raw, config), target_q256, config)


def solve_tiered_frontier(routing_mass, b2_raw, target_rungs=None, config=TieredDPConfig()) -> tuple[TieredAllocationResult, ...]:
    prepared = _planned_objective(routing_mass, b2_raw, config)
    if target_rungs is None:
        target_rungs = default_target_rungs(config.tier_rungs, len(prepared[0]))
    else:
        check.require(isinstance(target_rungs, (tuple, list)) and target_rungs
                 and all(type(t) is int for t in target_rungs)
                 and all(a < b for a, b in zip(target_rungs, target_rungs[1:])),
                 "target_rungs must be a strictly increasing nonempty integer array")
    return tuple(_solve_target(prepared, t, config) for t in target_rungs)
