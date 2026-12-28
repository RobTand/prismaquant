"""Exact tiered per-expert rate allocation for routed MoE stacks sharing a rank budget.

The integer-slot DP spends exactly ``experts * target_q256`` per owner (or builds the full exact slot table
for joint dense+routed optimization). One rung covers the gate, up and down projections of an expert. A cell
that the row-collapse guard refused is never a choice.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np

from .contract_checks import Contract

DEFAULT_TIER_RUNGS = (512, 640, 768)
DEFAULT_MIN_RUNG_Q256 = 512
DEFAULT_ROUTING_PRIOR_BETA = 0.15
ROUTING_PRIOR_SCHEMA = "prismaquant.pqx_routing_prior.v1"
ROUTING_PRIOR_SOURCE = "buhlmann_straub_pooled"
ROUTING_EVIDENCE_SCHEMA = "prismaquant.pqx_routing_evidence.v1"
ROUTING_EVIDENCE_KIND = "contributing_row_probe"


check = Contract(ValueError)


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
    min_rung_q256: int = DEFAULT_MIN_RUNG_Q256

    def __post_init__(self):
        _tier_slots(self.tier_rungs)
        check.require(type(self.min_rung_q256) is int and self.min_rung_q256 > 0, "min_rung_q256 must be a positive integer")
        check.require(self.tier_rungs[0] >= self.min_rung_q256,
                 f"tier rung R{self.tier_rungs[0]} is below the min_rung_q256 floor R{self.min_rung_q256}")


@dataclass(frozen=True)
class BuhlmannStraubMoments:
    """Closed-form Bühlmann–Straub Empirical-Bayes moments derived from multi-span stack evidence."""
    experts: int
    active_experts: int
    zero_exposure_experts: int
    spans: int
    df_w: int
    total_exposure: float
    mode: str
    k: float | None
    w: float
    t: float


def _numeric_array(values, ndim, name, *, strictly_positive=False):
    try:
        cells = np.asarray(values, dtype=object)
        value = np.asarray(values)
    except ValueError as error:
        raise ValueError(f"{name} must be a rectangular numeric array") from error
    check.require(not any(isinstance(x, (bool, np.bool_)) for x in cells.flat), f"{name} must not hold booleans")
    check.require(value.ndim == ndim and value.size and value.dtype.kind in "iuf" and np.isfinite(value).all()
                  and ((value > 0).all() if strictly_positive else (value >= 0).all()),
                  f"{name} must hold finite {'positive' if strictly_positive else 'non-negative'} numbers")
    return value.astype(np.float64)


def _exact_buhlmann_straub_moments(
    span_exposure, span_b2, span_weights, exposure_divisor: int,
    experts: int, e_act: int, n_spans: int, df_w: int,
) -> BuhlmannStraubMoments:
    """Exact rational Bühlmann–Straub boundary evaluator (zero roundoff on constant-rate or near-cancellation stacks)."""
    w_f = [Fraction(x) for x in span_weights]
    total_w_f = sum(w_f)
    v_f = [[Fraction(span_exposure[r][e]) / exposure_divisor for e in range(experts)] for r in range(n_spans)]
    b_f = [[(w_f[r] / total_w_f) * Fraction(span_b2[r][e]) for e in range(experts)] for r in range(n_spans)]
    v_e_f = [sum(v_f[r][e] for r in range(n_spans)) for e in range(experts)]
    b_e_f = [sum(b_f[r][e] for r in range(n_spans)) for e in range(experts)]
    total_v_f = sum(v_e_f)
    total_b_f = sum(b_e_f)
    m_f = total_b_f / total_v_f
    s_e_f = [b_e_f[e] / v_e_f[e] if v_e_f[e] > 0 else Fraction(0) for e in range(experts)]

    ss_w_f = Fraction(0)
    for r in range(n_spans):
        for e in range(experts):
            if v_f[r][e] > 0:
                diff = b_f[r][e] / v_f[r][e] - s_e_f[e]
                ss_w_f += v_f[r][e] * diff * diff
    within_f = ss_w_f / df_w
    q_b_f = sum((v_e_f[e] * (s_e_f[e] - m_f) ** 2 for e in range(experts) if v_e_f[e] > 0), Fraction(0))
    c_f = total_v_f - sum((ve * ve for ve in v_e_f), Fraction(0)) / total_v_f
    between_f = (q_b_f - (e_act - 1) * within_f) / c_f

    try:
        total_v = float(total_v_f)
        w_raw = float(within_f)
        t_raw = float(between_f)
    except OverflowError as error:
        raise ValueError("Bühlmann-Straub variance overflows float64") from error
    check.require(math.isfinite(total_v) and math.isfinite(w_raw) and math.isfinite(t_raw),
                  "Bühlmann-Straub variance overflows float64")

    if between_f <= 0:
        mode, k = "full_pool", None
    else:
        try:
            k_val = float(within_f / between_f)
        except OverflowError:
            k_val = math.inf
        if math.isfinite(k_val) and k_val >= 0.0:
            mode, k = "eb", k_val
        else:
            mode, k = "full_pool", None

    return BuhlmannStraubMoments(
        experts=experts, active_experts=e_act, zero_exposure_experts=experts - e_act,
        spans=n_spans, df_w=df_w, total_exposure=total_v, mode=mode, k=k, w=w_raw, t=t_raw,
    )


def buhlmann_straub_stack_moments(
    span_exposure, span_b2, span_weights, *, exposure_divisor: int = 1,
) -> BuhlmannStraubMoments:
    """Closed-form Bühlmann–Straub Empirical-Bayes shrinkage constant ``k = w / t`` for one routed MoE stack.

    Applies span weights ``W_r / sum(W)`` once to ``span_b2`` while keeping ``span_exposure`` unweighted so the
    weighted span sum equals the pooled stack B2 and ``k`` lives in exposure units. When ``t <= 0`` or ``w / t``
    overflows, returns ``mode="full_pool", k=None``. Near zero-variance or sign-flip boundaries, resolves exact
    rational moments via ``Fraction`` so floating-point roundoff cannot fabricate ``k = 0``.
    """
    check.require(type(exposure_divisor) is int and exposure_divisor >= 1, "exposure_divisor must be a positive integer")
    raw_v = _numeric_array(span_exposure, 2, "span_exposure")
    v = raw_v / float(exposure_divisor) if exposure_divisor != 1 else raw_v
    raw_b2 = _numeric_array(span_b2, 2, "span_b2")
    weights = _numeric_array(span_weights, 1, "span_weights", strictly_positive=True)
    n_spans, experts = v.shape
    check.require(raw_b2.shape == v.shape and weights.shape == (n_spans,),
                  "span_exposure, span_b2 and span_weights shapes disagree")
    check.require(n_spans >= 2, f"Bühlmann-Straub requires at least 2 spans (got {n_spans})")
    check.require(experts >= 2, f"Bühlmann-Straub requires at least 2 experts (got {experts})")
    check.require(not np.any((v == 0.0) & (raw_b2 > 0.0)), "zero-exposure span cell has nonzero B2")

    total_w = float(weights.sum())
    b = (weights[:, None] / total_w) * raw_b2
    v_e = v.sum(axis=0)
    total_v = float(v_e.sum())
    pos = v > 0.0
    act = v_e > 0.0
    e_act = int(act.sum())
    df_w = int(pos.sum()) - e_act
    check.require(math.isfinite(total_v) and total_v > 0.0 and e_act >= 2,
                  f"Bühlmann-Straub requires at least 2 active experts (got {e_act})")
    check.require(df_w > 0, f"Bühlmann-Straub requires positive within-expert degrees of freedom (got {df_w})")

    v_scale = float(v[pos].max())
    v_n = v / v_scale
    v_e_n = v_n.sum(axis=0)
    total_v_n = float(v_e_n.sum())

    # Exact cancellation-free form of N - sum(v_e^2) / N on normalized exposures to avoid v^2 overflow.
    top = int(np.argmax(v_e_n))
    other = np.delete(v_e_n, top)
    rest = float(other.sum())
    c_denom_n = float((2.0 * float(v_e_n[top]) * rest + float(np.sum(other * (rest - other)))) / total_v_n)
    check.require(math.isfinite(c_denom_n) and c_denom_n > 0.0, "between-expert exposure denominator must be positive")

    b_max = float(b[pos].max())
    if b_max == 0.0:
        return BuhlmannStraubMoments(
            experts=experts, active_experts=e_act, zero_exposure_experts=experts - e_act,
            spans=n_spans, df_w=df_w, total_exposure=total_v, mode="full_pool", k=None, w=0.0, t=0.0,
        )

    b_n = b / b_max

    s_n = np.zeros_like(b_n)
    with np.errstate(over="ignore"):
        s_n[pos] = b_n[pos] / v_n[pos]
    s_n_max = float(s_n[pos].max())
    check.require(math.isfinite(s_n_max) and s_n_max > 0.0, "normalized span sensitivity overflows float64")

    s_hat = s_n / s_n_max
    b_e_n = b_n.sum(axis=0)
    total_b_n = float(b_e_n.sum())
    s_e_hat = np.zeros(experts, dtype=np.float64)
    s_e_hat[act] = (b_e_n[act] / v_e_n[act]) / s_n_max
    m_hat = (total_b_n / total_v_n) / s_n_max

    diff_w = np.where(pos, s_hat - s_e_hat[None, :], 0.0)
    w_hat = float(np.sum(v_n * diff_w * diff_w)) / df_w
    q_b_hat = 0.0 if float(s_e_hat[act].min()) == float(s_e_hat[act].max()) else float(
        np.sum(v_e_n[act] * (s_e_hat[act] - m_hat) ** 2)
    )
    t_hat = (q_b_hat - (e_act - 1) * w_hat) / c_denom_n

    scale_q = max(q_b_hat, (e_act - 1) * w_hat, float(np.sum(v_e_n[act] * s_e_hat[act] ** 2)))
    if w_hat <= 1e-12 * scale_q or q_b_hat <= 1e-12 * scale_q or abs(t_hat * c_denom_n) <= 1e-10 * scale_q:
        return _exact_buhlmann_straub_moments(
            raw_v.tolist() if isinstance(span_exposure, np.ndarray) else span_exposure,
            raw_b2.tolist() if isinstance(span_b2, np.ndarray) else span_b2,
            weights.tolist() if isinstance(span_weights, np.ndarray) else span_weights,
            exposure_divisor, experts, e_act, n_spans, df_w,
        )

    with np.errstate(over="ignore", under="ignore"):
        s_scale = (b_max / v_scale) * s_n_max
        w_raw = float((w_hat * s_scale) * (v_scale * s_scale))
        t_raw = float((t_hat * s_scale) * s_scale)
    check.require(math.isfinite(w_raw) and math.isfinite(t_raw), "Bühlmann-Straub variance overflows float64")

    if t_hat <= 0.0:
        mode, k = "full_pool", None
    else:
        with np.errstate(over="ignore"):
            k_val = float(v_scale * (w_hat / t_hat))
        if math.isfinite(k_val) and k_val >= 0.0:
            mode, k = "eb", k_val
        else:
            mode, k = "full_pool", None

    return BuhlmannStraubMoments(
        experts=experts, active_experts=e_act, zero_exposure_experts=experts - e_act,
        spans=n_spans, df_w=df_w, total_exposure=total_v, mode=mode, k=k, w=w_raw, t=t_raw,
    )


def apply_buhlmann_straub_prior(
    exposure,
    b2_raw,
    *,
    k: float | None,
    beta: float = DEFAULT_ROUTING_PRIOR_BETA,
    available_mask=None,
):
    """Apply Bühlmann–Straub Empirical-Bayes shrinkage in both terms of the ``beta``-uniform mixture to one cohort.

    For each expert ``e`` with exposure ``v[e]`` (total ``N = sum(v)`` across all ``E`` experts) and format ``j``
    offered by active experts ``A_j = {e : v[e] > 0 and avail[e, j]}``:

        s_pool[j]    = sum_{e in A_j} B[e, j] / sum_{e in A_j} v[e]
        s_eb[e, j]   = s_pool[j]                                   if k is None or (k == 0 and v[e] == 0)
                     = (B[e, j] + k * s_pool[j]) / (v[e] + k)      otherwise
        planned[e,j] = ((1 - beta) * v[e] + beta * N / E) * s_eb[e, j]

    Returns ``(pf, s_pool, s_eb, planned_b2)``. Preserves full-cohort ``N`` and ``E`` across mixed menus while
    pooling each format strictly over active experts that offer it.
    """
    check.require(type(beta) in (int, float) and math.isfinite(beta) and 0.0 <= beta <= 1.0,
                  "routing_prior_beta must lie in [0, 1]")
    check.require(k is None or (type(k) in (int, float) and math.isfinite(k) and k >= 0.0),
                  "Bühlmann-Straub k must be None or a finite non-negative number")
    v = _numeric_array(exposure, 1, "exposure")
    experts = len(v)
    total_v = float(v.sum())
    check.require(experts >= 2 and total_v > 0.0, "exposure needs at least two experts and a positive total")
    b2 = _numeric_array(b2_raw, 2, "b2_raw")
    check.require(b2.shape[0] == experts and b2.shape[1] >= 1, "b2_raw must be experts x formats")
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

    active = v > 0.0
    check.require(not np.any((~active)[:, None] & avail & (b2 > 0.0)), "zero-exposure routed expert has nonzero B2")
    pf = v / total_v
    plan_exposure = (1.0 - beta) * v + beta * (total_v / experts)
    s_pool = np.zeros(b2.shape[1], dtype=np.float64)
    s_eb = np.zeros_like(b2)
    planned = np.zeros_like(b2)

    for j in range(b2.shape[1]):
        avail_j = avail[:, j]
        active_j = active & avail_j
        unseen_j = (~active) & avail_j
        check.require(bool(active_j.any()), f"no active routed expert offers format column {j}")
        v_offer = float(v[active_j].sum())
        sp = float(b2[active_j, j].sum()) / v_offer
        check.require(math.isfinite(sp), f"pooled sensitivity overflows float64 at column {j}")
        s_pool[j] = sp
        if sp == 0.0:
            check.require(not bool(unseen_j.any()),
                          f"cannot derive nonzero routing prior at column {j} when all active siblings have zero B2")
            continue
        if k is None:
            s_eb[avail_j, j] = sp
        else:
            s_eb[active_j, j] = (b2[active_j, j] + k * sp) / (v[active_j] + k)
            s_eb[unseen_j, j] = sp
        planned[avail_j, j] = plan_exposure[avail_j] * s_eb[avail_j, j]

    check.require(np.isfinite(s_eb).all() and np.isfinite(planned).all(), "planned routing prior B2 overflows float64")
    return pf, s_pool, s_eb, planned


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
