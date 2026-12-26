"""Joint-loss search for PACT. The additive solver still owns discrete selection.

Original PrismaQuant implementation of Helcig & Alistarh (2026), Riemannian
Constrained Optimization, arXiv:2605.00649 (IST-DASLab/RCO, Apache-2.0).
"""
from __future__ import annotations

import heapq
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from fractions import Fraction
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor
from torch.nn import functional as F

from . import pact_exact_v2 as pact
from .contract_checks import Contract, exact_json_equals
from .kl_fisher import forward_kl_per_token

_check = Contract(ValueError, prefix="RCO refused: ")
require = _check.require


def number(x, name, *, positive=False):
    require(type(x) in (int, float) and math.isfinite(x) and (x > 0 if positive else x >= 0),
            f"invalid {name}")
    return x


def _candidate_mask(alpha, valid):
    require(isinstance(alpha, Tensor) and alpha.ndim == 2 and min(alpha.shape) > 0
            and alpha.is_floating_point(), "expected floating logits [N,K]")
    if valid is None:
        return torch.ones_like(alpha, dtype=torch.bool)
    require(isinstance(valid, Tensor) and valid.dtype == torch.bool and valid.shape == alpha.shape
            and valid.any(1).all(), "invalid mask or empty group")
    return valid.to(alpha.device)


def _centered_logits(alpha, valid):
    a = alpha.double().masked_fill(~valid, -torch.inf)
    peak = a.amax(1, keepdim=True)
    require(torch.isfinite(peak).all(), "non-finite logits or empty support")
    return a - peak


def _column(value, like, name, *, broadcast=False):
    if isinstance(value, Tensor):
        require(value.dtype != torch.bool and not value.is_complex() and value.shape == like.shape,
                f"invalid {name} vector")
        result = value.to(like)
    else:
        require(type(value) in (float, int) and (broadcast or like.numel() == 1), f"invalid {name}")
        result = torch.full_like(like, value)
    require(torch.isfinite(result).all(), f"non-finite {name}")
    return result


def _prices(costs, valid):
    require(isinstance(costs, Tensor) and costs.ndim in (2, 3) and costs.shape[:2] == valid.shape
            and costs.numel() > 0 and costs.dtype != torch.bool and not costs.is_complex(), "invalid costs")
    c = costs.to(device=valid.device).reshape(*valid.shape, -1)
    c = c.masked_fill(~valid[..., None], 0)
    require(torch.isfinite(c).all(), "non-finite cost")
    return c


class _Surface:
    """Keep the scaled prices on the logit device across Adam steps."""

    def __init__(self, alpha, costs, valid):
        self.valid = _candidate_mask(alpha, valid)
        c = _prices(costs, self.valid).double()
        self.scalar = costs.ndim == 2
        mask = self.valid[..., None]
        low = c.masked_fill(~mask, torch.inf).amin(1)
        shift = torch.where(mask, c - low[:, None], 0.)
        ranges = shift.amax(1)
        self.base = low.sum(0)
        self.span = ranges.sum(0)
        self.scale = ranges.amax(0).clamp_min(1e-30)
        self.c = shift / self.scale
        require(torch.isfinite(self.base).all() and torch.isfinite(self.span).all(), "cost range overflow")

    def output(self, v):
        return v.squeeze(-1) if self.scalar else v

    def normal(self, p):
        return p * (self.c - (p * self.c).sum(1, keepdim=True))

    def project(self, alpha, vector, rcond):
        number(rcond, "rcond")
        require(vector is not None, "missing logit gradient")
        a = _centered_logits(alpha, self.valid)
        active = a.isfinite()
        active &= active.sum(1, keepdim=True) > 1
        g = vector.double().masked_fill(~active, 0.).flatten()
        require(g.isfinite().all(), "non-finite gradient")
        normals = self.normal(a.softmax(1)[..., None]).flatten(0, 1)
        if normals.shape[1] == 1:
            length = normals.norm()
            u = normals / length if length > 0 and rcond < 1 else normals[:, :0]
        else:
            u, s, _ = torch.linalg.svd(normals, full_matrices=False)
            u = u[:, s > rcond * s[0]]
        removed = u @ (u.T @ g)
        projected = (g - removed).view_as(alpha).masked_fill_(~active, 0.)
        vector.copy_(projected)
        return ProjectionStats(g.norm().item(), projected.norm().item(), u.shape[1], removed.norm().item())

    def retract(self, alpha, target, atol, rtol, max_iter):
        _check.integer(max_iter, where="max_iter", minimum=1)
        a = _centered_logits(alpha, self.valid)
        b = _column(target, self.base, "target")
        abs_tol = _column(atol, b, "atol", broadcast=True)
        rel_tol = _column(rtol, b, "rtol", broadcast=True)
        tol = abs_tol + rel_tol * torch.maximum(b.abs(), self.span)
        require((abs_tol >= 0).all() and (rel_tol >= 0).all() and tol.isfinite().all(), "invalid tolerance")
        slack = b - self.base
        require(((slack >= -tol) & (slack <= self.span + tol)).all(), "infeasible target")
        goal = slack.clamp(min=torch.zeros_like(b), max=self.span) / self.scale
        t = torch.zeros_like(b)
        if b.numel() == 1 and self.span > 0 and (slack <= 0 or slack >= self.span):
            c = self.c[..., 0]
            edge = c.amax(1, keepdim=True) if slack > 0 else 0.
            z = a.masked_fill(c != edge, -torch.inf)
            iters = 0
        elif b.numel() == 1:
            z, t, iters = _bisect(a, self.c[..., 0], goal, tol / self.scale, max_iter)
        else:
            z, t, iters = _newton(a, self.c, goal, tol / self.scale, max_iter)
        z = _centered_logits(z, self.valid).to(alpha.dtype)
        cost = self.base + (z.double().softmax(1)[..., None] * self.c).sum((0, 1)) * self.scale
        residual = cost - b
        require((residual.abs() <= tol).all(), "retraction exceeds budget tolerance")
        alpha.copy_(z)
        return RetractionResult(self.output(cost), iters, self.output(t), self.output(residual))


def _bisect(a, c, goal, tol, limit):
    def gap(z):
        return (z.softmax(1) * c).sum() - goal

    if gap(a).abs() <= tol:
        return a, torch.zeros_like(goal), 0
    lo, hi = -1., 1.
    for _ in range(120):
        if gap(a + lo * c) > 0:
            lo *= 2
        elif gap(a + hi * c) < 0:
            hi *= 2
        else:
            break
    else:
        _check.fail("cannot bracket target on the logit support")
    for i in range(1, limit + 1):
        mid = (lo + hi) / 2
        z = a + mid * c
        diff = gap(z)
        if diff.abs() <= tol or hi - lo <= 2e-15 * max(1., abs(mid)):
            return z, torch.full_like(goal, mid), i
        if diff > 0:
            hi = mid
        else:
            lo = mid
    _check.fail("bisection iteration limit")


def _newton(a, c, goal, tol, limit):
    t = torch.zeros_like(goal)
    eye = torch.eye(t.numel(), device=t.device, dtype=t.dtype)
    damping = 1e-10
    z = a
    for i in range(limit + 1):
        p = z.softmax(1)[..., None]
        means = (p * c).sum(1, keepdim=True)
        g = means.sum((0, 1)) - goal
        if (g.abs() <= tol).all():
            return z, t, i
        if i == limit:
            break
        delta = c - means
        h = delta.flatten(0, 1).T @ (p * delta).flatten(0, 1)
        phi = z.logsumexp(1).sum() - t @ goal
        # A singular covariance can describe redundant caps or a saturated row.
        for _ in range(12):
            factor, info = torch.linalg.cholesky_ex(h + damping * eye)
            if not info:
                step = torch.cholesky_solve(-g[:, None], factor).flatten()
                for _ in range(32):
                    trial = t + step
                    candidate = a + c @ trial
                    value = candidate.logsumexp(1).sum() - trial @ goal
                    if value <= phi + 1e-4 * (g @ step) + 8 * torch.finfo(t.dtype).eps * (1 + phi.abs()):
                        require(trial.abs().max() < 1e12, "infeasible constraints or divergent dual")
                        t, z = trial, candidate
                        damping = max(damping * .25, 1e-15)
                        break
                    step *= .5
                else:
                    damping *= 10
                    continue
                break
            damping *= 10
        else:
            _check.fail("dual line search stalled")
    _check.fail("infeasible constraints or Newton iteration limit")


@dataclass(frozen=True)
class ProjectionStats:
    raw_norm: float
    proj_norm: float
    rank: int
    removed_norm: float


@dataclass(frozen=True)
class RetractionResult:
    cost: Tensor
    iters: int
    dual_t: Tensor
    residual: Tensor


@dataclass(frozen=True)
class RCOStepStats:
    grad_raw_norm: float
    grad_proj_norm: float
    retraction_iters: int
    expected_cost: Tensor
    retraction_residual: Tensor
    kl: float | None = None


def budget_normal(alpha, costs, *, valid=None):
    surface = _Surface(alpha, costs, valid)
    p = _centered_logits(alpha, surface.valid).softmax(1)[..., None]
    return surface.output(surface.normal(p) * surface.scale)


def expected_cost(alpha, costs, *, valid=None):
    valid = _candidate_mask(alpha, valid)
    p = _centered_logits(alpha, valid).softmax(1)[..., None]
    cost = (p * _prices(costs, valid)).sum((0, 1))
    return cost[0] if costs.ndim == 2 else cost


@torch.no_grad()
def project_gradient(alpha, costs, *, valid=None, rcond=1e-12):
    return _Surface(alpha, costs, valid).project(alpha, alpha.grad, rcond)


@torch.no_grad()
def retraction(alpha, costs, target, *, valid=None, atol=1e-9, rtol=1e-9, max_iter=128):
    return _Surface(alpha, costs, valid).retract(alpha, target, atol, rtol, max_iter)


@torch.no_grad()
def vector_transport(optimizer, alpha, costs, *, valid=None, rcond=1e-12):
    moment = optimizer.state.get(alpha, {}).get("exp_avg")
    if moment is not None:
        _Surface(alpha, costs, valid).project(alpha, moment, rcond)


def fixed_mask(valid, fixed_groups, chosen):
    """Restrict specified groups to their initial choice."""
    n = len(valid)
    if isinstance(fixed_groups, (list, tuple)) and fixed_groups and all(type(g) is bool for g in fixed_groups):
        fixed_groups = torch.tensor(fixed_groups, device=valid.device)
    if isinstance(fixed_groups, Tensor):
        require(fixed_groups.dtype == torch.bool and fixed_groups.shape == (n,), "invalid fixed mask")
        fixed = fixed_groups.to(valid.device)
    else:
        fixed = torch.zeros(n, device=valid.device, dtype=torch.bool)
        fixed[[_check.integer(i, where="fixed index", minimum=0, maximum=n - 1) for i in fixed_groups]] = True
    return valid & (~fixed[:, None] | (torch.arange(valid.size(1), device=valid.device) == chosen[:, None]))


class RCOOptimizer:
    def __init__(self, alpha, costs, target, *, valid=None, fixed_groups=(), lr=.01, atol=1e-9,
                 rtol=1e-9, max_iter=128, rcond=1e-12, **adam_options):
        mask = _candidate_mask(alpha, valid)
        require(alpha.is_leaf and alpha.requires_grad, "alpha must be a trainable leaf")
        require(adam_options.get("weight_decay", 0) == 0, "weight decay changes masked logits")
        self.alpha = alpha
        self.valid = fixed_mask(mask, fixed_groups, _centered_logits(alpha.detach(), mask).argmax(1))
        self.surface = _Surface(alpha, costs, self.valid)
        alpha.detach().masked_fill_(~self.valid, -torch.inf)
        self.rcond = rcond
        self.budget = target, atol, rtol, max_iter
        self.adam = torch.optim.Adam([alpha], lr=number(lr, "lr", positive=True), **adam_options)

    @torch.no_grad()
    def step(self):
        a = self.alpha
        stats = self.surface.project(a, a.grad, self.rcond)
        self.adam.step()
        result = self.surface.retract(a, *self.budget)
        self.surface.project(a, self.adam.state[a]["exp_avg"], self.rcond)
        return RCOStepStats(stats.raw_norm, stats.proj_norm, result.iters, result.cost, result.residual)


def init_logits_from_assignment(chosen_k, valid, costs, target, *, sharpness=2., atol=1e-9, rtol=1e-9,
                                max_iter=128):
    require(isinstance(valid, Tensor) and valid.ndim == 2, "invalid mask")
    a = torch.zeros_like(valid, dtype=torch.float64)
    _candidate_mask(a, valid)
    if isinstance(chosen_k, Tensor):
        require(chosen_k.ndim == 1, "invalid choice shape")
        chosen_k = chosen_k.tolist()
    require(isinstance(chosen_k, (list, tuple)) and len(chosen_k) == len(a)
            and all(type(k) is int and 0 <= k < a.size(1) for k in chosen_k), "invalid choice")
    col = torch.tensor(chosen_k, device=a.device)[:, None]
    require(valid.gather(1, col).all(), "masked choice")
    a.scatter_(1, col, float(number(sharpness, "sharpness")))
    retraction(a, costs, target, valid=valid, atol=atol, rtol=rtol, max_iter=max_iter)
    return a


def _single_dp(menus, cap, max_bins):
    from . import allocator_core_rs as engine

    # Exact integer arithmetic also covers binary fractions after exact_column.
    gcd = math.gcd(*(cost[0] for menu in menus for _, _, cost in menu)) or cap + 1
    bins = min(cap // gcd, max_bins)
    exact = cap // gcd <= max_bins
    units = []
    for menu in menus:
        base = min(score for _, score, _ in menu)
        opts = []
        for k, score, (delta,) in menu:
            if delta <= cap:
                charge = delta // gcd if exact else -(-delta * bins // cap)
                opts.append((charge, score - base, k))
        units.append(opts)
    chosen = engine.dp(engine.allocator_core_engine(), bins + 1, units, [0] * len(units),
                       [max(k for _, _, k in opts) + 1 for opts in units], dict.fromkeys(engine.TRAPS, "raise"))
    require(chosen is not None, "infeasible discrete rounding")
    return chosen, "exact_single_dp" if exact else "binned_single_dp"


def _greedy_fill(menus, chosen, rem):
    """Spend the exact integer budget that ceiling bins left. Take the most score per extra unit first."""
    options = [{k: (score, delta) for k, score, (delta,) in menu} for menu in menus]

    def upgrades(i):
        score, delta = options[i][chosen[i]]
        # Compare exact rationals: huge tick counts from exact_column overflow float division.
        return [((Fraction(score) - Fraction(s)) / (d - delta), i, k, chosen[i]) for k, (s, d) in options[i].items()
                if s > score and 0 < d - delta <= rem]

    heap = [entry for i in range(len(menus)) for entry in upgrades(i)]
    heapq.heapify(heap)
    filled = 0
    while heap:
        _, i, k, was = heapq.heappop(heap)
        extra = options[i][k][1] - options[i][was][1]
        if chosen[i] == was and extra <= rem:  # rem only falls, so a skipped entry never fits later
            chosen[i], rem, filled = k, rem - extra, filled + 1
            for entry in upgrades(i):
                heapq.heappush(heap, entry)
    return filled


def _multi_dp(menus, caps):
    """One additive block per group. Wire and rank caps represent independent prices."""
    zero = (0,) * (len(caps) - 1)
    lane = (("rco", "option"),)
    losses, scale = pact.exact_column(-score for menu in menus for _, score, _ in menu)
    loss = iter(losses)
    blocks = tuple(tuple(pact.PricedBlockOption(
        ((str(i), str(k)),), next(loss), cost[0], cost[1:], zero, zero, frozenset(), (0,), lane, lane)
        for k, _, cost in menu) for i, menu in enumerate(menus))
    edges = tuple(pact.EdgeFactor(0, str(i), i - 1, i, {}, equivalent_zero=True) for i in range(1, len(blocks)))
    plan = pact.PricedExecutionPlan(blocks, edges, frozenset(), {}, {frozenset(): (0,)}, 0, zero,
                                    pact.PlacementRule(zero), (Fraction(1),), "rco")
    problem = pact.PactV2Problem(plan, pact.Caps(caps[0], caps[1:], None, 0), scale, 1)
    result = pact.solve_pact_v2(problem, goal="optimum", limits=pact.Limits())
    require(result.complete and result.points, f"discrete rounding {result.status}: {result.first_refusal}")
    assignment = dict(result.points[0].assignment)
    return [int(assignment[str(i)]) for i in range(len(blocks))]


_PLAN_SCHEMA = "prismaquant.pact_priced_plan.v1"
_CAPS_SCHEMA = "prismaquant.pact_caps.v1"


def _pricing_json(value):
    """Keep tuple order. Sort sets and map keys, including identities with a null rank."""
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    if is_dataclass(value):
        return {f.name: _pricing_json(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        rows = ([_pricing_json(k), _pricing_json(v)] for k, v in value.items())
        return sorted(rows, key=lambda row: json.dumps(row[0]))
    if isinstance(value, frozenset):
        _check_identity_ranks(value)
        return sorted(map(_pricing_json, value), key=json.dumps)
    if isinstance(value, tuple):
        return list(map(_pricing_json, value))
    return value


def _pricing_array(value):
    require(type(value) is list, "expected a pricing array")
    return value


def _tuple_tree(value):
    if type(value) is list:
        return tuple(map(_tuple_tree, value))
    require(value is None or type(value) in (int, bool, str), "invalid pricing value")
    return value


def _pricing_record(cls, row, **readers):
    keys = frozenset(f.name for f in fields(cls))
    _check.exact_mapping(row, keys=keys, where=cls.__name__)
    return cls(**{k: readers.get(k, _tuple_tree)(v) for k, v in row.items()})


def _price_map(rows, key=_tuple_tree):
    prices = {}
    for row in _pricing_array(rows):
        require(len(_pricing_array(row)) == 2, "expected a pricing key and value")
        k = key(row[0])
        require(k not in prices, "duplicate pricing key")
        prices[k] = _tuple_tree(row[1])
    return prices


def _check_identity_ranks(ids):
    # Membership alone accepts a boolean rank in place of 0 or 1.
    require(all(isinstance(i, tuple) and len(i) == 3 and (i[1] is None or type(i[1]) is int)
                for i in ids), "invalid identity")


def _identities(rows):
    ids = frozenset(map(_tuple_tree, _pricing_array(rows)))
    require(len(ids) == len(rows), "duplicate identity")
    _check_identity_ranks(ids)
    return ids


def _phase_weight(pair):
    require(len(_pricing_array(pair)) == 2 and all(type(n) is int and n > 0 for n in pair), "invalid phase weight")
    return Fraction(*pair)


def _checked_plan(plan):
    require(isinstance(plan, pact.PricedExecutionPlan) and plan.blocks, "empty PACT plan")
    require(isinstance(plan.fixed_resident, tuple), "invalid fixed resident bytes")
    try:
        plan._index
    except pact.CoverageError as exc:
        _check.fail(f"invalid PACT plan: {exc}")
    return plan


def _pricing_scale(value, name):
    require(type(value) is int and value > 0, f"{name} must be a positive integer")
    return value


def priced_plan_to_json(plan, *, ticks_per_ms: int, loss_scale: int):
    """Return a JSON object with exact weights and full physical prices."""
    return dict(schema=_PLAN_SCHEMA, ticks_per_ms=_pricing_scale(ticks_per_ms, "ticks_per_ms"),
                loss_scale=_pricing_scale(loss_scale, "loss_scale"), **_pricing_json(_checked_plan(plan)))


def priced_plan_from_json(doc):
    return priced_plan_with_scales_from_json(doc)[0]


def priced_plan_with_scales_from_json(doc):
    require(isinstance(doc, dict) and doc.get("schema") == _PLAN_SCHEMA, "invalid PACT plan schema")
    row = doc.copy()
    del row["schema"]
    loss = _pricing_scale(row.pop("loss_scale", None), "loss_scale")
    ticks = _pricing_scale(row.pop("ticks_per_ms", None), "ticks_per_ms")

    def blocks(rows):
        return tuple(tuple(_pricing_record(pact.PricedBlockOption, o, needs=_identities)
                           for o in _pricing_array(menu)) for menu in _pricing_array(rows))

    plan = _pricing_record(
        pact.PricedExecutionPlan, row,
        blocks=blocks, fixed_ids=_identities, first_use=_price_map,
        checkpoint_ticks=lambda rows: _price_map(rows, _identities),
        edges=lambda rows: tuple(_pricing_record(pact.EdgeFactor, e, ticks=_price_map) for e in _pricing_array(rows)),
        placement=lambda row: _pricing_record(pact.PlacementRule, row),
        phase_weights=lambda rows: tuple(map(_phase_weight, _pricing_array(rows))))
    return _checked_plan(plan), loss, ticks


def _checked_caps(caps):
    require(isinstance(caps, pact.Caps) and type(caps.wire) is int and caps.wire >= 0
            and type(caps.latency) is int, "invalid wire or latency cap")
    widths = set()
    for vector in (caps.resident, caps.placement):
        if vector is not None:
            require(isinstance(vector, tuple) and vector and all(type(n) is int and n >= 0 for n in vector),
                    "invalid rank cap")
            widths.add(len(vector))
    require(len(widths) <= 1, "rank cap widths differ")
    return caps


def caps_to_json(caps, *, ticks_per_ms: int):
    return dict(ticks_per_ms=_pricing_scale(ticks_per_ms, "ticks_per_ms"), **_pricing_json(_checked_caps(caps)))


def caps_from_json(doc):
    return caps_with_scale_from_json(doc)[0]


def caps_with_scale_from_json(doc):
    require(isinstance(doc, dict) and doc.get("schema", _CAPS_SCHEMA) == _CAPS_SCHEMA, "invalid PACT caps schema")
    row = doc.copy()
    row.pop("schema", None)
    ticks = _pricing_scale(row.pop("ticks_per_ms", None), "ticks_per_ms")
    return _checked_caps(_pricing_record(pact.Caps, row)), ticks


def catalog_from_plan(plan, *, columns=("wire",)):
    """Build an RCO catalog from a PACT plan whose blocks each price one member.

    `columns` selects the wire bytes and the resident bytes of each rank. An option also carries the
    first-use items that only its block needs. `offset` holds the fixed items: subtract it from the caps.
    A priced item that two blocks need couples them, so it is refused. Edges, peaks and placement stay
    outside the catalog. Check the rounded assignment with reprice_on_plan.
    """
    require(columns and set(columns) <= {"wire", "resident"}, "unknown catalog column")
    require(len(set(columns)) == len(columns), "duplicate catalog column")
    priced, coupling = _catalog_items(_checked_plan(plan))
    require(not coupling, coupling)
    return _project_catalog(plan, columns, priced)


def _catalog_items(plan):
    priced = {i for i, (wire, resident) in plan.first_use.items()
              if i not in plan.fixed_ids and (wire or any(resident))}
    owner = {}
    for b, menu in enumerate(plan.blocks):
        if len(menu[0].assignment) != 1:
            return None, f"block {b} couples several members"
        for option in menu:
            for identity in option.needs & priced:
                if owner.setdefault(identity, b) != b:
                    return None, f"shared item {identity} couples blocks"
    return priced, None


def _project_catalog(plan, columns, priced):
    def price(wire, resident, ids):
        extra = [plan.first_use[i] for i in ids]
        wire += sum(w for w, _ in extra)
        resident = [r + sum(v[j] for _, v in extra) for j, r in enumerate(resident)]
        return [v for c in columns for v in ([wire] if c == "wire" else resident)]

    formats = sorted({o.assignment[0][1] for menu in plan.blocks for o in menu})
    menus = [{o.assignment[0][1]: price(o.wire, o.resident, o.needs & priced) for o in menu} for menu in plan.blocks]
    offset = price(plan.fixed_wire, plan.fixed_resident, plan.fixed_ids)
    costs = [[m.get(f, [0] * len(offset)) for f in formats] for m in menus]
    return dict(groups=[menu[0].assignment[0][0] for menu in plan.blocks], candidate_formats=formats,
                costs=[[c for c, in row] for row in costs] if len(offset) == 1 else costs,
                valid=[[f in m for f in formats] for m in menus], offset=offset, scope_digest=plan.scope_digest)


def validate_catalog_against_plan(plan, group_names, candidate_formats, costs, valid, *, offset=None):
    """Check the declared choices. Independent blocks must match one complete price projection."""
    require(set(group_names) == _checked_plan(plan)._index.members, "catalog groups differ from plan")
    menus = [candidate_formats] * len(group_names) if isinstance(candidate_formats[0], str) else candidate_formats
    choices = {(name, fmt): (i, j) for i, (name, menu, mask) in enumerate(zip(group_names, menus, valid.tolist()))
               for j, (fmt, ok) in enumerate(zip(menu, mask)) if ok}
    allowed = {pair for block in plan.blocks for option in block for pair in option.assignment}
    require(choices.keys() <= allowed, "catalog format is absent from the plan menu")
    priced, coupling = _catalog_items(plan)
    if coupling:
        return
    width = 1 if costs.ndim == 2 else costs.size(2)
    rows = costs.squeeze(-1).tolist() if costs.ndim == 3 and width == 1 else costs.tolist()
    ranks = len(plan.fixed_resident)
    for columns, size in ((("wire",), 1), (("resident",), ranks), (("wire", "resident"), 1 + ranks)):
        if width != size:
            continue
        ref = _project_catalog(plan, columns, priced)
        if offset is not None and not exact_json_equals(offset, ref["offset"]):
            continue
        by_name = dict(zip(ref["groups"], ref["costs"]))
        by_format = {fmt: j for j, fmt in enumerate(ref["candidate_formats"])}
        if all(rows[i][j] == by_name[name][by_format[fmt]] for (name, fmt), (i, j) in choices.items()):
            return
    _check.fail("catalog prices or offset differ from the plan")


def minimum_wire_bytes(plan, group_names, menus, valid):
    """Include signed option prices. Additional first-use charges can only increase the total."""
    allowed = {(name, fmt) for name, menu, mask in zip(group_names, menus, valid.tolist())
               for fmt, ok in zip(menu, mask) if ok}
    total = plan.fixed_wire + sum(plan.first_use[i][0] for i in plan.fixed_ids)
    for i, block in enumerate(plan.blocks):
        low = min((o.wire for o in block if allowed.issuperset(o.assignment)), default=None)
        require(low is not None, f"no valid joint option for block {i}")
        total += low
    return total


def validate_repricing(plan, caps, *, loss_scale=1, ticks_per_ms=1):
    require(isinstance(plan, pact.PricedExecutionPlan) and isinstance(caps, pact.Caps),
            "supply a PACT plan with its caps")
    require(isinstance(plan.scope_digest, str) and plan.scope_digest, "invalid plan scope_digest")
    try:
        pact.validate_problem(pact.PactV2Problem(plan, caps, loss_scale, ticks_per_ms))
    except pact.CoverageError as exc:
        _check.fail(f"PACT re-pricing: {exc}")


def reprice_on_plan(plan, caps, assignment, *, loss_scale=1, ticks_per_ms=1):
    """Price a group-to-format map on the original PACT plan. Refuse a missing group or any exceeded cap."""
    validate_repricing(plan, caps, loss_scale=loss_scale, ticks_per_ms=ticks_per_ms)
    try:
        totals = pact.price_assignment(plan, tuple(sorted(assignment.items())))
    except pact.CoverageError as exc:
        _check.fail(f"PACT re-pricing: {exc}")
    gaps = caps.gaps(totals)
    require(max(gaps) <= 0, f"re-priced assignment exceeds PACT caps (wire, latency, ranks) by {gaps}")
    return totals


@dataclass(frozen=True)
class RCORounding:
    """Unused budgets are target minus cost, from exact integers. dp_unused_budget is before the greedy fill."""
    chosen: list[int]
    cost: Tensor
    unused_budget: Tensor
    dp_unused_budget: Tensor
    rounding_mode: str


def round_assignment_dp(scores, costs, valid, target, *, max_bins=16384):
    """Return (choices, cost) from round_assignment_dp_detailed."""
    rounding = round_assignment_dp_detailed(scores, costs, valid, target, max_bins=max_bins)
    return rounding.chosen, rounding.cost


@torch.no_grad()
def round_assignment_dp_detailed(scores, costs, valid, target, *, max_bins=16384):
    """Maximize scores under hard caps.

    One column uses exact common units when they fit. Otherwise it uses conservative ceiling bins,
    then a greedy fill spends the exact remainder. Several columns use the exact PACT solver.
    """
    _check.integer(max_bins, where="max_bins", minimum=1)
    valid = _candidate_mask(scores, valid)
    require(scores[valid].isfinite().all(), "non-finite score")
    c = _prices(costs, valid)
    b = _column(target, c[0, 0].double(), "target")
    limits = target.tolist() if isinstance(target, Tensor) else [target]
    # Include the cap in each exact column before shifting. No rounded subtraction
    # can make an over-budget assignment appear feasible.
    caps, scales, bases, columns = [], [], [], []
    masks = valid.tolist()
    for col, cap in zip(c.movedim(-1, 0).tolist(), limits):
        ticks, scale = pact.exact_column([cap, *(v for row in col for v in row)])
        width = scores.size(1)
        rows = [ticks[i:i + width] for i in range(1, len(ticks), width)]
        low = [min(v for v, ok in zip(row, mask) if ok) for row, mask in zip(rows, masks)]
        bases.append(sum(low))
        caps.append(ticks[0] - bases[-1])
        scales.append(scale)
        columns.append([[v - offset for v in row] for row, offset in zip(rows, low)])
    require(min(caps) >= 0, "infeasible discrete rounding")
    menus = [[(k, row[k], tuple(col[i][k] for col in columns)) for k, ok in enumerate(mask) if ok]
             for i, (row, mask) in enumerate(zip(scores.tolist(), masks))]
    chosen, mode = (_single_dp(menus, caps[0], max_bins) if len(caps) == 1
                    else (_multi_dp(menus, tuple(caps)), "exact_multi_dp"))

    def column(values):
        values = b.new_tensor(values)
        return values[0] if costs.ndim == 2 else values

    def left():
        return [cap - sum(row[k] for row, k in zip(col, chosen)) for col, cap in zip(columns, caps)]

    dp_left = left()
    if mode == "binned_single_dp" and _greedy_fill(menus, chosen, dp_left[0]):
        mode += "_greedy_fill"
    require(valid.gather(1, torch.tensor(chosen, device=valid.device)[:, None]).all(), "masked DP choice")
    unused = left()
    require(min(unused) >= 0, "discrete cost exceeds target")
    cost = [(base + cap - v) / scale for base, cap, v, scale in zip(bases, caps, unused, scales)]  # base + total
    return RCORounding(chosen, column(cost), column([v / s for v, s in zip(unused, scales)]),
                       column([v / s for v, s in zip(dp_left, scales)]), mode)


@runtime_checkable
class RCOCandidateProvider(Protocol):
    def materialize(self, group_id: int | str, candidate_idx: int, device: torch.device,
                    dtype: torch.dtype) -> Tensor: ...


def sample_gumbel_ste(alpha, valid, *, tau=1., generator=None, gumbel_noise=True):
    number(tau, "tau", positive=True)
    z = _centered_logits(alpha, _candidate_mask(alpha, valid))
    if gumbel_noise:
        eps = torch.finfo(z.dtype).eps
        u = torch.rand(z.shape, dtype=z.dtype, device=z.device, generator=generator).clamp_(eps, 1 - eps)
        z = z - (-u.log()).log()
    return (z / tau).softmax(1), z.detach().argmax(1)


class _RCOLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, probs, bias, indices, group, provider, hard, selected):
        ctx.save_for_backward(x, probs, bias)
        ctx.indices, ctx.group, ctx.provider = indices, group, provider
        ctx.hard, ctx.selected = hard, selected
        y = None
        for k in (selected,) if hard else indices:
            w = provider.materialize(group, k, x.device, x.dtype)
            part = F.linear(x, w, bias if hard else None)
            del w
            if hard:
                return part
            part = probs[k].to(x) * part
            y = part if y is None else y + part
        return y if bias is None else y + bias

    @staticmethod
    def backward(ctx, grad_output):
        x, probs, bias = ctx.saved_tensors
        needs_x, needs_p, needs_bias = ctx.needs_input_grad[:3]
        m = x.numel() // x.size(-1)
        x2, dy = x.reshape(m, x.size(-1)), grad_output.reshape(m, grad_output.size(-1))
        db = dy.sum(0).to(bias) if needs_bias else None
        dx = None
        # A fixed row (one valid candidate) has a zero tangent: skip its candidate products
        # while keeping a zero sample gradient so fixed-only accumulation windows still flow.
        want_p = needs_p and len(ctx.indices) > 1
        dp = torch.zeros_like(probs, dtype=torch.float64) if needs_p else None
        if needs_x or want_p:
            # Multiply in at least FP32 so that BF16 or FP16 products keep their bits before the FP64 sum.
            wide = torch.promote_types(x.dtype, torch.float32)
            use_dw = want_p and (ctx.hard or not needs_x) and m >= min(x2.size(1), dy.size(1))
            dw = (dy.T @ x2).to(wide) if use_dw else None
            xw = x2.to(wide) if want_p and not use_dw else None
            for k in (ctx.selected,) if ctx.hard and not want_p else ctx.indices:
                w = ctx.provider.materialize(ctx.group, k, x.device, x.dtype)
                take_x = needs_x and (not ctx.hard or k == ctx.selected)
                dy_w = dy @ w if take_x or (want_p and not use_dw) else None
                if want_p:
                    dp[k] = ((dw * w.to(wide)) if use_dw else (dy_w.to(wide) * xw)).sum(dtype=torch.float64)
                if take_x:
                    part = dy_w if ctx.hard else probs[k].to(x) * dy_w
                    dx = part if dx is None else dx + part
                del w, dy_w
        return (dx.reshape_as(x) if needs_x else None, dp.to(probs) if needs_p else None,
                db, None, None, None, None, None)


def rco_linear(x, probs, valid, group_id, provider, *, bias=None, hard=True, selected_idx=None):
    require(x.ndim >= 2 and x.size(-1) > 0 and probs.ndim == 1 and probs.is_floating_point()
            and valid.shape == probs.shape and valid.dtype == torch.bool and valid.any(), "invalid linear inputs")
    indices = tuple(valid.nonzero().flatten().tolist())
    if hard:
        if selected_idx is None:
            selected_idx = int(probs.detach().masked_fill(~valid.to(probs.device), -torch.inf).argmax())
        if isinstance(selected_idx, Tensor) and selected_idx.ndim == 0:
            selected_idx = selected_idx.item()
        require(type(selected_idx) is int and selected_idx in indices, "invalid hard selection")
    return _RCOLinearFn.apply(x, probs, bias, indices, group_id, provider, hard, selected_idx)


def rco_grouped_linear(inputs, probs, valid, group_ids, provider, *, active_groups=None, hard=True,
                       selected_indices=None):
    rows = {group: i for i, group in enumerate(group_ids)}
    require(len(rows) == len(group_ids) == len(probs) and valid.shape == probs.shape, "invalid grouped menu")
    active = inputs.keys() & rows.keys() if active_groups is None else set(active_groups)
    require(active <= inputs.keys() and active <= rows.keys(), "unknown active group")
    return {g: rco_linear(inputs[g], probs[i], valid[i], g, provider, hard=hard,
                          selected_idx=None if selected_indices is None else selected_indices[i])
            for g, i in rows.items() if g in active}


@dataclass(frozen=True)
class RCOTopKTeacher:
    indices: Tensor
    log_probs: Tensor
    tail_mass: Tensor
    temperature: float = 1.


def rco_kl_loss(student_logits, teacher, *, teacher_is_log_probs=False, temperature=1., mask=None):
    """Mean T² forward KL. Cached log probabilities already include temperature."""
    number(temperature, "temperature", positive=True)
    require(isinstance(student_logits, Tensor) and student_logits.ndim >= 2 and student_logits.numel()
            and type(teacher_is_log_probs) is bool, "invalid logits")
    shape, device = student_logits.shape[:-1], student_logits.device
    dtype = torch.float64 if student_logits.dtype == torch.float64 else torch.float32
    if mask is not None:
        require(isinstance(mask, Tensor) and mask.dtype == torch.bool and mask.shape == shape and mask.any(),
                "invalid or empty token mask")
        mask = mask.to(device)

    def tokens(tensor, expected):
        require(isinstance(tensor, Tensor) and tensor.is_floating_point() and tensor.shape == expected
                and tensor.isfinite().all(), "invalid KL tensor")
        value = tensor.to(device=device, dtype=dtype)
        return value if mask is None else value[mask]

    full = student_logits.shape
    student = (tokens(student_logits, full) / temperature).log_softmax(-1)
    if isinstance(teacher, RCOTopKTeacher):
        idx = teacher.indices
        require(isinstance(idx, Tensor) and idx.dtype == torch.long and idx.ndim == len(full)
                and idx.shape[:-1] == shape and 0 < idx.size(-1) <= full[-1]
                and number(teacher.temperature, "teacher temperature", positive=True) == temperature,
                "invalid top-k shape, dtype or temperature")
        ref = tokens(teacher.log_probs, idx.shape)
        tail = tokens(teacher.tail_mass, shape)
        idx = idx.to(device)
        require(((idx >= 0) & (idx < full[-1])).all() and idx.sort().values.diff().ne(0).all(),
                "invalid or duplicate top-k index")
        require(((tail >= 0) & (tail <= 1)).all() and torch.allclose(
            ref.exp().sum(-1) + tail, torch.ones_like(tail), rtol=1e-5), "invalid teacher mass")
        idx = idx if mask is None else idx[mask]
        kl = forward_kl_per_token(student.gather(-1, idx), ref)
        if idx.size(-1) == full[-1]:
            require((tail == 0).all(), "full vocabulary with nonzero tail")
        else:
            log_tail = student.scatter(-1, idx, -torch.inf).logsumexp(-1)
            kl = kl + torch.special.xlogy(tail, tail) - tail * log_tail
    else:
        ref = tokens(teacher, full)
        if teacher_is_log_probs:
            mass = ref.exp().sum(-1)
            require(torch.allclose(mass, torch.ones_like(mass), rtol=1e-5), "invalid teacher log probabilities")
        else:
            ref = (ref / temperature).log_softmax(-1)
        kl = forward_kl_per_token(student, ref)
    loss = kl.mean() * temperature**2
    require(loss.isfinite(), "non-finite KL")
    return loss


class RCOSearchStep:
    """Call forward_fn(probabilities, hard_indices_or_None) once per window."""

    def __init__(self, optimizer, forward_fn, *, grad_accum_steps=1, hard=True, gumbel_noise=True,
                 generator=None, temperature=1.):
        self.optimizer, self.forward_fn = optimizer, forward_fn
        self.windows = _check.integer(grad_accum_steps, where="grad_accum_steps", minimum=1)
        self.hard, self.noise, self.generator = hard, gumbel_noise, generator
        self.temperature = number(temperature, "temperature", positive=True)

    def step(self, tau=1.):
        opt = self.optimizer
        opt.adam.zero_grad(set_to_none=True)
        p, indices = sample_gumbel_ste(opt.alpha, opt.valid, tau=tau, generator=self.generator,
                                       gumbel_noise=self.noise)
        # Free each window graph before the next forward. Backpropagate the
        # accumulated cotangent through the shared sample only once.
        sample = p.detach().requires_grad_()
        total = 0.
        for _ in range(self.windows):
            result = self.forward_fn(sample, indices if self.hard else None)
            if isinstance(result, tuple):
                logits, teacher, mask = result
                loss = rco_kl_loss(logits, teacher, mask=mask, temperature=self.temperature)
                del logits, teacher, mask
            else:
                loss = result
            require(isinstance(loss, Tensor) and loss.ndim == 0 and loss.isfinite() and loss.requires_grad,
                    "expected a finite differentiable scalar loss")
            (loss / self.windows).backward(inputs=(sample,))
            total += loss.detach().item()
            del result, loss
        require(sample.grad is not None, "loss does not depend on the sample")
        p.backward(sample.grad)
        return replace(opt.step(), kl=total / self.windows)
