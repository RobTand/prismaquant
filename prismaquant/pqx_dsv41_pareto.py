"""The exact frontier of predicted KL against resident bytes of a probe-first DSV4.1 campaign, and single points on it (#6665).

``Problem`` of ``pqx_dsv41_probe_select`` has one option for each expert and each dense block, and one map for each codec that a layer uses. At the price
``lam`` of one byte, the least ``KL + lam * bytes`` is a sum over the layers and the blocks. Each term is the least of some straight lines in ``lam``.
So each vertex of the lower convex hull of all allocations is at a breakpoint of one term, and one sort of the breakpoints gives the complete frontier.

* The steps of an expert or a dense block are the edges of the lower convex hull of its options.
* A layer has three paths: URTQ1 alone, MXL1 alone and both. Each codec in use adds one map. The vertices of the layer are the hull of all three paths
  together, so a layer can change its path any number of times.
* The bytes are those of all ranks together, as in ``_relax`` with one ``lam`` for each rank. If the ranks of a point differ, its ``dual_bound`` is the bound
  for the cap of its largest rank. ``pareto_point_at_cap`` solves the cap of each rank.
* Bytes and losses are exact integers, the losses in steps of a power of two. FP64 only finds the cases that are clear. So no vertex is lost, and each KL is
  that of ``Problem.total``. Each lower bound is a dual value of ``_relax``, rounded down. It is not above the KL of any allocation that it covers.

The module only reads a campaign. It is not a stage of the fleet DAG, and no stage reads its output."""
import argparse
from dataclasses import dataclass, replace
from fractions import Fraction
import math
from operator import index
from pathlib import Path
import sys

import numpy as np

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .pqx_dsv41_pool import encode_dsv41_json, load_dsv41_json, need
from .pqx_dsv41_probe_select import (
    SELECTION, TINY, Problem, _multipliers, _relax, allocate_winners, check_target, make_problem, menu_rungs, price_from_probes, round_down, use_reader,
)

REPORT = "dsv41.pareto_report.v1"


# ---- one point -----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ParetoPoint:
    """One allocation. ``lam`` is the KL in nats that one more byte saves, and ``lam_high`` is the KL that the last byte saved. Both are prices of the convex
    relaxation, for each byte of all ranks. They are equal between two kinks. At a kink, as at each vertex of the frontier, ``lam_high`` is larger.
    ``pareto_point_at_lambda`` does not give the two prices of a kink: it puts the requested price in both ``lam`` and ``lam_high``."""
    lam: float
    lam_high: float
    resident_by_rank: tuple  # With the fixed tensors.
    predicted_kl: float
    dual_bound: float  # No allocation in the same cap of each rank has a smaller KL. The cap is that of the request, or the largest rank of the point.
    bpp: float  # Resident bits of all ranks without the fixed tensors, for each quantizable parameter. The release solve reports wire bits.
    routed: np.ndarray  # [L, E]: the column of the routed menu.
    dense: np.ndarray  # [D]: the option of each dense block.
    mxl1_experts: int
    active_codec_maps: int
    experts_by_rung: tuple  # The number of experts in each column of the routed menu.
    certificate: dict | None = None  # That of ``allocate_winners``, for a point at a cap.

    total_bytes = property(lambda self: sum(self.resident_by_rank))
    max_rank_imbalance_bytes = property(lambda self: max(self.resident_by_rank) - min(self.resident_by_rank))
    dkl_per_gb = property(lambda self: self.lam * 1e9)
    dual_gap = property(lambda self: self.predicted_kl - self.dual_bound)
    urtq1_experts = property(lambda self: self.routed.size - self.mxl1_experts)
    mxl1_share = property(lambda self: self.mxl1_experts / self.routed.size)
    elasticity_low = property(lambda self: _elasticity(self.total_bytes, self.lam, self.predicted_kl))
    elasticity_high = property(lambda self: _elasticity(self.total_bytes, self.lam_high, self.predicted_kl))


def _elasticity(size, lam, kl):
    """``-d ln(KL) / d ln(bytes)``. A KL of zero has none, and zero bytes have none before the first vertex."""
    return size * lam / kl if kl and (size or math.isfinite(lam)) else None


def _resident_bpp(size, fixed, params):
    return 8 * (size - int(fixed.sum())) / params


def _scope(q, fixed_resident, quantizable_params):
    """The fixed bytes of each rank, after the checks that every entry point needs."""
    fixed = np.asarray(fixed_resident)
    need(fixed.shape == (q.size.shape[-1],) and fixed.dtype.kind == "i" and (fixed >= 0).all(), "fixed_resident needs one byte count for each rank")
    need(type(quantizable_params) is int and quantizable_params > 0, "quantizable_params is a positive integer")
    need((q.loss >= 0).all() and (q.dense_loss >= 0).all(), "a loss is negative or not a number")
    need(np.isfinite(q.loss).any(2).all() and np.isfinite(q.dense_loss).any(1).all(), "an expert or a dense block without an admitted option")
    return fixed.astype(np.int64)


def _byte_target(n):
    """``n`` bytes as a Python integer. Arithmetic with an unsigned NumPy integer can wrap."""
    if isinstance(n, (bool, np.bool_)):
        raise TypeError(f"a byte target is an integer, not {n}")
    return index(n)


def _dual_bound(q, fixed, lam, size):
    """A lower bound of the KL of each allocation that has at most ``size`` bytes on all ranks together, from the exact price ``lam``."""
    lam, size, (routed, dense) = Fraction(lam), _byte_target(size), _relax(q, [lam] * len(fixed), reduced=False)
    return round_down(q.lagrangian(routed, dense) + lam * (int((q.used(routed, dense) + fixed).sum()) - size))


def _pareto_point(q, routed, dense, lam, lam_high, fixed, params, *, price=None, **proved):
    """The record of an allocation. ``price`` is the exact ``lam`` of its dual bound, if it has no other proof."""
    held, kl, mine = q.used(routed, dense) + fixed, q.total(routed, dense), q.lattice[routed]
    proved = proved or dict(dual_bound=_dual_bound(q, fixed, price, len(held) * int(held.max())))
    return ParetoPoint(
        lam=lam, lam_high=lam_high, resident_by_rank=tuple(held.tolist()), predicted_kl=kl, bpp=_resident_bpp(int(held.sum()), fixed, params), routed=routed, dense=dense,
        mxl1_experts=int(mine.sum()), active_codec_maps=int(mine.any(1).sum() + (~mine).any(1).sum()),
        experts_by_rung=tuple(np.bincount(routed.ravel(), minlength=len(q.lattice)).tolist()), **proved)


def pareto_point_at_lambda(problem, lam, *, fixed_resident, quantizable_params):
    """The allocation of least ``KL + lam * bytes``, in closed form and without a frontier."""
    fixed, lam = _scope(problem, fixed_resident, quantizable_params), float(lam)
    need(math.isfinite(lam * 1e9) and lam > 0, "the price of a byte is positive and finite, also for 1 GB. At zero, the bytes of a point are not unique")
    return _pareto_point(problem, *_relax(problem, [lam] * len(fixed), reduced=False), lam, lam, fixed, quantizable_params, price=lam)


def pareto_point_at_cap(problem, cap_bytes, *, fixed_resident, quantizable_params, require_optimal=True):
    """The least KL with at most ``cap_bytes`` on each rank, from ``allocate_winners``. If its search stops without a proof, this is an error. With
    ``require_optimal=False`` the result is then the best allocation that it found, and ``certificate`` has ``optimal=False`` and the gap.

    ``lam`` is the KL that the relaxation saves for the next byte of all ranks: the cap of each rank grows by the same part of it. ``lam_high`` is that of the
    last byte. It is larger at a cap that is a kink, and infinite if no smaller cap has a solution."""
    fixed = _scope(problem, fixed_resident, quantizable_params)
    q = replace(problem, room=_byte_target(cap_bytes) - fixed)
    routed, dense, proof = allocate_winners(q)
    need(proof["optimal"] or not require_optimal, f"no proof of the least KL at {cap_bytes} B: {proof['refusal']}. The relative gap is {proof['relative_gap']:.3g}")
    mean, last = lambda lam: math.fsum(map(float, lam)) / len(fixed), _multipliers(q, side=-1)[0]
    return _pareto_point(problem, routed, dense, mean(proof["multipliers"]), math.inf if last is None else mean(last), fixed, quantizable_params,
                         dual_bound=proof["lagrange_bound"], certificate=proof)


# ---- the frontier --------------------------------------------------------------------------------------------------------


def _integers(*arrays):
    """``(unit, arrays)``: the same numbers as Python integers, in steps of ``1 / unit``. A refused option is zero."""
    parts = [np.frexp(np.where(np.isfinite(x), x, 0.0)) for x in arrays]
    low = min(int(e.min(where=m != 0, initial=0)) for m, e in parts)
    return 1 << 53 - low, [(m * 2.0 ** 53).astype(np.int64).astype(object) << np.where(m != 0, e - low, 0).astype(object) for m, e in parts]


def _hulls(loss, exact, size):
    """``(first option [N], item, old option, new option)``: the steps along the lower convex hull of each row of ``loss [N, J]`` over ``size [N, J]``.

    A step takes the option that saves the most loss for each byte, so no dominated option is on the path. If rounding can change that choice, the integers
    ``exact`` of the losses decide. An infinite loss is a refused option. The steps of an item are in order."""
    least = np.where(np.isfinite(loss), size, np.iinfo(np.int64).max).min(1, keepdims=True)
    at = first = np.where(size == least, loss, np.inf).argmin(1)
    rows = np.arange(len(loss))
    steps = [(rows[:0], at[:0], at[:0])]
    while rows.size:
        gain, more = loss[rows, at][:, None] - loss[rows], size[rows] - size[rows, at][:, None]
        good = (gain > 0) & (more > 0)
        slope = np.divide(gain, more, out=np.full_like(gain, -1.0), where=good)
        new, top = slope.argmax(1), slope.max(1)
        near = good & (slope >= top[:, None] * (1 - 2.0 ** -49) - TINY)
        for i in np.flatnonzero(near.sum(1) > 1).tolist():
            row = exact[rows[i]]
            new[i] = max(np.flatnonzero(near[i]).tolist(), key=lambda j: Fraction(row[at[i]] - row[j], int(more[i, j])))
        go = top >= 0
        steps.append((rows[go], at[go], new[go]))
        rows, _, at = steps[-1]
    return first, *map(np.concatenate, zip(*steps))


def _by_slope(slope, gain, more, group):
    """The order of steps by ``group``, and then by decreasing slope ``gain / more``. Equal slopes keep their order. ``slope`` has the FP64 slopes, and the integers
    ``gain`` decide between those that are almost equal."""
    order = np.lexsort((-slope, group))
    fall = -np.diff(slope[order])
    near = np.flatnonzero((fall <= 2.0 ** -49 * slope[order][:-1] + TINY) & (np.diff(group[order]) == 0))
    for run in np.split(near, np.flatnonzero(np.diff(near) > 1) + 1) if near.size else ():
        span = slice(run[0], run[-1] + 2)
        order[span] = sorted(order[span].tolist(), key=lambda i: (-Fraction(gain[i], int(more[i])), i))
    return order


def _after(first, item, new):
    """The option of each item after some steps in order. The last step of an item counts."""
    out = first.copy()
    item, last = np.unique(item[::-1], return_index=True)
    out[item] = new[::-1][last]
    return out


def _states(start, change):
    """The state before the first step and after each one."""
    return np.cumsum(np.concatenate([np.asarray(start, dtype=change.dtype)[None], change]), 0)


@dataclass(frozen=True)
class _Path:
    """The steps of the experts of one layer with one set of codecs, by decreasing slope."""
    first: np.ndarray  # [E]
    expert: np.ndarray
    new: np.ndarray
    state: np.ndarray  # [steps + 1, ranks + 2]: the bytes of each rank with the maps, the MXL1 experts and the maps.
    exact: np.ndarray  # [steps + 1]: the loss in integers.


def _paths(q, exact):
    """``[[path] of each layer]`` for URTQ1 alone, MXL1 alone and both, where each expert has an option."""
    (L, E, R, ranks), out = q.size.shape, [[] for _ in q.size]
    total = q.size.sum(-1)
    for codecs in (~q.lattice, q.lattice, np.ones_like(q.lattice)):
        masked = np.where(codecs, q.loss, np.inf)
        layers = np.flatnonzero(np.isfinite(masked).any(2).all(1))
        size, whole, held = q.size[layers].reshape(-1, R, ranks), exact[layers].reshape(-1, R), total[layers].reshape(-1, R)
        loss = masked[layers].reshape(-1, R)
        first, item, old, new = _hulls(loss, whole, held)
        gain, more = whole[item, old] - whole[item, new], held[item, new] - held[item, old]
        order = _by_slope((loss[item, old] - loss[item, new]) / more, gain, more, item // E)
        item, old, new, gain = item[order], old[order], new[order], gain[order]
        change = np.column_stack([size[item, new] - size[item, old], q.lattice[new].astype(np.int64) - q.lattice[old]])
        cuts = np.searchsorted(item // E, np.arange(len(layers) + 1))
        for i, l in enumerate(layers.tolist()):
            own, steps, mine = np.arange(i * E, (i + 1) * E), slice(cuts[i], cuts[i + 1]), first[i * E:(i + 1) * E]
            state = _states(np.append(size[own, mine].sum(0), q.lattice[mine].sum()), change[steps])
            maps = (state[:, -1:] > 0).astype(np.int64) + (state[:, -1:] < E)
            out[l].append(_Path(mine, item[steps] - i * E, new[steps], np.hstack([state[:, :-1] + q.fee * maps, state[:, -1:], maps]), _states(whole[own, mine].sum(), -gain[steps])))
    return out


def _vertices(size, exact, unit):
    """The rows on the lower convex hull of ``exact`` over ``size``, by increasing size and without the rows inside an edge.

    A row is no vertex if it is on or above the line between its two neighbours, or if its loss is not below that of the row before it. FP64 removes the clear
    rows first. Then the integers decide the others, until no row goes."""
    loss = (exact / unit).astype(float)
    at = np.lexsort((loss, size))
    while True:
        s, x = size[at].astype(float), loss[at]
        fall, wide = -np.diff(x), np.diff(s)
        over = fall[1:] * wide[:-1] - fall[:-1] * wide[1:]  # Of each inner row, above its line.
        flat, line = 2.0 ** -50 * (x[1:] + x[:-1]) + TINY, 2.0 ** -48 * (x[:-2] + x[1:-1] + x[2:]) * (s[2:] - s[:-2]) + TINY
        drop = np.append(False, fall < -flat)
        drop[1:-1] |= over > line
        if not drop.any():
            for i in np.flatnonzero(fall <= flat).tolist():
                a, b = at[i:i + 2]
                if exact[b] >= exact[a]:
                    drop[i + 1] = True
                elif size[a] == size[b]:
                    drop[i] = True
            for i in np.flatnonzero((over >= -line) & (wide[1:] > 0) & (wide[:-1] > 0)).tolist():
                a, b, c = at[i:i + 3]
                drop[i + 1] |= (exact[a] - exact[b]) * int(size[c] - size[b]) <= (exact[b] - exact[c]) * int(size[b] - size[a])
            if not drop.any():
                return at
        at = at[~drop]


@dataclass(frozen=True)
class _Layer:
    """The vertices of one layer, by increasing bytes."""
    paths: list
    path: np.ndarray
    step: np.ndarray
    state: np.ndarray
    exact: np.ndarray

    def choice(self, v):
        """The option of each expert at vertex ``v``."""
        path, k = self.paths[self.path[v]], self.step[v]
        return _after(path.first, path.expert[:k], path.new[:k])


def _layer_hull(paths, unit):
    state, exact = (np.concatenate([getattr(p, k) for p in paths]) for k in ("state", "exact"))
    start = np.cumsum([0, *(len(p.exact) for p in paths)])
    at = _vertices(state[:, :-2].sum(1), exact, unit)
    path = np.searchsorted(start, at, side="right") - 1
    return _Layer(paths, path, at - start[path], state[at], exact[at])


@dataclass(frozen=True)
class ParetoFrontier:
    """Each vertex of the lower convex hull of all allocations, by increasing bytes. ``lam[m]`` is the slope from vertex ``m`` to the next one, and zero at the end."""
    problem: Problem
    fixed_resident: np.ndarray
    quantizable_params: int
    topology: str
    lam: np.ndarray
    predicted_kl: np.ndarray
    resident_by_rank: np.ndarray  # [M, ranks], with the fixed tensors.
    total_bytes: np.ndarray
    mxl1_experts: np.ndarray
    active_codec_maps: np.ndarray
    layers: list
    dense_steps: tuple  # As ``_hulls`` gives them.
    order: np.ndarray  # The steps of the dense blocks, and then those of each layer, by decreasing slope.
    owner: np.ndarray  # The layer of each step, and -1 for a dense block.
    taken: np.ndarray  # [M]: the number of steps before a vertex.
    exact: np.ndarray  # [M]: the KL in integers.
    unit: int

    def __len__(self):
        return len(self.lam)

    @property
    def urtq1_experts(self):
        return self.problem.loss[..., 0].size - self.mxl1_experts

    @property
    def max_rank_imbalance_bytes(self):
        return np.ptp(self.resident_by_rank, axis=1)

    def _high(self, m):
        return float(self.lam[m - 1]) if m else math.inf

    def _price(self, m):
        """The exact slope after vertex ``m``."""
        return Fraction(self.exact[m] - self.exact[m + 1], int(self.total_bytes[m + 1] - self.total_bytes[m]) * self.unit) if m + 1 < len(self) else Fraction(0)

    def point(self, m):
        """The allocation of vertex ``m``."""
        m, (first, item, _, new) = range(len(self))[m], self.dense_steps
        done = np.zeros(len(self.order), dtype=bool)
        done[self.order[:self.taken[m]]] = True
        moves, mine = np.bincount(self.owner[done] + 1, minlength=len(self.layers) + 1)[1:], done[:len(item)]
        return _pareto_point(self.problem, np.stack([layer.choice(v) for layer, v in zip(self.layers, moves)]), _after(first, item[mine], new[mine]), float(self.lam[m]), self._high(m),
                             self.fixed_resident, self.quantizable_params, price=self._price(m))

    def row(self, m):
        """The numbers of vertex ``m``, without its allocation."""
        size, kl, lam, experts = int(self.total_bytes[m]), float(self.predicted_kl[m]), float(self.lam[m]), self.problem.loss[..., 0].size
        return dict(vertex=m, total_bytes=size, resident_by_rank=self.resident_by_rank[m].tolist(), predicted_kl=kl, bpp=_resident_bpp(size, self.fixed_resident, self.quantizable_params),
                    dkl_per_gb=lam * 1e9, elasticity_low=_elasticity(size, lam, kl), elasticity_high=_elasticity(size, self._high(m), kl), mxl1_experts=int(self.mxl1_experts[m]),
                    mxl1_share=int(self.mxl1_experts[m]) / experts, active_codec_maps=int(self.active_codec_maps[m]), max_rank_imbalance_bytes=int(np.ptp(self.resident_by_rank[m])))

    def point_at_bytes(self, total_bytes):
        """The vertices on both sides of ``total_bytes``, by one binary search. No allocation with at most ``total_bytes`` on all ranks together has a KL below
        ``kl_lower_bound``, and ``dual_gap`` is the distance of the lower vertex to it. ``cap_basis`` names this cap, because that of a ``ParetoPoint`` is for each rank."""
        total_bytes, least, most = _byte_target(total_bytes), int(self.total_bytes[0]), int(self.total_bytes[-1])
        need(total_bytes >= least, f"the smallest allocation has {least} B, more than {total_bytes} B")
        m = len(self) - 1 if total_bytes >= most else int(np.searchsorted(self.total_bytes, total_bytes, side="right")) - 1  # A larger target can be outside int64.
        below, bound = self.row(m), _dual_bound(self.problem, self.fixed_resident, self._price(m), total_bytes)
        return dict(target_bytes=total_bytes, **below, kl_lower_bound=bound, dual_gap=below["predicted_kl"] - bound, cap_basis="total_bytes", next=self.row(m + 1) if m + 1 < len(self) else None)

    def summary_ladder(self, byte_targets):
        return [self.point_at_bytes(n) for n in byte_targets]


def pareto_frontier(problem, *, fixed_resident, quantizable_params, topology=None):
    """The complete frontier of ``problem`` over the bytes of all ranks. Its ``room`` has no effect."""
    q, fixed = problem, _scope(problem, fixed_resident, quantizable_params)
    ranks = len(fixed)
    need(topology in (None, f"tp{ranks}"), f"the problem has {ranks} ranks, and the topology is {topology}")
    unit, (routed, blocks) = _integers(q.loss, q.dense_loss)
    layers = [_layer_hull(paths, unit) for paths in _paths(q, routed)]
    dense = first, item, old, new = _hulls(q.dense_loss, blocks, q.dense_size.sum(-1))
    rows = np.arange(len(first))
    change = np.concatenate([np.pad(q.dense_size[item, new] - q.dense_size[item, old], ((0, 0), (0, 2))), *(np.diff(x.state, axis=0) for x in layers)])
    gain, more = np.concatenate([blocks[item, old] - blocks[item, new], *(x.exact[:-1] - x.exact[1:] for x in layers)]), change[:, :ranks].sum(1)
    slope = (gain / (more.astype(object) * unit)).astype(float)  # Python rounds the quotient of two integers correctly, so different numbers are in order.
    order = _by_slope(slope, gain, more, np.zeros(len(gain), dtype=np.int64))
    change, gain, more, slope = change[order], gain[order], more[order], slope[order]
    state = _states(np.append(q.dense_size[rows, first].sum(0) + fixed, (0, 0)) + sum(x.state[0] for x in layers), change)
    exact = _states(blocks[rows, first].sum() + sum(x.exact[0] for x in layers), -gain)
    corner = slope[1:] != slope[:-1]  # Inside a group of equal slopes, a state is on an edge.
    for i in np.flatnonzero(~corner).tolist():
        corner[i] = gain[i] * int(more[i + 1]) != gain[i + 1] * int(more[i])
    taken = np.flatnonzero(np.concatenate([[True], corner, [True]])[:len(gain) + 1])
    state, exact, owner = state[taken], exact[taken], np.repeat(np.arange(-1, len(layers)), [len(item), *(len(x.exact) - 1 for x in layers)])
    return ParetoFrontier(q, fixed, quantizable_params, f"tp{ranks}", np.append(slope, 0.0)[taken], (exact / unit).astype(float), state[:, :ranks], state[:, :ranks].sum(1), state[:, ranks],
                          state[:, ranks + 1], layers, dense, order, owner, taken, exact, unit)


def pareto_point_at_elasticity(source, gamma, *, min_bytes=None, max_bytes=None, **scope):
    """The vertex of least ``KL * bytes ** gamma``, so 1% more bytes save about ``gamma`` % of the KL there. ``source`` is a frontier, or a problem and its ``scope``.

    ``ln(KL) + gamma * ln(bytes)`` is concave on each edge of the hull, and each allocation is on or above the hull. So without a window no allocation at all has
    a smaller product. A window changes this. The result is then only the best of the supported vertices inside it. Another allocation in the window can have a
    smaller product, and a window without a vertex is an error also if it has allocations. ``pareto_point_at_cap`` gives the least KL for a size.
    A KL of zero wins at its smallest size."""
    need(math.isfinite(gamma) and gamma > 0, "the elasticity is positive and finite")
    need(not (scope and isinstance(source, ParetoFrontier)), "a frontier has its own fixed bytes and parameters")
    frontier = source if isinstance(source, ParetoFrontier) else pareto_frontier(source, **scope)
    size = frontier.total_bytes
    idx = np.flatnonzero((size >= (0 if min_bytes is None else min_bytes)) & (size <= (math.inf if max_bytes is None else max_bytes)))
    need(idx.size, f"no vertex between {min_bytes} and {max_bytes} B. The frontier has {size[0]} to {size[-1]} B")
    with np.errstate(divide="ignore"):
        loss, held = np.log(frontier.predicted_kl[idx]), np.log(size[idx])
    score = loss / gamma + held if gamma > 1 else loss + gamma * held  # The same order, without an overflow.
    return frontier.point(int(idx[score.argmin()]))


# ---- the read-only command -----------------------------------------------------------------------------------------------


def _from_selection(path):
    """``(request, plan, prices, pin)`` of a sealed selection. Its prices must be those of the files that it pins."""
    selection, sha = load_dsv41_json(path)
    need(selection.get("schema") == SELECTION, f"{path}: not a probe selection")
    spec = selection["inputs"]
    plan, _ = load_dsv41_json(**spec["plan"])
    prices = price_from_probes(spec, plan)
    need(_prices_sha256(prices) == selection["routed_prices_sha256"], f"{path}: the pinned probes give other prices")
    return spec, plan, prices, dict(path=str(path), sha256=sha, sealed=True)


def _from_recipe(path, probes):
    """The same from a recipe and the folder of its finished probes. Each probe must be that of this recipe and of this code."""
    from . import pqx_dsv41_dag as dag

    raw, docs = dag.recipe(path, "dsv41_select")
    need("probe" in docs, f"{path}: not the recipe of a probe campaign")
    capture, pins, refs = docs["capture"], docs["pins"], {}
    generation = dag.generation(Path(capture["root"]) / "GENERATION.json", pins)
    plan = dag.make_plan_for_spec(generation["plan"], docs, gen=generation)
    for file in sorted(probes.rglob("probe.json")):
        doc, sha = load_dsv41_json(file)
        name = f"L{doc['layer']:02d}-{doc['codec']}"
        need(refs.setdefault(name, dict(path=str(file), sha256=sha))["sha256"] == sha, f"{probes}: two different probes of {name}")
    spec = dict(policy=docs["probe"], probes=refs, capture=capture, draw=dag._fit_draw(docs), probe_code_sha256=dag.probe_code_sha256(pins["numerics_sha256"], pins["harness"], plan))
    return spec, plan, price_from_probes(spec, plan), dict(path=str(path), sha256=bytes_sha256hex(raw), sealed=False)


def _prices_sha256(prices):
    return bytes_sha256hex(prices.routed.astype("<f8").tobytes())


def _release(args, policy, plan):
    """``(name, pin, Stage 0 plan)`` of the target. Another Stage 0 plan can use the same probes."""
    if args.plan_inputs:
        name, target = None, dict(plan_inputs=dict(path=str(args.plan_inputs), sha256=load_dsv41_json(args.plan_inputs)[1]))
    else:
        targets = policy["targets"]
        name = args.target or next(iter(targets))
        need(name in targets and (args.target or len(targets) == 1), f"--target is one of {sorted(targets)}")
        target = targets[name]
    release = check_target(target, plan)
    need(args.topology in (None, release["release_topology"]), f"the Stage 0 plan has the topology {release['release_topology']}")
    return name, target["plan_inputs"], release


def _named_point(point, plan, blocks):
    """A point with the names of its rungs and formats, as in a probe selection."""
    rungs, finite = menu_rungs(plan), lambda x: None if x is None or math.isinf(x) else x
    keys = ("lam", "dkl_per_gb", "total_bytes", "bpp", "predicted_kl", "dual_bound", "dual_gap", "mxl1_experts", "urtq1_experts", "mxl1_share", "active_codec_maps",
            "max_rank_imbalance_bytes", "certificate")
    return {k: getattr(point, k) for k in keys} | {k: finite(getattr(point, k)) for k in ("lam_high", "elasticity_low", "elasticity_high")} | dict(
        resident_by_rank=list(point.resident_by_rank), experts_by_rung={str(q): n for q, n in zip(rungs, point.experts_by_rung, strict=True)},
        routed={str(l): [rungs[i] for i in row] for l, row in enumerate(point.routed.tolist())},
        dense=dict(sorted((n, f) for i, menu in zip(point.dense.tolist(), blocks, strict=True) for n, f in menu[i].items())))


def pareto_report(args):
    """The document of one call. Without a selector it has only the ends of the frontier."""
    need(args.at_elasticity is not None or (args.min_gb, args.max_gb) == (None, None), "--min-gb and --max-gb need --at-elasticity")
    spec, plan, prices, source = _from_recipe(args.source, args.probes_dir) if args.probes_dir else _from_selection(args.source)
    use_reader(spec["policy"])
    name, pin, release = _release(args, spec["policy"], plan)
    problem, blocks = make_problem(prices, plan, release, 0)  # Only ``pareto_point_at_cap`` has a cap, and it gives its own.
    scope = dict(fixed_resident=release["fixed_resident"], quantizable_params=release["quantizable_params"])
    size, points = lambda gb: None if gb is None else round(gb * 1e9), {}
    if args.at_lambda is not None:
        points["at_lambda"] = pareto_point_at_lambda(problem, args.at_lambda, **scope)
    if args.at_cap_bytes is not None:
        points["at_cap"] = pareto_point_at_cap(problem, args.at_cap_bytes, **scope)
    out = dict(schema=REPORT, source=source, target=name, plan_inputs=pin, topology=release["release_topology"], routed_prices_sha256=_prices_sha256(prices), **scope)
    if args.at_elasticity is not None or args.ladder_gb or not points:
        frontier = pareto_frontier(problem, **scope)
        finite = lambda row: row and {k: None if v == math.inf else v for k, v in row.items()}
        out["frontier"] = dict(vertices=len(frontier), smallest=finite(frontier.row(0)), largest=finite(frontier.row(len(frontier) - 1)))
        if args.at_elasticity is not None:
            points["at_elasticity"] = pareto_point_at_elasticity(frontier, args.at_elasticity, min_bytes=size(args.min_gb), max_bytes=size(args.max_gb))
        if args.ladder_gb:
            out["ladder"] = [finite(row | dict(next=finite(row["next"]))) for row in frontier.summary_ladder(map(size, args.ladder_gb))]
    points = {k: _named_point(p, plan, blocks) for k, p in points.items()}
    if "at_elasticity" in points:  # The set of allocations in which the product of this point is the least one.
        points["at_elasticity"]["window_scope"] = "all_allocations" if (args.min_gb, args.max_gb) == (None, None) else "supported_vertices"
    return out | dict(points=points)


def _new_file(path, *inputs):
    """``path``, if it is outside each input folder and outside the output of each campaign."""
    path = path.resolve()
    need(not any(path.is_relative_to(p.resolve()) for p in inputs) and not any((p / "objects").is_dir() for p in path.parents), f"{path}: the folder of a campaign is read-only")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m prismaquant.pqx_dsv41_pareto", description="Points on the KL and byte frontier of a probe-first DSV4.1 campaign. Reads only.")
    parser.add_argument("source", type=Path, help="selection.json of dsv41_select, or the recipe with --probes-dir")
    parser.add_argument("--probes-dir", type=Path, help="a folder that has probe.json of each layer and codec")
    parser.add_argument("--target", help="a target of the probe policy")
    parser.add_argument("--plan-inputs", type=Path, help="another Stage 0 plan_inputs.json for the same probes")
    parser.add_argument("--topology", choices=("tp1", "tp2"), help="the topology that the Stage 0 plan must have")
    parser.add_argument("--at-lambda", type=float, help="nats for each byte")
    parser.add_argument("--at-elasticity", type=float, help="gamma of the least KL * bytes ** gamma. Without a window it is the least product of all allocations. "
                        "With --min-gb or --max-gb it is only that of the supported frontier vertices in the window")
    parser.add_argument("--min-gb", type=float, help="least bytes of all ranks for --at-elasticity, in 10^9 B. Only supported vertices in the window count")
    parser.add_argument("--max-gb", type=float, help="most bytes of all ranks for --at-elasticity, in 10^9 B. Only supported vertices in the window count")
    parser.add_argument("--at-cap-bytes", type=int, help="byte cap of each rank, with the fixed tensors. Without a proof of the least KL, this is an error")
    parser.add_argument("--ladder-gb", type=lambda s: [float(x) for x in s.split(",")], help="bytes of all ranks, in 10^9 B, with commas")
    parser.add_argument("--json-out", type=Path, help="a new file for the report with each allocation. The standard output has no allocation")
    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True  # The pinned reader can be in the folder of the campaign.
    try:
        need(not (args.target and args.plan_inputs), "--target and --plan-inputs exclude each other")
        path = args.json_out and _new_file(args.json_out, args.source.parent, *filter(None, [args.probes_dir, args.plan_inputs and args.plan_inputs.parent]))
        doc = pareto_report(args)
        text = codec.text(doc | dict(points={k: {f: v for f, v in p.items() if f not in ("routed", "dense")} for k, p in doc["points"].items()}))
        if path:
            with path.open("xb") as file:
                file.write(encode_dsv41_json(doc))
    except (KeyError, TypeError, ValueError, OverflowError, OSError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")
    print(text)


if __name__ == "__main__":
    main()
