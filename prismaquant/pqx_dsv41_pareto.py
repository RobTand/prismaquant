"""The exact frontier of predicted KL against resident bytes of a probe-first DSV4.1 campaign, and single points on it (#6665).

``Problem`` of ``pqx_dsv41_probe_select`` has one option for each expert and each dense block, and one map for each codec that a layer uses. At the price
``lam`` of one byte, the least ``KL + lam * bytes`` is a sum over the layers and the blocks. Each term is the least of some straight lines in ``lam``.
So each vertex of the lower convex hull of all allocations is at a breakpoint of one term, and one sort of the breakpoints gives the complete frontier.

* The steps of an expert or a dense block are the edges of the lower convex hull of its options.
* A layer has three paths: URTQ1 alone, MXL1 alone and both. Each codec in use adds one map. A layer can change its path any number of times.
* The bytes are those of all ranks together, as in ``_relax`` with one ``lam`` for each rank. If the ranks of a point differ, its ``dual_bound`` is the bound
  for the cap of its largest rank. ``pareto_point_at_cap`` solves the cap of each rank.
* Bytes are exact integers. Losses and prices are FP64. The loss of a frontier vertex is a sum of positive terms, and a zero loss stays zero.

The module only reads a campaign. It is not a stage of the fleet DAG, and no stage reads its output."""
import argparse
from dataclasses import dataclass, replace
from itertools import combinations
import math
from operator import index
from pathlib import Path
import sys

import numpy as np

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .pqx_dsv41_pool import encode_dsv41_json, load_dsv41_json, need
from .pqx_dsv41_probe_select import SELECTION, Problem, _relax, allocate_winners, check_target, make_problem, menu_rungs, price_from_probes, use_reader

REPORT = "dsv41.pareto_report.v1"


# ---- one point -----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ParetoPoint:
    """One allocation. ``lam`` is the KL in nats that one more byte saves, and ``lam_high`` is the KL that the last byte saved."""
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
    """``-d ln(KL) / d ln(bytes)``. A KL of zero has none."""
    return size * lam / kl if kl else None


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


def _pareto_point(q, routed, dense, lam, lam_high, fixed, params, **proved):
    """The record of an allocation that is optimal at ``lam``, or that has its own proof."""
    held, kl, mine = q.used(routed, dense) + fixed, q.total(routed, dense), q.lattice[routed]
    proved = dict(dual_bound=kl - lam * int((held.max() - held).sum())) | proved
    return ParetoPoint(
        lam=lam, lam_high=lam_high, resident_by_rank=tuple(held.tolist()), predicted_kl=kl, bpp=_resident_bpp(int(held.sum()), fixed, params), routed=routed, dense=dense,
        mxl1_experts=int(mine.sum()), active_codec_maps=int(mine.any(1).sum() + (~mine).any(1).sum()),
        experts_by_rung=tuple(np.bincount(routed.ravel(), minlength=len(q.lattice)).tolist()), **proved)


def pareto_point_at_lambda(problem, lam, *, fixed_resident, quantizable_params):
    """The allocation of least ``KL + lam * bytes``, in closed form and without a frontier."""
    fixed, lam = _scope(problem, fixed_resident, quantizable_params), float(lam)
    need(math.isfinite(lam) and lam > 0, "the price of a byte is positive and finite. At zero, the bytes of a point are not unique")
    return _pareto_point(problem, *_relax(problem, [lam] * len(fixed), reduced=False), lam, lam, fixed, quantizable_params)


def pareto_point_at_cap(problem, cap_bytes, *, fixed_resident, quantizable_params):
    """The least KL with at most ``cap_bytes`` on each rank, from ``allocate_winners``. ``lam`` is the KL that one more byte saves, as a mean over the ranks."""
    fixed = _scope(problem, fixed_resident, quantizable_params)
    routed, dense, proof = allocate_winners(replace(problem, room=index(cap_bytes) - fixed))
    lam = math.fsum(proof["multipliers"]) / len(fixed)
    return _pareto_point(problem, routed, dense, lam, lam, fixed, quantizable_params, dual_bound=min(proof["lagrange_bound"], proof["loss"]), certificate=proof)


# ---- the frontier --------------------------------------------------------------------------------------------------------


def _hulls(loss, size):
    """``(first option [N], item, old option, new option, slope)``: the steps along the lower convex hull of each row of ``loss [N, J]`` over ``size [N, J]``.

    A step takes the option that saves the most loss for each byte, so no dominated option is on the path. Steps of equal slope are one edge, and the frontier
    merges them. An infinite loss is a refused option. The steps of an item are in order, and its slopes do not increase, also after rounding."""
    least = np.where(np.isfinite(loss), size, np.iinfo(np.int64).max).min(1, keepdims=True)
    at = first = np.where(size == least, loss, np.inf).argmin(1)
    rows, top = np.arange(len(loss)), np.full(len(loss), np.inf)
    steps = [(rows[:0], at[:0], at[:0], top[:0])]
    while rows.size:
        gain, more = loss[rows, at][:, None] - loss[rows], size[rows] - size[rows, at][:, None]
        slope = np.divide(gain, more, out=np.zeros_like(gain), where=(gain > 0) & (more > 0))
        new = slope.argmax(1)
        top = np.minimum(top, slope[np.arange(len(new)), new])
        go = top > 0
        steps.append((rows[go], at[go], new[go], top[go]))
        rows, _, at, top = steps[-1]
    return first, *map(np.concatenate, zip(*steps))


def _after(first, item, new):
    """The option of each item after some steps in order. The last step of an item counts."""
    out = first.copy()
    item, last = np.unique(item[::-1], return_index=True)
    out[item] = new[::-1][last]
    return out


def _prefix_states(start, change, gain, end):
    """The state after each step from ``start``, and the loss that each state has above its last one, ``end``. All gains are positive, so no digit cancels."""
    return np.concatenate([start[None], start + np.cumsum(change, 0)]), end + np.append(np.cumsum(gain[::-1])[::-1], 0.0)


@dataclass(frozen=True)
class _Path:
    """The steps of the experts of one layer with one set of codecs, by decreasing slope."""
    first: np.ndarray  # [E]
    expert: np.ndarray
    new: np.ndarray
    slope: np.ndarray
    state: np.ndarray  # [steps + 1, ranks + 2]: the bytes of each rank with the maps, the MXL1 experts and the maps.
    loss: np.ndarray  # [steps + 1]


def _paths(q):
    """``{layer: [path]}`` for URTQ1 alone, MXL1 alone and both, where each expert has an option."""
    (L, E, R, ranks), out = q.size.shape, {l: [] for l in range(len(q.size))}
    total = q.size.sum(-1)
    for codecs in (~q.lattice, q.lattice, np.ones_like(q.lattice)):
        masked = np.where(codecs, q.loss, np.inf)
        layers = np.flatnonzero(np.isfinite(masked).any(2).all(1))
        loss, size = masked[layers].reshape(-1, R), q.size[layers].reshape(-1, R, ranks)
        first, item, old, new, slope = _hulls(loss, total[layers].reshape(-1, R))
        order = np.lexsort((-slope, item // E))  # A stable sort, so the steps of an expert stay in order.
        item, old, new, slope = item[order], old[order], new[order], slope[order]
        change = np.column_stack([size[item, new] - size[item, old], q.lattice[new].astype(np.int64) - q.lattice[old]])
        gain, cuts = loss[item, old] - loss[item, new], np.searchsorted(item // E, np.arange(len(layers) + 1))
        for i, l in enumerate(layers.tolist()):
            own, steps, mine = np.arange(i * E, (i + 1) * E), slice(cuts[i], cuts[i + 1]), first[i * E:(i + 1) * E]
            state, kl = _prefix_states(np.append(size[own, mine].sum(0), q.lattice[mine].sum()), change[steps], gain[steps], math.fsum(loss[own].min(1).tolist()))
            maps = (state[:, -1:] > 0).astype(np.int64) + (state[:, -1:] < E)
            out[l].append(_Path(mine, item[steps] - i * E, new[steps], slope[steps], np.hstack([state[:, :-1] + q.fee * maps, state[:, -1:], maps]), kl))
    return out


def _inside(knots):
    """One price in each interval between the ``knots``, from zero to infinity."""
    return np.concatenate([knots[:1] / 2, (knots[1:] + knots[:-1]) / 2, 2 * knots[-1:]]) if knots.size else np.ones(1)


@dataclass(frozen=True)
class _Layer:
    """The vertices of one layer, by increasing bytes: the lower envelope of its paths."""
    paths: list
    slope: np.ndarray  # The price at which the layer moves to the vertex, infinite for the first one.
    path: np.ndarray
    step: np.ndarray
    state: np.ndarray
    loss: np.ndarray

    def choice(self, lam):
        """The option of each expert after all moves with a slope of at least ``lam``."""
        v = np.count_nonzero(self.slope >= lam) - 1
        path, k = self.paths[self.path[v]], self.step[v]
        return _after(path.first, path.expert[:k], path.new[:k])


def _least_path(paths):
    """The least of the paths at each price. Between two slopes each path is one straight line, so each change of the best path is at a crossing of two lines.
    With every crossing as a knot, one price inside each interval gives its vertex. So the number of changes has no limit."""
    state, loss = (np.concatenate([getattr(p, k) for p in paths]) for k in ("state", "loss"))
    size, start = state[:, :-2].sum(1), np.cumsum([0, *(len(p.loss) for p in paths[:-1])])

    def rows(lam):
        """The row of ``state`` that each path has at each price."""
        return np.stack([n + np.searchsorted(-p.slope, -lam, side="right") for n, p in zip(start, paths)])

    knots = np.unique(np.concatenate([p.slope for p in paths]))
    at, low, high = rows(_inside(knots)), np.append(0.0, knots), np.append(knots, np.inf)
    for a, b in combinations(at, 2):
        more = size[b] - size[a]
        cross = np.divide(loss[a] - loss[b], more, out=np.zeros(len(more)), where=more != 0)
        knots = np.append(knots, cross[(low < cross) & (cross < high)])
    knots = np.unique(knots)
    lam = _inside(knots)
    at = rows(lam)
    best = (loss[at] + lam * size[at]).argmin(0)
    best, at = best[::-1], at[best, np.arange(len(lam))][::-1]  # From the largest price to the smallest one.
    loss, size = loss[at], size[at]
    # Rounding can put two equal lines in the wrong order. A vertex has more bytes and less loss than all before it.
    keep = np.append(True, (size[1:] > np.maximum.accumulate(size)[:-1]) & (loss[1:] < np.minimum.accumulate(loss)[:-1]))
    best, at = best[keep], at[keep]
    return _Layer(paths, np.append(np.inf, knots[::-1])[keep], best, at - start[best], state[at], loss[keep])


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

    def point(self, m):
        """The allocation of vertex ``m``."""
        m = range(len(self))[m]
        high, (first, item, _, new, slope) = self._high(m), self.dense_steps
        routed, moved = np.stack([layer.choice(high) for layer in self.layers]), slope >= high
        return _pareto_point(self.problem, routed, _after(first, item[moved], new[moved]), float(self.lam[m]), high, self.fixed_resident, self.quantizable_params)

    def row(self, m):
        """The numbers of vertex ``m``, without its allocation."""
        size, kl, lam, experts = int(self.total_bytes[m]), float(self.predicted_kl[m]), float(self.lam[m]), self.problem.loss[..., 0].size
        return dict(vertex=m, total_bytes=size, resident_by_rank=self.resident_by_rank[m].tolist(), predicted_kl=kl, bpp=_resident_bpp(size, self.fixed_resident, self.quantizable_params),
                    dkl_per_gb=lam * 1e9, elasticity_low=_elasticity(size, lam, kl), elasticity_high=_elasticity(size, self._high(m), kl), mxl1_experts=int(self.mxl1_experts[m]),
                    mxl1_share=int(self.mxl1_experts[m]) / experts, active_codec_maps=int(self.active_codec_maps[m]), max_rank_imbalance_bytes=int(np.ptp(self.resident_by_rank[m])))

    def point_at_bytes(self, total_bytes):
        """The vertices on both sides of ``total_bytes``, by one binary search. No allocation of that size has a KL below ``kl_lower_bound``."""
        m = int(np.searchsorted(self.total_bytes, total_bytes, side="right")) - 1
        need(m >= 0, f"the smallest allocation has {self.total_bytes[0]} B, more than {total_bytes} B")
        below = self.row(m)
        return dict(target_bytes=total_bytes, **below, kl_lower_bound=below["predicted_kl"] - float(self.lam[m]) * (total_bytes - below["total_bytes"]),
                    next=self.row(m + 1) if m + 1 < len(self) else None)

    def summary_ladder(self, byte_targets):
        return [self.point_at_bytes(n) for n in byte_targets]


def pareto_frontier(problem, *, fixed_resident, quantizable_params, topology=None):
    """The complete frontier of ``problem`` over the bytes of all ranks. Its ``room`` has no effect."""
    q, fixed = problem, _scope(problem, fixed_resident, quantizable_params)
    ranks = len(fixed)
    need(topology in (None, f"tp{ranks}"), f"the problem has {ranks} ranks, and the topology is {topology}")
    layers = [_least_path(paths) for paths in _paths(q).values()]
    dense = first, item, old, new, slope = _hulls(q.dense_loss, q.dense_size.sum(-1))
    blocks = np.arange(len(first))
    change = np.concatenate([np.pad(q.dense_size[item, new] - q.dense_size[item, old], ((0, 0), (0, 2))), *(np.diff(x.state, axis=0) for x in layers)])
    gain = np.concatenate([q.dense_loss[item, old] - q.dense_loss[item, new], *(-np.diff(x.loss) for x in layers)])
    slope = np.concatenate([slope, *(x.slope[1:] for x in layers)])
    order = np.argsort(-slope, kind="stable")
    start = np.append(q.dense_size[blocks, first].sum(0) + fixed, (0, 0)) + sum(x.state[0] for x in layers)
    state, kl = _prefix_states(start, change[order], gain[order], math.fsum([*q.dense_loss.min(1).tolist(), *(float(x.loss[-1]) for x in layers)]))
    lam = np.append(slope[order], 0.0)
    vertex = np.append(True, lam[1:] != lam[:-1])  # Inside a group of equal slopes, a state is on an edge.
    state = state[vertex]
    return ParetoFrontier(q, fixed, quantizable_params, f"tp{ranks}", lam[vertex], kl[vertex], state[:, :ranks], state[:, :ranks].sum(1), state[:, ranks], state[:, ranks + 1], layers, dense)


def pareto_point_at_elasticity(source, gamma, *, min_bytes=None, max_bytes=None, **scope):
    """The vertex of least ``KL * bytes ** gamma``, so 1% more bytes save about ``gamma`` % of the KL there. ``source`` is a frontier, or a problem and its ``scope``.

    ``ln(KL) + gamma * ln(bytes)`` is concave on each edge of the hull, and each allocation is on or above the hull. So without a window no allocation at all has
    a smaller product. With a window, no vertex inside it has one. A KL of zero wins at its smallest size."""
    need(math.isfinite(gamma) and gamma > 0, "the elasticity is positive and finite")
    need(not (scope and isinstance(source, ParetoFrontier)), "a frontier has its own fixed bytes and parameters")
    frontier = source if isinstance(source, ParetoFrontier) else pareto_frontier(source, **scope)
    size = frontier.total_bytes
    inside = (size >= (0 if min_bytes is None else min_bytes)) & (size <= (math.inf if max_bytes is None else max_bytes))
    need(inside.any(), f"no vertex between {min_bytes} and {max_bytes} B. The frontier has {size[0]} to {size[-1]} B")
    with np.errstate(divide="ignore"):
        score = np.log(frontier.predicted_kl) + gamma * np.log(size)
    return frontier.point(int(np.where(inside, score, np.inf).argmin()))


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
    return {k: getattr(point, k) for k in keys} | {k: finite(getattr(point, k)) for k in ("elasticity_low", "elasticity_high")} | dict(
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
    return out | dict(points={k: _named_point(p, plan, blocks) for k, p in points.items()})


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
    parser.add_argument("--at-elasticity", type=float, help="gamma of the least KL * bytes ** gamma")
    parser.add_argument("--min-gb", type=float, help="least bytes of all ranks for --at-elasticity, in 10^9 B")
    parser.add_argument("--max-gb", type=float, help="most bytes of all ranks for --at-elasticity, in 10^9 B")
    parser.add_argument("--at-cap-bytes", type=int, help="byte cap of each rank, with the fixed tensors")
    parser.add_argument("--ladder-gb", type=lambda s: [float(x) for x in s.split(",")], help="bytes of all ranks, in 10^9 B, with commas")
    parser.add_argument("--json-out", type=Path, help="a new file for the report with each allocation. The standard output has no allocation")
    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True  # The pinned reader can be in the folder of the campaign.
    try:
        need(not (args.target and args.plan_inputs), "--target and --plan-inputs exclude each other")
        path = args.json_out and _new_file(args.json_out, args.source.parent, *filter(None, [args.probes_dir, args.plan_inputs and args.plan_inputs.parent]))
        doc = pareto_report(args)
        if path:
            with path.open("xb") as file:
                file.write(encode_dsv41_json(doc))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(f"{type(exc).__name__}: {exc}")
    print(codec.text(doc | dict(points={k: {f: v for f, v in p.items() if f not in ("routed", "dense")} for k, p in doc["points"].items()})))


if __name__ == "__main__":
    main()
