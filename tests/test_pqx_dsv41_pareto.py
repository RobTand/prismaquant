"""The KL and byte frontier of a probe-first DSV4.1 campaign (#6665). One core and 2 GiB.

The oracles do not use the code under test: an enumeration of every allocation with exact fractions, a dual in plain loops, and ``allocate_winners``."""
from fractions import Fraction
from functools import cache
import itertools
import json
import math
import time

import numpy as np
import pytest

from prismaquant import pqx_dsv41_dag as D, pqx_dsv41_pareto as P, pqx_dsv41_probe_select as S
from tests.dag_fixtures.pqx_dsv41_dag import pin, put
from tests.dag_fixtures.pqx_dsv41_v6 import reader, v6  # noqa: F401

URTQ1, MXL1 = False, True
SCOPE = dict(quantizable_params=1000)


def scope(q, fixed=0):
    return dict(SCOPE, fixed_resident=[fixed + r for r in range(q.size.shape[-1])] if fixed else [0] * q.size.shape[-1])


def make(loss, size, lattice, dense_loss=((0.0,),), dense_size=((0,),), fee=8, ranks=1):
    """A problem with the same bytes on each rank."""
    spread = lambda x: np.repeat(np.asarray(x, dtype=np.int64)[..., None], ranks, -1)
    return S.Problem(np.asarray(loss, dtype=float), spread(size), np.array(lattice), np.asarray(dense_loss, dtype=float), spread(dense_size), fee, np.zeros(ranks, dtype=np.int64))


def drawn(seed, ranks=1, *, skew=0, fee=40, layers=2, experts=3, rungs=4, blocks=2):
    """A random problem with refused cells. ``skew`` is the largest difference between its ranks for one option."""
    rng = np.random.default_rng(seed)
    size = np.repeat(np.sort(rng.integers(20, 400, (layers, experts, rungs)), 2)[..., None], ranks, -1)
    dense = np.repeat(np.sort(rng.integers(50, 300, (blocks, 3)), 1)[..., None], ranks, -1)
    if skew:
        size, dense = size + rng.integers(0, skew, size.shape), dense + rng.integers(0, skew, dense.shape)
    loss = -np.sort(-rng.random((layers, experts, rungs)), 2)
    loss[0, 1, 0] = loss[1, 2, 3] = np.inf
    return S.Problem(loss, size, rng.permutation([URTQ1, MXL1] * (rungs // 2)), -np.sort(-rng.random((blocks, 3)), 1), dense, fee, np.zeros(ranks, dtype=np.int64))


def crossing():
    """The first expert has its hull options in alternate codecs, and its two neighbours cost nothing in both codecs. So each step changes the map of the layer."""
    lattice, size = [URTQ1, MXL1, URTQ1, MXL1, URTQ1, MXL1], [100, 200, 300, 400, 500, 600]
    one = [32., 16., 8., 4., 2., 1.]
    idle = [0., 0.] + [math.inf] * 4
    three = [[9., 7., 4., 3.5, 1., .5], [8., 2., 1.5, 1., .75, .7], [3., 2.9, 1., .2, .1, 0.]]
    return make([[one, idle, idle], three], [[size, [0] * 6, [0] * 6], [size] * 3], lattice, fee=10)


def every_allocation(q):
    """``(bytes of all ranks, KL as a fraction)`` of each allocation, with one map for each codec that a layer uses."""
    L, E, R = q.loss.shape
    layers = []
    for l in range(L):
        cells = []
        for row in itertools.product(range(R), repeat=E):
            if all(math.isfinite(q.loss[l, e, r]) for e, r in enumerate(row)):
                maps = len({bool(q.lattice[r]) for r in row})
                cells.append((sum(int(q.size[l, e, r].sum()) for e, r in enumerate(row)) + maps * q.fee * q.size.shape[-1], sum(Fraction(q.loss[l, e, r]) for e, r in enumerate(row))))
        layers.append(cells)
    for d, row in enumerate(q.dense_loss):
        layers.append([(int(q.dense_size[d, j].sum()), Fraction(x)) for j, x in enumerate(row) if math.isfinite(x)])
    points = {0: Fraction(0)}
    for cells in layers:  # Only the best loss of each size can be in a better allocation.
        sums = {}
        for (a, x), (b, y) in itertools.product(points.items(), cells):
            sums[a + b] = min(sums.get(a + b, x + y), x + y)
        points = sums
    return sorted(points.items())


def vertices(points):
    """The lower convex hull in exact arithmetic."""
    hull = []
    for b, kl in points:
        if hull and kl >= hull[-1][1]:
            continue
        while len(hull) > 1 and (hull[-2][1] - hull[-1][1]) * (b - hull[-1][0]) <= (hull[-1][1] - kl) * (hull[-1][0] - hull[-2][0]):
            hull.pop()
        hull.append((b, kl))
    return hull


def dual(q, lam):
    """The least KL + lam * bytes, in plain loops."""
    out = []
    for l in range(len(q.loss)):
        best = {c: [min([x + lam * float(s.sum()) for x, s, k in zip(row, size, q.lattice) if k in c], default=math.inf) for row, size in zip(q.loss[l], q.size[l])]
                for c in ((URTQ1,), (MXL1,), (URTQ1, MXL1))}
        out.append(min(math.fsum(x) + len(c) * q.fee * q.size.shape[-1] * lam for c, x in best.items()))
    return math.fsum(out + [min(x + lam * float(s.sum()) for x, s in zip(row, size)) for row, size in zip(q.dense_loss, q.dense_size)])


CASES = {f"{r}-{s}": (s, r) for r in (1, 2) for s in range(8)} | {f"{r}-{s}-wide": (s, r) for r in (1, 2) for s in range(4)}  # "wide": 1 GiB more in each option.


def near_line(ranks, x=2 ** 30, eps=2. ** -24):
    """Three options one byte apart. In FP64 they have the same priced loss at ``lam = 1``, but the middle one is a vertex."""
    size = [[x, x - 1], [x, x], [x, x + 1]] if ranks == 2 else [[2 * x - 1], [2 * x], [2 * x + 1]]
    return S.Problem(np.array([[[2., 1 - eps, 0.]]]), np.array([[size]]), np.array([URTQ1, MXL1, URTQ1]), np.zeros((1, 1)), np.zeros((1, 1, ranks), dtype=np.int64), 8, np.zeros(ranks, dtype=np.int64))


EDGE = {
    "near line": lambda: near_line(1),
    "near line-tp2": lambda: near_line(2),
    "crossing": crossing,
    "crossing-tp2": lambda: make(crossing().loss, crossing().size[..., 0], crossing().lattice, fee=10, ranks=2),
    "one codec": lambda: make([[[3., 2., 1.]] * 2], [[[1, 2, 3], [5, 7, 8]]], [URTQ1] * 3),
    "one option": lambda: make([[[.5]] * 2], [[[7], [9]]], [MXL1]),
    "zero losses": lambda: make([[[0., 0., 0., 0.], [2., 1., 0., 0.]]], [[[4, 5, 6, 7]] * 2], [URTQ1, URTQ1, MXL1, MXL1]),
    "no fee": lambda: make([[[3., 2., 1., .5]] * 3], [[[10, 20, 30, 40]] * 3], [URTQ1, MXL1, URTQ1, MXL1], fee=0),
    "equal slopes": lambda: make([[[.875, .625, .375, .125]] * 3, [[.375, .25, .125, 0.]] * 3], [[[10, 20, 30, 40]] * 3] * 2, [URTQ1, URTQ1, MXL1, MXL1], [[.9375, .6875, .4375]], [[30, 40, 50]]),
    "equal bytes": lambda: make([[[3., 2., 2.5, 1.], [4., 4., 4., 4.]]], [[[10, 10, 10, 12], [9, 9, 8, 8]]], [URTQ1, MXL1, URTQ1, MXL1], [[2., 1.]], [[5, 5]]),
    "equal codecs": lambda: make([[[3., 1.1, 3., 1.1]] * 3], [[[10, 23, 10, 23]] * 3], [URTQ1, URTQ1, MXL1, MXL1]),
    "a refused codec": lambda: make([[[3., 2., math.inf, math.inf], [3., math.inf, 1., .5]]], [[[10, 20, 30, 40]] * 2], [URTQ1, URTQ1, MXL1, MXL1]),
}


def each(name):
    if name in EDGE:
        return EDGE[name]()
    q, more = drawn(*CASES[name], skew=9 * (CASES[name][0] % 2), fee=(5, 40, 300)[CASES[name][0] % 3]), 2 ** 30 if name.endswith("wide") else 0
    return S.Problem(**vars(q) | dict(size=q.size + more, dense_size=q.dense_size + more))


@cache
def allocations(name):
    return every_allocation(each(name))


@pytest.mark.parametrize("name", [*CASES, *EDGE])
def test_frontier_is_the_hull_of_every_allocation(name):
    q = each(name)
    frontier, points = P.pareto_frontier(q, **scope(q, fixed=17)), allocations(name)
    fixed, hull = sum(scope(q, fixed=17)["fixed_resident"]), vertices(points)
    assert frontier.total_bytes.tolist() == [b + fixed for b, _ in hull]
    assert frontier.predicted_kl.tolist() == [float(kl) for _, kl in hull]
    assert frontier.lam.tolist() == [float((x - y) / (b - a)) for (a, x), (b, y) in itertools.pairwise(hull)] + [0]
    assert (np.diff(frontier.lam) < 0).all()

    for m in range(len(frontier)):  # Each vertex has an allocation with its bytes, its loss and its codecs.
        point, row = frontier.point(m), frontier.row(m)
        assert (q.used(point.routed, point.dense) + frontier.fixed_resident).tolist() == list(point.resident_by_rank) == frontier.resident_by_rank[m].tolist()
        assert point.predicted_kl == q.total(point.routed, point.dense) == frontier.predicted_kl[m]
        codecs = [{bool(q.lattice[i]) for i in layer} for layer in point.routed]
        assert point.active_codec_maps == frontier.active_codec_maps[m] == sum(map(len, codecs)) and sum(point.experts_by_rung) == point.routed.size
        assert point.mxl1_experts == frontier.mxl1_experts[m] == sum(bool(q.lattice[i]) for i in point.routed.flat) == point.routed.size - point.urtq1_experts
        assert point.bpp == row["bpp"] == 8 * (point.total_bytes - fixed) / 1000 and point.dkl_per_gb == row["dkl_per_gb"] == frontier.lam[m] * 1e9
        assert frontier.urtq1_experts[m] == point.urtq1_experts and frontier.max_rank_imbalance_bytes[m] == point.max_rank_imbalance_bytes == row["max_rank_imbalance_bytes"]


LINE = [33.264, 29.502, 29.403, 27.621], [24, 62, 63, 81]  # Options on one line. After rounding, the second step has a larger slope than the first one.


@pytest.mark.parametrize("q", [
    make([[[.7, .5, .3, .1]] * 3, [[.3, .2, .1, 0.]] * 3], [[[10, 20, 30, 40]] * 3] * 2, [URTQ1, URTQ1, MXL1, MXL1], [[.9, .7, .5]], [[30, 40, 50]]),
    make([[LINE[0]]], [[LINE[1]]], [URTQ1] * 4), make([[[1.]]], [[[5]]], [MXL1], [LINE[0]], [LINE[1]])], ids=["tenths", "expert", "block"])
def test_slopes_that_differ_only_in_rounding_keep_each_vertex(q):
    """In FP64, .7 - .5, .5 - .3 and .3 - .1 are three numbers, so their allocations are vertices. Their slopes can have the same FP64 number."""
    frontier, hull = P.pareto_frontier(q, **scope(q)), vertices(every_allocation(q))
    assert frontier.total_bytes.tolist() == [b for b, _ in hull] and frontier.predicted_kl.tolist() == [float(kl) for _, kl in hull]
    assert frontier.lam.tolist() == [float((x - y) / (b - a)) for (a, x), (b, y) in itertools.pairwise(hull)] + [0]
    for m in range(len(frontier)):
        point = frontier.point(m)
        assert (point.total_bytes, point.predicted_kl) == (frontier.total_bytes[m], frontier.predicted_kl[m]) and 0 <= point.dual_gap <= math.ulp(point.predicted_kl)


@pytest.mark.parametrize("name", [*CASES, *EDGE])
def test_frontier_has_the_dual_of_the_relaxation_at_each_price(name):
    q, rng = each(name), np.random.default_rng(5)
    frontier, ranks = P.pareto_frontier(q, **scope(q)), q.size.shape[-1]
    knots = frontier.lam[:-1]
    prices = [*10 ** rng.uniform(-7, 2, 60), *knots, *np.nextafter(knots, 0), *np.nextafter(knots, 9), *(knots[1:] + knots[:-1]) / 2, 1e-12, 1e6]
    for lam in map(float, prices):
        mine = float((frontier.predicted_kl + lam * frontier.total_bytes).min())
        assert mine == pytest.approx(S._relax(q, [lam] * ranks)[0], rel=1e-12) == pytest.approx(dual(q, lam), rel=1e-12)
        point = P.pareto_point_at_lambda(q, lam, **scope(q))
        assert point.predicted_kl + lam * point.total_bytes == pytest.approx(mine, rel=1e-12) and point.lam == lam
    for m, (low, high) in enumerate(itertools.pairwise([*knots[::-1], 2 * max(knots, default=1)])):  # Inside an interval there is one optimum.
        m = len(frontier) - 2 - m
        point, same = P.pareto_point_at_lambda(q, (low + high) / 2, **scope(q)), frontier.point(m)
        assert (point.total_bytes, point.resident_by_rank, point.predicted_kl) == (same.total_bytes, same.resident_by_rank, same.predicted_kl)


def test_a_layer_can_change_its_codecs_more_than_twice():
    q = crossing()
    one = P.pareto_frontier(make(q.loss[:1], q.size[:1, ..., 0], q.lattice, fee=10), **scope(q))
    assert one.mxl1_experts.tolist() == [0, 3, 0, 3, 0, 3] and one.active_codec_maps.tolist() == [1] * 6  # Five changes of the one map.
    assert one.total_bytes.tolist() == [110, 210, 310, 410, 510, 610]
    assert set(P.pareto_frontier(q, **scope(q)).active_codec_maps.tolist()) == {2, 3}


@pytest.mark.parametrize("ranks", [1, 2])
def test_frontier_of_a_complete_model(ranks, capsys):
    """40 layers, 384 experts, 12 rungs and 600 dense blocks. The time is printed and not judged."""
    rng, rates, lattice = np.random.default_rng(6), np.array([.5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.25, 3.5, 3.75]), np.arange(12) > 6
    size = (35389440 * rates / 8 / ranks + np.where(lattice, 192, 148)).astype(np.int64) + 256 * rng.integers(0, 4, (40, 384, 12))
    loss = rng.lognormal(-13.5, 2, (40, 384, 1)) * 4. ** -rates * rng.lognormal(0, .12, (40, 384, 12))
    dense, steps = rng.integers(10 ** 5, 10 ** 7, (600, 1)), np.array([3, 3.5, 4, 5, 6, 8])
    q = make(loss, size, lattice, rng.lognormal(-11, 1.5, (600, 1)) * 4. ** -steps, (dense * steps).astype(np.int64), fee=8 * 384, ranks=ranks)
    start = time.perf_counter()
    frontier = P.pareto_frontier(q, **scope(q))
    with capsys.disabled():
        print(f"\ntp{ranks}: {len(frontier)} vertices of 15,360 experts and 600 blocks in {1e3 * (time.perf_counter() - start):.0f} ms")
    for lam in map(float, np.geomspace(frontier.lam[-2] / 2, frontier.lam[0] * 2, 12)):
        assert (frontier.predicted_kl + lam * frontier.total_bytes).min() == pytest.approx(S._relax(q, [lam] * ranks)[0], rel=1e-12, abs=0)
    for m in range(0, len(frontier), len(frontier) // 5):
        point = frontier.point(m)
        assert point.total_bytes == frontier.total_bytes[m] and point.predicted_kl == frontier.predicted_kl[m] and 0 <= point.dual_gap <= math.ulp(point.predicted_kl)
        assert (point.mxl1_experts, point.active_codec_maps) == (frontier.mxl1_experts[m], frontier.active_codec_maps[m])


@pytest.mark.parametrize("name", [f"{r}-{s}" for r in (1, 2) for s in (0, 2, 4, 6)] + ["crossing", "crossing-tp2", "equal slopes", "zero losses"])
def test_the_exact_allocation_has_the_loss_of_each_vertex(name):
    """These problems have the same bytes on each rank, so the cap of a rank is its share of a vertex."""
    q = each(name)
    ranks = q.size.shape[-1]
    same = dict(SCOPE, fixed_resident=[17] * ranks)
    frontier = P.pareto_frontier(q, **same)
    for m in range(len(frontier)):
        cap = int(frontier.resident_by_rank[m].max())
        point = P.pareto_point_at_cap(q, cap, **same)
        _, _, proof = S.allocate_winners(S.Problem(**vars(q) | dict(room=cap - frontier.fixed_resident)))
        assert proof["loss"] == frontier.predicted_kl[m] == point.predicted_kl and point.certificate == proof and proof["optimal"] and max(point.resident_by_rank) <= cap
        assert (point.lam, point.lam_high) == (frontier.lam[m], frontier._high(m))  # Each vertex is a kink.
        assert all(0 <= x.dual_gap <= math.ulp(x.predicted_kl) for x in (point, frontier.point(m))) and frontier.max_rank_imbalance_bytes[m] == 0


@pytest.mark.parametrize("seed", range(6))
def test_ranks_of_different_size_keep_a_valid_bound(seed):
    q = drawn(seed, 2, skew=60)
    frontier, unequal = P.pareto_frontier(q, **scope(q, fixed=17)), 0
    for m in range(len(frontier)):
        point = frontier.point(m)
        cap = max(point.resident_by_rank)
        proof = S.allocate_winners(S.Problem(**vars(q) | dict(room=cap - frontier.fixed_resident)))[2]
        assert proof["optimal"] and point.dual_bound <= proof["loss"] <= point.predicted_kl
        if point.lam:
            assert point.dual_bound == pytest.approx(S._relax(S.Problem(**vars(q) | dict(room=cap - frontier.fixed_resident)), [point.lam] * 2)[0], rel=1e-9)
        assert point.max_rank_imbalance_bytes == abs(point.resident_by_rank[0] - point.resident_by_rank[1]) and point.dual_gap == pytest.approx(point.lam * point.max_rank_imbalance_bytes, abs=1e-14)
        unequal += point.max_rank_imbalance_bytes > 0
    assert unequal


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("x,eps", [(2 ** 30, 2. ** -24), (2 ** 23, 2. ** -32)])
def test_bytes_that_all_options_share_hide_no_vertex(ranks, x, eps):
    q = near_line(ranks, x, eps)
    frontier, whole = P.pareto_frontier(q, **scope(q)), 2 * x + 8 * ranks
    assert frontier.total_bytes.tolist() == [whole - 1, whole, whole + 1] and frontier.lam.tolist() == [1 + eps, 1 - eps, 0] and frontier.predicted_kl.tolist() == [2, 1 - eps, 0]
    middle = P.pareto_point_at_lambda(q, 1, **scope(q))
    assert middle.predicted_kl == middle.dual_bound == frontier.point_at_bytes(whole)["kl_lower_bound"] == 1 - eps and frontier.point(0).dual_bound <= (1 - eps if ranks == 2 else 2)
    cap = P.pareto_point_at_cap(q, whole // ranks, **scope(q))
    assert cap.routed.tolist() == [[1]] and cap.certificate["optimal"] and cap.dual_bound == 1 - eps


@pytest.mark.parametrize("loss,size,cap,lam,high", [
    ([2., 0.], [[10, 9], [10, 13]], 19, .25, .25), ([2., 0.], [[10, 9], [10, 13]], 18, .25, math.inf), ([2., 0.], [[10, 9], [10, 11]], 18, .5, math.inf),
    ([12., 2., 0.], [[9, 9], [10, 9], [10, 11]], 18, .5, 5.5), ([12., 2., 0.], [[9, 9], [10, 9], [10, 11]], 19, 0, .5), ([12., 2., 0.], [[9], [10], [11]], 18, 2, 10)])
def test_price_at_a_cap_is_the_slope_of_the_relaxation(loss, size, cap, lam, high):
    """Inside an edge both prices are equal. At a kink they are those of its two sides. The price is for one byte of all ranks, so it is half of that for one byte on each of two ranks."""
    ranks = len(size[0])
    q = S.Problem(np.array([[loss]]), np.array([[size]]), np.array([URTQ1] * len(loss)), np.zeros((1, 1)), np.zeros((1, 1, ranks), dtype=np.int64), 8, np.zeros(ranks, dtype=np.int64))
    point = P.pareto_point_at_cap(q, cap, **scope(q))
    assert (point.lam, point.lam_high, point.dkl_per_gb) == (lam, high, lam * 1e9) and point.certificate["optimal"]


@pytest.mark.parametrize("ranks", [1, 2])
def test_a_cap_without_a_proof_is_an_error(ranks):
    q = make([[[1., 0.]]] * 5, [[[10, 20]]] * 5, [URTQ1, MXL1], ranks=ranks)
    with pytest.raises(ValueError, match="no proof of the least KL at 110 B: .*open codec maps.* relative gap is 0.4"):
        P.pareto_point_at_cap(q, 110, **scope(q))
    point = P.pareto_point_at_cap(q, 110, **scope(q), require_optimal=False)
    assert point.certificate["optimal"] is False and point.dual_bound <= 3 < point.predicted_kl and max(point.resident_by_rank) <= 110


def test_a_window_has_only_supported_vertices():
    """The allocation of 20 B has a smaller product, but it is above the hull. ``pareto_point_at_cap`` finds it."""
    q = make([[[3., 2.625, 2.]]], [[[10, 20, 30]]], [URTQ1, MXL1, URTQ1], fee=0)
    frontier = P.pareto_frontier(q, **scope(q))
    assert frontier.total_bytes.tolist() == [10, 30]
    for gamma in (1, 1e3, 1e308):  # A large gamma selects the fewest bytes, and never a vertex outside the window.
        assert P.pareto_point_at_elasticity(frontier, gamma, min_bytes=20, max_bytes=30).total_bytes == 30
        assert P.pareto_point_at_elasticity(frontier, gamma, max_bytes=20).total_bytes == 10 == P.pareto_point_at_elasticity(frontier, gamma).total_bytes
    with pytest.raises(ValueError, match="no vertex between 20 and 20"):
        P.pareto_point_at_elasticity(frontier, 1, min_bytes=20, max_bytes=20)
    assert P.pareto_point_at_cap(q, 20, **scope(q)).predicted_kl == 2.625
    zero = P.pareto_frontier(EDGE["zero losses"](), **scope(EDGE["zero losses"]()))
    for gamma in (1e-308, 1, 1e308):  # A KL of zero wins.
        assert P.pareto_point_at_elasticity(zero, gamma).predicted_kl == 0


def test_zero_bytes_have_no_elasticity_before_the_first_vertex():
    for loss in ([3., 1.], [3., 0.], [0., 0.]):
        q = make([[loss]], [[[0, 10]]], [URTQ1, MXL1], fee=0)
        frontier = P.pareto_frontier(q, **scope(q))
        row, point = frontier.row(0), frontier.point(0)
        assert row["total_bytes"] == 0 and row["elasticity_high"] is None is point.elasticity_high and row["elasticity_low"] == point.elasticity_low == (0 if loss[0] else None)


@pytest.mark.parametrize("gamma", [.01, .3, 1, 2.5, 20])
@pytest.mark.parametrize("name", ["1-0", "1-1", "2-2", "2-3", "crossing", "one option"])
def test_elasticity_has_the_least_product_of_all_allocations(name, gamma):
    q, fixed = each(name), 1000
    frontier, total = P.pareto_frontier(q, **scope(q, fixed)), sum(scope(q, fixed)["fixed_resident"])
    score = lambda size, kl: math.log(kl) + gamma * math.log(size)
    point = P.pareto_point_at_elasticity(frontier, gamma)
    best = score(point.total_bytes, point.predicted_kl)
    assert all(best <= score(b + total, kl) + 1e-12 for b, kl in allocations(name))  # Not only the vertices.
    assert point.elasticity_low <= gamma * (1 + 1e-12) and gamma <= point.elasticity_high * (1 + 1e-12)
    again = P.pareto_point_at_elasticity(q, gamma, **scope(q, fixed))
    assert (again.total_bytes, again.predicted_kl) == (point.total_bytes, point.predicted_kl)
    size, kl = frontier.total_bytes.tolist(), frontier.predicted_kl.tolist()
    for low, high in itertools.combinations_with_replacement(size, 2):
        inside = P.pareto_point_at_elasticity(frontier, gamma, min_bytes=low, max_bytes=high)
        assert low <= inside.total_bytes <= high and score(inside.total_bytes, inside.predicted_kl) <= min(score(b, x) for b, x in zip(size, kl) if low <= b <= high) + 1e-12


def test_elasticity_with_a_zero_loss_and_invalid_requests():
    q = EDGE["zero losses"]()
    frontier = P.pareto_frontier(q, **scope(q, 50))
    point = P.pareto_point_at_elasticity(frontier, 3)
    assert point.predicted_kl == 0 == frontier.predicted_kl[-1] and point.total_bytes == frontier.total_bytes[-1] == min(b for b, kl in every_allocation(q) if kl == 0) + 50
    assert point.elasticity_low is None is point.elasticity_high and point.lam == 0
    assert P.pareto_point_at_elasticity(frontier, 3, max_bytes=point.total_bytes - 1).predicted_kl > 0
    for gamma in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError, match="positive and finite"):
            P.pareto_point_at_elasticity(frontier, gamma)
    with pytest.raises(ValueError, match="no vertex between"):
        P.pareto_point_at_elasticity(frontier, 1, min_bytes=point.total_bytes + 1)
    with pytest.raises(ValueError, match="its own fixed bytes"):
        P.pareto_point_at_elasticity(frontier, 1, **scope(q))


@pytest.mark.parametrize("name", ["1-0", "2-1", "1-2-wide", "2-3-wide", "near line", "near line-tp2"])
def test_ladder_brackets_each_size(name):
    q = each(name)
    frontier, points = P.pareto_frontier(q, **scope(q)), every_allocation(q)
    size = frontier.total_bytes.tolist()
    targets = [*size, *(n + 1 for n in size), *((a + b) // 2 for a, b in itertools.pairwise(size)), size[-1] * 2]
    for target, row in zip(targets, frontier.summary_ladder(targets), strict=True):
        assert row["target_bytes"] == target and row["total_bytes"] == max(n for n in size if n <= target)
        assert row["next"] is None if target >= size[-1] else row["next"]["total_bytes"] == min(n for n in size if n > target)
        best = min(kl for b, kl in points if b <= target)  # A fraction, and no comparison has a tolerance.
        assert row["kl_lower_bound"] <= best and float(best) <= row["predicted_kl"]
        assert row["dual_gap"] == row["predicted_kl"] - row["kl_lower_bound"] >= 0 and row["cap_basis"] == "total_bytes" and (target not in size or row["dual_gap"] <= math.ulp(row["predicted_kl"]))
        assert row["elasticity_low"] == (pytest.approx(row["total_bytes"] * row["dkl_per_gb"] / 1e9 / row["predicted_kl"], rel=1e-14) if row["predicted_kl"] else None)
    with pytest.raises(ValueError, match="the smallest allocation has"):
        frontier.point_at_bytes(size[0] - 1)


def on_an_edge():
    """Vertices of 18 and 28 B. The allocation of 23 B has a KL of 1 and is on their edge."""
    return P.pareto_frontier(make([[[2., 1., 0.]]], [[[10, 15, 20]]], [URTQ1] * 3), **SCOPE, fixed_resident=[0])


def both_ladders(frontier, target):
    return frontier.point_at_bytes(target), *frontier.summary_ladder([target])


@pytest.mark.parametrize("kind", [int, np.int64, np.uint64, np.uint32])
def test_a_numpy_byte_target_has_the_bound_of_the_python_integer(kind):
    for row in both_ladders(on_an_edge(), kind(23)):
        assert row["total_bytes"] == 18 and row["kl_lower_bound"] == 1 and row["dual_gap"] == 1 and type(row["target_bytes"]) is int and row["target_bytes"] == 23


@pytest.mark.parametrize("target", [np.uint64(2 ** 63), 10 ** 20])
def test_a_byte_target_above_int64_gives_the_last_vertex(target):
    for row in both_ladders(on_an_edge(), target):
        assert row["total_bytes"] == 28 and row["next"] is None and row["dual_gap"] >= 0 and type(row["target_bytes"]) is int and row["target_bytes"] == int(target)


@pytest.mark.parametrize("target", [33., np.float64(33), True, np.True_])
def test_a_byte_target_that_is_not_an_integer_is_refused(target):
    frontier = on_an_edge()
    for run in (frontier.point_at_bytes, lambda n: frontier.summary_ladder([n]), lambda n: P.pareto_point_at_cap(frontier.problem, n, **SCOPE, fixed_resident=[0])):
        with pytest.raises(TypeError):
            run(target)


def test_invalid_problems_and_requests_are_refused():
    q = drawn(0)
    everything = (P.pareto_frontier, lambda q, **k: P.pareto_point_at_lambda(q, 1e-3, **k), lambda q, **k: P.pareto_point_at_cap(q, 10 ** 6, **k))
    lost, dense, bad = (x.copy() for x in (q.loss, q.dense_loss, q.loss))
    lost[1, 1], dense[0], bad[0, 0, 0] = np.inf, np.inf, np.nan
    for run in everything:
        for change, message in ((dict(loss=lost), "without an admitted option"), (dict(dense_loss=dense), "without an admitted option"), (dict(loss=bad), "not a number"), (dict(loss=-q.loss), "negative")):
            with pytest.raises(ValueError, match=message):
                run(S.Problem(**vars(q) | change), **scope(q))
        for change, message in ((dict(fixed_resident=[0, 0]), "each rank"), (dict(fixed_resident=[-1]), "each rank"), (dict(quantizable_params=0), "positive integer")):
            with pytest.raises(ValueError, match=message):
                run(q, **scope(q) | change)
    with pytest.raises(ValueError, match="no finite price"):
        P.pareto_point_at_lambda(make([[[1., 0.]]], [[[2 ** 40, 2 ** 41]]], [URTQ1] * 2), 1e298, **SCOPE, fixed_resident=[0])
    for lam in (0, -1e-9, math.inf, math.nan, 1e308):
        with pytest.raises(ValueError, match="positive and finite"):
            P.pareto_point_at_lambda(q, lam, **scope(q))
    with pytest.raises(ValueError, match="exceed the byte cap"):
        P.pareto_point_at_cap(q, int(P.pareto_frontier(q, **scope(q)).total_bytes[0]) - 1, **scope(q))
    with pytest.raises(ValueError, match="1 ranks, and the topology is tp2"):
        P.pareto_frontier(q, topology="tp2", **scope(q))


def test_command_reads_a_sealed_selection_and_a_recipe_and_writes_nothing_there(v6, capsys, monkeypatch, tmp_path_factory):  # noqa: F811
    end = v6.run("dsv41_select")
    assert end["reason"] == "VERIFIED"
    outputs = D.read(end["attempts"]["dsv41_select"]["pin"]["path"])["outputs"]
    selection, out, recipe = outputs["selection"]["path"], v6.root / "out", v6.recipe()
    chosen = D.read(selection)["targets"]
    before = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in v6.root.rglob("*") if p.is_file()}
    reports = tmp_path_factory.mktemp("pareto-documents")  # Outside the folder of the recipe.

    def call(*args, name=None):
        P.main([str(a) for a in args] + (["--json-out", str(reports / name)] if name else []))
        doc = json.loads(capsys.readouterr().out)
        assert all("routed" not in p for p in doc["points"].values())
        return D.load_dsv41_json(reports / name)[0] if name else doc

    def refused(message, *args):
        with pytest.raises(SystemExit) as stop:
            P.main([str(a) for a in args])
        assert stop.value.code == 2 and message in capsys.readouterr().err

    for name, topology in (("one", "tp1"), ("two", "tp2")):  # The cap of the campaign gives its sealed allocation.
        target, cap = chosen[name], v6.policy["targets"][name]["cap_bytes"]
        doc = call(selection, "--target", name, "--at-cap-bytes", cap, name=f"{name}.json")
        point = doc["points"]["at_cap"]
        assert all(point[k] == target[k] for k in ("predicted_kl", "resident_by_rank", "experts_by_rung", "routed", "dense", "certificate"))
        assert doc["topology"] == topology and doc["source"] == dict(pin(selection), sealed=True) and doc["fixed_resident"] == v6.release[topology]["fixed_resident"]
        other = call(selection, "--plan-inputs", v6.root / topology / "plan_inputs.json", "--topology", topology, "--at-cap-bytes", cap, name=f"{name}-plan.json")
        open_ = call(recipe, "--probes-dir", out, "--target", name, "--at-cap-bytes", cap, name=f"{name}-recipe.json")
        assert other["points"] == open_["points"] == doc["points"] and open_["source"]["sealed"] is False and other["target"] is None

    summary = call(selection, "--target", "two")["frontier"]
    low, high = summary["smallest"]["total_bytes"], summary["largest"]["total_bytes"]
    doc = call(selection, "--target", "two", "--at-lambda", 1e-4, "--at-elasticity", 2, "--min-gb", low / 1e9, "--max-gb", high / 1e9, "--ladder-gb", f"{low / 1e9},{high / 1e9}")
    assert [r["total_bytes"] for r in doc["ladder"]] == [low, high] and doc["points"].keys() == {"at_lambda", "at_elasticity"} and doc["ladder"][1]["next"] is None
    assert doc["points"]["at_lambda"]["dkl_per_gb"] == pytest.approx(1e5) and summary["smallest"]["elasticity_high"] is None

    assert doc["points"]["at_elasticity"]["window_scope"] == "supported_vertices" and all(r["cap_basis"] == "total_bytes" and 0 <= r["dual_gap"] for r in doc["ladder"])
    assert call(selection, "--target", "two", "--at-elasticity", 2)["points"]["at_elasticity"]["window_scope"] == "all_allocations"
    steep = call(selection, "--target", "two", "--at-elasticity", 1e308, "--min-gb", high / 1e9, "--max-gb", high / 1e9)["points"]["at_elasticity"]
    assert steep["total_bytes"] == high and steep["lam"] == 0 < steep["lam_high"]
    with pytest.raises(SystemExit):
        P.main(["--help"])
    assert " ".join(capsys.readouterr().out.split()).count("supported") == 3

    for lam in (1e308, 1e302):
        refused("finite", selection, "--target", "one", "--at-lambda", lam)
    refused("OverflowError", selection, "--target", "one", "--ladder-gb", "inf")
    with monkeypatch.context() as patch:
        patch.setattr(P, "allocate_winners", lambda q: (lambda a, b, proof: (a, b, proof | dict(optimal=False, refusal="a limit", relative_gap=.4)))(*S.allocate_winners(q)))
        refused("no proof of the least KL", selection, "--target", "one", "--at-cap-bytes", v6.policy["targets"]["one"]["cap_bytes"], "--json-out", reports / "none.json")
    assert not (reports / "none.json").exists()
    refused("--target is one of", selection)
    refused("the folder of a campaign is read-only", selection, "--target", "one", "--json-out", out / "new.json")
    refused("FileExistsError", selection, "--target", "one", "--json-out", reports / "one.json")
    refused("has the topology tp1", selection, "--target", "one", "--topology", "tp2")
    refused("need --at-elasticity", selection, "--target", "one", "--min-gb", 1)
    refused("each layer and codec", recipe, "--probes-dir", reports, "--target", "one")
    twice = reports / "probes"
    for i, samples in enumerate((1, 2)):
        doc = D.read(D.read(selection)["inputs"]["probes"]["L00-mxl1"]["path"])
        doc["experts"]["0"]["samples"] = samples
        (twice / str(i)).mkdir(parents=True)
        put(twice / str(i) / "probe.json", doc)
    refused("two different probes of L00-mxl1", recipe, "--probes-dir", twice, "--target", "one")
    refused("not a probe selection", recipe)
    monkeypatch.setattr(P, "price_from_probes", lambda *a: (lambda p: S.Prices(p.routed * 2, p.factor, p.planes, p.shapes, p.wave1))(S.price_from_probes(*a)))
    refused("the pinned probes give other prices", selection, "--target", "one")
    assert {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in v6.root.rglob("*") if p.is_file()} == before
