"""Routed candidate curves for non-affine expert prices. All resource coordinates are integer bytes."""
from bisect import bisect_left
from collections import Counter
from fractions import Fraction

from .pact_exact_v2 import exact_column


def _lower_hull(row, project):
    """Adjacent vertices give the improvements in order of decreasing loss saved per byte."""
    hull = []
    for x, y, k in sorted((project(res), loss, k) for k, (loss, res) in row.items()):
        if hull and (x == hull[-1][0] or y >= hull[-1][1]):
            continue
        while len(hull) >= 2:
            a, b, _ = hull[-2]
            c, d, _ = hull[-1]
            if (b-d)*(x-c) > (d-y)*(c-a):
                break
            hull.pop()
        hull.append((x, y, k))
    return hull


def _sort_marginals(moves):
    """Sort (loss change, bytes, expert, ...) exactly, with integer comparisons.

    For positive denominators at most D, two different ratios differ by at least 1/D².
    Flooring their products with D² thus preserves strict order and leaves exact ties intact.
    """
    scale = max((m[1] for m in moves), default=1)**2
    moves.sort(key=lambda m: (m[0]*scale // m[1], *m[2:]))


def _skyline(points):
    """Sweep rank zero. A prefix minimum over rank one removes dominated points in O(n log n)."""
    keys = sorted({res[-1] for res in points})
    tree = [None] * (len(keys) + 1)
    for res, (loss, tag) in sorted(points.items()):
        i = pos = bisect_left(keys, res[-1]) + 1
        while i and (tree[i] is None or tree[i] > loss):
            i -= i & -i
        if i:
            continue
        yield tag, loss, res
        while pos < len(tree):
            if tree[pos] is None or loss < tree[pos]:
                tree[pos] = loss
            pos += pos & -pos


class RoutedCurve:
    """One sweep per rank and one for their sum. Store a path as moves, never a copy of each assignment."""

    def __init__(self, experts, menus, formats, table_bytes):
        self.layers = [e[0] for e in experts]
        self.codec = {q: fmt.partition("_")[0] for fmt, q in formats.items()}
        self.table = table_bytes  # {(layer, codec): bytes of the global expert map of its plan}
        blocks = [menus[e][0][1] for e in experts]
        ticks, self.scale = exact_column(o["loss"] for menu in blocks for o in menu)
        prices = iter(ticks)
        self.rows = [{formats[next(iter(o["assignment"].values()))]: (next(prices), tuple(o["resident_bytes"]))
                      for o in menu} for menu in blocks]
        self.paths, points = [], {}
        degree = len(next(iter(self.rows[0].values()))[1])
        self.ranks = range(degree)
        self.stride = len(ticks) + 1
        self._sweep(sum, points)
        if degree == 2 and any(a != b for row in self.rows for _, (a, b) in row.values()):
            for r in self.ranks:
                self._sweep(lambda v, r=r: v[r], points)
        self.points = tuple(_skyline(points))

    def _totals(self, picks):
        counts = Counter((layer, self.codec[q]) for layer, q in zip(self.layers, picks))
        maps = sum(self.table[plan] for plan in counts)
        options = [row[q] for row, q in zip(self.rows, picks)]
        return counts, sum(loss for loss, _ in options), [maps + sum(res[r] for _, res in options) for r in self.ranks]

    def _change(self, e, old, new, counts):
        """``(experts that each plan gains, byte change of each rank)``. The first expert of a plan adds its map, and the last one frees it."""
        a, b = ((self.layers[e], self.codec[q]) for q in (old, new))
        fee = 0 if a == b else self.table[b] * (not counts[b]) - self.table[a] * (counts[a] == 1)
        x, y = self.rows[e][old][1], self.rows[e][new][1]
        return ({} if a == b else {a: -1, b: 1}), [y[r] - x[r] + fee for r in self.ranks]

    def _sweep(self, project, points):
        initial, moves = [], []
        for e, row in enumerate(self.rows):
            hull = _lower_hull(row, project)
            initial.append(hull[0][2])
            for (a, b, old), (c, d, new) in zip(hull, hull[1:]):
                moves.append((d-b, c-a, e, old, new))
        _sort_marginals(moves)
        tag = len(self.paths) * self.stride
        self.paths.append((project, initial, moves))
        counts, loss, used = self._totals(initial)
        for i in range(len(moves) + 1):
            res = tuple(used)
            if res not in points or loss < points[res][0]:
                points[res] = loss, tag + i
            if i == len(moves):
                break
            _, _, e, old, new = moves[i]
            diff, change = self._change(e, old, new, counts)
            counts.update(diff)
            loss += self.rows[e][new][0] - self.rows[e][old][0]
            for r in self.ranks:
                used[r] += change[r]

    def window(self, budget, dense_min, dense_max):
        """Below the floor even the largest dense menu fits. Only its best routed loss matters."""
        floor, window = None, []
        for tag, loss, res in self.points:
            if all(res[r] + dense_max[r] <= budget[r] for r in self.ranks):
                floor = min(floor or (loss, tag, res), (loss, tag, res))
            elif all(res[r] + dense_min[r] <= budget[r] for r in self.ranks):
                window.append((tag, loss, res))
        if floor:
            loss, tag, res = floor
            window = [(tag, loss, res)] + [p for p in window if p[1] < loss]
        return [(tag, Fraction(loss, self.scale), res) for tag, loss, res in window]

    def pack(self, tag, budget, dense, assignment):
        """Use residual bytes for feasible upgrades. Certify a lower bound by relaxing the caps and omitting maps."""
        path, steps = divmod(tag, self.stride)
        project, initial, moves = self.paths[path]
        picks = initial.copy()
        for _, _, e, _, new in moves[:steps]:
            picks[e] = new
        counts, loss, used = self._totals(picks)
        slack = [budget[r] - used[r] for r in self.ranks]
        multiplier = -Fraction(*moves[steps][:2]) if steps < len(moves) else Fraction(0)
        a, b = multiplier.numerator, multiplier.denominator
        # At this slope every selected vertex minimizes b * loss + a * bytes for its own expert.
        maps = sum(self.table[plan] for plan in counts)
        excess = project([used[r] - maps - budget[r] for r in self.ranks])
        bound = Fraction(b*loss + a*excess, b*self.scale)
        candidate = Fraction(0)
        for menu in dense:
            choice, = (o for o in menu if o["assignment"].items() <= assignment.items())
            for r in self.ranks:
                slack[r] -= choice["resident_bytes"][r]
            candidate += Fraction(choice["loss"])
            bound += min(Fraction(o["loss"]) + multiplier * project(o["resident_bytes"]) / self.scale for o in menu)
        if min(slack) < 0:
            raise ValueError("routed curve exceeds a rank cap")
        upgrades = []
        for e, row in enumerate(self.rows):
            old = picks[e]
            for q, (cost, _) in row.items():
                gain = row[old][0] - cost
                if gain > 0:
                    _, delta = self._change(e, old, q, counts)
                    upgrades.append((-gain, max(1, max(delta)), e, q))
        _sort_marginals(upgrades)
        for _, _, e, q in upgrades:
            old = picks[e]
            gain = self.rows[e][old][0] - self.rows[e][q][0]
            if gain <= 0:
                continue
            diff, change = self._change(e, old, q, counts)
            if all(change[r] <= slack[r] for r in self.ranks):
                counts.update(diff)
                picks[e] = q
                loss -= gain
                for r in self.ranks:
                    slack[r] -= change[r]
        candidate += Fraction(loss, self.scale)
        bound = max(0, bound)
        if candidate < bound:
            raise ValueError("routed loss below its dual bound")
        return tuple(picks), dict(method="marginal_sweep_v1", loss_lower_bound=str(bound),
                                  loss_gap_upper_bound=str(candidate - bound))
