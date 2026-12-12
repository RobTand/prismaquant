"""Exact fixed-price paths on a finite menu of measured release choices."""
from copy import copy
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from math import inf, isfinite


@dataclass(frozen=True)
class ReleaseOption:
    """One executable eval and its physical openings, in stable producer role order."""

    fmt: str
    rates: tuple  # (family, q256) for each role, or one pair for a uniform menu
    keys: tuple
    resident: tuple  # measured bytes per rank, including shared tables within this block
    loss: Fraction
    latency: float = 0.

    def __post_init__(self):
        object.__setattr__(self, "loss", Fraction(self.loss))
        if (not self.fmt or not self.rates or not self.keys or len(set(self.keys)) != len(self.keys)
                or not self.resident or any(type(n) is not int or n < 0 for n in self.resident)
                or any(not family or type(q) is not int or q < 0 for family, q in self.rates)
                or not isfinite(self.loss) or self.loss < 0 or not isfinite(self.latency) or self.latency < 0):
            raise ValueError("invalid measured release option")


def _ordered(h, fees, ties, cap):
    """Prefix minima with one extra support-count axis only when the cap binds."""
    limited = cap < len(h)
    levels = cap if limited else 1
    width = len(fees)
    dead = (inf, 0)
    prev = [[dead] * width for _ in range(levels)]
    prev[0] = [(cost + fee, t) for cost, fee, t in zip(h[0], fees, ties, strict=True)]
    history = []
    for row in h[1:]:
        nxt, parents = [], []
        for k in range(levels):
            prefix, arg = dead, -1
            layer, back = [], []
            source = prev[k - 1] if limited and k else prev[k] if not limited else None
            for c, (fee, cost) in enumerate(zip(fees, row, strict=True)):
                opened = (prefix[0] + fee, prefix[1] + ties[c])
                stay = prev[k][c] <= opened
                value = prev[k][c] if stay else opened
                layer.append((value[0] + cost, value[1]))
                back.append((k, c) if stay else (k - int(limited), arg))
                if source is not None and source[c] < prefix:
                    prefix, arg = source[c], c
            nxt.append(layer)
            parents.append(back)
        prev = nxt
        history.append(parents)
    value, k, c = min((v, k, c) for k, layer in enumerate(prev) for c, v in enumerate(layer))
    if not isfinite(value[0]):
        return None
    path = [c]
    for parents in reversed(history):
        k, c = parents[k][c]
        path.append(c)
    return value, tuple(reversed(path))


def _family_paths(h, fees, ties, families):
    count = len(h)
    if count > 8:
        raise ValueError("same-family subset pricing supports at most eight releases")
    full = (1 << count) - 1
    states = {0: (0, 0)}
    parents = []
    for family in dict.fromkeys(families):
        ranks = [i for i, f in enumerate(families) if f == family]
        rows = [[row[c] for c in ranks] for row in h]
        options = {}
        for mask in range(1, full + 1):
            releases = [m for m in range(count) if mask >> m & 1]
            result = _ordered([rows[m] for m in releases], [fees[c] for c in ranks],
                              [ties[c] for c in ranks], count)
            if result:
                value, path = result
                options[mask] = value, tuple(zip(releases, (ranks[c] for c in path)))
        nxt = dict(states)
        parent = {mask: (mask, ()) for mask in states}
        for used, score in states.items():
            free = full ^ used
            subset = free
            while subset:
                if subset in options:
                    value, choices = options[subset]
                    key = used | subset
                    candidate = (score[0] + value[0], score[1] + value[1])
                    if key not in nxt or candidate < nxt[key]:
                        nxt[key] = candidate
                        parent[key] = used, choices
                subset = (subset - 1) & free
        states = nxt
        parents.append(parent)
    if full in states:
        path = [0] * count
        mask = full
        for parent in reversed(parents):
            mask, choices = parent[mask]
            for m, c in choices:
                path[m] = c
        return states[full], tuple(path)


@dataclass
class ReleaseBlock:
    menus: tuple  # one sequence of ReleaseOption per release
    order: str = "total"
    support_cap: int | None = None
    wire_order: tuple | None = None

    def __post_init__(self):
        rows = [r for menu in self.menus for r in menu]
        if (not self.menus or not all(self.menus) or self.order not in ("total", "family")
                or self.order == "family" and len(self.menus) > 8
                or self.support_cap is not None and (type(self.support_cap) is not int or self.support_cap < 1)
                or len({len(r.rates) for r in rows}) != 1 or len({len(r.resident) for r in rows}) != 1
                or any(len(menu) != len({r.fmt for r in menu}) for menu in self.menus)):
            raise ValueError("invalid release block menu or path policy")
        self.single = all(len(r.keys) == 1 and len(set(r.rates)) == 1 for r in rows)
        layouts = sorted(rows, key=lambda r: (r.resident, r.fmt))
        ranks = {}
        for row in layouts:
            identity = self._layout(row)
            if ranks.setdefault(identity, row.rates) != row.rates:
                raise ValueError("one wire rank names different role rates")
        order = list(ranks)
        if self.wire_order is not None:
            if not self.single or set(self.wire_order) != {k[0] for k in order} or len(order) != len(self.wire_order):
                raise ValueError("wire rank order differs from physical menu")
            order = [(k,) for k in self.wire_order]
        if self.wire_order is not None and not self._monotone(ranks[key] for key in order):
            raise ValueError("wire rank order reverses q256 within a family")
        if self.order == "family":
            order.sort(key=ranks.__getitem__)
        if self.single and not self._monotone([ranks[key] for key in order]):
            raise ValueError("wire rank order reverses q256 within a family")
        self.layouts = [key if self.single else key[0] for key in order]
        self.bundled = (self.order == "total" and self.support_cap is None
                        and len({k for layout in self.layouts for k in layout}) == sum(map(len, self.layouts))
                        and self._monotone(ranks[key] for key in order))
        self.rank = {key: c for c, key in enumerate(order)}
        self.families = [ranks[key][0][0] for key in order]
        self.equal_rate_keys = len(set(ranks.values())) < len(order)

    def _layout(self, row):
        return row.keys if self.single else (row.keys, row.rates)

    @staticmethod
    def _monotone(profiles):
        previous = {}
        for profile in profiles:
            for role, (family, q) in enumerate(profile):
                key = role, family
                if q < previous.get(key, 0):
                    return False
                previous[key] = q
        return True

    @cached_property
    def options(self):
        return [{r.fmt: r for r in menu} for menu in self.menus]

    def pin_flagship(self, fmt):
        """Fix the final evaluation without changing wire ranks or shared openings."""
        row = self.options[-1][fmt]
        block = copy(self)
        block.menus = (*self.menus[:-1], (row,))
        block.options = [*self.options[:-1], {fmt: row}]
        return block

    def feasible(self, path):
        rows = [menu[f] for menu, f in zip(self.options, path, strict=True)]
        return self._feasible_prefix(rows)

    def feasible_paths(self, menus):
        """Enumerate legal columns from resource-filtered menus, pruning invalid prefixes."""
        def extend(rows):
            if len(rows) == len(menus):
                yield rows
                return
            for row in menus[len(rows)]:
                prefix = (*rows, row)
                if self._feasible_prefix(prefix):
                    yield from extend(prefix)
        yield from extend(())

    def _feasible_prefix(self, rows):
        ranks = [self.rank[self._layout(r)] for r in rows]
        return ((self.order != "total" or ranks == sorted(ranks))
                and self._monotone(r.rates for r in rows)
                and (self.support_cap is None or len({k for r in rows for k in r.keys}) <= self.support_cap))

    def price_duals(self, loss_weights, resident_prices, openings, *, latency_prices=None, encoded=()):
        latency = [0] * len(self.menus) if latency_prices is None else latency_prices
        costs = []
        for menu, weight, prices, delay in zip(self.menus, loss_weights, resident_prices, latency, strict=True):
            if weight <= 0 or not all(isfinite(v) and v >= 0 for v in (weight, delay, *prices)):
                raise ValueError("invalid fixed dual prices")
            costs.append({r.fmt: weight*r.loss + delay*r.latency + sum(lam*n for lam, n
                          in zip(prices, r.resident, strict=True)) for r in menu})
        return self.price(costs, openings, encoded)

    def price(self, costs, openings, encoded=()):
        """Return the minimum dual cost and eval path. Costs include all release-specific prices."""
        if len(costs) != len(self.menus) or any(not isfinite(f) or f < 0 for f in openings.values()):
            raise ValueError("invalid release prices")
        count = len(costs)
        cap = self.support_cap or count
        if not (self.single or self.bundled) or self.order == "family" and (cap < count or self.equal_rate_keys):
            # Enumerate the small class/layout menu. Charge each physical object on its first use.
            # The independent per-release relaxation bounds every completion of a partial path.
            suffix = [0] * (count + 1)
            for m in reversed(range(count)):
                suffix[m] = suffix[m+1] + min(costs[m].values())
            best = None
            def visit(m, chosen, keys, score):
                nonlocal best
                if m == count:
                    candidate = score, len(keys - encoded), tuple(r.fmt for r in chosen)
                    if best is None or candidate < best:
                        best = candidate
                    return
                for row in self.menus[m]:
                    path = chosen + [row]
                    if (self.order == "total" and chosen
                            and self.rank[self._layout(row)] < self.rank[self._layout(chosen[-1])]):
                        continue
                    added = set(row.keys) - keys
                    if self.support_cap is not None and len(keys) + len(added) > self.support_cap:
                        continue
                    if not self._monotone(r.rates for r in path):
                        continue
                    total = score + costs[m][row.fmt] + sum(openings[k] for k in sorted(added))
                    if best is None or total + suffix[m+1] <= best[0]:
                        visit(m+1, path, keys | added, total)
            encoded = frozenset(encoded)
            visit(0, [], set(), 0)
            if best is not None and isfinite(best[0]):
                return best[0], best[2]
        else:
            fees = [sum(openings[k] for k in layout) for layout in self.layouts]
            ties = [sum(k not in encoded for k in layout) for layout in self.layouts]
            h, evals = [], []
            for menu, prices in zip(self.menus, costs, strict=True):
                cells = [(inf, "")] * len(fees)
                for row in menu:
                    c = self.rank[self._layout(row)]
                    cells[c] = min(cells[c], (prices[row.fmt], row.fmt))
                h.append([v for v, _ in cells])
                evals.append([fmt for _, fmt in cells])
            result = (_ordered(h, fees, ties, cap) if self.order == "total"
                      else _family_paths(h, fees, ties, self.families))
            if result:
                (value, _), ranks = result
                return value, tuple(row[c] for row, c in zip(evals, ranks, strict=True))
        raise ValueError("no feasible release path")
