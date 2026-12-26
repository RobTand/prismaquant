"""Price block paths against all release caps and replay the recovered integer assignments."""
from collections import defaultdict
from copy import copy
from fractions import Fraction
from math import inf, isfinite, nextafter
from time import monotonic

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, csr_matrix, eye, hstack, vstack

from .pact_v2_block import checked_map

try:
    from scipy.optimize._highspy._core import _Highs
except ImportError:  # The name is private to SciPy. Only a solve needs it.
    _Highs = None


def _fractions(value, n):
    seq = value if isinstance(value, (tuple, list)) else [value] * n
    out = tuple(Fraction(str(x)) for x in seq)
    if len(out) != n or min(out) < 0:
        raise ValueError("invalid per-release allowance")
    return out


def _resident_limits(values):
    result = tuple((v,) if type(v) is int else tuple(v) for v in values)
    if (not result or not result[0] or len(set(map(len, result))) != 1
            or any(type(x) is not int or x < 0 for rank in result for x in rank)):
        raise ValueError("invalid rank-local resident bytes")
    return result


class _RecoveryFailure(ValueError):
    pass


def _one_solver_thread():
    """HiGHS keeps one scheduler for each calling thread, at the size of its first solve. After a solve with the default
    size (``water_fill``), it refuses ``threads=1``. The reset lets the next solve set the size."""
    if not hasattr(_Highs, "resetGlobalScheduler"):
        raise RuntimeError("this SciPy has no scipy.optimize._highspy._core._Highs.resetGlobalScheduler (SciPy 1.18.1 has it): "
                           "the release master cannot set HiGHS to one thread")
    _Highs.resetGlobalScheduler(True)


def _mip(eq, resources, limits, objective, owners, verify):
    """Keep the original resource limits. Cut only assignments that fail exact replay."""
    matrix = vstack((eq, resources), format="csc")
    lo = np.r_[np.ones(eq.shape[0]), np.full(len(limits), -inf)]
    hi = np.r_[np.ones(eq.shape[0]), limits]
    deadline = monotonic() + 70
    while (remaining := deadline - monotonic()) > 0:
        result = milp(objective, integrality=np.ones(len(objective)), bounds=Bounds(0, 1),
                      constraints=LinearConstraint(matrix, lo, hi),
                      # A tolerance of 1e-6 accepts 1,000 excess bytes in GB units.
                      options={"threads": 1, "mip_rel_gap": 0., "mip_abs_gap": 0., "time_limit": remaining,
                               "mip_feasibility_tolerance": 1e-10})
        if result.x is None:
            raise _RecoveryFailure(f"no feasible restricted integer master: {result.message}")
        selected = np.flatnonzero(result.x[:len(owners)] > .5)
        if list(owners[selected]) != list(range(eq.shape[0])):
            raise ValueError("integer master omitted a block")
        if not verify(selected):
            return selected, result
        # Each block chooses exactly one column. This cut excludes precisely this path tuple.
        cut = csr_matrix((np.ones(len(selected)), selected, [0, len(selected)]), shape=(1, matrix.shape[1]))
        matrix = vstack((matrix, cut), format="csc")
        lo, hi = np.r_[lo, -inf], np.r_[hi, len(selected) - 1]
    raise _RecoveryFailure("integer master time limit during hard-cap replay")


def _one_per_block(owners, n):
    return coo_matrix((np.ones(len(owners)), (owners, np.arange(len(owners)))), shape=(n, len(owners))).tocsr()


def _exact_reference(menus, cap, picks, prices):
    """Check every possible improvement with rational reduced costs. Any nonnegative prices suffice."""
    def charge(row):
        return row.loss + sum(p*b for p, b in zip(prices, row.resident))
    costs = [[charge(r) for r in menu] for menu in menus]
    minima = list(map(min, costs))
    # The incumbent and every tie spend exactly this gap on reduced costs and unused capacity.
    gap = sum(r.loss for r in picks) + sum(p*b for p, b in zip(prices, cap)) - sum(minima)
    free = list(cap)
    active = []
    for i, (menu, values, base) in enumerate(zip(menus, costs, minima)):
        choices = [(value-base, row) for value, row in zip(values, menu) if value-base <= gap]
        if len(choices) == 1:
            picks[i] = choices[0][1]
            free = [b-n for b, n in zip(free, picks[i].resident)]
        else:
            active.append((i, choices))
    # Prepend formats in block order. At equal room the least (cost, suffix) wins.
    states = {tuple(free): (0, ())}
    for _, choices in reversed(active):
        if len(states)*len(choices) > 8_000_000:
            raise ValueError("independent B2 optimum is unproven at the exact search limit")
        expanded = {}
        for room, (spent, path) in states.items():
            for cost, row in choices:
                total = spent + cost
                if total > gap:
                    continue
                left = tuple(b-n for b, n in zip(room, row.resident))
                candidate = total, (row.fmt, path)
                if min(left) >= 0 and (left not in expanded or candidate < expanded[left]):
                    expanded[left] = candidate
        states = expanded
    # The feasible incumbent is included, or a better suffix displaced it at identical room.
    _, _, path = min((spent + sum(p*b for p, b in zip(prices, left)),
                      tuple(b-n for b, n in zip(cap, left)), path)
                     for left, (spent, path) in states.items())
    for i, choices in active:
        fmt, path = path
        picks[i] = next(row for _, row in choices if row.fmt == fmt)
    return picks


def _independent_picks(task):
    """The exact B2 optimum of one release cap. Pure, with one solver thread: any worker gives the same rows."""
    _one_solver_thread()
    menus, cap, scale = task
    picks = [min(menu, key=lambda r: (r.loss, r.resident, r.fmt)) for menu in menus]
    if all(sum(row.resident[k] for row in picks) <= limit for k, limit in enumerate(cap)):
        return picks
    options = [row for menu in menus for row in menu]
    owners = np.repeat(np.arange(len(menus)), list(map(len, menus)))
    resource = np.array([row.resident for row in options]).T
    def misses(p):
        return any(sum(options[j].resident[k] for j in p) > limit for k, limit in enumerate(cap))
    eq = _one_per_block(owners, len(menus))
    limits, matrix = np.array(cap) / scale, csr_matrix(resource / scale)
    objective = [1e5 * float(r.loss) for r in options]
    p, result = _mip(eq, matrix, limits, objective, owners, misses)
    if result.status != 0:
        raise ValueError("independent B2 optimum is unproven on the original resident domain")
    lp = linprog(objective, matrix, limits, eq, np.ones(len(menus)), options={"threads": 1})
    if not lp.success:
        raise ValueError("independent B2 optimum is unproven without resource prices")
    prices = [Fraction(max(0., -float(v))) / (100000*scale) for v in lp.ineqlin.marginals]
    return _exact_reference(menus, cap, [options[j] for j in p], prices)


def _block_column(task):
    """The least column of one block at fixed prices, as ``(value, path)``. Pure: any worker gives the same column."""
    block, weights, resident_prices, fees, encoded, scale, exact = task
    prices = [{r.fmt: weight * (r.loss if exact else float(r.loss)) + sum(v*b for v, b in zip(lam, r.resident)) / scale
               for r in menu} for menu, weight, lam in zip(block.menus, weights, resident_prices, strict=True)]
    return block.price(prices, fees, encoded)


class ReleaseMaster:
    """``cap_map`` runs the independent caps, ``block_map`` the block prices of one dual. Both keep the input order.

    The exact proof of a cap is pure Python and takes most of its time, so only a process map makes the caps faster. The
    master iterations stay serial: each dual depends on the columns before it."""

    def __init__(self, blocks, payload, caps, fixed_resident, *, fixed_payload=0, encoded=(), encode_cost=None,
                 cap_map=map, block_map=map):
        self.cap_map, self.block_map = cap_map, block_map
        self.blocks = dict(blocks)
        self.caps = _resident_limits(caps)
        self.fixed = _resident_limits(fixed_resident)
        self.count, self.degree = len(self.caps), len(self.caps[0])
        self.remaining = tuple(tuple(a - b for a, b in zip(cap, fixed, strict=True))
                               for cap, fixed in zip(self.caps, self.fixed, strict=True))
        if not blocks or min(min(r) for r in self.remaining) < 0 or type(fixed_payload) is not int or fixed_payload < 0:
            raise ValueError("invalid fixed release resources")
        owners = defaultdict(set)
        for name, block in blocks.items():
            if len(block.menus) != self.count:
                raise ValueError("incomplete release roster")
            for menu in block.menus:
                for row in menu:
                    if len(row.resident) != self.degree:
                        raise ValueError("incomplete TP resident census")
                    for key in row.keys:
                        owners[key].add(name)
        if owners.keys() != payload.keys() or any(type(v) is not int or v < 0 for v in payload.values()):
            raise ValueError("invalid physical payload inventory")
        self.fixed_payload, self.payload = fixed_payload, payload
        self.encoded = frozenset(encoded)
        self.encode_cost = encode_cost or {}
        if any(k not in payload or not isfinite(v) or v < 0 for k, v in self.encode_cost.items()):
            raise ValueError("invalid incremental encode cost")
        self.shared = {k: names for k, names in owners.items() if len(names) > 1}
        self.scale = 10**9 if max(map(max, self.caps)) >= 10**8 else 1

    def independent(self):
        refs = {name: [] for name in self.blocks}
        tasks = [(cap, ([block.menus[m] for block in self.blocks.values()], cap, self.scale)) for m, cap in enumerate(self.remaining)]
        for picks in checked_map(self.cap_map, _independent_picks, tasks):
            for path, row in zip(refs.values(), picks, strict=True):
                path.append(row.fmt)
        return refs, [0.] * self.count

    def _totals(self, paths, *, independent=False):
        if paths.keys() != self.blocks.keys():
            raise ValueError("incomplete release assignment")
        resident = [list(row) for row in self.fixed]
        losses = [Fraction(0)] * self.count
        keys = [set() for _ in self.caps]
        for name, block in self.blocks.items():
            path = paths[name]
            if not independent and not block.feasible(path):
                raise ValueError(f"infeasible path at {name}")
            for m, (fmt, menu) in enumerate(zip(path, block.options, strict=True)):
                row = menu[fmt]
                for k, n in enumerate(row.resident):
                    resident[m][k] += n
                losses[m] += row.loss
                keys[m].update(row.keys)
        return resident, losses, keys

    def replay(self, paths, reference, *, alpha=.005, independent=False):
        resident, losses, keys = self._totals(paths, independent=independent)
        allowances = _fractions(alpha, self.count) if alpha is not None else None
        releases = []
        for m, (loss, ref, cap) in enumerate(zip(losses, reference, self.caps, strict=True)):
            if any(n > b for n, b in zip(resident[m], cap, strict=True)):
                raise ValueError(f"release {m} exceeds its hard resident cap")
            if allowances is not None and loss > (1 + allowances[m]) * ref:
                raise ValueError(f"release {m} exceeds its hard B2 cap")
            releases.append(dict(resident_by_rank=resident[m], cap_by_rank=list(cap), b2=float(loss), b2_exact=str(loss),
                                 reference_b2_exact=str(ref), relative_b2_delta=float(loss / ref - 1) if ref else
                                 (0. if loss == 0 else None), formats={n: p[m] for n, p in paths.items()}))
        union = set.union(*keys)
        size = lambda group: sum(self.payload[k] for k in group)
        return dict(releases=releases, unique_frame_bytes=size(union), repo_bytes=self.fixed_payload + size(union),
                    incremental_encode_cost=sum(self.encode_cost.get(k, 0) for k in union - self.encoded),
                    adjacent_new_wire_bytes=[size(after - before) for before, after in zip(keys, keys[1:])])

    def _feasible_columns(self, quality):
        """Search exact integer paths when the restricted columns admit only a fractional mix."""
        blocks = list(self.blocks.items())
        limits = [(*cap, quality[m]) if quality else cap for m, cap in enumerate(self.remaining)]
        def use(row):
            return (*row.resident, row.loss) if quality else row.resident

        # Reserve the least possible use of each resource by the blocks still to come.
        floors = [[tuple(min(col) for col in zip(*(use(row) for row in menu))) for menu in block.menus]
                  for _, block in blocks]
        free = [tuple(v - sum(block[m][k] for block in floors) for k, v in enumerate(limit))
                for m, limit in enumerate(limits)]
        if any(min(room) < 0 for room in free):
            return None
        choices, active = {}, []
        for (name, block), floor in zip(blocks, floors):
            if all(len(menu) == 1 for menu in block.menus):
                path = tuple(menu[0].fmt for menu in block.menus)
                if not block.feasible(path):
                    return None
                choices[name] = path  # The floors already deduct every mandatory resource.
            else:
                active.append((name, block, floor))

        def paths(i, free):
            name, block, floor = active[i]
            available = [tuple(a+b for a,b in zip(room, low)) for room, low in zip(free, floor)]
            menus = [[r for r in menu if all(a <= b for a, b in zip(use(r), room))]
                     for menu, room in zip(block.menus, available)]
            if not all(menus):
                return
            for rows in block.feasible_paths(menus):
                choices[name] = tuple(r.fmt for r in rows)
                yield [tuple(b-a for b,a in zip(room, use(r))) for room, r in zip(available, rows)]

        stack = [iter((free,))]
        deadline = monotonic() + 70
        while stack:
            if monotonic() > deadline:
                raise _RecoveryFailure("integer release feasibility search limit")
            room = next(stack[-1], None)
            if room is None:
                stack.pop()
            elif len(stack) > len(active):
                return choices
            else:
                stack.append(paths(len(stack)-1, room))
        return None

    def solve(self, *, alpha=.005, gamma=None, incumbent=None, indifference=None, setup_tolerance=0, pin_flagship=False):
        """Minimize payload at B2 caps or normalized B2 plus gamma per GB.

        The low-level solver supports unpinned replay. Stage 3 pins the last release by default.
        """
        if type(pin_flagship) is not bool:
            raise ValueError("pin_flagship must be a boolean")
        refs, ref_gaps = self.independent()
        master = self
        if pin_flagship:
            master = copy(self)
            master.blocks = {n: block.pin_flagship(refs[n][-1]) for n, block in self.blocks.items()}
        report = master._solve(refs, ref_gaps, alpha, gamma, incumbent, indifference, setup_tolerance)
        return report | dict(pin_flagship=pin_flagship)

    def _solve(self, refs, ref_gaps, alpha, gamma, incumbent, indifference, setup_tolerance):
        _one_solver_thread()
        ref = self._totals(refs, independent=True)[1]
        independent = self.replay(refs, ref, independent=True)
        capped = gamma is None
        if not capped and (not isfinite(gamma) or gamma < 0 or not all(ref)):
            raise ValueError("weighted mode needs positive B2 references and nonnegative gamma")
        allowance = _fractions(alpha, self.count) if capped else None
        # A zero independent loss admits only exact zero in quality-capped mode.
        normal = [r or Fraction(1) for r in ref]
        limits = [n / self.scale for cap in self.remaining for n in cap]
        quality = [(1 + a) * r for a, r in zip(allowance, ref)] if capped else []
        limits += [float(q / n) for q, n in zip(quality, normal)]
        weight = Fraction(1, self.scale) if capped else Fraction(str(gamma)) / 10**9
        base_loss = [0 if capped else 1 / r for r in normal]
        names = list(self.blocks)
        shared = sorted(self.shared)
        links = [(name, key) for key in shared for name in sorted(self.shared[key])]
        by_owner = defaultdict(dict)
        for i, (name, key) in enumerate(links, len(limits)):
            by_owner[name][key] = i
        bounds = np.r_[limits, np.zeros(len(links))]
        scale = self.scale
        def column(name, path):
            rows = [menu[f] for menu, f in zip(self.blocks[name].options, path, strict=True)]
            keys = {k for row in rows for k in row.keys}
            values = [n / scale for r in rows for n in r.resident]
            if capped:
                values.extend(float(r.loss / n) for r, n in zip(rows, normal))
            obj = weight * sum(self.payload[k] for k in keys - self.shared.keys())
            obj += sum(w * r.loss for w, r in zip(base_loss, rows))
            return values, [by_owner[name][k] for k in sorted(keys & self.shared.keys())], float(obj)

        pool = {name: {} for name in names}
        def add(name, path):
            p = tuple(path)
            if p not in pool[name] and self.blocks[name].feasible(p):
                pool[name][p] = column(name, p)

        for name, block in self.blocks.items():
            for f in sorted(set.intersection(*(set(menu) for menu in block.options))):
                add(name, (f,) * self.count)
            add(name, refs[name])
            if not pool[name]:
                seed = next(block.feasible_paths(block.menus), None)
                if seed is None:
                    raise ValueError("no feasible release path")
                add(name, (row.fmt for row in seed))

        nested = all(self.blocks[n].feasible(path) for n, path in refs.items())
        old = None
        tolerance = None
        if incumbent is not None:
            if not isfinite(setup_tolerance) or setup_tolerance < 0 or (setup_tolerance and indifference is None):
                raise ValueError("incumbent hysteresis needs explicit per-release regret allowances")
            if indifference is not None:
                tolerance = _fractions(indifference, self.count)
            try:
                old = self.replay(incumbent, ref, alpha=allowance)
            except (ValueError, KeyError):
                pass
            if old is not None:
                for name, path in incumbent.items():
                    add(name, path)
        fallback = incumbent if old is not None else refs if nested else None
        if fallback is None and len(names) == 1:
            fallback = self._feasible_columns(quality)
            if fallback is not None:
                for name, path in fallback.items():
                    add(name, path)

        def price(dual, phase, exact=False):
            # The final pass uses rational prices and losses to give a lower bound in original units.
            d = [Fraction.from_float(float(max(0., v))) if exact else max(0., v) for v in dual]
            w = 0 if phase else weight if exact else float(weight)
            weights = [(0 if phase else base_loss[m]) +
                       (d[self.count*self.degree + m] / normal[m] if capped else 0) for m in range(self.count)]
            if not exact:
                weights = list(map(float, weights))
            lower = -sum(d[i] * n / scale for i, n in enumerate(n for cap in self.remaining for n in cap))
            lower -= sum(d[self.count*self.degree + m] * q / normal[m] for m, q in enumerate(quality))
            for key in shared:
                lower += min(0, w * self.payload[key] - sum(d[by_owner[n][key]] for n in self.shared[key]))
            resident_prices = [d[m*self.degree:(m+1)*self.degree] for m in range(self.count)]

            def task(name, block):
                fees = {k: d[by_owner[name][k]] if k in self.shared else w * self.payload[k]
                        for keys in block.layouts for k in keys}
                return (name, iterations, exact), (block, weights, resident_prices, fees, self.encoded & fees.keys(), scale, exact)

            values, paths = zip(*checked_map(self.block_map, _block_column, (task(*item) for item in self.blocks.items())))
            return lower + sum(values), values, paths

        iterations = 0
        while True:
            iterations += 1
            entries = [(i, p, col) for i, name in enumerate(names) for p, col in sorted(pool[name].items())]
            owners = np.array([i for i, _, _ in entries])
            n = len(entries)
            eq = hstack((_one_per_block(owners, len(names)), csr_matrix((len(names), len(shared)))), format="csr")
            link_rows, link_cols, link_data = [], [], []
            for j, (_, _, (_, indices, _)) in enumerate(entries):
                for ix in indices:
                    link_rows.append(ix - len(limits))
                    link_cols.append(j)
                    link_data.append(1)
            key_index = {k: n + i for i, k in enumerate(shared)}
            for i, (_, key) in enumerate(links):
                link_rows.append(i)
                link_cols.append(key_index[key])
                link_data.append(-1)
            resources = vstack((hstack((csr_matrix(np.array([c[0] for _, _, c in entries]).T),
                                        csr_matrix((len(limits), len(shared))))),
                                coo_matrix((link_data, (link_rows, link_cols)), shape=(len(links), eq.shape[1]))),
                               format="csr")
            objective = np.array([c[2] for _, _, c in entries] + [float(weight*self.payload[k]) for k in shared])
            args = dict(b_ub=bounds, b_eq=np.ones(len(names)), method="highs", options={"threads": 1})
            lp = linprog(objective, A_eq=eq, A_ub=resources, bounds=[(0, None)] * n + [(0, 1)] * len(shared), **args)
            phase = lp.status == 2
            if phase:
                # Cover missing feasible seed paths by pricing the LP with artificial cap slacks.
                slack = vstack((-eye(len(limits)), csr_matrix((len(links), len(limits)))))
                lp = linprog(np.r_[np.zeros(len(objective)), np.ones(len(limits))],
                             A_eq=hstack((eq, csr_matrix((len(names), len(limits))))),
                             A_ub=hstack((resources, slack)), bounds=(0, None), **args)
            if not lp.success:
                raise ValueError(f"release master LP: {lp.message}")
            dual = -lp.ineqlin.marginals
            _, values, paths = price(dual, phase)
            grew = False
            for name, v, p, marginal in zip(names, values, paths, lp.eqlin.marginals, strict=True):
                if p not in pool[name] and v < marginal - 1e-11:
                    add(name, p)
                    grew = True
            if grew:
                continue
            if phase:
                raise ValueError("no feasible release LP under the requested caps")

            def selected(p):
                return {names[entries[j][0]]: entries[j][1] for j in p}
            def misses(p):
                resident, losses, _ = self._totals(selected(p))
                return (any(v > b for row, cap in zip(resident, self.caps) for v, b in zip(row, cap))
                        or any(loss > q for loss, q in zip(losses, quality)))
            if gamma == 0 and nested:
                report = independent.copy()
                status = "nested independent integer optima"
                break
            try:
                picks, opt = _mip(eq, resources, bounds, objective, owners, misses)
            except _RecoveryFailure as exc:
                if fallback is None:
                    fallback = self._feasible_columns(quality)
                    if fallback is None:
                        raise ValueError("no integer release assignment meets the original caps") from exc
                    for name, path in fallback.items():
                        add(name, path)
                    continue
                report = self.replay(fallback, ref, alpha=allowance)
                status = f"replayed feasible incumbent: {exc}"
            else:
                report = self.replay(selected(picks), ref, alpha=allowance)
                status = opt.message
            break
        lower, _, _ = price(dual, False, exact=True)
        def score(receipt):
            loss = sum(w * Fraction(row["b2_exact"]) for w, row in zip(base_loss, receipt["releases"]))
            return weight * receipt["repo_bytes"] + loss
        # A nested independent path is also a feasible integer incumbent (including on MIP timeout).
        if nested and score(independent) <= score(report):
            report = independent.copy()
        if old is not None and tolerance is not None:
            regret = [max(Fraction(0), Fraction(a["b2_exact"]) - Fraction(b["b2_exact"]))
                      for a, b in zip(old["releases"], report["releases"])]
            setup = Fraction(str(setup_tolerance)) / (self.scale if capped else 1)
            if (all(d <= t*r for d, t, r in zip(regret, tolerance, ref))
                    and score(old) - score(report) <= setup):
                report = old
                report["hysteresis_b2_charge"] = [str(d) for d in regret]
        primal = score(report)
        lower += weight * self.fixed_payload
        if lower > primal:
            raise ValueError("full pricing bound exceeds replayed objective")
        if capped:
            primal, lower = report["repo_bytes"], -(-lower.numerator * scale // lower.denominator)
        public_bound = lower if capped else float(lower)
        if not capped and Fraction(public_bound) > lower:
            public_bound = nextafter(public_bound, -inf)
        return report | dict(schema="prismaquant.pact_release_sharing.v1", currency="pact_v2_b2",
                             objective="repo_bytes" if capped else "normalized_b2_plus_gamma_per_gb",
                             primal=float(primal) if not capped else primal,
                             pricing_lower_bound=public_bound, pricing_lower_bound_exact=str(lower),
                             primal_exact=str(primal),
                             gap=float(primal - lower), status="certified" if primal == lower else "open_gap",
                             columns=n, pricing_iterations=iterations, integer_status=status,
                             independent=independent, independent_mip_gaps=ref_gaps)
