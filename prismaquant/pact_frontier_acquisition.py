"""Buy scoped Stage 1 observations under each release's resident cap."""
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from math import inf, isfinite, nextafter
from functools import cache
from heapq import heappop, heappush

from .activation_operators import candidate_format, weight_format
from .pact_campaign_roles import format_lane
from .pact_continuous_surface import Choice, WireCatalog, campaign_estimates, observation_lower, water_fill


def snap_anchors(rates, proposed):
    legal = sorted(set(rates))
    snapped = {min(legal, key=lambda q: (abs(q-target), q)) for target in proposed} if legal else set()
    return sorted(snapped) if len(snapped) >= 2 else legal


def seed_rates(structure, family, operator):
    if structure == "head":
        return ((768, 1024, 1280, 2048, 3584) if "BF16" in family else
                (768, 1024, 1280, 2048) if "E4M3" in family else (512, 704, 896, 1024))
    if structure == "routed_moe":
        return ((256, 768, 1536) if "BF16" in family else (256, 704, 1024) if "E2M1" in family else
                (512, 768, 1280 if operator.endswith("_t2") else 2048))
    return ((256, 1024, 3584) if "BF16" in family else (256, 1024, 2048) if "E4M3" in family else
            (128, 512, 704, 1024))


@dataclass
class _Option:
    assignment: dict
    lower: Fraction
    statistical: Fraction
    bytes_min: int
    bytes_verified: int | None
    missing: frozenset
    complete: bool
    profile: str
    relaxation: bool


def _dual(menus, cap, field):
    """Intersect supporting lines of the exact lower envelope at the cap."""
    def at(price, cheapest=False):
        selected = [min(rows, key=lambda r: (r.bytes_min, getattr(r, field)) if cheapest else
                        (getattr(r, field)+price*r.bytes_min, r.bytes_min)) for rows in menus.values()]
        return sum(r.bytes_min for r in selected), sum(getattr(r, field) for r in selected)
    small, large = at(0, True), at(0)
    price = Fraction(0)
    if small[0] > cap:
        return None, price
    while small[0] <= cap < large[0]:
        price = (small[1]-large[1])/(large[0]-small[0])
        middle = at(price)
        if middle[0] in (small[0], large[0]):
            break
        if middle[0] <= cap:
            small = middle
        else:
            large = middle
    size, loss = at(price)
    return max(0, loss + price*(size-cap)), price


def _integer_bound(menus, cap, limit):
    """Pareto DP over optimistic integer choices. A size limit returns no bound."""
    states = {0: Fraction(0)}
    for options in menus.values():
        points = {}
        for r in options:
            if r.bytes_min <= cap:
                points[r.bytes_min] = min(points.get(r.bytes_min, r.lower), r.lower)
        if len(points)*len(states) > limit:
            return None
        expanded = {}
        for size, cost in points.items():
            for used, loss in states.items():
                if size+used <= cap:
                    total = loss+cost
                    expanded[size+used] = min(expanded.get(size+used, total), total)
        states, best = {}, inf
        for size, loss in sorted(expanded.items()):
            if loss < best:
                states[size] = best = loss
    return min(states.values(), default=None)


def _outward(number, direction):
    if number is None:
        return None
    value = float(number)
    return nextafter(value, direction) if (value > number if direction < 0 else value < number) else value


def _unpriced_profile(domain, groups, cost, priced):
    """Find the cheapest assignment outside the explicit menu, in increasing loss order."""
    menus = [sorted((sum(cost(n, f) for n in group), f)
                    for f in set.intersection(*(set(domain[n]) for n in group))) for group in groups]
    if not all(menus):
        return None, None
    start = (0,) * len(groups)
    queue, seen = [(sum(menu[0][0] for menu in menus), start)], {start}
    while queue:
        loss, offsets = heappop(queue)
        assignment = {n: menu[j][1] for group, menu, j in zip(groups, menus, offsets) for n in group}
        if tuple(sorted(assignment.items())) not in priced:
            return assignment, loss
        for i, (menu, j) in enumerate(zip(menus, offsets)):
            if j+1 < len(menu):
                step = (*offsets[:i], j+1, *offsets[i+1:])
                if step not in seen:
                    heappush(queue, (loss + menu[j+1][0] - menu[j][0], step))
                    seen.add(step)
    return None, None


def propose(observations, legal_blocks, budgets, inventory, *, fixed_bytes=0, tol=.005, abs_tol=0.,
            scope=None, pilot=None, features=None, exclusions=(), layers_per_shard=1,
            load_seconds=1., encode_seconds=1., score_seconds=1., max_dp_work=250000, resident_replay=None):
    """Price a complete legal block menu using verified, same-draw Stage 1 rows.

    Each choice binds its assignment to an optimistic byte charge and an optional
    verified resident census. A relaxation can challenge an incumbent but cannot win it.
    """
    if (not legal_blocks or not budgets or type(fixed_bytes) is not int or fixed_bytes < 0 or
            not all(isfinite(v) and v >= 0 for v in (tol, abs_tol))
            or type(layers_per_shard) is not int or layers_per_shard < 1):
        raise ValueError("invalid acquisition policy")
    features = features or {}
    if pilot and not scope:
        raise ValueError("a pilot requires a fit identity")
    estimates = campaign_estimates(observations, legal_blocks, scope or "unscoped", pilot or {})
    for n, f in features.items():
        if not f.get("capture_identity") or not f.get("normalization"):
            raise ValueError(f"{n}: ranking features need capture identity and normalization")
    def seconds(table, *keys):
        value = table
        for k in keys:
            if isinstance(value, dict):
                value = value[k]
        if type(value) not in (float, int) or not isfinite(value) or value < 0:
            raise ValueError("invalid marginal seconds")
        return value

    @cache
    def has_wire(unit, fmt):
        return (inventory.inspect(unit, fmt) is not None if isinstance(inventory, WireCatalog)
                else (unit, weight_format(fmt)) in inventory)
    @cache
    def cell(unit, fmt):
        row = observations.get(unit, {}).get(fmt)
        if row is not None and isinstance(inventory, WireCatalog):
            inventory.require_observed_identity(unit, fmt, row["wire_sha256"])
        lower = Fraction(observation_lower(row)) if row is not None else Fraction(0)
        exact = row is not None and "b2" in row
        estimate = estimates.get((unit, fmt))
        feature = features.get(unit, {})
        uncertain = (feature.get("route_count", inf) < feature.get("min_route_count", 1)
                     or any(feature.get(k) for k in ("routing_shift", "fallback_diagonal", "new_family")))
        if estimate and not exact and uncertain:
            estimates[unit, fmt] = estimate = replace(estimate, interval_type="uncalibrated", calibrated=False,
                                                       lower=0., upper=inf, scale=inf)
        band = estimate.lower if estimate and estimate.calibrated and not exact else 0
        return lower, max(lower, Fraction(band)), exact
    menus, measured, seeds, seed_menu, deferred = {}, {}, set(), defaultdict(list), defaultdict(list)
    owners = set()
    for name, block in legal_blocks.items():
        opts, feasible = [], []
        rates = defaultdict(list)
        choices = list(block.get("choices", ()))
        relaxations = block.get("relaxed_formats", ())
        roster = set(choices[0]["assignment"] if choices else next(iter(relaxations), {}))
        if not roster or owners & roster:
            raise ValueError("invalid acquisition block ownership")
        owners.update(roster)
        priced = {tuple(sorted(c["assignment"].items())) for c in choices}
        floors = block.get("member_byte_floors", {})
        for domain in relaxations:
            # Independent member choices include every fused or K-class schedule.
            if domain.keys() != roster or not all(domain.values()):
                raise ValueError("incomplete class relaxation")
            for n, formats in domain.items():
                for fmt in formats:
                    family, operator, q = format_lane(fmt)
                    rates[n, family, operator].append(q)
            groups = block.get("profile_groups", [(n,) for n in domain])
            _, floor = _unpriced_profile(domain, groups, lambda n, f: floors.get(n, {}).get(f, 0), priced)
            if floor is None:
                continue
            for index in (0, 1):
                cheapest, _ = _unpriced_profile(domain, groups, lambda n, f: cell(n, f)[index], priced)
                if cheapest is not None and not any(c["assignment"] == cheapest for c in choices):
                    choices.append(dict(assignment=cheapest, profile="mixed", relaxation=True, resident_lower_bytes=floor))
        for choice in choices:
            assignment = choice["assignment"]
            if assignment.keys() != roster:
                raise ValueError("incomplete block assignment")
            cells = list(assignment.items())
            lower, band, known = zip(*(cell(n, f) for n, f in cells))
            missing = frozenset(k for k, ok in zip(cells, known) if not ok)
            size = choice.get("resident_bytes")
            floor = choice.get("resident_lower_bytes", size if size is not None else 0)
            if (type(floor) is not int or floor < 0 or size is not None and (type(size) is not int or size < floor)):
                raise ValueError("invalid resident interval")
            relaxed = choice.get("relaxation", False)
            complete = size is not None and not relaxed and not missing and all(has_wire(*k) for k in cells)
            opt = _Option(assignment, sum(lower), sum(band), floor, size, missing, complete,
                          choice.get("profile", "uniform"), relaxed)
            opts.append(opt)
            if complete:
                feasible.append(Choice(assignment, float(opt.lower), choice.get("private_bytes", size),
                                       choice.get("latency_ms"), choice.get("shared_backings", ())))
            for unit, fmt in cells:
                family, op, q = format_lane(fmt)
                rates[unit, family, op].append(q)
        for (unit, family, op), domain in rates.items():
            anchors = snap_anchors(domain, seed_rates(block.get("structure", "dense"), family, op))
            seeds.update((unit, family, op, q) for q in anchors)
            seed_menu[unit].extend(candidate_format(f"{family}_R{q}", op) for q in anchors)
            deferred[unit].extend(candidate_format(f"{family}_R{q}", op) for q in
                                  sorted({min(domain), max(domain)}-set(anchors)))
        menus[name], measured[name] = opts, feasible

    releases, gains, seeds_needed, forced = [], defaultdict(dict), set(), defaultdict(list)
    thresholds = defaultdict(list)
    min_bytes = {name: min(r.bytes_min for r in rows) for name, rows in menus.items()}
    minimum = sum(min_bytes.values())
    resources = []
    has_bands = any(e.calibrated and e.interval_type != "exact" for e in estimates.values())
    weights = [b.get("weight", 1.) for b in budgets]
    if not all(isfinite(w) and w > 0 for w in weights):
        raise ValueError("invalid release weights")
    for m, budget in enumerate(budgets):
        fixed = budget.get("fixed_bytes", fixed_bytes)
        if type(fixed) is not int or fixed != fixed_bytes:
            raise ValueError("budget differs from captured fixed resident charge")
        cap = budget["resident_bytes"] - fixed
        if type(cap) is not int or cap < 0:
            raise ValueError("invalid release cap")
        latency = budget.get("isolated_latency_ms")
        known = {n: [c for c in row if latency is None or c.latency_ms is not None] for n, row in measured.items()}
        incumbent = None
        if all(known.values()) and sum(min(c.resident_bytes for c in row) for row in known.values()) <= cap:
            if latency is None or sum(min(c.latency_ms for c in row) for row in known.values()) <= latency:
                try:
                    incumbent = water_fill(known, cap, latency_budget_ms=latency)
                except ValueError as error:
                    if "infeasible" not in str(error).lower():
                        raise
        resident = None
        if incumbent is not None:
            selected = {n: f for c in incumbent.values() for n, f in c.assignments.items()}
            resident = (resident_replay(selected) if resident_replay else fixed + sum(c.resident_bytes for c in incumbent.values())
                        + sum(dict(pair for c in incumbent.values() for pair in c.shared_backings).values()))
            if resident > budget["resident_bytes"]:
                raise ValueError("replayed resident census exceeds cap")
        upper = None if incumbent is None else sum(sum(cell(n, f)[0] for n, f in c.assignments.items())
                                                    for c in incumbent.values())
        remaining = {n: [r for r in rows if r.bytes_min + minimum - min_bytes[n] <= cap] for n, rows in menus.items()}
        dual, price = _dual(remaining, cap, "lower") if minimum <= cap else (None, Fraction(0))
        stat, _ = _dual(remaining, cap, "statistical") if minimum <= cap and has_bands else (dual, price)
        def certified(bound):
            return upper is not None and bound is not None and (upper == 0 or
                (upper-bound < Fraction(tol)*bound if bound > 0 else upper <= abs_tol))
        bound = dual
        if upper is not None and not certified(bound):
            discrete = _integer_bound(remaining, cap, max_dp_work)
            if discrete is not None:
                bound = max(bound, discrete)
        done = certified(bound)
        minima = {n: min(r.lower+price*r.bytes_min for r in rows) for n, rows in
                  (remaining if minimum <= cap else menus).items()}
        base = sum(minima.values()) - price*cap
        for name, options in menus.items():
            # Relax the rest of this block to zero loss and zero bytes. This
            # threshold also covers class schedules absent from physical menus.
            if upper is not None:
                thresholds[name].append(_outward(max(0, upper-base+minima[name]), inf))
            a = min((sum(cell(n, f)[0] for n, f in c.assignments.items())+price*c.resident_bytes
                     for c in known[name]), default=None)
            seed_size = min((r.bytes_min for r in options if not r.relaxation), default=None)
            for i, r in enumerate(options):
                required = r.bytes_min + minimum - min_bytes[name]
                if resident_replay and r.bytes_verified is not None:
                    # Fix this option, omit other blocks and replay its union with fixed owners.
                    required = max(required, r.bytes_verified + minimum - min_bytes[name])
                if required > cap:
                    proof = dict(version=1, reason="resource", scope=scope, release=m, block=name, profile=r.profile,
                                 assignment=r.assignment, resident_lower_bytes=required, variable_cap=cap)
                    resources.append(proof)
                    forced[name, i].append(proof)
                    continue
                fixed_lower = base - minima[name] + r.lower + price*r.bytes_min
                if upper is not None and fixed_lower > upper:
                    forced[name, i].append(dict(release=m, reason="forced_choice_lower_bound", lower=_outward(fixed_lower, -inf), incumbent=_outward(upper, inf)))
                    continue
                if done or dual is None:
                    continue
                if upper is None and r.bytes_min == seed_size and not r.relaxation:
                    seeds_needed.add((name, i))
                gain = max(0, a-r.lower-price*r.bytes_min) if a is not None else 0
                gains[name, i][m] = float(gain / max(upper or 1, Fraction(1, 10**30))) * weights[m]/sum(weights)
        releases.append(dict(budget=budget, resident_bytes=resident, resident_cap_verified=incumbent is not None, assignment=None if incumbent is None else
                             {n: f for c in incumbent.values() for n, f in c.assignments.items()},
                             incumbent=_outward(upper, inf), dual_lower=_outward(dual, -inf), price=float(price),
                             lower=_outward(bound, -inf), certified=done, relaxation_feasible=dual is not None,
                             relative_gap=(float((upper-bound)/bound) if upper is not None and bound else None),
                             statistical_relative_gap=(float((upper-stat)/stat) if upper is not None and stat else None),
                             statistical_lower=_outward(stat, -inf),
                             statistical_mode="marginal_pilot_intervals" if has_bands else "no_calibrated_cells"))

    candidates = defaultdict(list)
    missing_wires, missing_evals, resident_requests = set(), set(), []
    for name, options in menus.items():
        layer = legal_blocks[name]["layer"]
        for i, r in enumerate(options):
            if (name, i) not in gains:
                continue
            wires = {(n, weight_format(f)) for n, f in r.assignment.items() if not has_wire(n, f)}
            missing_wires.update(wires)
            missing_evals.update(r.missing)
            if r.bytes_verified is None:
                resident_requests.append(dict(block=name, assignment=r.assignment, profile=r.profile))
            if not r.missing and not wires:
                continue
            # Aliases of one physical profile enter the same request.
            group = tuple(sorted({weight_format(f) for f in r.assignment.values()}))
            candidates[layer//layers_per_shard, group].append((name, i, r, wires))
    batches = []
    for (bundle, _), items in candidates.items():
        by_release = defaultdict(dict)
        evals, wires = set(), set()
        for name, i, r, absent in items:
            evals.update(r.missing)
            wires.update(absent)
            for m, gain in gains[name, i].items():
                by_release[m][name] = max(by_release[m].get(name, 0.), gain)
        delta = sum(sum(blocks.values()) for blocks in by_release.values())
        layers = {legal_blocks[n]["layer"] for n, _, _, _ in items}
        load = sum(seconds(load_seconds, str(layer)) for layer in layers) if isinstance(load_seconds, dict) else seconds(load_seconds)
        duration = load + sum(seconds(encode_seconds, *k) for k in wires) + sum(seconds(score_seconds, *k) for k in evals)
        if duration <= 0:
            raise ValueError("a nonempty acquisition batch needs positive marginal seconds")
        formats = defaultdict(list)
        early = defaultdict(dict)
        for name, _, r, _ in items:
            if len(thresholds[name]) == len(budgets):
                for n, f in r.missing:
                    early[n][f] = max(thresholds[name])
        for n, f in sorted(evals):
            formats[n].append(f)
        wire_formats = {n: set(fs) for n, fs in formats.items()}
        for _, _, option, absent in items:
            for n, f in option.assignment.items():
                if (n, weight_format(f)) in absent:
                    wire_formats.setdefault(n, set()).add(f)
        anchor = any((n, *format_lane(f)) in seeds for n, f in evals)
        def benefit(n, f):
            data = features.get(n, {})
            if "expected_benefit" in data:
                return data["expected_benefit"]
            if data.get("route_count") == 0:
                return 0.
            route = (1. if data.get("route_weight_included") else data.get("route_second_moment", 1.))
            energy = data.get("weight_energy", 1.) * data.get("hessian_trace_per_input", 1.)
            return route*energy*data.get("output_fisher_mass", 1.)*format_lane(f)[2]/256
        priority = max((benefit(n, f) for n, f in evals), default=0.)
        batches.append(dict(layer_bundle=bundle, unit_formats=dict(formats), wire_formats={n: sorted(fs) for n, fs in wire_formats.items()},
                            early_stop_bounds=dict(early), missing_evals=sorted(evals),
                            missing_wires=sorted(wires), marginal_seconds=duration, normalized_gain=delta,
                            score=delta/duration, seed=any((n, i) in seeds_needed for n, i, _, _ in items),
                            anchor=anchor, expected_benefit=priority))
    batches.sort(key=lambda b: (not b["seed"], -b["score"], not b["anchor"], -b["expected_benefit"],
                                b["marginal_seconds"], b["layer_bundle"], b["missing_evals"]))
    pruned = [dict(block=n, assignment=menus[n][i].assignment,
                   reason=proofs[0]["reason"] if len({p["reason"] for p in proofs}) == 1 else "release_bounds",
                   releases=proofs) for (n, i), proofs in forced.items() if len(proofs) == len(budgets)]
    intervals = defaultdict(dict)
    for (n, f), estimate in estimates.items():
        row = asdict(estimate)
        intervals[n][f] = row | {k: None for k in ("scale", "upper") if row[k] == inf}
    pending_profiles = [n for n, b in legal_blocks.items() if b.get("relaxed_formats") and
                        not all(r["certified"] for r in releases)]
    return dict(estimates=dict(intervals), pending_profile_modules=pending_profiles, coverage=(pilot or {}).get("policy", {}).get("coverage", .9),
                schema="prismaquant.pact_frontier_acquisition.v1", currency="pact_v2_b2", scope=scope,
                releases=releases, certified=all(r["certified"] for r in releases), features=features,
                seed_unit_formats=dict(seed_menu), deferred_extremes={n: fs for n, fs in deferred.items() if fs},
                domain_exclusions=[*exclusions, *resources], forced_exclusions=pruned, missing_evals=sorted(missing_evals),
                missing_wires=sorted(missing_wires), resident_requests=resident_requests, missing_censuses=resident_requests, next_batches=batches)
