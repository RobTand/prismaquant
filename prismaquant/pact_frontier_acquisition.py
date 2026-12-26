"""Buy scoped Stage 1 observations under each release's resident cap."""
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from math import fsum, inf, isfinite, nextafter, prod
from functools import cache, lru_cache
from heapq import heapify, heappop, heappush
from typing import Callable

from .activation_operators import weight_format
from .pact_campaign_roles import format_lane
from .pact_continuous_surface import Choice, WireCatalog, campaign_estimates, observation_lower, water_fill
from .pact_v2_block import checked_map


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
    shared: tuple
    latency: Fraction | None
    unpriced: Callable | None = None

    def point(self, price, field):
        return self.unpriced(price, field) if self.unpriced else (self.bytes_min, getattr(self, field))


def _best_point(points, price):
    """Use the cheapest byte endpoint at infinity and the smaller slope at a tie."""
    return min(points, key=None if price is None else lambda p: (p[1] + price*p[0], p[0]))


def _dual(menus, cap, field):
    """Intersect supporting lines of the exact lower envelope at the cap."""
    def at(price):
        selected = [_best_point((r.point(price, field) for r in rows), price) for rows in menus.values()]
        return sum(size for size, _ in selected), sum(loss for _, loss in selected)
    small, large = at(None), at(0)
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


def _integer_bound(menus, cap, limit, latency):
    """Retain shared owners until their last possible use. Drop only dominated byte totals."""
    last = {k: i for i, rows in enumerate(menus.values()) for r in rows for k, _ in r.shared}
    states = {(frozenset(), 0, 0): Fraction(0)}
    for i, rows in enumerate(menus.values()):
        if len(rows)*len(states) > limit:
            return None
        expanded = {}
        for (held, elapsed, used), loss in states.items():
            for r in rows:
                size = used + r.bytes_min + sum(n for k,n in r.shared if k not in held)
                delay = elapsed + (r.latency or 0) if latency is not None else 0
                if size > cap or latency is not None and delay > latency:
                    continue
                live = frozenset(k for k in held.union(k for k,_ in r.shared) if last[k] > i)
                key = live, delay, size
                expanded[key] = min(expanded.get(key, inf), loss+r.lower)
        states, best = {}, {}
        for key, loss in sorted(expanded.items(), key=lambda item: item[0][2]):
            if loss < best.get(key[:2], inf):
                states[key] = best[key[:2]] = loss
    return min(states.values(), default=None)


def _outward(number, direction):
    if number is None:
        return None
    value = float(number)
    return nextafter(value, direction) if (value > number if direction < 0 else value < number) else value


def _group_menus(domain, groups, cost, tie):
    return [sorted((sum(cost(n, f) for n in group), sum(tie(n, f) for n in group), format_lane(f)[2], f)
                   for f in set.intersection(*(set(domain[n]) for n in group))) for group in groups]


def _best_profile(groups, menus, priced, accepts=None):
    """Visit the product in exact (cost, tie) order, skipping explicit assignments."""
    if not all(menus):
        return None, None
    start = (0,) * len(groups)
    queue, seen = [(sum(menu[0][0] for menu in menus), sum(menu[0][1] for menu in menus), start)], {start}
    while queue:
        loss, tie, offsets = heappop(queue)
        assignment = {n: menu[j][-1] for group, menu, j in zip(groups, menus, offsets) for n in group}
        if tuple(sorted(assignment.items())) not in priced and (accepts is None or accepts(assignment)):
            return assignment, loss
        for i, (menu, j) in enumerate(zip(menus, offsets)):
            if j+1 < len(menu):
                step = (*offsets[:i], j+1, *offsets[i+1:])
                if step not in seen:
                    heappush(queue, (loss + menu[j+1][0] - menu[j][0], tie + menu[j+1][1] - menu[j][1], step))
                    seen.add(step)
    return None, None


def _unpriced_profile(domain, groups, cost, priced, accepts=None):
    menus = _group_menus(domain, groups, cost, lambda n, f: 0)
    return _best_profile(groups, menus, priced, accepts)


def _forced_prices(groups, menus, priced, winner, best):
    """Fix each group in turn. Only a priced completion needs another heap search."""
    base = sum(menu[0][0] for menu in menus)
    first = {n: menu[0][-1] for group, menu in zip(groups, menus) for n in group}
    owner = {n: i for i, group in enumerate(groups) for n in group}
    conflicts = set()
    for items in priced:
        changed = {owner[n] for n, f in items if first[n] != f}
        if len(changed) == 1:
            i, = changed
            conflicts.add((i, dict(items)[groups[i][0]]))
    for i, (group, menu) in enumerate(zip(groups, menus)):
        for row in menu:
            fmt = row[-1]
            if fmt == winner[group[0]]:
                value = best
            elif fmt == menu[0][-1] or (i, fmt) in conflicts:
                _, value = _best_profile(groups, [*menus[:i], [row], *menus[i+1:]], priced)
                if value is None:
                    continue
            else:
                value = base - menu[0][0] + row[0]
            for n in group:
                yield (n, fmt), value


def _single_upgrade(domain, groups, size, loss, priced, cap, fits, smallest):
    """Rank individual moves from the minimum-byte stack before pricing whole assignments."""
    base, minimum = _unpriced_profile(domain, groups, size, ())
    moves = []
    for i, group in enumerate(groups):
        unit = group[0]
        old = base[unit]
        for fmt in set.intersection(*(set(domain[n]) for n in group)):
            if fmt == old or minimum + sum(size(n, fmt) - size(n, old) for n in group) > cap:
                continue
            delta = sum(loss(n, fmt) - loss(n, old) for n in group)
            moves.append((delta, format_lane(fmt)[2], fmt != smallest[unit], i, fmt))
    heapify(moves)
    while moves:
        _, _, _, i, fmt = heappop(moves)
        candidate = base | dict.fromkeys(groups[i], fmt)
        if tuple(sorted(candidate.items())) not in priced and fits(candidate):
            return candidate
    return smallest


def _cell_prices(rows, price):
    """Minimum block price with each missing cell fixed, including its current prefix."""
    forced = {}
    for row in rows:
        if not row.unpriced:
            value = row.lower + price * row.bytes_min
            for key in row.missing:
                forced[key] = min(forced.get(key, inf), value)
    if forced:
        for row in rows:
            if row.unpriced:
                row.unpriced(price, "lower", forced)
    return forced


def _mixed_choices(block, domain, cell, priced, caps):
    groups = block.get("profile_groups", [(n,) for n in domain])
    floors = block.get("member_byte_floors", {})
    def size(n, f):
        return floors.get(n, {}).get(f, 0)
    smallest, floor = _unpriced_profile(domain, groups, size, priced)
    if floor is None:
        return
    routed = block.get("structure") == "routed_moe"
    lane = format_lane(next(iter(domain.values()))[0])[:2]
    limit = block.get("class_limits", {}).get(lane, block.get("max_classes", 4))
    pairs = list(zip(groups[::2], groups[1::2])) if routed else []
    opening = block.get("class_opening_bytes", {}).get(lane, 0)
    products = [(groups, opening)]
    if opening:
        # A single expert class can still have distinct gate/up and down rates.
        shared = [tuple(n for pair in pairs for n in pair[j]) for j in (0, 1)]
        products.append((shared, 0))
        _, single = _unpriced_profile(domain, shared, size, priced)
        floor = min(floor + opening, single if single is not None else inf)
    if floor > caps[-1]:
        return

    points = {}
    def support(price, field, forced=None):
        """Price the independent product and its one-class exception at the same slope."""
        if forced is None and (price, field) in points:
            return points[price, field]
        def loss(n, f):
            return cell(n, f)[int(field == "statistical")]
        def cost(n, f):
            return loss(n, f) + price * size(n, f)
        candidates = []
        primary, tie = (size, loss) if price is None else (cost, size)
        for partition, extra in products:
            menus = _group_menus(domain, partition, primary, tie)
            winner, value = _best_profile(partition, menus, priced)
            if winner is None:
                continue
            candidates.append((extra + sum(size(*k) for k in winner.items()), sum(loss(*k) for k in winner.items())))
            if forced is not None:
                for k, v in _forced_prices(partition, menus, priced, winner, value):
                    if k in forced:
                        forced[k] = min(forced[k], v + price * extra)
        points[price, field] = _best_point(candidates, price)
        return points[price, field]

    def classes(assignment):
        return len({(assignment[g[0]], assignment[d[0]]) for g,d in pairs})
    @lru_cache(maxsize=16)
    def charge(items):
        assignment = dict(items)
        minimum = sum(size(n, f) for n, f in items) + (opening if classes(assignment) > 1 else 0)
        return max(minimum, block["profile_bytes"](assignment)) if "profile_bytes" in block else minimum

    seen, requested = set(), set()
    for index in (0, 1):
        def loss(n, f):
            return cell(n, f)[index]
        cheapest, _ = _unpriced_profile(domain, groups, loss, priced)
        if index == 0:
            optimistic = cheapest
        key = tuple(cheapest.items())
        if key in seen:
            continue
        seen.add(key)
        search = groups
        if len(pairs) > limit and (limit == 1 or prod(len(domain[g[0]]) for g in groups) > 4096):
            # Couple experts before the search on large stacks. Preserve the independent bound above.
            order = sorted(pairs, key=lambda p: tuple(format_lane(cheapest[g[0]])[2] for g in p))
            search = [tuple(n for pair in order[i*len(order)//limit:(i+1)*len(order)//limit] for n in pair[j])
                      for i in range(limit) for j in (0,1)]
        exhaustive = prod(len(domain[g[0]]) for g in search) <= 4096
        for cap in caps:
            if floor > cap:
                continue
            def fits(a):
                return classes(a) <= limit and charge(tuple(a.items())) <= cap
            candidate = cheapest
            if not fits(candidate):
                if exhaustive:
                    candidate, _ = _unpriced_profile(domain, search, loss, priced, fits)
                    if candidate is None and (search == groups or limit == 1):
                        # Every executable profile left in this domain exceeds the cap.
                        floor = cap + 1
                        continue
                elif search != groups:
                    candidate, _ = _unpriced_profile(domain, search, loss, priced)
                    if candidate and not fits(candidate):
                        candidate, _ = _unpriced_profile(domain, search, size, priced)
                # One expert can fit even if its entire group cannot.
                if not candidate or not fits(candidate):
                    candidate = (_single_upgrade(domain, groups, size, loss, priced, cap, fits, smallest)
                                 if routed and limit > 1 else smallest)
            if candidate and fits(candidate):
                key = tuple(sorted(candidate.items()))
                if key not in requested:
                    yield dict(assignment=candidate, profile="mixed", resident_lower_bytes=charge(tuple(candidate.items())))
                    requested.add(key)
    # The integer DP needs all tradeoffs. Its placeholder keeps the two independent floors.
    if floor <= caps[-1]:
        yield dict(assignment=optimistic, profile="independent", relaxation=True, resident_lower_bytes=floor,
                   unpriced=support)


def _sharing_allowances(policy, budgets, blocks):
    """Protect every sharing cap. A different menu or a weighted objective can invalidate U."""
    if policy is None:
        return {}
    ladder = policy.get("budgets", budgets)
    weighted = policy.get("gamma") is not None
    alpha = 0 if weighted else policy.get("alpha", .005)
    values = alpha if isinstance(alpha, (list, tuple)) else [alpha] * len(ladder)
    max_classes = policy.get("max_classes", 4)
    restricted = any(max(b.get("class_limits", {}).values(), default=b.get("max_classes", 4)) > max_classes
                     for b in blocks.values() if b.get("structure") == "routed_moe")
    allowances = {}
    for budget, value in zip(ladder, values, strict=True):
        cap, = budget["resident_by_rank"] if "resident_by_rank" in budget else (budget["resident_bytes"],)
        allowance = Fraction(str(value))
        if allowance < 0:
            raise ValueError("invalid per-release allowance")
        if restricted or budget.get("formats") or weighted:
            allowances[cap] = None
        elif allowances.get(cap, 0) is not None:
            allowances[cap] = max(allowances.get(cap, 0), allowance)
    return allowances


def _fit_features(features, blocks, plan, inputs, base):
    """Bind acquisition to the fit capture. Native gradients include the router. Unit fallbacks do not."""
    from .pact_campaign_io import pin, read_pin, require, require_fit_calibration, routed_hessian_policy, trace_digests

    require({"hessian_reference", "fit_ids"} <= inputs.keys(), "missing fit capture")
    ref = inputs["hessian_reference"]
    descriptor = read_pin(base, ref)
    manifest = descriptor["canonical_capture"]
    capture = read_pin(pin(base, ref).path.parent, manifest)["identity"]
    calibration = capture["calibration"]
    require(descriptor["provenance"] == dict(calibration, hessian_role="fit")
            and calibration["fit_ids_file_sha256"] == inputs["fit_ids"]["sha256"]
            and all(calibration.get(k + "_sha256") == inputs.get(k, {}).get("sha256")
                    for k in ("routing_traces", "route_capture", "source_files")),
            "acquisition capture differs from the fit population")
    policy = routed_hessian_policy(inputs)
    require_fit_calibration(plan, calibration, policy | trace_digests(inputs))
    fisher = capture.get("hout_diag_provenance")
    require(("hout_diags" in inputs) == (fisher is not None)
            and capture.get("hout_diag_sha256") == inputs.get("hout_diags", {}).get("sha256"),
            "output Fisher differs from fit capture")
    silent, inactive = set(), set()
    if fisher is not None:
        silent = set(fisher["unrouted_fallback_units"])
        inactive = set(fisher["zero_grad_fallback_units"])
        require(fisher.get("normalization", "per_token") == "per_token"
                and fisher.get("route_weight_included", True) is True
                and not silent & inactive and not (silent | inactive) & fisher.get("floored_zero_rows", {}).keys()
                and (silent | inactive) <= capture["units"].keys(),
                "conflicting Fisher normalization or fallback lists")
    bound = {}
    for module, block in blocks.items():
        units = (block["choices"][0]["assignment"] if block.get("choices") else block["relaxed_formats"][0])
        for name in units:
            expert = plan["expert_units"].get(name)
            key = (expert["tensor"] if expert else plan["source_keys"][name]).removesuffix(".weight")
            fallback = key in silent or key in inactive
            row = features.get(name, {})
            expected = dict(capture_identity=manifest["sha256"], normalization="per_token", fallback_diagonal=fallback)
            if expert:
                # Blended gate/up Hessians count every token. The layer receipt counts expert selections.
                layer = capture.get("moe_hessian_layers", {}).get(module)
                require(bool(layer) == bool(policy), f"{name}: inconsistent routed Hessian receipt")
                count = layer["routed_tokens"][expert["expert"]] if layer else descriptor["counts"][key]
                require(type(count) is int and count >= 0 and (fisher is None or (count == 0) == (key in silent)),
                        f"{name}: route count differs from Fisher fallback")
                expected["route_count"] = count
            mass = "output_fisher_mass" in row
            expected["route_weight_included"] = bool(expert and mass and not fallback)
            require(key in capture["units"] and (not mass or fisher is not None) and (expert or key not in silent)
                    and (name not in features or {"capture_identity", "normalization"} <= row.keys())
                    and (expert or not ({"route_count", "route_second_moment"} & row.keys()))
                    and all(type(row[k]) is type(v) and row[k] == v for k, v in expected.items() if k in row),
                    f"{name}: ranking features differ from fit capture")
            if name in features or fallback or expected.get("route_count") == 0:
                bound[name] = row | expected
    require(features.keys() <= bound.keys(), "ranking features outside the acquisition roster")
    return bound


def _require_budgets(budgets, fixed_bytes):
    """Refuse the first malformed budget."""
    for budget in budgets:
        fixed, resident = budget.get("fixed_bytes", fixed_bytes), budget.get("resident_bytes")
        if type(fixed) is not int or fixed != fixed_bytes:
            raise ValueError("budget differs from captured fixed resident charge")
        if type(resident) is not int or resident < fixed:
            raise ValueError("invalid release cap")


def _incumbent(task):
    """The measured incumbent of one budget, ``None``, or the exception that the budget must raise at its turn."""
    known, cap, latency = task
    try:
        if (all(known.values()) and sum(min(c.resident_bytes for c in row) for row in known.values()) <= cap
                and (latency is None or sum(min(c.latency_ms for c in row) for row in known.values()) <= latency)):
            return water_fill(known, cap, latency_budget_ms=latency)
    except Exception as error:
        return None if isinstance(error, ValueError) and "infeasible" in str(error).lower() else error


def propose(observations, legal_blocks, budgets, inventory, *, fixed_bytes=0, tol=.005, abs_tol=0.,
            scope=None, pilot=None, features=None, fit_capture=None, exclusions=(), layers_per_shard=1,
            load_seconds=None, encode_seconds=None, score_seconds=None, timings=None, release_sharing=None,
            max_dp_work=250000, resident_replay=None, ordered_map=map):
    """Price a complete legal block menu using verified, same-draw Stage 1 rows.

    Each choice binds its assignment to an optimistic byte charge and an optional
    verified resident census. A relaxation can challenge an incumbent but cannot win it.
    Timings use the masked replay's structure and format keys. Charge each layer load once
    and one teacher sweep per scoring shard. Explicit unit costs override the timing table.
    A missing encode, score or load time retains the unit cost. ``ordered_map`` runs the incumbent
    solve of each budget and returns them in budget order. One serial pass then prunes and selects.
    Every budget is checked before the first solve. ``water_fill`` can use one HiGHS thread for each
    CPU, so a parallel map must own that CPU budget.
    """
    if (not legal_blocks or not budgets or type(fixed_bytes) is not int or fixed_bytes < 0 or
            not all(isfinite(v) and v >= 0 for v in (tol, abs_tol))
            or type(layers_per_shard) is not int or layers_per_shard < 1):
        raise ValueError("invalid acquisition policy")
    _require_budgets(budgets, fixed_bytes)
    features = features or {}
    sharing = _sharing_allowances(release_sharing, budgets, legal_blocks)
    requested = len(budgets)
    covered = {b["resident_bytes"] for b in budgets if b.get("isolated_latency_ms") is None}
    budgets = [*budgets, *(dict(resident_bytes=c) for c in sorted(sharing.keys() - covered))]
    _require_budgets(budgets[requested:], fixed_bytes)
    if pilot and not scope:
        raise ValueError("a pilot requires a fit identity")
    if features and (not scope or not fit_capture):
        raise ValueError("ranking features require a pinned fit capture")
    if fit_capture and (features or pilot):
        features = _fit_features(features, legal_blocks, *fit_capture)
    estimates = campaign_estimates(observations, legal_blocks, scope or "unscoped", pilot or {})
    timings = timings or {}
    def seconds(value, *keys):
        for k in keys:
            if isinstance(value, dict):
                value = value[k]
        if type(value) not in (float, int) or not isfinite(value) or value < 0:
            raise ValueError("invalid marginal seconds")
        return value

    def marginal(unit, fmt, field, override):
        # Replay timings key encodes by physical format and scores by activation format.
        if override is not None:
            return seconds(override, unit, fmt)
        row = timings.get(structures[unit], {}).get(fmt, {})
        return seconds(row.get(field, 1.))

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
    structures = {}
    # Reserve mandatory private bytes in the other blocks before choosing a census to request.
    floors = {name: min((r.get("private_bytes", r.get("resident_lower_bytes", r.get("resident_bytes"))) or 0
                         for r in block.get("choices", ())), default=0)
              for name, block in legal_blocks.items() if not block.get("relaxed_formats")}
    caps = sorted({b["resident_bytes"] - fixed_bytes - sum(floors.values()) for b in budgets})
    for name, block in legal_blocks.items():
        opts, feasible = [], []
        rates = defaultdict(lambda: defaultdict(set))
        choices = list(block.get("choices", ()))
        relaxations = block.get("relaxed_formats", ())
        roster = set(choices[0]["assignment"] if choices else next(iter(relaxations), {}))
        if not roster or structures.keys() & roster:
            raise ValueError("invalid acquisition block ownership")
        structures.update(dict.fromkeys(roster, block.get("structure", "dense")))
        explicit = {tuple(sorted(c["assignment"].items())) for c in choices}
        for domain in relaxations:
            # Independent member choices include every fused or K-class schedule.
            if domain.keys() != roster or not all(domain.values()):
                raise ValueError("incomplete class relaxation")
            for n, formats in domain.items():
                for fmt in formats:
                    family, operator, q = format_lane(fmt)
                    rates[n, family, operator][q].add(fmt)
            choices.extend(_mixed_choices(block, domain, cell, explicit, caps))
        for choice in choices:
            assignment = choice["assignment"]
            if assignment.keys() != roster:
                raise ValueError("incomplete block assignment")
            cells = list(assignment.items())
            lower, band, known = zip(*(cell(n, f) for n, f in cells))
            missing = frozenset(k for k, ok in zip(cells, known) if not ok)
            size = choice.get("resident_bytes")
            shared = tuple(choice.get("shared_backings", ()))
            private = choice.get("private_bytes", size)
            floor = choice.get("resident_lower_bytes", private if private is not None else 0)
            if (type(floor) is not int or floor < 0 or size is not None and (type(size) is not int or size < floor)):
                raise ValueError("invalid resident interval")
            if size is not None:
                if type(private) is not int or private < 0 or size != private + sum(n for _,n in shared):
                    raise ValueError("shared backing prices differ from census")
                floor = private
            delay = choice.get("latency_ms")
            if delay is not None:
                delay = Fraction(str(delay))
                if delay < 0:
                    raise ValueError("invalid measured latency")
            relaxed = choice.get("relaxation", False)
            complete = size is not None and not relaxed and not missing and all(has_wire(*k) for k in cells)
            opt = _Option(assignment, sum(lower), sum(band), floor, size, missing, complete,
                          choice.get("profile", "uniform"), relaxed, shared, delay, choice.get("unpriced"))
            opts.append(opt)
            if complete:
                feasible.append(Choice(assignment, float(opt.lower), private, None if delay is None else float(delay), shared))
            for unit, fmt in cells:
                family, op, q = format_lane(fmt)
                rates[unit, family, op][q].add(fmt)
        for (unit, family, op), domain in rates.items():
            anchors = snap_anchors(domain, seed_rates(block.get("structure", "dense"), family, op))
            seeds.update((unit, family, op, q) for q in anchors)
            seed_menu[unit].extend(f for q in anchors for f in sorted(domain[q]))
            deferred[unit].extend(f for q in sorted({min(domain), max(domain)}-set(anchors)) for f in sorted(domain[q]))
        menus[name], measured[name] = opts, feasible

    releases, gains, seeds_needed, forced = [], defaultdict(dict), set(), defaultdict(list)
    thresholds, sharing_pending = {}, False
    can_stop = True
    min_bytes = {name: min(r.bytes_min for r in rows) for name, rows in menus.items()}
    minimum = sum(min_bytes.values())
    min_delay = {name: min(r.latency or 0 for r in rows) for name, rows in menus.items()}
    total_delay = sum(min_delay.values())
    resources = []
    has_bands = any(e.calibrated and e.interval_type != "exact" for e in estimates.values())
    weights = [b.get("weight", 1.) for b in budgets]
    if not all(isfinite(w) and w > 0 for w in weights):
        raise ValueError("invalid release weights")
    known_menus = [{n: [c for c in row if b.get("isolated_latency_ms") is None or c.latency_ms is not None]
                    for n, row in measured.items()} for b in budgets]
    limits = [(b["resident_bytes"] - fixed_bytes, b.get("isolated_latency_ms")) for b in budgets]
    incumbents = checked_map(ordered_map, _incumbent, ((limit, (known, *limit)) for known, limit in zip(known_menus, limits)))
    for m, (budget, known, (cap, latency), incumbent) in enumerate(zip(budgets, known_menus, limits, incumbents, strict=True)):
        if isinstance(incumbent, Exception):
            raise incumbent
        resident = None
        if incumbent is not None:
            selected = {n: f for c in incumbent.values() for n, f in c.assignments.items()}
            resident = (resident_replay(selected) if resident_replay else fixed_bytes + sum(c.resident_bytes for c in incumbent.values())
                        + sum(dict(pair for c in incumbent.values() for pair in c.shared_backings).values()))
            if resident > budget["resident_bytes"]:
                raise ValueError("replayed resident census exceeds cap")
        upper = None if incumbent is None else sum(sum(cell(n, f)[0] for n, f in c.assignments.items())
                                                    for c in incumbent.values())
        remaining = {n: [] for n in menus}
        excluded = set()
        for name, options in menus.items():
            for i, r in enumerate(options):
                required = (r.bytes_min if r.bytes_verified is None else r.bytes_verified) + minimum - min_bytes[name]
                delay = (r.latency or 0) + total_delay - min_delay[name]
                if required <= cap and (latency is None or delay <= Fraction(str(latency))):
                    remaining[name].append(r)
                    continue
                proof = dict(version=1, reason="resource", scope=scope, release=m, block=name, profile=r.profile,
                             assignment=r.assignment, resident_lower_bytes=required, variable_cap=cap)
                if latency is not None:
                    proof.update(latency_lower_ms=_outward(delay, -inf), latency_cap_ms=latency)
                resources.append(proof)
                forced[name, i].append(proof)
                excluded.add((name, i))
        possible = all(remaining.values())
        dual, price = _dual(remaining, cap, "lower") if possible else (None, Fraction(0))
        stat, _ = _dual(remaining, cap, "statistical") if possible and has_bands else (dual, price)
        def certified(bound):
            return upper is not None and bound is not None and (upper == 0 or
                (upper-bound < Fraction(tol)*bound if bound > 0 else upper <= abs_tol))
        bound = dual
        if upper is not None and not certified(bound):
            discrete = _integer_bound(remaining, cap, max_dp_work, None if latency is None else Fraction(str(latency)))
            if discrete is not None:
                bound = max(bound, discrete)
        done = certified(bound)
        def priced(row):
            size, loss = row.point(price, "lower")
            return loss + price * size
        minima = {n: min(map(priced, rows)) for n, rows in (remaining if possible else menus).items()}
        base = sum(minima.values()) - price*cap
        sharing_active = latency is None and budget["resident_bytes"] in sharing
        allowance = sharing[budget["resident_bytes"]] if sharing_active else 0
        limit = upper * (1 + allowance) if upper is not None and allowance is not None else None
        can_stop &= limit is not None
        pending = False
        for name, options in menus.items():
            if limit is not None:
                for key, value in _cell_prices(options, price).items():
                    rest = value - cell(*key)[0]
                    thresholds[key] = max(thresholds.get(key, 0), limit - base + minima[name] - rest)
            a = min((sum(cell(n, f)[0] for n, f in c.assignments.items())+price*c.resident_bytes
                     for c in known[name]), default=None)
            seed_size = min((r.bytes_min for r in options if not r.relaxation), default=None)
            for i, r in enumerate(options):
                if (name, i) in excluded:
                    continue
                fixed_lower = base - minima[name] + priced(r)
                if limit is not None and fixed_lower > limit:
                    if not r.relaxation:
                        forced[name, i].append(dict(release=m, reason="forced_choice_lower_bound",
                            lower=_outward(fixed_lower, -inf), incumbent=_outward(upper, inf), elimination_limit=_outward(limit, inf)))
                    continue
                # Sharing must resolve every remaining contender before it spends its allowance.
                pending |= sharing_active and not r.complete
                if r.relaxation or (done and not sharing_active) or dual is None:
                    continue
                if upper is None and r.bytes_min == seed_size:
                    seeds_needed.add((name, i))
                gain = max(0, a-r.lower-price*r.bytes_min) if a is not None else 0
                gains[name, i][m] = float(gain / max(upper or 1, Fraction(1, 10**30))) * weights[m]/sum(weights)
        sharing_pending |= pending
        releases.append(dict(budget=budget, resident_bytes=resident, resident_cap_verified=incumbent is not None, assignment=None if incumbent is None else
                             {n: f for c in incumbent.values() for n, f in c.assignments.items()},
                             incumbent=_outward(upper, inf), dual_lower=_outward(dual, -inf), price=float(price),
                             lower=_outward(bound, -inf), certified=done and not pending, relaxation_feasible=dual is not None,
                             relative_gap=(float((upper-bound)/bound) if upper is not None and bound else None),
                             statistical_relative_gap=(float((upper-stat)/stat) if upper is not None and stat else None),
                             statistical_lower=_outward(stat, -inf),
                             statistical_mode="marginal_pilot_intervals" if has_bands else "no_calibrated_cells"))

    # Dense composition reads every uniform anchor even when it cannot win on its own.
    dependencies = set()
    for name, rows in menus.items():
        if legal_blocks[name].get("structure") == "routed_moe":
            continue
        anchors = {next(iter(r.assignment.values())): i for i, r in enumerate(rows) if len(set(r.assignment.values())) == 1}
        for i, r in enumerate(rows):
            if (name, i) in gains and r.bytes_verified is None and len(set(r.assignment.values())) > 1:
                for fmt in set(r.assignment.values()):
                    if fmt not in anchors:
                        continue
                    anchor = name, anchors[fmt]
                    gains[anchor].update(gains[name, i])
                    dependencies.add(anchor)

    candidates = defaultdict(list)
    if not can_stop:
        thresholds.clear()
    for name, i in dependencies:
        for key in menus[name][i].missing:
            thresholds.pop(key, None)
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
            candidates[layer//layers_per_shard].append((name, i, r, wires))
    batches = []
    for bundle, items in candidates.items():
        by_release = defaultdict(dict)
        evals, wires = set(), set()
        for name, i, r, absent in items:
            evals.update(r.missing)
            wires.update(absent)
            for m, gain in gains[name, i].items():
                by_release[m][name] = max(by_release[m].get(name, 0.), gain)
        delta = sum(sum(blocks.values()) for blocks in by_release.values())
        layers = {legal_blocks[n]["layer"] for n, _, _, _ in items}
        loads = load_seconds if load_seconds is not None else timings.get("load_seconds", 1.)
        load = fsum(seconds(loads.get(str(layer), 1.) if isinstance(loads, dict) else loads) for layer in layers)
        teacher = seconds(timings.get("teacher_seconds", 0.)) if evals else 0.
        encode = fsum(marginal(*k, "encode_seconds", encode_seconds) for k in wires)
        score = fsum(marginal(*k, "score_seconds", score_seconds) for k in evals)
        duration = load + teacher + encode + score
        if duration <= 0:
            raise ValueError("a nonempty acquisition batch needs positive marginal seconds")
        formats = defaultdict(list)
        early = defaultdict(dict)
        for n, f in sorted(evals):
            formats[n].append(f)
            if (n, f) in thresholds:
                early[n][f] = _outward(thresholds[n, f], inf)
        wire_formats = {n: set(fs) for n, fs in formats.items()}
        for _, _, option, absent in items:
            for n, f in option.assignment.items():
                if (n, weight_format(f)) in absent:
                    wire_formats.setdefault(n, set()).add(f)
        anchor = any((n, *format_lane(f)) in seeds for n, f in evals)
        def benefit(n, f):
            data = features.get(n, {})
            if data.get("route_count") == 0:
                return 0.
            if "expected_benefit" in data:
                return data["expected_benefit"]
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
                   releases=proofs) for (n, i), proofs in forced.items() if len(proofs) == len(budgets) and (n,i) not in dependencies]
    intervals = defaultdict(dict)
    for (n, f), estimate in estimates.items():
        row = asdict(estimate)
        intervals[n][f] = row | {k: None for k in ("scale", "upper") if row[k] == inf}
    pending_profiles = [n for n, b in legal_blocks.items() if b.get("relaxed_formats") and
                        not all(r["certified"] for r in releases)]
    return dict(estimates=dict(intervals), pending_profile_modules=pending_profiles, coverage=(pilot or {}).get("policy", {}).get("coverage", .9),
                schema="prismaquant.pact_frontier_acquisition.v1", currency="pact_v2_b2", scope=scope,
                releases=releases[:requested], additional_sharing_caps=releases[requested:], sharing_pending=sharing_pending,
                certified=all(r["certified"] for r in releases), features=features,
                seed_unit_formats=dict(seed_menu), deferred_extremes={n: fs for n, fs in deferred.items() if fs},
                domain_exclusions=[*exclusions, *resources], forced_exclusions=pruned, missing_evals=sorted(missing_evals),
                missing_wires=sorted(missing_wires), resident_requests=resident_requests, missing_censuses=resident_requests, next_batches=batches)
