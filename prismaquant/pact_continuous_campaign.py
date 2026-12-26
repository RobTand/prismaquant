"""Generate Tier 2 proposals from one Stage 3 price assembly."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from functools import lru_cache, partial
from itertools import groupby
from math import fsum, isclose

from .activation_operators import candidate_scale_group_k, e2m1_multiclass_supported, family_default_scale_group_k, requires_input_global_scale, routed_scale_class
from .commingling_receipt import ScaleRung, expert_role_indices
from .pact_campaign_roles import dense_source_slices, format_lane, routed_class_limit
from .pact_continuous_surface import B2Curve, Choice, WireCatalog, plan_ondemand_wire_targets, water_fill, wire_target
from .pact_frontier_acquisition import propose
from .pact_release_schedule import measured_class_count, share_releases as share_releases
from .pact_expert_classes import RoutedStorage, prepare_expert_partition
from .pact_v2_mixed_domain import _dense_window_bytes, _scale, _scheme


def captured_rates(table, scope, op, platform, image, phase_sizes):
    """Intersect a captured launch in each requested regime with the published rate rule."""
    from .pact_campaign_io import cell_attests_launch
    from .pact_continuous_surface import continuous_domain

    rates = continuous_domain(op.family, op.structure, op.activation_contract, "down_proj").rates
    return {q for q in rates if all(
        cell_attests_launch(table, scope, op, op.launches[phase], platform, m, image, rung=q)
        for phase, m in phase_sizes.items())}


def uniform_geometry_rates(op, info, platform, degree, rank, rates):
    """Require every physical role to support this uniform rate on the measured rank."""
    from .tessera_menu import tessera_shape_legal

    if op.structure == "routed_moe":
        layout = RoutedStorage(op.family, op.activation_contract, platform, info["native_library"],
                               info["hidden_size"], info["intermediate_size"], (), degree, rank)
        return rates.intersection(layout.legal_rates("gate_proj"), layout.legal_rates("down_proj"))
    shapes = set()
    for wire_rows, local_rows in zip(dense_source_slices(info), op.role_rows, strict=True):
        if len(wire_rows) == 1:
            shapes.add((local_rows, op.columns))
        elif sum(wire_rows) == local_rows:
            shapes.update((rows, op.columns) for rows in wire_rows)
        else:
            raise ValueError("affine latency needs the rank-local row count of each fused wire slice")
    return {q for q in rates if all(tessera_shape_legal(op.family, q, shape, structure="dense")[0] for shape in shapes)}


def _dense_cohort_key(op, q, scale_group_k=None, *, siblings=True):
    """Compatibility key for sibling rates in one fused dense module (FP8 run-pair + C8 scale plane)."""
    pair = None
    if siblings and op.family == "TESSERA_E4M3_K1":
        lo, rem = divmod(q, 256)
        pair = lo, lo + bool(rem)
    return pair, _scale(op.family, op.rung(q, scale_group_k)) is None


def _operator_menu(module, op, info, curves, storage, max_classes, resident_anchors, affine):
    common = sorted(set.intersection(*(set(c.rates) for c in curves)))
    if len({_scheme(op.family,q,op.structure,op.activation_contract) for c in curves for q in c.rates}) != 1:
        raise ValueError(f"{module}: continuous rates span incompatible module schemes")
    routed = op.structure == "routed_moe"
    if routed:
        triples = expert_role_indices(op.role_order)
        def size(qs):
            if any(qs[g] != qs[u] for g,u,_ in triples):
                raise ValueError("gate and up need the same q256")
            return storage.parts([(qs[g],qs[d]) for g,_,d in triples])[0]
    else:
        slices = dense_source_slices(info)
        physical = replace(op, role_rows=tuple(n for group in slices for n in group))
        owners = [i for i, group in enumerate(slices) for _ in group]
        groups = [dict(c.scale_groups) for c in curves]
        def size(qs):
            return _dense_window_bytes(physical, [op.rung(qs[i], groups[i].get(qs[i])) for i in owners])
    lut = routed and storage.uses_tables
    for q, size_measured in resident_anchors.items():
        if not lut and size([q]*len(curves)) != size_measured:
            raise ValueError(f"{module} R{q}: resident formula differs from Stage 2 census")
    def option(qs, ms=None):
        return Choice({c.unit:c.format_at(q) for c,q in zip(curves,qs,strict=True)},
                      fsum(c.prediction(q) for c,q in zip(curves,qs,strict=True)), size(qs), ms)
    def latency(q):
        if q in affine:
            default = family_default_scale_group_k(op.family)
            k = affine[q]["cell"].get("scale_group_k", default)
            if all((dict(c.scale_groups).get(q) or op.default_scale_group_k or default) == k for c in curves):
                return affine[q]["latency_ms"]
    uniform = [option([q]*len(curves), latency(q)) for q in common]

    if lut:
        uniform = [replace(c, resident_bytes=resident_anchors[q]) if q in resident_anchors else c
                   for q,c in zip(common, uniform, strict=True)]
    if routed:
        by_name = {c.unit:c for c in curves}
        partition = prepare_expert_partition(by_name, storage, max_classes=max_classes)
        def select(price):
            profiles, size_bytes, loss = partition(price)
            assignments = {op.role_order[i]:curves[i].format_at(q)
                           for triple,(a,b) in zip(triples,profiles.tolist(),strict=True)
                           for i,q in zip(triple,(a,a,b),strict=True)}
            return Choice(assignments, loss, size_bytes)
    else:
        # CUDA multi-role FP8 shares one run-pair and Tessera C8 serves one scale plane per dense module.
        def cohort(i, q):
            return _dense_cohort_key(op, q, groups[i].get(q), siblings=len(curves) > 1)
        group_menus = [{key: tuple(q for q in c.rates if cohort(i, q) == key) for key in map(partial(cohort, i), c.rates)}
                       for i, c in enumerate(curves)]
        cohorts = [[menu[key] for menu in group_menus] for key in group_menus[0]
                   if all(key in menu for menu in group_menus)]
        # Keep the discrete Pareto frontier after adding each physical sibling.
        # Two choices with the same bytes can share all future siblings in this cohort.
        for cohort in cohorts:
            base = [rates[0] for rates in cohort]
            fixed = size(base)
            states = {fixed: (0., ())}
            for i, (curve, rates) in enumerate(zip(curves, cohort, strict=True)):
                next_states = {}
                choices = [(q, size(base[:i]+[q]+base[i+1:])-fixed, curve.prediction(q)) for q in rates]
                for used, (loss, rungs) in states.items():
                    for q, size_delta, b2 in choices:
                        size_bytes = used + size_delta
                        candidate = loss + b2, rungs + (q,)
                        if size_bytes not in next_states or candidate < next_states[size_bytes]:
                            next_states[size_bytes] = candidate
                states = {}
                best_loss = float("inf")
                for size_bytes, candidate in sorted(next_states.items()):
                    if candidate[0] < best_loss:
                        states[size_bytes] = candidate
                        best_loss = candidate[0]
            for size_bytes, (_, rungs) in states.items():
                choice = option(rungs)
                if choice.resident_bytes != size_bytes:
                    raise ValueError(f"{module}: dense source byte prices are not additive")
                uniform.append(choice)
        if not uniform:
            raise ValueError(f"{module}: no jointly executable sibling choices")
        def select(price):
            return min(uniform, key=lambda c: (c.b2 + price*c.resident_bytes, c.resident_bytes))
    return uniform, select


def reference_lanes(request):
    references = {}
    for name, value in request["reference_formats"].items():
        formats = [value] if isinstance(value, str) else value
        if not isinstance(formats, list) or not formats:
            raise ValueError(f"{name}: expected at least one uniform reference format")
        for fmt in formats:
            lane = (name, *format_lane(fmt)[:2])
            if lane in references:
                raise ValueError(f"{name}: repeated reference for one family and activation contract")
            references[lane] = fmt
    return references


def _routed_storage(op, info, platform):
    # The common table is a lower bound until we inspect the selected wires.
    return RoutedStorage(op.family, op.activation_contract, platform, info["native_library"],
                         info["hidden_size"], info["intermediate_size"], (("0"*64,)*3,)*info["experts"])


def _table_floor(domain, inventory):
    """Pairwise disjoint digest sets need separate tables. An absent wire can share any table."""
    choices = []
    for unit, menu in domain.items():
        parts = [inventory.inspect(unit, fmt) for fmt in menu]
        if all(parts):
            choices.append({key for ((_, key),) in parts})
    held, seen = 0, set()
    for keys in sorted(choices, key=len):
        if None not in keys and seen.isdisjoint(keys):
            seen.update(keys)
            held += 1
    return max(1, held)


@lru_cache(maxsize=128)
def _routed_floors(storage, gates, downs, multi):
    """Isolate the producer's table and second-class costs from the rate differences."""
    q13, q2 = (tuple(map(_coordinate, menu)) for menu in (gates, downs))
    b13, b2 = storage.marginal_bytes(q13, q2)
    m13, m2 = min(b13), min(b2)
    count = len(storage.table_keys)
    profiles = [(q13[0], q2[0])] * count
    base = storage.parts(profiles)[0]
    table = opening = 0
    if storage.uses_tables:
        split = replace(storage, table_keys=(("0"*64, "0"*64, "1"*64),)*count)
        table = split.parts(profiles)[0] - base
    if multi and count > 1 and len(gates)*len(downs) > 1:
        i, j = divmod(1, len(downs))
        profiles[0] = q13[i], q2[j]
        opening = max(0, storage.parts(profiles)[0] - base - b13[i] - b2[j])
    gate = {f: n - m13 for f, n in zip(gates, b13, strict=True)}
    down = {f: n - m2 for f, n in zip(downs, b2, strict=True)}
    return base + count*(m13 + m2), gate, down, table, opening


def _prepare_lane(name, reference, op, info, members, costs, catalog, request, block, serving_rates, ms):
    if (tuple(members) != op.role_order or tuple(info["member_order"]) != op.role_order
            or info["format"] != reference or info["contract"] != op.activation_contract):
        raise ValueError(f"{name}: source roles or reference lane differ")
    curves = [B2Curve.fit(u, op.family, op.structure, op.activation_contract,
                          {f: row for f, row in costs[u].items() if "wire_health" not in row}) for u in op.role_order]
    from .digests import is_sha256hex
    from .pact_campaign_io import catalog_roles, role_digest
    static = requires_input_global_scale(op.activation_contract)
    for curve, role in zip(curves, info["source_roles"], strict=True):
        measured = costs[curve.unit][reference] if static else None
        for q, digest in curve.wires:
            fmt = curve.format_at(q)
            cell = costs[curve.unit][fmt]
            if static and (cell["input_global_scale"], cell["input_scales_sha256"]) != (
                    measured["input_global_scale"], measured["input_scales_sha256"]):
                raise ValueError(f"{curve.unit}: B2 anchor activation scale differs from the reference")
            if cell["shape"] != [role["rows"], role["cols"]] or not is_sha256hex(digest):
                raise ValueError(f"{curve.unit}: B2 anchor differs from source geometry or wire")
            roles = catalog_roles(catalog, fmt, curve.unit)
            if role_digest([r["source_wire_sha256"] for r in roles]) != digest:
                raise ValueError(f"{curve.unit}: B2 anchor wire differs from sparse catalog")
    rows = {}
    for option in block:
        fmts = set(option["assignment"].values())
        if len(fmts) == 1:
            fmt = fmts.pop()
            family, operator, q = format_lane(fmt)
            if (family, operator) == (op.family, op.activation_contract):
                if any(c.format_at(q) != fmt for c in curves):
                    raise ValueError(f"{name}: R{q} resident census differs from the fitted scale group")
                rows[q], = option["resident_bytes"]
    if not rows:
        raise ValueError(f"{name}: no uniform resident census")
    storage = None
    if op.structure == "routed_moe":
        groups = {c.scale_groups for c in curves}
        if len(groups) != 1:
            raise ValueError(f"{name}: routed rate interpolation requires one scale group per rate")
        storage = replace(_routed_storage(op, info, request["platform"]), scale_groups=groups.pop())
    elif not request["platform"].startswith("sm_"):
        raise ValueError("continuous dense residency requires a captured CUDA lane")
    from .tessera_menu import tessera_shape_legal
    physical = dense_source_slices(info) if storage is None else ()
    for i, c in enumerate(curves):
        if storage is not None:
            from .commingling_receipt import expert_projection_name
            permitted = set(storage.legal_rates(expert_projection_name(c.unit)))
        else:
            permitted = {q for q in c.rates if all(tessera_shape_legal(op.family,q,(n,op.columns),
                            structure="dense")[0] for n in physical[i])}
        legal = tuple(q for q in c.rates if q in serving_rates and q in permitted
                      and "wire_health" not in costs[c.unit].get(c.format_at(q), {}))
        if not legal:
            raise ValueError(f"{c.unit}: no qualified deployment rates at the measured shape")
        curves[i] = replace(c, rates=legal)
    uniform, select = _operator_menu(name, op, info, curves, storage, request["max_classes"], rows, ms)
    return curves, storage, uniform, select, rows


def _latency_prices(rows, module, phase, op, scope_digest):
    if not phase:
        return {}
    from .pact_stage2_affine import arm_cell

    cell = arm_cell(module, phase, vars(op))
    cell["scope_sha256"] = scope_digest
    matches = [row for row in rows if row["cell"] == cell]
    if len(matches) > 1:
        raise ValueError(f"{module}: ambiguous verified affine cell")
    return {p["q256"]: p for p in matches[0]["prices"]} if matches else {}


def _coordinate(fmt):
    q = format_lane(fmt)[2]
    k = candidate_scale_group_k(fmt)
    return ScaleRung(q, k) if k else q


def _routed_price(storage, units, formats, wires):
    """Return the exact producer price or a single-table floor while any wire is absent."""
    triples = expert_role_indices(tuple(units))
    rates = [_coordinate(fmt) for fmt in formats]
    if any(rates[g] != rates[u] for g,u,_ in triples):
        raise ValueError("gate and up must share one rung")
    profiles = [(rates[g], rates[d]) for g,_,d in triples]
    exact = True
    if storage.uses_tables:
        parts = [wires.inspect(n, f) for n, f in zip(units, formats, strict=True)]
        exact = all(parts)
        if exact:
            digests = [digest for ((_, digest),) in parts]
            keys = tuple(tuple(digests[i] for i in group) for group in triples)
            storage = replace(storage, table_keys=keys)
    size, metadata = storage.parts(profiles)
    return size, metadata, exact


def continuous_proposals(request, templates, members, costs, receipt, schedule, catalog, affine_rows, *,
                         serving_rates, blob_directory, layer_indices=None, fit_capture=None, fit_identity=None):
    """Keep proposals outside the admitted schedule. Bind every module to a captured lane."""
    if receipt.scope.tensor_parallel != 1:
        raise ValueError("continuous campaign budgets require a TP1 resident census")
    if set(request["reference_formats"]) != set(members):
        raise ValueError("reference_formats must cover every variable block")
    fixed, = schedule["fixed_resident"]
    if any(type(b.get("fixed_bytes", fixed)) is not int or b.get("fixed_bytes", fixed) != fixed for b in request["budgets"]):
        raise ValueError("budget differs from captured fixed resident charge")
    if "adaptive" in request:
        return adaptive_proposals(request, templates, members, costs, receipt, schedule, catalog, serving_rates,
                                  blob_directory, layer_indices=layer_indices, fit_capture=fit_capture, fit_identity=fit_identity)
    phase = request.get("latency_phase")
    from collections import defaultdict
    references = reference_lanes(request)
    menus, selects = defaultdict(dict), defaultdict(list)
    curves_by_unit, timing, bounds, stacks, census = {}, {}, [], {}, {}
    owners = {unit for group in members.values() for unit in group}
    blocks = {b[0]["operators"][0]["module"]:b for b in schedule["blocks"]}
    for lane, ref in references.items():
        name, family, operator = lane
        key = f"{ref}/{name}"
        op = receipt.scope.operators[key]
        timing[lane] = ms = _latency_prices(affine_rows, name, phase, op, receipt.scope_digest)
        curves, stacks[lane], uniform, select, census[lane] = _prepare_lane(
            name, ref, op, templates[key], members[name], costs, catalog, request,
            blocks[name], serving_rates[key], ms)
        curves_by_unit.update({(c.unit,family,operator):c for c in curves})
        menus[name].update({tuple(c.assignments[u] for u in members[name]):c for c in reversed(uniform)})
        selects[name].append(select)
        bounds.append(fsum(max(value for _, value in c.anchors) for c in curves))
    # A byte costs at least one integer byte. This price makes minimum bytes
    # lexicographically prior to all possible variation in the fitted B2.
    ceiling_price = fsum(bounds)+1.

    @lru_cache(maxsize=None)
    def priced(price):
        def objective(choice):
            return choice.b2 + price * choice.resident_bytes, choice.resident_bytes, choice.b2
        selected = [min((f(price) for f in choices), key=objective) for choices in selects.values()]
        for name, choice in zip(selects, selected, strict=True):
            menus[name].setdefault(tuple(choice.assignments[u] for u in members[name]), choice)
        return sum(c.resident_bytes for c in selected), fsum(c.b2 for c in selected)

    lut_units = {(u, family) for (name, family, _), storage in stacks.items() if storage and storage.uses_tables
                 for u in members[name]}
    wires = WireCatalog(catalog, blob_directory, lut_units)

    @lru_cache(maxsize=None)
    def routed_replay(lane, formats):
        name, _, _ = lane
        units = members[name]
        storage = stacks[lane]
        size, metadata, exact = _routed_price(storage, units, formats, wires)
        rates = [format_lane(fmt)[2] for fmt in formats]
        if exact and len(set(rates)) == 1 and rates[0] in census[lane] and size != census[lane][rates[0]]:
            raise ValueError(f"{name}: verified routed tables differ from Stage 2 resident census")
        return size if exact else None, metadata

    reports, winners = [], []
    for cap in sorted({b["resident_bytes"] - fixed for b in request["budgets"] if b.get("isolated_latency_ms") is None}):
        small, large = priced(ceiling_price), priced(0.)
        if small[0] > cap:
            raise ValueError("infeasible minimum resident bytes")
        # Intersect the two support lines exactly. Each interior solution
        # removes at least one allocation from the remaining finite bracket.
        while small[0] < cap < large[0]:
            price = (small[1]-large[1])/(large[0]-small[0])
            middle = priced(price)
            if not small[0] < middle[0] < large[0]:
                break
            if middle[0] <= cap:
                small = middle
            else:
                large = middle
    for budget in request["budgets"]:
        cap = budget["resident_bytes"] - fixed
        latency = budget.get("isolated_latency_ms")
        if latency is None:
            offered = {name:list(rows.values()) for name,rows in menus.items()}
        else:
            # The affine observations time uniform whole blocks. A split schedule
            # requires its own measured latency evidence.
            offered = {name:[c for c in rows.values() if c.latency_ms is not None] for name,rows in menus.items()}
        while True:
            pick = water_fill(offered, cap, latency_budget_ms=latency)
            corrected = False
            metadata, pending = {}, []
            for name, choice in pick.items():
                formats = tuple(choice.assignments[u] for u in members[name])
                lane = (name, *format_lane(formats[0])[:2])
                if stacks[lane] is None:
                    continue
                size, metadata[name] = routed_replay(lane, formats)
                if size is None:
                    pending.append(name)
                elif size != choice.resident_bytes:
                    # Correct the discrete menu and solve again even if this choice
                    # still fits. A different block can use the released bytes.
                    options = offered[name]
                    options[options.index(choice)] = replace(choice, resident_bytes=size)
                    corrected = True
            if not corrected:
                break
        assignments = {u:f for c in pick.values() for u,f in c.assignments.items()}
        winners.append(assignments)
        rungs = {u:format_lane(f)[2] for u,f in assignments.items()}
        row = dict(budget=budget, resident_bytes=fixed+sum(c.resident_bytes for c in pick.values()),
                   b2_fit=fsum(c.b2 for c in pick.values()), assignment=assignments,
                   units={u:curves_by_unit[u,*format_lane(fmt)[:2]].selection(rungs[u]) for u,fmt in assignments.items()})
        replay = fsum(unit["b2_fit"] for unit in row["units"].values())
        if (assignments.keys() != owners or row["resident_bytes"] > budget["resident_bytes"]
                or not isclose(row["b2_fit"], replay, rel_tol=1e-12)):
            raise ValueError("winning assignment differs from its B2 or resident budget on replay")
        row["b2_fit"] = replay
        row["expert_metadata"] = metadata
        row["resident_cap_verified"] = not pending
        if pending:
            row["pending_resident_modules"] = sorted(pending)
            row["projected_resident_bytes"] = row["resident_bytes"]
            row["resident_bytes"] = None
        lanes = {n:(n,*format_lane(next(iter(c.assignments.values())))[:2]) for n,c in pick.items()}
        if latency is not None:
            row["isolated_latency_ms"] = fsum(c.latency_ms for c in pick.values())
            row["latency_prices"] = {n:timing[lanes[n]][rungs[next(iter(c.assignments))]] for n,c in pick.items()}
        chosen_templates = {n:templates[f"{references[lane]}/{n}"] for n,lane in lanes.items()}
        row["wire_frames"] = price_target_frames(chosen_templates, assignments, wires, blob_directory)
        reports.append(row)
    return dict(schema="prismaquant.pact_continuous_proposals.v1", scope_sha256=receipt.scope_digest,
                currency="pact_v2_b2", proposals=reports,
                missing_evals=sorted({(n, f) for a in winners for n, f in a.items() if f not in costs.get(n, {})}),
                missing_wires=plan_ondemand_wire_targets(winners,wires))


def price_target_frames(templates, assignment, catalog, directory):
    """Price complete physical frames. Inspect every winning wire, including after a miss."""
    from tessera.fused_frame import frame_bytes

    wires = catalog if isinstance(catalog, WireCatalog) else WireCatalog(catalog, directory)
    totals = {}
    for module, info in templates.items():
        groups = [list(g) for _,g in groupby(info["roles"],key=lambda role:role["tensor"])]
        frames = []
        for unit, group in zip(info["member_order"], groups, strict=True):
            parts = wires.inspect(unit, assignment[unit])
            if parts is not None:
                names = [role["role"] for role, _ in zip(group, parts, strict=True)]
                frames.append((names, sum(size for size, _ in parts)))
        if len(frames) != len(groups):
            totals[module] = None
        elif "source_layout" in info:
            totals[module] = sum(frame_bytes(names)+size for names,size in frames)
        else:
            totals[module] = frame_bytes([n for names,_ in frames for n in names])+sum(size for _,size in frames)
    return totals


def adaptive_proposals(request, templates, members, costs, receipt, schedule, catalog, coverage, directory, *,
                       layer_indices=None, fit_capture=None, fit_identity=None):
    """Build the domain from the captured lanes before inspecting any B2 observations."""
    from .commingling_receipt import expert_projection_name
    from .pact_continuous_surface import continuous_domain
    from .tessera_menu import tessera_shape_legal

    max_classes = routed_class_limit(request.get("max_classes", 1))
    config = dict(request["adaptive"])
    if request.get("release_sharing") is not None:
        config["release_sharing"] = request["release_sharing"]
    config.setdefault("timings", request.get("timings"))
    fit_identity = fit_identity or receipt.scope_digest
    if config.pop("fit_identity", fit_identity) != fit_identity:
        raise ValueError("adaptive fit identity differs from Stage 1")
    declared = config.pop("layers", {})
    if layer_indices is None:
        if declared or config.get("pilot"):
            raise ValueError("adaptive layers require a pinned topology")
        layer_indices = dict.fromkeys(members, -1)
    if (not isinstance(declared, dict) or layer_indices.keys() != members.keys()
            or any(type(i) is not int or layer_indices.get(n) != i for n, i in declared.items())):
        raise ValueError("adaptive layers differ from pinned topology layer_index")
    planned = config.pop("candidate_formats", {})  # Seed lanes must all have a reference.
    scope = receipt.scope_digest
    fixed, = schedule["fixed_resident"]
    legal, exclusions = {}, []
    from .pact_v2_binder import _Inventory
    from .pact_v2_mixed_domain import _ROLE
    from collections import defaultdict

    backings = _Inventory(receipt)
    phase = next(iter(receipt.scope.phases))
    fixed_owners = {tuple(pair) for pair in schedule.get("fixed_owners", [
        (key, module) for key, op in receipt.scope.operators.items() for module in op.modules if module not in members])}
    if receipt.resident_bytes_by_rank(phase=phase, selected=fixed_owners) != (fixed,):
        raise ValueError("fixed resident bytes differ from captured owners")
    fixed_shared = set().union(*(backings.shared[o] for o in fixed_owners))
    role_bytes = defaultdict(lambda: defaultdict(int))
    for backing in receipt.resident_inventory:
        owner_roles = {(o.operator, o.module, match[1] if (match := _ROLE.fullmatch(o.tensor)) else None)
                       for o in backing.owners}
        if len(owner_roles) == 1:
            key, module, index = owner_roles.pop()
            if index is not None:
                role_bytes[key, module][int(index)] += backing.byte_count
    selected_owners, storage_lanes, qualified = {}, {}, defaultdict(set)
    references = reference_lanes(request)
    for name, menu in planned.items():
        if any((name, *format_lane(f)[:2]) not in references for f in menu):
            raise ValueError(f"{name}: adaptive acquisition requires a reference for each planned lane")
    for (name, family, operator), ref in references.items():
        key = f"{ref}/{name}"
        op, info = receipt.scope.operators[key], templates[key]
        if tuple(members[name]) != op.role_order or tuple(info["member_order"]) != op.role_order:
            raise ValueError(f"{name}: acquisition member order differs from the captured lane")
        block = legal.setdefault(name, dict(layer=layer_indices[name], structure="head" if name.endswith("lm_head") else op.structure,
                                            choices=[], relaxed_formats=[]))
        routed = op.structure == "routed_moe"
        slices = None if routed else dense_source_slices(info)
        if routed:
            block["profile_groups"] = [group for g,u,d in expert_role_indices(op.role_order)
                                       for group in ((op.role_order[g], op.role_order[u]), (op.role_order[d],))]
            storage_lanes[name, family, operator] = storage = _routed_storage(op, info, request["platform"])
            multi = storage.platform == "sm_121" and (family != "TESSERA_E2M1_K2" or e2m1_multiclass_supported())
            block.setdefault("class_limits", {})[family, operator] = max_classes if multi else 1
        domain = {}
        recipes = defaultdict(list)
        for fmt in planned.get(name, ()):
            if format_lane(fmt)[:2] == (family, operator):
                recipes[format_lane(fmt)[2]].append(fmt)
        explicit = any(candidate_scale_group_k(f) for fs in recipes.values() for f in fs)
        for i, unit in enumerate(op.role_order):
            role = expert_projection_name(unit) if routed else None
            rates = continuous_domain(family, op.structure, operator, role).rates
            permitted = set(storage.legal_rates(role)) if routed else {
                q for q in rates if all(tessera_shape_legal(family, q, (n, op.columns), structure="dense")[0]
                                        for n in slices[i])}
            group = []
            excluded = {}
            for q in rates:
                reason = "serving" if q not in coverage[key] else "geometry" if q not in permitted else None
                if reason:
                    excluded.setdefault(reason, []).append(q)
                else:
                    group.extend(recipes.get(q, ()) if explicit else (op.candidate(q),))
            for reason, qs in excluded.items():
                exclusions.append(dict(version=1, scope=scope, unit=unit, family=family, activation_contract=operator,
                                       rates=qs, reason=reason))
            group = [f for f in group if "wire_health" not in costs.get(unit, {}).get(f, {})]
            domain[unit] = group
            qualified[unit].update(group)
        if not all(domain.values()):
            continue
        common = sorted(set.intersection(*(set(fs) for fs in domain.values())))
        for fmt in common:
            block["choices"].append(dict(assignment=dict.fromkeys(op.role_order, fmt)))
        if routed:
            by_plane = defaultdict(lambda: {u: [] for u in domain})
            for u, formats in domain.items():
                for fmt in formats:
                    by_plane[routed_scale_class(family, candidate_scale_group_k(fmt))][u].append(fmt)
            block["relaxed_formats"].extend(d for d in by_plane.values() if all(d.values()))
        elif len(domain) > 1 and common:
            # Each dense rung needs a uniform anchor that all members can execute, and siblings share one cohort.
            by_cohort = defaultdict(list)
            for fmt in common:
                by_cohort[_dense_cohort_key(op, format_lane(fmt)[2], candidate_scale_group_k(fmt))].append(fmt)
            block["relaxed_formats"].extend(dict.fromkeys(domain, fs) for fs in by_cohort.values() if len(fs) > 1)
    inventory = WireCatalog(catalog, directory, {(u, fam) for (n, fam, _), storage in storage_lanes.items()
                                               if storage.uses_tables for u in members[n]})
    for name, block in legal.items():
        if "class_limits" in block:
            groups = block["profile_groups"]
            (gate, _), (down,) = groups[:2]
            floors, openings = {}, {}
            for domain in block["relaxed_formats"]:
                lane = format_lane(domain[gate][0])[:2]
                storage = storage_lanes[name, *lane]
                gates, downs = (tuple(dict.fromkeys(f for (u, *_) in role_groups for f in domain[u]))
                                for role_groups in (groups[::2], groups[1::2]))
                base, w13, w2, table, opening = _routed_floors(storage, gates, downs, block["class_limits"][lane] > 1)
                openings[lane] = min(opening, openings.get(lane, opening))
                if table:
                    base += (_table_floor(domain, inventory) - 1) * table
                # Charge fixed bytes once. Each gate also pays for its coupled up projection.
                first = {f: base + n for f, n in w13.items()}
                for (g, _), (d,) in zip(groups[::2], groups[1::2], strict=True):
                    floors.setdefault(g, {}).update(first if g == gate else w13)
                    floors.setdefault(d, {}).update(w2)
            block.update(member_byte_floors=floors, class_opening_bytes=openings)

            def charge(assignment, name=name):
                formats = tuple(assignment[u] for u in members[name])
                storage = storage_lanes[name, *format_lane(formats[0])[:2]]
                return _routed_price(storage, members[name], formats, inventory)[0]
            block["profile_bytes"] = charge
    for rows in schedule["blocks"]:
        for row in rows:
            name = row["operators"][0]["module"]
            block = legal[name]
            assignment = row["assignment"]
            uniform = next((c for c in block["choices"] if c["assignment"] == assignment), None)
            if uniform is None and not any(all(f in d[n] for n, f in assignment.items()) for d in block["relaxed_formats"]):
                continue
            family, operator, _ = format_lane(next(iter(assignment.values())))
            storage = storage_lanes.get((name, family, operator))
            if storage:
                formats = tuple(assignment[u] for u in members[name])
                if measured_class_count(tuple(members[name]), formats) > block["class_limits"][family, operator]:
                    continue
            if uniform is None:
                uniform = dict(assignment=assignment, profile="captured")
                block["choices"].append(uniform)
            owners = [(u["operator"], u["module"]) for u in row["operators"]]
            shared = set().union(*(backings.shared[o] for o in owners))
            shared_size = {k: backings.prices[k][1][0] for k in shared}
            size, = row["resident_bytes"]
            # The Stage 3 binder reconciled modeled totals with the reference's shared backings.
            if row.get("time_source", "isolated") not in ("isolated", "measured_whole_tuple"):
                uniform["resident_lower_bytes"] = size - sum(shared_size.values())
                continue
            private = sum(backings.private[o] for o in owners)
            if size != private + sum(shared_size.values()):
                raise ValueError("option resident bytes differ from Stage 2 backing owners")
            ref = references[name, family, operator]
            if storage:
                if len(set(formats)) > 1:
                    key, module = owners[0]
                    op = receipt.scope.operators[key]
                    if (len(owners) != 1 or row["time_source"] != "measured_whole_tuple"
                            or op.role_order != tuple(members[name]) or op.formats != formats
                            or any(receipt.whole_tuple_ticks(p, ((key, module),)) != Fraction(row["phase_ms"][p])*receipt.ticks_per_ms
                                   for p in receipt.scope.phases)):
                        raise ValueError("routed assignment differs from its measured tuple")
                actual, _, exact = _routed_price(storage, members[name], formats, inventory)
                if not exact:
                    continue
                if actual != size:
                    raise ValueError("verified routed tables differ from Stage 2 resident census")
            if not storage and len(owners) == 1:
                # Captured private role tensors compose at the member's own rate.
                slices = dense_source_slices(templates[f"{ref}/{name}"])
                index = 0
                for unit, parts in zip(members[name], slices, strict=True):
                    floor = sum(role_bytes[owners[0]][j] for j in range(index, index+len(parts)))
                    floors = block.setdefault("member_byte_floors", {}).setdefault(unit, {})
                    fmt = assignment[unit]
                    floors[fmt] = min(floors.get(fmt, floor), floor)
                    index += len(parts)
            extras = tuple((k, shared_size[k]) for k in sorted(shared - fixed_shared))
            uniform.update(resident_bytes=private + sum(n for _, n in extras), private_bytes=private,
                           resident_lower_bytes=private, shared_backings=extras)
            selected_owners[name, tuple(assignment[u] for u in members[name])] = owners
            if latency_phase := request.get("latency_phase"):
                uniform["latency_ms"] = Fraction(row["phase_ms"][latency_phase])
    def replay(assignment):
        selected = [*fixed_owners]
        for name, units in members.items():
            selected.extend(selected_owners[name, tuple(assignment[u] for u in units)])
        return receipt.resident_bytes_by_rank(phase=phase, selected=selected)[0]

    report = propose(costs, legal, request["budgets"], inventory, fixed_bytes=fixed, scope=fit_identity,
                     exclusions=exclusions, resident_replay=replay, fit_capture=fit_capture, **config)
    proposals = []
    for release in report["releases"]:
        assignment = release["assignment"]
        if assignment is not None:
            units = {n: dict(format=f, measured_b2=costs[n][f]["b2"], b2_fit=costs[n][f]["b2"],
                             wire_sha256=costs[n][f]["wire_sha256"], provenance="measured") for n, f in assignment.items()}
            proposals.append(dict(budget=release["budget"], assignment=assignment, units=units, b2_fit=release["incumbent"],
                                  resident_cap_verified=True, resident_bytes=release["resident_bytes"]))
    return dict(schema="prismaquant.pact_continuous_proposals.v1", scope_sha256=scope,
                currency="pact_v2_b2", proposals=proposals, acquisition=report,
                qualified_formats={n: sorted(fs) for n, fs in qualified.items()}, missing_evals=report["missing_evals"],
                missing_wires=sorted(wire_target(n, f) for n, f in report["missing_wires"]), next_batches=report["next_batches"])
