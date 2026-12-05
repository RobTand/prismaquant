"""Compose whole-operator prices from scope-bound timing models and uniform storage censuses."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from itertools import product
from operator import or_

from tessera.expert_classes import build_expert_metadata, validate_gate_up_schedule
from tessera.fragment_geometry import require_routed_stack
from tessera.fused_frame import frame_bytes
from tessera.metadata import FP8_T2
from tessera.serving_plan import family_for, module_scheme_key

from .commingling_receipt import (
    ComminglingReceipt, OperatorScope, RateBracketModel, _routed_library, expert_role_indices, require_pricing_pin,
)
from .fused_tuple_pruner import MeasuredTuplePrice, RoleAlternative, compose_enumerated_domain, compose_factorized_domain
from .pact_exact_v2 import Number, exact_column
from .pact_v2_block import BlockOption, OperatorUse, coverage
from .tessera_formats import get_tessera_family, tessera_served_wire_recipe

_ROLE = re.compile(r"(?:tessera_native\.roles|tessera_a4_roles)\.(0|[1-9][0-9]*)\..+")
LossTable = Mapping[str, Mapping[str, Number]]
BlobTable = Mapping[tuple[str, str], int]
Options = tuple[tuple[BlockOption, ...], int]


@lru_cache(maxsize=4096)
def _scheme(family, q, structure, contract):
    return module_scheme_key(get_tessera_family(family).payload_grid(), q, structure, activation_contract=contract)


class UniformCensuses:
    """Retain backing identity for shared storage. Private allocation names are local to a capture."""

    def __init__(self, receipt: ComminglingReceipt, use: OperatorUse):
        coverage.require(receipt.inventory_basis == "resident_tensors", "mixed prices require a full census")
        require_pricing_pin(receipt.scope)
        self.receipt, self.use = receipt, use
        self.op = op = receipt.scope.operators[use.operator]
        coverage.require(use.module in op.modules and len(use.members) == len(op.role_order), "wrong mixed operator binding")
        self.anchors = {}
        self.anchor_prices = {}
        for key, other in receipt.scope.operators.items():
            if (use.module in other.modules and other.rank == op.rank and other.family == op.family
                    and other.activation_contract == op.activation_contract and len(set(other.reference_rungs)) == 1):
                if (other.structure, other.quantizer, other.alias, other.role_order, other.role_rows,
                    other.columns, other.launches) != (op.structure, op.quantizer, op.alias, op.role_order,
                                                       op.role_rows, op.columns, op.launches):
                    continue
                self.anchors[other.reference_rungs[0]] = key
        self.rows = defaultdict(list)
        for row in receipt.resident_inventory:
            owners = {(o.operator, o.module) for o in row.owners}
            for key in {o.operator for o in row.owners if o.module == use.module and row.rank == op.rank}:
                names = tuple(sorted(o.tensor for o in row.owners if (o.operator, o.module) == (key, use.module)))
                self.rows[key].append((names, row.byte_count, row.backing if len(owners) > 1 else None))

    def check(self, qs):
        op = self.op
        scheme = {_scheme(op.family, q, op.structure, op.activation_contract) for q in set(qs) | set(op.reference_rungs)}
        coverage.require(len(scheme) == 1, "mixed module scheme")
        coverage.require(all(q in self.anchors for q in qs), "missing uniform census")
        keys = {self.anchors[q] for q in qs} | {self.use.operator}
        shared = {tuple(sorted((names, n, backing) for names,n,backing in self.rows[key] if backing is not None))
                  for key in keys}
        coverage.require(len(shared) == 1, "shared backing differs across censuses")

    def total(self, q):
        return sum(n for _, n, _ in self.rows[self.anchors[q]])

    def dense_parts(self, qs):
        self.check(qs)
        op = self.op
        coverage.require(op.structure == "dense", "requires dense census")
        fixed, by_q = None, {}
        for key in {self.anchors[q] for q in qs} | {self.use.operator}:
            parts = [0] * len(op.role_order)
            common = []
            for names, size, backing in self.rows[key]:
                indexes = {_ROLE.fullmatch(n)[1] if _ROLE.fullmatch(n) else None for n in names}
                coverage.require(len(indexes) == 1, "backing spans role and module boundaries")
                index, = indexes
                if index is None or backing is not None:
                    common.append((names, size, backing))
                else:
                    i = int(index)
                    coverage.require(i < len(parts), "census role index outside operator")
                    parts[i] += size
            common.sort(key=lambda item: (item[0], item[1], item[2] or ""))
            coverage.require(all(parts) and (fixed is None or common == fixed), "missing role or changed invariant backing")
            fixed = common
            by_q[key] = parts
        return {q: by_q[self.anchors[q]] for q in qs}, sum(n for _,n,_ in fixed)


def verify_dense_mixed_resident_bytes(census: UniformCensuses, rungs: Sequence[int]) -> int:
    parts, fixed = census.dense_parts(set(rungs))
    return fixed + sum(parts[q][i] for i,q in enumerate(rungs))


@lru_cache(maxsize=4096)
def _projection_layout(family, structure, rows, cols, q):
    from tessera.linear_encoding import DEFAULT_HALF
    from tessera.window_geometry import TILE_ROWS
    spec = get_tessera_family(family)
    recipe = tessera_served_wire_recipe(spec, q, structure=structure, refuse_unattested=False)
    return dict(rows=rows, cols=cols, rates=spec.column_schedule(q, cols, recipe=recipe),
                window_bits=recipe.window_bits, tile_rows=TILE_ROWS, arity=spec.arity, half=DEFAULT_HALF)


def expert_profiles(op: OperatorScope, rungs: Sequence[int]) -> tuple[tuple[int, int], ...]:
    from tessera.serving.scheme import e2m1_expert_rate_reason
    matrix = [(rungs[g], rungs[u], rungs[d]) for g,u,d in expert_role_indices(op.role_order)]
    if op.family == "TESSERA_E2M1_K2":
        reason = e2m1_expert_rate_reason(matrix)
        coverage.require(reason is None, str(reason))
    for g,u in {(g,u) for g,u,_ in matrix}:
        validate_gate_up_schedule(g, u, op.columns)
        coverage.require(g == u, "gate and up must share one rung")
    return tuple((g,d) for g,_,d in matrix)


def _routed_formula(op, profiles, degree):
    roles = expert_role_indices(op.role_order)
    hidden = op.columns
    intermediate = op.role_rows[roles[0][0]]
    coverage.require(all((op.role_rows[g], op.role_rows[u], op.role_rows[d]) == (intermediate, intermediate, hidden)
                         for g,u,d in roles), "inconsistent routed geometry")
    libs = {_routed_library(lane, op.activation_contract, uniform=True) for lane in op.launches.values()}
    coverage.require(len(libs) == 1, "routed census changes resident library across phases")
    return _routed_total(op.family, op.activation_contract, libs.pop(), degree, hidden, intermediate,
                         tuple(sorted(Counter(profiles).items())))


@lru_cache(maxsize=512)
def _routed_total(family, contract, library, degree, hidden, intermediate, counts):
    from tessera.export_serving import routed_stack_resident_bytes

    profiles = [pair for pair, count in counts for _ in range(count)]
    classes = build_expert_metadata({"w13": [[g,g] for g,_ in profiles], "w2": [[d] for _,d in profiles]})["expert_classes"]
    if contract == FP8_T2:
        require_routed_stack(hidden, intermediate, classes, degree)
    layouts = [dict(_projection_layout(family, "routed_moe", rows, cols, q), expert=e, group=group, projection=proj)
               for e,(g,d) in enumerate(profiles) for group,proj,rows,cols,q in (
                   ("w13", "gate_proj", intermediate, hidden, g), ("w13", "up_proj", intermediate, hidden, g),
                   ("w2", "down_proj", hidden, intermediate, d))]
    # The scope already contains each rank's cut.
    return sum(routed_stack_resident_bytes(family_for(get_tessera_family(family).payload_grid()), len(profiles),
               layouts, expert_classes=classes, native_library=library, activation_contract=contract))


def _formula(census, rungs):
    from tessera.serving_parts import dense_resident_bytes_resident_mode
    op = census.op
    if op.structure == "routed_moe":
        return _routed_formula(op, expert_profiles(op, rungs), census.receipt.scope.tensor_parallel)
    fam = family_for(get_tessera_family(op.family).payload_grid())
    roles = [_projection_layout(op.family, op.structure, rows, op.columns, q) for rows,q in zip(op.role_rows, rungs, strict=True)]
    return dense_resident_bytes_resident_mode(fam, sum(op.role_rows), op.columns, native_roles=roles,
                                              activation_contract=op.activation_contract)


def _verify_formula(census, rungs, anchors):
    coverage.require(census.receipt.scope.tessera_serve_mode == "resident", "resident formula requires resident serving")
    census.check(anchors)
    for q in anchors:
        if q not in census.anchor_prices:
            census.anchor_prices[q] = _formula(census, (q,) * len(rungs))
        expected = census.anchor_prices[q]
        coverage.require(expected == census.total(q), f"R{q}: resident formula differs from census")
    return _formula(census, rungs)


def verify_routed_mixed_resident_bytes(census: UniformCensuses, rungs: Sequence[int]) -> int:
    coverage.require(census.op.structure == "routed_moe", "requires routed census")
    return _verify_formula(census, rungs, set(rungs) | set(census.op.reference_rungs))


def verify_rate_bracket_resident_bytes(census: UniformCensuses, rungs: Sequence[int], model: RateBracketModel) -> int:
    model.ticks_for(rungs, lane=model.lane)
    anchors = {model.anchor_lo_q256, model.anchor_hi_q256}
    op = census.op
    coverage.require(len({_scheme(op.family, q, op.structure, op.activation_contract) for q in anchors | set(rungs)}) == 1,
                     "bracket crosses module schemes")
    return _verify_formula(census, rungs, anchors)


def modeled_use(census: UniformCensuses, rungs, source, models):
    """Return whole rank-local bytes and per-phase ticks and launch pairs for this binding."""
    op = census.op
    if source == "measured_whole_tuple":
        coverage.require(op.structure == "dense" and tuple(rungs) == op.reference_rungs,
                         "missing census for measured whole tuple")
        total = verify_dense_mixed_resident_bytes(census, rungs)
        coverage.require(total == sum(n for _,n,_ in census.rows[census.use.operator]), "mixed census differs from roles")
        return total, {}
    coverage.require(models and all(m is not None and m.kind == source for m in models), "missing whole-tuple lane model")
    coordinates = rungs
    if source == "rate_bracket_v1":
        totals = {verify_rate_bracket_resident_bytes(census, rungs, m) for m in models}
        coverage.require(len(totals) == 1, "phase resident prices differ")
        total = totals.pop()
    elif source == "routed_class_additive_v1":
        coordinates = expert_profiles(op, rungs)
        total = verify_routed_mixed_resident_bytes(census, rungs)
    else:
        total = verify_dense_mixed_resident_bytes(census, rungs)
    return total, {m.phase: (m.ticks_for(coordinates, lane=m.lane), m.lane) for m in models}


class _Menu:
    def __init__(self, receipt, operators, losses, source):
        self.receipt = receipt
        self.uses = tuple(operators)
        coverage.require(self.uses, "empty mixed binding")
        self.censuses = [UniformCensuses(receipt, u) for u in self.uses]
        self.op = self.censuses[0].op
        self.members = tuple(self.uses[0].members)
        self.phases = tuple(receipt.scope.phases)
        module = self.uses[0].module
        ranks = {op.rank for op in receipt.scope.operators.values() if module in op.modules}
        coverage.require(len(self.uses) == len(ranks) and {c.op.rank for c in self.censuses} == ranks and
                         all(u.module == module and tuple(u.members) == self.members and
                             c.op.role_order == self.op.role_order and c.op.format_scope == self.op.format_scope
                             for c,u in zip(self.censuses, self.uses)), "mixed operator shards differ")
        self.zero = (0,) * receipt.scope.tensor_parallel
        self.source = source
        self.models = {m.phase: m for m in receipt.fused_models if m.operator == self.uses[0].operator and m.kind == source}
        if source != "measured_whole_tuple":
            coverage.require(self.models.keys() == set(self.phases), "missing phase timing model")
        entries = [(m, fmt) for m in self.members for fmt in losses[m]]
        ticks, self.scale = exact_column(losses[m][fmt] for m,fmt in entries)
        coverage.require(all(t >= 0 for t in ticks), "negative B2 loss")
        self.loss = dict(zip(entries, ticks))

    def option(self, qs, wire, *, measured=None):
        receipt, source = self.receipt, self.source
        ticks = measured
        resident = list(self.zero)
        uses = []
        for census in self.censuses:
            use = census.use
            if measured is not None:
                matches = [k for k, op in receipt.scope.operators.items() if use.module in op.modules
                           and op.rank == census.op.rank and op.family == census.op.family
                           and op.activation_contract == census.op.activation_contract and op.reference_rungs == tuple(qs)]
                coverage.require(len(matches) == 1, "missing measured tuple census")
                use = replace(use, operator=matches[0])
                census = UniformCensuses(receipt, use)
            models = [m for m in receipt.fused_models if m.operator == use.operator and m.kind == source]
            size, phases = modeled_use(census, qs, source, models)
            if measured is None:
                coverage.require(phases.keys() == set(self.phases), "missing mixed phase")
                times = tuple(phases[p][0] for p in self.phases)
                coverage.require(ticks is None or times == ticks, "phase timing differs across ranks")
                ticks = times
            uses.append(use)
            resident[census.op.rank] = size
        assignment = {m: self.op.candidate(q) for m,q in zip(self.members, qs, strict=True)}
        return BlockOption(assignment, Fraction(sum(self.loss[item] for item in assignment.items()), self.scale),
                           wire, {p: Fraction(t, receipt.ticks_per_ms) for p,t in zip(self.phases, ticks, strict=True)},
                           tuple(uses), tuple(resident), self.zero, self.zero, time_source=source)


def _complete(result):
    coverage.require(result.status == "complete", f"{result.status}: {result.refusal_detail}")
    return result.tuples


@dataclass(frozen=True)
class _Binding:
    member_formats: Mapping[str, str]
    operator_route: str


def compose_dense_mixed_options(
    receipt: ComminglingReceipt, operators: Sequence[OperatorUse], b2_losses: LossTable, blob_bytes: BlobTable,
    *, role_names: Sequence[str], measured_ticks: Mapping[tuple[int, ...], Mapping[str, int]] | None = None,
    max_extensions: int = 8_000_000, max_dominance_checks: int = 8_000_000,
) -> Options:
    """Use the producer's wire role names in operator order. Blob sizes exclude the fused frame."""
    source = "measured_whole_tuple" if measured_ticks is not None else "lane_additive_fused_v1"
    menu = _Menu(receipt, operators, b2_losses, source)
    op = menu.op
    coverage.require(op.structure == "dense" and len(set(role_names)) == len(role_names) == len(menu.members) >= 2,
                     "invalid dense wire roles")
    if measured_ticks is None:
        domains = [set.intersection(*(set(m.covered_rungs[i]) for m in menu.models.values()))
                   for i in range(len(menu.members))]
    else:
        coverage.require(measured_ticks and len(measured_ticks) <= max_extensions, "empty measured domain or search_limit")
        domains = list(map(set, zip(*measured_ticks, strict=True)))
    qs = set.union(*domains)
    parts = [(c.op.rank, c.dense_parts(qs)[0]) for c in menu.censuses]
    members = {}
    header = frame_bytes(list(role_names))
    for i,(member, domain) in enumerate(zip(menu.members, domains, strict=True)):
        alts = members[member] = []
        for q in sorted(domain):
            fmt = op.candidate(q)
            wire = coverage.integer(blob_bytes[member, fmt], where="role blob bytes", minimum=1)
            rank_bytes = list(menu.zero)
            for rank, prices in parts:
                rank_bytes[rank] = prices[q][i]
            deltas = tuple(m.role_deltas[i][q].delta_ticks for m in menu.models.values())
            alts.append(RoleAlternative(member, fmt, q, menu.loss[member, fmt], wire, tuple(rank_bytes), deltas, (), True))
    measured_options = {}
    if measured_ticks is not None:
        bindings = []
        for rates,times in measured_ticks.items():
            wire = header + sum(blob_bytes[m,op.candidate(q)] for m,q in zip(menu.members, rates, strict=True))
            ticks = tuple(times[p] for p in menu.phases)
            option = menu.option(rates, wire, measured=ticks)
            key = tuple(sorted(option.assignment.items()))
            measured_options[key] = option
            bindings.append(MeasuredTuplePrice(_Binding(option.assignment, source), wire, option.resident_bytes, ticks))
        result = compose_enumerated_domain(menu.uses[0].module, members, bindings, phases=menu.phases,
                                           max_dominance_checks=max_dominance_checks)
        return tuple(measured_options[t.assignment] for t in _complete(result) if len(set(dict(t.assignment).values())) > 1), result.attempted_extensions

    result = compose_factorized_domain(menu.uses[0].module, members, phases=tuple(menu.models), lane=source,
        base_ticks=tuple(m.reference_ticks for m in menu.models.values()), initial_state=True,
        combine_state=lambda a,b: a and b, admits_state=bool, max_extensions=max_extensions,
        max_dominance_checks=max_dominance_checks)
    lookup = {a.fmt: a.q256 for alts in members.values() for a in alts}
    options = []
    for t in _complete(result):
        assignment = dict(t.assignment)
        rates = tuple(lookup[assignment[m]] for m in menu.members)
        if len(set(rates)) > 1:
            options.append(menu.option(rates, t.wire_bytes + header))
    return tuple(options), result.attempted_extensions


def compose_rate_bracket_options(
    receipt: ComminglingReceipt, operators: Sequence[OperatorUse], b2_losses: LossTable,
    wire_bytes: BlobTable,
) -> Options:
    """Use exact whole-container catalog sizes for the common interior of all phase brackets."""
    menu = _Menu(receipt, operators, b2_losses, "rate_bracket_v1")
    interior = set.intersection(*(set(m.covered_rungs[1:-1]) for m in menu.models.values()))
    options = []
    for q in sorted(interior):
        wire = coverage.integer(wire_bytes[menu.uses[0].module, menu.op.candidate(q)], where="frame bytes", minimum=1)
        options.append(menu.option((q,) * len(menu.members), wire))
    return tuple(options), len(options)


def _strata(spreads, granularity, limit):
    experts = len(spreads)
    if granularity == "per_projection":
        return [tuple(range(experts))]
    if granularity == "per_expert":
        return [(i,) for i in range(experts)]
    coverage.require(granularity == "expert_strata", "unknown expert granularity")
    count = min(experts, coverage.integer(limit, where="max_strata", minimum=1))
    ranked = sorted(range(experts), key=lambda e: (-spreads[e], e))
    # Equal-sized sensitivity quantiles become single experts when the budget allows.
    return [tuple(ranked[s*experts//count:(s+1)*experts//count]) for s in range(count)]


def compose_routed_moe_mixed_options(
    receipt: ComminglingReceipt, operators: Sequence[OperatorUse], b2_losses: LossTable, blob_bytes: BlobTable,
    *, granularity: str, max_strata: int = 4, max_extensions: int = 8_000_000, max_dominance_checks: int = 8_000_000,
) -> Options:
    """Fold coupled projection profiles. Keep class identities until all class-dependent costs are known."""
    menu = _Menu(receipt, operators, b2_losses, "routed_class_additive_v1")
    op = menu.op
    coverage.require(op.structure == "routed_moe", "requires a routed operator")
    roles = expert_role_indices(op.role_order)
    models = tuple(menu.models.values())
    gates, downs = (sorted(set.intersection(*(set(getattr(m, key)) for m in models)))
                   for key in ("covered_w13_rungs", "covered_w2_rungs"))
    coverage.integer(max_extensions, where="max_extensions", minimum=0)
    coverage.require(len(gates) * len(downs) <= max_extensions, "search_limit: routed profile count exceeds max_extensions")
    profiles = tuple(product(gates, downs))
    counts = {k for k in models[0].class_overhead_ticks if all(m.admits_classes(k) for m in models)}
    coverage.require(profiles and counts, "no common routed domain")
    costs, wires = [], []
    for group in roles:
        losses, sizes = [], []
        for g,d in profiles:
            cells = [(menu.members[i], op.candidate(q)) for i,q in zip(group, (g,g,d))]
            losses.append(sum(menu.loss[cell] for cell in cells))
            sizes.append(sum(frame_bytes([op.role_order[i].rsplit(".", 1)[-1]]) +
                             coverage.integer(blob_bytes[cell], where="expert blob bytes", minimum=1)
                             for i,cell in zip(group, cells)))
        costs.append(losses)
        wires.append(sizes)
    strata = _strata([max(row)-min(row) for row in costs], granularity, max_strata)
    unit_bytes = []
    for c in menu.censuses:
        anchors = set(q for pair in profiles for q in pair)
        c.check(anchors)
        for q in anchors:
            coverage.require(_formula(c, (q,) * len(menu.members)) == c.total(q), f"R{q}: resident formula differs from census")
        # One-expert prices include a constant stack charge. It is equal for all alternatives at this depth.
        unit_bytes.append([_routed_formula(c.op, (pair,), receipt.scope.tensor_parallel) for pair in profiles])
    members = {}
    moduli = tuple(2 * sum(m.routing_histogram) for m in models)
    for s, experts in enumerate(strata):
        key = str(s)
        choices = members[key] = []
        for j,(g,d) in enumerate(profiles):
            resident = list(menu.zero)
            for c, prices in zip(menu.censuses, unit_bytes):
                resident[c.op.rank] = len(experts) * prices[j]
            delta = tuple(sum(m.routing_histogram[e] for e in experts) *
                          (m.w13_deltas[g].delta_ticks + m.w2_deltas[d].delta_ticks) for m in models)
            mask = 1 << j
            # Round only after the fold. Equal residues preserve ties under round-to-even.
            continuation = (mask, tuple(n % mod for n,mod in zip(delta, moduli)))
            choices.append(RoleAlternative(key, str(j), g, sum(costs[e][j] for e in experts),
                sum(wires[e][j] for e in experts), tuple(resident), delta, continuation, mask,
                tuple(sorted((menu.members[i], op.candidate(q)) for e in experts for i,q in zip(roles[e], (g,g,d))))))

    def join(prefix, current, remaining):
        prior, residues = prefix or (0, (0,)*len(models))
        mask = prior | current[0]
        if mask.bit_count() > max(counts):
            return None
        return mask, tuple((a+b) % mod for a,b,mod in zip(residues,current[1],moduli))

    lookup = {op.candidate(q): q for pair in profiles for q in pair}
    def finish(assignment, vector):
        chosen = dict(assignment)
        option = menu.option(tuple(lookup[chosen[m]] for m in menu.members), vector[1])
        ticks = tuple(Fraction(option.phase_ms[p]) * receipt.ticks_per_ms for p in menu.phases)
        return (vector[0], vector[1], *option.resident_bytes, *(int(t) for t in ticks))

    result = compose_factorized_domain(menu.uses[0].module, members, phases=tuple(menu.models),
        lane=menu.source, base_ticks=(0,)*len(models), initial_state=0, combine_state=or_,
        admits_state=lambda mask: mask.bit_count() in counts, remaining_key=join, complete_vector=finish,
        max_extensions=max_extensions, max_dominance_checks=max_dominance_checks)
    options = tuple(BlockOption.from_fused(replace(t, provenance=menu.source), phases=menu.phases,
        loss_scale=menu.scale, ticks_per_ms=receipt.ticks_per_ms, operators=menu.uses,
        scratch_peak=menu.zero, activation_peak=menu.zero) for t in _complete(result)
        if len({fmt for _, fmt in t.assignment}) > 1)
    return options, result.attempted_extensions
