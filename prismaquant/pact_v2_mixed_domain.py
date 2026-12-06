"""Compose whole-operator prices from scope-bound timing models and uniform storage censuses."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from itertools import product
from operator import or_

from tessera.fused_frame import frame_bytes

from .activation_operators import candidate_format
from .commingling_receipt import (
    ComminglingReceipt, FusedAdditiveModel, OperatorScope, RateBracketModel, _routed_library, expert_role_indices, expert_projection_name, require_pricing_pin,
)
from .fused_tuple_pruner import MeasuredTuplePrice, RoleAlternative, compose_enumerated_domain, compose_factorized_domain
from .pact_exact_v2 import Number, exact_column
from .pact_v2_block import BlockOption, OperatorUse, SlicedOperatorUse, coverage
from .tessera_formats import FUSED_MODULE_RUNG_FIELDS, fused_shared_signature, get_tessera_family, tessera_served_wire_recipe

_ROLE = re.compile(r"(?:tessera_native\.roles|tessera_a4_roles)\.(0|[1-9][0-9]*)\..+")
LossTable = Mapping[str, Mapping[str, Number]]
BlobTable = Mapping[tuple[str, str], int]
PhasePrices = Mapping[tuple[str, str], Number]


@dataclass(frozen=True)
class DenseMixedSpec:
    role_names: tuple[str, ...]
    member_wire_roles: tuple[tuple[str, ...], ...] | None = None
    measured_tuples: tuple[tuple[int, ...], ...] | None = None
    max_extensions: int = 8_000_000
    max_dominance_checks: int = 8_000_000


@dataclass(frozen=True)
class RoutedMixedSpec:
    granularity: str
    max_strata: int = 4
    max_extensions: int = 8_000_000
    max_dominance_checks: int = 8_000_000


@dataclass(frozen=True)
class RateBracketSpec:
    pass


MixedSpec = DenseMixedSpec | RoutedMixedSpec | RateBracketSpec


def mixed_spec_from_json(row):
    data = dict(coverage.mapping(row, where="mixed spec"))
    kind = data.pop("kind", None)
    types = {"dense_mixed": DenseMixedSpec, "routed_mixed": RoutedMixedSpec, "rate_bracket": RateBracketSpec}
    coverage.require(kind in types, "unknown mixed spec kind")
    if kind == "dense_mixed":
        for key in ("role_names", "member_wire_roles", "measured_tuples"):
            if data.get(key) is not None:
                coverage.require(isinstance(data[key], list), f"{key} must be an array")
                if key != "role_names":
                    coverage.require(all(isinstance(row, list) for row in data[key]), f"{key} must contain arrays")
                    data[key] = map(tuple, data[key])
                data[key] = tuple(data[key])
    return types[kind](**data)


@dataclass(frozen=True)
class ComposedBlockMenu:
    options: tuple[BlockOption, ...]
    tuple_extensions: int
    admitted_formats: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def __post_init__(self):
        coverage.require(isinstance(self.options, tuple) and all(isinstance(o, BlockOption) for o in self.options),
                         "expected composed block options")
        coverage.integer(self.tuple_extensions, where="tuple_extensions", minimum=len(self.options))


def dense_role_groups(members, wire_roles):
    coverage.require(isinstance(wire_roles, (tuple, list)) and len(wire_roles) == len(members),
                     "dense wire role groups must cover every member")
    groups = []
    for value in wire_roles:
        group = (value,) if isinstance(value, str) else value
        coverage.require(isinstance(group, (tuple, list)) and group and all(type(r) is str and r for r in group),
                         "invalid dense wire role group")
        groups.append(tuple(group))
    flat = [r for group in groups for r in group]
    coverage.require(len(flat) == len(set(flat)), "duplicate dense wire role")
    return tuple(groups)


def _blob_size(table, cell):
    coverage.require(cell in table, f"missing role blob bytes for {cell}")
    return coverage.integer(table[cell], where="role blob bytes", minimum=1)


def _dense_header(groups):
    return frame_bytes([r for group in groups for r in group])


def _routed_role_wire(role, table, cell):
    return frame_bytes([expert_projection_name(role)]) + _blob_size(table, cell)


@lru_cache(maxsize=4096)
def _scheme(family, q, structure, contract):
    fmt = candidate_format(f"{family}_R{q}", contract)
    return fused_shared_signature(fmt, FUSED_MODULE_RUNG_FIELDS, structure=structure)


def _role_key(role: str, structure: str) -> str:
    if structure == "routed_moe":
        match = re.search(r"(?:^|\.)([0-9]+\.[^.]+)$", role)
        return match[1] if match else role
    return role.rsplit(".", 1)[-1]


def _role_belongs_to_module(role: str, module: str, structure: str) -> bool:
    key = _role_key(role, structure)
    if role == key:
        return True
    if not role.endswith("." + key):
        return False
    prefix = role[:-(len(key) + 1)]
    parent = module.rpartition(".")[0]
    return prefix == module or (bool(parent) and prefix == parent)


def role_names_match(first: str, second: str, structure: str, *, module: str | None = None) -> bool:
    if module is not None and not (_role_belongs_to_module(first, module, structure)
                                   and _role_belongs_to_module(second, module, structure)):
        return False
    if first == second:
        return True
    key = _role_key(first, structure)
    return key == _role_key(second, structure) and (first == key or second == key)


def _role_permutation(
    target_roles: Sequence[str], source_roles: Sequence[str], structure: str, *, module: str | None = None,
) -> tuple[int, ...] | None:
    if len(target_roles) != len(source_roles):
        return None
    if module is not None and not all(_role_belongs_to_module(r, module, structure)
                                      for r in (*target_roles, *source_roles)):
        return None
    if tuple(target_roles) == tuple(source_roles):
        return tuple(range(len(target_roles)))
    if set(target_roles) == set(source_roles):
        index = {role: i for i, role in enumerate(source_roles)}
        return tuple(index[role] for role in target_roles)
    target_keys = [_role_key(role, structure) for role in target_roles]
    source_keys = [_role_key(role, structure) for role in source_roles]
    if len(set(target_keys)) != len(target_roles) or len(set(source_keys)) != len(source_roles):
        return None
    index = {key: i for i, key in enumerate(source_keys)}
    perm = []
    for role, key in zip(target_roles, target_keys, strict=True):
        j = index.get(key)
        if j is None or not role_names_match(role, source_roles[j], structure, module=module):
            return None
        perm.append(j)
    return tuple(perm)


class UniformCensuses:
    """Retain backing identity for shared storage. Private allocation names are local to a capture."""

    def __init__(self, receipt: ComminglingReceipt, use: OperatorUse):
        coverage.require(receipt.inventory_basis == "resident_tensors", "mixed prices require a full census")
        require_pricing_pin(receipt.scope)
        self.receipt, self.use = receipt, use
        self.op = op = receipt.scope.operators[use.operator]
        identity = tuple(range(len(op.role_order)))
        coverage.require(
            use.module in op.modules and _role_permutation(use.members, op.role_order, op.structure, module=use.module) == identity,
            "wrong mixed operator binding",
        )
        self.exact = defaultdict(list)
        self.anchors = {}
        self.anchor_perms = {}
        self.anchor_prices = {}
        for key, other in receipt.scope.operators.items():
            if (use.module not in other.modules or
                (other.rank, other.family, other.structure, other.activation_contract) !=
                (op.rank, op.family, op.structure, op.activation_contract)):
                continue
            perm = _role_permutation(op.role_order, other.role_order, op.structure, module=use.module)
            if perm is None or _role_permutation(use.members, other.role_order, op.structure, module=use.module) != perm:
                continue
            rungs = tuple(other.reference_rungs[j] for j in perm)
            rows = tuple(other.role_rows[j] for j in perm)
            self.exact[rungs].append((key, rows, perm))
            if (len(set(rungs)) == 1 and
                (other.quantizer, other.alias, other.launches, rows, other.columns)
                == (op.quantizer, op.alias, op.launches, op.role_rows, op.columns)):
                if rungs[0] not in self.anchors or perm == identity:
                    self.anchors[rungs[0]] = key
                    self.anchor_perms[rungs[0]] = perm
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
        coverage.require(len({self.shared(key) for key in keys}) == 1, "shared backing differs across censuses")

    def shared(self, key):
        return tuple(sorted(row for row in self.rows[key] if row[2] is not None))

    def total(self, q):
        return sum(n for _, n, _ in self.rows[self.anchors[q]])

    def reconcile(self, rungs, total):
        for key, rows, _ in self.exact.get(tuple(rungs), ()):
            op = self.receipt.scope.operators[key]
            coverage.require((op.columns, rows) == (self.op.columns, self.op.role_rows), "exact capture shape differs")
            coverage.require(self.shared(key) == self.shared(self.use.operator), "shared backing differs on exact capture")
            coverage.require(total == sum(n for _, n, _ in self.rows[key]), f"{key}: price differs from exact census")
        return total

    def verify_time(self, times, phase, key, expected, label):
        coverage.require(times is not None, f"missing {label} timing table")
        cell = phase, key
        coverage.require(cell in times, f"missing {label} timing for {cell}")
        (ticks,), scale = exact_column((times[cell],))
        min_ticks = 1 if self.receipt.scope.phases[phase].single_token_decode else 0
        coverage.require(expected >= min_ticks and ticks >= min_ticks,
                         f"{phase}: isolated decode timing must be positive")
        coverage.require(ticks * self.receipt.ticks_per_ms == expected * scale, f"{cell}: {label} timing differs")

    def verify_captures(self, source, times):
        coverage.require(times is not None, "missing isolated_phase_ms timing table")
        for phase in self.receipt.scope.phases:
            models = self.receipt.timing_models.get((phase, self.use.operator, source), ())
            if not models:
                continue
            for model in models:
                if isinstance(model, RateBracketModel):
                    for q, ticks in ((model.anchor_lo_q256, model.anchor_lo_ticks), (model.anchor_hi_q256, model.anchor_hi_ticks)):
                        self.verify_time(times, phase, self.anchors.get(q), ticks, "bracket anchor")
                else:
                    self.verify_time(times, phase, model.operator, model.reference_ticks, "reference")
            for rungs, entries in self.exact.items():
                if any(_covers_capture(m, self.op, rungs) for m in models):
                    _, phases = modeled_use(self, rungs, source, (phase,), self.use)
                    for key, _, _ in entries:
                        self.verify_time(times, phase, key, phases[phase][0], "exact capture")

    def dense_parts(self, qs, member_wire_roles=None):
        self.check(qs)
        op = self.op
        coverage.require(op.structure == "dense", "requires dense census")
        groups = dense_role_groups(op.role_order, op.role_order if member_wire_roles is None else member_wire_roles)
        if self.use.module.rsplit(".", 1)[-1] == "in_proj_qkvz":
            # The Qwen4 loader maps the qkv source to shards 0..2 and z to shard 3.
            role_leaves = tuple(r.rsplit(".", 1)[-1] for r in op.role_order)
            member_leaves = tuple(m.rsplit(".", 1)[-1] for m in self.use.members)
            coverage.require(
                groups == (("q", "k", "v"), ("z",))
                and role_leaves == ("in_proj_qkv", "in_proj_z")
                and member_leaves == ("in_proj_qkv", "in_proj_z"),
                "qkvz wire role ownership differs",
            )
        owners = [i for i, group in enumerate(groups) for _ in group]
        identity = tuple(range(len(op.role_order)))
        key_perms = {self.anchors[q]: self.anchor_perms[q] for q in qs}
        key_perms[self.use.operator] = identity
        fixed, by_q = None, {}
        for key, perm in key_perms.items():
            if len(owners) != len(op.role_order):
                coverage.require(perm == identity, "sliced dense anchor role order differs")
            slices = [0] * len(owners)
            common = []
            for names, size, backing in self.rows[key]:
                indexes = {_ROLE.fullmatch(n)[1] if _ROLE.fullmatch(n) else None for n in names}
                coverage.require(len(indexes) == 1, "backing spans role and module boundaries")
                index, = indexes
                if index is None or backing is not None:
                    common.append((names, size, backing))
                else:
                    i = int(index)
                    coverage.require(i < len(slices), "census role index outside operator")
                    slices[i] += size
            common.sort(key=lambda item: (item[0], item[1], item[2] or ""))
            coverage.require(all(slices) and (fixed is None or common == fixed), "missing role or changed invariant backing")
            fixed = common
            if perm == identity:
                parts = [0] * len(groups)
                for owner, size in zip(owners, slices):
                    parts[owner] += size
            else:
                parts = [slices[j] for j in perm]
            by_q[key] = parts
        return {q: by_q[self.anchors[q]] for q in qs}, sum(n for _,n,_ in fixed)


def verify_dense_mixed_resident_bytes(census: UniformCensuses, rungs: Sequence[int], member_wire_roles=None) -> int:
    parts, fixed = census.dense_parts(set(rungs), member_wire_roles)
    return census.reconcile(rungs, fixed + sum(parts[q][i] for i,q in enumerate(rungs)))


@lru_cache(maxsize=1)
def _producer_parts():
    """Use Tessera's standalone producer entry point for the CUDA storage accountants."""
    from importlib.resources import files
    from importlib.util import module_from_spec, spec_from_file_location

    path = files("tessera").joinpath("serving_parts.py")
    spec = spec_from_file_location("_pact_tessera_producer_parts", str(path))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=4096)
def _projection_layout(family, structure, rows, cols, q):
    spec = get_tessera_family(family)
    recipe = tessera_served_wire_recipe(spec, q, structure=structure, refuse_unattested=False)
    return dict(rows=rows, cols=cols, rates=spec.column_schedule(q, cols, recipe=recipe),
                window_bits=recipe.window_bits)


def expert_profiles(op: OperatorScope, rungs: Sequence[int]) -> tuple[tuple[int, int], ...]:
    return routed_profiles(op.family, op.role_order, op.columns, rungs)


def routed_profiles(family, role_order, columns, rungs):
    from tessera.expert_classes import validate_gate_up_schedule

    matrix = [(rungs[g], rungs[u], rungs[d]) for g,u,d in expert_role_indices(tuple(role_order))]
    if family == "TESSERA_E2M1_K2":
        coverage.require(len(set(matrix)) == 1, "experts disagree on their run tables")
    for g,u in {(g,u) for g,u,_ in matrix}:
        validate_gate_up_schedule(g, u, columns)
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
    from tessera.expert_classes import build_expert_metadata
    from tessera.fragment_geometry import regdirect_stack_resident_bytes, require_routed_stack
    from tessera.metadata import FP8_T2, TESSERA_NVFP4
    from tessera.resident_pricing import lut_stack_resident_bytes, routed_window_unit_resident_bytes
    from tessera.serving_plan import family_for
    from tessera.window_geometry import TILE_ROWS

    profiles = [pair for pair, count in counts for _ in range(count)]
    classes = build_expert_metadata({"w13": [[g,g] for g,_ in profiles], "w2": [[d] for _,d in profiles]})["expert_classes"]
    if contract == FP8_T2:
        require_routed_stack(hidden, intermediate, classes, degree)
    layouts = [dict(_projection_layout(family, "routed_moe", rows, cols, q), expert=e, group=group, projection=proj)
               for e,(g,d) in enumerate(profiles) for group,proj,rows,cols,q in (
                   ("w13", "gate_proj", intermediate, hidden, g), ("w13", "up_proj", intermediate, hidden, g),
                   ("w2", "down_proj", hidden, intermediate, d))]
    # Layouts already contain rank-local dimensions.
    experts = len(profiles)
    if contract == FP8_T2:
        return sum(regdirect_stack_resident_bytes(experts, layouts))
    native = family_for(get_tessera_family(family).payload_grid())
    if native != TESSERA_NVFP4:
        return sum(lut_stack_resident_bytes(native, experts, layouts, class_count=len(classes), tile_rows=TILE_ROWS,
                                            table_element_bytes=1 if library == "e4m3mma" else 2))
    coverage.require(len(counts) == 1, "experts disagree on their run tables")
    parts = _producer_parts()
    projections = len({p["projection"] for p in layouts})
    total = projections * parts.routed_window_part_resident_bytes(experts) + 2 * parts.static_input_scale_bytes(native, contract)
    for part in layouts:
        total += routed_window_unit_resident_bytes(native, part["rows"], part["cols"], part["rates"],
                                                  window_bits=part["window_bits"], tile_rows=TILE_ROWS)
        total += parts.routed_fused_unit_bytes(part["window_bits"], part["cols"], family=native, activation_contract=contract)
    return total


def _dense_window_bytes(op, rungs):
    from tessera.metadata import ACTIVATION_OPERATORS, NVFP4_T2, TESSERA_NVFP4
    from tessera.resident_pricing import routed_fused_table_bytes
    from tessera.serving_plan import family_for
    from tessera.window_geometry import TILE_ROWS
    from tessera.window_layout import WINDOW_GEMM_RATE_MAX, require_window_rates

    spec = get_tessera_family(op.family)
    native = family_for(spec.payload_grid())
    parts = _producer_parts()
    roles = [_projection_layout(op.family, op.structure, rows, op.columns, q)
             for rows, q in zip(op.role_rows, rungs, strict=True)]
    if native != TESSERA_NVFP4:
        return parts.dense_resident_bytes_resident_mode(native, sum(op.role_rows), op.columns,
            native_roles=[dict(role, tile_rows=TILE_ROWS) for role in roles], activation_contract=op.activation_contract)

    # Dense A4 retains the packed words, LUT16 plane and codebook, column states,
    # two fp32 scalars, run pair and descriptors. Only the module owns an input scale.
    group = ACTIVATION_OPERATORS[op.activation_contract]["group_size"]
    total = parts.static_input_scale_bytes(native, op.activation_contract)
    for role in roles:
        rows, cols, rates, bits = role["rows"], role["cols"], role["rates"], role["window_bits"]
        require_window_rates(rates, rate_max=WINDOW_GEMM_RATE_MAX)
        coverage.require(rows % (spec.arity * group) == 0, "invalid native E2M1 dense rows")
        tile_count = -(-(rows // spec.arity) // TILE_ROWS)
        total += tile_count * TILE_ROWS * sum(rates) // 8 + routed_fused_table_bytes(bits, element_bytes=1)
        total += rows * cols // (group * 2) + group + cols * 4 + 8
        # Dynamic A4's launch owns just the descriptors and run pair, without a routed ratio.
        total += parts.routed_fused_unit_bytes(bits, cols, family=native, activation_contract=NVFP4_T2)
    return total


def _formula(census, rungs):
    op = census.op
    if op.structure == "routed_moe":
        return _routed_formula(op, expert_profiles(op, rungs), census.receipt.scope.tensor_parallel)
    return _dense_window_bytes(op, rungs)


def _verify_formula(census, rungs, anchors):
    coverage.require(census.receipt.scope.tessera_serve_mode == "resident", "resident formula requires resident serving")
    census.check(anchors)
    for q in anchors:
        if q not in census.anchor_prices:
            census.anchor_prices[q] = _formula(census, (q,) * len(rungs))
        expected = census.anchor_prices[q]
        coverage.require(expected == census.total(q), f"R{q}: resident formula differs from census")
    return census.reconcile(rungs, _formula(census, rungs))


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


def _covers_capture(model, op, rungs):
    if isinstance(model, RateBracketModel):
        return len(set(rungs)) == 1 and rungs[0] in model.covered_rungs
    if isinstance(model, FusedAdditiveModel):
        return all(q in domain for q, domain in zip(rungs, model.covered_rungs, strict=True))
    roles = expert_role_indices(op.role_order)
    if any(rungs[g] != rungs[u] or rungs[g] not in model.w13_deltas or rungs[d] not in model.w2_deltas for g, u, d in roles):
        return False
    return model.admits_classes(len({(rungs[g], rungs[d]) for g, _, d in roles}))


def modeled_use(census: UniformCensuses, rungs, source, labels, use):
    """Return whole rank-local bytes and per-phase ticks and launch pairs for this binding."""
    op = census.op
    groups = use.member_wire_roles if isinstance(use, SlicedOperatorUse) else None
    if source == "measured_whole_tuple":
        coverage.require(op.structure == "dense" and tuple(rungs) == op.reference_rungs,
                         "missing census for measured whole tuple")
        total = verify_dense_mixed_resident_bytes(census, rungs, groups)
        coverage.require(total == sum(n for _,n,_ in census.rows[census.use.operator]), "mixed census differs from roles")
        return total, {}
    routed = source == "routed_class_additive_v1"
    coordinates = expert_profiles(op, rungs) if routed else rungs
    models = []
    for phase in labels:
        matches = census.receipt.timing_models.get((phase, use.operator, source), ())
        if routed:
            matches = [m for m in matches if m.admits_classes(len(set(coordinates)))]
        coverage.require(len(matches) == 1, "missing or ambiguous whole-tuple lane model")
        models.append(matches[0])
    for key, _, _ in census.exact.get(tuple(rungs), ()):
        launches = census.receipt.scope.operators[key].launches
        coverage.require(all(launches[m.phase] == m.lane for m in models), "model differs from exact capture dispatch")
    if source == "rate_bracket_v1":
        totals = {verify_rate_bracket_resident_bytes(census, rungs, m) for m in models}
        coverage.require(len(totals) == 1, "phase resident prices differ")
        total = totals.pop()
    elif source == "routed_class_additive_v1":
        total = verify_routed_mixed_resident_bytes(census, rungs)
    else:
        total = verify_dense_mixed_resident_bytes(census, rungs, groups)
    return total, {m.phase: (m.ticks_for(coordinates, lane=m.lane), m.lane) for m in models}


class _Menu:
    def __init__(self, receipt, operators, losses, source, isolated_phase_ms):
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
        for census in self.censuses:
            census.verify_captures(source, isolated_phase_ms)
        self.models = {}
        if source not in ("measured_whole_tuple", "routed_class_additive_v1"):
            for phase in self.phases:
                matches = receipt.timing_models.get((phase, self.uses[0].operator, source), ())
                coverage.require(len(matches) == 1, "missing or ambiguous phase timing model")
                self.models[phase] = matches[0]
        entries = [(m, fmt) for m in self.members for fmt in losses[m]]
        ticks, self.scale = exact_column(losses[m][fmt] for m,fmt in entries)
        coverage.require(all(t >= 0 for t in ticks), "negative B2 loss")
        self.loss = dict(zip(entries, ticks))

    def verify_wire(self, rungs, header_bytes, blobs, catalog):
        coverage.require(catalog is not None, "missing uniform wire catalog")
        module = self.uses[0].module
        for q in rungs:
            fmt = self.op.candidate(q)
            cell = module, fmt
            coverage.require(cell in catalog, f"missing uniform wire catalog cell {cell}")
            measured = coverage.integer(catalog[cell], where="uniform wire bytes", minimum=1)
            wire = header_bytes + sum(_blob_size(blobs, (m, fmt)) for m in self.members)
            coverage.require(wire == measured, f"{cell}: role blobs and framing differ from wire catalog")

    def option(self, qs, wire, *, measured=None, isolated_phase_ms=None):
        receipt, source = self.receipt, self.source
        ticks = measured
        resident = list(self.zero)
        uses = []
        for census in self.censuses:
            use = census.use
            target_qs = tuple(qs)
            if measured is not None:
                entries = census.exact.get(target_qs)
                coverage.require(entries, "missing measured tuple census")
                identity = tuple(range(len(census.op.role_order)))
                launches = set()
                for key, rows, _ in entries:
                    other = receipt.scope.operators[key]
                    coverage.require((other.columns, rows) == (census.op.columns, census.op.role_rows),
                                     "exact capture shape differs")
                    launches.add(tuple(sorted(other.launches.items())))
                    for p, t in zip(self.phases, measured, strict=True):
                        census.verify_time(isolated_phase_ms, p, key, t, "measured whole-tuple")
                coverage.require(len(launches) == 1, "exact capture dispatch differs across captures")
                chosen_key, _, chosen_perm = next(
                    (entry for entry in entries if entry[2] == identity), entries[0]
                )
                if chosen_perm == identity:
                    use = replace(use, operator=chosen_key)
                else:
                    coverage.require(not isinstance(use, SlicedOperatorUse), "sliced dense capture role order differs")
                    inv = [0] * len(chosen_perm)
                    for i, j in enumerate(chosen_perm):
                        inv[j] = i
                    use = replace(use, operator=chosen_key, members=tuple(use.members[i] for i in inv))
                    target_qs = tuple(target_qs[i] for i in inv)
                census = UniformCensuses(receipt, use)
            size, phases = modeled_use(census, target_qs, source, self.phases, use)
            if measured is None:
                coverage.require(phases.keys() == set(self.phases), "missing mixed phase")
                times = tuple(phases[p][0] for p in self.phases)
                coverage.require(ticks is None or times == ticks, "phase timing differs across ranks")
                ticks = times
            uses.append(use)
            resident[census.op.rank] = size
        for p, t in zip(self.phases, ticks, strict=True):
            coverage.require(not receipt.scope.phases[p].single_token_decode or t > 0,
                             f"{p}: isolated decode timing must be positive")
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
    *, wire_bytes: BlobTable, isolated_phase_ms: PhasePrices, role_names: Sequence[str] | None = None,
    member_wire_roles: Sequence[Sequence[str]] | None = None,
    measured_ticks: Mapping[tuple[int, ...], Mapping[str, int]] | None = None,
    max_extensions: int = 8_000_000, max_dominance_checks: int = 8_000_000,
) -> ComposedBlockMenu:
    """Use the producer's wire role names in operator order. Blob sizes exclude the fused frame."""
    source = "measured_whole_tuple" if measured_ticks is not None else "lane_additive_fused_v1"
    coverage.require(operators, "empty dense binding")
    groups = dense_role_groups(operators[0].members, member_wire_roles if member_wire_roles is not None else role_names)
    if member_wire_roles is not None:
        coverage.require(role_names is None or tuple(role_names) == tuple(r for group in groups for r in group),
                         "wire role order differs from member slices")
        operators = tuple(SlicedOperatorUse(u.operator, u.module, u.members, groups) for u in operators)
    menu = _Menu(receipt, operators, b2_losses, source, isolated_phase_ms)
    op = menu.op
    coverage.require(op.structure == "dense" and len(menu.members) >= 2, "invalid dense operator")
    if measured_ticks is None:
        domains = [set.intersection(*(set(m.covered_rungs[i]) for m in menu.models.values()))
                   for i in range(len(menu.members))]
    else:
        coverage.require(measured_ticks and len(measured_ticks) <= max_extensions, "empty measured domain or search_limit")
        domains = list(map(set, zip(*measured_ticks, strict=True)))
    qs = set.union(*domains)
    parts = [(c.op.rank, c.dense_parts(qs, groups)[0]) for c in menu.censuses]
    members = {}
    header = _dense_header(groups)
    menu.verify_wire(qs, header, blob_bytes, wire_bytes)
    for i,(member, domain) in enumerate(zip(menu.members, domains, strict=True)):
        alts = members[member] = []
        for q in sorted(domain):
            fmt = op.candidate(q)
            wire = _blob_size(blob_bytes, (member, fmt))
            rank_bytes = list(menu.zero)
            for rank, prices in parts:
                rank_bytes[rank] = prices[q][i]
            deltas = tuple(m.role_deltas[i][q].delta_ticks for m in menu.models.values())
            alts.append(RoleAlternative(member, fmt, q, menu.loss[member, fmt], wire, tuple(rank_bytes), deltas, (), q))
    admitted = {m: frozenset(a.fmt for a in alts) for m, alts in members.items()}
    measured_options = {}
    if measured_ticks is not None:
        bindings = []
        for rates,times in measured_ticks.items():
            ticks = tuple(times[p] for p in menu.phases)
            if len(set(rates)) == 1:
                for census in menu.censuses:
                    for key, _, _ in census.exact.get(tuple(rates), ()):
                        for p, t in zip(menu.phases, ticks, strict=True):
                            census.verify_time(isolated_phase_ms, p, key, t, "measured whole-tuple")
                continue
            wire = header + sum(blob_bytes[m,op.candidate(q)] for m,q in zip(menu.members, rates, strict=True))
            option = menu.option(rates, wire, measured=ticks, isolated_phase_ms=isolated_phase_ms)
            key = tuple(sorted(option.assignment.items()))
            measured_options[key] = option
            bindings.append(MeasuredTuplePrice(_Binding(option.assignment, source), wire, option.resident_bytes, ticks))
        if not bindings:
            return ComposedBlockMenu((), len(measured_ticks), admitted)
        result = compose_enumerated_domain(menu.uses[0].module, members, bindings, phases=menu.phases,
                                           max_dominance_checks=max_dominance_checks)
        return ComposedBlockMenu(tuple(measured_options[t.assignment] for t in _complete(result)), len(measured_ticks), admitted)

    result = compose_factorized_domain(menu.uses[0].module, members, phases=tuple(menu.models), lane=source,
        base_ticks=tuple(m.reference_ticks for m in menu.models.values()), initial_state=None,
        combine_state=lambda prior, q: q if prior is None or prior == q else 0, admits_state=lambda state: state == 0, max_extensions=max_extensions,
        max_dominance_checks=max_dominance_checks)
    lookup = {a.fmt: a.q256 for alts in members.values() for a in alts}
    options = []
    for t in _complete(result):
        assignment = dict(t.assignment)
        rates = tuple(lookup[assignment[m]] for m in menu.members)
        options.append(menu.option(rates, t.wire_bytes + header))
    return ComposedBlockMenu(tuple(options), result.attempted_extensions, admitted)


def compose_rate_bracket_options(
    receipt: ComminglingReceipt, operators: Sequence[OperatorUse], b2_losses: LossTable,
    wire_bytes: BlobTable, isolated_phase_ms: PhasePrices,
) -> ComposedBlockMenu:
    """Use exact whole-container catalog sizes for the common interior of all phase brackets."""
    menu = _Menu(receipt, operators, b2_losses, "rate_bracket_v1", isolated_phase_ms)
    interior = set.intersection(*(set(m.covered_rungs[1:-1]) for m in menu.models.values()))
    options = []
    for q in sorted(interior):
        cell = menu.uses[0].module, menu.op.candidate(q)
        coverage.require(cell in wire_bytes, f"missing bracket wire bytes for {cell}")
        wire = coverage.integer(wire_bytes[cell], where="bracket wire bytes", minimum=1)
        options.append(menu.option((q,) * len(menu.members), wire))
    covered = set.intersection(*(set(m.covered_rungs) for m in menu.models.values()))
    return ComposedBlockMenu(tuple(options), len(options), dict.fromkeys(menu.members, frozenset(map(menu.op.candidate, covered))))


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
    *, granularity: str, wire_bytes: BlobTable, isolated_phase_ms: PhasePrices, max_strata: int = 4,
    max_extensions: int = 8_000_000, max_dominance_checks: int = 8_000_000,
) -> ComposedBlockMenu:
    """Fold coupled projection profiles. Keep class identities until all class-dependent costs are known."""
    menu = _Menu(receipt, operators, b2_losses, "routed_class_additive_v1", isolated_phase_ms)
    op = menu.op
    coverage.require(op.structure == "routed_moe", "requires a routed operator")
    role_count = len(expert_role_indices(op.role_order))
    limit = len(_strata([0] * role_count, granularity, max_strata))
    by_phase = [receipt.timing_models.get((p, operators[0].operator, menu.source), ()) for p in menu.phases]
    lane_counts = defaultdict(set)
    for k in range(1, limit + 1):
        selected = [[m.lane for m in choices if m.admits_classes(k)] for choices in by_phase]
        coverage.require(all(len(lanes) <= 1 for lanes in selected), f"ambiguous routed models for K={k}")
        if all(selected):
            lane_counts[tuple(lanes[0] for lanes in selected)].add(k)
    coverage.require(lane_counts, "no common routed domain")
    options = []
    extensions = 0
    admitted = defaultdict(set)
    for lanes, counts in sorted(lane_counts.items()):
        models = [next(m for m in choices if m.lane == lane) for choices, lane in zip(by_phase, lanes)]
        result = _compose_routed_lane(menu, models, counts, admitted, blob_bytes, wire_bytes, granularity, max_strata,
                                      max_extensions - extensions, max_dominance_checks)
        selected = _complete(result)
        options.extend(BlockOption.from_fused(replace(t, provenance=menu.source), phases=menu.phases,
            loss_scale=menu.scale, ticks_per_ms=receipt.ticks_per_ms, operators=menu.uses,
            scratch_peak=menu.zero, activation_peak=menu.zero) for t in selected)
        extensions += result.attempted_extensions
        max_dominance_checks -= result.dominance_checks
    return ComposedBlockMenu(tuple(options), extensions, {m: frozenset(v) for m, v in admitted.items()})


def _compose_routed_lane(menu, models, counts, admitted, blob_bytes, wire_bytes, granularity, max_strata, max_extensions, max_dominance_checks):
    receipt, op = menu.receipt, menu.op
    roles = expert_role_indices(op.role_order)
    gates, downs = (sorted(set.intersection(*(set(getattr(m, key)) for m in models)))
                   for key in ("covered_w13_rungs", "covered_w2_rungs"))
    coverage.integer(max_extensions, where="max_extensions", minimum=0)
    coverage.require(len(gates) * len(downs) <= max_extensions, "search_limit: routed profile count exceeds max_extensions")
    header = sum(frame_bytes([expert_projection_name(r)]) for r in op.role_order)
    menu.verify_wire(set(gates) | set(downs), header, blob_bytes, wire_bytes)
    profiles = tuple(product(gates, downs))
    coverage.require(profiles and counts, "no common routed domain")
    costs, wires = [], []
    for group in roles:
        losses, sizes = [], []
        for g,d in profiles:
            cells = [(menu.members[i], op.candidate(q)) for i,q in zip(group, (g,g,d))]
            for member, fmt in cells:
                admitted[member].add(fmt)
            losses.append(sum(menu.loss[cell] for cell in cells))
            sizes.append(sum(_routed_role_wire(op.role_order[i], blob_bytes, cell) for i,cell in zip(group, cells)))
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

    uniform_masks = {1 << j for j, (g, d) in enumerate(profiles) if g == d}
    return compose_factorized_domain(menu.uses[0].module, members, phases=menu.phases,
        lane=menu.source, base_ticks=(0,)*len(models), initial_state=0, combine_state=or_,
        admits_state=lambda mask: mask not in uniform_masks and mask.bit_count() in counts,
        remaining_key=join, complete_vector=finish, max_extensions=max_extensions,
        max_dominance_checks=max_dominance_checks)


def _measured_ticks(censuses, tuples, times):
    result = {}
    for qs in tuples:
        for c in censuses:
            entries = c.exact.get(tuple(qs))
            coverage.require(entries, f"missing measured tuple census for {qs}")
            for key, rows, _ in entries:
                op = c.receipt.scope.operators[key]
                coverage.require((op.columns, rows) == (c.op.columns, c.op.role_rows),
                                 "exact capture shape differs")
                ticks = {}
                for p in c.receipt.scope.phases:
                    coverage.require((p, key) in times, f"missing measured whole-tuple timing for {p}/{key}")
                    (n,), scale = exact_column((times[p, key],))
                    t, remainder = divmod(n * c.receipt.ticks_per_ms, scale)
                    min_ticks = 1 if c.receipt.scope.phases[p].single_token_decode else 0
                    coverage.require(not remainder and t >= min_ticks,
                                     f"{p}: isolated decode timing must be positive" if min_ticks and not remainder
                                     else "whole-tuple measurement requires exact nonnegative ticks")
                    ticks[p] = t
                coverage.require(result.setdefault(qs, ticks) == ticks,
                                 "whole-tuple timing differs across captures or ranks")
    return result


def compose_spec_menus(spec: MixedSpec, receipt: ComminglingReceipt, module: str, members: Sequence[str],
                       alias: str, losses: LossTable, wire: BlobTable, blobs: BlobTable | None,
                       times: PhasePrices) -> tuple[ComposedBlockMenu, ...]:
    """Find the spec's reference operators on every participating rank before composing any prices."""
    measured = None
    if isinstance(spec, (DenseMixedSpec, RoutedMixedSpec)):
        coverage.integer(spec.max_extensions, where="max_extensions", minimum=0)
        coverage.integer(spec.max_dominance_checks, where="max_dominance_checks", minimum=0)
    if isinstance(spec, DenseMixedSpec):
        coverage.require(isinstance(spec.role_names, (tuple, list)) and spec.role_names and
                         all(isinstance(role, str) and role for role in spec.role_names), "invalid dense wire roles")
        kind = "lane_additive_fused_v1"
        if spec.measured_tuples is not None:
            coverage.require(0 < len(spec.measured_tuples) <= spec.max_extensions, "empty measured domain or search_limit")
            measured = tuple(tuple(qs) for qs in spec.measured_tuples)
            coverage.require(len(set(measured)) == len(measured) and
                             all(len(qs) == len(members) and all(type(q) is int and q > 0 for q in qs) for qs in measured),
                             "invalid measured tuples")
    elif isinstance(spec, RoutedMixedSpec):
        kind = "routed_class_additive_v1"
    else:
        coverage.require(isinstance(spec, RateBracketSpec), "expected a declarative mixed spec")
        kind = "rate_bracket_v1"
    refs = {m.operator for m in receipt.fused_models if m.kind == kind}
    groups = defaultdict(list)
    measured_refs = defaultdict(dict)
    anchor_rungs = (min(q for qs in measured for q in qs),) * len(members) if measured is not None else ()
    identity = tuple(range(len(members)))
    for key, op in receipt.scope.operators.items():
        if module not in op.modules or op.alias != alias:
            continue
        if measured is None:
            if key in refs:
                groups[op.format_scope].append(OperatorUse(key, module, tuple(members)))
        elif (op.structure == "dense"
              and _role_permutation(members, op.role_order, op.structure, module=module) == identity
              and op.reference_rungs == anchor_rungs):
            measured_refs[(op.family, op.activation_contract)].setdefault(op.rank, OperatorUse(key, module, tuple(members)))
    if measured is not None:
        for by_rank in measured_refs.values():
            groups[receipt.scope.operators[next(iter(by_rank.values())).operator].format_scope].extend(by_rank.values())
    coverage.require(groups, f"{module}: no reference operator for mixed spec")
    menus = []
    for uses in groups.values():
        uses.sort(key=lambda u: receipt.scope.operators[u.operator].rank)
        if isinstance(spec, RateBracketSpec):
            menu = compose_rate_bracket_options(receipt, uses, losses, wire, times)
        else:
            coverage.require(blobs is not None, "missing role blob bytes")
            if isinstance(spec, DenseMixedSpec):
                ticks = None if measured is None else _measured_ticks([UniformCensuses(receipt, u) for u in uses], measured, times)
                menu = compose_dense_mixed_options(receipt, uses, losses, blobs, wire_bytes=wire, role_names=spec.role_names,
                    member_wire_roles=spec.member_wire_roles, measured_ticks=ticks, isolated_phase_ms=times,
                    max_extensions=spec.max_extensions, max_dominance_checks=spec.max_dominance_checks)
            else:
                menu = compose_routed_moe_mixed_options(receipt, uses, losses, blobs, wire_bytes=wire, isolated_phase_ms=times,
                    granularity=spec.granularity, max_strata=spec.max_strata, max_extensions=spec.max_extensions,
                    max_dominance_checks=spec.max_dominance_checks)
        menus.append(menu)
    return tuple(menus)
