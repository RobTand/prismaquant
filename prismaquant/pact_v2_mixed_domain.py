"""Compose whole-operator prices from scope-bound timing models and uniform storage censuses."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache, partial
from itertools import product
from operator import or_
from typing import Any

from tessera.fused_frame import frame_bytes
from tessera.metadata import FP8_T2

from .activation_operators import candidate_format, e2m1_multiclass_supported, family_default_scale_group_k, require_routed_scale_groups, routed_expert_metadata, routed_scale_class
from .commingling_receipt import (
    ScaleRung, covered_coordinates, rate_of, scale_of, role_permutation,
    ComminglingReceipt, OperatorScope, RateBracketModel, _routed_library, expert_role_indices, expert_projection_name, require_pricing_pin,
)
from .fused_tuple_pruner import MeasuredTuplePrice, RoleAlternative, _sharing_mode, compose_enumerated_domain, compose_factorized_domain
from .pact_exact_v2 import Number, exact_column
from .pact_routed_tiered_dp import (DEFAULT_MIN_RUNG_Q256, DEFAULT_PRIOR_BETA, DEFAULT_TIER_RUNGS, TieredDPConfig,
                                    default_target_rungs, solve_tiered_frontier)
from .pact_v2_block import BlockOption, OperatorUse, SlicedOperatorUse, checked_map, coverage
from .tessera_formats import FUSED_MODULE_RUNG_FIELDS, fused_shared_signature, get_tessera_family, lut_scale_bytes, mx_scale_bytes, tessera_served_wire_recipe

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


_UNSET: Any = object()
_TIERED_FIELDS = dict(tier_rungs=None, tier_mode="full", prior_beta=DEFAULT_PRIOR_BETA,
                      min_rung_q256=DEFAULT_MIN_RUNG_Q256, max_cold_p95_mult=None, target_rungs=None)


@dataclass(frozen=True)
class RoutedMixedSpec:
    granularity: str
    max_strata: int = 4
    max_extensions: int = 8_000_000
    max_dominance_checks: int = 8_000_000
    tier_rungs: tuple[int, ...] | None = _UNSET
    tier_mode: str = _UNSET
    prior_beta: float = _UNSET
    min_rung_q256: int = _UNSET
    max_cold_p95_mult: float | None = _UNSET
    target_rungs: tuple[int, ...] | None = _UNSET

    def __post_init__(self):
        for key, default in _TIERED_FIELDS.items():
            if getattr(self, key) is _UNSET:
                object.__setattr__(self, key, default)
            else:
                coverage.require(self.granularity == "tiered_dp", "tiered_dp fields require granularity tiered_dp")
        if self.granularity == "tiered_dp":
            self.tier_config()

    def tier_config(self) -> TieredDPConfig:
        return TieredDPConfig(DEFAULT_TIER_RUNGS if self.tier_rungs is None else self.tier_rungs, self.tier_mode,
                              self.prior_beta, self.min_rung_q256, self.max_cold_p95_mult)


@dataclass(frozen=True)
class RateBracketSpec:
    pass


MixedSpec = DenseMixedSpec | RoutedMixedSpec | RateBracketSpec


def mixed_spec_from_json(row):
    data = dict(coverage.mapping(row, where="mixed spec"))
    kind = data.pop("kind", None)
    types = {"dense_mixed": DenseMixedSpec, "routed_mixed": RoutedMixedSpec, "rate_bracket": RateBracketSpec}
    coverage.require(kind in types, "unknown mixed spec kind")
    if kind == "routed_mixed":
        coverage.require(data.get("granularity") == "tiered_dp" or data.keys().isdisjoint(_TIERED_FIELDS),
                         "tiered_dp fields require granularity tiered_dp")
        for key in ("tier_rungs", "target_rungs"):
            if data.get(key) is not None:
                coverage.require(isinstance(data[key], list) and all(type(q) is int for q in data[key]),
                                 f"{key} must be an integer array")
                data[key] = tuple(data[key])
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


class UniformCensuses:
    """Retain backing identity for shared storage. Private allocation names are local to a capture."""

    def __init__(self, receipt: ComminglingReceipt, use: OperatorUse):
        coverage.require(receipt.inventory_basis == "resident_tensors", "mixed prices require a full census")
        require_pricing_pin(receipt.scope)
        self.receipt, self.use = receipt, use
        self.op = op = receipt.scope.operators[use.operator]
        identity = tuple(range(len(op.role_order)))
        coverage.require(
            use.module in op.modules and role_permutation(use.members, op.role_order, op.structure, module=use.module) == identity,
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
            perm = role_permutation(op.role_order, other.role_order, op.structure, module=use.module)
            if perm is None or role_permutation(use.members, other.role_order, op.structure, module=use.module) != perm:
                continue
            rungs = tuple(map(other.coordinates.__getitem__, perm))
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

    def domain(self, rates):
        """Expand each timing coordinate to its measured weight candidates."""
        return {rung for q in rates for rung in ([a for a in self.anchors if rate_of(a) == q] or [self.op.rung(q, None)])}

    def tables(self, rungs):
        if self.op.activation_contract == FP8_T2:
            return ()
        keys = [self.receipt.evidence.get(table_evidence(self.op, self.use.module, i, q))
                for i, q in enumerate(rungs)]
        if all(keys):
            return tuple(tuple(keys[i].sha256 for i in group) for group in expert_role_indices(self.op.role_order))

    def check(self, qs):
        op = self.op
        scheme = {_scheme(op.family, rate_of(q), op.structure, op.activation_contract) for q in set(qs) | set(op.reference_rungs)}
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
                        for anchor in self.domain([q]):
                            self.verify_time(times, phase, self.anchors.get(anchor), ticks, "bracket anchor")
                else:
                    self.verify_time(times, phase, model.operator, model.reference_ticks, "reference")
            for rungs, entries in self.exact.items():
                if any(covered_coordinates(m, self.op, rungs) is not None for m in models):
                    if self.op.structure == "routed_moe" and len(set(rungs)) > 1 and self.tables(rungs) is None:
                        # No modeled LUT price. The measured path checks the actual owners and ticks.
                        continue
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
                groups == (("in_proj_qkv.0", "in_proj_qkv.1", "in_proj_qkv.2"), ("in_proj_z",))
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


def routed_profiles(family, role_order, columns, rungs, *, scale_groups=None):
    from tessera.expert_classes import validate_gate_up_schedule

    if scale_groups is not None:
        rungs = tuple(ScaleRung(q, k) if k is not None else q for q, k in zip(rungs, scale_groups, strict=True))
    require_routed_scale_groups((_scale(family, q) for q in rungs), family)
    matrix = [(rungs[g], rungs[u], rungs[d]) for g,u,d in expert_role_indices(tuple(role_order))]
    if family == "TESSERA_E2M1_K2" and len({(g, d) for g, _, d in matrix}) > 1:
        coverage.require(e2m1_multiclass_supported(),
                         "E2M1 experts disagree on their rate schedule on this Tessera runtime")
    for g,u in {(g,u) for g,u,_ in matrix}:
        validate_gate_up_schedule(rate_of(g), rate_of(u), columns)
        coverage.require(g == u, "gate and up must share one rung")
    return tuple((g,d) for g,_,d in matrix)


def table_evidence(op, module, i, q):
    """Stage 2 fused evidence pins the bytes of each served table in producer role order."""
    key = f"{q.q256}_S{q.scale_group_k}" if isinstance(q, ScaleRung) else q
    return f"served_table.{op.rank}.{module}.{op.family}.{op.activation_contract}.{i}.{key}"


def _routed_formula(op, profiles, degree, tables=None):
    from .commingling_receipt import is_rdna_routed_lane

    roles = expert_role_indices(op.role_order)
    hidden = op.columns
    intermediate = op.role_rows[roles[0][0]]
    coverage.require(all((op.role_rows[g], op.role_rows[u], op.role_rows[d]) == (intermediate, intermediate, hidden)
                         for g,u,d in roles), "inconsistent routed geometry")
    if op.family == "TESSERA_E2M1_K2" and len(set(profiles)) > 1:
        coverage.require(not any(is_rdna_routed_lane(lane) for lane in op.launches.values()),
                         "RDNA W4A4 serves one expert class per stack")
        coverage.require(e2m1_multiclass_supported(),
                         "E2M1 routed stack serves one expert class on this Tessera runtime")
    uniform = op.family == "TESSERA_E2M1_K2" or len(set(expert_profiles(op, op.coordinates))) == 1
    libs = {_routed_library(lane, op.activation_contract, uniform=uniform) for lane in op.launches.values()}
    coverage.require(len(libs) == 1, "routed census changes resident library across phases")
    copies = 1
    if op.activation_contract != FP8_T2:
        from tessera.table_plan import routed_table_plan
        coverage.require(tables and len(tables) == len(profiles), "missing served tables or exact routed census")
        plan = routed_table_plan(zip(*tables, strict=True))
        copies = sum(rows for i, (rows, owner) in enumerate(plan) if owner == i)
    return _routed_total(op.family, op.activation_contract, libs.pop(), degree, hidden, intermediate,
                         tuple(sorted(Counter(profiles).items(), key=lambda row: _profile_key(row[0]))), copies)


def _profile_key(profile):
    return tuple((rate_of(q), scale_of(q, default=0)) for q in profile)


def _routed_total(family, contract, library, degree, hidden, intermediate, counts, copies=1):
    require_routed_scale_groups((_scale(family, q) for pair, _ in counts for q in pair), family)
    if family == "TESSERA_E2M1_K2" and len(counts) > 1:
        coverage.require(e2m1_multiclass_supported(),
                         "E2M1 routed stack serves one expert class on this Tessera runtime")
    return _routed_total_cached(family, contract, library, degree, hidden, intermediate, counts, copies)


def _scale(family, q):
    return scale_of(q, default=family_default_scale_group_k(family))


def profile_metadata(profiles, family):
    def matrix(read):
        return {"w13": [[read(g)] * 2 for g, _ in profiles], "w2": [[read(d)] for _, d in profiles]}
    return routed_expert_metadata(matrix(rate_of), matrix(lambda q: _scale(family, q)), family=family)


@lru_cache(maxsize=1)
def routed_scale_keyword():
    from inspect import signature
    from tessera.resident_pricing import routed_window_unit_resident_bytes

    parameters = signature(routed_window_unit_resident_bytes).parameters
    return next((key for key in ("half", "scale_group_k") if key in parameters), None)


def _mx_options(fields, k):
    key, plane = fields
    return {key: k} if plane is None else {key: k, "scale_plane": plane}


def _probe_mx(call, elements):
    """K128 and K256 work on both tiers. Fixed route buffers cancel."""
    from tessera.manifest import ScalePlaneKind

    for key in ("scale_group_k", "half"):
        for plane in (None, "mx", ScalePlaneKind.MX):
            fields = key, plane
            try:
                if call(_mx_options(fields, 128)) - call(_mx_options(fields, 256)) == elements // 256:
                    return fields
            except (TypeError, ValueError):
                continue


@lru_cache(maxsize=16)
def _mx_pricing(price, library=None, contract=None):
    from tessera.metadata import TESSERA_FP8
    from tessera.window_geometry import TILE_ROWS

    shape = dict(rows=512, cols=256, rates=(4,) * 256, window_bits=14, tile_rows=TILE_ROWS)
    if library is None:
        return _probe_mx(lambda opts: price(TESSERA_FP8, **shape, **opts), 512 * 256)

    def dense(role, **opts):
        return price(TESSERA_FP8, 512, 256, native_roles=[shape | role], activation_contract=contract,
                     native_library=library, lane="fused", **opts)

    fields = _probe_mx(dense, 512 * 256)
    return fields, None if fields else _probe_mx(lambda opts: dense({}, **opts), 512 * 256)


def _class_groups(gate, down):
    return {"w13": [gate, gate], "w2": [down]}


@lru_cache(maxsize=32)
def _stack_mx_pricing(price, backend, contract, library):
    """Probe the stack dispatcher. It can bypass the CUDA unit accountant."""
    from tessera.metadata import TESSERA_FP8

    def stack(fields=None, groups=None, **options):
        # Tessera C7 requires each layout to state its class width.
        fields = fields or (groups and dict(scale_group_k=groups["w2"][0])) or {}
        layouts = [dict(rows=256, cols=256, rates=(4,) * 256, window_bits=14, expert=0,
                        group="w2" if proj == "down_proj" else "w13", projection=proj,
                        table_sha256="a"*64, **fields) for proj in ("gate_proj", "up_proj", "down_proj")]
        span = dict(start=0, end=1, q256=_class_groups(1024, 1024))
        if groups:
            span["scale_group_k"] = groups
        return sum(price(TESSERA_FP8, 1, layouts, expert_classes=[span], native_library=library,
                         activation_contract=contract, backend=backend, tp_size=1, tp_rank=0, **options))

    elements = 3 * 256 * 256
    try:
        if stack(groups=_class_groups(128, 128)) - stack(groups=_class_groups(256, 256)) == elements // 256:
            return "classes", None
    except (TypeError, ValueError):
        pass
    if fields := _probe_mx(stack, elements):
        return "layout", fields
    if fields := _probe_mx(lambda opts: stack(**opts), elements):
        return "stack", fields
    return None, None


def routed_layouts(family, hidden, intermediate, profiles, metadata, tables=None):
    for slot, expert in enumerate(metadata["expert_ids"]):
        gate, down = profiles[expert]
        projections = (("w13", "gate_proj", intermediate, hidden, gate),
                       ("w13", "up_proj", intermediate, hidden, gate),
                       ("w2", "down_proj", hidden, intermediate, down))
        keys = tables[expert] if tables is not None else (None,) * 3
        for (group, projection, rows, cols, q), key in zip(projections, keys, strict=True):
            part = dict(_projection_layout(family, "routed_moe", rows, cols, rate_of(q)),
                        group=group, projection=projection, expert=slot)
            if tables is not None:
                part["table_sha256"] = key
            yield part, q


@lru_cache(maxsize=4)
def _regdirect_price(price):
    """Keep replay independent of the exporter and its tensor runtime."""
    from inspect import signature

    accepts_classes = "expert_classes" in signature(price).parameters
    def stack(family, experts, layouts, *, expert_classes, native_library, activation_contract, **options):
        if accepts_classes:
            options["expert_classes"] = expert_classes
        return price(experts, layouts, **options)
    return stack


def routed_stack_price(price, family, contract, library, backend, profiles, metadata, layouts,
                       tp=1, rank=0, rank_cut=None):
    from tessera.serving_plan import family_for

    classes = metadata["expert_classes"]
    mode, fields, options, delta = None, None, {}, 0
    if family == "TESSERA_E4M3_K1" and isinstance(profiles[0][0], ScaleRung):
        mode, fields = _stack_mx_pricing(price, backend, contract, library)
        if mode == "classes":
            classes = [dict(span, scale_group_k=_class_groups(*map(scale_of, profiles[metadata["expert_ids"][span["start"]]])))
                       for span in classes]
        elif mode == "stack":
            groups = {scale_of(q) for pair in profiles for q in pair}
            if len(groups) == 1:
                options = _mx_options(fields, groups.pop())
            else:
                mode = None
    parts = []
    for part, q in layouts:
        parts.append(part)
        if isinstance(q, ScaleRung):
            cut = rank_cut(part, tp, rank) if rank_cut else part
            overrides, change = _scale_price(family, q, cut["rows"], cut["cols"], fields if mode == "layout" else None)
            part.update(overrides, **({"scale_group_k": scale_of(q)} if mode == "classes" else {}))
            if mode is None:
                delta += change
    native = family_for(get_tessera_family(family).payload_grid())
    return delta + sum(price(native, len(profiles), parts, expert_classes=classes, native_library=library,
                             activation_contract=contract, backend=backend, tp_size=tp, tp_rank=rank, **options))


def _scale_price(family, q, rows, cols, fields):
    k = _scale(family, q)
    if k is None:
        return {}, 0
    if family == "TESSERA_E4M3_K1":
        delta = mx_scale_bytes(rows, cols, k) - 4 * rows
        return (_mx_options(fields, k), 0) if fields else ({}, delta)
    if family != "TESSERA_E2M1_K2":
        raise ValueError(f"{family} cannot declare scale_group_k")
    if k == 16:
        return {}, 0
    if key := routed_scale_keyword():
        return {key: k}, 0
    return {}, lut_scale_bytes(rows, cols, k) - lut_scale_bytes(rows, cols)


@lru_cache(maxsize=512)
def _routed_total_cached(family, contract, library, degree, hidden, intermediate, counts, copies):
    from tessera.fragment_geometry import regdirect_stack_resident_bytes, require_routed_stack
    from tessera.metadata import FP8_T2, REGDIRECT_LIBRARY, TESSERA_NVFP4
    from tessera.resident_pricing import routed_fused_table_bytes, routed_window_unit_resident_bytes
    from tessera.serving_plan import family_for
    from tessera.window_geometry import TILE_ROWS

    profiles = [pair for pair, count in counts for _ in range(count)]
    metadata = profile_metadata(profiles, family)
    classes = metadata["expert_classes"]
    if contract == FP8_T2:
        require_routed_stack(hidden, intermediate, classes, degree)
    layouts = list(routed_layouts(family, hidden, intermediate, profiles, metadata))
    # Layouts already contain rank-local dimensions.
    experts = len(profiles)
    native = family_for(get_tessera_family(family).payload_grid())
    parts = _producer_parts()
    recipes = {tessera_served_wire_recipe(family, rate_of(q), structure="routed_moe",
                                          scale_group_k=_scale(family, q), refuse_unattested=False)
               for pair, _ in counts for q in pair}
    coverage.require(len(recipes) == 1, "different routed LUT recipes require captured table identities")
    recipe, = recipes
    if contract == FP8_T2:
        return routed_stack_price(_regdirect_price(regdirect_stack_resident_bytes), family, contract,
                                  REGDIRECT_LIBRARY, "cuda", profiles, metadata, layouts)
    fields = (_mx_pricing(routed_window_unit_resident_bytes)
              if family == "TESSERA_E4M3_K1" and isinstance(profiles[0][0], ScaleRung) else None)
    element_bytes = 1 if native == TESSERA_NVFP4 or library == "e4m3mma" else 2
    table = routed_fused_table_bytes(recipe.window_bits, element_bytes=element_bytes)
    if native == TESSERA_NVFP4:
        projections = len({p["projection"] for p, _ in layouts})
        inverse = 4 * experts if len(classes) > 1 else 0
        total = (copies * table + projections * parts.routed_window_part_resident_bytes(experts)
                 + inverse + 2 * parts.static_input_scale_bytes(native, contract))
    else:
        total = 4 * experts - (len(layouts) - copies) * table
    for part, q in layouts:
        options, delta = _scale_price(family, q, part["rows"], part["cols"], fields)
        total += delta + routed_window_unit_resident_bytes(native, part["rows"], part["cols"], part["rates"],
            window_bits=recipe.window_bits, tile_rows=TILE_ROWS, **options)
        total += parts.routed_fused_unit_bytes(recipe.window_bits, part["cols"], family=native,
                                              activation_contract=contract, table_element_bytes=element_bytes)
    return total


#: The resident table library each FP8 dense decoder executes (#6024): the plain window decoder keeps a 2-byte
#: e4m3 table, the MMA decoder a 1-byte one, with or without the T=2 activation leg.
_FP8_DENSE_LIBRARY = {
    "native_fused_window_dense": "e4m3", "native_fused_window_dense_t2": "e4m3",
    "native_fused_window_dense_e4m3mma": "e4m3mma", "native_fused_window_dense_e4m3mma_t2": "e4m3mma",
}


def _dense_native_library(native, op):
    from tessera.metadata import TESSERA_BF16, TESSERA_FP8
    if native == TESSERA_BF16:
        return "value"
    if native != TESSERA_FP8:
        return None
    launches = getattr(op, "launches", None) or {}
    # A parsed scope holds launches in a MappingProxyType; anything that is not a phase map refuses.
    pairs = list(launches.values()) if isinstance(launches, Mapping) else [None]
    decoders = [pair[1] if isinstance(pair, (tuple, list)) and len(pair) == 2 else None for pair in pairs]
    libraries = {_FP8_DENSE_LIBRARY.get(decoder) if isinstance(decoder, str) else None for decoder in decoders}
    coverage.require(decoders and None not in libraries and len(libraries) == 1,
                     f"FP8 dense census names no single known native decoder: {sorted(map(repr, decoders))}")
    library, = libraries
    return library


def _dense_window_bytes(op, rungs):
    from tessera.metadata import TESSERA_NVFP4
    from tessera.serving_plan import family_for
    from tessera.window_geometry import TILE_ROWS

    spec = get_tessera_family(op.family)
    native = family_for(spec.payload_grid())
    parts = _producer_parts()
    roles = [_projection_layout(op.family, op.structure, rows, op.columns, rate_of(q))
             for rows, q in zip(op.role_rows, rungs, strict=True)]
    if native == TESSERA_NVFP4:
        from inspect import signature
        groups = tuple(map(scale_of, rungs))
        price = parts.dense_resident_bytes_resident_mode
        options, delta, half = {}, 0, 16
        if set(groups) != {16}:
            keyword = next((k for k in ("half", "scale_group_k") if k in signature(price).parameters), None)
            if keyword and len(set(groups)) == 1:
                half = options[keyword] = groups[0]
            else:
                delta = sum(lut_scale_bytes(rows, op.columns, k) - lut_scale_bytes(rows, op.columns)
                            for rows, k in zip(op.role_rows, groups, strict=True))
        return delta + price(native, sum(op.role_rows), op.columns,
            native_roles=[dict(role, tile_rows=TILE_ROWS, arity=spec.arity, half=half)
                          for role in roles], activation_contract=op.activation_contract, **options)
    library = _dense_native_library(native, op)
    groups = [_scale(op.family, q) for q in rungs]
    options, delta = {}, 0
    if any(k is not None for k in groups):
        if op.family != "TESSERA_E4M3_K1":
            raise ValueError(f"{op.family} cannot declare scale_group_k")
        fields, keys = _mx_pricing(parts.dense_resident_bytes_resident_mode, library, op.activation_contract)
        for i, k in enumerate(groups):
            if k is None:
                continue
            change = mx_scale_bytes(op.role_rows[i], op.columns, k) - 4 * op.role_rows[i]
            if fields:
                roles[i] = roles[i] | _mx_options(fields, k)
            elif keys and len(set(groups)) == 1:
                options = _mx_options(keys, k)
            else:
                delta += change
    # Every mapped FP8 decoder is a fused-window kernel: price LANE_FUSED, so a role that lane refuses
    # raises instead of silently taking the Triton price (#6024).
    return delta + parts.dense_resident_bytes_resident_mode(
        native, sum(op.role_rows), op.columns,
        native_roles=[dict(role, tile_rows=TILE_ROWS) for role in roles],
        activation_contract=op.activation_contract,
        native_library=library, lane="fused" if library in ("e4m3", "e4m3mma") else None, **options,
    )


def _formula(census, rungs):
    op = census.op
    if op.structure == "routed_moe":
        profiles = expert_profiles(op, rungs)
        tables = census.tables(rungs)
        if tables is None:
            coverage.require(tuple(rungs) == op.coordinates or
                             (len(set(rungs)) == 1 and rungs[0] in census.anchors),
                             "missing served tables or exact routed census")
            key = census.use.operator if tuple(rungs) == op.coordinates else census.anchors[rungs[0]]
            coverage.require(census.rows[key], "missing routed resident backing")
            return sum(n for _, n, _ in census.rows[key])
        return _routed_formula(op, profiles, census.receipt.scope.tensor_parallel, tables)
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
    return _verify_formula(census, rungs, set(rungs) | set(census.op.coordinates))


def verify_rate_bracket_resident_bytes(census: UniformCensuses, rungs: Sequence[int], model: RateBracketModel) -> int:
    model.ticks_for(tuple(map(rate_of, rungs)), lane=model.lane)
    anchors = census.domain({model.anchor_lo_q256, model.anchor_hi_q256})
    op = census.op
    coverage.require(len({_scheme(op.family, rate_of(q), op.structure, op.activation_contract) for q in anchors | set(rungs)}) == 1,
                     "bracket crosses module schemes")
    return _verify_formula(census, rungs, anchors)


def modeled_use(census: UniformCensuses, rungs, source, labels, use):
    """Return whole rank-local bytes and per-phase ticks and launch pairs for this binding."""
    op = census.op
    groups = use.member_wire_roles if isinstance(use, SlicedOperatorUse) else None
    if source == "measured_whole_tuple":
        coverage.require(tuple(rungs) == op.coordinates, "missing census for measured whole tuple")
        if op.structure == "routed_moe":
            profiles = expert_profiles(op, rungs)
            uniform = len(set(profiles)) == 1 or op.family == "TESSERA_E2M1_K2"
            for lane in op.launches.values():
                _routed_library(lane, op.activation_contract, uniform=uniform)
            total = census.reconcile(rungs, _formula(census, rungs))
        else:
            total = verify_dense_mixed_resident_bytes(census, rungs, groups)
        coverage.require(total == sum(n for _,n,_ in census.rows[census.use.operator]), "mixed census differs from roles")
        reader = (use.operator, use.module)
        return total, {p: (census.receipt.whole_tuple_ticks(p, (reader,)), op.launches[p]) for p in labels}
    routed = source == "routed_class_additive_v1"
    coordinates = expert_profiles(op, rungs) if routed else tuple(map(rate_of, rungs))
    models = []
    for phase in labels:
        matches = census.receipt.timing_models.get((phase, use.operator, source), ())
        if routed:
            matches = [m for m in matches if m.admits_classes(len(set(coordinates)))]
        coverage.require(len(matches) == 1, "missing or ambiguous whole-tuple lane model")
        models.append(matches[0])
    phases = {m.phase: (m.ticks_for(coordinates, lane=m.lane), m.lane) for m in models}
    for key, _, _ in census.exact.get(tuple(rungs), ()):
        launches = census.receipt.scope.operators[key].launches
        for phase, (ticks, lane) in phases.items():
            coverage.require(launches[phase] == lane, "model differs from exact capture dispatch")
            sealed = census.receipt.measured_tuples.get((phase, ((key, use.module),)))
            coverage.require(sealed is None or sealed == ticks, f"{key}: modeled time differs from exact capture timing")
    if source == "rate_bracket_v1":
        totals = {verify_rate_bracket_resident_bytes(census, rungs, m) for m in models}
        coverage.require(len(totals) == 1, "phase resident prices differ")
        total = totals.pop()
    elif source == "routed_class_additive_v1":
        total = verify_routed_mixed_resident_bytes(census, rungs)
    else:
        total = verify_dense_mixed_resident_bytes(census, rungs, groups)
    return total, phases


class _Menu:
    def __init__(self, receipt, operators, losses, source, isolated_phase_ms, excluded_cells):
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
        self.excluded = excluded_cells.intersection(entries) if excluded_cells else frozenset()
        ticks, self.scale = exact_column(losses[m][fmt] for m,fmt in entries)
        coverage.require(all(t >= 0 for t in ticks), "negative B2 loss")
        self.loss = dict(zip(entries, ticks))

    def accepts(self, qs):
        return not self.excluded or self.excluded.isdisjoint(zip(self.members, map(self.op.format_for, qs), strict=True))

    def verify_wire(self, rungs, header_bytes, blobs, catalog):
        coverage.require(catalog is not None, "missing uniform wire catalog")
        module = self.uses[0].module
        for q in rungs:
            fmt = self.op.format_for(q)
            cell = module, fmt
            coverage.require(cell in catalog, f"missing uniform wire catalog cell {cell}")
            measured = coverage.integer(catalog[cell], where="uniform wire bytes", minimum=1)
            wire = header_bytes + sum(_blob_size(blobs, (m, fmt)) for m in self.members)
            coverage.require(wire == measured, f"{cell}: role blobs and framing differ from wire catalog")

    def option(self, qs, wire, *, measured=None, isolated_phase_ms=None):
        receipt, source = self.receipt, self.source
        if measured is not None:
            source = "measured_whole_tuple"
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
            times = tuple(phases[p][0] for p in self.phases)
            coverage.require(ticks is None or times == ticks, "whole-tuple timing differs from receipt")
            ticks = times
            uses.append(use)
            resident[census.op.rank] = size
        for p, t in zip(self.phases, ticks, strict=True):
            coverage.require(not receipt.scope.phases[p].single_token_decode or t > 0,
                             f"{p}: isolated decode timing must be positive")
        assignment = {m: self.op.format_for(q) for m,q in zip(self.members, qs, strict=True)}
        return BlockOption(assignment, Fraction(sum(self.loss[item] for item in assignment.items()), self.scale),
                           wire, {p: Fraction(t, receipt.ticks_per_ms) for p,t in zip(self.phases, ticks, strict=True)},
                           tuple(uses), tuple(resident), self.zero, self.zero, time_source=source)


def _complete(result, excluded=()):
    if excluded and result.status == "coverage_error" and result.refusal_detail.get("reason") == "no_legal_tuple":
        return ()
    coverage.require(result.status == "complete", f"{result.status}: {result.refusal_detail}")
    return result.tuples


@dataclass(frozen=True)
class _Binding:
    member_formats: Mapping[str, str]
    operator_route: str


def _tuple_option(menu, item):
    return menu.option(*item)


def compose_dense_mixed_options(
    receipt: ComminglingReceipt, operators: Sequence[OperatorUse], b2_losses: LossTable, blob_bytes: BlobTable,
    *, wire_bytes: BlobTable, isolated_phase_ms: PhasePrices, role_names: Sequence[str] | None = None,
    member_wire_roles: Sequence[Sequence[str]] | None = None, excluded_cells=frozenset(),
    measured_ticks: Mapping[tuple[int, ...], Mapping[str, int]] | None = None,
    max_extensions: int = 8_000_000, max_dominance_checks: int = 8_000_000, ordered_map=map,
) -> ComposedBlockMenu:
    """Use the producer's wire role names in operator order. Blob sizes exclude the fused frame."""
    source = "measured_whole_tuple" if measured_ticks is not None else "lane_additive_fused_v1"
    coverage.require(operators, "empty dense binding")
    groups = dense_role_groups(operators[0].members, member_wire_roles if member_wire_roles is not None else role_names)
    if member_wire_roles is not None:
        coverage.require(role_names is None or tuple(role_names) == tuple(r for group in groups for r in group),
                         "wire role order differs from member slices")
        operators = tuple(SlicedOperatorUse(u.operator, u.module, u.members, groups) for u in operators)
    menu = _Menu(receipt, operators, b2_losses, source, isolated_phase_ms, excluded_cells)
    op = menu.op
    coverage.require(op.structure == "dense" and len(menu.members) >= 2, "invalid dense operator")
    if measured_ticks is None:
        domains = [menu.censuses[0].domain(set.intersection(*(set(m.covered_rungs[i]) for m in menu.models.values())))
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
        for q in sorted(domain, key=lambda q: _profile_key((q,))):
            fmt = op.format_for(q)
            wire = _blob_size(blob_bytes, (member, fmt))
            rank_bytes = list(menu.zero)
            for rank, prices in parts:
                rank_bytes[rank] = prices[q][i]
            deltas = tuple(m.role_deltas[i][rate_of(q)].delta_ticks for m in menu.models.values())
            alts.append(RoleAlternative(member, fmt, rate_of(q), menu.loss[member, fmt], wire, tuple(rank_bytes), deltas, (), q))
    # Catalog coverage includes anchors that cannot enter the search.
    admitted = {m: frozenset(a.fmt for a in alts) for m, alts in members.items()}
    if menu.excluded:
        members = {m: [a for a in alts if (m, a.fmt) not in menu.excluded] for m, alts in members.items()}
        if not all(members.values()):
            return ComposedBlockMenu((), 0, admitted)
    measured_options = {}
    if measured_ticks is not None:
        bindings = []
        for rates,times in measured_ticks.items():
            if not menu.accepts(rates):
                continue
            ticks = tuple(times[p] for p in menu.phases)
            if len(set(rates)) == 1:
                for census in menu.censuses:
                    for key, _, _ in census.exact.get(tuple(rates), ()):
                        for p, t in zip(menu.phases, ticks, strict=True):
                            census.verify_time(isolated_phase_ms, p, key, t, "measured whole-tuple")
                continue
            wire = header + sum(blob_bytes[m,op.format_for(q)] for m,q in zip(menu.members, rates, strict=True))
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
    lookup = {op.format_for(q): q for q in qs}
    tuples = []
    for t in _complete(result, menu.excluded):
        assignment = dict(t.assignment)
        tuples.append((tuple(lookup[assignment[m]] for m in menu.members), t.wire_bytes + header))
    options = tuple(checked_map(ordered_map, partial(_tuple_option, menu), ((t, t) for t in tuples)))
    return ComposedBlockMenu(options, result.attempted_extensions, admitted)


def compose_rate_bracket_options(
    receipt: ComminglingReceipt, operators: Sequence[OperatorUse], b2_losses: LossTable,
    wire_bytes: BlobTable, isolated_phase_ms: PhasePrices, *, excluded_cells=frozenset(),
) -> ComposedBlockMenu:
    """Use exact whole-container catalog sizes for the common interior of all phase brackets."""
    menu = _Menu(receipt, operators, b2_losses, "rate_bracket_v1", isolated_phase_ms, excluded_cells)
    interior = set.intersection(*(set(m.covered_rungs[1:-1]) for m in menu.models.values()))
    options = []
    for q in sorted(menu.censuses[0].domain(interior), key=lambda q: _profile_key((q,))):
        cell = menu.uses[0].module, menu.op.format_for(q)
        coverage.require(cell in wire_bytes, f"missing bracket wire bytes for {cell}")
        wire = coverage.integer(wire_bytes[cell], where="bracket wire bytes", minimum=1)
        qs = (q,) * len(menu.members)
        if menu.accepts(qs):
            options.append(menu.option(qs, wire))
    covered = set.intersection(*(set(m.covered_rungs) for m in menu.models.values()))
    return ComposedBlockMenu(tuple(options), len(options), dict.fromkeys(menu.members, frozenset(map(menu.op.format_for, menu.censuses[0].domain(covered)))))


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


def _routed_capture(menu, limit, blob_bytes, isolated_phase_ms, qs):
    """``(cells, option)`` of one captured mixed tuple, or ``None`` if the menu does not price it."""
    op = menu.op
    if len(set(qs)) == 1 or len(set(expert_profiles(op, qs))) > limit:
        return None
    if not all((phase, ((key, c.use.module),)) in menu.receipt.measured_tuples
               for c in menu.censuses for key,_,_ in c.exact[qs] for phase in menu.phases):
        return None
    ticks = _measured_ticks(menu.censuses, [qs], isolated_phase_ms)[qs]
    cells = [(m, op.format_for(q)) for m,q in zip(menu.members, qs, strict=True)]
    if not menu.excluded.isdisjoint(cells):
        return cells, None
    wire = sum(_routed_role_wire(m, blob_bytes, (m,f)) for m,f in cells)
    return cells, menu.option(qs, wire, measured=tuple(ticks[p] for p in menu.phases), isolated_phase_ms=isolated_phase_ms)


def _routed_key(members, qs, fmt):
    return tuple(sorted(zip(members, map(fmt, qs), strict=True)))


def _price_routed_captures(menu, price, ordered_map, admitted, assignments=None):
    captured = set.intersection(*(set(c.exact) for c in menu.censuses))
    if assignments is not None:
        # An implicit scale group and a bare rate can name the same format.
        fmt = lru_cache(None)(menu.op.format_for)
        formats = {f for key in assignments for _, f in key}
        captured = [qs for qs in captured if len(set(qs)) > 1 and all(fmt(q) in formats for q in qs)
                    and _routed_key(menu.members, qs, fmt) in assignments]
        if not captured:
            return {}
    tasks = ((qs, qs) for qs in sorted(captured, key=_profile_key))
    exact = {}
    for cells, option in filter(None, checked_map(ordered_map, price, tasks)):
        if assignments is None:
            for m, f in cells:
                admitted[m].add(f)
        exact[tuple(sorted(cells))] = option
    return exact


def compose_routed_moe_mixed_options(
    receipt: ComminglingReceipt, operators: Sequence[OperatorUse], b2_losses: LossTable, blob_bytes: BlobTable,
    *, granularity: str, wire_bytes: BlobTable, isolated_phase_ms: PhasePrices, max_strata: int = 4,
    max_extensions: int = 8_000_000, max_dominance_checks: int = 8_000_000,
    tier_config: TieredDPConfig | None = None, target_rungs: Sequence[int] | None = None, ordered_map=map,
    excluded_cells=frozenset(),
) -> ComposedBlockMenu:
    """Fold coupled projection profiles. Keep class identities until all class-dependent costs are known.

    ``ordered_map`` prices the captured tuples. The lanes stay serial: they share one search budget."""
    menu = _Menu(receipt, operators, b2_losses, "routed_class_additive_v1", isolated_phase_ms, excluded_cells)
    op = menu.op
    coverage.require(op.structure == "routed_moe", "requires a routed operator")
    tiered = granularity == "tiered_dp"
    coverage.require(tiered or tier_config is None and target_rungs is None, "tiered_dp fields require granularity tiered_dp")
    if tiered:
        tier_config = tier_config or TieredDPConfig()
        limit = len(tier_config.tier_rungs)
    else:
        limit = len(_strata([0] * len(expert_role_indices(op.role_order)), granularity, max_strata))
    by_phase = [receipt.timing_models.get((p, operators[0].operator, menu.source), ()) for p in menu.phases]
    lane_counts = defaultdict(set)
    for k in range(1, limit + 1):
        selected = [[m.lane for m in choices if m.admits_classes(k)] for choices in by_phase]
        coverage.require(all(len(lanes) <= 1 for lanes in selected), f"ambiguous routed models for K={k}")
        if all(selected):
            lane_counts[tuple(lanes[0] for lanes in selected)].add(k)
    admitted = defaultdict(set)
    price = partial(_routed_capture, menu, limit, blob_bytes, isolated_phase_ms)
    # Non-tiered folds keep measured tuples even if a model would discard them.
    exact = {} if tiered else _price_routed_captures(menu, price, ordered_map, admitted)
    coverage.require(lane_counts or exact, "no common routed domain")
    options = list(filter(None, exact.values()))
    extensions = len(options)
    coverage.require(extensions <= max_extensions, "search_limit: too many measured routed tuples")
    covered, assignments = False, {}
    for lanes, counts in sorted(lane_counts.items()):
        models = [next(m for m in choices if m.lane == lane) for choices, lane in zip(by_phase, lanes)]
        if tiered:
            found, extensions = _compose_routed_tiered_dp(
                menu, models, counts, admitted, blob_bytes, wire_bytes, tier_config, target_rungs, assignments,
                extensions, max_extensions)
            covered |= found
            continue
        result = _compose_routed_lane(menu, models, counts, admitted, blob_bytes, wire_bytes, granularity, max_strata,
                                      max_extensions - extensions, max_dominance_checks)
        if result is None:
            continue
        selected = [t for t in _complete(result, menu.excluded) if tuple(sorted(t.assignment)) not in exact]
        options.extend(BlockOption.from_fused(replace(t, provenance=menu.source), phases=menu.phases,
            loss_scale=menu.scale, ticks_per_ms=receipt.ticks_per_ms, operators=menu.uses,
            scratch_peak=menu.zero, activation_peak=menu.zero) for t in selected)
        extensions += result.attempted_extensions
        max_dominance_checks -= result.dominance_checks
    coverage.require(not tiered or covered, "tiered_dp: no scale class covers every tier rung")
    if assignments:
        exact = _price_routed_captures(menu, price, ordered_map, admitted, assignments)
        for key, qs in assignments.items():
            if key in exact:
                if exact[key] is not None:
                    options.append(exact[key])
            else:
                wire = sum(_routed_role_wire(m, blob_bytes, (m, f)) for m, f in key)
                options.append(menu.option(qs, wire))
    return ComposedBlockMenu(tuple(options), extensions, {m: frozenset(v) for m, v in admitted.items()})


def _compose_routed_tiered_dp(menu, models, counts, admitted, blob_bytes, wire_bytes, config, target_rungs, assignments,
                              extensions, max_extensions):
    """Keep the first assignment for each format key in DP order. Charge each target before the solve."""
    op = menu.op
    roles = expert_role_indices(op.role_order)
    histogram = models[0].routing_histogram
    # The receipt's routing histogram counts fit-split routes only (pact_campaign_receipt.fit_histogram).
    coverage.require(len(histogram) == len(roles) and sum(histogram) > 0
                     and all(m.routing_histogram == histogram for m in models),
                     "tiered_dp needs one fit routing histogram across phase models")
    gates, downs = (menu.censuses[0].domain(set.intersection(*(set(getattr(m, key)) for m in models)))
                    for key in ("covered_w13_rungs", "covered_w2_rungs"))
    classes = defaultdict(lambda: defaultdict(set))
    for q in gates & downs:
        classes[routed_scale_class(op.family, _scale(op.family, q))][rate_of(q)].add(q)
    covering = []
    for by_rate in classes.values():
        if all(r in by_rate for r in config.tier_rungs):
            coverage.require(all(len(by_rate[r]) == 1 for r in config.tier_rungs),
                             "tiered_dp: two candidates share a tier rung in one scale class")
            covering.append(tuple(next(iter(by_rate[r])) for r in config.tier_rungs))
    if not covering:
        return False, extensions
    tiers = {q for picks in covering for q in picks}
    header = sum(frame_bytes([expert_projection_name(r)]) for r in op.role_order)
    menu.verify_wire(tiers, header, blob_bytes, wire_bytes)
    for c in menu.censuses:
        c.check(tiers)
        for q in tiers:
            coverage.require(_formula(c, (q,) * len(menu.members)) == c.total(q), f"R{q}: resident formula differs from census")
    for picks in sorted(covering, key=_profile_key):
        formats = [op.format_for(q) for q in picks]
        b2, available = [], []
        for group in roles:
            row, allowed = [], []
            for fmt in formats:
                cells = [(menu.members[i], fmt) for i in group]
                for member, _ in cells:
                    admitted[member].add(fmt)
                allowed.append(menu.excluded.isdisjoint(cells))
                row.append(sum(menu.loss[cell] for cell in cells) / menu.scale if allowed[-1] else 0)
            b2.append(row)
            available.append(allowed)
        by_rate = dict(zip(config.tier_rungs, picks, strict=True))
        targets = default_target_rungs(config.tier_rungs, len(roles)) if target_rungs is None else target_rungs
        extensions += len(targets)
        coverage.require(extensions <= max_extensions, "search_limit: too many tiered routed targets")
        # An explicit empty menu reaches the solver, which refuses it; an empty default menu solves nothing.
        mask = None if all(map(all, available)) else available
        for result in solve_tiered_frontier(histogram, b2, targets or target_rungs, config, mask, skip_unreachable=True):
            if not result.passed_cold_guardrail or len(result.tier_counts) not in counts - {1}:
                continue
            qs = [None] * len(menu.members)
            for group, rate in zip(roles, result.expert_rungs, strict=True):
                for i in group:
                    qs[i] = by_rate[rate]
            assignments.setdefault(_routed_key(menu.members, qs, op.format_for), tuple(qs))
    return True, extensions


def _compose_routed_lane(menu, models, counts, admitted, blob_bytes, wire_bytes, granularity, max_strata, max_extensions, max_dominance_checks):
    receipt, op = menu.receipt, menu.op
    roles = expert_role_indices(op.role_order)
    gates, downs = (sorted(menu.censuses[0].domain(set.intersection(*(set(getattr(m, key)) for m in models))),
                           key=lambda q: _profile_key((q,)))
                   for key in ("covered_w13_rungs", "covered_w2_rungs"))
    anchors = set(gates) | set(downs)
    table_sets = [{q: c.tables((q,) * len(menu.members)) for q in anchors} for c in menu.censuses]
    if any(None in tables.values() for tables in table_sets):
        return None
    coverage.integer(max_extensions, where="max_extensions", minimum=0)
    coverage.require(len(gates) * len(downs) <= max_extensions, "search_limit: routed profile count exceeds max_extensions")
    header = sum(frame_bytes([expert_projection_name(r)]) for r in op.role_order)
    menu.verify_wire(anchors, header, blob_bytes, wire_bytes)
    classes = {q: routed_scale_class(op.family, _scale(op.family, q)) for q in anchors}
    profiles = tuple((g, d) for g, d in product(gates, downs) if classes[g] == classes[d])
    compatible = [sum(1 << j for j, (g, _) in enumerate(profiles) if classes[g] == key)
                  for key in set(classes.values())]
    coverage.require(profiles and counts, "no common routed domain")
    costs, wires = [], []
    for group in roles:
        losses, sizes = [], []
        for g,d in profiles:
            cells = [(menu.members[i], op.format_for(q)) for i,q in zip(group, (g,g,d))]
            for member, fmt in cells:
                admitted[member].add(fmt)
            losses.append(sum(menu.loss[cell] for cell in cells) if menu.excluded.isdisjoint(cells) else None)
            sizes.append(sum(_routed_role_wire(op.role_order[i], blob_bytes, cell) for i,cell in zip(group, cells)))
        costs.append(losses)
        wires.append(sizes)
    live = [[v for v in row if v is not None] for row in costs]
    if not all(live):
        return None
    strata = _strata([max(row)-min(row) for row in live], granularity, max_strata)
    unit_bytes = []
    varying_tables = False
    for c, by_rate in zip(menu.censuses, table_sets, strict=True):
        c.check(anchors)
        for q in anchors:
            coverage.require(_formula(c, (q,) * len(menu.members)) == c.total(q), f"R{q}: resident formula differs from census")
        varying_tables |= len(set(by_rate.values())) > 1
        # One common table is a constant offset for partial vectors. The full vector uses its real tables.
        unit_bytes.append([_routed_formula(c.op, (pair,), receipt.scope.tensor_parallel, by_rate[pair[0]][:1])
                           for pair in profiles])
    members = {}
    moduli = tuple(2 * sum(m.routing_histogram) for m in models)
    for s, experts in enumerate(strata):
        key = str(s)
        choices = members[key] = []
        for j,(g,d) in enumerate(profiles):
            if any(costs[e][j] is None for e in experts):
                continue
            resident = list(menu.zero)
            for c, prices in zip(menu.censuses, unit_bytes):
                resident[c.op.rank] = len(experts) * prices[j]
            delta = tuple(sum(m.routing_histogram[e] for e in experts) *
                          (m.w13_deltas[rate_of(g)].delta_ticks + m.w2_deltas[rate_of(d)].delta_ticks) for m in models)
            mask = 1 << j
            # Round only after the fold. Equal residues preserve ties under round-to-even.
            continuation = (mask, tuple(n % mod for n,mod in zip(delta, moduli)))
            choices.append(RoleAlternative(key, str(j), rate_of(g), sum(costs[e][j] for e in experts),
                sum(wires[e][j] for e in experts), tuple(resident), delta, continuation, mask,
                tuple(sorted((menu.members[i], op.format_for(q)) for e in experts for i,q in zip(roles[e], (g,g,d))))))

        if not choices:
            return None

    def join(prefix, current, remaining):
        prior, residues, history = prefix or (0, (0,)*len(models), ())
        mask = prior | current[0]
        if mask.bit_count() > max(counts) or all(mask & ~allowed for allowed in compatible):
            return None
        return mask, tuple((a+b) % mod for a,b,mod in zip(residues,current[1],moduli)), (
            history + (current[0],) if varying_tables else ())

    lookup = {op.format_for(q): q for pair in profiles for q in pair}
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
                ticks = {p: c.receipt.whole_tuple_ticks(p, ((key, c.use.module),)) for p in c.receipt.scope.phases}
                for p, t in ticks.items():
                    c.verify_time(times, p, key, t, "measured whole-tuple")
                coverage.require(result.setdefault(qs, ticks) == ticks,
                                 "whole-tuple timing differs across captures or ranks")
    return result


def _compose_group(spec, receipt, losses, wire, blobs, times, measured, sharing, ordered_map, excluded_cells, uses):
    """The menu of one format scope. ``sharing`` arrives by value: a pool thread does not inherit the builder's context."""
    with RoleAlternative.sharing_scope(sharing):
        if isinstance(spec, RateBracketSpec):
            return compose_rate_bracket_options(receipt, uses, losses, wire, times, excluded_cells=excluded_cells)
        coverage.require(blobs is not None, "missing role blob bytes")
        if isinstance(spec, DenseMixedSpec):
            ticks = None
            if measured is not None:
                censuses = [UniformCensuses(receipt, u) for u in uses]
                tuples = [qs for qs in censuses[0].exact if tuple(map(rate_of, qs)) in measured]
                coverage.require({tuple(map(rate_of, qs)) for qs in tuples} == set(measured), "missing measured tuple census")
                ticks = _measured_ticks(censuses, tuples, times)
            return compose_dense_mixed_options(receipt, uses, losses, blobs, wire_bytes=wire, role_names=spec.role_names,
                member_wire_roles=spec.member_wire_roles, measured_ticks=ticks, isolated_phase_ms=times, excluded_cells=excluded_cells,
                max_extensions=spec.max_extensions, max_dominance_checks=spec.max_dominance_checks, ordered_map=ordered_map)
        tiered = dict(tier_config=spec.tier_config(), target_rungs=spec.target_rungs) if spec.granularity == "tiered_dp" else {}
        return compose_routed_moe_mixed_options(receipt, uses, losses, blobs, wire_bytes=wire, isolated_phase_ms=times,
            granularity=spec.granularity, max_strata=spec.max_strata, max_extensions=spec.max_extensions,
            max_dominance_checks=spec.max_dominance_checks, ordered_map=ordered_map, excluded_cells=excluded_cells, **tiered)


def compose_spec_menus(spec: MixedSpec, receipt: ComminglingReceipt, module: str, members: Sequence[str],
                       alias: str, losses: LossTable, wire: BlobTable, blobs: BlobTable | None,
                       times: PhasePrices, *, ordered_map=map, excluded_cells=frozenset()) -> tuple[ComposedBlockMenu, ...]:
    """Find the spec's reference operators on every participating rank before composing any prices.

    ``ordered_map`` runs the format scopes. With one scope it runs the options in that scope, so maps never nest."""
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
              and role_permutation(members, op.role_order, op.structure, module=module) == identity
              and op.reference_rungs == anchor_rungs):
            measured_refs[(op.family, op.activation_contract)].setdefault(op.rank, OperatorUse(key, module, tuple(members)))
    if isinstance(spec, RoutedMixedSpec):
        modeled = {(family, activation) for family, _, activation in groups}
        for key, op in receipt.scope.operators.items():
            if (module in op.modules and op.alias == alias and op.structure == "routed_moe"
                    and len(set(op.coordinates)) > 1 and op.role_order == tuple(members)
                    and (op.family, op.activation_contract) not in modeled):
                measured_refs[op.family, op.activation_contract].setdefault(op.rank, OperatorUse(key, module, tuple(members)))
    if measured_refs:
        for by_rank in measured_refs.values():
            groups[receipt.scope.operators[next(iter(by_rank.values())).operator].format_scope].extend(by_rank.values())
    coverage.require(groups, f"{module}: no reference operator for mixed spec")
    for uses in groups.values():
        uses.sort(key=lambda u: receipt.scope.operators[u.operator].rank)
    outer, inner = (map, ordered_map) if len(groups) == 1 else (ordered_map, map)
    compose = partial(_compose_group, spec, receipt, losses, wire, blobs, times, measured, _sharing_mode(False), inner, excluded_cells)
    return tuple(checked_map(outer, compose, groups.items()))
