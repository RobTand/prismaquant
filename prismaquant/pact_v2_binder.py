"""Bind measured physical schedules to PACT v2. All published points are proposals."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from functools import lru_cache, partial
from itertools import chain, islice, product
from math import ceil, lcm, prod
from pathlib import Path
from threading import Lock

from . import utq_spec, exl3_lane, exl3_spec
from .utq_lane import trellis_lane
from .commingling_receipt import (
    ComminglingReceipt, LaunchPair, rate_of, check as receipt_check, exact_receipt_json, load_commingling_penalties, role_names_match, verify_coverage,
)
from .contract_checks import Contract, strict_json_loads
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex, canonical_json

from .pact_v2_block import BlockOption, OperatorUse, _check_fused_timing, coverage
from .pact_exact_v2 import (
    Assignment, BalancedSelectionPolicy, Caps, CoverageError, EdgeFactor, Limits, Number, PactV2Problem, PlacementRule, PricedBlockOption,
    FrontierPoint, PricedExecutionPlan, RankBytes, SolveResult, check_counters, exact_column, price_assignment,
    select_balanced_workload_point, select_latency_aware_frontier_point, solve_pact_v2, solve_pact_v2_batch,
    validate_problem,
)
from .activation_operators import (
    candidate_activation, candidate_scale_group_k, resolve_activation_contract, validate_pact_rate, validate_routed_formats,
)

SCHEMA = "prismaquant.pact_frontier.v2"
_PROVENANCE = ("solver_backend", "solver_binary_sha256", "replay_backend", "independent_python_verified")
# Which engine binary ran and how much work it did are provenance. A faster engine may change both (Rob, 2026-12-15).
_ENGINE_RECORD = ("solver_binary_sha256", "counters")
_search = Contract(ValueError, "frontier is not a complete search of its inputs: ")


@dataclass(frozen=True)
class PinnedFile:
    """A file and its SHA-256. A None digest reads the file without hashing it; documents then record None."""
    path: Path
    sha256: str | None

    def read_json(self, raw=None):
        if raw is None:
            raw = Path(self.path).read_bytes()
        if self.sha256 is not None and bytes_sha256hex(raw) != self.sha256:
            raise ValueError(f"SHA-256 mismatch for {self.path}")
        return exact_receipt_json(raw)


@dataclass(frozen=True)
class WorkloadSpec:
    unit: str
    denominator: int
    phases: tuple[tuple[int, int], ...]
    decode_only: bool = False

    def __post_init__(self):
        if type(self.decode_only) is not bool:
            raise ValueError("workload decode_only must be a boolean")
        if self.unit not in ("request", "step", "token") or type(self.denominator) is not int or self.denominator <= 0:
            raise ValueError("workload requires a unit and a positive integer denominator")
        if not isinstance(self.phases, (tuple, list)) or any(
            not isinstance(row, (tuple, list)) or len(row) != 2
            or not isinstance(row[0], int) or isinstance(row[0], bool) or row[0] <= 0
            or type(row[1]) is not int or row[1] < 0 for row in self.phases
        ):
            raise ValueError("workload phases require [positive M, nonnegative count]")
        phases = tuple(map(tuple, self.phases))
        if len(dict(phases)) != len(phases) or not any(count for _, count in phases):
            raise ValueError("workload requires unique M values and a positive count")
        object.__setattr__(self, "phases", phases)

    @property
    def active(self):
        return tuple((m, Fraction(count, self.denominator)) for m, count in self.phases if count)


def load_workload_spec(path, *, expected_sha256) -> WorkloadSpec:
    check = Contract()
    raw = check.mapping(PinnedFile(path, expected_sha256).read_json(), where="workload")
    check.exact_mapping(raw, keys={"unit", "denominator", "phases"} | (raw.keys() & {"decode_only"}), where="workload")
    return WorkloadSpec(**raw)


def decode_workload(m=1) -> WorkloadSpec:
    return WorkloadSpec("step", 1, ((m, 1),), decode_only=True)


def prefill_workload(m) -> WorkloadSpec:
    return WorkloadSpec("step", 1, ((m, 1),))


def balanced_workload_spec(decode_m: int, prefill_m: int, *, decode_weight: int = 1,
                           prefill_weight: int = 1, unit: str = "request") -> WorkloadSpec:
    if any(type(n) is not int or n <= 0 for n in (decode_m, prefill_m, decode_weight, prefill_weight)):
        raise ValueError("balanced workload requires positive integer phase sizes and weights")
    return WorkloadSpec(unit, decode_weight + prefill_weight, ((decode_m, decode_weight), (prefill_m, prefill_weight)))


@dataclass(frozen=True)
class TraceEdge:
    edge_id: str
    left: int | str
    right: int | str
    multiplicity: int = 1


@dataclass(frozen=True)
class PhysicalSchedule:
    """The original block menus and trace, independent of which receipt rows exist."""
    scope_digest: str
    byte_scope: str
    blocks: tuple[tuple[BlockOption, ...], ...]
    edges: Mapping[str, tuple[TraceEdge, ...]]
    fixed_wire: int
    fixed_resident: RankBytes
    placement: PlacementRule
    fixed_families: tuple[str, ...] = ()
    fixed_launches: Mapping[str, Mapping[str, LaunchPair]] = field(default_factory=dict)
    tuple_extensions: int = 0
    fixed_owners: tuple[tuple[str, str], ...] | None = None
    embedding: Mapping | None = None
    decode_always_a16: bool = False

    @classmethod
    def read(cls, source: PinnedFile, *, raw=None):
        data = source.read_json(raw)
        if not isinstance(data, Mapping):
            raise ValueError("physical schedule must be a JSON object")

        extra = {}
        if "decode_always_a16" in data:
            coverage.require(type(data["decode_always_a16"]) is bool, "decode_always_a16 must be a bool")
        if data.get("fixed_owners") is not None:
            raw_owners = data["fixed_owners"]
            coverage.require(
                isinstance(raw_owners, list)
                and all(isinstance(item, list) and len(item) == 2 and all(type(x) is str and x for x in item) for item in raw_owners),
                "fixed_owners must be a list of [operator, module] pairs",
            )
            extra["fixed_owners"] = tuple((k, m) for k, m in raw_owners)
        return cls(**(data | extra | {
            "blocks": tuple(tuple(map(BlockOption.from_json, menu)) for menu in data["blocks"]),
            "edges": {p: tuple(TraceEdge(**edge) for edge in edges) for p, edges in data["edges"].items()},
            "placement": PlacementRule(**{k: tuple(v) if isinstance(v, list) else v for k, v in data["placement"].items()}),
        }))


@dataclass(frozen=True)
class WorkloadCaps:
    wire: int | None
    resident: RankBytes | None
    placement: RankBytes | None
    latency_ms: Number | None
    max_loss_rel: Number | None = None


def _bind_resource_caps(plan, caps, cap_ticks):
    # Upper bounds from the priced plan keep null caps nonbinding in the solver.
    wire = caps.wire
    if wire is None:
        wire = plan.fixed_wire + sum(max(o.wire for o in menu) for menu in plan.blocks)
        wire += sum(n for n, _ in plan.first_use.values())
    if caps.latency_ms is None:
        edges = sum(max(e.ticks.values(), default=0) * e.multiplicity * plan.phase_weights[e.phase]
                    for e in plan.edges)
        blocks = sum(max(o.block_ticks[p] for o in menu) * weight
                     for menu in plan.blocks for p, weight in enumerate(plan.phase_weights))
        checkpoints = max(sum(t * w for t, w in zip(row, plan.phase_weights))
                          for row in plan.checkpoint_ticks.values())
        cap_ticks = ceil(edges + blocks + checkpoints)
    return Caps(wire, None if caps.resident is None else tuple(caps.resident),
                None if caps.placement is None else tuple(caps.placement), cap_ticks)


def _active_labels(receipt, workload, objective):
    decode = True if workload.decode_only else {"decode_ms": True, "prefill_ms": False}.get(objective)
    labels = []
    for m, _ in workload.active:
        matches = [name for name, phase in receipt.scope.phases.items() if phase.M == m
                   and (decode is None or phase.single_token_decode == decode)]
        coverage.require(len(matches) == 1, f"M={m} requires exactly one attested phase, found {matches}")
        labels.extend(matches)
    return tuple(labels)


def _parse_tessera_rung(fmt, structure):
    from .tessera_formats import parse_tessera_format_name

    return parse_tessera_format_name(fmt, structure=structure)


@lru_cache(maxsize=4096)
def _bound_format_rate(fmt, structure):
    try:
        if (lane := trellis_lane(fmt)) is not None:
            family, _, rate = lane.format_lane(fmt)
            return family, rate
        parsed = _parse_tessera_rung(fmt, structure)
        if parsed is not None:
            validate_pact_rate(parsed[0].name, parsed[1])
            return parsed[0].name, parsed[1]
    except ValueError as exc:
        raise CoverageError(f"{fmt}: {exc}") from exc


EXL3_BYTE_SCOPE = "exl3_safetensors_v1_payload_bytes"
EXL3_COMPAT_STRICT = exl3_spec.COMPAT_STRICT


unit_allows_half_bits = partial(exl3_spec.unit_allows_half_bits, require=coverage.require)


def extended_assignment_rate(fmt, compat_profile, tokens):
    coverage.require(compat_profile == exl3_spec.COMPAT_EXTENDED, f"{fmt} requires the extended profile")
    r = exl3_lane.parse_extended_format_name(fmt)
    required = exl3_spec.extended_leaf_tokens(exl3_spec.EXTENDED_FORMAT, r.k, r.mask)
    coverage.require(required <= tokens, f"{fmt} requires {sorted(required)}")
    return r


def exl3_schedule_policy(spec):
    profile = spec.get("compat_profile", EXL3_COMPAT_STRICT)
    tokens = spec.get("must_understand", [])
    limit = spec.get("max_buckets_per_layer")
    coverage.require(type(tokens) is list, "EXL3 must_understand must be a list")
    mixed_ok, _ = exl3_spec.resolve_cohort_capabilities(profile, tokens)
    exl3_spec.validate_bucket_limit(profile, limit)
    return profile, tokens, limit, mixed_ok


def pqx_cohorts(units, gated, *, compat_profile=EXL3_COMPAT_STRICT, must_understand=(), fused=()):
    """One menu for each dense unit or group of projections that must share a format: one codec family and rate.

    A ``fused`` group of dense units (stacked QKV or gate/up) is one block whose options are whole member tuples."""
    coverage.require(isinstance(units, Mapping) and units and type(gated) is bool, "invalid EXL3 units or gating")
    mixed_ok, split_ok = exl3_spec.resolve_cohort_capabilities(compat_profile, must_understand)
    per_expert_ok = mixed_ok or ("native_fp8_fp4" in frozenset(must_understand))
    stacked = {m: tuple(members) for members in fused for m in members}
    coverage.require(len(stacked) == sum(map(len, fused)) and all(len(g) > 1 for g in fused)
                     and all(units.get(m, {}).get("structure") == "dense" for m in stacked), "invalid fused EXL3 group")
    groups, roles = defaultdict(list), {}
    for name, unit in units.items():
        coverage.require(isinstance(name, str) and isinstance(unit, Mapping) and "structure" in unit,
                         f"{name}: missing EXL3 structure")
        structure = unit["structure"]
        coverage.require(type(structure) is str and structure in ("dense", "routed_moe"), f"{name}: invalid EXL3 structure")
        group = stacked.get(name, name)
        try:
            role = exl3_spec.resolve_moe_expert_role(name, unit)
        except ValueError as exc:
            raise CoverageError(str(exc)) from exc
        if role is not None:
            roles[name] = layer, expert, projection = role
            proj_key = "up" if gated and not split_ok and projection == "gate" else projection
            group = (layer, expert, proj_key) if per_expert_ok else (layer, proj_key)
        groups[group].append(name)
    coverage.require(len(set(roles.values())) == len(roles), "duplicate EXL3 expert projection")
    for members in fused:  # A fused group keeps its declared physical order, whatever the unit order.
        groups[tuple(members)] = list(members)
    return groups.values(), roles


def _utq_shard_bytes(in_features, out_features, *, rate, has_bias, name):
    try:
        return utq_spec.utq_linear_bytes(in_features, out_features, rate, has_bias=has_bias)
    except utq_spec.UtqUnalignedShard as exc:
        raise CoverageError(f"{name}: {exc}") from exc


def _leaf_price(fmt, unit, name, compat_profile, tokens):
    """The rate (None for a native leaf) and shard byte function of a format. Each codec family owns one branch."""
    bias = unit.get("has_bias", False)
    if fmt in exl3_spec.NATIVE_LEAF_FORMATS:
        coverage.require(compat_profile == exl3_spec.COMPAT_EXTENDED, f"{fmt} requires the extended profile")
        return None, partial(exl3_spec.native_linear_bytes, fmt, has_bias=bias)
    family, q256 = _bound_format_rate(fmt, unit["structure"])
    half = unit_allows_half_bits(unit, name)
    if family == utq_spec.FAMILY:
        coverage.require(compat_profile == exl3_spec.COMPAT_EXTENDED, f"{fmt} requires the extended profile")
        rate = utq_spec.parse_utq_format_name(fmt)
        coverage.require(half or type(rate) is int, f"{name}: fractional UTQ1 rate disabled")
        return rate, partial(_utq_shard_bytes, rate=rate, has_bias=bias, name=name)
    if family == exl3_lane.EXTENDED_FAMILY:
        r = extended_assignment_rate(fmt, compat_profile, tokens)
        coverage.require(half or not r.mask, f"{name}: fractional EXL3 rate disabled")
        rate, words = r.k, r.words
    else:
        rate = exl3_spec.validate_exl3_rate(exl3_spec.q256_to_rate(q256), allow_half_bits=half)
        words = int(exl3_spec.TILE * rate)
    return rate, partial(exl3_spec.trellis_linear_bytes, tile_words=words, has_bias=bias)


PQX_RUNTIME = "vllm-pqx"


def _vllm_pqx_layout(layout, fmt, unit, name, routed, slab, i, o):
    """Resident bytes of one shard on the pinned vllm-pqx runtime, from its contract (principle 14).

    UTQ1 leaves use the contract's leaf formula with the actual bias item size. A routed expert of a layer with an
    UTQ1 expert (``slab``) holds each plane in a 256 B slab slot, legacy planes included. A routed expert stores no
    marker (the MoE loader validates and drops both marker kinds). A linear legacy leaf adds the live 4 B mul1 marker
    and the actual bias item size."""
    from dataclasses import replace
    from . import pqx_runtime

    bias = pqx_runtime.bias_itemsize(unit)
    if utq_spec.is_utq_format_name(fmt):
        k2 = utq_spec.k2_of(utq_spec.parse_utq_format_name(fmt))
        rc = pqx_runtime.contract()
        wire = rc.utq1_leaf_bytes(i, o, k2, bias_itemsize=bias, wire=True)
        if routed:
            coverage.require(not bias, f"{name}: a routed UTQ1 expert has no bias")
            resident = sum(map(rc.aligned_slab_slot, (i * o * k2 // 16, 2 * i, 2 * o)))
        else:
            resident = pqx_runtime.utq_leaf_resident(i, o, k2, bias)
        return replace(layout, resident_bytes=resident, disk_bytes=wire)
    if trellis_lane(fmt) is not None and routed:
        planes = (layout.trellis_bytes, layout.suh_bytes, layout.svh_bytes)
        rc = pqx_runtime.contract()
        return replace(layout, resident_bytes=sum(map(rc.aligned_slab_slot, planes)) if slab else sum(planes))
    if trellis_lane(fmt) is not None:
        bias_delta = (bias - 2) * layout.out_pad if bias else 0
        return replace(layout, resident_bytes=layout.resident_bytes + pqx_runtime.legacy_leaf_marker_bytes() + bias_delta,
                       disk_bytes=layout.disk_bytes + bias_delta)
    if bias:
        bias_delta = (bias - 2) * o
        return replace(layout, bias_bytes=bias * o,
                       resident_bytes=layout.resident_bytes + bias_delta,
                       disk_bytes=layout.disk_bytes + bias_delta)
    return layout


def _legacy_rescale(assignment, roles, fused, runtime, layouts):
    """``8*K_pad + 4`` per linear module that runs a legacy leaf on the fused or ext path, on its owner ranks. A routed
    expert is no linear module: the MoE slab holds no rescale buffer."""
    from . import pqx_runtime

    if runtime != PQX_RUNTIME:
        return {}
    modules = [tuple(g) for g in fused if set(g) <= assignment.keys()]
    grouped = {m for g in modules for m in g}
    modules += [(n,) for n in assignment if n not in grouped and n not in roles]
    extra = defaultdict(int)
    for module in modules:
        legacy = [m for m in module if exl3_lane.is_exl3_format_name(assignment[m])]
        if legacy and (len(module) > 1 or any(assignment[m].startswith("EXL3_EXT_") for m in legacy)):
            k_pad, ranks = layouts[legacy[0]]
            for r in ranks:
                extra[r] += pqx_runtime.legacy_rescale_bytes(k_pad)
    return extra


def _check_native_tp_alignment(fmt, axis, i_l, o_l, name):
    """P1-15: enforce exact runtime TP shard alignment for native 4/8-bit formats."""
    if fmt == "FP8_E4M3_BLOCK":
        width = i_l if axis == "row" else o_l
        coverage.require(width % exl3_spec.PAD_TO == 0,
                         f"{name}: FP8_E4M3_BLOCK {axis} TP shard width {width} must be divisible by {exl3_spec.PAD_TO}")
    elif fmt == "NVFP4" and axis == "row":
        coverage.require(i_l % 16 == 0, f"{name}: NVFP4 row TP shard width {i_l} must be divisible by 16")
    elif fmt in ("MXFP4", "MXFP8_E4M3") and axis == "row":
        coverage.require(i_l % 32 == 0, f"{name}: {fmt} row TP shard width {i_l} must be divisible by 32")


def _classify_moe_expert_bucket(role_formats, role_shapes, gated):
    """Classify one complete routed expert into Bucket A (trellis), Bucket B (NativeFpMoePlan), or Bucket C (general)."""
    expected_roles = ("gate", "up", "down") if gated else ("up", "down")
    if set(role_formats) != set(expected_roles):
        # Ungated checkpoints may label the single up/gate role as "gate" or "up".
        if not gated and len(role_formats) == 2 and "down" in role_formats:
            pass
        else:
            return None
    fmts = tuple(role_formats.values())
    if all(trellis_lane(f) is not None for f in fmts):
        return "A"
    if len(set(fmts)) == 1 and fmts[0] in exl3_spec.NATIVE_LEAF_FORMATS:
        fmt = fmts[0]
        if gated and fmt == "FP8_E4M3_BLOCK":
            # P0-1: gated block-FP8 with local intermediate % 128 != 0 routes to Bucket C.
            inter_local = role_shapes["gate"][1]
            if inter_local % exl3_spec.PAD_TO != 0:
                return "C"
        return "B"
    return "C"


def pqx_moe_cohort_overhead(assignment, units, roles, gated, degree, *, runtime=None,
                            include_layer_fixed=True, global_experts_by_layer=None):
    """Exact per-rank MoE execution-plan resident overhead for Bucket A (UTQ1) + Bucket B (NativeFpMoePlan) + Bucket C (0 B).

    Returns ``(marginal_by_rank, fixed_by_rank, layer_buckets)`` where:
    - ``marginal_by_rank[r]`` sums exact per-expert entries:
        Bucket A: ``48 * roles_n + 4`` per local UTQ1 expert;
        Bucket B: ``128`` per local native/BF16 expert (minus ``4`` for gated NVFP4 shared gate_up global scale);
        Bucket C: ``0`` bytes.
    - ``fixed_by_rank[r]`` sums per-layer fixed metadata (when ``include_layer_fixed=True``):
        Bucket A (when E_A > 0): ``8 * E_global`` (+ ``SLAB_ALIGNMENT`` under ``runtime="vllm-pqx"``);
        Bucket B (when E_B > 0): ``4 * E_global``.
    - ``layer_buckets`` maps ``(layer, rank)`` -> ``{"A": count, "B": count, "C": count}``.
    """
    roles_n = 3 if gated else 2
    by_expert = defaultdict(dict)
    shapes_by_expert = defaultdict(dict)
    owners_by_expert = {}
    all_experts_by_layer = defaultdict(set)
    for name, (layer, expert, proj) in roles.items():
        all_experts_by_layer[layer].add(expert)
        if name not in assignment:
            continue
        unit = units[name]
        owners = exl3_spec.exl3_owner_ranks(unit, degree, name, require=_exl3_require) or tuple(range(degree))
        n_ranks = len(owners)
        axis = unit.get("tp_axis", "replicated")
        i_l = unit["in_features"] // n_ranks if (n_ranks > 1 and axis == "row") else unit["in_features"]
        o_l = unit["out_features"] // n_ranks if (n_ranks > 1 and axis == "column") else unit["out_features"]
        by_expert[layer, expert][proj] = assignment[name]
        shapes_by_expert[layer, expert][proj] = (i_l, o_l)
        owners_by_expert[layer, expert] = owners

    marginal = [0] * degree
    fixed = [0] * degree
    layer_buckets = defaultdict(lambda: {"A": 0, "B": 0, "C": 0})
    for (layer, expert), r_fmts in by_expert.items():
        bucket = _classify_moe_expert_bucket(r_fmts, shapes_by_expert[layer, expert], gated)
        if bucket is None:
            continue
        owners = owners_by_expert[layer, expert]
        for r in owners:
            layer_buckets[layer, r][bucket] += 1
            if bucket == "A":
                marginal[r] += 48 * roles_n + 4
            elif bucket == "B":
                marginal[r] += 128
                if gated and next(iter(r_fmts.values())) == "NVFP4":
                    # Compiled gated NVFP4 experts share one 4-byte gate_up global scale (freeing w3's 4 B).
                    marginal[r] -= 4

    if include_layer_fixed:
        slab_slack = 0
        if runtime == PQX_RUNTIME:
            from . import pqx_runtime
            slab_slack = pqx_runtime.contract().SLAB_ALIGNMENT
        for (layer, r), counts in layer_buckets.items():
            global_e = (global_experts_by_layer[layer] if global_experts_by_layer and layer in global_experts_by_layer
                        else len(all_experts_by_layer[layer]))
            if counts["A"] > 0:
                fixed[r] += 8 * global_e + slab_slack
            if counts["B"] > 0:
                fixed[r] += 4 * global_e
    return tuple(marginal), tuple(fixed), dict(layer_buckets)


def validate_pqx_assignment(assignment, units, roles, gated, degree, *, compat_profile=EXL3_COMPAT_STRICT,
                            must_understand=(), max_buckets_per_layer=None, runtime=None, fused=(),
                            include_moe_tables=False):
    """Wire and per-rank resident bytes of one assignment. ``runtime="vllm-pqx"`` prices residency from the pinned
    vllm-pqx contract, including the legacy rescale buffers of each linear module in ``fused`` or alone.

    When ``include_moe_tables=True``, adds exact per-rank Bucket A (UTQ1) and Bucket B (NativeFpMoePlan) resident
    table/map overhead (reconciling to 0 B against ``vllm_pqx.ops.resident_tensors``)."""
    coverage.require(runtime in (None, PQX_RUNTIME), f"unknown PQX runtime {runtime!r}")
    exl3_spec.resolve_cohort_capabilities(compat_profile, must_understand)
    tokens = frozenset(must_understand)
    coverage.require(type(degree) is int and degree > 0, "invalid EXL3 degree")
    wire, resident = 0, [0] * degree
    projections, stacks, utq, routed_native, k_pads = {}, {}, {}, {}, {}
    slab_layers = {roles[n][0] for n, f in assignment.items() if n in roles and utq_spec.is_utq_format_name(f)}
    for name, fmt in assignment.items():
        unit = units[name]
        coverage.require(trellis_lane(fmt) is not None or fmt in exl3_spec.NATIVE_LEAF_FORMATS,
                         f"{name}: expected an EXL3, UTQ1, native or BF16 format")
        rate, price = _leaf_price(fmt, unit, name, compat_profile, tokens)
        if name in roles and rate is None:
            coverage.require(fmt in exl3_spec.NATIVE_LEAF_FORMATS, f"{name}: unsupported routed expert format {fmt!r}")
            # P1-15: runtime PqxMixedMoEMethod refuses expert bias.
            coverage.require(not unit.get("has_bias", False) and not unit.get("bias_bytes", 0),
                             f"{name}: routed native/BF16 expert does not support bias")
            if fmt != "BF16":
                coverage.require("native_fp8_fp4" in tokens,
                                 f"{name}: routed native expert {fmt} requires must_understand token 'native_fp8_fp4'")
        # A unit without owners keeps every rank. One owner holds a whole stage unit; several split or replicate it.
        owners = exl3_spec.exl3_owner_ranks(unit, degree, name, require=_exl3_require)
        if name in roles:
            if rate is None:
                routed_native[roles[name]] = fmt
            elif utq_spec.is_utq_format_name(fmt):
                utq[roles[name]] = rate
            else:
                projections[roles[name]] = rate
            coverage.require(stacks.setdefault(roles[name][0], owners) == owners, f"{name}: split EXL3 stage cohort")
        i, o = unit["in_features"], unit["out_features"]
        axis = unit.get("tp_axis", "replicated")
        coverage.require(axis in ("row", "column", "replicated"), f"{name}: invalid EXL3 geometry")
        coverage.require(owners is None or len(owners) > 1 or axis == "replicated", f"{name}: a single-owner unit must be replicated")
        ranks = owners or range(degree)
        layout = price(i, o)
        slab = name in roles and roles[name][0] in slab_layers and trellis_lane(fmt) is not None
        if runtime == PQX_RUNTIME:
            layout = _vllm_pqx_layout(layout, fmt, unit, name, name in roles, slab, i, o)
        elif unit.get("has_bias", False) and "bias_dtype" in unit:
            coverage.require(unit["bias_dtype"] in ("FP16", "BF16"),
                             f"{name}: bias_dtype {unit['bias_dtype']!r} requires runtime={PQX_RUNTIME!r}")
        wire += layout.disk_bytes
        i_l, o_l = i, o
        if (n := len(ranks)) > 1 and axis != "replicated":
            coverage.require((i if axis == "row" else o) % n == 0, f"{name}: uneven EXL3 partition")
            i_l, o_l = i // n if axis == "row" else i, o // n if axis == "column" else o
            if fmt in exl3_spec.NATIVE_LEAF_FORMATS:
                _check_native_tp_alignment(fmt, axis, i_l, o_l, name)
            layout = price(i_l, o_l)
            if runtime == PQX_RUNTIME:
                layout = _vllm_pqx_layout(layout, fmt, unit, name, name in roles, slab, i_l, o_l)
        k_pads[name] = layout.in_pad, tuple(ranks)
        for r in ranks:
            resident[r] += layout.resident_bytes
    for r, extra in _legacy_rescale(assignment, roles, fused, runtime, k_pads).items():
        resident[r] += extra
    exl3_spec.validate_moe_projection_cohorts(projections, gated=gated, compat_profile=compat_profile,
                                             must_understand=must_understand, max_buckets_per_layer=max_buckets_per_layer)
    # P1-16: per_expert_mixed_k and split_gate_up_k apply strictly to trellis rates (matching utq_spec & vllm_pqx/spec.py).
    if utq:
        needed, _, _ = exl3_spec.moe_cohort_tokens(projections | utq, gated)
        coverage.require(set(needed) <= tokens, f"routed UTQ1 cohorts require {sorted(needed)}")
    # P1-15: enforce max_buckets_per_layer across ALL routed cohorts (trellis + native + BF16), not just legacy.
    if max_buckets_per_layer is not None and (utq or routed_native):
        all_routed = projections | utq | routed_native
        _, all_experts, _ = exl3_spec.moe_cohort_tokens(all_routed, gated)
        fields = ("gate", "up", "down") if gated else ("up", "down")
        layer_sigs = defaultdict(set)
        for (layer, _), row in all_experts.items():
            layer_sigs[layer].add(tuple(row.get(p) for p in fields))
            coverage.require(len(layer_sigs[layer]) <= max_buckets_per_layer,
                             f"{layer}: routed cohorts exceed max_buckets_per_layer={max_buckets_per_layer}")
    if include_moe_tables and roles:
        marginal, fixed, _ = pqx_moe_cohort_overhead(assignment, units, roles, gated, degree, runtime=runtime,
                                                     include_layer_fixed=True)
        for r in range(degree):
            resident[r] += marginal[r] + fixed[r]
    return wire, tuple(resident)


def _exl3_require(ok, where):
    coverage.require(ok, f"invalid EXL3 {where}")


def utq1_moe_plan_tables(units, roles, gated, degree, runtime=None):
    """``first_use`` identities of each routed layer: the ``Utq1MoePlan`` device tables on each owning rank.

    They are charged once, and only when an option of that layer selects an UTQ1 expert. Their kind is not
    ``family``, so no checkpoint price depends on them. On the pinned vllm-pqx runtime the tables come from its
    contract, plus one slab's base slack; a layer whose largest possible expert slots exceed one shared slab would
    need whole-layer pricing and is refused."""
    experts = defaultdict(dict)
    for name, (layer, expert, _) in roles.items():
        owners = exl3_spec.exl3_owner_ranks(units[name], degree, name, require=_exl3_require) or tuple(range(degree))
        experts[layer].setdefault(expert, set()).update(owners)
    tables, roles_n = {}, 3 if gated else 2
    for layer, owners in experts.items():
        local = [sum(r in ranks for ranks in owners.values()) for r in range(degree)]
        if runtime == PQX_RUNTIME:
            from . import pqx_runtime
            rc = pqx_runtime.contract()
            names = [n for n, role in roles.items() if role[0] == layer]
            largest = sum(rc.aligned_slab_slot(units[n]["in_features"] * units[n]["out_features"]) + rc.aligned_slab_slot(
                2 * units[n]["in_features"]) + rc.aligned_slab_slot(2 * units[n]["out_features"]) for n in names)
            coverage.require(largest <= rc.SHARED_SLAB_BYTES,
                             f"{layer}: UTQ1 expert slots can exceed one shared slab; price the layer as one block")
            price = lambda n: pqx_runtime.moe_table_bytes(n, roles_n, len(owners)) + (rc.SLAB_ALIGNMENT if n else 0)
        else:
            price = lambda n: utq_spec.moe_plan_table_bytes(n, roles_n, len(owners))
        tables[layer] = {("table", r, f"utq1_moe_plan:{layer}"): (0, tuple(price(n) if q == r else 0 for q in range(degree)))
                         for r, n in enumerate(local) if n}
    return tables


exl3_fixed_bytes = partial(exl3_spec.exl3_fixed_bytes, require=_exl3_require)


class _Inventory:
    def __init__(self, receipt):
        self.zero = (0,) * receipt.scope.tensor_parallel
        self.embedding = None
        self.censuses = {}
        self.private = defaultdict(int)
        self.shared = defaultdict(set)
        self.prices = {}
        for row in receipt.resident_inventory:
            owners = {(o.operator, o.module) for o in row.owners}
            if len(owners) == 1:
                self.private[owners.pop()] += row.byte_count
            else:
                key = ("backing", row.rank, row.backing)
                self.prices[key] = (0, tuple(row.byte_count if r == row.rank else 0 for r in range(len(self.zero))))
                for owner in owners:
                    self.shared[owner].add(key)

    def bind_lookup(self, receipt, labels, option, loss, isolated):
        from .pact_embedding import (
            HOST_BF16_FORMAT, is_raw_embedding_format, lookup_wire_bytes, lookup_world_bytes, lookup_world_host_bytes,
        )

        emb = self.embedding
        owner = emb["owner"]
        fmt = option.assignment.get(owner)
        try:
            ranks = lookup_world_bytes(emb, fmt, len(self.zero))
            wire = lookup_wire_bytes(fmt, emb["shape"], emb["blob_bytes"].get(fmt))
            host = list(lookup_world_host_bytes(emb, fmt, len(self.zero)))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise CoverageError(f"invalid embedding lookup: {exc}") from exc
        # Pricing binds a host lookup to a verified discrete GPU and its pinned host bytes.
        coverage.require(fmt != HOST_BF16_FORMAT or emb.get("unified_memory") is False
                         and emb.get("host_resident_bytes_by_rank") == host,
                         "BF16_HOST needs discrete GPU memory and its pinned host bytes")
        coverage.require(option.assignment == {owner: fmt} and (not is_raw_embedding_format(fmt) or not loss)
                         and [(u.operator, u.module, u.members) for u in option.operators]
                         == [(k, m, (owner,)) for k, m in self.lookup_owners]
                         and option.non_decoded_resident is None and tuple(option.resident_bytes or ()) == ranks
                         and option.wire_bytes == wire and tuple(option.scratch_peak) == tuple(option.activation_peak) == self.zero
                         and option.phase_ms == dict.fromkeys(receipt.scope.phases, 0),
                         "embedding lookup differs from verified geometry or stock owners")
        lanes = (("stock.storage_inventory", "stock"),) * len(labels)
        return PricedBlockOption(((owner, fmt),), loss, wire, ranks, self.zero, self.zero, frozenset(), isolated, lanes, lanes)

    def bind(self, option, receipt, uses, verified):
        full = receipt.inventory_basis == "resident_tensors"
        total, extra = option.resident_bytes, option.non_decoded_resident
        coverage.require(extra is None or (total is None and not full), "conflicting resident byte sources")
        for column in (total, extra):
            if column is not None:
                coverage.require(len(column) == len(self.zero) and all(type(n) is int and n >= 0 for n in column),
                                 "invalid per-rank resident bytes")
        coverage.require(full or total is not None or extra is not None, "decoded_copy_only requires a resident price")
        resident = list(self.zero)
        needs = set()
        for owner, op in uses:
            if owner in verified:
                shared = sum(self.prices[k][1][op.rank] for k in self.shared[owner])
                coverage.require(verified[owner] >= shared, "mixed resident total is smaller than its shared backings")
                resident[op.rank] += verified[owner] - shared
            else:
                resident[op.rank] += self.private[owner]
            needs.update(self.shared[owner])
            family = ("family", None, op.family)
            self.prices[family] = (0, self.zero)
            needs.add(family)
        if total is not None:
            captured = [n + sum(self.prices[k][1][r] for k in needs) for r, n in enumerate(resident)]
            extra = tuple(n - c for n, c in zip(total, captured))
            coverage.require(min(extra) >= 0 and (not full or not any(extra)), "option resident bytes differ from census")
        return tuple(n + x for n, x in zip(resident, extra or self.zero)), frozenset(needs)

    def bind_fixed(self, receipt, phase, block_owners, declared, explicit_owners=None, *, fixed_families=None):
        coverage.require(len(declared) == len(self.zero) and all(type(n) is int and n >= 0 for n in declared),
                         "invalid fixed resident bytes per rank")
        if explicit_owners is not None:
            coverage.require(isinstance(explicit_owners, (tuple, list)),
                             "fixed_owners must be a sequence of [operator, module] pairs")
            expected_slots = {(op.rank, m) for op in receipt.scope.operators.values() for m in op.modules
                              if (op.rank, m) not in block_owners}
            owners = []
            seen_slots = set()
            for item in explicit_owners:
                coverage.require(
                    isinstance(item, (tuple, list)) and len(item) == 2 and all(type(x) is str and x for x in item),
                    "fixed_owners entries must be [operator, module] pairs",
                )
                key, m = item
                op = receipt.scope.operators.get(key)
                coverage.require(op is not None and m in op.modules, f"unknown fixed owner {key}/{m}")
                slot = (op.rank, m)
                coverage.require(slot not in block_owners, f"fixed owner {key}/{m} overlaps a block module")
                coverage.require(slot not in seen_slots, f"duplicate fixed owner for {m} on rank {op.rank}")
                seen_slots.add(slot)
                owners.append((key, m))
            coverage.require(seen_slots == expected_slots, "fixed_owners does not match fixed census modules")
        else:
            owners = [(key, m) for key, op in receipt.scope.operators.items() for m in op.modules
                      if (op.rank, m) not in block_owners]
            seen_slots = set()
            for key, m in owners:
                op = receipt.scope.operators[key]
                slot = (op.rank, m)
                coverage.require(slot not in seen_slots, f"duplicate fixed owner for {m} on rank {op.rank}")
                seen_slots.add(slot)
        by_module = defaultdict(set)
        owner_families = set()
        for key, m in owners:
            op = receipt.scope.operators[key]
            by_module[m].add(op.format_scope)
            if op.family != "stock":
                for fmt in set(op.formats):
                    _bound_format_rate(fmt, op.structure)
                owner_families.add(op.family)
        for m, specs in by_module.items():
            coverage.require(len(specs) == 1, f"fixed owner format mismatch across ranks for {m}")
        if fixed_families is not None:
            coverage.require(owner_families <= set(fixed_families),
                             f"fixed_families {sorted(fixed_families)} must cover fixed Tessera owners {sorted(owner_families)}")
        if receipt.inventory_basis != "resident_tensors":
            if owners:
                try:
                    captured = receipt.resident_bytes_by_rank(phase=phase, selected=owners, decoded_only=True)
                except ValueError as exc:
                    raise CoverageError(f"fixed resident census: {exc}") from exc
                coverage.require(all(n >= c for n, c in zip(declared, captured)),
                                 f"fixed resident bytes {declared} do not cover the census {captured}")
            return tuple(declared), frozenset(), frozenset(owner_families)
        try:
            captured = receipt.resident_bytes_by_rank(phase=phase, selected=owners)
        except ValueError as exc:
            raise CoverageError(f"fixed resident census: {exc}") from exc
        coverage.require(all(n >= c for n, c in zip(declared, captured)),
                         f"fixed resident bytes {declared} do not cover the census {captured}")
        if self.embedding is not None:
            coverage.require(tuple(declared) == tuple(captured), "embedding floor differs from the fixed census")
        shared = frozenset(k for owner in owners for k in self.shared[owner])
        remaining = tuple(n - sum(self.prices[k][1][r] for k in shared) for r, n in enumerate(declared))
        return remaining, shared, frozenset(owner_families)


def _bind_option(receipt, labels, option, whole_ticks, rank_owners, inventory, loss, isolated):
    coverage.require(type(option.wire_bytes) is int and option.wire_bytes >= 0, "invalid whole-block wire bytes")
    if option.time_source == "embedding_lookup_v1":
        return inventory.bind_lookup(receipt, labels, option, loss, isolated)
    if option.time_source != "isolated":
        for p in labels:
            coverage.require(not receipt.scope.phases[p].single_token_decode
                             or (p in option.phase_ms and Fraction(option.phase_ms[p]) > 0),
                             f"{p}: isolated decode timing must be positive")
    assignment = tuple(sorted(option.assignment.items()))
    input_groups = defaultdict(list)
    launches, verified = {}, {}
    uses = []
    selected = set()
    at_reference = set()
    for binding in option.operators:
        key, module = binding.operator, binding.module
        op = receipt.scope.operators.get(key)
        coverage.require(op and module in op.modules, f"unknown operator/module {key}/{module}")
        coverage.require((op.rank, module) not in selected, f"repeated physical owner {module} on rank {op.rank}")
        selected.add((op.rank, module))
        input_groups[op.rank, op.alias].append((binding, op))
        uses.append(((key, module), op))
        coverage.require(len(binding.members) == len(op.role_order) and set(binding.members) <= option.assignment.keys(),
                         f"{key}: assignment does not bind its role order")
        if option.time_source != "isolated" or len(set(option.assignment.values())) > 1:
            coverage.require(
                all(role_names_match(m, r, op.structure, module=module)
                    for m, r in zip(binding.members, op.role_order)),
                f"{key}: mixed operator member order differs",
            )
        rungs = []
        for member in binding.members:
            fmt = option.assignment[member]
            parsed = _bound_format_rate(fmt, op.structure)
            coverage.require((parsed[0] if parsed else "stock") == op.family, f"{member}/{fmt}: operator family mismatch")
            if parsed:
                coverage.require(resolve_activation_contract(op.family, candidate_activation(fmt)) == op.activation_contract,
                                 f"{member}/{fmt}: operator activation_contract mismatch")
                rungs.append(op.rung(parsed[1], candidate_scale_group_k(fmt)))
        formats = tuple(option.assignment[m] for m in binding.members)
        if op.structure == "routed_moe":
            try:
                validate_routed_formats(formats)
            except ValueError as exc:
                raise CoverageError(f"{key}: {exc}") from exc
        other_rungs = bool(rungs) and tuple(rungs) != op.coordinates
        if not other_rungs:
            at_reference.add((key, module))
        launches[key] = dict(op.launches)
        source = option.time_source
        modeled = source in ("lane_additive_fused_v1", "routed_class_additive_v1", "rate_bracket_v1")
        if source == "measured_whole_tuple":
            coverage.require(not other_rungs, f"{key}: measured whole-tuple rungs differ")
        mixed = len(set(formats)) > 1
        if receipt.inventory_basis == "resident_tensors" and (other_rungs or modeled or mixed):
            coverage.require((modeled or source == "measured_whole_tuple") and option.resident_bytes is not None
                             and len(binding.members) == len(option.assignment), f"{key}: full census does not cover {rungs}")
            from tessera.errors import GrammarError
            from .pact_v2_mixed_domain import UniformCensuses, modeled_use
            try:
                if (key, module) not in inventory.censuses:
                    inventory.censuses[key, module] = UniformCensuses(receipt, binding)
                total, phases = modeled_use(inventory.censuses[key, module], rungs, source, labels, binding)
            except (ValueError, GrammarError) as exc:
                raise CoverageError(f"{key}: {exc}") from exc
            verified[key, module] = total
            for i,p in enumerate(labels):
                ticks, launches[key][p] = phases[p]
                coverage.require(not receipt.scope.phases[p].single_token_decode or ticks > 0,
                                 f"{p}: isolated decode timing must be positive")
                whole_ticks[assignment].append((i, key, ticks))
        elif other_rungs or modeled:
            coverage.require(source not in ("routed_class_additive_v1", "rate_bracket_v1"), "model requires full census")
            for i, p in enumerate(labels):
                matches = receipt.timing_models.get((p, key, "lane_additive_fused_v1"), ())
                model = matches[0] if len(matches) == 1 else None
                coverage.require(model is not None and len(rungs) > 1 and len(binding.members) == len(option.assignment),
                                 f"{p}/{key}: missing whole-tuple lane model")
                try:
                    ticks = model.ticks_for(tuple(map(rate_of, rungs)), lane=op.launches[p])
                except ValueError as exc:
                    raise CoverageError(f"{p}/{key}: {exc}") from exc
                coverage.require(not receipt.scope.phases[p].single_token_decode or ticks > 0,
                                 f"{p}: isolated decode timing must be positive")
                whole_ticks[assignment].append((i, key, ticks))

    coverage.require(uses and all(rank_owners[module] <= selected for _, module in selected),
                     "missing physical rank owner")
    coverage.require(len(input_groups) == len({rank for rank, _ in input_groups}),
                     "split distinct input aliases on the same rank into separate blocks with a physical edge")
    traces = set()
    for readers in input_groups.values():
        members = [m for b, _ in readers for m in b.members]
        coverage.require(sorted(members) == sorted(option.assignment), "operator expansion must cover each member once per rank")
        owners = tuple((b.operator, b.module) for b, _ in readers)
        if receipt.measured_tuples or option.time_source == "measured_whole_tuple":
            for i, p in enumerate(labels):
                exact = all((b.operator, b.module) in at_reference and launches[b.operator][p] == op.launches[p]
                            for b, op in readers)
                sealed = receipt.measured_tuples.get((p, owners)) if exact else None
                coverage.require(option.time_source != "measured_whole_tuple" or sealed is not None,
                                 f"{p}/{owners}: missing measured whole-tuple timing")
                if sealed is not None:
                    whole_ticks[assignment].append((i, owners, sealed))
        traces.add(tuple((launches[readers[0][0].operator][p], launches[readers[-1][0].operator][p]) for p in labels))
    coverage.require(len(traces) == 1, "rank traces have different boundary launches")
    entry, exit_classes = zip(*traces.pop())
    _check_site_bindings(receipt, labels, option, input_groups)
    resident, needs = inventory.bind(option, receipt, uses, verified)
    return PricedBlockOption(assignment, loss, option.wire_bytes, resident,
                             tuple(option.scratch_peak), tuple(option.activation_peak), needs, isolated, entry, exit_classes)


def _check_site_bindings(receipt, labels, option, groups):
    if option.time_source != "isolated":
        _check_fused_timing(option.time_source, option.sites)
        return
    required = {group for group, uses in groups.items() if len(uses) > 1}
    for p in labels:
        seen = {}
        for site, readers, aliases in option.sites.get(p, ()):
            ops = [receipt.scope.operators.get(r) for r in readers]
            coverage.require(len(ops) == len(aliases) >= 2 and all(ops), f"{p}/{site}: unknown site readers")
            group = ops[0].rank, ops[0].alias
            coverage.require(group in groups and group not in seen and all((op.rank, op.alias) == group for op in ops),
                             f"{p}/{site}: mismatched or repeated site")
            uses = groups[group]
            if tuple(b.operator for b, _ in uses) != readers:
                actual = [(role, option.assignment[m]) for b, op in uses for role, m in zip(op.role_order, b.members)]
                reference = [(role, fmt) for op in ops for role, fmt in zip(op.role_order, op.formats)]
                coverage.require(len(uses) == 1 and actual == reference, f"{p}/{site}: fused reader tuple mismatch")
            if receipt.measured_tuples:
                if tuple(b.operator for b, _ in uses) == readers:
                    modules = [b.module if op.family == "stock" or all(
                        option.assignment[m] == fmt for m, fmt in zip(b.members, op.formats, strict=True)
                    ) else None for b, op in uses]
                else:
                    # A fused owner can use the isolated prices of separate site readers.
                    modules = [op.modules[0] if len(op.modules) == 1 else None for op in ops]
                parts = [receipt.measured_tuples.get((p, ((key, module),)))
                         for key, module in zip(readers, modules, strict=True)]
                scheduled = Fraction(option.phase_ms[p]) * receipt.ticks_per_ms
                known = sum(n for n in parts if n is not None)
                coverage.require(known <= scheduled and (None in parts or known == scheduled),
                                 f"{p}/{site}: isolated reader timings differ from receipt")
            seen[group] = site
        coverage.require(required <= seen.keys(), f"{p}: missing shared-input site binding")
        coverage.require(len({seen.get(group) for group in groups}) == 1, f"{p}: different physical sites across ranks")


def _site_ticks(keys, prices, phase):
    # Each row describes the same whole-site timing on its rank. Charge each physical site once.
    sites = {}
    for key in keys:
        ticks = prices[phase, key]
        coverage.require(sites.setdefault(key[0], ticks) == ticks, f"{phase}/{key[0]}: no common rank site price")
    return sites


def _physical_edges(receipt, schedule, blocks, labels):
    traces = {}
    for i, p in enumerate(labels):
        coverage.require(p in schedule.edges, f"{p}: missing physical trace")

        def endpoints(end, field):
            if type(end) is int and 0 <= end < len(blocks):
                return {lane: lane for lane in (getattr(o, field)[i] for o in blocks[end])}
            lane = schedule.fixed_launches.get(p, {}).get(end)
            coverage.require(isinstance(end, str) and lane and tuple(lane) in receipt.scope.fixed_launches[p],
                             f"{p}: unattested trace endpoint {end!r}")
            return {("stock", end): tuple(lane)}

        traces[p] = []
        for edge in schedule.edges[p]:
            sides = product(endpoints(edge.left, "exit").items(), endpoints(edge.right, "entry").items())
            pairs = {(l, r): (edge.edge_id, real_l, real_r) for (l, real_l), (r, real_r) in sides}
            traces[p].append((edge, pairs))
    return traces


@dataclass(frozen=True)
class _Binding:
    problem: PactV2Problem
    phases: tuple[str, ...]
    block_components: Mapping[Assignment, dict]


@dataclass(frozen=True)
class PqxScheduleInfo:
    """Validated EXL3/PQX schedule geometry, policy, menus, fixed bytes, and scope identity."""
    units: Mapping[str, Mapping]
    gated: bool
    compat_profile: str
    must_understand: tuple[str, ...]
    max_buckets_per_layer: int | None
    mixed_ok: bool
    fused: tuple[tuple[str, ...], ...]
    cohorts: tuple[tuple[str, ...], ...]
    roles: Mapping[str, tuple[int, int, str]]
    fixed_wire: int
    fixed_resident: tuple[int, ...]
    degree: int
    runtime: str | None
    menus: tuple[tuple[BlockOption, ...], ...]
    scope_digest: str
    unit_formats: Mapping[str, frozenset[str]]
    offered_formats: frozenset[str]


def _mixed_native_layers(menus, roles):
    """Routed layers that offer a native format: their experts execute in UTQ1, native and general buckets."""
    return {roles[n][0] for menu in menus for o in menu for n, f in o.assignment.items()
            if n in roles and f in exl3_spec.NATIVE_LEAF_FORMATS}


def _check_exl3_option(o, mixed_layers, units, roles, gated, degree, *, runtime, **policy):
    """Verify the declared bytes of one block option and return its execution buckets by ``(layer, rank)``.

    The binder and the promotion gate share this check. In a mixed layer the resident bytes include the plan entries
    of each expert, so a block must hold all roles of each expert that it touches."""
    wire, resident = validate_pqx_assignment(o.assignment, units, roles, gated, degree, runtime=runtime, **policy)
    seen = defaultdict(set)
    for n in o.assignment:
        if n in roles and roles[n][0] in mixed_layers:
            seen[roles[n][:2]].add(roles[n][2])
    buckets = {}
    if seen:
        for (layer, expert), found in seen.items():
            coverage.require(len(found) == (3 if gated else 2),
                             f"{layer}.experts.{expert}: mixed native/trellis MoE must group all expert roles in one block")
        marginal, _, buckets = pqx_moe_cohort_overhead(o.assignment, units, roles, gated, degree, runtime=runtime,
                                                       include_layer_fixed=False)
        resident = tuple(a + b for a, b in zip(resident, marginal))
    coverage.require((o.wire_bytes, tuple(o.resident_bytes)) == (wire, resident), "EXL3 wire or resident bytes differ")
    return buckets


def pqx_schedule_info(schedule, *, verify_options: bool = False) -> PqxScheduleInfo:
    """Parse and validate a pinned EXL3/PQX schedule; optionally verify every block option's wire/resident bytes."""
    coverage.require(isinstance(schedule, Mapping), "EXL3 schedule must be a JSON object")
    coverage.require(schedule["lane"] == "exl3" and schedule["byte_scope"] == EXL3_BYTE_SCOPE, "wrong EXL3 scope")
    if "decode_always_a16" in schedule:
        coverage.require(schedule["decode_always_a16"] is True, "decode_always_a16 must be true when present")
    units, gated = schedule["units"], schedule.get("gated", True)
    compat_profile, must_understand, max_buckets, mixed_ok = exl3_schedule_policy(schedule)
    fused = tuple(tuple(g["members"]) for g in schedule.get("fused_groups", ()))
    cohorts_raw, roles = pqx_cohorts(units, gated, compat_profile=compat_profile, must_understand=must_understand, fused=fused)
    cohorts = tuple(tuple(g) for g in cohorts_raw)
    # Tables and the memory model live only in "fixed"; the top-level totals must restate its prices.
    coverage.require(not {"tables", "unified_memory", "embedding", "ngram"} & schedule.keys(),
                     "top-level EXL3 fixed table or memory declaration")
    wire, resident = exl3_fixed_bytes(schedule["fixed"])
    totals = schedule["fixed_wire"], schedule["fixed_resident"]
    coverage.require(type(totals[0]) is int and isinstance(totals[1], (list, tuple)) and all(type(n) is int for n in totals[1])
                     and (totals[0], tuple(totals[1])) == (wire, resident), "EXL3 fixed bytes differ")
    degree = len(resident)
    if "partition" in schedule:
        exl3_spec.exl3_check_partition(schedule["partition"], units, degree)
    menus = tuple(tuple(map(BlockOption.from_json, menu)) for menu in schedule["blocks"])
    coverage.require(menus and all(menus), "empty EXL3 menu")
    owners: dict[str, int] = {}
    for i, menu in enumerate(menus):
        members = menu[0].assignment.keys()
        coverage.require(bool(members) and all(o.assignment.keys() == members for o in menu),
                         "EXL3 block options differ in member roster")
        for n in members:
            coverage.require(n not in owners, f"{n}: appears in multiple EXL3 blocks")
            owners[n] = i
    coverage.require(owners.keys() == units.keys(), "EXL3 schedule differs from the unit roster")
    if mixed_ok and max_buckets is not None:
        layer_owners = {}
        for name, (layer, _, _) in roles.items():
            coverage.require(layer_owners.setdefault(layer, owners[name]) == owners[name],
                             "max_buckets_per_layer requires whole-layer MoE blocks")
    coverage.require(all(len({(owners[n], exl3_spec.exl3_owner_ranks(units[n], degree, n)) for n in group}) == 1
                         for group in cohorts), "split EXL3 cohort")
    stack_owners = {}
    for name, (stack, _, _) in roles.items():
        ranks = exl3_spec.exl3_owner_ranks(units[name], degree, name, require=_exl3_require)
        coverage.require(stack_owners.setdefault(stack, ranks) == ranks, f"{name}: split EXL3 stage cohort")
    runtime = schedule.get("runtime")
    coverage.require(runtime in (None, PQX_RUNTIME), f"unknown PQX runtime {runtime!r}")
    # A placed, partitioned or multi-rank schedule binds its whole fixed declaration into the scope.
    placed = ({"tables", "unified_memory"} & schedule["fixed"].keys() or "partition" in schedule or degree > 1
              or any({"rank", "ranks"} & unit.keys() for unit in units.values()))
    scope = units
    if compat_profile != EXL3_COMPAT_STRICT or must_understand or max_buckets is not None or placed or fused or runtime:
        scope = dict(units=units, compat_profile=compat_profile, must_understand=sorted(set(must_understand)),
                     max_buckets_per_layer=max_buckets) | ({"fused_groups": [list(g) for g in fused]} if fused else {})
        if runtime:
            from .pqx_runtime import PIN
            scope |= {"runtime": runtime, "runtime_contract_sha256": PIN["contract_sha256"]}
    if placed:
        scope |= {k: schedule[k] for k in ("fixed", "partition") if k in schedule}
    scope_digest = DIRECT_ASCII_STRICT.sha256(scope)
    by_unit: dict[str, set[str]] = {n: set() for n in units}
    mixed_layers = _mixed_native_layers(menus, roles)
    for menu in menus:
        for o in menu:
            if verify_options:
                _check_exl3_option(o, mixed_layers, units, roles, gated, degree, runtime=runtime, fused=fused,
                                   compat_profile=compat_profile, must_understand=must_understand,
                                   max_buckets_per_layer=max_buckets)
            for n, fmt in o.assignment.items():
                by_unit[n].add(fmt)
    unit_formats = {n: frozenset(fmts) for n, fmts in by_unit.items()}
    offered_formats = frozenset().union(*unit_formats.values())
    return PqxScheduleInfo(
        units=units, gated=gated, compat_profile=compat_profile, must_understand=tuple(must_understand),
        max_buckets_per_layer=max_buckets, mixed_ok=mixed_ok, fused=fused, cohorts=cohorts, roles=roles,
        fixed_wire=wire, fixed_resident=resident, degree=degree, runtime=runtime, menus=menus,
        scope_digest=scope_digest, unit_formats=unit_formats, offered_formats=offered_formats,
    )


def pqx_assignment_payload_bytes(assignment: Mapping[str, str], info: PqxScheduleInfo) -> int:
    """Exact ``EXL3_BYTE_SCOPE`` wire bytes of a complete PQX assignment under a validated schedule."""
    coverage.require(assignment.keys() == info.units.keys(), "PQX assignment differs from the schedule unit roster")
    wire, _ = validate_pqx_assignment(
        assignment, info.units, info.roles, info.gated, info.degree,
        compat_profile=info.compat_profile, must_understand=info.must_understand,
        max_buckets_per_layer=info.max_buckets_per_layer, runtime=info.runtime, fused=info.fused,
    )
    return info.fixed_wire + wire


def _bind_exl3(schedule, caps, workload):
    info = pqx_schedule_info(schedule)
    units, gated, roles, fused, menus = info.units, info.gated, info.roles, info.fused, info.menus
    compat_profile, must_understand, max_buckets = info.compat_profile, info.must_understand, info.max_buckets_per_layer
    wire, resident, degree, runtime = info.fixed_wire, info.fixed_resident, info.degree, info.runtime
    options = tuple(chain.from_iterable(menus))
    phases = tuple(options[0].phase_ms)
    coverage.require(phases and all(o.phase_ms.keys() == set(phases) for o in options), "different EXL3 phases")
    weights = (Fraction(1),) * len(phases)
    if workload is not None and phases != ("capacity",):
        active = {str(m): w for m, w in workload.active}
        coverage.require(active.keys() == set(phases), "EXL3 phases must match workload M values")
        weights = tuple(active[p] for p in phases)
    losses, loss_scale = exact_column(o.loss for o in options)
    times, scale = exact_column(chain([0 if caps.latency_ms is None else caps.latency_ms],
                                      (o.phase_ms[p] for o in options for p in phases)), weights=weights)
    coverage.require(min(losses) >= 0 and min(times) >= 0 and ("capacity" not in phases or
                     phases == ("capacity",) and not any(times[1:])), "invalid EXL3 loss or duration")
    loss, ticks = iter(losses), iter(times[1:])
    launches = (("exl3", "mul1"),) * len(phases)
    components = {}
    # P1-3: distinguish pure-trellis routed layers (legacy whole-layer UTQ table) from mixed native/trellis layers
    # (exact additive per-expert Bucket A/B marginal + per-layer fixed g2l map first_use tables).
    mixed_native_layers = _mixed_native_layers(menus, roles)
    tables = utq1_moe_plan_tables(units, roles, gated, degree, runtime)
    layer_global_e = defaultdict(set)
    layer_ranks = defaultdict(set)
    for n, (layer, expert, _) in roles.items():
        layer_global_e[layer].add(expert)
        owners = exl3_spec.exl3_owner_ranks(units[n], degree, n, require=_exl3_require) or tuple(range(degree))
        layer_ranks[layer].update(owners)
    mixed_tables_a = {}
    mixed_tables_b = {}
    if mixed_native_layers:
        slab_slack = 0
        if runtime == PQX_RUNTIME:
            from . import pqx_runtime
            slab_slack = pqx_runtime.contract().SLAB_ALIGNMENT
        for layer in mixed_native_layers:
            ge = len(layer_global_e[layer])
            mixed_tables_a[layer] = {
                ("table", r, f"utq1_moe_plan:{layer}"): (
                    0, tuple((8 * ge + slab_slack) if q == r else 0 for q in range(degree))
                )
                for r in sorted(layer_ranks[layer])
            }
            mixed_tables_b[layer] = {
                ("table", r, f"native_fp_moe_plan:{layer}"): (
                    0, tuple((4 * ge) if q == r else 0 for q in range(degree))
                )
                for r in sorted(layer_ranks[layer])
            }

    def price(o):
        layer_buckets = _check_exl3_option(o, mixed_native_layers, units, roles, gated, degree, runtime=runtime, fused=fused,
                                           compat_profile=compat_profile, must_understand=must_understand,
                                           max_buckets_per_layer=max_buckets)
        coverage.require(not (o.operators or o.sites or o.non_decoded_resident is not None)
                         and o.time_source in ("isolated", "measured_whole_tuple"), "unexpected EXL3 operator binding")
        in_group = set(o.assignment) in map(set, fused)
        coverage.require(o.time_source == "isolated" or in_group, "a whole-tuple time needs a fused group")
        coverage.require(not in_group or o.time_source != "isolated" or phases == ("capacity",),
                         "an isolated time in a declared fused group: the group residual is unmeasured")
        assignment = tuple(sorted(o.assignment.items()))
        components[assignment] = dict(time_source="capacity" if phases == ("capacity",) else o.time_source)
        needs = set()
        for n, f in assignment:
            if n in roles and roles[n][0] not in mixed_native_layers and utq_spec.is_utq_format_name(f):
                needs.update(tables[roles[n][0]])
        for (layer, r), counts in layer_buckets.items():
            if counts["A"] > 0:
                needs.add(("table", r, f"utq1_moe_plan:{layer}"))
            if counts["B"] > 0:
                needs.add(("table", r, f"native_fp_moe_plan:{layer}"))
        return PricedBlockOption(assignment, next(loss), o.wire_bytes, tuple(o.resident_bytes), tuple(o.scratch_peak),
                                 tuple(o.activation_peak), frozenset(needs), tuple(next(ticks) for _ in phases), launches, launches)

    blocks = tuple(tuple(map(price, menu)) for menu in menus)
    edges = tuple(EdgeFactor(p, str(i), i, i + 1, {}, True) for p in range(len(phases)) for i in range(len(blocks) - 1))
    first_use = {}
    for layer, t in tables.items():
        if layer not in mixed_native_layers:
            first_use.update(t)
    for t in (*mixed_tables_a.values(), *mixed_tables_b.values()):
        first_use.update(t)
    plan = PricedExecutionPlan(blocks, edges, frozenset(), first_use, {frozenset(): (0,) * len(phases)}, wire, resident,
                               PlacementRule((0,) * degree), weights, info.scope_digest)
    problem = PactV2Problem(plan, _bind_resource_caps(plan, caps, times[0]), loss_scale, scale)
    validate_problem(problem)
    return _Binding(problem, phases, components)


def bind_exl3_problem(schedule, caps, *, workload=None):
    """Reconcile each payload byte against declared geometry before search."""
    try:
        return _bind_exl3(schedule, caps, workload).problem
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise CoverageError(f"invalid EXL3 schedule: {exc}") from exc


def solve_exl3_schedule(schedule, caps, *, workload=None, goal="optimum", limits=Limits()):
    return solve_pact_v2(bind_exl3_problem(schedule, caps, workload=workload), goal=goal, limits=limits, backend="rust")


def _bind_problem(receipt, schedule, workload, caps, *, objective="workload_ms", require_positive_times=False):
    coverage.require(receipt.scope_digest == schedule.scope_digest, "schedule scope digest differs from receipt")
    coverage.string(schedule.byte_scope, where="byte_scope")
    labels = _active_labels(receipt, workload, objective)
    weights = tuple(w for _, w in workload.active)
    inventory = _Inventory(receipt)
    whole_ticks = defaultdict(list)
    rank_owners = defaultdict(set)
    for op in receipt.scope.operators.values():
        for module in op.modules:
            rank_owners[module].add((op.rank, module))
    options = tuple(chain.from_iterable(schedule.blocks))
    coverage.require(all(schedule.blocks), "empty block menu")
    coverage.require(all(p in o.phase_ms for o in options for p in labels), "missing isolated phase price")
    losses, loss_scale = exact_column(o.loss for o in options)
    times, scale = exact_column(chain((0 if caps.latency_ms is None else caps.latency_ms, Fraction(1, receipt.ticks_per_ms)),
                                      (o.phase_ms[p] for o in options for p in labels)), weights=weights)
    cap_ticks, receipt_tick = times[:2]
    coverage.require(all(t >= 0 for t in times[2:]), "negative isolated duration")
    lookup = schedule.embedding
    n = len(schedule.blocks) - int(lookup is not None)
    coverage.require(all((o.time_source == "embedding_lookup_v1") == (i == n)
                         for i, menu in enumerate(schedule.blocks) for o in menu), "unexpected embedding lookup block")
    if lookup is not None:
        from .pact_embedding import stock_lookup_owners
        try:
            inventory.lookup_owners = stock_lookup_owners(receipt, lookup)
        except ValueError as exc:
            raise CoverageError(str(exc)) from exc
        inventory.embedding = lookup
        coverage.require(n > 0 and all(n not in (edge.left, edge.right) for edges in schedule.edges.values() for edge in edges),
                         "embedding lookup cannot replace a measured edge")
    if require_positive_times:
        measured = sum(map(len, schedule.blocks[:n])) * len(labels)
        coverage.require(all(t > 0 for t in times[2:2 + measured]), "latency-aware selection requires positive active phase timings")
    loss, ticks = iter(losses), iter(times[2:])
    blocks = tuple(tuple(_bind_option(receipt, labels, o, whole_ticks, rank_owners, inventory,
                                      next(loss), tuple(next(ticks) for _ in labels)) for o in menu)
                   for menu in schedule.blocks)
    physical_owner = {}
    for i, menu in enumerate(schedule.blocks):
        for use in chain.from_iterable(o.operators for o in menu):
            owner = receipt.scope.operators[use.operator].rank, use.module
            coverage.require(physical_owner.setdefault(owner, i) == i, f"physical owner {owner} belongs to two blocks")

    fixed = frozenset(("family", None, f) for f in schedule.fixed_families)
    inventory.prices.update(dict.fromkeys(fixed, (0, inventory.zero)))
    fixed_resident, fixed_backings, fixed_owner_families = inventory.bind_fixed(
        receipt, labels[0], physical_owner, schedule.fixed_resident, schedule.fixed_owners,
        fixed_families=schedule.fixed_families if (schedule.fixed_owners is not None or schedule.fixed_wire > 0) else None,
    )
    active_sets = {frozenset(schedule.fixed_families)}
    for menu in blocks:
        families = {frozenset(name for kind, _, name in o.needs if kind == "family") for o in menu}
        active_sets = {s | f for s in active_sets for f in families}
    missing_fixed_families = sorted(fixed_owner_families - set(schedule.fixed_families))
    if missing_fixed_families:
        coverage.require(
            all(fixed_owner_families <= s for s in active_sets),
            f"fixed_families {sorted(schedule.fixed_families)} must cover fixed Tessera owners {sorted(fixed_owner_families)}",
        )

    compiled_decode = frozenset(
        p for p in labels if receipt.scope.graph_mode == "full_replay" and receipt.scope.phases[p].single_token_decode
    )
    for p in compiled_decode:
        coverage.require(not any(r.phase == p for r in receipt.boundary_rows),
                         f"{p}: compiled full_replay decode phase must not carry eager boundary rows")
    traces = _physical_edges(receipt, schedule, blocks, labels)
    reachable = {p: ([] if p in compiled_decode else sorted({k for _, pairs in edges for k in pairs.values()}))
                 for p, edges in traces.items()}
    sites = {p: sorted({key for o in options for key in o.sites.get(p, ())}) for p in labels}
    report = verify_coverage(receipt, required_phases=labels, reachable_edges=reachable,
                             reachable_sites=sites, reachable_active_sets=sorted(tuple(sorted(s)) for s in active_sets))
    coverage.require(report, " | ".join(report.errors))

    site_prices = {(r.phase, r.key): r.price.admitted_ticks * receipt_tick for r in receipt.site_rows
                   if r.price.admitted_ticks is not None}
    components = {}

    def with_sites(option, raw):
        sites = tuple(_site_ticks(raw.sites.get(p, ()), site_prices, p) for p in labels)
        ticks = tuple(t + sum(s.values()) for t, s in zip(option.block_ticks, sites))
        for i, key, expected in whole_ticks.get(option.assignment, ()):
            coverage.require(ticks[i] == expected * receipt_tick,
                             f"{labels[i]}/{key}: whole-tuple timing differs from receipt")
        components[option.assignment] = dict(time_source=raw.time_source, isolated_ticks=option.block_ticks, site_ticks=sites)
        return replace(option, block_ticks=ticks)

    blocks = tuple(tuple(with_sites(o, raw) for o, raw in zip(menu, source)) for menu, source in zip(blocks, schedule.blocks))
    boundaries = {(r.phase, r.key): r.price for r in receipt.boundary_rows}
    factors = []
    for i, p in enumerate(labels):
        counts = Counter(edge.edge_id for edge, _ in traces[p])
        for pos, (edge, pairs) in enumerate(traces[p]):
            factor_id = edge.edge_id if counts[edge.edge_id] == 1 else f"{edge.edge_id}@{pos}:{edge.left}->{edge.right}"
            if p in compiled_decode:
                factors.append(EdgeFactor(i, factor_id, edge.left, edge.right, {}, True, edge.multiplicity))
                continue
            rows = {pair: boundaries[p, k] for pair, k in pairs.items()}
            pooled = all(row.status == "equivalent_zero" for row in rows.values())
            prices = {} if pooled else {pair: row.admitted_ticks * receipt_tick for pair, row in rows.items()}
            factors.append(EdgeFactor(i, factor_id, edge.left, edge.right, prices, pooled, edge.multiplicity))
        if lookup is not None:
            # Complete the solver path without adding the lookup to the measured launch trace.
            previous = traces[p][-1][0].right if traces[p] else n - 1
            factors.append(EdgeFactor(i, "embedding_lookup_v1", previous, n, {}, True, 1))
    checkpoint = {(r.phase, r.active_set): r.price.admitted_ticks for r in receipt.checkpoint_rows}
    plan = PricedExecutionPlan(blocks, tuple(factors), fixed | fixed_backings, inventory.prices,
                              {frozenset(("family", None, f) for f in s): tuple(checkpoint[p, s] * receipt_tick for p in labels)
                               for s in active_sets}, schedule.fixed_wire, fixed_resident, schedule.placement,
                              weights, receipt.scope_digest, schedule.tuple_extensions)
    scaled_caps = _bind_resource_caps(plan, caps, cap_ticks)
    return _Binding(PactV2Problem(plan, scaled_caps, loss_scale, scale), labels, components)


def bind_commingling_plan(receipt: ComminglingReceipt, schedule: PhysicalSchedule, workload: WorkloadSpec,
                          *, latency_ms: Number = 0) -> PricedExecutionPlan:
    """Bind every reachable price. Include latency_ms in the exact tick scale. The solver applies the cap."""
    plan = _bind_problem(receipt, schedule, workload, WorkloadCaps(0, None, None, latency_ms)).problem.plan
    price_assignment(plan, tuple(sorted(pair for menu in plan.blocks for pair in menu[0].assignment)))
    return plan


def _published_point(point, binding, fixed_launches):
    t, assignment = point.totals, dict(point.assignment)
    b = t.breakdown

    def edge_record(edge, pair, ticks):
        fixed = fixed_launches.get(binding.phases[edge.phase], {})
        launches = [fixed[end] if isinstance(end, str) else lane for end, lane in zip((edge.left, edge.right), pair)]
        return dict(phase=edge.phase, edge_id=edge.edge_id, launches=launches, multiplicity=edge.multiplicity,
                    equivalent_zero=edge.equivalent_zero, ticks=ticks)

    body = dict(assignment=assignment, assignment_sha256=DIRECT_ASCII_STRICT.sha256(assignment), loss=t.loss,
                wire_bytes=t.wire, resident_by_rank=t.resident_by_rank, placement_by_rank=t.placement_by_rank,
                phase_ticks=t.phase_ticks, workload_ticks=t.workload_ticks, breakdown=dict(
                    fixed_wire=b.fixed_wire, fixed_resident=b.fixed_resident,
                    first_use=[(k, *v) for k, v in b.first_use.items()],
                    blocks=[dict(assignment=dict(o.assignment), loss=o.loss, wire_bytes=o.wire, resident=o.resident,
                                 block_ticks=o.block_ticks, entry=o.entry, exit=o.exit, scratch_peak=o.scratch_peak,
                                 activation_peak=o.activation_peak, **binding.block_components[o.assignment]) for o in b.blocks],
                    edges=[edge_record(*entry) for entry in b.edges],
                    checkpoint_ticks=b.checkpoint_ticks, placement=asdict(b.placement)))
    return dict(point_id=DIRECT_ASCII_STRICT.sha256(body), **body)


def _check_formats(schedule, format_check):
    if format_check is not None:
        for fmt in sorted({fmt for menu in schedule.blocks for option in menu if option.time_source != "embedding_lookup_v1" for fmt in option.assignment.values()}):
            try:
                format_check(fmt)
            except ValueError as exc:
                raise CoverageError(f"{fmt}: {exc}") from exc


def _scale_binding(binding, factor):
    """Multiply every time component by the same integer. Leave loss and byte prices unchanged."""
    def row(values):
        return tuple(t * factor for t in values)

    def prices(values):
        return {key: t * factor for key, t in values.items()}

    problem = binding.problem
    plan = problem.plan
    scaled = replace(plan,
        blocks=tuple(tuple(replace(o, block_ticks=row(o.block_ticks)) for o in menu) for menu in plan.blocks),
        edges=tuple(replace(edge, ticks=prices(edge.ticks)) for edge in plan.edges),
        checkpoint_ticks={key: row(ticks) for key, ticks in plan.checkpoint_ticks.items()})
    components = {key: dict(c, isolated_ticks=row(c["isolated_ticks"]), site_ticks=tuple(map(prices, c["site_ticks"])))
                  for key, c in binding.block_components.items()}
    return _Binding(replace(problem, plan=scaled, ticks_per_ms=problem.ticks_per_ms * factor), binding.phases, components)


class ReplayBindingCache:
    """Share one verified snapshot across the cases of a single campaign."""

    def __init__(self, receipt: PinnedFile, schedule: PinnedFile, scope: PinnedFile, *, schedule_raw=None):
        self._pins = receipt, schedule, scope
        if receipt.sha256 is not None:
            receipt_check.sha256(receipt.sha256, where="expected_sha256")
        self.document = receipt.read_json()
        self.prices = ComminglingReceipt.parse(self.document, directory=receipt.path.parent, expected_scope=scope.read_json())
        self.scope_digest = self.prices.scope_digest
        self.physical = PhysicalSchedule.read(schedule, raw=schedule_raw)
        self._bindings = {}
        self._lock = Lock()

    def verify(self, receipt, schedule, expected_scope):
        if (receipt, schedule, expected_scope) != self._pins:
            raise ValueError("replay receipt, schedule or scope pin differs")
        return self.prices

    def bind(self, spec, caps, objective, require_positive_times, format_check):
        key = spec, objective, require_positive_times, id(format_check)
        with self._lock:
            if key not in self._bindings:
                _check_formats(self.physical, format_check)
                base = _bind_problem(self.prices, self.physical, spec, WorkloadCaps(0, None, None, 0),
                                     objective=objective, require_positive_times=require_positive_times)
                # Keep the callable alive. Distinct callables can compare equal or lack a hash.
                self._bindings[key] = format_check, {1: base}
            _, scales = self._bindings[key]
            base = scales[1]
            binding = base
            cap_ticks = 0
            if caps.latency_ms is not None:
                (numerator,), denominator = exact_column((caps.latency_ms,))
                # exact_column applies the weight LCM after it includes the cap denominator.
                values = base.problem.ticks_per_ms // lcm(*(w.denominator for w in base.problem.plan.phase_weights))
                factor = lcm(values, denominator) // values
                if factor not in scales:
                    scales[factor] = _scale_binding(base, factor)
                binding = scales[factor]
                cap_ticks = numerator * (binding.problem.ticks_per_ms // denominator)
            plan = binding.problem.plan
            try:
                plan._index  # Finish validation before other threads use this plan.
            except CoverageError:
                # Give the solver sole use of the invalid plan. Its refusal includes the bound scales.
                del self._bindings[key]
        resource_caps = _bind_resource_caps(plan, caps, cap_ticks)
        return replace(binding, problem=replace(binding.problem, caps=resource_caps))


@dataclass
class _Case:
    """One bound case: what its document records, and its search result once solved."""
    receipt: PinnedFile | None
    schedule: PinnedFile
    workload: WorkloadSpec | PinnedFile
    caps: WorkloadCaps
    objective: str
    goal: str
    limits: Limits
    backend: str
    max_loss_rel: Fraction | None
    balanced_selection: BalancedSelectionPolicy | None
    selection: dict
    mode: str | None
    scope_digest: str
    byte_scope: str
    fixed_launches: Mapping
    spec: WorkloadSpec
    binding: _Binding | None
    result: SolveResult | None


def _bind_case(*, receipt: PinnedFile | None, expected_scope, lane="tessera", schedule: PinnedFile, workload: WorkloadSpec | PinnedFile,
               caps: WorkloadCaps, objective: str, goal="optimum", mode=None, limits=Limits(),
               backend=None, max_loss_rel: Number | None = None, format_check=None,
               balanced_selection: BalancedSelectionPolicy | None = None,
               replay_cache: ReplayBindingCache | None = None) -> _Case:
    """Read the pinned physical menu and commingling evidence, and bind one case without solving it."""
    if backend is None:
        backend = "rust"
    if objective not in ("decode_ms", "prefill_ms", "workload_ms") or goal not in ("optimum", "frontier"):
        raise ValueError(f"unsupported PACT objective or goal: {objective}/{goal}")
    if backend != "rust":
        raise ValueError(f"unknown PACT solver backend {backend!r}")
    if caps.max_loss_rel is not None:
        if max_loss_rel is not None and Fraction(max_loss_rel) != Fraction(caps.max_loss_rel):
            raise ValueError("conflicting max_loss_rel values")
        max_loss_rel = caps.max_loss_rel
    selection = {}
    if balanced_selection is not None:
        if goal != "frontier" or max_loss_rel is not None:
            raise ValueError("balanced selection requires goal='frontier' and no separate max_loss_rel")
        selection = dict(rule="balanced_workload_loss_v1", **{
            key: None if value is None else str(value) for key, value in asdict(balanced_selection).items()})
    if max_loss_rel is not None:
        (ticks,), scale = exact_column((max_loss_rel,))
        if goal != "frontier" or ticks < 0:
            raise ValueError("max_loss_rel requires goal='frontier' and a nonnegative tolerance")
        max_loss_rel = Fraction(ticks, scale)
        selection = dict(rule="min_workload_ticks_within_relative_loss", max_loss_rel=str(max_loss_rel))
    spec = load_workload_spec(workload.path, expected_sha256=workload.sha256) if isinstance(workload, PinnedFile) else workload
    weights = spec.active
    if objective != "workload_ms" and (len(weights) != 1 or weights[0][1] != 1):
        raise ValueError(f"{objective} requires one phase with unit weight")
    if objective == "prefill_ms" and spec.decode_only:
        raise ValueError("prefill_ms requires a workload that permits prefill")
    if lane == "exl3":
        if any(x is not None for x in (mode, receipt, expected_scope, replay_cache, format_check)):
            raise ValueError("EXL3 refuses Tessera scope, mode and receipt inputs")
        binding = _bind_exl3(schedule.read_json(), caps, spec)
        if selection and any(min(o.block_ticks) <= 0 for menu in binding.problem.plan.blocks for o in menu):
            raise ValueError("latency-aware selection requires positive active phase timings")
        return _Case(None, schedule, workload, caps, objective, goal, limits, backend, max_loss_rel, balanced_selection,
                     selection, None, binding.problem.plan.scope_digest, EXL3_BYTE_SCOPE, {}, spec, binding, None)
    if lane != "tessera" or receipt is None:
        raise ValueError("a Tessera solve requires a commingling receipt")
    if replay_cache is None:
        if isinstance(expected_scope, PinnedFile):
            expected_scope = expected_scope.read_json()
        prices = load_commingling_penalties(receipt.path, expected_sha256=receipt.sha256, expected_scope=expected_scope)
    else:
        prices = replay_cache.verify(receipt, schedule, expected_scope)
    if mode is not None and mode != prices.scope.execution_mode:
        raise ValueError(f"unattested execution mode {mode!r}")
    bound = PhysicalSchedule.read(schedule) if replay_cache is None else replay_cache.physical
    binding = result = None
    try:
        if replay_cache is None:
            _check_formats(bound, format_check)
            binding = _bind_problem(prices, bound, spec, caps, objective=objective, require_positive_times=bool(selection))
        else:
            binding = replay_cache.bind(spec, caps, objective, bool(selection), format_check)
    except CoverageError as exc:
        binding, result = None, SolveResult("coverage_error", False, (), 0, 0, bound.tuple_extensions, 0, str(exc), 0, 0)
    scope_digest = prices.scope_digest if replay_cache is None else replay_cache.scope_digest
    return _Case(receipt, schedule, workload, caps, objective, goal, limits, backend, max_loss_rel, balanced_selection,
                 selection, prices.scope.execution_mode, scope_digest, bound.byte_scope, bound.fixed_launches,
                 spec, binding, result)


def _solve_document(**inputs) -> tuple[dict, _Binding | None, SolveResult]:
    """Read the pinned physical menu and commingling evidence. Minimize loss within latency and byte caps."""
    case = _bind_case(**inputs)
    if case.result is None:
        case.result = solve_pact_v2(case.binding.problem, goal=case.goal, limits=case.limits, backend=case.backend)
    return _frontier_document(case)


def _solve_documents(cases) -> list[tuple[dict, _Binding | None, SolveResult]]:
    """_solve_document for each case. Cases that bind one plan share one engine run."""
    bound = [_bind_case(**inputs) for inputs in cases]
    todo = [case for case in bound if case.result is None]
    for case, result in zip(todo, solve_pact_v2_batch(
            [(case.binding.problem, case.goal, case.limits, None) for case in todo], backend="rust"), strict=True):
        case.result = result
    return [_frontier_document(case) for case in bound]


def _frontier_document(case: _Case) -> tuple[dict, _Binding | None, SolveResult]:
    result, binding, spec, selection = case.result, case.binding, case.spec, dict(case.selection)
    goal, objective, caps, workload = case.goal, case.objective, case.caps, case.workload
    max_loss_rel, balanced_selection = case.max_loss_rel, case.balanced_selection
    points = [_published_point(point, binding, case.fixed_launches) for point in result.points]
    selected_point_id = points[0]["point_id"] if points and goal == "optimum" else None
    if points and selection:
        delta_keys = ("loss", "workload_ticks", "wire_bytes")
        if balanced_selection is None:
            pick, optimum = select_latency_aware_frontier_point(result, max_loss_rel=max_loss_rel)
        else:
            picked = select_balanced_workload_point(result, **asdict(balanced_selection))
            pick, optimum = picked.selected_index, picked.pure_loss_index
            fastest = points[picked.pure_latency_index]
            selection.update(score=str(picked.score), norm_loss=str(picked.norm_loss),
                             norm_latency=str(picked.norm_latency), eligible_count=picked.eligible_count,
                             pure_latency_point_id=fastest["point_id"],
                             **{f"delta_vs_fastest_{k}": points[pick][k] - fastest[k] for k in delta_keys})
        selected, baseline = points[pick], points[optimum]
        selected_point_id = selected["point_id"]
        selection.update(selected_point_id=selected_point_id, pure_loss_point_id=baseline["point_id"],
                         **{f"delta_{k}": selected[k] - baseline[k] for k in delta_keys})
    workload_spec = asdict(spec)
    if objective == "decode_ms" or not spec.decode_only:
        del workload_spec["decode_only"]
    resource_caps = asdict(replace(caps, latency_ms=None if caps.latency_ms is None else str(Fraction(caps.latency_ms))))
    del resource_caps["max_loss_rel"]  # Published v2 documents carry the tolerance in latency_selection.
    document = canonical_json(dict(
        schema=SCHEMA, objective=objective, goal=goal, status=result.status, complete=result.complete,
        selection_status="proposal", research_only=True,
        time_claim="capacity_only" if case.receipt is None and binding.phases == ("capacity",) else "operator_sum_proposal",
        certifies_placement=False, certifies_p95=False,
        mode=case.mode, receipt_sha256=case.receipt.sha256 if case.receipt else None,
        scope_digest=case.scope_digest, schedule_sha256=case.schedule.sha256, workload=workload_spec, workload_sha256=DIRECT_ASCII_STRICT.sha256(workload_spec),
        workload_file_sha256=workload.sha256 if isinstance(workload, PinnedFile) else None,
        byte_scope=case.byte_scope, caps=resource_caps,
        phase_labels=binding.phases if binding else (), loss_scale=binding.problem.loss_scale if binding else None,
        ticks_per_ms=binding.problem.ticks_per_ms if binding else None,
        points=points, selected_point_id=selected_point_id,
        **({"latency_selection": selection} if selection else {}),
        solver_backend=case.backend, solver_binary_sha256=result.solver_binary_sha256,
        limits=asdict(case.limits), counters={k: v for k, v in vars(result).items()
                                       if k not in ("points", "status", "complete", "first_refusal", "solver_binary_sha256")},
        first_refusal=result.first_refusal), where=SCHEMA)
    return document, binding, result


def solve_and_publish_v2(*, backend=None, **inputs) -> dict:
    """Publish a completed search only after independent witness checks of its result."""
    return _published(*_solve_document(backend=backend, **inputs))


def solve_and_publish_batch_v2(cases) -> list[dict]:
    """solve_and_publish_v2 for each case input. Cases that bind one plan share one engine run."""
    return [_published(*solved) for solved in _solve_documents(cases)]


def _published(document, binding, result):
    complete = document["complete"]
    if complete:
        _verify_witnesses(binding.problem, result, document["goal"], Limits(**document["limits"]))
    # One engine search, no second replay. Python repriced each point and checked the witnesses.
    document.update(replay_backend=None, independent_python_verified=complete)
    raw = DIRECT_ASCII_STRICT.encoded(document)
    opened = strict_json_loads(raw, duplicate=lambda key: ValueError(f"duplicate frontier field {key}"),
                               constant=lambda token: ValueError(f"invalid frontier number {token}"))
    if DIRECT_ASCII_STRICT.encoded(opened) != raw or document.get("schema") != SCHEMA:
        raise ValueError("frontier document differs from its canonical v2 encoding")
    return document


@dataclass(frozen=True)
class ReplayCheck:
    point_id: str
    assignment_sha256: str
    frontier_sha256: str


def _verify_witnesses(problem, result, goal, limits):
    """Challenge the replay with original signed prices. Never construct or select a solution."""
    plan, caps = problem.plan, problem.caps
    points = [(p.totals.vector, p.assignment) for p in result.points]

    def dominates(left, right):
        return all(x <= y for x, y in zip(left, right))

    def refuse(reason):
        raise ValueError(f"frontier replay differs from independent Python verification: {reason}")

    menus = plan.blocks
    minimum = sum(map(len, menus)) if result.status == "complete" else (len(menus[0]) if menus else 0)
    if plan.tuple_extensions + minimum > limits.max_transitions:
        refuse("max_transitions is below the DP lower bound")
    if result.transitions < minimum:
        refuse("reported transitions are below the DP lower bound")

    # The adapter has already repriced every point and checked caps and strict vector order.
    for i, (vector, _) in enumerate(points):
        if any(dominates(points[j][0], vector) for j in range(i)):
            refuse("dominated native point")

    # Bound the independent check by the size of the expanded assignments. For large
    # products, challenge each menu position across blocks and each additive minimum.
    budget = max(1, 65536 // max(1, len(plan._index.members)))
    if prod(map(len, menus)) <= budget:
        witnesses = product(*menus)
    else:
        minima = (tuple(min(menu, key=key) for menu in menus)
                  for key in (lambda o: o.loss, lambda o: o.wire, lambda o: o.block_ticks))
        aligned = (tuple(menu[i % len(menu)] for menu in menus)
                   for i in range(max(map(len, menus))))
        witnesses = islice(chain(minima, aligned), budget)
    for chosen in witnesses:
        assignment = tuple(sorted(pair for option in chosen for pair in option.assignment))
        total = price_assignment(plan, assignment)
        if not caps.admits(total):
            continue
        if goal == "optimum":
            covered = points and points[0] <= (total.vector, assignment)
        else:
            covered = any(dominates(v, total.vector) and (v != total.vector or a <= assignment) for v, a in points)
        if not covered:
            refuse("uncovered feasible witness")


def _opened(document, raw, digest):
    if bytes_sha256hex(raw) != digest:
        raise ValueError("frontier SHA-256 mismatch")
    opened = strict_json_loads(raw, duplicate=lambda key: ValueError(f"duplicate frontier field {key}"),
                              constant=lambda token: ValueError(f"invalid frontier number {token}"))
    if DIRECT_ASCII_STRICT.encoded(opened) != DIRECT_ASCII_STRICT.encoded(document) or document.get("schema") != SCHEMA:
        raise ValueError("frontier document differs from the opened v2 file")


def _checks(document, rebuilt, binding, result, digest, point_id):
    """Compare every recorded field except the engine record, after the independent witness checks.

    Recorded counters may differ across engine builds, but must be within the recorded limits.
    """
    if result.complete:
        limits = Limits(**rebuilt["limits"])
        check_counters(document.get("counters"), binding.problem.plan, limits, document.get("status"), _search)
        _verify_witnesses(binding.problem, result, rebuilt["goal"], limits)
    # A frontier published before single-solve publication also records its Rust replay.
    replayed = result.complete and document.get("replay_backend") == "rust"
    rebuilt.update(replay_backend="rust" if replayed else None, independent_python_verified=result.complete)
    # Historical receipts still require a Rust solve and exact agreement on all recorded fields.
    if not any(k in document for k in _PROVENANCE):
        for key in _PROVENANCE:
            del rebuilt[key]
    elif document.get("solver_backend") == "python":
        rebuilt.update(solver_backend="python", solver_binary_sha256=None, replay_backend=None, independent_python_verified=False)

    def recorded(doc):
        return DIRECT_ASCII_STRICT.encoded({k: v for k, v in doc.items() if k not in _ENGINE_RECORD})

    if recorded(rebuilt) != recorded(document):
        raise ValueError("frontier replay differs from the original inputs")
    if point_id is None:
        return tuple(ReplayCheck(p["point_id"], p["assignment_sha256"], digest) for p in rebuilt["points"])
    for point in rebuilt["points"]:
        if point["point_id"] == point_id:
            return ReplayCheck(point_id, point["assignment_sha256"], digest)
    raise ValueError(f"frontier has no point {point_id!r}")


def replay_pareto_v2(document, raw: bytes, digest: str, *, point_id: str | None, **original_inputs) -> ReplayCheck | tuple[ReplayCheck, ...]:
    """Verify the complete document against a fresh solve. A null point ID requests checks for every point."""
    _opened(document, raw, digest)
    return _checks(document, *_solve_document(**original_inputs), digest, point_id)


def verify_frontier_v2(document, raw: bytes, digest: str, *, point_id: str | None, **original_inputs) -> ReplayCheck | tuple[ReplayCheck, ...]:
    """Check a complete document against its inputs. Search again only to prove a recorded infeasibility.

    Reprice each recorded point from its assignment under the original signed prices and caps, rebuild the
    document from those points, and run the independent witness checks. Unlike replay_pareto_v2, this does
    not prove that no other assignment is better.
    """
    _opened(document, raw, digest)
    case = _bind_case(**original_inputs)
    points, status, goal = document.get("points"), document.get("status"), case.goal
    _search.require(case.result is None and document.get("complete") is True and status in ("complete", "infeasible")
                    and isinstance(points, list) and (status == "complete") == bool(points)
                    and (goal != "optimum" or len(points) <= 1), "status or point count")
    problem = case.binding.problem
    validate_problem(problem)
    check_counters(document.get("counters"), problem.plan, case.limits, status, _search)
    if status == "infeasible":
        # The witness sample cannot cover every assignment. Only a search proves that none fits.
        case.result = solve_pact_v2(problem, goal=goal, limits=case.limits, backend=case.backend)
        _search.require(case.result.status == "infeasible" and case.result.complete and not case.result.points,
                        "a search finds a feasible point")
        return _checks(document, *_frontier_document(case), digest, point_id)
    priced = []
    for point in points:
        if not (isinstance(point, dict) and isinstance(point.get("assignment"), dict)):
            raise ValueError("frontier point has no assignment")
        assignment = tuple(sorted(point["assignment"].items()))
        totals = price_assignment(problem.plan, assignment)
        if not problem.caps.admits(totals) or (priced and not priced[-1].totals.vector < totals.vector):
            raise ValueError("frontier point exceeds its caps or breaks frontier order")
        priced.append(FrontierPoint(assignment, totals))
    # A complete search has no refusal. The engine record is provenance, compared nowhere.
    case.result = SolveResult(status, True, tuple(priced), first_refusal=None,
                              solver_binary_sha256=document.get("solver_binary_sha256"), **document["counters"])
    return _checks(document, *_frontier_document(case), digest, point_id)
