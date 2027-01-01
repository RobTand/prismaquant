"""Pure PQX schedule validation, cohort rules, and exact wire/resident byte pricing.

Shared between ``pact_v2_binder`` (which binds schedules into PACT v2 solver problems) and
``pact_v2_promotion`` (which verifies served PQX receipts against pinned schedules) so promotion
stays decoupled from solver and encoder internals.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial

from . import exl3_lane, mxl1, pqx_runtime, pqx_spec, urtq_spec
from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT
from .pqx_topology import check_expert_owners, mxl1_rank_bytes
from .pqx_runtime import pricing_scope
from .urtq_lane import trellis_lane
from .urtq_names import MXL1_TOKEN, URTQ1_QUARTER_RATES_TOKEN, is_mxl1_format_name, parse_mxl1_format_name

PQX_BYTE_SCOPE = "pqx_safetensors_v1_payload_bytes"
PQX_COMPAT_STRICT = pqx_spec.COMPAT_STRICT
PQX_RUNTIME = "vllm-pqx"

_default_check = Contract(ValueError, "coverage_error: ")
#: ``{roles of an expert: {bucket: (table bytes of a local expert, map bytes of a global expert ID)}}`` of the plan of each bucket.
_PLAN_TABLES = {roles: {"A": (urtq_spec.moe_plan_table_bytes(1, roles, 1) - 8, 8), "B": (128, 4), "C": (0, 0),
                        "M": (mxl1.mxl1_moe_table_bytes(1, 1) - 8, 8)} for roles in (2, 3)}


def runtime_reader(tokens):
    if MXL1_TOKEN in tokens:
        return pqx_runtime.contract_mxl1()
    return pqx_runtime.contract_v2() if URTQ1_QUARTER_RATES_TOKEN in tokens else pqx_runtime.contract()


def moe_plan_table(codec, layer):
    """The ``first_use`` name of the plan tables of a codec in a layer. ``codec`` is a trellis format name or its family."""
    return f"{codec.partition('_')[0].lower()}_moe_plan:{layer}"


def schedule_pin(tokens):
    """The pin of the one reader that serves these tokens."""
    return (pqx_runtime.PIN_MXL1 if MXL1_TOKEN in tokens else
            pqx_runtime.PIN_V2 if URTQ1_QUARTER_RATES_TOKEN in tokens else pqx_runtime.PIN)


def schedule_identity(plan):
    tokens = plan.get("must_understand", ())
    runtime_reader(tokens)
    return dict(schedule_pin(tokens))


@dataclass(frozen=True)
class PqxBlockOption:
    """Lightweight PQX block option for schedule verification without PACT solver dependencies."""
    assignment: Mapping[str, str]
    wire_bytes: int
    resident_bytes: tuple[int, ...] | None

    @classmethod
    def from_json(cls, row: Mapping) -> PqxBlockOption:
        res = row.get("resident_bytes")
        return cls(
            assignment=dict(row["assignment"]),
            wire_bytes=row["wire_bytes"],
            resident_bytes=None if res is None else tuple(res),
        )


@dataclass(frozen=True)
class PqxScheduleInfo:
    """Validated PQX schedule geometry, policy, menus, fixed bytes, and scope identity."""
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
    menus: tuple[tuple[object, ...], ...]
    scope_digest: str
    unit_formats: Mapping[str, frozenset[str]]
    offered_formats: frozenset[str]
    escaped_formats: frozenset[str]  # formats with a row-collapsed cell on at least one unit
    unified_memory: bool | None = None


def _make_pqx_require(check: Contract):
    def _req(ok, where):
        check.require(ok, f"invalid PQX {where}")
    return _req


def _unit_allows_half_bits(unit, name, *, native=False, check: Contract = _default_check):
    return pqx_spec.unit_allows_half_bits(unit, name, native=native, require=check.require)


def extended_assignment_rate(fmt, compat_profile, tokens, *, check: Contract = _default_check):
    check.require(compat_profile == pqx_spec.COMPAT_EXTENDED, f"{fmt} requires the extended profile")
    r = exl3_lane.parse_extended_format_name(fmt)
    required = pqx_spec.extended_leaf_tokens(pqx_spec.EXTENDED_FORMAT, r.k, r.mask)
    check.require(required <= tokens, f"{fmt} requires {sorted(required)}")
    return r


def pqx_schedule_policy(spec, *, check: Contract = _default_check):
    profile = spec.get("compat_profile", PQX_COMPAT_STRICT)
    tokens = spec.get("must_understand", [])
    limit = spec.get("max_buckets_per_layer")
    check.require(type(tokens) is list, "PQX must_understand must be a list")
    mixed_ok, _ = pqx_spec.resolve_cohort_capabilities(profile, tokens)
    pqx_spec.validate_bucket_limit(profile, limit)
    return profile, tokens, limit, mixed_ok


def pqx_cohorts(units, gated, *, compat_profile=PQX_COMPAT_STRICT, must_understand=(), fused=(),
                check: Contract = _default_check):
    """One menu for each dense unit or group of projections that must share a format: one codec family and rate.

    A ``fused`` group of dense units (stacked QKV or gate/up) is one block whose options are whole member tuples."""
    check.require(isinstance(units, Mapping) and units and type(gated) is bool, "invalid PQX units or gating")
    mixed_ok, split_ok = pqx_spec.resolve_cohort_capabilities(compat_profile, must_understand)
    per_expert_ok = mixed_ok or ("native_fp8_fp4" in frozenset(must_understand))
    stacked = {m: tuple(members) for members in fused for m in members}
    check.require(len(stacked) == sum(map(len, fused)) and all(len(g) > 1 for g in fused)
                  and all(units.get(m, {}).get("structure") == "dense" for m in stacked), "invalid fused PQX group")
    groups, roles = defaultdict(list), {}
    for name, unit in units.items():
        check.require(isinstance(name, str) and isinstance(unit, Mapping) and "structure" in unit,
                      f"{name}: missing PQX structure")
        structure = unit["structure"]
        if structure in pqx_spec.LOOKUP_STRUCTURES:
            check.require("moe_role" not in unit and not {"expert", "projection"} & unit.keys(),
                          f"{name}: lookup cannot be a routed expert")
            groups[name].append(name)
            continue
        check.require(type(structure) is str and structure in ("dense", "routed_moe"), f"{name}: invalid PQX structure")
        group = stacked.get(name, name)
        try:
            role = pqx_spec.resolve_moe_expert_role(name, unit)
        except ValueError as exc:
            raise check.exception(str(exc)) from exc
        if role is not None:
            roles[name] = layer, expert, projection = role
            proj_key = "up" if gated and not split_ok and projection == "gate" else projection
            group = (layer, expert, proj_key) if per_expert_ok else (layer, proj_key)
            if MXL1_TOKEN in must_understand:
                check.require(gated and mixed_ok, "MXL1 requires per_expert_mixed_k and gated experts")
                group = (layer, expert)
        groups[group].append(name)
    check.require(len(set(roles.values())) == len(roles), "duplicate PQX expert projection")
    for members in fused:  # A fused group keeps its declared physical order, whatever the unit order.
        groups[tuple(members)] = list(members)
    return groups.values(), roles


def _urtq_shard_bytes(in_features, out_features, *, rate, has_bias, name, allow_v11, check: Contract = _default_check):
    try:
        return urtq_spec.urtq_linear_bytes(in_features, out_features, rate, has_bias=has_bias, allow_v11=allow_v11)
    except urtq_spec.UrtqUnalignedShard as exc:
        raise check.exception(f"{name}: {exc}") from exc


def _trellis_format_rate(fmt, *, check: Contract = _default_check):
    lane = trellis_lane(fmt)
    check.require(lane is not None, f"{fmt}: expected an EXL3 or URTQ1 format")
    try:
        family, _, rate = lane.format_lane(fmt)
        return family, rate
    except ValueError as exc:
        raise check.exception(f"{fmt}: {exc}") from exc


def _leaf_price(fmt, unit, name, compat_profile, tokens, *, check: Contract = _default_check):
    """The rate (None for a native leaf) and shard byte function of a format. Each codec family owns one branch."""
    bias = unit.get("has_bias", False)
    if fmt in pqx_spec.NATIVE_LEAF_FORMATS:
        check.require(compat_profile == pqx_spec.COMPAT_EXTENDED, f"{fmt} requires the extended profile")
        return None, partial(pqx_spec.native_linear_bytes, fmt, has_bias=bias)
    native = urtq_spec.is_urtq_format_name(fmt)
    half = _unit_allows_half_bits(unit, name, native=native, check=check)
    if native:
        check.require(compat_profile == pqx_spec.COMPAT_EXTENDED, f"{fmt} requires the extended profile")
        v11 = URTQ1_QUARTER_RATES_TOKEN in tokens
        try:
            rate = urtq_spec.parse_urtq_format_name(fmt, allow_v11=v11)
        except ValueError as exc:
            raise check.exception(f"{name}: {exc}") from exc
        check.require(half or type(rate) is int, f"{name}: fractional URTQ1 rate disabled")
        if urtq_spec.is_v11_quarter_rate(rate):
            check.require({"lm_head", "mtp", "embed_tokens"}.isdisjoint(name.split(".")), f"{name}: invalid quarter rate")
        return rate, partial(_urtq_shard_bytes, rate=rate, has_bias=bias, name=name, allow_v11=v11, check=check)
    family, q256 = _trellis_format_rate(fmt, check=check)
    if family == exl3_lane.EXTENDED_FAMILY:
        r = extended_assignment_rate(fmt, compat_profile, tokens, check=check)
        check.require(half or not r.mask, f"{name}: fractional PQX rate disabled")
        rate, words = r.k, r.words
    else:
        rate = pqx_spec.validate_exl3_rate(pqx_spec.q256_to_rate(q256), allow_half_bits=half)
        words = int(pqx_spec.TILE * rate)
    return rate, partial(pqx_spec.trellis_linear_bytes, tile_words=words, has_bias=bias)


def _vllm_pqx_layout(layout, fmt, unit, name, routed, i, o, *, rc, rate, v11, check: Contract = _default_check):
    """Resident bytes of one shard on the pinned vllm-pqx runtime, from its contract (principle 14).

    Clean-room ``vllm-pqx`` serves URTQ1, native FP8 E4M3, and BF16 leaves only (zero legacy EXL3/mul1 leaves).
    URTQ1 leaves use the contract's leaf formula with the actual bias item size; routed URTQ1 experts hold each plane
    in a 256 B slab slot with no bias and no resident marker."""
    bias = pqx_runtime.bias_itemsize(unit, rc=rc)
    if urtq_spec.is_urtq_format_name(fmt):
        price, code = ((rc.urtq1_leaf_bytes_k4, urtq_spec.k4_of(rate)) if v11
                       else (rc.urtq1_leaf_bytes, urtq_spec.k2_of(rate)))
        wire = price(i, o, code, bias_itemsize=bias, wire=True)
        if routed:
            check.require(not bias, f"{name}: a routed URTQ1 expert has no bias")
            resident = rc.urtq1_moe_slab_bytes((layout.trellis_bytes, 2 * i, 2 * o))
        else:
            resident = price(i, o, code, bias_itemsize=bias)
        return replace(layout, resident_bytes=resident, disk_bytes=wire)
    if trellis_lane(fmt) is not None:
        raise check.exception(f"{name}: legacy format {fmt!r} is not supported by runtime={PQX_RUNTIME!r}")
    if bias:
        bias_delta = (bias - 2) * o
        return replace(layout, bias_bytes=bias * o,
                       resident_bytes=layout.resident_bytes + bias_delta,
                       disk_bytes=layout.disk_bytes + bias_delta)
    return layout


def _check_native_tp_alignment(fmt, axis, i_l, o_l, name, *, check: Contract = _default_check):
    """P1-15: enforce exact runtime TP shard alignment for native 8-bit formats."""
    if fmt == "FP8_E4M3_BLOCK":
        width = i_l if axis == "row" else o_l
        check.require(width % pqx_spec.PAD_TO == 0,
                      f"{name}: FP8_E4M3_BLOCK {axis} TP shard width {width} must be divisible by {pqx_spec.PAD_TO}")


def _classify_moe_expert_bucket(role_formats, role_shapes, gated):
    """Classify one complete routed expert into Bucket A (trellis), B (NativeFpMoePlan), C (general), or M (Mxfp4MoePlan)."""
    expected_roles = ("gate", "up", "down") if gated else ("up", "down")
    if set(role_formats) != set(expected_roles):
        # Ungated checkpoints may label the single up/gate role as "gate" or "up".
        if not gated and len(role_formats) == 2 and "down" in role_formats:
            pass
        else:
            return None
    fmts = tuple(role_formats.values())
    if all(is_mxl1_format_name(f) for f in fmts):
        return "M"
    if all(trellis_lane(f) is not None for f in fmts):
        return "A"
    if len(set(fmts)) == 1 and fmts[0] in pqx_spec.NATIVE_LEAF_FORMATS:
        fmt = fmts[0]
        if gated and fmt == "FP8_E4M3_BLOCK":
            # P0-1: gated block-FP8 with local intermediate % 128 != 0 routes to Bucket C.
            inter_local = role_shapes["gate"][1]
            if inter_local % pqx_spec.PAD_TO != 0:
                return "C"
        return "B"
    return "C"


def pqx_moe_cohort_overhead(assignment, units, roles, gated, degree, *, include_layer_fixed=True,
                            check: Contract = _default_check):
    """Exact per-rank MoE execution-plan resident overhead for Bucket A (URTQ1), B (NativeFpMoePlan), M (Mxfp4MoePlan) and C (0 B).

    Returns ``(marginal_by_rank, fixed_by_rank, layer_buckets)`` where:
    - ``marginal_by_rank[r]`` sums exact per-expert entries:
        Bucket A: ``48 * roles + 4`` per local URTQ1 expert;
        Bucket B: ``128`` per local native/BF16 expert;
        Bucket M: ``192`` per local MXL1 expert;
        Bucket C: ``0`` bytes.
    - ``fixed_by_rank[r]`` sums per-layer fixed metadata (when ``include_layer_fixed=True``):
        Buckets A and M (each when it has a local expert): ``8 * E_global``;
        Bucket B (when E_B > 0): ``4 * E_global``.
    - ``layer_buckets`` maps ``(layer, rank)`` -> ``{"A": count, "B": count, "C": count, "M": count}``.
    """
    req = _make_pqx_require(check)
    tables = _PLAN_TABLES[3 if gated else 2]
    by_expert = defaultdict(dict)
    shapes_by_expert = defaultdict(dict)
    owners_by_expert = {}
    for name in assignment:
        if name not in roles:
            continue
        layer, expert, proj = roles[name]
        unit = units[name]
        owners = pqx_spec.pqx_owner_ranks(unit, degree, name, require=req) or tuple(range(degree))
        n_ranks = len(owners)
        axis = unit.get("tp_axis", "replicated")
        i_l = unit["in_features"] // n_ranks if (n_ranks > 1 and axis == "row") else unit["in_features"]
        o_l = unit["out_features"] // n_ranks if (n_ranks > 1 and axis == "column") else unit["out_features"]
        by_expert[layer, expert][proj] = assignment[name]
        shapes_by_expert[layer, expert][proj] = (i_l, o_l)
        owners_by_expert[layer, expert] = owners

    marginal = [0] * degree
    fixed = [0] * degree
    layer_buckets = defaultdict(lambda: dict.fromkeys(tables, 0))
    for (layer, expert), r_fmts in by_expert.items():
        bucket = _classify_moe_expert_bucket(r_fmts, shapes_by_expert[layer, expert], gated)
        if bucket is None:
            continue
        owners = owners_by_expert[layer, expert]
        for r in owners:
            layer_buckets[layer, r][bucket] += 1
            marginal[r] += tables[bucket][0]

    if include_layer_fixed:
        global_e = Counter(layer for layer, _ in {role[:2] for role in roles.values()})
        for (layer, r), counts in layer_buckets.items():
            fixed[r] += global_e[layer] * sum(tables[bucket][1] for bucket, n in counts.items() if n)
    return tuple(marginal), tuple(fixed), dict(layer_buckets)


def validate_pqx_assignment(assignment, units, roles, gated, degree, *, compat_profile=PQX_COMPAT_STRICT,
                            must_understand=(), max_buckets_per_layer=None, runtime=None, fused=(),
                            include_moe_tables=False, unified_memory=None, check: Contract = _default_check):
    """Wire and per-rank resident bytes of one assignment. ``runtime="vllm-pqx"`` prices residency from the pinned
    clean-room vllm-pqx contract (URTQ1, native FP8 E4M3, and BF16 leaves only; legacy EXL3 formats fail closed).

    When ``include_moe_tables=True``, adds the exact per-rank tables and maps of the routed plans
    (reconciling to 0 B against ``vllm_pqx.ops.resident_tensors``). Otherwise an MXL1 plan adds only the table entry of each
    expert, because a layer can hold two plans and the binder charges the map of each one once."""
    req = _make_pqx_require(check)
    check.require(runtime in (None, PQX_RUNTIME), f"unknown PQX runtime {runtime!r}")
    pqx_spec.resolve_cohort_capabilities(compat_profile, must_understand)
    tokens = frozenset(must_understand)
    v11 = URTQ1_QUARTER_RATES_TOKEN in tokens
    if runtime:
        rc = runtime_reader(tokens)
    check.require(type(degree) is int and degree > 0, "invalid PQX degree")
    wire, resident = 0, [0] * degree
    projections, stacks, urtq, routed_native = {}, {}, {}, {}
    lattice = MXL1_TOKEN in tokens
    if lattice:
        mxl1.check_experts({n: "mxl1" if is_mxl1_format_name(f) else "urtq1" if urtq_spec.is_urtq_format_name(f) else f
                            for n, f in assignment.items()})
        check.require(compat_profile == pqx_spec.COMPAT_EXTENDED and degree in (1, 2), "MXL1 profile or degree")

    def entry(name, bucket):
        """Without ``include_moe_tables`` the down projection of an MXL1 plan pays the table entry of its expert."""
        return _PLAN_TABLES[3][bucket][0] if lattice and not include_moe_tables and name in roles and roles[name][2] == "down" else 0

    for name, fmt in assignment.items():
        unit = units[name]
        owners = pqx_spec.pqx_owner_ranks(unit, degree, name, require=req)
        ranks = owners or range(degree)
        if unit.get("structure") in pqx_spec.LOOKUP_STRUCTURES:
            check.require(name not in roles, f"{name}: lookup cannot have an expert role")
            if runtime == PQX_RUNTIME:
                check.require(
                    rc.URTQ1_RUNTIME_CONTRACT["dispatch"].get("ring_embedding_scope") == "excluded_from_route_census",
                    f"{name}: pinned runtime contract changed ring_embedding_scope",
                )
            tp_ranks = len(ranks) if unit.get("tp_axis") == "column" else 1
            layout = pqx_spec.pqx_lookup_bytes(name, unit, fmt, unified_memory, tp_ranks=tp_ranks, require=check.require)
            wire += layout.disk_bytes
            for r in ranks:
                resident[r] += layout.resident_bytes
            continue
        if is_mxl1_format_name(fmt):
            mxl1.check_role(name)
            rate = parse_mxl1_format_name(fmt)
            check.require(lattice and not unit.get("has_bias") and not unit.get("bias_bytes")
                          and (type(rate) is int or _unit_allows_half_bits(unit, name, native=True, check=check)),
                          f"{name}: MXL1 token, bias or rate")
            if name in roles:
                check.require(len(ranks) == degree, f"{name}: MXL1 does not support expert parallelism")
                urtq[roles[name]] = fmt
            size, held = mxl1_rank_bytes(unit, rate, ranks, runtime=rc if runtime else None)
            wire += size
            for r, amount in zip(ranks, held, strict=True):
                resident[r] += amount + entry(name, "M")
            continue
        check.require(trellis_lane(fmt) is not None or fmt in pqx_spec.NATIVE_LEAF_FORMATS,
                      f"{name}: expected an EXL3, URTQ1, native or BF16 format")
        rate, price = _leaf_price(fmt, unit, name, compat_profile, tokens, check=check)
        if name in roles and rate is None:
            check.require(fmt in pqx_spec.NATIVE_LEAF_FORMATS, f"{name}: unsupported routed expert format {fmt!r}")
            # P1-15: runtime PqxMixedMoEMethod refuses expert bias.
            check.require(not unit.get("has_bias", False) and not unit.get("bias_bytes", 0),
                          f"{name}: routed native/BF16 expert does not support bias")
            if fmt != "BF16":
                check.require("native_fp8_fp4" in tokens,
                              f"{name}: routed native expert {fmt} requires must_understand token 'native_fp8_fp4'")
        if name in roles:
            check.require(not lattice or urtq_spec.is_urtq_format_name(fmt), "only URTQ1 and MXL1 can share routed layers")
            if rate is None:
                routed_native[roles[name]] = fmt
            elif urtq_spec.is_urtq_format_name(fmt):
                urtq[roles[name]] = rate
            else:
                projections[roles[name]] = rate
            check.require(stacks.setdefault(roles[name][:2], owners) == owners, f"{name}: split PQX stage cohort")
        i, o = unit["in_features"], unit["out_features"]
        axis = unit.get("tp_axis", "replicated")
        check.require(axis in ("row", "column", "replicated"), f"{name}: invalid PQX geometry")
        check.require(owners is None or len(owners) > 1 or axis == "replicated", f"{name}: a single-owner unit must be replicated")
        layout = price(i, o)
        if runtime == PQX_RUNTIME:
            layout = _vllm_pqx_layout(layout, fmt, unit, name, name in roles, i, o, rc=rc, rate=rate, v11=v11, check=check)
        elif unit.get("has_bias", False) and "bias_dtype" in unit:
            check.require(unit["bias_dtype"] in ("FP16", "BF16"),
                          f"{name}: bias_dtype {unit['bias_dtype']!r} requires runtime={PQX_RUNTIME!r}")
        wire += layout.disk_bytes
        i_l, o_l = i, o
        if (n := len(ranks)) > 1 and axis != "replicated":
            check.require((i if axis == "row" else o) % n == 0, f"{name}: uneven PQX partition")
            i_l, o_l = i // n if axis == "row" else i, o // n if axis == "column" else o
            if fmt in pqx_spec.NATIVE_LEAF_FORMATS:
                _check_native_tp_alignment(fmt, axis, i_l, o_l, name, check=check)
            layout = price(i_l, o_l)
            if runtime == PQX_RUNTIME:
                layout = _vllm_pqx_layout(layout, fmt, unit, name, name in roles, i_l, o_l, rc=rc, rate=rate, v11=v11, check=check)
        for r in ranks:
            resident[r] += layout.resident_bytes + entry(name, "A")
    pqx_spec.validate_moe_projection_cohorts(projections, gated=gated, compat_profile=compat_profile,
                                             must_understand=must_understand, max_buckets_per_layer=max_buckets_per_layer)
    # P1-16: per_expert_mixed_k and split_gate_up_k apply strictly to trellis rates (matching urtq_spec & vllm_pqx/spec.py).
    if urtq:
        needed, _, _ = pqx_spec.moe_cohort_tokens(projections | urtq, gated)
        check.require(set(needed) <= tokens, f"routed URTQ1 cohorts require {sorted(needed)}")
    # P1-15: enforce max_buckets_per_layer across ALL routed cohorts (trellis + native + BF16), not just legacy.
    if max_buckets_per_layer is not None and (urtq or routed_native):
        all_routed = projections | urtq | routed_native
        _, all_experts, _ = pqx_spec.moe_cohort_tokens(all_routed, gated)
        fields = ("gate", "up", "down") if gated else ("up", "down")
        layer_sigs = defaultdict(set)
        for (layer, _), row in all_experts.items():
            layer_sigs[layer].add(tuple(row.get(p) for p in fields))
            check.require(len(layer_sigs[layer]) <= max_buckets_per_layer,
                          f"{layer}: routed cohorts exceed max_buckets_per_layer={max_buckets_per_layer}")
    if include_moe_tables and roles:
        marginal, fixed, _ = pqx_moe_cohort_overhead(assignment, units, roles, gated, degree, check=check)
        for r in range(degree):
            resident[r] += marginal[r] + fixed[r]
    return wire, tuple(resident)


def urtq1_moe_plan_tables(units, roles, gated, degree, runtime=None, *, must_understand=(), check: Contract = _default_check):
    """``first_use`` identities of each routed layer: the ``Urtq1MoePlan`` device tables on each owning rank.

    With the MXL1 token each expert pays its own table entry, and a layer has two identities on each rank: the global expert
    map of ``Urtq1MoePlan`` and that of ``Mxfp4MoePlan``. Each one is charged
    once, and only when an option of that layer selects an expert of its plan (``moe_plan_table``). Their kind is not
    ``family``, so no checkpoint price depends on them. On the pinned vllm-pqx runtime each MoE layer owns one exact
    contiguous slab sized to the sum of 256 B aligned plane slots (0 B base slack, no shared-slab cap), so layers of
    any size price cleanly with no multi-slab refusal."""
    req = _make_pqx_require(check)
    experts = defaultdict(dict)
    for name, (layer, expert, _) in roles.items():
        owners = pqx_spec.pqx_owner_ranks(units[name], degree, name, require=req) or tuple(range(degree))
        experts[layer].setdefault(expert, set()).update(owners)
    tables, roles_n = {}, 3 if gated else 2
    price = urtq_spec.moe_plan_table_bytes
    if experts and runtime == PQX_RUNTIME:
        rc = runtime_reader(must_understand)
        price = rc.urtq1_moe_table_bytes
    lattice = MXL1_TOKEN in must_understand
    if lattice:
        price = lambda n, roles, total: 8 * total if n else 0
    for layer, owners in experts.items():
        total, local = len(owners), [sum(r in ranks for ranks in owners.values()) for r in range(degree)]
        check.require(not lattice or runtime != PQX_RUNTIME or all(
            rc.dsv41_moe_table_bytes(n, 0, total, mxl1=total - n)
            == urtq_spec.moe_plan_table_bytes(n, 3, total) + mxl1.mxl1_moe_table_bytes(total - n, total) for n in (0, 1, total)),
            f"{layer}: MoE plan tables differ from the runtime")
        tables[layer] = {("table", r, moe_plan_table(codec, layer)): (0, tuple(price(n, roles_n, total) if q == r else 0 for q in range(degree)))
                         for codec in (("URTQ1", "MXL1") if lattice else ("URTQ1",)) for r, n in enumerate(local) if n}
    return tables


def _pqx_fixed_bytes(fixed, *, units=None, check: Contract = _default_check):
    """A lookup can leave the memory type unspecified. Only an explicit false admits host placement."""
    if units and "unified_memory" in fixed and fixed["unified_memory"] is None and any(
            u.get("structure") in pqx_spec.LOOKUP_STRUCTURES for u in units.values()):
        fixed = {k: v for k, v in fixed.items() if k != "unified_memory"}
    totals = pqx_spec.pqx_fixed_bytes(fixed, require=_make_pqx_require(check))
    if units:
        pqx_spec.check_lookup_ownership(units, fixed, require=check.require)
    return totals


def _mixed_native_layers(menus, roles):
    """Routed layers that offer a native format: their experts execute in URTQ1, native and general buckets."""
    return {roles[n][0] for menu in menus for o in menu for n, f in o.assignment.items()
            if n in roles and f in pqx_spec.NATIVE_LEAF_FORMATS}


def _check_pqx_option(o, mixed_layers, units, roles, gated, degree, *, runtime, check: Contract = _default_check, **policy):
    """Verify the declared bytes of one block option and return its execution buckets by ``(layer, rank)``.

    The binder and the promotion gate share this check. In a mixed layer the resident bytes include the plan entries
    of each expert, so a block must hold all roles of each expert that it touches."""
    wire, resident = validate_pqx_assignment(o.assignment, units, roles, gated, degree, runtime=runtime,
                                             check=check, **policy)
    seen = defaultdict(set)
    for n in o.assignment:
        if n in roles and roles[n][0] in mixed_layers:
            seen[roles[n][:2]].add(roles[n][2])
    buckets = {}
    if seen:
        for (layer, expert), found in seen.items():
            check.require(len(found) == (3 if gated else 2),
                          f"{layer}.experts.{expert}: mixed native/trellis MoE must group all expert roles in one block")
        marginal, _, buckets = pqx_moe_cohort_overhead(o.assignment, units, roles, gated, degree,
                                                       include_layer_fixed=False, check=check)
        resident = tuple(a + b for a, b in zip(resident, marginal))
    check.require((o.wire_bytes, tuple(o.resident_bytes)) == (wire, resident), "PQX wire or resident bytes differ")
    return buckets


@pricing_scope()
def pqx_schedule_info(schedule, *, verify_options: bool = False, check: Contract = _default_check,
                      option_from_json=PqxBlockOption.from_json) -> PqxScheduleInfo:
    """Parse and validate a pinned PQX schedule; optionally verify every block option's wire/resident bytes."""
    req = _make_pqx_require(check)
    check.require(isinstance(schedule, Mapping), "PQX schedule must be a JSON object")
    check.require(schedule["lane"] == "pqx" and schedule["byte_scope"] == PQX_BYTE_SCOPE, "wrong PQX scope")
    if "decode_always_a16" in schedule:
        check.require(schedule["decode_always_a16"] is True, "decode_always_a16 must be true when present")
    units, gated = schedule["units"], schedule.get("gated", True)
    compat_profile, must_understand, max_buckets, mixed_ok = pqx_schedule_policy(schedule, check=check)
    fused = tuple(tuple(g["members"]) for g in schedule.get("fused_groups", ()))
    cohorts_raw, roles = pqx_cohorts(units, gated, compat_profile=compat_profile, must_understand=must_understand,
                                     fused=fused, check=check)
    cohorts = tuple(tuple(g) for g in cohorts_raw)
    # Tables and the memory model live only in "fixed"; the top-level totals must restate its prices.
    check.require(not {"tables", "unified_memory", "embedding", "ngram"} & schedule.keys(),
                  "top-level PQX fixed table or memory declaration")
    fixed = schedule["fixed"]
    unified_memory = fixed.get("unified_memory")
    wire, resident = _pqx_fixed_bytes(fixed, units=units, check=check)
    totals = schedule["fixed_wire"], schedule["fixed_resident"]
    check.require(type(totals[0]) is int and isinstance(totals[1], (list, tuple)) and all(type(n) is int for n in totals[1])
                  and (totals[0], tuple(totals[1])) == (wire, resident), "PQX fixed bytes differ")
    degree = len(resident)
    if "partition" in schedule:
        pqx_spec.pqx_check_partition(schedule["partition"], units, degree)
    if "release_topology" in schedule:
        check_expert_owners(units, roles, schedule["release_topology"])
    menus = tuple(tuple(map(option_from_json, menu)) for menu in schedule["blocks"])
    check.require(menus and all(menus), "empty PQX menu")
    owners: dict[str, int] = {}
    for i, menu in enumerate(menus):
        members = menu[0].assignment.keys()
        check.require(bool(members) and all(o.assignment.keys() == members for o in menu),
                      "PQX block options differ in member roster")
        for n in members:
            check.require(len(members) == 1 or units.get(n, {}).get("structure") not in pqx_spec.LOOKUP_STRUCTURES,
                          f"{n}: lookup requires its own PQX block")
            check.require(n not in owners, f"{n}: appears in multiple PQX blocks")
            owners[n] = i
    check.require(owners.keys() == units.keys(), "PQX schedule differs from the unit roster")
    if mixed_ok and max_buckets is not None:
        layer_owners = {}
        for name, (layer, _, _) in roles.items():
            check.require(layer_owners.setdefault(layer, owners[name]) == owners[name],
                          "max_buckets_per_layer requires whole-layer MoE blocks")
    check.require(all(len({(owners[n], pqx_spec.pqx_owner_ranks(units[n], degree, n)) for n in group}) == 1
                      for group in cohorts), "split PQX cohort")
    stack_owners = defaultdict(dict)
    for name, (stack, expert, _) in roles.items():
        ranks = pqx_spec.pqx_owner_ranks(units[name], degree, name, require=req)
        check.require(stack_owners[stack].setdefault(expert, ranks) == ranks, f"{name}: split PQX stage cohort")
    for stack, by_expert in stack_owners.items():  # One owner for the stack, or equal expert ranges in rank order (EP).
        ids = sorted(by_expert)
        check.require(len(set(by_expert.values())) == 1 or len(ids) % degree == 0 and all(
            by_expert[e] == (i * degree // len(ids),) for i, e in enumerate(ids)), f"{stack}: split PQX stage cohort")
    runtime = schedule.get("runtime")
    check.require(runtime in (None, PQX_RUNTIME), f"unknown PQX runtime {runtime!r}")
    # A placed, partitioned or multi-rank schedule binds its whole fixed declaration into the scope.
    placed = ({"tables", "unified_memory"} & schedule["fixed"].keys() or "partition" in schedule or degree > 1
              or any({"rank", "ranks"} & unit.keys() for unit in units.values()))
    scope = units
    if compat_profile != PQX_COMPAT_STRICT or must_understand or max_buckets is not None or placed or fused or runtime:
        scope = dict(units=units, compat_profile=compat_profile, must_understand=sorted(set(must_understand)),
                     max_buckets_per_layer=max_buckets) | ({"fused_groups": [list(g) for g in fused]} if fused else {})
        if "codec_family" in schedule:
            check.require(MXL1_TOKEN in must_understand and isinstance(schedule["codec_family"], dict), "invalid codec family map")
            scope["codec_family"] = schedule["codec_family"]
        if runtime:
            from .pqx_runtime import PIN, PIN_V2, PIN_MXL1
            scope |= {"runtime": runtime, "runtime_contract_sha256": PIN["contract_sha256"]}
            if MXL1_TOKEN in must_understand:
                scope["mxl1_runtime"] = PIN_MXL1
            if URTQ1_QUARTER_RATES_TOKEN in must_understand:
                scope["runtime_contract_v2_sha256"] = PIN_V2["contract_sha256"]
    if placed:
        scope |= {k: schedule[k] for k in ("fixed", "partition", "release_topology") if k in schedule}
    scope_digest = DIRECT_ASCII_STRICT.sha256(scope)
    by_unit: dict[str, set[str]] = {n: set() for n in units}
    mixed_layers = _mixed_native_layers(menus, roles)
    for menu in menus:
        for o in menu:
            if verify_options:
                _check_pqx_option(o, mixed_layers, units, roles, gated, degree, runtime=runtime, fused=fused,
                                  compat_profile=compat_profile, must_understand=must_understand,
                                  max_buckets_per_layer=max_buckets, unified_memory=unified_memory, check=check)
            for n, fmt in o.assignment.items():
                if "codec_family" in schedule and n in roles:
                    q = urtq_spec.quantized_format_q256(fmt, allow_v11=URTQ1_QUARTER_RATES_TOKEN in must_understand)
                    check.require((is_mxl1_format_name(fmt) or urtq_spec.is_urtq_format_name(fmt))
                                  and schedule["codec_family"].get(str(q)) == fmt.partition("_")[0], f"{n}: routed codec differs from menu")
                by_unit[n].add(fmt)
    unit_formats = {n: frozenset(fmts) for n, fmts in by_unit.items()}
    offered_formats = frozenset().union(*unit_formats.values())
    escapes = schedule.get("row_collapse_escapes", {})
    check.require(isinstance(escapes, Mapping) and all(isinstance(cells, Mapping) and cells and n in units
                                                       and unit_formats[n].isdisjoint(cells) for n, cells in escapes.items()),
                  "row_collapse_escapes names an unknown unit or a cell that the unit still offers")
    for fmt in offered_formats | frozenset().union(*escapes.values()):
        if is_mxl1_format_name(fmt):
            check.require(MXL1_TOKEN in must_understand, "missing MXL1 token")
            parse_mxl1_format_name(fmt)
        if urtq_spec.is_urtq_format_name(fmt):
            urtq_spec.parse_urtq_format_name(fmt, allow_v11=URTQ1_QUARTER_RATES_TOKEN in must_understand)
    return PqxScheduleInfo(
        units=units, gated=gated, compat_profile=compat_profile, must_understand=tuple(must_understand),
        max_buckets_per_layer=max_buckets, mixed_ok=mixed_ok, fused=fused, cohorts=cohorts, roles=roles,
        fixed_wire=wire, fixed_resident=resident, degree=degree, runtime=runtime, menus=menus,
        scope_digest=scope_digest, unit_formats=unit_formats, offered_formats=offered_formats,
        escaped_formats=frozenset().union(*escapes.values()), unified_memory=unified_memory,
    )


def pqx_assignment_payload_bytes(assignment: Mapping[str, str], info: PqxScheduleInfo, *,
                                 check: Contract = _default_check) -> int:
    """Exact ``PQX_BYTE_SCOPE`` wire bytes of a complete PQX assignment under a validated schedule."""
    check.require(assignment.keys() == info.units.keys(), "PQX assignment differs from the schedule unit roster")
    wire, _ = validate_pqx_assignment(
        assignment, info.units, info.roles, info.gated, info.degree,
        compat_profile=info.compat_profile, must_understand=info.must_understand,
        max_buckets_per_layer=info.max_buckets_per_layer, runtime=info.runtime, fused=info.fused,
        unified_memory=info.unified_memory, check=check,
    )
    return info.fixed_wire + wire
