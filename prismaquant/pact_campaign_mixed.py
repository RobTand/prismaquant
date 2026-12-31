"""Bind campaign wire records to physical roles and modeled schedule options."""
from collections import defaultdict
from dataclasses import asdict, replace
from fractions import Fraction
from itertools import product
from pathlib import Path

from .pqx_spec import is_mul1_ring_ple_format_name
from .pact_campaign_io import require
from .pact_campaign_plan import assignment_tag
from .pact_embedding import (
    HOST_BF16_FORMAT, embedding_menu, lookup_bytes, lookup_cost, lookup_wire_bytes, lookup_world_bytes,
    lookup_world_host_bytes, rank_bytes, stock_lookup_owners,
)
from .pact_exact_v2 import exact_column
from .pact_v2_block import BlockOption, OperatorUse
from .pact_v2_binder import PQX_COMPAT_STRICT, pqx_cohorts, validate_pqx_assignment
from .fused_tuple_pruner import prune_dominated_tuples
from .pact_campaign_roles import modeled_roles_digest


def pqx_codec(fmt):
    """The codec of a PQX leaf format: ``urtq1``, ``rtq1`` (extended legacy), ``mul1`` or a native name.

    Preserves ``fp8_e4m3_block`` distinct from channel ``fp8_e4m3`` so block and channel FP8 never share
    measurement keys, dominance pruning buckets, or fused group residuals (P1-14)."""
    if is_mul1_ring_ple_format_name(fmt):
        return "mul1_ring"
    if fmt.startswith("MXL1_"):
        return "mxl1"
    if fmt.startswith("URTQ1_"):
        return "urtq1"
    if fmt.startswith("EXL3_EXT_"):
        return "rtq1"
    if fmt.startswith("EXL3_"):
        return "mul1"
    if fmt == "FP8_E4M3_BLOCK":
        return "fp8_e4m3_block"
    return fmt.lower()


def codec_set(formats):
    return "+".join(sorted({pqx_codec(f) for f in formats}))


TIMING_BINDING = ("site", "workload", "silicon", "image")


def fused_group_timing(group, serving_target):
    """The signed whole-group residual of a fused group in ms per codec set, or ``{}`` when it is unmeasured.

    A measured group names its site and the workload, silicon and image of the serving target; its ``psi_us`` rows
    convert from microseconds to milliseconds exactly once, here."""
    require(set(group) <= {"members", "psi_us", "psi_energy_mJ", *TIMING_BINDING}, f"fused group fields {sorted(group)}")
    if "psi_us" not in group:
        return {}
    require(all(group.get(k) for k in TIMING_BINDING) and serving_target is not None
            and all(group[k] == serving_target.get(k) for k in TIMING_BINDING[1:]),
            f"{group['members']}: psi_us must bind its site and the serving target's workload, silicon and image")
    return {codecs: {phase: Fraction(us) / 1000 for phase, us in row.items()} for codecs, row in group["psi_us"].items()}


def _fused_tuples(members, costs, price, admitted):
    """Whole tuples of a fused group in declared member order that the runtime admits as one stacked launch.

    Within one codec, a member format that another of the same codec dominates is dropped first: the swap keeps the
    tuple's codec order and set, so its admission and group residual, and stays exact."""
    menus = []
    for member in members:
        by_codec = defaultdict(list)
        for fmt in sorted(costs[member]):
            by_codec[pqx_codec(fmt)].append(fmt)
        menus.append([f for fmts in by_codec.values() for f in prune_dominated_tuples(fmts, lambda f, m=member: price(m, f))])
    return [dict(zip(members, choice)) for choice in product(*menus) if admitted(tuple(map(pqx_codec, choice)))]


def pqx_block_options(units, costs, *, gated, degree, phase_ms, compat_profile=PQX_COMPAT_STRICT, must_understand=(),
                       fused_groups=(), runtime=None, serving_target=None, unified_memory=None):
    """Intersect exact format names so each cohort shares the family, rate and mask.

    A fused group lists whole member tuples (E-tuple) in its declared physical order, limited to the codec tuples the
    pinned vllm-pqx runtime admits as one stacked launch (``stacked_codec_set_admitted``). Each option is the sum of
    isolated member times plus the measured signed residual of its codec set, bound to the group's site and the
    serving target. A codec set with no measured residual is admitted only on capacity phases (latency UNMEASURED).
    Dominated tuples are removed after the admission filter, which keeps every capped optimum."""
    fused = {tuple(g["members"]): fused_group_timing(g, serving_target) for g in fused_groups}
    if fused:
        from .pqx_runtime import contract_v2, stacked_admitted
        from .urtq_names import URTQ1_QUARTER_RATES_TOKEN
        if URTQ1_QUARTER_RATES_TOKEN in must_understand:
            stacked_admitted = contract_v2().stacked_codec_set_admitted
    policy = dict(compat_profile=compat_profile, must_understand=must_understand)
    groups, roles = pqx_cohorts(units, gated, fused=tuple(fused), **policy)
    policy |= dict(runtime=runtime, fused=tuple(fused), unified_memory=unified_memory)
    zero, priced = (0,) * degree, {}

    def price(assignment):
        """The bytes of an option. Two experts, or two dense units, of equal content have equal bytes, so each content is priced once."""
        if (len({roles[n][:2] if n in roles else n for n in assignment}) > 1
                or any(units[n].get("structure") == "embed_tokens" for n in assignment)):
            return validate_pqx_assignment(assignment, units, roles, gated, degree, **policy)
        key = tuple((repr(sorted(units[n].items())), n in roles and roles[n][2], fmt) for n, fmt in assignment.items())
        if key not in priced:
            priced[key] = validate_pqx_assignment(assignment, units, roles, gated, degree, **policy)
        return priced[key]

    def member_price(member, fmt):
        wire, resident = price({member: fmt})
        times = costs[member][fmt].get("phase_ms", phase_ms)
        return (Fraction(costs[member][fmt]["b2"]), wire, *resident, *(Fraction(times[p]) for p in sorted(times)))

    for members in groups:
        key = tuple(members)
        tuples = (_fused_tuples(key, costs, member_price, stacked_admitted) if key in fused else
                  [dict.fromkeys(members, fmt) for fmt in sorted(set.intersection(*(set(costs[n]) for n in members)))])
        menu = []
        for assignment in tuples:
            wire, resident = price(assignment)
            rows = [costs[n][assignment[n]] for n in members]
            times = [row.get("phase_ms", phase_ms) for row in rows]
            require(times[0] and all(t.keys() == times[0].keys() for t in times), "different PQX workload phases")
            source = "isolated"
            if key in fused and (psi := fused[key].get(codec_set(assignment.values()))) is not None:
                require(psi.keys() == times[0].keys(), f"{key}: psi_us phases differ")
                times, source = [*times, psi], "measured_whole_tuple"
            require(key not in fused or source != "isolated" or set(times[0]) == {"capacity"},
                    f"{key}: no measured psi_us for {codec_set(assignment.values())}")
            durations = {}
            for p in times[0]:
                ticks, scale = exact_column(t[p] for t in times)
                durations[p] = Fraction(sum(ticks), scale)
                require(durations[p] >= 0 and min(ticks[:len(rows)]) >= 0, "negative PQX duration")
            loss = sum(Fraction(row["b2"]) for row in rows)
            menu.append(BlockOption(assignment, loss, wire, durations, (), resident, zero, zero, time_source=source))
        if key in fused:
            menu = prune_dominated_tuples(menu, lambda o: (Fraction(o.loss), o.wire_bytes, *o.resident_bytes,
                                                    *(Fraction(o.phase_ms[p]) for p in sorted(o.phase_ms))))
        require(menu, f"no admitted PQX option for {members}")
        yield [asdict(o) for o in menu]


def replay_energy(assignment, costs, fused_groups=()):
    """Per-point energy by exact replay: member ``energy_mJ`` rows plus each fused group's measured signed residual
    ``psi_energy_mJ`` of its codec set, per phase. A missing row is UNMEASURED, never zero."""
    total = defaultdict(Fraction)
    for name, fmt in assignment.items():
        row = costs[name][fmt].get("energy_mJ")
        require(row is not None, f"{name}/{fmt}: energy UNMEASURED")
        for phase, mj in row.items():
            total[phase] += Fraction(mj)
    for group in fused_groups:
        members = tuple(group["members"])
        if set(members) <= assignment.keys():
            row = group.get("psi_energy_mJ", {}).get(codec_set(assignment[m] for m in members))
            require(row is not None, f"{members}: group energy UNMEASURED")
            for phase, mj in row.items():
                total[phase] += Fraction(mj)
    return dict(total)


def require_producer_catalog(receipt, ref):
    bound = receipt.evidence.get("producer_catalog")
    require(bound and bound.sha256 == ref["sha256"], "TP producer catalog differs from Stage 2 evidence")


def wire_cells(module, info, block, specs, catalog, costs, wire, blobs, *, directory=Path("."), degree=1, anchor_ranks=None):
    raise ValueError("legacy fused frames are retired. Use PQX block options")


def modeled_frame(option, members, cells, headers, source_module, degree, *, default_k=16):
    raise ValueError("a modeled frame cannot replace a measured PQX option")


def frame_key(module, members, assignment):
    return f"{assignment_tag([assignment[m] for m in members])}/{module}"


def lookup_prices(emb, receipt, costs, catalog, unified_memory=None):
    """Bind each lookup to the same captured stock slots. Only the weight and its size vary.

    A discrete GPU can keep a raw lookup in pinned host RAM."""
    owner = emb["owner"]
    degree, tp = receipt.scope.tensor_parallel, len(rank_bytes(emb, emb["reference_format"]))
    lookup = {k: emb[k] for k in ("owner", "shape", "runtime_module", "reference_format")}
    if tp != degree:
        lookup["tensor_parallel"] = tp
    require(costs[owner].keys() == set(emb["formats"]), "incomplete embedding B2 prices")
    require("wire_health" not in lookup_cost(costs, emb, emb["reference_format"]),
            f"{owner}: reference format failed wire_health")
    formats = [f for f in embedding_menu(emb, unified_memory) if "wire_health" not in lookup_cost(costs, emb, f)]
    require(formats, f"{owner}: every candidate format failed wire_health")
    if HOST_BF16_FORMAT in formats:  # The binder admits a host lookup only on this verified discrete topology.
        lookup.update(unified_memory=False,
                      host_resident_bytes_by_rank=list(lookup_world_host_bytes(lookup, HOST_BF16_FORMAT, degree)))
    owners = stock_lookup_owners(receipt, lookup)
    lookup["blob_bytes"] = {}
    uses = tuple(OperatorUse(k, m, (owner,)) for k, m in owners)
    zero = [0] * degree
    frames, menu = {}, []
    for fmt in formats:
        cost = lookup_cost(costs, emb, fmt)
        require(rank_bytes(emb, fmt) == lookup_bytes(fmt, emb["shape"], tp) and cost["shape"] == emb["shape"],
                "embedding resident bytes or B2 shape differ from plan")
        ranks = list(lookup_world_bytes(lookup, fmt, degree))
        frame = dict(container_bytes=lookup_wire_bytes(fmt, emb["shape"], None), source_sha256=receipt.scope.checkpoint_sha256)
        if fmt == HOST_BF16_FORMAT:
            frame["lookup_host_resident"] = lookup["host_resident_bytes_by_rank"]
        frames[f"{fmt}/{owner}"] = dict(frame, lookup_resident=ranks)
        menu.append(BlockOption({owner: fmt}, cost["b2"], frame["container_bytes"], dict.fromkeys(receipt.scope.phases, 0),
                                uses, ranks, zero, zero, time_source="embedding_lookup_v1"))
    return lookup, owners, menu, frames
