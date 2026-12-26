"""Bind campaign wire records to physical roles and modeled schedule options."""
from collections import defaultdict
from dataclasses import asdict, replace
from fractions import Fraction
from functools import cache
from itertools import groupby, product
from pathlib import Path

from .activation_operators import family_default_scale_group_k, validate_routed_formats
from .digests import file_sha256hex, is_sha256hex
from .pact_campaign_io import catalog_roles, require, role_digest
from .pact_campaign_plan import assignment_tag, embedding_format_entry, format_entry
from .pact_embedding import (
    HOST_BF16_FORMAT, embedding_menu, has_variable_resident_bytes, is_raw_embedding_format, lookup_bytes, lookup_cost,
    lookup_wire_bytes, lookup_world_bytes, lookup_world_host_bytes, rank_bytes, recipe_states_format, stock_lookup_owners,
)
from .pact_exact_v2 import exact_column
from .pact_v2_block import BlockOption, OperatorUse
from .pact_v2_binder import PQX_COMPAT_STRICT, pqx_cohorts, validate_pqx_assignment
from .fused_tuple_pruner import prune_dominated_tuples
from .pact_wire_catalog import stored_bytes
from .pact_campaign_roles import modeled_roles_digest, role_expert_metadata, role_shape


def pqx_codec(fmt):
    """The codec of a PQX leaf format: ``urtq1``, ``rtq1`` (extended legacy), ``mul1`` or a native name.

    Preserves ``fp8_e4m3_block`` distinct from channel ``fp8_e4m3`` so block and channel FP8 never share
    measurement keys, dominance pruning buckets, or fused group residuals (P1-14)."""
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
                       fused_groups=(), runtime=None, serving_target=None):
    """Intersect exact format names so each cohort shares the family, rate and mask.

    A fused group lists whole member tuples (E-tuple) in its declared physical order, limited to the codec tuples the
    pinned vllm-pqx runtime admits as one stacked launch (``stacked_codec_set_admitted``). Each option is the sum of
    isolated member times plus the measured signed residual of its codec set, bound to the group's site and the
    serving target. A codec set with no measured residual is admitted only on capacity phases (latency UNMEASURED).
    Dominated tuples are removed after the admission filter, which keeps every capped optimum."""
    fused = {tuple(g["members"]): fused_group_timing(g, serving_target) for g in fused_groups}
    if fused:
        from .pqx_runtime import stacked_admitted
    policy = dict(compat_profile=compat_profile, must_understand=must_understand)
    groups, roles = pqx_cohorts(units, gated, fused=tuple(fused), **policy)
    policy |= dict(runtime=runtime, fused=tuple(fused))
    zero, priced = (0,) * degree, {}

    def price(assignment):
        """The bytes of an option. Two experts, or two dense units, of equal content have equal bytes, so each content is priced once."""
        if len({roles[n][:2] if n in roles else n for n in assignment}) > 1:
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


def campaign_mixed_specs(raw, planned, order):
    """Resolve indices in plan order before pricing blocks in measured order."""
    blocks = [b.module for b in planned.blocks] if planned else order
    result = {}
    for key, value in raw.items():
        module = key
        if key not in blocks:
            index = int(key)
            require(str(index) == key and 0 <= index < len(blocks), "invalid mixed spec block")
            module = blocks[index]
        i = order.index(module)
        require(i not in result, "duplicate mixed spec block")
        from .pact_v2_mixed_domain import mixed_spec_from_json
        result[i] = tuple(map(mixed_spec_from_json, value if isinstance(value, list) else [value]))
        require(result[i], "empty mixed spec")
    return result


def check_anchor_roles(info, choices, catalog, template):
    """Check each measured wire slice, including the header on each routed projection."""
    from tessera.fused_frame import frame_bytes
    roles = info["roles"]
    def geometry(rows):
        return [{k: v for k, v in role_shape(r).items() if k != "scale_group_k"} for r in rows]

    require(geometry(roles) == geometry(template["roles"]),
            "captured wire geometry differs between anchors")
    for (unit, fmt), (_, group) in zip(choices.items(), groupby(roles, key=lambda r: r["tensor"]), strict=True):
        records = catalog_roles(catalog, fmt, unit)
        for role, record in zip(group, records, strict=True):
            header = frame_bytes((role["role"],)) if "source_layout" in info else 0
            require(role["blob_bytes"] == header + stored_bytes(record)
                    and role["cached_blob_sha256"] == record["blob_sha256"],
                    f"catalog differs from measured wire role {unit}/{fmt}/{role['role']}")


def require_producer_catalog(receipt, ref):
    bound = receipt.evidence.get("producer_catalog")
    require(bound and bound.sha256 == ref["sha256"], "TP producer catalog differs from Stage 2 evidence")


def wire_cells(module, info, block, specs, catalog, costs, wire, blobs, *, directory=Path("."), degree=1, anchor_ranks=None):
    """Read each catalog cell once. Anchor container lengths check the framing basis."""
    from tessera.fused_frame import frame_bytes

    @cache
    def verify(path, size, digest):
        total = 0
        def count(chunk):
            nonlocal total
            total += len(chunk)
        try:
            actual = file_sha256hex(directory / path, consume=count)
        except FileNotFoundError:
            return False
        require(actual == digest and total == size, "producer blob size or digest differs from catalog")
        return True

    members = block.members
    groups = [list(rows) for _, rows in groupby(info["roles"], key=lambda r: r["tensor"])]
    names = tuple(tuple(r["role"] for r in roles) for roles in groups)
    from .pact_v2_mixed_domain import DenseMixedSpec
    for spec in specs:
        if isinstance(spec, DenseMixedSpec):
            expected = spec.member_wire_roles or tuple((name,) for name in spec.role_names)
            require(names == expected, f"{module}: dense spec differs from producer wire role order")
    routed = "source_layout" in info
    headers = [frame_bytes(group) for group in names] if routed else [frame_bytes(sum(names, ()))]
    cells = {}
    measured = []
    for tag, fmt in block.candidate_formats:
        records = []
        for unit, group in zip(members, groups, strict=True):
            parts = catalog_roles(catalog, fmt, unit, verify=verify)
            cost = costs[unit][fmt]
            require(len(parts) == len(group) and list(cost["shape"]) == [sum(r["rows"] for r in group), group[0]["cols"]]
                    and cost["wire_sha256"] == role_digest([r["source_wire_sha256"] for r in parts]),
                    f"catalog or B2 differs for {unit}/{fmt}")
            blobs[unit, fmt] = sum(map(stored_bytes, parts))
            records.extend(parts)
        size = sum(headers) + sum(blobs[m, fmt] for m in members)
        if (module, fmt) in wire:
            require(wire[module, fmt] == size, f"{module}/{fmt}: catalog differs from measured frame")
            measured.append((tag, fmt))
        wire[module, fmt] = size
        local = []
        if degree > 1:
            for record in records:
                cuts = record.get("rank_blob_bytes")
                require(isinstance(cuts, list) and len(cuts) == degree and all(type(n) is int and n > 0 for n in cuts),
                        "incomplete producer rank cuts")
            local = list(zip(*(r["rank_blob_bytes"] for r in records), strict=True))
        if local and (tag, fmt) in measured:
            require({i: sum(rank) + sum(headers) for i, rank in enumerate(local)} == anchor_ranks[f"{fmt}/{module}"],
                    f"{module}/{fmt}: catalog differs from captured rank frames")
        entry = format_entry(fmt)
        start = 0
        for i, (unit, group) in enumerate(zip(members, groups, strict=True)):
            parts = records[start:start+len(group)]
            rows = [role_shape(r) | dict(q256=entry["q256"],
                                         cached_blob_sha256=v["blob_sha256"], blob_bytes=stored_bytes(v))
                    for r, v in zip(group, parts, strict=True)]
            for row, record in zip(rows, parts, strict=True):
                group_k = record.get("identity", {}).get("recipe", {}).get("scale_group_k")
                row.pop("scale_group_k", None)
                if entry["grid"] == "E4M3":
                    require(group_k == entry.get("scale_group_k") and (group_k is None or type(group_k) is int),
                            f"{unit}/{fmt}: catalog scale_group_k differs")
                elif "scale_group_k" in entry:
                    require((16 if group_k is None else group_k) == entry["scale_group_k"],
                            f"{unit}/{fmt}: catalog scale_group_k differs")
                    group_k = entry["scale_group_k"]
                if group_k is not None:
                    row["scale_group_k"] = group_k
            if routed:
                rows[0]["blob_bytes"] += headers[i]
            cells[unit, fmt] = rows, ([sum(rank[start:start+len(group)]) for rank in local] if local else [])
            start += len(group)
    return replace(block, candidate_formats=tuple(measured)), cells, headers


def modeled_frame(option, members, cells, headers, source_module, degree, *, default_k=16):
    assignment = option.assignment
    rows, local = [], [sum(headers)] * degree
    projections = defaultdict(int)
    for unit in members:
        parts, rank_sizes = cells[unit, assignment[unit]]
        rows.extend(parts)
        if degree > 1:
            require(len(rank_sizes) == degree and all(type(n) is int and n > 0 for n in rank_sizes),
                    f"incomplete producer rank cuts for {unit}")
            local = [a + b for a, b in zip(local, rank_sizes, strict=True)]
    if "expert" in rows[0]:
        from tessera.expert_classes import inverse_expert_ids
        validate_routed_formats(tuple(assignment[m] for m in members))
        declared = any("scale_group_k" in role for role in rows)
        family = assignment[members[0]].split("_R")[0]
        default_k = family_default_scale_group_k(family, default_k)
        metadata = role_expert_metadata(rows, family=family, default_k=default_k)
        storage = inverse_expert_ids(metadata["expert_ids"])
        for i, role in enumerate(rows):
            expert = role["expert"]
            slot = storage[expert]
            prefix = f"{source_module}.{expert}."
            require(role["tensor"].startswith(prefix), "routed tensor differs from source stack")
            projection = role["tensor"].removeprefix(prefix).removesuffix(".weight")
            rows[i] = role | dict(storage_expert=slot, wire=f"{source_module}.{slot}.{projection}.wire")
            if declared and default_k is not None:
                rows[i].setdefault("scale_group_k", default_k)
            projections[role["role"]] += role["blob_bytes"]
        size = sum(projections.values())
    else:
        size = headers[0] + sum(r["blob_bytes"] for r in rows)
    require(size == option.wire_bytes, "modeled schedule and catalog frame differ")
    return dict(container_bytes=size, projections=dict(projections), roles_sha256=modeled_roles_digest(rows)), (
        [size] if degree == 1 else local)


def frame_key(module, members, assignment):
    return f"{assignment_tag([assignment[m] for m in members])}/{module}"


def lookup_prices(emb, receipt, costs, catalog, unified_memory=None):
    """Bind each lookup to the same captured stock slots. Only the weight and its size vary.

    The plan sizes each lookup for its TP degree. Each EP group of the Stage 2 world holds one copy.
    On a discrete GPU the raw lookup can also stay in pinned host RAM: 0 CUDA bytes, the raw B2 and wire.
    An MCW1 kind 1 lookup is priced by the carries that Stage 1 encoded, not by its Stage 0 rate target."""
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
    records = {}
    for fmt in formats:
        if not is_raw_embedding_format(fmt):
            records[fmt], = catalog_roles(catalog, fmt, owner)
    if carries := {fmt: record["frame"].get("carry_blob_bytes_by_rank") for fmt, record in records.items()
                   if has_variable_resident_bytes(fmt)}:
        require(None not in carries.values(), "an MCW1 kind 1 wire needs the carry bytes that Stage 1 encoded")
        lookup["carry_blob_bytes_by_rank"] = carries
    owners = stock_lookup_owners(receipt, lookup)
    lookup["blob_bytes"] = blobs = {}
    uses = tuple(OperatorUse(k, m, (owner,)) for k, m in owners)
    zero = [0] * degree
    frames, menu = {}, []
    for fmt in formats:
        cost = lookup_cost(costs, emb, fmt)
        require(rank_bytes(emb, fmt) == lookup_bytes(fmt, emb["shape"], tp) and cost["shape"] == emb["shape"],
                "embedding resident bytes or B2 shape differ from plan")
        carry = lookup.get("carry_blob_bytes_by_rank", {}).get(fmt)
        ranks = list(lookup_world_bytes(lookup, fmt, degree, carry_blob_bytes_by_rank=carry))
        if is_raw_embedding_format(fmt):
            frame = dict(container_bytes=lookup_wire_bytes(fmt, emb["shape"], None), source_sha256=receipt.scope.checkpoint_sha256)
            if fmt == HOST_BF16_FORMAT:
                frame["lookup_host_resident"] = lookup["host_resident_bytes_by_rank"]
        else:
            record = records[fmt]
            blobs[fmt] = stored_bytes(record)
            frame = record["frame"]
            exact = lookup_bytes(fmt, emb["shape"], tp, carry_blob_bytes_by_rank=carry)
            require("carry_blob_bytes_by_rank" not in frame or frame.get("resident_bytes_by_rank") == exact,
                    "embedding carry bytes differ from the encoded resident bytes")
            require(record["identity"]["unit"] == owner and record["identity"]["source"]["shape"] == emb["shape"]
                    and emb["entries"][fmt] == embedding_format_entry(fmt)
                    and recipe_states_format(record["identity"]["recipe"], emb["entries"][fmt], fmt)
                    and record["blob_sha256"] == cost["wire_sha256"]
                    and frame["container_bytes"] == lookup_wire_bytes(fmt, emb["shape"], blobs[fmt])
                    and is_sha256hex(frame["wire_digests"][owner + ".wire_bytes"]),
                    "embedding price differs from the cached frame")
        frames[f"{fmt}/{owner}"] = dict(frame, lookup_resident=ranks)
        menu.append(BlockOption({owner: fmt}, cost["b2"], frame["container_bytes"], dict.fromkeys(receipt.scope.phases, 0),
                                uses, ranks, zero, zero, time_source="embedding_lookup_v1"))
    return lookup, owners, menu, frames
