"""Bind campaign wire records to physical roles and modeled schedule options."""
from collections import defaultdict
from dataclasses import replace
from itertools import groupby
from pathlib import Path

from tessera.fused_frame import frame_bytes

from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .pact_campaign_io import catalog_record, require, role_digest, wire_roles
from .pact_campaign_plan import assignment_tag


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


_ROLE_FIELDS = ("tensor", "role", "rows", "cols", "row_offset", "source_rows", "padding_rows",
                "expert", "group", "source_tensor", "source_slice", "source_layout")


def role_shape(role):
    return {k: role[k] for k in _ROLE_FIELDS if k in role}


def modeled_roles_digest(roles):
    return codec.sha256([role_shape(r) | {k: r[k] for k in
        ("q256", "cached_blob_sha256", "blob_bytes", "wire", "storage_expert") if k in r} for r in roles])


def check_anchor_roles(info, choices, catalog, template):
    """Check each measured wire slice, including the header on each routed projection."""
    roles = info["roles"]
    require([role_shape(r) for r in roles] == [role_shape(r) for r in template["roles"]],
            "captured wire geometry differs between anchors")
    for (unit, fmt), (_, group) in zip(choices.items(), groupby(roles, key=lambda r: r["tensor"]), strict=True):
        records = wire_roles(catalog_record(catalog, fmt, unit))
        for role, record in zip(group, records, strict=True):
            header = frame_bytes((role["role"],)) if "source_layout" in info else 0
            require(role["blob_bytes"] == header + record["blob_bytes"]
                    and role["cached_blob_sha256"] == record["blob_sha256"],
                    f"catalog differs from measured wire role {unit}/{fmt}/{role['role']}")


def verified_blob_bytes(record, directory):
    size = 0
    def count(chunk):
        nonlocal size
        size += len(chunk)
    digest = file_sha256hex(directory / record["rel_path"], consume=count)
    require(digest == record["blob_sha256"] == record["source_wire_sha256"]
            and type(record["blob_bytes"]) is int and size == record["blob_bytes"] and size > 0,
            "producer blob size or digest differs from catalog")
    return size


def require_producer_catalog(receipt, ref):
    bound = receipt.evidence.get("producer_catalog")
    require(bound and bound.sha256 == ref["sha256"], "TP producer catalog differs from Stage 2 evidence")


def wire_cells(module, info, block, specs, catalog, costs, wire, blobs, *, directory=Path("."), degree=1, anchor_ranks=None):
    """Read each catalog cell once. Anchor container lengths check the framing basis."""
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
            parts = wire_roles(catalog_record(catalog, fmt, unit))
            cost = costs[unit][fmt]
            require(len(parts) == len(group) and list(cost["shape"]) == [sum(r["rows"] for r in group), group[0]["cols"]]
                    and cost["wire_sha256"] == role_digest([r["source_wire_sha256"] for r in parts]),
                    f"catalog or B2 differs for {unit}/{fmt}")
            blobs[unit, fmt] = sum(verified_blob_bytes(r, directory) for r in parts)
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
        start = 0
        for i, (unit, group) in enumerate(zip(members, groups, strict=True)):
            parts = records[start:start+len(group)]
            rows = [role_shape(r) | dict(q256=int(fmt.partition("@")[0].rsplit("_R", 1)[1]),
                                         cached_blob_sha256=v["blob_sha256"], blob_bytes=v["blob_bytes"])
                    for r, v in zip(group, parts, strict=True)]
            if routed:
                rows[0]["blob_bytes"] += headers[i]
            cells[unit, fmt] = rows, ([sum(rank[start:start+len(group)]) for rank in local] if local else [])
            start += len(group)
    return replace(block, candidate_formats=tuple(measured)), cells, headers


def modeled_frame(option, members, cells, headers, source_module, degree):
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
        from tessera.expert_classes import build_expert_metadata, inverse_expert_ids
        groups = defaultdict(lambda: defaultdict(list))
        for role in rows:
            groups[role["group"]][role["expert"]].append(role["q256"])
        metadata = build_expert_metadata({g: [values[i] for i in range(len(values))] for g, values in groups.items()})
        storage = inverse_expert_ids(metadata["expert_ids"])
        for i, role in enumerate(rows):
            expert = role["expert"]
            slot = storage[expert]
            prefix = f"{source_module}.{expert}."
            require(role["tensor"].startswith(prefix), "routed tensor differs from source stack")
            projection = role["tensor"].removeprefix(prefix).removesuffix(".weight")
            rows[i] = role | dict(storage_expert=slot, wire=f"{source_module}.{slot}.{projection}.wire")
            projections[role["role"]] += role["blob_bytes"]
        size = sum(projections.values())
    else:
        size = headers[0] + sum(r["blob_bytes"] for r in rows)
    require(size == option.wire_bytes, "modeled schedule and catalog frame differ")
    return dict(container_bytes=size, projections=dict(projections), roles_sha256=modeled_roles_digest(rows)), (
        [size] if degree == 1 else local)


def frame_key(module, members, assignment):
    return f"{assignment_tag([assignment[m] for m in members])}/{module}"
