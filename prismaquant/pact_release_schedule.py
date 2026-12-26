"""Build the release master from Stage 3's measured TP prices and physical catalog."""
from fractions import Fraction

from .commingling_receipt import expert_role_indices
from .digests import DIRECT_ASCII_STRICT as codec, is_sha256hex
from .exl3_lane import raw_passthrough_rate
from .pact_campaign_plan import sidecar_formats
from .pact_campaign_roles import block_format_key, format_lane, routed_class_limit
from .pact_embedding import MCW1_FAMILY, RAW_EMBEDDING_FORMATS, is_mcw1_format
from .pact_release_master import ReleaseMaster
from .pact_release_sharing import ReleaseBlock, ReleaseOption
from .pact_wire_catalog import catalog_roles


def measured_class_count(units, formats):
    """Count captured gate/up and down profiles in the producer's original router order."""
    profiles = []
    for gate, up, down in expert_role_indices(units):
        if formats[gate] != formats[up]:
            raise ValueError("gate and up need the same measured class rate")
        profiles.append((formats[gate], formats[down]))
    return len(set(profiles))


def require_block_local_backings(owners_by_backing, modules):
    """Summing block prices is exact only if variable modules own disjoint backings."""
    for owners in owners_by_backing:
        if len(owners) > 1 and not owners.isdisjoint(modules):
            raise ValueError("additive resident prices require each resident backing in one block")


def _fixed_payload(plan, frames, schedule):
    sidecars = {}
    for module, fmt in sidecar_formats(plan).items():
        label = f"{fmt}/{module}"
        proof = frames[label]
        if (type(proof["container_bytes"]) is not int or proof["container_bytes"] <= 0
                or not proof["wire_digests"] or not all(map(is_sha256hex, proof["wire_digests"].values()))
                or not is_sha256hex(proof["roles_sha256"])):
            raise ValueError(f"invalid fixed sidecar price for {label}")
        sidecars[label] = proof
    fixed = sum(plan["fixed_source_bytes"].values()) + schedule["fixed_wire"]
    return dict(bytes=fixed + sum(p["container_bytes"] for p in sidecars.values()), sidecars=sidecars,
                plan_digest=codec.sha256(plan))


def _release_problem(policy, schedule, catalog, plan, *, members, frames, **maps):
    fixed = _fixed_payload(plan, frames, schedule)
    basis = policy.get("payload", "frame")
    if basis not in ("frame", "role_payload", "packaged_layout"):
        raise ValueError("unknown release payload basis")
    budgets = policy["budgets"]
    caps = [b["resident_by_rank"] if "resident_by_rank" in b else [b["resident_bytes"]]*len(schedule["fixed_resident"])
            for b in budgets]
    rank_order = policy.get("wire_order", {})
    blocks, payload, inventory = {}, {}, {}
    max_classes = routed_class_limit(policy.get("max_classes", 4))
    for rows in schedule["blocks"]:
        lookup = rows[0].get("time_source") == "embedding_lookup_v1"
        name = plan["embedding"]["owner"] if lookup else rows[0]["operators"][0]["module"]
        units = tuple(members[name])
        mcw1_order = ({vec: rank for rank, vec in enumerate(sorted({
            tuple(r["resident_bytes"]) for r in rows if is_mcw1_format(block_format_key(r["assignment"]))}), 1)}
            if lookup else {})
        options, sizes = [], {}
        for row in rows:
            formats = [row["assignment"][unit] for unit in units]
            label = block_format_key(row["assignment"])
            if row["assignment"].keys() != set(units):
                raise ValueError("release option has incomplete role coverage")
            if len(set(formats)) > 1 and name in plan.get("stacks", {}):
                if measured_class_count(units, formats) > max_classes:
                    continue
            if lookup and label in RAW_EMBEDDING_FORMATS:
                rates = (raw_passthrough_rate() if plan.get("lane") == "pqx" else ("TESSERA_BF16_K1", 4096),)
                roles = [(codec.sha256([frames[f"{label}/{name}"]["source_sha256"], name, label]), row["wire_bytes"])]
            else:
                # An MCW1 lookup has no catalog lane; key it by its lexicographical rank-vector order (matching ReleaseBlock).
                rates = tuple((MCW1_FAMILY, mcw1_order[tuple(row["resident_bytes"])]) if lookup and is_mcw1_format(fmt)
                              else format_lane(fmt)[::2] for fmt in formats)
                roles = [(r["blob_sha256"], r["blob_bytes"]) for unit, fmt in zip(units, formats)
                         for r in catalog_roles(catalog, fmt, unit)]
            # Equal frames share ordered role content, geometry from the same block, rates and length.
            frame = codec.sha256([name, rates, roles, row["wire_bytes"]])
            inventory[name, label] = frame, row["wire_bytes"], roles
            if basis == "role_payload":
                keys = tuple(dict.fromkeys(k for k, _ in roles))
                objects = roles
            else:
                key = codec.sha256([frame, label]) if basis == "packaged_layout" else frame
                keys, objects = (key,), [(key, row["wire_bytes"])]
            for key, n in objects:
                if sizes.setdefault(key, n) != n:
                    raise ValueError("one payload digest has different lengths")
            options.append(ReleaseOption(label, rates, keys, tuple(row["resident_bytes"]), Fraction(row["loss"])))
        menus = tuple(tuple(r for r in options if r.fmt in b.get("formats", {}).get(name, (r.fmt,))) for b in budgets)
        active = {key for menu in menus for row in menu for key in row.keys}
        for k in active:
            if payload.setdefault(k, sizes[k]) != sizes[k]:
                raise ValueError("one shared file has different block prices")
        order = None
        if name in rank_order:
            by_format = {r.fmt: r.keys for menu in menus for r in menu}
            order = tuple(dict.fromkeys(k for fmt in rank_order[name] for k in by_format[fmt]))
        blocks[name] = ReleaseBlock(menus, policy.get("order", "total"), policy.get("support_cap"), order)
    if any(set(b.get("formats", {})) - blocks.keys() for b in budgets) or set(rank_order) - blocks.keys():
        raise ValueError("unknown block in release policy")
    return ReleaseMaster(blocks, payload, caps, [schedule["fixed_resident"]]*len(caps),
                         fixed_payload=fixed["bytes"], encoded=payload, **maps), inventory, fixed


def _payload_replay(releases, inventory, fixed):
    frames, wires = [], []
    for release in releases:
        selected_frames, selected_wires = {}, {}
        for pair in release["formats"].items():
            frame, size, roles = inventory[pair]
            selected_frames[frame] = size
            for digest, length in roles:
                if selected_wires.setdefault(digest, length) != length:
                    raise ValueError("one physical wire digest has different lengths")
        frames.append(selected_frames)
        wires.append(selected_wires)

    def totals(revisions):
        union = {}
        for group in revisions:
            for key, n in group.items():
                if union.setdefault(key, n) != n:
                    raise ValueError("one physical object changed size across releases")
        return sum(union.values()), [sum(after[k] for k in after.keys() - before)
                                     for before, after in zip(revisions, revisions[1:])]

    frame_bytes, new_frames = totals(frames)
    wire_bytes, new_wires = totals(wires)
    return dict(unique_frame_bytes=frame_bytes, frame_repo_bytes=fixed + frame_bytes,
                adjacent_new_frame_bytes=new_frames, unique_role_wire_bytes=wire_bytes, adjacent_new_wire_bytes=new_wires)


def share_releases(policy, schedule, catalog, plan, *, members, frames, **maps):
    """Pin the last release to its independent winner unless the policy explicitly opts out. ``maps`` go to ReleaseMaster."""
    master, inventory, fixed = _release_problem(policy, schedule, catalog, plan, members=members, frames=frames, **maps)
    report = master.solve(pin_flagship=policy.get("pin_flagship", True),
                          **{k: policy[k] for k in ("gamma", "alpha", "incumbent", "indifference", "setup_tolerance") if k in policy})
    for result in (report, report["independent"]):
        result.update(_payload_replay(result["releases"], inventory, master.fixed_payload))
    return report | dict(scope_digest=schedule["scope_digest"], schedule_sha256=codec.sha256(schedule),
                         policy=policy, fixed_payload=fixed, payload_basis=policy.get("payload", "frame"))


def verified_release_rows(policy, report, schedule, catalog, plan, *, members, frames):
    """Reprice selected rows against the pinned schedule. Refuse stale or edited quality references.

    The references are solved again in this thread. No map of the solve can reach this check."""
    if (report["scope_digest"] != schedule["scope_digest"] or report["schedule_sha256"] != codec.sha256(schedule)
            or report["policy"] != policy or report["currency"] != "pact_v2_b2"):
        raise ValueError("release receipt differs from the priced schedule or policy")
    master, inventory, fixed = _release_problem(policy, schedule, catalog, plan, members=members, frames=frames)
    if report["fixed_payload"] != fixed:
        raise ValueError("release fixed payload differs from the priced plan or sidecar frames")
    refs, _ = master.independent()
    losses = master._totals(refs, independent=True)[1]
    paths = {n: [r["formats"][n] for r in report["releases"]] for n in members}
    checked = master.replay(paths, losses, alpha=policy.get("alpha", .005) if policy.get("gamma") is None else None)
    pin = policy.get("pin_flagship", True)
    flagship = {n: path[-1] for n, path in refs.items()}
    if (type(pin) is not bool or report.get("pin_flagship") is not pin
            or pin and (checked["releases"][-1]["formats"] != flagship
                        or report["independent"]["releases"][-1]["formats"] != flagship)):
        raise ValueError("flagship differs from the independent assignment or pin policy")
    checked.update(_payload_replay(checked["releases"], inventory, master.fixed_payload))
    if any(report[k] != v for k, v in checked.items()):
        raise ValueError("published release differs from numerical hard-cap replay")
    return [(budget.get("name", f"release-{i}"), row["cap_by_rank"][0], row["resident_by_rank"][0],
             row["b2_exact"], tuple(row["formats"][n] for n in sorted(members)))
            for i, (row, budget) in enumerate(zip(checked["releases"], policy["budgets"], strict=True))]
