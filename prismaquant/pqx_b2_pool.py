"""Turn the B2 receipts of a stored URTQ1 render pool into the one Stage 1 cost document that ``assemble_pqx_prices`` reads.

The encoder writes a JSON marker beside each pool file. It holds the digest of the tensors, and one row with the guard verdict for
each cell. The B2 job reads those files, so its receipt names the tensor digest of each file that it scored. This reader checks that
the plan, the markers and the receipts describe the same roster, bytes, guard, checkpoint and draw, and that each planned cell occurs once."""
from collections import defaultdict
from math import isfinite
from pathlib import Path

from .contract_checks import Contract
from .digests import is_sha256hex
from .pact_campaign_io import campaign_json, read_pin
from .urtq_spec import parse_urtq_format_name, urtq_linear_bytes

SCHEMA = "prismaquant.pqx_b2_pool.v1"
#: The render, the difference to the FP32 source and the product are FP32. The loss sums the products of a window before it squares.
CONTRACT = "fp32_render_and_delta"
check = Contract(ValueError, "PQX B2 pool: ")
#: Facts that all receipts of one decision share. ``active_targets`` belongs to the rows of one receipt.
_SHARED = ("schema", "contract", "roster_sha256", "guard_version", "config_sha256", "index_sha256", "draw_sha256", "mask_sha256",
           "draw_role", "seed", "probes", "seq_len", "probe_distribution", "temperature")
_FIELDS = frozenset({*_SHARED, "rows", "active_targets", "renders", "contributing", "b2"})


def pool_leaves(plan):
    """``{leaf name in the pool: unit}``. The pool names a leaf by its source tensor, and a group by its own name."""
    return {unit if unit in plan.get("source_rows", ()) else key.removesuffix(".weight"): unit
            for unit, key in [*plan["source_keys"].items(), *((u, r["tensor"]) for u, r in plan["expert_units"].items())]}


def read_pool(root, plan, guard_version):
    """``{(unit, format): (marker row, file, tensor digest)}`` of every cell of the pool."""
    cells, units, leaves = {}, plan["units"], pool_leaves(plan)
    for path in sorted(Path(root).glob("**/*.json")):
        marker, where = campaign_json(path.read_bytes()), path.name
        check.require(len(marker["files"]) == 1, f"{where}: a marker describes one file")
        (name, held), = marker["files"].items()
        data = Path(root) / name
        check.require(data == path.with_suffix(".safetensors") and is_sha256hex(held["tensors_sha256"])
                      and data.stat().st_size > held["bytes"] > 0, f"{where}: the marker is not that of its file")
        check.require(marker["guard"]["version"] == guard_version, f"{where}: another row-collapse guard")
        check.require(all(marker["digests"][k] == plan[k] for k in ("config_sha256", "index_sha256")), f"{where}: another checkpoint")
        for row in marker["rows"]:
            unit, fmt = leaves.get(row["leaf"]), row["format"]
            check.require(unit is not None and (unit, fmt) not in cells, f"{where}: unknown or duplicate cell {row['leaf']}|{fmt}")
            shape = [units[unit]["out_features"], units[unit]["in_features"]]
            check.require(row["shape"] == shape and row["wire_bytes"] == urtq_linear_bytes(*shape[::-1], parse_urtq_format_name(fmt)).disk_bytes,
                          f"{unit}|{fmt}: shape or wire bytes differ from the plan")
            check.require(row["admitted"] is (not row["rejected"]) and set(row["guard"]["reasons"]) <= set(row["rejected"])
                          and row["guard_version"] == guard_version, f"{unit}|{fmt}: contradictory guard verdict")
            cells[unit, fmt] = row, name, held["tensors_sha256"]
    check.require(cells, f"no pool markers below {root}")
    return cells


def pool_cost_document(plan, plan_sha256, root, receipts):
    """The Stage 1 cost document of a pool. Receipts can split the leaves and the rows of the draw. ``b2`` of a receipt is normalized by its own
    ``active_targets``, so rows combine as the mean over all targets."""
    first = receipts[0]
    spans, scores, seen, leaves = {}, defaultdict(dict), defaultdict(dict), pool_leaves(plan)
    pool = read_pool(root, plan, first["guard_version"])
    for doc in receipts:
        check.require(doc.keys() == _FIELDS and all(doc[k] == first[k] for k in _SHARED), "receipts of different decisions or fields")
        span, active = tuple(doc["rows"]), doc["active_targets"]
        check.require(len(span) == 2 and all(type(n) is int for n in (*span, active)) and 0 <= span[0] < span[1] and active > 0
                      and spans.setdefault(span, active) == active, f"rows {span} or their active targets")
        check.require(doc["b2"].keys() == doc["contributing"].keys() <= leaves.keys(), "receipt leaves")
        for leaf, menu in doc["b2"].items():
            unit, count = leaves[leaf], doc["contributing"][leaf]
            check.require(span not in seen[unit] and type(count) is int and count >= 0, f"{unit}: duplicate rows or invalid contribution count")
            seen[unit][span] = count
            for fmt, b2 in menu.items():
                row, name, digest = pool.get((unit, fmt), ({}, None, None))
                check.require(row.get("admitted") is True, f"{unit}|{fmt}: scored a cell that the pool does not admit")
                check.require(doc["renders"].get(name) == digest, f"{unit}|{fmt}: scored other bytes than those of its marker")
                check.require(type(b2) in (int, float) and isfinite(b2) and b2 >= 0, f"{unit}|{fmt}: invalid B2")
                scores[unit, fmt][span] = b2
    check.require(all(is_sha256hex(first[k]) for k in ("draw_sha256", "mask_sha256")) and first["schema"] == SCHEMA and first["contract"] == CONTRACT
                  and first["draw_role"] == "b2_fit" and first["roster_sha256"] == plan["roster_sha256"]
                  and type(first["probes"]) is int and first["probes"] > 0 and type(first["seed"]) is int, "receipt identity")
    ordered = sorted(spans)
    check.require(all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])), "overlapping receipt rows")
    total, per_unit = sum(spans.values()), defaultdict(dict)
    for (unit, fmt), (row, name, digest) in sorted(pool.items()):
        cell = dict(guard=row["guard"] | dict(reasons=row["rejected"]), shape=row["shape"], render=dict(file=name, tensors_sha256=digest))
        if row["admitted"]:
            check.require(scores[unit, fmt].keys() == spans.keys(), f"{unit}|{fmt}: no B2 on every receipt row span")
            cell["b2"] = sum(b2 * spans[s] for s, b2 in sorted(scores[unit, fmt].items())) / total
        per_unit[unit][fmt] = cell
    check.require(per_unit.keys() == plan["units"].keys(), f"the pool lacks {len(plan['units'].keys() - per_unit.keys())} planned units")
    # A unit without an admitted cell has no receipt. The price assembly refuses it.
    visits = {unit: sum(rows.values()) for unit, rows in seen.items()}
    check.require(all(n > 0 or plan["units"][u]["structure"] == "routed_moe" for u, n in visits.items()), "a dense unit without a contribution")
    # The served leaves take A16 inputs, so the input and cross terms of the loss are zero.
    return dict(token_scope="completion", completion_tokens=total, plan_inputs_sha256=plan_sha256, fit_ids_sha256=first["draw_sha256"],
                completion_mask_sha256=first["mask_sha256"], guard_version=first["guard_version"], total_seqs=sum(b - a for a, b in spans),
                k_probes=first["probes"], seed_base=first["seed"], seq_len=first["seq_len"], probe_distribution=first["probe_distribution"],
                temperature=first["temperature"], components=["W", "A", "WA"], weight_delta_contract=CONTRACT,
                sequences_with_gradient=visits, per_unit=per_unit)


def read_receipts(base, refs):
    check.require(refs, "a pool needs its B2 receipts")
    return [read_pin(base, ref) for ref in refs]
