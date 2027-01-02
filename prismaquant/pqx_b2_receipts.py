"""Read sealed B2 cells and receipts for both sparse selection and release pricing."""
from collections import defaultdict
from fractions import Fraction
from functools import partial
from math import inf
import os
from pathlib import Path

from . import pqx_dsv41_sparse as layout
from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex, is_sha256hex
from .io_engine import ordered_process_map
from .pact_campaign_io import pinned_bytes, read_pin
from .pact_routed_tiered_dp import ROUTING_EVIDENCE_KIND, ROUTING_EVIDENCE_SCHEMA
from .pqx_dsv41_contract import (
    PLANES, ROUTED_ENCODER, RoutedInputs, cell_layout, cell_planes, check_method, measured, rejections, valid_routed_price,
)
from .pqx_dsv41_pool import cells as plan_cells, is_probe_plan, routed_format
from .pqx_spec import resolve_moe_expert_role
from .safetensors_header import read_descriptor_header, safetensors_header_spans
from .urtq_names import MXL1_TOKEN, allows_v11, is_mxl1_format_name, parse_mxl1_format_name
from .urtq_spec import collapse_reasons, parse_urtq_format_name

SCHEMA = "prismaquant.pqx_b2_pool.v2"
#: The render, the difference to the FP32 source and the product are FP32. The loss sums the products of a window before it squares.
CONTRACT = "fp32_render_and_delta"
POOL_GATE_ESTIMATOR = "linear_pool_v1"
MANIFEST, RECORD = "POOL_MANIFEST.json", "COMPLETE.json"
check = Contract(ValueError, "PQX B2 pool: ")
_FIELDS = {"schema", "evidence", "rows", "active_targets", "renders", "contributing", "b2"}


def pool_leaves(plan):
    """``{leaf name in the pool: unit}``. The pool names a leaf by its source tensor, and a group by its own name."""
    return {unit if unit in plan.get("source_rows", ()) else key.removesuffix(".weight"): unit
            for unit, key in [*plan["source_keys"].items(), *((u, r["tensor"]) for u, r in plan["expert_units"].items())]}


def draw_targets(base, draw, evidence):
    """The scored targets of each row of the pinned draw, after the shift to the next token."""
    from safetensors.numpy import load

    method, mask = evidence["b2"], load(pinned_bytes(base, draw))["completion_mask"]
    check.require(draw["sha256"] == method["draw_sha256"] and mask.dtype == bool and mask.ndim == 2 and mask.shape[1] == method["seq_len"]
                  and bytes_sha256hex(mask.tobytes()) == method["mask_sha256"], "the draw or its completion mask is not that of the decision")
    return mask[:, 1:].sum(1).tolist()


def pool_file_header(path, *, lattice=None, verifier=None):
    """``(tensor records, payload start)`` of one pool file. The records tile the file."""
    fd, blob = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), []
    try:
        header, start, size = read_descriptor_header(fd, consume=lambda _, raw: blob.append(raw))
        safetensors_header_spans(blob[0], data_bytes=size - start, where=str(path))
        header.pop("__metadata__", None)
        if lattice is not None:
            from .mxl1 import read_plane
            lattice.update((key, read_plane(fd, start, record, verifier)) for key, record in header.items() if key.endswith(".mxl1_plane"))
    finally:
        os.close(fd)
    return header, start


def check_verdict(row, guard, where):
    """A marker row has the guard record of the campaign, and its verdict follows from its measurements."""
    g = row.get("guard")
    check.require({"guard_version", "proxy_error", "rejected", "admitted"} <= row.keys() and row["guard_version"] == guard["version"] and isinstance(g, dict)
                  and g.keys() == {"rel_frob", "max_row_rel_frob", "reasons"}, f"{where}: guard record")
    why = rejections(row["proxy_error"], g, guard["max_row_rel_frob"])
    rel, worst = g["rel_frob"], g["max_row_rel_frob"]
    reasons = list(collapse_reasons(inf if rel is None else rel, inf if worst is None else worst, row["rate"], leak=worst is None))
    if rel is None and g["reasons"] == ["nonfinite_render"]:
        reasons = ["nonfinite_render"]
    check.require(row["rejected"] == why and g["reasons"] == reasons and row["admitted"] is (not why), f"{where}: contradictory guard verdict")


def _check_b2_row(row, header, guard, where, *, allow_v11=False, numeric_contract=None):
    """One marker row against the tensor records of its file and the campaign guard."""
    fmt = row["format"]
    planes = cell_planes(fmt)
    rate = parse_mxl1_format_name(fmt) if is_mxl1_format_name(fmt) else parse_urtq_format_name(fmt, allow_v11=allow_v11)
    names = [f"{row['leaf']}|{fmt}.{p}" for p in planes]
    check.require(all(n in header for n in names), f"{where}: the file lacks a tensor of the cell")
    mismatch = f"{where}: rate or wire bytes differ from the tensors"
    check.require(type(row["rate"]) is type(rate) and row["rate"] == rate, mismatch)
    layout = cell_layout(row, dict(zip(planes, (header[n] for n in names))), allow_v11=allow_v11)
    check.require((row["wire_bytes"], row["resident_bytes"]) == (layout.disk_bytes, layout.resident_bytes), mismatch)
    if ".ffn.experts." in row["leaf"]:
        check.require(valid_routed_price(row, numeric_contract=numeric_contract),
                      f"{where}: routed experts require unit prices or verified SwiGLU prices")
    else:
        check.require("numeric_contract" not in row and "price_sha256" not in row, f"{where}: routed price on a dense leaf")
    check_verdict(row, guard, where)
    return names


def read_unit(root, evidence, part, digest, *, federated=False, allow_v11=False, base_pool=None, sparse=False, seeded=(), numeric_contract=None):
    """``[(marker row, file, tensor digest)]`` of one work unit. ``file`` is relative to the pool. ``seeded`` = ``{unit: (encoder identity, digest)}`` of the original records."""
    here, cells, seen = Path(root) / part, [], []
    held = sorted(here.rglob("*"))
    check.require(not any(p.is_symlink() for p in (here, *held)), f"{part}: a symbolic link in the pool")
    record = read_pin(here, dict(path=RECORD, sha256=digest))
    check.require(federated or "verified" not in record, f"{part}: volunteer candidate in a release unit")
    if sparse:
        found = (record.get("code_sha256"), record.get("unit_record_sha256"))
        check.require(found == seeded[part] if part in seeded else found[0] == evidence["bound"]["manifest_sha256"], f"{part}: sparse encoder identity mismatch")
    if base_pool is not None:
        expected_code = base_pool["delta_code_sha256"] if part.endswith("-v11") else base_pool["code_sha256"]
        check.require(record.get("code_sha256") == expected_code, f"{part}: merged pool unit code_sha256 mismatch")
    bind, files = record["bind"], record["files"]
    check.require(record["schema"] == "dsv41.pool_unit.v2" and type(bind.get("claim")) is str and bind["claim"].strip()
                  and bind == evidence["bound"] | dict(unit=part, claim=bind["claim"]), f"{part}: another decision, or no claim")
    check.require({p.relative_to(here).as_posix() for p in held if not p.is_dir()} == {RECORD, *files, *record["markers"]}
                  and {str(Path(m).with_suffix(".safetensors")) for m in record["markers"]} == files.keys(), f"{part}: missing or extra files")
    from .mxl1 import PlaneVerifier
    verifier, planes, unit_prices = PlaneVerifier(metadata_only=True), {}, set()
    for name, sha in sorted(record["markers"].items()):
        marker, file = read_pin(here, dict(path=name, sha256=sha)), str(Path(name).with_suffix(".safetensors"))
        where, data = f"{part}/{name}", f"{part}/{file}"
        check.require(marker["files"] == {file: files[file]} and is_sha256hex(files[file]["tensors_sha256"]), f"{where}: the marker is not that of its file")
        check.require(marker["bind"] == bind and marker["guard"] == evidence["guard"], f"{where}: another job or row-collapse guard")
        check.require(marker["digests"] == {k: evidence[k] for k in ("config_sha256", "index_sha256")}, f"{where}: another checkpoint")
        lattice = {}
        header, _ = pool_file_header(here / file, lattice=lattice, verifier=verifier)
        check.require(sum(h["data_offsets"][1] - h["data_offsets"][0] for h in header.values()) == files[file]["bytes"], f"{where}: payload bytes")
        own = []
        for row in marker["rows"]:
            own.extend(_check_b2_row(row, header, evidence["guard"], f"{where}: {row['leaf']}|{row['format']}",
                                     allow_v11=allow_v11, numeric_contract=numeric_contract))
            if row.get("unit_price"):
                unit_prices.add(row["leaf"])
            cell = {k: row[k] for k in ("leaf", "format", "shape", "scale_dtype", "admitted", "guard", "rejected")}
            if "numeric_contract" in row:
                cell.update(samples=row["samples"], price_sha256=row.get("price_sha256"), floored_rows=row["floored_rows"], host=record.get("host"))
            if "mxl1" in row:
                plane = lattice[f"{row['leaf']}|{row['format']}.mxl1_plane"]
                check.require("verified" not in record and list(plane.shape) == row["shape"] and plane.info == row["mxl1"],
                              f"{where}: MXL1 plane differs from the marker or unsupported federated cell")
                check.require(planes.setdefault(row["leaf"], plane.info) == plane.info, f"{where}: MXL1 plane differs across rates")
                cell["mxl1"] = plane.info
            cells.append((cell, data, files[file]["tensors_sha256"]))
        check.require(len(own) == len(header) and set(own) == header.keys(), f"{where}: a tensor without a cell, or a duplicate cell")
        seen += [[row["leaf"], row["rate"], row["admitted"]] for row in marker["rows"]]
    if numeric_contract is not None:
        check.require(sorted(unit_prices) == record.get("unit_price_leaves"), f"{part}: inconsistent unit price leaves")
    check.require(sorted(seen) == record["cells"], f"{part}: the cells differ from the unit record")
    if "verified" in record:
        verified = record["verified"]
        check.require(isinstance(verified, dict) and all(map(is_sha256hex, verified.values())) and
                      verified.keys() == {f"{row['leaf']}|{row['format']}" for row, _, _ in cells},
                      f"{part}: invalid federated unit record")
    return cells


def _read_item(root, evidence, item, **policy):
    return read_unit(root, evidence, *item, **policy)


def read_pool(root, plan, evidence, workers=None):
    """``{(unit, format): (marker row, file, tensor digest)}`` of every cell of the published pool. The work units are read in parallel, and the
    cells and the first refusal do not depend on ``workers``."""
    return _read_pool(root, plan, evidence, workers)[0]


def _read_pool(root, plan, evidence, workers):
    root, units, leaves, cells = Path(root), plan["units"], pool_leaves(plan), {}
    manifest = read_pin(root, dict(path=MANIFEST, sha256=evidence["pool_manifest_sha256"]))
    sparse, native, seeded = None, {}, {}
    if manifest["schema"] == layout.MANIFEST:
        encoded = manifest["plan"]
        layout.check_sparse_manifest(manifest, encoded)
        check.require(encoded["source_tensors_sha256"] == evidence["source_tensors_sha256"]
                      and (is_probe_plan(encoded) or encoded["waves"][0]["b2_probes"] == evidence["b2"]["probes"])
                      and manifest.get("numeric_contract") == encoded.get("numeric_contract"),
                      "sparse source, probes or numeric contract changed")
        # The frozen encoder can support more rates than this serving menu needs.
        for key, rates in encoded["menus"].items():
            for rate in rates:
                routed_format(encoded if key == "routed" else {}, rate, allow_v11=allows_v11(plan))
        parts = {u["id"]: u for u in encoded["units"]}
        seeded = {n: (layout.seed_record(u, layout.unit_codes(manifest, u), evidence["bound"]["capture_manifest_sha256"])["code_sha256"], u["seed"]["sha256"])
                  for n, u in parts.items() if "seed" in u}
        if layout.has_native(encoded):
            native = layout.native_shapes(encoded, manifest["native_source"], evidence["index_sha256"])
        sparse = manifest
    else:
        check.require(manifest["schema"] == "dsv41.pool_manifest.v1" and not {"plan", "C_0"} & manifest.keys(),
                      "invalid pool manifest")
    check.require(manifest["bound"] == evidence["bound"] and manifest["native_fallback"] == [],
                  "the pool manifest is of another decision, or has a native fallback without a B2")
    base_pool = manifest.get("base_pool")
    if base_pool is not None:
        check.require(isinstance(base_pool, dict)
                      and base_pool.keys() == {"manifest_sha256", "plan_sha256", "code_sha256", "delta_code_sha256", "depth_receipt_sha256"}
                      and all(is_sha256hex(v) for v in base_pool.values())
                      and evidence["bound"]["manifest_sha256"] == DIRECT_ASCII_STRICT.sha256(dict(
                          base_code_sha256=base_pool["code_sha256"],
                          base_pool_manifest_sha256=base_pool["manifest_sha256"],
                          delta_code_sha256=base_pool["delta_code_sha256"])),
                      "invalid merged pool base_pool provenance")
    check.require({p.name for p in root.iterdir()} == manifest["units"].keys() | {MANIFEST}, "missing or extra pool units")
    federated = manifest.get("federated_candidate") is True
    items = sorted(manifest["units"].items())
    contract = manifest.get("numeric_contract")
    check.require("numeric_contract" not in manifest or contract == ROUTED_ENCODER and not federated and base_pool is None,
                  "unsupported pool encoder contract")
    inputs = RoutedInputs(manifest.get("fleet"))
    reader = partial(_read_item, str(root), evidence, federated=federated, allow_v11=allows_v11(plan),
                   base_pool=base_pool, numeric_contract=contract, sparse=sparse is not None, seeded=seeded)
    records = ordered_process_map(reader, items, max_workers=workers)
    for (name, _), part in zip(items, records, strict=True):
        if sparse:
            expected = plan_cells(parts[name], encoded)
            for row, data, _ in part:
                leaf, fmt = row["leaf"], row["format"]
                rate = parse_mxl1_format_name(fmt) if is_mxl1_format_name(fmt) else parse_urtq_format_name(fmt, allow_v11=allows_v11(plan))
                if ".experts." in leaf:
                    check.require(fmt == routed_format(encoded, rate, allow_v11=allows_v11(plan)), f"{data}: sparse codec mismatch")
                check.require((leaf, rate) in expected and (parts[name]["kind"] != "experts" or
                              data == f"{name}/{layout.expert_file(leaf, rate)}"), f"{data}: unplanned sparse cell")
                check.require(leaf not in native or row["shape"] == native[leaf], f"{leaf}: native MXFP4 shape mismatch")
                expected.remove((leaf, rate))
            check.require(not expected, f"{name}: missing sparse pool cells")
        for row, data, digest in part:
            if "samples" in row:
                check.require(inputs.consistent(row), f"{row['leaf']}: inconsistent encoder inputs, or an unknown producer {row['host']}")
            unit, fmt = leaves.get(row["leaf"]), row["format"]
            check.require(unit is not None and (unit, fmt) not in cells, f"{data}: unknown or duplicate cell {row['leaf']}|{fmt}")
            check.require(row["shape"] == [units[unit]["out_features"], units[unit]["in_features"]], f"{unit}|{fmt}: the shape differs from the plan")
            if is_mxl1_format_name(fmt) or ("codec_family" in plan and ".experts." in unit):
                rate = parse_mxl1_format_name(fmt) if is_mxl1_format_name(fmt) else parse_urtq_format_name(fmt, allow_v11=allows_v11(plan))
                check.require(MXL1_TOKEN in plan.get("must_understand", ()) and ".experts." in unit and
                              fmt == routed_format(plan, rate, allow_v11=allows_v11(plan)), f"{unit}: MXL1 token or family mismatch")
            cells[unit, fmt] = row, data, digest
    check.require(cells, f"no pool cells below {root}")
    return cells, sparse


class _VerifiedSparseCost(dict):
    """Keep the receipt-derived pin outside the writable JSON document. Reload through pool_prices."""

    def __init__(self, doc):
        super().__init__(doc)
        self.verified_sha256 = DIRECT_ASCII_STRICT.sha256(self)


def check_b2_receipt(doc, evidence, targets, leaves):
    """``(rows, active targets)`` of one receipt of the decision ``evidence``. Its weight is that of the mask, and each count and each score is valid."""
    check.require(doc.keys() == _FIELDS and doc["schema"] == SCHEMA and doc["evidence"] == evidence, "a receipt of another decision, schema or method")
    check_method(doc["evidence"]["b2"])
    span, method = tuple(doc["rows"]), evidence["b2"]
    check.require(len(span) == 2 and all(type(n) is int for n in span) and 0 <= span[0] < span[1] <= len(targets), f"rows {span} are not rows of the draw")
    active = sum(targets[slice(*span)])
    check.require(type(doc["active_targets"]) is int and doc["active_targets"] == active > 0, f"rows {span}: the mask has {active} active targets")
    check.require(doc["b2"].keys() == doc["contributing"].keys() <= leaves, "receipt leaves")
    for leaf, menu in doc["b2"].items():
        count = doc["contributing"][leaf]
        check.require(type(count) is int and 0 <= count <= method["probes"] * method["seq_len"] * (span[1] - span[0]), f"{leaf}: invalid contribution count")
        bad = [fmt for fmt, b2 in menu.items() if not (measured(b2) and (count > 0 or b2 == 0))]
        check.require(not bad, f"{leaf}|{bad[:1]}: invalid B2, or a loss without a contribution")
    return span, active


def covers(spans, targets):
    """The spans hold each row of the draw once."""
    spans = sorted(spans)
    return [0, *(b for _, b in spans)] == [*(a for a, _ in spans), len(targets)]


def pool_cost_document(plan, plan_sha256, root, receipts, evidence, targets, workers=None):
    """The Stage 1 cost document of a pool. ``targets`` counts the scored targets of each draw row. Receipts can split the leaves, and whole rows of
    the draw. A leaf in a receipt has a value for each admitted cell and for no other. ``b2`` of a receipt is normalized by its own ``active_targets``,
    so rows combine as the exact mean over all targets."""
    check_method(evidence["b2"])
    method, leaves = evidence["b2"], pool_leaves(plan)
    pool, sparse = _read_pool(root, plan, evidence, workers)
    scores, seen, weights, admitted = defaultdict(dict), defaultdict(dict), {}, defaultdict(set)
    for (unit, fmt), (row, _, _) in pool.items():
        admitted[unit] |= {fmt} if row["admitted"] else set()
    for doc in receipts:
        (span, active), renders = check_b2_receipt(doc, evidence, targets, leaves.keys()), {}
        weights[span] = active
        for leaf, menu in doc["b2"].items():
            unit = leaves[leaf]
            check.require(span not in seen[unit], f"{unit}: duplicate rows")
            seen[unit][span] = doc["contributing"][leaf]
            for fmt, b2 in menu.items():
                row, name, digest = pool.get((unit, fmt), ({}, None, None))
                check.require(row.get("admitted") is True, f"{unit}|{fmt}: scored a cell that the pool does not admit")
                renders[name] = digest
                scores[unit, fmt][span] = b2
            check.require((menu or (sparse and ".experts." in leaf)) and menu.keys() == admitted[unit],
                          f"{unit}: the receipt does not score each admitted cell of the leaf")
        check.require(doc["renders"] == renders, "scored other bytes than those of the markers, or names another file set")

    for unit, menu in admitted.items():  # Of each leaf, before any count or loss is used.
        check.require((not sparse and not menu) or covers(seen[unit], targets), f"{unit}: the receipts do not cover each row of the draw once")
    total, per_unit = sum(targets), defaultdict(dict)
    for (unit, fmt), (row, name, digest) in sorted(pool.items()):
        cell = dict(guard=row["guard"] | dict(reasons=row["rejected"]), shape=row["shape"], render=dict(file=name, tensors_sha256=digest))
        if "mxl1" in row:
            cell["mxl1"] = row["mxl1"]
        if row["admitted"]:
            series = scores[unit, fmt]
            cell["b2"] = float(sum(Fraction(b2) * weights[s] for s, b2 in series.items()) / total)
            if sparse and ".experts." in unit:
                cell["span_b2"] = [series[s] for s in sorted(series)]
        per_unit[unit][fmt] = cell
    check.require(per_unit.keys() == plan["units"].keys(), f"the pool lacks {len(plan['units'].keys() - per_unit.keys())} planned units")
    # Sparse receipts retain the exposure even if every encoded rate failed the guard.
    visits = {unit: sum(rows.values()) for unit, rows in seen.items()}
    check.require(all(n > 0 or plan["units"][u]["structure"] == "routed_moe" for u, n in visits.items()), "a dense unit without a contribution")
    doc = dict(token_scope="completion", completion_tokens=total, plan_inputs_sha256=plan_sha256, fit_ids_sha256=method["draw_sha256"],
               completion_mask_sha256=method["mask_sha256"], guard_version=evidence["guard"]["version"], total_seqs=len(targets),
               k_probes=method["probes"], seed_base=method["seed"], seq_len=method["seq_len"], probe_distribution=method["probe_distribution"],
               temperature=method["temperature"], components=["W", "A", "WA"], weight_delta_contract=CONTRACT, evidence=evidence,
               gate_estimator=POOL_GATE_ESTIMATOR, sequences_with_gradient=visits, per_unit=per_unit)
    routed_units = {u: spec for u, spec in plan["units"].items() if spec.get("structure") == "routed_moe"}
    if sparse:
        check.require(routed_units, "sparse pool requires routed units")
        doc["sparse_evidence"] = dict(seal=sparse, C_0={})
    if routed_units:
        stacks_map = defaultdict(lambda: defaultdict(dict))
        for unit, spec in sorted(routed_units.items()):
            role = resolve_moe_expert_role(unit, spec)
            check.require(role is not None, f"{unit}: routed_moe unit cannot resolve MoE expert role")
            stack, expert_id, proj = role
            check.require(proj not in stacks_map[stack][expert_id], f"{unit}: duplicate MoE role {role}")
            stacks_map[stack][expert_id][proj] = unit
        routing_stacks = {}
        for stack, by_expert in sorted(stacks_map.items()):
            experts = sorted(by_expert)
            check.require(len(experts) >= 2, f"{stack}: routing evidence needs at least two experts")
            proj_sets = {tuple(sorted(by_expert[e])) for e in experts}
            check.require(len(proj_sets) == 1, f"{stack}: routed experts differ in projection roles")
            projections = list(next(iter(proj_sets)))
            stack_units = [by_expert[e][p] for e in experts for p in projections]
            span_partitions = {tuple(sorted(seen[u])) for u in stack_units}
            check.require(len(span_partitions) == 1, f"{stack}: routed units have differing receipt span partitions")
            stack_spans = list(next(iter(span_partitions)))
            check.require(len(stack_spans) >= 2, f"{stack}: routing evidence requires at least two spans (got {len(stack_spans)})")
            span_exposure = [
                [[seen[by_expert[e][p]][s] for e in experts] for s in stack_spans]
                for p in projections
            ]
            cells = []
            if sparse:
                layer = stack.split(".")[1]
                check.require(stack == f"layers.{layer}.ffn.experts" and projections == ["down", "gate", "up"]
                              and experts == sparse["plan"]["waves"][0]["panel"][layer]["expert_ids"],
                              f"{stack}: sparse roster differs from the frozen panel")
                frozen = doc["sparse_evidence"]["C_0"][layer] = []
            for p in projections:
                active_e = [e for e in experts if visits[by_expert[e][p]] > 0]
                check.require(bool(active_e), f"{stack}.{p}: routing evidence has no active routed expert")
                if sparse:
                    for proj, q in sparse["anchor_candidates"]:
                        if proj != p:
                            continue
                        fmt = routed_format(sparse["plan"], layout.rate(q), allow_v11=allows_v11(plan))
                        if all(fmt in admitted[by_expert[e][p]] for e in active_e):
                            check.require(any(per_unit[by_expert[e][p]][fmt]["b2"] > 0 for e in active_e),
                                          f"{stack}.{p}: non-positive frozen anchor")
                            frozen.append([p, q])
                            cells.append([p, fmt])
                    continue
                common_p = sorted(set.intersection(*({f for f in admitted[by_expert[e][p]] if f != "BF16"} for e in active_e)))
                for fmt in common_p:
                    if any(per_unit[by_expert[e][p]][fmt]["b2"] > 0 for e in active_e):
                        cells.append([p, fmt])
            check.require(bool(cells), f"{stack}: routing evidence has no common admitted positive-B2 quantized cell")
            span_cell_b2 = [
                [[scores[by_expert[e][p], fmt][s] if visits[by_expert[e][p]] > 0 else 0.0 for e in experts] for s in stack_spans]
                for p, fmt in cells
            ]
            routing_stacks[stack] = dict(
                projections=projections,
                experts=experts,
                spans=[list(s) for s in stack_spans],
                span_weights=[weights[s] for s in stack_spans],
                span_exposure=span_exposure,
                cells=cells,
                span_cell_b2=span_cell_b2,
            )
        doc["routing_evidence"] = dict(
            schema=ROUTING_EVIDENCE_SCHEMA,
            evidence_kind=ROUTING_EVIDENCE_KIND,
            unit_exposure={u: visits[u] for u in sorted(routed_units)},
            stacks=routing_stacks,
        )
    # The served leaves take A16 inputs, so the input and cross terms of the loss are zero.
    return _VerifiedSparseCost(doc) if sparse else doc
