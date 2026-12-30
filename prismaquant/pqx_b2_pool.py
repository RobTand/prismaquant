"""Turn the B2 receipts of a published URTQ1 pool into the one Stage 1 cost document that ``assemble_pqx_prices`` reads.

The chain of proof starts at a decision record, which the solve spec pins. It names the approved plan of each topology and the ``evidence``: the
checkpoint, the roster, the capture, the encode jobs and their pool manifest, the guard, the draw and the B2 method. ``POOL_MANIFEST.json`` has the digest of
each unit record, the record has the digest of each marker, and the marker has the tensor digest of its file. A receipt repeats the evidence
that its job found, and names the tensor digest of each file that it scored. This reader hashes every record and reads every tensor header, but
no payload. The exporter hashes the payload that it copies. The spec also pins the map ``source_sha256`` of every source file that a release copies.
It must agree with the shard digests of the tensor record that the decision approves, and the approval of the solve covers the other files."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from math import inf
import os
from pathlib import Path
import stat

import numpy as np

from . import pact_sparse_select as select, pqx_dsv41_sparse as layout
from .contract_checks import Contract
from .dag_federated_contracts import (
    Dsv41CellPlane, compute_dsv41_cell_wire_sha256, verify_dsv41_stage8_render_rebind,
)
from .digests import DIRECT_ASCII_STRICT, IncrementalSha256, bytes_sha256hex, is_sha256hex
from .io_engine import ordered_process_map
from .pact_campaign_io import pinned_bytes, read_pin
from .pact_routed_tiered_dp import DEFAULT_ROUTING_PRIOR_BETA, ROUTING_EVIDENCE_KIND, ROUTING_EVIDENCE_SCHEMA
from .pqx_dsv41_contract import DECISION_SCHEMA_V2, check_decision_v2_agreement, check_method, measured, rejections
from .pqx_release_compiler import STREAM_BLOCK_BYTES, _OPEN, _disk_gate_for, _hash_pipeline
from .pqx_spec import TORCH_TO_WIRE_DTYPE, resolve_moe_expert_role
from .safetensors_header import read_descriptor_header, safetensors_header_spans
from .urtq_names import allows_v11, format_urtq_name
from .urtq_spec import (COLLAPSE_REL_FROB, COLLAPSE_ROW_MIN_REL_FROB, COLLAPSE_ROW_REL_FROB, check_urtq_tensors, collapse_reasons,
                        parse_urtq_format_name)

DECISION_SCHEMA, SCHEMA = (
    "prismaquant.pqx_release_decision.v1",
    "prismaquant.pqx_b2_pool.v2",
)
#: The render, the difference to the FP32 source and the product are FP32. The loss sums the products of a window before it squares.
CONTRACT = "fp32_render_and_delta"
POOL_GATE_ESTIMATOR = "linear_pool_v1"
MANIFEST, RECORD = "POOL_MANIFEST.json", "COMPLETE.json"
PLANES = ("ext.trellis", "urtq1", "su", "sv")
_TORCH_NAME = {wire: name for name, wire in TORCH_TO_WIRE_DTYPE.items()}
check = Contract(ValueError, "PQX B2 pool: ")
_FIELDS = {"schema", "evidence", "rows", "active_targets", "renders", "contributing", "b2"}
_DIGESTS = ("config_sha256", "index_sha256", "source_tensors_sha256", "roster_sha256", "pool_manifest_sha256", "identity_sha256")
_BOUND = {"manifest_sha256", "capture_manifest_sha256", "plan_sha256", "depth_receipt_sha256", "generation_id", "pool"}
_METHOD = {"contract", "writer_sha256", "draw_sha256", "mask_sha256", "draw_role", "seed", "probes", "seq_len", "probe_distribution", "temperature"}


def _validate_evidence(evidence):
    check.require(isinstance(evidence, dict) and evidence.keys() == {*_DIGESTS, "bound", "guard", "b2"}
                  and isinstance(evidence["bound"], dict) and evidence["bound"].keys() == _BOUND
                  and isinstance(evidence["b2"], dict) and evidence["b2"].keys() == _METHOD,
                  "decision evidence fields")
    method, guard = evidence["b2"], evidence["guard"]
    check.require(all(is_sha256hex(d[k]) for d in (evidence, evidence["bound"], method) for k in d if k.endswith("_sha256")), "decision digests")
    check.require(method["contract"] == CONTRACT, "B2 method")
    check_method(method)
    check.require(isinstance(guard, dict) and guard.keys() == {"version", "max_row_rel_frob", "base"}
                  and measured(guard["max_row_rel_frob"]) and isinstance(guard["base"], dict) and [guard["base"].get(k) for k in (
                      "rel_frob", "row_rel_frob", "row_min_rel_frob")] == [COLLAPSE_REL_FROB, COLLAPSE_ROW_REL_FROB, COLLAPSE_ROW_MIN_REL_FROB],
                  "guard policy")


def pool_leaves(plan):
    """``{leaf name in the pool: unit}``. The pool names a leaf by its source tensor, and a group by its own name."""
    return {unit if unit in plan.get("source_rows", ()) else key.removesuffix(".weight"): unit
            for unit, key in [*plan["source_keys"].items(), *((u, r["tensor"]) for u, r in plan["expert_units"].items())]}


def read_decision(base, ref, plan, plan_sha256):
    """The evidence of the pinned decision record, after it approves this plan document for its topology."""
    check.require(ref.keys() == {"path", "sha256"} and is_sha256hex(ref["sha256"]), "decision needs a SHA-256 pin")
    doc = read_pin(base, ref)
    schema = doc.get("schema")
    if schema == DECISION_SCHEMA:
        check.require(doc.keys() == {"schema", "plans", "evidence"}, "decision record fields or schema")
    elif schema == DECISION_SCHEMA_V2:
        check.require(doc.keys() == {"schema", "plans", "evidence", "base_evidence", "base_decision_sha256"}
                      and is_sha256hex(doc["base_decision_sha256"]), "decision v2 record fields or schema")
    else:
        raise ValueError("PQX B2 pool: decision record fields or schema")
    check.require(doc["plans"].get(plan.get("release_topology")) == plan_sha256, "the decision does not approve this plan for its topology")
    evidence = doc["evidence"]
    _validate_evidence(evidence)
    if schema == DECISION_SCHEMA_V2:
        _validate_evidence(doc["base_evidence"])
        check_decision_v2_agreement(evidence, doc["base_evidence"], check.require)
    check.require(all(evidence[k] == plan[k] for k in ("config_sha256", "index_sha256", "roster_sha256")), "the decision is for another checkpoint or roster")
    return evidence


def draw_targets(base, draw, evidence):
    """The scored targets of each row of the pinned draw, after the shift to the next token."""
    from safetensors.numpy import load

    method, mask = evidence["b2"], load(pinned_bytes(base, draw))["completion_mask"]
    check.require(draw["sha256"] == method["draw_sha256"] and mask.dtype == bool and mask.ndim == 2 and mask.shape[1] == method["seq_len"]
                  and bytes_sha256hex(mask.tobytes()) == method["mask_sha256"], "the draw or its completion mask is not that of the decision")
    return mask[:, 1:].sum(1).tolist()


def check_capture(base, ref, evidence):
    """The approved capture manifest is that of the approved generation and identity."""
    doc = read_pin(base, ref)
    check.require(ref["sha256"] == evidence["bound"]["capture_manifest_sha256"] and doc["generation_id"] == evidence["bound"]["generation_id"]
                  and doc["identity_sha256"] == evidence["identity_sha256"], "the capture manifest is of another generation or identity")


def check_sources(base, files, tensors, evidence):
    """The map ``{file: SHA-256}`` of the source files of a release has each shard digest of the tensor record that the decision approves."""
    sums, held = read_pin(base, files), read_pin(base, tensors)["shards"]
    check.require(tensors["sha256"] == evidence["source_tensors_sha256"], "the source tensor record is not that of the decision")
    check.require(isinstance(sums, dict) and all(is_sha256hex(v) for v in sums.values()) and held and held.items() <= sums.items(), "source_sha256 differs from the approved source shards, or has a value that is no digest")


def pool_file_header(path):
    """``(tensor records, payload start)`` of one pool file. The records tile the file."""
    fd, blob = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), []
    try:
        header, start, size = read_descriptor_header(fd, consume=lambda _, raw: blob.append(raw))
    finally:
        os.close(fd)
    safetensors_header_spans(blob[0], data_bytes=size - start, where=str(path))
    header.pop("__metadata__", None)
    return header, start


def _check_b2_row(row, header, guard, where, *, allow_v11=False):
    """One marker row against the tensor records of its file and the campaign guard."""
    rate, names = parse_urtq_format_name(row["format"], allow_v11=allow_v11), [f"{row['leaf']}|{row['format']}.{p}" for p in PLANES]
    check.require(all(n in header for n in names), f"{where}: the file lacks a tensor of the cell")
    layout = check_urtq_tensors(dict(zip(PLANES, (header[n] for n in names))), rate, row["scale_dtype"], row["shape"], allow_v11=allow_v11)
    check.require((row["rate"], row["wire_bytes"], row["resident_bytes"]) == (rate, layout.disk_bytes, layout.resident_bytes),
                  f"{where}: rate or wire bytes differ from the tensors")
    check.require(row["guard_version"] == guard["version"] and row["guard"].keys() == {"rel_frob", "max_row_rel_frob", "reasons"}, f"{where}: guard record")
    if ".ffn.experts." in row["leaf"]:
        check.require(row.get("unit_price") is True, f"{where}: routed experts require unit prices")
    g = row["guard"]
    why = rejections(row["proxy_error"], g, guard["max_row_rel_frob"])
    rel, worst = g["rel_frob"], g["max_row_rel_frob"]
    reasons = list(collapse_reasons(inf if rel is None else rel, inf if worst is None else worst, rate, leak=worst is None))
    if rel is None and g["reasons"] == ["nonfinite_render"]:
        reasons = ["nonfinite_render"]
    check.require(row["rejected"] == why and row["guard"]["reasons"] == reasons and row["admitted"] is (not why), f"{where}: contradictory guard verdict")
    return names


def pool_tensor_digests(path, tensors_sha256, names, stage8=None, *, observed_cells=None):
    """``{tensor name: SHA-256}`` of the named tensors of a pool file, after one pass over all its bytes gives the digest of its marker.

    That digest covers the name, the type, the shape and the bytes of each tensor, in name order."""
    header, start = pool_file_header(path)
    ordered = sorted(header)
    whole, out, cells, planes = IncrementalSha256(), {}, {}, []
    fd = os.open(path, _OPEN)
    try:
        check.require(stat.S_ISREG(os.fstat(fd).st_mode), f"{path} is not a regular file")
        with _disk_gate_for(path):
            if stage8 is None and observed_cells is None:
                contiguous, cursor = True, 0
                for name in ordered:
                    a, b = header[name]["data_offsets"]
                    if a != cursor or b < a:
                        contiguous = False
                        break
                    cursor = b
                with _hash_pipeline() as hpipe:
                    if contiguous:
                        total_end = start + cursor
                        buf, view, buf_start, buf_end = b"", memoryview(b""), start, start
                        for name in ordered:
                            row = header[name]
                            one = IncrementalSha256() if name in names else None
                            hpipe.sync()
                            whole.update(f"{name}|{_TORCH_NAME[row['dtype']]}|{tuple(row['shape'])}|".encode())
                            pos, end = start + row["data_offsets"][0], start + row["data_offsets"][1]
                            while pos < end:
                                if pos >= buf_end:
                                    take = min(STREAM_BLOCK_BYTES, total_end - pos)
                                    buf = os.pread(fd, take, pos)
                                    check.require(bool(buf), f"{path}: truncated file")
                                    buf_start, buf_end = pos, pos + len(buf)
                                    view = memoryview(buf)
                                take = min(end, buf_end) - pos
                                chunk = view[pos - buf_start:pos - buf_start + take]
                                hpipe.submit((whole, one), chunk)
                                pos += take
                            if one is not None:
                                hpipe.sync()
                                out[name] = one.hexdigest()
                    else:
                        for name in ordered:
                            row = header[name]
                            one = IncrementalSha256() if name in names else None
                            hpipe.sync()
                            whole.update(f"{name}|{_TORCH_NAME[row['dtype']]}|{tuple(row['shape'])}|".encode())
                            pos, end = start + row["data_offsets"][0], start + row["data_offsets"][1]
                            while pos < end:
                                take = min(STREAM_BLOCK_BYTES, end - pos)
                                chunk = os.pread(fd, take, pos)
                                check.require(bool(chunk), f"{path}: truncated file")
                                hpipe.submit((whole, one), chunk)
                                pos += len(chunk)
                            if one is not None:
                                hpipe.sync()
                                out[name] = one.hexdigest()
                    hpipe.sync()
            else:
                for name in ordered:
                    row, one = header[name], IncrementalSha256() if name in names else None
                    whole.update(f"{name}|{_TORCH_NAME[row['dtype']]}|{tuple(row['shape'])}|".encode())
                    lo, hi = (start + b for b in row["data_offsets"])
                    raw = os.pread(fd, hi - lo, lo)
                    check.require(len(raw) == hi - lo, f"{path}: truncated plane")
                    whole.update(raw)
                    if one is not None:
                        out[name] = bytes_sha256hex(raw)
                    planes.append(Dsv41CellPlane(name, row["dtype"], tuple(row["shape"]), raw))
                    if len(planes) == len(PLANES):
                        leaf, _, tail = name.partition("|")
                        cells[f"{leaf}|{tail.partition('.')[0]}"] = compute_dsv41_cell_wire_sha256(planes)
                        planes.clear()
    finally:
        os.close(fd)
    check.require(whole.hexdigest() == tensors_sha256 and out.keys() == names, f"{path}: the bytes differ from the digest of the marker")
    if observed_cells is not None:
        check.require(not planes and cells.keys().isdisjoint(observed_cells), "incomplete or duplicate cell")
        observed_cells.update(cells)
    if stage8 is not None:
        render, decisions = stage8
        check.require(not planes and render == verify_dsv41_stage8_render_rebind(
            cells, decisions, new_render_file=render["file"], new_tensors_sha256=tensors_sha256),
            f"{path}: incomplete Stage 8 render")
    return out


def read_unit(root, evidence, part, digest, *, federated=False, allow_v11=False, base_pool=None):
    """``[(marker row, file, tensor digest)]`` of one work unit. ``file`` is relative to the pool."""
    here, cells, seen = Path(root) / part, [], []
    held = sorted(here.rglob("*"))
    check.require(not any(p.is_symlink() for p in (here, *held)), f"{part}: a symbolic link in the pool")
    record = read_pin(here, dict(path=RECORD, sha256=digest))
    check.require(federated or "verified" not in record, f"{part}: volunteer candidate in a release unit")
    if base_pool is not None:
        expected_code = base_pool["delta_code_sha256"] if part.endswith("-v11") else base_pool["code_sha256"]
        check.require(record.get("code_sha256") == expected_code, f"{part}: merged pool unit code_sha256 mismatch")
    bind, files = record["bind"], record["files"]
    check.require(record["schema"] == "dsv41.pool_unit.v2" and type(bind.get("claim")) is str and bind["claim"].strip()
                  and bind == evidence["bound"] | dict(unit=part, claim=bind["claim"]), f"{part}: another decision, or no claim")
    check.require({p.relative_to(here).as_posix() for p in held if not p.is_dir()} == {RECORD, *files, *record["markers"]}
                  and {str(Path(m).with_suffix(".safetensors")) for m in record["markers"]} == files.keys(), f"{part}: missing or extra files")
    for name, sha in sorted(record["markers"].items()):
        marker, file = read_pin(here, dict(path=name, sha256=sha)), str(Path(name).with_suffix(".safetensors"))
        where, data = f"{part}/{name}", f"{part}/{file}"
        check.require(marker["files"] == {file: files[file]} and is_sha256hex(files[file]["tensors_sha256"]), f"{where}: the marker is not that of its file")
        check.require(marker["bind"] == bind and marker["guard"] == evidence["guard"], f"{where}: another job or row-collapse guard")
        check.require(marker["digests"] == {k: evidence[k] for k in ("config_sha256", "index_sha256")}, f"{where}: another checkpoint")
        header, _ = pool_file_header(here / file)
        check.require(sum(h["data_offsets"][1] - h["data_offsets"][0] for h in header.values()) == files[file]["bytes"], f"{where}: payload bytes")
        own = [n for row in marker["rows"] for n in _check_b2_row(row, header, evidence["guard"], f"{where}: {row['leaf']}|{row['format']}", allow_v11=allow_v11)]
        check.require(len(own) == len(header) and set(own) == header.keys(), f"{where}: a tensor without a cell, or a duplicate cell")
        cells += [({k: row[k] for k in ("leaf", "format", "shape", "scale_dtype", "admitted", "guard", "rejected")}, data, files[file]["tensors_sha256"]) for row in marker["rows"]]
        seen += [[row["leaf"], row["rate"], row["admitted"]] for row in marker["rows"]]
    check.require(sorted(seen) == record["cells"], f"{part}: the cells differ from the unit record")
    return cells


def _read_item(root, evidence, federated, allow_v11, base_pool, item):
    return read_unit(root, evidence, *item, federated=federated, allow_v11=allow_v11, base_pool=base_pool)


def read_pool(root, plan, evidence, workers=None):
    """``{(unit, format): (marker row, file, tensor digest)}`` of every cell of the published pool. The work units are read in parallel, and the
    cells and the first refusal do not depend on ``workers``."""
    return _read_pool(root, plan, evidence, workers)[0]


def _read_pool(root, plan, evidence, workers):
    root, units, leaves, cells = Path(root), plan["units"], pool_leaves(plan), {}
    manifest = read_pin(root, dict(path=MANIFEST, sha256=evidence["pool_manifest_sha256"]))
    sparse = None
    if manifest["schema"] == layout.MANIFEST:
        from . import pqx_dsv41_dag as dag
        encoded = manifest["plan"]
        dag.check_sparse_manifest(manifest, encoded)
        check.require(encoded["source_tensors_sha256"] == evidence["source_tensors_sha256"]
                      and encoded["waves"][0]["b2_probes"] == evidence["b2"]["probes"]
                      and dag.plan_allows_v11(encoded) == allows_v11(plan), "sparse source, probes or rate capability changed")
        parts = {u["id"]: u for u in encoded["units"]}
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
    records = ordered_process_map(partial(_read_item, str(root), evidence, federated, allows_v11(plan), base_pool), items, max_workers=workers)
    for (name, _), part in zip(items, records, strict=True):
        if sparse:
            expected = dag.cells(parts[name], encoded)
            for row, data, _ in part:
                leaf, rate = row["leaf"], parse_urtq_format_name(row["format"], allow_v11=allows_v11(plan))
                check.require((leaf, rate) in expected and (parts[name]["kind"] != "experts" or
                              data == f"{name}/{layout.expert_file(leaf, rate)}"), f"{data}: unplanned sparse cell")
                expected.remove((leaf, rate))
            check.require(not expected, f"{name}: missing sparse pool cells")
        for row, data, digest in part:
            unit, fmt = leaves.get(row["leaf"]), row["format"]
            check.require(unit is not None and (unit, fmt) not in cells, f"{data}: unknown or duplicate cell {row['leaf']}|{fmt}")
            check.require(row["shape"] == [units[unit]["out_features"], units[unit]["in_features"]], f"{unit}|{fmt}: the shape differs from the plan")
            cells[unit, fmt] = row, data, digest
    check.require(cells, f"no pool cells below {root}")
    if sparse:
        observed = ((r["leaf"], parse_urtq_format_name(r["format"], allow_v11=allows_v11(plan)), r["admitted"])
                    for r, _, _ in cells.values())
        check.require(sparse["C_0"] == layout.common_anchors(encoded, observed), "invalid frozen C_0")
    return cells, sparse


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
        check.require(doc.keys() == _FIELDS and doc["schema"] == SCHEMA and doc["evidence"] == evidence, "a receipt of another decision, schema or method")
        check_method(doc["evidence"]["b2"])
        span, renders = tuple(doc["rows"]), {}
        check.require(len(span) == 2 and all(type(n) is int for n in span) and 0 <= span[0] < span[1] <= len(targets), f"rows {span} are not rows of the draw")
        active = weights[span] = sum(targets[slice(*span)])
        check.require(type(doc["active_targets"]) is int and doc["active_targets"] == active > 0, f"rows {span}: the mask has {active} active targets")
        check.require(doc["b2"].keys() == doc["contributing"].keys() <= leaves.keys(), "receipt leaves")
        for leaf, menu in doc["b2"].items():
            unit, count = leaves[leaf], doc["contributing"][leaf]
            check.require(span not in seen[unit] and type(count) is int and 0 <= count <= method["probes"] * method["seq_len"] * (span[1] - span[0]),
                          f"{unit}: duplicate rows or invalid contribution count")
            seen[unit][span] = count
            for fmt, b2 in menu.items():
                row, name, digest = pool.get((unit, fmt), ({}, None, None))
                check.require(row.get("admitted") is True, f"{unit}|{fmt}: scored a cell that the pool does not admit")
                check.require(measured(b2) and (count > 0 or b2 == 0), f"{unit}|{fmt}: invalid B2, or a loss without a contribution")
                renders[name] = digest
                scores[unit, fmt][span] = b2
            check.require((menu or (sparse and ".experts." in leaf)) and menu.keys() == admitted[unit],
                          f"{unit}: the receipt does not score each admitted cell of the leaf")
        check.require(doc["renders"] == renders, "scored other bytes than those of the markers, or names another file set")

    def whole(spans):
        spans = sorted(spans)
        return [0, *(b for _, b in spans)] == [*(a for a, _ in spans), len(targets)]

    for unit, menu in admitted.items():  # Of each leaf, before any count or loss is used.
        check.require((not sparse and not menu) or whole(seen[unit]), f"{unit}: the receipts do not cover each row of the draw once")
    total, per_unit = sum(targets), defaultdict(dict)
    for (unit, fmt), (row, name, digest) in sorted(pool.items()):
        cell = dict(guard=row["guard"] | dict(reasons=row["rejected"]), shape=row["shape"], render=dict(file=name, tensors_sha256=digest))
        if row["admitted"]:
            cell["b2"] = float(sum(Fraction(b2) * weights[s] for s, b2 in scores[unit, fmt].items()) / total)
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
        doc["sparse_evidence"] = sparse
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
                cells = [[p, format_urtq_name(layout.rate(q), allow_v11=allows_v11(plan))] for p, q in sparse["C_0"][layer]]
            for p in projections:
                active_e = [e for e in experts if visits[by_expert[e][p]] > 0]
                check.require(bool(active_e), f"{stack}.{p}: routing evidence has no active routed expert")
                if sparse:
                    check.require(all(any(per_unit[by_expert[e][p]][fmt]["b2"] > 0 for e in active_e)
                                      for proj, fmt in cells if proj == p), f"{stack}.{p}: non-positive frozen anchor")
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
    return doc


@dataclass(frozen=True)
class SparsePoolPrices:
    surface: select.Wave0Surface
    observed_b2: dict[int, np.ndarray]
    available_mask: dict[int, np.ndarray]
    planned_b2: dict[int, np.ndarray]
    theta: dict[int, np.ndarray]


def sparse_pool_prices(doc, *, routing_prior_beta=DEFAULT_ROUTING_PRIOR_BETA):
    """Fit only the frozen anchors and panel. Update theta with the acquired non-fill observations."""
    from . import pqx_dsv41_dag as dag
    from .pact_campaign_prices import _validate_doc_routing_evidence

    sparse = doc["sparse_evidence"]
    plan, evidence = sparse["plan"], doc["evidence"]
    check.require(bytes_sha256hex(dag.encode_dsv41_json(sparse)) == evidence["pool_manifest_sha256"]
                  and sparse["bound"] == evidence["bound"]
                  and plan["source_tensors_sha256"] == evidence["source_tensors_sha256"]
                  and plan["waves"][0]["b2_probes"] == doc["k_probes"] == evidence["b2"]["probes"],
                  "unbound sparse evidence")
    dag.check_sparse_manifest(sparse, plan)
    routed = {x for x in doc["per_unit"] if ".experts." in x}
    routing = _validate_doc_routing_evidence(doc, routed)
    check.require(len(routed) == plan["layers"] * plan["experts"] * 3 and len(routing["stacks"]) == plan["layers"],
                  "sparse expert roster differs from the plan")
    waves = plan["waves"]
    wave = waves[0]
    rungs, anchors = tuple(wave["tier_rungs"]), tuple(wave["anchor_rungs"])
    native = select.native_anchor_rungs(wave["codec_family"], rungs, anchors)
    config = select.SparsePanelConfig(anchors, seed=wave["panel_seed"], price_mode=wave["price_mode"],
                                      routing_prior_beta=routing_prior_beta, b2_probes=wave["b2_probes"])
    fmt = {q: format_urtq_name(layout.rate(q), allow_v11=dag.plan_allows_v11(plan)) for q in rungs if q not in native}
    frozen, observed, acquired, admitted, exposure, fill = [], {}, {}, {}, {}, {}
    for layer in range(plan["layers"]):
        key, stack = str(layer), f"layers.{layer}.ffn.experts"
        record, panel = routing["stacks"][stack], wave["panel"][key]
        experts, projections = tuple(panel["expert_ids"]), tuple(record["projections"])
        common = tuple(map(tuple, sparse["C_0"][key]))
        check.require(list(experts) == record["experts"] and projections == ("down", "gate", "up")
                      and record["cells"] == [[p, fmt[q]] for p, q in common],
                      f"{stack}: routing evidence differs from the panel or C_0")
        states = np.asarray(plan["cell_states"][key])
        acquired[layer] = states != layout.MISSING
        fill[layer] = np.zeros_like(acquired[layer])
        obs = observed[layer] = np.full((3, *states.shape), np.nan)
        obs[:, states == layout.NATIVE] = 0.0
        for ei, e in enumerate(experts):
            expected = {fmt[q] for i, q in enumerate(rungs) if states[ei, i] == layout.ENCODED}
            for pi, role in enumerate(("w2", "w1", "w3")):
                leaf = f"{stack}.{e}.{role}"
                menu = doc["per_unit"][leaf]
                check.require(menu.keys() == expected, f"{leaf}: sparse cells differ from the plan")
                for i, q in enumerate(rungs):
                    if states[ei, i] != layout.ENCODED:
                        continue
                    row = menu[fmt[q]]
                    if row["guard"]["reasons"]:
                        check.require("b2" not in row, f"{leaf}: rejected sparse cell has a score")
                    else:
                        check.require(measured(row.get("b2")), f"{leaf}: missing or invalid sparse score")
                        obs[pi, ei, i] = row["b2"]
        adm = admitted[layer] = np.isfinite(obs)
        span = np.asarray(record["span_exposure"])
        exposure[layer] = span.sum(axis=1)
        expected_common = [(p, q) for pi, p in enumerate(projections) for ri, q in enumerate(rungs)
                           if q in anchors and q not in native and adm[pi, :, ri].all()]
        check.require(common == tuple(expected_common), f"{stack}: inconsistent frozen C_0")
        check.require(all(exposure[layer][pi, ei] == routing["unit_exposure"][f"{stack}.{e}.{role}"]
                          for pi, role in enumerate(("w2", "w1", "w3")) for ei, e in enumerate(experts)),
                      f"{stack}: span exposure differs from the visits")
        panel_ids = set(panel["certainty"] + panel["random"])
        mask = np.array([[e in panel_ids or q in anchors for q in rungs] for e in experts])
        frozen.append(select.Wave0LayerEvidence(
            layer, projections, experts, tuple(record["span_weights"]), span, common, np.asarray(record["span_cell_b2"]),
            np.where(mask, obs, np.nan), mask, adm & mask, tuple(panel["certainty"]), tuple(panel["random"]), native))
    for manifest in waves:
        for unit in manifest["units"]:
            for e, q in unit["fill_cells"]:
                fill[unit["layer"]][e, rungs.index(q)] = True
    surface = select.fit_wave0_surface(frozen, rungs, config)
    prices, available, theta = select.build_executable_sparse_prices(
        surface, observed, acquired, admitted, exposure, price_mode=config.price_mode, fill_mask_by_layer=fill)
    for layer in prices:
        prices[layer][~available[layer]] = np.nan
    return SparsePoolPrices(surface, observed, available, prices, theta)


def pool_prices(base, spec, plan, plan_sha256, workers=None):
    """The cost document of the ``b2_pool`` field of a solve spec: the pinned decision, draw, capture manifest and receipts, and the pool."""
    check.require(spec.keys() == {"root", "decision", "draw", "capture_manifest", "source_tensors", "source_sha256", "receipts"} and spec["receipts"],
                  "b2_pool needs a decision, a draw, a capture manifest, the two source records and receipts")
    evidence = read_decision(base, spec["decision"], plan, plan_sha256)
    check_capture(base, spec["capture_manifest"], evidence)
    check_sources(base, spec["source_sha256"], spec["source_tensors"], evidence)
    return pool_cost_document(plan, plan_sha256, base / spec["root"], [read_pin(base, ref) for ref in spec["receipts"]], evidence,
                              draw_targets(base, spec["draw"], evidence), workers)
