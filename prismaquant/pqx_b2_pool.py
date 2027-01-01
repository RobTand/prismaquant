"""Turn the B2 receipts of a published DSV4.1 pool into the one Stage 1 cost document that ``assemble_pqx_prices`` reads.

The chain of proof starts at a decision record, which the solve spec pins. It names the approved plan of each topology and the ``evidence``: the
checkpoint, the roster, the capture, the encode jobs and their pool manifest, the guard, the draw and the B2 method. ``POOL_MANIFEST.json`` has the digest of
each unit record, the record has the digest of each marker, and the marker has the tensor digest of its file. A receipt repeats the evidence
that its job found, and names the tensor digest of each file that it scored. This reader hashes every record and reads every tensor header and
checks the MXL1 exponent planes. The exporter hashes the payload that it copies. The spec also pins the map ``source_sha256`` of every source file that a release copies.
It must agree with the shard digests of the tensor record that the decision approves, and the approval of the solve covers the other files."""
import os
import stat

from .dag_federated_contracts import (
    Dsv41CellPlane, compute_dsv41_cell_wire_sha256, verify_dsv41_stage8_render_rebind,
)
from .digests import IncrementalSha256, bytes_sha256hex, is_sha256hex
from .pact_campaign_io import read_pin
from .pqx_b2_receipts import (
    CONTRACT, PLANES, POOL_GATE_ESTIMATOR, SCHEMA, _check_b2_row, check, draw_targets, pool_cost_document,
    pool_file_header, pool_leaves, read_pool, read_unit,
)
from .pqx_dsv41_contract import DECISION_SCHEMA_V2, check_decision_v2_agreement, check_method, measured
from .pqx_dsv41_sparse import SEED_CODE
from .pqx_release_compiler import STREAM_BLOCK_BYTES, _OPEN, _disk_gate_for, _hash_pipeline
from .pqx_spec import TORCH_TO_WIRE_DTYPE
from .urtq_spec import COLLAPSE_REL_FROB, COLLAPSE_ROW_MIN_REL_FROB, COLLAPSE_ROW_REL_FROB

DECISION_SCHEMA = "prismaquant.pqx_release_decision.v1"
_TORCH_NAME = {wire: name for name, wire in TORCH_TO_WIRE_DTYPE.items()}
_DIGESTS = ("config_sha256", "index_sha256", "source_tensors_sha256", "roster_sha256", "pool_manifest_sha256", "identity_sha256")
_BOUND = {"manifest_sha256", "capture_manifest_sha256", "plan_sha256", "depth_receipt_sha256", "generation_id", "pool"}
_METHOD = {"contract", "writer_sha256", "draw_sha256", "mask_sha256", "draw_role", "seed", "probes", "seq_len", "probe_distribution", "temperature"}


def _validate_evidence(evidence):
    check.require(isinstance(evidence, dict) and evidence.keys() == {*_DIGESTS, "bound", "guard", "b2"}
                  and isinstance(evidence["bound"], dict) and evidence["bound"].keys() - {SEED_CODE} == _BOUND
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


def pool_prices(base, spec, plan, plan_sha256, workers=None):
    """The cost document of the ``b2_pool`` field of a solve spec: the pinned decision, draw and capture manifest, the pool, and its receipts.
    ``probe`` takes the place of the receipts. It pins the selection of a probe campaign, whose prices do not come from these renders (#6661)."""
    fields = {"root", "decision", "draw", "capture_manifest", "source_tensors", "source_sha256"}
    check.require(spec.keys() in (fields | {"receipts"}, fields | {"probe"}) and (spec.get("receipts") or spec.get("probe")),
                  "b2_pool needs a decision, a draw, a capture manifest, the two source records and receipts")
    evidence = read_decision(base, spec["decision"], plan, plan_sha256)
    check_capture(base, spec["capture_manifest"], evidence)
    check_sources(base, spec["source_sha256"], spec["source_tensors"], evidence)
    targets = draw_targets(base, spec["draw"], evidence)
    if "probe" in spec:
        from .pqx_dsv41_probe_select import probe_release_costs
        return probe_release_costs(plan, plan_sha256, base / spec["root"], read_pin(base, spec["probe"]), evidence, targets, workers)
    return pool_cost_document(plan, plan_sha256, base / spec["root"], [read_pin(base, ref) for ref in spec["receipts"]], evidence, targets, workers)
