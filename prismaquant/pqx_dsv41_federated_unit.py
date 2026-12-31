"""Federated DeepSeek-V4.1 unit digest checks and assembly records."""
from dataclasses import asdict
import os

from .dag_federated_contracts import Dsv41CellPlane, compute_dsv41_cell_wire_sha256
from .digests import IncrementalSha256
from .pqx_dsv41_dag import (
    PLANES, _POOL_DTYPES, _pool_file, check_unit_files, encode_plan, is_delta_plan, need, plan_allows_v11, uses_mxl1, write_dsv41_json,
)
from .safetensors_header import read_descriptor_header, safetensors_header_spans

_TORCH_DTYPE = {
    wire: f"torch.{name}" for wire, name in {
        **_POOL_DTYPES,
        "F32": "float32", "F64": "float64", "I8": "int8", "U8": "uint8", "I64": "int64",
        "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "BOOL": "bool",
    }.items()
}


def _file_cell_digests(path, tensors_sha256):
    blob = []
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        header, start, size = read_descriptor_header(fd, consume=lambda _, raw: blob.append(raw))
        safetensors_header_spans(blob[0], data_bytes=size - start, where=str(path))
        header.pop("__metadata__", None)
        whole, cells, planes = IncrementalSha256(), {}, []
        for name in sorted(header):
            row = header[name]
            whole.update(f"{name}|{_TORCH_DTYPE[row['dtype']]}|{tuple(row['shape'])}|".encode())
            lo, hi = (start + b for b in row["data_offsets"])
            raw = os.pread(fd, hi - lo, lo)
            need(len(raw) == hi - lo, f"{path}: truncated plane")
            whole.update(raw)
            planes.append(Dsv41CellPlane(name, row["dtype"], tuple(row["shape"]), raw))
            if len(planes) == len(PLANES):
                leaf, _, tail = name.partition("|")
                cells[f"{leaf}|{tail.partition('.')[0]}"] = compute_dsv41_cell_wire_sha256(planes)
                planes.clear()
    finally:
        os.close(fd)
    need(whole.hexdigest() == tensors_sha256 and not planes,
         f"{path}: the bytes differ from the digest of the marker")
    return cells


def unit_wire_digests(output, unit):
    digests = {}
    for file, meta in unit["files"].items():
        path = _pool_file(output / file)
        need(path.is_relative_to(output.resolve()), "wire outside the unit")
        cells = _file_cell_digests(path, meta["tensors_sha256"])
        need(cells.keys().isdisjoint(digests), "incomplete or duplicate cell")
        digests.update(cells)
    return digests


def write_federated_unit(output, spec, receipts, *, verifier_key):
    """Check every assembled tensor against the verifier. The result has no native job or memory sample."""
    unit, plan = spec["unit"], encode_plan(spec)
    need(unit["kind"] == "experts", "only routed experts can use volunteer wires")
    need(not unit.get("delta") and not is_delta_plan(plan), "federated volunteer wires do not support delta units")
    need(not uses_mxl1(plan, unit), "unsupported federated codec family")
    allow_v11 = plan_allows_v11(plan)
    need(spec.get("allow_v11", allow_v11) is allow_v11, "allow_v11 differs from the plan")
    groups, verified = {}, {}
    got = check_unit_files(output, unit, plan, spec["guard"], spec["digests"], spec["bind"],
                           rows=groups, allow_v11=allow_v11)
    for r in receipts:
        key = f"{r.leaf_id}|{r.rate_label}"
        need(r.verification_mode == "CANDIDATE" and r.authentic(verifier_key)
             and r.manifest_sha256 == spec["manifests"][r.leaf_id] and key not in verified,
             f"{key}: invalid verifier receipt")
        verified[key] = r
    digests = unit_wire_digests(output, got)
    need(verified.keys() == digests.keys() and len(verified) == len(got["cells"]), "unexpected federated cells")
    for rows in groups.values():
        for row in rows:
            key = f"{row['leaf']}|{row['format']}"
            r = verified[key]
            need(r.wire_sha256 == digests[key] and r.full_gram_distortion == row["proxy_error"]
                 and r.fp64_row_collapse_guard_passed is row["admitted"],
                 f"{key}: wire or verdict differs")
    write_dsv41_json(output / "unit.json", dict(got, schema="dsv41.federated_unit.v2", unit=unit,
        bind=spec["bind"], capture=spec["capture"], code_sha256=spec["code_sha256"],
        verified={key: r.sha256 for key, r in verified.items()},
        candidate_receipts={key: asdict(r) for key, r in verified.items()}))
