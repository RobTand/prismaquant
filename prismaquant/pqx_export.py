"""Export one or more solved PQX arms as releases: ``pact_campaign export-arm`` and ``export-arms`` with ``lane: "pqx"``.

The spec pins ``tiered_frontier.json`` and repeats the digest that a person approved (``approved_solve_sha256``). The exporter then derives each arm again from the
priced schedule (``pqx_tiered_solve.verify_arm``), so the summary cannot say another assignment or another use. From there each input has a digest: the plan and the B2 costs in ``prices.json``, the
evidence of the pool, the decision record, and the map ``source_sha256`` with the digest of each source shard and of each copied file. The exporter reads the pool records again and takes only the files that the solver priced. It never loads a pool tensor:
each pool file is hashed sequentially against its marker, selected byte ranges are streamed into aligned shards while verifying each span pin, and the written shard is read back on disk against the whole-file digest. Fixed tensors are
copied, renamed or widened as the ``artifact`` block of the plan says, and each file-backed table goes to its own file. Single-shard file-backed tables whose tensors match target shard order are extracted in a fused single pass over their source shard. Each source shard is hashed once, pinning the tensors that
come from it. A widened tensor is pinned by the digest of the BF16 bytes that were made from the checked source bytes. Multi-arm batch export (``export-arms``) shares source authentication, fused table extraction (using zero-copy reflink when confirmed by the filesystem, or gated copy-and-verify one member at a time to preserve ARC locality), FP8 widening, and layer-by-layer lockstep pool authentication across arms while producing releases and ``export.json`` records bit-for-bit identical to independent ``export-arm`` runs. The last step computes the stored and
resident bytes from the tensor records of the written files. Both must equal the solved arm, priced with the pinned runtime."""
from collections import Counter, defaultdict
from contextlib import suppress
from dataclasses import dataclass
import errno
from math import inf
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import stat
from tempfile import TemporaryDirectory
from threading import Lock

from . import pqx_release_compiler as _compiler, pqx_runtime
from .dag_federated_contracts import TrustedPoolSealContract
from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256, bytes_sha256hex, is_sha256hex
from .io_buffers import open_nofollow_directory, rename_new_at
from .io_engine import BoundedAsyncWriter, advise_dontneed_fd, ordered_process_map, ordered_thread_map
from .model_profiles import detect_profile
from .pact_campaign_io import pin, read_pin, require, write
from .prompt_encoder import read_inert_source_py
from .pqx_b2_pool import (
    PLANES, _TORCH_NAME, pool_file_header, pool_leaves,
    pool_tensor_digests as _b2_pool_tensor_digests, read_decision, read_pool,
)
from .pqx_dsv41_mode_a import verify_mode_a_pool
from .pqx_pool import _check_sha256_pin, _verify_digest
from .pqx_release_compiler import (
    ALIGN_4K, PqxLeaf, Plane, STREAM_BLOCK_BYTES, _OPEN, _PrewrittenTables, _build_aligned_header,
    _disk_gate_for, _disk_gate_for_paths, _finalize_pqx_release, _fsync_dir, _hash_pipeline,
    _hash_source_shard_stream, _place_table_copy, _plan_release_shards, _read_regular, _regular_handle,
    _shard_plan, _stream_io_context, _validate_pqx_release_inputs, _verify_written_file,
    _write_all_fd, build_physical_owner_map, compile_pqx_release, read_checkpoint_headers,
    source_assets, source_planes, write_aligned_shard,
)
from .pqx_schedule import PQX_RUNTIME
from .pqx_spec import pqx_owner_ranks, resolve_moe_expert_role, unit_allows_half_bits
from .pqx_tiered_solve import verify_arm
from .pqx_topology import TOPOLOGIES
from .safetensors_header import _read_shard_header, _strict_json_object, read_descriptor_header, validate_header_spans
from .source_read_plan import weight_block_size
from .urtq_names import allows_v11
from .urtq_spec import check_urtq_tensors, leaf_descriptor, moe_plan_table_bytes, parse_urtq_format_name

SCHEMA = "prismaquant.pqx_export.v2"
BATCH_SCHEMA = "prismaquant.pqx_export_batch.v1"
_NEEDED = {"solved", "approved_solve_sha256", "arm", "pool", "source_sha256"}
_FIELDS = {"lane", "control", "experiment", "model", "shard_size_mb", "workers", "mode_a", "verifier_public_key", *_NEEDED}
_BATCH_NEEDED = {"lane", "pool", "source_sha256", "arms"}
_BATCH_FIELDS = {"schema", "model", "shard_size_mb", "workers", "mode_a", "verifier_public_key", *_BATCH_NEEDED}
_BATCH_ARM_NEEDED = {"output", "solved", "approved_solve_sha256", "arm"}
_BATCH_ARM_FIELDS = {"control", "experiment", "shard_size_mb", "mode_a", "verifier_public_key", *_BATCH_ARM_NEEDED}
#: The values of ``PQX_EMBED_MODE`` and ``PQX_ENGRAM_MODE`` in the runtime, by the tier of a table in the plan. The runtime reads Engram rows from files only.
EMBED_MODES = {"resident": "resident", "host_pinned": "host_ram", "local_nvme": "nvme", "remote_rdma": "rdma"}
ENGRAM_MODES = {"local_nvme": "nvme", "remote_rdma": "rdma"}
_LAYER = re.compile(r"layers\.(\d+)\.")


def pool_file_planes(item):
    """``{tensor name: Plane}`` of the named tensors of one pool file, from its header."""
    path, names = item
    header, start = pool_file_header(path)
    require(names <= header.keys(), f"{path}: the pool file lacks {sorted(names - header.keys())[:1]}")
    return {n: Plane(header[n]["dtype"], tuple(header[n]["shape"]), path, *(start + b for b in header[n]["data_offsets"])) for n in sorted(names)}


def pool_tensor_digests(path, tensors_sha256, names, stage8=None, *, observed_cells=None):
    """``{tensor name: SHA-256}`` of the named tensors of a pool file, after one pass over all its bytes gives the digest of its marker.

    That digest covers the name, the type, the shape and the bytes of each tensor, in name order."""
    if stage8 is not None or observed_cells is not None:
        with _disk_gate_for(path):
            return _b2_pool_tensor_digests(path, tensors_sha256, names, stage8, observed_cells=observed_cells)
    header, start = pool_file_header(path)
    ordered = sorted(header)
    contiguous, cursor = True, 0
    for name in ordered:
        a, b = header[name]["data_offsets"]
        if a != cursor or b < a:
            contiguous = False
            break
        cursor = b
    whole, out = IncrementalSha256(), {}
    fd = os.open(path, _OPEN)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"{path} is not a regular file")
        with _disk_gate_for(path), _hash_pipeline() as hpipe:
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
                            if not buf:
                                raise ValueError(f"{path}: truncated file")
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
                        if not chunk:
                            raise ValueError(f"{path}: truncated file")
                        hpipe.submit((whole, one), chunk)
                        pos += len(chunk)
                    if one is not None:
                        hpipe.sync()
                        out[name] = one.hexdigest()
            hpipe.sync()
    finally:
        os.close(fd)
    require(whole.hexdigest() == tensors_sha256 and out.keys() == names, f"{path}: the bytes differ from the digest of the marker")
    return out


def _source_shard_digests(path, size, start, shard, want, keys=None):
    """Authenticate one source shard and return digests for ``keys``."""
    return _hash_source_shard_stream(path, size, start, shard, want, keys)


def _table_fusion_spec(relpath, table_planes, fixed_of, shard_of, source, headers, starts, sizes):
    """Return ``(shard_name, src_to_dst)`` when a dedicated table can be extracted in one fused pass over its source shard, else ``None``."""
    if not table_planes or any(name not in fixed_of for name in table_planes):
        return None
    src_to_dst = {}
    shard_names = set()
    for dst_name in table_planes:
        src_name = fixed_of[dst_name]
        if src_name in src_to_dst:
            return None
        src_to_dst[src_name] = dst_name
        shard_names.add(shard_of[src_name])
    if len(shard_names) != 1:
        return None
    shard_name = next(iter(shard_names))
    parts = {k: (dict(dtype=p.dtype, shape=list(p.shape)), (p.path, p.begin, p.end)) for k, p in table_planes.items()}
    dst_order, _, _, _ = _build_aligned_header(relpath, parts, align_bytes=ALIGN_4K)
    shard_path = str(source / shard_name)
    tensors = headers[shard_name]["tensors"]
    start = starts[shard_name]
    for dst_name in dst_order:
        src_name = fixed_of[dst_name]
        plane = table_planes[dst_name]
        begin, end = tensors[src_name]["data_offsets"]
        if (plane.path, plane.begin, plane.end) != (shard_path, start + begin, start + end):
            return None
    spans = validate_header_spans(tensors, data_bytes=sizes[shard_name] - start, where=shard_name)
    src_order = [src_to_dst[k] for _, _, k in spans if k in src_to_dst]
    if src_order != dst_order:
        return None
    return shard_name, src_to_dst


def _extract_fused_table_and_hash_shard(
    source_path,
    size,
    start,
    shard,
    want_sha256,
    needed_keys,
    destination,
    table_planes,
    src_to_dst,
    *,
    block_bytes=STREAM_BLOCK_BYTES,
):
    """Authenticate ``source_path`` and write dedicated aligned table ``destination`` in one sequential pass.

    Returns ``(source_digests, {"sha256": dst_sha256, "bytes": dst_bytes})``. Fails closed and unlinks
    ``destination`` if header validation, source SHA-256 verification, EOF check, or async write fails.
    """
    source_path, destination = Path(source_path), Path(destination)
    _check_sha256_pin(want_sha256)
    parts = {k: (dict(dtype=p.dtype, shape=list(p.shape)), (p.path, p.begin, p.end)) for k, p in table_planes.items()}
    dst_order, dst_payload, _, dst_raw = _build_aligned_header(destination, parts, align_bytes=ALIGN_4K)
    dst_prefix = len(dst_raw).to_bytes(8, "little") + dst_raw
    dst_total_bytes = len(dst_prefix) + dst_payload
    header_sha256 = shard.get("header_sha256")
    src_file_hasher, dst_file_hasher, digests = IncrementalSha256(), IncrementalSha256(), {}
    dst_file_hasher.update(dst_prefix)

    def consume(prefix, raw):
        src_file_hasher.update(prefix)
        src_file_hasher.update(raw)
        if header_sha256 is not None and bytes_sha256hex(raw) != header_sha256:
            raise ValueError(f"{source_path.name}: shard header changed since planning")

    src_fd = os.open(source_path, _OPEN)
    created = False
    try:
        info = os.fstat(src_fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError(f"{source_path.name} is not a regular file of the expected size")
        actual, offset, length = read_descriptor_header(
            src_fd, consume=consume, loads=lambda raw: _strict_json_object(raw, where=source_path.name))
        actual.pop("__metadata__", None)
        if length != size:
            raise ValueError(f"{source_path.name}: file " + ("grew" if length > size else "truncated"))
        if offset != start or actual != shard["tensors"]:
            raise ValueError(f"{source_path.name}: shard header or offsets changed since planning")
        spans = validate_header_spans(actual, data_bytes=size - offset, where=source_path.name)
        if [src_to_dst[k] for _, _, k in spans if k in src_to_dst] != dst_order:
            raise ValueError(f"{source_path.name}: shard tensor order changed since planning")
        destination.parent.mkdir(exist_ok=True)
        with _disk_gate_for_paths(source_path, destination), open(destination, "xb") as output:
            created = True
            dst_fd = output.fileno()
            with (
                BoundedAsyncWriter(
                    max_pending=2,
                    max_pending_bytes=2 * block_bytes,
                    max_workers=1,
                    name="pq-table-write",
                ) as writer,
                _hash_pipeline() as hpipe,
            ):
                writer.submit(_write_all_fd, dst_fd, dst_prefix, destination, nbytes=len(dst_prefix))
                buf, view, buf_start, buf_end = b"", memoryview(b""), start, start
                for begin, end, key in spans:
                    is_table = key in src_to_dst
                    span_hash = IncrementalSha256() if (needed_keys is None or key in needed_keys or is_table) else None
                    pos, span_end = start + begin, start + end
                    while pos < span_end:
                        if pos >= buf_end:
                            take = min(block_bytes, size - pos)
                            buf = os.pread(src_fd, take, pos)
                            if not buf:
                                raise ValueError(f"{source_path.name}: truncated file")
                            buf_start, buf_end = pos, pos + len(buf)
                            view = memoryview(buf)
                        take = min(span_end, buf_end) - pos
                        chunk = view[pos - buf_start:pos - buf_start + take]
                        if is_table:
                            owned = buf if (pos == buf_start and take == len(buf)) else bytes(chunk)
                            writer.submit(_write_all_fd, dst_fd, owned, destination, nbytes=len(owned))
                            hpipe.submit((src_file_hasher, span_hash, dst_file_hasher), owned)
                        else:
                            hpipe.submit((src_file_hasher, span_hash), chunk)
                        pos += take
                    if span_hash is not None:
                        hpipe.sync()
                        digests[key] = span_hash.hexdigest()
                hpipe.sync()
                _verify_digest(src_fd, size, src_file_hasher.hexdigest(), want_sha256, source_path.name)
            os.fsync(dst_fd)
        os.chmod(destination, 0o444)
    except BaseException:
        if created:
            with suppress(OSError):
                os.unlink(destination)
        raise
    finally:
        os.close(src_fd)
    return digests, dict(sha256=dst_file_hasher.hexdigest(), bytes=dst_total_bytes)


def widen_plane(weight, scale, block, path, pins, *, rows=4096):
    """``(Plane, SHA-256)`` of a scaled E4M3 matrix, decoded to BF16 in ``path`` a bounded number of rows at a time. The result is exact, or it is refused.

    ``pins`` has the digests of the two source planes. They cover the bytes that this decoder used, so a file that changed after its shard was checked is refused.
    A finite E4M3 value has 4 significant bits and a size from 2^-9 to 448. With a scale from 2^-117 to 2^118 the product is a normal BF16 number."""
    import torch
    from .fp8_block_decode import dequant_fp8_block_weight

    (n, k), (down, across) = weight.shape, block
    require((weight.dtype, scale.dtype) == ("F8_E4M3", "F8_E8M0") and tuple(scale.shape) == (-(-n // down), -(-k // across)), f"{path}: unsupported scaled source")
    grid, rows, used, made = scale.shape[1], rows // down * down, (IncrementalSha256(), IncrementalSha256()), IncrementalSha256()
    with _disk_gate_for_paths(weight.path, scale.path, path), _regular_handle(weight.path) as values, _regular_handle(scale.path) as scales, open(path, "xb") as output:
        values.seek(weight.begin), scales.seek(scale.begin)
        for lo in range(0, n, rows):
            m = min(rows, n - lo)
            blocks = [bytearray(f.read(a * b)) for f, a, b in ((values, m, k), (scales, -(-m // down), grid))]
            for digest, raw in zip(used, blocks):
                digest.update(raw)
            w, s = (torch.frombuffer(raw, dtype=torch.uint8).view(-1, width) for raw, width in zip(blocks, (k, grid)))
            require(bool(((w & 127) != 127).all() and (s >= 10).all() and (s <= 245).all()), f"{path}: a value cannot be widened exactly")
            wide = dequant_fp8_block_weight(w.view(torch.float8_e4m3fn), s, block).contiguous().view(torch.uint8).numpy()
            made.update(wide)
            output.write(wide)
    require(tuple(digest.hexdigest() for digest in used) == tuple(pins), f"{weight.path}: the bytes that were widened differ from the checked source")
    return Plane("BF16", weight.shape, str(path), 0, 2 * n * k), made.hexdigest()


def _file_bytes(release):
    """``{tensor: stored bytes}`` of every tensor file of a release, the tables in folders included."""
    spans = {}
    for path in sorted(Path(release).rglob("*.safetensors")):
        header, _, _ = _read_shard_header(str(path))
        header.pop("__metadata__", None)
        require(spans.keys().isdisjoint(header), f"{path.name}: a tensor is in two files")
        spans |= {k: h["data_offsets"][1] - h["data_offsets"][0] for k, h in header.items()}
    return spans


def release_bytes(release, plan, memory_split, runtime=None):
    """``(stored payload bytes, resident bytes of each rank)`` of a written release for the topology of its plan.

    Every number comes from the tensor records of the files. The plan gives only the placement. ``memory_split`` ends the names of the
    fixed tensors that split over the tensor ranks. The pinned runtime holds each plane of a routed expert in a slab slot. A table is on its
    owner ranks when its tier is ``resident``, and on no rank in any other tier."""
    ranks, degree = TOPOLOGIES[plan["release_topology"]]
    spans, resident, experts = _file_bytes(release), [0] * ranks, defaultdict(Counter)
    slot, table = (lambda n: n), moe_plan_table_bytes
    if runtime:
        rc = pqx_runtime.contract_v2() if allows_v11(plan) else pqx_runtime.contract()
        slot, table = rc.aligned_slab_slot, rc.urtq1_moe_table_bytes
    stored, stacks = sum(spans.values()), defaultdict(set)
    for name, unit in plan["units"].items():
        trellis, su, sv = (spans.pop(f"{name}.{p}") for p in ("ext.trellis", "su", "sv"))
        del spans[f"{name}.urtq1"]
        axis, role = unit.get("tp_axis", "replicated"), resolve_moe_expert_role(name) if unit["structure"] == "routed_moe" else None
        parts = [trellis // (1 if axis == "replicated" else degree), su // (degree if axis == "row" else 1), sv // (degree if axis == "column" else 1)]
        held = sum(map(slot, parts)) if role else sum(parts)
        for r in pqx_owner_ranks(unit, ranks, name) or range(ranks):
            resident[r] += held
            if role:
                stacks[role[0]].add(role[1])
                experts[role[0]][r] += role[2] == "down"
    for stack, counts in experts.items():
        for r, n in counts.items():
            resident[r] += table(n, 3 if plan.get("gated", True) else 2, len(stacks[stack]))
    tables = {k: t for t in plan["tables"] for k in (t["tensor"], t["tensor"].removesuffix("weight") + "scale")}
    stages = plan.get("partition", {}).get("stages")
    for name, size in spans.items():
        layer, split = _LAYER.match(name), degree if name.endswith(memory_split) else 1
        if name in tables:
            owner, split = pqx_owner_ranks(tables[name], ranks, name) if tables[name]["tier"] == "resident" else (), 1
        elif stages is None:
            owner = range(ranks)
        else:
            owner = [next(i for i, s in enumerate(stages) if (int(layer[1]) in s["layers"] if layer else name in s["fixed"]))]
        for r in owner:
            resident[r] += size // split
    return stored, resident


def _deep(base, change):
    return base | {k: _deep(base.get(k, {}), v) if isinstance(v, dict) else v for k, v in change.items()}


def serve_modes(tables, embedding):
    """The table settings of the runtime for the tiers of a plan. One setting serves all Engram tables, so they need one tier."""
    embed = {t["tier"] for t in tables if t["tensor"].startswith(embedding)} or {"resident"}
    engram = {t["tier"] for t in tables if not t["tensor"].startswith(embedding)}
    require(len(embed) == 1 and embed <= EMBED_MODES.keys() and len(engram) <= 1 and engram <= ENGRAM_MODES.keys(), f"the runtime has no table settings for embed {sorted(embed)}, Engram {sorted(engram)}")
    return dict(PQX_EMBED_MODE=EMBED_MODES[embed.pop()], **{"PQX_ENGRAM_MODE": ENGRAM_MODES[t] for t in engram})


def check_source_files(source, sums, shards, needed, profile_id=None):
    """``{name: path}`` of the files that a release copies beside the tensors. The approved map has a digest for these files and the shards, and for nothing else."""
    assets = source_assets(source) | {name: source / name for name in needed}
    require(sums.keys() == {*shards, *assets} and all(is_sha256hex(v) for v in sums.values()),
            f"source_sha256 needs the SHA-256 of each source shard and each copied file, and of nothing else: {sorted(sums.keys() ^ {*shards, *assets})[:3]}")
    for name, path in sorted(assets.items()):
        resolved = path.resolve()
        require(resolved == source.resolve() / name and resolved.is_relative_to(source.resolve()) and path.is_file(),
                f"{name}: a release needs this file of the source, not behind a link")
        if name.lower().endswith(".py"):
            require(name in needed, f"{name}: unapproved Python asset")
            try:
                read_inert_source_py(source, name, sums[name], **({"profile_id": profile_id} if profile_id else {}))
            except ValueError as exc:
                raise ValueError(f"{name}: the source file differs from its approved digest or import policy ({exc})") from exc
        else:
            require(bytes_sha256hex(_read_regular(path)) == sums[name], f"{name}: the source file differs from its approved digest")
    return assets


def _section_key(key, embedding):
    layer = _LAYER.match(key)
    return int(layer[1]) + 1 if layer else 0 if key.startswith(embedding) else inf


def _reindex_pool_cells(cached_cells, plan, pool_root):
    """Validate cached raw pool cells against a second arm's plan without re-reading pool metadata."""
    units, leaves, cells = plan["units"], pool_leaves(plan), {}
    for row, data, digest in cached_cells.values():
        unit, fmt = leaves.get(row["leaf"]), row["format"]
        require(unit is not None and (unit, fmt) not in cells, f"{data}: unknown or duplicate cell {row['leaf']}|{fmt}")
        require(row["shape"] == [units[unit]["out_features"], units[unit]["in_features"]], f"{unit}|{fmt}: the shape differs from the plan")
        cells[unit, fmt] = row, data, digest
    require(cells, f"no pool cells below {pool_root}")
    return cells


def _release_decisions(spec, manifest, pool, evidence, selection):
    require(not manifest.get("federated_candidate"), "cannot export a volunteer candidate pool")
    if "mode_a" not in manifest and "mode_a" not in spec:
        return {}
    require("mode_a" in manifest and "mode_a" in spec and is_sha256hex(spec.get("verifier_public_key")),
            "missing trusted Stage 8 manifest, seal or verifier key")
    seal = TrustedPoolSealContract(**spec["mode_a"])
    for root in (str(pool.resolve()), evidence["bound"]["pool"]):
        seal.verify_release_input(root, evidence["pool_manifest_sha256"])
    return verify_mode_a_pool(manifest, seal, bytes.fromhex(spec["verifier_public_key"]), selection=selection)


@dataclass
class _PreparedArm:
    spec: dict
    summary: dict
    inputs: dict
    plan: dict
    v11: bool
    arm: dict
    assignment: dict
    point: dict
    source: Path
    pool: Path
    config: dict
    release: object
    headers: dict
    starts: dict
    sizes: dict
    held: dict
    sums: dict
    assets: dict
    embedding: str
    modes: dict
    owners: dict
    wanted: dict
    chosen: dict
    digests: dict
    stage8: dict
    build: dict
    fixed_of: dict
    shard_of: dict
    used: set
    files: dict
    fixed: dict
    wide: dict
    block: tuple | None
    private: dict
    shard_size_mb: int


def _prepare_arm(spec, base, *, workers=None, source_meta_cache=None, pool_cache=None):
    """Validate every fail-closed contract of one PQX export arm without reading payload bytes."""
    require(spec.keys() <= _FIELDS and _NEEDED <= spec.keys(), f"PQX export fields {sorted(spec.keys() ^ _NEEDED)}")
    require(spec["solved"]["sha256"] == spec["approved_solve_sha256"], "the solve is not the approved one")
    summary, root = read_pin(base, spec["solved"]), pin(base, spec["solved"]).path.parent
    require("points" in summary["arms"].get(spec["arm"], {}), f"arm {spec['arm']} has no solution: {summary['arms'].get(spec['arm'], {}).get('status', 'unknown arm')}")
    plan, inputs = read_pin(root, summary["prices"])["inputs"], summary["inputs"]
    v11 = allows_v11(plan)
    identity = pqx_runtime.identity_v2 if v11 else pqx_runtime.identity
    require(inputs.get("runtime") == PQX_RUNTIME and summary["runtime"] == identity(), "a release needs a solve that is priced with the pinned runtime")
    arm, assignment = verify_arm(summary, root, plan, spec["arm"])
    require(arm["use"] == "release" or spec.get(arm["use"]) is True, f"arm {spec['arm']} has the use {arm['use']}, so its export must say {arm['use']}: true")
    (point,), (costs,) = arm["points"].values(), (read_pin(root, ref) for ref in plan["sensitivity"])
    decision = {k: v for k, v in summary["decision"].items() if k != "byte_count"}
    require(decision["sha256"] == inputs["b2_pool"]["decision"]["sha256"] and read_decision(root, decision, plan, inputs["plan_inputs"]["sha256"]) == costs["evidence"],
            "the decision record does not approve these prices")
    require(spec["source_sha256"]["sha256"] == inputs["b2_pool"]["source_sha256"]["sha256"], "the approved solve is for another source_sha256")
    source, pool = Path(spec.get("model", plan["model"])), base / spec["pool"]
    config = read_pin(source, dict(path="config.json", sha256=plan["config_sha256"]))
    read_pin(source, dict(path="model.safetensors.index.json", sha256=plan["index_sha256"]))
    profile = detect_profile(str(source), config=config)
    release = profile.release()
    sums = read_pin(base, spec["source_sha256"])
    encoder = profile.structure_spec().prompt_encoder
    needed_assets = {"tokenizer.json", *getattr(encoder, "identity_paths", ())}

    source_key = str(source.resolve())
    if source_meta_cache is not None and source_key in source_meta_cache:
        headers, starts, sizes, held, checked_assets = source_meta_cache[source_key]
    else:
        headers, _, starts, sizes = read_checkpoint_headers(source)
        held = source_planes(source, headers, starts)
        checked_assets = {}
        if source_meta_cache is not None:
            source_meta_cache[source_key] = (headers, starts, sizes, held, checked_assets)
    assets_key = (spec["source_sha256"]["sha256"], tuple(sorted(needed_assets)), profile.name)
    if assets_key in checked_assets:
        assets = checked_assets[assets_key]
    else:
        assets = check_source_files(source, sums, headers, needed_assets, profile.name)
        checked_assets[assets_key] = assets

    embedding = profile.embedding_name() + "."
    modes = serve_modes(plan["tables"], embedding)
    owners = build_physical_owner_map(plan, headers, strip_suffixes=profile.structure_spec().text_only_strip_suffixes)

    pool_key = (str(pool.resolve()), bytes_sha256hex(codec.encoded(costs["evidence"])), v11)
    if pool_cache is not None and pool_key in pool_cache:
        cells = _reindex_pool_cells(pool_cache[pool_key], plan, pool)
    else:
        cells = read_pool(pool, plan, costs["evidence"], workers)
        if pool_cache is not None:
            pool_cache[pool_key] = cells

    pool_digest = costs["evidence"]["pool_manifest_sha256"]
    manifest = read_pin(pool, dict(path="POOL_MANIFEST.json", sha256=pool_digest))
    stage8, build = {}, {}
    if "mode_a" in manifest or "mode_a" in spec:
        build["trusted_pool_manifest_sha256"] = pool_digest
    decisions = _release_decisions(
        spec, manifest, pool, costs["evidence"],
        {cells[unit, fmt][0]["leaf"]: fmt for unit, fmt in assignment.items()} if build else None,
    )

    wanted, chosen, digests = defaultdict(set), {}, {}
    for unit, fmt in assignment.items():
        row, name, digest = cells.get((unit, fmt), ({}, None, None))
        require(row.get("admitted") is True, f"{unit}|{fmt}: the pool does not admit the selected cell")
        require(costs["per_unit"][unit][fmt]["render"] == dict(file=name, tensors_sha256=digest), f"{unit}|{fmt}: the pool holds other bytes than those that were priced")
        path = str(pool / name)
        if "mode_a" in manifest:
            stage8[path] = costs["per_unit"][unit][fmt]["render"], decisions
        digests[path], chosen[unit] = digest, (row, path, {p: f"{row['leaf']}|{fmt}.{p}" for p in PLANES})
        wanted[path].update(chosen[unit][2].values())

    require(all(t["kind"] == "raw" for t in plan["tables"]), "only raw tables have an exporter")
    fixed_of = {name: entry["source"] for name, entry in owners["fixed_tensors"].items()}
    shard_of = {k: name for name, shard in headers.items() for k in shard["tensors"]}
    used = {k for entry in owners["fixed_tensors"].values() for k in entry.values()}
    files, fixed, wide = defaultdict(dict), {}, {}
    for name, entry in owners["fixed_tensors"].items():
        table = next((re.sub(pattern, file, name) for pattern, file in release.table_files if re.fullmatch(pattern, name)), None)
        if "scale" in entry:
            wide[name] = held[entry["source"]], held[entry["scale"]]
        else:
            (fixed if table is None else files[table])[name] = held[entry["source"]]
    block = weight_block_size(config, str(source)) if wide else None
    private = dict(
        assignment_sha256=point["assignment"]["sha256"], roster_sha256=plan["roster_sha256"],
        solved_sha256=spec["solved"]["sha256"], decision_sha256=summary["decision"]["sha256"],
        pool_manifest_sha256=pool_digest,
        capture=list(costs["evidence"]["bound"].values()), paths=[str(source), str(pool)], **build,
    )
    return _PreparedArm(
        spec=spec, summary=summary, inputs=inputs, plan=plan, v11=v11, arm=arm, assignment=assignment,
        point=point, source=source, pool=pool, config=config, release=release,
        headers=headers, starts=starts, sizes=sizes, held=held, sums=sums, assets=assets,
        embedding=embedding, modes=modes, owners=owners, wanted=dict(wanted), chosen=chosen,
        digests=digests, stage8=stage8, build=build, fixed_of=fixed_of, shard_of=shard_of, used=used,
        files=dict(files), fixed=fixed, wide=wide, block=block, private=private,
        shard_size_mb=spec.get("shard_size_mb", 4096),
    )


def _assemble_arm_leaves(prepared, pool_planes):
    """Build ``(leaves, atoms, key_of, file_of, pool_key_of)`` for one prepared arm from resolved pool planes."""
    leaves, atoms, key_of, file_of, pool_key_of = {}, defaultdict(list), {}, {}, {}
    for unit, (row, path, names) in prepared.chosen.items():
        rate = parse_urtq_format_name(prepared.assignment[unit], allow_v11=prepared.v11)
        leaf = prepared.owners["recipe_to_leaf"][unit]
        entry = prepared.owners["expected_leaves"][leaf]
        own = {p: pool_planes[path][n] for p, n in names.items()}
        check_urtq_tensors({p: dict(dtype=x.dtype, shape=list(x.shape)) for p, x in own.items()},
                           rate, row["scale_dtype"], [entry["out_f"], entry["in_f"]], allow_v11=prepared.v11)
        require(type(rate) is int or unit_allows_half_bits(entry, leaf, native=True), f"{leaf}: fractional URTQ1 rate disabled")
        leaves[leaf] = PqxLeaf(leaf_descriptor(rate, row["scale_dtype"], allow_v11=prepared.v11), own, dict.fromkeys(own), entry["in_f"] * entry["out_f"])
        for p, n in names.items():
            release_key = f"{leaf}.{p}"
            key_of[path, n], file_of[release_key], pool_key_of[release_key] = release_key, path, n
            atoms[leaf, path].append(release_key)
    return leaves, atoms, key_of, file_of, pool_key_of


def _build_arm_sections(prepared, atoms):
    """Ordered ``[(section_key, [group_keys, ...]), ...]`` matching ``export_pqx_arm``."""
    sections = defaultdict(lambda: defaultdict(list))
    for (leaf, path), keys in atoms.items():  # All leaves of one pool file go to one shard, so each file is hashed once.
        sections[_section_key(leaf + ".", prepared.embedding)][0, path] += keys
    for name in [*prepared.fixed, *prepared.wide]:
        sections[_section_key(name, prepared.embedding)][1, name.rpartition(".")[0]].append(name)
    return [(sec, [keys for _, keys in sorted(parts.items())]) for sec, parts in sorted(sections.items())]

def _finalize_arm_export(prepared, result, output):
    """Verify 0 B stored/resident byte delta on disk and write ``output/export.json``."""
    stored, resident = release_bytes(output / "release", prepared.plan, tuple(prepared.release.fixed_split), PQX_RUNTIME)
    delta = [stored - prepared.arm["wire_bytes"], *(a - b for a, b in zip(resident, prepared.arm["resident_by_rank"], strict=True))]
    require(not any(delta), f"the release differs from the solved arm by {delta} stored and resident bytes")
    start = prepared.summary["deployment"]
    return write(output, "export.json", codec.encoded(dict(
        schema=SCHEMA, arm=prepared.spec["arm"], use=prepared.arm["use"], topology=prepared.plan["release_topology"],
        runtime=prepared.summary["runtime"], inputs={k: v for k, v in prepared.spec.items() if k != "workers"},
        source_sha256=prepared.spec["source_sha256"]["sha256"], decision_sha256=prepared.summary["decision"]["sha256"],
        assignment_sha256=prepared.point["assignment"]["sha256"], bpp=prepared.arm["bpp"], routed_mean_bpw=prepared.arm["routed_mean_bpw"],
        dense_mix=prepared.arm["dense_mix"], must_understand=result["summary"]["must_understand"], stored_bytes=stored,
        resident_by_rank=resident, delta_bytes=delta,
        conditions={k: prepared.inputs[k] for k in ("context_tokens", "sequences", "kv_cache_bytes")} | dict(
            required_mem_available_bytes=prepared.arm["required_mem_available_bytes"], envelope=prepared.summary["envelope"],
            memory_basis=prepared.arm["memory_basis"]) | {k: prepared.arm[k] for k in ("reserve_bytes", "reserve_floor_bytes", "reserve_basis", "mem_available_basis") if k in prepared.arm},
        files=result["files"], tables={t["tensor"]: t["tier"] for t in prepared.plan["tables"]}, **prepared.build,
        serve=dict(env=start["env"] | prepared.modes | dict(PQX_RELEASE_SHA256=result["sha256sums_sha256"]),
                   args=["--load-format", "pqx", "--language-model-only", *start["args"]]))))


def export_pqx_arm(spec, base, output):
    """Write ``output/release`` and the record ``output/export.json``."""
    workers = spec.get("workers")
    prepared = _prepare_arm(spec, base, workers=workers)
    pool_planes = dict(zip(prepared.wanted, ordered_process_map(pool_file_planes, prepared.wanted.items(), max_workers=workers), strict=True))
    leaves, atoms, key_of, file_of, _ = _assemble_arm_leaves(prepared, pool_planes)
    ordered_sections = _build_arm_sections(prepared, atoms)

    # Identify dedicated file-backed tables whose planes all come sequentially from one source shard.
    fusable_by_shard = {}
    for relpath, table_planes in sorted(prepared.files.items()):
        fused = _table_fusion_spec(relpath, table_planes, prepared.fixed_of, prepared.shard_of,
                                   prepared.source, prepared.headers, prepared.starts, prepared.sizes)
        if fused is not None and fused[0] not in fusable_by_shard:
            fusable_by_shard[fused[0]] = (relpath, table_planes, fused[1])

    locks = {name: Lock() for name in prepared.headers}
    fused_table_lock = Lock()
    checked, widened, prewritten = {}, {}, _PrewrittenTables()

    eager_wide = {}
    deferred_wide = {}
    for name, pair in sorted(prepared.wide.items()):
        entry = prepared.owners["fixed_tensors"][name]
        if prepared.shard_of[entry["source"]] in fusable_by_shard or prepared.shard_of[entry["scale"]] in fusable_by_shard:
            deferred_wide[name] = pair
        else:
            eager_wide[name] = pair
    deferred_locks = {name: Lock() for name in deferred_wide}

    with (
        TemporaryDirectory(dir=output, prefix=".widened-") as tmp,
        TemporaryDirectory(dir=output, prefix=".tables-") as tmp_tables,
        _stream_io_context(workers, prewritten=prewritten),
    ):
        deferred_paths = {}
        for i, (name, (weight, _)) in enumerate(sorted(deferred_wide.items())):
            n, k = weight.shape
            path = Path(tmp, f"d{i}")
            deferred_paths[name] = path
            prepared.fixed[name] = Plane("BF16", weight.shape, str(path), 0, 2 * n * k)

        def source_digests(name):
            """The digests of the tensors that a release takes from one source shard, scales too, after its bytes match its pin. The shard is hashed once."""
            if name in fusable_by_shard:
                with fused_table_lock:
                    with locks[name]:
                        if name not in checked:
                            relpath, table_planes, src_to_dst = fusable_by_shard[name]
                            keys = {k for k in prepared.used if prepared.shard_of[k] == name}
                            staged_path = Path(tmp_tables, relpath)
                            digests_in_shard, written = _extract_fused_table_and_hash_shard(
                                prepared.source / name, prepared.sizes[name], prepared.starts[name],
                                prepared.headers[name], prepared.sums[name], keys, staged_path, table_planes, src_to_dst,
                            )
                            checked[name] = digests_in_shard
                            table_pins = {dst: digests_in_shard[prepared.fixed_of[dst]] for dst in table_planes}
                            prewritten.put(table_planes, table_pins, staged_path, written["bytes"], written["sha256"])
                        return checked[name]
            with locks[name]:
                if name not in checked:
                    keys = {k for k in prepared.used if prepared.shard_of[k] == name}
                    checked[name] = _source_shard_digests(
                        prepared.source / name, prepared.sizes[name], prepared.starts[name],
                        prepared.headers[name], prepared.sums[name], keys,
                    )
                return checked[name]

        def ensure_deferred_widened(name):
            with deferred_locks[name]:
                if name not in widened:
                    entry = prepared.owners["fixed_tensors"][name]
                    pins = [source_digests(prepared.shard_of[key])[key] for key in (entry["source"], entry["scale"])]
                    _, digest = widen_plane(*deferred_wide[name], prepared.block, deferred_paths[name], pins)
                    widened[name] = digest
                return widened[name]

        def authenticate(keys):
            plain = {}
            for k in keys:
                if k in prepared.fixed_of:
                    if k in widened:
                        plain[k] = widened[k]
                    elif k in deferred_wide:
                        plain[k] = ensure_deferred_widened(k)
                    else:
                        src_key = prepared.fixed_of[k]
                        plain[k] = source_digests(prepared.shard_of[src_key])[src_key]
            for path in dict.fromkeys(file_of[k] for k in keys if k in file_of):
                plain |= {key_of[path, n]: sha for n, sha in pool_tensor_digests(path, prepared.digests[path], prepared.wanted[path], prepared.stage8.get(path)).items()}
            return plain

        def widen_eager(item):
            i, (name, pair) = item
            entry = prepared.owners["fixed_tensors"][name]
            pins = [source_digests(prepared.shard_of[key])[key] for key in (entry["source"], entry["scale"])]
            return name, widen_plane(*pair, prepared.block, Path(tmp, str(i)), pins)

        for name, (plane, digest) in ordered_thread_map(widen_eager, enumerate(sorted(eager_wide.items())), max_workers=workers):
            prepared.fixed[name], widened[name] = plane, digest

        artifact = prepared.plan["artifact"]
        result = compile_pqx_release(
            output / "release", leaves, config=_deep(prepared.config, artifact["config"]), private=prepared.private,
            passthrough=prepared.fixed, files=prepared.files, allow_v11=prepared.v11, tokens=[artifact["moe_boundary"]],
            authenticate=authenticate, late=[*prepared.fixed, *(k for table in prepared.files.values() for k in table)],
            assets=prepared.assets, asset_sha256=prepared.sums,
            sections=[groups for _, groups in ordered_sections],
            shard_size_mb=prepared.shard_size_mb, workers=workers,
        )
    return _finalize_arm_export(prepared, result, output)


def _validated_arm_output(value, seen_parts):
    """Validate and normalize a relative arm output subdirectory inside a batch export."""
    require(type(value) is str and value and "\\" not in value, f"invalid batch arm output {value!r}")
    parts = PurePosixPath(value).parts
    require(
        not PurePosixPath(value).is_absolute()
        and parts
        and all(p not in ("", ".", "..") and not p.startswith(".") for p in parts)
        and value == "/".join(parts)
        and parts[0] != "batch_export.json",
        f"invalid batch arm output {value!r}",
    )
    for prior in seen_parts:
        n = min(len(prior), len(parts))
        require(prior[:n] != parts[:n], f"overlapping batch arm outputs {'/'.join(prior)!r} and {value!r}")
    seen_parts.append(parts)
    return value


def _fsync_file(path):
    fd = os.open(path, _OPEN)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class _BatchOutputTarget:
    """Descriptor-pinned, symlink-proof staging and atomic publication target for ``export_pqx_arms``.

    Pins the output parent directory via ``open_nofollow_directory`` so no concurrent ancestor rename or
    symlink swap can redirect staging or publication, creates private sibling ``batch`` and ``work``
    directories directly inside ``parent_fd``, and publishes atomically via ``rename_new_at`` (for
    absent targets) or identity-verified ``renameat`` (for pre-created empty directories such as CLI
    private staging roots).
    """

    def __init__(self, output):
        raw = Path(output)
        require(".." not in raw.parts, f"batch output path must not contain '..': {output}")
        self.output = Path(os.path.abspath(raw))
        require(self.output.parent != self.output, f"invalid batch output root: {self.output}")
        self.output_name = self.output.name
        self.parent_fd = None
        self.existing_fd = None
        self.existing_id = None
        self.existing_mode = None
        self.batch_name = None
        self.scratch_name = None
        self.staged_fd = None
        self.scratch_fd = None
        self.staged_root = None
        self.scratch_root = None
        self.published = False

    def __enter__(self):
        try:
            self.parent_fd = open_nofollow_directory(str(self.output.parent))
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise ValueError(f"batch output path contains a symlink or non-directory ancestor: {self.output}") from exc
            if exc.errno == errno.ENOENT:
                raise ValueError(f"batch output parent does not exist: {self.output.parent}") from exc
            raise
        try:
            try:
                self.existing_fd = os.open(
                    self.output_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=self.parent_fd,
                )
            except FileNotFoundError:
                self.existing_fd = None
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ValueError(f"batch output path contains a symlink or is not a directory: {self.output}") from exc
                raise
            else:
                require(not os.listdir(self.existing_fd), f"batch output directory {self.output} must be empty")
                info = os.fstat(self.existing_fd)
                self.existing_id = (info.st_dev, info.st_ino)
                self.existing_mode = stat.S_IMODE(info.st_mode)
        except BaseException:
            self.close()
            raise
        return self

    def pinned_validation_root(self):
        if self.existing_fd is not None:
            return Path(f"/proc/self/fd/{self.existing_fd}")
        return Path(f"/proc/self/fd/{self.parent_fd}") / self.output_name

    def open_staging(self):
        for _ in range(32):
            token = secrets.token_hex(8)
            batch_name = f".{self.output_name}-{token}-batch"
            scratch_name = f".{self.output_name}-{token}-work"
            try:
                os.mkdir(batch_name, mode=0o700, dir_fd=self.parent_fd)
            except FileExistsError:
                continue
            try:
                os.mkdir(scratch_name, mode=0o700, dir_fd=self.parent_fd)
            except FileExistsError:
                with suppress(OSError):
                    os.rmdir(batch_name, dir_fd=self.parent_fd)
                continue
            except BaseException:
                with suppress(OSError):
                    os.rmdir(batch_name, dir_fd=self.parent_fd)
                raise
            self.batch_name, self.scratch_name = batch_name, scratch_name
            self.staged_fd = os.open(
                batch_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=self.parent_fd,
            )
            self.scratch_fd = os.open(
                scratch_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=self.parent_fd,
            )
            self.staged_root = Path(f"/proc/self/fd/{self.staged_fd}")
            self.scratch_root = Path(f"/proc/self/fd/{self.scratch_fd}")
            return self.staged_root, self.scratch_root
        raise RuntimeError(f"could not allocate private staging directories in {self.output.parent}")

    def publish(self, mode=None):
        publish_mode = self.existing_mode if self.existing_mode is not None else mode
        if publish_mode is not None:
            os.fchmod(self.staged_fd, publish_mode)
        os.fsync(self.staged_fd)
        if self.existing_id is None:
            rename_new_at(self.parent_fd, self.batch_name, self.output_name)
        else:
            try:
                current_fd = os.open(
                    self.output_name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=self.parent_fd,
                )
            except FileNotFoundError as exc:
                raise ValueError(f"batch output directory disappeared during export: {self.output}") from exc
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ValueError(f"batch output path was replaced during export: {self.output}") from exc
                raise
            try:
                info = os.fstat(current_fd)
                require(
                    (info.st_dev, info.st_ino) == self.existing_id,
                    f"batch output directory identity changed during export: {self.output}",
                )
                require(not os.listdir(current_fd), f"batch output directory {self.output} is no longer empty")
            finally:
                os.close(current_fd)
            os.rename(self.batch_name, self.output_name, src_dir_fd=self.parent_fd, dst_dir_fd=self.parent_fd)
        self.published = True
        os.fsync(self.parent_fd)

    def close(self):
        for attr in ("staged_fd", "scratch_fd", "existing_fd"):
            fd = getattr(self, attr)
            if fd is not None:
                setattr(self, attr, None)
                with suppress(OSError):
                    os.close(fd)
        if self.parent_fd is not None:
            parent_fd, self.parent_fd = self.parent_fd, None
            try:
                if self.scratch_name is not None:
                    with suppress(OSError):
                        shutil.rmtree(self.scratch_name, dir_fd=parent_fd)
                    self.scratch_name = None
                if self.batch_name is not None and not self.published:
                    with suppress(OSError):
                        shutil.rmtree(self.batch_name, dir_fd=parent_fd)
                    self.batch_name = None
            finally:
                with suppress(OSError):
                    os.close(parent_fd)

    def __exit__(self, *_exc):
        self.close()


def _drop_path_page_cache(path):
    with suppress(OSError):
        fd = os.open(path, _OPEN)
        try:
            advise_dontneed_fd(fd)
        finally:
            os.close(fd)


def export_pqx_arms(spec, base, output):
    """Export multiple solved PQX arms in one shared single-pass I/O sweep.

    Pins the parent directory via ``open_nofollow_directory``, assembles and verifies every arm plus
    ``batch_export.json`` inside descriptor-relative private sibling staging directories, and
    publishes the complete batch atomically via ``rename_new_at`` (absent destination) or
    identity-verified ``renameat`` (pre-created empty destination). Produces
    ``output/<arm_output>/{release,export.json}`` bit-for-bit identical to independent
    ``export_pqx_arm`` runs plus ``output/batch_export.json``.
    """
    require(spec.keys() <= _BATCH_FIELDS and _BATCH_NEEDED <= spec.keys(),
            f"PQX batch export fields {sorted(spec.keys() ^ _BATCH_NEEDED)}")
    if "schema" in spec:
        require(spec["schema"] == BATCH_SCHEMA, f"unsupported PQX batch export schema {spec['schema']!r}")
    require(spec["lane"] == "pqx", "export-arms requires lane: 'pqx'")
    arm_items = spec["arms"]
    require(isinstance(arm_items, list) and arm_items, "export-arms requires a non-empty arms list")
    workers = spec.get("workers")

    with _BatchOutputTarget(output) as target:
        # Phase 0: fail-closed validation of all arms before reading any payload bytes.
        seen_outputs, seen_solved_arms, arm_outputs, arm_specs = [], set(), [], []
        shared_defaults = {k: spec[k] for k in ("lane", "pool", "source_sha256", "model", "shard_size_mb", "workers", "mode_a", "verifier_public_key") if k in spec}
        for item in arm_items:
            require(isinstance(item, dict) and item.keys() <= _BATCH_ARM_FIELDS and _BATCH_ARM_NEEDED <= item.keys(),
                    f"PQX batch arm fields {sorted(item.keys() ^ _BATCH_ARM_NEEDED) if isinstance(item, dict) else type(item).__name__}")
            arm_outputs.append(_validated_arm_output(item["output"], seen_outputs))
            solved_arm_key = (item["approved_solve_sha256"], item["arm"])
            require(solved_arm_key not in seen_solved_arms, f"duplicate solved arm in batch: {item['arm']!r}")
            seen_solved_arms.add(solved_arm_key)
            arm_specs.append(shared_defaults | {k: v for k, v in item.items() if k != "output"})

        source_meta_cache, pool_cache = {}, {}
        prepared_arms = [_prepare_arm(arm_spec, base, workers=workers, source_meta_cache=source_meta_cache, pool_cache=pool_cache)
                         for arm_spec in arm_specs]

        # Resolve headers for the union of all selected pool files ONCE across all arms.
        union_wanted = defaultdict(set)
        for prep in prepared_arms:
            for path, names in prep.wanted.items():
                union_wanted[path].update(names)
        all_pool_planes = dict(zip(union_wanted, ordered_process_map(pool_file_planes, union_wanted.items(), max_workers=workers), strict=True))

        validation_root = target.pinned_validation_root()
        arm_states = []
        for i, prep in enumerate(prepared_arms):
            leaves, atoms, _, file_of, pool_key_of = _assemble_arm_leaves(prep, all_pool_planes)
            ordered_sections = _build_arm_sections(prep, atoms)
            artifact = prep.plan["artifact"]
            # Pre-populate placeholder Planes for widened tensors (exact BF16 byte sizes) so shard planning & upfront size checks run before payload I/O.
            planned_fixed = dict(prep.fixed)
            for name, (weight, _) in prep.wide.items():
                n, k = weight.shape
                planned_fixed[name] = Plane("BF16", weight.shape, "", 0, 2 * n * k)
            sidecar, tokens, planes, pins, storage, cfg = _validate_pqx_release_inputs(
                validation_root / arm_outputs[i] / "release", leaves, config=_deep(prep.config, artifact["config"]), private=prep.private,
                passthrough=planned_fixed, tokens=[artifact["moe_boundary"]], files=prep.files, allow_v11=prep.v11,
            )
            planned_stored = (
                sum(p.end - p.begin for p in planes.values())
                + sum(p.end - p.begin for tbl in prep.files.values() for p in tbl.values())
            )
            require(
                planned_stored == prep.arm["wire_bytes"],
                f"{arm_outputs[i]}: planned stored bytes {planned_stored} differ from solved wire_bytes {prep.arm['wire_bytes']}",
            )
            # Compute exact per-section shard groups matching compile_pqx_release's _plan_release_shards.
            sizes = {k: p.end - p.begin for k, p in planes.items()}
            payload, groups, names, weight_map = _plan_release_shards(
                planes, leaves, sections=[sec_groups for _, sec_groups in ordered_sections], shard_size_mb=prep.shard_size_mb,
            )
            section_shards = defaultdict(list)
            shard_cursor = 0
            for sec_key, sec_groups in ordered_sections:
                planned_sec = _shard_plan([(g, sum(sizes[k] for k in g)) for g in sec_groups], prep.shard_size_mb << 20)
                for grp in planned_sec:
                    section_shards[sec_key].append((names[shard_cursor], grp))
                    shard_cursor += 1
            require(shard_cursor == len(names), "internal shard plan mismatch")
            arm_states.append(dict(
                prep=prep, out_rel=arm_outputs[i], leaves=leaves,
                file_of=file_of, pool_key_of=pool_key_of, sidecar=sidecar, tokens=tokens, planes=planes,
                storage=storage, cfg=cfg, payload=payload, names=names, weight_map=weight_map,
                section_shards=dict(section_shards), files_written={},
            ))

        # Build union of needed source keys per distinct pinned source shard across all arms.
        def shard_cache_key(prep, shard_name):
            return (
                str(prep.source.resolve()),
                shard_name,
                prep.sizes[shard_name],
                prep.starts[shard_name],
                prep.headers[shard_name].get("header_sha256"),
                prep.sums[shard_name],
            )

        union_source_keys = defaultdict(set)
        shard_meta = {}
        for st in arm_states:
            prep = st["prep"]
            for k in prep.used:
                sname = prep.shard_of[k]
                ck = shard_cache_key(prep, sname)
                union_source_keys[ck].add(k)
                shard_meta[ck] = (prep.source / sname, prep.sizes[sname], prep.starts[sname], prep.headers[sname], prep.sums[sname])

        source_locks, source_cache = {ck: Lock() for ck in union_source_keys}, {}

        def get_source_digests(ck):
            with source_locks[ck]:
                if ck not in source_cache:
                    source_cache[ck] = _source_shard_digests(*shard_meta[ck], union_source_keys[ck])
                return source_cache[ck]

        staged_root, scratch_root = target.open_staging()
        with _stream_io_context(workers):
            tmp_wide = scratch_root / "wide"
            tmp_work = scratch_root / "work"
            tmp_wide.mkdir()
            tmp_work.mkdir()

            arm_releases = []
            for i in range(len(arm_states)):
                rel_dir = tmp_work / f"arm-{i}"
                rel_dir.mkdir()
                arm_releases.append(rel_dir)

            # Phase 1A: Dedicated file-backed tables (e.g. engram/L1.safetensors, L14.safetensors).
            # Group identical tables across arms; verify the first write immediately while hot in ARC, then
            # either O(1) clone (with parallel readback verification) or gated copy-and-verify one member
            # at a time so each large table stays within the ARC budget instead of evicting before readback.
            table_groups = defaultdict(list)
            for i, st in enumerate(arm_states):
                prep = st["prep"]
                for relpath, table_planes in sorted(prep.files.items()):
                    pin_sig = tuple(sorted((k, shard_cache_key(prep, prep.shard_of[prep.fixed_of[k]])) for k in table_planes))
                    sig = (relpath, tuple(sorted((k, p.dtype, p.shape, p.path, p.begin, p.end) for k, p in table_planes.items())), pin_sig)
                    table_groups[sig].append((i, relpath, table_planes))

            table_transfers = []
            for _, members in sorted(table_groups.items(), key=lambda kv: kv[0][0]):
                first_i, relpath, table_planes = members[0]
                first_prep = arm_states[first_i]["prep"]
                first_dst = arm_releases[first_i] / relpath
                fused = _table_fusion_spec(
                    relpath, table_planes, first_prep.fixed_of, first_prep.shard_of,
                    first_prep.source, first_prep.headers, first_prep.starts, first_prep.sizes,
                )
                fused_ck = shard_cache_key(first_prep, fused[0]) if fused is not None else None
                if fused is not None and fused_ck not in source_cache and all(
                    shard_cache_key(arm_states[idx]["prep"], fused[0]) == fused_ck for idx, _, _ in members
                ):
                    sname, src_to_dst = fused
                    with source_locks[fused_ck]:
                        digests_in_shard, written = _extract_fused_table_and_hash_shard(
                            *shard_meta[fused_ck], union_source_keys[fused_ck], first_dst, table_planes, src_to_dst,
                        )
                        source_cache[fused_ck] = digests_in_shard
                else:
                    table_pins = {}
                    for dst_name in table_planes:
                        src_key = first_prep.fixed_of[dst_name]
                        ck = shard_cache_key(first_prep, first_prep.shard_of[src_key])
                        table_pins[dst_name] = get_source_digests(ck)[src_key]
                    first_dst.parent.mkdir(exist_ok=True)
                    _, _, _, written = write_aligned_shard(
                        first_dst,
                        {k: (dict(dtype=p.dtype, shape=list(p.shape)), (p.path, p.begin, p.end)) for k, p in table_planes.items()},
                        verify_pins=table_pins,
                    )
                # Verify the first arm's written table immediately while hot in cache; retain cache only if more arms follow.
                arm_states[first_i]["files_written"][relpath] = _verify_written_file(
                    first_dst, written["bytes"], written["sha256"], drop_cache=(len(members) == 1),
                )
                member_modes = []
                if len(members) > 1:
                    pending_clone_verify = []
                    prev_dst = first_dst
                    for pos, (idx, _, _) in enumerate(members[1:], start=1):
                        dst = arm_releases[idx] / relpath
                        mode = _place_table_copy(prev_dst, dst, written["bytes"])
                        member_modes.append(mode)
                        if mode == "clone":
                            pending_clone_verify.append((idx, dst))
                        else:
                            # Flush any previously queued clones first, then verify this physical copy immediately while hot.
                            if pending_clone_verify:
                                for c_idx, rec in ordered_thread_map(
                                    lambda item: (item[0], _verify_written_file(item[1], written["bytes"], written["sha256"], drop_cache=False)),
                                    pending_clone_verify,
                                    max_workers=workers,
                                ):
                                    arm_states[c_idx]["files_written"][relpath] = rec
                                pending_clone_verify.clear()
                            _drop_path_page_cache(prev_dst)
                            arm_states[idx]["files_written"][relpath] = _verify_written_file(
                                dst, written["bytes"], written["sha256"], drop_cache=(pos == len(members) - 1),
                            )
                            prev_dst = dst
                    if pending_clone_verify:
                        for c_idx, rec in ordered_thread_map(
                            lambda item: (item[0], _verify_written_file(item[1], written["bytes"], written["sha256"], drop_cache=True)),
                            pending_clone_verify,
                            max_workers=workers,
                        ):
                            arm_states[c_idx]["files_written"][relpath] = rec
                    _drop_path_page_cache(first_dst)
                table_transfers.append(dict(
                    file=relpath,
                    arms=[arm_states[idx]["out_rel"] for idx, _, _ in members],
                    bytes=written["bytes"],
                    transfer_modes=member_modes,
                ))

            # Phase 1B: Shared FP8->BF16 widening (each unique widened tensor decoded ONCE across all arms).
            wide_jobs = {}
            arm_wide_keys = [{} for _ in arm_states]
            for i, st in enumerate(arm_states):
                prep = st["prep"]
                for name, (w_plane, s_plane) in sorted(prep.wide.items()):
                    entry = prep.owners["fixed_tensors"][name]
                    w_ck = shard_cache_key(prep, prep.shard_of[entry["source"]])
                    s_ck = shard_cache_key(prep, prep.shard_of[entry["scale"]])
                    wkey = (w_plane, s_plane, prep.block, w_ck, entry["source"], s_ck, entry["scale"])
                    arm_wide_keys[i][name] = wkey
                    if wkey not in wide_jobs:
                        wide_jobs[wkey] = len(wide_jobs)

            def run_wide(item):
                wkey, idx = item
                w_plane, s_plane, block, w_ck, w_src, s_ck, s_src = wkey
                pins = [get_source_digests(w_ck)[w_src], get_source_digests(s_ck)[s_src]]
                return wkey, widen_plane(w_plane, s_plane, block, tmp_wide / str(idx), pins)

            widened_shared = dict(ordered_thread_map(run_wide, wide_jobs.items(), max_workers=workers))
            arm_widened_pins = [{} for _ in arm_states]
            for i, st in enumerate(arm_states):
                for name, wkey in arm_wide_keys[i].items():
                    plane, digest = widened_shared[wkey]
                    st["planes"][name] = plane
                    arm_widened_pins[i][name] = digest

            # Phase 2: Layer-by-layer lockstep pool authentication & shard writing across all arms.
            all_sections = sorted({sec for st in arm_states for sec in st["section_shards"]})
            for sec in all_sections:
                sec_pool_wanted = defaultdict(set)
                sec_pool_stage8 = defaultdict(list)
                sec_source_cks = set()
                for i, st in enumerate(arm_states):
                    prep = st["prep"]
                    for _, grp in st["section_shards"].get(sec, ()):
                        for k in grp:
                            if k in st["file_of"]:
                                path = st["file_of"][k]
                                key = (path, prep.digests[path])
                                sec_pool_wanted[key].update(prep.wanted[path])
                                if path in prep.stage8:
                                    sec_pool_stage8[key].append(prep.stage8[path])
                            elif k in prep.fixed_of and k not in arm_widened_pins[i]:
                                src_key = prep.fixed_of[k]
                                ck = shard_cache_key(prep, prep.shard_of[src_key])
                                if ck not in source_cache:
                                    sec_source_cks.add(ck)

                # Authenticate each pool file and unhashed source shard of this section ONCE.
                def _hash_sec_pool(item):
                    key, names = item
                    path, digest = key
                    s8_list = sec_pool_stage8.get(key)
                    if not s8_list:
                        return pool_tensor_digests(path, digest, names)
                    out = pool_tensor_digests(path, digest, names, s8_list[0])
                    for s8 in s8_list[1:]:
                        if s8 != s8_list[0]:
                            pool_tensor_digests(path, digest, names, s8)
                    return out

                pool_items = sorted(sec_pool_wanted.items())
                sec_pool_pins = dict(zip(
                    (key for key, _ in pool_items),
                    ordered_thread_map(_hash_sec_pool, pool_items, max_workers=workers),
                    strict=True,
                ))
                if sec_source_cks:
                    list(ordered_thread_map(get_source_digests, sorted(sec_source_cks), max_workers=workers))

                # Write and verify all arms' shards for this section while its pool files are hot in cache.
                shard_jobs = []
                for i, st in enumerate(arm_states):
                    prep = st["prep"]
                    for shard_name, grp in st["section_shards"].get(sec, ()):
                        shard_planes = {k: st["planes"][k] for k in grp}
                        shard_pins = {}
                        for k in grp:
                            if k in st["file_of"]:
                                path = st["file_of"][k]
                                p_digests = sec_pool_pins[path, prep.digests[path]]
                                shard_pins[k] = p_digests[st["pool_key_of"][k]]
                            elif k in arm_widened_pins[i]:
                                shard_pins[k] = arm_widened_pins[i][k]
                            elif k in prep.fixed_of:
                                src_key = prep.fixed_of[k]
                                ck = shard_cache_key(prep, prep.shard_of[src_key])
                                shard_pins[k] = source_cache[ck][src_key]
                            else:
                                raise ValueError(f"{shard_name}: unpinned tensor {k!r}")
                        require(shard_pins.keys() == set(grp), f"{shard_name}: missing pins for {sorted(set(grp) - shard_pins.keys())[:3]}")
                        shard_jobs.append((i, shard_name, shard_planes, shard_pins))

                def write_sec_shard(job):
                    idx, shard_name, shard_planes, shard_pins = job
                    return idx, shard_name, _compiler._write_planes(arm_releases[idx] / shard_name, shard_planes, shard_pins)

                for idx, shard_name, rec in ordered_thread_map(write_sec_shard, shard_jobs, max_workers=workers):
                    arm_states[idx]["files_written"][shard_name] = rec

                sec_pool_pins.clear()
                for path in dict.fromkeys(p for p, _ in sec_pool_wanted):
                    _drop_path_page_cache(path)

            # Phase 3: Finalize every arm and write batch_export.json inside staged_root, then publish atomically via parent_fd.
            batch_arms = {}
            dirs_to_sync = set()
            for i, st in enumerate(arm_states):
                prep = st["prep"]
                arm_staged = staged_root / st["out_rel"]
                arm_staged.mkdir(parents=True, exist_ok=True)
                result = _finalize_pqx_release(
                    arm_releases[i], arm_staged / "release", files=st["files_written"], names=st["names"],
                    weight_map=st["weight_map"], storage=st["storage"], cfg=st["cfg"], leaves=st["leaves"],
                    payload=st["payload"], tokens=st["tokens"], sidecar=st["sidecar"], sidecar_compression="zstd",
                    assets=prep.assets, asset_sha256=prep.sums, private=prep.private, allow_v11=prep.v11,
                )
                export_rec = _finalize_arm_export(prep, result, arm_staged)
                _fsync_file(arm_staged / "export.json")
                cur = arm_staged
                while cur != staged_root:
                    dirs_to_sync.add(cur)
                    cur = cur.parent
                batch_arms[st["out_rel"]] = dict(
                    arm=prep.spec["arm"],
                    topology=prep.plan["release_topology"],
                    export_json=dict(path=f"{st['out_rel']}/export.json", sha256=export_rec["sha256"]),
                    release_sha256sums_sha256=result["sha256sums_sha256"],
                    stored_bytes=prep.arm["wire_bytes"],
                    resident_by_rank=prep.arm["resident_by_rank"],
                )
            for d in sorted(dirs_to_sync, key=lambda p: len(p.parts), reverse=True):
                _fsync_dir(d)
            batch_rec = write(
                staged_root,
                "batch_export.json",
                codec.encoded(dict(schema=BATCH_SCHEMA, arms=batch_arms, table_transfers=table_transfers)),
            )
            _fsync_file(staged_root / "batch_export.json")
            target.publish(mode=stat.S_IMODE(os.stat(tmp_work).st_mode))
    return batch_rec
