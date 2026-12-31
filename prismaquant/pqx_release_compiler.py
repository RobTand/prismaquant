"""Shared PQX release compiler core: shard writers, owner maps, provenance scans, and plane assembly."""
from collections import Counter
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
from threading import Lock

from . import io_rs
from .digests import DIRECT_ASCII_INDENT2_STRICT as doc_codec, DIRECT_ASCII_STRICT as codec, IncrementalSha256, bytes_sha256hex, is_sha256hex
from .io_engine import DiskStreamGate, HashGroup, HashPipeline, advise_dontneed_fd, clone_or_copy_file, ordered_thread_map
from .pqx_checkpoint import OPEN_FLAGS as _OPEN, fsync_dir as _fsync_dir, read_checkpoint_headers
from .pqx_pool import hash_safetensors_fd
from .pqx_spec import (ALIGN_4K, ALIGN_128, CODEBOOK, EXTENDED_FORMAT, MAX_SAFETENSORS_HEADER_BYTES,
                       MUL1_MULTIPLIER, MUL1_RING_FORMAT, SIDECAR_CONFIG_NAMES, SIDECAR_NAME_BY_COMPRESSION,
                       TORCH_TO_WIRE_DTYPE, compact_leaf_storage, compress_pqx_sidecar, embedding_scopes, is_ring_sidecar,
                       owning_leaf, require_sidecar_compression, unit_allows_half_bits, validate_trellis_leaf_name)
from .safetensors_header import read_descriptor_header, validate_header_spans

SIDECAR, INDEX, SUMS = "ngram_embedding.safetensors", "model.safetensors.index.json", "SHA256SUMS"
_RING = re.compile(r"(.+)\.shard_(\d+)\.trellis")
_HEAD = re.compile(r"(?!.*(?:^|\.)mtp\.)(?:head|(?:.+\.)?lm_head)\.")
_PACKED_EXPERT = re.compile(
    r"(.+\.experts)\.(gate_up|gate|up|down)_proj(?:_(?:scale|scale_inv|blocks|amax|outer_scale_denominator))?")
_TORCH_DTYPE = {wire: name for name, wire in TORCH_TO_WIRE_DTYPE.items()}
_REGENERATED = frozenset({"config.json", *SIDECAR_CONFIG_NAMES, INDEX, SUMS})
_STRIPPED_CFG_KEYS = frozenset({"_name_or_path", "original_quantization_config", "quantization_config"})
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".ckpt", ".pth", ".pt")
_PACKED_FP4, _BLOCK_FP8 = ("I8", "U8"), ("F8_E4M3", "F8_E5M2")
STREAM_BLOCK_BYTES = 16 << 20
_ACTIVE_DISK_GATE: ContextVar[DiskStreamGate | None] = ContextVar("_ACTIVE_DISK_GATE", default=None)
_ACTIVE_HASH_GROUP: ContextVar[HashGroup | None] = ContextVar("_ACTIVE_HASH_GROUP", default=None)
_PREWRITTEN_TABLES: ContextVar["_PrewrittenTables | None"] = ContextVar("_PREWRITTEN_TABLES", default=None)


class _PrewrittenTables:
    """Thread-safe handoff for single-pass fused table files consumed by ``_write_planes``."""

    def __init__(self):
        self._lock = Lock()
        self._entries = {}

    def put(self, planes, pins, staged_path, expected_bytes, expected_sha256):
        key = _prewritten_key(planes, pins)
        with self._lock:
            self._entries[key] = (staged_path, expected_bytes, expected_sha256)

    def pop(self, planes, pins):
        key = _prewritten_key(planes, pins)
        with self._lock:
            return self._entries.pop(key, None)


def _disk_gate_for(path):
    gate = _ACTIVE_DISK_GATE.get()
    return nullcontext() if gate is None else gate.for_path(path)


def _disk_gate_for_paths(*paths):
    gate = _ACTIVE_DISK_GATE.get()
    return nullcontext() if gate is None else gate.for_paths(*paths)


def _hash_pipeline():
    return HashPipeline(_ACTIVE_HASH_GROUP.get())


def _write_all_fd(fd, data, path):
    view = memoryview(data)
    written = 0
    while written < len(view):
        count = os.write(fd, view[written:])
        if count <= 0:
            raise OSError(f"short write while writing {Path(path).name}")
        written += count


@contextmanager
def _stream_io_context(workers=None, *, prewritten=None):
    """Bind storage-aware disk gating and a bounded parallel dual-hasher for one export."""
    hash_workers = 0 if workers == 1 else min(12, max(4, (workers or 4) * 2))
    gate = DiskStreamGate(rotational_limit=2)
    with HashGroup(max_workers=hash_workers) as group:
        t_gate = _ACTIVE_DISK_GATE.set(gate)
        t_hash = _ACTIVE_HASH_GROUP.set(group)
        t_pre = _PREWRITTEN_TABLES.set(prewritten)
        try:
            yield gate, group
        finally:
            _PREWRITTEN_TABLES.reset(t_pre)
            _ACTIVE_HASH_GROUP.reset(t_hash)
            _ACTIVE_DISK_GATE.reset(t_gate)


def _build_aligned_header(destination, parts, *, metadata=None, align_bytes=ALIGN_4K):
    """Return ``(order, payload_bytes, header_dict, padded_header_bytes)`` for an aligned safetensors shard."""
    order = tiered_tensor_order({name: end - begin for name, (_, (_, begin, end)) in parts.items()})
    header, offset = {"__metadata__": {"format": "pt"} | (metadata or {})}, 0
    for name in order:
        record, (_, begin, end) = parts[name]
        header[name] = dict(dtype=record["dtype"], shape=record["shape"], data_offsets=[offset, offset + end - begin])
        offset += end - begin
    validate_header_spans(header, data_bytes=offset, where=Path(destination).name)
    raw = codec.encoded(header)
    raw += b" " * (-(8 + len(raw)) % align_bytes)
    if len(raw) > MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(f"{Path(destination).name}: header exceeds {MAX_SAFETENSORS_HEADER_BYTES} bytes")
    return order, offset, header, raw


def tier_sort_key(name, n_bytes):
    """Spec 1.5 order: 4096 B multiples, 128 B multiples, other widths by alignment, then 1 B and 4 B tensors."""
    if n_bytes and not n_bytes % ALIGN_4K:
        return 0, 0, name
    if n_bytes and not n_bytes % ALIGN_128:
        return 1, 0, name
    return (2, -(n_bytes & -n_bytes), name) if n_bytes not in (0, 1, 4) else (3, -n_bytes, name)


def tiered_tensor_order(spans):
    """Names of ``{name: n_bytes}`` in tier order. ``<leaf>.shard_<N>.trellis`` rings stay contiguous by N."""
    grouped, groups = set(), {}
    for name in spans:
        if (m := _RING.fullmatch(name)):
            groups.setdefault(m[1], []).append((int(m[2]), name))
            grouped.add(name)
    items = []
    for members in groups.values():
        members.sort()
        names = [name for _, name in members]
        items.append((tier_sort_key(names[0], sum(spans[n] for n in names)), names))
    for name in spans:
        if name not in grouped:
            items.append((tier_sort_key(name, spans[name]), [name]))
    items.sort(key=lambda item: item[0])
    return [name for _, names in items for name in names]


def write_aligned_shard(destination, parts, *, metadata=None, align_bytes=ALIGN_4K, verify_pins=None):
    """Write ``{name: ({dtype, shape}, (path, begin, end))}`` as one shard whose data starts on ``align_bytes``.

    The header is padded with spaces and no pad tensor is written (``pad_tensors: false``). Returns
    ``(payload bytes, header, header length, {"sha256", "bytes"})``; the digest covers the bytes as written.
    When ``verify_pins`` is provided, each pinned span is hashed in parallel with the whole-file digest during
    the streaming write pass and any mismatch fails closed before fsync/publish.
    """
    order, offset, header, raw = _build_aligned_header(destination, parts, metadata=metadata, align_bytes=align_bytes)
    spans = [parts[name][1] for name in order]
    if verify_pins is None:
        io_rs.library()  # Resolve before creating the destination.
    fds = {}
    try:
        for path in dict.fromkeys(path for path, _, _ in spans):
            fd = os.open(path, _OPEN)
            fds[path] = fd
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"{path} is not a regular file")
        prefix = len(raw).to_bytes(8, "little") + raw
        if verify_pins is None:
            with open(destination, "xb") as output:
                written = io_rs.write_concat(output.fileno(), prefix,
                                             [(fds[path], begin, end) for path, begin, end in spans])
                os.fsync(output.fileno())
            if written is None:
                raise RuntimeError(f"short tensor read while writing {Path(destination).name}")
            digest, total_bytes = written
        else:
            whole, found = IncrementalSha256(), {}
            whole.update(prefix)
            with _disk_gate_for_paths(destination, *fds.keys()), open(destination, "xb") as output, _hash_pipeline() as hpipe:
                out_fd = output.fileno()
                _write_all_fd(out_fd, prefix, destination)
                for name in order:
                    path, begin, end = parts[name][1]
                    src_fd = fds[path]
                    span_hash = IncrementalSha256() if name in verify_pins else None
                    pos = begin
                    while pos < end:
                        take = min(STREAM_BLOCK_BYTES, end - pos)
                        chunk = os.pread(src_fd, take, pos)
                        if not chunk:
                            raise RuntimeError(f"short tensor read while writing {Path(destination).name}")
                        hpipe.submit((whole, span_hash), chunk)
                        _write_all_fd(out_fd, chunk, destination)
                        pos += len(chunk)
                    if span_hash is not None:
                        hpipe.sync()
                        found[name] = span_hash.hexdigest()
                hpipe.sync()
                if bad := sorted(k for k, pin in verify_pins.items() if not is_sha256hex(pin) or found.get(k) != pin):
                    raise ValueError(f"{bad[0]}: written span differs from its selected pin")
                os.fsync(out_fd)
            digest, total_bytes = whole.hexdigest(), len(prefix) + offset
    finally:
        for fd in fds.values():
            os.close(fd)
    os.chmod(destination, 0o444)
    return offset, header, len(raw), dict(sha256=digest, bytes=total_bytes)


def _model_records(src_headers):
    records = {}
    for name, shard in src_headers.items():
        if not is_ring_sidecar(name):
            if not records.keys().isdisjoint(shard["tensors"]):
                raise ValueError(f"duplicate source tensor in {name}")
            records.update(shard["tensors"])
    return records


def _checked_source_keys(keys, records, where):
    if (not isinstance(keys, (list, type(()), set, frozenset)) or
            any(type(k) is not str or k not in records for k in keys) or len(set(keys)) != len(keys)):
        raise ValueError(f"unknown, invalid or duplicate {where}")
    return set(keys)


def _pqx_direct_source_ok(w_rec, s_rec, o, i, *, block=None, require_block=False):
    shape, dtype = w_rec.get("shape"), w_rec.get("dtype")
    if not (type(o) is int and type(i) is int and o > 0 and i > 0
            and isinstance(shape, list) and all(type(d) is int and d > 0 for d in shape)):
        return False
    if s_rec is None:
        return shape == [o, i] and dtype in ("BF16", "F16", "F32", "F64")
    grid, encoding = s_rec.get("shape"), s_rec.get("dtype")
    if not (isinstance(grid, list) and len(grid) == 2 and all(type(d) is int and d > 0 for d in grid)):
        return False
    if dtype in _PACKED_FP4:
        return not i % 32 and shape == [o, i // 2] and encoding in ("F8_E8M0", "U8") and grid == [o, i // 32]
    if dtype in _BLOCK_FP8:
        if shape != [o, i] or encoding not in ("F8_E8M0", "U8", "F32", "BF16"):
            return False
        if block is None:
            return not require_block and 1 <= grid[0] <= o and 1 <= grid[1] <= i
        return grid == [-(-o // block[0]), -(-i // block[1])]
    return False


def _pqx_weight_block_size(cfg):
    blocks = set()
    for scope in (cfg, cfg.get("text_config")):
        if not isinstance(scope, dict):
            continue
        for section in (scope, scope.get("quantization_config")):
            if isinstance(section, dict) and "weight_block_size" in section and section["weight_block_size"] is not None:
                val = section["weight_block_size"]
                if not (type(val) is list and len(val) == 2 and all(type(b) is int and b > 0 for b in val)):
                    raise ValueError(f"invalid weight_block_size {val!r}")
                blocks.add(tuple(val))
    if len(blocks) > 1:
        raise ValueError(f"conflicting weight_block_size declarations: {sorted(blocks)}")
    return next(iter(blocks), None)


def _check_surviving_scales(keys, records):
    key_set, seen = set(keys), set()
    for k in sorted(key_set):
        if k.endswith(".scale"):
            companion = k.removesuffix(".scale") + ".weight"
        elif k.endswith("_scale_inv"):
            companion = k.removesuffix("_scale_inv")
        elif records[k].get("dtype") == "F8_E8M0":
            companion = None
        else:
            companion = ...
        if companion is not ...:
            if (companion is None or companion not in key_set or companion in seen
                    or companion.endswith((".scale", "_scale_inv"))
                    or records[companion].get("dtype") not in _PACKED_FP4 + _BLOCK_FP8):
                raise ValueError(f"orphan or duplicate source scale {k}")
            seen.add(companion)
        elif records[k].get("dtype") in _PACKED_FP4 + _BLOCK_FP8:
            cands = (k + "_scale_inv", *([k.removesuffix(".weight") + ".scale"] if k.endswith(".weight") else ()))
            if sum(c in key_set for c in cands) != 1:
                raise ValueError(f"unpaired scaled source tensor {k}")


def _mul1_ring_source_keys(leaf, records):
    weight = leaf + ".weight"
    if weight not in records:
        raise ValueError(f"mul1_ring {leaf} requires source tensor {weight}")
    scales = [k for k in (leaf + ".scale", weight + "_scale_inv") if k in records]
    if len(scales) > 1 or not scales and records[weight].get("dtype") in _PACKED_FP4 + _BLOCK_FP8:
        raise ValueError(f"invalid mul1_ring source scales for {leaf}")
    return {weight, *scales}


def _strip_provenance(node):
    if isinstance(node, dict):
        return {k: _strip_provenance(v) for k, v in node.items() if k not in _STRIPPED_CFG_KEYS}
    if isinstance(node, list):
        return [_strip_provenance(item) for item in node]
    return node


@contextmanager
def _regular_handle(path):
    """A binary handle of a regular file. A link as the last part of the path is refused."""
    with os.fdopen(os.open(path, _OPEN), "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError(f"{path} is not a regular file")
        yield handle


def _read_regular(path):
    with _regular_handle(path) as handle:
        return handle.read()


def _publish_bytes(path, data):
    with open(path, "xb") as output:
        output.write(data)
        output.flush()
        os.fsync(output.fileno())
    os.chmod(path, 0o444)
    return dict(sha256=bytes_sha256hex(data), bytes=len(data))


def _publish_copy(source, destination):
    io_rs.library()  # Resolve before creating the destination.
    with _regular_handle(source) as src, open(destination, "xb") as dst:
        size = os.fstat(src.fileno()).st_size
        digest = io_rs.copy_hash(src.fileno(), dst.fileno(), 0, size)
        os.fsync(dst.fileno())
    os.chmod(destination, 0o444)
    return dict(sha256=digest, bytes=size)


def _whole(rate):
    return int(rate) if rate == int(rate) else rate


def _source_bytes(records, keys):
    return sum(end - begin for k in keys for begin, end in (records[k]["data_offsets"],))


def _shard_digests(path, size, start, shard, want, keys=None):
    with os.fdopen(os.open(path, _OPEN), "rb") as handle:
        fd = handle.fileno()
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError(f"{path.name} is not a regular file of the expected size")
        return hash_safetensors_fd(fd, size, start, shard["tensors"], expected_sha256=want,
                                   header_sha256=shard.get("header_sha256"), tensor_keys=keys, where=path.name)[1]


def _hash_source_shard_stream(path, size, start, shard, want, keys=None, *, block_bytes=STREAM_BLOCK_BYTES):
    """Single-pass disk-gated sequential source shard authentication with parallel dual hashing.

    Enforces the exact same header, offset, EOF and SHA-256 invariants as ``hash_safetensors_fd`` while
    streaming contiguous payload spans in ``block_bytes`` reads and overlapping ``file`` + ``tensor``
    hashing through the active ``HashGroup``.
    """
    from .pqx_pool import _check_sha256_pin, _verify_digest
    from .safetensors_header import _strict_json_object, validate_header_spans

    path = Path(path)
    _check_sha256_pin(want)
    header_sha256 = shard.get("header_sha256")
    file_hasher, digests = IncrementalSha256(), {}

    def consume(prefix, raw):
        file_hasher.update(prefix)
        file_hasher.update(raw)
        if header_sha256 is not None and bytes_sha256hex(raw) != header_sha256:
            raise ValueError(f"{path.name}: shard header changed since planning")

    fd = os.open(path, _OPEN)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError(f"{path.name} is not a regular file of the expected size")
        actual, offset, length = read_descriptor_header(
            fd, consume=consume, loads=lambda raw: _strict_json_object(raw, where=path.name))
        actual.pop("__metadata__", None)
        if length != size:
            raise ValueError(f"{path.name}: file " + ("grew" if length > size else "truncated"))
        if offset != start or actual != shard["tensors"]:
            raise ValueError(f"{path.name}: shard header or offsets changed since planning")
        spans = validate_header_spans(actual, data_bytes=size - offset, where=path.name)
        buf, view, buf_start, buf_end = b"", memoryview(b""), start, start
        with _disk_gate_for(path), _hash_pipeline() as hpipe:
            for begin, end, key in spans:
                span_hash = IncrementalSha256() if keys is None or key in keys else None
                pos, span_end = start + begin, start + end
                while pos < span_end:
                    if pos >= buf_end:
                        take = min(block_bytes, size - pos)
                        buf = os.pread(fd, take, pos)
                        if not buf:
                            raise ValueError(f"{path.name}: truncated file")
                        buf_start, buf_end = pos, pos + len(buf)
                        view = memoryview(buf)
                    take = min(span_end, buf_end) - pos
                    chunk = view[pos - buf_start:pos - buf_start + take]
                    hpipe.submit((file_hasher, span_hash), chunk)
                    pos += take
                if span_hash is not None:
                    hpipe.sync()
                    digests[key] = span_hash.hexdigest()
            hpipe.sync()
        _verify_digest(fd, size, file_hasher.hexdigest(), want, path.name)
    finally:
        os.close(fd)
    return digests


def build_physical_owner_map(plan, src_headers, *, excluded_keys=None, replaced_keys=frozenset(), strip_suffixes=()) -> dict:
    """Bind Stage 0 recipes to physical leaves and account for every source tensor.

    Each packed expert slice has one owner, and the ``source_rows`` of a grouped linear give each row range of its source one owner: group
    ``<linear>.g<K>`` of G has the K-th of G equal ranges.
    A ``source_scales`` plane belongs to its direct linear and leaves with it. ``excluded_source_bytes`` fixes the excluded set, which
    never splits a module, except for the ``strip_suffixes`` of a text release. Any other tensor under a linear leaf, except a declared bias, is refused. A plan with an ``artifact`` block
    names its units as the release does, and ``fixed_tensors`` maps each other tensor of the release to its source and, if it is widened, its scale.
    """
    if not isinstance(plan, dict) or not all(isinstance(plan.get(k), dict) for k in ("source_keys", "expert_units", "units")):
        raise ValueError("invalid PQX plan")
    sources, experts, units = plan["source_keys"], plan["expert_units"], plan["units"]
    gated, head = plan.get("gated", True), plan.get("output_head_tensor")
    scales, declared = plan.get("source_scales", {}), plan.get("excluded_source_bytes")
    rows, artifact = plan.get("source_rows", {}), plan.get("artifact")
    if (type(gated) is not bool or head is not None and type(head) is not str or
            not sources.keys().isdisjoint(experts) or sources.keys() | experts.keys() != units.keys() or
            any(type(r) is not str or not isinstance(u, dict) for r, u in units.items()) or
            not isinstance(scales, dict) or not scales.keys() <= units.keys() or
            any(type(s) is not str for s in scales.values()) or not isinstance(rows, dict) or not rows.keys() <= sources.keys()
            or len({(s, sources.get(u, u)) for u, s in scales.items()}) != len(set(scales.values()))):
        raise ValueError("invalid PQX plan units, head, source_rows or source_scales")
    grouped, users = {}, Counter(sources.values())
    for recipe, span in rows.items():
        grouped.setdefault(sources[recipe], []).append(tuple(span))
    for source, spans in grouped.items():
        spans.sort()
        if [0, *(b for _, b in spans)] != [*(a for a, _ in spans), spans[-1][1]] or any(a >= b for a, b in spans) or users[source] != len(spans):
            raise ValueError(f"the units of grouped source {source} do not have each row once")
    for recipe, (a, b) in rows.items():
        source, size = sources[recipe], grouped[sources[recipe]][0][1]  # The first group starts at row 0.
        if (recipe, a, b) != (f"{source.removesuffix('weight')}g{a // size}", a // size * size, (a // size + 1) * size):
            raise ValueError(f"{recipe} does not have the rows of its group number: {[a, b]}")
    records = _model_records(src_headers)
    if not set(scales.values()) <= records.keys() or declared is not None and (not isinstance(declared, dict) or any(
            k not in records or type(n) is not int or n <= 0 or n != _source_bytes(records, (k,))
            for k, n in declared.items())):
        raise ValueError("invalid source_scales or excluded_source_bytes")
    excluded = _checked_source_keys(list(declared or ()) if excluded_keys is None else excluded_keys, records,
                                    "excluded_keys")
    if declared is not None and excluded != declared.keys():
        raise ValueError("excluded_keys differ from the plan's excluded_source_bytes")
    replaced = _checked_source_keys(replaced_keys, records, "replaced_keys")
    if excluded & replaced:
        raise ValueError("excluded and replaced keys overlap")
    hidden = excluded | replaced
    leaves, recipe_to_leaf, leaf_to_recipe, held, origin = {}, {}, {}, {}, {}  # ``held`` has the leaves under their source names.
    direct, packed, slices, paired = set(), {}, {}, {}
    for recipe in sorted(sources) + sorted(experts):
        unit, rec = units[recipe], experts.get(recipe, {})
        if not isinstance(rec, dict):
            raise ValueError(f"invalid expert record for {recipe}")
        raw = sources[recipe] if recipe in sources else rec.get("tensor")
        if type(raw) is not str or not raw.endswith(".weight"):
            raise ValueError(f"invalid source weight for {recipe}")
        origin_leaf = raw.removesuffix(".weight")
        leaf = origin_leaf if artifact is None else recipe
        validate_trellis_leaf_name(leaf)
        if leaf in leaves:
            raise ValueError(f"duplicate physical leaf {leaf}")
        i, o = unit.get("in_features"), unit.get("out_features")
        if not all(type(d) is int and d > 0 for d in (i, o)):
            raise ValueError(f"invalid dimensions for {recipe}")
        half, native = (unit_allows_half_bits(unit, recipe, native=n) for n in (False, True))
        entry = dict(in_f=i, out_f=o, structure=unit.get("structure", "dense"), allow_half_bits=half, **({"native_half_bits": True} if native and not half else {}))
        if recipe in experts:
            e, proj = rec.get("expert"), rec.get("projection")
            if (".experts." not in raw or type(e) is not int or e < 0 or type(proj) is not str or
                    type(rec.get("rows")) is not int or type(rec.get("cols")) is not int or
                    (rec["rows"], rec["cols"]) != (o, i)):
                raise ValueError(f"invalid expert dimensions or role for {recipe}")
            entry.update(structure="routed_moe", moe_role=(raw.rpartition(".experts.")[0] + ".experts", e, proj))
        elif (bias := origin_leaf + ".bias") in records:
            if bias in hidden:
                raise ValueError(f"cannot hide bias {bias}")
            entry["has_bias"] = True
        leaves[leaf], recipe_to_leaf[recipe], leaf_to_recipe[leaf], held[origin_leaf], origin[leaf] = entry, leaf, recipe, entry, origin_leaf
        source = rec.get("source_tensor", raw)
        if type(source) is not str or source not in records or source in hidden or source in direct and recipe not in rows:
            raise ValueError(f"invalid or duplicate source tensor for {recipe}")
        shape = records[source].get("shape")
        if not isinstance(shape, list) or not all(type(d) is int and d > 0 for d in shape):
            raise ValueError(f"invalid source shape for {source}")
        if "source_tensor" not in rec:
            scale = scales.get(recipe)
            a, b = rows.get(recipe, (0, o))
            ok = b - a == o and _pqx_direct_source_ok(records[source], records[scale] if scale else None, grouped[source][-1][1] if recipe in rows else o, i)
            if source in packed or "source_slice" in rec or not ok:
                raise ValueError(f"invalid direct source for {recipe}")
            direct.add(source)
            if scale:
                paired[leaf] = scale
            continue
        sl = rec.get("source_slice")
        if (raw in records or recipe in scales or not isinstance(sl, dict) or sl.get("transpose", False) is not False or
                type(sl.get("expert")) is not int or sl["expert"] != e or
                sl.get("selector") not in ("first_half", "second_half", "whole")):
            raise ValueError(f"invalid packed source slice for {recipe}")
        selector = sl["selector"]
        if len(shape) != 3 or e >= shape[0] or shape[2] != i or shape[1] != (o if selector == "whole" else 2 * o):
            raise ValueError(f"invalid packed source shape for {recipe}")
        owners = slices.setdefault(source, set())
        if (e, selector) in owners:
            raise ValueError(f"duplicate packed slice for {recipe}")
        owners.add((e, selector))
        packed.setdefault(source, []).append(leaf)
    for source, owners in slices.items():
        selectors = {s for _, s in owners}
        # Each pair is unique and in range, so the count proves coverage.
        if (selectors not in ({"whole"}, {"first_half", "second_half"}) or
                len(owners) != records[source]["shape"][0] * len(selectors) or owning_leaf(source, leaves) is not None):
            raise ValueError(f"invalid packed slice coverage or owner for {source}")
        packed[source].sort()
    claimed = set(paired.values())
    if claimed & (hidden | direct | packed.keys()) or any(
            owning_leaf(s, held) != origin[leaf] or s not in (origin[leaf] + ".scale", origin[leaf] + ".weight_scale_inv")
            for leaf, s in paired.items()):
        raise ValueError("invalid source_scales")
    parents = tuple(p + "." for p in ({k.rpartition(".")[0] for k in excluded if not k.endswith(tuple(strip_suffixes))} - {""}))
    if parents and (split := sorted(k for k in records.keys() - excluded if k.startswith(parents))):
        raise ValueError(f"partial component exclusion at {split[:3]}")
    copied, fixed, changes = [], {}, artifact["fixed_tensors"] if artifact else {}
    widened = {k.removesuffix("weight") + "scale": k for k, change in changes.items() if "dtype" in change}
    for k in sorted(records.keys() - direct - packed.keys() - hidden - claimed):
        if (owner := owning_leaf(k, held)) is not None:
            if k != owner + ".bias" or not held[owner].get("has_bias"):
                raise ValueError(f"unclaimed source tensor {k} under linear leaf {owner}")
            continue
        copied.append(k)
        if k in widened:
            continue
        change = changes.get(k, {})
        name, dtype = change.get("name", k), change.get("dtype", records[k]["dtype"])
        if name in leaves:
            raise ValueError(f"source tensor conflicts with leaf {name}")
        leaves[name] = dict(kind="tensor", shape=list(records[k]["shape"]), dtype=dtype)
        fixed[name] = dict(source=k, **({"scale": k.removesuffix("weight") + "scale"} if "dtype" in change else {}))
    _check_surviving_scales(copied, records)
    if not changes.keys() | widened.keys() <= set(copied):
        raise ValueError("the artifact changes a tensor that the release does not copy")
    return dict(expected_leaves=leaves, recipe_to_leaf=recipe_to_leaf, leaf_to_recipe=leaf_to_recipe,
                packed_source_tensors=packed, direct_source_keys=sorted(direct), copied_source_keys=copied,
                gated=gated, has_separate_lm_head=bool(head and head.endswith(".weight") and head.removesuffix(".weight") in held),
                **({"fixed_tensors": fixed} if artifact else {}),
                **({"paired_source_scales": paired} if paired else {}),
                **({"excluded_source_keys": sorted(excluded)} if declared is not None else {}))


#: Price-row, pool and solve fields that must never reach a published checkpoint.
PROVENANCE_DENIED_KEYS = frozenset({
    "cache_key", "cal_id", "source_id", "exl3_version", "encoder_version", "sigma_reg", "seed", "scale_fit", "b2",
    "b2_seq", "b2_raw", "b2_fold", "b2_z", "theta_sha256", "fit_ids_sha256", "wire_sha256", "assignment_sha256",
    "solve_sha256", "receipt", "receipts", "calibration", "fit_ids", "encoder", "hostname", "host", "pool",
    "proxy_error", "recoverable", "health", "render", "raw_sha256", "encoder_capture_sha256", "encoder_ids_sha256",
    "guard", "guards", "wire_health", "wire_healths", "wire_health_escapes", "row_collapse_escapes"})
_IPV4 = re.compile(r"(?<![0-9.])(?:\d{1,3}\.){3}\d{1,3}(?![0-9.])")


def _private_values(private):
    """Every string value of the run's private identifiers (a calibration id, a digest, a path, a host name)."""
    values = []
    for value in private.values():
        values.extend(value if isinstance(value, (list, tuple, set, frozenset)) else [value])
    return [str(v) for v in values if v is not None and len(str(v)) >= 4]


def scan_provenance(release, private):
    """Refuse encoder provenance in every metadata surface of a release.

    The scan reads ``config.json``, the decoded sidecar, the index, and the ``__metadata__`` and every tensor name of each tensor file, also in a folder.
    It refuses a denied or private field name, an absolute or ``file:`` path, an IPv4 address and every value of
    ``private``, the run's own identifiers. Receipts stay in the run directory."""
    from .pqx_spec import read_pqx_sidecar

    release = Path(release)
    docs = {"config.json": json.loads(_read_regular(release / "config.json")), "sidecar": read_pqx_sidecar(release)}
    if (release / INDEX).exists():
        docs[INDEX] = json.loads(_read_regular(release / INDEX))
    for path in sorted(release.rglob("*.safetensors")):
        with _regular_handle(path) as handle:
            header, _, _ = read_descriptor_header(handle.fileno())
        name = path.relative_to(release)
        docs[f"{name} __metadata__"], docs[f"{name} tensor names"] = header.pop("__metadata__", {}), sorted(header)
    refuse_provenance(docs, private)


def refuse_provenance(docs, private):
    """Walk metadata documents; refuse denied or private field names and private, path or IPv4 values."""
    denied_keys, denied_values = PROVENANCE_DENIED_KEYS | set(private), _private_values(private)

    def walk(node, where):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in denied_keys:
                    raise ValueError(f"provenance field {key!r} in {where}")
                walk(key, where)
                walk(value, where)
        elif isinstance(node, list):
            for item in node:
                walk(item, where)
        elif isinstance(node, str):
            if node.startswith(("/", "file:", "~")) or _IPV4.search(node) or any(v in node for v in denied_values):
                raise ValueError(f"provenance value {node[:40]!r} in {where}")

    for where, doc in docs.items():
        walk(doc, where)


@dataclass(frozen=True)
class Plane:
    """One tensor of a release as a byte range of a file. The writer copies the range and never loads the tensor."""
    dtype: str
    shape: tuple
    path: str
    begin: int
    end: int


@dataclass(frozen=True)
class PqxLeaf:
    """One selected leaf: its public descriptor, wire planes by suffix (tensors or ``Plane`` ranges), the pin of every plane, and its logical
    quantizable parameter count (the bpp denominator)."""
    descriptor: dict
    tensors: dict
    pins: dict
    params: int


def pqx_leaf(key, tensors, pins, params, *, allow_v11=False):
    """The PQX leaf of one pool entry. Extended legacy leaves become ``rtq1``; both legacy forms carry the
    integer ``mul1_multiplier`` the reader requires."""
    from . import urtq_spec

    if key.quant_format == urtq_spec.QUANT_FORMAT:
        desc = urtq_spec.leaf_descriptor(key.rate, key.scale_dtype, allow_v11=allow_v11)
    elif key.descriptor.quant_format != EXTENDED_FORMAT:
        desc = dict(quant_format="mul1", bits_per_weight=_whole(key.rate), mul1_multiplier=MUL1_MULTIPLIER)
    else:
        d = key.descriptor
        desc = dict(quant_format="rtq1", codebook=CODEBOOK, bits_per_weight=_whole(key.rate), ka=d.ka,
                    period16_mask=d.period16_mask, tile_words=d.tile_words, rotation=d.rotation_dict,
                    mul1_multiplier=MUL1_MULTIPLIER)
    return PqxLeaf(desc, dict(tensors), dict(pins), params)


def _shard_plan(owners, shard_bytes):
    """Consecutive owner groups of at most ``shard_bytes``. An owner (every tensor of one leaf) never splits: Stage 4
    and the per-shard checks read a leaf from one file. One oversized owner fills a shard alone."""
    shards, current, used = [], [], 0
    for names, size in owners:
        if current and used + size > shard_bytes:
            shards.append(current)
            current, used = [], 0
        current.extend(names)
        used += size
    return shards + ([current] if current else [])


def plane_sha256(tensor):
    """SHA-256 of a tensor's stored bytes, the pin form of pool and source planes (a 0-dim marker included)."""
    import torch

    return bytes_sha256hex(tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())


def _stage_planes(path, tensors):
    """Write tensors to one scratch file and return their planes."""
    import torch

    planes, end = {}, 0
    with open(path, "xb") as output:
        for name, t in tensors.items():
            t = t.detach().contiguous().cpu()
            begin, end = end, end + t.numel() * t.element_size()
            output.write(t.reshape(-1).view(torch.uint8).numpy())
            planes[name] = Plane(TORCH_TO_WIRE_DTYPE[str(t.dtype)], tuple(t.shape), str(path), begin, end)
    return planes


def _verify_written_file(destination, expected_bytes, expected_sha256, *, block_bytes=STREAM_BLOCK_BYTES, drop_cache=True):
    """Verify a written regular file on disk in one sequential pass against its exact size and SHA-256."""
    destination = Path(destination)
    fd = os.open(destination, _OPEN)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != expected_bytes:
            raise ValueError(f"{destination.name} is not a regular file of the expected size")
        whole, pos = IncrementalSha256(), 0
        with _disk_gate_for(destination), _hash_pipeline() as hpipe:
            while pos < expected_bytes:
                take = min(block_bytes, expected_bytes - pos)
                chunk = os.pread(fd, take, pos)
                if not chunk:
                    raise ValueError(f"{destination.name}: truncated file")
                hpipe.submit((whole,), chunk)
                pos += len(chunk)
            if os.pread(fd, 1, expected_bytes):
                raise ValueError(f"{destination.name}: file grew during verification")
            hpipe.sync()
        digest = whole.hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"{destination.name}: sha256 mismatch (expected {expected_sha256}, got {digest})")
        if drop_cache:
            advise_dontneed_fd(fd)
    finally:
        os.close(fd)
    return dict(sha256=expected_sha256, bytes=expected_bytes)


def _prewritten_key(planes, pins):
    return (
        tuple(sorted((k, p.dtype, p.shape, p.path, p.begin, p.end) for k, p in planes.items())),
        tuple(sorted(pins.items())),
    )


def _place_table_copy(source_path, destination, expected_bytes):
    """Clone or copy an already-written regular table file into ``destination`` as an independent inode.

    Returns ``"clone"`` when zero-copy block sharing was positively confirmed, else ``"copy"``.
    The caller independently verifies the written destination inode on disk.
    """
    source_path, destination = Path(source_path), Path(destination)
    destination.parent.mkdir(exist_ok=True)
    src_fd = os.open(source_path, _OPEN)
    try:
        info = os.fstat(src_fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != expected_bytes:
            raise ValueError(f"{source_path.name} is not a regular file of the expected size")
        with _disk_gate_for_paths(source_path, destination), open(destination, "xb") as output:
            dst_fd = output.fileno()
            mode = clone_or_copy_file(src_fd, dst_fd, expected_bytes)
            os.fsync(dst_fd)
    finally:
        os.close(src_fd)
    os.chmod(destination, 0o444)
    return mode


def _write_planes(destination, planes, pins):
    """Write one file from its planes. Each pin is verified during the write pass, and the written bytes on disk are read back against the whole-file digest."""
    destination.parent.mkdir(exist_ok=True)
    prewritten = _PREWRITTEN_TABLES.get()
    if prewritten is not None:
        entry = prewritten.pop(planes, pins)
        if entry is not None:
            staged_path, expected_bytes, expected_sha256 = entry
            os.rename(staged_path, destination)
            return _verify_written_file(destination, expected_bytes, expected_sha256)
    _, _, _, written = write_aligned_shard(
        destination,
        {k: (dict(dtype=p.dtype, shape=list(p.shape)), (p.path, p.begin, p.end)) for k, p in planes.items()},
        verify_pins=pins,
    )
    return _verify_written_file(destination, written["bytes"], written["sha256"])


def _finalize_pqx_release(
    release,
    output_dir,
    *,
    files,
    names,
    weight_map,
    storage,
    cfg,
    leaves,
    payload,
    tokens,
    sidecar,
    sidecar_compression,
    assets,
    asset_sha256,
    private,
    allow_v11=False,
):
    """Emit metadata, verify provenance and assets, publish SHA256SUMS, and atomically rename ``release`` to ``output_dir``."""
    from .urtq_spec import (PQX_SUMMARY, PQX_V11_SUMMARY, URTQ1_QUARTER_RATES_TOKEN,
                            derive_pqx_tokens, summary_codebook, validate_pqx_1_0, validate_pqx_1_1)

    shards, markers, _, _ = read_checkpoint_headers(release)
    storage = compact_leaf_storage(storage)
    derived, codecs = derive_pqx_tokens(storage, shards, markers, allow_v11=allow_v11)
    v11 = URTQ1_QUARTER_RATES_TOKEN in derived
    summary = dict(PQX_V11_SUMMARY if v11 else PQX_SUMMARY, bits=8 * payload / sum(e.params for e in leaves.values()),
                   codebook=summary_codebook(codecs), must_understand=sorted({*derived, *tokens}))
    cfg["quantization_config"] = summary
    qcfg = summary | storage
    validate = validate_pqx_1_1 if v11 else validate_pqx_1_0
    if validate(cfg, qcfg, shards, markers) != derived:
        raise RuntimeError("PQX must_understand is not stable")
    files["config.json"] = _publish_bytes(release / "config.json", doc_codec.encoded(cfg) + b"\n")
    body = codec.encoded(qcfg)
    files[sidecar] = _publish_bytes(release / sidecar, body + b"\n" if sidecar_compression == "none"
                                    else compress_pqx_sidecar(body, sidecar_compression))
    if len(names) > 1:
        index = dict(metadata=dict(total_size=sum(shards[n]["data_size"] for n in names)), weight_map=weight_map)
        files[INDEX] = _publish_bytes(release / INDEX, doc_codec.encoded(index) + b"\n")
    for name, source in sorted((assets or {}).items()):
        if name in files or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"asset {name} collides with a release file or is not a path below it")
        (release / name).parent.mkdir(exist_ok=True)
        files[name] = _publish_copy(source, release / name)
        if asset_sha256 is not None and files[name]["sha256"] != asset_sha256.get(name):
            raise ValueError(f"asset {name} differs from its pin")
    scan_provenance(release, private)
    sums = "".join(f"{files[name]['sha256']}  {name}\n" for name in sorted(files)).encode()
    manifest = _publish_bytes(release / SUMS, sums)
    for folder in {(release / name).parent for name in files}:
        _fsync_dir(folder)
    if os.path.lexists(output_dir):
        raise FileExistsError(f"{output_dir} appeared during the compile")
    os.rename(release, output_dir)
    _fsync_dir(output_dir.parent)
    return dict(output_dir=str(output_dir), summary=summary, files=files, shards=names, sha256sums_sha256=manifest["sha256"])


def _check_ring_source(config, source=None):
    for scope in embedding_scopes(config):
        if any(scope.get(key, False) is not False for key in ("tie_word_embeddings", "tie_embedding")):
            raise ValueError("mul1_ring refuses tied embeddings (tie_word_embeddings or tie_embedding)")
        if source is not None and scope.get("tie_word_embeddings") is not False and not any(_HEAD.match(k) for k in source):
            raise ValueError("mul1_ring requires tie_word_embeddings=false or a separate lm_head.weight")


def _validate_pqx_release_inputs(output_dir, leaves, *, config, private, passthrough=None,
                                 sidecar_compression="zstd", tokens=(), files=None, allow_v11=False):
    """Validate release inputs, strip/refuse provenance, and return normalized ``(sidecar, tokens, planes, pins, storage, cfg)``."""
    import torch
    from .urtq_spec import DESCRIPTOR_FIELDS, QUANT_FORMAT, URTQ1_QUARTER_RATES_TOKEN, tensor_owner, urtq_rate

    output_dir, passthrough, files = Path(output_dir), dict(passthrough or {}), dict(files or {})
    sidecar = SIDECAR_NAME_BY_COMPRESSION[require_sidecar_compression(sidecar_compression)]
    if os.path.lexists(output_dir) or not leaves:
        raise FileExistsError(f"{output_dir} exists or the release has no leaves")
    if not isinstance(private, dict) or not private:
        raise ValueError("the provenance scan needs the run's private identifiers")
    tokens = tuple(tokens)
    if URTQ1_QUARTER_RATES_TOKEN in tokens and allow_v11 is not True:
        raise ValueError("the quarter-rate token requires allow_v11")
    planes, pins = {}, {}
    for leaf, entry in leaves.items():
        fmt = entry.descriptor.get("quant_format")
        if fmt not in DESCRIPTOR_FIELDS or not entry.descriptor.keys() <= DESCRIPTOR_FIELDS[fmt]:
            raise ValueError(f"{leaf}: descriptor field outside the public allowlist")
        if fmt == QUANT_FORMAT:
            urtq_rate(entry.descriptor.get("bits_per_weight"), allow_v11=allow_v11)
        if fmt == "mxl1":
            from .mxl1 import descriptor
            descriptor(entry.descriptor.get("bits_per_weight"))
            tr = entry.tensors.get("mxl1_trellis")
            if tr is None or len(tr.shape) != 3 or tr.shape[0] * tr.shape[1] * 256 != entry.params:
                raise ValueError(f"{leaf}: MXL1 parameter count differs from the trellis")
        if entry.pins.keys() != entry.tensors.keys() or type(entry.params) is not int or entry.params <= 0:
            raise ValueError(f"{leaf}: every plane needs a pin and the leaf a parameter count")
        for suffix, tensor in entry.tensors.items():
            if not isinstance(tensor, Plane) and plane_sha256(tensor) != entry.pins[suffix]:
                raise ValueError(f"{leaf}.{suffix}: plane differs from its selected pin")
            planes[f"{leaf}.{suffix}"], pins[f"{leaf}.{suffix}"] = tensor, entry.pins[suffix]
    plain = {}
    for name, tensor in passthrough.items():
        owner = tensor_owner(name)[0]
        if name in planes or owner in leaves:
            raise ValueError(f"duplicate physical tensor {name}: passthrough cannot replace a selected plane")
        plain.setdefault(owner, set()).add("fp16" if tensor.dtype in (torch.float16, "F16") else "bf16")
    if any(len(formats) > 1 for formats in plain.values()):
        raise ValueError("a plain owner mixes FP16 and other float planes")
    storage = {leaf: copy.deepcopy(entry.descriptor) for leaf, entry in leaves.items()}
    storage |= {owner: dict(quant_format=formats.pop()) for owner, formats in plain.items()}
    cfg = _strip_provenance(config)
    if any(meta["quant_format"] == MUL1_RING_FORMAT for meta in storage.values()):
        _check_ring_source(config, planes.keys() | passthrough.keys())
        for scope in embedding_scopes(cfg):
            scope["tie_word_embeddings"] = False
            scope.pop("tie_embedding", None)
    refuse_provenance({"config": cfg, "descriptors": storage,
                       "tensor names": sorted([*planes, *passthrough, *(k for table in files.values() for k in table)])}, private)
    planes |= passthrough
    return sidecar, tokens, planes, pins, storage, cfg


def _plan_release_shards(planes, leaves, *, sections=None, shard_size_mb=4096):
    """Return ``(payload_bytes, groups, names, weight_map)`` for ``planes``."""
    from .urtq_spec import tensor_owner

    sizes = {k: p.end - p.begin for k, p in planes.items()}
    payload = sum(sizes[f"{leaf}.{s}"] for leaf, e in leaves.items() for s in e.tensors if s not in ("urtq1", "mul1"))
    if sections is None:
        owners = {}
        for k in tiered_tensor_order(sizes):  # Each owner at the tier position of its first tensor, with all of its tensors.
            owners.setdefault(tensor_owner(k)[0], []).append(k)
        sections = [owners.values()]
    groups = [g for section in sections for g in _shard_plan([(names, sum(sizes[k] for k in names)) for names in section], shard_size_mb << 20)]
    if sorted(k for g in groups for k in g) != sorted(planes):
        raise ValueError("the sections do not hold each tensor once")
    names = (["model.safetensors"] if len(groups) == 1
             else [f"model-{i:05}-of-{len(groups):05}.safetensors" for i in range(1, len(groups) + 1)])
    weight_map = {k: name for name, group in zip(names, groups) for k in group}
    return payload, groups, names, weight_map


def compile_pqx_release(output_dir, leaves, *, config, private, passthrough=None, sidecar_compression="zstd",
                        shard_size_mb=4096, assets=None, asset_sha256=None, tokens=(), sections=None, files=None, authenticate=None, late=(),
                        workers=None, allow_v11=False, _write_planes_fn=None):
    """Publish PQX 1.0 or, with explicit permission and a quarter-rate leaf, PQX 1.1.

    ``leaves`` maps each selected leaf to a ``PqxLeaf``; ``passthrough`` maps plain tensor names to tensors or planes;
    ``assets`` maps file names to source paths, and ``asset_sha256`` pins the copy of each one; ``files`` maps other tensor files to their planes, outside the index. Fail-closed rules: a
    physical name may come from one place only; every selected plane must match its pin in the written shard before the atomic rename; every
    descriptor uses its public field allowlist; every physical owner gets a descriptor (plain owners an explicit
    ``bf16``/``fp16`` override); ``must_understand``, the codebook and ``bits`` (payload bytes over logical quantizable
    parameters, BF16 leaves included) derive from the emitted tensors, and ``tokens`` adds what the model needs; and the metadata scan
    refuses ``private``.

    The release is a stream. Each of ``workers`` threads takes one shard: it gets the pins that are None from ``authenticate(keys)``, copies the
    byte ranges and reads the shard back, in bounded blocks. ``late`` names plain tensors that take a pin in this way too. ``sections`` lists the groups of tensor names of consecutive shards: a shard has
    tensors of one section and never splits a group. By default one section has every owner. The bytes do not depend on ``workers``."""
    output_dir, files = Path(output_dir), dict(files or {})
    sidecar, tokens, planes, pins, storage, cfg = _validate_pqx_release_inputs(
        output_dir, leaves, config=config, private=private, passthrough=passthrough,
        sidecar_compression=sidecar_compression, tokens=tokens, files=files, allow_v11=allow_v11,
    )
    with TemporaryDirectory(dir=output_dir.parent, prefix=f".{output_dir.name}-") as tmp:
        release = Path(tmp, "release")
        release.mkdir()
        planes |= _stage_planes(Path(tmp, "tensors"), {k: t for k, t in planes.items() if not isinstance(t, Plane)})
        payload, groups, names, weight_map = _plan_release_shards(planes, leaves, sections=sections, shard_size_mb=shard_size_mb)
        pins |= dict.fromkeys(late)

        def write(item):
            name, table = item
            want = {k: pins[k] for k in table if k in pins}
            if open_pins := [k for k, pin in want.items() if pin is None]:
                want |= authenticate(open_pins)
            return (_write_planes_fn or _write_planes)(release / name, table, want)

        jobs = files | {name: {k: planes[k] for k in group} for name, group in zip(names, groups, strict=True)}
        files = dict(zip(jobs, ordered_thread_map(write, jobs.items(), max_workers=workers), strict=True))
        return _finalize_pqx_release(
            release, output_dir, files=files, names=names, weight_map=weight_map, storage=storage,
            cfg=cfg, leaves=leaves, payload=payload, tokens=tokens, sidecar=sidecar,
            sidecar_compression=sidecar_compression, assets=assets, asset_sha256=asset_sha256,
            private=private, allow_v11=allow_v11,
        )


def source_planes(source_dir, headers, starts):
    """``{tensor: Plane}`` of the model shards of a checkpoint, from ``read_checkpoint_headers``."""
    return {k: Plane(h["dtype"], tuple(h["shape"]), str(source_dir / name), *(starts[name] + n for n in h["data_offsets"]))
            for name, shard in headers.items() for k, h in shard["tensors"].items()}


def source_assets(source_dir):
    """The files of a checkpoint that a release copies: no weights, no metadata that the release makes, no folder."""
    return {f.name: f for f in source_dir.iterdir()
            if f.is_file() and not f.is_symlink() and f.name not in _REGENERATED and not f.name.endswith(_WEIGHT_SUFFIXES)}
