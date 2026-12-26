"""Compile a PQX pool into a released checkpoint: PQX safetensors 1.0.

``compile_pqx_checkpoint`` and ``compile_pqx_release`` write a ``pqx-1.0`` release of URTQ1, native FP8 and BF16 leaves.
``compile_checkpoint`` writes a legacy mul1 release with exllamav3 1.7.4 ``compile_model``. Its ``model_stc=True`` mode has
no dropped-tensor guard, so each emitted tensor is checked here against the source and pool inventory. Each shard has a
4096 B aligned header and tiered tensor order from one ``pq-io-rs`` ``write_concat`` pass. The emitted headers give
``config.json`` and the sidecar. One rename publishes the release after each tensor matches its input SHA-256.
No writer of a ``pqx-1.0`` release loads a tensor that a file already holds: it copies byte ranges (``Plane``).
"""
from collections import Counter
from contextlib import contextmanager
import copy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
import threading

from . import io_rs
from .io_engine import ordered_thread_map
from .digests import DIRECT_ASCII_INDENT2_STRICT as doc_codec, DIRECT_ASCII_STRICT as codec, bytes_sha256hex, is_sha256hex
from .pqx_pool import CacheKey, PqxReader, hash_safetensors_fd, require_exl3_version
from .pqx_spec import (ALIGN_4K, ALIGN_128, CODEBOOK, COMPAT_EXTENDED, COMPAT_STRICT, DEFAULT_EXL3_ROTATION,
                        DEFAULT_NATIVE_ROTATION, EXTENDED_FORMAT, EXT_TRELLIS_SUFFIX, FORMAT_VERSION,
                        MAX_SAFETENSORS_HEADER_BYTES, MUL1_MARKER_BYTES, MUL1_MULTIPLIER,
                        PAD_TO, LEGACY_QUANT_METHOD, SIDECAR_CONFIG_NAMES, SIDECAR_NAME_BY_COMPRESSION, TORCH_TO_WIRE_DTYPE,
                        compact_leaf_storage, compress_pqx_sidecar, compute_hint_for, derive_required_must_understand,
                        is_ring_sidecar, moe_cohort_tokens, owning_leaf, require_sidecar_compression, resolve_moe_expert_role,
                        unit_allows_half_bits, validate_compute_hint, validate_strict_exllamav3_1_7, validate_trellis_leaf_name)
from .safetensors_header import read_descriptor_header, safetensors_header_spans

SIDECAR, INDEX, SUMS = "ngram_embedding.safetensors", "model.safetensors.index.json", "SHA256SUMS"
_RING = re.compile(r"(.+)\.shard_(\d+)\.trellis")
_PACKED_EXPERT = re.compile(
    r"(.+\.experts)\.(gate_up|gate|up|down)_proj(?:_(?:scale|scale_inv|blocks|amax|outer_scale_denominator))?")
_TORCH_DTYPE = {wire: name for name, wire in TORCH_TO_WIRE_DTYPE.items()}
_REGENERATED = frozenset({"config.json", *SIDECAR_CONFIG_NAMES, INDEX, SUMS})
_STRICT_SIDECAR = "strict PQX compile requires uncompressed tensor_storage sidecar"
_STRIPPED_CFG_KEYS = frozenset({"_name_or_path", "original_quantization_config", "quantization_config"})
_PROTECTED_CONFIG_ROOT = frozenset({"text_config"})
_PROTECTED_CONFIG_LEAF = _STRIPPED_CFG_KEYS | frozenset({
    "architectures", "hidden_size", "model_type", "tie_embedding", "tie_word_embeddings", "vocab_size",
})
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".ckpt", ".pth", ".pt")
_PACKED_FP4, _BLOCK_FP8 = ("I8", "U8"), ("F8_E4M3", "F8_E5M2")
_OPEN = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
_QCFG_HOOK = threading.Lock()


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


def write_aligned_shard(destination, parts, *, metadata=None, align_bytes=ALIGN_4K):
    """Write ``{name: ({dtype, shape}, (path, begin, end))}`` as one shard whose data starts on ``align_bytes``.

    The header is padded with spaces and no pad tensor is written (``pad_tensors: false``). Returns
    ``(payload bytes, header, header length, {"sha256", "bytes"})``; the digest covers the bytes as written.
    """
    order = tiered_tensor_order({name: end - begin for name, (_, (_, begin, end)) in parts.items()})
    header, offset = {"__metadata__": {"format": "pt"} | (metadata or {})}, 0
    for name in order:
        record, (_, begin, end) = parts[name]
        header[name] = dict(dtype=record["dtype"], shape=record["shape"], data_offsets=[offset, offset + end - begin])
        offset += end - begin
    raw = codec.encoded(header)
    raw += b" " * (-(8 + len(raw)) % align_bytes)
    if len(raw) > MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(f"{Path(destination).name}: header exceeds {MAX_SAFETENSORS_HEADER_BYTES} bytes")
    spans = [parts[name][1] for name in order]
    io_rs.library()  # Resolve before creating the destination.
    fds = {}
    try:
        for path in dict.fromkeys(path for path, _, _ in spans):
            fd = os.open(path, _OPEN)
            fds[path] = fd
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"{path} is not a regular file")
        with open(destination, "xb") as output:
            written = io_rs.write_concat(output.fileno(), len(raw).to_bytes(8, "little") + raw,
                                         [(fds[path], begin, end) for path, begin, end in spans])
            os.fsync(output.fileno())
    finally:
        for fd in fds.values():
            os.close(fd)
    if written is None:
        raise RuntimeError(f"short tensor read while writing {Path(destination).name}")
    os.chmod(destination, 0o444)
    return offset, header, len(raw), dict(sha256=written[0], bytes=written[1])


def read_checkpoint_headers(directory):
    """``(shard_headers, marker_bytes_map, data_starts_by_file, file_sizes)`` of one checkpoint directory.

    Only header bytes and the four bytes of each ``.mul1`` or ``.urtq1`` marker are read. ``shard_headers`` has the form
    ``validate_strict_exllamav3_1_7`` takes. Ring sidecars are not model shards. Symlinks, other files, gaps in the
    shard series and keys in two shards are refused.
    """
    shards, markers, starts, sizes, owner = {}, {}, {}, {}, {}
    dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        names = sorted(name for name in os.listdir(dir_fd) if name.endswith(".safetensors"))
        model = [name for name in names if not is_ring_sidecar(name)]
        if not model or model != ["model.safetensors"] and model != [
                f"model-{i:05}-of-{len(model):05}.safetensors" for i in range(1, len(model) + 1)]:
            raise ValueError(f"{directory}: unexpected safetensors files {model}")
        for name in names:
            try:
                fd = os.open(name, _OPEN, dir_fd=dir_fd)
            except OSError as error:
                raise ValueError(f"{name} is not a regular file") from error
            try:
                blob = []
                header, start, size = read_descriptor_header(fd, consume=lambda _, raw: blob.append(raw))
                safetensors_header_spans(blob[0], data_bytes=size - start, where=name)
                meta = header.pop("__metadata__", None)
                for key, record in header.items():
                    if owner.setdefault(key, name) != name:
                        raise ValueError(f"tensor {key} is in both {owner[key]} and {name}")
                    if key.endswith((".mul1", ".urtq1")):
                        begin, end = record["data_offsets"]
                        markers[key] = os.pread(fd, min(end - begin, MUL1_MARKER_BYTES), start + begin)
            finally:
                os.close(fd)
            shards[name] = dict(header_len=start - 8, data_size=size - start, tensors=header, header_sha256=bytes_sha256hex(blob[0]))
            if meta is not None:
                shards[name]["__metadata__"] = meta
            starts[name], sizes[name] = start, size
    finally:
        os.close(dir_fd)
    return shards, markers, starts, sizes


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


def _replaced_packed_keys(records, leaves, entries, explicit=None):
    explicit = explicit or {}
    if not isinstance(explicit, dict):
        raise ValueError("packed_source_tensors must be a mapping")
    if unknown := set(explicit) - records.keys():
        raise ValueError(f"packed_source_tensors names absent keys: {sorted(unknown)[:5]}")
    replaced = set()
    for key, record in records.items():
        derived = None
        if (m := _PACKED_EXPERT.fullmatch(key)):
            prefix, kind = m[1], m[2]
            projs = ("gate_proj", "up_proj") if kind == "gate_up" else (f"{kind}_proj",)
            pat = re.compile(rf"{re.escape(prefix)}\.(\d+)\.(?:{'|'.join(projs)})")
            found = [(int(lm[1]), leaf) for leaf in leaves
                     if (lm := pat.fullmatch(leaf)) and "in_f" in leaves[leaf] and "out_f" in leaves[leaf]]
            base_shape = records.get(f"{prefix}.{kind}_proj", record)["shape"]
            if found or (key in explicit and len(base_shape) == 3):
                n_experts = base_shape[0] if len(base_shape) == 3 else max(i for i, _ in found) + 1
                derived = {f"{prefix}.{i}.{p}" for i in range(n_experts) for p in projs}
                if {leaf for _, leaf in found} != derived:
                    raise ValueError(f"packed source tensor {key} does not match expected expert leaves")
        if owning_leaf(key, leaves) is not None and (derived is not None or key in explicit):
            raise ValueError(f"packed source tensor {key} conflicts with declared leaf")
        if key in explicit:
            raw_members = explicit[key]
            if not isinstance(raw_members, (list, tuple, set, frozenset)) or not raw_members:
                raise ValueError(f"invalid packed_source_tensors mapping for {key}")
            members = set(raw_members)
            if not members <= leaves.keys() or not all("in_f" in leaves[m] and "out_f" in leaves[m] for m in members):
                raise ValueError(f"invalid packed_source_tensors mapping for {key}")
            if derived is not None and members != derived:
                raise ValueError(f"packed_source_tensors for {key} does not match source expert projections")
        elif derived is not None:
            members = derived
        else:
            continue
        if not members <= entries.keys():
            missing = sorted(members - entries.keys())
            raise ValueError(f"packed source tensor {key} is missing replacement leaves: {missing[:5]}")
        replaced.add(key)
    return frozenset(replaced)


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


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _whole(rate):
    return int(rate) if rate == int(rate) else rate


def _source_bytes(records, keys):
    return sum(end - begin for k in keys for begin, end in (records[k]["data_offsets"],))


def _parse_config_path(path, where):
    if type(path) is not str or not path:
        raise ValueError(f"invalid config key in {where}")
    parts = tuple(path.split("."))
    if not all(parts):
        raise ValueError(f"invalid config key {path!r} in {where}")
    if len(parts) == 1 and parts[0] in _PROTECTED_CONFIG_ROOT or any(p in _PROTECTED_CONFIG_LEAF for p in parts):
        raise ValueError(f"protected config key {path} in {where}")
    return parts


def _resolve_config_parent(cfg, parts, path, where, *, require_leaf):
    cur = cfg
    for seg in parts[:-1]:
        if not isinstance(cur, dict) or seg not in cur or not isinstance(cur[seg], dict):
            raise ValueError(f"missing or non-dict config parent for {path} in {where}")
        cur = cur[seg]
    if not isinstance(cur, dict) or (require_leaf and parts[-1] not in cur):
        raise ValueError(f"missing config key {path} in {where}")


def _check_config_paths_disjoint(paths, label):
    ordered = sorted((tuple(p.split(".")), p) for p in paths)
    for (prev_parts, prev), (curr_parts, curr) in zip(ordered, ordered[1:]):
        if curr_parts[:len(prev_parts)] == prev_parts:
            raise ValueError(f"{label}: {prev} and {curr}")


def _check_override_value(value, path, seen=None):
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"non-finite config override for {path}")
        return
    if type(value) not in (list, dict):
        raise ValueError(f"invalid config override value for {path}")
    seen = set() if seen is None else seen
    if id(value) in seen:
        raise ValueError(f"cyclic config override value for {path}")
    seen.add(id(value))
    try:
        if type(value) is list:
            for item in value:
                _check_override_value(item, path, seen)
        else:
            for k, v in value.items():
                if type(k) is not str or k in _STRIPPED_CFG_KEYS:
                    raise ValueError(f"invalid or protected config override key {k!r} in {path}")
                _check_override_value(v, path, seen)
    finally:
        seen.remove(id(value))


def _edit_config(cfg, deletes, overrides):
    out, copied = dict(cfg), set()
    for path, remove in [(p, True) for p in sorted(deletes)] + [(p, False) for p in sorted(overrides)]:
        parts = path.split(".")
        if len(parts) > 1 and parts[0] not in copied:
            out[parts[0]] = copy.deepcopy(out[parts[0]])
            copied.add(parts[0])
        cur = out
        for seg in parts[:-1]:
            cur = cur[seg]
        if remove:
            del cur[parts[-1]]
        else:
            cur[parts[-1]] = copy.deepcopy(overrides[path])
    return out


def _component_exclusions(selection, records, cfg, source_dir, auxiliary):
    if not isinstance(selection, dict) or selection.keys() - {"mode", "excluded_groups", "config_overrides"}:
        raise ValueError("invalid component_selection")
    mode = selection.get("mode")
    groups = selection.get("excluded_groups", {})
    overrides = selection.get("config_overrides", {})
    if mode not in ("full", "text") or not isinstance(groups, dict) or not isinstance(overrides, dict):
        raise ValueError("invalid component_selection mode, excluded_groups or config_overrides")
    if mode == "full" and (groups or overrides):
        raise ValueError("invalid component_selection mode, excluded_groups or config_overrides")
    if mode == "text" and auxiliary:
        raise ValueError("text mode forbids draft and vision modules")
    excluded, config_keys, assets, ledger = set(), set(), set(), {}
    for group, spec in groups.items():
        if (type(group) is not str or not group or not isinstance(spec, dict) or not any(spec.values()) or
                spec.keys() - {"keys", "prefixes", "config_keys", "asset_files"}):
            raise ValueError("invalid excluded group")
        for field, names in spec.items():
            if (not isinstance(names, list) or any(type(n) is not str or not n for n in names)
                    or len(set(names)) != len(names)):
                raise ValueError(f"invalid or duplicate {field} in {group}")
        keys = _checked_source_keys(spec.get("keys", []), records, "excluded keys")
        for p in spec.get("prefixes", []):
            matches = {k for k in records if (k.startswith(p) if p.endswith(".") else k == p or k.startswith(p + "."))}
            if not matches:
                raise ValueError(f"unmatched excluded prefix {p}")
            keys.update(matches)
        config, files = set(spec.get("config_keys", [])), set(spec.get("asset_files", []))
        for path in sorted(config):
            _resolve_config_parent(cfg, _parse_config_path(path, group), path, group, require_leaf=True)
        for name in files:
            path = source_dir / name
            if (Path(name).name != name or name in _REGENERATED or name.endswith(_WEIGHT_SUFFIXES) or
                    os.path.lexists(path) and (path.is_symlink() or not path.is_file())):
                raise ValueError(f"invalid excluded asset file {name}")
        if excluded & keys or config_keys & config or assets & files:
            raise ValueError(f"overlapping excluded groups at {group}")
        excluded.update(keys)
        config_keys.update(config)
        assets.update(files)
        ledger[group] = dict(keys=sorted(keys), config_keys=sorted(config), asset_files=sorted(files))
    _check_config_paths_disjoint(config_keys, "overlapping config_keys")
    for path in sorted(overrides, key=str):
        parts = _parse_config_path(path, "config_overrides")
        _resolve_config_parent(cfg, parts, path, "config_overrides", require_leaf=False)
        _check_override_value(overrides[path], path)
    _check_config_paths_disjoint(overrides, "overlapping config_overrides")
    _check_config_paths_disjoint(list(config_keys) + list(overrides), "conflicting config_keys and config_overrides")
    updated = _edit_config(cfg, config_keys, overrides) if (config_keys or overrides) else cfg
    receipt = dict(mode=mode, excluded_groups=ledger, excluded_key_count=len(excluded),
                   excluded_bytes=_source_bytes(records, excluded))
    if overrides:
        receipt["config_overrides"] = {k: copy.deepcopy(overrides[k]) for k in sorted(overrides)}
    return updated, excluded, assets, receipt


def _drop_source_leaves(leaves, records, hidden, entries, reserved, head_leaf, *, keep=None):
    if not hidden:
        return
    for k in hidden:
        if k in reserved or k == head_leaf or k.startswith(head_leaf + ".") or owning_leaf(k, entries) is not None:
            raise ValueError(f"cannot exclude or replace protected tensor {k}")
    if keep is not None:
        if leaves[keep].get("kind") == "mul1_ring":
            if hidden != _mul1_ring_source_keys(keep, records):
                raise ValueError(f"mul1_ring {keep} replaced_keys must match its exact source pair")
        elif any(k != keep and not k.startswith(keep + ".")
                 or (o := owning_leaf(k, leaves)) not in (None, keep) and leaves[o].get("kind") != "tensor"
                 for k in hidden):
            raise ValueError(f"ring replaced_keys outside {keep}")
    owners = {owning_leaf(k, leaves) for k in hidden} - {None, keep}
    for k in records.keys() - hidden:
        if (owner := owning_leaf(k, leaves)) in owners:
            raise ValueError(f"partial exclusion or replacement of {owner}")
    for leaf in owners:
        del leaves[leaf]


def _read_ring(spec, source_dir, leaves, records):
    required = {"leaf", "sha256", "replaced_keys"}
    if not isinstance(spec, dict) or not required <= spec.keys() <= required | {"path", "row_count", "sidecar"}:
        raise ValueError("invalid ring_replacement fields")
    leaf, want, rows, name = spec["leaf"], spec["sha256"], spec.get("row_count"), spec.get("sidecar", SIDECAR)
    if type(leaf) is not str or not leaf or leaf not in leaves or not is_sha256hex(want):
        raise ValueError("invalid ring leaf or sha256")
    if (leaves[leaf].get("kind") not in ("ple", "mul1_ring") or not is_ring_sidecar(name)
            or name != leaves[leaf].get("sidecar", SIDECAR)):
        raise ValueError(f"invalid ring kind or sidecar for {leaf}")
    replaced = _checked_source_keys(spec["replaced_keys"], records, "replaced_keys")
    if not replaced:
        raise ValueError("empty ring replaced_keys")
    if rows is not None and (type(rows) is not int or rows <= 0 or rows != leaves[leaf].get("rows")):
        raise ValueError("invalid ring row_count")
    default, path = source_dir / name, spec.get("path")
    if path is None:
        path = default
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError("invalid ring sidecar path")
    try:
        if default.exists() and not os.path.samefile(path, default):
            raise ValueError(f"ambiguous ring sidecar {name}")
        fd = os.open(path, _OPEN)
    except OSError as error:
        raise ValueError(f"cannot open ring sidecar {path}") from error
    try:
        blob = []
        header, start, size = read_descriptor_header(fd, consume=lambda _, raw: blob.append(raw))
        safetensors_header_spans(blob[0], data_bytes=size - start, where=name)
        meta = header.pop("__metadata__", {})
        if rows is not None and int(meta.get("rows", "0")) != rows:
            raise ValueError("ring row_count differs from sidecar")
        if not header or any(owning_leaf(k, {leaf: leaves[leaf]}) != leaf for k in header):
            raise ValueError(f"ring sidecar has a tensor outside {leaf}")
        _, digests = hash_safetensors_fd(fd, size, start, header, expected_sha256=want, where=name)
    finally:
        os.close(fd)
    return name, path, start, dict(tensors=header, __metadata__=meta), digests, replaced


def _shard_digests(path, size, start, shard, want, keys=None):
    with os.fdopen(os.open(path, _OPEN), "rb") as handle:
        fd = handle.fileno()
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError(f"{path.name} is not a regular file of the expected size")
        return hash_safetensors_fd(fd, size, start, shard["tensors"], expected_sha256=want,
                                   header_sha256=shard.get("header_sha256"), tensor_keys=keys, where=path.name)[1]


def _source_config(source_dir, headers, pins):
    raw_cfg_bytes = _read_regular(source_dir / "config.json")
    for name, want in pins.items():
        if name in headers:
            continue
        path = source_dir / name
        if name.endswith(_WEIGHT_SUFFIXES) or path.is_symlink() or not path.is_file():
            raise ValueError(f"unknown source_sha256 file {name}")
        if name in _REGENERATED:
            data = raw_cfg_bytes if name == "config.json" else _read_regular(path)
            if bytes_sha256hex(data) != want:
                raise ValueError(f"{name}: sha256 mismatch")
    return json.loads(raw_cfg_bytes)


def _release_renames(entries, allocation, leaves, gated, expected_model, sidecar_keys):
    for leaf in leaves:
        validate_trellis_leaf_name(leaf)
    assignments, leaf_roles = {}, {}
    for leaf, (key, header, _) in entries.items():
        entry, desc = allocation[leaf], key.descriptor
        if header["suh"]["dtype"] != ("BF16" if desc.scale_dtype == "bf16" else "F16"):
            raise ValueError(f"{leaf}: PQX scale dtype differs from the cache key")
        if key.quant_format == CODEBOOK and entry.get("quant_format") == LEGACY_QUANT_METHOD:
            entry = dict(entry, quant_format=CODEBOOK)
        desc.check_fields(entry)
        role = resolve_moe_expert_role(leaf, leaves[leaf])
        if role is not None:
            if role in assignments:
                raise ValueError(f"{leaf} duplicate MoE projection")
            assignments[role] = _whole(key.rate)
            leaf_roles[leaf] = role
    cohort_tokens, _, mixed_cohorts = moe_cohort_tokens(assignments, gated)
    has_ext_leaf = any(key.quant_format == EXTENDED_FORMAT for key, _, _ in entries.values())
    rename_map = {f"{leaf}.trellis": leaf + EXT_TRELLIS_SUFFIX for leaf, (layer, _, proj) in leaf_roles.items()
                  if (layer, proj) in mixed_cohorts and "trellis" in entries[leaf][1]}
    if rename_map and set(rename_map.values()) & ((expected_model - rename_map.keys()) | sidecar_keys):
        raise ValueError("PQX .ext.trellis rename collides with an existing tensor")
    return rename_map, has_ext_leaf or bool(cohort_tokens)


def compile_checkpoint(source_dir, pool, allocation, output_dir, *, arch_info, shard_size_mb=4096, head_leaf="lm_head",
                       codebook=CODEBOOK, out_scales="auto", mtp_bits=None, strict_only=False,
                       expected_exl3_version=None, mtp_model=False, vision_model=False, write_sha256sums=True,
                       sidecar_compression="none", compact_leaves=False, backend=None, component_selection=None,
                       ring_replacement=None, source_sha256=None, verify_payload_hashes=True):
    """Compile ``allocation`` ``{leaf: {"cache_key", "size"?, "sha256"?, "rotation"?, "compute_hint"?, "period16_mask"?,
    "ka"?}}`` from ``pool`` over ``source_dir`` and publish ``output_dir``. Returns the compile receipt.

    ``backend.compile(args, pool, keys, mtp_model=, vision_model=)`` writes the raw checkpoint to
    ``args["out_dir"]``; the default runs exllamav3 for the legacy mul1 wire. ``bits`` is ``8 * resident bytes / weights`` over the
    allocated leaves, the head included. The untie delta is in the receipt only, never on the wire.
    """
    if type(verify_payload_hashes) is not bool:
        raise ValueError("verify_payload_hashes must be a boolean")
    if source_sha256 is not None and (not isinstance(source_sha256, dict) or any(
            type(k) is not str or not k or Path(k).name != k or not is_sha256hex(v) for k, v in source_sha256.items())):
        raise ValueError("invalid source_sha256")
    if type(sidecar_compression) is not str or type(compact_leaves) is not bool:
        raise ValueError("PQX requires a sidecar_compression string and a compact_leaves boolean")
    extended_sidecar = sidecar_compression != "none" or compact_leaves
    if strict_only and extended_sidecar:
        raise ValueError(_STRICT_SIDECAR)
    require_sidecar_compression(sidecar_compression)
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    if os.path.lexists(output_dir) or output_dir.parent.is_symlink():
        raise FileExistsError(f"{output_dir} exists or has a symlinked parent")
    if codebook != CODEBOOK or out_scales not in ("auto", "always", "never") or not allocation:
        raise ValueError("compile_checkpoint takes the legacy mul1 codebook, an out_scales mode and a non-empty allocation")
    pool_digests = {leaf: entry["sha256"] for leaf, entry in allocation.items() if "sha256" in entry}
    if not all(is_sha256hex(v) for v in pool_digests.values()):
        raise ValueError("invalid allocation sha256")
    if not verify_payload_hashes and (source_sha256 is not None or pool_digests or ring_replacement is not None):
        raise ValueError("cannot disable verify_payload_hashes when digests are pinned")
    pins = source_sha256 or {}
    leaves, reader, entries = dict(arch_info["expected_leaves"]), PqxReader(pool), {}
    for leaf, entry in allocation.items():
        key = entry["cache_key"] if isinstance(entry["cache_key"], CacheKey) else CacheKey(**entry["cache_key"])
        if key.unit != leaf or leaf not in leaves or "in_f" not in leaves[leaf] or "out_f" not in leaves[leaf]:
            raise ValueError(f"allocation {leaf} names cache unit {key.unit}")
        found = reader.tensor_header(key, size=entry.get("size"))
        if found is None:
            raise FileNotFoundError(key.path)
        entries[leaf] = key, found[1], found[0]["size"]
    versions = {key.encoder_version for key, _, _ in entries.values()}
    if len(versions) != 1 or expected_exl3_version not in (None, *versions):
        raise ValueError(f"PQX pool encoder versions {sorted(versions)} differ from {expected_exl3_version!r}")
    (version,) = versions
    src_headers, src_markers, src_starts, src_sizes = read_checkpoint_headers(source_dir)
    records = _model_records(src_headers)
    cfg = _source_config(source_dir, src_headers, pins)
    block = _pqx_weight_block_size(cfg)
    replaced_packed = _replaced_packed_keys(records, leaves, entries, arch_info.get("packed_source_tensors"))
    excluded_keys, excluded_assets, replaced_ring_keys = set(), set(), set()
    ledgers, expected_tensor_sha256 = {}, {}
    if component_selection is not None:
        cfg, excluded_keys, excluded_assets, ledgers["component_selection"] = _component_exclusions(
            component_selection, records, cfg, source_dir, mtp_model or vision_model)
    if "excluded_source_keys" in arch_info:
        planned = _checked_source_keys(arch_info["excluded_source_keys"], records, "excluded_source_keys")
        if planned != excluded_keys:
            raise ValueError("component_selection must exclude exactly the plan's excluded source keys")
    specs = [ring_replacement] if isinstance(ring_replacement, dict) else ring_replacement or ()
    if not isinstance(specs, (list, tuple)) or ring_replacement is not None and not specs:
        raise ValueError("invalid ring_replacement")
    rings, tables = {}, []
    for spec in specs:
        name, path, start, src, digests, replaced = _read_ring(spec, source_dir, leaves, records)
        if name in rings or replaced & replaced_ring_keys:
            raise ValueError(f"duplicate ring sidecar {name} or overlapping ring replaced_keys")
        if name in pins and pins[name] != spec["sha256"]:
            raise ValueError(f"{name}: sha256 mismatch")
        _drop_source_leaves(leaves, records, replaced, entries, replaced_packed | excluded_keys, head_leaf,
                            keep=spec["leaf"])
        rings[name], replaced_ring_keys = (path, start, src), replaced_ring_keys | replaced
        tables.append((spec, name, replaced))
        expected_tensor_sha256 |= digests
    if unnamed := sorted(n for n in src_headers if specs and is_ring_sidecar(n) and n not in rings):
        raise ValueError(f"source ring sidecars {unnamed} have no ring_replacement")
    rings = rings or {n: (source_dir / n, src_starts[n], h) for n, h in src_headers.items() if is_ring_sidecar(n)}
    sidecar_keys = frozenset(k for _, _, src in rings.values() for k in src["tensors"])
    if len(sidecar_keys) != sum(len(src["tensors"]) for _, _, src in rings.values()):
        raise ValueError("ring sidecars share a tensor")
    _drop_source_leaves(leaves, records, excluded_keys, entries, replaced_packed | sidecar_keys, head_leaf)
    ring_leaves = set()
    for name, (_, _, src) in rings.items():
        owners = {owning_leaf(k, leaves) for k in src["tensors"]}
        if len(owners) != 1 or None in owners:
            raise ValueError(f"ring sidecar {name} must belong to one declared ring leaf")
        (owner,) = owners
        if (owner in entries or owner in ring_leaves or leaves[owner].get("kind") not in ("ple", "mul1_ring")
                or leaves[owner].get("sidecar", SIDECAR) != name):
            raise ValueError(f"ring sidecar {name} violates exclusive ring leaf ownership for {owner}")
        ring_leaves.add(owner)
    ring_leaves |= {spec["leaf"] for spec in specs}
    raw_paired = arch_info.get("paired_source_scales")
    if raw_paired is None:
        paired = {}
    elif not isinstance(raw_paired, dict) or any(type(k) is not str or type(v) is not str for k, v in raw_paired.items()):
        raise ValueError("invalid paired_source_scales")
    else:
        paired = raw_paired
    replaced_scales = set(paired.values())
    if len(replaced_scales) != len(paired) or replaced_scales & (replaced_packed | excluded_keys | replaced_ring_keys):
        raise ValueError("reused paired source scale, or one that is also excluded or replaced")
    if dangling := sorted(paired.keys() - entries.keys()):
        raise ValueError(f"scaled source linears must be allocated: {dangling[:3]}")
    for leaf, s in paired.items():
        weight, o, i = leaf + ".weight", leaves[leaf]["out_f"], leaves[leaf]["in_f"]
        if (owning_leaf(s, leaves) != leaf or s not in (leaf + ".scale", weight + "_scale_inv")
                or not {s, weight} <= records.keys()
                or not _pqx_direct_source_ok(records[weight], records[s], o, i, block=block, require_block=True)):
            raise ValueError(f"invalid paired source scale {s} for {leaf} at weight_block_size {block}")
    hidden = replaced_packed | replaced_ring_keys | excluded_keys | replaced_scales
    pool_expected_keys = {f"{leaf}.{name}" for leaf, (_, header, _) in entries.items() for name in header}
    expected_model = pool_expected_keys.copy()
    for key in sorted(records.keys() - hidden):
        owner = owning_leaf(key, leaves)
        if owner is None and key not in ring_leaves:
            raise ValueError(f"unexplained source tensor {key}")
        if owner not in entries:
            expected_model.add(key)
        elif key != owner + ".weight" and (key != owner + ".bias" or not leaves[owner].get("has_bias")):
            raise ValueError(f"unclaimed source tensor {key} under allocated {owner}")
    for leaf in entries:
        if leaf not in paired and (weight := leaf + ".weight") in records and weight not in replaced_packed:
            if not _pqx_direct_source_ok(records[weight], None, leaves[leaf]["out_f"], leaves[leaf]["in_f"]):
                raise ValueError(f"invalid direct source weight {weight} for {leaf}")
    if ring_leaves:
        for k in sorted(expected_model):
            if any(k == leaf or k.startswith(leaf + ".") for leaf in ring_leaves):
                raise ValueError(f"double ownership: raw tensor {k} coexists with {SIDECAR}")
    _check_surviving_scales(expected_model - pool_expected_keys, records)
    gated = arch_info.get("gated", True)
    rename_map, is_extended_release = _release_renames(entries, allocation, leaves, gated, expected_model, sidecar_keys)
    if verify_payload_hashes:
        needed_source_keys = expected_model - pool_expected_keys
        for name, shard in sorted(src_headers.items()):
            if (ring := is_ring_sidecar(name)) and specs:
                continue
            want = pins.get(name)
            want_keys = shard["tensors"].keys() if ring else shard["tensors"].keys() & needed_source_keys
            if want is not None or want_keys:
                expected_tensor_sha256.update(_shard_digests(source_dir / name, src_sizes[name], src_starts[name],
                                                            shard, want, want_keys))
        for leaf, (key, _, size) in sorted(entries.items()):
            found = reader.entry_digests(key, size=size, sha256=pool_digests.get(leaf))
            if found is None:
                raise FileNotFoundError(key.path)
            expected_tensor_sha256.update({f"{leaf}.{n}": d for n, d in found[1].items()})
    if backend is None:
        backend = _Exllamav3Backend(require_exl3_version(version), {leaf: sz for leaf, (_, _, sz) in entries.items()},
                                    sidecar_keys | hidden, pool_digests)
    params = sum(leaves[leaf]["in_f"] * leaves[leaf]["out_f"] for leaf in entries)
    disk = sum(end - begin for _, header, _ in entries.values() for begin, end in (h["data_offsets"] for h in header.values()))
    bits = 8 * (disk - MUL1_MARKER_BYTES * len(entries)) / params
    separate = bool(arch_info.get("has_separate_lm_head")) or head_leaf in leaves
    head_bits = _whole(entries[head_leaf][0].rate) if head_leaf in entries else 16 if separate else None
    text = cfg["text_config"] if isinstance(cfg.get("text_config"), dict) else {}
    was_tied = cfg.get("tie_word_embeddings") is True or text.get("tie_word_embeddings") is True
    with TemporaryDirectory(dir=output_dir.parent, prefix=f".{output_dir.name}-") as tmp:
        raw, release = Path(tmp, "raw"), Path(tmp, "release")
        raw.mkdir()
        release.mkdir()
        args = dict(in_dir=str(source_dir), out_dir=str(raw), model_stc=True, shard_size=shard_size_mb,
                    final_bits=bits, head_bits=head_bits or 16, codebook=codebook,
                    apply_out_scales={"auto": None, "always": True, "never": False}[out_scales])
        if mtp_model:
            args["mtp_bits"] = mtp_bits
        if excluded_keys:
            args["excluded_keys"] = sorted(excluded_keys)
        if replaced_ring_keys:
            args["replaced_ring_keys"] = sorted(replaced_ring_keys)
        if replaced_scales:
            args["replaced_scale_keys"] = sorted(replaced_scales)
            ledgers["paired_source_scales"] = dict(count=len(replaced_scales),
                                                   bytes=_source_bytes(records, replaced_scales))
        backend.compile(args, pool, {leaf: key for leaf, (key, _, _) in entries.items()},
                        mtp_model=mtp_model, vision_model=vision_model)
        for name in excluded_assets:
            if not any(p.is_file() and not p.is_symlink() for p in (source_dir / name, raw / name)):
                raise ValueError(f"missing excluded asset file {name}")
        headers, markers, starts, _ = read_checkpoint_headers(raw)
        if any(map(is_ring_sidecar, headers)):
            raise RuntimeError(f"PQX compile backend must not emit a ring sidecar ({SIDECAR}) directly")
        got_model = {k for shard in headers.values() for k in shard["tensors"]}
        if got_model & replaced_ring_keys or got_model & sidecar_keys:
            raise RuntimeError(f"double ownership: backend emitted a tensor replaced by {SIDECAR}")
        if got_model != expected_model:
            raise RuntimeError(f"PQX compile emitted a different tensor set: missing {sorted(expected_model - got_model)[:5]}, "
                               f"unexpected {sorted(got_model - expected_model)[:5]}")
        model_files = sorted(headers)
        weight_map = {k: file for file in model_files for k in headers[file]["tensors"]}
        if os.path.lexists(raw / INDEX) and json.loads(_read_regular(raw / INDEX)).get("weight_map") != weight_map:
            raise RuntimeError("PQX compile index differs from the emitted shards")
        if rename_map:
            weight_map = {rename_map.get(k, k): file for k, file in weight_map.items()}
        files, shards = {}, {}
        for name, shard in sorted(headers.items()):
            start = starts[name]
            parts = {rename_map.get(k, k): (h, (str(raw / name), start + h["data_offsets"][0], start + h["data_offsets"][1]))
                     for k, h in shard["tensors"].items()}
            payload, header, length, files[name] = write_aligned_shard(
                release / name, parts, metadata=shard.get("__metadata__"))
            shards[name] = dict(header_len=length, data_size=payload, __metadata__=header.pop("__metadata__"),
                                tensors=header)
        for name, (path, start, src) in sorted(rings.items()):
            parts = {k: (h, (str(path), start + h["data_offsets"][0], start + h["data_offsets"][1]))
                     for k, h in src["tensors"].items()}
            metadata = dict(src.get("__metadata__") or {}) | {"source": ""}
            payload, header, length, files[name] = write_aligned_shard(release / name, parts, metadata=metadata)
            shards[name] = dict(header_len=length, data_size=payload, __metadata__=header.pop("__metadata__"),
                                tensors=header)
        markers |= {k: v for k, v in src_markers.items() if k in sidecar_keys}
        rows = [dict(leaf=spec["leaf"], sidecar=name, source_sha256=spec["sha256"], replaced_keys=sorted(replaced),
                     replaced_bytes=(n := _source_bytes(records, replaced)), sidecar_bytes=files[name]["bytes"],
                     fixed_bytes_delta=files[name]["bytes"] - n) for spec, name, replaced in tables]
        if isinstance(ring_replacement, dict):
            ledgers["ring_replacement"] = {k: v for k, v in rows[0].items() if k != "sidecar"}
        elif rows:
            ledgers["ring_replacements"] = rows
        sizes = {k: h["data_offsets"][1] - h["data_offsets"][0] for shard in shards.values() for k, h in shard["tensors"].items()}
        storage = {leaf: {"stored_tensors": {}} for leaf in leaves}
        for shard in shards.values():
            for k, h in shard["tensors"].items():
                storage[owning_leaf(k, leaves)]["stored_tensors"][k] = dict(
                    shape=h["shape"], n_bytes=sizes[k], dtype=_TORCH_DTYPE.get(h["dtype"], h["dtype"]))
        for leaf, (key, _, _) in entries.items():
            entry, spec, meta = allocation[leaf], leaves[leaf], storage[leaf]
            desc = key.descriptor
            extended = desc.quant_format == EXTENDED_FORMAT
            meta.update(quant_format=EXTENDED_FORMAT if extended else LEGACY_QUANT_METHOD,
                        bits_per_weight=_whole(key.rate), mul1_multiplier=MUL1_MULTIPLIER)
            if extended:
                meta.update(ka=desc.ka, period16_mask=desc.period16_mask, tile_words=desc.tile_words)
            if spec["in_f"] % PAD_TO or spec["out_f"] % PAD_TO:
                meta["logical_shape"] = [spec["in_f"], spec["out_f"]]
            rot = desc.rotation_dict
            if rot != DEFAULT_EXL3_ROTATION:
                meta["rotation"] = rot
            if "compute_hint" in entry:
                meta["compute_hint"] = validate_compute_hint(entry["compute_hint"], strict_values=True)
            elif is_extended_release:
                meta["compute_hint"] = compute_hint_for(_whole(key.rate), leaf)
        summary = dict(quant_method=LEGACY_QUANT_METHOD, version=version, format_version=FORMAT_VERSION, bits=bits,
                       codebook=CODEBOOK, out_scales=out_scales,
                       shard_alignment=dict(header_align_bytes=ALIGN_4K, tensor_ordering="tiered_desc", pad_tensors=False))
        if any("rotation" in meta for meta in storage.values()):
            rot_key = "trellis" if is_extended_release else "exl3"
            summary["rotation_defaults"] = {rot_key: dict(DEFAULT_EXL3_ROTATION), "native": dict(DEFAULT_NATIVE_ROTATION)}
        summary.update(({"head_bits": head_bits} if head_bits is not None else {})
                       | ({"mtp_bits": mtp_bits} if mtp_model and mtp_bits is not None else {}))
        required = sorted(derive_required_must_understand(storage, rotation_defaults=summary.get("rotation_defaults"),
                                                          tensor_keys=sizes, gated=gated, expected_leaves=leaves))
        summary.update(must_understand=required, compat_profile=COMPAT_EXTENDED if required else COMPAT_STRICT)
        cfg = _strip_provenance(cfg)
        if separate:
            scopes = (cfg, cfg["text_config"]) if isinstance(cfg.get("text_config"), dict) else (cfg,)
            for scope in scopes:
                scope["tie_word_embeddings"] = False
                scope.pop("tie_embedding", None)
        cfg["quantization_config"] = summary
        emit_index = set(shards) != {"model.safetensors"}
        index = dict(metadata=dict(total_size=sum(shards[f]["data_size"] for f in model_files)), weight_map=weight_map)
        arch = dict(arch_info, expected_leaves=leaves, index=index if emit_index else None, has_separate_lm_head=separate)
        strict = validate_strict_exllamav3_1_7(cfg, summary | {"tensor_storage": storage}, shards, markers, arch)
        if strict_only and strict:
            raise ValueError(f"strict PQX compile refuses {strict}")
        summary["compat_profile"] = COMPAT_EXTENDED if strict else COMPAT_STRICT
        if not strict and extended_sidecar:
            raise ValueError(_STRICT_SIDECAR)
        qcfg = summary | (compact_leaf_storage(storage) if compact_leaves else {"tensor_storage": storage})
        if validate_strict_exllamav3_1_7(cfg, qcfg, shards, markers, arch) != strict:
            raise RuntimeError("PQX compat classification is not stable")
        files["config.json"] = _publish_bytes(release / "config.json", doc_codec.encoded(cfg) + b"\n")
        sidecar_name = SIDECAR_NAME_BY_COMPRESSION[sidecar_compression]
        sidecar_bytes = (codec if extended_sidecar else doc_codec).encoded(qcfg)
        if sidecar_compression == "none":
            sidecar_bytes += b"\n"
        else:
            sidecar_bytes = compress_pqx_sidecar(sidecar_bytes, sidecar_compression)
        files[sidecar_name] = _publish_bytes(release / sidecar_name, sidecar_bytes)
        if emit_index:
            files[INDEX] = _publish_bytes(release / INDEX, doc_codec.encoded(index) + b"\n")
        for name in sorted(os.listdir(raw)):
            if name not in _REGENERATED and name not in excluded_assets and not name.endswith(_WEIGHT_SUFFIXES):
                files[name] = _publish_copy(raw / name, release / name)
        for name in pins.keys() - src_headers.keys() - _REGENERATED - excluded_assets:
            if files.get(name, {}).get("sha256") != pins[name]:
                raise ValueError(f"{name}: sha256 mismatch or missing asset")
        sums = "".join(f"{files[name]['sha256']}  {name}\n" for name in sorted(files)).encode()
        sums_sha256 = _publish_bytes(release / SUMS, sums)["sha256"] if write_sha256sums else None
        head_keys = [k for k in sizes if k.startswith(head_leaf + ".")]
        if separate != bool(head_keys):
            raise RuntimeError(f"separate head {separate} disagrees with emitted {head_leaf} tensors")
        untied = was_tied and separate
        head_disk = sum(sizes[k] for k in head_keys) if untied else 0
        head_resident = head_disk - (MUL1_MARKER_BYTES if untied and f"{head_leaf}.mul1" in sizes else 0)
        if verify_payload_hashes:
            inv_rename = {v: k for k, v in rename_map.items()}
            for name, shard in sorted(shards.items()):
                actual = _shard_digests(release / name, files[name]["bytes"], 8 + shard["header_len"],
                                        shard, files[name]["sha256"])
                for key, digest in actual.items():
                    if expected_tensor_sha256.get(inv_rename.get(key, key)) != digest:
                        raise ValueError(f"PQX payload sha256 mismatch for {key}")
        _fsync_dir(release)
        if os.path.lexists(output_dir):
            raise FileExistsError(f"{output_dir} appeared during the compile")
        os.rename(release, output_dir)
        _fsync_dir(output_dir.parent)
    return dict(output_dir=str(output_dir), compat_profile=summary["compat_profile"], must_understand=required,
                strict_violations=strict, bits=bits, head_bits=head_bits, version=version, shards=sorted(shards),
                files=files, untie_delta=dict(untied=untied, disk_bytes=head_disk, resident_bytes=head_resident),
                quantizable_params=params, quantizable_disk_bytes=disk,
                quantizable_resident_bytes=disk - MUL1_MARKER_BYTES * len(entries), emitted_tensor_count=len(sizes),
                sha256sums_sha256=sums_sha256, **ledgers)


class _Exllamav3Backend:
    """exllamav3 ``compile_model`` over the source checkpoint, with each allocated unit served from the pool."""

    def __init__(self, version, sizes=None, hidden_keys=frozenset(), pool_digests=None):
        self.version = version
        self.sizes = sizes
        self.hidden_keys = frozenset(hidden_keys)
        self.pool_digests = pool_digests

    def compile(self, args, pool, keys, *, mtp_model, vision_model):
        if mtp_model or vision_model:
            raise ValueError("draft or vision modules require a backend that constructs them. "
                             "The default backend compiles text only and hides excluded keys in the pool collection.")
        import exllamav3
        from exllamav3.conversion import compile as upstream

        config = exllamav3.Config.from_directory(args["in_dir"])
        config.stc = _pool_collection(config.stc, PqxReader(pool), keys, self.sizes, self.hidden_keys, self.pool_digests)
        model = exllamav3.Model.from_config(config)
        # compile_checkpoint writes the config so it can describe .ext.trellis keys.
        with _QCFG_HOOK:
            original, upstream.create_quantization_config_json = upstream.create_quantization_config_json, lambda _: None
            try:
                upstream.compile_model(args, model, config, exllamav3.Tokenizer.from_config(config))
            finally:
                upstream.create_quantization_config_json = original


def _pool_collection(main, reader, keys, sizes=None, hidden_keys=frozenset(), pool_digests=None):
    """Overlay pool tensors on ``main``. Upstream ``get_tensor_sizes`` and ``get_tensors`` enumerate ``main`` only
    (safetensors.py:1160-1171, 1224-1235), so all lookup methods answer replaced units from the pool and hide theirs."""
    from exllamav3.loader.safetensors import VariantSafetensorsCollection, convert_dtype

    hidden = frozenset(hidden_keys)
    pool_digests = pool_digests or {}
    headers, pool_keys = {}, {}
    for unit, key in keys.items():
        found = reader.tensor_header(key, size=None if sizes is None else sizes.get(unit))
        if found is None:
            raise FileNotFoundError(key.path)
        headers[unit] = found[1]
        for name, record in found[1].items():
            begin, end = record["data_offsets"]
            pool_keys[f"{unit}.{name}"] = (unit, name, record["dtype"], record["shape"], end - begin)

    def _is_hidden(key):
        return key in hidden or owning_leaf(key, keys) is not None

    def _load(unit):
        found = reader.read_tensors(keys[unit], size=None if sizes is None else sizes.get(unit),
                                    sha256=pool_digests.get(unit))
        if found is None:
            raise FileNotFoundError(keys[unit].path)
        return found[1]

    class PoolCollection(VariantSafetensorsCollection):
        def _split(self, prefix):
            units = [u for u in keys if u == prefix or u.startswith(prefix + ".")]
            return units, [k for k in self.main.tensor_file_map
                           if (k == prefix or k.startswith(prefix + ".")) and not _is_hidden(k)]

        def has_tensor(self, key):
            if key in pool_keys:
                return True
            return False if _is_hidden(key) else super().has_tensor(key)

        def has_tensor_group(self, key, subkeys):
            if isinstance(key, list):
                return all(self.has_tensor_group(k, subkeys) for k in key)
            for subkey in subkeys:
                alts = (subkey,) if isinstance(subkey, str) else subkey
                if not any(self.has_tensor(f"{key}.{alt}") for alt in alts):
                    return False
            return True

        def get_tensor_size(self, key, optional=False):
            if key in pool_keys:
                return pool_keys[key][4]
            if _is_hidden(key):
                if optional:
                    return 0
                raise ValueError(f"Required tensor {key} was hidden or replaced by the PQX pool")
            return super().get_tensor_size(key, optional)

        def get_tensor_sizes(self, prefix):
            units, names = self._split(prefix)
            return [self.main.get_tensor_size(k) for k in names] + [
                h["data_offsets"][1] - h["data_offsets"][0] for u in units for h in headers[u].values()]

        def get_tensor(self, key, device=None, optional=False, allow_bf16=False, *args, **kwargs):
            if key in pool_keys:
                unit, name, *_ = pool_keys[key]
                tensor = _load(unit)[name]
                return tensor if device is None else tensor.to(device)
            if _is_hidden(key):
                if optional:
                    return None
                raise ValueError(f"Required tensor {key} was hidden or replaced by the PQX pool")
            return super().get_tensor(key, device, optional, allow_bf16, *args, **kwargs)

        def get_tensors(self, prefix, device=None, allow_bf16=False):
            units, names = self._split(prefix)
            out = {k: self.find_stc(k).get_tensor(k, device, allow_bf16=allow_bf16) for k in names}
            for unit in units:
                out |= {f"{unit}.{n}": t if device is None else t.to(device) for n, t in _load(unit).items()}
            return out

        def list_tensors(self, prefix, only_serializable=False):
            clean = prefix.rstrip(".")
            out = {k: v for k, v in super().list_tensors(clean, only_serializable=only_serializable).items()
                   if not _is_hidden(k)}
            for full, (_, _, dtype, shape, n_bytes) in pool_keys.items():
                if full == clean or full.startswith(clean + "."):
                    torch_dtype, _, _ = convert_dtype(dtype)
                    entry = dict(shape=shape, n_bytes=n_bytes, dtype=str(torch_dtype))
                    if not only_serializable:
                        entry["torch_dtype"] = torch_dtype
                    out[full] = entry
            return out

    return PoolCollection(main)


#: Price-row, pool and solve fields that must never reach a published checkpoint.
PROVENANCE_DENIED_KEYS = frozenset({
    "cache_key", "cal_id", "source_id", "exl3_version", "encoder_version", "sigma_reg", "seed", "scale_fit", "b2",
    "b2_seq", "b2_raw", "b2_fold", "b2_z", "theta_sha256", "fit_ids_sha256", "wire_sha256", "assignment_sha256",
    "solve_sha256", "receipt", "receipts", "calibration", "fit_ids", "encoder", "hostname", "host", "pool",
    "proxy_error", "recoverable", "health", "render", "raw_sha256", "encoder_capture_sha256", "encoder_ids_sha256",
    "guard", "guards", "row_collapse_escapes"})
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


def pqx_leaf(key, tensors, pins, params):
    """The ``pqx-1.0`` leaf of one pool entry. Extended legacy leaves become ``rtq1``; both legacy forms carry the
    integer ``mul1_multiplier`` the reader requires."""
    from . import urtq_spec

    if key.quant_format == urtq_spec.QUANT_FORMAT:
        desc = urtq_spec.leaf_descriptor(key.rate, key.scale_dtype)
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


def _write_planes(destination, planes, pins):
    """Write one file from its planes. The bytes on disk are read back: the whole file against the digest of the write, and each plane against its pin."""
    destination.parent.mkdir(exist_ok=True)
    _, header, length, written = write_aligned_shard(
        destination, {k: (dict(dtype=p.dtype, shape=list(p.shape)), (p.path, p.begin, p.end)) for k, p in planes.items()})
    del header["__metadata__"]
    found = _shard_digests(destination, written["bytes"], 8 + length, dict(tensors=header), written["sha256"], pins.keys())
    if bad := sorted(k for k, pin in pins.items() if found[k] != pin):
        raise ValueError(f"{bad[0]}: written span differs from its selected pin")
    return written


def compile_pqx_release(output_dir, leaves, *, config, private, passthrough=None, sidecar_compression="zstd",
                        shard_size_mb=4096, assets=None, asset_sha256=None, tokens=(), sections=None, files=None, authenticate=None, late=(),
                        workers=None):
    """Publish a native ``pqx-1.0`` release: ``quant_method: "pqx"``, ``compat_profile: "pqx-1.0"``.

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
    import torch
    from .urtq_spec import (DESCRIPTOR_FIELDS, PQX_SUMMARY, QUANT_FORMAT, derive_pqx_tokens,
                            summary_codebook, tensor_owner, validate_pqx_1_0)

    output_dir, passthrough, files = Path(output_dir), dict(passthrough or {}), dict(files or {})
    sidecar = SIDECAR_NAME_BY_COMPRESSION[require_sidecar_compression(sidecar_compression)]
    if os.path.lexists(output_dir) or not leaves:
        raise FileExistsError(f"{output_dir} exists or the release has no leaves")
    if not isinstance(private, dict) or not private:
        raise ValueError("the provenance scan needs the run's private identifiers")
    planes, pins = {}, {}
    for leaf, entry in leaves.items():
        fmt = entry.descriptor.get("quant_format")
        if fmt not in DESCRIPTOR_FIELDS or not entry.descriptor.keys() <= DESCRIPTOR_FIELDS[fmt]:
            raise ValueError(f"{leaf}: descriptor field outside the public allowlist")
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
    # Refuse before any write; the scan of the written release below covers every published surface again.
    refuse_provenance({"config": _strip_provenance(config), "descriptors": storage,
                       "tensor names": sorted([*planes, *passthrough, *(k for table in files.values() for k in table)])}, private)
    codecs = {e.descriptor["quant_format"] for e in leaves.values()} & {QUANT_FORMAT, "rtq1", "mul1"}
    planes |= passthrough
    with TemporaryDirectory(dir=output_dir.parent, prefix=f".{output_dir.name}-") as tmp:
        release = Path(tmp, "release")
        release.mkdir()
        planes |= _stage_planes(Path(tmp, "tensors"), {k: t for k, t in planes.items() if not isinstance(t, Plane)})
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

        pins |= dict.fromkeys(late)

        def write(item):
            name, table = item
            want = {k: pins[k] for k in table if k in pins}
            if open_pins := [k for k, pin in want.items() if pin is None]:
                want |= authenticate(open_pins)
            return _write_planes(release / name, table, want)

        jobs = files | {name: {k: planes[k] for k in group} for name, group in zip(names, groups, strict=True)}
        files = dict(zip(jobs, ordered_thread_map(write, jobs.items(), max_workers=workers), strict=True))
        weight_map = {k: name for name, group in zip(names, groups) for k in group}
        shards, markers, _, _ = read_checkpoint_headers(release)
        storage = compact_leaf_storage(storage)
        derived, _ = derive_pqx_tokens(storage, shards, markers)
        summary = dict(PQX_SUMMARY, bits=8 * payload / sum(e.params for e in leaves.values()),
                       codebook=summary_codebook(codecs), must_understand=sorted({*derived, *tokens}))
        cfg = _strip_provenance(config) | {"quantization_config": summary}
        qcfg = summary | storage
        if validate_pqx_1_0(cfg, qcfg, shards, markers) != derived:
            raise RuntimeError("pqx-1.0 must_understand is not stable")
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


def _key_format(key):
    """The PACT format name that a pool key encodes."""
    from .urtq_spec import QUANT_FORMAT, format_urtq_name
    from .pqx_spec import format_exl3_name

    if key.quant_format == QUANT_FORMAT:
        return format_urtq_name(key.rate)
    if key.quant_format == EXTENDED_FORMAT:
        r = key.descriptor.resolved
        return f"EXL3_EXT_KA{r.ka}_M{r.mask:04X}"
    return format_exl3_name(key.rate)


def source_planes(source_dir, headers, starts):
    """``{tensor: Plane}`` of the model shards of a checkpoint, from ``read_checkpoint_headers``."""
    return {k: Plane(h["dtype"], tuple(h["shape"]), str(source_dir / name), *(starts[name] + n for n in h["data_offsets"]))
            for name, shard in headers.items() for k, h in shard["tensors"].items()}


def source_assets(source_dir):
    """The files of a checkpoint that a release copies: no weights, no metadata that the release makes, no folder."""
    return {f.name: f for f in source_dir.iterdir()
            if f.is_file() and not f.is_symlink() and f.name not in _REGENERATED and not f.name.endswith(_WEIGHT_SUFFIXES)}


def compile_pqx_checkpoint(source_dir, pool, allocation, output_dir, *, private, sidecar_compression="zstd",
                           shard_size_mb=4096):
    """Compile a selected PQX allocation over a source checkpoint into a ``pqx-1.0`` release.

    ``allocation`` maps each selected leaf to ``{"format", "cache_key"?, "size"?, "sha256"?}``. A trellis leaf (URTQ1
    or the mul1/RTQ1 comparison control) streams from its winning pool entry, the Stage 1b fold included, and pins each plane
    to the pool's own digests; a native leaf (``BF16``, ``FP8_E4M3``, ``FP8_E4M3_BLOCK``)
    encodes deterministically from the source weight and pins every emitted plane. Every other source tensor
    passes through as a plain owner, and non-weight source files are copied as assets."""
    from safetensors import safe_open
    from .pqx_spec import NATIVE_LEAF_FORMATS
    from .pqx_native_encode import encode_native_pqx_leaf

    source_dir, output_dir = Path(source_dir), Path(output_dir)
    config = json.loads(_read_regular(source_dir / "config.json"))
    headers, _, starts, sizes = read_checkpoint_headers(source_dir)
    source = source_planes(source_dir, headers, starts)

    def pin_source(name):
        return _shard_digests(source_dir / name, sizes[name], starts[name], headers[name], None)

    source_pins = {k: v for pins in ordered_thread_map(pin_source, headers) for k, v in pins.items()}

    def load(key):
        with safe_open(source[key].path, framework="pt") as handle:
            tensor = handle.get_tensor(key).clone()
        if plane_sha256(tensor) != source_pins[key]:
            raise ValueError(f"{key}: native input differs from its source pin")
        return tensor

    reader, leaves, consumed = PqxReader(pool), {}, set()
    with TemporaryDirectory(dir=output_dir.parent, prefix=f".{output_dir.name}-native-") as tmp:
        for i, (leaf, entry) in enumerate(sorted(allocation.items())):
            weight_key, bias_key = f"{leaf}.weight", f"{leaf}.bias"
            if weight_key not in source:
                raise ValueError(f"{leaf}: no source weight")
            shape, bias = source[weight_key].shape, source.get(bias_key)
            params = shape[0] * shape[1]
            consumed |= {weight_key, bias_key}
            fmt = entry["format"]
            if fmt in NATIVE_LEAF_FORMATS:  # P1-7: BF16 is always encoded as bfloat16, whatever the source type.
                if "cache_key" in entry:
                    raise ValueError(f"{leaf}: native leaf {fmt} takes no pool cache_key")
                desc, tensors = encode_native_pqx_leaf(fmt, load(weight_key), bias=load(bias_key) if bias else None)
                leaves[leaf] = PqxLeaf(desc, _stage_planes(Path(tmp, str(i)), tensors), {k: plane_sha256(t) for k, t in tensors.items()}, params)
                continue
            if "cache_key" not in entry:
                raise ValueError(f"{leaf}: {fmt} needs a pool entry or supported native format")
            key = CacheKey(**entry["cache_key"])
            # Bind the selection before any read: its own owner, its own format and the selected file's digest.
            if key.unit != leaf or _key_format(key) != entry["format"] or not is_sha256hex(entry.get("sha256")):
                raise ValueError(f"{leaf}: the pool entry is not the selected {entry['format']} of this leaf, "
                                 "or the selection pins no file digest")
            located = reader.locate_header(key, size=entry.get("size"), shape=list(shape))
            found = reader.entry_digests(key, size=entry.get("size"), sha256=entry["sha256"])
            if located is None or found is None:
                raise FileNotFoundError(key.path)
            where, pin, header = located
            start = pin["size"] - max(h["data_offsets"][1] for h in header.values())
            planes = {k: Plane(h["dtype"], tuple(h["shape"]), os.path.join(where, key.path), *(start + n for n in h["data_offsets"])) for k, h in header.items()}
            pins = dict(found[1])
            if bias:
                planes["bias"], pins["bias"] = bias, source_pins[bias_key]
            leaves[leaf] = pqx_leaf(key, planes, pins, params)
        plain = {k: p for k, p in source.items() if k not in consumed}
        return compile_pqx_release(output_dir, leaves, config=config, private=private, passthrough=plain,
                                   late=plain, authenticate=lambda keys: {k: source_pins[k] for k in keys},
                                   sidecar_compression=sidecar_compression, shard_size_mb=shard_size_mb, assets=source_assets(source_dir))
