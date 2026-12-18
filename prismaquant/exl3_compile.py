"""Compile an EXL3 pool into a released checkpoint in the EXL3 safetensors superset format 1.0.

exllamav3 1.7.4 ``compile_model`` runs with ``model_stc=True``, which skips its own dropped-tensor guard
(compile.py:139), so every emitted tensor is checked here against the source and pool inventory. The release
rewrites each shard with a 4096 B aligned header and tiered tensor order in one ``pq-io-rs`` ``write_concat``
pass, rebuilds ``config.json`` and the quantization sidecar from the emitted headers, classifies the result
strict or extended and publishes it with one rename. No tensor payload is read except each four-byte ``.mul1``.
"""
import json
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
import threading

from . import io_rs
from .digests import DIRECT_ASCII_INDENT2_STRICT as doc_codec, DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .exl3_pool import CacheKey, Exl3Reader, require_exl3_version
from .exl3_spec import (ALIGN_4K, ALIGN_128, CODEBOOK, COMPAT_EXTENDED, COMPAT_STRICT, DEFAULT_EXL3_ROTATION,
                        DEFAULT_NATIVE_ROTATION, EXTENDED_FORMAT, EXT_TRELLIS_SUFFIX, FORMAT_VERSION,
                        MAX_SAFETENSORS_HEADER_BYTES, MUL1_MARKER_BYTES, MUL1_MULTIPLIER,
                        PAD_TO, QUANT_METHOD, SIDECAR_CONFIG_NAMES, SIDECAR_NAME_BY_COMPRESSION, TORCH_TO_WIRE_DTYPE,
                        compact_leaf_storage, compress_exl3_sidecar, compute_hint_for, derive_required_must_understand,
                        moe_cohort_tokens, owning_leaf, require_sidecar_compression, resolve_moe_expert_role,
                        validate_compute_hint, validate_strict_exllamav3_1_7, validate_trellis_leaf_name)
from .safetensors_header import read_descriptor_header, safetensors_header_spans

SIDECAR, INDEX, SUMS = "ngram_embedding.safetensors", "model.safetensors.index.json", "SHA256SUMS"
_RING = re.compile(r"(.+)\.shard_(\d+)\.trellis")
_PACKED_EXPERT = re.compile(
    r"(.+\.experts)\.(gate_up|gate|up|down)_proj(?:_(?:scale|scale_inv|blocks|amax|outer_scale_denominator))?")
_TORCH_DTYPE = {wire: name for name, wire in TORCH_TO_WIRE_DTYPE.items()}
_REGENERATED = frozenset({"config.json", *SIDECAR_CONFIG_NAMES, INDEX, SUMS})
_STRICT_SIDECAR = "strict EXL3 compile requires uncompressed tensor_storage sidecar"
_STRIPPED_CFG_KEYS = frozenset({"_name_or_path", "original_quantization_config", "quantization_config"})
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".ckpt", ".pth", ".pt")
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

    Only header bytes and the four bytes of each ``.mul1`` are read. ``shard_headers`` has the form
    ``validate_strict_exllamav3_1_7`` takes. Symlinks, other files, gaps in the shard series and keys in two
    shards are refused.
    """
    shards, markers, starts, sizes, owner = {}, {}, {}, {}, {}
    dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        names = sorted(name for name in os.listdir(dir_fd) if name.endswith(".safetensors"))
        model = [name for name in names if name != SIDECAR]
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
                    if key.endswith(".mul1"):
                        begin, end = record["data_offsets"]
                        markers[key] = os.pread(fd, min(end - begin, MUL1_MARKER_BYTES), start + begin)
            finally:
                os.close(fd)
            shards[name] = dict(header_len=start - 8, data_size=size - start, tensors=header)
            if meta is not None:
                shards[name]["__metadata__"] = meta
            starts[name], sizes[name] = start, size
    finally:
        os.close(dir_fd)
    return shards, markers, starts, sizes


def _replaced_packed_keys(src_headers, leaves, entries, explicit=None):
    explicit = explicit or {}
    if not isinstance(explicit, dict):
        raise ValueError("packed_source_tensors must be a mapping")
    src_shapes = {k: r["shape"] for f, s in src_headers.items() if f != SIDECAR for k, r in s["tensors"].items()}
    if unknown := set(explicit) - src_shapes.keys():
        raise ValueError(f"packed_source_tensors names absent keys: {sorted(unknown)[:5]}")
    replaced = set()
    for key, shape in src_shapes.items():
        derived = None
        if (m := _PACKED_EXPERT.fullmatch(key)):
            prefix, kind = m[1], m[2]
            projs = ("gate_proj", "up_proj") if kind == "gate_up" else (f"{kind}_proj",)
            pat = re.compile(rf"{re.escape(prefix)}\.(\d+)\.(?:{'|'.join(projs)})")
            found = [(int(lm[1]), leaf) for leaf in leaves
                     if (lm := pat.fullmatch(leaf)) and "in_f" in leaves[leaf] and "out_f" in leaves[leaf]]
            base_shape = src_shapes.get(f"{prefix}.{kind}_proj", shape)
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


def _read_regular(path):
    with os.fdopen(os.open(path, _OPEN), "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError(f"{path} is not a regular file")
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
    with os.fdopen(os.open(source, _OPEN), "rb") as src:
        info = os.fstat(src.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{source} is not a regular file")
        with open(destination, "xb") as dst:
            digest = io_rs.copy_hash(src.fileno(), dst.fileno(), 0, info.st_size)
            os.fsync(dst.fileno())
    os.chmod(destination, 0o444)
    return dict(sha256=digest, bytes=info.st_size)


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _whole(rate):
    return int(rate) if rate == int(rate) else rate


def _release_renames(entries, allocation, leaves, gated, expected_model, sidecar_keys):
    for leaf in leaves:
        validate_trellis_leaf_name(leaf)
    assignments, leaf_roles = {}, {}
    for leaf, (key, header, _) in entries.items():
        entry, desc = allocation[leaf], key.descriptor
        if header["suh"]["dtype"] != ("BF16" if desc.scale_dtype == "bf16" else "F16"):
            raise ValueError(f"{leaf}: EXL3 scale dtype differs from the cache key")
        if key.quant_format == CODEBOOK and entry.get("quant_format") == QUANT_METHOD:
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
        raise ValueError("EXL3 .ext.trellis rename collides with an existing tensor")
    return rename_map, has_ext_leaf or bool(cohort_tokens)


def compile_checkpoint(source_dir, pool, allocation, output_dir, *, arch_info, shard_size_mb=4096, head_leaf="lm_head",
                       codebook=CODEBOOK, out_scales="auto", mtp_bits=None, strict_only=False,
                       expected_exl3_version=None, mtp_model=False, vision_model=False, write_sha256sums=True,
                       sidecar_compression="none", compact_leaves=False, backend=None):
    """Compile ``allocation`` ``{leaf: {"cache_key", "size"?, "rotation"?, "compute_hint"?, "period16_mask"?,
    "ka"?}}`` from ``pool`` over ``source_dir`` and publish ``output_dir``. Returns the compile receipt.

    ``backend.compile(args, pool, keys, mtp_model=, vision_model=)`` writes the raw checkpoint to
    ``args["out_dir"]``; the default runs exllamav3. ``bits`` is ``8 * resident bytes / weights`` over the
    allocated leaves, the head included. The untie delta is in the receipt only, never on the wire.
    """
    if type(sidecar_compression) is not str or type(compact_leaves) is not bool:
        raise ValueError("EXL3 requires a sidecar_compression string and a compact_leaves boolean")
    extended_sidecar = sidecar_compression != "none" or compact_leaves
    if strict_only and extended_sidecar:
        raise ValueError(_STRICT_SIDECAR)
    require_sidecar_compression(sidecar_compression)
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    if os.path.lexists(output_dir) or output_dir.parent.is_symlink():
        raise FileExistsError(f"{output_dir} exists or has a symlinked parent")
    if codebook != CODEBOOK or out_scales not in ("auto", "always", "never") or not allocation:
        raise ValueError("EXL3 compile takes the mul1 codebook, an out_scales mode and a non-empty allocation")
    leaves, reader, entries = arch_info["expected_leaves"], Exl3Reader(pool), {}
    for leaf, entry in allocation.items():
        key = entry["cache_key"] if isinstance(entry["cache_key"], CacheKey) else CacheKey(**entry["cache_key"])
        if key.unit != leaf or leaf not in leaves or "in_f" not in leaves[leaf] or "out_f" not in leaves[leaf]:
            raise ValueError(f"allocation {leaf} names cache unit {key.unit}")
        found = reader.tensor_header(key, size=entry.get("size"))
        if found is None:
            raise FileNotFoundError(key.path)
        entries[leaf] = key, found[1], found[0]["size"]
    versions = {key.exl3_version for key, _, _ in entries.values()}
    if len(versions) != 1 or expected_exl3_version not in (None, *versions):
        raise ValueError(f"EXL3 pool versions {sorted(versions)} differ from {expected_exl3_version!r}")
    (version,) = versions
    src_headers, src_markers, src_starts, _ = read_checkpoint_headers(source_dir)
    sidecar_src = src_headers.get(SIDECAR)
    sidecar_keys = frozenset(sidecar_src["tensors"]) if sidecar_src is not None else frozenset()
    replaced_packed = _replaced_packed_keys(src_headers, leaves, entries, arch_info.get("packed_source_tensors"))
    expected_model = set()
    for file, shard in src_headers.items():
        is_sidecar = file == SIDECAR
        for key in shard["tensors"]:
            owner = owning_leaf(key, leaves)
            if owner in entries:
                if is_sidecar:
                    raise ValueError(f"{SIDECAR} cannot contain allocated unit {owner}")
                continue
            if not is_sidecar and key in replaced_packed:
                continue
            if owner is None:
                raise ValueError(f"unexplained source tensor {key} in {file}")
            if not is_sidecar:
                expected_model.add(key)
    for leaf, (_, header, _) in entries.items():
        expected_model.update(f"{leaf}.{name}" for name in header)
    gated = arch_info.get("gated", True)
    rename_map, is_extended_release = _release_renames(entries, allocation, leaves, gated, expected_model, sidecar_keys)
    if backend is None:
        backend = _Exllamav3Backend(require_exl3_version(version), {leaf: sz for leaf, (_, _, sz) in entries.items()},
                                    sidecar_keys | replaced_packed)
    params = sum(leaves[leaf]["in_f"] * leaves[leaf]["out_f"] for leaf in entries)
    disk = sum(end - begin for _, header, _ in entries.values() for begin, end in (h["data_offsets"] for h in header.values()))
    bits = 8 * (disk - MUL1_MARKER_BYTES * len(entries)) / params
    separate = bool(arch_info.get("has_separate_lm_head")) or head_leaf in leaves
    head_bits = _whole(entries[head_leaf][0].rate) if head_leaf in entries else 16 if separate else None
    cfg = json.loads(_read_regular(source_dir / "config.json"))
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
        backend.compile(args, pool, {leaf: key for leaf, (key, _, _) in entries.items()},
                        mtp_model=mtp_model, vision_model=vision_model)
        headers, markers, starts, _ = read_checkpoint_headers(raw)
        if SIDECAR in headers:
            raise RuntimeError(f"EXL3 compile backend must not emit {SIDECAR} directly")
        got_model = {k for shard in headers.values() for k in shard["tensors"]}
        if got_model != expected_model:
            raise RuntimeError(f"EXL3 compile emitted a different tensor set: missing {sorted(expected_model - got_model)[:5]}, "
                               f"unexpected {sorted(got_model - expected_model)[:5]}")
        model_files = sorted(headers)
        weight_map = {k: file for file in model_files for k in headers[file]["tensors"]}
        if os.path.lexists(raw / INDEX) and json.loads(_read_regular(raw / INDEX)).get("weight_map") != weight_map:
            raise RuntimeError("EXL3 compile index differs from the emitted shards")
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
        if sidecar_src is not None:
            start = src_starts[SIDECAR]
            parts = {k: (h, (str(source_dir / SIDECAR), start + h["data_offsets"][0], start + h["data_offsets"][1]))
                     for k, h in sidecar_src["tensors"].items()}
            metadata = dict(sidecar_src.get("__metadata__") or {}) | {"source": ""}
            payload, header, length, files[SIDECAR] = write_aligned_shard(release / SIDECAR, parts, metadata=metadata)
            shards[SIDECAR] = dict(header_len=length, data_size=payload, __metadata__=header.pop("__metadata__"),
                                   tensors=header)
            markers |= {k: v for k, v in src_markers.items() if k in sidecar_keys}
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
            meta.update(quant_format=EXTENDED_FORMAT if extended else QUANT_METHOD,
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
        summary = dict(quant_method=QUANT_METHOD, version=version, format_version=FORMAT_VERSION, bits=bits,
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
        arch = dict(arch_info, index=index if emit_index else None, has_separate_lm_head=separate)
        strict = validate_strict_exllamav3_1_7(cfg, summary | {"tensor_storage": storage}, shards, markers, arch)
        if strict_only and strict:
            raise ValueError(f"strict EXL3 compile refuses {strict}")
        summary["compat_profile"] = COMPAT_EXTENDED if strict else COMPAT_STRICT
        if not strict and extended_sidecar:
            raise ValueError(_STRICT_SIDECAR)
        qcfg = summary | (compact_leaf_storage(storage) if compact_leaves else {"tensor_storage": storage})
        if validate_strict_exllamav3_1_7(cfg, qcfg, shards, markers, arch) != strict:
            raise RuntimeError("EXL3 compat classification is not stable")
        files["config.json"] = _publish_bytes(release / "config.json", doc_codec.encoded(cfg) + b"\n")
        sidecar_name = SIDECAR_NAME_BY_COMPRESSION[sidecar_compression]
        sidecar_bytes = (codec if extended_sidecar else doc_codec).encoded(qcfg)
        if sidecar_compression == "none":
            sidecar_bytes += b"\n"
        else:
            sidecar_bytes = compress_exl3_sidecar(sidecar_bytes, sidecar_compression)
        files[sidecar_name] = _publish_bytes(release / sidecar_name, sidecar_bytes)
        if emit_index:
            files[INDEX] = _publish_bytes(release / INDEX, doc_codec.encoded(index) + b"\n")
        for name in sorted(os.listdir(raw)):
            if name not in _REGENERATED and not name.endswith(_WEIGHT_SUFFIXES):
                files[name] = _publish_copy(raw / name, release / name)
        sums = "".join(f"{files[name]['sha256']}  {name}\n" for name in sorted(files)).encode()
        sums_sha256 = _publish_bytes(release / SUMS, sums)["sha256"] if write_sha256sums else None
        head_keys = [k for k in sizes if k.startswith(head_leaf + ".")]
        if separate != bool(head_keys):
            raise RuntimeError(f"separate head {separate} disagrees with emitted {head_leaf} tensors")
        untied = was_tied and separate
        head_disk = sum(sizes[k] for k in head_keys) if untied else 0
        head_resident = head_disk - (MUL1_MARKER_BYTES if untied and f"{head_leaf}.mul1" in sizes else 0)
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
                sha256sums_sha256=sums_sha256)


class _Exllamav3Backend:
    """exllamav3 ``compile_model`` over the source checkpoint, with each allocated unit served from the pool."""

    def __init__(self, version, sizes=None, hidden_keys=frozenset()):
        self.version = version
        self.sizes = sizes
        self.hidden_keys = frozenset(hidden_keys)

    def compile(self, args, pool, keys, *, mtp_model, vision_model):
        from exllamav3 import Config, Model, Tokenizer
        from exllamav3.conversion import compile as upstream

        if mtp_model or vision_model:
            raise ValueError("the default EXL3 compile backend compiles the text model only")
        config = Config.from_directory(args["in_dir"])
        config.stc = _pool_collection(config.stc, Exl3Reader(pool), keys, self.sizes, self.hidden_keys)
        model = Model.from_config(config)
        # compile_checkpoint writes the config so it can describe .ext.trellis keys.
        with _QCFG_HOOK:
            original, upstream.create_quantization_config_json = upstream.create_quantization_config_json, lambda _: None
            try:
                upstream.compile_model(args, model, config, Tokenizer.from_config(config))
            finally:
                upstream.create_quantization_config_json = original


def _pool_collection(main, reader, keys, sizes=None, hidden_keys=frozenset()):
    """Overlay pool tensors on ``main``. Upstream ``get_tensor_sizes`` and ``get_tensors`` enumerate ``main`` only
    (safetensors.py:1160-1171, 1224-1235), so all lookup methods answer replaced units from the pool and hide theirs."""
    from exllamav3.loader.safetensors import VariantSafetensorsCollection, convert_dtype

    hidden = frozenset(hidden_keys)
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
        found = reader.read_tensors(keys[unit], size=None if sizes is None else sizes.get(unit))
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
                raise ValueError(f"Required tensor {key} was hidden or replaced by the EXL3 pool")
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
                raise ValueError(f"Required tensor {key} was hidden or replaced by the EXL3 pool")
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
