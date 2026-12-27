"""Compile a PQX pool into a safetensors checkpoint.

``compile_pqx_checkpoint`` and ``compile_pqx_release`` write URTQ1, native FP8, BF16 and mul1_ring embeddings.
They write PQX 1.0 unless a selected URTQ1 leaf requires opt-in PQX 1.1.
``compile_checkpoint`` writes a legacy mul1 release with exllamav3 1.7.4 ``compile_model``. Its ``model_stc=True`` mode has
no dropped-tensor guard, so each emitted tensor is checked here against the source and pool inventory. Each shard has a
4096 B aligned header and tiered tensor order from one ``pq-io-rs`` ``write_concat`` pass. The emitted headers give
``config.json`` and the sidecar. One rename publishes the release after each tensor matches its input SHA-256.
PQX writers copy byte ranges (``Plane``) for tensors that a file already holds.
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

from .pqx_release_compiler import (  # noqa: F401 -- shared leaf module
    INDEX,
    PROVENANCE_DENIED_KEYS,
    Plane,
    PqxLeaf,
    SIDECAR,
    SUMS,
    _BLOCK_FP8,
    _IPV4,
    _OPEN,
    _PACKED_EXPERT,
    _PACKED_FP4,
    _REGENERATED,
    _RING,
    _STRIPPED_CFG_KEYS,
    _TORCH_DTYPE,
    _WEIGHT_SUFFIXES,
    _check_ring_source,
    _check_surviving_scales,
    _checked_source_keys,
    _fsync_dir,
    _model_records,
    _mul1_ring_source_keys,
    _pqx_direct_source_ok,
    _pqx_weight_block_size,
    _private_values,
    _publish_bytes,
    _publish_copy,
    _read_regular,
    _regular_handle,
    _shard_digests,
    _shard_plan,
    _source_bytes,
    _stage_planes,
    _strip_provenance,
    _whole,
    _write_planes,
    build_physical_owner_map,
    compile_pqx_release,
    plane_sha256,
    pqx_leaf,
    read_checkpoint_headers,
    refuse_provenance,
    scan_provenance,
    source_assets,
    source_planes,
    tier_sort_key,
    tiered_tensor_order,
    write_aligned_shard,
)
_STRICT_SIDECAR = "strict PQX compile requires uncompressed tensor_storage sidecar"
_PROTECTED_CONFIG_ROOT = frozenset({"text_config"})
_PROTECTED_CONFIG_LEAF = _STRIPPED_CFG_KEYS | frozenset({
    "architectures", "hidden_size", "model_type", "tie_embedding", "tie_word_embeddings", "vocab_size",
})
_QCFG_HOOK = threading.Lock()
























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
























def _key_format(key, *, allow_v11=False):
    """The PACT format name that a pool key encodes."""
    from .urtq_spec import QUANT_FORMAT, format_urtq_name
    from .pqx_spec import format_exl3_name

    if key.quant_format == QUANT_FORMAT:
        return format_urtq_name(key.rate, allow_v11=allow_v11)
    if key.quant_format == EXTENDED_FORMAT:
        r = key.descriptor.resolved
        return f"EXL3_EXT_KA{r.ka}_M{r.mask:04X}"
    return format_exl3_name(key.rate)


def compile_pqx_checkpoint(source_dir, pool, allocation, output_dir, *, private, sidecar_compression="zstd",
                           shard_size_mb=4096, ring_backend=None, workers=1, allow_v11=False):
    """Compile a selected PQX allocation over a source checkpoint into a PQX release.

    ``allocation`` maps each selected leaf to ``{"format", "cache_key"?, "size"?, "sha256"?}``. A trellis leaf (URTQ1
    or the mul1/RTQ1 comparison control) streams from its winning pool entry, the Stage 1b fold included, and pins each plane
    to the pool's own digests. A native leaf or a ``MUL1_RING_K1`` through ``MUL1_RING_K8`` embedding (optional integer seed)
    encodes deterministically from the source weight and pins every emitted plane. Every other source tensor
    passes through as a plain owner, and non-weight source files are copied as assets."""
    from safetensors import safe_open
    from .mul1_ring_encode import encode_mul1_ring_embedding, is_mul1_ring_format_name, parse_mul1_ring_format_name
    from .pqx_spec import EMBEDDING_LOOKUP_OWNERS, NATIVE_LEAF_FORMATS, pqx_embedding_bytes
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
            if len(shape) != 2:
                raise ValueError(f"{leaf}: expected a 2D weight")
            params = shape[0] * shape[1]
            consumed |= {weight_key, bias_key}
            fmt = entry["format"]
            ring = is_mul1_ring_format_name(fmt)
            if ring or fmt in NATIVE_LEAF_FORMATS:
                if "cache_key" in entry:
                    raise ValueError(f"{leaf}: native leaf {fmt} takes no pool cache_key")
                if ring:
                    if extra := entry.keys() - {"format", "seed"}:
                        raise ValueError(f"{leaf}: unexpected mul1_ring keys {sorted(extra)}")
                    if leaf not in EMBEDDING_LOOKUP_OWNERS or bias is not None:
                        raise ValueError(f"{leaf}: mul1_ring requires an embedding owner without bias")
                    _check_ring_source(config, source)
                    k = parse_mul1_ring_format_name(fmt)
                    desc, tensors = encode_mul1_ring_embedding(
                        load(weight_key), k, seed=entry.get("seed", 0), backend=ring_backend, workers=workers)
                else:
                    desc, tensors = encode_native_pqx_leaf(fmt, load(weight_key), bias=load(bias_key) if bias else None)
                planes = _stage_planes(Path(tmp, str(i)), tensors)
                if ring:
                    price = pqx_embedding_bytes(*shape, mode="trellis", bits=k)
                    if not sum(p.end - p.begin for p in planes.values()) == price.disk_bytes == price.resident_bytes:
                        raise ValueError(f"{leaf}: mul1_ring plane bytes differ from the embedding price")
                leaves[leaf] = PqxLeaf(desc, planes, {s: plane_sha256(t) for s, t in tensors.items()}, params)
                continue
            if "cache_key" not in entry:
                raise ValueError(f"{leaf}: {fmt} needs a pool entry or supported native format")
            key = CacheKey(**entry["cache_key"])
            # Bind the selection before any read: its own owner, its own format and the selected file's digest.
            if key.unit != leaf or _key_format(key, allow_v11=allow_v11) != entry["format"] or not is_sha256hex(entry.get("sha256")):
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
            leaves[leaf] = pqx_leaf(key, planes, pins, params, allow_v11=allow_v11)
        plain = {k: p for k, p in source.items() if k not in consumed}
        return compile_pqx_release(output_dir, leaves, config=config, private=private, passthrough=plain,
                                   late=plain, authenticate=lambda keys: {k: source_pins[k] for k in keys},
                                   sidecar_compression=sidecar_compression, shard_size_mb=shard_size_mb, assets=source_assets(source_dir),
                                   _write_planes_fn=_write_planes, allow_v11=allow_v11)
