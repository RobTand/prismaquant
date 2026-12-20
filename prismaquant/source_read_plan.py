"""What the streaming loader reads from a source checkpoint, enumerated once.

The streamed model reads its source checkpoint in two places:

* ``layer_streaming._materialize`` loads the always-resident head (the
  embedding, the final norm, ``lm_head``, the rotary buffers and any
  profile extras) once, when the context is built.
* ``layer_streaming._read_layer_to_device`` loads one decoder layer each
  time a layer is installed or prefetched.

Both select tensors the same way. They walk the live weight map (checkpoint
names mapped through the profile) and keep every live name under one of a
set of prefixes. That selection is :func:`select_source_tensors`, and the
head's prefix list is :func:`resident_head_prefixes`. The loader calls both
functions to decide what to read, so the read manifests that declare the
loader's reads call them too (PQ #1095). Before this module, the Stage B
executable readset listed its source reads from the parent manifest's
per-layer extents. It never listed the head, and nothing compared the
declaration with the reads. The first strictly staged quantum died on its
first head tensor.

A tensor is read as one span ``[start, end)`` of its shard, in absolute file
offsets. The strict staged reader serves one span from one
staged range that contains it whole (``residency_shard_reader``). A span that
two ranges cover together is not covered, and neither is a span no range
covers. :func:`uncovered_spans` applies that rule.

This module is standard-library only, like ``joint_layer_quanta``, so the
readset builders and the pre-submission coverage check can import it
without torch. The profile-aware composition, which maps checkpoint names
to live names, is ``layer_streaming.streaming_source_plan``.
"""
from __future__ import annotations

import io
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable, Iterable, Mapping, Sequence

from .safetensors_header import MAX_HEADER_BYTES as SAFETENSORS_HEADER_MAX_BYTES, safetensors_prefix_length

#: A span is ``(shard path, start, end)`` in absolute file offsets.
Span = tuple[str, int, int]

#: The shortest ``....layers.`` prefix followed by a layer index.
_LAYER_NAME = re.compile(r"^((?:[^.]+\.)*?layers\.)[0-9]+(?:\.|$)")


_EXPERT_TENSOR_RE = re.compile(r"(?:^|\.)experts\.\d+\.")
_PACKED_BYTE_DTYPES = frozenset({"I8", "U8"})
_E8M0_DTYPES = _PACKED_BYTE_DTYPES | {"F8_E8M0"}
_SCALED_DTYPES = _PACKED_BYTE_DTYPES | {"F8_E4M3", "F8_E5M2"}


def declared_expert_dtype_covers(name: str) -> bool:
    """Only numbered routed experts inherit expert_dtype. Shared experts use the dense grid."""
    return bool(_EXPERT_TENSOR_RE.search(name))


def source_setting(config, field, default=None):
    """Read a source declaration from the model or its text configuration."""
    text = config.get("text_config")
    sections = (config, text) if isinstance(text, dict) else (config,)
    for section in (*sections, *(s.get("quantization_config") for s in sections)):
        if isinstance(section, dict) and section.get(field) is not None:
            return section[field]
    return default


def declared_fp4_expert_dtype(model_path: str, *,
                              config: dict | None = None) -> bool:
    """Check the routed expert declaration. A staged config avoids another file read."""
    try:
        if config is not None:
            cfg = config
        else:
            with open(os.path.join(model_path, "config.json")) as f:
                cfg = json.load(f)
        if not isinstance(cfg, dict):
            return False
        val = source_setting(cfg, "expert_dtype")
    except Exception:
        # Absent, unreadable, or unexpectedly-shaped config: not declared.
        # Sizing wrongly here silently mis-budgets the streaming cache, so
        # every failure mode resolves to "verbatim" rather than to a guess.
        return False
    return str(val).lower() in {"fp4", "mxfp4", "mx_fp4"}


def weight_block_size(cfg: dict, model_path: str) -> tuple[int, int]:
    block = source_setting(cfg, "weight_block_size")
    if not block:
        raise RuntimeError(f"checkpoint at {model_path!r} needs a declared weight_block_size for block FP8")
    if (not isinstance(block, (list, tuple)) or len(block) != 2
            or any(type(n) is not int or n <= 0 for n in block)):
        raise RuntimeError(f"unsupported weight_block_size={block!r} at {model_path!r}, expected two positive ints")
    return tuple(block)


def check_fp8_scale_grid(name, weight_shape, scale_shape, block):
    expected = tuple(-(-n // b) for n, b in zip(weight_shape, block))
    if len(weight_shape) != 2 or tuple(scale_shape) != expected:
        raise ValueError(f"fp8 weight_scale_inv for {name!r} has shape {tuple(scale_shape)}, "
                         f"expected (out_blocks, in_blocks)={expected} for {tuple(weight_shape)} at block {block}. "
                         "Check for a transposed scale grid.")


def source_scale_key(key, inventory):
    """Resolve the physical companion from the index, including across shards."""
    candidates = [key + "_scale_inv"]
    if key.rpartition(".")[2] == "weight":
        candidates.append(key.removesuffix("weight") + "scale")
    matches = [k for k in candidates if k in inventory]
    if len(matches) > 1:
        raise ValueError(f"{key}: ambiguous scale planes {matches}")
    return matches[0] if matches else None


def check_mxfp4_scale_fmt(config):
    fmt = source_setting(config, "scale_fmt")
    if fmt and str(fmt).lower().replace("_", "").replace("-", "") not in ("ue8m0", "e8m0"):
        raise ValueError(f"MXFP4 requires an E8M0 scale plane, got scale_fmt={fmt!r}")


@dataclass(frozen=True, slots=True)
class SourceTensorDescriptor:
    weight_key: str
    weight_dtype: str
    physical_shape: tuple[int, ...]
    logical_shape: tuple[int, ...]
    quantizable: bool
    packing_axis: int | None = None
    nibble_order: str | None = None
    zero_sign_policy: str = "preserve"
    block_shape: tuple[int, int] | None = None
    scale_key: str | None = None
    scale_dtype: str | None = None
    scale_direction: str = "multiply"
    cast_multiply_order: str = "f32_before_cast"


def source_descriptor(key, header, config=None, *, quantizable=True, metadata=None, mxfp4=None):
    """Resolve a source view from safetensors metadata. No payload reads."""
    read = metadata or header.__getitem__
    row = read(key)
    shape, dtype = tuple(row["shape"]), row["dtype"]
    if dtype in ("BF16", "F16", "F32", "F64"):
        if mxfp4 is True:
            raise ValueError(f"{key}: declared MXFP4 requires packed I8/U8, got {dtype}")
        return SourceTensorDescriptor(key, dtype, shape, shape, quantizable)
    scale_key = source_scale_key(key, header)
    if scale_key is None:
        raise ValueError(f"missing checkpoint tensor {key}_scale_inv or sibling .scale for {dtype}")
    return scaled_source_descriptor(key, row, scale_key, read(scale_key), config, quantizable=quantizable, mxfp4=mxfp4)


def scaled_source_descriptor(key, row, scale_key, scale, config, *, quantizable=True, mxfp4=None):
    """Apply the same grid checks to indexed headers and profile-mapped live pairs."""
    shape, dtype = tuple(row["shape"]), row["dtype"]
    grid, encoding = tuple(scale["shape"]), scale["dtype"]
    if any(type(n) is not int or n <= 0 for n in (*shape, *grid)):
        raise ValueError(f"{key}: invalid source dimensions {shape}, {grid}")
    cfg = config or {}
    order = source_setting(cfg, "cast_multiply_order", "f32_before_cast")
    direction = source_setting(cfg, "scale_direction", "multiply")
    if order not in ("f32_before_cast", "bf16_before_multiply") or direction not in ("multiply", "divide"):
        raise ValueError(f"{key}: unsupported source arithmetic {order!r}, {direction!r}")
    if mxfp4 is None:
        # A header-only inventory needs a typed exponent plane. Raw bytes need a declaration.
        mxfp4 = ((config is None and dtype in _PACKED_BYTE_DTYPES and encoding == "F8_E8M0")
                 or (declared_expert_dtype_covers(key) and declared_fp4_expert_dtype("", config=cfg)))
    logical, axis, nibble = shape, None, None
    if mxfp4:
        check_mxfp4_scale_fmt(cfg)
        if (dtype not in _PACKED_BYTE_DTYPES or encoding not in _E8M0_DTYPES
                or len(shape) != 2 or shape[1] % 16 or grid != (shape[0], shape[1] // 16)):
            raise ValueError(f"{key}: declared MXFP4 requires packed I8/U8 and a 1x32 E8M0 grid, "
                             f"got {dtype} {shape} and {encoding} {grid}")
        logical, axis, nibble = (shape[0], shape[1] * 2), -1, "low_first"
        block = (1, 32)
    else:
        block = weight_block_size(cfg, key) if quantizable else (1, 32)
        check_fp8_scale_grid(key, shape, grid, block)
        if dtype not in ("F8_E4M3", "F8_E5M2", "BF16", "F32") or encoding not in (_E8M0_DTYPES | {"F32", "BF16"}):
            raise ValueError(f"{key}: unsupported block FP8 planes {dtype} and {encoding}")
        if not quantizable and (dtype != "F8_E4M3" or encoding != "F8_E8M0" or shape[1] % 32):
            raise ValueError(f"{key}: invalid file-backed table")
    return SourceTensorDescriptor(key, dtype, shape, logical, quantizable, axis, nibble,
                                  zero_sign_policy="normalize" if mxfp4 else "preserve",
                                  block_shape=block, scale_key=scale_key, scale_dtype=encoding,
                                  scale_direction=direction, cast_multiply_order=order)


def bind_source_scales(header, config=None, *, file_backed=frozenset(), scale_suffix=None, mxfp4_keys=None):
    """Pair each scaled source tensor with one scale plane. Refuse missing, reused and orphan scales."""
    suffixes = (".scale", "_scale_inv", *([scale_suffix] if scale_suffix else []))
    scales = {k for k, row in header.items() if k.endswith(suffixes) or row["dtype"] == "F8_E8M0"}
    pairs = {k: source_descriptor(k, header, config, quantizable=k not in file_backed,
                                  mxfp4=None if mxfp4_keys is None else k in mxfp4_keys)
             for k, row in header.items() if k not in scales
             and (row["dtype"] in _SCALED_DTYPES or source_scale_key(k, header))}
    claimed = Counter(d.scale_key for d in pairs.values() if d.scale_key)
    if reused := sorted(k for k, n in claimed.items() if n > 1):
        raise ValueError(f"reused source scales {reused[:3]}")
    if orphans := sorted(scales - claimed.keys()):
        raise ValueError(f"orphan source scales {orphans[:3]}")
    return {k: d for k, d in pairs.items() if d.scale_key}, scales


def resident_head_prefixes(base_prefix: str,
                           extra: Iterable[str] = ()) -> list[str]:
    """The live-name prefixes of the always-resident head.

    ``base_prefix`` is the base model's dotted name in the live module tree
    (``model``, ``model.language_model``, or ``""`` when the root is the
    base model). ``extra`` is the profile's
    ``head_resident_extra_prefixes``. The order is the loader's, and a
    repeated extra is kept once.
    """
    p = f"{base_prefix}." if base_prefix else ""
    prefixes = [f"{p}embed_tokens.", f"{p}norm.", "lm_head.", f"{p}rotary_emb."]
    for prefix in extra:
        if prefix not in prefixes:
            prefixes.append(prefix)
    return prefixes


def base_prefix_of_layers(layers_prefix: str) -> str:
    """The base model's dotted name, from the decoder layers' prefix.

    ``model.language_model.layers.`` gives ``model.language_model``, and a
    root whose layers sit at ``layers.`` gives ``""``. This is the rule the
    streaming context and its audit apply to ``StreamingContext.layers_prefix``.
    """
    if layers_prefix == "layers.":
        return ""
    if not layers_prefix.endswith(".layers."):
        raise ValueError(f"{layers_prefix!r} is not a decoder layers prefix")
    return layers_prefix.removesuffix(".layers.")


def roster_layers_prefix(qnames: Iterable[str]) -> str:
    """The one live decoder layers prefix a unit roster's names share.

    Unit names are live module names (``model.language_model.layers.3.mlp``).
    Names outside the decoder layers are skipped; the layer names must share
    exactly one prefix, or the roster names no single loader layout and this
    refuses.
    """
    prefixes = set()
    for name in qnames:
        match = _LAYER_NAME.match(name)
        if match is not None:
            prefixes.add(match.group(1))
    if len(prefixes) != 1:
        raise ValueError(f"the unit roster names {len(prefixes)} decoder "
                         f"layers prefixes {sorted(prefixes)!r}, not one: refusing")
    return prefixes.pop()


def live_weight_map(raw_weight_map: Mapping[str, str], model_dir: str,
                    to_live: Callable[[str], str | None],
                    ) -> tuple[dict[str, str], dict[str, str]]:
    """``({live name: shard path}, {live name: checkpoint name})``.

    ``raw_weight_map`` is the checkpoint index's ``weight_map``. ``to_live``
    is the profile's ``checkpoint_to_live_name`` at the loader's
    ``multimodal`` setting; a checkpoint name it maps to None is dropped.
    Each live name must have one checkpoint key. Shard paths are
    ``os.path.join(model_dir, shard)``.
    """
    model_to_shard: dict[str, str] = {}
    model_to_ckpt: dict[str, str] = {}
    for ckpt, shard in raw_weight_map.items():
        live = to_live(ckpt)
        if live is None:
            continue
        previous = model_to_ckpt.setdefault(live, ckpt)
        if previous != ckpt:
            first, second = sorted((previous, ckpt))
            raise ValueError(f"checkpoint keys {first!r} and {second!r} map to the same live parameter {live!r}")
        model_to_shard[live] = os.path.join(model_dir, shard)
    return model_to_shard, model_to_ckpt


def separate_scale_planes(shards, names, scales):
    """Remove scale companions from the live roster after row tables take their planes."""
    if scales:
        keys = {key for _, key in scales.values()}
        for name in [n for n, key in names.items() if key in keys]:
            del names[name], shards[name]


def select_source_tensors(model_to_shard: Mapping[str, str],
                          model_to_ckpt: Mapping[str, str],
                          prefixes: Sequence[str],
                          ) -> dict[str, list[tuple[str, str]]]:
    """``{shard path: [(live name, checkpoint name), ...]}`` under ``prefixes``.

    The loader's selection. A live name is selected when it starts with any
    prefix. Shards and names keep the weight map's order, which is the order
    the loader reads them in.
    """
    prefixes = tuple(prefixes)
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for model_name, shard in model_to_shard.items():
        if model_name.startswith(prefixes):
            by_shard.setdefault(shard, []).append(
                (model_name, model_to_ckpt[model_name]))
    return by_shard


def source_geometry(selected, headers, *, mxfp4=(), scale_map=None):
    """Read indexed tensor shapes for the streaming layout bridges."""
    import torch

    geometry = {}
    for shard, pairs in selected.items():
        if shard not in headers:
            headers[shard] = read_safetensors_header(shard)
        header, base, size = headers[shard]
        for name, key in pairs:
            tensor_span(header, base, size, shard, key)
            shape = header[key].get("shape")
            if (not isinstance(shape, list)
                    or any(type(dim) is not int or dim < 0 for dim in shape)):
                raise ValueError(f"{name}: source shape is invalid: {shape!r}")
            if scale_map and name in scale_map:
                path, scale_key = scale_map[name]
                if path not in headers:
                    headers[path] = read_safetensors_header(path)
                scale_row = headers[path][0][scale_key]
                shape = scaled_source_descriptor(
                    key, header[key], scale_key, scale_row, getattr(scale_map, "config", {}),
                    mxfp4=name in mxfp4).logical_shape
            elif name in mxfp4:
                shape = [*shape[:-1], shape[-1] * 2]
            elif scale_map is not None and header[key]["dtype"] in _PACKED_BYTE_DTYPES and key.endswith(".weight"):
                raise ValueError(f"{key}: integer source weight has no scale plane")
            geometry[name] = torch.empty(shape, device="meta", dtype=torch.float32)
    return geometry


def selection_checkpoint_names(selection: Mapping[str, Sequence[tuple[str, str]]]
                               ) -> list[list[str]]:
    """``[[shard file name, checkpoint name], ...]``, sorted: a selection's identity.

    This is what a readset seals for the head, and what the loader compares
    with its own selection before it reads a byte.
    """
    return sorted([os.path.basename(shard), ckpt]
                  for shard, pairs in selection.items() for _live, ckpt in pairs)


def check_sealed_selection(selection: Mapping[str, Sequence[tuple[str, str]]],
                           sealed: Sequence[Sequence[str]], *, what: str) -> None:
    """Refuse when a loader's selection is not the one a manifest sealed.

    ``sealed`` is :func:`selection_checkpoint_names` as the read manifest's
    builder recorded it. The loader calls this before it reads the first
    tensor of ``selection``, so a readset built from another enumeration
    refuses at once, naming both sides, instead of on the first undeclared
    read (PQ #1095).
    """
    selected = selection_checkpoint_names(selection)
    declared = [list(row) for row in sealed]
    if selected != declared:
        raise RuntimeError(
            f"the {what} this loader selects differs from the one the read "
            f"manifest declares: selected {selected}, declared {declared}; "
            "refusing before the first read (PQ #1095)")


def _read_exact(handle, nbytes: int) -> bytes:
    """Read up to ``nbytes`` from buffered or unbuffered binary streams."""
    chunks = bytearray()
    while len(chunks) < nbytes:
        chunk = handle.read(nbytes - len(chunks))
        if not chunk:
            break
        chunks.extend(chunk)
    return bytes(chunks)


def safetensors_header_length(handle, path: str, size: int) -> int:
    """Read a safetensors file's 8-byte length prefix and check it."""
    return safetensors_prefix_length(
        handle.read(8), size, max_bytes=SAFETENSORS_HEADER_MAX_BYTES,
        short_error=f"{path} is too short to be a safetensors file",
        range_error=f"{path} has an invalid safetensors header length")


def read_safetensors_header(path: str, *, source_reads=None, loads=json.loads) -> tuple[dict, int, int]:
    """``(header, payload base, file size)`` of one shard.

    ``source_reads`` reads the header from somewhere other than the shard's
    own path: an object with ``prefix(path, nbytes=, where=)``, the Stage B
    preparation's staged reads (``stage_b_prep_io.StagedPreparationReads``,
    PQ #1092). None opens the file.
    """
    if source_reads is None:
        from .checkpoint_read_scope import bound_checkpoint_for

        owner = bound_checkpoint_for(path)
        if owner is not None:
            return owner.read_header(path, loads=loads)
    size = os.path.getsize(path)
    if source_reads is None:
        with open(path, "rb", buffering=0) as handle:
            length = safetensors_header_length(handle, path, size)
            raw_header = _read_exact(handle, length)
    else:
        raw = source_reads.prefix(path, nbytes=8, where="safetensors header")
        length = safetensors_header_length(io.BytesIO(raw), path, size)
        if len(raw) < 8 + length:
            raise ValueError(f"{path}: the staged header range holds {len(raw)} "
                             f"bytes, not the {8 + length} its length prefix names")
        raw_header = raw[8:8 + length]
    header = loads(raw_header)
    if type(header) is not dict:
        raise ValueError(f"{path}: the safetensors header is not an object")
    return header, 8 + length, size


def tensor_span(header: Mapping, base: int, size: int, path: str,
                name: str) -> Span:
    """One tensor's absolute ``(path, start, end)``, checked against its file."""
    row = header.get(name)
    if not isinstance(row, dict) or "data_offsets" not in row:
        raise ValueError(f"{path} does not hold tensor {name!r}, which the "
                         "checkpoint index places in it")
    begin, end = row["data_offsets"]
    if (type(begin) is not int or type(end) is not int
            or not 0 <= begin <= end <= size - base):
        raise ValueError(f"{path} tensor {name!r} has an invalid span")
    return (path, base + begin, base + end)


def uncovered_spans(entries: Iterable[Mapping], spans: Iterable[Span]) -> list[Span]:
    """The ``spans`` that no single one of ``entries`` covers outright.

    One entry has to cover a span whole. The staged reader serves a span from
    the one staged range that contains it, and the strict tier policy refuses
    a span that straddles two ranges or that no range covers.
    """
    by_path: dict[str, list[tuple[int, int]]] = {}
    for entry in entries:
        by_path.setdefault(os.path.normpath(entry["path"]), []).append(
            (int(entry["offset"]), int(entry["offset"]) + int(entry["bytes"])))
    return [(path, start, end) for path, start, end in spans
            if not any(low <= start and end <= high
                       for low, high in by_path.get(os.path.normpath(path), ()))]


def chain_prefetch_window(order: Sequence[int], position: int,
                          lookahead: int) -> tuple[int, ...]:
    """The layers a walk prefetches after installing ``order[position]``.

    The next ``lookahead`` layers of the walk's own install order, and never
    a layer past its end. A walk that installs 44..40 prefetches nothing
    below 40: the next process to need layer 39 reads it itself, and a read
    here would be a source read its readset does not declare (PQ #1095).
    """
    if type(position) is not int or not 0 <= position < len(order):
        raise ValueError(f"position {position!r} is outside the install order")
    return tuple(order[position + 1:position + 1 + max(0, int(lookahead))])


def chain_opening_window(order: Sequence[int], lookahead: int) -> tuple[int, ...]:
    """The layers a walk asks for before its first install.

    ``install(require_prefetched=True)`` refuses a layer that is neither
    resident nor in flight, so the first layer, and up to ``lookahead`` in
    all, are asked for first, nearest first.
    """
    return tuple(order[:max(1, int(lookahead))])


def read_tensor_header(path: Path) -> dict[str, dict]:
    """Read one safetensors-compatible container header, never its data."""

    header, _base, _size = read_safetensors_header(str(path))
    return {
        name: meta for name, meta in header.items() if name != "__metadata__"
    }


def read_artifact_shard_headers(artifact_dir: str | Path) -> dict[str, dict[str, dict]]:
    """``{shard file name: {tensor name: safetensors metadata}}``. Headers only.

    The shards are the index's ``weight_map`` values, or the one
    ``model.safetensors`` of an unindexed checkpoint, in sorted order. Each
    tensor is attributed to the file whose header names it, so a caller that
    needs to know which file a read opens (source authentication hashes whole
    files, RobTand/prismaquant#1491) reads it here instead of re-deriving the
    index rule.
    """

    root = Path(artifact_dir)
    index = root / "model.safetensors.index.json"
    if index.exists():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    return {shard: read_tensor_header(root / shard) for shard in shards}


def read_artifact_header(artifact_dir: str | Path) -> dict[str, dict]:
    """``{tensor name: safetensors metadata}`` across every shard. Headers only."""

    header: dict[str, dict] = {}
    for shard_header in read_artifact_shard_headers(artifact_dir).values():
        header.update(shard_header)
    return header
