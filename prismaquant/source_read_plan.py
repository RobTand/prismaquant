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
from pathlib import Path
from collections.abc import Callable, Iterable, Mapping, Sequence

from .safetensors_header import MAX_HEADER_BYTES as SAFETENSORS_HEADER_MAX_BYTES, safetensors_prefix_length

#: A span is ``(shard path, start, end)`` in absolute file offsets.
Span = tuple[str, int, int]

#: The shortest ``....layers.`` prefix followed by a layer index.
_LAYER_NAME = re.compile(r"^((?:[^.]+\.)*?layers\.)[0-9]+(?:\.|$)")


# Per-expert routed-expert tensor qnames (`...experts.<id>....`). Matches
# both live (`model.layers.N.mlp.experts.7.gate_proj.weight`) and DSv4
# checkpoint (`layers.N.ffn.experts.7.w1.weight`) naming.
_EXPERT_TENSOR_RE = re.compile(r"\.experts\.\d+\.")
# safetensors dtype names for a 1-byte integer plane — what a nibble-packed
# MXFP4 expert weight ships as. Both spellings must be priced the same way
# the decode treats them: `layer_streaming._check_mxfp4_packed_grid` accepts
# int8 *and* uint8 nibble-packs, so sizing only "I8" would leave a U8
# checkpoint undercounted 4x.
_PACKED_BYTE_DTYPES = frozenset({"I8", "U8"})


def declared_expert_dtype_covers(name: str) -> bool:
    """Whether the checkpoint's `expert_dtype` declaration covers `name`.

    **ROUTED experts only — verified against the real checkpoint.** The
    declaration reads like a statement about all of a layer's experts, and
    this predicate used to widen to `mlp.shared_experts.*` on that
    reasoning. The real `deepseek-ai/DeepSeek-V4-Flash` headers say
    otherwise (safetensors metadata, four shards spanning the model):

        layers.N.ffn.experts.{i}.w{1,2,3}.weight   I8        <- nibble-packed
        layers.N.ffn.experts.{i}.w{1,2,3}.scale    F8_E8M0
        layers.N.ffn.shared_experts.w{1,2,3}.weight  F8_E4M3 <- block-FP8
        layers.N.ffn.shared_experts.w{1,2,3}.scale   F8_E8M0

    i.e. the shared expert is ordinary block-FP8, 2304/2304 routed-expert
    weights are I8 and 9/9 shared-expert weights are F8_E4M3. The authors'
    own converter agrees and is the tie-breaker: `inference/convert.py`
    gates the fp4 path on ``"experts" in name and dtype == torch.int8``, so
    an F8_E4M3 shared expert never enters it.

    Widening to shared experts would therefore send a block-FP8 tensor into
    the MXFP4 decode, where `_check_mxfp4_packed_grid` refuses a non-int8
    weight — a hard DSv4 load failure. Keep this routed-only.

    Nothing here inspects a tensor's shape or dtype: the trigger stays the
    config declaration (`declared_fp4_expert_dtype`) and the packed layout
    stays a hard assertion after the fact
    (`layer_streaming._check_mxfp4_packed_grid`). Non-expert tensors
    (attention projections, the router gate, norms) and the shared expert
    keep the block-FP8 dequant path and its `_check_fp8_scale_grid`
    assertion.
    """
    return bool(_EXPERT_TENSOR_RE.search(name))


def declared_fp4_expert_dtype(model_path: str, *,
                              config: dict | None = None) -> bool:
    """True when the checkpoint config *explicitly* declares packed-FP4
    routed experts (DSv4-Flash: top-level `expert_dtype: "fp4"` alongside a
    block-FP8 `quantization_config`; the MXFP4 scale siblings are E8M0).

    This declaration — never a tensor-shape heuristic — is what gates the
    streaming loader's MXFP4 decode (`layer_streaming` step 3b) and what
    the resident-size estimators key on: a nibble-packed I8 expert byte
    dequants to 2 logical elements of the execution dtype.

    ``config`` is the checkpoint's parsed `config.json` when the caller
    already read it, for example off the stage under the Stage B
    preparation's strict reads (PQ #1219); the file is then not opened."""
    try:
        if config is not None:
            cfg = config
        else:
            with open(os.path.join(model_path, "config.json")) as f:
                cfg = json.load(f)
        if not isinstance(cfg, dict):
            return False
        tc = cfg.get("text_config")
        tc = tc if isinstance(tc, dict) else {}
        val = cfg.get("expert_dtype") or tc.get("expert_dtype") or ""
    except Exception:
        # Absent, unreadable, or unexpectedly-shaped config: not declared.
        # Sizing wrongly here silently mis-budgets the streaming cache, so
        # every failure mode resolves to "verbatim" rather than to a guess.
        return False
    return str(val).lower() in {"fp4", "mxfp4", "mx_fp4"}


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


def source_geometry(selected, headers, *, mxfp4=()):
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
            if name in mxfp4:
                shape = [*shape[:-1], shape[-1] * 2]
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
        with open(path, "rb") as handle:
            length = safetensors_header_length(handle, path, size)
            raw_header = handle.read(length)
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
