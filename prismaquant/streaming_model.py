#!/usr/bin/env python3
"""Shared meta skeleton, source decoding, layer cache and prefetch ownership.

``_build_streaming_context`` constructs the configured model without loading
HF payloads, materializes the declared resident head, and leaves body layers
for the existing source reader. ``StreamingContext`` owns their prefetch and
installation. ``load_resident_source_model`` uses those same owners to deliver
an admitted complete text model. Probe and cost measurement semantics remain
with their callers.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from contextlib import contextmanager, nullcontext
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from typing import Any, Iterator, NamedTuple
from pathlib import Path

import torch
from safetensors import safe_open
from .digests import INSERTION_ASCII_SPACED_LAX, bytes_sha256hex

from . import streaming_skeleton
from .streaming_skeleton import (
    _auto_causal_lm_can_resolve, _config_rebuilt_as, _mask_cuda_queries_during_meta_init,
    _resolve_declared_model_cls, _resolve_text_only_skeleton, _skeleton_config_and_class,
    _streaming_auto_model_options, build_streaming_skeleton, init_empty_weights, load_streaming_auto_config,
)
from .source_read_plan import (
    select_source_tensors, check_sealed_selection, source_geometry,
    _PACKED_BYTE_DTYPES,
    declared_expert_dtype_covers,
    declared_fp4_expert_dtype,
)
from .layer_streaming import (
    _build_fp8_scale_inv_map, _DECODE_CHUNK,
    LayerCache,
    _build_concat_merger,
    _model_tensor_dtypes,
    _source_tensor_dtypes,
    _source_json,
    _source_safe_open,
    _source_profile,
    _build_expert_packer,
    _build_install_resolver,
    _build_weight_map,
    _fast_install,
    _get_layer_list,
    _get_rotary,
    _head_prefixes,
    construction_multimodal,
    _materialize,
    _read_layer_to_device,
    _resolve_base_prefix,
    _unload,
)
from .io_spans import mem_available_bytes
from .source_prefetch import read_ahead_layer_files


def read_ahead_source_files(weight_shard, layers_prefix, layers, seen):
    """Page-cache read-ahead of the next layers' source files on the IO engine's pool (#3424)."""
    from .io_engine import ENGINE
    read_ahead_layer_files(weight_shard, layers_prefix, layers, seen, ENGINE.submit)
from .tied_embeddings import resolve_tied_output_embedding
from .streaming_initialization import (
    DIRECT_ASCII_STRICT as DIRECT_ASCII_STRICT,
    _SELECTED_INITIALIZATION_SCHEMA,
    _STREAMING_INITIALIZATION_SCHEMA,
    _initialization_digest,
    validate_streaming_initialization_contract,
    validate_streaming_prefix_initialization_contract,
    validate_streaming_selected_initialization_witness,
)


def merge_selected_initialization_witnesses(witnesses):
    """The full source-forward contract of disjoint selected witnesses (PQ #1885).

    A capture chain runs each layer range in its own process, and each
    process attests the head and the layers it installed. Together they
    attest what one complete traversal does: every witness must name one
    loader, model and source map, carry byte-identical head records, and the
    observed layers must tile every source layer exactly once. The result is
    what :meth:`_StreamingInitializationAudit.complete` returns for the union
    of their records.
    """
    witnesses = [validate_streaming_selected_initialization_witness(value)
                 for value in witnesses]
    if not witnesses:
        raise ValueError("a merged initialization contract needs at least one witness")
    shared = ("transformers_version", "model_class", "dtype", "layers_prefix",
              "total_model_layers", "head_state_names", "source_map_sha256")
    first = witnesses[0]
    heads = first["head_state_names"]
    state, seen = {}, []
    for witness in witnesses:
        differs = [key for key in shared if witness[key] != first[key]]
        if differs:
            raise ValueError(f"selected witnesses disagree about {differs}")
        if any(witness["state"][name] != first["state"][name] for name in heads):
            raise ValueError("selected witnesses disagree about a head record")
        seen.extend(witness["observed_layers"])
        state.update(witness["state"])
    if sorted(seen) != list(range(first["total_model_layers"])):
        raise ValueError("selected witnesses do not observe every source layer exactly once")
    return validate_streaming_initialization_contract({
        "schema": _STREAMING_INITIALIZATION_SCHEMA,
        "scope": "streamed_text_source_forward", "status": "completed",
        "transformers_version": first["transformers_version"],
        "model_class": first["model_class"], "dtype": first["dtype"],
        "layers_prefix": first["layers_prefix"],
        "num_layers": first["total_model_layers"],
        "persistent_tensors": sum(r["kind"] == "checkpoint" for r in state.values()),
        "derived_buffers": sum(r["kind"] == "derived_buffer" for r in state.values()),
        "state_sha256": _initialization_digest(state),
        "source_map_sha256": first["source_map_sha256"],
    })



def _require_source_slots(expected, delivered) -> None:
    missing = expected.keys() - delivered.keys()
    if missing:
        raise RuntimeError(f"streaming initialization omitted source slots: {sorted(missing)[:8]}")


class _StreamingInitializationAudit:
    """Observe the shared loader's actual installed state before consumption.

    This does not initialize tensors, replace the loader, or claim an HF
    checkpoint-load stamp. It requires every persistent source-forward slot
    to be delivered by the existing loader, every derived buffer to be real
    and finite, and every decoder layer to be observed before completion.
    Vision and MTP are outside this text-forward witness; the capture's source
    identity still seals the complete checkpoint including those regions.
    """

    def __init__(self, context):
        self.context = context
        self.records = {}
        self.layers_seen = set()
        base_prefix = context.layers_prefix.removesuffix(".layers.")
        if context.layers_prefix == "layers.":
            base_prefix = ""
        heads = _head_prefixes(context.model, base_prefix)
        self._observe(heads, delivered=None)
        self.head_state_names = sorted(self.records)

    def _observe(self, prefixes, *, delivered):
        model = self.context.model
        for name, tensor in [*model.named_parameters(remove_duplicate=False),
                             *model.named_buffers(remove_duplicate=False)]:
            if not any(name.startswith(prefix) for prefix in prefixes):
                continue
            owner_name, _, attr = name.rpartition(".")
            owner = model.get_submodule(owner_name) if owner_name else model
            derived = attr in getattr(owner, "_non_persistent_buffers_set", ())
            if tensor.is_meta:
                raise RuntimeError(f"streaming initialization left {name} on meta")
            if not derived:
                if delivered is not None and name not in delivered:
                    raise RuntimeError(f"streaming initialization did not load source slot {name}")
                if delivered is None and name not in self.context.weight_ckpt:
                    # Tied heads are a real alias established by the shared
                    # loader, not an invented missing-checkpoint fallback.
                    embedding = model.get_input_embeddings().weight
                    head = model.get_output_embeddings().weight
                    if tensor is not head or head is not embedding:
                        raise RuntimeError(f"streaming initialization has no source for {name}")
            record = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                      "kind": "derived_buffer" if derived else "checkpoint"}
            if derived:
                if not torch.isfinite(tensor).all():
                    raise RuntimeError(f"streaming initialization has nonfinite buffer {name}")
                raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                record["sha256"] = bytes_sha256hex(raw)
            previous = self.records.get(name)
            if previous is not None and previous != record:
                raise RuntimeError(f"streaming initialization state changed for {name}")
            self.records[name] = record

    def observe_layer(self, layer, delivered):
        if layer in self.layers_seen:
            return
        _require_source_slots(self.context.install_resolvers[layer], delivered)
        self._observe([f"{self.context.layers_prefix}{layer}."], delivered=delivered)
        self.layers_seen.add(layer)

    def complete(self):
        import transformers
        if self.layers_seen != set(range(self.context.num_layers)):
            raise RuntimeError("streaming initialization has not observed every source layer")
        if not self.records:
            raise RuntimeError("streaming initialization observed no source state")
        mapping = {name: {"tensor": key, "file": os.path.basename(self.context.weight_shard[name])}
                   for name, key in self.context.weight_ckpt.items()}
        model_class = type(self.context.model)
        return validate_streaming_initialization_contract({
            "schema": _STREAMING_INITIALIZATION_SCHEMA,
            "scope": "streamed_text_source_forward", "status": "completed",
            "transformers_version": transformers.__version__,
            "model_class": f"{model_class.__module__}.{model_class.__qualname__}",
            "dtype": str(self.context.dtype), "layers_prefix": self.context.layers_prefix,
            "num_layers": self.context.num_layers,
            "persistent_tensors": sum(r["kind"] == "checkpoint" for r in self.records.values()),
            "derived_buffers": sum(r["kind"] == "derived_buffer" for r in self.records.values()),
            "state_sha256": _initialization_digest(self.records),
            "source_map_sha256": _initialization_digest(mapping),
        })

    def complete_selected(self, layers):
        """The witness of a traversal that installed exactly ``layers``."""
        import transformers
        layers = sorted(set(layers))
        if (not layers or any(type(layer) is not int for layer in layers) or
                self.layers_seen != set(layers)):
            raise RuntimeError("streaming selection has not observed exactly its layers")
        mapping = {name: {"tensor": key, "file": os.path.basename(self.context.weight_shard[name])}
                   for name, key in self.context.weight_ckpt.items()}
        model_class = type(self.context.model)
        state = json.loads(INSERTION_ASCII_SPACED_LAX.text(self.records))
        return validate_streaming_selected_initialization_witness({
            "schema": _SELECTED_INITIALIZATION_SCHEMA,
            "scope": "streamed_text_source_selected", "status": "completed",
            "transformers_version": transformers.__version__,
            "model_class": f"{model_class.__module__}.{model_class.__qualname__}",
            "dtype": str(self.context.dtype), "layers_prefix": self.context.layers_prefix,
            "total_model_layers": self.context.num_layers,
            "observed_layers": layers, "head_state_names": self.head_state_names,
            "state": state,
            "persistent_tensors": sum(r["kind"] == "checkpoint" for r in state.values()),
            "derived_buffers": sum(r["kind"] == "derived_buffer" for r in state.values()),
            "state_sha256": _initialization_digest(state),
            "source_map_sha256": _initialization_digest(mapping),
        })

    def complete_prefix(self, last_layer):
        import transformers
        if (type(last_layer) is not int or last_layer < 0 or
                last_layer >= self.context.num_layers - 1 or
                self.layers_seen != set(range(last_layer + 1))):
            raise RuntimeError("streaming prefix has not observed exactly its contiguous source layers")
        mapping = {name: {"tensor": key, "file": os.path.basename(self.context.weight_shard[name])}
                   for name, key in self.context.weight_ckpt.items()}
        model_class = type(self.context.model)
        state = json.loads(INSERTION_ASCII_SPACED_LAX.text(self.records))
        return validate_streaming_prefix_initialization_contract({
            "schema": "prismaquant.streaming_prefix_initialization.v1",
            "scope": "streamed_text_source_prefix", "status": "completed",
            "transformers_version": transformers.__version__,
            "model_class": f"{model_class.__module__}.{model_class.__qualname__}",
            "dtype": str(self.context.dtype), "layers_prefix": self.context.layers_prefix,
            "total_model_layers": self.context.num_layers,
            "observed_layers": sorted(self.layers_seen), "head_state_names": self.head_state_names,
            "state": state,
            "persistent_tensors": sum(r["kind"] == "checkpoint" for r in state.values()),
            "derived_buffers": sum(r["kind"] == "derived_buffer" for r in state.values()),
            "state_sha256": _initialization_digest(state),
            "source_map_sha256": _initialization_digest(mapping),
        })


def _bypass_hf_fp8_module_rewrite(model_path: str, *, source_authentication=None) -> bool:
    """True when HF's FP8 pre-load module rewrite must be skipped here.

    Two independent conditions, and they belong in different places:

      - the **checkpoint** is native FP8 with block scales — a per-checkpoint
        fact, read from `quantization_config` right here;
      - the **architecture**'s expert container breaks under that rewrite — a
        static architecture property, so it is declared in the model profile
        (`staging.bypass_hf_fp8_module_rewrite`) rather than pattern-matched
        on the model name. MiniMax-M2/M2.7 exposes 256 experts as a
        `ModuleList`; transformers 5.x replaces it with `FP8Experts` and then
        tries to set `experts.0.w1`, which that container does not support.

    The streaming path never needs the rewrite anyway: `_read_layer_to_device`
    reads the source fp8 bytes and applies `.weight_scale_inv` inline.
    """
    try:
        cfg = _source_json(os.path.join(model_path, "config.json"), source_authentication)
    except Exception:
        if source_authentication is not None:
            raise
        return False
    qc = cfg.get("quantization_config") or {}
    if qc.get("quant_method") != "fp8" or "weight_block_size" not in qc:
        return False
    from .model_profiles import DeadVendoredOverrideError, profile_from_config

    try:
        return bool(profile_from_config(cfg).bypass_hf_fp8_module_rewrite())
    except DeadVendoredOverrideError:
        # #202 listed this as a possible legitimate swallow because it returns
        # a bool. It is not one. Control only reaches here for a native-FP8
        # block-scaled checkpoint, and the docstring above states the bypass is
        # "a static architecture property" the profile declares. Answering
        # False on a dead override lets transformers run the FP8 module
        # rewrite on exactly the architecture whose profile would have
        # forbidden it -- the MiniMax-M2 `experts.0.w1` case named above.
        raise
    except Exception:
        return False


def _init_rotary_inplace(base_model: torch.nn.Module, device: torch.device,
                         dtype: torch.dtype) -> None:
    """Populate deterministic rotary buffers on a meta-built skeleton.

    Most architectures expose one set of rotary parameters keyed by
    `inv_freq` / `original_inv_freq` — handled by the default branch.
    Architectures with multi-layer-type rotaries (DSv4, Gemma3) override
    via `ModelProfile.init_rotaries(...)` to register `<name>_inv_freq`
    buffers per layer-type (refactor #32).
    """
    rotary = _get_rotary(base_model)
    if rotary is None:
        return
    cfg = getattr(rotary, "config", None)
    if cfg is None:
        return
    try:
        rope_init_fn = rotary.compute_default_rope_parameters
    except AttributeError:
        return

    # Profile-driven dispatch first. If the profile fully handled rotary
    # init (DSv4 multi-layer-type pattern), exit. Otherwise fall through.
    from .model_profiles import DeadVendoredOverrideError, profile_from_model
    try:
        if profile_from_model(base_model).init_rotaries(
                rotary, cfg, device, dtype, base_model=base_model):
            return
    except DeadVendoredOverrideError:
        # Falling through is right when profile dispatch breaks -- that is a
        # profile bug and the single-rope default is a real answer. It is not
        # right for a dead override: the multi-layer-type architectures that
        # override `init_rotaries` (DSv4, Gemma3) would silently get the
        # single-rope path instead, so their per-layer-type rotary buffers are
        # never registered and every downstream number is computed against the
        # wrong positions (#202).
        raise
    except Exception:
        # Defensive: fall through to default if profile dispatch breaks.
        pass

    if hasattr(rotary, "reset_rope_cache"):
        rotary.reset_rope_cache(device)
        return

    # Single-rope path (the common case for Qwen / MiniMax / DSv3).
    inv_freq, attention_scaling = rope_init_fn(cfg, device=device)
    rotary.register_buffer("inv_freq", inv_freq.to(
        dtype=torch.float32, device=device), persistent=False)
    if hasattr(rotary, "original_inv_freq"):
        rotary.register_buffer(
            "original_inv_freq",
            inv_freq.to(dtype=torch.float32, device=device).clone(),
            persistent=False,
        )
    rotary.attention_scaling = attention_scaling


def _safetensors_cache_dtype_bytes(dtype_name: str,
                                   target_dtype: torch.dtype,
                                   *, fp4_packed: bool = False) -> int:
    """Bytes a safetensors tensor will occupy in the layer cache,
    per *on-disk* element (safetensors counts packed bytes as elements)."""
    dtype_name = str(dtype_name).upper()
    # Floating checkpoint tensors are cast to the requested execution
    # dtype by `_read_layer_to_device` before caching. Native FP8 source
    # weights therefore cache as bf16/fp16/fp32 after block dequant.
    if dtype_name.startswith("F") or dtype_name == "BF16":
        return torch.empty((), dtype=target_dtype).element_size()
    if fp4_packed and dtype_name in _PACKED_BYTE_DTYPES:
        # Declared MXFP4 nibble-pack (DSv4-Flash routed experts): one
        # packed I8/U8 byte dequants to TWO logical elements of the
        # execution dtype (4 bytes/disk-byte at bf16). Sizing it as the
        # verbatim 1 byte undercounts the resident tensor 4x, so
        # prepare_for_load() under-evicts and prefetch refuses layers
        # that would actually fit.
        return 2 * torch.empty((), dtype=target_dtype).element_size()
    return {
        "BOOL": 1,
        "U8": 1, "I8": 1,
        "U16": 2, "I16": 2,
        "U32": 4, "I32": 4,
        "U64": 8, "I64": 8,
    }.get(dtype_name, 1)


def _estimate_layer_cache_bytes(
    *,
    weight_shard: dict[str, str],
    weight_ckpt: dict[str, str],
    layers_prefix: str,
    num_layers: int,
    target_dtype: torch.dtype,
    fp4_experts: bool = False,
    tensor_dtypes: dict[str, torch.dtype] | None = None,
    source_authentication=None,
) -> tuple[int, list[int]]:
    """Estimate dequanted cache bytes per decoder layer without loading data.

    `fp4_experts` is the checkpoint's explicit packed-FP4 expert
    declaration (`declared_fp4_expert_dtype`): expert I8/U8 tensors —
    routed and shared alike, see `declared_expert_dtype_covers` — then
    price as MXFP4 nibble-packs (2 logical elements/byte at the execution
    dtype) instead of verbatim int8."""
    pat = re.compile(rf"^{re.escape(layers_prefix)}(?P<idx>\d+)\.")
    by_shard: dict[str, list[tuple[int, str, bool, torch.dtype]]] = {}
    for model_name, shard in weight_shard.items():
        m = pat.match(model_name)
        if m is None:
            continue
        idx = int(m.group("idx"))
        if idx < 0 or idx >= num_layers:
            continue
        by_shard.setdefault(shard, []).append((
            idx, weight_ckpt[model_name],
            bool(fp4_experts and declared_expert_dtype_covers(model_name)),
            (tensor_dtypes or {}).get(model_name, target_dtype),
        ))

    sizes = [0 for _ in range(num_layers)]
    try:
        for shard, pairs in by_shard.items():
            if getattr(source_authentication, 'is_qualified_original_material', False):
                context = _source_safe_open(shard, framework="pt", source_authentication=source_authentication)
            else:
                context = (safe_open(shard, framework="pt") if source_authentication is None else
                           source_authentication.safe_open(safe_open, shard, framework="pt"))
            with context as f:
                for idx, ckpt_name, fp4_packed, load_dtype in pairs:
                    sl = f.get_slice(ckpt_name)
                    n = 1
                    for dim in sl.get_shape():
                        n *= int(dim)
                    sizes[idx] += n * _safetensors_cache_dtype_bytes(
                        sl.get_dtype(), load_dtype,
                        fp4_packed=fp4_packed)
    except Exception:
        if source_authentication is not None:
            raise
        return 0, sizes
    nonzero = [s for s in sizes if s > 0]
    return (max(nonzero) if nonzero else 0), sizes


class _LayerWindow:
    """The installed layers and the largest decode. Only the second layer is optional."""

    def __init__(self, sizes, cpu, device):
        self.sizes, self.cpu, self.device = sizes, cpu, device

    def __iter__(self):
        return iter((sum(self.sizes) + self.device, self.cpu))

    @property
    def prefetch(self):
        return len(self.sizes) == 2

    def admit(self, check, probe, reserve):
        # A failed guard check is permanent. Only probe the optional second layer.
        if self.prefetch and not reserve(probe()):
            self.sizes.pop()
        try:
            reserve(check)
        except RuntimeError as error:
            if self.prefetch:
                raise
            raise RuntimeError(f"single-layer admission failed: {error}") from error
        device, host = self
        print(f"[streaming] admitted_layers={len(self.sizes)} prefetch={self.prefetch} "
              f"window_device_bytes={device} window_host_bytes={host}", flush=True)


class _ResidentSourceDemand(NamedTuple):
    final_bytes: dict[str, int]
    cpu_transient_bytes: int
    device_transient_bytes: int
    tensor_dtypes: dict[str, torch.dtype]
    window_cpu_bytes: dict[str, int] | None = None
    window_device_bytes: dict[str, int] | None = None
    expert_reads: dict | None = None

    def _window_transients(self, windows):
        if windows is None or not self.window_cpu_bytes or not self.window_device_bytes:
            return self.cpu_transient_bytes, self.device_transient_bytes
        selected = tuple(windows)
        if not selected:
            return 0, 0
        return (
            max(self.window_cpu_bytes[w] for w in selected),
            max(self.window_device_bytes[w] for w in selected),
        )

    def admit(self, resource_check, device, remaining, label, *, windows=None, prefetch=()):
        from .memory_management import reserve_allocation

        cpu_transient, device_transient = self._window_transients(windows)
        if prefetch:
            ahead_cpu, ahead_device = self._window_transients(prefetch)
            cpu_transient += ahead_cpu
            device_transient += ahead_device
        if device.type == "cpu":
            return reserve_allocation(resource_check, label,
                                      cpu_bytes=remaining + device_transient)
        return reserve_allocation(resource_check, label,
                                  cpu_bytes=cpu_transient,
                                  device_bytes=remaining + device_transient)

    def admit_payload(self, resource_check, device, num_layers, label, resource_probe=None):
        """Admit all layers for resident loading. A streamed walk can omit the second layer."""
        if not num_layers:
            self.admit(resource_check, device, self.final_bytes["head"], label, windows=("head",))
            return _LayerWindow([], 0, 0) if resource_probe is not None else None
        layers = tuple(str(index) for index in range(num_layers))
        head_cpu, head_dev = self._window_transients(("head",))
        layer_cpu, layer_dev = self._window_transients(layers)
        head_total = self.final_bytes["head"]
        sizes = sorted((self.final_bytes[layer] for layer in layers), reverse=True)
        required = sum(sizes) if resource_probe is None else sizes[0]
        if head_cpu > layer_cpu or head_dev > required + layer_dev:
            self.admit(resource_check, device, head_total, label, windows=("head",))
        if resource_probe is None:
            self.admit(resource_check, device, head_total + required, label, windows=layers)
            return
        window = _LayerWindow(sizes[:2], layer_cpu, layer_dev)
        window.admit(resource_check, resource_probe, lambda check: self.admit(
            check, device, head_total + sum(window.sizes), label, windows=layers))
        return window


def _resident_source_demand(model, *, dtype, heads, layers_prefix, num_layers,
                            weight_shard, weight_ckpt, fp8_scale_inv_map,
                            pack_experts, merge_concat, resource_probe=None, device=None):
    """Bound final state and one serialized head/layer source window.

    R is its raw payload, S its scale payload, and X its logical bytes at
    the wider of BF16 and installed precision. The existing gather/decode
    owners can hold raw/stack copies, BF16 code/product/tail-scale planes,
    and a packed/concat/compaction or final-cast destination. Charge
    2R+2X+2S to host staging and 2R+5X+2S to device transients. These are
    conservative allocation bounds, not a measured peak. FP8 tail repeats
    are capped by logical axes. Overlapping repeated planes use below 4X;
    scale conversion and other decoded values keep that stage within 5X.
    """
    from .source_read_plan import read_safetensors_header, tensor_span

    windows = {"head": tuple(heads), **{
        str(index): (f"{layers_prefix}{index}.",) for index in range(num_layers)}}
    final = dict.fromkeys(windows, 0)
    expanded = dict.fromkeys(windows, 0)
    plan = _model_tensor_dtypes(model, dtype)
    live_shapes = {}
    seen_heads = set()
    for name, value in [*model.named_parameters(remove_duplicate=False),
                        *model.named_buffers(remove_duplicate=False)]:
        policy = plan.get(name, dtype) if value.is_floating_point() else value.dtype
        plan[name] = policy
        live_shapes[name] = tuple(value.shape)
        for window, prefixes in windows.items():
            if any(name.startswith(prefix) for prefix in prefixes):
                if window == "head":
                    if id(value) in seen_heads:
                        break
                    seen_heads.add(id(value))
                width = torch.empty((), dtype=policy).element_size()
                final[window] += value.numel() * width
                expanded[window] += value.numel() * (
                    max(2, width) if value.is_floating_point() else width)
                break

    headers = {}

    def payload_bytes(pairs):
        total = 0
        for shard, key in set(pairs):
            if shard not in headers:
                headers[shard] = read_safetensors_header(shard)
            header, base, size = headers[shard]
            _, begin, end = tensor_span(header, base, size, shard, key)
            total += end - begin
        return total

    def transients(raw, width, scale):
        host = 2 * (raw + width + scale)
        return host, host + 3 * width

    expert_reads = {}
    fits = resource_probe() if resource_probe and pack_experts else None
    cpu_peak = device_peak = 0
    window_cpu = {}
    window_device = {}
    for window, prefixes in windows.items():
        selected = select_source_tensors(weight_shard, weight_ckpt, prefixes)
        weights = [(shard, key) for shard, pairs in selected.items()
                   for _, key in pairs]
        scales = [fp8_scale_inv_map[name] for pairs in selected.values()
                  for name, _ in pairs if name in fp8_scale_inv_map]
        raw, scale = payload_bytes(weights), payload_bytes(scales)
        geometry = source_geometry(selected, headers)
        win_cpu, win_dev = transients(raw, expanded[window], scale)
        destinations = {}
        if window != "head":
            if pack_experts is not None:
                if fits:
                    pack_experts(geometry, destinations=destinations)
                else:
                    pack_experts(geometry)
            if merge_concat is not None:
                merge_concat(geometry)
        for name, tensor in geometry.items():
            expected = live_shapes.get(name)
            if tuple(tensor.shape) != expected:
                raise ValueError(
                    f"{name}: source shape {tuple(tensor.shape)} != configured shape {expected}")
        if destinations:
            def admits(cpu, dev):
                demand = _ResidentSourceDemand(final, cpu, dev, plan)
                return demand.admit(fits, device, final["head"] + final[window], "source expert window")

            if not admits(win_cpu, win_dev):
                # The native forward needs every source expert. Only the read and decode buffers are transient.
                groups, dense = {}, []
                for pairs in selected.values():
                    for name, _ in pairs:
                        if name in destinations:
                            groups.setdefault(destinations[name][2], []).append(name)
                        else:
                            dense.append(name)
                per_expert = {k: geometry[k][0].numel() * max(2, plan[k].itemsize)
                              for k in {d[0] for d in destinations.values()}}
                expanded_experts = sum(size * len(geometry[k]) for k, size in per_expert.items())
                def charge(names, width):
                    return transients(payload_bytes((weight_shard[n], weight_ckpt[n]) for n in names), width,
                                      payload_bytes(fp8_scale_inv_map[n] for n in names if n in fp8_scale_inv_map))

                win_cpu, win_dev = charge(dense, expanded[window] - expanded_experts)
                chunks = []
                def split(experts):
                    nonlocal win_cpu, win_dev
                    names = [n for group in experts for n in group]
                    width = sum(per_expert[k] for k, _ in {(destinations[n][0], destinations[n][2]) for n in names})
                    cpu, dev = charge(names, width)
                    if len(experts) > 1 and (len(experts) > _DECODE_CHUNK or not admits(cpu, dev)):
                        mid = len(experts) // 2
                        split(experts[:mid])
                        split(experts[mid:])
                    else:
                        chunks.append(names)
                        win_cpu, win_dev = max(win_cpu, cpu), max(win_dev, dev)
                split(list(groups.values()))
                expert_reads[int(window)] = dense, chunks, destinations
        del geometry
        window_cpu[window] = win_cpu
        window_device[window] = win_dev
        cpu_peak = max(cpu_peak, win_cpu)
        device_peak = max(device_peak, win_dev)
    return _ResidentSourceDemand(final, cpu_peak, device_peak, plan, window_cpu, window_device, expert_reads)


def _cast_resident_source_tensors(tensors, tensor_dtypes, dtype):
    for name in tensors:
        value = tensors[name]
        if value.is_floating_point():
            tensors[name] = value.to(dtype=tensor_dtypes.get(name, dtype))


def _auto_prefetch_workers(cache_bytes: int, layer_bytes: int,
                           requested: Any = None) -> tuple[int, str]:
    raw = requested
    if raw is None:
        raw = os.environ.get("PREFETCH_WORKERS", "auto")
    if str(raw).strip().lower() not in ("", "auto"):
        return max(1, int(raw)), "explicit"
    if layer_bytes <= 0:
        return 3, "auto-fallback"
    cache_slots = max(1, int(cache_bytes // layer_bytes))
    # Each active worker can hold one not-yet-cached layer in addition to
    # the cache itself. Bound concurrency by cache slots so prefetch does
    # not double memory pressure on small-memory runs.
    workers = min(4, max(1, cache_slots))
    return workers, "auto"


def _auto_prefetch_min_available_bytes(layer_bytes: int,
                                       requested: Any = None) -> tuple[int, str]:
    raw = requested
    if raw is None:
        raw = os.environ.get("PREFETCH_MIN_AVAILABLE_GB", "auto")
    if str(raw).strip().lower() not in ("", "auto"):
        return int(float(raw) * 1024 ** 3), "explicit"
    # Keep enough slack for at least two full dequanted layers plus a
    # fixed floor. On UMA systems this guards both CPU RAM and CUDA
    # allocations, since they share the same physical memory.
    floor = 8 * 1024 ** 3
    if layer_bytes <= 0:
        return floor, "auto-fallback"
    return max(floor, int(2 * layer_bytes)), "auto"


# ---------------------------------------------------------------------------
# Shard classification. Each shard regex falls into exactly one of these
# kinds and is orchestrated by the matching runner in the probe / cost
# script. "body" and "mtp" are the active paths; "visual" is acknowledged
# but skipped in the text-only streaming pipeline.
# ---------------------------------------------------------------------------
_BODY_SHARD_RE = re.compile(r"^model\\\.layers\\\.")
_MTP_SHARD_RE = re.compile(r"mtp\\\.(?:fc|layers\\\.)")
_VISUAL_SHARD_RE = re.compile(r"^model\\\.visual\\\.")
_LM_HEAD_SHARD_RE = re.compile(r"^\^lm_head\$?$")


def _classify_shard(regex: str) -> str:
    if _BODY_SHARD_RE.match(regex):
        return "body"
    if _MTP_SHARD_RE.search(regex):
        return "mtp"
    if _VISUAL_SHARD_RE.match(regex):
        return "visual"
    if _LM_HEAD_SHARD_RE.match(regex):
        return "lm_head"
    return "body"  # conservative fallback: treat as a body pattern


# ---------------------------------------------------------------------------
# Streaming context: skeleton + head resident + per-layer resolvers + cache.
# Built once for the whole run and reused across every shard. Holding this
# object idle between shards costs the head weights + cache RAM only;
# decoder layers live on meta or on disk and get installed transiently.
def _prefetch_delivery_enabled() -> bool:
    """Prefetch delivery: a completed speculative read is always handed to
    its consumer, even when the cache declines to retain it.

    ``PRISMAQUANT_PREFETCH_DELIVERY=0`` reproduces the whole pre-2026-08-26
    loader schedule for a controlled A/B — discard-on-refusal, no admission
    bound, no walk top-up, static-budget lookahead. Production leaves it on.
    """
    return str(
        os.environ.get("PRISMAQUANT_PREFETCH_DELIVERY", "1")
    ).strip().lower() not in {"0", "false", "no", "off"}


# ---------------------------------------------------------------------------
class InstalledBlock:
    """One installed block's lifetime, borrowed when the runner pins it."""

    def __init__(self, context, layer: int, source: str | None, *, owned: bool):
        self.layer = layer
        self.source = source
        self._context = context if owned else None

    def __enter__(self):
        return self

    def close(self) -> None:
        context, self._context = self._context, None
        if context is not None:
            context.unload(self.layer)

    def __exit__(self, exc_type, exc, traceback):
        self.close()


class StreamingContext:
    def __init__(self, *, model, base_model, layers, layers_prefix: str,
                 num_layers: int, install_resolvers: list[dict],
                 weight_shard: dict[str, str], weight_ckpt: dict[str, str],
                 layer_cache: LayerCache, prefetch_pool: ThreadPoolExecutor,
                 device: torch.device, dtype: torch.dtype, offload_folder: str,
                 multimodal: bool = False,
                 fp8_scale_inv_map: dict[str, tuple[str, str]] | None = None,
                 estimated_layer_bytes: int = 0,
                 prefetch_workers: int = 3,
                 prefetch_min_available_bytes: int = 0,
                 expert_packer=None,
                 concat_merger=None, source_authentication=None,
                 source_snapshot_only=False, source_fp4_experts=False,
                 source_layers=None, source_scope=None):
        self.model = model
        self.base_model = base_model
        self.layers = layers
        self.layers_prefix = layers_prefix
        self.num_layers = num_layers
        # The checkpoint layers this context can read: every body layer, or a
        # source scope's own (``_build_streaming_context(source_scope=...)``).
        # A scoped context reads, prefetches and installs only those layers
        # and never runs the body forward (PQ #1316, #1338).
        self.source_layers = (tuple(range(num_layers)) if source_layers is None
                              else tuple(int(index) for index in source_layers))
        self.source_scope = source_scope
        self.install_resolvers = install_resolvers
        self.row_files = frozenset()
        self.weight_shard = weight_shard
        self.weight_ckpt = weight_ckpt
        self.buffer_dtypes = _source_tensor_dtypes(model, dtype, concat_merger)
        self.layer_cache = layer_cache
        self.prefetch_pool = prefetch_pool
        self.device = device
        self.dtype = dtype
        self.offload_folder = offload_folder
        # The *construction* axis: True on a family that has no text-only
        # skeleton route. The visual tower always stays on meta.
        self.multimodal = multimodal
        self.estimated_layer_bytes = int(estimated_layer_bytes or 0)
        self.max_cache_slots = layer_cache.max_entries
        self.prefetch_workers = int(prefetch_workers)
        self.prefetch_min_available_bytes = int(prefetch_min_available_bytes or 0)
        self.prefetch_memory_skips = 0
        # Native-FP8 checkpoint dequant map: `{live_weight_key:
        # (shard_path, scale_inv_ckpt_key)}`. When non-empty, every
        # per-layer reload via `_read_layer_to_device` applies the
        # 128x128 block dequant inline so `mod.weight` holds true
        # dequanted weights, not raw fp8 codes cast to bf16. Empty dict
        # for BF16-native checkpoints — loader path is unchanged.
        self.fp8_scale_inv_map = fp8_scale_inv_map or {}
        # Optional per-expert -> packed-3D bridge for checkpoints that ship
        # MoE experts unfused while the live module is packed. None for
        # every other checkpoint/model (zero behavior change). Built once
        # in `_build_streaming_context` from the model profile's spec.
        self.expert_packer = expert_packer
        # Optional N->1 concat bridge for checkpoints that store one live
        # parameter as several source tensors (transformers'
        # `Concatenate(dim=...)` merges, declared per family as the spec's
        # `concat_merges`). None for every other checkpoint/model (zero
        # behavior change). Built once in `_build_streaming_context`.
        self.concat_merger = concat_merger
        self.source_authentication = source_authentication
        self.source_snapshot_only = source_snapshot_only
        self.source_fp4_experts = source_fp4_experts
        self._inflight: dict[int, Any] = {}
        self._inflight_lock = threading.Lock()
        # PQ #907: this context owns its staged-wait cancellation. The
        # event travels explicitly -- worker to read to wait -- so shutting
        # down one context never aborts a coexisting context's wait.
        self._staged_wait_cancel = threading.Event()
        # Sequential-walk tracking for the automatic prefetch top-up.
        # Every streamed consumer (probe phase-1/phase-3, cost_streaming's
        # forward and reverse sweeps, incremental_measure_quant_cost) walks
        # layers with a +-1 stride; `install()` infers that stride and keeps
        # the achievable lookahead window enqueued, so a caller whose own
        # `schedule_prefetch(L + depth)` call was refused under memory
        # pressure still gets the nearer layers queued on the next step
        # instead of dropping to a cold read for the rest of the walk.
        self._last_installed: int | None = None
        self._walk_step: int = 0
        # Diagnostics: reads the cache declined to retain but that were
        # still delivered to the consumer from the in-flight future. Before
        # the delivery fix these were silently discarded and re-read.
        self.prefetch_delivered_unretained = 0
        self.prefetch_released_stale = 0
        # Resident layers a schedule took ownership of (#1124).
        self.prefetch_resident_owned = 0
        self.configure_runtime_pressure_floor()

    def memory_pressure_floor_bytes(self) -> int:
        """Available-memory floor used for speculative loads and pressure trims."""
        return max(
            int(self.prefetch_min_available_bytes or 0),
            int(self.layer_cache.dynamic_reserve_bytes or 0),
        )

    def configure_selected_snapshot(self, names, profile):
        """Narrow this source-only context before the existing cache loads it."""
        from .layer_streaming import selected_weight_source_keys
        return self._configure_selected_source_keys(
            lambda: selected_weight_source_keys(names, profile, self.weight_ckpt),
            allowed_layers=None, profile=profile)

    def configure_selected_source_tensors(self, keys, *, layers):
        """Select exact declared body tensor keys for an isolated source replay.

        Non-Linear source state is included explicitly. This is the same
        one-time snapshot transition; it cannot materialize nonbody state,
        install a forward layer or attest a complete initialization.
        """
        keys = tuple(keys)
        return self._configure_selected_source_keys(lambda: keys,
                                                     allowed_layers=tuple(layers))

    def _configure_selected_source_keys(self, selection, *, allowed_layers, profile=None):
        """Authenticate and estimate the complete selection before committing."""
        if not getattr(self, 'source_snapshot_only', False):
            raise RuntimeError('selected snapshot requires a source-only context')
        with self._inflight_lock:
            if getattr(self, '_snapshot_source_keys', None) is not None or self._inflight:
                raise RuntimeError('selected snapshot source is already configured or active')
            keys = tuple(selection())
            if (not keys or any(not isinstance(key, str) or not key for key in keys)
                    or len(keys) != len(set(keys))):
                raise ValueError('selected source tensor keys must be unique and nonempty')
            source_layers = set(getattr(self, 'source_layers', range(self.num_layers)))
            if allowed_layers is not None:
                if (not allowed_layers or any(type(layer) is not int for layer in allowed_layers)
                        or len(allowed_layers) != len(set(allowed_layers))
                        or not set(allowed_layers) <= source_layers):
                    raise ValueError('selected source layer allowlist is invalid')
                source_layers = set(allowed_layers)
            for key in keys:
                if key not in self.weight_ckpt or key not in self.weight_shard:
                    raise RuntimeError(f'selected source tensor key is undeclared: {key}')
                suffix = key.removeprefix(self.layers_prefix)
                layer, dot, rest = suffix.partition('.')
                if (suffix == key or not dot or not rest or not layer.isdigit()
                        or int(layer) not in source_layers):
                    if (profile is not None and not self.source_scope
                            and key == profile.live_output_head_name() + '.weight'):
                        continue
                    raise RuntimeError(f'selected source tensor is outside the body layer allowlist: {key}')
            keys = tuple(sorted(keys))
            # Build the complete transition before committing any source state.
            # Header/authentication failure leaves the original maps reusable.
            shards = {key: self.weight_shard[key] for key in keys}
            checkpoint_keys = {key: self.weight_ckpt[key] for key in keys}
            estimated, layer_bytes = _estimate_layer_cache_bytes(
                weight_shard=shards, weight_ckpt=checkpoint_keys,
                layers_prefix=self.layers_prefix, num_layers=self.num_layers,
                target_dtype=self.dtype, tensor_dtypes=self.buffer_dtypes,
                fp4_experts=self.source_fp4_experts,
                **({'source_authentication': self.source_authentication}
                   if self.source_authentication is not None else {}))
            self.weight_shard, self.weight_ckpt = shards, checkpoint_keys
            self.estimated_layer_bytes = estimated
            self._snapshot_layer_bytes = layer_bytes
            self._snapshot_source_keys = keys

    def configure_runtime_pressure_floor(self) -> int:
        floor = self.memory_pressure_floor_bytes()
        self.layer_cache.configure_pressure_threshold(floor)
        return floor

    def _read_layer(self, layer):
        def read(shards, pack, merge):
            return _read_layer_to_device(
                f"{self.layers_prefix}{layer}.", shards, self.weight_ckpt, self.dtype,
                self.device, fp8_scale_inv_map=self.fp8_scale_inv_map,
                pack_experts=pack, merge_concat=merge, buffer_dtypes=self.buffer_dtypes,
                cancel=getattr(self, "_staged_wait_cancel", None),
                **({"source_authentication": self.source_authentication} if self.source_authentication is not None else {}))

        demand = getattr(self, "_resident_source_demand", None)
        if not demand or not demand.expert_reads or layer not in demand.expert_reads:
            return read(self.weight_shard, self.expert_packer, self.concat_merger)

        dense, chunks, destinations = demand.expert_reads[layer]
        def shards(names):
            return {n: self.weight_shard[n] for n in names}
        result = read(shards(dense), None, self.concat_merger) if dense else {}
        for names in chunks:
            values = read(shards(names), None, None)
            for name in names:
                target, shape, expert, offset = destinations[name]
                value = values.pop(name)
                if target not in result:
                    result[target] = value.new_empty(shape)
                packed = result[target]
                if value.dtype != packed.dtype or value.device != packed.device:
                    raise ValueError(f"per-expert pack: {target} source dtype/device differs")
                packed[expert].narrow(0, offset, len(value)).copy_(value)
                del value
        return result

    def _prefetch_worker(self, L: int):
        if getattr(self, 'source_snapshot_only', False) and not getattr(self, '_snapshot_source_keys', None):
            raise RuntimeError('snapshot source must be configured before prefetch')
        # v20 fix #1: re-check memory + pre-evict before the read.
        # schedule_prefetch's check may be stale if the queue was deep,
        # and the cache's dynamic budget only kicks in at put() time —
        # which is too late on UMA where the read itself can OOM.
        #
        # Cancelling here — BEFORE the read — is the only legal way to
        # decline a scheduled prefetch. Once the bytes are on the wire the
        # consumer is going to demand them within `lookahead` steps and
        # will force-insert them itself, so discarding a finished read
        # saves zero peak memory and costs one full re-read.
        pressure_floor = self.memory_pressure_floor_bytes()
        if pressure_floor > 0:
            try:
                if mem_available_bytes() < pressure_floor:
                    self.prefetch_memory_skips += 1
                    with self._inflight_lock:
                        self._inflight.pop(L, None)
                    return None
            except Exception:
                pass
        self.layer_cache.prepare_for_load(self.estimated_layer_bytes)
        tensors = self._read_layer(L)
        # The cache may still decline to RETAIN the layer under its dynamic
        # budget (or evict it as `pinned_until_read` before the consumer
        # arrives). That is a retention decision, not a delivery decision:
        # this future keeps the tensors reachable until `ensure_loaded`
        # claims them. The inflight entry is deliberately NOT popped here —
        # popping on completion is what previously turned every refused or
        # pre-empted put into a second synchronous read of the same bytes.
        retained = self.layer_cache.put(
            L, tensors, force=False, pinned_until_read=True)
        if not _prefetch_delivery_enabled():
            # Pre-fix reproduction lever (A/B only): pop on completion and
            # drop the tensors when the cache refused to retain them, which
            # is what forced the consumer into a second synchronous read of
            # the identical bytes. Never set this in production.
            with self._inflight_lock:
                self._inflight.pop(L, None)
            if not retained:
                return None
        return tensors

    def _claim_inflight(self, L: int):
        """Drop layer L's prefetch future, releasing its tensor reference."""
        with self._inflight_lock:
            return self._inflight.pop(L, None)

    def affordable_prefetch_slots(self) -> int:
        """How many layer-sized speculative reads host memory can carry.

        This is the admission budget: `put()`'s dynamic cap and the
        pressure floor both measure MemAvailable, so the prefetch scheduler
        has to measure it too or it enqueues reads the retention path is
        guaranteed to reject.
        """
        est = int(self.estimated_layer_bytes or 0)
        if est <= 0:
            return max(1, self.prefetch_workers)
        floor = self.memory_pressure_floor_bytes()
        try:
            avail = mem_available_bytes()
        except Exception:
            return max(1, self.prefetch_workers)
        return max(0, (avail - int(floor)) // est)

    def _release_stale_prefetches(self, keep: set[int]) -> int:
        """Drop finished prefetches the walk has moved past.

        Futures now hold their layer's bytes until claimed, so a walk that
        turns around (phase-1 forward -> phase-3 reverse) must be able to
        hand those bytes back. Only finished-or-cancellable entries are
        dropped; a read still in progress is left to complete.
        """
        released = 0
        with self._inflight_lock:
            for idx in list(self._inflight):
                if idx in keep:
                    continue
                fut = self._inflight[idx]
                if fut.cancel() or fut.done():
                    self._inflight.pop(idx, None)
                    released += 1
        self.prefetch_released_stale += released
        return released

    def schedule_prefetch(self, L: int):
        if L not in getattr(self, 'source_layers', (L,)):
            # Like an index past the last layer: a scope holds no such layer,
            # so there is nothing to read ahead.
            return None
        if getattr(self, 'source_snapshot_only', False):
            with self._inflight_lock:
                if not getattr(self, '_snapshot_source_keys', None):
                    raise RuntimeError('snapshot source must be configured before prefetch')
        # A one-slot policy is used by the DSv4 anchored-AURA campaign on a
        # unified-memory Spark.  Speculative loading while the current layer
        # is installed would create a second live source-weight plane even if
        # the eventual cache insertion evicted back to one entry.
        if self.max_cache_slots == 1:
            return None
        if L < 0 or L >= self.num_layers:
            return None
        with self._inflight_lock:
            held = self._inflight.get(L)
        if held is not None:
            # A live or delivered read is handed back before any admission
            # gate: it allocates nothing, and a consumer re-asserting its
            # schedule under pressure must receive the read it already owns
            # rather than a refusal counted as a memory skip (#403).
            return held
        if self.layer_cache.peek(L):
            if not _prefetch_delivery_enabled():
                return None
            owner = self._own_resident_layer(L)
            if owner is not None:
                return owner
            # Evicted between the check and the claim: read it like any
            # other layer that is not resident.
        pressure_floor = self.memory_pressure_floor_bytes()
        if pressure_floor > 0:
            try:
                if mem_available_bytes() < pressure_floor:
                    self.prefetch_memory_skips += 1
                    return None
            except Exception:
                pass
        with self._inflight_lock:
            if L in self._inflight:
                return self._inflight[L]
            # Admission reserves only unfinished reads. A completed future is
            # intentionally kept here until its consumer claims it, but its
            # tensor storage is already reflected in MemAvailable (and may be
            # aliased by LayerCache). Counting that delivery alias again as a
            # future allocation double-reserves the same layer and can refuse
            # a safe tail refill. At least one unfinished read is still
            # admitted above the floor: that is the overlap the walk needs,
            # and it is exactly what the cold path would allocate anyway.
            if _prefetch_delivery_enabled():
                unfinished = sum(
                    1 for fut in self._inflight.values() if not fut.done())
                if unfinished >= max(1, self.affordable_prefetch_slots()):
                    self.prefetch_memory_skips += 1
                    return None
            fut = self.prefetch_pool.submit(self._prefetch_worker, L)
            self._inflight[L] = fut
            return fut

    def _own_resident_layer(self, L: int):
        """Own a resident layer a caller has scheduled until its install.

        A layer the cache already holds used to be scheduled as nothing: no
        future owned it, and the cache kept it only as an ordinary read
        entry. A traversal that then settled it as its next layer could lose
        it to the entry cap when a sibling read made room, because the least
        recently used unpinned entry is exactly the layer the walk visited
        longest ago (RobTand/prismaquant#1124). The schedule is the same
        declaration of near-future use a prefetch read makes, so it takes the
        same two holds on the resident bytes. The pin makes eviction prefer
        any other entry, and the completed future keeps the bytes reachable
        through any drop that happens anyway, until ``ensure_loaded`` claims
        them. Nothing is read or copied. Returns None when the entry left
        the cache before the claim.
        """
        with self._inflight_lock:
            held = self._inflight.get(L)
            if held is not None:
                return held
            tensors = self.layer_cache.pin_resident(L)
            if tensors is None:
                return None
            owner = Future()
            owner.set_result(tensors)
            self._inflight[L] = owner
        self.prefetch_resident_owned = getattr(self, 'prefetch_resident_owned', 0) + 1
        return owner

    def _top_up_prefetch(self, L: int) -> None:
        """Keep the achievable lookahead window enqueued for a +-1 walk.

        Callers already issue one `schedule_prefetch(L + depth)` per step,
        but that single call is fire-and-forget: when it is refused (memory
        pressure, admission bound) nothing ever re-queues that layer and the
        walk falls to cold reads for the rest of the sweep. Re-deriving the
        window each step, nearest layer first, makes the schedule
        self-healing and covers every streamed consumer at once.
        """
        prev = self._last_installed
        self._last_installed = L
        # A phase boundary may install the same endpoint twice (the forward
        # sweep ends at N-1 and the reverse sweep starts at N-1).  That is not
        # another forward step: retaining the stale direction here would
        # release the reverse futures that the caller just seeded and replace
        # them with an out-of-range forward window.  Wait for the first
        # distinct layer to establish the new direction.
        if prev == L:
            return
        step = 0 if prev is None else L - prev
        if step in (1, -1):
            self._walk_step = step
        elif step != 0:
            # Random access (polish flips, isolated re-runs): no direction
            # to extrapolate, so don't speculate.
            self._walk_step = 0
        step = self._walk_step
        if (not step or self.max_cache_slots == 1
                or not _prefetch_delivery_enabled()):
            return
        depth = min(self.suggest_prefetch_lookahead(),
                    max(1, self.affordable_prefetch_slots()))
        if depth <= 0:
            return
        window = [L + step * k for k in range(1, depth + 1)]
        self._release_stale_prefetches({L, *window})
        for target in window:
            self.schedule_prefetch(target)

    def ensure_loaded(
        self,
        L: int,
        *,
        require_prefetched: bool = False,
    ) -> tuple[dict[str, torch.Tensor], str]:
        """Return one resident layer, optionally refusing a cold source read.

        ``require_prefetched`` is the fail-closed production mode for a
        traversal that has already established its prefetch schedule.  A hot
        cache entry is accepted; an in-flight prefetch is awaited.  If neither
        produces a resident entry, fail before calling the synchronous shard
        loader so a broken schedule cannot silently turn a GPU-bound campaign
        into serialized NVMe I/O.
        """
        if getattr(self, 'source_snapshot_only', False) and not getattr(self, '_snapshot_source_keys', None):
            raise RuntimeError('snapshot source must be configured before reading')
        if L not in getattr(self, 'source_layers', (L,)):
            raise RuntimeError(f'layer {L} is outside the source scope '
                               f'{getattr(self, "source_scope", None)!r}')
        cached = self.layer_cache.get(L)
        if cached is not None:
            self._claim_inflight(L)
            return cached, "hot"
        with self._inflight_lock:
            fut = self._inflight.get(L)
        if fut is not None:
            delivered = self._prefetch_result(L, fut)
            self._claim_inflight(L)
            cached = self.layer_cache.get(L)
            if cached is not None:
                return cached, "wait"
            if delivered:
                # The read completed but the cache declined to retain it
                # (dynamic budget refusal, or a pressure trim / pinned
                # eviction that beat the consumer here). Deliver it anyway
                # and insert on the cold path's terms — the consumer needs
                # this layer now, so re-reading the identical bytes buys
                # nothing but disk time.
                self.prefetch_delivered_unretained += 1
                self.layer_cache.put(L, delivered)
                return delivered, "wait"
        if require_prefetched:
            raise RuntimeError(
                f"streamed layer {L} is not resident after its required "
                "prefetch; refusing synchronous cold source read"
            )
        # PQ #907: a cancelled owner starts no synchronous read either.
        _cancel = getattr(self, "_staged_wait_cancel", None)
        if _cancel is not None and _cancel.is_set():
            raise CancelledError(
                f"streamed layer {L} demand cancelled; "
                "not reading its source")
        # v20 fix #1: pre-evict to make room for the synchronous read.
        # Cold path can't skip (the consumer needs this layer now), so
        # prepare_for_load best-efforts; if effective_max < layer size,
        # the cache still inserts (correctness > budget for cold).
        self.layer_cache.prepare_for_load(self.estimated_layer_bytes)
        tensors = self._read_layer(L)
        self.layer_cache.put(L, tensors)
        return tensors, "cold"

    def install(self, L: int, *, require_prefetched: bool = False,
                prefetch_following: bool = True, snapshot: bool = False,
                resident_tensor_dtypes=None):
        if getattr(self, 'source_snapshot_only', False) and (not snapshot or prefetch_following):
            raise RuntimeError('snapshot-only source cannot install a forward layer')
        tensors, src = self.ensure_loaded(
            L, require_prefetched=require_prefetched,
        )
        if resident_tensor_dtypes is not None:
            self.layer_cache.discard(L)
            _cast_resident_source_tensors(tensors, resident_tensor_dtypes, self.dtype)
        _fast_install(self.install_resolvers[L], tensors, self.device, model=self.model)
        audit = getattr(self, "_source_initialization_audit", None)
        if audit is not None:
            audit.observe_layer(L, tensors)
        # Re-derive the lookahead window now that this layer's slot is free.
        if prefetch_following:
            self._top_up_prefetch(L)
        # Page-cache read-ahead in the sweep direction needs no cache slot (#3424).
        last, step, seen = getattr(self, "_read_ahead", (-1, 1, set()))
        if (L >= last) != (step > 0):
            step, seen = -step, set()
        seen.update(self.row_files)
        self._read_ahead = (L, step, seen)
        read_ahead_source_files(self.weight_shard, self.layers_prefix,
                               range(L + step, self.num_layers if step > 0 else -1, step), seen)
        # v20 step 3+4: value-aware retention. The historical
        # one-way-stream assumption (discard immediately after install)
        # is wrong for multi-shard workloads where every phase-3 shard
        # re-traverses all layers. _fast_install rebinds tensors by
        # reference, so the cache entry shares storage with the
        # model — keeping it costs no extra memory until the model
        # unload()s, and even then the entry is bounded by the cache's
        # dynamic budget (eviction follows LRU in put() when full).
        # Layers the scheduler has provably finished with are filtered
        # out via mark_done (v20 step 2).
        return src

    def begin_source_initialization_audit(self):
        """Require actual source-state coverage for this complete traversal."""
        if getattr(self, 'source_snapshot_only', False):
            raise RuntimeError('snapshot-only source cannot attest full initialization')
        if getattr(self, 'source_scope', None) is not None:
            raise RuntimeError(f'source scope {self.source_scope!r} cannot attest full initialization')
        self._source_initialization_audit = _StreamingInitializationAudit(self)

    def require_source_layer_coverage(self):
        """Check all body slots from headers before the cache builder writes renders."""
        selected = select_source_tensors(self.weight_shard, self.weight_ckpt, [self.layers_prefix])
        geometry = source_geometry(
            selected, {}, mxfp4=getattr(self.fp8_scale_inv_map, "mxfp4_names", ()))
        if self.expert_packer is not None:
            self.expert_packer(geometry)
        if self.concat_merger is not None:
            self.concat_merger(geometry)
        for resolver in self.install_resolvers:
            _require_source_slots(resolver, geometry)

    def source_initialization_contract(self):
        audit = getattr(self, "_source_initialization_audit", None)
        if audit is None:
            raise RuntimeError("streaming initialization audit was not started")
        return audit.complete()

    def source_prefix_initialization_contract(self, last_layer):
        audit = getattr(self, "_source_initialization_audit", None)
        if audit is None:
            raise RuntimeError("streaming initialization audit was not started")
        return audit.complete_prefix(last_layer)

    def source_selected_initialization_witness(self, layers):
        audit = getattr(self, "_source_initialization_audit", None)
        if audit is None:
            raise RuntimeError("streaming initialization audit was not started")
        return audit.complete_selected(layers)

    def unload(self, L: int, *, trim_cache: bool = True):
        _unload(self.model, [f"{self.layers_prefix}{L}."])
        return self.layer_cache.trim_for_memory_pressure() if trim_cache else 0

    @contextmanager
    def walk_layers(self, order: range, *, prefetch_lookahead: int,
                    require_prefetched: bool = False,
                    pinned_layer: int | None = None) -> Iterator[Iterator[InstalledBlock]]:
        """Own an ordinary sequential walk through the existing source cache.

        A block scope closes before post-work progress or memory observations.
        The walk also closes its current block on early break or an exception.
        Sealed source-phase and selected-snapshot walks retain their own policy.
        """
        for depth in range(prefetch_lookahead):
            self.schedule_prefetch(order.start + depth * order.step)

        def blocks():
            for layer in order:
                owned = layer != pinned_layer
                block = InstalledBlock(self, layer, None, owned=owned)
                try:
                    if owned:
                        block.source = self.install(layer, require_prefetched=require_prefetched)
                    self.schedule_prefetch(layer + prefetch_lookahead * order.step)
                    yield block
                finally:
                    block.close()

        walk = blocks()
        try:
            yield walk
        finally:
            walk.close()

    def source_files_by_layer(self) -> dict[int, frozenset[str]]:
        """``{layer: source files its read opens}``: its weights' and FP8 scales' shards.

        The loader's selection (``select_source_tensors`` on the layer prefix,
        plus ``fp8_scale_inv_map``), grouped in one pass over the weight map.
        """
        found = getattr(self, "_source_files_by_layer", None)
        if found is None:
            grouped: dict[int, set[str]] = {}
            prefix = self.layers_prefix
            pairs = [*self.weight_shard.items(),
                     *((name, shard) for name, (shard, _key) in self.fp8_scale_inv_map.items())]
            for name, shard in pairs:
                if name.startswith(prefix):
                    index = name[len(prefix):].split(".", 1)[0]
                    if index.isdigit():
                        grouped.setdefault(int(index), set()).add(shard)
            found = {layer: frozenset(files) for layer, files in grouped.items()}
            self._source_files_by_layer = found
        return found

    def release_source_pages_before(self, next_layer: int, stop: int):
        """Drop the retained source pages no layer in ``[next_layer, stop)`` reads.

        A streamed capture's recording owner (PQ #1896) keeps each file's pages
        from its payload hash until its tensors are read, subject to kernel
        reclamation; under the bounded page policy the traversal calls this after each
        layer so a file's pages go when its last consumer has read them. A no-op
        for any other owner, and for a traversal without one. Returns the names
        released.
        """
        owner = self.source_authentication
        if owner is None or not getattr(owner, "is_recording", False):
            return ()
        by_layer = self.source_files_by_layer()
        keep = set().union(*(by_layer.get(layer, ()) for layer in range(next_layer, stop)))
        return owner.release_retained_pages(keep=keep)

    def release_completed_layer(self, L: int):
        """Release an exhausted layer without disturbing its resident successor.

        The caller must have completed every source forward and released its
        own parameter views. Other traversals retain the normal unload/cache
        policy; this explicit boundary is for one-pass collection.
        """
        if type(L) is not int or not 0 <= L < self.num_layers:
            raise ValueError('completed source layer is outside the model')
        with self._inflight_lock:
            if L in self._inflight:
                raise RuntimeError('completed source layer still has an unclaimed prefetch')
        # Pressure trimming could spend the next layer's prefetch pin. This
        # transition releases only the layer the caller has finished using.
        self.unload(L, trim_cache=False)
        self.layer_cache.discard(L)
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

    @contextmanager
    def observe_source_waits(self, sink):
        """Observe this consumer's pending deliveries, without owning their loads."""
        if not callable(sink):
            raise TypeError('source wait observer must be callable')
        if getattr(self, '_source_wait_sink', None) is not None:
            raise RuntimeError('source wait observer already active')
        self._source_wait_sink = sink
        try:
            yield
        finally:
            self._source_wait_sink = None

    def _prefetch_result(self, layer, future):
        """Take one delivery result."""
        from .io_spans import observed_future_result
        return observed_future_result(
            future, sink=getattr(self, '_source_wait_sink', None),
            kind='source-prefetch', info={'layer': int(layer)}, clock=time.time,
            observer='source wait observer')

    def settle_prefetched_layers(self, layer_indices):
        """Await an already scheduled window without claiming its owners.

        Capture may exclude loader temporaries only after every remaining
        prefetch is complete. This only observes. Missing, refused,
        unknown/integrity or unexpected loads fail closed. It never
        cold-reads, installs, claims a delivery future or spends an LRU pin.
        """
        indices = tuple(layer_indices)
        if (len(set(indices)) != len(indices) or any(
                type(index) is not int or not 0 <= index < self.num_layers for index in indices)):
            raise ValueError('prefetch settlement requires unique in-scope layers')
        with self._inflight_lock:
            futures = dict(self._inflight)
        if set(futures) - set(indices):
            raise RuntimeError('capture prefetch window has unexpected source owners')
        settled = []
        for index in indices:
            future = futures.get(index)
            if future is not None:
                if not self._prefetch_result(index, future):
                    raise RuntimeError(f'capture successor {index} prefetch was refused')
                settled.append(dict(layer=index, owner='prefetch_future'))
            elif self.layer_cache.peek(index):
                settled.append(dict(layer=index, owner='layer_cache'))
            else:
                raise RuntimeError(f'capture successor {index} has no resident prefetch')
        return settled

    def source_residency_snapshot(self, layer_indices, *, include_head=False):
        """Describe existing layer owners without retaining any tensor views.

        Pending prefetches remain pending; inspection never waits, claims a
        future, refreshes LRU state or loads a missing source layer.
        """
        if type(include_head) is not bool:
            raise ValueError('source residency include_head must be boolean')
        owners, all_storages = [], {}

        def describe(layer, owner, tensors, **extra):
            storages = {}
            count = 0
            for tensor in tensors:
                if tensor.is_meta:
                    continue
                count += 1
                storage = tensor.untyped_storage()
                key = (str(tensor.device), storage.data_ptr())
                storages[key] = storage.nbytes()
            all_storages.update(storages)
            owners.append(dict(layer=layer, owner=owner, tensor_count=count,
                unique_storage_bytes=sum(storages.values()),
                storages=[dict(device=device, pointer=pointer, bytes=size)
                          for (device, pointer), size in sorted(storages.items())], **extra))

        if include_head:
            base_prefix = self.layers_prefix.removesuffix('.layers.')
            if self.layers_prefix == 'layers.':
                base_prefix = ''
            prefixes = _head_prefixes(self.model, base_prefix)
            tensors = [tensor for name, tensor in
                       [*self.model.named_parameters(remove_duplicate=False),
                        *self.model.named_buffers(remove_duplicate=False)]
                       if any(name.startswith(prefix) for prefix in prefixes)]
            if not tensors or any(tensor.is_meta for tensor in tensors):
                raise RuntimeError('source residency head owner is missing or remains on meta')
            describe(None, 'always_resident_head', tensors)
        for layer in layer_indices:
            if type(layer) is not int or not 0 <= layer < self.num_layers:
                raise ValueError('source residency layer is outside the model')
            module = self.layers[layer]
            describe(layer, 'installed_model', [*module.parameters(), *module.buffers()])
            cached = self.layer_cache._cache.get(layer)
            describe(layer, 'layer_cache', () if cached is None else cached.values())
            with self._inflight_lock:
                future = self._inflight.get(layer)
            if future is None:
                describe(layer, 'prefetch_future', (), state='absent')
            elif future.cancelled():
                describe(layer, 'prefetch_future', (), state='cancelled')
            elif not future.done():
                describe(layer, 'prefetch_future', (), state='pending', bytes_known=False)
            else:
                try:
                    delivered = future.result()
                except Exception as exc:
                    describe(layer, 'prefetch_future', (), state='failed', error=repr(exc))
                else:
                    describe(layer, 'prefetch_future', () if not delivered else delivered.values(),
                             state='completed', bytes_known=True)
        return dict(schema='prismaquant.source_residency_snapshot.v1', owners=owners,
                    unique_storage_bytes=sum(all_storages.values()))

    def shutdown(self):
        # PQ #907: a failed capture must not sit in teardown until each
        # prefetch worker's own staged-range bound runs out. This context
        # sets its own event first: readiness waits raise CancelledError
        # before their next payload read, and pending workers are cancelled.
        # An I/O operation already in progress still joins normally; this
        # is not an instant cancellation of kernel I/O. Draining never
        # calls result(), so an owned future's failure cannot mask the
        # primary capture error
        # this teardown runs under.
        cancel = getattr(self, "_staged_wait_cancel", None)
        if cancel is not None:
            cancel.set()
        with self._inflight_lock:
            owned = list(self._inflight.values())
        for fut in owned:
            fut.cancel()
        try:
            self.prefetch_pool.shutdown(wait=True)
        finally:
            # Completed-but-unclaimed futures hold a reference to their
            # layer tensors (that is the delivery guarantee); drop them so
            # a torn-down context does not pin layer bytes until it is
            # garbage-collected. No dangling thread, read, or lease: the
            # pool is joined above and every owned future is released here.
            with self._inflight_lock:
                self._inflight.clear()

    def reset_between_chunks(self, retain_cache: bool = False) -> dict:
        """Drop accumulated state at chunk boundaries in the multi-chunk
        in-process probe driver. Returns memory-delta diagnostics so the
        caller can verify the cleanup actually freed memory.

        What always gets reset:
        - inflight prefetches: cancel pending futures (their results
          would be stale for the next chunk's calibration data anyway)
        - mark_done / priority / pressure-threshold config (per-shard
          state from chunk N must not leak into chunk N+1)
        - prefetch_memory_skips counter: zeroed for clean per-chunk stats
        - PyTorch CUDA caching allocator: forced release
        - Python gc: forced collection

        When `retain_cache=False` (default): the layer_cache is also
        purged. This is the v20 behavior — assumed safe and frees the
        most memory.

        When `retain_cache=True`: layer_cache contents are preserved.
        Layer weights are model-invariant across chunks (the calibration
        data changes, the model doesn't), so an entry that survived the
        end of chunk N's phase-3 reverse sweep is still byte-identical
        to what chunk N+1's phase-1 forward needs. Cuts cold-load wall
        time on the next chunk's phase-1 by the cache hit rate.

        The retention is bounded by the cache's existing dynamic budget;
        chunk N+1's first put() will evict via LRU as needed. Marker
        sets (priority / done) are still cleared so they don't poison
        chunk N+1's per-shard logic.

        Does NOT touch the loaded model itself (that's the whole point
        of the in-process driver — keep the model+offload index resident).
        """
        import gc
        before_avail = mem_available_bytes()
        # Cancel inflight prefetches — they're loading layers based on
        # whatever the prior chunk's reverse sweep was scheduling, which
        # has no relevance to the next chunk's freshly-starting forward.
        with self._inflight_lock:
            for fut in self._inflight.values():
                try:
                    fut.cancel()
                except Exception:
                    pass
            self._inflight.clear()
        retained_layers = 0
        retained_bytes = 0
        if retain_cache:
            retained_layers = len(self.layer_cache._cache)
            retained_bytes = self.layer_cache.total_bytes
        else:
            # Purge the layer cache. Force-release each entry's tensors
            # before clear() so PyTorch's UMA caching allocator returns
            # the bytes (clear() alone leaves them as cache-allocator-owned).
            self.layer_cache._cache.clear()
            self.layer_cache._bytes.clear()
            self.layer_cache.total_bytes = 0
        # v20 step 2: drop the mark-done set so the next chunk's loads
        # aren't refused. Without this, layers marked done at end of
        # chunk N's phase-3 would silently fail to repopulate in chunk
        # N+1's phase-1 forward.
        self.layer_cache.clear_done()
        # v20 fix #4-A: clear priority too.
        # set_priority_layers is called per-shard; carrying chunk N's priority into
        # chunk N+1 means stale layers are protected before the new
        # shard re-registers them. Reapply the pressure floor after
        # cleanup so retained caches keep responding to current memory.
        self.layer_cache.set_priority_layers(set())
        self.configure_runtime_pressure_floor()
        self.prefetch_memory_skips = 0
        self.prefetch_delivered_unretained = 0
        self.prefetch_released_stale = 0
        self.prefetch_resident_owned = 0
        # The next chunk starts a fresh forward walk; a stale stride would
        # make the first install top-up in the previous chunk's direction.
        self._last_installed = None
        self._walk_step = 0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()
        after_avail = mem_available_bytes()
        return {
            "before_avail_gb": before_avail / (1024 ** 3),
            "after_avail_gb": after_avail / (1024 ** 3),
            "freed_gb": (after_avail - before_avail) / (1024 ** 3),
            "retained_cache_layers": retained_layers,
            "retained_cache_gb": retained_bytes / (1024 ** 3),
        }

    def suggest_prefetch_lookahead(self) -> int:
        if self.max_cache_slots == 1:
            return 0
        if self.estimated_layer_bytes <= 0:
            if self.max_cache_slots is None:
                return 3
            return min(3, max(0, self.max_cache_slots - 1))
        cache_slots = max(
            1, int(self.layer_cache.max_bytes // self.estimated_layer_bytes))
        if self.max_cache_slots is not None:
            cache_slots = min(cache_slots, self.max_cache_slots)
        # `max_bytes` is the STATIC budget; `put()` enforces the dynamic one
        # (MemAvailable - reserve). Sizing the lookahead off the static
        # budget alone produced a depth-4 opening burst on a box that could
        # only retain one layer, so layers 1..3 were queued, refused, and
        # never re-queued. Clamp to what memory can actually carry.
        if _prefetch_delivery_enabled():
            cache_slots = min(
                cache_slots, max(1, self.affordable_prefetch_slots()) + 1)
        # Queue at most what the cache can plausibly retain. More than
        # this tends to turn prefetch into churn on memory-constrained
        # runs, especially when backward has become fast.
        # Leave one cache slot for the currently installed layer's live
        # tensors. `install()` drops cache ownership, but the model still
        # owns that layer until the caller unloads it after forward/bwd.
        if self.max_cache_slots is None:
            return max(1, min(12, cache_slots - 1))
        return max(0, min(12, cache_slots - 1))

    def prefetch_summary(self) -> str:
        with self._inflight_lock:
            inflight = len(self._inflight)
        est_gb = self.estimated_layer_bytes / (1024 ** 3)
        min_gb = self.prefetch_min_available_bytes / (1024 ** 3)
        floor_gb = self.memory_pressure_floor_bytes() / (1024 ** 3)
        from .layer_streaming import layer_read_threads
        return (f"Prefetch: workers={self.prefetch_workers} "
                f"read_threads={layer_read_threads()} "
                f"inflight={inflight} est_layer={est_gb:.1f}GB "
                f"max_cache_slots={self.max_cache_slots} "
                f"slots_affordable={self.affordable_prefetch_slots()} "
                f"min_avail={min_gb:.1f}GB "
                f"pressure_floor={floor_gb:.1f}GB "
                f"mem_skips={self.prefetch_memory_skips} "
                f"delivered_unretained={self.prefetch_delivered_unretained} "
                f"released_stale={self.prefetch_released_stale} "
                f"resident_owned={getattr(self, 'prefetch_resident_owned', 0)} "
                f"pressure_evictions={getattr(self.layer_cache, 'pressure_evictions', 0)} "
                f"evicted_pinned={getattr(self.layer_cache, 'evicted_pinned', 0)}")


def _streaming_auto_config_from_bytes(source_model, raw, *, resource_check=None):
    """Charge the derived config to the original material owner's CPU budget."""
    from .memory_management import reserve_allocation
    return streaming_skeleton.load_streaming_config_from_bytes(
        source_model, raw, reserve_bytes=lambda size: reserve_allocation(
            resource_check, 'before_original_bootstrap_derived_config', cpu_bytes=size))


def load_original_streaming_bootstrap(model_path, owner):
    """Internal CPU body bootstrap from the existing original-material owner."""
    from .digests import indent2_json_file_bytes
    from .sensitivity_probe import text_only_stage_config

    if not getattr(owner, 'is_qualified_original_material', False):
        raise RuntimeError('original bootstrap requires the qualified material owner')
    original = _source_json(Path(model_path) / 'config.json', owner)
    profile = _source_profile(model_path, owner, config=original)
    construction = construction_multimodal(profile, False)
    derived = original if construction else text_only_stage_config(original, profile=profile)
    derived = original if derived is None else derived
    if derived.get('configuration_files') or derived.get('auto_map'):
        raise RuntimeError('unsupported dynamic original bootstrap configuration')
    config = _streaming_auto_config_from_bytes(model_path, indent2_json_file_bytes(derived),
                                             resource_check=owner.resource_check)
    return config, profile, construction, original


def _prefetch_widening_note(*, max_cache_slots, cache_slots, memory_slots,
                            estimated_layer_bytes, planned_source_window_bytes=None):
    """The prefetch note, or None when the sealed window is not underused.

    Observability only (PQ #737): the note says the sealed ``max_cache_slots``
    caps the window below what could run, so the settle waits are a plan
    choice, not a machine limit. Nothing here overrides the seal.

    ``cache_slots`` is idle head-time memory divided by one layer: measured
    before the rest of the run allocates anything. A plan that budgets later
    owners inside its cap (Stage B's retained replay) admits only the source
    window its memory rule reserves, ``planned_source_window_bytes``; the
    note's slot count is bounded by that window, so it never recommends a
    slot count the sealed memory rule does not admit (PQ #1134). ``None``
    means the plan budgets nothing after the head phase (Stage A, #737) and
    the measured budget alone bounds the note, as before.
    """
    if max_cache_slots is None or estimated_layer_bytes <= 0:
        return None
    admitted = cache_slots
    basis = "the measured budget"
    if planned_source_window_bytes is not None:
        if (isinstance(planned_source_window_bytes, bool)
                or not isinstance(planned_source_window_bytes, int)
                or planned_source_window_bytes < 1):
            raise ValueError("planned_source_window_bytes must be a positive integer or None")
        plan_slots = int(planned_source_window_bytes // estimated_layer_bytes)
        if plan_slots < admitted:
            admitted = plan_slots
            basis = "the sealed plan's source window"
    if admitted <= max_cache_slots:
        return None
    return (f"prefetch note: sealed max_cache_slots={max_cache_slots} "
            f"underuses {basis} (admitted_slots={admitted}, "
            f"cache_slots={cache_slots}, memory_slots={memory_slots}); re-seal with "
            f"recommend_source_prefetch numbers to widen the window")


def _build_streaming_context(model_path: str, *,
                             device: torch.device, dtype: torch.dtype,
                             offload_folder: str, layers_per_shard: int,
                             cache_headroom_gb: float | None = None,
                             max_cache_slots: int | None = None,
                             prefetch_workers: int | str | None = None,
                             prefetch_min_available_gb: float | str | None = None,
                             log_prefix: str = "[streaming]",
                             attn_implementation: str | None = None,
                             source_authentication=None,
                             source_snapshot_only: bool = False,
                             sealed_head_tensors=None,
                             planned_source_window_bytes: int | None = None,
                             source_scope: str | None = None,
                             resident_resource_check=None, replica_binding=None, file_backed_tables=None,
                             observe_source_read=nullcontext, resource_probe=None,
                             ) -> StreamingContext:
    """One-time setup: AutoConfig + empty skeleton, then manually
    materialize only the always-resident head pieces. Decoder layers
    stay on meta until PrismaQuant streams them from safetensors.

    A profile that requires a multimodal skeleton gets the multimodal
    construction; its visual tower stays on meta and no visual tensor is read.
    Unresolved wrapper classes use the text-only resolver.
    ``layers_per_shard`` is the caller's resolved count for cache headroom.

    ``source_snapshot_only`` requires authenticated source ownership. It keeps
    all nonbody state on meta and allows only a one-shot selected snapshot;
    forward installation and initialization attestation fail closed.

    ``sealed_head_tensors`` is the resident head a read manifest declared,
    as ``source_read_plan.selection_checkpoint_names`` (PQ #1095). The head
    selection this context computes from its skeleton must equal it before
    any head tensor is read; a difference refuses, naming both sides.

    ``planned_source_window_bytes`` is the source window the sealed plan's
    memory rule admits, when the plan budgets one after the head phase
    (Stage B's ``retained_operator_windows``, PQ #1134). It only bounds the
    prefetch note: see :func:`_prefetch_widening_note`.

    ``source_scope`` names an out-of-body source the profile declares
    (:meth:`ModelProfile.source_scope`, e.g. GLM's ``"mtp"``). The context
    then builds the scope's meta skeleton instead of the body's and maps
    checkpoint keys through the scope's ``live_name``; the weight map, packer,
    authentication, cache and prefetch pool are this function's own. A scoped
    context reads, prefetches and installs only the scope's layers: selected
    snapshots read them, and preparation installs them to check renders against
    their live source weights (PQ #1338). It never runs the body forward and
    never attests a full initialization."""
    if type(source_snapshot_only) is not bool:
        raise TypeError('source_snapshot_only must be a bool')
    if source_snapshot_only and source_authentication is None:
        raise RuntimeError('snapshot-only source requires authenticated source ownership')
    original_material = getattr(source_authentication, 'is_qualified_original_material', False)
    if not original_material and max_cache_slots is not None:
        if (
            isinstance(max_cache_slots, bool)
            or not isinstance(max_cache_slots, int)
            or max_cache_slots < 1
        ):
            raise ValueError("max_cache_slots must be an integer >= 1 or None")
    from transformers import AutoConfig

    authenticated = ({} if source_authentication is None else
                     {'source_authentication': source_authentication})
    # Construction can require a multimodal class; the profile decides below.
    multimodal = False
    original_config = None
    original_profile = None
    if original_material:
        source_authentication.require_material_device(device)
        if source_scope is not None:
            raise RuntimeError('original bootstrap source scopes are not qualified')
        if cache_headroom_gb is None:
            raise RuntimeError('original CPU source requires explicit cache headroom')
        from .schemas import Contract
        original_entry = Contract(RuntimeError, 'original CPU source: ')
        original_entry.integer(max_cache_slots, where='max_cache_slots', minimum=1)
        original_entry.integer(prefetch_workers, where='prefetch_workers', minimum=1)
        config, original_profile, multimodal, original_config = load_original_streaming_bootstrap(
            model_path, source_authentication)
    if source_authentication is not None:
        source_authentication.require_unchanged()
    authenticated_config = None
    if not original_material:
        # A family with no <Arch>ForCausalLM auto-route (e.g. glm5_next on
        # transformers 5.16) cannot build a text-only skeleton at all; the
        # profile declares that fact and every caller inherits the flip
        # here rather than each call site threading `multimodal=True`.
        from .model_profiles import detect_profile

        with observe_source_read():
            if source_authentication is not None:
                from .checkpoint_read_scope import require_single_checkpoint_config

                authenticated_config = _source_json(
                    os.path.join(model_path, "config.json"), source_authentication)
                require_single_checkpoint_config(authenticated_config)
                _profile = _source_profile(model_path, source_authentication, config=authenticated_config)
            else:
                _profile = detect_profile(model_path)
    scope = None
    if source_scope is not None:
        scope = _profile.source_scope(source_scope, model_path)

    from .sensitivity_probe import stage_multimodal, stage_text_only

    if not original_material:
        if construction_multimodal(_profile, False):
            print(f"{log_prefix} profile {_profile.name} has no text-only "
                  "skeleton route; using the multimodal construction "
                  "(skeleton only: the visual tower stays on meta)",
                  flush=True)
            multimodal = True

    if scope is not None:
        skeleton = scope.build_skeleton(attn_implementation)
        print(f"{log_prefix} source scope {scope.name!r}: layers {list(scope.layers)} "
              f"under {scope.layers_prefix!r}", flush=True)
    else:
        with observe_source_read():
            if original_material:
                pass  # Configuration and profile were read through the owned bootstrap above.
            elif source_authentication is not None:
                from .checkpoint_read_scope import require_single_checkpoint_config
                from .digests import indent2_json_file_bytes
                from .sensitivity_probe import text_only_stage_config

                if not multimodal and _bypass_hf_fp8_module_rewrite(model_path, **authenticated):
                    print(f"{log_prefix} manual meta streaming load avoids HF fp8 "
                          "module rewrite; PrismaQuant will apply weight_scale_inv "
                          "during layer loads", flush=True)
                derived = (authenticated_config if multimodal
                           else text_only_stage_config(authenticated_config, profile=_profile))
                derived = authenticated_config if derived is None else derived
                require_single_checkpoint_config(derived)
                config = streaming_skeleton.load_streaming_config_from_bytes(
                    model_path, indent2_json_file_bytes(derived),
                    trust_remote_code=_profile.trust_remote_code)
            else:
                if multimodal:
                    staged = stage_multimodal(model_path)
                else:
                    staged = stage_text_only(model_path)
                    if _bypass_hf_fp8_module_rewrite(model_path):
                        print(f"{log_prefix} manual meta streaming load avoids HF fp8 "
                              "module rewrite; PrismaQuant will apply weight_scale_inv "
                              "during layer loads", flush=True)
                config = load_streaming_auto_config(model_path, staged, trust_remote_code=_profile.trust_remote_code)
        skeleton = build_streaming_skeleton(config, multimodal=multimodal,
            log_prefix=log_prefix, attn_implementation=attn_implementation)
    skel_base, skel_layers = _get_layer_list(skeleton)
    base_prefix = _resolve_base_prefix(skeleton, skel_base)
    num_layers = len(skel_layers) if scope is None else scope.num_layers

    layers_prefix = f"{base_prefix}.layers." if base_prefix else "layers."
    if scope is not None and layers_prefix != scope.layers_prefix:
        raise RuntimeError(f"source scope {scope.name!r} skeleton puts its layers under "
                           f"{layers_prefix!r}, not {scope.layers_prefix!r}")

    resident_device = 0 if device.type == "cuda" else "cpu"

    os.makedirs(offload_folder, exist_ok=True)
    t0 = time.time()
    print(f"{log_prefix} base_prefix={base_prefix!r}  layers={num_layers}  "
          f"head_resident_on={resident_device}  offload={offload_folder}  "
          f"multimodal={multimodal}", flush=True)

    model = skeleton
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    base_model, layers = _get_layer_list(model)
    source_layers = tuple(range(num_layers))
    if scope is not None:
        # Sparse: only the scope's layers exist, indexed by checkpoint layer.
        source_layers = tuple(scope.layers)
        layers = [layers[str(index)] if index in source_layers else None
                  for index in range(num_layers)]

    profile = original_profile if original_material else _profile
    active_config = original_config if original_material else authenticated_config
    with observe_source_read():
        weight_shard, weight_ckpt = _build_weight_map(
            model_path, multimodal=multimodal, **authenticated,
            **({'profile': profile} if (original_material or source_authentication is not None) else {}),
            **({'live_name': scope.live_name} if scope is not None else {}))
        # Native-FP8 source dequant map. Populated only for checkpoints that
        # ship `.weight_scale_inv` siblings (MiniMax-M2/M2.7, DeepSeek-V3).
        # Empty dict for plain BF16 checkpoints — `_read_layer_to_device`
        # then skips the dequant pass entirely. This map is THE fix for the
        # probe/cost/export mismatch where the streaming loader previously
        # cast fp8 codes to bf16 without applying the 128x128 block scale,
        # leaving every downstream pass operating on raw codes (range ±448)
        # instead of true weights (range ±0.2).
        fp8_scale_inv_map = _build_fp8_scale_inv_map(
            model_path, multimodal=multimodal, **authenticated,
            **({'profile': profile, 'config': active_config}
               if (original_material or source_authentication is not None) else {}))
        fp4_source = declared_fp4_expert_dtype(
            model_path, **({'config': active_config}
                           if (original_material or source_authentication is not None) else {}))
    row_files = frozenset()
    if not source_snapshot_only:
        from .io_engine import ENGINE
        from .row_embedding import bind_row_embeddings
        row_files = bind_row_embeddings(
            model_path, profile, model, weight_shard, weight_ckpt, device, dtype,
            config=active_config if active_config is not None else getattr(profile, "_declared_config", None),
            file_backed_tables=file_backed_tables,
            source_authentication=source_authentication, replica_binding=replica_binding, submit_read=ENGINE.submit)
    expert_packer = _build_expert_packer(model, weight_ckpt)
    concat_merger = _build_concat_merger(model, weight_ckpt)
    resident_demand = window = None
    if resident_resource_check is not None:
        if source_snapshot_only or source_scope is not None or fp4_source:
            raise ValueError("resident source delivery requires a text body without packed FP4")
        resident_demand = _resident_source_demand(
            model, dtype=dtype, heads=_head_prefixes(model, base_prefix),
            layers_prefix=layers_prefix, num_layers=num_layers,
            weight_shard=weight_shard, weight_ckpt=weight_ckpt,
            fp8_scale_inv_map=fp8_scale_inv_map or {},
            pack_experts=expert_packer, merge_concat=concat_merger, resource_probe=resource_probe, device=device)
        window = resident_demand.admit_payload(resident_resource_check, device, num_layers,
                                                "resident_source:before_payload", resource_probe)
        if window is not None and not window.prefetch:
            max_cache_slots = 1
    if source_snapshot_only and (fp8_scale_inv_map or fp4_source):
        raise RuntimeError('selected tensor snapshots require unscaled floating source weights')
    if fp8_scale_inv_map:
        print(f"{log_prefix} fp8 scale_inv map: {len(fp8_scale_inv_map)} "
              f"weights will be dequanted inline at layer-load",
              flush=True)

    prefetch_pool = None
    try:
        if not source_snapshot_only:
            head_pfxs = _head_prefixes(model, base_prefix)
            if sealed_head_tensors is not None:
                check_sealed_selection(
                    select_source_tensors(weight_shard, weight_ckpt, head_pfxs),
                    sealed_head_tensors, what="resident head")
            loaded_head = _materialize(
                model,
                head_pfxs,
                weight_shard,
                weight_ckpt,
                device,
                dtype,
                fp8_scale_inv_map=fp8_scale_inv_map,
                observe_source_read=observe_source_read,
                **authenticated,
            )
            # Weight tying: a `tie_word_embeddings` checkpoint ships no
            # `lm_head.weight`, so `_materialize` above has nothing to install and
            # the head stays on meta — the first `model.lm_head(...)` (probe
            # Phase-2 CE) or `m.weight.to(device)` (cost stage) then dies with
            # "Cannot copy out of meta tensor". Resolve the alias through
            # transformers' own embedding accessors (no name hardcoded: the VL
            # wrapper's `model.language_model.embed_tokens` resolves like the
            # plain `model.embed_tokens`).
            resolve_tied_output_embedding(model, log_prefix=log_prefix)
            _init_rotary_inplace(base_model, device, dtype)
            print(f"{log_prefix} head materialized ({loaded_head} tensors, "
                  f"rotary re-init) in {time.time()-t0:.1f}s", flush=True)

            # Constructor-derived NON-PERSISTENT head buffers (e.g. gemma4_unified's
            # `embed_scale = sqrt(hidden)`) are absent from the checkpoint, so
            # `_materialize` never assigns them and they stay on `meta` — and
            # PrismaQuant suppresses skeleton `_initialize_weights` (prismaquant/__init__),
            # so the modeling's `_init_weights` that would set them never runs. The
            # first forward op (`embed_tokens(ids)` multiplies by `embed_scale`) then
            # faults "Tensor on device meta". Re-create such buffers on `device` from
            # the owning module's retained python scalar (`scalar_<attr>`). Generic
            # (any arch following this pattern); scoped to non-`layers` modules since
            # streaming decoder buffers load per shard. Persistent buffers (e.g.
            # `layer_scalar`) come from the checkpoint and are untouched.
            _meta_fixed = 0
            for _bname, _buf in list(base_model.named_buffers(recurse=True)):
                if _buf is None or not _buf.is_meta or _bname.split(".", 1)[0] == "layers":
                    continue
                _mod_name, _, _attr = _bname.rpartition(".")
                _owner = base_model.get_submodule(_mod_name) if _mod_name else base_model
                if _attr not in getattr(_owner, "_non_persistent_buffers_set", set()):
                    continue  # persistent buffers are loaded from the checkpoint
                _scalar = getattr(_owner, "scalar_" + _attr, None)
                if _scalar is None:
                    continue
                _owner.register_buffer(
                    _attr, torch.tensor(_scalar, device=device, dtype=_buf.dtype),
                    persistent=False)
                _meta_fixed += 1
            _stuck = [n for n, b in base_model.named_buffers(recurse=True)
                      if b is not None and b.is_meta and n.split(".", 1)[0] != "layers"]
            if _stuck:
                raise RuntimeError(
                    f"{log_prefix} head buffers left on meta after materialization "
                    f"(no scalar_ init source): {_stuck[:8]} — extend the "
                    f"non-persistent-buffer sweep in _build_streaming_context")
            if _meta_fixed:
                print(f"{log_prefix} materialized {_meta_fixed} non-persistent head "
                      f"buffer(s) off meta (e.g. embed_scale)", flush=True)

        print(f"{log_prefix} model ready in {time.time()-t0:.1f}s", flush=True)

        print(f"{log_prefix} building install resolvers for {num_layers} layers ...",
              flush=True)
        t_res = time.time()
        install_resolvers = [
            _build_install_resolver(model, f"{layers_prefix}{L}".rstrip("."))
            if L in source_layers else {}
            for L in range(num_layers)
        ]
        print(f"{log_prefix} resolvers built: "
              f"{sum(len(r) for r in install_resolvers)} tensors across "
              f"{num_layers} layers in {time.time()-t_res:.1f}s", flush=True)

        free_bytes = mem_available_bytes()
        # Explicit headroom wins; otherwise use the environment or autoscaler.
        resolved_headroom_gb = cache_headroom_gb
        autoscale_diag = None
        if resolved_headroom_gb is None:
            env_val = os.environ.get("CACHE_HEADROOM_GB")
            if env_val not in (None, "", "auto", "AUTO"):
                resolved_headroom_gb = float(env_val)
            else:
                try:
                    from .autoscale import pick_cache_headroom_gb
                    resolved_headroom_gb, autoscale_diag = pick_cache_headroom_gb(
                        model_path,
                        layers_per_shard=layers_per_shard,
                        nsamples=int(os.environ.get("NSAMPLES", "32")),
                        seqlen=int(os.environ.get("SEQLEN", "1024")),
                    )
                except Exception as e:
                    print(f"{log_prefix} autoscale failed ({e!r}); falling back to 75 GB headroom",
                          flush=True)
                    resolved_headroom_gb = 75.0
        cache_bytes = max(int(free_bytes) - int(resolved_headroom_gb * 1024 ** 3),
                          8 * 1024 ** 3)
        layer_cache = LayerCache(
            max_bytes=cache_bytes,
            max_entries=max_cache_slots,
        )
        # v20 step 3+4: enable dynamic budget with the same headroom reserve
        # used to size the static max. The cache shrinks when host memory
        # tightens (other processes growing, gradient transients) and grows
        # back to static_max when slack returns.
        layer_cache.configure_dynamic_budget(int(resolved_headroom_gb * 1024 ** 3))
        src = "explicit" if autoscale_diag is None else "autoscaled"
        print(f"{log_prefix} layer cache budget={cache_bytes/(1024**3):.1f} GB "
              f"(free={free_bytes/(1024**3):.1f} GB, headroom={resolved_headroom_gb:.1f} GB, "
              f"dynamic_reserve={resolved_headroom_gb:.1f} GB, {src})",
              flush=True)
        if autoscale_diag is not None:
            print(f"{log_prefix}   autoscale: shard_working={autoscale_diag['shard_working_gb']:.1f} GB "
                  f"+ safety={autoscale_diag['safety_gb']:.1f} GB "
                  f"(lps={autoscale_diag['layers_per_shard']})", flush=True)

        with observe_source_read():
            estimated_layer_bytes, layer_bytes = _estimate_layer_cache_bytes(
                weight_shard=weight_shard,
                weight_ckpt=weight_ckpt,
                layers_prefix=layers_prefix,
                num_layers=num_layers,
                target_dtype=dtype,
                fp4_experts=fp4_source,
                tensor_dtypes=_source_tensor_dtypes(model, dtype, concat_merger),
                **authenticated,
            )
        worker_count, worker_src = _auto_prefetch_workers(
            cache_bytes, estimated_layer_bytes, requested=prefetch_workers)
        if max_cache_slots is not None:
            worker_count = min(worker_count, max_cache_slots)
            worker_src = f"{worker_src}, capped by max_cache_slots"
        min_available_bytes, min_available_src = _auto_prefetch_min_available_bytes(
            estimated_layer_bytes, requested=prefetch_min_available_gb)
        cache_slots = (
            int(cache_bytes // estimated_layer_bytes)
            if estimated_layer_bytes > 0 else 0
        )
        memory_slots = 0
        if estimated_layer_bytes > 0:
            memory_slots = max(
                0, int((free_bytes - min_available_bytes) // estimated_layer_bytes))
        print(f"{log_prefix} prefetch auto: workers={worker_count} "
              f"({worker_src}), cache_slots={cache_slots}, "
              f"max_cache_slots={max_cache_slots}, "
              f"memory_slots={memory_slots}, "
              f"est_layer={estimated_layer_bytes/(1024**3):.1f} GB, "
              f"min_avail={min_available_bytes/(1024**3):.1f} GB "
              f"({min_available_src})", flush=True)
        note = _prefetch_widening_note(
            max_cache_slots=max_cache_slots, cache_slots=cache_slots,
            memory_slots=memory_slots, estimated_layer_bytes=estimated_layer_bytes,
            planned_source_window_bytes=planned_source_window_bytes)
        if note is not None:
            print(f"{log_prefix} {note}", flush=True)

        prefetch_pool = ThreadPoolExecutor(
            max_workers=worker_count, thread_name_prefix="prefetch")

        if row_files:
            from .row_embedding import RowEmbedding
            for module in model.modules():
                if isinstance(module, RowEmbedding):
                    module.require_unchanged()
        if source_authentication is not None:
            source_authentication.require_unchanged()

        context = StreamingContext(
            model=model, base_model=base_model, layers=layers,
            layers_prefix=layers_prefix, num_layers=num_layers,
            install_resolvers=install_resolvers,
            weight_shard=weight_shard, weight_ckpt=weight_ckpt,
            layer_cache=layer_cache, prefetch_pool=prefetch_pool,
            device=device, dtype=dtype, offload_folder=offload_folder,
            multimodal=multimodal,
            fp8_scale_inv_map=fp8_scale_inv_map,
            estimated_layer_bytes=estimated_layer_bytes,
            prefetch_workers=worker_count,
            prefetch_min_available_bytes=min_available_bytes,
            expert_packer=expert_packer,
            concat_merger=concat_merger,
            source_snapshot_only=source_snapshot_only,
            source_fp4_experts=fp4_source,
            source_layers=source_layers,
            source_scope=None if scope is None else scope.name,
            **authenticated,
        )
        context.row_files = row_files
        context._resident_source_demand = resident_demand
        context._layer_window = window
        return context
    except BaseException as error:
        if prefetch_pool is not None:
            try:
                prefetch_pool.shutdown(wait=True, cancel_futures=True)
            except BaseException as cleanup_error:
                error.add_note(f"streaming factory shutdown failed: {cleanup_error!r}")
        try:
            _unload(model, [""])
        except BaseException as cleanup_error:
            error.add_note(f"streaming factory release failed: {cleanup_error!r}")
        if row_files:
            from .row_embedding import RowEmbedding
            for module in model.modules():
                if isinstance(module, RowEmbedding):
                    module.close()
        raise


@contextmanager
def _source_context(model_path, *, device, dtype, offload_folder, resource_check, attn_implementation,
                    source_authentication, replica_binding, lookahead, resource_probe=None, file_backed_tables=None):
    """Build the source context with its head resident and its initialization audit begun.

    The context shuts down on exit. On a failure its installed state is released.
    """
    if resource_check is None:
        raise ValueError("resident source loading requires a memory guard")
    device = torch.device(device)
    context = None
    heads = []
    failure = None
    try:
        context = _build_streaming_context(
            model_path, device=device, dtype=dtype, offload_folder=offload_folder,
            cache_headroom_gb=0, layers_per_shard=1, max_cache_slots=1 + lookahead, prefetch_workers=lookahead,
            prefetch_min_available_gb=0, attn_implementation=attn_implementation,
            resident_resource_check=resource_check, source_authentication=source_authentication,
            replica_binding=replica_binding, resource_probe=resource_probe, file_backed_tables=file_backed_tables)
        demand = context._resident_source_demand
        model = context.model
        heads = _head_prefixes(model, _resolve_base_prefix(model, context.base_model))
        for name, value in [*model.named_parameters(remove_duplicate=False),
                            *model.named_buffers(remove_duplicate=False)]:
            if (any(name.startswith(prefix) for prefix in heads)
                    and value.is_floating_point()):
                value.data = value.to(dtype=demand.tensor_dtypes[name])
        value = None
        context.begin_source_initialization_audit()
        yield context, demand
    except BaseException as error:
        failure = error
        raise
    finally:
        if context is not None:
            try:
                context.shutdown()
            except BaseException as error:
                if failure is None:
                    failure = error
                    raise
                failure.add_note(f"resident source shutdown failed: {error!r}")
            finally:
                if failure is not None:
                    try:
                        context.layer_cache.clear()
                        _unload(context.model, [*heads, context.layers_prefix])
                        if context.row_files:
                            from .row_embedding import RowEmbedding
                            for module in context.model.modules():
                                if isinstance(module, RowEmbedding):
                                    module.close()
                    except Exception as error:
                        failure.add_note(f"resident source release failed: {error!r}")


def load_resident_source_model(model_path: str, *, device: torch.device,
                               dtype: torch.dtype, offload_folder: str,
                               resource_check, attn_implementation: str | None = None,
                               requires_grad: bool = False, source_authentication=None, replica_binding=None,
                               prefetch_headroom=None, file_backed_tables=None):
    """Load one admitted resident text model through the source decoder.

    ``resource_check`` is the existing memory guard's required callback.
    Source decoding keeps its declared-grid BF16 arithmetic, then installed
    tensors take the requested dtype and the model's strict dtype plan.
    """
    lookahead = 1 + (prefetch_headroom is not None)
    with _source_context(model_path, device=device, dtype=dtype, offload_folder=offload_folder,
                         resource_check=resource_check, attn_implementation=attn_implementation,
                         source_authentication=source_authentication, replica_binding=replica_binding,
                         lookahead=lookahead, file_backed_tables=file_backed_tables) as (context, demand):
        device = torch.device(device)
        model = context.model
        remaining = sum(demand.final_bytes.values()) - demand.final_bytes["head"]
        prefetched = None
        for position, layer in enumerate(context.source_layers):
            if layer != prefetched:
                remaining_windows = tuple(str(index) for index in context.source_layers[position:])
                label = f"resident_source:before_layer:{layer}"
                demand.admit(resource_check, device, remaining, label, windows=remaining_windows)
                successors = context.source_layers[position+1:position+lookahead]
                prefetched = None
                if successors:
                    ahead = tuple(map(str, successors))
                    if sum(demand._window_transients(ahead)) <= prefetch_headroom():
                        demand.admit(resource_check, device, remaining, label, windows=remaining_windows, prefetch=ahead)
                        prefetched, = successors
                context.schedule_prefetch(layer)
                if prefetched is not None:
                    context.schedule_prefetch(prefetched)
            context.install(layer, require_prefetched=True, prefetch_following=False,
                            resident_tensor_dtypes=demand.tensor_dtypes)
            remaining -= demand.final_bytes[str(layer)]
        model._prismaquant_resident_source_initialization = context.source_initialization_contract()
        resource_check("resident_source:complete")
        model.requires_grad_(requires_grad)
    return model


@contextmanager
def streamed_source_model(model_path: str, *, device: torch.device, dtype: torch.dtype, offload_folder: str,
                          resource_check, resource_probe, attn_implementation: str | None = None,
                          source_authentication=None, replica_binding=None, file_backed_tables=None):
    """The source model with its head resident and one decoder layer installed at a time.

    Yields ``(model, install, release, attest, window, inflight)``. The guard admits
    the head and one or two decoder layers. ``install(layer, ahead)`` uses the
    source cache. Only a two-layer window can prefetch ``ahead``. If the live
    probe declines it, the layer loads at its own install. ``release(layer)``
    unloads it. ``window`` gives the device and host bytes of the admitted layers
    and their largest decode transients. ``attest()`` refuses when a source
    file changed since the model opened, and returns the initialization contract
    once a walk has installed every layer. ``inflight()`` gives the device and
    host charges for a pending prefetch, including its decode workspace.
    """
    from .file_identity import file_stat_signature

    with _source_context(model_path, device=device, dtype=dtype, offload_folder=offload_folder,
                         resource_check=resource_check, attn_implementation=attn_implementation,
                         source_authentication=source_authentication, replica_binding=replica_binding,
                         lookahead=1, resource_probe=resource_probe, file_backed_tables=file_backed_tables) as (context, demand):
        window = context._layer_window

        def admit(layer, label, check=resource_check):
            return demand.admit(check, torch.device(device), demand.final_bytes[str(layer)], label,
                                windows=(str(layer),))

        ahead_of = []

        def inflight():
            with context._inflight_lock:
                future = context._inflight.get(ahead_of[0]) if ahead_of else None
            if future is None or future.done():
                return 0, 0
            key = str(ahead_of[0])
            cpu, dev = demand._window_transients((key,))
            return demand.final_bytes[key] + dev, cpu

        def install(layer, ahead=None):
            admit(layer, f"streamed_source:before_layer:{layer}")
            if window.prefetch:
                context.schedule_prefetch(layer)
            context.install(layer, require_prefetched=window.prefetch, prefetch_following=False,
                            resident_tensor_dtypes=demand.tensor_dtypes)
            if not window.prefetch:
                return
            label = f"streamed_source:ahead_of_layer:{layer}"
            if ahead is not None and not admit(ahead, label, resource_probe()):
                print(f"[streaming] no room to prefetch layer {ahead} beside layer {layer}: it loads at its install",
                      flush=True)
                ahead = None
            ahead_of[:] = [ahead] if ahead is not None else []
            if ahead is not None:
                admit(ahead, label)
                context.schedule_prefetch(ahead)

        row_tables = []
        if context.row_files:
            from .row_embedding import RowEmbedding
            row_tables = [module for module in context.model.modules() if isinstance(module, RowEmbedding)]
        files = sorted({*context.weight_shard.values(), *context.row_files})
        signatures = {path: file_stat_signature(os.stat(path)) for path in files}

        def attest():
            changed = [path for path, signature in signatures.items() if file_stat_signature(os.stat(path)) != signature]
            if changed:
                raise RuntimeError(f"teacher source files changed between sweeps: {changed[:3]}")
            for table in row_tables:
                table.require_unchanged()
            if source_authentication is not None:
                with context._inflight_lock:
                    pending = list(context._inflight.values())
                for future in pending:
                    future.result()
                source_authentication.require_unchanged()
            return context.source_initialization_contract()

        context.model.requires_grad_(False)
        try:
            yield context.model, install, context.unload, attest, window, inflight
        finally:
            for table in row_tables:
                table.close()
