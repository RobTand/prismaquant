"""Capture the fit Hessians consumed by the PACT wire and arm exporters."""
from collections import defaultdict
from concurrent.futures import Future, wait
from contextlib import ExitStack, closing, contextmanager, nullcontext
from contextvars import Context
from dataclasses import asdict
import errno
import fcntl
from functools import partial
from importlib.metadata import version
from inspect import getclosurevars, unwrap
from itertools import batched
from math import inf, isfinite, prod
import os
from pathlib import Path
from shutil import disk_usage
import sys
from tempfile import TemporaryFile
from threading import Lock
from types import CodeType, SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import patch
import warnings
from weakref import ref

import numpy as np
import torch
from torch.nn.modules import module as nn_module
from safetensors import safe_open

from . import grouped_experts, tessera_calibration_cache as cache
from .activation_cache_io import SerializedEntryDigest, bounded_cpu_float32_isfinite, release_activation_cache_file_pages, write_activation_cache_entry
from .campaign_tier_store import hca_binder
from .commingling_receipt import expert_role_indices
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256digest, indent2_json_file_bytes
from .dev_mode import CERTIFIED_VALUE, DEV_MODE_ENV
from .file_identity import file_stat_signature
from .exact_activation_contract import activation_cache_filename
from .io_engine import ENGINE
from .layer_major import auxiliary_bytes, decoder_output, tail_logits
from .layer_streaming import _get_layer_list
from .memory_management import ResourceRefusal, capability, pinned_allocation_bytes, reserve_allocation
from .model_profiles import profile_from_config
from .mtp_draft import mtp_draft_hidden
from .pact_campaign_io import INDEX, campaign_experts, campaign_fit_draw, campaign_json, require_hessian_source, require_spark_host, captured_trace, measured_environment, pin, pinned_snapshot, read_pin, require, routed_hessian_policy, write
from .pact_campaign_fisher import FisherFold, FisherShard, OutputFisher, _token_chunks, check_logit_mask, draw_sizes, host_copy
from .pact_campaign_plan import producer_blocks
from .pact_planning_contracts import completion_logit_mask, stage1_token_scope
from .pact_campaign_probe import block_projections, campaign_capture_guard, capture_teacher, native_teacher, projection_taps, require_fit_routes
from .source_read_plan import read_artifact_header, source_descriptor
from .streaming_initialization import _prefix_layer_index
from .staged_tier_policy import policy_is_active
from .calibration_replicas import ReplicaStop, check_replicas, fp32_gram, replica_devices, replica_windows, scratch_shares
from .vendored import registered_vendored_roots

FINITE_SCRATCH_BYTES = 1 << 20
MOE_HESSIAN_BUDGET = 1 << 30
_GATE_UP = (("gate_proj", "up_proj"), ("w1", "w3"))
_SIBLING_FAMILIES = (*_GATE_UP, ("q_proj", "k_proj", "v_proj"))
_SIBLING_ROLES = {role: family for family in _SIBLING_FAMILIES for role in family}


class Replica(NamedTuple):
    """One whole model on its own device. Each original batch runs whole on one replica."""
    model: Any
    fit: torch.Tensor
    roster: dict
    traces: dict
    guard: Any
    stream: Any = None


def _load_contract(model, replicas):
    contract = model._prismaquant_resident_source_initialization
    require(all(r.model._prismaquant_resident_source_initialization == contract for r in replicas),
            "fit replicas loaded different source state")
    return contract


def _sibling_groups(widths):
    groups = defaultdict(list)
    for name, cols in widths.items():
        parent, _, role = name.rpartition(".")
        if family := _SIBLING_ROLES.get(role):
            groups[parent, family, cols].append(name)
    return [tuple(names) for names in groups.values() if len(names) > 1]


def _clone_file(destination, source):
    try:
        fcntl.ioctl(destination.fileno(), 0x40049409, source.fileno())  # FICLONE
        return True
    except OSError as error:
        if error.errno not in (errno.EOPNOTSUPP, errno.ENOTTY, errno.EXDEV, errno.EINVAL, errno.ENOSYS):
            raise
        return False


def _fit_disk(output, required, keys, units, shapes=None):
    """Require a successful clone on the destination for every saving in the plan."""
    free = disk_usage(output).free
    if free >= required:
        return set()
    full = required
    shared = set()
    # Leave both partial end blocks and all activation rows in the disk reservation.
    edges = 2 * max(os.statvfs(output).f_bsize, 1 << 20)
    widths = {name: units[name]["cols"] if name in units else shapes[key][1]
              for name, key in keys.items() if name in units or shapes is not None}
    for names in _sibling_groups(widths):
        saving = 4 * widths[names[0]]**2 - edges
        if saving > 0 and len({units.get(n, {}).get("expert") for n in names}) == 1:
            shared.update(keys[n] for n in names[1:])
            required -= (len(names) - 1) * saving
    if free >= required:
        with TemporaryFile(dir=output) as src, TemporaryFile(dir=output) as dst:
            src.write(bytes(4096))
            src.flush()
            if _clone_file(dst, src):
                return shared
    raise ValueError(f"insufficient disk space for fit Hessians: need {full} bytes or {required} with shared Grams")


def _moe_hessian_budget(spec, width):
    # One untiled expert needs four FP64 planes and one FP32 result.
    minimum = 36 * width**2
    budget = spec.get("moe_hessian_budget_bytes", max(MOE_HESSIAN_BUDGET, minimum))
    require(type(budget) is int and budget > 0 and budget >= minimum,
            f"moe_hessian_budget_bytes at width {width} needs {minimum} bytes")
    return budget


def _fit_preflight(source, plan, groups, spec, output):
    """Size the selected producer units from the pinned plan and checkpoint headers."""
    header = read_artifact_header(source)
    config = campaign_json((Path(source) / "config.json").read_bytes())
    require(isinstance(config, dict), "invalid checkpoint config.json")
    def logical_shape(tensor):
        return list(source_descriptor(tensor, header, config).logical_shape)

    keys, shapes, filenames = {}, {}, set()
    routed = 0
    for members in groups:
        for member in members:
            unit = plan["expert_units"].get(member)
            tensor = unit["tensor"] if unit else plan["source_keys"][member]
            key = tensor.removesuffix(".weight")
            filename = activation_cache_filename(key)
            shape = [unit["rows"], unit["cols"]] if unit else logical_shape(tensor)
            require(len(shape) == 2 and all(type(n) is int and n > 0 for n in shape),
                    f"invalid Hessian projection shape for {key}")
            if unit:
                if "source_tensor" in unit:
                    logical = logical_shape(unit["source_tensor"])
                    axis = -2 if unit["source_slice"]["transpose"] else -1
                    require(len(logical) >= 2 and logical[axis] == shape[1], f"source input width differs for {key}")
                if unit.get("group") == "w13" or _SIBLING_ROLES.get(member.rpartition(".")[2]) in _GATE_UP:
                    routed = max(routed, shape[1])
            require(member not in keys and key not in shapes and filename not in filenames,
                    f"duplicate capture unit or filename for {key}")
            keys[member], shapes[key] = key, shape
            filenames.add(filename)
    require(keys, "empty Hessian unit roster")
    if routed_hessian_policy(spec):
        _moe_hessian_budget(spec, routed)
    elif plan.get("stacks"):
        warnings.warn("MoE Hessian capture without moe_hessian_eps accumulates unweighted gate/up Grams from each "
                      "expert's routed rows. Set moe_hessian_eps='default' (0.10) or an explicit blend fraction.",
                      stacklevel=2)
    rows = spec.get("max_act_rows", 1)
    sizes = [_fit_entry_bytes(cols, rows) for _, cols in shapes.values()]
    largest = _write_bytes(max(cols for _, cols in shapes.values()), rows)
    limit = spec.get("hessian_write_budget_bytes", max(1 << 30, largest))
    require(type(limit) is int and limit >= largest, f"hessian_write_budget_bytes needs {largest} bytes")
    required = sum(sizes) + max(sizes) + (64 << 20)
    if _fisher_requested(spec):
        required += sum(8 * n for n, _ in shapes.values())
    return keys, shapes, limit, _fit_disk(output, required, keys, plan["expert_units"], shapes)


def _capture_roster(plan, blocks, profile, modules, keys, shapes):
    layer_prefix = profile.live_to_recipe_name(profile.body_layer_prefix() + ".")
    layers = defaultdict(list)
    for block in blocks:
        name = block["module"]
        layer = block.get("layer_index", _prefix_layer_index(name, layer_prefix))
        weights, dense, packed = block_projections(plan, block, block["members"], modules, profile)
        for member, weight in weights.items():
            key = keys[member]
            require(list(weight.shape) == shapes[key], f"live weight shape differs for {key}")
        layers[layer if layer is not None else name].append((dense, packed))
    return layers


def _fit_route_tensors(plan, spec, base, output, fit, modules):
    if not plan["stacks"]:
        return {}
    ref = captured_trace(plan, spec, base)
    traces = {}
    with pinned_snapshot(pin(base, ref).path, ref["sha256"], "routing trace", output) as path:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name, stack in plan["stacks"].items():
                prefix = f"fit.layers.{stack['layer']}."
                ids, weights = (handle.get_tensor(prefix + key).to(fit.device, copy=True) for key in ("topk_ids", "topk_weights"))
                require(ids.ndim == 3 and ids.shape == weights.shape and ids.shape[:2] == fit.shape,
                        f"routing trace shape differs for {name}")
                traces[modules[name]] = ids, weights
    return traces


def _check_input_gram(gram, where):
    require(isinstance(gram, torch.Tensor) and gram.is_floating_point()
            and gram.ndim == 2 and gram.shape[0] == gram.shape[1]
            and gram.shape[0] > 0 and bool(torch.isfinite(gram).all())
            and bool(torch.allclose(gram, gram.T)) and bool((gram.diagonal() >= 0).all()), where)


def token_weighted_gram(activations, weights):
    """Accumulate ``sum_t weights_t x_t x_t^T`` in FP64 for nonnegative per-token weights."""
    require(isinstance(activations, torch.Tensor) and isinstance(weights, torch.Tensor)
            and activations.is_floating_point() and weights.is_floating_point()
            and activations.ndim >= 2 and weights.shape == activations.shape[:-1]
            and activations.shape[-1] > 0 and bool(torch.isfinite(activations).all())
            and bool(torch.isfinite(weights).all()) and bool((weights >= 0).all()),
            "token_weighted_gram requires finite activations and matching nonnegative weights")
    cols = activations.shape[-1]
    x = activations.detach().reshape(-1, cols).double()
    w = weights.detach().reshape(-1).double()
    if x.shape[0] == 0:
        return torch.zeros((cols, cols), dtype=torch.float32, device=activations.device)
    gram = (x * w[:, None]).T @ x
    return (0.5 * (gram + gram.T)).float()


def damped_gradient_gram(uniform_gram, gradient_gram, *, blend=0.5):
    """Trace-matched blend ``(1 - blend) H_all + blend * (tr(H_all) / tr(H_grad)) H_grad`` in FP64."""
    require(not isinstance(blend, bool) and isinstance(blend, (int, float))
            and isfinite(blend) and 0.0 <= float(blend) <= 1.0,
            "damped_gradient_gram blend must lie in [0, 1]")
    _check_input_gram(uniform_gram, "uniform_gram must be a finite symmetric PSD-diagonal matrix")
    _check_input_gram(gradient_gram, "gradient_gram must be a finite symmetric PSD-diagonal matrix")
    require(uniform_gram.shape == gradient_gram.shape, "damped_gradient_gram shape mismatch")
    u = uniform_gram.detach().double()
    g = gradient_gram.detach().double()
    tr_u, tr_g = float(u.diagonal().sum().item()), float(g.diagonal().sum().item())
    if float(blend) == 0.0 or tr_g == 0.0:
        return (0.5 * (u + u.T)).float()
    require(tr_u > 0.0, "damped_gradient_gram requires positive uniform_gram trace when blend > 0")
    out = (1.0 - float(blend)) * u + float(blend) * g * (tr_u / tr_g)
    return (0.5 * (out + out.T)).float()


class _FitGram:
    def __init__(self, cols=None):
        self.cols = cols
        self.hessian = self.maximum = None
        self.prefix = []
        self.count = self.visits = 0

    def accumulate(self, x, max_rows, *, shared=False, row_mask=None):
        cols = x.shape[-1]
        if self.cols is None:
            self.cols = cols
        require(cols == self.cols, f"capture input width differs: expected {self.cols}, got {cols}")
        self.visits += 1
        rows = x.reshape(-1, cols).to(torch.float32)
        if row_mask is not None:
            mask = row_mask.reshape(-1).to(device=rows.device)
            require(mask.dtype == torch.bool and mask.shape == (rows.shape[0],),
                    "input Gram row_mask shape differs from capture rows")
            rows = rows[mask]
        if not rows.shape[0]:
            return
        gram = fp32_gram(rows)
        if self.hessian is None:
            self.hessian = gram
            self.maximum = rows.abs().amax()
        else:
            # A sibling can still need the sum from the previous visit.
            if shared:
                self.hessian = torch.add(self.hessian, gram, out=gram)
            else:
                self.hessian += gram
            self.maximum = torch.maximum(self.maximum, rows.abs().amax())
        room = max_rows - self.count
        if room > 0:
            self.prefix.append(rows[:room].to(device="cpu", copy=True))
        self.count += rows.shape[0]

    def capture_head(self, max_rows, *args, row_mask=None, **kwargs):
        x, = args or tuple(kwargs.values())
        self.accumulate(x, max_rows, row_mask=row_mask)
        return x[..., :1]

    def host_tensors(self):
        cols = self.cols
        if self.count == 0:
            return torch.zeros((cols, cols), dtype=torch.float32), torch.empty((0, cols), dtype=torch.float32), 0.0
        return self.hessian.cpu().contiguous(), torch.cat(self.prefix).cpu().contiguous(), float(self.maximum)

    def staged_tensors(self):
        """Start the pinned copies on a discrete device. The writer calls the result, which waits for their event."""
        if self.count == 0:
            return self.host_tensors
        ready, prefix = host_copy([self.hessian, self.maximum]), self.prefix

        def finish():
            hessian, maximum = ready()
            return hessian.contiguous(), torch.cat(prefix).contiguous(), float(maximum)
        return finish

    def merge(self, part, max_rows, device):
        """Add the next forward. One product per visit in serial order keeps the serial FP32 sum."""
        require(part.cols == self.cols and part.visits <= 1,
                f"a replicated fit needs one visit per forward and one width, not {part.visits} of {part.cols}")
        self.visits += part.visits
        if not part.count:
            return
        if self.hessian is None:
            self.hessian, self.maximum = (t.to(device, copy=True) for t in (part.hessian, part.maximum))
        else:
            self.hessian += part.hessian.to(device)
            self.maximum = torch.maximum(self.maximum, part.maximum.to(device))
        room = max_rows - self.count
        if room > 0:
            held = torch.cat(part.prefix)
            self.prefix.append(held if len(held) <= room else held[:room].clone())  # A view would keep the cut rows.
        self.count += part.count

    def fork(self):
        """A separate total for one sibling whose inputs stop agreeing."""
        other = _FitGram(self.cols)
        other.hessian, other.maximum = (None if t is None else t.clone() for t in (self.hessian, self.maximum))
        other.prefix, other.count, other.visits = list(self.prefix), self.count, self.visits
        return other


def _fold_fit(parts, max_rows, device):
    """Fold per-batch ``(grams, observations)`` in batch order. Siblings stay shared only while every batch shares."""
    total, observed = None, None
    for grams, rows in parts:
        if total is None:
            total = {names: _FitGram(gram.cols) for names, gram in grams.items()}
            observed = [[] for _ in rows]
        require({n for names in total for n in names} == {n for names in grams for n in names},
                "fit replicas differ in their unit roster")
        for names in [names for names in total if names not in grams and len(names) > 1]:
            gram = total.pop(names)
            total.update({(name,): gram.fork() for name in names})
        for names, gram in grams.items():
            for key in [names] if names in total else [(name,) for name in names]:
                total[key].merge(gram, max_rows, device)
        for kept, more in zip(observed, rows, strict=True):
            kept.extend(tuple(t.to(device) for t in row) for row in more)
        grams = rows = gram = more = None  # The next window must not start beside this result.
    return total, observed


def _same_fit(a, b):
    def same(x, y):
        return x is y or torch.equal(x.view(torch.int32), y.view(torch.int32))
    return ((a.visits, a.count) == (b.visits, b.count)
            and same(a.hessian, b.hessian) and same(a.maximum, b.maximum)
            and len(a.prefix) == len(b.prefix) and all(map(same, a.prefix, b.prefix)))


class _DenseStreams:
    """Keep one cumulative Gram per verified family between visits."""

    def __init__(self, dense):
        widths = {name: mod.weight.shape[1] for name, mod in dense.items()}
        self.groups = _sibling_groups(widths)
        self.siblings = {n: group for group in self.groups for n in group}
        self.pending, self.different = {}, set()
        self.extra = 0

    def gram_bytes(self, widths, tokens):
        copies = {(n,) for group in self.groups for n in group[1:]}
        # One input snapshot detects alias writes that do not change the version.
        self.snapshot = 4 * tokens * max((widths[n] for n in copies), default=0)
        return sum(4 * c**2 for n, c in widths.items() if n not in copies) + self.snapshot

    def reserve(self, guard, label, charge):
        reserve_allocation(guard.check, label, **charge)
        self.charge = charge
        self.check = guard.check
        self.fits = guard.reservation_probe() if self.groups and hasattr(guard, "reservation_probe") else None

    def _extend(self, size):
        self.extra += size
        if self.fits:
            if not reserve_allocation(self.fits, "separate sibling Grams", cpu_bytes=self.charge["cpu_bytes"],
                                      device_bytes=self.charge["device_bytes"] + self.extra):
                raise ResourceRefusal("insufficient memory for separate sibling Grams")
        else:
            reserve_allocation(self.check, "separate sibling Grams", device_bytes=size)

    def observe(self, name, x, grams, max_rows, *, row_mask=None):
        gram = grams[(name,)]
        names = self.siblings.get(name)
        gram.accumulate(x.detach(), max_rows, shared=bool(names), row_mask=row_mask)
        if not names or names in self.different:
            return
        if names not in self.pending and not x.is_inference():
            # The pass includes two scratch Grams. Interleaved families need another old sum and input.
            extra = 4 * gram.cols**2 + x.nbytes if self.pending else max(0, x.nbytes - self.snapshot)
            if extra:
                self._extend(extra)
            self.pending[names] = ref(x), x._version, x.data_ptr(), x.detach().clone(), gram, {name}, extra
            return
        if names in self.pending:
            original, version, ptr, rows, first, seen, extra = self.pending[names]
            if (name not in seen and original() is x and version == x._version and ptr == x.data_ptr()
                    and torch.equal(rows, x) and _same_fit(first, gram)):
                gram.hessian = first.hessian
                seen.add(name)
                if len(seen) == len(names):
                    del self.pending[names]
                    self.extra -= extra
                return
            del self.pending[names]
            self.extra -= extra
        self.different.add(names)
        self._extend((len(names) - 1) * 4 * gram.cols**2)

    def combine(self, grams):
        for names in self.groups:
            if names in self.different or names in self.pending:
                continue
            first, *others = (grams[(n,)] for n in names)
            if all(_same_fit(first, g) for g in others):
                for name in names:
                    del grams[(name,)]
                grams[names] = first
        self.pending.clear()
        return grams


class _PackedFitRows:
    """Replay the default SiLU expert GEMMs in the exact routed row order."""

    def __init__(self, module, groups, trace_ids, grams, max_rows, *, batches=None):
        """``batches`` gives the rows of ``trace_ids`` in each forward: one sequence each by default."""
        self.module, self.groups, self.grams, self.max_rows = module, groups, grams, max_rows
        self.dispatch = iter(self._dispatch(trace_ids.cpu().split(1 if batches is None else batches), module.num_experts))

    @staticmethod
    def _dispatch(forwards, experts):
        for ids in forwards:
            slots = ids.flatten(0, -2).T.flatten()
            counts = slots.bincount(minlength=experts + 1).tolist()
            order = slots.argsort(stable=True)
            yield counts, order

    def __call__(self, routes, hidden_states, top_k_index, top_k_weights):
        require_fit_routes(top_k_index, top_k_weights, routes)
        experts = self.module
        counts, order = next(self.dispatch)
        require(order.numel() == top_k_index.numel(), "packed fit rows differ from this forward's batch")
        order = order.to(hidden_states.device)
        positions, tokens = order.div(hidden_states.shape[0], rounding_mode="floor"), order % hidden_states.shape[0]
        result = torch.zeros_like(hidden_states)
        start = 0
        for expert, count in enumerate(counts[:experts.num_experts]):
            if count == 0:
                continue
            end = start + count
            i, k = tokens[start:end], positions[start:end]
            x = hidden_states[i]
            gate, up = torch.nn.functional.linear(x, experts.gate_up_proj[expert]).chunk(2, dim=-1)
            z = experts.act_fn(gate) * up
            y = torch.nn.functional.linear(z, experts.down_proj[expert]) * top_k_weights[i, k, None]
            result.index_add_(0, i, y.to(result.dtype))
            for parent, rows in (("gate_up_proj", x), ("down_proj", z)):
                if names := self.groups.get(parent, {}).get(expert):
                    self.grams[names].accumulate(rows, self.max_rows)
            start = end
        return result

def _lookup_fanout(table, config):
    def dimension(*names, default=1):
        for source in (table, config):
            value = max(int(getattr(source, name, 0) or 0) for name in names)
            if value > 0:
                return value
        return default

    if lookups := dimension("lookup_fanout", default=0):
        return lookups
    heads = dimension("heads_per_ngram", "engram_n_heads")
    size = dimension("ngram_size", "engram_max_ngram_size")
    width = dimension("ple_embed_dim", "engram_head_dim", "hidden_size")
    return max(heads * size, (width + table.embedding_dim - 1) // table.embedding_dim)


def _row_lookup_workspace_bytes(model, text_config, seq_len):
    from .row_embedding import RowEmbedding

    cpu_bytes = device_bytes = 0
    for table in model.modules():
        if not isinstance(table, RowEmbedding):
            continue
        scale_cols = getattr(table, "scale_cols", 0)
        scale_bytes = scale_cols * table.scale_dtype.itemsize if scale_cols else 0
        src_bytes = table.embedding_dim * table.source_dtype.itemsize + scale_bytes
        dst_elem = table.weight.element_size()
        ids_count = seq_len * _lookup_fanout(table, text_config)
        unique_rows = min(table.num_embeddings, ids_count)
        unique_index_bytes = unique_rows * 8
        # Host phase 1: ids.detach().cpu() plus torch.unique(sorted=True, return_inverse=True)
        # sort buffers, inverse indices, and unique row IDs.
        sort_peak = 5 * ids_count * 8 + unique_index_bytes
        # Host phase 2: ids/inverse/unique tensors, contiguous source-dtype row buffer,
        # plus unique.tolist() and worst-case scattered read-span tuples in RowEmbedding.forward.
        span_overhead = unique_rows * 256 + len(table.parts) * 256
        read_peak = (
            unique_rows * src_bytes
            + 2 * ids_count * 8
            + unique_index_bytes
            + span_overhead
        )
        cpu_bytes += max(sort_peak, read_peak)
        # The gathered output no longer needs the scales for the unique source rows.
        device_bytes += (unique_rows + ids_count) * table.embedding_dim * dst_elem + ids_count * 8 + unique_rows * scale_bytes
    return cpu_bytes, device_bytes


def _resolved_expert_backend(module):
    """Return the effective Transformers expert backend name and registry callable."""
    from transformers.integrations import moe

    backend = getattr(getattr(module, "config", None), "_experts_implementation", None)
    impl = moe.ALL_EXPERTS_FUNCTIONS.get(backend)
    if impl is moe.grouped_mm_experts_forward:
        return "grouped_mm", impl
    if impl is moe.batched_mm_experts_forward:
        return "batched_mm", impl
    if backend == "eager" and impl is None:
        return "eager", None
    return None, impl


def _native_packed_fit_rows(module, forward, backend, expected_impl, groups, grams, max_rows,
                            routes, hidden_states, top_k_index, top_k_weights):
    """Capture input rows in the order used by the native matrix operations."""
    from transformers.integrations import moe

    require_fit_routes(top_k_index, top_k_weights, routes)
    grouped = backend == "grouped_mm"
    operation = "_grouped_linear" if grouped else "_batched_linear"
    impl_name = "grouped_mm_experts_forward" if grouped else "batched_mm_experts_forward"
    linear = getattr(moe, operation)
    base_get = moe.ALL_EXPERTS_FUNCTIONS.get_interface
    config_backend = getattr(getattr(module, "config", None), "_experts_implementation", None)
    require(moe.ALL_EXPERTS_FUNCTIONS.get(config_backend) is expected_impl,
            f"unexpected {backend} experts implementation")
    parent_order = ("gate_up_proj", "down_proj")
    parent_index = 0
    active_ids = None
    foreign_depth = 0
    seen_parents = set()
    seen_slots = 0
    outer_slots = top_k_index.numel()

    def capture(x, weight, *args, **kwargs):
        nonlocal parent_index
        if foreign_depth:
            return linear(x, weight, *args, **kwargs)
        require(active_ids is not None, f"cannot establish {backend} expert row ownership")
        require(parent_index < len(parent_order), f"unexpected {backend} linear call count")
        parent = parent_order[parent_index]
        parent_index += 1
        seen_parents.add(parent)
        experts = groups.get(parent, {})
        if experts:
            if grouped:
                require(weight is getattr(module, parent),
                        f"{backend} weight differs from {parent}")
                offsets = [0, *args[0].tolist()]
                for expert, names in experts.items():
                    grams[names].accumulate(x[offsets[expert]:offsets[expert + 1]], max_rows)
            else:
                require(len(x) == len(active_ids),
                        "batched expert row count differs from routing ids")
                for expert, names in experts.items():
                    grams[names].accumulate(x[active_ids == expert], max_rows)
        return linear(x, weight, *args, **kwargs)

    def dispatch(self, hidden_states, top_k_index, top_k_weights):
        nonlocal active_ids, foreign_depth, parent_index, seen_slots
        if self is not module:
            foreign_depth += 1
            try:
                return expected_impl(self, hidden_states, top_k_index, top_k_weights)
            finally:
                foreign_depth -= 1
        require(active_ids is None, f"nested {backend} expert dispatch")
        flat_ids = top_k_index.reshape(-1)
        require(flat_ids.numel() == 0
                or (int(flat_ids.min()) >= 0 and int(flat_ids.max()) < module.num_experts),
                f"inner {backend} routing ids out of bounds")
        active_ids = flat_ids
        parent_index = 0
        seen_slots += flat_ids.numel()
        try:
            return expected_impl(self, hidden_states, top_k_index, top_k_weights)
        finally:
            active_ids = None

    def get_interface(impl, default):
        fn = base_get(impl, default)
        return dispatch if fn is expected_impl else fn

    with (patch.object(moe, operation, capture),
          patch.object(moe, impl_name, dispatch),
          patch.object(moe.ALL_EXPERTS_FUNCTIONS, "get_interface", get_interface)):
        out = forward(hidden_states, top_k_index, top_k_weights)
    require(seen_slots == outer_slots and set(groups) <= seen_parents,
            f"native {backend} forward did not establish captured expert row ownership")
    return out


class _RoutedFit:
    """Stream each layer's gate/up Hessians to the canonical entry writer."""

    def __init__(self, spec, writes, module_names, *, inflight=None):
        try:
            from tessera.moe_hessian_streaming import stream_layer
        except ImportError as error:
            raise ValueError("moe_hessian_eps requires Tessera moe_hessian_streaming") from error
        self.stream = stream_layer
        self.eps = routed_hessian_policy(spec)["moe_hessian_eps"]
        self.spec = spec
        self.writes, self.names = writes, module_names
        self.inflight = inflight if inflight is not None else lambda: (0, 0)
        self.receipts = {}

    def workspace(self, modules, tokens):
        widths = [module.gate_up_proj.shape[-1] for module in modules]
        return _moe_hessian_budget(self.spec, max(widths)) + 4 * tokens * sum(widths)

    def write_layer(self, module, groups, observations, max_rows):
        experts, _, width = module.gate_up_proj.shape
        name = self.names[module]
        require(groups.keys() == set(range(experts)) and observations and name not in self.receipts, f"incomplete routed input capture at {name}")
        def replay():
            for x, index, mass in observations:
                require(index.shape == mass.shape and index.ndim == 2 and len(index) == len(x),
                        f"routing rows differ from inputs at {name}")
                require(index.dtype in (torch.int32, torch.int64) and (index >= 0).all() and (index < experts).all()
                        and mass.is_floating_point() and torch.isfinite(mass).all() and (mass >= 0).all(),
                        f"invalid routed expert slots at {name}")
                yield x, mass.new_zeros((len(x), experts)).scatter_add_(1, index.long(), mass)
        # The gate/up input population contains every layer token, including zero-weight observations.
        count = sum(len(x) for x, _, _ in observations)
        charge = _write_bytes(width, min(max_rows, count))
        # The teacher, input history and down Grams are now resident. Admit growth
        # with the writer window, the CPU digest and Tessera's FP64 batch copies.
        floor = _moe_hessian_budget(self.spec, width)
        budgets = [floor]
        if "moe_hessian_budget_bytes" not in self.spec and self.writes.capability.kind == "cuda":
            full = max(floor, (28 + 8 * experts) * width**2)
            budgets = sorted({floor, *(min(n << 30, full) for n in (16, 8, 4, 2) if n << 30 > floor)}, reverse=True)
        batch = max(len(x) for x, _, _ in observations)
        cuda = observations[0][0].is_cuda
        if cuda:
            torch.cuda.empty_cache()
        pending_device, pending_cpu = self.inflight()
        budget = self.writes.reserve([charge] * experts, budgets=budgets,
            cpu_bytes=pending_cpu + 8 * batch * max(width, experts),
            device_bytes=pending_device + 8 * batch * (3 * width + 2 * experts + 2))
        prefix = []
        room = max_rows
        for x, _, _ in observations:
            if room > 0:
                prefix.append(x[:room].float().cpu())
                room -= len(prefix[-1])
        inputs = torch.cat(prefix)
        del prefix
        maximum = float(torch.stack([x.abs().amax() for x, _, _ in observations]).max())
        def sink(expert, hessian):
            self.writes.submit(groups[expert], count, charge, lambda: (hessian.cpu(), inputs, maximum))
        try:
            receipt = self.stream(replay, width=width, experts=experts, sink=sink, eps=self.eps,
                                  budget_bytes=budget, device=observations[0][0].device)
        finally:
            if cuda:
                torch.cuda.empty_cache()
        self.receipts[name] = asdict(receipt)


def _fit_plan(model, fit, chunk, traces, max_rows, batches, routed, replay):
    dense, packed = {}, {}
    for layer in chunk:
        for projections, stack in layer:
            dense.update(projections)
            if stack is not None:
                module, groups = stack
                require(module in traces, "packed stack lacks a fit routing trace")
                for parent, experts in groups.items():
                    packed.setdefault(module, {}).setdefault(parent, {}).update(experts)

    streamed = {m: parents.pop("gate_up_proj") for m, parents in packed.items()
                if routed is not None and "gate_up_proj" in parents}
    widths = {(name,): module.weight.shape[1] for name, module in dense.items()}
    widths.update((siblings, getattr(module, parent).shape[-1]) for module, stack in packed.items()
                  for parent, experts in stack.items() for siblings in experts.values())
    widest = max(widths.values(), default=1)
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config)
    head = getattr(model, "lm_head", None)
    vocab = max(int(getattr(text_config, "vocab_size", 0) or 0), getattr(head, "out_features", 0))

    tokens = max(map(len, batches)) * fit.shape[1]  # one forward's rows; the Grams are charged once
    forward_workspace = 4 * tokens * (widest if replay else max(vocab, widest))
    streams = _DenseStreams(dense)
    hessian_bytes = streams.gram_bytes(widths, tokens)
    prefix_bytes = sum(4 * cols * max_rows for cols in widths.values())
    workspace_bytes = 4 * widest * (2 * widest + tokens) + forward_workspace
    if streamed:
        workspace_bytes += routed.workspace(streamed, fit.numel())
    row_cpu_bytes, row_device_bytes = _row_lookup_workspace_bytes(model, text_config, tokens)
    charge = dict(cpu_bytes=prefix_bytes + row_cpu_bytes, device_bytes=hessian_bytes + workspace_bytes + row_device_bytes)
    return dense, packed, streamed, widths, streams, charge


def _slot_replay(module):
    """The eager stacks that ``_PackedFitRows`` replays without a process-wide patch."""
    return (_resolved_expert_backend(module) == ("eager", None) and grouped_experts.supports(module)
            and not getattr(module, "swiglu_limit", None) and not getattr(module, "pre_down_routing_weight", False))


def _finish_fit(grams, hidden, dense, packed, traces, routed, max_rows):
    """Check the whole draw's rows, then stream each routed gate/up layer."""
    counts = {name: gram.count for names, gram in grams.items() for name in names}
    missing = {name for name in dense if not counts[name]}
    require(not missing, f"no fit rows for {sorted(missing)[:3]}")
    for module, parents in packed.items():
        ids, _ = traces[module]
        for parent, experts in parents.items():
            weight = getattr(module, parent)
            visits = torch.bincount(ids.flatten(), minlength=weight.shape[0]).tolist()
            for expert, names in experts.items():
                require(counts[names[0]] == visits[expert], f"fit row count differs from routes for {names}")
    for module in list(hidden):
        groups, rows = hidden.pop(module)
        routed.write_layer(module, groups, rows, max_rows)
    return grams


def _fit_chunk(model, fit, chunk, traces, max_rows, guard, *, forwards=None, batches=None, routed=None, plan=None,
               row_masks=None, partial_draw=False):
    """``batches`` holds the fit sequence range of each forward (one sequence each by default).

    A ``partial_draw`` returns its Grams and routed inputs for ``_fold_fit``. Only the whole draw can check its rows."""
    batches = batches or [range(s, s + 1) for s in range(fit.shape[0])]
    dense, packed, streamed, widths, streams, charge = plan or _fit_plan(
        model, fit, chunk, traces, max_rows, batches, routed, forwards is not None)
    streams.reserve(guard, "before fit Hessian pass", charge)
    hidden = {m: [] for m in streamed}
    grams = {names: _FitGram(cols) for names, cols in widths.items()}
    head = getattr(model, "lm_head", None)
    head_names = next(((name,) for name, module in dense.items() if module is head), None)
    head_gram = grams.get(head_names) if forwards is None else None
    row_masks = row_masks or {}

    def _mask_for(name):
        full = row_masks.get(name)
        if full is None:
            return None
        b = batches[sequence]
        return full[b.start:b.stop]

    def observe(names, x, _weights, _out, **_rows):
        if len(names) == 1 and names[0] in dense:
            visited.add(names[0])
            streams.observe(names[0], x, grams, max_rows, row_mask=_mask_for(names[0]))
        else:
            grams[names].accumulate(x, max_rows)

    def routes(module):
        require(module not in seen, "native forward repeated a routed stack")
        seen.add(module)
        ids, weights = traces[module]
        rows = slice(batches[sequence].start, batches[sequence].stop)
        return ids[rows].reshape(-1, ids.shape[-1]), weights[rows].reshape(-1, weights.shape[-1])

    stacks = [(module, packed.get(module, {}), partial(routes, module)) for module in traces]
    direct = {}
    for module, groups in packed.items():
        backend, impl = _resolved_expert_backend(module)
        if grouped_experts.active(module):
            continue  # projection_taps observes it through its own tap
        if backend in {"grouped_mm", "batched_mm"}:
            direct[module] = partial(_native_packed_fit_rows, module, module.forward, backend,
                                     impl, groups, grams, max_rows)
        elif impl is not None:
            raise ValueError(
                f"cannot establish expert row ownership for unsupported experts implementation "
                f"{getattr(getattr(module, 'config', None), '_experts_implementation', None)!r}"
            )
        elif forwards is not None and _slot_replay(module):
            ids = traces[module][0][batches[0].start:batches[-1].stop]
            direct[module] = _PackedFitRows(module, groups, ids, grams, max_rows, batches=list(map(len, batches)))
    if forwards is None:
        forwards = (partial(model, input_ids=fit[b.start:b.stop], use_cache=False) for b in batches)

    def observe_head(_head, args, kwargs):
        visited.add(head_names[0])
        head_gram.accumulate(args[0] if args else next(iter(kwargs.values())), max_rows,
                             row_mask=_mask_for(head_names[0]))

    with torch.no_grad(), ExitStack() as scope:
        for module in streamed:
            def capture_inputs(owner, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                ids, weights = traces[owner]
                b = batches[sequence]
                slots = ids[b.start:b.stop].reshape(-1, ids.shape[-1])
                hidden[owner].append((x.detach().reshape(-1, x.shape[-1]), slots, weights[b.start:b.stop].reshape_as(slots)))
            scope.enter_context(module.register_forward_pre_hook(capture_inputs, with_kwargs=True))
        taps = dense
        if head_gram is not None:
            taps = {name: layer for name, layer in dense.items() if layer is not head}
            scope.enter_context(head.register_forward_pre_hook(observe_head, with_kwargs=True))
        scope.enter_context(projection_taps(taps, stacks, observe, capture_packed=direct))
        for sequence, forward in enumerate(forwards):
            seen, visited = set(), set()
            forward()
            require(seen == traces.keys(), "native forward missed a routed stack")
            if head_gram is not None:
                require(head_gram.visits == sequence + 1,
                        f"native forward must visit {head_names[0]} once per fit sequence")
            # A mask or a route can leave no rows, but every dense projection runs in each forward.
            require(visited == dense.keys(), f"no fit rows for {sorted(dense.keys() - visited)[:3]}: the native forward missed them")
    grams = streams.combine(grams)
    if partial_draw:
        return grams, list(hidden.values())
    return _finish_fit(grams, {m: (streamed[m], hidden.pop(m)) for m in streamed}, dense, packed, traces, routed, max_rows)


def _stock_replay_forwards(model):
    """Check loaded module calls and forwards against installed code."""
    from transformers import __path__ as transformers_paths
    from transformers.modeling_layers import GradientCheckpointingLayer
    from .row_embedding import RowEmbedding

    vendored = registered_vendored_roots()
    kernels_paths = getattr(sys.modules.get("kernels"), "__path__", None) or ()
    roots = tuple(Path(path).resolve() for path in (*transformers_paths, *torch.__path__, *kernels_paths, *vendored))
    row_source = Path(__file__).resolve().with_name("row_embedding.py")
    sources = {}

    def stock_code(function):
        code = getattr(function, "__code__", None)
        if code is None:
            return False
        path = Path(code.co_filename).resolve()
        if path == no_grad_path and code == no_grad_code:
            # PyTorch gives its context wrapper a new code name at decoration time.
            factory = function.__closure__[code.co_freevars.index("ctx_factory")].cell_contents
            return (getattr(factory, "__func__", None) is torch.no_grad.clone
                    and type(factory.__self__) is torch.no_grad)
        if path not in sources:
            if path != row_source and not any(path.is_relative_to(root) for root in roots):
                return False
            try:
                pending = [compile(path.read_bytes(), code.co_filename, "exec", dont_inherit=True)]
            except (OSError, SyntaxError):
                return False
            entries = sources[path] = {}
            while pending:
                item = pending.pop()
                entries[item.co_qualname, item.co_firstlineno] = item
                pending.extend(child for child in item.co_consts if isinstance(child, CodeType))
        return code == sources[path].get((code.co_qualname, code.co_firstlineno))

    no_grad_code = torch.no_grad()(stock_code).__code__
    no_grad_path = Path(no_grad_code.co_filename).resolve()
    native_call = torch.nn.Module.__call__
    checkpointing_call = GradientCheckpointingLayer.__call__
    call_methods = {name: getattr(torch.nn.Module, name) for name in ("_wrapped_call_impl", "_call_impl")}
    if (native_call is not call_methods["_wrapped_call_impl"]
            or any(not stock_code(method) or method.__code__.co_qualname != f"Module.{name}"
                   for name, method in call_methods.items())
            or (checkpointing_call is not native_call
                and (not stock_code(checkpointing_call)
                     or checkpointing_call.__code__.co_qualname != "GradientCheckpointingLayer.__call__"))):
        return False
    checked = set()
    for module in model.modules():
        if (module._forward_pre_hooks or module._forward_hooks
                or module._backward_pre_hooks or module._backward_hooks):
            return False
        cls = type(module)
        if getattr(module, "has_gate", None) is not None:
            eff_backend, eff_impl = _resolved_expert_backend(module)
            if grouped_experts.active(module):  # tapped replay calls grouped_experts.experts itself
                if eff_impl is not grouped_experts._experts_forward:
                    return False
            elif eff_backend not in {"eager", "grouped_mm", "batched_mm"} or (
                    eff_impl is not None and not stock_code(eff_impl)):
                return False
        call = native_call
        if isinstance(module, GradientCheckpointingLayer):
            # In eval mode this installed wrapper delegates to PyTorch.
            if (module.training
                    or getattr(super(GradientCheckpointingLayer, module).__call__, "__func__", None) is not native_call):
                return False
            call = checkpointing_call
        if (module._compiled_call_impl is not None or "__call__" in vars(module)
                or cls.__call__ is not call or getattr(module.__call__, "__func__", None) is not call or any(
                name in vars(module) or getattr(cls, name) is not method
                or getattr(getattr(module, name), "__func__", None) is not method
                for name, method in call_methods.items())):
            return False
        forward = module.forward
        if cls is RowEmbedding:
            # The campaign teacher binds the native table lookup to the shared I/O pool.
            if (type(forward) is partial and not forward.args
                    and forward.keywords.keys() == {"submit_read"}):
                forward = forward.func
        elif "forward" in vars(module):
            return False
        if (getattr(forward, "__self__", None) is not module
                or getattr(forward, "__func__", None) is not cls.forward):
            return False
        if cls in checked:
            continue
        stock_module = sys.modules.get(cls.__module__)
        stock_file = getattr(stock_module, "__file__", None)
        if (getattr(stock_module, cls.__name__, None) is not cls
                or (cls is not RowEmbedding and not cls.__module__.startswith(("torch.nn.", "transformers."))
                    and (not stock_file or Path(stock_file).resolve().parent not in vendored))):
            return False
        owner = next(base for base in cls.__mro__ if "forward" in vars(base))
        function = cls.forward
        while stock_code(function):
            wrapped = getattr(function, "__wrapped__", None)
            if wrapped is None:
                name = "_forward_unimplemented" if owner is torch.nn.Module else f"{owner.__qualname__}.forward"
                if function.__code__.co_qualname == name and function.__globals__["__name__"] == owner.__module__:
                    break
            elif any(cell.cell_contents is wrapped for cell in function.__closure__ or ()):
                function = wrapped
                continue
            return False
        else:
            return False
        checked.add(cls)
    return True


def _replay_layers(model):
    config = getattr(model, "config", None)
    config = getattr(config, "text_config", config)
    head = getattr(model, "lm_head", None)
    if (not profile_from_config(config).supports_layer_replay()
            or not isinstance(head, torch.nn.Linear) or not getattr(config, "hidden_size", None)):
        return None
    try:
        body, layers = _get_layer_list(model)
    except RuntimeError:
        return None
    if (not isinstance(layers, torch.nn.ModuleList) or not layers
            or not callable(getattr(body, "embed_tokens", None))
            or nn_module._global_forward_pre_hooks or nn_module._global_forward_hooks
            or nn_module._global_backward_pre_hooks or nn_module._global_backward_hooks
            or not all(type(module).__module__.startswith(("transformers.models.", "prismaquant.vendored."))
                       for module in (model, body, *layers))
            or not _stock_replay_forwards(model)):
        return None
    return config, head, layers


def _decoder_inputs(model, fit, batches, config, guard, label):
    from .layer_major import layer_calls, verify_boundary

    count, length = sum(map(len, batches)), fit.shape[1]
    streams = profile_from_config(config).hidden_streams(config)
    expanded = config.hidden_size * streams
    aux = sum(auxiliary_bytes(config, length, streams, itemsize=4))
    head_dim = getattr(config, "head_dim", None) or config.hidden_size
    mask_rope = 4 * length * (2 * length + 8 * head_dim)
    row_cpu, row_device = _row_lookup_workspace_bytes(model, config, max(map(len, batches)) * length)
    reserve_allocation(guard.check, label, cpu_bytes=row_cpu,
                       device_bytes=count * (4 * length * expanded + aux + mask_rope) + row_device)
    verify_boundary(model, fit[0])
    hidden, calls = zip(*(layer_calls(model, fit[b.start:b.stop]) for b in batches), strict=True)
    return list(hidden), calls, (mask_rope, row_cpu, row_device)


def _expert_blocks(blocks, routed):
    """Keep a fused projection intact. The optional routed gate/up estimator needs the full stack."""
    groups = defaultdict(list)
    for dense, stack in blocks:
        if dense:
            groups[None].append((dense, None))
        if stack:
            module, parents = stack
            for parent, experts in parents.items():
                if routed and parent == "gate_up_proj":
                    groups[None].append(({}, (module, {parent: experts})))
                else:
                    for expert, names in experts.items():
                        groups[expert].append(({}, (module, {parent: {expert: names}})))
    return list(groups.values())


_FINAL_MLP_LEAVES = frozenset({
    "gate_proj", "up_proj", "down_proj", "gate_up_proj",
    "w1", "w2", "w3", "fc1", "fc2", "c_fc", "c_proj",
})


def _is_final_mlp_projection(name):
    """True for dense (non-routed) FFN/MLP projections on the terminal decoder layer."""
    parts = name.removesuffix(".weight").split(".")
    if "experts" in parts:
        return False
    return ("mlp" in parts or "feed_forward" in parts) and parts[-1] in _FINAL_MLP_LEAVES


def _fit_replicas(home, peers, batches):
    """The replicas that hold a batch. Each has its own model on its own device of one class."""
    everyone = [home, *peers]
    check_replicas([r.model for r in everyone], [r.fit.device for r in everyone])
    return everyone[:len(batches)]


def _joint_charge(charges, widths, max_rows):
    """The host bytes of one replicated pass, and the device bytes of each replica.

    The first device also holds the fold and one Gram in transfer, and the host the fold's own prefix rows."""
    host, devices = sum(c["cpu_bytes"] for c in charges), [c["device_bytes"] for c in charges]
    if len(charges) > 1:
        sizes = [4 * cols**2 for cols in widths]
        host += 4 * max_rows * sum(widths)
        devices[0] += sum(sizes) + max(sizes, default=0)
    return host, devices


def _fit_view(replica, batches):
    """One replica's decoder walk over its own original batches."""
    view = SimpleNamespace(**replica._asdict(), batches=batches, layers=None)
    replay = _replay_layers(replica.model)
    if replay is None:
        require(replica.stream is None, "streamed Hessian capture requires a verified decoder boundary")
        return view
    view.config, view.head, view.layers = replay
    ownership = {child: i for i, layer in enumerate(view.layers) for child in layer.modules()}
    view.owned, view.routes = defaultdict(list), defaultdict(dict)
    for blocks in replica.roster.values():
        for dense, packed in blocks:
            owners = {ownership.get(module) for module in dense.values()}
            if packed is not None:
                owners.add(ownership[packed[0]])
            require(len(owners) == 1, "fit capture block crosses decoder layers")
            index, = owners
            require(index is not None or set(dense.values()) == {view.head},
                    "fit capture projection outside the decoder and head")
            view.owned[index].append((dense, packed))
    for module, trace in replica.traces.items():
        view.routes[ownership[module]][module] = trace
    return view


def _fit_layers(model, _profile, fit, roster, traces, max_rows, guard, width, batch=1, *, routed=None, stream=None,
                writes=None, completion_mask=None, masked_units=None, peers=()):
    """Fit Gram rows, ``batch`` sequences per forward: the batch is a campaign property, as in Stage 1.

    With ``peers``, batch ``j`` runs whole on replica ``j % N`` and ``_fold_fit`` adds the batches in order."""
    batches = [range(s, min(s + batch, fit.shape[0])) for s in range(0, fit.shape[0], batch)]
    replicas = _fit_replicas(Replica(model, fit, roster, traces, guard, stream), peers, batches)
    count = len(replicas)
    views = [_fit_view(replica, batches[r::count]) for r, replica in enumerate(replicas)]
    home, layers, devices_of = views[0], views[0].layers, [v.fit.device for v in views]
    require(len({v.layers and len(v.layers) for v in views}) == 1, "fit replicas differ in their decoder boundaries")
    if completion_mask is not None:
        check_logit_mask(completion_mask, fit.shape)

    def _chunk_row_masks(chunk, indices):
        if completion_mask is None:
            return None
        if not indices:
            head = getattr(model, "lm_head", None)
            masks = {name: completion_mask for layer in chunk for dense, _ in layer
                     for name, mod in dense.items() if mod is head}
        else:
            masks = {name: completion_mask for layer in chunk for dense, _ in layer
                     for name in dense if name in final_mlp_names}
        if masked_units is not None:
            masked_units.update(masks)
        return masks

    def capture(chunks, indices=(), final=True, plans=None):
        """``chunks`` holds the same blocks of each replica."""
        selected = [{m: trace for i in indices for m, trace in v.routes[i].items()} if indices else v.traces for v in views]
        plans = plans or [_fit_plan(v.model, v.fit, chunk, trace, max_rows, v.batches, routed, bool(indices))
                          for v, chunk, trace in zip(views, chunks, selected, strict=True)]
        host, devices = _joint_charge([plan[-1] for plan in plans], plans[0][3].values(), max_rows)
        if all(hasattr(v.guard, "reservation_probe") for v in views):
            def admits(label, pending=0):
                return all([reserve_allocation(v.guard.reservation_probe(), label, cpu_bytes=host + pending, device_bytes=size)
                            for v, size in zip(views, devices, strict=True)])
            if writes and writes.pending and not admits("fit overlap", sum(writes.pending.values())):
                writes.drain()
            if not admits("fit pass"):
                if len(indices) > 1 or not indices and len(chunks[0]) > 1:
                    mid = len(chunks[0]) // 2
                    yield from capture([c[:mid] for c in chunks], indices[:mid])
                    yield from capture([c[mid:] for c in chunks], indices[mid:])
                    return
                if indices:
                    groups = [_expert_blocks([block for layer in chunk for block in layer], routed) for chunk in chunks]
                    if len(groups[0]) > 1:
                        mid = len(groups[0]) // 2
                        yield from capture([g[:mid] for g in groups], indices, False)
                        yield from capture([g[mid:] for g in groups], indices, final)
                        return
        if count > 1:  # Each worker checks its own part only. No worker starts without the whole charge.
            for v, size in zip(views, devices, strict=True):
                reserve_allocation(v.guard.check, "before replicated fit pass", cpu_bytes=host, device_bytes=size)

        def advance(view, sequence):
            h = view.hidden[sequence]
            for i in indices:
                args, kwargs = view.calls[sequence][i]
                h = decoder_output(view.layers[i], h, args, kwargs, len(view.batches[sequence]))
            if final:
                view.hidden[sequence] = h

        masks = _chunk_row_masks(chunks[0], indices)
        if count == 1:
            forwards = (partial(advance, home, j) for j in range(len(batches))) if indices else None
            yield _fit_chunk(model, fit, chunks[0], selected[0], max_rows, guard, forwards=forwards,
                             batches=batches, routed=routed, plan=plans[0], row_masks=masks)
            return
        for _, packed, *_ in plans:
            require(all(grouped_experts.active(m) or indices and _slot_replay(m) for m in packed),
                    "this expert backend is captured through a process-wide patch: use one fit replica")

        def fit_batch(r, j):
            v = views[r]
            return _fit_chunk(v.model, v.fit, chunks[r], selected[r], max_rows, v.guard, batches=[batches[j]], routed=routed,
                              forwards=[partial(advance, v, j // count)] if indices else None, row_masks=masks, partial_draw=True)

        with closing(replica_windows(fit_batch, range(len(batches)), range(count), devices_of)) as parts:
            grams, observed = _fold_fit(parts, max_rows, fit.device)
        dense, packed, streamed = plans[0][:3]
        yield _finish_fit(grams, {m: (groups, rows) for (m, groups), rows in zip(streamed.items(), observed, strict=True)},
                          dense, packed, selected[0], routed, max_rows)

    if layers is None:
        for chunks in zip(*(batched(v.roster.values(), width) for v in views), strict=True):
            yield from capture(chunks)
        return

    final_mlp_names = frozenset(
        name for dense, _ in home.owned[len(layers) - 1] for name in dense if _is_final_mlp_projection(name)
    )
    for v in views:
        v.hidden, v.calls, (mask_rope, row_cpu, row_device) = _decoder_inputs(
            v.model, v.fit, v.batches, v.config, v.guard, "before fit decoder replay")
    batch, length = max(map(len, batches)), fit.shape[1]
    for indices in batched(range(len(layers)), 1 if any(v.stream for v in views) else width):
        chunks = [[v.owned[i] for i in indices] for v in views]
        plans = [_fit_plan(v.model, v.fit, chunk, v.traces, max_rows, v.batches, routed, True)
                 for v, chunk in zip(views, chunks, strict=True)]
        ahead = indices[-1] + 1
        with ExitStack() as installed:
            for v, plan in zip(views, plans, strict=True):
                if v.stream:
                    installed.enter_context(v.stream(indices[0], ahead if ahead < len(layers) else None, plan[-1]))
            yield from capture(chunks, indices, plans=plans)
        for args in (args for v in views for args in v.calls):
            for i in indices:
                args[i] = None

    if home.owned[None]:
        (name,), = (tuple(dense) for dense, _ in home.owned[None])
        cols = home.head.weight.shape[1]
        charge = dict(cpu_bytes=4 * cols * max_rows + row_cpu,
                      device_bytes=4 * cols * (2 * cols + 3 * batch * length) + batch * mask_rope + row_device)
        host, devices = _joint_charge([charge] * count, [cols], max_rows)
        for v, size in zip(views, devices, strict=True):
            reserve_allocation(v.guard.check, "before fit head Hessian", cpu_bytes=host, device_bytes=size)
        if completion_mask is not None and masked_units is not None:
            masked_units.add(name)

        def head_batch(v, j):
            """Run the native tail with the finished residual. The decoder stubs do no layer work."""
            b, gram = batches[j], _FitGram(cols)
            mask = None if completion_mask is None else completion_mask[b.start:b.stop]
            with torch.no_grad(), patch.object(v.head, "forward", partial(gram.capture_head, max_rows, row_mask=mask)):
                tail_logits(v.model, v.fit[b.start:b.stop], v.hidden[j // count])
            require(gram.visits == 1, f"native forward must visit {name} once per fit forward")
            return gram

        gram = _FitGram(cols)
        with closing(replica_windows(head_batch, range(len(batches)), views, devices_of)) as parts:
            for part in parts:
                gram.merge(part, max_rows, fit.device)
                part = None
        expected_head_count = fit.numel() if completion_mask is None else int(completion_mask.sum())
        require(gram.visits == len(batches) and gram.count == expected_head_count, f"no fit rows for {name}")
        yield {(name,): gram}


def _fisher_plane_bytes(config, length, streams, itemsize):
    """Bytes per sequence for each slab that LayerMajor keeps during Fisher replay."""
    depth = config.num_hidden_layers
    primary = length * config.hidden_size * streams * itemsize
    # Tensor decoders keep the full stream width through the final layer.
    if not getattr(config, "hc_mult", 0) or not hasattr(config, "kv_source_layer_ids"):
        return (depth * primary, primary, primary, primary)

    # V4.1 collapses the last output. Only the intermediate outputs carry state.
    head = primary // streams
    planes = [depth * primary, primary, head, head]
    if depth > 1:
        planes.extend([4 * length * streams] * depth)  # depth - 1 pre_mix outputs and one cotangent
    keys, index_rows, reused = [], 0, False
    for i, ratio in enumerate(getattr(config, "compress_ratios", ())[:depth]):
        if not ratio:
            continue
        owns = i in config.kv_source_layer_ids
        if not owns and keys and keys[-1]:
            reused = True
        if i == depth - 1:
            break
        rows = length // ratio
        if owns:
            keys.append(rows * itemsize * config.head_dim)
        if i in getattr(config, "index_source_layer_ids", ()):
            if owns:
                index_rows = rows
                planes.append(rows * itemsize * config.index_head_dim)
            planes.append(8 * length * min(rows, config.index_topk))
            if i == getattr(config, "candidate_source_layer_id", -1):
                planes.append(length * index_rows)
    # Only a consumer of a carried key creates a gradient. Its slot holds the widest saved key.
    if reused:
        planes.append(max(keys))
    return tuple(filter(None, planes + keys))


def _fisher_budget(budget):
    require(type(budget) is int and budget > 0, "invalid Fisher sweep budget (fisher_sweep_budget_bytes)")
    return budget


def _fisher_layout(model, config, profile, length):
    streams = getattr(config, "hc_mult", None) or profile.hidden_streams(config)
    itemsize = _get_layer_list(model)[0].embed_tokens.weight.element_size()
    return streams, _fisher_plane_bytes(config, length, streams, itemsize)


def _fisher_slices(batches, tiers, row_bytes, budget):
    """Take the longest whole-batch prefix. A tuple gives the individual slab sizes per row."""
    from itertools import groupby
    from .hardware_tiers import MEMORY

    _fisher_budget(budget)
    planes = row_bytes if isinstance(row_bytes, tuple) else (row_bytes,)
    row_bytes = sum(planes)
    stripes = [list(group) for _, group in groupby(
        tiers, lambda t: t.name if t.name in MEMORY else t.bytes_per_second)]

    def fits(rows):
        size = rows * row_bytes
        if size > budget:
            return False
        for stripe in stripes:
            # Equal-bandwidth directories share slots. Each member must admit its largest share.
            for count in range(min(len(stripe), rows), 0, -1):
                slots = -(-rows // count)
                # Each pinned slab rounds independently. A scalar describes one request.
                share = (sum(pinned_allocation_bytes(slots * n) for n in planes)
                         if stripe[0].name == "pinned" else slots * row_bytes)
                if sum(share <= t.max_bytes and t.admits(share) for t in stripe) >= count:
                    return True
        return False

    first = 0
    while first < len(batches):
        start = batches[first].start
        end = first
        while end < len(batches) and fits(batches[end].stop - start):
            end += 1
        require(end > first, f"no scratch tier admits one Fisher group ({len(batches[first]) * row_bytes} bytes)")
        yield first, slice(start, batches[end - 1].stop)
        first = end


def _reserve_head(guard, nbytes, *, cpu_bytes=0, device_bytes=0):
    return reserve_allocation(guard.reservation_probe(), "Fisher head cast", cpu_bytes=cpu_bytes, device_bytes=nbytes + device_bytes)


def _fisher_planes(place, budget):
    """Charge the actual layouts too. A new decoder can carry more leaves than its config declares."""
    def allocate(name, shape, dtype, keys):
        nonlocal budget
        budget -= prod(shape) * dtype.itemsize * len(keys)
        require(budget >= 0, f"{name} exceeds the Fisher sweep budget")
        return place(name, shape, dtype, keys)
    return allocate


def _fisher_fold_bytes(roster, traces, batches, *, head=None, pulls=1):
    """The vectors of ``batches`` batches: one per dense projection and routed expert visit, and ``pulls`` for ``head``."""
    rows = 0
    for dense, stack in (block for layer in roster.values() for block in layer):
        rows += batches * sum(m.out_features * (pulls if m is head else 1) for m in dense.values())
        if stack is not None:
            module, groups = stack
            for parent, experts in groups.items():
                weight = getattr(module, parent)
                visits = traces[module][0].flatten().long().bincount(minlength=len(weight)).clamp(max=batches).tolist()
                rows += weight.shape[-2] * sum(visits[expert] for expert in experts)
    return 4 * rows


def _fisher_fold_charge(roster, traces, waiting, *, whole=False, cpu=False, **head):
    """A commit holds its vectors and their concatenation. On CPU the latter becomes the waiting copy."""
    layers = [_fisher_fold_bytes({0: layer}, traces, 1, **head) for layer in roster.values()]
    commit = sum(layers) if whole else max(layers, default=0)
    sums = _fisher_fold_bytes(roster, traces, 1)
    host = _fisher_fold_bytes(roster, traces, waiting, **head) + sums
    if cpu:
        return dict(cpu_bytes=host + waiting * commit, device_bytes=0)
    return dict(cpu_bytes=host, device_bytes=max(2 * commit, sums))


def _head_pulls(model, batch, length):
    """The head chunks of one original batch. A chunk without a scored position still gives a vector."""
    return batch * -(-length // _token_chunks(model.lm_head.out_features))


def _layer_bytes(layer):
    return sum(t.nbytes for t in (*layer.parameters(), *layer.buffers()))


def _fisher_window(replica):
    """Return one required layer, device decode space and host staging. The stream can drop the second layer."""
    stream = replica.stream
    if stream is None:
        return 0, 0, 0
    window = getattr(stream, "window", None)
    if window is None and hasattr(stream, "inflight") and hasattr(stream, "__wrapped__"):
        # capture_teacher keeps the admitted source window in its context manager.
        window = getclosurevars(unwrap(stream)).nonlocals.get("window")
    if window is None:
        return max(map(_layer_bytes, _get_layer_list(replica.model)[1]), default=0), 0, 0
    if hasattr(window, "sizes"):
        return max(window.sizes, default=0), window.device, window.cpu
    return window[0], 0, window[1]


def _prefetch_future(inflight):
    """Read the same slot as streamed_source_model.inflight. Only install consumes the result."""
    if getattr(inflight, "__closure__", None):
        source = getclosurevars(inflight).nonlocals
        context, ahead = source.get("context"), source.get("ahead_of")
        if context is not None and ahead:
            with context._inflight_lock:
                return context._inflight.get(ahead[0])


class _FisherSources:
    """CPU replicas share one pool. Each CUDA replica has its own device budget. All share host staging."""

    def __init__(self, replicas):
        self.windows = {id(r.model): _fisher_window(r) for r in replicas}
        self.active, self.lock = {}, Lock()

    @contextmanager
    def installed(self, replica, layer):
        key = id(replica.model)
        resident = min(self.windows[key][0], _layer_bytes(layer))
        with self.lock:
            self.active[key] = resident, getattr(replica.stream, "inflight", None)
        try:
            yield
        finally:
            with self.lock:
                del self.active[key]

    def charge(self, model, work, cpu, observed=None):
        device = host = 0
        for key, (layer, decode, staging) in self.windows.items():
            local = cpu or key == id(model)
            resident, inflight = self.active.get(key, (0, None))
            pending, transient = inflight() if callable(inflight) else (0, 0)
            if observed is not None and (transient or (local and pending)):
                observed[key] = self.active[key]
            # Only a prefetch decodes during replay. Its charge includes its own decode and host staging.
            if local:
                device += layer - resident + max(decode, work + pending)
            host += max(staging, transient)
        return (0, host + device) if cpu else (device, host)

    def settle_pending(self, observed):
        """Wait only for reads seen during this placement. A peer can move on before the refusal."""
        futures, callbacks = [], []
        with self.lock:
            for key, entry in observed.items():
                inflight = entry[1]
                if self.active.get(key) is not entry or not any(inflight()):
                    continue
                if callable(callback := getattr(inflight, "wait", None)):
                    callbacks.append(callback)
                elif isinstance(future := _prefetch_future(inflight), Future):
                    futures.append(future)
        if futures:
            wait(futures)
        for callback in callbacks:
            callback()
        with self.lock:
            return any(self.active.get(key) is not entry or not any(entry[1]()) for key, entry in observed.items())


def _fit_fisher(model, fit, roster, traces, batch, guard, stream=None, *, sweep_budget_bytes=None, logit_mask=None, peers=()):
    """Capture the output Fisher. Replica ``r`` of N sweeps the original batches ``r, r + N, ...`` whole.

    The replicas share the serial draw's own states and the scratch budget. ``FisherFold`` keeps the serial sum."""
    fisher = OutputFisher()
    if logit_mask is not None:
        check_logit_mask(logit_mask, fit.shape)
        fisher.provenance["token_scope"] = "completion"
    batches = [range(i, min(i + batch, len(fit))) for i in range(0, len(fit), batch)]
    replicas = _fit_replicas(Replica(model, fit, roster, traces, guard, stream), peers, batches)
    count, options = len(replicas), dict(sweep_budget_bytes=sweep_budget_bytes, logit_mask=logit_mask)
    if count == 1:
        _sweep_fisher(replicas[0], batch, fisher, **options)
        return fisher
    require(all(grouped_experts.active(module) for r in replicas for module in r.traces),
            "an eager expert tap patches the process: use one Fisher replica")
    masks = [None] * len(fit) if logit_mask is None else logit_mask.cpu()
    vocab, whole = model.lm_head.out_features, _replay_layers(model) is None
    # At most ``count`` batches of a layer wait on the host. Every later placement still sees this charge.
    charge = _fisher_fold_charge(roster, traces, count, whole=whole, cpu=not fit.is_cuda, head=model.lm_head,
                                 pulls=1 if whole else _head_pulls(model, min(batch, len(fit)), fit.shape[1]))
    for r in replicas:
        reserve_allocation(r.guard.check, "Fisher contribution fold", **charge)
    states = fisher.draw_states((draw_sizes(fit.shape[1], vocab, mask, whole=whole) for mask in masks), vocab)
    stop = ReplicaStop()
    fold, scratch = FisherFold(fisher, len(batches), window=count, stop=stop), scratch_shares(_scratch_directories(), count)
    options["window"] = _FisherSources(replicas)

    def sweep(replica, r):
        own = range(r, len(batches), count)
        rows = [row for j in own for row in batches[j]]
        shard = FisherShard(fold, own, rows, states)
        local = replica._replace(fit=replica.fit[rows], traces={m: (ids[rows], w[rows]) for m, (ids, w) in replica.traces.items()})
        _sweep_fisher(local, batch, shard, share=count, scratch=scratch, beside=charge, **options | dict(logit_mask=None if logit_mask is None else logit_mask[rows]))
        return shard

    fold.close(list(replica_windows(sweep, range(count), replicas, [r.fit.device for r in replicas], stop=stop)), fit.device, guard)
    return fisher


def _scratch_directories():
    import tempfile
    return campaign_json(os.environ.get("PRISMAQUANT_SCRATCH_TIERS", "[]").encode()) or [dict(path=tempfile.gettempdir())]


def _sweep_fisher(replica, batch, fisher, *, sweep_budget_bytes=None, logit_mask=None, share=1, scratch=None,
                  beside=None, window=None):
    """Sweep the whole draw of one replica. ``share`` replicas divide the host memory and the ``scratch`` bytes.

    ``beside`` is the charge of the fold that they share."""
    from .hardware_tiers import planes, scratch_tiers
    from .layer_major import _fisher_stream, reverse_fisher_sweep
    from .pact_campaign_probe import _stage1_layer_bytes
    from .sensitivity_probe import grouped_linear_groups

    model, fit, roster, traces, guard, stream = replica
    dense, packed = {}, {}
    for layer in roster.values():
        for projections, stack in layer:
            dense.update(projections)
            if stack is not None:
                module, groups = stack
                for parent, experts in groups.items():
                    packed.setdefault(module, {}).setdefault(parent, {}).update(experts)
    require(packed.keys() == traces.keys(), "Fisher capture requires a trace for each routed stack")
    for module, (ids, _) in traces.items():
        fisher.record_routes(packed[module], ids, module.gate_up_proj.shape[0])
    model.requires_grad_(False)
    config = getattr(model, "config", None)
    config = getattr(config, "text_config", config)
    profile = profile_from_config(config)
    grouped = {n: grouped_linear_groups(m, profile) for n, m in dense.items()}
    replay = _replay_layers(model)
    owners = {}
    if replay:
        _, head, layers = replay
        owners = {module: i for i, layer in enumerate(layers) for module in layer.modules()}
        require(set(dense.values()) - owners.keys() <= {head} and packed.keys() <= owners.keys(),
                "Fisher capture projection outside the decoder and head")
    else:
        require(stream is None and not profile.supports_layer_replay(),
                "Fisher capture requires verified native decoder boundaries for this model")

    projections, routes = defaultdict(dict), defaultdict(dict)
    for name, module in dense.items():
        projections[owners.get(module)][name] = module
    for module, trace in traces.items():
        routes[owners.get(module)][module] = trace

    def observe(names, _x, _weights, out, rows=None, **_):
        fisher.tap(names, out, rows, groups=grouped.get(names[0]))

    batches = [range(i, min(i + batch, len(fit))) for i in range(0, len(fit), batch)]

    @contextmanager
    def taps(i, sequence):
        selected, seen = routes[i], set()
        stacks = [(m, packed[m], check) for m, _, check in _route_checks_for(selected, batches, sequence, seen)]
        with projection_taps(projections[i], stacks, observe):
            yield
        require(seen == selected.keys(), "Fisher capture missed a routed stack")
        fisher.commit(i, sequence)

    if not replay:
        for sequence, b in enumerate(batches):
            with torch.enable_grad(), taps(None, sequence):
                out = model(input_ids=fit[b.start:b.stop], use_cache=False)
                fisher.backward(out.logits, len(b), allow_empty=True,
                                logit_mask=None if logit_mask is None else logit_mask[b.start:b.stop])
        return

    length = fit.shape[1]
    streams, layout = _fisher_layout(model, config, profile, length)
    primary = layout[1]  # One primary cotangent per sequence.
    if sweep_budget_bytes is None:
        sweep_budget_bytes = (64 << 30) // share if stream else sum(layout) * len(fit)
    else:
        sweep_budget_bytes //= share
    batch = min(batch, len(fit))
    row_cpu, row_device = _row_lookup_workspace_bytes(model, config, batch * length)
    graph = max(
        _stage1_layer_bytes(config, i, length, 0, projections[i], [(m, packed[m], m) for m in routes[i]],
                            {m: {"topk_ids": ids} for m, (ids, _) in routes[i].items()}, 1, primary, batch, streams)
        for i in range(len(layers)))
    work = row_device + graph
    cap = capability(fit.device)
    beside = beside or dict(cpu_bytes=0, device_bytes=0)
    window = window or _FisherSources([replica])
    bound = _fisher_stream(stream, dict(cpu_bytes=row_cpu + beside["cpu_bytes"], device_bytes=work + beside["device_bytes"]))

    @contextmanager
    def counted(i, ahead):
        with bound(i, ahead), window.installed(replica, layers[i]):
            yield

    observed = {}

    def fits(cpu_bytes, device_bytes):
        # Keep each CPU peer installed until the guard has read its resident bytes.
        with window.lock:
            peak, host = window.charge(model, work, cap.kind == "cpu", observed)
            check = guard.reservation_probe()
        return reserve_allocation(check, "Fisher boundary placement",
                                  cpu_bytes=host + share * (row_cpu + cpu_bytes) + beside["cpu_bytes"],
                                  device_bytes=device_bytes + peak + beside["device_bytes"])

    def place(*args):
        # A chunked read can hold its whole stack while the guard still charges the pending layer.
        for attempt in range(share + 1):
            observed.clear()
            try:
                return allocate(*args)
            except RuntimeError as error:
                if (attempt == share or not str(error).startswith("no scratch tier admits the ")
                        or not window.settle_pending(observed)):
                    raise

    tiers = scratch_tiers(cap, scratch or _scratch_directories(), fits=fits,
                          binder=lambda tier: hca_binder(tier.get("hca")), device_max_bytes=256 << 20 if cap.unified else inf)
    slices = _fisher_slices(batches, tiers, layout, sweep_budget_bytes)
    if share > 1:  # The bounded fold makes a replica wait. Unequal slices could make two replicas wait for each other.
        _, rows = next(slices)
        fold = fisher.fold
        most = fold.agree(fold.batches if rows.stop == len(fit) else sum(b.stop <= rows.stop for b in batches), share)
        slices = ((i, slice(batches[i].start, batches[i:i + most][-1].stop)) for i in range(0, len(batches), most))
    for first, rows in slices:
        pull_head, pulled = fisher.pull_head_chunks, []
        if logit_mask is not None:
            def pull_head(hidden, lm_head, mask=logit_mask[rows], pulled=pulled):
                # The sweep pulls the head once per group, in fit order.
                start = sum(pulled)
                pulled.append(len(hidden))
                return fisher.pull_head_chunks(hidden, lm_head, logit_mask=mask[start:start + len(hidden)],
                                               allow_empty=True)
        with ExitStack() as scope:
            allocate = planes(tiers, scope, fit.device, stages=batch + 2)
            reverse_fisher_sweep(model, fit[rows], layers, lambda i, j: taps(i, first + j), _fisher_planes(place, sweep_budget_bytes),
                                 pull_head, batch=batch, stream=counted if stream else None,
                                 reserve=partial(_reserve_head, guard, **beside))
        require(logit_mask is None or sum(pulled) == rows.stop - rows.start, "Fisher head pulls differ from fit rows")


def _fisher_requested(spec):
    enabled = spec.get("capture_hout_diag", False)
    require(type(enabled) is bool, "capture_hout_diag must be boolean")
    return enabled


def _completion_logit_mask(spec, fit_mask, shape):
    """Completion logit positions when the draw is completion-scoped, else ``None``."""
    if stage1_token_scope(spec, fit_mask is not None) == "all":
        return None
    return completion_logit_mask(fit_mask, shape)


def _fisher_logit_mask(spec, fit_mask, shape):
    """The output Fisher prices the B2 positions: completion targets when the draw is completion-scoped."""
    if not _fisher_requested(spec):
        return None
    return _completion_logit_mask(spec, fit_mask, shape)


def _publish_fisher(fisher, output, keys, shapes, tokens):
    from safetensors.torch import save
    return write(output, "hout_diags.safetensors", save(fisher.finish(keys, shapes, tokens)))


def _fit_entry_bytes(cols, rows):
    return 4 * cols * (cols + rows) + 16384


def _write_bytes(cols, rows):
    # Host tensors, one serialized entry and the finite-value check.
    return 4 * cols * (cols + rows) + _fit_entry_bytes(cols, rows) + FINITE_SCRATCH_BYTES


class _SharedEntryDigest(SerializedEntryDigest):
    """Keep Torch's per-unit archive and hash. Reuse identical extents in its sibling."""

    def __init__(self, ceiling, original, chunks, required):
        super().__init__(max_bytes=ceiling)
        self.original, self.chunks = original, chunks
        self.required = required
        self.shared_bytes = 0

    def sink(self, handle):
        if self.original:
            path, signature = self.original
            with path.open("rb") as source:
                require(file_stat_signature(os.fstat(source.fileno())) == signature, "Hessian changed before clone")
                if not _clone_file(handle, source):
                    require(not self.required, "required Hessian clone unavailable")
                    return super().sink(handle)
                require(file_stat_signature(os.fstat(source.fileno())) == signature, "Hessian changed during clone")

        def write(data):
            if len(data) >= 4096:
                extent = handle.tell(), len(data)
                digest = bytes_sha256digest(data)
                if not self.original:
                    self.chunks[extent] = digest
                elif self.chunks.get(extent) == digest:
                    handle.seek(len(data), os.SEEK_CUR)
                    self.shared_bytes += len(data)
                    return len(data)
            return handle.write(data)

        def flush():
            handle.flush()
            if self.original:
                handle.truncate(self.bytes)

        return super().sink(SimpleNamespace(write=write, flush=flush))


_alignment_lock = Lock()
_alignment_users = 0
_SHARED_ALIGNMENT = 1024


@contextmanager
def _fit_alignment(*, worker=False):
    from torch.utils.serialization import config

    global _alignment_users, _prior_alignment
    with _alignment_lock:
        if not _alignment_users:
            _prior_alignment = config.save.storage_alignment
            # Only a process-wide setting persists outside a fresh context.
            Context().run(setattr, config.save, "storage_alignment", _SHARED_ALIGNMENT)
        _alignment_users += 1
    try:
        local = worker and config.save.storage_alignment != _SHARED_ALIGNMENT
        with config.patch("save.storage_alignment", _SHARED_ALIGNMENT) if local else nullcontext():
            yield
    finally:
        with _alignment_lock:
            _alignment_users -= 1
            if not _alignment_users:
                Context().run(setattr, config.save, "storage_alignment", _prior_alignment)


def _write_fit_groups(output, groups, require_clone=False):
    from tessera.tensor_digest import tensor_identity  # The fit reference grammar binds Tessera's identity recipe.
    records = []
    while groups:
        keys, count, tensors = groups.pop()
        hessian, inputs, maximum = tensors() if callable(tensors) else tensors
        del tensors
        cache.require_zero_capture_statistics(keys, count, maximum, inputs, hessian)
        require(isfinite(maximum)
                and bounded_cpu_float32_isfinite(hessian, max_scratch_bytes=FINITE_SCRATCH_BYTES)
                and bounded_cpu_float32_isfinite(inputs, max_scratch_bytes=FINITE_SCRATCH_BYTES),
                f"nonfinite fit capture for {keys}")
        identity = tensor_identity(hessian)
        ceiling = _fit_entry_bytes(hessian.shape[0], inputs.shape[0])
        shared = len(keys) > 1 and hessian.nbytes >= 4096
        require(not require_clone or shared, f"required shared Hessian inputs differ for {keys}")
        original, chunks = None, {}
        # Keep the tensor offsets stable when the embedded unit names have different lengths.
        with _fit_alignment(worker=True) if shared else nullcontext():
            for key in keys:
                digest = (_SharedEntryDigest(ceiling, original, chunks, require_clone) if shared
                          else SerializedEntryDigest(max_bytes=ceiling))
                path = write_activation_cache_entry(output / "inputs", key, inputs, source=cache.SOURCE,
                    durable=True, serialized_digest=digest, hessian=hessian, count=count, max_abs=maximum)
                stat = path.stat()
                require((stat.st_dev, stat.st_ino) == digest.file_identity and stat.st_size == digest.bytes,
                        f"Hessian entry changed for {key}")
                if require_clone and original is not None:
                    require(digest.shared_bytes >= hessian.nbytes,
                            f"required shared Hessian write failed for {key}")
                if original is None:
                    original = path, file_stat_signature(stat)
                release_activation_cache_file_pages(path, expected_stat=stat, durable=False)
                entry = dict(path=str(path.relative_to(output)), sha256=digest.hexdigest())
                records.append((key, entry, count, maximum, identity, digest.bytes))
        del hessian, inputs
    return records


class _FitWrites:
    """Limit the host tensors and serializer workspace before each transfer."""

    def __init__(self, output, keys, guard, budget, required_clones=()):
        self.output, self.keys, self.guard, self.budget = output, keys, guard, budget
        self.required_clones = required_clones
        device = torch.device(getattr(guard, "device", "cpu"))
        self.capability = capability(device)
        self.ahead = device.type == "cuda" and not self.capability.unified  # Unified memory gains nothing from a copy in flight.
        self.limit = budget
        self.workers = max(1, min(4, ENGINE.width - 1))
        self.pending = {}
        self.entries, self.counts, self.maxima, self.identities = {}, {}, {}, {}
        self.max_file = 0

    def _charge(self, cols, rows):
        """The host bytes of one entry, and whether its copy can run ahead. A pinned request rounds up."""
        size, charge = 4 * cols**2, _write_bytes(cols, rows)
        pinned = charge + pinned_allocation_bytes(size) - size + pinned_allocation_bytes(4)  # The maximum has its own page.
        return (pinned, True) if self.ahead and pinned <= self.budget else (charge, False)

    def collect(self, job):
        for key, entry, count, maximum, identity, size in job.result():
            require(key not in self.entries, f"duplicate Hessian for {key}")
            self.entries[key], self.counts[key] = entry, count
            self.maxima[key], self.identities[key] = maximum, identity
            self.max_file = max(self.max_file, size)
        del self.pending[job]

    def drain(self):
        while self.pending:
            self.collect(next(iter(self.pending)))

    def reserve(self, charges, *, budgets=(0,), cpu_bytes=0, device_bytes=0):
        """Admit the writer window with the largest device budget that fits, largest first."""
        self.drain()
        largest = sorted(charges, reverse=True)[:self.workers]
        self.limit = min(sum(largest), self.budget)
        budget = budgets[-1]
        if largest and hasattr(self.guard, "reservation_probe"):
            probe = self.guard.reservation_probe()
            def fits(size):
                return reserve_allocation(probe, "fit writer window", cpu_bytes=cpu_bytes + self.limit,
                                          device_bytes=device_bytes + size)
            while len(largest) > 1 and not fits(budget):
                largest.pop()
                self.limit = min(sum(largest), self.budget)
            budget = next((size for size in budgets[:-1] if fits(size)), budget)
        reserve_allocation(self.guard.check, "before fit Hessian writes", cpu_bytes=cpu_bytes + self.limit,
                           device_bytes=device_bytes + budget)
        return budget

    def submit(self, names, count, charge, stage):
        require(charge <= self.budget, f"hessian_write_budget_bytes needs {charge} bytes")
        while len(self.pending) >= self.workers or sum(self.pending.values()) + charge > self.limit:
            self.collect(next(iter(self.pending)))
        keys = tuple(self.keys[n] for n in names)
        required = any(key in self.required_clones for key in keys)
        self.pending[ENGINE.submit(_write_fit_groups, self.output, [(keys, count, stage())], required)] = charge

    @_fit_alignment()
    def write_layers(self, layers, lease, *, cuda):
        try:
            while True:
                for job in tuple(self.pending):
                    if job.done():
                        self.collect(job)
                if self.pending and (self.capability.unified or sum(self.pending.values()) >= self.budget
                        or not self.guard.reservation_probe()("fit writer overlap", reserve_bytes=self.budget)):
                    self.drain()
                grams = next(layers, None)
                if grams is None:
                    break
                lease.require_unchanged()
                charges = {names: self._charge(g.cols, sum(map(len, g.prefix))) for names, g in grams.items()}
                self.reserve([charge for charge, _ in charges.values()])
                for names, (charge, ahead) in charges.items():
                    gram = grams.pop(names)
                    self.submit(names, gram.count, charge, gram.staged_tensors if ahead else gram.host_tensors)
                    del gram
                if cuda:
                    torch.cuda.empty_cache()
                self.guard.check("after fit Hessian pass")
            self.drain()
        finally:
            wait(self.pending)
            self.pending.clear()
            layers.close()
        return self.entries, self.counts, self.maxima, self.identities, self.max_file


def _sync_capture(output):
    import ctypes

    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if ctypes.CDLL(None, use_errno=True).syncfs(fd):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), output)
    finally:
        os.close(fd)


def _routed_coverage(stacks, members, keys, counts):
    """Each down row is one routed visit. Streamed gate/up counts include every layer token."""
    if not stacks:
        return None

    def summary(rows):
        visited = sum(n > 0 for n in rows)
        p5, median, p95 = np.percentile(rows, [5, 50, 95], method="linear").tolist()
        return dict(visited_experts=visited, total_experts=len(rows), zero_visit_experts=len(rows) - visited,
                    min=min(rows), p5=p5, median=median, p95=p95, max=max(rows))

    visits = {}
    for name, stack in stacks.items():
        roles = tuple(members[name])
        rows = [counts[keys[roles[down]]] for _, _, down in expert_role_indices(roles)]
        require(rows and len(rows) == stack.get("experts", len(rows)), f"incomplete routed visits at {name}")
        visits[name] = rows
    return dict(layers={name: summary(rows) for name, rows in visits.items()},
                total=summary([n for rows in visits.values() for n in rows]))


def _publish_fit_reference(output, final_output, *, spec, calibration, counts, identities, census, manifest, max_file,
                           coverage, hout=None):
    from tessera.errors import GrammarError
    from tessera.hessian_capture import LOAD_SCHEMA, MAX_METADATA_BYTES

    output = output.resolve()
    meta = {name: torch.empty(item["shape"], dtype=torch.float32, device="meta") for name, item in identities.items()}
    policy = dict(schema=LOAD_SCHEMA, max_metadata_bytes=MAX_METADATA_BYTES, max_file_bytes=max_file,
                  max_hessian_bytes=max(h.nbytes for h in meta.values()))
    descriptor = cache.canonical_hessian_reference_descriptor(
        hessians=meta, counts=counts, identities=identities, provenance=dict(calibration, hessian_role="fit"),
        canonical_capture=dict(path=output / manifest["path"], sha256=manifest["sha256"]),
        census_path=output / census["path"], load_policy=policy)
    published_paths = {key: dict(descriptor[key], path=str(final_output / record["path"]))
                       for key, record in (("canonical_capture", manifest), ("census", census))}
    bound = max(census["byte_count"], manifest["byte_count"],
                *(len(indent2_json_file_bytes(doc)) for doc in (descriptor, descriptor | published_paths)))
    require(bound <= MAX_METADATA_BYTES, "fit reference metadata exceeds Tessera's size limit")
    descriptor["load_policy"]["max_metadata_bytes"] = bound
    validation = output / "staged.references.json"
    try:
        cache.write_hessian_reference(validation, descriptor)
    except GrammarError as error:
        raise ValueError(f"Tessera refused the fit Hessian reference: {error}") from error
    validation.unlink()
    ref = write(output, "hessian_capture.references.json", indent2_json_file_bytes(descriptor | published_paths))
    receipt = dict(inputs=spec, capture_manifest=manifest, census=census, hessian_reference=ref)
    if coverage or "moe_hessian_eps" in calibration:
        receipt["resolved_moe_hessian_eps"] = calibration.get("moe_hessian_eps")
    if coverage:
        receipt["routed_expert_coverage"] = coverage
    if hout:
        receipt["hout_diags"] = hout
        write(output, "hout_diags.pin.json", codec.encoded(hout))
    write(output, "hessians.json", codec.encoded(receipt))
    write(output, "hessian_capture.pin.json", codec.encoded(ref))


def _fit_inputs(plan, spec, base, device):
    from tessera.checkpoint_identity import SourceSnapshot

    measured_environment(plan, spec, "capture", capture_only=True)
    width, max_rows = spec.get("layers_per_pass", 2), spec.get("max_act_rows", 1)
    require(all(type(v) is int and v > 0 for v in (width, max_rows)), "invalid layers_per_pass or max_act_rows")
    fit, calibration, fit_mask = campaign_fit_draw(plan, spec, base, include_mask=True)
    fit = fit.to(device=device, dtype=torch.long)
    guard = campaign_capture_guard(fit.device)
    source = Path(plan["model"])
    lease = SourceSnapshot(source, lambda path: file_stat_signature(path.stat()))
    for path in cache.capture_source_files(source):
        lease.watch(path)
    for row in plan["shared_files"].get("files", {}).values():
        path = Path(row["source"])
        for item in (path, path.parent / "row-binding.json", path.parent / "ngram.index.json"):
            lease.watch(item)
    return width, max_rows, fit, fit_mask, calibration, guard, lease


def capture_hessians(spec, base, output, *, final_output, device="cuda", peers=()):
    """``peers`` names more devices of the same class. They change the time of a capture, never its bytes."""
    require_spark_host()
    budget = _fisher_budget(spec["fisher_sweep_budget_bytes"]) if "fisher_sweep_budget_bytes" in spec else None
    device, *peers = replica_devices([device, *peers])
    require(not policy_is_active(), "resident Hessian capture requires direct authenticated shard reads")
    plan = read_pin(base, spec["plan_inputs"])
    topology = read_pin(base, spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different Hessian topology")
    width, max_rows, fit, fit_mask, calibration, guard, lease = _fit_inputs(plan, spec, base, device)
    completion_mask = _completion_logit_mask(spec, fit_mask, fit.shape)
    requested, batch = _fisher_requested(spec), campaign_experts(plan)[1]
    source = Path(plan["model"])
    blocks = producer_blocks(plan, topology)
    keys, shapes, limit, required_clones = _fit_preflight(source, plan, (b["members"] for b in blocks), spec, output)
    expected = read_pin(base, spec["source_files"])
    producer = dict(files=expected, config_sha256=plan["config_sha256"],
                    auxiliary_sha256={INDEX: plan["index_sha256"]} if plan["index_sha256"] is not None else {})
    with (patch.dict(os.environ, {DEV_MODE_ENV: CERTIFIED_VALUE}),
          cache.CaptureSourceAuthentication.recording(source, producer, resource_check=guard.check,
                                                      release_read_pages=True) as owner,
          ExitStack() as teachers):
        model, profile, stream = teachers.enter_context(
            capture_teacher(plan, spec, base, output, guard, source_authentication=owner))
        if requested and budget is not None and (replay := _replay_layers(model)):
            _, layout = _fisher_layout(model, replay[0], profile, fit.shape[1])
            count = min(1 + len(peers), -(-len(fit) // batch))
            minimum = count * min(batch, len(fit)) * sum(layout)
            require(budget >= minimum, f"fisher_sweep_budget_bytes needs {minimum} bytes for one group per replica")
        receipt = owner.authenticate_complete_source()
        source_files = {row["name"]: row["sha256"] for row in receipt["verified_files"]}
        require_hessian_source(plan, expected, source_files)
        modules = {profile.live_to_recipe_name(k): v for k, v in model.named_modules()}
        layers = _capture_roster(plan, blocks, profile, modules, keys, shapes)
        traces = _fit_route_tensors(plan, spec, base, output, fit, modules)
        replicas = []
        for peer in peers:
            peer_guard = campaign_capture_guard(peer)
            other, peer_profile, peer_stream = teachers.enter_context(
                capture_teacher(plan, spec, base, output, peer_guard, source_authentication=owner))
            named = {peer_profile.live_to_recipe_name(k): v for k, v in other.named_modules()}
            replicas.append(Replica(other, fit.to(peer), _capture_roster(plan, blocks, peer_profile, named, keys, shapes),
                                    {named[n]: tuple(t.to(peer) for t in traces[modules[n]]) for n in plan["stacks"]},
                                    peer_guard, peer_stream))
        writes = _FitWrites(output, keys, guard, limit, required_clones)
        routed = (_RoutedFit(spec, writes, {modules[n]: n for n in plan["stacks"]},
                             inflight=stream and (lambda: (stream.inflight()[0], sum(
                                 s.inflight()[1] for s in (stream, *(r.stream for r in replicas)) if s))))
                  if routed_hessian_policy(spec) else None)
        masked_units = set()
        passes = _fit_layers(model, profile, fit, layers, traces, max_rows, guard, width,
                             batch=batch, routed=routed, stream=stream, writes=writes,
                             completion_mask=completion_mask, masked_units=masked_units, peers=replicas)
        entries, counts, maxima, identities, max_file = writes.write_layers(passes, lease, cuda=fit.is_cuda)
        hout = None
        if requested:
            fisher = _fit_fisher(model, fit, layers, traces, batch, guard, stream,
                                 sweep_budget_bytes=budget, logit_mask=completion_mask, peers=replicas)
            hout = _publish_fisher(fisher, output, keys, shapes,
                                   fit.numel() if completion_mask is None else int(completion_mask.sum()))
        lease.require_unchanged()
    runtime = dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=version("transformers"))
    fields = dict(model_load_contract=_load_contract(model, replicas),
                  capture_runtime=runtime, attention_implementation="eager")
    if completion_mask is not None:
        fields["terminal_input_gram_token_scope"] = "completion"
        fields["terminal_input_gram_units"] = sorted(keys[m] for m in masked_units)
    if hout:
        fields.update(hout_diag_sha256=hout["sha256"], hout_diag_provenance=fisher.provenance)
    if routed:
        require(routed.receipts.keys() == plan["stacks"].keys(), "incomplete routed Hessian layer receipts")
        fields.update(moe_hessian_mode=calibration["moe_hessian_mode"], moe_hessian_eps=routed.eps,
                      moe_hessian_layers=routed.receipts)
    census = write(output, "census.json", codec.encoded(dict(model=plan["model"], unit_shapes=shapes,
                    counts=counts, max_abs=maxima, **fields)))
    identity = cache.bind_capture_source(dict(schema=cache.SCHEMA, census_sha256=census["sha256"],
        calibration=calibration, max_act_rows=max_rows, storage_source=cache.SOURCE, units=shapes, **fields), source_files)
    unrouted = sorted(key for name, key in keys.items() if name in plan["expert_units"] and counts[key] == 0)
    if unrouted:
        identity["unrouted_experts"] = unrouted
    manifest = cache.validate_capture_contract(dict(schema=cache.SCHEMA, status="complete", identity=identity, entries=entries))
    record = write(output, "capture_manifest.json", codec.encoded(manifest))
    coverage = _routed_coverage(plan["stacks"], {b["module"]: b["members"] for b in blocks}, keys, counts)
    _publish_fit_reference(output, final_output, spec=spec, calibration=calibration, counts=counts, identities=identities,
                           census=census, manifest=record, max_file=max_file, hout=hout, coverage=coverage)
    _sync_capture(output)


def _mtp_capture_roster(mtp_plan, mtp_modules, keys, shapes):
    dense, packed = {}, {}
    for group, members in sorted(mtp_plan["members"].items()):
        if group in mtp_plan["stacks"]:
            experts = mtp_modules.get(group)
            require(experts is not None, f"missing live MTP expert stack {group}")
            by_parent = defaultdict(lambda: defaultdict(list))
            for member in members:
                unit = mtp_plan["expert_units"][member]
                parent = unit["source_tensor"].removesuffix(".weight").rsplit(".", 1)[-1]
                weight = getattr(experts, parent, None)
                require(weight is not None and weight.ndim >= 3 and 0 <= unit["expert"] < weight.shape[0]
                        and weight.shape[-1] == unit["cols"], f"live MTP expert weight shape differs for {member}")
                by_parent[parent][unit["expert"]].append(member)
            packed[experts] = {p: {e: tuple(ms) for e, ms in exps.items()} for p, exps in by_parent.items()}
        else:
            for member in members:
                mod = mtp_modules.get(member)
                require(isinstance(mod, torch.nn.Linear) and list(mod.weight.shape) == shapes[keys[member]],
                        f"live MTP linear shape differs for {member}")
                dense[member] = mod
    return dense, packed


def _capture_mtp_packed(experts, groups, grams, max_rows, hidden_states, top_k_index, top_k_weights, *, grouped=False, fisher=None, observations=None):
    require(top_k_index.ndim == 2 and top_k_index.shape[0] == hidden_states.shape[0]
            and top_k_weights.shape == top_k_index.shape, "unexpected MTP expert routing tensor shape")
    flat_ids = top_k_index.reshape(-1)
    require(flat_ids.numel() == 0
            or (int(flat_ids.min()) >= 0 and int(flat_ids.max()) < experts.num_experts),
            "MTP expert routing ids out of bounds")
    if fisher is not None:
        fisher.record_routes(groups, top_k_index, experts.num_experts)
    if observations is not None:
        observations.append((hidden_states.detach(), top_k_index.detach(), top_k_weights.detach()))
    if grouped:
        record = {}
        out = grouped_experts.experts(experts, hidden_states, top_k_index, top_k_weights, record)
        starts = [0, *record["ends"].tolist()]
        require(starts[-1] == top_k_index.numel(), "MTP expert stack received sentinel expert ids")
        for parent, tap in zip(("gate_up_proj", "down_proj"), record["taps"], strict=True):
            rows = record[parent]
            for expert, names in sorted(groups.get(parent, {}).items()):
                start, end = starts[expert], starts[expert + 1]
                if end > start:
                    if names in grams:
                        grams[names].accumulate(rows[start:end].detach(), max_rows)
                    if fisher is not None:
                        fisher.tap(names, tap, (start, end))
        return out
    slots = top_k_index.T.flatten()
    counts = slots.bincount(minlength=experts.num_experts + 1).tolist()
    order = slots.argsort(stable=True)
    positions = order.div(hidden_states.shape[0], rounding_mode="floor")
    tokens = order % hidden_states.shape[0]
    result = torch.zeros_like(hidden_states)
    start = 0
    for expert, count in enumerate(counts[:experts.num_experts]):
        if count == 0:
            continue
        end = start + count
        i, k = tokens[start:end], positions[start:end]
        x = hidden_states[i]
        gate_up = torch.nn.functional.linear(x, experts.gate_up_proj[expert])
        if fisher is not None and expert in groups.get("gate_up_proj", {}):
            fisher.tap(groups["gate_up_proj"][expert], gate_up)
        gate, up = gate_up.chunk(2, dim=-1)
        z = experts.act_fn(gate) * up
        down = torch.nn.functional.linear(z, experts.down_proj[expert])
        if fisher is not None and expert in groups.get("down_proj", {}):
            fisher.tap(groups["down_proj"][expert], down)
        y = down * top_k_weights[i, k, None]
        result.index_add_(0, i, y.to(result.dtype))
        for parent, rows in (("gate_up_proj", x), ("down_proj", z)):
            names = groups.get(parent, {}).get(expert)
            if names in grams:
                grams[names].accumulate(rows.detach(), max_rows)
        start = end
    return result


def _route_checks_for(traces, batches, sequence, seen):
    def route_check(module):
        require(module not in seen, "native forward repeated a routed stack")
        seen.add(module)
        ids, weights = traces[module]
        rows = slice(batches[sequence].start, batches[sequence].stop)
        return ids[rows].reshape(-1, ids.shape[-1]), weights[rows].reshape(-1, weights.shape[-1])
    return [(m, {}, partial(route_check, m)) for m in traces]


def _collect_mtp_body_hidden(model, profile, fit, traces, guard, batches):
    body, layers = _get_layer_list(model)
    replay = _replay_layers(model)
    if replay is not None:
        config, _, layers = replay
        ownership = {child: i for i, layer in enumerate(layers) for child in layer.modules()}
        routes = defaultdict(dict)
        for module, trace in traces.items():
            routes[ownership[module]][module] = trace
        hidden, calls, _ = _decoder_inputs(model, fit, batches, config, guard, "before MTP body residual replay")
        for i, layer in enumerate(layers):
            layer_routes = routes[i]
            with torch.no_grad():
                for sequence, call in enumerate(calls):
                    args, kwargs = call[i]
                    seen = set()
                    with projection_taps({}, _route_checks_for(layer_routes, batches, sequence, seen),
                                         lambda *a, **k: None):
                        hidden[sequence] = decoder_output(layer, hidden[sequence], args, kwargs, len(batches[sequence]))
                    require(seen == layer_routes.keys(), "native forward missed a routed stack")
                    call[i] = None
        residuals = hidden
        head_inputs = None
        if profile.mtp_body_hidden(residuals[0], None) is None:
            norm = getattr(body, "norm", None)
            with torch.no_grad():
                head_inputs = [
                    norm(profile.collapse_hidden_after_layers(h, body)) if norm is not None
                    else profile.collapse_hidden_after_layers(h, body)
                    for h in residuals
                ]
        return body, residuals, head_inputs

    # Fallback path for synthetic or non-replay models: enforce pinned traces before publishing.
    residuals, head_inputs = [], []
    head = getattr(model, "lm_head", None)
    with torch.no_grad(), ExitStack() as stack:
        def cap_last(_mod, _args, out):
            residuals.append((out[0] if isinstance(out, tuple) else out).detach())

        def cap_head(_mod, args, kwargs):
            x = args[0] if args else next(iter(kwargs.values()))
            head_inputs.append(x.detach())

        stack.enter_context(layers[-1].register_forward_hook(cap_last))
        if head is not None:
            stack.enter_context(head.register_forward_pre_hook(cap_head, with_kwargs=True))
        for sequence, b in enumerate(batches):
            seen = set()
            with projection_taps({}, _route_checks_for(traces, batches, sequence, seen), lambda *a, **k: None):
                model(input_ids=fit[b.start:b.stop], use_cache=False)
            require(seen == traces.keys(), "native forward missed a routed stack")
    require(len(residuals) == len(batches), "native forward did not produce final body residuals for every batch")
    return body, residuals, (head_inputs if len(head_inputs) == len(batches) else None)


class MtpReplica(NamedTuple):
    """One body teacher and its MTP module on one device."""
    model: Any
    profile: Any
    wrapper: Any
    fit: torch.Tensor
    dense: dict
    packed: dict
    traces: dict
    guard: Any


def _fit_mtp_layer(model, profile, mtp_wrapper, fit, dense, packed, traces, max_rows, guard, *,
                   batch=1, width=2, experts_impl="eager", fisher=None, routed=None, peers=()):
    """Fit the MTP layers ``width`` at a time. Batch ``j`` runs whole on replica ``j % N``, as in ``_fit_layers``."""
    home = MtpReplica(model, profile, mtp_wrapper, fit, dense, packed, traces, guard)
    require(fit.shape[1] >= 2, "MTP Hessian capture requires sequence length >= 2")
    use_grouped = experts_impl == grouped_experts.IMPLEMENTATION
    batches = [range(s, min(s + batch, fit.shape[0])) for s in range(0, fit.shape[0], batch)]
    replicas = _fit_replicas(home, peers, batches)
    count = len(replicas)
    owned, devices = [batches[r::count] for r in range(count)], [v.fit.device for v in replicas]
    inputs = list(replica_windows(
        lambda v, own: _collect_mtp_body_hidden(v.model, v.profile, v.fit, v.traces, v.guard, own), owned, replicas, devices))
    fishers, fold_charge = [fisher] * count, dict(cpu_bytes=0, device_bytes=0)
    if fisher is not None and count > 1:
        length, vocab = fit.shape[1] - 1, home.model.lm_head.out_features
        states = fisher.draw_states((draw_sizes(length, vocab) for _ in range(len(fit))), vocab)
        fold = FisherFold(fisher, len(batches))  # Each window joins its batches, so at most ``count`` of them wait.
        visited = {m: (torch.arange(m.num_experts).repeat(count), None) for m in home.packed}
        fold_charge = _fisher_fold_charge({"mtp": [(home.dense, None), *(({}, stack) for stack in home.packed.items())]}, visited,
                                          count, cpu=not fit.is_cuda, head=home.model.lm_head,
                                          pulls=_head_pulls(home.model, min(batch, len(fit)), length))
        fishers = [FisherShard(fold, range(r, len(batches), count), [row for b in own for row in b], states)
                   for r, own in enumerate(owned)]
    owners = [{child: i for i, layer in enumerate(v.wrapper.mtp.layers) for child in layer.modules()} for v in replicas]
    selected = sorted({owners[0][m] for m in (*home.dense.values(), *home.packed)})
    for indices in batched(selected, width):
        active = [{m for m, i in owner.items() if i in indices} for owner in owners]

        def fit_batches(r, sequences):
            return _fit_mtp_pass(replicas[r], owned[r], sequences, inputs[r], active[r], max_rows, use_grouped, fishers[r], routed, fold_charge)

        if count == 1:
            grams, observed = fit_batches(0, range(len(batches)))
        else:
            plans = [_fit_mtp_plan(v, own, on, max_rows, routed) for v, own, on in zip(replicas, owned, active, strict=True)]
            host, sizes = _joint_charge([plan[-1] for plan in plans], plans[0][1].values(), max_rows)
            for v, size in zip(replicas, sizes, strict=True):  # A Fisher fold that is closed charges nothing.
                extra = fold_charge if fishers[0] is not None else dict(cpu_bytes=0, device_bytes=0)
                reserve_allocation(v.guard.check, "before replicated MTP pass", cpu_bytes=host + extra["cpu_bytes"],
                                   device_bytes=size + extra["device_bytes"])
            with closing(replica_windows(fit_batches, ([j // count] for j in range(len(batches))), range(count), devices)) as parts:
                grams, observed = _fold_fit(parts, max_rows, fit.device)
        counts = {name: gram.count for names, gram in grams.items() for name in names}
        expected_tokens = fit.shape[0] * (fit.shape[1] - 1)
        missing = {name for name, module in home.dense.items() if module in active[0] and counts[name] != expected_tokens}
        require(not missing, f"unexpected MTP dense fit row count for {sorted(missing)[:3]}")
        for module, rows in zip(_mtp_routed(home, active[0], routed), observed, strict=True):
            routed.write_layer(module, home.packed[module]["gate_up_proj"], rows, max_rows)
        if count > 1 and fishers[0] is not None:
            fold.close(fishers, fit.device, guard)
        yield grams
        fishers = [None] * count  # The first pass taps all outputs and samples the draft labels once.


def _mtp_routed(view, active, routed):
    return [m for m in view.packed if m in active and routed and "gate_up_proj" in view.packed[m]]


def _fit_mtp_plan(view, batches, active, max_rows, routed):
    """The selected projections, their input widths, the sibling streams and the memory charge of one replica's pass."""
    fit, dense, packed = view.fit, view.dense, view.packed
    projections = {n: m for n, m in dense.items() if m in active}
    widths = {(name,): mod.weight.shape[1] for name, mod in projections.items()}
    widths.update((siblings, getattr(experts, parent).shape[-1]) for experts, parents in packed.items() if experts in active
                  for parent, exps in parents.items() if routed is None or parent != "gate_up_proj" for siblings in exps.values())
    streams, stacks = _DenseStreams(projections), _mtp_routed(view, active, routed)
    tokens = max(map(len, batches)) * (fit.shape[1] - 1)
    scratch = 8 * max(widths.values(), default=0)**2
    return projections, widths, streams, dict(cpu_bytes=4 * max_rows * sum(widths.values()),
        device_bytes=streams.gram_bytes(widths, tokens) + scratch
        + (routed.workspace(stacks, fit.shape[0] * (fit.shape[1] - 1)) if stacks else 0))


def _fit_mtp_pass(view, batches, sequences, inputs, active, max_rows, use_grouped, fisher, routed, fold_charge):
    """Run ``sequences`` of this replica's ``batches``. Return the Grams and the routed gate/up inputs."""
    model, profile, mtp_wrapper, fit, dense, packed, _, guard = view
    body, residuals, head_inputs = inputs
    projections, widths, streams, charge = _fit_mtp_plan(view, batches, active, max_rows, routed)
    grams = {names: _FitGram(cols) for names, cols in widths.items()}
    observations = {m: [] for m in _mtp_routed(view, active, routed)}
    streams.reserve(guard, "before MTP Hessian pass", charge)
    with torch.set_grad_enabled(fisher is not None), ExitStack() as scope:
        for name, mod in dense.items():
            def observe_linear(_mod, args, kwargs, _name=name):
                x = args[0] if args else next(iter(kwargs.values()))
                streams.observe(_name, x, grams, max_rows)
            if fisher is not None:
                scope.enter_context(mod.register_forward_hook(lambda _m, _args, out, n=name: fisher.tap((n,), out)))
            if name in projections:
                scope.enter_context(mod.register_forward_pre_hook(observe_linear, with_kwargs=True))
        for experts, groups in packed.items():
            scope.enter_context(patch.object(
                experts, "forward",
                partial(_capture_mtp_packed, experts, groups, grams, max_rows, grouped=use_grouped, fisher=fisher,
                        observations=observations.get(experts))))
        for sequence in sequences:
            b = batches[sequence]
            body_h = profile.mtp_body_hidden(
                residuals[sequence], None if head_inputs is None else head_inputs[sequence])
            require(body_h is not None, "profile returned no body hidden states for MTP capture")
            next_ids = fit[b.start:b.stop, 1:]
            embeds = body.embed_tokens(next_ids)
            h_in = body_h[:, :-1]
            pos = torch.arange(h_in.shape[1], device=fit.device, dtype=torch.long).unsqueeze(0).expand(h_in.shape[0], -1)
            draft = mtp_draft_hidden(mtp_wrapper.mtp, body, model, embeds, h_in, pos)
            if fisher is not None:
                draft.backward(fisher.pull_head(draft, model.lm_head, reserve=partial(_reserve_head, guard, **fold_charge)))
                fisher.commit("mtp", sequence)
    return streams.combine(grams), list(observations.values())


def capture_mtp_hessians(spec, base, output, *, final_output, device="cuda", peers=()):
    """Capture canonical fit Hessians for planned mtp.layers.* modules as a disjoint child reference."""
    from .model_profiles.base import load_complete_mtp_state_dict

    require_spark_host()
    device, *peers = replica_devices([device, *peers])
    require(not policy_is_active(), "resident MTP Hessian capture requires direct authenticated shard reads")
    plan = read_pin(base, spec["plan_inputs"])
    require(plan.get("mtp_plan"), "capture-mtp-hessians requires mtp_plan in plan_inputs")
    read_pin(base, spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different MTP Hessian topology")
    width, max_rows, fit, _, calibration, guard, lease = _fit_inputs(plan, spec, base, device)
    source = Path(plan["model"])
    mtp_plan = plan["mtp_plan"]
    keys, shapes, limit, required_clones = _fit_preflight(source, mtp_plan, mtp_plan["members"].values(), spec, output)
    expected = read_pin(base, spec["source_files"])
    producer = dict(files=expected, config_sha256=plan["config_sha256"],
                    auxiliary_sha256={INDEX: plan["index_sha256"]} if plan["index_sha256"] is not None else {})
    with (patch.dict(os.environ, {DEV_MODE_ENV: CERTIFIED_VALUE}),
          cache.CaptureSourceAuthentication.recording(source, producer, resource_check=guard.check,
                                                      release_read_pages=True) as owner):
        experts_impl, batch = campaign_experts(plan)

        def load(device, fit, guard, traces=None):
            """One body and MTP replica. Its body state comes from the same pinned routes as the first one's."""
            model, profile, _ = native_teacher(plan, spec, base, output, device=device, source_authentication=owner,
                resource_check=guard.check, prefetch_headroom=(
                    lambda: min(guard.headroom_bytes(), guard.device_headroom_bytes())) if fit.is_cuda else None)
            require(profile.has_mtp(), f"profile {profile.name} does not support MTP Hessian capture")
            if traces is None:
                receipt = owner.authenticate_complete_source()
                source_files.update((row["name"], row["sha256"]) for row in receipt["verified_files"])
                require_hessian_source(plan, expected, source_files)
            text_cfg = getattr(model.config, "text_config", model.config)
            mtp = profile.build_mtp_module(text_cfg)
            require(mtp is not None, f"profile {profile.name} returned no MTP module")
            raw_mtp = profile.read_mtp_source_state_dict(str(source))
            load_complete_mtp_state_dict(profile, mtp, raw_mtp, where="pact capture-mtp-hessians", assign=True)
            del raw_mtp
            head_dtype = next(model.parameters()).dtype
            mtp_wrapper = torch.nn.Module()
            mtp_wrapper.add_module("mtp", mtp)
            # Move to device without casting FP32 buffers (e.g. rotary_emb.inv_freq); cast floating params only.
            mtp_wrapper.to(device=fit.device).eval().requires_grad_(False)
            for param in mtp_wrapper.parameters():
                if param.is_floating_point() and param.dtype != head_dtype:
                    param.data = param.data.to(dtype=head_dtype)
            mtp_modules = dict(mtp_wrapper.named_modules())
            dense, packed = _mtp_capture_roster(mtp_plan, mtp_modules, keys, shapes)
            if experts_impl == grouped_experts.IMPLEMENTATION and packed:
                for experts in packed:
                    require(grouped_experts.supports(experts),
                            f"MTP expert stack {type(experts).__name__} does not support {grouped_experts.IMPLEMENTATION}")
                grouped_experts.use(mtp_wrapper)
            modules = {profile.live_to_recipe_name(k): v for k, v in model.named_modules()}
            traces = (_fit_route_tensors(plan, spec, base, output, fit, modules) if traces is None else
                      {modules[n]: tuple(t.to(fit.device) for t in pair) for n, pair in zip(plan["stacks"], traces, strict=True)})
            return MtpReplica(model, profile, mtp_wrapper, fit, dense, packed, traces, guard), mtp_modules

        source_files = {}
        home, mtp_modules = load(device, fit, guard)
        model = home.model
        replicas = [load(peer, fit.to(peer), campaign_capture_guard(peer), list(home.traces.values()))[0] for peer in peers]
        fisher = OutputFisher() if _fisher_requested(spec) else None
        writes = _FitWrites(output, keys, guard, limit, required_clones)
        routed = (_RoutedFit(spec, writes, {mtp_modules[n]: n for n in plan["mtp_plan"]["stacks"]})
                  if routed_hessian_policy(spec) else None)
        passes = _fit_mtp_layer(*home[:-1], max_rows, guard, batch=batch, width=width, experts_impl=experts_impl,
                                fisher=fisher, routed=routed, peers=replicas)
        entries, counts, maxima, identities, max_file = writes.write_layers(passes, lease, cuda=fit.is_cuda)
        hout = _publish_fisher(fisher, output, keys, shapes, len(fit) * (fit.shape[1] - 1)) if fisher else None
        lease.require_unchanged()
    runtime = dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=version("transformers"))
    fields = dict(model_load_contract=_load_contract(model, replicas),
                  capture_runtime=runtime, attention_implementation="eager")
    if hout:
        fields.update(hout_diag_sha256=hout["sha256"], hout_diag_provenance=fisher.provenance)
    if routed:
        require(routed.receipts.keys() == plan["mtp_plan"]["stacks"].keys(), "incomplete MTP routed Hessian receipts")
        fields.update(moe_hessian_mode=calibration["moe_hessian_mode"], moe_hessian_eps=routed.eps,
                      moe_hessian_layers=routed.receipts)
    census = write(output, "census.json", codec.encoded(dict(model=plan["model"], unit_shapes=shapes,
                    counts=counts, max_abs=maxima, **fields)))
    identity = cache.bind_capture_source(dict(schema=cache.SCHEMA, census_sha256=census["sha256"],
        calibration=calibration, max_act_rows=max_rows, storage_source=cache.SOURCE, units=shapes, **fields), source_files)
    unrouted = sorted(key for name, key in keys.items() if name in mtp_plan["expert_units"] and counts[key] == 0)
    if unrouted:
        identity["unrouted_experts"] = unrouted
    manifest = cache.validate_capture_contract(dict(schema=cache.SCHEMA, status="complete", identity=identity, entries=entries))
    record = write(output, "capture_manifest.json", codec.encoded(manifest))
    coverage = _routed_coverage(mtp_plan["stacks"], mtp_plan["members"], keys, counts)
    _publish_fit_reference(output, final_output, spec=spec, calibration=calibration, counts=counts, identities=identities,
                           census=census, manifest=record, max_file=max_file, hout=hout, coverage=coverage)
    _sync_capture(output)
