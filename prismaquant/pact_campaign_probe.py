"""Price native teacher projections against the exact Tessera wires they export."""
from collections import defaultdict, namedtuple
from typing import NamedTuple
from contextlib import ExitStack, contextmanager, nullcontext
from functools import cache, partial
from pathlib import Path
from unittest.mock import patch

from .digests import DIRECT_ASCII_STRICT as codec
from .pact_campaign_wire import STAGE1_TILE_ELEMENTS
from .pact_campaign_io import shard_suffix, captured_trace, read_tensors, measured_environment, pin, pinned_snapshot, read_pin, require, write, require_spark_host


def block_projections(plan, block, members, modules, profile):
    """Resolve producer members to their native Linear or packed parameter views."""
    weights, dense, groups = {}, {}, defaultdict(dict)
    member_set = set(members)
    packed = None
    for name in members:
        if name in plan["expert_units"]:
            unit = plan["expert_units"][name]
            module = modules[block["module"]]
            parent = profile.packed_expert_parent_for_projection(name.rsplit(".", 1)[1])
            roles = profile.packed_expert_projection_names(parent)
            expert = unit["expert"]
            names = tuple(f"{block['module']}.{expert}.{role}" for role in roles)
            require(set(names) <= member_set, "expert shard splits a native projection")
            groups[parent][expert] = names
            weights[name] = getattr(module, parent)[expert].chunk(len(roles), 0)[names.index(name)]
            packed = module, groups
        else:
            dense[name] = modules[name]
            weights[name] = dense[name].weight
    return weights, dense, packed


def require_fit_routes(top_k_index, top_k_weights, routes):
    import torch
    expected_ids, expected_weights = routes()
    require(torch.equal(top_k_index, expected_ids), "native expert routes differ from calibration")
    if expected_weights is not None:
        require(torch.equal(top_k_weights, expected_weights), "native routing weights differ from calibration")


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


def _packed_forward_tap(module, groups, observe, routes):
    import torch
    from torch.nn import functional as F
    from .sensitivity_probe import _packed_expert_slice_index

    original, linear = module.forward, F.linear

    def tapped(x, weight, bias=None):
        out = linear(x, weight, bias)
        for parameter, units in groups.items():
            expert = _packed_expert_slice_index(weight, getattr(module, parameter))
            if expert in units:
                names = units[expert]
                observe(names, x, weight.chunk(len(names), dim=0), out)
                break
        return out

    def forward(hidden_states, top_k_index, top_k_weights):
        require_fit_routes(top_k_index, top_k_weights, routes)
        if groups:
            with patch.object(F, "linear", tapped):
                return original(hidden_states, top_k_index, top_k_weights)
        return original(hidden_states, top_k_index, top_k_weights)

    return patch.object(module, "forward", forward)


def _grouped_backward_stack(module):
    """Whether a stack runs a SiLU-gated eager loop or grouped GEMMs whose backward the grouped GEMMs reproduce."""
    import torch
    from transformers.activations import SiLUActivation
    from transformers.integrations import moe

    return (getattr(module, "has_gate", None) is True and not module.has_bias and not module.is_transposed
            and module.is_concatenated and type(module)._apply_gate is moe._default_apply_gate
            and isinstance(module.act_fn, (SiLUActivation, torch.nn.SiLU)) and hasattr(torch.nn.functional, "grouped_mm")
            and _resolved_expert_backend(module)[0] in {"eager", "grouped_mm"})


def _expert_rows(top_k_index, num_experts):
    """Order (token, slot) pairs by expert, then slot, then token, as the eager expert loop does."""
    import torch
    tokens, slots = top_k_index.shape
    flat = top_k_index.T.reshape(-1)
    order = torch.sort(flat, stable=True).indices
    experts = torch.arange(num_experts, device=flat.device, dtype=flat.dtype)
    ends = torch.searchsorted(flat[order], experts, right=True).int()
    pairs = order % tokens * slots + order // tokens
    inverse = torch.empty_like(pairs).index_copy_(0, pairs, torch.arange(len(pairs), device=pairs.device))
    return order % tokens, pairs, ends, inverse


@cache
def _grouped_backward():
    import torch
    from torch.nn import functional as F

    class GroupedBackward(torch.autograd.Function):
        """The native expert forward, and its pullback as three grouped GEMMs over sorted rows.

        Optional zero ``taps`` stand for the gate/up and down outputs in sorted row order;
        their gradients are those outputs' cotangents.
        """
        @staticmethod
        def forward(module, forward, parents, hidden, ids, weights, *taps):
            with torch.no_grad():
                return forward(hidden, ids, weights)

        @staticmethod
        def setup_context(ctx, inputs, output):
            module, _, parents, hidden, ids, weights, *_ = inputs
            ctx.module, ctx.parents = module, parents
            ctx.save_for_backward(hidden, ids, weights)

        @staticmethod
        def backward(ctx, grad):
            hidden, ids, weights = ctx.saved_tensors
            module, needs = ctx.module, ctx.needs_input_grad
            up_w, down_w = module.gate_up_proj, module.down_proj
            tokens, pairs, ends, inverse = _expert_rows(ids, module.num_experts)
            gate, up = F.grouped_mm(hidden[tokens], up_w.transpose(-2, -1), offs=ends).chunk(2, -1)
            act = F.silu(gate)
            rows = grad[tokens]
            down = (rows * weights.reshape(-1)[pairs].unsqueeze(-1)).to(rows.dtype)
            mid = F.grouped_mm(down, down_w, offs=ends)
            gate_up = torch.cat([torch.ops.aten.silu_backward(mid * up, gate), mid * act], -1)
            d_hidden = d_weights = None
            if needs[3]:
                d_rows = F.grouped_mm(gate_up, up_w, offs=ends)[inverse]
                d_hidden = d_rows.reshape(*ids.shape, -1).float().sum(-2).to(hidden.dtype)
            if needs[5]:
                out = F.grouped_mm(act * up, down_w.transpose(-2, -1), offs=ends)
                d_weights = (out.float() * rows.float()).sum(-1)[inverse].reshape(ids.shape).to(weights.dtype)
            taps = {"gate_up_proj": gate_up, "down_proj": down}
            return None, None, None, d_hidden, None, d_weights, *(taps[p] for p in ctx.parents)

    return GroupedBackward


def _grouped_forward(module, hidden, ids, weights, rows):
    """Transformers' grouped expert forward over the eager row order; ``rows`` receives each projection input."""
    from torch.nn import functional as F

    tokens, pairs, ends, inverse = _expert_rows(ids, module.num_experts)
    rows["gate_up_proj"] = x = hidden[tokens].to(module.gate_up_proj.dtype)
    rows["down_proj"] = mid = module._apply_gate(F.grouped_mm(x, module.gate_up_proj.transpose(-2, -1), offs=ends))
    out = F.grouped_mm(mid, module.down_proj.transpose(-2, -1), offs=ends) * weights.reshape(-1)[pairs].unsqueeze(-1)
    return out[inverse].view(*ids.shape, -1).sum(-2).to(hidden.dtype)


def _grouped_backward_tap(module, groups, record, routes=None):
    """Run a stack's native forward and its grouped pullback.

    With ``groups``, ``record(tap, rows)`` receives one zero tap per projection in sorted row order and
    ``(names, x, weights, (start, end))`` for each routed tapped expert. A grouped stack's tapped
    forward runs :func:`_grouped_forward`, which the routing check holds to the native one.
    """
    import torch
    from torch.nn import functional as F
    from .sensitivity_probe import _packed_expert_slice_index

    require(not any(p.requires_grad for p in (module.gate_up_proj, module.down_proj)), "trainable expert weights")
    native, linear, function = module.forward, F.linear, _grouped_backward()
    parents = tuple(p for p in ("gate_up_proj", "down_proj") if p in groups)
    require(set(parents) == groups.keys(), "unexpected packed expert parameter")

    def forward(hidden_states, top_k_index, top_k_weights):
        if routes is not None:
            require_fit_routes(top_k_index, top_k_weights, routes)
        if not parents:
            return function.apply(module, native, (), hidden_states, top_k_index, top_k_weights)
        inputs, sorted_rows = {}, {}

        def tapped(x, weight, bias=None):
            for parent in parents:
                expert = _packed_expert_slice_index(weight, getattr(module, parent))
                if expert in groups[parent]:
                    inputs[parent, expert] = x
                    break
            return linear(x, weight, bias)

        def run(*args):
            if _resolved_expert_backend(module)[0] == "grouped_mm":
                return _grouped_forward(module, *args, sorted_rows)
            with patch.object(F, "linear", tapped):
                return native(*args)

        options = dict(device=hidden_states.device, dtype=hidden_states.dtype)
        taps = [torch.zeros(top_k_index.numel(), getattr(module, p).shape[-2], **options, requires_grad=True)
                for p in parents]
        out = function.apply(module, run, parents, hidden_states, top_k_index, top_k_weights, *taps)
        starts = [0, *_expert_rows(top_k_index, module.num_experts)[2].tolist()]
        inputs.update(((p, e), rows[starts[e]:starts[e + 1]]) for p, rows in sorted_rows.items() for e in groups[p])
        for parent, tap in zip(parents, taps):
            routed = [e for e in sorted(groups[parent]) if starts[e + 1] > starts[e]]
            require(all((parent, e) in inputs for e in routed), "routed expert missed its native projection")
            names = groups[parent]
            record(tap, [(names[e], inputs[parent, e], getattr(module, parent)[e].chunk(len(names[e]), 0),
                          (starts[e], starts[e + 1])) for e in routed])
        return out

    return patch.object(module, "forward", forward)


@contextmanager
def projection_taps(dense, packed, observe, *, capture_packed=None):
    """Observe Linear outputs and check routing on each native packed stack."""
    def hook(name, module, args, out):
        observe((name,), args[0], (module.weight,), out)

    with ExitStack() as taps:
        for name, module in dense.items():
            taps.enter_context(module.register_forward_hook(partial(hook, name)))
        for module, groups, routes in packed:
            override = None if capture_packed is None else capture_packed.get(module)
            taps.enter_context(_packed_forward_tap(module, groups, observe, routes) if override is None
                               else patch.object(module, "forward", partial(override, routes)))
        yield


def _projection_scores(name, weight, g, x, rows, renders, contracts, maxima, *, deltas=None):
    import torch
    from .perturbed_x_cache import _activation_qdq

    dx = {} if deltas is None else deltas
    for key, (spec, _) in contracts.items():
        if key is not None and key not in dx:
            qx = _activation_qdq(x, spec, maxima if spec.static_activation_contract else {}, name, fp32=True)
            dx[key] = qx.reshape_as(rows).float() - rows
    tile_budget = min(weight.numel(), max(weight.shape[1], STAGE1_TILE_ELEMENTS))
    single = g.ndim == 2
    grad_width = rows.shape[0] if single else g.shape[0] * rows.shape[0]
    step = max(1, tile_budget // max(weight.shape[1], grad_width))
    probe_step = 1 if single else max(1, tile_budget // max(1, rows.shape[0] * step))
    w_sum, a_sum = {}, {}
    for start in range(0, weight.shape[0], step):
        tile = slice(start, start + step)
        source = weight[tile].detach().float()
        # One probe shares its outer product across formats. Multiple probes
        # share the projected perturbation across cotangents without a 3D product.
        if single:
            grad = g[..., tile].float()
            gw = grad.T @ rows
        elif probe_step >= g.shape[0]:
            grad_flat = g[..., tile].float().reshape(g.shape[0], -1)

        def dot_probes(projected):
            flat = projected.reshape(-1)
            if probe_step >= g.shape[0]:
                return grad_flat @ flat
            return torch.cat([g[p:p + probe_step, :, tile].float().reshape(-1, flat.numel()) @ flat
                              for p in range(0, g.shape[0], probe_step)])

        for key, (_, formats) in contracts.items():
            if single and key is not None:
                ga = grad.T @ dx[key]
            for fmt in formats:
                rendered = renders[name, fmt][tile].float()
                dw = (rendered - source).to(weight.dtype).float()
                w = (gw * dw).sum() if single else dot_probes(rows @ dw.T)
                w_sum[fmt] = w_sum.get(fmt, 0) + w
                if key is not None:
                    a = (ga * rendered).sum() if single else dot_probes(dx[key] @ rendered.T)
                    a_sum[fmt] = a_sum.get(fmt, 0) + a
    return {fmt: w_sum[fmt] + a_sum[fmt] if fmt in a_sum else w_sum[fmt] for fmt in w_sum}


def _b2_pullbacks(logits, outputs, draws, probes, stream, names, probe_batch=None):
    """Yield each probe's cotangents: one backward per probe, a CUDA graph replay, or
    ``probe_batch`` probes per batched (vmap) backward."""
    import torch

    def gradients(output, **kwargs):
        require(output.requires_grad, f"priced owners have no gradient: {names[:3]}")
        grads = torch.autograd.grad(output, outputs, allow_unused=True, **kwargs)
        require(all(g is not None for g in grads), f"priced projection has no gradient: {names[:3]}")
        return grads

    if probe_batch:
        require(stream is None, "batched probes replace the backward graph")
        draws, done = iter(draws), 0
        while done < probes:
            chunk = [next(draws) for _ in range(min(probe_batch, probes - done))]
            done += len(chunk)
            seeds = torch.stack([torch.autograd.grad(scalar, logits, retain_graph=True)[0] for scalar in chunk])
            yield from zip(*gradients(logits, grad_outputs=seeds, is_grads_batched=True, retain_graph=done < probes))
        return
    if stream is None:
        for i, scalar in enumerate(draws):
            yield gradients(scalar, retain_graph=i + 1 < probes)
        return

    # Warm the native backward on the stream that ran the forward. Each route
    # has its own saved tensors, so the graph belongs to this sequence alone.
    seeds = (torch.autograd.grad(scalar, logits, retain_graph=True)[0] for scalar in draws)
    yield gradients(logits, grad_outputs=next(seeds), retain_graph=True)
    static = torch.empty_like(logits)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        buffers = gradients(logits, grad_outputs=static, retain_graph=True)
    for seed in seeds:
        static.copy_(seed)
        graph.replay()
        yield tuple(g.clone() for g in buffers)


_SavedLogits = namedtuple("_SavedLogits", "tensor probes seed row tokens")


def _b2_draws(logits, probes, seed, row, tokens):
    from .kl_fisher import fisher_probe_scalars
    return fisher_probe_scalars(logits, seeds=range(seed, seed + probes), token_scope="all",
                                distribution="rademacher", global_row_offset=row, token_count_override=tokens)


def _b2_windows(model, fit_ids, dense, packed, probes, seed, *, graph_replay=False, defer_logits=False, rows=None,
                grouped_backward=True, probe_batch=None):
    """Yield each sequence's taps. ``rows`` (global fit rows) selects one sequence chunk.

    With ``grouped_backward``, every eager SiLU-gated expert stack keeps its exact native forward
    and pulls back through grouped GEMMs; a tapped stack then holds two cotangent taps, not one per expert.
    """
    import torch

    stream = torch.cuda.Stream(device=fit_ids.device) if graph_replay else None
    captured = []
    def observe(names, x, weights, out):
        captured.append((out.requires_grad_(True), [(names, x, weights, None)]))

    stacks = [(module, groups, lambda lookup=lookup: lookup(sequence)) for module, groups, lookup in packed]
    teacher = grouped_backward and isinstance(model, torch.nn.Module)
    grouped = {m for m in model.modules() if _grouped_backward_stack(m)} if teacher else set()
    def capture(sequence, ids):
        logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits
        names = [name for _, parts in captured for group, *_ in parts for name in group]
        require(len(names) == len(set(names)) and dense.keys() <= set(names), "incomplete or repeated dense taps")
        if not captured:
            return []
        if defer_logits and stream is None and len(captured) == 1 and captured[0][0] is logits:
            (group, x, weights, _), = captured[0][1]
            return [(group, x.detach(), weights, _SavedLogits(logits.detach(), probes, seed, sequence, fit_ids.numel()))]
        draws = _b2_draws(logits, probes, seed, sequence, fit_ids.numel())
        outputs = [out for out, _ in captured]
        gradients = [[] for _ in outputs]
        for grads in _b2_pullbacks(logits, outputs, draws, probes, stream, names, probe_batch):
            for group, g in zip(gradients, grads, strict=True):
                group.append(g.detach())
        inputs = {x: x.detach() for _, parts in captured for _, x, _, _ in parts}
        window = []
        for (out, parts), group in zip(captured, gradients, strict=True):
            g = torch.stack(group).reshape(probes, -1, out.shape[-1])
            window += [(names, inputs[x], weights, g if span is None else g[:, slice(*span)])
                       for names, x, weights, span in parts]
        return window

    with ExitStack() as taps:
        taps.enter_context(projection_taps(dense, [s for s in stacks if s[0] not in grouped], observe))
        for module, groups, routes in stacks:
            if module in grouped:
                taps.enter_context(_grouped_backward_tap(module, groups, lambda tap, parts: captured.append((tap, parts)), routes))
        for module in grouped - {s[0] for s in stacks}:
            taps.enter_context(_grouped_backward_tap(module, {}, None))
        for sequence in range(len(fit_ids)) if rows is None else rows:
            ids = fit_ids[sequence]
            if stream is None:
                window = capture(sequence, ids)
            else:
                caller = torch.cuda.current_stream(fit_ids.device)
                stream.wait_stream(caller)
                with torch.cuda.stream(stream):
                    window = capture(sequence, ids)
                caller.wait_stream(stream)
                for _, x, _, g in window:
                    x.record_stream(caller)
                    g.record_stream(caller)
            captured.clear()
            yield window
            del window


class SpillTier(NamedTuple):
    """One place a replay window may live, in the caller's priority order.

    ``root=None`` is pinned host memory, a tier only beside a discrete GPU: on unified
    memory a host copy frees nothing. A directory is local disk and keeps ``reserve``
    bytes of its file system free.
    """
    root: str | None
    max_bytes: int | None = None
    reserve: int = 64 << 30


def stage1_spill_tiers(device):
    """Pinned host memory beside a discrete GPU, then each local ``PRISMAQUANT_SPILL_ROOTS`` root (job scratch by default)."""
    import os
    import tempfile
    import torch
    from .memory_management import _host_memory_info, _use_host_available_for_uma

    target = torch.device(device)
    tiers = []
    if target.type == "cuda" and not _use_host_available_for_uma(target) and (info := _host_memory_info()):
        tiers.append(SpillTier(None, info[0] // 2))
    declared = [root for root in os.environ.get("PRISMAQUANT_SPILL_ROOTS", "").split(os.pathsep) if root]
    return tiers + [SpillTier(root) for root in declared or [tempfile.gettempdir()]]


def _host_slab_bytes(size, pinned):
    """Host bytes ``_aligned_buffer(size, 4096, pinned)`` holds: one grid block more, and the
    pinned allocator rounds a request up to a power of two."""
    request = size + 4096
    return 1 << (request - 1).bit_length() if pinned else request


def _window_layout(window):
    """Place each distinct tensor of one window at a 64-byte offset of one byte plane."""
    offsets, parts, end = {}, [], 0
    def place(t):
        nonlocal end
        if t not in offsets:
            offsets[t] = end, t.dtype, tuple(t.shape)
            parts.append(t)
            end += -(-t.nbytes // 64) * 64
        return offsets[t]
    taps = [(names, place(x), g._replace(tensor=place(g.tensor)) if isinstance(g, _SavedLogits) else place(g))
            for names, x, _, g in window]
    return taps, parts, offsets, max(4096, -(-end // 4096) * 4096)


class _B2Replay:
    """Keep exact native tap values in spill tiers until the last render wave of a sequence chunk.

    Each window is copied once into a host slab, and an IO-engine task writes it to the first
    tier with room, so the capture thread never waits for the disk. Two slabs alternate; the
    replay reads the next window into the free one while the current one is scored. Ring slabs
    are pageable and exactly sized: the pinned allocator rounds to a power of two, which on
    unified memory would hold up to twice each window. ``room`` says whether the chunk may continue.
    """
    SLABS = 2

    def __init__(self, weights, guard, device, tiers):
        import queue
        import torch
        self.weights, self.guard, self.device, self.tiers = weights, guard, torch.device(device), list(tiers)
        self.windows, self.largest, self._pending, self._ahead = [], 0, [], None
        self._free, self._slab_bytes = queue.SimpleQueue(), 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _event(self):
        import torch
        if self.device.type != "cuda":
            return None
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.device))
        return event

    def _slab(self, size):
        """A free ring slab, reallocated (and charged) for a window larger than any before it."""
        from .activation_cache_io import _aligned_buffer
        from .memory_management import reserve_allocation
        if size > self._slab_bytes:
            self._settle()
            while not self._free.empty():
                self._free.get()
            reserve_allocation(self.guard.check, "Stage 1 tap spill", cpu_bytes=self.SLABS * _host_slab_bytes(size, False))
            for _ in range(self.SLABS):
                self._free.put((_aligned_buffer(size, 4096, False), None))
            self._slab_bytes = size
        slab, event = self._free.get()
        if event is not None:
            event.synchronize()
        return slab

    def _place(self, size, *, create):
        """The first tier with room: a scratch file, ``True`` for pinned host memory, or ``None``."""
        import shutil
        from .memory_management import reserve_allocation
        from .perturbed_x_cache import ExactCotangentScratch
        for i, tier in enumerate(self.tiers):
            if tier.max_bytes is not None and tier.max_bytes < size:
                continue
            if tier.root is None:
                if not reserve_allocation(self.guard.reservation_probe(), "Stage 1 host spill",
                                          cpu_bytes=_host_slab_bytes(size, self.device.type == "cuda")):
                    continue
            elif shutil.disk_usage(tier.root).free - tier.reserve < size:
                continue
            if not create:
                return True
            if tier.max_bytes is not None:
                self.tiers[i] = tier._replace(max_bytes=tier.max_bytes - size)
            if tier.root is None:
                return True
            record = dict(name="cotangent-0-0", dtype="torch.uint8", shape=(size,), tensor_bytes=size)
            return ExactCotangentScratch([record], directory=tier.root, max_bytes=size)
        return None

    def room(self):
        # Routing changes a window's tensor count and so its padding: leave a second window of slack.
        return self._place(2 * self.largest, create=False) is not None

    def _settle(self, *, wait=True):
        """Collect finished writes, or with ``wait`` every write, then raise the first failure."""
        settled = [f for f in self._pending if wait or f.done()]
        self._pending = [f for f in self._pending if f not in settled]
        first = next((error for error in [f.exception() for f in settled] if error is not None), None)
        if first is not None:
            raise first

    def write(self, window):
        from .activation_cache_io import _aligned_buffer
        from .io_engine import ENGINE
        self._settle(wait=False)
        taps, parts, offsets, size = _window_layout(window)
        self.largest = max(self.largest, size)
        store = self._place(size, create=True)
        require(store is not None, f"no spill tier holds a {size}-byte Stage 1 window")
        cuda = self.device.type == "cuda"
        slab = _aligned_buffer(size, 4096, cuda) if store is True else self._slab(size)
        for t in parts:
            offset, dtype, shape = offsets[t]
            slab[offset:offset + t.nbytes].view(dtype).view(shape).copy_(t, non_blocking=cuda)
        event = self._event()
        if store is True:
            self.windows.append((taps, size, (slab, event)))
            return

        def flush():
            try:
                if event is not None:
                    event.synchronize()
                store[0, 0] = slab[:size]
            finally:
                self._free.put((slab, None))
        self.windows.append((taps, size, store))
        self._pending.append(ENGINE.submit(flush))

    def finish(self):
        """Wait for the writes in flight and surface the first failure."""
        self._settle()

    def _load(self, entry):
        _, size, store = entry
        if isinstance(store, tuple):
            slab, event = store
            if event is not None:
                event.synchronize()
            return slab, None
        slab = self._slab(size)
        store.read_into((0, 0), slab[:size])
        return slab[:size], slab

    def _unpack(self, taps, flat):
        import torch
        tensors = {}
        def tensor(ref):
            if ref not in tensors:
                offset, dtype, shape = ref
                tensors[ref] = flat[offset:offset + torch.Size(shape).numel() * dtype.itemsize].view(dtype).view(shape)
            return tensors[ref]

        def gradient(ref):
            if not isinstance(ref, _SavedLogits):
                return tensor(ref)
            logits = tensor(ref.tensor).detach().requires_grad_()
            draws = _b2_draws(logits, ref.probes, ref.seed, ref.row, ref.tokens)
            grads = _b2_pullbacks(logits, [logits], draws, ref.probes, None, ["logits"])
            return torch.stack([g for g, in grads]).reshape(ref.probes, -1, logits.shape[-1])

        return [(names, tensor(x), tuple(self.weights[n] for n in names), gradient(g)) for names, x, g in taps]

    def replay(self, *, release=False):
        """Yield each window on the device while the next one is read. ``release`` frees each file once read."""
        from .io_engine import ENGINE
        from .memory_management import reserve_allocation
        self.finish()
        self._ahead = ENGINE.submit(self._load, self.windows[0]) if self.windows else None
        for i, (taps, size, store) in enumerate(self.windows):
            host, slab = self._ahead.result()
            self._ahead = None
            if release and slab is not None:
                store.close()
            reserve_allocation(self.guard.check, "Stage 1 tap replay", device_bytes=size)
            flat = host.to(self.device, non_blocking=True, copy=True)
            del host
            if slab is not None:
                self._free.put((slab, self._event()))
            del slab
            if i + 1 < len(self.windows):
                self._ahead = ENGINE.submit(self._load, self.windows[i + 1])
            window = self._unpack(taps, flat)
            del flat
            yield window
            del window

    def __iter__(self):
        return self.replay()

    def close(self):
        """Join the read ahead and drain the writes before the files close and the slabs go."""
        try:
            ahead, self._ahead = self._ahead, None
            if ahead is not None:
                ahead.exception()
            self._settle()
        finally:
            for _, _, store in self.windows:
                if not isinstance(store, tuple):
                    store.close()
            self.windows.clear()
            self._free = type(self._free)()
            self._slab_bytes = 0


def measure_b2(model, fit_ids, dense, packed, routes, renders, formats, maxima, probes, seed, unrouted=frozenset(),
               *, structures=None, windows=None, totals=None):
    """Accumulate half the squared joint W+A+WA projection per sequence and probe.

    With ``totals``, add one sequence chunk to the caller's FP64 sums and return its gradient counts;
    :func:`b2_scores` reads the sums after the last chunk. Rows are added in order either way.
    """
    import torch
    from .format_registry import get_format
    from .joint_served_activation import format_activation_maxima
    from .perturbed_x_cache import _activation_max_abs_lookup

    menus = formats if isinstance(formats, dict) else dict.fromkeys((name for name, _ in renders), formats)
    spec_for = cache(get_format)
    require(unrouted.isdisjoint(dense), "dense owner marked unrouted")
    contracts = {}
    for name, menu in menus.items():
        groups = {}
        for fmt in dict.fromkeys(menu):
            spec = spec_for(fmt, structure=structures[name] if structures is not None else None)
            maximum = (_activation_max_abs_lookup(format_activation_maxima(maxima, spec), name)
                       if spec.static_activation_contract else None)
            key = (spec.activation_contract or spec.activation_quantize_dequantize, spec.act_bits,
                   spec.act_group_size, spec.static_activation_contract, maximum) if spec.act_quant_changes_input else None
            groups.setdefault(key, (spec, []))[1].append(fmt)
        contracts[name] = groups
    own = totals is None
    totals, seen = {} if own else totals, {}
    require(probes > 0 and fit_ids.ndim == 2 and fit_ids.numel() > 0, "empty B2 calibration")
    if packed and not isinstance(packed[0], tuple):
        packed = [(*packed, routes)]
    if windows is None:
        windows = _b2_windows(model, fit_ids, dense, packed or (), probes, seed)

    def accumulate(window):
        deltas, uses = {}, defaultdict(int)
        for _, x, _, _ in window:
            uses[x] += 1
        for names, x, weights, gradient in window:
            rows = x.reshape(-1, x.shape[-1]).float()
            for name, w, g in zip(names, weights, gradient.split([w.shape[0] for w in weights], -1), strict=True):
                seen[name] = seen.get(name, 0) + g.any().long()
                if not menus[name]:
                    continue
                scores = _projection_scores(name, w, g.squeeze(0), x, rows, renders, contracts[name],
                                            maxima, deltas=deltas.setdefault(x, {}))
                for fmt, z in scores.items():
                    key = name, fmt
                    totals[key] = totals.get(key, 0) + z.double().square().sum() / (2 * probes)
            uses[x] -= 1
            if not uses[x]:
                deltas.pop(x, None)

    for window in windows:
        accumulate(window)
        del window
    seen = {name: count.item() for name, count in seen.items()}
    return b2_scores(totals, seen, menus, unrouted) if own else seen


def b2_scores(totals, seen, menus, unrouted):
    """Check and read the FP64 sums once every sequence chunk has been added in row order."""
    require(unrouted.isdisjoint(seen) and not any(n in unrouted for n, _ in totals),
            "trace-unrouted owner received a gradient")
    result = {key: value.item() for key, value in totals.items()}
    seen = dict(seen)
    for name in unrouted.intersection(menus):
        seen[name] = 0
        result.update(((name, fmt), 0.0) for fmt in menus[name])
    missing = {(name, fmt) for name, menu in menus.items() for fmt in menu} - result.keys()
    require(not missing, f"priced owners received no gradient: {sorted(missing)[:3]}")
    inactive = [n for n, count in seen.items() if not count and n not in unrouted]
    require(not inactive, f"priced owners have no nonzero cotangent: {inactive[:3]}")
    from math import isfinite
    require(all(isfinite(v) for v in result.values()), "nonfinite B2")
    return result, seen


def campaign_capture_guard(device):
    """Split CPU cgroup and CUDA device envelopes for Spark capture stages."""
    import math
    import torch
    from .memory_management import (
        CaptureMemoryGuard,
        DEFAULT_HOST_FLOOR_BYTES,
        allocator_device,
        enforce_device_envelope,
    )

    target = torch.device(device)
    if target.type != "cuda":
        return CaptureMemoryGuard(target)
    total = int(torch.cuda.get_device_properties(target).total_memory)
    reserve = max(DEFAULT_HOST_FLOOR_BYTES + CaptureMemoryGuard.MARGIN_BYTES, total // 8)
    device_bytes = total - reserve
    require(device_bytes > 0, "CUDA device memory too small for capture guard reserve")
    tighter_existing = False
    get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if callable(get_fraction):
        existing = float(get_fraction(allocator_device(target)))
        if math.isfinite(existing) and 0.0 <= existing < 1.0:
            existing_bytes = math.floor(existing * total)
            require(existing_bytes > 0, "existing CUDA allocator envelope is too small for capture")
            if existing_bytes <= device_bytes:
                device_bytes = existing_bytes
                tighter_existing = True
    guard = CaptureMemoryGuard(target, device_bytes=device_bytes)
    if not tighter_existing:
        enforce_device_envelope(target, device_bytes, where="PACT campaign capture")
    return guard


def native_teacher(plan, spec, base, output, *, device="cuda", source_authentication=None, resource_check=None,
                   prefetch_headroom=None, reload=False, experts_implementation=None):
    """Load the resident teacher. A ``reload`` identifies the source again without a second receipt.

    ``experts_implementation`` overrides the loaded expert backend. It is a campaign property: its routing traces, Hessians and Stage 1 must
    share it, because routed experts round differently under each backend.
    """
    require_spark_host()
    import os
    import torch
    from .model_profiles import detect_profile
    from .streaming_model import load_resident_source_model
    from .pact_campaign_io import campaign_json

    source = Path(plan["model"])
    from .pact_campaign_io import loader_inventory, readonly_files
    from .pact_campaign_offload import bind_shared_view
    loader_inventory(source, readonly=True)
    config_path = source / "config.json"
    config = (source_authentication.read_json(config_path) if source_authentication is not None
              else campaign_json(config_path.read_bytes()))
    profile = detect_profile(str(source), config=config)
    from .pact_campaign_wire import campaign_source
    source_files = (read_pin(base, spec["source_files"]) if source_authentication is not None
                    else campaign_source(plan, spec, base, output, receipt=not reload)["files"])
    if shared := plan["shared_files"]:
        require(getattr(profile, "trust_remote_code", True) is False and getattr(profile, "file_backed_embedding", None),
                "offloaded teacher requires a native-only profile with file-backed row loading")
        directories = {str(Path(row["source"]).parent) for row in shared["files"].values()}
        directory, = directories
        from .ngram_source import open_replica
        replica = Path(directory)
        readonly_files([replica/"ngram.index.json", replica/"row-binding.json"])
        mapping, binding = open_replica(source, replica)
        require(binding == shared["row_binding"] and mapping == shared["weight_map"],
                "native replica differs from authenticated index or binding")
        bind_shared_view(shared, replica, mapping)

    target = torch.device(device)
    with patch.dict(os.environ):
        os.environ.pop("PRISMAQUANT_NGRAM_DIR", None)
        if shared:
            os.environ["PRISMAQUANT_NGRAM_DIR"] = directory
        model = load_resident_source_model(str(source), device=target, dtype=torch.bfloat16,
            offload_folder=str(output / "source"), resource_check=resource_check or campaign_capture_guard(target).check,
            source_authentication=source_authentication,
            replica_binding=shared["row_binding"] if shared and source_authentication is not None else None,
            prefetch_headroom=prefetch_headroom,
            attn_implementation="eager").eval().requires_grad_(False)
    for module in model.modules():
        if experts_implementation is not None and getattr(module, "has_gate", None) is not None:
            module.config._experts_implementation = experts_implementation
    if shared:
        from .row_embedding import RowEmbedding
        table, = [m for name,m in model.named_modules() if name.endswith(profile.file_backed_embedding)]
        require(isinstance(table, RowEmbedding) and table.weight.untyped_storage().nbytes() == 0
                and model._prismaquant_ngram_source["content_sha256"] == shared["row_binding"]["content_sha256"],
                "native teacher did not load the pinned file-backed table")
    return model, profile, source_files


def capture_routes(model, stacks, splits):
    """Capture the indices and weights received by the native eager experts."""
    import torch
    packed = {}
    with ExitStack() as handles, torch.no_grad():
        received = {}
        def tap(layer, _module, args):
            _, ids, weights = args
            require(layer not in received and ids.shape == weights.shape, "duplicate or incomplete expert draw")
            received[layer] = (ids.detach().cpu(), weights.detach().cpu())
        for layer, module in stacks.items():
            handles.enter_context(module.register_forward_pre_hook(partial(tap, layer)))
        for split, windows in splits.items():
            draws = defaultdict(list)
            for tokens in windows:
                received.clear()
                model(input_ids=tokens.unsqueeze(0), use_cache=False)
                require(received.keys() == stacks.keys(), "native forward missed a routed stack")
                for layer, (ids, weights) in received.items():
                    require(ids.ndim == 2 and ids.shape[0] == tokens.numel(), "invalid native route shape")
                    for key, value in (("topk_ids", ids), ("topk_weights", weights)):
                        draws[f"{split}.layers.{layer}.{key}"].append(value)
            packed.update({key: torch.stack(rows) for key, rows in draws.items()})
    return packed


def source_activation_scales(plan, block, scales, device, *, campaign):
    import torch
    from tessera.fused import shared_input_global_scale
    from tessera.serving_parts import source_input_scale_key
    from .pact_campaign_io import runtime_command

    groups = defaultdict(dict)
    for name in block["members"]:
        unit = plan["expert_units"].get(name)
        tensor = unit["tensor"] if unit else plan["source_keys"][name]
        groups[unit["group"] if unit else block["module"]][name] = source_input_scale_key(tensor)
    scales_by_group = {}
    for group, members in groups.items():
        keys = list(dict.fromkeys(members.values()))
        raw = torch.stack([scales[k].reshape(()) for k in keys]).float()
        require(bool((torch.isfinite(raw) & (raw > 0)).all()), "invalid source activation scale")
        scales_by_group[group] = raw.tolist()
        if block["module"] not in plan["stacks"]:
            return dict.fromkeys(members, shared_input_global_scale(raw.tolist(), keys))
    receipt = runtime_command(["-m", "tools.pact_runtime_scales"],
                              dict(groups=scales_by_group, device=str(device), block=block, plan_sha256=codec.sha256(plan),
                                   campaign=campaign))
    require(receipt.keys() == groups.keys(), "incomplete routed scale receipt")
    return {member: receipt[group] for group, members in groups.items() for member in members}


def _stage1_routes(plan, spec, base, output, fit, layers):
    from safetensors import safe_open

    ref = captured_trace(plan, spec, base)
    traces = {}
    with pinned_snapshot(pin(base, ref).path, ref["sha256"], "routing trace", output) as path:
        with safe_open(path, framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            for layer in layers:
                prefix = f"fit.layers.{layer}."
                trace = {k: handle.get_tensor(prefix + k).to(fit.device)
                         for k in ("topk_ids", "topk_weights") if prefix + k in keys}
                require(trace["topk_ids"].shape[:2] == fit.shape, "routing trace shape differs")
                traces[layer] = trace
    return traces


def _stage1_route_at(trace, sequence):
    return trace["topk_ids"][sequence], trace["topk_weights"][sequence] if "topk_weights" in trace else None


def _stage1_saved_activations(config, first_layer, tokens):
    depth = config.num_hidden_layers - first_layer
    if depth <= 0:
        return 0
    hidden = config.hidden_size
    heads = getattr(config, "num_attention_heads", 0)
    head_dim = getattr(config, "head_dim", None) or hidden // max(heads, 1)
    layer_types = getattr(config, "layer_types", ()) or ()
    linear = layer_types[first_layer:config.num_hidden_layers].count("linear_attention")

    # Frozen blocks still save residual, norm, gate, and routed expert activations.
    mlp = (getattr(config, "intermediate_size", 0) or 0) + (getattr(config, "shared_expert_intermediate_size", 0) or 0)
    routed = getattr(config, "num_experts_per_tok", 0) or 0
    moe = getattr(config, "moe_intermediate_size", 0) or 0
    experts = getattr(config, "num_experts", 0) or 0
    block = depth * tokens * (4 * hidden + 4 * mlp + routed * (hidden + 4 * moe + 4) + 2 * experts)
    # Eager attention keeps Q/K/V, gate rows and both softmax dtypes.
    attention = (depth - linear) * heads * tokens * (8 * head_dim + 2 * tokens)
    if linear:
        # Charge the eager delta rule's padded rows, triangular work, and recurrent states.
        chunk = 64
        chunks = (tokens + chunk - 1) // chunk
        key, value = config.linear_key_head_dim, config.linear_value_head_dim
        attention += linear * config.linear_num_value_heads * chunks * (
            chunk * (12 * (key + value) + 8 * chunk) + 2 * key * value)
    # Qwen4 saves two BF16 rows and an FP32 norm row per hyper-connection.
    # Charge both residuals per decoder layer and the mixer before the output head.
    branches = getattr(config, "hc_count", 0)
    hyper = (2 * depth + 1) * tokens * branches * (2 * hidden + 4)
    hyper += (2 * depth + 1) * tokens * getattr(config, "hc_lowrank", 0)
    return 4 * (block + attention + hyper)


def _stage1_graph_bytes(config, first, tokens, width, dense, stacks, traces, probes=1):
    tapped = sum(module.out_features for module in dense.values()) + sum(
        traces[layer]["topk_ids"].shape[-1] * sum(getattr(module, parent).shape[-2] for parent in groups)
        for module, groups, layer in stacks.values())
    # Logits, Fisher buffers, input QDQ and deltas, tapped outputs and their cotangents.
    return (4 * tokens * (9 * config.vocab_size + 12 * width + (1 + probes) * tapped + 4)
            + _stage1_saved_activations(config, first, tokens))


def _trace_unrouted(stacks, traces):
    absent = set()
    for _, groups, layer in stacks.values():
        present = set(traces[layer]["topk_ids"].unique().tolist())
        for experts in groups.values():
            for expert in experts.keys() - present:
                absent.update(experts[expert])
    return frozenset(absent)


def stage1(spec, base, output, *, device="cuda"):
    from time import monotonic
    require_spark_host()
    from .joint_served_activation import bind_joint_served_quantizer, static_activation_contract_for
    from importlib.util import find_spec
    from tessera.alphabet import BF16_GRID
    from .memory_management import release_streamed_anchor_allocator_cache, reserve_allocation
    from .pact_campaign_wire import campaign_rosters, scored_wires, stage1_wire_catalog
    from .pact_campaign_workspace import stage1_space, stage1_waves, reserve_stage1_wave
    from .pact_campaign_plan import output_head_tensor
    from .tensor_digests import token_ids_int32_sha256

    plan = read_pin(base, spec["plan_inputs"])
    measured_environment(plan, spec, "capture")
    rosters = campaign_rosters(plan, read_pin(base, spec["topology"]), spec, "Stage 1")
    fixed = plan["fixed_members"]
    block_menus = {b["module"]: formats for _, b, _, formats in rosters if b["module"] not in fixed}
    structures = {name: "routed_moe" if name in plan["stacks"] else "dense" for name in block_menus}
    member_structures = {m: structures[b["module"]] for _, b, members, _ in rosters if b["module"] not in fixed
                         for m in members}
    static = {name: {fmt for fmt in menu if static_activation_contract_for(fmt, structure=structures[name])}
              for name, menu in block_menus.items()}
    quantizers = {name: bind_joint_served_quantizer({name: fmts}, context="PACT Stage 1 B2", structure_by_qname=structures)
                  for name, fmts in static.items()}
    fit = read_tensors(base, spec["fit_ids"])["input_ids"].long().to(device)
    input_globals = {}
    if any(static.values()):
        from .nvfp4_activation_contract import NVFP4_SERVED_ACTIVATION_CONTRACT as contract

        scales = read_tensors(base, spec["input_scales"])
        for sub_spec, block, members, _ in rosters:
            if static.get(block["module"]):
                values = source_activation_scales(plan, block, scales, device, campaign=sub_spec)
                input_globals.update({name: values[name] for name in members})
        maxima = {n: contract.input_global_scale_from_max_abs(1.0) / scale for n, scale in input_globals.items()}
    else:
        maxima = {}
    calibration = read_pin(base, spec["calibration"])
    require(calibration["fit_ids_sha256"] == token_ids_int32_sha256(fit) and calibration["fit_tokens"] == fit.numel(),
            "Hessian and B2 draws differ")
    start = monotonic()
    def progress(message):
        print(f"[stage1] {monotonic() - start:.3f}s {message}", flush=True)

    guard = campaign_capture_guard(device)

    def load_teacher(reload=False):
        progress("load teacher")
        model, profile, source_files = native_teacher(plan, spec, base, output, device=device, resource_check=guard.check,
                                                      reload=reload)
        progress("teacher ready")
        modules = {profile.live_to_recipe_name(k): v for k, v in model.named_modules()}
        weights_by_shard, dense, stacks = [], {}, {}
        for _, block, members, _ in rosters:
            weights, block_dense, packed = block_projections(plan, block, members, modules, profile)
            weights_by_shard.append(weights)
            name = block["module"]
            if name in fixed:
                continue
            dense.update(block_dense)
            if packed:
                module, groups = packed
                _, merged, _ = stacks.setdefault(name, (module, defaultdict(dict), block["layer_index"]))
                for parent, experts in groups.items():
                    merged[parent].update(experts)
        return model, source_files, weights_by_shard, dense, stacks

    model, source_files, weights_by_shard, dense, stacks = load_teacher()
    traces = _stage1_routes(plan, spec, base, output, fit, dict.fromkeys(layer for _, _, layer in stacks.values())) if stacks else {}
    packed = [(module, groups, partial(_stage1_route_at, traces[layer])) for module, groups, layer in stacks.values()]
    unrouted = _trace_unrouted(stacks, traces)
    config = getattr(model.config, "text_config", model.config)
    head = output_head_tensor(plan)
    scored_layers = [config.num_hidden_layers if head and plan["source_keys"].get(b["module"]) == head
                     else b.get("layer_index", 0) for _, b, _, _ in rosters if b["module"] not in fixed]
    width = max((w.shape[1] for (_, b, _, _), weights in zip(rosters, weights_by_shard, strict=True)
                 if b["module"] not in fixed for w in weights.values()), default=0)
    graph = _stage1_graph_bytes(config, min(scored_layers), fit.shape[1], width, dense, stacks, traces, spec["k_probes"]) if scored_layers else 0
    sigma = 16 * len(set(BF16_GRID.values)) + 8
    spaces, fixed_work, wires = {}, {}, []
    gpu_unpack = fit.device.type == "cuda" and find_spec("triton") is not None
    for i, ((sub_spec, block, _, formats), weights) in enumerate(zip(rosters, weights_by_shard, strict=True)):
        root, catalog = stage1_wire_catalog(sub_spec, base, plan)
        wires.append((root, catalog))
        require(set(formats) == catalog.keys(), "wire shard format roster differs")
        fixed_block = block["module"] in fixed
        for fmt in formats:
            request = stage1_space(weights, catalog[fmt], cuda=fit.device.type != "cpu",
                                   sigma_bytes=sigma, graph_bytes=0 if fixed_block else graph, gpu_unpack=gpu_unpack)
            (fixed_work if fixed_block else spaces)[i, fmt] = request
    del weights

    if spaces:
        reserve_allocation(guard.check, "Stage 1 teacher capture", device_bytes=graph)
    for request in fixed_work.values():
        request.check(guard.check)

    cells_by_shard = [defaultdict(dict) for _ in rosters]
    identities = [{} for _ in rosters]
    def decode(i, fmt):
        root, catalog = wires[i]
        rendered, cells = scored_wires(weights_by_shard[i], [fmt], root, catalog, plan["source_keys"], identities[i])
        for member, candidates in cells.items():
            cells_by_shard[i][member].update(candidates)
        return rendered

    for i, fmt in fixed_work:
        decode(i, fmt)
    if fixed_work and spaces:
        release_streamed_anchor_allocator_cache(fit.device)
    replay_spaces = spaces
    graph_replay = False
    if (fit.is_cuda and scored_layers and min(scored_layers) < config.num_hidden_layers
            and spec["k_probes"] >= 8 and getattr(config, "model_type", None) == "qwen4_moe_text"):
        # The private pool needs one native backward workspace and one fixed logit cotangent.
        extra = _stage1_graph_bytes(config, config.num_hidden_layers, fit.shape[1], width, dense, stacks, traces)
        graph_replay = reserve_allocation(guard.reservation_probe(), "Stage 1 backward graph", device_bytes=graph + extra)
        if graph_replay:
            spaces = {k: s._replace(score=s.score + extra) for k, s in spaces.items()}
            graph += extra

    def teacher_windows(*, defer_logits=False, rows=None):
        return _b2_windows(model, fit, dense, packed, spec["k_probes"], spec["seed_base"],
                           graph_replay=graph_replay, defer_logits=defer_logits, rows=rows)
    waves = stage1_waves(spaces, guard, single=True) if spaces else []
    replayed = bool(spaces) and (not waves or not reserve_stage1_wave(guard.reservation_probe(), waves[0], spaces))
    tiers = stage1_spill_tiers(fit.device) if replayed else ()
    # Sequence chunks bound the spill: B2 adds rows in order, so the FP64 sums carry across chunks unchanged.
    rows, totals, seen, priced = range(len(fit)), {}, {}, defaultdict(dict)
    while True:
        with _B2Replay({k: w for weights in weights_by_shard for k, w in weights.items()}, guard, fit.device,
                       tiers) if replayed else nullcontext() as replay:
            if replayed:
                if model is None:
                    weights_by_shard = dense = stacks = packed = replay.weights = None
                    identities[:] = [{} for _ in rosters]
                    release_streamed_anchor_allocator_cache(fit.device)
                    model, reloaded, weights_by_shard, dense, stacks = load_teacher(reload=True)
                    require(reloaded == source_files, "teacher source changed between sequence chunks")
                    packed = [(module, groups, partial(_stage1_route_at, traces[layer]))
                              for module, groups, layer in stacks.values()]
                    replay.weights = {k: w for weights in weights_by_shard for k, w in weights.items()}
                reserve_allocation(guard.check, "Stage 1 teacher capture", device_bytes=graph)
                progress(f"capture rows {rows.start}..{rows.stop - 1}, backward graph={graph_replay}")
                spill_seconds, captured = 0., 0
                windows = teacher_windows(defer_logits=True, rows=rows)
                for window in windows:
                    spilling = monotonic()
                    replay.write(window)
                    spill_seconds += monotonic() - spilling
                    del window
                    captured += 1
                    if captured % 16 == 0:
                        progress(f"captured {rows.start + captured}/{len(fit)}")
                    if captured < len(rows) and not replay.room():
                        break
                windows.close()
                replay.finish()
                rows = rows[captured:]
                stored = sum(size for _, size, _ in replay.windows)
                progress(f"capture complete, rows={captured}, scratch={stored} bytes, write={spill_seconds:.3f}s")
                model = None
                release_streamed_anchor_allocator_cache(fit.device)
                spaces = replay_spaces
                waves = stage1_waves(spaces, guard)
            counted = None
            while waves:
                if replay is not None and not reserve_stage1_wave(guard.reservation_probe(), waves[0], spaces):
                    remaining = {key: spaces[key] for wave in waves for key in wave}
                    waves = stage1_waves(remaining, guard)
                wave = waves.pop(0)
                reserve_stage1_wave(guard.check, wave, spaces)
                renders = {}
                formats_by_shard = defaultdict(list)
                progress(f"decode {len(wave)} shard-format pairs")
                for i, fmt in wave:
                    renders.update(decode(i, fmt))
                    formats_by_shard[i].append(fmt)
                menus = {member: formats_by_shard[i] for i, (_, block, members, _) in enumerate(rosters)
                         if block["module"] not in fixed for member in members}
                progress("score wave")
                counts = measure_b2(model, fit, dense, packed, None, renders, menus, maxima,
                                    spec["k_probes"], spec["seed_base"], unrouted, structures=member_structures,
                                    windows=teacher_windows() if replay is None else replay.replay(release=not waves),
                                    totals=totals)
                require(counted is None or counted == counts, "gradient counts differ across Stage 1 waves")
                counted = counts
                for member, menu in menus.items():
                    priced[member].update(dict.fromkeys(menu))
                progress("wave complete")
                del renders
                if waves or rows:
                    release_streamed_anchor_allocator_cache(fit.device)
            for name, count in (counted or {}).items():
                seen[name] = seen.get(name, 0) + count
        if not (replayed and rows):
            break
    result, seen = b2_scores(totals, seen, {m: list(menu) for m, menu in priced.items()}, unrouted)
    bundled = "shards" in spec
    refs = []
    trace_ref = spec.get("routing_traces")
    for (sub_spec, block, members, _), cells, (_, cache) in zip(rosters, cells_by_shard, wires, strict=True):
        name, start, end = block["module"], sub_spec["start"], sub_spec["end"]
        directory = output / shard_suffix(sub_spec) if bundled else output
        cost_ref = {}
        if name not in fixed:
            for member, candidates in cells.items():
                for fmt, row in candidates.items():
                    row["b2"] = result[member, fmt]
                    if fmt in static[name]:
                        row.update(input_scales_sha256=spec["input_scales"]["sha256"],
                                   input_global_scale=input_globals[member])
            cost = dict(served_quantizer=quantizers[name], plan_inputs_sha256=spec["plan_inputs"]["sha256"],
                per_unit=cells, sequences_with_gradient={member: seen[member] for member in members},
                total_seqs=len(fit), seq_len=fit.shape[1], k_probes=spec["k_probes"], seed_base=spec["seed_base"],
                fit_ids_sha256=spec["fit_ids"]["sha256"],
                weights_sha256=next(iter(source_files.values())) if len(source_files) == 1 else codec.sha256(source_files),
                routing_traces_sha256=trace_ref["sha256"] if trace_ref else None, token_scope="all", temperature=1.0,
                probe_distribution="rademacher", components=["W", "A", "WA"],
                weight_delta_contract="source_dtype_render_and_delta_with_fp32_accumulation")
            cost_ref["sensitivity"] = write(directory, "sensitivity.json", codec.encoded(cost))
        manifest = dict(block=name, start=start, end=end, inputs=sub_spec,
            hessian_sha256=spec["hessian_reference"]["sha256"], **cost_ref,
            cache=write(directory, "cache.json", codec.encoded(dict(catalog=cache))))
        ref = write(directory, "shard.json", codec.encoded(manifest))
        write(directory, "shard.pin.json", codec.encoded(ref))
        refs.append(dict(ref, path=str(directory.relative_to(output) / ref["path"])))
    if bundled:
        ref = write(output, "bundle.json", codec.encoded(dict(shards=refs)))
        write(output, "bundle.pin.json", codec.encoded(ref))
