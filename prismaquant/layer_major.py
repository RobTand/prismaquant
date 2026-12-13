"""Exact layer-major Stage 1 sweeps with one decoder layer resident.

The forward sweep runs each decoder layer once over every sequence and keeps
only layer inputs. The reverse sweep starts at the output head, recomputes one
layer at a time from its kept input, pulls each probe cotangent back through it
and gives that layer's taps to scoring at once. The model's own forward supplies
every layer argument, so each layer call here is the call that the full model
makes. Only the hidden state may cross a layer boundary.
"""
from contextlib import ExitStack, nullcontext
from functools import partial, wraps
from unittest.mock import patch
from weakref import WeakValueDictionary

from .pact_planning_contracts import layer_major_slot_count


class _Stop(Exception):
    pass


def _layers(model):
    from .layer_streaming import _get_layer_list
    return _get_layer_list(model)[1]


def _stateless(values):
    import torch
    return all(_stateless(v) if isinstance(v, (tuple, list)) else
               v is None or isinstance(v, (bool, int, float, str, torch.Tensor)) for v in values)


def _arguments(args, kwargs):
    """A layer's arguments besides its hidden input: plain values and tensors only, never shared state."""
    if not _stateless((*args, *kwargs.values())):
        raise ValueError("a decoder layer receives state besides its hidden input")
    return args, kwargs


def _hidden(args, kwargs):
    return (args[0], args[1:], kwargs) if args else (kwargs.pop("hidden_states"), (), kwargs)


def _run(model, ids, replace):
    """Run the model's own forward with each decoder layer's forward replaced; ``ids`` is one sequence or a batch."""
    with ExitStack() as stack:
        for i, layer in enumerate(_layers(model)):
            stack.enter_context(patch.object(layer, "forward", partial(replace, i)))
        return model(input_ids=ids if ids.dim() == 2 else ids.unsqueeze(0), use_cache=False)


def layer_calls(model, ids, *, last=None, moved=False):
    """Record one group's prelude. Share only unchanged tensors within this recording."""
    import torch
    from torch.utils._pytree import tree_map_only
    embedding_only = last == 0
    if last is None:
        last = len(_layers(model)) - 1
    first, calls, snapshots = [], [], {}

    def snapshot(t):
        # A model can update one mask in place between two decoder calls.
        if t.is_inference():
            return t.clone()
        key = t, t._version
        if key not in snapshots:
            snapshots[key] = t.clone()
        return snapshots[key]

    def record(i, *args, **kwargs):
        hidden, args, kwargs = _hidden(args, kwargs)
        if i != len(calls):
            raise ValueError("the model must call each decoder layer once in order")
        if i == 0:
            first.append(hidden)
        call = _arguments(args, kwargs)
        # The embedding lookup stops at layer zero and retains no arguments.
        calls.append(call if embedding_only else tree_map_only(torch.Tensor, snapshot, call))
        if i == last:
            raise _Stop
        # A sign flip, or one for a zero, changes every element even in BF16.
        return torch.where(hidden == 0, torch.ones_like(hidden), -hidden) if moved else hidden

    try:
        with torch.no_grad():
            _run(model, ids, record)
    except _Stop:
        return first[0], calls
    raise RuntimeError(f"the model forward never called decoder layer {last}")


def layer_call(model, ids, layer):
    """Layer 0's hidden input and the other arguments that the model gives ``layer``."""
    hidden, calls = layer_calls(model, ids, last=layer)
    return hidden, calls[-1]


def verify_boundary(model, ids):
    """Refuse a model whose decoder layers receive anything that an earlier layer computes.

    Two recorder passes differ only in what each layer returns. Every argument
    besides the hidden input must be bitwise the same in both, so it comes from
    the model's prelude and not from a layer output (no skip or side state).
    """
    import torch

    def same(a, b):
        if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
            return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
        if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
            return type(a) is type(b) and len(a) == len(b) and all(map(same, a, b))
        return a == b

    calls = layer_calls(model, ids)[1]
    for (args, kwargs), (moved, moved_kw) in zip(calls, layer_calls(model, ids, moved=True)[1], strict=True):
        if not (kwargs.keys() == moved_kw.keys() and same(args, moved) and all(same(kwargs[k], moved_kw[k]) for k in kwargs)):
            raise ValueError("a decoder layer receives a value that an earlier layer computes")


def prelude_hidden(model, ids):
    """Keep the graph from the tapped lookup through the model's own prelude."""
    def stop(layer, *args, **kwargs):
        if layer != 0:
            raise ValueError("the prelude did not reach layer zero first")
        raise _Stop(_hidden(args, kwargs)[0])

    try:
        _run(model, ids, stop)
    except _Stop as boundary:
        return boundary.args[0]
    raise ValueError("missing layer zero boundary")


def tail_logits(model, ids, hidden):
    """The model's logits when its last decoder layer outputs ``hidden``."""
    return _run(model, ids, lambda i, *args, **kwargs: hidden if i == 0 else _hidden(args, kwargs)[0]).logits


def probe_draws(logits, probes, seed, row, tokens):
    """Each probe's logit cotangent in closed form, bit for bit the autograd gradient of its Fisher scalar."""
    from .kl_fisher import fisher_probe_logit_gradients
    return fisher_probe_logit_gradients(logits, seeds=range(seed, seed + probes), token_scope="all",
                                        distribution="rademacher", global_row_offset=row, token_count_override=tokens)


def call_batch(layer, count, batch):
    """The sequences in one call of ``layer``. The head takes one: a batch only adds its vocabulary-wide rows."""
    return 1 if layer == count else batch


class _Overlap:
    """Plane reads ahead and writes behind on the IO engine while the layer computes.

    Each plane has one group of writes in flight, one slot at a time, and each plane at most
    ``ahead`` reads in flight (one sequence group): one group of I/O hides behind one group of
    compute. A read of a slot first waits, on this thread, for the group that writes it.
    """

    def __init__(self, device, ahead=1):
        import torch
        self.device, self.writes, self.ahead_slots, self.reads = torch.device(device), {}, ahead, {}
        self.stream = torch.cuda.Stream(device=device) if self.device.type == "cuda" else None

    def put(self, plane, slots):
        import torch
        from .io_engine import ENGINE
        self._settle(plane)
        if prefetch := self.reads.get(id(plane)):
            for key in slots:
                prefetch.discard(key)
        # Record after the caller's last slot read, including the tap gradient copies.
        stream = self.stream
        if stream is not None:
            ready = torch.cuda.current_stream(self.device).record_event()

        def write():
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                if stream is not None:
                    stream.wait_event(ready)
                for key, tensor in slots.items():
                    if stream is not None:
                        tensor.record_stream(stream)
                    plane[key] = tensor
                if stream is not None:
                    return stream.record_event()

        # The key set, not a view of ``slots``: a view would hold the group's tensors until the next write.
        self.writes[id(plane)] = frozenset(slots), ENGINE.submit(write)

    def _finish(self, write):
        import torch
        # A completed future means the worker submitted the copy. The event orders the next read.
        if (done := write.result()) is not None:
            torch.cuda.current_stream(self.device).wait_event(done)

    def _settle(self, plane, key=None):
        if (key is None or key in self.writes.get(id(plane), ((),))[0]) and (last := self.writes.pop(id(plane), None)):
            self._finish(last[1])

    def ahead(self, plane, key):
        from .campaign_tier_store import AsyncDoubleBufferedPrefetcher
        from .io_engine import ENGINE
        self._settle(plane, key)
        prefetch = self.reads.setdefault(id(plane), AsyncDoubleBufferedPrefetcher(ENGINE.submit, self.ahead_slots))
        prefetch.ahead(key, plane.__getitem__, key)

    def get(self, plane, key):
        if (prefetch := self.reads.get(id(plane))) and key in prefetch:
            value = prefetch.take(key)
        else:
            self._settle(plane, key)
            value = plane[key]
        value = value.to(self.device)
        if self.stream is not None:
            import torch
            value.record_stream(torch.cuda.current_stream(self.device))
        return value

    def _join(self):
        from concurrent.futures import wait
        writes = [write for _, write in self.writes.values()]
        wait(writes)
        for prefetch in self.reads.values():
            prefetch.close()
        self.writes.clear()
        self.reads.clear()
        return writes

    def drain(self):
        """Join every read and write, then raise the first write error."""
        for write in self._join():
            self._finish(write)

    def close(self):
        """Finish even partially submitted copies before the planes close."""
        self._join()
        if self.stream is not None:
            self.stream.synchronize()


def reverse_fisher_batch(model, ids, layers, taps, place, pull_head, *, stream=None):
    """Keep one batch's detached decoder inputs. Rebuild one layer graph per reverse step."""
    import torch

    native = [layer.forward for layer in layers]
    calls, last, head_inputs = [], [], []
    boundary = None
    io = _Overlap(ids.device)

    @torch.no_grad()
    def forward(i, *args, **kwargs):
        nonlocal boundary
        h, args, kwargs = _hidden(args, kwargs)
        if i != len(calls):
            raise ValueError("Fisher replay requires one call per decoder layer in order")
        calls.append(_arguments(args, kwargs))
        if i == 0:
            boundary = place("Fisher boundaries", tuple(h.shape), h.dtype, [(k, 0) for k in range(len(layers))])
        io.put(boundary, {(i, 0): h.detach()})
        with stream(i) if stream else nullcontext():
            out = native[i](h, *args, **kwargs)
        if i == len(layers) - 1:
            residual = out[0] if isinstance(out, tuple) else out
            last.append(residual.requires_grad_(True))
        return out

    def defer_head(h):
        head_inputs.append(h)
        return h

    try:
        # Retain the native final norm (including Qwen4's hyper-connection mixer) once per batch.
        with torch.enable_grad(), patch.object(model.lm_head, "forward", defer_head):
            head_input = _run(model, ids, forward).logits
        if len(last) != 1 or len(head_inputs) != 1 or head_input is not head_inputs.pop():
            raise ValueError("Fisher replay requires a native decoder followed by an unmodified logit head")
        io.drain()
        io.ahead(boundary, (len(layers) - 1, 0))
        with taps(None):
            head_grad = pull_head(head_input, model.lm_head)
        incoming, = torch.autograd.grad(head_input, last.pop(), head_grad)
        del head_grad, head_input
        for i in reversed(range(len(layers))):
            h = io.get(boundary, (i, 0)).detach().requires_grad_(True)
            if i:
                io.ahead(boundary, (i - 1, 0))
            args, kwargs = calls.pop()
            with stream(i) if stream else nullcontext(), torch.enable_grad(), taps(i):
                out = layers[i](h, *args, **kwargs)
                y = out[0] if isinstance(out, tuple) else out
                y.backward(incoming)  # Also publish gradients to the grouped expert tap leaves.
                if h.grad is None:
                    raise ValueError("Fisher replay lost the decoder input cotangent")
                incoming = h.grad.detach()
            del out, y, h
    finally:
        io.close()


def _sweep_iterator(steps):
    """Keep suspended walks and waves within the lifetime of their scratch planes."""
    @wraps(steps)
    def start(self, *args, **kwargs):
        self._require_open()
        iterator = steps(self, *args, **kwargs)
        self._active[id(iterator)] = iterator
        return iterator
    return start


class LayerMajor:
    """Layer inputs and probe cotangents for one exact reverse sweep.

    ``call_batch`` sequences run through each layer call; scoring still receives one window per sequence.
    The batch is a campaign property (the route traces must come from forwards of the same batch).

    ``place(name, shape, dtype, keys)`` returns a plane with those slots.
    ``install(layer, ahead)`` and ``release(layer)`` bracket the residency of each
    decoder layer; ``ahead`` is the layer the walk installs next, or None.
    Use it as a context manager: its exit joins all plane I/O before the planes close.
    """

    def __init__(self, model, fit, first, probes, seed, place, *, install=None, release=None, batch=1):
        import torch
        from torch.utils._pytree import tree_iter
        self.model, self.fit, self.first, self.probes, self.seed = model, fit, first, probes, seed
        self.layers = _layers(model)
        self.count, self.batch = len(self.layers), batch
        rows = range(len(fit))
        self.install, self.release = install or (lambda layer, ahead: None), release or (lambda _: None)
        verify_boundary(model, fit[0])
        # Each tier probes live allocations at place(). Keep the snapshots resident before either probe.
        self._calls = {}
        for group in self.groups(0):
            h0, calls = layer_calls(model, fit[group.start:group.stop])
            self._calls.update(((group, i), call) for i, call in enumerate(calls))
            shape, dtype = (1, *h0.shape[1:]), h0.dtype
            del h0
        self.prelude_bytes = sum(s.nbytes() for s in {t.untyped_storage() for t in tree_iter(self._calls)
                                                       if isinstance(t, torch.Tensor)})
        print(f"[scratch] resident decoder prelude: {self.prelude_bytes} bytes", flush=True)
        self.io, self.holds, self._active = _Overlap(fit.device, batch), None, WeakValueDictionary()
        # The hot cotangent plane takes the fastest tier first. One slot per sequence serves every layer (``windows``).
        self.grads = place("cotangent", (probes, *shape), dtype, [(0, s) for s in rows])
        capacity = layer_major_slot_count(self.count, 0 if first == -1 else first)
        slots = sorted({self._slot(layer) for layer in range(1, self.count + 1)})
        if len(slots) != min(self.count, capacity):
            raise ValueError("LayerMajor boundary slots differ from the plan")
        if self.first == self.count:
            slots = range(capacity)
        self.hidden = place("boundary", shape, dtype, [(i, s) for i in slots for s in rows])

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, kind, error, trace):
        try:
            with ExitStack() as cleanup:
                cleanup.callback(self.io.close)
                # Close the suspended scoring wave before releasing the layer that owns its views.
                for iterator in self._active.values():
                    cleanup.callback(iterator.close)
        except BaseException as failure:
            if error is None:
                raise
            error.add_note(f"sweep cleanup failed: {failure}")
        finally:
            self._active.clear()
            self.holds = self.hidden = self.grads = None
            self._calls.clear()

    def _require_open(self):
        if self.hidden is None:
            raise RuntimeError("closed sweep requires replay from pinned inputs")

    def groups(self, layer):
        rows = range(len(self.fit))
        n = call_batch(layer, self.count, self.batch)
        return [rows[s:s + n] for s in rows[::n]]

    def _input(self, layer, group):
        if layer:
            return self._gather(self.hidden, self._slot(layer), group)
        # Recompute the embedding instead of retaining another full boundary plane.
        return layer_call(self.model, self.fit[group.start:group.stop], 0)[0]

    def _decoder(self, layer, group, h):
        import torch
        from torch.utils._pytree import tree_map_only
        args, kwargs = tree_map_only(torch.Tensor, torch.clone, self._calls[group, layer])
        out = self.layers[layer](h, *args, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    def _slot(self, layer):
        # Inputs below the first scored layer roll through two slots.
        return layer - self.first + 2 if layer >= self.first else layer % 2

    def forward(self):
        """Run each layer once over every sequence. Keep inputs from the first scored layer on."""
        import torch
        self._require_open()
        # The last forward layer prefetches itself again for the reverse sweep.
        turn = self.count - 1 if self.first < self.count else None
        for layer in range(self.count):
            self.install(layer, layer + 1 if layer + 1 < self.count else turn)
            try:
                with torch.no_grad():
                    for i, group in enumerate(groups := self.groups(layer)):
                        h = self._input(layer, group)
                        if layer and i + 1 < len(groups):
                            for s in groups[i + 1]:
                                self.io.ahead(self.hidden, (self._slot(layer), s))
                        out = self._decoder(layer, group, h)
                        if not (isinstance(out, torch.Tensor) and out.shape == h.shape and out.dtype == h.dtype):
                            raise ValueError("a decoder layer output differs from its input boundary")
                        self.io.put(self.hidden, {(self._slot(layer + 1), s): out[b:b + 1] for b, s in enumerate(group)})
            finally:
                self.release(layer)
        self.io.drain()

    def _gather(self, plane, slot, group, dim=0):
        import torch
        # Always a copy: a device slot is never the tensor that a pass reads while a later write replaces it.
        return torch.cat([self.io.get(plane, (slot, s)) for s in group], dim)

    @_sweep_iterator
    def reverse(self):
        """The output head, then each layer from the last down to the first scored one."""
        yield self.count
        first = max(0, self.first)
        for layer in range(self.count - 1, first - 1, -1):
            self.install(layer, layer - 1 if layer > first else None)
            try:
                yield layer
            finally:
                self.release(layer)
        if self.first == -1:
            yield -1

    @_sweep_iterator
    def windows(self, layer, taps, *, expected=frozenset(), propagate):
        """Yield one scoring window per sequence.

        ``taps(sequences, observe)`` observes the priced projections of ``layer`` for one group of sequences.
        With ``propagate``, the last pass over ``layer`` also writes its input cotangents over its output cotangents.
        """
        import torch
        head = layer == self.count
        if not head and self.holds != layer + 1:
            raise RuntimeError(f"the cotangent plane holds the input cotangents of layer {self.holds}, not of layer {layer + 1}")
        if propagate:
            self.holds = None  # until the pass completes, the plane holds a mix that no layer can read
        for i, group in enumerate(groups := self.groups(layer)):
            ids = self.fit[group.start:group.stop]
            h = None if layer == -1 else self._input(layer, group).detach().requires_grad_(True)
            if not head:
                incoming = self._gather(self.grads, 0, group, dim=1)
            if i + 1 < len(groups):
                for s in groups[i + 1]:
                    if layer > 0:
                        self.io.ahead(self.hidden, (self._slot(layer), s))
                    if not head:
                        self.io.ahead(self.grads, (0, s))
            captured = []

            def observe(names, x, weights, out, rows=None, tokens=None):
                captured.append((out.requires_grad_(True), names, x, weights, rows, tokens))

            with taps(group, observe):
                if layer == -1:
                    out = prelude_hidden(self.model, ids)
                else:
                    out = tail_logits(self.model, ids, h) if head else self._decoder(layer, group, h)
            names = [name for _, group_names, *_ in captured for name in group_names]
            if not (len(names) == len(set(names)) and expected <= set(names)):
                raise ValueError("incomplete or repeated taps")
            # The head draws one logit cotangent at a time, never all probes at once.
            draws = probe_draws(out, self.probes, self.seed, group.start, self.fit.numel()) if head else None
            outputs = list(dict.fromkeys(o for o, *_ in captured))
            pulled, below = [], []
            for p in range(self.probes):
                cotangent = next(draws) if head else incoming[p]
                grads = torch.autograd.grad(out, outputs if h is None else [*outputs, h], cotangent,
                                            retain_graph=p + 1 < self.probes, allow_unused=True)
                del cotangent
                if any(t is None for t in grads):
                    raise ValueError(f"priced projection has no gradient: {names[:3]}")
                pulled.append(dict(zip(outputs, grads)))
                if propagate:
                    below.append(grads[-1])
            cotangents = {o: torch.stack([probe[o] for probe in pulled]) for o in outputs}
            if propagate:
                below = torch.stack(below)
                self.io.put(self.grads, {(0, s): below[:, b:b + 1] for b, s in enumerate(group)})
            # Release this group's graph before scoring its windows.
            windows = self._split(captured, cotangents, len(group), self.fit.shape[1], expected)
            del captured, outputs, pulled, below, grads, out, h, draws, cotangents
            incoming = None
            for window in windows:
                yield window
                del window
            del windows
        if propagate:
            self.io.drain()
            self.holds = layer

    def _split(self, captured, cotangents, batch, tokens, dense):
        """One window per sequence of the group.

        A dense tap splits on its batch dimension, or on its token rows when the model flattened them;
        a grouped expert tap splits its rows by the sequence of each row's token.
        """
        windows = [[] for _ in range(batch)]
        detached = {}
        for out, names, x, weights, rows, token in captured:
            g = cotangents[out]
            if rows is None:
                flat = x.dim() == 2 and x.shape[0] == batch * tokens and x.is_floating_point()
                if batch > 1 and not (set(names) <= dense and (flat or x.shape[0] == batch)):
                    raise ValueError("a batched sweep needs grouped expert taps; an eager expert row has no sequence")
                for b in range(batch):
                    part = slice(b * tokens, (b + 1) * tokens) if flat else slice(b, b + 1)
                    if (id(x), b) not in detached:
                        detached[id(x), b] = (x if batch == 1 else x[part]).detach()
                    gb = g if batch == 1 else g[:, part] if flat else g[:, b:b + 1]
                    windows[b].append((names, detached[id(x), b], weights, gb.reshape(self.probes, -1, out.shape[-1])))
                continue
            g = g[:, rows[0]:rows[1]]
            owner = token // tokens
            for b in range(batch):
                keep = owner == b
                if batch == 1:
                    windows[b].append((names, x.detach(), weights, g))
                elif keep.any():
                    windows[b].append((names, x[keep].detach(), weights, g[:, keep]))
        return windows
