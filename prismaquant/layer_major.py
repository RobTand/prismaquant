"""Exact layer-major Fisher and Stage 1 sweeps with one decoder layer resident.

The forward sweep runs each decoder layer once over every sequence and keeps
only layer inputs. The reverse sweep starts at the output head, recomputes one
layer at a time from its kept input, pulls each probe cotangent back through it
and gives that layer's taps to scoring at once. The model's own forward supplies
every layer argument, so each layer call here is the call that the full model
makes. Only the hidden state may cross a layer boundary.
"""
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import fields, is_dataclass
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


def _flatten(value, batch):
    """Return a tensor-free recipe and its ordered leaves. The first tensor always has key ''."""
    import torch
    leaves = {}

    def visit(x, path):
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            if not x.ndim or x.size(0) != batch:
                raise ValueError(f"decoder boundary batch differs at {path}")
            key = path if leaves else ""
            leaves[key] = x
            return key
        if type(x) is tuple:
            return tuple, tuple(visit(t, f"{path}.{i}") for i, t in enumerate(x))
        if is_dataclass(x) and not isinstance(x, type) and x.__dataclass_params__.frozen:
            return type(x), {f.name: visit(getattr(x, f.name), f"{path}.{f.name}") for f in fields(x)}
        raise ValueError(f"decoder boundary requires tensors, tuples or frozen dataclasses at {path}")

    recipe = visit(value, "")
    if not leaves or not leaves[""].is_floating_point():
        raise ValueError("decoder boundary needs a floating primary tensor")
    return recipe, leaves


def _restore(recipe, leaves):
    if recipe is None:
        return None
    if isinstance(recipe, str):
        return leaves[recipe]
    cls, children = recipe
    if cls is tuple:
        return tuple(_restore(c, leaves) for c in children)
    return cls(**{k: _restore(c, leaves) for k, c in children.items()})


def _grad_input(value, batch):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().requires_grad_(True), None
    recipe, leaves = _flatten(value, batch)
    diff = {k: t.detach().requires_grad_(True) for k, t in leaves.items() if t.is_floating_point()}
    return _restore(recipe, leaves | diff), diff


def _active(out, incoming, aux, batch):
    """Seed a carried leaf in the same backward as its local uses, so autograd adds both terms."""
    import torch
    if isinstance(out, torch.Tensor):
        if aux:
            raise ValueError("decoder lost auxiliary outputs")
        return out, incoming
    _, leaves = _flatten(out, batch)
    pairs = [(leaves[k], g) for k, g in {"": incoming, **aux}.items() if leaves[k].requires_grad]
    if not pairs:
        raise ValueError("decoder has no differentiable output")
    return tuple(zip(*pairs, strict=True))


def _boundary_versions(hidden, batch):
    import torch
    if isinstance(hidden, torch.Tensor):
        if not hidden.ndim or hidden.size(0) != batch or not hidden.is_floating_point():
            raise ValueError("decoder boundary requires a batched floating primary tensor")
        return None if hidden.is_inference() else hidden._version
    return tuple(t._version for t in _flatten(hidden, batch)[1].values() if not t.is_inference())


def decoder_output(layer, h, args, kwargs, batch):
    """Run a native decoder. Only its return value can carry information to the next layer."""
    versions = _boundary_versions(h, batch)
    out = layer(h, *args, **kwargs)
    if versions != _boundary_versions(h, batch):
        raise ValueError("decoder mutated its input boundary")
    _boundary_versions(out, batch)
    return out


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
    batch = len(ids) if ids.dim() == 2 else 1
    previous = versions = None

    def snapshot(t):
        # A model can update one mask in place between two decoder calls.
        if t.is_inference():
            return t.clone()
        key = t, t._version
        if key not in snapshots:
            snapshots[key] = t.clone()
        return snapshots[key]

    def record(i, *args, **kwargs):
        nonlocal previous, versions
        hidden, args, kwargs = _hidden(args, kwargs)
        if i != len(calls):
            raise ValueError("the model must call each decoder layer once in order")
        if i == 0:
            _boundary_versions(hidden, batch)
            first.append(hidden)
        elif hidden is not previous or versions != _boundary_versions(hidden, batch):
            raise ValueError("model changed the decoder boundary between layers")
        call = _arguments(args, kwargs)
        # The embedding lookup stops at layer zero and retains no arguments.
        calls.append(call if embedding_only else tree_map_only(torch.Tensor, snapshot, call))
        if i == last:
            raise _Stop
        # A sign flip, or one for a zero, changes every element even in BF16.
        if moved and isinstance(hidden, torch.Tensor):
            hidden = torch.where(hidden == 0, torch.ones_like(hidden), -hidden)
        elif moved:
            recipe, leaves = _flatten(hidden, batch)
            hidden = _restore(recipe, {k: torch.where(t == 0, torch.ones_like(t), -t) if t.is_floating_point() else t
                                       for k, t in leaves.items()})
        previous, versions = hidden, _boundary_versions(hidden, batch)
        return hidden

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
    """Refuse a model that passes layer results outside its hidden input.

    Two recorder passes differ only in what each layer returns. Every argument
    besides the hidden input must be bitwise the same in both, so it comes from
    the model's prelude. Skip tensors belong inside the hidden input.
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
    last = len(_layers(model)) - 1
    return _run(model, ids, lambda i, *args, **kwargs: hidden if i == last else _hidden(args, kwargs)[0]).logits


def probe_draws(logits, probes, seed, row, tokens, *, position_mask=None):
    """Each probe's logit cotangent in closed form, bit for bit the autograd gradient of its Fisher scalar.
    ``position_mask`` keeps only its ``True`` logit positions, and ``tokens`` then counts only those."""
    from .kl_fisher import fisher_probe_logit_gradients
    return fisher_probe_logit_gradients(logits, seeds=range(seed, seed + probes), token_scope="all",
                                        distribution="rademacher", global_row_offset=row, token_count_override=tokens,
                                        position_mask=position_mask)


def call_batch(layer, count, batch):
    """The sequences in one call of ``layer``. The head takes one: a batch only adds its vocabulary-wide rows."""
    return 1 if layer == count else batch


def auxiliary_bytes(config, tokens, streams, itemsize=2):
    """Peak auxiliary bytes per sequence, split into differentiable and selection state."""
    mix = 4 * tokens * streams if getattr(config, "hc_mult", 0) else 0
    ratios = getattr(config, "compress_ratios", ())
    sources = getattr(config, "kv_source_layer_ids", ())
    if not sources:
        return mix, 0
    rows = tokens // min(ratios[i] for i in sources)
    keys = rows * itemsize * config.head_dim
    selection = 0
    if getattr(config, "index_source_layer_ids", ()):
        selection = rows * itemsize * config.index_head_dim + 8 * tokens * min(rows, config.index_topk)
        if getattr(config, "candidate_source_layer_id", -1) >= 0:
            selection += tokens * rows
    return mix + keys, selection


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


def _same_view(a, b):
    return a is b or (a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride()
                      and a.storage_offset() == b.storage_offset() and a.is_neg() == b.is_neg()
                      and a.is_conj() == b.is_conj() and a.untyped_storage() == b.untyped_storage())


class _Bundles:
    """Store only new leaves. Each slot holds one sequence."""

    def __init__(self, place, io, rows):
        self.place, self.io, self.rows = place, io, rows
        self.recipes, self.widths, self.grad_planes, self.live = {}, {}, {}, {}

    def save(self, index, group, batch, h, out):
        recipe, leaves = _flatten(out, batch)
        primary = leaves.pop("")
        previous = self.recipes.get(index - 1)
        inputs = _flatten(h, batch)[1] if previous else {}
        expected, planes = self.recipes.setdefault(index, (recipe, {}))
        if recipe != expected:
            raise ValueError("decoder boundary structure changed between batches")
        for j, (key, tensor) in enumerate(leaves.items()):
            shape = (batch // len(group), *tensor.shape[1:])
            if tensor.is_floating_point():
                slot = j, tensor.dtype
                self.widths[slot] = max(self.widths.get(slot, 0), tensor[0].numel())
            if not tensor.numel():
                # A short sequence can have no compressed rows. Its shape completely specifies the leaf.
                planes.setdefault(key, (None, index, shape, tensor.dtype))
            shared = key in inputs and _same_view(inputs[key], tensor)
            if key not in planes:
                planes[key] = previous[1][key] if shared else (
                    self.place(f"boundary{key}", shape, tensor.dtype, [(index, s) for s in self.rows]),
                    index, shape, tensor.dtype)
            plane, producer, size, dtype = planes[key]
            if (size, dtype) != (shape, tensor.dtype) or (plane is not None and shared != (producer != index)):
                raise ValueError(f"decoder boundary layout changed at {key}")
            if plane is not None and not shared:
                self.io.put(plane, {(index, s): t for s, t in zip(group, tensor.chunk(len(group)), strict=True)})
        return primary

    def ahead(self, index, group):
        if index in self.recipes:
            for plane, producer, *_ in self.recipes[index][1].values():
                if plane is not None:
                    for s in group:
                        self.io.ahead(plane, (producer, s))

    def load(self, index, group, primary):
        import torch
        if index not in self.recipes:
            return primary
        recipe, planes = self.recipes[index]
        leaves = {"": primary}
        for key, (plane, producer, shape, dtype) in planes.items():
            if plane is None:
                leaves[key] = primary.new_empty((len(primary), *shape[1:]), dtype=dtype)
                continue
            rows = [self.io.get(plane, (producer, s)) for s in group]
            leaves[key] = torch.cat(rows)  # Always a copy: slots of one plane share a version counter.
        return _restore(recipe, leaves)

    def put_grads(self, index, group, diff, below):
        import torch
        if not diff:
            self.live.update(dict.fromkeys(group, {}))
            return below
        gradients = dict(zip(diff, zip(*below, strict=True), strict=True))
        # Reuse a single row per floating leaf position and dtype, even when its length changes.
        live = {}
        for j, key in enumerate(self.recipes[index][1]):
            if (parts := gradients.get(key)) is None or parts[0] is None:
                continue
            g = torch.stack(parts)
            if not g.numel():
                live[key] = None, g.shape[2:]
                continue
            slot = j, g.dtype
            width = self.widths[slot]
            if slot not in self.grad_planes:
                self.grad_planes[slot] = self.place(f"cotangent{key}", (len(parts), 1, width), g.dtype,
                                                    [(0, s) for s in self.rows])
            plane = self.grad_planes[slot]
            live[key] = plane, g.shape[2:]
            flat = g.reshape(len(parts), len(group), -1)
            if flat.size(2) < width:
                flat = torch.nn.functional.pad(flat, (0, width - flat.size(2)))
            self.io.put(plane, {(0, s): flat[:, b:b + 1] for b, s in enumerate(group)})
        self.live.update(dict.fromkeys(group, live))
        return gradients[""]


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
    ``position_mask`` (bool, shaped like ``fit``) keeps only its ``True`` logit positions in the head probes.
    ``fit`` can be one contiguous shard: ``first_row`` is the global row of its first sequence, and ``tokens`` the
    scored positions of the whole draw. Both keep the serial probes.
    """

    def __init__(self, model, fit, first, probes, seed, place, *, install=None, release=None, batch=1, keep_prelude=False,
                 position_mask=None, first_row=0, tokens=None):
        import torch
        active = fit.numel()
        if position_mask is not None:
            if position_mask.dtype != torch.bool or position_mask.shape != fit.shape:
                raise ValueError("position_mask must be a bool tensor shaped like the fit ids with a True position")
            active = int(position_mask.sum())
        if type(first_row) is not int or first_row < 0 or (tokens is None and first_row):
            raise ValueError("a shard needs its global first row and the token count of the whole draw")
        if tokens is None and not active:
            raise ValueError("position_mask must be a bool tensor shaped like the fit ids with a True position")
        if tokens is not None and (type(tokens) is not int or tokens < max(active, 1)):
            raise ValueError("the whole draw cannot hold fewer scored positions than its shard")
        self.model, self.fit, self.first, self.probes, self.seed = model, fit, first, probes, seed
        self.position_mask = position_mask
        self.first_row, self.tokens = first_row, active if tokens is None else tokens
        self.layers = _layers(model)
        self.count, self.batch = len(self.layers), batch
        self.install, self.release = install or (lambda layer, ahead: None), release or (lambda _: None)
        verify_boundary(model, fit[0])
        self.place, self.keep_prelude = place, keep_prelude
        self.io, self.holds, self._active = _Overlap(fit.device, batch), None, WeakValueDictionary()
        self.bundles = self.head = self.hidden = self.grads = None
        self._calls = {}
        with ExitStack() as setup:
            setup.callback(self.io.close)
            self._prepare()
            setup.pop_all()

    def _prepare(self):
        import torch
        from torch.utils._pytree import tree_iter

        rows = range(len(self.fit))
        for group in self.groups(0):
            h0, calls = layer_calls(self.model, self.fit[group.start:group.stop])
            self._calls.update(((group, i), call) for i, call in enumerate(calls))
            primary = h0 if isinstance(h0, torch.Tensor) else _flatten(h0, len(group))[1][""]
            if self.hidden is None:
                self.shape, self.dtype = (1, *primary.shape[1:]), primary.dtype
                if self.keep_prelude:
                    self.hidden = self.place("Fisher boundaries", self.shape, self.dtype,
                                             [(i, s) for i in range(self.count) for s in rows])
            if self.keep_prelude:
                self._save(0, group, None, h0)
            del h0, primary
        self.prelude_bytes = sum(s.nbytes() for s in {t.untyped_storage() for t in tree_iter(self._calls)
                                                       if isinstance(t, torch.Tensor)})
        print(f"[scratch] resident decoder prelude: {self.prelude_bytes} bytes", flush=True)
        self.grads = self.place("cotangent", (self.probes, *self.shape), self.dtype, [(0, s) for s in rows])
        if self.keep_prelude:
            return
        capacity = layer_major_slot_count(self.count, 0 if self.first == -1 else self.first)
        slots = sorted({self._slot(layer) for layer in range(1, self.count + 1)})
        if len(slots) != min(self.count, capacity):
            raise ValueError("LayerMajor boundary slots differ from the plan")
        if self.first == self.count:
            slots = range(capacity)
        self.hidden = self.place("boundary", self.shape, self.dtype, [(i, s) for i in slots for s in rows])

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
            self.holds = self.hidden = self.grads = self.head = self.bundles = None
            self._calls.clear()

    def _require_open(self):
        if self.hidden is None:
            raise RuntimeError("closed sweep requires replay from pinned inputs")

    def groups(self, layer):
        rows = range(len(self.fit))
        n = call_batch(layer, self.count, self.batch)
        return [rows[s:s + n] for s in rows[::n]]

    def _input(self, layer, group):
        if layer or self.keep_prelude:
            plane, slot, _ = self._planes(layer)
            primary = self._gather(plane, slot, group)
            return self.bundles.load(layer, group, primary) if self.bundles else primary
        # Recompute the embedding instead of retaining another full boundary plane.
        return layer_call(self.model, self.fit[group.start:group.stop], 0)[0]

    def _decoder(self, layer, group, h):
        import torch
        from torch.utils._pytree import tree_map_only
        args, kwargs = tree_map_only(torch.Tensor, torch.clone, self._calls[group, layer])
        return decoder_output(self.layers[layer], h, args, kwargs, len(group))

    def _planes(self, layer):
        if layer == self.count and self.head is not None:
            return self.head
        return self.hidden, self._slot(layer), self.grads

    def _ahead(self, layer, group, *, reverse=False):
        if layer > 0 or self.keep_prelude:
            plane, slot, _ = self._planes(layer)
            for s in group:
                self.io.ahead(plane, (slot, s))
            if self.bundles:
                self.bundles.ahead(layer, group)
        if reverse and layer != self.count:
            plane = self._planes(layer + 1)[2]
            for s in group:
                self.io.ahead(plane, (0, s))
                if self.bundles:
                    for aux, _ in self.bundles.live[s].values():
                        if aux is not None:
                            self.io.ahead(aux, (0, s))

    def _save(self, index, group, h, out):
        import torch
        if not isinstance(out, torch.Tensor):
            self.bundles = self.bundles or _Bundles(self.place, self.io, range(len(self.fit)))
            out = self.bundles.save(index, group, len(group), h, out)
        shape = (1, *out.shape[1:])
        if (self.keep_prelude and index == self.count) or (shape, out.dtype) != (self.shape, self.dtype):
            if index != self.count:
                raise ValueError("a decoder layer output differs from its input boundary")
            if self.head is None:
                keys = [(0, s) for s in range(len(self.fit))]
                self.head = (self.place("head boundary", shape, out.dtype, keys), 0,
                             self.place("head cotangent", (self.probes, *shape), out.dtype, keys))
        plane, slot, _ = self._planes(index)
        self.io.put(plane, {(slot, s): out[b:b + 1] for b, s in enumerate(group)})

    def _slot(self, layer):
        if self.keep_prelude:
            return layer
        # Inputs below the first scored layer roll through two slots.
        return layer - self.first + 2 if layer >= self.first else layer % 2

    @contextmanager
    def _installed(self, layer, ahead):
        self.install(layer, ahead)
        try:
            yield
        finally:
            self.release(layer)

    def forward(self, *, stream=None):
        """Run each layer once over every sequence. Keep inputs from the first scored layer on."""
        import torch
        self._require_open()
        # Stage 1 can prefetch the last layer on the turn. Fisher needs the space for the head.
        turn = self.count - 1 if self.first < self.count and not self.keep_prelude else None
        for layer in range(self.count):
            ahead = layer + 1 if layer + 1 < self.count else turn
            groups = self.groups(layer)
            if self.keep_prelude:
                self._ahead(layer, groups[0])
            with (stream or self._installed)(layer, ahead), torch.no_grad():
                for i, group in enumerate(groups):
                    h = self._input(layer, group)
                    if (layer or self.keep_prelude) and i + 1 < len(groups):
                        self._ahead(layer, groups[i + 1])
                    if not layer and not self.keep_prelude and not isinstance(h, torch.Tensor):
                        self.bundles = self.bundles or _Bundles(self.place, self.io, range(len(self.fit)))
                        self.bundles.save(0, group, len(group), None, h)
                    out = self._decoder(layer, group, h)
                    self._save(layer + 1, group, h, out)
                    del h, out
        self.io.drain()

    def _gather(self, plane, slot, group, dim=0):
        import torch
        # Always a copy: a device slot is never the tensor that a pass reads while a later write replaces it.
        return torch.cat([self.io.get(plane, (slot, s)) for s in group], dim)

    def _incoming(self, layer, group):
        primary = self._gather(self._planes(layer + 1)[2], 0, group, dim=1)
        if not self.bundles:
            return primary, None
        aux = {}
        for key, (plane, shape) in self.bundles.live[group.start].items():
            if plane is None:
                dtype = self.bundles.recipes[layer + 1][1][key][3]
                aux[key] = primary.new_empty((self.probes, len(group), *shape), dtype=dtype)
                continue
            flat = self._gather(plane, 0, group, dim=1)
            aux[key] = flat[..., :shape.numel()].view(self.probes, len(group), *shape)
        return primary, aux

    def _put_grads(self, layer, group, diff, below):
        import torch
        if self.bundles:
            below = self.bundles.put_grads(layer, group, diff, below)
        below = torch.stack(below)
        self.io.put(self._planes(layer)[2], {(0, s): below[:, b:b + 1] for b, s in enumerate(group)})

    @_sweep_iterator
    def reverse(self):
        """The output head, then each layer from the last down to the first scored one."""
        yield self.count
        first = max(0, self.first)
        for layer in range(self.count - 1, first - 1, -1):
            with self._installed(layer, layer - 1 if layer > first else None):
                yield layer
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
            h, diff = (None, None) if layer == -1 else _grad_input(self._input(layer, group), len(group))
            if not head:
                incoming, aux = self._incoming(layer, group)
            if i + 1 < len(groups):
                self._ahead(layer, groups[i + 1], reverse=True)
            captured = []

            def observe(names, x, weights, out, rows=None, tokens=None, positions=None):
                captured.append((out.requires_grad_(True), names, x, weights, rows,
                                 tokens if positions is None else positions))

            with taps(group, observe):
                if layer == -1:
                    out = prelude_hidden(self.model, ids)
                else:
                    out = tail_logits(self.model, ids, h) if head else self._decoder(layer, group, h)
            names = [name for _, group_names, *_ in captured for name in group_names]
            if not (len(names) == len(set(names)) and expected <= set(names)):
                raise ValueError("incomplete or repeated taps")
            # The head draws one logit cotangent at a time, never all probes at once.
            # Only the head's output is logits: a decoder layer can return a bundled state with no device.
            mask = self.position_mask
            draws = probe_draws(out, self.probes, self.seed, self.first_row + group.start, self.tokens, position_mask=mask if mask is None
                                else mask[group.start:group.stop].to(out.device)) if head else None
            outputs = list(dict.fromkeys(o for o, *_ in captured))
            inputs = outputs if h is None else [*outputs, h]
            if diff:
                inputs = [*outputs, *diff.values()]
            if head:
                active = out
            else:
                active, incoming = _active(out, incoming, aux, len(group))
            pulled, below = [], []
            for p in range(self.probes):
                cotangent = next(draws) if head else (tuple(g[p] for g in incoming) if isinstance(incoming, tuple)
                                                       else incoming[p])
                grads = torch.autograd.grad(active, inputs, cotangent,
                                            retain_graph=p + 1 < self.probes, allow_unused=True)
                del cotangent
                if any(t is None for t in grads[:len(outputs) + 1]):
                    raise ValueError(f"priced projection has no gradient: {names[:3]}")
                pulled.append(dict(zip(outputs, grads)))
                if propagate:
                    below.append(grads[len(outputs):] if diff else grads[-1])
            cotangents = {o: torch.stack([probe[o] for probe in pulled]) for o in outputs}
            if propagate:
                self._put_grads(layer, group, diff, below)
            # Release this group's graph before scoring its windows.
            windows = self._split(captured, cotangents, len(group), self.fit.shape[1], expected)
            del captured, outputs, pulled, below, grads, out, h, draws, cotangents, inputs, diff, active
            incoming = aux = None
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
            if batch == 1:
                windows[0].append((names, x.detach(), weights, g))
                continue
            if isinstance(token, dict):
                for b, index in token.items():
                    windows[b].append((names, x[index].detach(), weights, g[:, index]))
                continue
            owner = token // tokens
            for b in range(batch):
                keep = owner == b
                if keep.any():
                    windows[b].append((names, x[keep].detach(), weights, g[:, keep]))
        return windows


def _fisher_stream(stream, workspace):
    """Bind the stream once. An error inside an install must propagate."""
    from inspect import signature

    if stream is None:
        return lambda i, ahead: nullcontext()
    call = signature(stream)
    for n in (3, 2, 1):
        try:
            call.bind(*(0, None, workspace)[:n])
        except TypeError:
            continue
        return lambda i, ahead: stream(*(i, ahead, workspace)[:n])
    raise TypeError("invalid Fisher layer stream")


def _fisher_head(model, ids, h, inputs, head_taps, pull_head):
    """Run the native tail once, then pull the ordered head chunks through it."""
    import torch

    seen = []

    def defer_head(hidden):
        seen.append(hidden)
        return hidden

    with patch.object(model.lm_head, "forward", defer_head):
        hidden = tail_logits(model, ids, h)
    if len(seen) != 1 or hidden is not seen.pop():
        raise ValueError("Fisher replay requires a native decoder followed by an unmodified logit head")
    with head_taps:
        head_grad = pull_head(hidden, model.lm_head)
    return torch.autograd.grad(hidden, inputs, head_grad, allow_unused=True)


def reverse_fisher_sweep(model, fit, layers, taps, place, pull_head, *, batch, stream=None, workspace=None, reserve=None):
    """Replay one scratch-sized slice. Each projection sees groups in fit order."""
    import torch

    install = _fisher_stream(stream, workspace)
    with LayerMajor(model, fit, 0, 1, None, place, batch=batch, keep_prelude=True) as sweep:
        if tuple(layers) != tuple(sweep.layers):
            raise ValueError("Fisher layers differ from the native decoder")
        sweep.forward(stream=install)
        groups = sweep.groups(0)
        head = sweep.count

        def pull(layer, j, group):
            h, diff = _grad_input(sweep._input(layer, group), len(group))
            inputs = tuple(diff.values()) if diff else (h,)
            if layer != head:
                primary, aux = sweep._incoming(layer, group)
            if j + 1 < len(groups):
                sweep._ahead(layer, groups[j + 1], reverse=True)
            if layer == head:
                grads = _fisher_head(model, fit[group.start:group.stop], h, inputs, taps(None, j), pull_head)
            else:
                with taps(layer, j):
                    out = sweep._decoder(layer, group, h)
                    # Backward also publishes the grouped expert tap gradients.
                    incoming = {k: g[0] for k, g in (aux or {}).items()}
                    torch.autograd.backward(*_active(out, primary[0], incoming, len(group)))
                del sweep._calls[group, layer]
                grads = tuple(t.grad for t in inputs)
            if grads[0] is None:
                origin = "head" if layer == head else "decoder"
                raise ValueError(f"Fisher replay lost the {origin} input cotangent")
            if layer:
                sweep._put_grads(layer, group, diff, [grads if diff else grads[0]])

        cache = getattr(model.lm_head, "fp32_weight_cache", None)
        head_scope = cache(reserve=reserve) if cache else nullcontext()
        for i in range(head, -1, -1):
            sweep._ahead(i, groups[0], reverse=True)
            with head_scope if i == head else install(i, i - 1 if i else None), torch.enable_grad():
                for j, group in enumerate(groups):
                    pull(i, j, group)
        sweep.io.drain()


def reverse_fisher_batch(model, ids, layers, taps, place, pull_head, *, stream=None):
    """Replay a single group with the original per-layer tap interface."""
    reverse_fisher_sweep(model, ids, layers, lambda i, _: taps(i), place, pull_head, batch=len(ids), stream=stream)
