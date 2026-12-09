"""Exact layer-major Stage 1 sweeps with one decoder layer resident.

The forward sweep runs each decoder layer once over every sequence and keeps
only layer inputs. The reverse sweep starts at the output head, recomputes one
layer at a time from its kept input, pulls each probe cotangent back through it
and gives that layer's taps to scoring at once. The model's own forward supplies
every layer argument, so each layer call here is the call that the full model
makes. Only the hidden state may cross a layer boundary.
"""
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch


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


def layer_calls(model, ids, moved=False):
    """Layer 0's hidden input and the other arguments that the model gives each layer, from one prelude pass.
    Each layer returns its input, or with ``moved`` a value that differs from it in every element."""
    import torch
    last, inputs, calls = len(_layers(model)) - 1, [], []

    def record(i, *args, **kwargs):
        hidden, args, kwargs = _hidden(args, kwargs)
        if i == 0:
            inputs.append(hidden)
        calls.append(_arguments(args, kwargs))
        if i == last:
            raise _Stop
        # A sign flip, or one for a zero, changes every element in any dtype; hidden + 1 can round back in BF16.
        return torch.where(hidden == 0, torch.ones_like(hidden), -hidden) if moved else hidden

    try:
        _run(model, ids, record)
    except _Stop:
        return inputs[0], calls
    raise RuntimeError("the model forward never called its last decoder layer")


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

    for (args, kwargs), (moved, moved_kw) in zip(layer_calls(model, ids)[1], layer_calls(model, ids, True)[1], strict=True):
        if not (kwargs.keys() == moved_kw.keys() and same(args, moved) and all(same(kwargs[k], moved_kw[k]) for k in kwargs)):
            raise ValueError("a decoder layer receives a value that an earlier layer computes")


def tail_logits(model, ids, hidden):
    """The model's logits when its last decoder layer outputs ``hidden``."""
    return _run(model, ids, lambda i, *args, **kwargs: hidden if i == 0 else _hidden(args, kwargs)[0]).logits


def probe_draws(logits, probes, seed, row, tokens):
    """Each probe's logit cotangent in closed form, bit for bit the autograd gradient of its Fisher scalar."""
    from .kl_fisher import fisher_probe_logit_gradients
    return fisher_probe_logit_gradients(logits, seeds=range(seed, seed + probes), token_scope="all",
                                        distribution="rademacher", global_row_offset=row, token_count_override=tokens)


class _Overlap:
    """Plane reads ahead and writes behind on the IO engine while the layer computes.

    Each plane has one group of writes in flight, one slot at a time, and each slot at
    most one read ahead: one group of I/O hides behind one group of compute. A read of
    a slot first waits, on this thread, for the group that writes it.
    """

    def __init__(self, device):
        self.device, self.writes, self.reads = device, {}, {}

    def put(self, plane, slots):
        """Write one group's ``{key: tensor}`` behind this thread; only the plane's previous group is joined first."""
        from .io_engine import ENGINE
        self._settle(plane)
        for key in slots:
            self.reads.pop((id(plane), key), None)
        self.writes[id(plane)] = slots.keys(), ENGINE.submit(lambda: [plane.__setitem__(*slot) for slot in slots.items()])

    def _settle(self, plane, key=None):
        keys, write = self.writes.get(id(plane), ((), None))
        if write and (key is None or key in keys):
            del self.writes[id(plane)]
            write.result()

    def ahead(self, plane, key):
        from .io_engine import ENGINE
        self._settle(plane, key)
        self.reads[id(plane), key] = ENGINE.submit(plane.__getitem__, key)

    def get(self, plane, key):
        if read := self.reads.pop((id(plane), key), None):
            return read.result().to(self.device)
        self._settle(plane, key)
        return plane[key].to(self.device)

    def close(self):
        """Join every read and write, so none outlives the planes; the caller's error stays primary."""
        from concurrent.futures import wait
        writes = [write for _, write in self.writes.values()]
        wait([*writes, *self.reads.values()])
        self.writes.clear()
        self.reads.clear()
        return writes

    def drain(self):
        """Join every read and write, then raise the first write error."""
        for write in self.close():
            write.result()


class LayerMajor:
    """Layer inputs and probe cotangents for one exact reverse sweep.

    ``batch`` sequences run through each layer call; scoring still receives one window per sequence.
    The batch is a campaign property (the route traces must come from forwards of the same batch).

    ``place(name, shape, dtype, keys)`` returns a plane with those slots.
    ``install(layer, ahead)`` and ``release(layer)`` bracket the residency of each
    decoder layer; ``ahead`` is the layer the walk installs next, or None.
    Use it as a context manager: its exit joins all plane I/O before the planes close.
    """

    def __init__(self, model, fit, first, probes, seed, place, *, install=None, release=None, batch=1):
        self.model, self.fit, self.first, self.probes, self.seed = model, fit, first, probes, seed
        self.groups = [range(s, min(s + batch, len(fit))) for s in range(0, len(fit), batch)]
        self.layers = _layers(model)
        self.count = len(self.layers)
        self.install, self.release = install or (lambda layer, ahead: None), release or (lambda _: None)
        verify_boundary(model, fit[0])
        h0, _ = layer_calls(model, fit[0])
        rows = range(len(fit))
        self.io, self.calls, self.holds = _Overlap(fit.device), {}, None
        # The hot cotangent plane takes the fastest tier first. Each layer's last pass writes the cotangents of
        # its input over those of its output, one group at a time, so one slot per sequence serves every layer.
        self.grads = place("cotangent", (probes, *h0.shape), h0.dtype, [(0, s) for s in rows])
        # Layer 0 takes its input from the model's own embedding, which is cheaper than a plane.
        slots = sorted({self._slot(layer) for layer in range(1, self.count + 1)})
        self.hidden = place("boundary", tuple(h0.shape), h0.dtype, [(i, s) for i in slots for s in rows])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.io.close()

    def _slot(self, layer):
        # Inputs below the first scored layer roll through two slots.
        return layer - self.first + 2 if layer >= self.first else layer % 2

    def _call(self, i, layer):
        """Group ``i``'s layer 0 input, for layer 0 only, and the model's other arguments for ``layer``. One prelude
        pass per group serves every layer of both sweeps, so a layer must not write to its arguments."""
        h0 = None
        if layer == 0 or i not in self.calls:
            h0, self.calls[i] = layer_calls(self.model, self.fit[self.groups[i].start:self.groups[i].stop])
        return h0 if layer == 0 else None, self.calls[i][layer]

    def forward(self):
        """Run each layer once over every sequence. Keep inputs from the first scored layer on."""
        import torch
        # The last forward layer prefetches itself again for the reverse sweep.
        turn = self.count - 1 if self.first < self.count else None
        for layer in range(self.count):
            self.install(layer, layer + 1 if layer + 1 < self.count else turn)
            try:
                with torch.no_grad():
                    for i, group in enumerate(self.groups):
                        h0, (args, kwargs) = self._call(i, layer)
                        h = h0 if layer == 0 else self._gather(self.hidden, self._slot(layer), group)
                        if layer and i + 1 < len(self.groups):
                            for s in self.groups[i + 1]:
                                self.io.ahead(self.hidden, (self._slot(layer), s))
                        out = self.layers[layer](h, *args, **kwargs)
                        if not (isinstance(out, torch.Tensor) and out.shape == h.shape and out.dtype == h.dtype):
                            raise ValueError("a decoder layer output differs from its input boundary")
                        self.io.put(self.hidden, {(self._slot(layer + 1), s): out[b:b + 1] for b, s in enumerate(group)})
            finally:
                self.release(layer)
        self.io.drain()

    def _gather(self, plane, slot, group, dim=0):
        import torch
        parts = [self.io.get(plane, (slot, s)) for s in group]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim)

    def reverse(self):
        """The output head, then each layer from the last down to the first scored one."""
        yield self.count
        self.io.drain()
        for layer in range(self.count - 1, self.first - 1, -1):
            self.install(layer, layer - 1 if layer > self.first else None)
            try:
                yield layer
                self.io.drain()
            finally:
                self.release(layer)

    def windows(self, layer, taps, *, expected=frozenset(), propagate):
        """Yield one scoring window per sequence.

        ``taps(sequences, observe)`` observes the priced projections of ``layer`` for one group of sequences.
        With ``propagate``, the pass also writes the cotangents of the layer input over those of its output:
        it is the last pass over ``layer``.
        """
        import torch
        head = layer == self.count
        tokens = self.fit.shape[1]
        if not head and self.holds != layer + 1:
            raise RuntimeError(f"the cotangent plane holds the input cotangents of layer {self.holds}, not of layer {layer + 1}")
        if propagate:
            self.holds = layer
        for i, group in enumerate(self.groups):
            ids = self.fit[group.start:group.stop]
            h0, call = (None, None) if head else self._call(i, layer)
            h = (h0 if layer == 0 else self._gather(self.hidden, self._slot(layer), group)).detach().requires_grad_(True)
            if not head:
                incoming = self._gather(self.grads, 0, group, dim=1)
            if i + 1 < len(self.groups):
                for s in self.groups[i + 1]:
                    if layer:
                        self.io.ahead(self.hidden, (self._slot(layer), s))
                    if not head:
                        self.io.ahead(self.grads, (0, s))
            captured = []

            def observe(names, x, weights, out, rows=None, tokens=None):
                captured.append((out.requires_grad_(True), names, x, weights, rows, tokens))

            with taps(group, observe):
                out = tail_logits(self.model, ids, h) if head else self.layers[layer](h, *call[0], **call[1])
            names = [name for _, group_names, *_ in captured for name in group_names]
            if not (len(names) == len(set(names)) and expected <= set(names)):
                raise ValueError("incomplete or repeated taps")
            # The head draws one logit cotangent per sequence at a time, never all probes at once.
            draws = ([probe_draws(out[b:b + 1], self.probes, self.seed, s, self.fit.numel()) for b, s in enumerate(group)]
                     if head else None)
            outputs = list(dict.fromkeys(o for o, *_ in captured))
            pulled, below = [], []
            for p in range(self.probes):
                # Each sequence's closed-form logit cotangent, stacked on the batch dimension.
                cotangent = (torch.cat([next(d) for d in draws]) if len(draws) > 1 else next(draws[0])) if head else incoming[p]
                *grads, g = torch.autograd.grad(out, [*outputs, h], cotangent, retain_graph=p + 1 < self.probes,
                                                allow_unused=True)
                del cotangent
                if g is None or any(t is None for t in grads):
                    raise ValueError(f"priced projection has no gradient: {names[:3]}")
                pulled.append(dict(zip(outputs, grads)))
                below.append(g)
            below = torch.stack(below)
            cotangents = {o: torch.stack([probe[o] for probe in pulled]) for o in outputs}
            if propagate:
                # After the copies above: a pulled gradient can be the device slot that this write replaces.
                self.io.put(self.grads, {(0, s): below[:, b:b + 1] for b, s in enumerate(group)})
            # Release this group's graph before scoring its windows.
            windows = self._split(captured, cotangents, len(group), tokens, expected)
            del captured, outputs, pulled, below, grads, g, out, h0, h, call, draws, cotangents
            incoming = None
            for window in windows:
                yield window
                del window
            del windows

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
                flat = x.dim() == 2 and x.shape[0] == batch * tokens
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
