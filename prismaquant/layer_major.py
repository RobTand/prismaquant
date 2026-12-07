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
    """Run the model's own forward with each decoder layer's forward replaced."""
    with ExitStack() as stack:
        for i, layer in enumerate(_layers(model)):
            stack.enter_context(patch.object(layer, "forward", partial(replace, i)))
        return model(input_ids=ids.unsqueeze(0), use_cache=False)


def layer_call(model, ids, layer):
    """Layer 0's hidden input and the other arguments that the model gives ``layer``."""
    found = []

    def record(i, *args, **kwargs):
        hidden, args, kwargs = _hidden(args, kwargs)
        if i == 0:
            found.append(hidden)
        if i < layer:
            return hidden
        found.append(_arguments(args, kwargs))
        raise _Stop

    try:
        _run(model, ids, record)
    except _Stop:
        return found
    raise RuntimeError(f"the model forward never called decoder layer {layer}")


def verify_boundary(model, ids):
    """Refuse a model whose decoder layers receive anything that an earlier layer computes.

    Two recorder passes differ only in what each layer returns. Every argument
    besides the hidden input must be bitwise the same in both, so it comes from
    the model's prelude and not from a layer output (no skip or side state).
    """
    import torch
    last = len(_layers(model)) - 1

    def record(moved):
        calls = []

        def replace(i, *args, **kwargs):
            hidden, args, kwargs = _hidden(args, kwargs)
            calls.append(_arguments(args, kwargs))
            if i == last:
                raise _Stop
            # A sign flip, or one for a zero, changes every element in any dtype; hidden + 1 can round back in BF16.
            return torch.where(hidden == 0, torch.ones_like(hidden), -hidden) if moved else hidden
        try:
            _run(model, ids, replace)
        except _Stop:
            return calls
        raise RuntimeError("the model forward never called its last decoder layer")

    def same(a, b):
        if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
            return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
        if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
            return type(a) is type(b) and len(a) == len(b) and all(map(same, a, b))
        return a == b

    for (args, kwargs), (moved, moved_kw) in zip(record(False), record(True), strict=True):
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

    Each plane has one write in flight and each slot at most one read ahead: one
    sequence of I/O hides behind one sequence of compute. A read of a slot first
    waits, on this thread, for that slot's write.
    """

    def __init__(self, device):
        self.device, self.writes, self.reads = device, {}, {}

    def _pending(self):
        return [*(write for _, write in self.writes.values()), *self.reads.values()]

    def put(self, plane, key, tensor):
        from .io_engine import ENGINE
        self.reads.pop((id(plane), key), None)
        if last := self.writes.pop(id(plane), None):
            last[1].result()
        self.writes[id(plane)] = key, ENGINE.submit(plane.__setitem__, key, tensor)

    def _settle(self, plane, key):
        if self.writes.get(id(plane), (None,))[0] == key:
            self.writes.pop(id(plane))[1].result()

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
        wait(self._pending())
        self.writes.clear()
        self.reads.clear()
        return writes

    def drain(self):
        """Join every read and write, then raise the first write error."""
        for write in self.close():
            write.result()


class LayerMajor:
    """Layer inputs and probe cotangents for one exact reverse sweep.

    ``place(name, shape, dtype, keys)`` returns a plane with those slots.
    ``install(layer, ahead)`` and ``release(layer)`` bracket the residency of each
    decoder layer; ``ahead`` is the layer the walk installs next, or None.
    Use it as a context manager: its exit joins all plane I/O before the planes close.
    """

    def __init__(self, model, fit, first, probes, seed, place, *, install=None, release=None):
        self.model, self.fit, self.first, self.probes, self.seed = model, fit, first, probes, seed
        self.layers = _layers(model)
        self.count = len(self.layers)
        self.install, self.release = install or (lambda layer, ahead: None), release or (lambda _: None)
        verify_boundary(model, fit[0])
        h0, _ = layer_call(model, fit[0], 0)
        rows = range(len(fit))
        self.io = _Overlap(fit.device)
        # The hot cotangent planes take the fastest tier first.
        self.grads = place("cotangent", (probes, *h0.shape), h0.dtype, [(p, s) for p in (0, 1) for s in rows])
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

    def forward(self):
        """Run each layer once over every sequence. Keep inputs from the first scored layer on."""
        import torch
        # The last forward layer prefetches itself again for the reverse sweep.
        turn = self.count - 1 if self.first < self.count else None
        for layer in range(self.count):
            self.install(layer, layer + 1 if layer + 1 < self.count else turn)
            try:
                with torch.no_grad():
                    for s, ids in enumerate(self.fit):
                        h0, (args, kwargs) = layer_call(self.model, ids, layer)
                        h = h0 if layer == 0 else self.io.get(self.hidden, (self._slot(layer), s))
                        if layer and s + 1 < len(self.fit):
                            self.io.ahead(self.hidden, (self._slot(layer), s + 1))
                        out = self.layers[layer](h, *args, **kwargs)
                        if not (isinstance(out, torch.Tensor) and out.shape == h.shape and out.dtype == h.dtype):
                            raise ValueError("a decoder layer output differs from its input boundary")
                        self.io.put(self.hidden, (self._slot(layer + 1), s), out)
            finally:
                self.release(layer)
        self.io.drain()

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

        ``taps(sequence, observe)`` observes the priced projections of ``layer``.
        With ``propagate``, the pass also writes the cotangents of the layer input.
        """
        import torch
        head = layer == self.count
        for s, ids in enumerate(self.fit):
            h0, call = (None, None) if head else layer_call(self.model, ids, layer)
            h = (h0 if layer == 0 else self.io.get(self.hidden, (self._slot(layer), s))).detach().requires_grad_(True)
            if not head:
                incoming = self.io.get(self.grads, ((layer + 1) % 2, s))
            if s + 1 < len(self.fit):
                if layer:
                    self.io.ahead(self.hidden, (self._slot(layer), s + 1))
                if not head:
                    self.io.ahead(self.grads, ((layer + 1) % 2, s + 1))
            captured = []

            def observe(names, x, weights, out):
                captured.append((out.requires_grad_(True), names, x, weights))

            with taps(s, observe):
                out = tail_logits(self.model, ids, h) if head else self.layers[layer](h, *call[0], **call[1])
            names = [name for _, group, _, _ in captured for name in group]
            if not (len(names) == len(set(names)) and expected <= set(names)):
                raise ValueError("incomplete or repeated taps")
            # The head draws one logit cotangent at a time, never all probes at once.
            draws = probe_draws(out, self.probes, self.seed, s, self.fit.numel()) if head else None
            outputs = [o for o, *_ in captured]
            pulled, below = [], []
            for p in range(self.probes):
                cotangent = next(draws) if head else incoming[p]
                *grads, g = torch.autograd.grad(out, [*outputs, h], cotangent, retain_graph=p + 1 < self.probes,
                                                allow_unused=True)
                del cotangent
                if g is None or any(t is None for t in grads):
                    raise ValueError(f"priced projection has no gradient: {names[:3]}")
                pulled.append(grads)
                below.append(g)
            if propagate:
                self.io.put(self.grads, (layer % 2, s), torch.stack(below))
            inputs = {x: x.detach() for _, _, x, _ in captured}
            window = [(group_names, inputs[x], weights,
                       torch.stack([probe[k] for probe in pulled]).reshape(self.probes, -1, o.shape[-1]))
                      for k, (o, group_names, x, weights) in enumerate(captured)]
            # Release this sequence's graph and cotangents before the next forward.
            del captured, outputs, pulled, below, grads, g, out, inputs, h0, h, call, draws
            incoming = None
            yield window
            del window  # the consumer's drop then frees it before the next forward
