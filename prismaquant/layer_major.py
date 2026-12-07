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

from .pact_campaign_io import require


class _Stop(Exception):
    pass


def _layers(model):
    from .layer_streaming import _get_layer_list
    return _get_layer_list(model)[1]


def _stateless(values):
    import torch
    return all(_stateless(v) if isinstance(v, (tuple, list)) else
               v is None or isinstance(v, (bool, int, float, str, torch.Tensor)) for v in values)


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
        require(_stateless((*args, *kwargs.values())), "a decoder layer receives state besides its hidden input")
        found.append((args, kwargs))
        raise _Stop

    try:
        _run(model, ids, record)
    except _Stop:
        return found
    raise RuntimeError(f"the model forward never called decoder layer {layer}")


def tail_logits(model, ids, hidden):
    """The model's logits when its last decoder layer outputs ``hidden``."""
    return _run(model, ids, lambda i, *args, **kwargs: hidden if i == 0 else _hidden(args, kwargs)[0]).logits


def probe_draws(logits, probes, seed, row, tokens):
    from .kl_fisher import fisher_probe_scalars
    return fisher_probe_scalars(logits, seeds=range(seed, seed + probes), token_scope="all",
                                distribution="rademacher", global_row_offset=row, token_count_override=tokens)


class LayerMajor:
    """Layer inputs and probe cotangents for one exact reverse sweep.

    ``place(name, shape, dtype, keys)`` returns a plane with those slots.
    ``install`` and ``release`` bracket the residency of each decoder layer.
    """

    def __init__(self, model, fit, first, probes, seed, place, *, install=None, release=None):
        self.model, self.fit, self.first, self.probes, self.seed = model, fit, first, probes, seed
        self.layers = _layers(model)
        self.count = len(self.layers)
        self.install, self.release = install or (lambda _: None), release or (lambda _: None)
        h0, _ = layer_call(model, fit[0], 0)
        rows = range(len(fit))
        # The hot cotangent planes take the fastest tier first.
        self.grads = place("cotangent", (probes, *h0.shape), h0.dtype, [(p, s) for p in (0, 1) for s in rows])
        slots = sorted({self._slot(layer) for layer in range(self.count + 1)})
        self.hidden = place("boundary", tuple(h0.shape), h0.dtype, [(i, s) for i in slots for s in rows])

    def _slot(self, layer):
        # Inputs below the first scored layer roll through two slots.
        return layer - self.first + 2 if layer >= self.first else layer % 2

    def _read(self, plane, key):
        return plane[key].to(self.fit.device)

    def forward(self):
        """Run each layer once over every sequence. Keep inputs from the first scored layer on."""
        import torch
        for layer in range(self.count):
            self.install(layer)
            try:
                with torch.no_grad():
                    for s, ids in enumerate(self.fit):
                        h0, (args, kwargs) = layer_call(self.model, ids, layer)
                        if layer == 0 and self.first == 0:
                            self.hidden[self._slot(0), s] = h0
                        h = h0 if layer == 0 else self._read(self.hidden, (self._slot(layer), s))
                        out = self.layers[layer](h, *args, **kwargs)
                        require(isinstance(out, torch.Tensor) and out.shape == h.shape and out.dtype == h.dtype,
                                "a decoder layer output differs from its input boundary")
                        self.hidden[self._slot(layer + 1), s] = out
            finally:
                self.release(layer)

    def reverse(self):
        """The output head, then each layer from the last down to the first scored one."""
        yield self.count
        for layer in range(self.count - 1, self.first - 1, -1):
            self.install(layer)
            try:
                yield layer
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
            h = self._read(self.hidden, (self._slot(layer), s)).detach().requires_grad_(True)
            call = None if head else layer_call(self.model, ids, layer)[1]
            captured = []

            def observe(names, x, weights, out):
                captured.append((out.requires_grad_(True), names, x, weights))

            with taps(s, observe):
                out = tail_logits(self.model, ids, h) if head else self.layers[layer](h, *call[0], **call[1])
            names = [name for _, group, _, _ in captured for name in group]
            require(len(names) == len(set(names)) and expected <= set(names), "incomplete or repeated taps")
            incoming = ([torch.autograd.grad(d, out, retain_graph=True)[0]
                         for d in probe_draws(out, self.probes, self.seed, s, self.fit.numel())] if head
                        else self._read(self.grads, ((layer + 1) % 2, s)))
            outputs = [o for o, *_ in captured]
            pulled, below = [], []
            for p in range(self.probes):
                *grads, g = torch.autograd.grad(out, [*outputs, h], incoming[p], retain_graph=p + 1 < self.probes,
                                                allow_unused=True)
                require(g is not None and all(t is not None for t in grads), f"priced projection has no gradient: {names[:3]}")
                pulled.append(grads)
                below.append(g)
            if propagate:
                self.grads[layer % 2, s] = torch.stack(below)
            inputs = {x: x.detach() for _, _, x, _ in captured}
            window = [(group_names, inputs[x], weights,
                       torch.stack([probe[k] for probe in pulled]).reshape(self.probes, -1, o.shape[-1]))
                      for k, (o, group_names, x, weights) in enumerate(captured)]
            # Release this sequence's graph and cotangents before the next forward.
            del captured, outputs, pulled, below, grads, g, incoming, out, inputs
            yield window
