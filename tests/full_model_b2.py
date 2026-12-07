"""The full-model Stage 1 B2 windows: the reference that layer-major Stage 1 must equal bit for bit.

One forward and one backward per probe over the whole teacher for each sequence. No production path
runs this; tests compare the layer-major windows and B2 against it.
"""
import torch

from prismaquant.layer_major import probe_draws
from prismaquant.pact_campaign_probe import measure_b2, projection_taps


def full_model_windows(model, fit_ids, dense, packed, probes, seed):
    captured = []

    def observe(names, x, weights, out):
        captured.append((out.requires_grad_(True), names, x, weights))

    stacks = [(module, groups, lambda lookup=lookup: lookup(sequence)) for module, groups, lookup in packed]
    with projection_taps(dense, stacks, observe):
        for sequence, ids in enumerate(fit_ids):
            logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits
            names = [name for _, group, _, _ in captured for name in group]
            if len(names) != len(set(names)) or not dense.keys() <= set(names):
                raise ValueError("incomplete or repeated dense taps")
            outputs = [out for out, *_ in captured]
            gradients = [[] for _ in outputs]
            for i, cotangent in enumerate(probe_draws(logits, probes, seed, sequence, fit_ids.numel()) if captured else ()):
                if not logits.requires_grad:
                    raise ValueError(f"priced owners have no gradient: {names[:3]}")
                grads = torch.autograd.grad(logits, outputs, cotangent, retain_graph=i + 1 < probes, allow_unused=True)
                if any(g is None for g in grads):
                    raise ValueError(f"priced projection has no gradient: {names[:3]}")
                for group, g in zip(gradients, grads, strict=True):
                    group.append(g.detach())
            inputs = {x: x.detach() for _, _, x, _ in captured}
            window = [(group_names, inputs[x], weights, torch.stack(group).reshape(probes, -1, out.shape[-1]))
                      for (out, group_names, x, weights), group in zip(captured, gradients, strict=True)]
            captured.clear()
            yield window


def measure_full_model(model, fit_ids, dense, packed, routes, renders, formats, maxima, probes, seed,
                       unrouted=frozenset(), *, structures=None):
    """``measure_b2`` over the full-model windows; ``packed`` is ``(module, groups)`` with ``routes`` or triples."""
    if packed and not isinstance(packed[0], tuple):
        packed = [(*packed, routes)]
    return measure_b2(fit_ids, dense, renders, formats, maxima, probes, unrouted, structures=structures,
                      windows=full_model_windows(model, fit_ids, dense, packed or (), probes, seed))
