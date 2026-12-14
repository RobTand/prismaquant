"""Capture output-channel Fisher weights for a PACT fit population."""
from contextlib import nullcontext

import torch


HEAD_CHUNK = 256
HEAD_PLANE_BYTES = 32 << 20


def _token_chunks(vocab):
    return min(HEAD_CHUNK, max(1, HEAD_PLANE_BYTES // (4 * vocab)))


class OutputFisher:
    def __init__(self):
        self.sums = {}
        self.tokens = 0
        self.routed_counts = {}
        self.provenance = dict(normalization="per_token", route_weight_included=True,
                               unrouted_fallback_units=[], zero_grad_fallback_units=[], floored_zero_rows={})
        self.generator = torch.Generator(device="cpu").manual_seed(1)

    def tap(self, names, output, rows=None, *, groups=None):
        def accumulate(grad):
            if rows is not None:
                grad = grad[rows[0]:rows[1]]
            if groups is not None:
                if grad.size(-2) != groups:
                    raise ValueError(f"grouped Fisher output differs for {names}")
                grad = grad.flatten(-2)
            vector = grad.detach().reshape(-1, grad.shape[-1]).float().square().sum(0)
            for name, part in zip(names, vector.chunk(len(names)), strict=True):
                if name in self.sums:
                    self.sums[name].add_(part)
                else:
                    self.sums[name] = part.clone()
        output.requires_grad_(True).register_hook(accumulate)

    def _draw(self, rows):
        p = rows.float().softmax(-1)
        labels = torch.multinomial(p.cpu(), 1, generator=self.generator).to(p.device)
        p.scatter_add_(1, labels, p.new_full(labels.shape, -1))
        self.tokens += len(labels)
        return p

    @torch.no_grad()
    def cotangent(self, logits, out=None):
        """Sample complete rows in order. Only one probability chunk crosses to the CPU."""
        rows = logits.flatten(0, -2)
        step = _token_chunks(rows.shape[-1])
        if out is None:
            if len(rows) <= step:
                return self._draw(rows).view_as(logits)
            out = rows.new_empty(rows.shape, dtype=torch.float32)
        for chunk, dest in zip(rows.split(step), out.split(step), strict=True):
            dest.copy_(self._draw(chunk))
        return out.view_as(logits)

    def pull_head(self, hidden, head, *, reserve=None):
        """Give a standalone pull the same cast lifetime as a one-group sweep."""
        cache = getattr(head, "fp32_weight_cache", None)
        with cache(reserve=reserve) if cache else nullcontext():
            return self.pull_head_chunks(hidden, head)

    def pull_head_chunks(self, hidden, head):
        """Pull one token chunk through the native head. Its hook sees the native output dtype."""
        step = _token_chunks(head.out_features)
        gradient = torch.empty_like(hidden)
        for row in range(len(hidden)):
            for start in range(0, hidden.shape[1], step):
                cols = slice(start, start + step)
                h = hidden[row:row + 1, cols].detach().requires_grad_(True)
                with torch.enable_grad():
                    logits = head(h)
                grad, = torch.autograd.grad(logits, h, self.cotangent(logits))
                gradient[row:row + 1, cols] = grad
                del logits, grad
        return gradient

    def backward(self, logits, sequences):
        """Small models without decoder boundaries use their native post-head operations."""
        rows = logits.reshape(sequences, -1, logits.shape[-1])
        gradient = torch.empty_like(rows)
        for row, dest in zip(rows, gradient, strict=True):
            self.cotangent(row, dest)
        logits.backward(gradient.reshape_as(logits))

    def record_routes(self, groups, ids, experts):
        counts = torch.bincount(ids.reshape(-1).long(), minlength=experts).tolist()
        for units in groups.values():
            for expert, names in units.items():
                for name in names:
                    self.routed_counts[name] = self.routed_counts.get(name, 0) + counts[expert]

    def finish(self, keys, shapes, tokens):
        silent = {n for n, count in self.routed_counts.items() if count == 0}
        missing = keys.keys() - self.sums.keys() - silent
        if self.tokens != tokens or missing or self.sums.keys() - keys.keys():
            raise ValueError(f"incomplete hout_diag capture: {self.tokens}/{tokens} tokens, missing units {sorted(missing)[:3]}")
        result = {}
        for name, key in sorted(keys.items()):
            if name in silent:
                if name in self.sums and self.sums.pop(name).count_nonzero():
                    raise ValueError(f"{key}: nonzero cotangent for unrouted expert")
                vector = torch.ones(shapes[key][0], dtype=torch.float32)
                self.provenance["unrouted_fallback_units"].append(key)
            else:
                vector = self.sums.pop(name).div_(tokens).cpu()
                if not vector.isfinite().all() or (vector < 0).any():
                    raise ValueError(f"{key}: invalid squared gradient")
                zero = vector == 0
                if zero.all():
                    vector.fill_(1)
                    self.provenance["zero_grad_fallback_units"].append(key)
                elif zero.any():
                    floor = min(float(vector[~zero].min()), 1e-12 * float(vector.max()))
                    if floor < 2**-149:  # Keep a strictly positive floor below the float32 range.
                        vector = vector.double()
                    vector[zero] = floor
                    self.provenance["floored_zero_rows"][key] = int(zero.sum())
            result[key] = vector
        validate_diags(result, shapes)
        return result


def validate_diags(diags, shapes):
    if diags.keys() != shapes.keys():
        raise ValueError("hout_diags differ from the Hessian unit roster")
    for name, vector in diags.items():
        if (vector.dtype not in (torch.float32, torch.float64) or vector.shape != (shapes[name][0],)
                or not (vector.isfinite() & (vector > 0)).all()):
            raise ValueError(f"{name}: hout_diag must have one finite, strictly positive weight per output row")
