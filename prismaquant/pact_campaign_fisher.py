"""Capture output-channel Fisher weights for a PACT fit population."""
import torch


class OutputFisher:
    def __init__(self):
        self.sums = {}
        self.tokens = 0
        self.routed_counts = {}
        self.provenance = dict(unrouted_fallback_units=[], zero_grad_fallback_units=[], floored_zero_rows={})
        self.generator = torch.Generator(device="cpu").manual_seed(1)

    def tap(self, names, output, rows=None):
        def accumulate(grad):
            if rows is not None:
                grad = grad[rows[0]:rows[1]]
            vector = grad.detach().reshape(-1, grad.shape[-1]).float().square().sum(0)
            for name, part in zip(names, vector.chunk(len(names)), strict=True):
                if name in self.sums:
                    self.sums[name].add_(part)
                else:
                    self.sums[name] = part.clone()
        output.requires_grad_(True).register_hook(accumulate)

    def backward(self, logits, sequences):
        """Take one sampled-label cross-entropy pullback through all taps of this forward."""
        logits = logits.float().reshape(sequences, -1, logits.shape[-1])
        labels = torch.cat([torch.multinomial(row.detach().softmax(-1).cpu(), 1, generator=self.generator)
                            for row in logits]).flatten().to(logits.device)
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels, reduction="sum").backward()
        self.tokens += labels.numel()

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
