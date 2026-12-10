"""Capture output-channel Fisher weights for a PACT fit population."""
import torch


class OutputFisher:
    def __init__(self):
        self.sums = {}
        self.tokens = 0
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

    def finish(self, keys, shapes, tokens):
        if self.tokens != tokens or self.sums.keys() != keys.keys():
            raise ValueError(f"incomplete hout_diag capture: {self.tokens}/{tokens} tokens, "
                             f"missing units {sorted(keys.keys() - self.sums.keys())[:3]}")
        result = {key: self.sums.pop(name).div_(tokens).cpu() for name, key in keys.items()}
        validate_diags(result, shapes)
        return result


def validate_diags(diags, shapes):
    if diags.keys() != shapes.keys():
        raise ValueError("hout_diags differ from the Hessian unit roster")
    for name, vector in diags.items():
        if (vector.dtype not in (torch.float32, torch.float64) or vector.shape != (shapes[name][0],)
                or not (vector.isfinite() & (vector > 0)).all()):
            raise ValueError(f"{name}: hout_diag must have one finite, strictly positive weight per output row")
