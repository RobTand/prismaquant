"""Per-sequence Stage 1 B2 rows and their exact frontier replays.

``measure_b2(..., sequence_rows=B2Rows(S, P))`` keeps, per (unit, format) and from the same draw as ``b2``:

- ``b2_seq[n] = sum_p z[n, p]^2 / (2P)``, the R9 population basis. Its ``ordered_sum`` equals ``b2`` bit for bit.
- the signed probe projections ``z[n, p] = <g, x dW^T>``, so a replay keeps the cross-unit terms (H4);
- ``V[n, p, o] = sum_t g[t, o] (W_hat x)[t, o]``, the derivative of ``z`` in the output scales. The B2 gradient
  ``(1/P) sum z V`` is accumulated online and the B2 of the fold ``diag(1 + alpha) W_hat`` is ``z + V alpha``.

``V`` costs one more GEMM per format, so the rows are opt-in. A weight-only contract is required: an activation term
has no output-scale derivative of this form.
"""
from .pact_campaign_io import require


def ordered_sum(values):
    """Left-to-right FP64 sum: the order of the ``measure_b2`` total. Python 3.12 ``sum`` compensates floats."""
    total = 0.0
    for value in values:
        total += value
    return total


class B2Rows:
    """Signed rows of one draw. ``measure_b2`` binds the device of the draw, then visits every global window once.

    A key that a window never visits (an inactive expert, a trace-unrouted owner) has explicit zero rows on that
    device. Scale rows ``V`` exist only for weight-only, ungrouped owners, where the output-scale fold is defined;
    every other key keeps its signed ``z`` and per-sequence B2."""

    def __init__(self, sequences, probes, *, folds=None, keep_v=False):
        require(type(sequences) is int and sequences > 0 and type(probes) is int and probes > 0, "invalid B2 row shape")
        self.sequences, self.probes, self.folds, self.keep_v = sequences, probes, dict(folds or {}), keep_v
        self._z, self._v, self._fold, self._grad, self.device, self.zero_keys = {}, {}, {}, {}, None, set()

    def bind(self, device):
        self.device = device

    def add(self, key, sequence, z, v=None):
        """Record one visit. A unit visits each sequence at most once, so its signed row is complete."""
        z = z.double().reshape(self.probes)  # One probe keeps its probe axis.
        rows = self._z.setdefault(key, {})
        require(0 <= sequence < self.sequences and sequence not in rows, f"{key}: sequence {sequence} visits twice")
        rows[sequence] = z
        if v is None:
            require(key not in self.folds and key not in self._grad, f"{key}: scale rows on some visits only")
            return
        v = v.double().reshape(self.probes, -1)
        require(key not in self._z or len(rows) == 1 or key in self._grad, f"{key}: scale rows on some visits only")
        grad = (z[:, None] * v).sum(0) / self.probes
        self._grad[key] = self._grad[key] + grad if key in self._grad else grad
        if key in self.folds:
            self._fold.setdefault(key, {})[sequence] = z + v @ self.folds[key].to(v)
        if self.keep_v:
            self._v.setdefault(key, {})[sequence] = v

    def mark_zero(self, key):
        """A verified absence: every window of ``key`` received an exact zero cotangent."""
        self.zero_keys.add(key)

    def result(self):
        """``{key: {"b2_seq", "z", ["b2_grad_out"], ["b2_fold", "b2_fold_seq"], ["v"]}}`` in FP64 on the draw device."""
        import torch

        out = {}
        for key in sorted(set(self._z) | self.zero_keys, key=repr):
            rows = self._z.get(key, {})
            device = next(iter(rows.values())).device if rows else self.device
            zero = torch.zeros(self.probes, dtype=torch.float64, device=device)
            z = torch.stack([rows.get(n, zero) for n in range(self.sequences)])
            # The same expression and order as the measure_b2 total, so the sum is bit-identical.
            seq = torch.tensor([(rows[n].square().sum() / (2 * self.probes)).item() if n in rows else 0.0
                                for n in range(self.sequences)], dtype=torch.float64, device=device)
            row = dict(b2_seq=seq, z=z)
            if key in self._grad:
                row["b2_grad_out"] = self._grad[key]
            if key in self._fold:
                folded = torch.stack([self._fold[key].get(n, zero) for n in range(self.sequences)])
                row["b2_fold_seq"] = folded.square().sum(1) / (2 * self.probes)
                row["b2_fold"] = ordered_sum(row["b2_fold_seq"].tolist())
            if self.keep_v and key in self._v:
                width = next(iter(self._v[key].values())).shape
                row["v"] = torch.stack([self._v[key].get(n, torch.zeros(width, dtype=torch.float64, device=device))
                                        for n in range(self.sequences)])
            out[key] = row
        return out

    def retained_bytes(self, outputs):
        """Device bytes the rows of one key hold: z, the sequence vector, the gradient, and V when kept."""
        return 8 * (self.sequences * self.probes + self.sequences + outputs
                    + (self.sequences * self.probes * outputs if self.keep_v else 0))


def scale_rows(g, x, rendered, probes, budget):
    """``V[p, o] = sum_t g[p, t, o] (W_hat x)[t, o]`` tiled over output rows within ``budget`` FP32 elements."""
    import torch

    rows = x.reshape(-1, x.shape[-1]).float()
    grad = g.reshape(probes, -1, rendered.shape[0])
    step = max(1, budget // max(1, rows.shape[0] * (probes + 1)))
    parts = []
    for start in range(0, rendered.shape[0], step):
        tile = slice(start, start + step)
        y = rows @ rendered[tile].float().T
        parts.append((grad[..., tile].float() * y).sum(1))
    return torch.cat(parts, 1)


def sequence_tails(b2_seq, assignment, counts):
    """Predicted per-sequence mean KL of an assignment on the R9 basis: one value per sequence, never per token.

    ``kl_hat[n] = (T_total / T_n) * sum_u b2_seq[u, A_u][n]`` over sequences with scoped targets. A sequence with no
    target must carry zero cost."""
    import torch

    counts = torch.as_tensor(counts)
    total = sum(b2_seq[unit, fmt] for unit, fmt in assignment.items())
    require(counts.shape == total.shape and not counts.is_floating_point() and (counts >= 0).all() and counts.any()
            and not total[counts == 0].any(), "invalid sequence targets or costs")
    live = counts > 0
    kl = total[live] * counts.sum() / counts[live]
    return dict(kl_hat=kl, kl_p95_pred=float(torch.quantile(kl, 0.95)), kl_max_pred=float(kl.max()))


def joint_b2(z, assignment, probes):
    """``(1/(2P)) sum_{n,p} (sum_u z[u, A_u][n, p])^2``: B2 with the second-order cross-unit terms (H4).

    Summed per sequence in sequence order, so one unit gives its ``b2`` exactly."""
    signed = sum(z[unit, fmt] for unit, fmt in assignment.items())
    return ordered_sum((row.square().sum() / (2 * probes)).item() for row in signed)
