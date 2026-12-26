"""Stream routed FP64 Gram means and deliver one symmetric FP32 matrix per expert.

The accumulator budget covers the shared matrix, expert matrices and finalization.
The receipt accounts for batch copies separately. The caller owns input and output buffers.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import math

import torch

from .digests import IncrementalSha256
from .tensor_digests import tensor_payload_buffer

DEFAULT_EPS = 0.01
ACCUMULATOR_BYTES = 8   # float64
OUTPUT_BYTES = 4        # float32


@dataclass(frozen=True)
class LayerReceipt:
    """What one layer's stream did.  Counts are exact.  The byte figures are this
    module's tensors. They exclude internal BLAS workspace."""

    tokens: int
    calibration_sha256: str
    experts: int
    chunk: int                         #: experts accumulated per pass
    passes: int
    routed_mass: tuple[float, ...]     #: sum_t p_te per expert
    routed_tokens: tuple[int, ...]     #: tokens with p_te > 0 per expert
    zero_mass_experts: tuple[int, ...]  #: experts that collapsed to H_shared
    peak_bytes: int                    #: peak accumulator + finalize bytes (<= budget_bytes)
    peak_batch_bytes: int              #: peak per-batch float64 copies (set by the batch size)


class _Ledger:
    """Live and peak bytes of the float64/float32 tensors this module allocates,
    in two books: accumulators and finalize (what ``budget_bytes`` bounds) and
    per-batch copies (what the caller's batch size sets)."""

    def __init__(self):
        self.live = self.peak = self.batch_live = self.batch_peak = 0

    def hold(self, nbytes, *, batch=False):
        if batch:
            self.batch_live += nbytes
            self.batch_peak = max(self.batch_peak, self.batch_live)
        else:
            self.live += nbytes
            self.peak = max(self.peak, self.live)

    def release(self, nbytes, *, batch=False):
        if batch:
            self.batch_live -= nbytes
        else:
            self.live -= nbytes


def _mhs_require_batch(x, r, width, experts):
    """Refuse a malformed ``(inputs, routing_weights)`` batch, naming the field.

    One rule for every consumer of a layer's tokens (this stream and the A/B
    gate's held-out scoring).  The dtype is checked before any cast, because a
    cast to float64 drops a complex tensor's imaginary part and turns bool and
    integer inputs into numbers nobody captured.
    """
    for field, tensor in (("inputs", x), ("routing_weights", r)):
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{field}: expected a tensor, got {type(tensor).__name__}")
        if not tensor.dtype.is_floating_point:
            raise ValueError(f"{field}: dtype must be a real floating type, got {tensor.dtype}")
    if x.ndim != 2 or x.shape[1] != width:
        raise ValueError(f"inputs: expected [n, {width}], got {tuple(x.shape)}")
    if r.shape != (x.shape[0], experts):
        raise ValueError(f"routing_weights: expected [{x.shape[0]}, {experts}] to match "
                           f"inputs and experts, got {tuple(r.shape)}")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("inputs: calibration inputs hold NaN or Inf")
    if not bool(torch.isfinite(r).all()) or bool((r < 0).any()):
        raise ValueError("routing_weights: routing weights must be finite and non-negative")


class _Replay:
    """Bind each pass to the same ordered input and routing batches."""

    def __init__(self, source, width, experts):
        self.source, self.width, self.experts = source, width, experts
        self.digest = None

    def __call__(self):
        digest = IncrementalSha256()
        for x, r in self.source():
            _mhs_require_batch(x, r, self.width, self.experts)
            for t in (x, r):
                digest.update(f"{t.dtype} {tuple(t.shape)}\n".encode())
                # A singleton last column can be contiguous with any stride.
                data = t.detach().resolve_neg().cpu().contiguous().unsqueeze(-1)
                digest.update(tensor_payload_buffer(data))
                del data
            yield x, r
        current = digest.hexdigest()
        if self.digest is not None and current != self.digest:
            raise ValueError("batches are not replayable: inputs or routing_weights changed")
        self.digest = current


@dataclass(frozen=True)
class _Plan:
    mode: str
    chunk: int
    cells: int  # Gram entries per expert per pass, including both orientations
    peak_bytes: int


def _mhs_plan_layer(width, experts, budget_bytes):
    for name, value in (("width", width), ("experts", experts)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    area = width * width
    square, output = ACCUMULATOR_BYTES * area, OUTPUT_BYTES * area
    fixed = 3 * square + output
    if budget_bytes is None:
        budget_bytes = fixed + experts * square
    if type(budget_bytes) is not int:
        raise ValueError(f"budget_bytes must be a positive integer, got {budget_bytes!r}")
    chunk = min(experts, (budget_bytes - fixed) // square)
    if chunk >= 1:
        return _Plan("chunk", chunk, area, fixed + chunk * square)
    # A diagonal scalar needs one cell. An off-diagonal pair needs two.
    pair = min(area, 2)
    minimum = output + 2 * pair * ACCUMULATOR_BYTES
    if budget_bytes < minimum:
        raise ValueError(f"budget_bytes {budget_bytes} at width {width} needs at least {minimum} bytes")
    cells = min(area, (budget_bytes - output) // (2 * ACCUMULATOR_BYTES))
    mode = "resident" if cells == area else "both"
    return _Plan(mode, 1, cells, output + 2 * cells * ACCUMULATOR_BYTES)


def _mhs_tiles(width, capacity):
    """Pack a square and its transposed pairs into passes. Split only at a pass boundary."""
    full = slice(0, width)
    pending = [(full, full)]
    group, free = [], capacity
    while pending:
        r, c = pending.pop()
        h, w = r.stop - r.start, c.stop - c.start
        size = h * w * (1 if r == c else 2)
        if size <= free:
            group.append((r, c))
            free -= size
        elif free < 2:
            yield group
            group, free = [], capacity
            pending.append((r, c))
        elif r == c:
            # Keep odd remainders last. Only a 2x2 split emits two adjacent singletons.
            half = h // 2
            mid = r.start + half + (half % 2 if h > 2 else 0)
            a, b = slice(r.start, mid), slice(mid, r.stop)
            pending.extend(((b, b), (a, a), (a, b)))
        else:
            if h > w:
                r, c, h, w = c, r, w, h
            mid = c.start + (free // (2 * h) or w // 2)
            pending.extend(((r, slice(mid, c.stop)), (r, slice(c.start, mid))))
    yield group


def _mhs_blocks(group, buffer):
    """Map each direction to disjoint contiguous storage in the pass buffer."""
    offset = 0
    for r, c in group:
        h, w = r.stop - r.start, c.stop - c.start
        n = h * w
        forward = buffer[offset:offset + n].view(h, w)
        offset += n
        reverse = forward
        if r != c:
            reverse = buffer[offset:offset + n].view(w, h)
            offset += n
        yield r, c, forward, reverse


def _mhs_gram(group, buffer, left, right, ledger):
    if buffer.ndim == 2:
        # Untiled callers round each batch product before the addition.
        ledger.hold(buffer.nbytes)
        buffer += left.T @ right
        ledger.release(buffer.nbytes)
        return
    for r, c, forward, reverse in _mhs_blocks(group, buffer):
        forward.addmm_(left[:, r].T, right[:, c])
        if r != c:
            reverse.addmm_(left[:, c].T, right[:, r])


def _mhs_pass(batches, lo, hi, shared, routed, mass, count, device, ledger, group, first):
    """One walk of the cached inputs, accumulating experts ``[lo, hi)``."""
    tokens = 0
    for x, r in batches():
        columns = r[:, lo:hi]
        x64, r64 = x.to(device, torch.float64), columns.to(device, torch.float64)
        batch_bytes = (0 if x64 is x else x64.nbytes) + (0 if r64 is columns else r64.nbytes)
        ledger.hold(batch_bytes, batch=True)
        tokens += x64.shape[0]
        if shared is not None:
            _mhs_gram(group, shared, x64, x64, ledger)
        for e in range(lo, hi):
            rows = torch.nonzero(r64[:, e - lo] > 0).flatten()
            if rows.numel() == 0:
                continue
            w = r64[rows, e - lo]
            ledger.hold(w.nbytes, batch=True)
            if first:
                ledger.hold(ACCUMULATOR_BYTES, batch=True)
                mass[e] += float(w.sum())
                ledger.release(ACCUMULATOR_BYTES, batch=True)
                if not math.isfinite(mass[e]):
                    raise ValueError(f"routing_weights: the routed mass of expert {e} overflows float64")
                count[e] += int(rows.numel())
            weighted = x64.index_select(0, rows)
            ledger.hold(weighted.nbytes, batch=True)
            weighted.mul_(w[:, None])
            ledger.release(w.nbytes, batch=True)
            del w
            xs = x64.index_select(0, rows)
            ledger.hold(xs.nbytes, batch=True)
            _mhs_gram(group, routed[e - lo], weighted, xs, ledger)
            ledger.release(weighted.nbytes + xs.nbytes, batch=True)
            del weighted, xs
        ledger.release(batch_bytes, batch=True)
        del x64, r64, columns
    return tokens


def _mhs_blend(shared_mean, routed, mass, eps):
    if mass <= 0.0 or eps == 1.0:
        return routed.copy_(shared_mean)
    return routed.div_(mass).mul_(1.0 - eps).add_(shared_mean, alpha=eps)


def _mhs_finalize(shared_mean, routed, mass, eps):
    """Return the symmetric float64 mean for a full expert."""
    blend = _mhs_blend(shared_mean, routed.clone(), mass, eps)
    return (blend + blend.T).mul_(0.5)


def _mhs_mirror(out, r, c, forward, reverse):
    forward.add_(reverse.T).mul_(0.5)
    out[r, c].copy_(forward)
    out[c, r].copy_(out[r, c].T)


def _mhs_diagonal(out, blend):
    """Use a finished quadrant as scratch for both diagonal quadrants."""
    n = len(blend) // 2
    if len(blend) % 2:
        _mhs_mirror(out, slice(-1, None), slice(None, -1), blend[-1:, :-1], blend[:-1, -1:])
        out[-1, -1].copy_(blend[-1, -1])
    if n:
        a, b = slice(0, n), slice(n, 2 * n)
        scratch = blend[a, b]
        _mhs_mirror(out, a, b, scratch, blend[b, a])
        for s in (a, b):
            torch.add(blend[s, s], blend[s, s].T, out=scratch)
            out[s, s].copy_(scratch.mul_(0.5))


def _mhs_write_tiles(out, group, shared, routed, mass, eps):
    _mhs_blend(shared, routed, mass, eps)
    for r, c, forward, reverse in _mhs_blocks(group, routed):
        if r == c:
            _mhs_diagonal(out[r, c], forward)
        else:
            _mhs_mirror(out, r, c, forward, reverse)


@torch.no_grad()
def stream_layer(batches: Callable[[], Iterable[tuple[torch.Tensor, torch.Tensor]]], *,
                 width: int, experts: int,
                 sink: Callable[[int, torch.Tensor], None],
                 eps: float = DEFAULT_EPS, budget_bytes: "int | None" = None,
                 device: "str | torch.device" = "cpu") -> LayerReceipt:
    """Stream one layer's cached inputs; call ``sink(expert, H_e)`` for each expert.

    ``batches()`` returns a fresh iterable of ``(inputs [n, width],
    routing_weights [n, experts])`` each call -- the layer's cached inputs,
    replayed once per chunk or tile group.  ``sink`` gets experts in ascending order and owns
    the float32 ``[width, width]`` tensor it receives.  ``budget_bytes`` bounds
    the accounted bytes (see the module docstring); ``None`` runs every expert
    in one pass.
    """
    if (isinstance(eps, bool) or not isinstance(eps, (int, float)) or
            not math.isfinite(eps) or not 0 <= eps <= 1):
        raise ValueError(f"eps must be a finite number in [0, 1], got {eps!r}")
    plan = _mhs_plan_layer(width, experts, budget_bytes)
    chunk = plan.chunk
    batches = _Replay(batches, width, experts)
    ledger = _Ledger()
    shape = (width, width) if plan.mode == "chunk" else (plan.cells,)
    shared = torch.empty(shape, dtype=torch.float64, device=device)
    ledger.hold(shared.nbytes)
    mass, count = [0.0] * experts, [0] * experts
    tokens = passes = 0
    for lo in range(0, experts, chunk):
        hi = min(lo + chunk, experts)
        routed = shared.new_empty((hi - lo, *shape))
        ledger.hold(routed.nbytes)
        for index, group in enumerate(_mhs_tiles(width, plan.cells)):
            accumulate = plan.mode == "both" or passes == 0
            seen = _mhs_pass(batches, lo, hi, shared.zero_() if accumulate else None,
                         routed.zero_(), mass, count, device, ledger, group, index == 0)
            if passes == 0:
                tokens = seen
                if tokens == 0:
                    raise ValueError("inputs: no calibration tokens")
            passes += 1
            if accumulate:
                shared.div_(tokens)
            if plan.mode != "chunk":
                if index == 0:
                    out = torch.empty(width, width, dtype=torch.float32, device=device)
                    ledger.hold(out.nbytes)
                _mhs_write_tiles(out, group, shared, routed[0], mass[lo], eps)
        for e in range(lo, hi):
            if plan.mode == "chunk":
                out = torch.empty(width, width, dtype=torch.float32, device=device)
                ledger.hold(out.nbytes + 2 * shared.nbytes)
                out.copy_(_mhs_finalize(shared, routed[e - lo], mass[e], eps))
                ledger.release(2 * shared.nbytes)
            if e == hi - 1:
                ledger.release(routed.nbytes)
                del routed
            ledger.hold(2 * OUTPUT_BYTES)
            finite = all(math.isfinite(float(v)) for v in torch.aminmax(out))
            ledger.release(2 * OUTPUT_BYTES)
            if not finite:
                raise ValueError(
                    f"H_e: expert {e}'s Hessian is not finite in float32 (inputs or routing "
                    f"weights too large for float32 output, or float64 accumulation overflowed)")
            sink(e, out)
            ledger.release(out.nbytes)
            del out
    ledger.release(shared.nbytes)
    return LayerReceipt(
        tokens=tokens, experts=experts, chunk=chunk, passes=passes, calibration_sha256=batches.digest,
        routed_mass=tuple(mass), routed_tokens=tuple(count),
        zero_mass_experts=tuple(e for e in range(experts) if mass[e] <= 0.0),
        peak_bytes=ledger.peak, peak_batch_bytes=ledger.batch_peak)
