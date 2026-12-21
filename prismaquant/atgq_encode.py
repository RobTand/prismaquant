"""Stage 1a ATGQ1 encode adapter. Layer 2 only: no serving runtime imports this module.

The trellis search and the packer run in ``pqx_ext.encode`` (frozen ABI v1: ``atgq_trellis_search``,
``atgq_trellis_search_workspace_bytes``, ``atgq_pack``), imported lazily or injected. This module owns the math
around them, one pass of the frozen ATGQ1 encoder contract:

1. damp the input Gram by ``0.025 * (0.9 H_ii + 0.1 mean(diag H))``;
2. take column and row ``p``-mean scales, normalized to unit residual RMS;
3. factor the damped Gram into 16-input blocks, pick the gain from the contract grid on at most 192 sampled tiles
   (seed 19021), then search every ring in reverse input-block order with LDL error feedback;
4. refit both scale vectors on the chosen codes, and store them with the PQX 6.3 FP16 balance, or as BF16 when no
   FP16 gauge exists (``bf16_scales``; the leaf stays ``atgq1``).

The constants are the contract's recipe, not tuned here. The Q/K edit pass of the matched trial is not part of it.
"""
from dataclasses import dataclass

from . import atgq_spec
from .exl3_pool import CacheKey, require_disjoint_rows
from .exl3_spec import balance_fp16_scales

ENCODER_ABI = ("atgq_trellis_search", "atgq_trellis_search_workspace_bytes", "atgq_pack")
SIGMA_REG = 0.025
GAINS = (0.82, 0.91, 0.97, 1.03, 1.10, 1.20, 1.34, 1.55, 1.85, 2.20)
GAIN_TILES, GAIN_SEED = 192, 19021


def _require(ok, where):
    if not ok:
        raise ValueError(f"invalid ATGQ1 encode: {where}")


def encoder_backend(backend=None):
    """The ``pqx_ext.encode`` module, or an injected object with the same ABI."""
    if backend is None:
        import pqx_ext.encode as backend
    missing = [name for name in ENCODER_ABI if not callable(getattr(backend, name, None))]
    _require(not missing, f"backend lacks {missing}")
    return backend


@dataclass(frozen=True)
class AtgqEncoded:
    rate: int | float
    tensors: dict
    scale_dtype: str
    proxy_error: float
    precision: str = "ieee_fp32"


def _perm(device):
    import torch

    slots = atgq_spec.ring_slots().flatten()
    perm = torch.empty(256, dtype=torch.long)
    perm[slots] = torch.arange(256)
    return perm.to(device), slots.to(device)


def pack_tiles(w):
    """``[K, N]`` to ``[K/16 * N/16, 256]`` in tile-major, ring-slot order."""
    perm, _ = _perm(w.device)
    m, n = w.shape
    return w.reshape(m // 16, 16, n // 16, 16).transpose(1, 2).reshape(-1, 256)[:, perm]


def unpack_tiles(x, m):
    _, slots = _perm(x.device)
    return x[:, slots].reshape(m // 16, -1, 16, 16).transpose(1, 2).reshape(m, -1)


def damped_gram(hess, sigma_reg=SIGMA_REG):
    d = hess.diagonal()
    return hess + sigma_reg * (0.9 * d + 0.1 * d.mean()).diag()


def _factors(h):
    """Unit block-lower LDL factor of 16-input blocks and the pivot of each input."""
    import torch

    m = len(h)
    lower = torch.linalg.cholesky(h).reshape(m, -1, 16)
    blocks = lower.view(m // 16, 16, -1, 16).diagonal(dim1=0, dim2=2).permute(2, 0, 1)
    piv = blocks.square().sum(2).reshape(m, 1)
    lower = torch.bmm(lower.transpose(0, 1), torch.linalg.inv(blocks)).transpose(0, 1).reshape(m, m)
    return lower, piv


def _axis(w, order):
    def mean(x, dim):
        return x.abs().pow(order).mean(dim, keepdim=True).pow(1 / order).clamp_min(1e-12)

    v = mean(w, 0)
    v = v / v.mean()
    u = mean(w / v, 1)
    if order >= 6:
        v = mean(w / u, 0)
        v = v / v.mean()
        u = mean(w / v, 1)
    return u * (w / u / v).square().mean().sqrt(), v


def _search(backend, x, gain, k2):
    import torch

    tiles = x.shape[0]
    codes = torch.empty((tiles, 256), dtype=torch.int16, device=x.device)
    values = torch.empty((tiles, 256), dtype=torch.float16, device=x.device)
    work = torch.empty(backend.atgq_trellis_search_workspace_bytes(tiles, k2), dtype=torch.uint8, device=x.device)
    backend.atgq_trellis_search(x.float().contiguous(), gain.float().contiguous(), k2, codes, values, work)
    return values.float(), codes


def _refit(w, inner, h, u, v):
    """Two alternating least-squares passes of the output, then the input scales, under ``h``."""
    import torch

    hw = h @ w
    for _ in range(2):
        z = inner * u
        num, den = (z * hw).sum(0), (z * (h @ z)).sum(0)
        v = torch.where(den > 0, num / torch.where(den > 0, den, 1), v.flatten()).view(1, -1)
        z = inner * v
        u = torch.linalg.lstsq((z @ z.T) * h, (z * hw).sum(1, keepdim=True)).solution
    return u, v


def store_scales(u, v):
    """PQX 6.3: balance in FP64 before any cast. With no FP16 gauge, cast both to BF16 and keep ``atgq1``."""
    import torch

    u, v = u.double().flatten(), v.double().flatten()
    _require(torch.isfinite(u).all() and torch.isfinite(v).all(), "nonfinite scales")
    ends = [(float(t.min()), float(t.max())) if len(t) else (None, None) for t in (u[u != 0].abs(), v[v != 0].abs())]
    balance = balance_fp16_scales(*ends[0], *ends[1])
    if balance.feasible:
        su, sv = (u * balance.alpha).half(), (v / balance.alpha).half()
        if all(torch.equal(s != 0, t != 0) and torch.isfinite(s).all() for s, t in ((su, u), (sv, v))):
            return su, sv, "fp16"
    su, sv = u.bfloat16(), v.bfloat16()
    _require(all(torch.equal(s != 0, t != 0) and torch.isfinite(s).all() for s, t in ((su, u), (sv, v))),
             "a live scale leaves the BF16 range")
    return su, sv, "bf16"


def encode_linear(weight, hess, rate, *, backend=None, order=2, sigma_reg=SIGMA_REG):
    """Encode one Linear ``weight [N, K]`` with its raw input Gram ``hess [K, K]`` on the encoder rows."""
    import torch

    backend = encoder_backend(backend)
    k2 = atgq_spec.k2_of(rate)
    w = weight.detach().float().T.contiguous()
    m, n = w.shape
    atgq_spec.require_aligned(m, n)
    h = damped_gram(hess.float(), sigma_reg)
    lower, piv = _factors(h)
    u, v = _axis(w, order)
    physical = pack_tiles(piv.sqrt() * u * v)
    gain = physical / physical.square().mean(1, keepdim=True).sqrt()
    book = atgq_spec.codeword_values(torch.arange(65536, device=w.device)).float()
    grid = torch.tensor(GAINS, device=w.device)[:, None, None] / book.square().mean().sqrt()
    targets = pack_tiles(w / u / v)
    ix = torch.randperm(len(targets), generator=torch.Generator().manual_seed(GAIN_SEED))[:GAIN_TILES].to(w.device)
    sample = targets[ix][None]
    y, _ = _search(backend, (sample / grid).reshape(-1, 256), gain[ix].repeat(len(GAINS), 1), k2)
    loss = ((sample - y.view(len(GAINS), len(ix), 256) * grid) * physical[ix]).square().sum((1, 2))
    u = u * grid[loss.argmin()]
    gain = gain.view(m // 16, n // 16, 256)
    inner, err = torch.zeros_like(w), torch.zeros_like(w)
    codes = torch.empty((m // 16, n // 16, 256), dtype=torch.int16, device=w.device)
    for i in range(m - 16, -1, -16):
        rows = slice(i, i + 16)
        target = w[rows] + lower[i + 16:, rows].T @ err[i + 16:]
        y, codes[i // 16] = _search(backend, pack_tiles(target / u[rows] / v), gain[i // 16], k2)
        inner[rows] = unpack_tiles(y, 16)
        err[rows] = w[rows] - inner[rows] * u[rows] * v
    su, sv, scale_dtype = store_scales(*_refit(w, inner, h, u, v))
    trellis = torch.empty((m // 16, n // 16, 8 * k2), dtype=torch.int16, device=w.device)
    backend.atgq_pack(codes, k2, trellis)
    e = w - inner * su.float()[:, None] * sv.float()
    tensors = {"ext.trellis": trellis, "atgq1": torch.tensor(atgq_spec.MARKER, dtype=torch.int32), "su": su, "sv": sv}
    return AtgqEncoded(rate, tensors, scale_dtype, float((e * (h @ e)).sum(dtype=torch.float64)))


def encode_pool(weights, grams, rates, *, encode_rows, fit_rows, source_id, cal_id, encoder_version, backend=None,
                order=2):
    """One pool identity for every rate (H3): keys differ only in unit, rate and stored scale type.

    The encoder rows must share no sequence with the B2 fit draw (H2), else ``TraceDisjointnessError``."""
    require_disjoint_rows(encode_rows, fit_rows)
    backend = encoder_backend(backend)
    pool = {}
    for unit, weight in weights.items():
        for rate in rates:
            encoded = encode_linear(weight, grams[unit], rate, backend=backend, order=order)
            key = CacheKey(unit, rate, atgq_spec.CODEBOOK, source_id, cal_id, encoder_version, SIGMA_REG, GAIN_SEED,
                           f"refit_p{order}", encoded.precision, quant_format=atgq_spec.QUANT_FORMAT,
                           scale_dtype=encoded.scale_dtype)
            pool[unit, atgq_spec.format_atgq_name(rate)] = key, encoded
    return pool
