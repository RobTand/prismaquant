"""Stage 1a UTQ1 encode adapter. Layer 2 only: no serving runtime imports this module.

The trellis search and the packer run in ``pqx_ext.encode`` (frozen ABI v1), imported lazily or injected:

- ``utq_trellis_search(x, gain, k2, codes_out, values_out, work)``: FP32 ``x [T, 256]``, FP16 ``gain [T, 256]``,
  I16 ``codes_out [T, 256]``, FP32 ``values_out [T, 256]`` and a 1-D U8 ``work`` of at least
  ``utq_trellis_search_workspace_bytes(T, k2)`` bytes, all contiguous and disjoint;
- ``utq_pack(windows, k2, out)``: I16 ``windows [T, 256]`` to I16 ``out [T, 8*k2]``. The wire view is
  ``[K/16, N/16, 8*k2]`` of the same storage.

This module owns the math around them, one pass of the frozen UTQ1 encoder contract:

1. damp the input Gram by ``0.025 * (0.9 H_ii + 0.1 mean(diag H))``; an all-zero Gram (no activation energy) uses the
   identity metric;
2. take column and row ``p``-mean scales over live channels, normalized to unit residual RMS. A channel whose weights
   are all zero is verified dead: it encodes zero targets and stores a zero scale;
3. factor the damped Gram into 16-input blocks, pick the gain from the contract grid on at most 192 sampled tiles
   (seed 19021), then search every ring in reverse input-block order with LDL error feedback;
4. refit both scale vectors on the chosen codes, and store them with the PQX 6.3 FP16 balance, or as BF16 when no
   FP16 gauge exists (``bf16_scales``; the leaf stays ``utq1``). The stored scales are checked after the cast:
   sign, zero mask equal to the dead mask, and the normal range of the stored dtype.

``routed=True`` is the optional routed six-bit candidate of the contract (opt-in until held-out evidence selects it):
the caller passes a route-probability-weighted, undamped Gram (``routed_gram``); fourth- and sixth-moment fits are
stored and compared on ``tr(dW H dW^T)``, the input scales are raised to the unclipped coverage floor
``max_j max(W/(v z_min), W/(v z_max)) / (1 - 2^-8)^2``, and the search gain is ``sqrt(H_ii) u_i v_j`` divided by its
tile maximum, with no LDL feedback. Zero clips are required after storage.

All GEMMs run at IEEE FP32 precision, which the recorded ``precision="ieee_fp32"`` states.
"""
from dataclasses import dataclass
import math

from . import utq_spec
from .exl3_pool import CacheKey
from .trace_disjointness import require_disjoint_rows
from .exl3_spec import FP16_MAX, FP16_NORMAL_MIN, balance_fp16_scales

ENCODER_ABI = ("utq_trellis_search", "utq_trellis_search_workspace_bytes", "utq_pack")
SIGMA_REG = 0.025
NEARMISS_TOP_M = 4096
GAINS = (0.82, 0.91, 0.97, 1.03, 1.10, 1.20, 1.34, 1.55, 1.85, 2.20)
GAIN_TILES, GAIN_SEED = 192, 19021
BF16_NORMAL_MIN = 2.0 ** -126
COVERAGE_MARGIN = (1 - 2.0 ** -8) ** 2  # Two BF16 roundings of the scales at the code extrema.


def _check_encode(ok, where):
    if not ok:
        raise ValueError(f"invalid UTQ1 encode: {where}")


def encoder_backend(backend=None):
    """The ``pqx_ext.encode`` module, or an injected object with the same ABI."""
    if backend is None:
        import pqx_ext.encode as backend
    missing = [name for name in ENCODER_ABI if not callable(getattr(backend, name, None))]
    _check_encode(not missing, f"backend lacks {missing}")
    return backend


@dataclass(frozen=True)
class UtqEncoded:
    rate: int | float
    tensors: dict
    scale_dtype: str
    proxy_error: float
    precision: str = "ieee_fp32"
    candidate: str = "ldl"
    metric: str = "damped_gram"
    sigma_reg: float = SIGMA_REG
    beta: float = 1.0


def _perm(device):
    import torch

    slots = utq_spec.ring_slots().flatten()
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


def _check_sigma(sigma_reg):
    _check_encode(not isinstance(sigma_reg, bool) and isinstance(sigma_reg, (int, float))
                  and math.isfinite(sigma_reg) and float(sigma_reg) >= 0.0, "sigma_reg")
    return float(sigma_reg)


def _check_beta(beta):
    _check_encode(not isinstance(beta, bool) and isinstance(beta, (int, float))
                  and math.isfinite(beta) and 0.0 <= float(beta) <= 1.0, "beta")
    return float(beta)


def damped_gram(hess, sigma_reg=SIGMA_REG):
    sigma = _check_sigma(sigma_reg)
    d = hess.diagonal()
    return hess + sigma * (0.9 * d + 0.1 * d.mean()).diag()


def nk_schedule(n_samples, k_in, *, is_moe_expert=False):
    """Empirically calibrated ``(beta, sigma_reg)`` rule over the sample-to-width ratio ``n_samples / k_in``.

    Dense layers cap feedback at ``beta = 0.75`` (avoiding ``beta = 1.0`` finite-document overfitting) and scale
    damping monotonically with ``k_in / n_samples``. Unblended routed MoE experts cap feedback at ``beta = 0.5``
    and apply stronger crossing-regime damping to prevent held-out regressions from routing burstiness."""
    _check_encode(type(n_samples) is int and n_samples >= 0 and type(k_in) is int and k_in > 0
                  and type(is_moe_expert) is bool, "nk_schedule inputs")
    nk = float(n_samples) / float(k_in)
    if is_moe_expert:
        if nk < 4.5:
            return 0.5, 1.0
        if nk < 16.0:
            return 0.5, 0.3
        return 0.5, SIGMA_REG
    if nk < 1.5:
        return 0.75, 1.0
    if nk < 2.5:
        return 0.75, 0.3
    if nk < 6.0:
        return 0.75, 0.1
    return 0.75, SIGMA_REG


def _check_gram(hess, where):
    import torch

    _check_encode(isinstance(hess, torch.Tensor) and hess.is_floating_point()
                  and hess.ndim == 2 and hess.shape[0] == hess.shape[1] and hess.shape[0] > 0
                  and torch.isfinite(hess).all() and torch.allclose(hess, hess.T)
                  and (hess.diagonal() >= 0).all(), where)


def routed_gram(x, route_prob):
    """``H = (p X)^T (p X)`` with each routed input row scaled by its route probability, accumulated in FP64."""
    import torch

    _check_encode(isinstance(x, torch.Tensor) and isinstance(route_prob, torch.Tensor)
                  and x.is_floating_point() and route_prob.is_floating_point()
                  and x.ndim == 2 and route_prob.shape == (x.shape[0],) and torch.isfinite(x).all()
                  and torch.isfinite(route_prob).all() and (route_prob >= 0).all(), "routed inputs")
    xp = x.double() * route_prob.double()[:, None]
    gram = xp.T @ xp
    return (0.5 * (gram + gram.T)).float()


def nearmiss_gram(activations, router_prob, *, routed_mask, router_scores=None, top_m=NEARMISS_TOP_M):
    """Cold-expert near-miss Gram over the top ``top_m`` non-routed tokens ranked by ``router_scores``
    (or ``router_prob`` when ``router_scores`` is omitted), weighted by ``router_prob^2`` in FP64.

    True routed rows (``routed_mask == True``) are strictly excluded prior to top-``top_m`` selection."""
    import torch

    _check_encode(type(top_m) is int and top_m > 0
                  and isinstance(activations, torch.Tensor) and activations.is_floating_point()
                  and activations.ndim == 2 and activations.shape[0] > 0 and activations.shape[1] > 0
                  and isinstance(router_prob, torch.Tensor) and router_prob.is_floating_point()
                  and router_prob.shape == (activations.shape[0],)
                  and isinstance(routed_mask, torch.Tensor) and routed_mask.dtype == torch.bool
                  and routed_mask.shape == (activations.shape[0],)
                  and torch.isfinite(activations).all() and torch.isfinite(router_prob).all()
                  and (router_prob >= 0).all(), "near-miss inputs")
    if router_scores is not None:
        _check_encode(isinstance(router_scores, torch.Tensor) and router_scores.is_floating_point()
                      and router_scores.shape == (activations.shape[0],)
                      and torch.isfinite(router_scores).all(), "near-miss router_scores")
    eligible = (~routed_mask).nonzero(as_tuple=False).flatten()
    _check_encode(eligible.numel() > 0, "near-miss inputs have no unrouted candidate tokens")
    if eligible.numel() > top_m:
        rank_by = (router_scores if router_scores is not None else router_prob).double().index_select(0, eligible)
        pick = eligible.index_select(0, torch.argsort(-rank_by, stable=True)[:top_m])
    else:
        pick = eligible
    return routed_gram(activations.index_select(0, pick), router_prob.index_select(0, pick))


def shrink_cold_expert_gram(observed_gram, prior_gram, n_observed):
    """Empirical-Bayes trace-normalized shrinkage ``(1 - alpha) H_obs_norm + alpha H_prior_norm`` with
    ``alpha = K / (n_observed + K)`` for zero-visit and low-visit MoE experts."""
    import torch

    _check_encode(type(n_observed) is int and n_observed >= 0, "n_observed must be a nonnegative int")
    _check_gram(observed_gram, "observed cold-expert Gram")
    _check_gram(prior_gram, "prior cold-expert Gram")
    _check_encode(observed_gram.shape == prior_gram.shape, "cold-expert Gram shape mismatch")
    k = observed_gram.shape[0]
    obs, prior = observed_gram.detach().double(), prior_gram.detach().double()
    tr_obs, tr_prior = float(obs.diagonal().sum().item()), float(prior.diagonal().sum().item())
    if n_observed == 0 or tr_obs == 0.0:
        return (0.5 * (prior + prior.T)).float()
    if tr_prior == 0.0:
        return (0.5 * (obs + obs.T)).float()
    alpha = float(k) / float(n_observed + k)
    blended = (1.0 - alpha) * obs * (float(k) / tr_obs) + alpha * prior * (float(k) / tr_prior)
    return (0.5 * (blended + blended.T)).float()


def _check_permutation(perm, length, where):
    import torch

    _check_encode(isinstance(perm, torch.Tensor) and perm.dtype == torch.long and perm.ndim == 1
                  and perm.shape == (length,) and length > 0, where)
    expected = torch.arange(length, dtype=torch.long, device=perm.device)
    _check_encode(torch.equal(torch.sort(perm).values, expected), f"{where}: not a bijection")


def ffn_anticluster_permutation(importance, *, tile=16):
    """Boustrophedon snake anti-clustering permutation for a gated FFN hidden axis.

    Spreads high-importance hidden units one per ``tile``-channel block so each 16x16 UTQ1 trellis tile pairs one
    high-importance channel with lower-importance neighbors (zero wire bytes, zero serving runtime cost)."""
    import torch

    _check_encode(type(tile) is int and tile > 0
                  and isinstance(importance, torch.Tensor) and importance.is_floating_point()
                  and importance.ndim == 1 and importance.numel() > 0
                  and importance.numel() % tile == 0 and torch.isfinite(importance).all()
                  and (importance >= 0).all(), "FFN anti-clustering importance")
    n_tiles = importance.numel() // tile
    order = torch.argsort(importance.detach().double(), descending=True, stable=True).reshape(tile, n_tiles).clone()
    order[1::2] = order[1::2].flip(1)
    return order.T.reshape(-1).contiguous()


def permute_gated_ffn(gate_weight, up_weight, down_weight, perm):
    """Apply an exact functional-identity hidden-unit permutation ``perm`` to ``(W_gate, W_up, W_down)``."""
    import torch

    _check_encode(all(isinstance(w, torch.Tensor) and w.is_floating_point() and w.ndim == 2
                      and bool(torch.isfinite(w).all()) for w in (gate_weight, up_weight, down_weight))
                  and gate_weight.shape == up_weight.shape and down_weight.shape[1] == gate_weight.shape[0],
                  "gated FFN weight shapes")
    _check_permutation(perm, gate_weight.shape[0], "FFN permutation")
    p_gate = perm.to(device=gate_weight.device)
    p_up = perm.to(device=up_weight.device)
    p_down = perm.to(device=down_weight.device)
    return (gate_weight.index_select(0, p_gate).contiguous(),
            up_weight.index_select(0, p_up).contiguous(),
            down_weight.index_select(1, p_down).contiguous())


def permute_gram(hess, perm):
    """Conjugate a square Gram ``hess`` by a hidden-unit permutation ``perm``: ``P H P^T``."""
    _check_gram(hess, "permuted Gram")
    _check_permutation(perm, hess.shape[0], "Gram permutation")
    p = perm.to(device=hess.device)
    return hess.index_select(0, p).index_select(1, p).contiguous()


def _factors(h):
    """Cholesky factor, unit block-lower 16-input LDL factor, and per-input block pivot of ``h``."""
    import torch

    m = len(h)
    chol = torch.linalg.cholesky(h)
    lower = chol.reshape(m, -1, 16)
    blocks = lower.view(m // 16, 16, -1, 16).diagonal(dim1=0, dim2=2).permute(2, 0, 1)
    piv = blocks.square().sum(2).reshape(m, 1)
    lower = torch.bmm(lower.transpose(0, 1), torch.linalg.inv(blocks)).transpose(0, 1).reshape(m, m)
    return chol, lower, piv


def exact_omega(chol, lower, beta):
    """Exact damped-LDL trellis search weights ``omega_i(beta) = ||row_i((I + beta (L - I))^{-1} C)||_2^2``.

    Matches ``diag(H)`` at ``beta = 0`` and the block LDL pivot ``piv`` at ``beta = 1``."""
    import torch

    beta = _check_beta(beta)
    _check_encode(isinstance(chol, torch.Tensor) and isinstance(lower, torch.Tensor)
                  and chol.is_floating_point() and lower.is_floating_point()
                  and chol.ndim == 2 and lower.ndim == 2 and chol.shape == lower.shape
                  and chol.shape[0] == chol.shape[1] and chol.shape[0] > 0 and chol.shape[0] % 16 == 0
                  and bool(torch.isfinite(chol).all()) and bool(torch.isfinite(lower).all()),
                  "exact_omega factors")
    m = chol.shape[0]
    if beta == 0.0:
        return chol.square().sum(dim=1, keepdim=True)
    if beta == 1.0:
        blocks = chol.reshape(m, -1, 16).view(m // 16, 16, -1, 16).diagonal(dim1=0, dim2=2).permute(2, 0, 1)
        return blocks.square().sum(2).reshape(m, 1)
    blocks_m = m // 16
    strict = lower.reshape(blocks_m, 16, blocks_m, 16).clone()
    idx = torch.arange(blocks_m, device=lower.device)
    strict[idx, :, idx, :] = 0
    eye = torch.eye(m, dtype=lower.dtype, device=lower.device)
    solved = torch.linalg.solve_triangular(eye + beta * strict.reshape(m, m), chol, upper=False, unitriangular=True)
    return solved.square().sum(dim=1, keepdim=True)


def _axis(w, order, live_in, live_out, balance=None):
    """Column and row p-means over live channels; a dead channel keeps the neutral scale 1 and zero targets."""
    import torch

    def mean(x, dim, live):
        m = x.abs().pow(order).mean(dim, keepdim=True).pow(1 / order)
        return torch.where(live.view_as(m), m.clamp_min(1e-12), torch.ones_like(m))

    def rescale(v):
        return v / v[live_out.view_as(v)].mean() if live_out.any() else v

    v = rescale(mean(w, 0, live_out))
    u = mean(w / v, 1, live_in)
    if order >= 6 if balance is None else balance:
        v = rescale(mean(w / u, 0, live_out))
        u = mean(w / v, 1, live_in)
    live = live_in[:, None] & live_out[None, :]
    rms = (w / u / v)[live].square().mean().sqrt() if live.any() else w.new_tensor(1.0)
    return torch.where(live_in[:, None], u * rms, u), v


def _search(backend, x, gain, k2):
    """One ABI call: FP32 targets, FP16 gains rounded once, I16 codes and FP32 values, all ``[T, 256]``."""
    import torch

    x = x.float().contiguous()
    gain = gain.half().contiguous()
    tiles = x.shape[0]
    codes = torch.empty((tiles, 256), dtype=torch.int16, device=x.device)
    values = torch.empty((tiles, 256), dtype=torch.float32, device=x.device)
    work = torch.empty(backend.utq_trellis_search_workspace_bytes(tiles, k2), dtype=torch.uint8, device=x.device)
    backend.utq_trellis_search(x, gain, k2, codes, values, work)
    return values, codes


def _grid_gain(backend, targets, gain, physical, k2, book_rms):
    import torch

    ix = torch.randperm(len(targets), generator=torch.Generator().manual_seed(GAIN_SEED))[:GAIN_TILES].to(targets.device)
    grid = torch.tensor(GAINS, device=targets.device)[:, None, None] / book_rms
    sample = targets[ix][None]
    y, _ = _search(backend, (sample / grid).reshape(-1, 256), gain[ix].repeat(len(GAINS), 1), k2)
    loss = ((sample - y.view(len(GAINS), len(ix), 256) * grid) * physical[ix]).square().sum((1, 2))
    return grid[loss.argmin()]


def _refit(w, inner, h, u, v, live_in, live_out):
    """Two alternating least-squares passes of the output, then the input scales, under ``h``. Dead channels stay."""
    import torch

    hw = h @ w
    for _ in range(2):
        z = inner * u
        num, den = (z * hw).sum(0), (z * (h @ z)).sum(0)
        v = torch.where(live_out & (den > 0), num / torch.where(den > 0, den, 1), v.flatten()).view(1, -1)
        z = inner * v
        solved = torch.linalg.lstsq((z @ z.T) * h, (z * hw).sum(1, keepdim=True)).solution
        u = torch.where(live_in[:, None], solved, u)
    return u, v


def _check_stored(stored, value, live, dtype):
    """Sign, zero mask (zero exactly on verified dead channels) and the normal range of the stored dtype."""
    import torch

    s = stored.double()
    lo, hi = (FP16_NORMAL_MIN, FP16_MAX) if dtype == "fp16" else (BF16_NORMAL_MIN, float(torch.finfo(torch.bfloat16).max))
    return bool(torch.isfinite(s).all() and torch.equal(s != 0, live) and torch.equal(torch.sign(s), torch.sign(value))
                and ((s[live].abs() >= lo) & (s[live].abs() <= hi)).all())


def store_scales(u, v, live_in=None, live_out=None):
    """PQX 6.3: balance in FP64 before any cast. With no FP16 gauge, cast both to BF16 and keep ``utq1``.

    A zero is stored only for a verified dead channel; any other zero, sign change or out-of-range value fails."""
    import torch

    u, v = u.double().flatten(), v.double().flatten()
    live_in = (u != 0) if live_in is None else live_in.flatten()
    live_out = (v != 0) if live_out is None else live_out.flatten()
    _check_encode(torch.isfinite(u).all() and torch.isfinite(v).all(), "nonfinite scales")
    _check_encode(torch.equal(u != 0, live_in) and torch.equal(v != 0, live_out), "a zero scale on an unverified channel")
    ends = [(float(t.min()), float(t.max())) if len(t) else (None, None) for t in (u[live_in].abs(), v[live_out].abs())]
    balance = balance_fp16_scales(*ends[0], *ends[1])
    if balance.feasible:
        su, sv = (u * balance.alpha).half(), (v / balance.alpha).half()
        if _check_stored(su, u, live_in, "fp16") and _check_stored(sv, v, live_out, "fp16"):
            return su, sv, "fp16"
    su, sv = u.bfloat16(), v.bfloat16()
    _check_encode(_check_stored(su, u, live_in, "bf16") and _check_stored(sv, v, live_out, "bf16"),
             "a live scale leaves the BF16 range")
    return su, sv, "bf16"


def clip_count(w, su, sv, book):
    """Weights ``[K, N]`` outside the interval that their two stored scales and the code extrema span."""
    import torch

    lo, hi = float(book.min()), float(book.max())
    uv = su.double()[:, None] * sv.double()[None, :]
    a, b = uv * lo, uv * hi
    w = w.double()
    return int(((w < torch.minimum(a, b)) | (w > torch.maximum(a, b))).sum())


def _dead_zero(u, v, live_in, live_out):
    """Verified dead channels store exactly zero; every live channel keeps its fitted scale."""
    import torch

    return torch.where(live_in.view(-1, 1), u.view(-1, 1), 0), torch.where(live_out.view(1, -1), v.view(1, -1), 0)


def _pack(backend, codes, k2, m, n):
    import torch

    out = torch.empty((codes.shape[0], 8 * k2), dtype=torch.int16, device=codes.device)
    backend.utq_pack(codes.contiguous(), k2, out)
    return out.view(m // 16, n // 16, 8 * k2)


def _ldl_codes(backend, w, h, u, v, k2, book_rms, *, beta=1.0):
    import torch

    beta = _check_beta(beta)
    m, n = w.shape
    chol, lower, _ = _factors(h)
    omega = exact_omega(chol, lower, beta)
    physical = pack_tiles(omega.sqrt() * u * v)
    gain = physical / physical.square().mean(1, keepdim=True).sqrt().clamp_min(1e-30)
    u = u * _grid_gain(backend, pack_tiles(w / u / v), gain, physical, k2, book_rms)
    gain = gain.view(m // 16, n // 16, 256)
    inner, err = torch.zeros_like(w), torch.zeros_like(w)
    codes = torch.empty((m // 16 * (n // 16), 256), dtype=torch.int16, device=w.device)
    for i in range(m - 16, -1, -16):
        rows = slice(i, i + 16)
        if beta == 0.0:
            target = w[rows]
        elif beta == 1.0:
            target = w[rows] + lower[i + 16:, rows].T @ err[i + 16:]
        else:
            target = w[rows] + beta * (lower[i + 16:, rows].T @ err[i + 16:])
        tiles = slice(i // 16 * (n // 16), (i // 16 + 1) * (n // 16))
        y, codes[tiles] = _search(backend, pack_tiles(target / u[rows] / v), gain[i // 16], k2)
        inner[rows] = unpack_tiles(y, 16)
        err[rows] = w[rows] - inner[rows] * u[rows] * v
    return inner, codes, u


def _direct_codes(backend, w, h, u, v, k2):
    """Search every tile with gain ``sqrt(H_ii) u_i v_j`` normalized by its tile maximum; no error feedback."""
    m = len(w)
    gain = pack_tiles(h.diagonal().clamp_min(0).sqrt()[:, None] * u * v)
    gain = gain / gain.amax(1, keepdim=True).clamp_min(1e-30)
    y, codes = _search(backend, pack_tiles(w / u / v), gain, k2)
    return unpack_tiles(y, m), codes


def encode_utq_linear(weight, hess, rate, *, backend=None, order=2, sigma_reg=None, beta=None, n_samples=None,
                      is_moe_expert=False, routed=False):
    """Encode one Linear ``weight [N, K]`` with its raw input Gram ``hess [K, K]`` on the encoder rows."""
    import torch
    from .ieee_matmul import ieee_matmul_ctx

    backend = encoder_backend(backend)
    k2 = utq_spec.k2_of(rate)
    w = weight.detach().float().T.contiguous()
    m, n = w.shape
    utq_spec.require_aligned(m, n)
    hess = hess.detach().float()
    _check_encode(hess.shape == (m, m) and torch.isfinite(w).all() and torch.isfinite(hess).all()
             and torch.allclose(hess, hess.T) and (hess.diagonal() >= 0).all(), "nonfinite weight or invalid Gram")
    if n_samples is not None:
        sched_beta, sched_sigma = nk_schedule(n_samples, m, is_moe_expert=is_moe_expert)
    else:
        _check_encode(type(is_moe_expert) is bool, "is_moe_expert")
        sched_beta, sched_sigma = 1.0, SIGMA_REG
    resolved_sigma = _check_sigma(sched_sigma if sigma_reg is None else sigma_reg)
    if routed:
        if beta is not None:
            _check_encode(_check_beta(beta) == 0.0, "routed candidate does not use LDL beta feedback")
        resolved_beta = 0.0
    else:
        resolved_beta = _check_beta(sched_beta if beta is None else beta)
    live_in, live_out = (w != 0).any(1), (w != 0).any(0)
    with ieee_matmul_ctx():
        silent = not bool((hess.diagonal() > 0).any())
        h = torch.eye(m, device=w.device) if silent else damped_gram(hess, resolved_sigma)
        metric = "identity" if silent else "routed_gram" if routed else "damped_gram"
        book = utq_spec.codeword_values(torch.arange(65536, device=w.device)).float()
        book_rms = book.square().mean().sqrt()
        if routed:
            fits = {}
            for p in (4, 6):
                u, v = _axis(w, p, live_in, live_out, balance=False)
                inner, codes = _direct_codes(backend, w, hess if not silent else h, u, v, k2)
                refit = _dead_zero(*_refit(w, inner, h, u, v, live_in, live_out), live_in, live_out)
                su, sv, _ = store_scales(*refit, live_in, live_out)
                e = w - inner * su.float()[:, None] * sv.float()
                fits[f"p{p}"] = float((e * ((hess if not silent else h) @ e)).sum(dtype=torch.float64)), u, v
            candidate = min(fits, key=lambda key: fits[key][0])
            _, u, v = fits[candidate]
            a = w.double() / v.double()
            floor = torch.maximum(a / float(book.min()), a / float(book.max())).amax(1, keepdim=True) / COVERAGE_MARGIN
            u = torch.where(live_in[:, None], torch.maximum(u.double(), floor), u.double()).float()
            inner, codes = _direct_codes(backend, w, hess if not silent else h, u, v, k2)
            su, sv, scale_dtype = store_scales(*_dead_zero(u, v, live_in, live_out), live_in, live_out)
            _check_encode(clip_count(w, su, sv, book) == 0, "the routed candidate clips after storage")
            candidate = f"routed_{candidate}_cover_tile"
        else:
            u, v = _axis(w, order, live_in, live_out)
            inner, codes, u = _ldl_codes(backend, w, h, u, v, k2, book_rms, beta=resolved_beta)
            u, v = _refit(w, inner, h, u, v, live_in, live_out)
            su, sv, scale_dtype = store_scales(*_dead_zero(u, v, live_in, live_out), live_in, live_out)
            candidate = "ldl"
        trellis = _pack(backend, codes, k2, m, n)
        e = w - inner * su.float()[:, None] * sv.float()
        proxy = float((e * (h @ e)).sum(dtype=torch.float64))
    tensors = {"ext.trellis": trellis, "utq1": torch.tensor(utq_spec.MARKER, dtype=torch.int32), "su": su, "sv": sv}
    return UtqEncoded(rate, tensors, scale_dtype, proxy, candidate=candidate, metric=metric,
                      sigma_reg=resolved_sigma, beta=resolved_beta)


def encode_pool(weights, grams, rates, *, encode_rows, fit_rows, source_id, encoder_version, backend=None,
                order=2, routed=False, sigma_reg=None, beta=None, sample_counts=None, moe_units=()):
    """Encode one pool across every rate (H3) under a shared base identity (``source_id``, ``cal_id``,
    ``encoder_version``, ``seed``, ``precision``, ``codebook``, ``quant_format``).

    When ``sample_counts`` or ``moe_units`` varies per unit, each unit's ``CacheKey`` binds its resolved
    ``(sigma_reg, out_scales_mode)`` using round-trip float serialization for non-unit ``beta`` so distinct
    schedules never collide. The encoder rows must share no sequence with the B2 fit draw (H2), else
    ``TraceDisjointnessError``. ``cal_id`` is the token digest of the encoder rows."""
    from .tensor_digests import token_ids_int32_sha256

    require_disjoint_rows(encode_rows, fit_rows)
    if sample_counts is not None:
        _check_encode(isinstance(sample_counts, dict) and all(u in sample_counts for u in weights),
                      "sample_counts must provide an entry for every encoded unit")
    moe_set = set(moe_units)
    _check_encode(all(type(u) is str for u in moe_set), "moe_units must contain string unit names")
    cal_id = token_ids_int32_sha256([encode_rows])
    backend = encoder_backend(backend)
    pool = {}
    for unit, weight in weights.items():
        unit_samples = None if sample_counts is None else sample_counts[unit]
        unit_is_moe = unit in moe_set
        for rate in rates:
            encoded = encode_utq_linear(weight, grams[unit], rate, backend=backend, order=order,
                                        sigma_reg=sigma_reg, beta=beta, n_samples=unit_samples,
                                        is_moe_expert=unit_is_moe, routed=routed)
            if routed:
                mode = "routed_cover_tile"
            elif encoded.beta == 1.0:
                mode = f"refit_p{order}"
            else:
                beta_val = 0.0 if encoded.beta == 0.0 else float(encoded.beta)
                mode = f"refit_p{order}_b{beta_val!r}"
            key = CacheKey(unit, rate, utq_spec.CODEBOOK, source_id, cal_id, encoder_version, encoded.sigma_reg,
                           GAIN_SEED, mode, encoded.precision,
                           quant_format=utq_spec.QUANT_FORMAT, scale_dtype=encoded.scale_dtype)
            pool[unit, utq_spec.format_utq_name(rate)] = key, encoded
    return pool
