"""The URTQ1 encoder. Layer 2 only: no serving runtime imports this module.

``encode_urtq_batch`` is the one encode loop: E Linears of one shape in lockstep, in chunks of output columns. A dense
Linear is a batch of one, an ``lm_head`` is a batch of one whose chunks stream through the device. The result of a Linear
does not depend on the batch or on ``col_chunk``. The recipe has no variants:

1. ``factor_gram`` takes ``(beta, sigma_reg)`` from ``nk_schedule``, damps the raw input Gram by
   ``sigma_reg * (0.9 H_ii + 0.1 mean(diag H))``, orders the 16-input blocks by energy and factors once for all rates and
   for all Linears that share the input. A cold expert blends a near-miss prior into its Gram first.
2. The output Fisher is floored at ``FISHER_FLOOR_RATIO`` times its positive median, then damped by ``P_DAMP``.
3. Column and row sixth-moment scales over live channels start the encode. A channel of zero weights is dead: it encodes
   zero targets and stores a zero scale.
4. A deterministic sample of at most ``GAIN_TILES`` tiles picks one gain from ``GAINS``.
5. The trellis search runs in reverse block order with LDL error feedback ``beta``. Its weights are the exact error
   propagation ``exact_omega`` of that feedback.
6. ``REFIT_PASSES`` alternating least-squares passes refit both scale vectors on the packed codes under the full damped
   Gram. They ship only when the stored scales lower the loss.
7. ``row_collapse_guard`` judges the stored render. Stage 1 keeps a flagged cell out of the allocation.

The search and packer use ABI 1 for the original rates and ABI 2 for the four new rates.
All GEMMs run at IEEE FP32 precision.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from threading import Condition, local

import torch

from . import urtq_spec
from .digests import IncrementalSha256, bytes_sha256hex
from .pqx_pool import CacheKey
from .pqx_spec import FP16_MAX, FP16_NORMAL_MIN, balance_fp16_scales
from .ieee_matmul import ieee_matmul_ctx
from .trace_disjointness import require_disjoint_rows
from .urtq_names import is_v11_quarter_rate, k2_of, k4_of
# The DSV4.1 worker checks the loaded encoder against the base guard of the capture.
from .urtq_spec import (
    COLLAPSE_REL_FROB as COLLAPSE_REL_FROB,
    COLLAPSE_ROW_REL_FROB as COLLAPSE_ROW_REL_FROB,
    COLLAPSE_ROW_MIN_REL_FROB as COLLAPSE_ROW_MIN_REL_FROB,
)

ENCODER_ABI = ("urtq_trellis_search", "urtq_trellis_search_workspace_bytes", "urtq_pack", "urtq_codeword_table")
ENCODER_ABI_V2 = ("urtq_trellis_search_k4", "urtq_trellis_search_workspace_bytes_k4", "urtq_pack_k4", "urtq_codeword_table")
SIGMA_REG = 0.025
EXPERT_BETA = HEAD_MAX_BETA = 0.5
P_DAMP = 0.1
FISHER_FLOOR_RATIO = 1e-2
GAIN_FLOOR = 2.0 ** -8
GAINS = (0.82, 0.91, 0.97, 1.03, 1.10, 1.20, 1.34, 1.55, 1.85, 2.20)
GAIN_TILES, GAIN_TOP = 192, 64
REFIT_PASSES = 2
NEARMISS_TOP_M = 4096
COL_BLOCK, COL_CHUNK = 256, 8192  # The column grid of every reduction, and the default device chunk (a multiple of it).
BF16_NORMAL_MIN = 2.0 ** -126


def _check_encode(ok, where):
    if not ok:
        raise ValueError(f"invalid URTQ1 encode: {where}")


# ------------------------------------------------------------------------------------------------------ guard
@dataclass(frozen=True)
class RowCollapse:
    """The verdict of ``row_collapse_guard``. A cell with ``reasons`` escapes: it must not ship as URTQ1."""
    rel_frob: float
    max_row_rel_frob: float
    reasons: tuple[str, ...] = ()

    @property
    def escape(self) -> bool:
        return bool(self.reasons)

    def record(self) -> dict:
        """The JSON fields of a price row: an infinite error is ``None``."""
        finite = lambda x: x if math.isfinite(x) else None
        return dict(rel_frob=finite(self.rel_frob), max_row_rel_frob=finite(self.max_row_rel_frob), reasons=list(self.reasons))


def row_collapse_guard(row_ref_sq, row_err_sq, rate) -> RowCollapse:
    """Judge one render by the FP64 energy of each output row and of its error (``urtq_spec.collapse_reasons``)."""
    if not bool(torch.isfinite(row_err_sq).all()):
        return RowCollapse(math.inf, math.inf, ("nonfinite_render",))
    ref, err, live = float(row_ref_sq.sum()), float(row_err_sq.sum()), row_ref_sq > 0
    rel = math.sqrt(err / ref) if ref else math.inf if err else 0.0
    leak = bool((row_err_sq[~live] > 0).any())
    worst = math.inf if leak else math.sqrt(float((row_err_sq[live] / row_ref_sq[live]).max())) if ref else 0.0
    return RowCollapse(rel, worst, urtq_spec.collapse_reasons(rel, worst, rate, leak=leak))


def guard_render(weight, w_hat, rate) -> RowCollapse:
    """``row_collapse_guard`` of a render ``w_hat [N, K]`` against its source ``weight [N, K]``."""
    w = weight.double()
    return row_collapse_guard(w.square().sum(1), (w_hat.double() - w).square().sum(1), rate)


# ------------------------------------------------------------------------------------------------ input Grams
def _check_gram(hess, where):
    _check_encode(isinstance(hess, torch.Tensor) and hess.is_floating_point()
                  and hess.ndim == 2 and hess.shape[0] == hess.shape[1] and hess.shape[0] > 0
                  and torch.isfinite(hess).all() and torch.allclose(hess, hess.T)
                  and (hess.diagonal() >= 0).all(), where)


def damped_gram(hess, sigma_reg=SIGMA_REG):
    d = hess.diagonal()
    return hess + sigma_reg * (0.9 * d + 0.1 * d.mean()).diag()


def nk_schedule(n_samples, k_in, *, is_moe_expert=False):
    """Empirically calibrated ``(beta, sigma_reg)`` rule over the sample-to-width ratio ``n_samples / k_in``.

    Dense layers cap feedback at ``beta = 0.75`` (avoiding ``beta = 1.0`` finite-document overfitting) and scale
    damping monotonically with ``k_in / n_samples``. Unblended routed MoE experts cap feedback at ``beta = 0.5``
    and apply stronger crossing-regime damping to prevent held-out regressions from routing burstiness."""
    _check_encode(type(n_samples) is int and n_samples >= 0 and type(k_in) is int and k_in > 0
                  and type(is_moe_expert) is bool, "nk_schedule inputs")
    nk = n_samples / k_in
    if is_moe_expert:
        return EXPERT_BETA, 1.0 if nk < 4.5 else 0.3 if nk < 16.0 else SIGMA_REG
    return 0.75, 1.0 if nk < 1.5 else 0.3 if nk < 2.5 else 0.1 if nk < 6.0 else SIGMA_REG


def routed_gram(x, route_prob):
    """``H = (p X)^T (p X)`` with each routed input row scaled by its route probability, accumulated in FP64."""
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
    pick = (~routed_mask).nonzero(as_tuple=False).flatten()
    _check_encode(pick.numel() > 0, "near-miss inputs have no unrouted candidate tokens")
    if pick.numel() > top_m:
        rank_by = (router_scores if router_scores is not None else router_prob).double().index_select(0, pick)
        pick = pick.index_select(0, torch.argsort(-rank_by, stable=True)[:top_m])
    return routed_gram(activations.index_select(0, pick), router_prob.index_select(0, pick))


def shrink_cold_expert_gram(observed_gram, prior_gram, n_observed):
    """Empirical-Bayes trace-normalized shrinkage ``(1 - alpha) H_obs_norm + alpha H_prior_norm`` with
    ``alpha = K / (n_observed + K)`` for zero-visit and low-visit MoE experts."""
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


def _factors(h):
    """Cholesky factor, unit block-lower 16-input LDL factor, and per-input block pivot of ``h``."""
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
    _check_encode(isinstance(beta, (int, float)) and not isinstance(beta, bool) and 0.0 <= beta <= 1.0, "beta")
    _check_encode(isinstance(chol, torch.Tensor) and isinstance(lower, torch.Tensor)
                  and chol.is_floating_point() and lower.is_floating_point()
                  and chol.ndim == 2 and lower.ndim == 2 and chol.shape == lower.shape
                  and chol.shape[0] == chol.shape[1] and chol.shape[0] > 0 and chol.shape[0] % 16 == 0
                  and bool(torch.isfinite(chol).all()) and bool(torch.isfinite(lower).all()),
                  "exact_omega factors")
    m = chol.shape[0]
    strict = lower.reshape(m // 16, 16, m // 16, 16).clone()
    idx = torch.arange(m // 16, device=lower.device)
    strict[idx, :, idx, :] = 0
    eye = torch.eye(m, dtype=lower.dtype, device=lower.device)
    solved = torch.linalg.solve_triangular(eye + beta * strict.reshape(m, m), chol, upper=False, unitriangular=True)
    return solved.square().sum(dim=1, keepdim=True)


def _block_rows(order):
    """The input rows of the 16-input blocks ``order``."""
    return (order[:, None] * 16 + torch.arange(16, device=order.device)).flatten()


@dataclass(frozen=True)
class GramFactor:
    """The factored metric of one input: reuse it for every rate and for every Linear that reads the input."""
    h: torch.Tensor  # [K, K] damped Gram in source order; the identity for a Gram without energy
    lower: torch.Tensor  # [K, K] unit block-lower LDL factor in encode order
    omega: torch.Tensor  # [K, 1] search weights in source order
    order: torch.Tensor  # [K/16] source block at each encode position; the search starts at the last, of most energy
    beta: float
    sigma_reg: float  # 0 for the identity


def factor_gram(hess, n_samples, *, is_moe_expert=False, prior=None, max_beta=1.0) -> GramFactor:
    """Factor the raw input Gram ``hess [K, K]`` of ``n_samples`` rows. Its overall factor does not matter.

    ``is_moe_expert`` marks a routed expert; a Gram that is blended over the whole layer has the row count of the layer.
    ``prior`` is the near-miss Gram of a cold expert (``nearmiss_gram``): the blend takes the plain damping."""
    _check_gram(hess, "input Gram")
    m = hess.shape[0]
    _check_encode(m % 16 == 0 and 0.0 <= max_beta <= 1.0, "Gram width or max_beta")
    beta, sigma = nk_schedule(n_samples, m, is_moe_expert=is_moe_expert)
    if prior is not None:
        _check_encode(is_moe_expert, "a near-miss prior belongs to a routed expert")
        hess, sigma = shrink_cold_expert_gram(hess, prior, n_samples), SIGMA_REG
    return _factor_metric(hess, min(beta, float(max_beta)), sigma)


def factor_routed_gram(hess, n_samples, prior, beta, sigma_reg) -> GramFactor:
    """Factor a routed metric with the caller's feedback and damping schedule."""
    _check_encode(0 <= beta <= 1 and math.isfinite(sigma_reg) and sigma_reg > 0, "routed Gram schedule")
    if prior is not None:
        blended = shrink_cold_expert_gram(hess, prior, n_samples)
        _check_encode((prior.diagonal() > 0).any() and (n_samples or not hess.any()), "routed Gram signal")
        hess = blended
    else:
        _check_gram(hess, "routed Gram")
        _check_encode((hess.diagonal() > 0).any(), "routed Gram signal")
    _check_encode(len(hess) % 16 == 0, "routed Gram width")
    return _factor_metric(hess, beta, sigma_reg)


def _factor_metric(hess, beta, sigma):
    """Factor the selected input metric once, in stable block energy order."""
    m, hess = len(hess), hess.detach().float()
    with ieee_matmul_ctx():
        d = hess.diagonal()
        if bool((d > 0).any()):
            h = damped_gram(hess, sigma)
        else:
            h, sigma = torch.eye(m, device=hess.device), 0.0
        order = torch.argsort(d.reshape(-1, 16).sum(1), stable=True)
        rows = _block_rows(order)
        chol, lower, piv = _factors(h[rows][:, rows])
        omega = torch.empty((m, 1), device=hess.device)
        omega[rows] = piv if beta == 1 else exact_omega(chol, lower, beta)
    return GramFactor(h, lower, omega, order, beta, sigma)


# ------------------------------------------------------------------------------------------ gated FFN symmetry
def _check_permutation(perm, length, where):
    _check_encode(isinstance(perm, torch.Tensor) and perm.dtype == torch.long and perm.ndim == 1
                  and perm.shape == (length,) and length > 0, where)
    expected = torch.arange(length, dtype=torch.long, device=perm.device)
    _check_encode(torch.equal(torch.sort(perm).values, expected), f"{where}: not a bijection")


def ffn_anticluster_permutation(importance, *, tile=16):
    """Boustrophedon snake anti-clustering permutation for a gated FFN hidden axis.

    Spreads high-importance hidden units one per ``tile``-channel block so each 16x16 URTQ1 trellis tile pairs one
    high-importance channel with lower-importance neighbors (zero wire bytes, zero serving runtime cost)."""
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
    _check_encode(all(isinstance(w, torch.Tensor) and w.is_floating_point() and w.ndim == 2
                      and bool(torch.isfinite(w).all()) for w in (gate_weight, up_weight, down_weight))
                  and gate_weight.shape == up_weight.shape and down_weight.shape[1] == gate_weight.shape[0],
                  "gated FFN weight shapes")
    _check_permutation(perm, gate_weight.shape[0], "FFN permutation")
    return tuple(w.index_select(axis, perm.to(w.device)).contiguous()
                 for w, axis in ((gate_weight, 0), (up_weight, 0), (down_weight, 1)))


def permute_gram(hess, perm):
    """Conjugate a square Gram ``hess`` by a hidden-unit permutation ``perm``: ``P H P^T``."""
    _check_gram(hess, "permuted Gram")
    _check_permutation(perm, hess.shape[0], "Gram permutation")
    p = perm.to(device=hess.device)
    return hess.index_select(0, p).index_select(1, p).contiguous()


# ----------------------------------------------------------------------------------------------- device context
@cache
def _ring(device):
    """``(slots, inverse)`` of the ring order on ``device``."""
    slots = urtq_spec.ring_slots().flatten().to(device)
    return slots, torch.argsort(slots)


def pack_tiles(w):
    """``[..., K, N]`` to ``[..., K/16, N/16, 256]`` in ring-slot order."""
    *e, m, n = w.shape
    return w.reshape(*e, m // 16, 16, n // 16, 16).transpose(-3, -2).flatten(-2)[..., _ring(w.device)[1]]


def unpack_tiles(x):
    """The inverse of ``pack_tiles``."""
    *e, m, n, _ = x.shape
    return x[..., _ring(x.device)[0]].unflatten(-1, (16, 16)).transpose(-3, -2).reshape(*e, 16 * m, 16 * n)


class DeviceEncoderContext:
    """The encoder backend of one device: a verified codebook and one search workspace for each thread and stream."""

    def __init__(self, device, backend=None, max_tiles=2048, *, allow_v11=False):
        self.device = torch.empty(0, device=device).device  # "cuda" gets its index here.
        if backend is None:
            import pqx_ext.encode as backend
        _check_encode(type(max_tiles) is int and max_tiles > 0, "max_tiles")
        self.backend, self.max_tiles, self._work = backend, max_tiles, local()
        self._require_abi(ENCODER_ABI_V2 if allow_v11 is True else ENCODER_ABI)
        table = backend.urtq_codeword_table(self.device.index or 0).cpu()  # Refuses an unsupported device.
        if bytes_sha256hex(table.numpy().tobytes()) != urtq_spec.BOOK_SHA256:
            raise RuntimeError("the codeword table of the encoder backend differs from the frozen SHA-256 pin")
        self.book_rms = float(urtq_spec.codeword_values(torch.arange(65536)).double().square().mean().sqrt())

    def _require_abi(self, symbols):
        missing = [name for name in symbols if not callable(getattr(self.backend, name, None))]
        _check_encode(not missing, f"backend lacks {missing}")

    def rate_args(self, rate, allow_v11):
        if is_v11_quarter_rate(rate):
            _check_encode(allow_v11 is True, "quarter rates require allow_v11")
            self._require_abi(ENCODER_ABI_V2)
            return dict(k4=k4_of(rate))
        self._require_abi(ENCODER_ABI)
        return dict(k2=k2_of(rate))

    def workspace_bytes(self, tiles, k2=None, *, k4=None):
        if k4 is not None:
            return int(self.backend.urtq_trellis_search_workspace_bytes_k4(tiles, k4=k4))
        return int(self.backend.urtq_trellis_search_workspace_bytes(tiles, k2))

    def _workspace(self, tiles, k2=None, *, k4=None):
        return self._reserve(self.workspace_bytes(tiles, k2, k4=k4))

    def _reserve(self, need):
        stream = torch.cuda.current_stream(self.device).cuda_stream if self.device.type == "cuda" else 0
        streams = self._work.__dict__  # Threads can share a stream (all CPU threads do), but never a workspace.
        if stream not in streams or streams[stream].numel() < need:
            streams[stream] = torch.empty(need, dtype=torch.uint8, device=self.device)
        return streams[stream][:need]

    def new_status(self):
        """The device word into which the kernels of one encode call OR their violations. ``check`` reads it once."""
        return torch.zeros(1, dtype=torch.int32, device=self.device)

    def check(self, status):
        bits = int(status.item())
        if bits:
            raise RuntimeError(f"encoder integrity status 0x{bits:x} (0x1 nonfinite, 0x2 FP16 overflow or unreachable, "
                               "0x4 invalid ring, 0x8 pack overlap)")

    def search(self, x, gain, k2=None, status=None, *, k4=None):
        """FP32 code values and I16 windows of the targets ``x [..., 256]`` under the search weights ``gain``."""
        shape, x, gain = x.shape, x.float().reshape(-1, 256).contiguous(), gain.half().reshape(-1, 256).contiguous()
        codes, values = torch.empty(x.shape, dtype=torch.int16, device=self.device), torch.empty_like(x)
        for s in range(0, len(x), self.max_tiles):
            part = slice(s, s + self.max_tiles)
            work = self._workspace(len(x[part]), k2, k4=k4)
            if k4 is None:
                self.backend.urtq_trellis_search(x[part], gain[part], k2, codes[part], values[part], work, status=status)
            else:
                self.backend.urtq_trellis_search_k4(x[part], gain[part], codes[part], values[part], work, k4=k4, status=status)
        return values.view(shape), codes.view(shape)

    def pack(self, codes, k2=None, status=None, *, k4=None):
        """Pack the raw 16-bit windows into one circular stream per tile."""
        words = 8 * k2 if k4 is None else 4 * k4
        out = torch.empty((codes.shape[:-1].numel(), words), dtype=torch.int16, device=self.device)
        raw = codes.reshape(-1, 256).contiguous()
        if k4 is None:
            self.backend.urtq_pack(raw, k2, out, status=status)
        else:
            self.backend.urtq_pack_k4(raw, out, k4=k4, status=status)
        return out.view(*codes.shape[:-1], words)


# ------------------------------------------------------------------------------------------------------ scales
def _check_stored(stored, value, live, dtype):
    """Sign, zero mask (zero exactly on verified dead channels) and the normal range of the stored dtype."""
    s = stored.double()
    lo, hi = (FP16_NORMAL_MIN, FP16_MAX) if dtype == "fp16" else (BF16_NORMAL_MIN, float(torch.finfo(torch.bfloat16).max))
    return bool(torch.isfinite(s).all() and torch.equal(s != 0, live) and torch.equal(torch.sign(s), torch.sign(value))
                and ((s[live].abs() >= lo) & (s[live].abs() <= hi)).all())


def store_scales(u, v, live_in=None, live_out=None):
    """PQX 6.3: balance in FP64 before any cast. With no FP16 gauge, cast both to BF16 and keep ``urtq1``.

    A zero is stored only for a verified dead channel; any other zero, sign change or out-of-range value fails."""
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


def shrink_routed_price(raw, samples):
    """Shrink the mean-one SwiGLU price toward one. Reserve one visit per calibration sequence for noise."""
    _check_encode(type(samples) is int and samples > 0 and raw.ndim == 1 and raw.numel()
                  and torch.isfinite(raw).all() and (raw >= 0).all(), "routed output price")
    p = raw.double()
    mean = p.mean()
    alpha = max(0., 1. - 256 / samples)
    return torch.where(mean == 0, 1., 1. + alpha * (p / mean - 1.)).float()


def output_price(p_out, n, device, floor_ratio=FISHER_FLOOR_RATIO):
    """``(p [1, N], floored rows)``: the output Fisher diagonal floored at ``floor_ratio * median(p[p > 0])``, then damped.

    The floor keeps a near-silent output channel alive in the shared scales. ``None`` prices all channels alike."""
    _check_encode(isinstance(floor_ratio, (int, float)) and not isinstance(floor_ratio, bool)
                  and math.isfinite(floor_ratio) and floor_ratio >= 0, "p_floor_ratio must be finite and nonnegative")
    if p_out is None:
        return torch.ones((1, n), device=device), 0
    p = p_out.detach().to(device, torch.float32).flatten()
    _check_encode(p.shape == (n,) and torch.isfinite(p).all() and (p >= 0).all() and (p > 0).any(),
                  "the output Fisher must be finite and nonnegative with a positive entry")
    floor = p[p > 0].median() * floor_ratio
    floored, p = int((p < floor).sum()), torch.maximum(p, floor)
    return ((1 - P_DAMP) * p + P_DAMP * p.mean())[None], floored


def _axis_scales(source, spans, live_in, live_out, m, n):
    """One pass of sixth-moment column scales, then row scales, at unit live residual RMS. FP64; dead channels keep 1."""
    e, live = len(live_in), live_out.sum(2, keepdim=True)
    v = torch.empty((e, 1, n), dtype=torch.float64, device=live_in.device)
    for c0, c1 in spans:
        w = source(c0, c1)
        for j in range(e):
            v[j, 0, c0:c1] = w[j].double().pow(6).mean(0).pow(1 / 6).clamp_min(1e-12)
    v = torch.where(live_out, v / ((v * live_out).sum(2, keepdim=True) / live), 1.0).float()

    def row_sums(f):  # One sum for each 16 columns first: the result does not depend on the spans.
        return torch.cat([f(source(c0, c1), v[:, :, c0:c1]).view(e, m, -1, 16).sum(3) for c0, c1 in spans], 2).sum(2, keepdim=True)

    u = row_sums(lambda w, v: (w.double() / v).pow(6)).div(n).pow(1 / 6).clamp_min(1e-12)
    u = torch.where(live_in, u, 1.0).float()
    square = row_sums(lambda w, v: (w / u / v).double().square()).sum(1, keepdim=True)
    return torch.where(live_in, u * (square / (live * live_in.sum(1, keepdim=True))).sqrt(), 1.0).float(), v


def _sample_tiles(energy):
    """``(tiles, weights)``: for each Linear, the ``GAIN_TOP`` tiles of most energy and evenly spaced ranks of the rest."""
    total = energy.shape[1]
    order = torch.argsort(energy, dim=1, descending=True, stable=True)
    if total <= GAIN_TILES:
        return order, torch.ones(total, dtype=torch.float64, device=energy.device)
    step = (total - GAIN_TOP) / (GAIN_TILES - GAIN_TOP)
    rank = ((torch.arange(GAIN_TILES - GAIN_TOP, device=energy.device, dtype=torch.float64) + 0.5) * step).long() + GAIN_TOP
    weights = torch.ones(GAIN_TILES, dtype=torch.float64, device=energy.device)
    weights[GAIN_TOP:] = step
    return torch.cat((order[:, :GAIN_TOP], order[:, rank]), 1), weights


def _refit_and_store(h, p, u, v, live_in, live_out, blocks):
    """Alternating full-Gram least squares of the output, then the input scales. ``blocks()`` yields ``(columns, W, C)``.

    Returns the stored scales of lower loss, that loss, and the FP64 error energy of each output row. A refit must win
    strictly. ``u [K, 1]`` and ``v [1, N]`` are zero exactly on dead channels."""
    m, n = len(h), p.shape[1]

    def score(su, sv, _):
        tiles, err = (torch.empty(k, dtype=torch.float64, device=h.device) for k in (n // 16, n))
        for s, w, z in blocks():
            d = (z * su.float()[:, None] * sv.float()[s]).double() - w
            err[s] = d.square().sum(0)
            d = d.float() * p[:, s].sqrt()
            tiles[s.start // 16:s.stop // 16] = (d * (h @ d)).double().view(m, -1, 16).sum((0, 2))
        return float(tiles.sum()), err

    first = store_scales(u, v, live_in, live_out)
    loss, err = score(*first)
    dead, v = ~live_in.flatten(), v.clone()
    if bool(dead.all()):
        return first, loss, err
    for _ in range(REFIT_PASSES):
        a, rhs = torch.zeros((m, m), device=h.device), torch.zeros((m, 1), device=h.device)
        for s, w, z in blocks():
            hw, zu = h @ w, z * u
            num, den = (zu * hw).sum(0, dtype=torch.float64), (zu * (h @ zu)).sum(0, dtype=torch.float64)
            v[:, s] = torch.where((den > 0) & (num > 0), (num / den).float(), v[0, s])
            zv = z * v[:, s]
            zvp = zv * p[:, s]
            rhs += (zvp * hw).sum(1, keepdim=True)
            a += zvp @ zv.T
        a *= h
        a = 0.5 * (a + a.T)
        a[dead], a[:, dead], rhs[dead] = 0.0, 0.0, 0.0
        a[dead, dead] = 1.0
        chol, info = torch.linalg.cholesky_ex(a)
        solved = torch.cholesky_solve(rhs, chol) if int(info) == 0 else torch.linalg.lstsq(a, rhs).solution
        u = torch.where(torch.isfinite(solved) & (solved > 0), solved, u)
    try:
        refit = store_scales(u, v, live_in, live_out)
    except ValueError:  # The refit scales have no stored form: the first scales ship.
        return first, loss, err
    refit_loss, refit_err = score(*refit)
    return (refit, refit_loss, refit_err) if refit_loss < loss else (first, loss, err)


# ------------------------------------------------------------------------------------------------------ encode
@dataclass(frozen=True)
class UrtqEncoded:
    rate: int | float
    tensors: dict[str, torch.Tensor]
    scale_dtype: str
    proxy_error: float  # tr(P dW^T H dW) of the stored render under the damped Gram and the damped output price
    guard: RowCollapse
    beta: float
    sigma_reg: float
    floored_rows: int  # output rows that the Fisher floor lifted


@dataclass(frozen=True)
class Mxl1Source:
    exponents: torch.Tensor
    plane: torch.Tensor
    device_plane: torch.Tensor
    info: dict


def prepare_mxl1(scales, packed, device, *, ext=None):
    """Build the full-matrix S_e table once from source bytes in the read-ahead step."""
    from .mxl1 import plane_info
    if ext is None:
        import pqx_ext as ext

    n, half_k = packed.shape
    _check_encode(packed.dtype in (torch.int8, torch.uint8) and packed.device.type == scales.device.type == "cpu"
                  and scales.dtype in (torch.uint8, torch.float8_e8m0fnu) and scales.shape == (n, half_k // 16),
                  "MXL1 requires packed MXFP4 and source E8M0")
    exps = scales.contiguous().view(torch.uint8)
    plane = ext.mxfp4_plane(exps, packed.contiguous())
    _check_encode(plane.device.type == "cpu" and plane.dtype == torch.int16 and plane.ndim == 1 and plane.is_contiguous(), "MXL1 plane")
    info = plane_info(plane.numpy().tobytes(), half_k * 2, n, exponents=exps.numpy())
    tiles = exps.T.repeat_interleave(2, dim=0).reshape(-1, 16)
    return Mxl1Source(tiles.to(device), plane, plane.to(device), info)


@torch.no_grad()
def encode_mxl1_linear(ctx, source, weight, factor, rate, *, p_out=None):
    """Search the original coordinates with the reverse-block LDL feedback of ``encode_urtq_batch``.

    Score the decoded E2M1 values under the full damped Gram. The result does not depend on ``ctx.max_tiles``."""
    from .mxl1 import linear_bytes

    n, k = weight.shape
    info = source.info
    layout = linear_bytes(k, n, rate, span=info["span"], exceptions=info["exceptions"])
    ctx._require_abi(("mxfp4_workspace_bytes", "mxfp4_search"))
    q, status = int(4 * rate), ctx.new_status()
    nb_m, nb_n, _ = layout.trellis_shape
    p, floored = output_price(p_out, n, ctx.device)
    h, lower, omega, order = (t.to(ctx.device) for t in (factor.h, factor.lower, factor.omega, factor.order))
    w, gains = weight.T[_block_rows(order)].contiguous(), pack_tiles((omega * p).sqrt()).contiguous()
    _check_encode(w.dtype == gains.dtype == torch.float32 and source.exponents.shape == (nb_m * nb_n, 16),
                  "MXL1 targets, gains or exponent grid")
    exps = source.exponents.view(nb_m, nb_n, 16)
    words = torch.empty(layout.trellis_shape, device=ctx.device, dtype=torch.int16)
    err, render = torch.zeros_like(w), torch.empty_like(w)  # Encode order and source order of the inputs.
    with ieee_matmul_ctx():
        for at, b in reversed(list(enumerate(order.tolist()))):
            s, done = slice(16 * at, 16 * at + 16), slice(16 * at + 16, k)
            x = pack_tiles(w[s] + factor.beta * (lower[done, s].T @ err[done]))[0].contiguous()
            values = torch.empty_like(x)
            for first in range(0, nb_n, ctx.max_tiles):
                part = slice(first, first + ctx.max_tiles)
                work = ctx._reserve(ctx.backend.mxfp4_workspace_bytes(len(x[part]), q))
                packed, decoded = ctx.backend.mxfp4_search(
                    x[part], gains[b, part], exps[b, part], source.device_plane, q, work, status=status)
                _check_encode(packed.shape == words[b, part].shape and packed.dtype == torch.int16 and decoded.shape == x[part].shape
                              and decoded.dtype == torch.float32 and packed.device == decoded.device == ctx.device, "MXL1 search output")
                words[b, part], values[part] = packed, decoded
            render[16 * b:16 * b + 16] = unpack_tiles(values[None])
            err[s] = w[s] - render[16 * b:16 * b + 16]
        ctx.check(status)
        render = render.T
        delta = render - weight
        loss = float(((delta @ h) * delta * p.T).sum(dtype=torch.float64))
    _check_encode(math.isfinite(loss) and loss >= 0, "MXL1 loss")
    tensors = dict(mxl1_trellis=words, mxl1_plane=source.plane.clone())
    return UrtqEncoded(rate, tensors, "e8m0", loss, guard_render(weight, render, rate), factor.beta, factor.sigma_reg, floored)


@torch.no_grad()
def encode_urtq_batch(ctx, weights: Sequence[torch.Tensor], factors: Sequence[GramFactor], rate, *, p_outs=None,
                     p_floor_ratio=FISHER_FLOOR_RATIO, col_chunk=COL_CHUNK, out_device=None, allow_v11=False) -> list[UrtqEncoded]:
    """Encode Linears ``[N, K]`` of one shape in lockstep, each with the factor of its input Gram and its output Fisher.

    The weights can stay on the host: at most ``col_chunk`` columns of each are on the device. ``out_device`` takes the
    planes. The number of search launches does not depend on the batch size, so batch the experts of one role."""
    abi, e, dev = ctx.rate_args(rate, allow_v11), len(weights), ctx.device
    p_outs = [None] * e if p_outs is None else p_outs
    _check_encode(e > 0 and len(factors) == len(p_outs) == e, "one factor and one output Fisher for each weight")
    _check_encode(all(isinstance(w, torch.Tensor) and w.ndim == 2 and w.is_floating_point() and w.shape == weights[0].shape
                      for w in weights), "weights must be 2-D floating tensors of one shape")
    _check_encode(type(col_chunk) is int and col_chunk > 0 and col_chunk % COL_BLOCK == 0,
                  f"col_chunk must be a positive multiple of {COL_BLOCK}")
    n, m = weights[0].shape
    urtq_spec.require_aligned(m, n)
    _check_encode(all(f.h.shape == (m, m) for f in factors), "a Gram factor of a different input width")
    nb_m, nb_n, spans = m // 16, n // 16, [(c, min(n, c + col_chunk)) for c in range(0, n, col_chunk)]
    kept = {}

    def source(c0, c1):
        """The FP32 weights ``[E, K, c1 - c0]`` on the device. A single span stays there."""
        if c0 in kept:
            return kept[c0]
        w = torch.stack([w[c0:c1].detach().to(dev, torch.float32).T for w in weights])
        if len(spans) == 1:
            kept[c0] = w
        return w

    with ieee_matmul_ctx():
        prices, floored = zip(*(output_price(p, n, dev, p_floor_ratio) for p in p_outs))
        p = torch.stack(prices)
        ref, live_in = torch.empty((e, n), dtype=torch.float64, device=dev), torch.zeros((e, m, 1), dtype=torch.bool, device=dev)
        for c0, c1 in spans:
            w = source(c0, c1)
            for j in range(e):
                ref[j, c0:c1] = w[j].double().square().sum(0)
            live_in |= (w != 0).any(2, keepdim=True)
        _check_encode(torch.isfinite(ref).all(), "nonfinite weight")
        live_out = (ref > 0)[:, None]
        u, v = _axis_scales(source, spans, live_in, live_out, m, n)

        # The search weight of a tile is an outer product a b, so its energy and its maximum are products of block values.
        a = torch.stack([f.omega.to(dev) for f in factors]).sqrt() * torch.where(live_in, u, 0.0)
        b = p.sqrt() * torch.where(live_out, v, 0.0)
        blocks_a, blocks_b = a.view(e, nb_m, 16), b.view(e, nb_n, 16)
        a_unit = (blocks_a / blocks_a.amax(2, keepdim=True).clamp_min(1e-30)).view(e, m, 1)
        b_unit = (blocks_b / blocks_b.amax(2, keepdim=True).clamp_min(1e-30)).view(e, 1, n)

        # One gain for each Linear, on a sample of its tiles.
        energy = blocks_a.double().square().sum(2)[:, :, None] * blocks_b.double().square().sum(2)[:, None]
        tile, tile_weight = _sample_tiles(energy.flatten(1))
        side = torch.arange(16, device=dev)
        r, c = tile[:, :, None] // nb_n * 16 + side, tile[:, :, None] % nb_n * 16 + side

        def sampled(rows, cols):  # The ring order [E, 1, tiles, 256] of the outer products of two channel vectors.
            x, y = (t.flatten(1).gather(1, ix.flatten(1)).view(ix.shape) for t, ix in ((rows, r), (cols, c)))
            return pack_tiles(x[..., None] * y[:, :, None]).view(e, 1, -1, 256)

        target = torch.stack([w.detach()[cc[:, :, None].to(w.device), rr[:, None].to(w.device)].to(dev, torch.float32).mT
                              for w, rr, cc in zip(weights, r, c)])
        target = pack_tiles(target).view(e, 1, -1, 256) / sampled(u, v)
        grid = torch.tensor(GAINS, device=dev)[:, None, None] / ctx.book_rms
        status = ctx.new_status()
        gain = sampled(a_unit, b_unit).clamp_min(GAIN_FLOOR).expand(-1, len(GAINS), -1, -1)
        y, _ = ctx.search(target / grid, gain, status=status, **abi)
        cost = (((target - y * grid) * sampled(a, b)).double().square().sum(3) * tile_weight).sum(2)
        u = torch.where(live_in, u * grid.flatten()[cost.argmin(1)][:, None, None], 1.0)

        # Reverse block order with error feedback, all Linears in lockstep.
        order = torch.stack([f.order.to(dev) for f in factors])
        rows = torch.stack([_block_rows(o) for o in order])[:, :, None]
        lower = torch.stack([f.lower.to(dev) for f in factors])
        beta = torch.tensor([f.beta for f in factors], device=dev)[:, None, None]
        u_p, a_p, live_p = (x.gather(1, rows) for x in (u, a_unit, live_in))
        trellis = torch.empty((e, nb_m, nb_n, 4 * k4_of(rate)), dtype=torch.int16, device=dev if out_device is None else out_device)
        for c0, c1 in spans:
            w = source(c0, c1).gather(1, rows.expand(-1, -1, c1 - c0))
            vc, bc, live_c = v[:, :, c0:c1], b_unit[:, :, c0:c1], live_out[:, :, c0:c1]
            err, codes = torch.zeros_like(w), torch.empty((e, nb_m, (c1 - c0) // 16, 256), dtype=torch.int16, device=dev)
            for i in range(m - 16, -1, -16):
                s, done = slice(i, i + 16), slice(i + 16, m)
                t = w[:, s] + beta * torch.bmm(lower[:, done, s].mT, err[:, done])
                t = torch.where(live_p[:, s], t / u_p[:, s] / vc, 0.0)
                y, code = ctx.search(pack_tiles(t), pack_tiles(a_p[:, s] * bc).clamp_min(GAIN_FLOOR), status=status, **abi)
                codes[:, i // 16] = code[:, 0]
                err[:, s] = torch.where(live_p[:, s] & live_c, w[:, s] - unpack_tiles(y) * u_p[:, s] * vc, 0.0)
            codes = codes.gather(1, torch.argsort(order, 1)[:, :, None, None].expand_as(codes))
            trellis[:, :, c0 // 16:c1 // 16] = ctx.pack(codes, status=status, **abi).to(trellis.device)
        ctx.check(status)
        del lower, err, codes

        out = []
        for j, f in enumerate(factors):
            decoded = {}

            def blocks():
                """The source and the decoded wire, ``COL_BLOCK`` columns at a time: one column grid for every chunk."""
                for c0, c1 in spans:
                    if c0 not in decoded:
                        decoded.clear()
                        decoded[c0] = urtq_spec.urtq_decode(trellis[j, :, c0 // 16:c1 // 16].to(dev), rate).float()
                    w = source(c0, c1)[j]
                    for s in range(c0, c1, COL_BLOCK):
                        s = slice(s, min(c1, s + COL_BLOCK))
                        yield s, *(x[:, s.start - c0:s.stop - c0].contiguous() for x in (w, decoded[c0]))

            (su, sv, dtype), loss, err = _refit_and_store(f.h.to(dev), p[j], torch.where(live_in[j], u[j], 0.0),
                                                          torch.where(live_out[j], v[j], 0.0), live_in[j], live_out[j], blocks)
            guard = row_collapse_guard(ref[j], err, rate)
            _check_encode(math.isfinite(loss) or guard.escape, "nonfinite loss of a finite render")
            tensors = {"ext.trellis": trellis[j], "urtq1": torch.tensor(urtq_spec.URTQ1_MARKER, dtype=torch.int32),
                       "su": su.to(trellis.device), "sv": sv.to(trellis.device)}
            out.append(UrtqEncoded(rate, tensors, dtype, loss, guard, f.beta, f.sigma_reg, floored[j]))
    return out


def encode_urtq_linear(ctx, weight, factor, rate, *, p_out=None, allow_v11=False, **options) -> UrtqEncoded:
    """``encode_urtq_batch`` of one Linear."""
    return encode_urtq_batch(ctx, [weight], [factor], rate, p_outs=[p_out], allow_v11=allow_v11, **options)[0]


def encode_urtq_lm_head(ctx, weight, hess, n_samples, rate=6, *, p_out=None, col_chunk=COL_CHUNK) -> UrtqEncoded:
    """Encode an ``lm_head [vocab, hidden]`` with at most half feedback. Its planes stay on the host."""
    factor = factor_gram(hess, n_samples, max_beta=HEAD_MAX_BETA)
    return encode_urtq_linear(ctx, weight, factor, rate, p_out=p_out, col_chunk=col_chunk, out_device="cpu")


def encode_urtq_gated_ffn(ctx, gate, up, down, hess_in, hess_down, n_samples, rate, *, p_gate, p_up, p_down=None, allow_v11=False):
    """Encode a dense gated FFN after the anti-clustering permutation of its hidden units: ``(perm, gate, up, down)``.

    The three encodings are in the permuted basis, which does not change the function of the FFN. They ship together."""
    perm = ffn_anticluster_permutation(sum(p.float().cpu() / p.float().cpu().mean().clamp_min(1e-30) for p in (p_gate, p_up)))
    gate, up, down = permute_gated_ffn(gate, up, down, perm)
    shared, inner = factor_gram(hess_in, n_samples), factor_gram(permute_gram(hess_down, perm), n_samples)
    pair = encode_urtq_batch(ctx, [gate, up], [shared, shared], rate, allow_v11=allow_v11, p_outs=[p[perm.to(p.device)] for p in (p_gate, p_up)])
    return perm, *pair, encode_urtq_linear(ctx, down, inner, rate, p_out=p_down, allow_v11=allow_v11)


def _pool_batches(ctx, weights, rates, batch_bytes, *, allow_v11=False):
    """Units of one shape in pool order, in batches within ``batch_bytes`` by an estimate of the live peak of one batch.

    A unit alone over the limit gets its own batch: a Linear does not split. So does a unit without a 2-D shape, which
    ``encode_urtq_batch`` then refuses."""
    shapes, words = {}, [k4_of(rate) for rate in rates]
    for unit, w in weights.items():
        shape = tuple(w.shape) if isinstance(w, torch.Tensor) and w.ndim == 2 and w.numel() else (unit,)
        shapes.setdefault(shape, []).append(unit)
    work = max((ctx.workspace_bytes(ctx.max_tiles, **ctx.rate_args(rate, allow_v11)) for rate in rates), default=0)
    for shape, units in shapes.items():
        size = 1
        if len(shape) == 2:
            n, k = shape
            gram, chunk, tiles = k * k, k * min(n, COL_CHUNK), min(GAIN_TILES, n * k // 256)
            # Each unit: its factor, one source chunk, the planes of all rates, and the largest of three phases: the axis
            # scales, the gain trials, the feedback loop.
            # Reserve eight FP64 vectors for full prices, references, masks, axis and search temporaries.
            # The axis pass also joins two sets of FP64 sums over 16-column blocks.
            vectors = 64 * n + 4 * (n + k) * len(words)
            unit = 8 * gram + 4 * chunk + vectors + n * k * sum(words) // 32 + max(
                16 * chunk + n * k, 256 * 24 * len(GAINS) * tiles + n * k // 16, 4 * gram + 12 * chunk + 640 * min(n, COL_CHUNK))
            # Once for each batch: the search workspace, and the factorization or the decode and refit of one unit.
            size = max(1, (batch_bytes - work - max(32 * gram, 16 * gram + 48 * chunk + 32 * n)) // unit)
        yield from (units[i:i + size] for i in range(0, len(units), size))


def encode_pool(ctx, weights, grams, rates, *, sample_counts, encode_rows, fit_rows, source_id, encoder_version,
                fishers=None, moe_units=(), batch_bytes=1 << 30, ordered_map=map, allow_v11=False):
    """Encode one pool: ``{(unit, format): (CacheKey, UrtqEncoded)}``. One Gram factorization serves all rates of a unit.

    The encoder rows must share no sequence with the B2 fit draw (H2), else ``TraceDisjointnessError``. ``cal_id`` is the
    token digest of the encoder rows only. The key also names the schedule and the price that the unit resolved to, and the
    digest of its Gram, sample count and output Fisher: another token scope of the same rows changes these statistics.

    Units of one shape encode in lockstep. ``ordered_map`` runs the batches, also on threads. Neither changes a result or a
    refusal: the first invalid unit of the pool refuses, with the error that it gives alone. ``batch_bytes`` limits each
    batch by an estimate, so ``W`` threads need ``W`` times that memory."""
    from .tensor_digests import tensor_hash_update, token_ids_int32_sha256

    _check_encode(type(batch_bytes) is int and batch_bytes > 0, "batch_bytes must be a positive int")
    require_disjoint_rows(encode_rows, fit_rows)
    _check_encode(all(weights.keys() <= x.keys() for x in (grams, sample_counts, fishers) if x is not None)
                  and set(moe_units) <= weights.keys(), "grams, sample_counts, fishers or moe_units roster")
    cal_id, rates = token_ids_int32_sha256([encode_rows]), tuple(rates)
    order = {unit: i for i, unit in enumerate(weights)}
    failures, running, closed, turn = {}, 0, False, Condition()

    def encode(units):
        factors = [factor_gram(grams[u], sample_counts[u], is_moe_expert=u in moe_units) for u in units]
        p_outs, recipes = [None if fishers is None else fishers[u] for u in units], []
        for unit, factor, p_out in zip(units, factors, p_outs):
            statistics = IncrementalSha256()
            for t in (grams[unit], torch.tensor([sample_counts[unit]]), *(() if p_out is None else (p_out,))):
                tensor_hash_update(statistics, t)
            price = "p1" if p_out is None else f"fisher_floor{FISHER_FLOOR_RATIO!r}"
            recipes.append((factor.sigma_reg, f"als{REFIT_PASSES}_b{factor.beta!r}_{price}_{statistics.hexdigest()}"))
        rows = {}
        for rate in rates:
            batch = encode_urtq_batch(ctx, [weights[u] for u in units], factors, rate, p_outs=p_outs, allow_v11=allow_v11)
            for unit, (sigma, recipe), encoded in zip(units, recipes, batch, strict=True):
                key = CacheKey(unit, rate, urtq_spec.CODEBOOK, source_id, cal_id, encoder_version, sigma, 0, recipe,
                               "ieee_fp32", quant_format=urtq_spec.QUANT_FORMAT, scale_dtype=encoded.scale_dtype)
                rows[unit, urtq_spec.format_urtq_name(rate, allow_v11=allow_v11)] = key, encoded
        return rows

    def first_failure(units, error):
        """The first unit that refuses alone. An error that needs the whole batch belongs to its first unit."""
        for unit in units if len(units) > 1 else ():
            try:
                encode([unit])
            except Exception as own:
                return unit, own
        return units[0], error

    def work(units):
        nonlocal running
        with turn:
            if closed or failures and min(failures) < order[units[0]]:
                return {}  # The pool ended, or an earlier unit refuses it.
            running += 1
        try:
            with ieee_matmul_ctx():
                try:
                    return encode(units)
                except Exception as error:
                    unit, failure = first_failure(units, error)
            with turn:
                failures[order[unit]] = failure
            return {}
        finally:
            with turn:
                running -= 1
                turn.notify_all()

    pool = {}
    with ieee_matmul_ctx():
        try:
            for rows in ordered_map(work, _pool_batches(ctx, weights, rates, batch_bytes, allow_v11=allow_v11)):
                pool |= rows
        finally:  # No worker outlives the pool, also if the map itself fails.
            with turn:
                closed = True
                turn.wait_for(lambda: not running)
    if failures:
        raise failures[min(failures)]
    cells = [(unit, urtq_spec.format_urtq_name(rate, allow_v11=allow_v11)) for unit in weights for rate in rates]
    _check_encode(pool.keys() == set(cells), "the map lost a batch")
    return {cell: pool[cell] for cell in cells}
