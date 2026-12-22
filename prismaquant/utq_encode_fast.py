"""M3 Accelerated & M1/M2 Recipe-Exact UTQ1 Encoder (Layer 2 only).

Key optimizations over baseline prismaquant/utq_encode.py (d762fd69e):
  - H1 (Zero-sync device hot path): per-device cached ring permutation + verified 65,536-entry
    codebook, per-stream preallocated reusable workspace, and per-call owned device status word
    checked ONCE per linear/batch (zero per-stripe host syncs, zero per-stripe pageable H2D copies,
    zero cross-stream scratch/status sharing).
  - H2 (Shared-Gram factorization): `factor_gram()` computes damped Gram + block actorder + 16-row
    unit block-lower LDL factor + exact Schur-complement pivots ONCE and reuses them across all
    rates K=2..8 and sibling projections (q/k/v, gate/up, routed w1/w3).
  - H3 (Bounded workspace & tile chunking): caps workspace via ABI persistent grid (<= 256 MiB)
    and validates full-span non-aliasing before any chunked search.
  - B1 (Lockstep MoE expert batching): `encode_utq_moe_batch()` runs E experts of identical [N, K]
    shape in lockstep per 16-row stripe (1 batched GEMM + 1 trellis search launch per stripe,
    1 batched pack, 1 status check), eliminating tiny-grid wave tails on GB10 and gfx1201.
  - Column-chunked streaming head encoder: `encode_utq_linear_chunked()` bounds VRAM by `col_chunk`
    (with reduction-order-matched FP64 scales, refit, and proxies) for huge vocabulary heads.

Explicit encoder arm selection (`arm="m1_a"` production default vs `arm="m1_c"` gated candidate):
  - `arm="m1_a"` (locked M1-A production default):
      * 16-row block `actorder="H_sum"` (stable ascending block energy; reverse traversal)
      * Undamped output Fisher `p_damp=0.0`, marginal gain `gain_src="diag"` (`sqrt(diag(G)) * sqrt(p)`),
        minimum-normal `gain_floor=2^-14`, `cover="none"`, half feedback `beta=0.5`, 1-pass FP64 `order=6` axes
      * 1-sweep FP64 diagonal `(a^2, p)` conditional quadratic refit (`refit_mode="diag"`, `refit_passes=1`)
        with PQX §6.3 FP64 α-balancing and strict post-cast diagonal improvement acceptance.
  - `arm="m1_c"` (gated candidate, not default):
      * Damped output Fisher `p_damp=0.1`, Schur-complement pivot gain `gain_src="piv"`,
        `gain_floor=1/256`, `cover="none"`, `beta=0.5`, 1-pass FP64 `order=6` axes
      * 2-pass full-H Cholesky ALS refit (`refit_mode="full_h"`, `refit_passes=2`, `lstsq` fallback if `info != 0`)
        with strict post-cast full-H improvement acceptance.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import threading
from dataclasses import dataclass
from typing import Sequence

import torch

UTQ1_MARKER = 0x31515455
BOOK_SHA256 = "d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a"
SIGMA_REG = 0.025
GAINS = (0.82, 0.91, 0.97, 1.03, 1.10, 1.20, 1.34, 1.55, 1.85, 2.20)
GAIN_TILES = 192
GAIN_TOP = 64
FP16_NORMAL_MIN = 2.0 ** -14
FP16_MAX = 65504.0
BF16_NORMAL_MIN = 2.0 ** -126
BF16_MAX = float(torch.finfo(torch.bfloat16).max)
COVERAGE_MARGIN = (1.0 - 2.0 ** -8) ** 2

DEFAULT_ARM = "m1_a"
M1A_GAIN_FLOOR = FP16_NORMAL_MIN
M1C_GAIN_FLOOR = 1.0 / 256.0
M1A_P_DAMP = 0.0
M1C_P_DAMP = 0.1
DEFAULT_GAIN_FLOOR = M1A_GAIN_FLOOR
DEFAULT_P_DAMP = M1A_P_DAMP
PROXY_BLOCK_COLS = 64

ARM_PRESETS: dict[str, dict[str, object]] = {
    "m1_a": {
        "p_damp": M1A_P_DAMP,
        "gain_src": "diag",
        "gain_floor": M1A_GAIN_FLOOR,
        "refit_mode": "diag",
        "refit_passes": 1,
        "cover": "none",
        "order": 6,
        "beta": 0.5,
    },
    "m1_c": {
        "p_damp": M1C_P_DAMP,
        "gain_src": "piv",
        "gain_floor": M1C_GAIN_FLOOR,
        "refit_mode": "full_h",
        "refit_passes": 2,
        "cover": "none",
        "order": 6,
        "beta": 0.5,
    },
}

VALID_RATES: dict[float, int] = {
    2.0: 4, 2.5: 5, 3.0: 6, 3.5: 7, 4.0: 8, 4.5: 9,
    5.0: 10, 5.5: 11, 6.0: 12, 6.5: 13, 7.0: 14, 8.0: 16,
}

_TF32_LOCK = threading.Lock()
_TF32_DEPTH = 0
_TF32_SAVED: tuple[bool, bool] | None = None


def _resolve_arm_params(
    arm: str = DEFAULT_ARM,
    *,
    p_damp: float | None = None,
    gain_src: str | None = None,
    gain_floor: float | None = None,
    refit_mode: str | None = None,
    refit_passes: int | None = None,
) -> tuple[float, str, float, str, int]:
    """Resolve encoder recipe arm defaults ('m1_a' production default vs 'm1_c' gated candidate)."""
    if arm not in ARM_PRESETS:
        raise ValueError(f"unsupported UTQ1 encoder arm {arm!r}; expected one of {sorted(ARM_PRESETS)}")
    preset = ARM_PRESETS[arm]
    eff_p_damp = float(preset["p_damp"] if p_damp is None else p_damp)
    eff_gain_src = str(preset["gain_src"] if gain_src is None else gain_src)
    eff_gain_floor = float(preset["gain_floor"] if gain_floor is None else gain_floor)
    eff_refit_mode = str(preset["refit_mode"] if refit_mode is None else refit_mode)
    eff_refit_passes = int(preset["refit_passes"] if refit_passes is None else refit_passes)
    if eff_gain_src not in ("piv", "diag"):
        raise ValueError(f"unsupported gain_src {eff_gain_src!r}; expected 'piv' or 'diag'")
    if eff_refit_mode not in ("diag", "full_h"):
        raise ValueError(f"unsupported refit_mode {eff_refit_mode!r}; expected 'diag' or 'full_h'")
    if not (math.isfinite(eff_gain_floor) and eff_gain_floor > 0.0):
        raise ValueError(f"gain_floor must be finite positive, got {eff_gain_floor}")
    if eff_refit_passes < 0:
        raise ValueError(f"refit_passes must be nonnegative, got {eff_refit_passes}")
    return eff_p_damp, eff_gain_src, eff_gain_floor, eff_refit_mode, eff_refit_passes


def k2_of(rate: int | float) -> int:
    """Validate exact UTQ1 rate (rejecting bool, non-finite, and perturbed floats)."""
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise ValueError(f"unsupported UTQ1 rate {rate!r}")
    rf = float(rate)
    if not math.isfinite(rf) or rf not in VALID_RATES:
        raise ValueError(f"unsupported UTQ1 rate {rate!r}; valid rates are {sorted(VALID_RATES)}")
    return VALID_RATES[rf]


@contextlib.contextmanager
def _ieee_matmul_ctx():
    """Reference-counted, thread-safe IEEE FP32 matmul scope (disables TF32 across overlapping callers)."""
    global _TF32_DEPTH, _TF32_SAVED
    with _TF32_LOCK:
        if _TF32_DEPTH == 0:
            _TF32_SAVED = (
                bool(torch.backends.cuda.matmul.allow_tf32),
                bool(torch.backends.cudnn.allow_tf32),
            )
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        _TF32_DEPTH += 1
    try:
        yield
    finally:
        with _TF32_LOCK:
            _TF32_DEPTH -= 1
            if _TF32_DEPTH == 0 and _TF32_SAVED is not None:
                prev_mm, prev_dn = _TF32_SAVED
                _TF32_SAVED = None
                torch.backends.cuda.matmul.allow_tf32 = prev_mm
                torch.backends.cudnn.allow_tf32 = prev_dn


def _resolve_backend(backend=None):
    if backend is None:
        import pqx_ext.encode as backend
    search = getattr(backend, "utq_trellis_search", None) or getattr(backend, "atgq_trellis_search", None)
    ws = getattr(backend, "utq_trellis_search_workspace_bytes", None) or getattr(backend, "atgq_trellis_search_workspace_bytes", None)
    pack = getattr(backend, "utq_pack", None) or getattr(backend, "atgq_pack", None)
    book = getattr(backend, "utq_codeword_table", None) or getattr(backend, "atgq_codeword_table", None)
    if not all(callable(fn) for fn in (search, ws, pack, book)):
        raise ValueError("encoder backend missing required UTQ1 ABI entry points")
    return search, ws, pack, book


def _check_tensor_plain(t: torch.Tensor, where: str, name: str, dtype: torch.dtype,
                        shape: tuple[int, ...], device: torch.device, align: int) -> None:
    if not isinstance(t, torch.Tensor) or t.device != device or t.dtype != dtype or tuple(t.shape) != shape:
        raise ValueError(f"{where}: {name} must be {dtype} {shape} on {device}")
    if not t.is_contiguous() or t.is_neg() or t.is_conj():
        raise ValueError(f"{where}: {name} must be a contiguous plain tensor")
    if t.numel() > 0 and (t.data_ptr() % align) != 0:
        raise ValueError(f"{where}: {name} must be {align} B aligned")


def _check_no_overlap(writes: Sequence[tuple[str, torch.Tensor, int]],
                      reads: Sequence[tuple[str, torch.Tensor, int]],
                      where: str) -> None:
    """Reject any byte-range overlap between write buffers and any other write or read buffer."""
    w_spans = [(name, t.data_ptr(), t.data_ptr() + nbytes) for name, t, nbytes in writes if nbytes > 0]
    r_spans = [(name, t.data_ptr(), t.data_ptr() + nbytes) for name, t, nbytes in reads if nbytes > 0]
    for i, (n0, a0, a1) in enumerate(w_spans):
        for n1, b0, b1 in w_spans[i + 1:]:
            if a0 < b1 and b0 < a1:
                raise ValueError(f"{where}: write buffers {n0} and {n1} overlap")
        for n1, b0, b1 in r_spans:
            if a0 < b1 and b0 < a1:
                raise ValueError(f"{where}: write buffer {n0} overlaps read buffer {n1}")


def _validate_weight(weight: torch.Tensor, device: torch.device, where: str) -> tuple[torch.Tensor, int, int]:
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError(f"{where}: weight must be a 2D [N, K] tensor")
    n, m = int(weight.shape[0]), int(weight.shape[1])
    if m <= 0 or n <= 0 or m % 16 != 0 or n % 16 != 0:
        raise ValueError(f"{where}: weight shape {(n, m)} must be positive multiples of 16")
    w = weight.detach().to(device=device, dtype=torch.float32).T.contiguous()  # [K, N]
    if not bool(torch.isfinite(w).all().item()):
        raise ValueError(f"{where}: nonfinite weight")
    return w, m, n


def _validate_gram(hess: torch.Tensor, where: str) -> tuple[torch.Tensor, int]:
    if not isinstance(hess, torch.Tensor) or hess.ndim != 2:
        raise ValueError(f"{where}: Gram must be a 2D [K, K] tensor")
    m = int(hess.shape[0])
    if m <= 0 or m % 16 != 0 or hess.shape != (m, m):
        raise ValueError(f"{where}: invalid Gram shape {tuple(hess.shape)}; must be positive multiple of 16")
    hf = hess.detach().float()
    if not bool(torch.isfinite(hf).all().item()):
        raise ValueError(f"{where}: nonfinite Gram")
    if not bool(torch.allclose(hf, hf.T)):
        raise ValueError(f"{where}: asymmetric Gram")
    if not bool((hf.diagonal() >= 0).all().item()):
        raise ValueError(f"{where}: Gram has negative diagonal entries")
    return hf, m


def _validate_p_out(p_out: torch.Tensor | None, n: int, device: torch.device,
                    p_damp: float, where: str) -> tuple[torch.Tensor, torch.Tensor]:
    if not (0.0 <= p_damp <= 1.0):
        raise ValueError(f"{where}: p_damp must be in [0, 1], got {p_damp}")
    if p_out is None:
        ones = torch.ones((1, n), dtype=torch.float32, device=device)
        return ones, ones
    if not isinstance(p_out, torch.Tensor) or p_out.ndim != 1 or p_out.shape != (n,):
        raise ValueError(f"{where}: p_out must be 1D of length {n}")
    pr = p_out.detach().to(device=device, dtype=torch.float32).reshape(1, n)
    if not bool(torch.isfinite(pr).all().item()) or not bool((pr >= 0).all().item()) or not bool((pr > 0).any().item()):
        raise ValueError(f"{where}: p_out must be finite, nonnegative, and have at least one positive entry")
    p_eff = (1.0 - p_damp) * pr + p_damp * pr.mean()
    return pr, p_eff


def _normalize_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


class DeviceEncoderContext:
    """Per-device caches & per-stream workspace pool (zero per-stripe allocations or H2D copies)."""

    def __init__(self, device: torch.device | str, backend=None, max_tiles: int = 2048):
        dev = _normalize_device(device)
        if dev.type != "cuda":
            raise ValueError(f"DeviceEncoderContext requires a CUDA/HIP device, got {dev}")
        self.device = dev
        if int(max_tiles) <= 0:
            raise ValueError(f"max_tiles must be positive, got {max_tiles}")
        self.search_fn, self.ws_fn, self.pack_fn, self.book_fn = _resolve_backend(backend)
        self.max_tiles = int(max_tiles)

        # Ring slot permutation cached ONCE on device
        r = torch.arange(16, device=self.device)[:, None]
        c = torch.arange(16, device=self.device)[None, :]
        p = 32 * (c % 8) + 8 * ((r % 8) // 2) + 4 * (c // 8) + 2 * (r // 8) + (r % 2)
        self.slots = p.reshape(256).long()
        self.perm = torch.argsort(self.slots)

        # Canonical 65,536-entry utq1_cubic codebook cached ONCE on device (digest-verified)
        dev_idx = 0 if self.device.index is None else int(self.device.index)
        tbl1021 = self.book_fn(dev_idx).to(self.device)
        tbl_bytes = bytes(tbl1021.cpu().contiguous().view(torch.uint8).tolist())
        digest = hashlib.sha256(tbl_bytes).hexdigest()
        if digest != BOOK_SHA256:
            raise RuntimeError(f"utq_codeword_table digest mismatch: {digest} != {BOOK_SHA256}")
        s = torch.arange(65536, dtype=torch.int64, device=self.device)
        h = (s * 0x83DCD12D) & 0xFFFFFFFF
        z = (h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + ((h >> 24) & 255)
        self.book = tbl1021.float()[z]
        self.book_lo = float(self.book.min().item())
        self.book_hi = float(self.book.max().item())
        self.book_rms = float(self.book.square().mean().sqrt().item())

        # Per-stream workspace pool (prevents cross-stream history races!)
        self._stream_work: dict[int, tuple[int, torch.Tensor]] = {}
        self.marker_cpu = torch.tensor(UTQ1_MARKER, dtype=torch.int32)
        self.gains_t = torch.tensor(GAINS, dtype=torch.float32, device=self.device)[:, None, None]

    def _ensure_work(self, tiles: int, k2: int) -> torch.Tensor:
        need = int(self.ws_fn(tiles, k2))
        if need == 0:
            return torch.empty(0, dtype=torch.uint8, device=self.device)
        stream_key = int(torch.cuda.current_stream(self.device).cuda_stream)
        entry = self._stream_work.get(stream_key)
        if entry is None or entry[0] < need:
            alloc = max(need, int(self.ws_fn(min(self.max_tiles, max(tiles, 256)), k2)))
            buf = torch.empty(alloc, dtype=torch.uint8, device=self.device)
            self._stream_work[stream_key] = (alloc, buf)
            return buf[:need]
        return entry[1][:need]

    def alloc_status(self) -> torch.Tensor:
        """Allocate a fresh 4-byte device status word owned strictly by one encode call/batch."""
        return torch.zeros(1, dtype=torch.int32, device=self.device)

    def verify_status(self, status: torch.Tensor, where: str = "utq_encode") -> None:
        """Read and verify a batch-owned status word; raises RuntimeError on any nonzero bit."""
        bits = int(status.item())
        if bits != 0:
            raise RuntimeError(
                f"{where}: encoder integrity status 0x{bits:x} "
                "(0x1 nonfinite, 0x2 FP16 overflow/unreachable, 0x4 invalid ring, 0x8 pack overlap)"
            )

    def pack_tiles(self, w: torch.Tensor) -> torch.Tensor:
        """[K, N] -> [K/16 * N/16, 256] in tile-major ring-slot order."""
        m, n = w.shape
        return w.reshape(m // 16, 16, n // 16, 16).transpose(1, 2).reshape(-1, 256)[:, self.perm]

    def pack_tiles_batched(self, w: torch.Tensor) -> torch.Tensor:
        """[B, K, N] -> [B, K/16 * N/16, 256] in tile-major ring-slot order."""
        b, m, n = w.shape
        return w.reshape(b, m // 16, 16, n // 16, 16).transpose(2, 3).reshape(b, -1, 256)[:, :, self.perm]

    def unpack_tiles(self, x: torch.Tensor, m: int, n: int) -> torch.Tensor:
        """[T, 256] -> [m, n]."""
        return x[:, self.slots].reshape(m // 16, n // 16, 16, 16).transpose(1, 2).reshape(m, n)

    def unpack_tiles_batched(self, x: torch.Tensor, b: int, m: int, n: int) -> torch.Tensor:
        """[B * T_stripe, 256] -> [B, m, n]."""
        return x[:, self.slots].reshape(b, m // 16, n // 16, 16, 16).transpose(2, 3).reshape(b, m, n)

    def decode_trellis(self, trellis: torch.Tensor, k2: int) -> torch.Tensor:
        """[nb_m, nb_n, 8*k2] int16 -> [nb_m*16, nb_n*16] float32 codewords on device."""
        nb_m, nb_n, _ = trellis.shape
        n_u32 = 4 * k2
        words = trellis.to(self.device).contiguous().view(torch.int32).reshape(-1, n_u32).to(torch.int64) & 0xFFFFFFFF
        pos = torch.arange(1, 257, device=self.device, dtype=torch.int64)
        start_bit = (pos * k2) // 2 - 16
        idx = (start_bit // 32) % n_u32
        win = (((words[:, idx] << 32) | words[:, (idx + 1) % n_u32]) >> (48 - (start_bit % 32))) & 65535
        return self.unpack_tiles(self.book[win], nb_m * 16, nb_n * 16)

    def search_async(
        self,
        x: torch.Tensor,
        gain: torch.Tensor,
        k2: int,
        *,
        codes_out: torch.Tensor | None = None,
        values_out: torch.Tensor | None = None,
        prev: torch.Tensor | None = None,
        cut: int = 0,
        affine: bool = False,
        status: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-span validated trellis search with per-stream workspace and caller-owned status."""
        where = "DeviceEncoderContext.search_async"
        if x.ndim != 2 or x.shape[1] != 256:
            raise ValueError(f"{where}: x must be 2D [T, 256], got {tuple(x.shape)}")
        t_total = int(x.shape[0])
        if gain.ndim != 2 or tuple(gain.shape) != (t_total, 256):
            raise ValueError(f"{where}: gain must be [{t_total}, 256], got {tuple(gain.shape)}")
        xf = x if (x.device == self.device and x.dtype == torch.float32 and x.is_contiguous()
                   and not x.is_neg() and not x.is_conj() and (t_total == 0 or x.data_ptr() % 16 == 0)) else x.to(device=self.device, dtype=torch.float32).contiguous()
        gh = gain if (gain.device == self.device and gain.dtype == torch.float16 and gain.is_contiguous()
                      and not gain.is_neg() and not gain.is_conj() and (t_total == 0 or gain.data_ptr() % 16 == 0)) else gain.to(device=self.device, dtype=torch.float16).contiguous()
        codes = torch.empty((t_total, 256), dtype=torch.int16, device=self.device) if codes_out is None else codes_out
        vals = torch.empty((t_total, 256), dtype=torch.float32, device=self.device) if values_out is None else values_out
        _check_tensor_plain(codes, where, "codes_out", torch.int16, (t_total, 256), self.device, 16)
        _check_tensor_plain(vals, where, "values_out", torch.float32, (t_total, 256), self.device, 16)
        if prev is not None:
            _check_tensor_plain(prev, where, "prev", torch.int16, (t_total, 256), self.device, 16)
        if status is not None:
            _check_tensor_plain(status, where, "status", torch.int32, (1,), self.device, 4)

        step = min(self.max_tiles, t_total) if t_total > 0 else 0
        ws_full = self._ensure_work(step, k2) if step > 0 else self._ensure_work(0, k2)
        writes: list[tuple[str, torch.Tensor, int]] = [
            ("codes_out", codes, codes.numel() * codes.element_size()),
            ("values_out", vals, vals.numel() * vals.element_size()),
            ("work", ws_full, ws_full.numel()),
        ]
        if status is not None:
            writes.append(("status", status, 4))
        reads: list[tuple[str, torch.Tensor, int]] = [
            ("x", xf, xf.numel() * xf.element_size()),
            ("gain", gh, gh.numel() * gh.element_size()),
        ]
        if prev is not None:
            reads.append(("prev", prev, prev.numel() * prev.element_size()))
        # Check FULL spans BEFORE slicing into chunks (prevents shifted-overlap overwrite across chunks!)
        _check_no_overlap(writes, reads, where)

        if t_total == 0:
            return vals, codes
        for s0 in range(0, t_total, self.max_tiles):
            s1 = min(t_total, s0 + self.max_tiles)
            ws = ws_full[:int(self.ws_fn(s1 - s0, k2))]
            p_slice = None if prev is None else prev[s0:s1]
            self.search_fn(xf[s0:s1], gh[s0:s1], k2, codes[s0:s1], vals[s0:s1], ws,
                           prev=p_slice, cut=cut, affine=affine, status=status)
        return vals, codes

    def pack_async(self, codes: torch.Tensor, k2: int, *, status: torch.Tensor | None = None) -> torch.Tensor:
        """Zero-sync wire pack using caller-owned status (or synchronous check if status is None)."""
        flat = codes.reshape(-1, 256).contiguous()
        out = torch.empty((flat.shape[0], 8 * k2), dtype=torch.int16, device=self.device)
        if status is not None:
            _check_tensor_plain(status, "pack_async", "status", torch.int32, (1,), self.device, 4)
        self.pack_fn(flat, k2, out, status=status)
        return out


@dataclass(frozen=True)
class GramFactor:
    """Reusable damped Gram + 16-row block actorder + unit block-lower LDL factor + Schur pivots."""
    h: torch.Tensor               # [K, K] damped Gram (unpermuted)
    lower: torch.Tensor           # [K, K] unit block-lower LDL factor (in active order)
    piv_orig: torch.Tensor        # [K, 1] exact LDL Schur-complement pivot sqrt(diag(B_k B_k^T)) in original row order
    h_diag_raw: torch.Tensor      # [K] undamped Gram diagonal (>= 0)
    silent: bool
    actorder: str
    blk_ord: torch.Tensor | None
    inv_blk_ord: torch.Tensor | None
    row_ix: torch.Tensor | None
    inv_row_ix: torch.Tensor | None


def _unit_block_ldl(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit block-lower LDL factor + Schur-complement pivot diag(B_k B_k^T) for [K, K] or [B, K, K]."""
    if h.ndim == 2:
        m = h.shape[0]
        lower = torch.linalg.cholesky(h).reshape(m, -1, 16)
        blocks = lower.view(m // 16, 16, -1, 16).diagonal(dim1=0, dim2=2).permute(2, 0, 1)
        piv = blocks.square().sum(2).reshape(m, 1)
        lower_u = torch.bmm(lower.transpose(0, 1), torch.linalg.inv(blocks)).transpose(0, 1).reshape(m, m)
        return lower_u, piv
    b, m, _ = h.shape
    nb = m // 16
    lower = torch.linalg.cholesky(h).reshape(b, m, nb, 16)
    blocks = lower.view(b, nb, 16, nb, 16).diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)  # [B, nb, 16, 16]
    piv = blocks.square().sum(3).reshape(b, m, 1)
    inv_blocks = torch.linalg.inv(blocks)
    lower_u = torch.matmul(lower.transpose(1, 2), inv_blocks).transpose(1, 2).reshape(b, m, m)
    return lower_u, piv


def _damp_gram(hf: torch.Tensor, sigma_reg: float) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Compute damped Gram with identical reduction order for both single and batched callers."""
    m = int(hf.shape[0])
    d = hf.diagonal()
    silent = not bool((d > 0).any().item())
    if silent:
        h = torch.eye(m, dtype=torch.float32, device=hf.device)
    else:
        h = hf + sigma_reg * (0.9 * d + 0.1 * d.mean()).diag()
    return h, d, silent


def factor_gram(hess: torch.Tensor, *, sigma_reg: float = SIGMA_REG, actorder: str = "H_sum") -> GramFactor:
    """Factor one input Gram ONCE under IEEE FP32; share across rates and q/k/v or gate/up siblings."""
    if actorder not in ("H_sum", "nat"):
        raise ValueError(f"unsupported actorder {actorder!r}; expected 'H_sum' or 'nat'")
    if sigma_reg <= 0 or not math.isfinite(sigma_reg):
        raise ValueError(f"sigma_reg must be finite positive, got {sigma_reg}")
    with _ieee_matmul_ctx():
        hf, m = _validate_gram(hess, "factor_gram")
        h, d, silent = _damp_gram(hf, sigma_reg)
        if actorder == "nat" or silent:
            lower, piv = _unit_block_ldl(h)
            return GramFactor(h=h, lower=lower, piv_orig=piv.sqrt(), h_diag_raw=d, silent=silent,
                              actorder=actorder, blk_ord=None, inv_blk_ord=None, row_ix=None, inv_row_ix=None)
        score = d.view(m // 16, 16).sum(1)
        blk_ord = torch.argsort(score, descending=False, stable=True)
        inv_blk_ord = torch.argsort(blk_ord)
        row_ix = (blk_ord[:, None] * 16 + torch.arange(16, device=hf.device)[None, :]).reshape(-1)
        inv_row_ix = torch.argsort(row_ix)
        lower, piv = _unit_block_ldl(h[row_ix][:, row_ix])
        piv_orig = piv.sqrt()[inv_row_ix]
        return GramFactor(h=h, lower=lower, piv_orig=piv_orig, h_diag_raw=d, silent=silent,
                          actorder=actorder, blk_ord=blk_ord, inv_blk_ord=inv_blk_ord,
                          row_ix=row_ix, inv_row_ix=inv_row_ix)


def stratified_tile_sample(tile_energy: torch.Tensor, max_tiles: int = GAIN_TILES,
                           k_top: int = GAIN_TOP) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic top-K + midpoint-stratified tail tile selector & stratum weights (zero RNG)."""
    n_tiles = tile_energy.numel()
    dev = tile_energy.device
    if n_tiles <= max_tiles:
        return torch.arange(n_tiles, device=dev), torch.ones(n_tiles, dtype=torch.float64, device=dev)
    k1 = min(k_top, max_tiles // 2)
    k2 = max_tiles - k1
    order = torch.argsort(tile_energy, descending=True, stable=True)
    top_ix = order[:k1]
    rem = order[k1:]
    rem_n = rem.numel()
    pos = ((torch.arange(k2, device=dev, dtype=torch.float64) + 0.5) * (rem_n / k2)).long().clamp_max(rem_n - 1)
    ix = torch.cat([top_ix, rem[pos]])
    w = torch.cat([
        torch.ones(k1, dtype=torch.float64, device=dev),
        torch.full((k2,), float(rem_n) / float(k2), dtype=torch.float64, device=dev),
    ])
    return ix, w


def _axis_p(w: torch.Tensor, live_in: torch.Tensor, live_out: torch.Tensor,
            order: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """One-pass FP64 p-mean scales preserving dead channels as neutral 1 (tile-16 reduction matches chunked)."""
    m, n = int(w.shape[0]), int(w.shape[1])
    nb_n = n // 16
    w64 = w.double()
    v_raw = w64.abs().pow(order).mean(0, keepdim=True).pow(1.0 / order).clamp_min(1e-12)
    v64 = torch.where(live_out[None, :], v_raw, torch.ones_like(v_raw))
    if bool(live_out.any().item()):
        v64 = v64 / v64[:, live_out].mean()
    v32 = v64.float()

    u_tile_sum = (w64 / v32.double()).abs().pow(order).view(m, nb_n, 16).sum(2)
    u_raw = (u_tile_sum.sum(1, keepdim=True) / float(n)).pow(1.0 / order).clamp_min(1e-12)
    u64 = torch.where(live_in[:, None], u_raw, torch.ones_like(u_raw))
    u32 = u64.float()

    live = live_in[:, None] & live_out[None, :]
    live_cnt = int(live_in.sum().item()) * int(live_out.sum().item())
    if live_cnt > 0:
        z_sq = torch.where(live, (w / u32 / v32).double().square(), torch.zeros((m, n), dtype=torch.float64, device=w.device))
        tile_sq = z_sq.view(m, nb_n, 16).sum(dim=(0, 2))
        rms = float((tile_sq.sum() / float(live_cnt)).sqrt().item())
        u32 = torch.where(live_in[:, None], (u32.double() * rms).float(), u32)
    return u32, v32


def balance_store_scales(u: torch.Tensor, v: torch.Tensor,
                         live_in: torch.Tensor, live_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, str]:
    """PQX §6.3 FP64 balancing -> FP16 if feasible, else BF16; checks finiteness, sign, zero mask, normal range."""
    li = live_in.flatten()
    lo = live_out.flatten()
    has_in = bool(li.any().item())
    has_out = bool(lo.any().item())
    if has_in != has_out:
        raise ValueError("inconsistent live_in / live_out masks: one axis is empty while the other is live")
    u64 = torch.where(li, u.double().flatten(), 0.0)
    v64 = torch.where(lo, v.double().flatten(), 0.0)
    if not (bool(torch.isfinite(u64).all().item()) and bool(torch.isfinite(v64).all().item())):
        raise ValueError("nonfinite scales")
    if not (torch.equal(u64 != 0, li) and torch.equal(v64 != 0, lo)):
        raise ValueError("zero scale on live channel or nonzero on dead channel")

    if not has_in:
        return torch.zeros_like(u64, dtype=torch.float16), torch.zeros_like(v64, dtype=torch.float16), "fp16"

    def _ok(s, ref, live, lo_v, hi_v):
        sd = s.double()
        return bool(torch.isfinite(sd).all() and torch.equal(sd != 0, live)
                    and torch.equal(torch.sign(sd), torch.sign(ref))
                    and ((sd[live].abs() >= lo_v) & (sd[live].abs() <= hi_v)).all())

    a_abs, b_abs = u64[li].abs(), v64[lo].abs()
    a_min, a_max = float(a_abs.min().item()), float(a_abs.max().item())
    b_min, b_max = float(b_abs.min().item()), float(b_abs.max().item())
    lo_a = max(FP16_NORMAL_MIN / a_min, b_max / FP16_MAX)
    hi_a = min(FP16_MAX / a_max, b_min / FP16_NORMAL_MIN)
    if lo_a <= hi_a:
        alpha = min(max(math.sqrt(b_max / a_max), lo_a), hi_a)
        su, sv = (u64 * alpha).half(), (v64 / alpha).half()
        if _ok(su, u64, li, FP16_NORMAL_MIN, FP16_MAX) and _ok(sv, v64, lo, FP16_NORMAL_MIN, FP16_MAX):
            return su, sv, "fp16"

    su, sv = u64.bfloat16(), v64.bfloat16()
    if not (_ok(su, u64, li, BF16_NORMAL_MIN, BF16_MAX) and _ok(sv, v64, lo, BF16_NORMAL_MIN, BF16_MAX)):
        raise ValueError("live scale outside BF16 normal range")
    return su, sv, "bf16"


def _render_q(z_out: torch.Tensor, su: torch.Tensor, sv: torch.Tensor, scale_dtype: str) -> torch.Tensor:
    q = z_out * su.float()[:, None] * sv.float()[None, :]
    return q.half().float() if scale_dtype == "fp16" else q


def _tile16_full_h_quad(mat: torch.Tensor, h: torch.Tensor, *, block_cols: int = PROXY_BLOCK_COLS) -> torch.Tensor:
    """Per-16-column-tile FP64 quadratic sums tr_tile(mat^T h mat) with fixed col-block GEMM order."""
    m, n = int(mat.shape[0]), int(mat.shape[1])
    nb_n = n // 16
    tile_acc = torch.empty(nb_n, dtype=torch.float64, device=mat.device)
    for c0 in range(0, n, block_cols):
        c1 = min(n, c0 + block_cols)
        mc = mat[:, c0:c1]
        hc = h @ mc
        tile_acc[c0 // 16:c1 // 16] = (mc * hc).double().view(m, (c1 - c0) // 16, 16).sum(dim=(0, 2))
    return tile_acc


def _full_h_weighted_loss(q: torch.Tensor, w: torch.Tensor, h: torch.Tensor, p_eff: torch.Tensor) -> float:
    dw = (q - w) * p_eff.sqrt()
    val = float(_tile16_full_h_quad(dw, h).sum().item())
    if not math.isfinite(val):
        raise RuntimeError("nonfinite full-H proxy loss")
    return val


def _wire_proxy_loss(z_out: torch.Tensor, w: torch.Tensor, h: torch.Tensor,
                     su: torch.Tensor, sv: torch.Tensor) -> float:
    ew = w - z_out * su.float()[:, None] * sv.float()[None, :]
    val = float(_tile16_full_h_quad(ew, h).sum().item())
    if not math.isfinite(val):
        raise RuntimeError("nonfinite wire proxy")
    return val


def _diag_weighted_loss(q: torch.Tensor, w: torch.Tensor, gref: torch.Tensor) -> float:
    m, n = int(w.shape[0]), int(w.shape[1])
    tile_acc = ((q - w) * gref).double().square().view(m, n // 16, 16).sum(dim=(0, 2))
    val = float(tile_acc.sum().item())
    if not math.isfinite(val):
        raise RuntimeError("nonfinite diagonal refit loss")
    return val


def _refit_diag_quadratic(
    w: torch.Tensor,
    z_out: torch.Tensor,
    a_in: torch.Tensor,
    p_eff: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    live_in: torch.Tensor,
    live_out: torch.Tensor,
    passes: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """M1-A FP64 diagonal (a^2, p) conditional quadratic refit (u then v) with strict post-cast acceptance."""
    su1, sv1, dt1 = balance_store_scales(u, v, live_in, live_out)
    if not bool(live_in.any().item()) or passes <= 0:
        return su1, sv1, dt1
    gref = a_in * p_eff.sqrt()
    loss1 = _diag_weighted_loss(_render_q(z_out, su1, sv1, dt1), w, gref)

    m, n = int(w.shape[0]), int(w.shape[1])
    nb_n = n // 16
    h_w = a_in.double().square()
    p_w = p_eff.double()
    wt = w.double()
    zt = z_out.double()
    u_cur = torch.where(live_in[:, None], su1.double()[:, None], torch.zeros((m, 1), dtype=torch.float64, device=w.device))
    v_cur = torch.where(live_out[None, :], sv1.double()[None, :], torch.zeros((1, n), dtype=torch.float64, device=w.device))

    for _ in range(passes):
        b1 = zt * v_cur
        num_u = (b1 * wt * p_w).view(m, nb_n, 16).sum(2).sum(1, keepdim=True)
        den_u = (b1.square() * p_w).view(m, nb_n, 16).sum(2).sum(1, keepdim=True)
        r_u = num_u / torch.where(den_u > 0, den_u, torch.ones_like(den_u))
        u_cand = r_u.clamp(BF16_NORMAL_MIN, BF16_MAX)
        u_cur = torch.where(live_in[:, None] & (den_u > 0) & (num_u > 0) & torch.isfinite(r_u), u_cand, u_cur)
        u_cur = torch.where(live_in[:, None], u_cur, torch.zeros_like(u_cur))

        b2 = zt * u_cur
        num_v = (b2 * wt * h_w).sum(0, keepdim=True)
        den_v = (b2.square() * h_w).sum(0, keepdim=True)
        r_v = num_v / torch.where(den_v > 0, den_v, torch.ones_like(den_v))
        v_cand = r_v.clamp(BF16_NORMAL_MIN, BF16_MAX)
        v_cur = torch.where(live_out[None, :] & (den_v > 0) & (num_v > 0) & torch.isfinite(r_v), v_cand, v_cur)
        v_cur = torch.where(live_out[None, :], v_cur, torch.zeros_like(v_cur))

    try:
        su2, sv2, dt2 = balance_store_scales(u_cur, v_cur, live_in, live_out)
    except ValueError:
        return su1, sv1, dt1
    loss2 = _diag_weighted_loss(_render_q(z_out, su2, sv2, dt2), w, gref)
    if loss2 < loss1:
        return su2, sv2, dt2
    return su1, sv1, dt1


def _refit_full_h_cholesky(
    w: torch.Tensor,
    z_out: torch.Tensor,
    h: torch.Tensor,
    p_eff: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    live_in: torch.Tensor,
    live_out: torch.Tensor,
    passes: int = 2,
    *,
    block_cols: int = PROXY_BLOCK_COLS,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Exact alternating least squares minimizing tr((Q - W)^T H (Q - W) diag(p_eff)) via SPD Cholesky.
    Uses fixed column-block accumulation matching `encode_utq_linear_chunked` for bit-exact parity.
    Strictly accepts refit scales ONLY if post-cast full-H loss decreases (ties keep initial scales).
    """
    su1, sv1, dt1 = balance_store_scales(u, v, live_in, live_out)
    if not bool(live_in.any().item()) or passes <= 0:
        return su1, sv1, dt1
    loss1 = _full_h_weighted_loss(_render_q(z_out, su1, sv1, dt1), w, h, p_eff)

    m, n = int(w.shape[0]), int(w.shape[1])
    u_cur = torch.where(live_in[:, None], u, torch.zeros_like(u))
    v_cur = torch.where(live_out[None, :], v, torch.zeros_like(v))
    p_flat = p_eff.reshape(1, -1)
    dead_in = ~live_in
    has_dead_in = bool(dead_in.any().item())

    for _ in range(passes):
        A = torch.zeros((m, m), dtype=torch.float32, device=w.device)
        rhs = torch.zeros((m, 1), dtype=torch.float32, device=w.device)
        for c0 in range(0, n, block_cols):
            c1 = min(n, c0 + block_cols)
            wc = w[:, c0:c1]
            z_c = z_out[:, c0:c1]
            hw_c = h @ wc
            zu = z_c * u_cur
            num = (zu * hw_c).sum(0, dtype=torch.float64)
            den = (zu * (h @ zu)).sum(0, dtype=torch.float64)
            safe_den = torch.where(den > 0, den, torch.ones_like(den))
            v_cand = (num / safe_den).float()
            lo_c = live_out[c0:c1]
            vc_new = torch.where(lo_c & (den > 0) & (num > 0), v_cand, v_cur[0, c0:c1])
            vc_new = torch.where(lo_c, vc_new, torch.zeros_like(vc_new))
            v_cur[0, c0:c1] = vc_new

            zv = z_c * vc_new[None, :]
            zvp = zv * p_flat[:, c0:c1]
            rhs.add_((zvp * hw_c).sum(1, keepdim=True))
            A.add_(zvp @ zv.T)

        A.mul_(h)
        A.add_(A.T.clone()).mul_(0.5)
        if has_dead_in:
            A[dead_in, :] = 0.0
            A[:, dead_in] = 0.0
            A[dead_in, dead_in] = 1.0
            rhs[dead_in] = 0.0
        L_c, info = torch.linalg.cholesky_ex(A)
        if int(info.item()) == 0:
            del A
            solved = torch.cholesky_solve(rhs, L_c)
            del L_c
        else:
            del L_c
            solved = torch.linalg.lstsq(A, rhs).solution
            del A
        u_cur = torch.where(live_in[:, None] & torch.isfinite(solved) & (solved > 0), solved, u_cur)
        u_cur = torch.where(live_in[:, None], u_cur, torch.zeros_like(u_cur))
        del solved, rhs

    try:
        su2, sv2, dt2 = balance_store_scales(u_cur, v_cur, live_in, live_out)
    except ValueError:
        return su1, sv1, dt1
    loss2 = _full_h_weighted_loss(_render_q(z_out, su2, sv2, dt2), w, h, p_eff)
    if loss2 < loss1:
        return su2, sv2, dt2
    return su1, sv1, dt1


def _encode_zero_operator(
    ctx: DeviceEncoderContext,
    m: int,
    n: int,
    rate: int | float,
    k2: int,
    status: torch.Tensor,
    target_dev: torch.device | None = None,
    arm: str = DEFAULT_ARM,
) -> "FastUtqEncoded":
    """Encode an exact all-zero [N, K] operator with valid rings, zero FP16 scales, and zero proxy."""
    t_cnt = (m // 16) * (n // 16)
    z_in = torch.zeros((t_cnt, 256), dtype=torch.float32, device=ctx.device)
    g_in = torch.ones((t_cnt, 256), dtype=torch.float16, device=ctx.device)
    _, codes = ctx.search_async(z_in, g_in, k2, status=status)
    trellis = ctx.pack_async(codes, k2, status=status).view(m // 16, n // 16, 8 * k2)
    ctx.verify_status(status, "_encode_zero_operator")
    dst = ctx.device if target_dev is None else target_dev
    return FastUtqEncoded(
        rate=rate,
        tensors={
            "ext.trellis": trellis.to(dst),
            "utq1": ctx.marker_cpu.clone(),
            "su": torch.zeros(m, dtype=torch.float16, device=dst),
            "sv": torch.zeros(n, dtype=torch.float16, device=dst),
        },
        scale_dtype="fp16",
        proxy_error=0.0,
        wire_proxy_error=0.0,
        scalar=1.0,
        arm=arm,
    )


@dataclass(frozen=True)
class FastUtqEncoded:
    rate: int | float
    tensors: dict[str, torch.Tensor]
    scale_dtype: str
    proxy_error: float            # Output-Fisher-weighted full-H loss on rendered weights
    wire_proxy_error: float       # Unweighted FP32 wire proxy matching atgq_encode.py:314-315
    scalar: float
    arm: str = DEFAULT_ARM


@dataclass(frozen=True)
class PreFeedbackState:
    """Pre-feedback initialization state exposed for exact serial vs chunked parity verification."""
    live_in: torch.Tensor
    live_out: torch.Tensor
    a_in: torch.Tensor
    u_init: torch.Tensor          # [K, 1] before grid scalar
    v_init: torch.Tensor          # [1, N]
    u: torch.Tensor               # [K, 1] after grid scalar & optional cover
    u_eff: torch.Tensor           # [K, 1] dead rows masked to 0
    v_eff: torch.Tensor           # [1, N] dead cols masked to 0
    ix_s: torch.Tensor
    str_w: torch.Tensor
    sample: torch.Tensor          # [ns, 256] packed z0 sample tiles
    physical: torch.Tensor        # [ns, 256] packed physical gain sample tiles
    g_s: torch.Tensor             # [ns, 256] normalized sample tile gains
    scalar: float


def _a_in_from_factor(gram_factor: GramFactor, gain_src: str, device: torch.device) -> torch.Tensor:
    if gain_src == "piv":
        return gram_factor.piv_orig.to(device)
    d = gram_factor.h_diag_raw.to(device)
    m = int(d.shape[0])
    return torch.ones((m, 1), dtype=torch.float32, device=device) if gram_factor.silent else d.sqrt()[:, None]


def _tile_gains_slice(
    ctx: DeviceEncoderContext,
    gp_slice: torch.Tensor,
    up_eff_slice: torch.Tensor,
    v_eff_slice: torch.Tensor,
    gain_floor: float,
) -> torch.Tensor:
    """Compute normalized [nb_m, nb_nc, 256] main-pass tile gains for a column slice."""
    m_s, n_s = int(gp_slice.shape[0]), int(gp_slice.shape[1])
    phys = ctx.pack_tiles(gp_slice * up_eff_slice * v_eff_slice)
    return (phys / phys.amax(1, keepdim=True).clamp_min(1e-30)).clamp_min(gain_floor).view(m_s // 16, n_s // 16, 256)


def _prepare_pre_feedback_serial(
    ctx: DeviceEncoderContext,
    w: torch.Tensor,
    gram_factor: GramFactor,
    p_eff: torch.Tensor,
    k2: int,
    status: torch.Tensor,
    *,
    gain_src: str,
    order: int,
    gain_floor: float,
    cover: str,
) -> PreFeedbackState:
    """Compute serial pre-feedback scales, stratified sample tiles, gain grid scalar, and cover."""
    m, n = int(w.shape[0]), int(w.shape[1])
    nb_n = n // 16
    live_in, live_out = (w != 0).any(1), (w != 0).any(0)
    a_in = _a_in_from_factor(gram_factor, gain_src, ctx.device)
    gref = a_in * p_eff.sqrt()

    u_init, v_init = _axis_p(w, live_in, live_out, order=order)
    u_eff0 = torch.where(live_in[:, None], u_init, torch.zeros_like(u_init))
    v_eff = torch.where(live_out[None, :], v_init, torch.zeros_like(v_init))
    live_mask = live_in[:, None] & live_out[None, :]
    live_cnt = int(live_in.sum().item()) * int(live_out.sum().item())

    z0_mat = torch.where(live_mask, w / u_init / v_init, torch.zeros_like(w))
    z0 = ctx.pack_tiles(z0_mat)
    phys0 = ctx.pack_tiles(gref * u_eff0 * v_eff)
    ix_s, str_w = stratified_tile_sample(phys0.double().square().sum(1), max_tiles=GAIN_TILES, k_top=GAIN_TOP)
    z0_tile_sq = z0_mat.double().square().view(m, nb_n, 16).sum(dim=(0, 2))
    z0_rms = float((z0_tile_sq.sum() / float(live_cnt)).sqrt().item())
    grid = ctx.gains_t * (z0_rms / ctx.book_rms)
    sample = z0[ix_s]
    physical = phys0[ix_s]
    g_s = (physical / physical.amax(1, keepdim=True).clamp_min(1e-30)).clamp_min(gain_floor)
    y_s, _ = ctx.search_async(
        (sample / grid).reshape(-1, 256),
        g_s.expand(len(GAINS), -1, -1).reshape(-1, 256),
        k2,
        status=status,
    )
    tile_err = ((sample - y_s.view(len(GAINS), -1, 256) * grid) * physical).double().square().sum(2)
    scalar_t = grid[(tile_err * str_w[None, :]).sum(1).argmin()].squeeze()
    u = torch.where(live_in[:, None], u_init * scalar_t, u_init)

    if cover == "select":
        gref_sq_mean = float((a_in.double().square().mean() * p_eff.double().mean()).item())
        req = torch.maximum(w / ctx.book_lo, w / ctx.book_hi) / v_init
        req = req.masked_fill((a_in.square() * p_eff) < gref_sq_mean, 0.0)
        u = torch.where(live_in[:, None], torch.maximum(u, req.amax(1, keepdim=True) / COVERAGE_MARGIN), u)

    u_eff = torch.where(live_in[:, None], u, torch.zeros_like(u))
    return PreFeedbackState(
        live_in=live_in,
        live_out=live_out,
        a_in=a_in,
        u_init=u_init,
        v_init=v_init,
        u=u,
        u_eff=u_eff,
        v_eff=v_eff,
        ix_s=ix_s,
        str_w=str_w,
        sample=sample,
        physical=physical,
        g_s=g_s,
        scalar=float(scalar_t.item()),
    )


def _prepare_pre_feedback_chunked(
    ctx: DeviceEncoderContext,
    weight: torch.Tensor,
    gram_factor: GramFactor,
    p_full: torch.Tensor,
    k2: int,
    status: torch.Tensor,
    *,
    col_chunk: int,
    gain_src: str,
    order: int,
    gain_floor: float,
    cover: str,
) -> PreFeedbackState | None:
    """Compute column-chunked pre-feedback state with identical tile-16 FP64 reductions to serial.
    Returns None if the weight operator is all-zero.
    """
    n, m = int(weight.shape[0]), int(weight.shape[1])
    nb_m, nb_n = m // 16, n // 16
    a_in = _a_in_from_factor(gram_factor, gain_src, ctx.device)

    # Pass 1a: finite check, live masks, and exact FP64 per-column v scales
    live_in = torch.zeros(m, dtype=torch.bool, device=ctx.device)
    live_out = torch.zeros(n, dtype=torch.bool, device=ctx.device)
    v_full64 = torch.ones((1, n), dtype=torch.float64, device=ctx.device)
    for c0 in range(0, n, col_chunk):
        c1 = min(n, c0 + col_chunk)
        wc = weight[c0:c1].detach().to(device=ctx.device, dtype=torch.float32).T
        if not bool(torch.isfinite(wc).all().item()):
            raise ValueError("encode_utq_linear_chunked: nonfinite weight")
        live_in |= (wc != 0).any(1)
        lo_c = (wc != 0).any(0)
        live_out[c0:c1] = lo_c
        vc = wc.double().abs().pow(order).mean(0, keepdim=True).pow(1.0 / order).clamp_min(1e-12)
        v_full64[:, c0:c1] = torch.where(lo_c[None, :], vc, torch.ones_like(vc))

    if not bool(live_in.any().item()) or not bool(live_out.any().item()):
        return None

    v_full64 = v_full64 / v_full64[:, live_out].mean()
    v_init = v_full64.float()
    del v_full64

    # Pass 1b: exact tile-16 FP64 per-input-row u scales & live RMS (matches _axis_p reduction order)
    u_tile_sum = torch.empty((m, nb_n), dtype=torch.float64, device=ctx.device)
    for c0 in range(0, n, col_chunk):
        c1 = min(n, c0 + col_chunk)
        b0, b1 = c0 // 16, c1 // 16
        wc = weight[c0:c1].detach().to(device=ctx.device, dtype=torch.float32).T
        u_tile_sum[:, b0:b1] = (wc.double() / v_init[:, c0:c1].double()).abs().pow(order).view(m, b1 - b0, 16).sum(2)
    u_raw = (u_tile_sum.sum(1, keepdim=True) / float(n)).pow(1.0 / order).clamp_min(1e-12)
    u_init = torch.where(live_in[:, None], u_raw, torch.ones_like(u_raw)).float()
    del u_tile_sum

    live_tile_sq = torch.empty(nb_n, dtype=torch.float64, device=ctx.device)
    live_cnt = int(live_in.sum().item()) * int(live_out.sum().item())
    for c0 in range(0, n, col_chunk):
        c1 = min(n, c0 + col_chunk)
        b0, b1 = c0 // 16, c1 // 16
        wc = weight[c0:c1].detach().to(device=ctx.device, dtype=torch.float32).T
        zc = wc / u_init / v_init[:, c0:c1]
        mask = live_in[:, None] & live_out[None, c0:c1]
        z_sq = torch.where(mask, zc.double().square(), torch.zeros((m, c1 - c0), dtype=torch.float64, device=ctx.device))
        live_tile_sq[b0:b1] = z_sq.view(m, b1 - b0, 16).sum(dim=(0, 2))
    rms = float((live_tile_sq.sum() / float(live_cnt)).sqrt().item())
    u_init = torch.where(live_in[:, None], (u_init.double() * rms).float(), u_init)
    del live_tile_sq

    # Pass 1c: exact tile energies, tile-16 z0 RMS, & stratified sample gather
    u_eff0 = torch.where(live_in[:, None], u_init, torch.zeros_like(u_init))
    v_eff = torch.where(live_out[None, :], v_init, torch.zeros_like(v_init))
    tile_e = torch.empty((nb_m, nb_n), dtype=torch.float64, device=ctx.device)
    z0_tile_sq = torch.empty(nb_n, dtype=torch.float64, device=ctx.device)
    for c0 in range(0, n, col_chunk):
        c1 = min(n, c0 + col_chunk)
        b0, b1 = c0 // 16, c1 // 16
        wc = weight[c0:c1].detach().to(device=ctx.device, dtype=torch.float32).T
        lm_c = live_in[:, None] & live_out[None, c0:c1]
        zc = torch.where(lm_c, wc / u_init / v_init[:, c0:c1], torch.zeros_like(wc))
        z0_tile_sq[b0:b1] = zc.double().square().view(m, b1 - b0, 16).sum(dim=(0, 2))
        gref_c = a_in * p_full[:, c0:c1].sqrt()
        pc = ctx.pack_tiles(gref_c * u_eff0 * v_eff[:, c0:c1])
        tile_e[:, b0:b1] = pc.double().square().sum(1).view(nb_m, b1 - b0)

    ix_s, str_w = stratified_tile_sample(tile_e.reshape(-1), max_tiles=GAIN_TILES, k_top=GAIN_TOP)
    bm_s = ix_s // nb_n
    bn_s = ix_s % nb_n
    ns = ix_s.numel()
    sample = torch.empty((ns, 256), dtype=torch.float32, device=ctx.device)
    physical = torch.empty((ns, 256), dtype=torch.float32, device=ctx.device)
    for c0 in range(0, n, col_chunk):
        c1 = min(n, c0 + col_chunk)
        b0, b1 = c0 // 16, c1 // 16
        sel = (bn_s >= b0) & (bn_s < b1)
        if not bool(sel.any().item()):
            continue
        wc = weight[c0:c1].detach().to(device=ctx.device, dtype=torch.float32).T
        lm_c = live_in[:, None] & live_out[None, c0:c1]
        zc = torch.where(lm_c, wc / u_init / v_init[:, c0:c1], torch.zeros_like(wc))
        z_tiles = ctx.pack_tiles(zc).view(nb_m, b1 - b0, 256)
        gref_c = a_in * p_full[:, c0:c1].sqrt()
        p_tiles = ctx.pack_tiles(gref_c * u_eff0 * v_eff[:, c0:c1]).view(nb_m, b1 - b0, 256)
        sample[sel] = z_tiles[bm_s[sel], bn_s[sel] - b0]
        physical[sel] = p_tiles[bm_s[sel], bn_s[sel] - b0]

    z0_rms = float((z0_tile_sq.sum() / float(live_cnt)).sqrt().item())
    grid = ctx.gains_t * (z0_rms / ctx.book_rms)
    g_s = (physical / physical.amax(1, keepdim=True).clamp_min(1e-30)).clamp_min(gain_floor)
    y_s, _ = ctx.search_async(
        (sample / grid).reshape(-1, 256),
        g_s.expand(len(GAINS), -1, -1).reshape(-1, 256),
        k2,
        status=status,
    )
    tile_err = ((sample - y_s.view(len(GAINS), -1, 256) * grid) * physical).double().square().sum(2)
    scalar_t = grid[(tile_err * str_w[None, :]).sum(1).argmin()].squeeze()
    u = torch.where(live_in[:, None], u_init * scalar_t, u_init)

    if cover == "select":
        gref_sq_mean = float((a_in.double().square().mean() * p_full.double().mean()).item())
        req_max = torch.zeros((m, 1), dtype=torch.float32, device=ctx.device)
        for c0 in range(0, n, col_chunk):
            c1 = min(n, c0 + col_chunk)
            wc = weight[c0:c1].detach().to(device=ctx.device, dtype=torch.float32).T
            req = torch.maximum(wc / ctx.book_lo, wc / ctx.book_hi) / v_init[:, c0:c1]
            req = req.masked_fill((a_in.square() * p_full[:, c0:c1]) < gref_sq_mean, 0.0)
            req_max = torch.maximum(req_max, req.amax(1, keepdim=True))
        u = torch.where(live_in[:, None], torch.maximum(u, req_max / COVERAGE_MARGIN), u)

    u_eff = torch.where(live_in[:, None], u, torch.zeros_like(u))
    return PreFeedbackState(
        live_in=live_in,
        live_out=live_out,
        a_in=a_in,
        u_init=u_init,
        v_init=v_init,
        u=u,
        u_eff=u_eff,
        v_eff=v_eff,
        ix_s=ix_s,
        str_w=str_w,
        sample=sample,
        physical=physical,
        g_s=g_s,
        scalar=float(scalar_t.item()),
    )


def encode_utq_linear_fast(
    ctx: DeviceEncoderContext,
    weight: torch.Tensor,
    gram_factor: GramFactor,
    rate: int | float,
    *,
    arm: str = DEFAULT_ARM,
    p_out: torch.Tensor | None = None,
    p_damp: float | None = None,
    gain_src: str | None = None,
    order: int = 6,
    beta: float = 0.5,
    gain_floor: float | None = None,
    cover: str = "none",
    refit_mode: str | None = None,
    refit_passes: int | None = None,
) -> FastUtqEncoded:
    """Fast zero-sync single-Linear UTQ1 encode using pre-factored shared GramFactor.

    Defaults to production arm='m1_a' (M2 P1-4); pass arm='m1_c' for the gated full-H candidate.
    """
    k2 = k2_of(rate)
    eff_p_damp, eff_gain_src, eff_gain_floor, eff_refit_mode, eff_refit_passes = _resolve_arm_params(
        arm, p_damp=p_damp, gain_src=gain_src, gain_floor=gain_floor,
        refit_mode=refit_mode, refit_passes=refit_passes,
    )
    if cover not in ("none", "select"):
        raise ValueError(f"unsupported cover {cover!r}; expected 'none' or 'select'")
    if not (math.isfinite(beta) and beta >= 0.0):
        raise ValueError(f"beta must be finite nonnegative, got {beta}")

    with _ieee_matmul_ctx():
        w, m, n = _validate_weight(weight, ctx.device, "encode_utq_linear_fast")
        if gram_factor.h.shape != (m, m):
            raise ValueError(f"GramFactor shape {tuple(gram_factor.h.shape)} != weight K={m}")
        _, p_eff = _validate_p_out(p_out, n, ctx.device, eff_p_damp, "encode_utq_linear_fast")
        status = ctx.alloc_status()
        live_in, live_out = (w != 0).any(1), (w != 0).any(0)
        if not bool(live_in.any().item()) or not bool(live_out.any().item()):
            return _encode_zero_operator(ctx, m, n, rate, k2, status, arm=arm)

        pre = _prepare_pre_feedback_serial(
            ctx, w, gram_factor, p_eff, k2, status,
            gain_src=eff_gain_src, order=order, gain_floor=eff_gain_floor, cover=cover,
        )
        gref = pre.a_in * p_eff.sqrt()
        row_ix = gram_factor.row_ix
        if row_ix is not None:
            wp, up, up_eff, gp, lip = w[row_ix], pre.u[row_ix], pre.u_eff[row_ix], gref[row_ix], pre.live_in[row_ix]
        else:
            wp, up, up_eff, gp, lip = w, pre.u, pre.u_eff, gref, pre.live_in
        b_p = _tile_gains_slice(ctx, gp, up_eff, pre.v_eff, eff_gain_floor)

        L = gram_factor.lower.to(ctx.device)
        errors = torch.zeros_like(wp)
        z_p = torch.empty_like(wp)
        codes_p = torch.empty((m // 16, n // 16, 256), dtype=torch.int16, device=ctx.device)
        vals_buf = torch.empty((n // 16, 256), dtype=torch.float32, device=ctx.device)
        for i in range(m - 16, -1, -16):
            bi = i // 16
            t = wp[i:i + 16] + beta * (L[i + 16:, i:i + 16].T @ errors[i + 16:]) if (beta > 0 and i + 16 < m) else wp[i:i + 16]
            live_st = lip[i:i + 16, None] & pre.live_out[None, :]
            t_masked = torch.where(live_st, t / up[i:i + 16] / pre.v_init, torch.zeros_like(t))
            y_st, _ = ctx.search_async(ctx.pack_tiles(t_masked), b_p[bi], k2,
                                       codes_out=codes_p[bi], values_out=vals_buf, status=status)
            z_st = ctx.unpack_tiles(y_st, 16, n)
            z_p[i:i + 16] = z_st
            # Dead rows/cols have wp == 0 and up_eff * v_eff == 0 -> EXACTLY zero error feedback!
            errors[i:i + 16] = wp[i:i + 16] - z_st * up_eff[i:i + 16] * pre.v_eff

        if gram_factor.inv_blk_ord is not None:
            codes = codes_p[gram_factor.inv_blk_ord].contiguous()
            z_out = z_p[gram_factor.inv_row_ix].contiguous()
        else:
            codes = codes_p.contiguous()
            z_out = z_p.contiguous()

        trellis = ctx.pack_async(codes, k2, status=status).view(m // 16, n // 16, 8 * k2)
        ctx.verify_status(status, "encode_utq_linear_fast")

        h_dev = gram_factor.h.to(ctx.device)
        if eff_refit_mode == "diag":
            su, sv, scale_dtype = _refit_diag_quadratic(
                w, z_out, pre.a_in, p_eff, pre.u, pre.v_init, pre.live_in, pre.live_out, passes=eff_refit_passes,
            )
        else:
            su, sv, scale_dtype = _refit_full_h_cholesky(
                w, z_out, h_dev, p_eff, pre.u, pre.v_init, pre.live_in, pre.live_out, passes=eff_refit_passes,
            )
        q_rend = _render_q(z_out, su, sv, scale_dtype)
        proxy = _full_h_weighted_loss(q_rend, w, h_dev, p_eff)
        wire_proxy = _wire_proxy_loss(z_out, w, h_dev, su, sv)

    return FastUtqEncoded(
        rate=rate,
        tensors={"ext.trellis": trellis, "utq1": ctx.marker_cpu.clone(), "su": su, "sv": sv},
        scale_dtype=scale_dtype,
        proxy_error=proxy,
        wire_proxy_error=wire_proxy,
        scalar=pre.scalar,
        arm=arm,
    )


def encode_utq_moe_batch(
    ctx: DeviceEncoderContext,
    weights: Sequence[torch.Tensor],
    grams: Sequence[torch.Tensor],
    rate: int | float,
    *,
    arm: str = DEFAULT_ARM,
    p_outs: Sequence[torch.Tensor | None] | None = None,
    p_damp: float | None = None,
    gain_src: str | None = None,
    sigma_reg: float = SIGMA_REG,
    order: int = 6,
    beta: float = 0.5,
    gain_floor: float | None = None,
    cover: str = "none",
    actorder: str = "H_sum",
    refit_mode: str | None = None,
    refit_passes: int | None = None,
) -> list[FastUtqEncoded]:
    """B1 Lockstep MoE batch encoder: runs E identically shaped [N, K] experts in lockstep per stripe.

    Defaults to production arm='m1_a' (M2 P1-4); handles all-zero experts, silent-Gram experts,
    and mixed dead rows/columns cleanly while matching `encode_utq_linear_fast` bit-for-bit on every expert.
    """
    e_cnt = len(weights)
    if len(grams) != e_cnt:
        raise ValueError(f"weights ({e_cnt}) and grams ({len(grams)}) length mismatch")
    if p_outs is not None and len(p_outs) != e_cnt:
        raise ValueError(f"p_outs ({len(p_outs)}) and weights ({e_cnt}) length mismatch")
    k2 = k2_of(rate)
    eff_p_damp, eff_gain_src, eff_gain_floor, eff_refit_mode, eff_refit_passes = _resolve_arm_params(
        arm, p_damp=p_damp, gain_src=gain_src, gain_floor=gain_floor,
        refit_mode=refit_mode, refit_passes=refit_passes,
    )
    if actorder not in ("H_sum", "nat"):
        raise ValueError(f"unsupported actorder {actorder!r}")
    if cover not in ("none", "select"):
        raise ValueError(f"unsupported cover {cover!r}; expected 'none' or 'select'")
    if sigma_reg <= 0 or not math.isfinite(sigma_reg):
        raise ValueError(f"sigma_reg must be finite positive, got {sigma_reg}")
    if not (math.isfinite(beta) and beta >= 0.0):
        raise ValueError(f"beta must be finite nonnegative, got {beta}")
    if e_cnt == 0:
        return []

    with _ieee_matmul_ctx():
        # Validate every weight, Gram, and p_out up front
        w_list: list[torch.Tensor] = []
        g_list: list[torch.Tensor] = []
        p_eff_list: list[torch.Tensor] = []
        m = n = -1
        for idx in range(e_cnt):
            wi, mi, ni = _validate_weight(weights[idx], ctx.device, f"encode_utq_moe_batch[{idx}]")
            if m < 0:
                m, n = mi, ni
            elif (mi, ni) != (m, n):
                raise ValueError(f"encode_utq_moe_batch: expert {idx} shape {(ni, mi)} != {(n, m)}")
            gi, mg = _validate_gram(grams[idx].to(ctx.device), f"encode_utq_moe_batch[{idx}]")
            if mg != m:
                raise ValueError(f"encode_utq_moe_batch: expert {idx} Gram K={mg} != {m}")
            _, pe = _validate_p_out(None if p_outs is None else p_outs[idx], n, ctx.device, eff_p_damp, f"encode_utq_moe_batch[{idx}]")
            w_list.append(wi)
            g_list.append(gi)
            p_eff_list.append(pe)

        status = ctx.alloc_status()
        out_results: list[FastUtqEncoded | None] = [None] * e_cnt
        active_indices: list[int] = []
        for idx in range(e_cnt):
            li = (w_list[idx] != 0).any(1)
            lo = (w_list[idx] != 0).any(0)
            if not bool(li.any().item()) or not bool(lo.any().item()):
                out_results[idx] = _encode_zero_operator(ctx, m, n, rate, k2, ctx.alloc_status(), arm=arm)
            else:
                active_indices.append(idx)

        if not active_indices:
            return [r for r in out_results if r is not None]

        ae = len(active_indices)
        nb_m, nb_n = m // 16, n // 16
        w_all = torch.stack([w_list[i] for i in active_indices], dim=0)             # [AE, K, N]
        p_all = torch.stack([p_eff_list[i] for i in active_indices], dim=0)         # [AE, 1, N]

        # Damp each active expert via _damp_gram to match factor_gram reduction order bit-for-bit
        h_damped_list, d_raw_list, silent_list = [], [], []
        for idx in active_indices:
            hd, dr, sil = _damp_gram(g_list[idx], sigma_reg)
            h_damped_list.append(hd)
            d_raw_list.append(dr)
            silent_list.append(sil)
        h_damped = torch.stack(h_damped_list, dim=0)                                # [AE, K, K]
        d_raw = torch.stack(d_raw_list, dim=0)                                      # [AE, K]
        silent = torch.tensor(silent_list, dtype=torch.bool, device=ctx.device)     # [AE]

        if actorder == "H_sum":
            score = d_raw.view(ae, nb_m, 16).sum(2)
            blk_ord = torch.argsort(score, dim=1, descending=False, stable=True)
            inv_blk_ord = torch.argsort(blk_ord, dim=1)
            row_ix = (blk_ord[:, :, None] * 16 + torch.arange(16, device=ctx.device)[None, None, :]).reshape(ae, m)
            inv_row_ix = torch.argsort(row_ix, dim=1)
            if bool(silent.any().item()):
                id_b = torch.arange(nb_m, device=ctx.device)[None].expand(ae, -1)
                id_r = torch.arange(m, device=ctx.device)[None].expand(ae, -1)
                blk_ord = torch.where(silent[:, None], id_b, blk_ord)
                inv_blk_ord = torch.where(silent[:, None], id_b, inv_blk_ord)
                row_ix = torch.where(silent[:, None], id_r, row_ix)
                inv_row_ix = torch.where(silent[:, None], id_r, inv_row_ix)
            h_perm = h_damped.gather(1, row_ix[:, :, None].expand(-1, -1, m)).gather(2, row_ix[:, None, :].expand(-1, m, -1))
            L_all, piv_perm = _unit_block_ldl(h_perm)
            piv_orig = piv_perm.sqrt().gather(1, inv_row_ix[:, :, None])
        else:
            blk_ord = inv_blk_ord = row_ix = inv_row_ix = None
            L_all, piv_perm = _unit_block_ldl(h_damped)
            piv_orig = piv_perm.sqrt()

        live_in_all = (w_all != 0).any(dim=2)                                       # [AE, K]
        live_out_all = (w_all != 0).any(dim=1)                                      # [AE, N]
        if eff_gain_src == "piv":
            a_in_all = piv_orig
        else:
            a_in_all = torch.where(silent[:, None], torch.ones_like(d_raw), d_raw.sqrt())[:, :, None]
        gref_all = a_in_all * p_all.sqrt()

        u_list, v_list, sample_list, phys_list, g_s_list, grid_list, str_w_list = [], [], [], [], [], [], []
        n_g = len(GAINS)
        for e in range(ae):
            ue, ve = _axis_p(w_all[e], live_in_all[e], live_out_all[e], order=order)
            u_list.append(ue)
            v_list.append(ve)
            ue_eff = torch.where(live_in_all[e][:, None], ue, torch.zeros_like(ue))
            ve_eff = torch.where(live_out_all[e][None, :], ve, torch.zeros_like(ve))
            lm = live_in_all[e][:, None] & live_out_all[e][None, :]
            live_cnt = int(live_in_all[e].sum().item()) * int(live_out_all[e].sum().item())
            z0_mat = torch.where(lm, w_all[e] / ue / ve, torch.zeros_like(w_all[e]))
            z0 = ctx.pack_tiles(z0_mat)
            phys0 = ctx.pack_tiles(gref_all[e] * ue_eff * ve_eff)
            ix_s, sw = stratified_tile_sample(phys0.double().square().sum(1), max_tiles=GAIN_TILES, k_top=GAIN_TOP)
            z0_tile_sq = z0_mat.double().square().view(m, nb_n, 16).sum(dim=(0, 2))
            z0_rms = float((z0_tile_sq.sum() / float(live_cnt)).sqrt().item())
            ge = ctx.gains_t * (z0_rms / ctx.book_rms)
            samp = z0[ix_s]
            phys = phys0[ix_s]
            g_s = (phys / phys.amax(1, keepdim=True).clamp_min(1e-30)).clamp_min(eff_gain_floor)
            sample_list.append(samp)
            phys_list.append(phys)
            g_s_list.append(g_s)
            grid_list.append(ge)
            str_w_list.append(sw)

        # ONE batched grid search across all active experts
        ns = sample_list[0].shape[0]
        x_grid = torch.cat([(sample_list[e] / grid_list[e]).reshape(-1, 256) for e in range(ae)], dim=0)
        g_grid = torch.cat([g_s_list[e].expand(n_g, -1, -1).reshape(-1, 256) for e in range(ae)], dim=0)
        y_grid, _ = ctx.search_async(x_grid, g_grid, k2, status=status)
        y_grid = y_grid.view(ae, n_g, ns, 256)

        u_all = torch.stack(u_list, dim=0)                                          # [AE, K, 1]
        v_all = torch.stack(v_list, dim=0)                                          # [AE, 1, N]
        scalar_tensors = []
        for e in range(ae):
            tile_err = ((sample_list[e] - y_grid[e] * grid_list[e]) * phys_list[e]).double().square().sum(2)
            sc = grid_list[e][(tile_err * str_w_list[e][None, :]).sum(1).argmin()].squeeze()
            scalar_tensors.append(sc)
            u_e = torch.where(live_in_all[e][:, None], u_all[e] * sc, u_all[e])
            if cover == "select":
                gref_sq_mean = float((a_in_all[e].double().square().mean() * p_all[e].double().mean()).item())
                req = torch.maximum(w_all[e] / ctx.book_lo, w_all[e] / ctx.book_hi) / v_all[e]
                req = req.masked_fill((a_in_all[e].square() * p_all[e]) < gref_sq_mean, 0.0)
                u_e = torch.where(live_in_all[e][:, None], torch.maximum(u_e, req.amax(1, keepdim=True) / COVERAGE_MARGIN), u_e)
            u_all[e] = u_e

        u_eff_all = torch.where(live_in_all[:, :, None], u_all, torch.zeros_like(u_all))
        v_eff_all = torch.where(live_out_all[:, None, :], v_all, torch.zeros_like(v_all))
        del sample_list, phys_list, g_s_list, x_grid, g_grid, y_grid, u_list, v_list
        if row_ix is not None:
            wp = w_all.gather(1, row_ix[:, :, None].expand(-1, -1, n))
            up = u_all.gather(1, row_ix[:, :, None])
            up_eff = u_eff_all.gather(1, row_ix[:, :, None])
            gp = gref_all.gather(1, row_ix[:, :, None].expand(-1, -1, n))
            lip = live_in_all.gather(1, row_ix)
        else:
            wp, up, up_eff, gp, lip = w_all, u_all, u_eff_all, gref_all, live_in_all
        del gref_all

        errors = torch.zeros_like(wp)
        z_p = torch.empty_like(wp)
        codes_p = torch.empty((ae, nb_m, nb_n, 256), dtype=torch.int16, device=ctx.device)
        stripe_tiles = ae * nb_n
        c_buf = torch.empty((stripe_tiles, 256), dtype=torch.int16, device=ctx.device)
        v_buf = torch.empty((stripe_tiles, 256), dtype=torch.float32, device=ctx.device)

        # LOCKSTEP STRIPE LOOP: 1 batched GEMM + 1 trellis launch across all AE * (N/16) tiles.
        # Compute tile gains per 16-row stripe (2.25 MiB vs >1 GiB full tensor) so 16-expert DSV4.1 fits in 16 GiB VRAM.
        for i in range(m - 16, -1, -16):
            bi = i // 16
            if beta > 0 and i + 16 < m:
                t = wp[:, i:i + 16] + beta * torch.bmm(L_all[:, i + 16:, i:i + 16].transpose(1, 2), errors[:, i + 16:])
            else:
                t = wp[:, i:i + 16]
            live_st = lip[:, i:i + 16, None] & live_out_all[:, None, :]
            t_masked = torch.where(live_st, t / up[:, i:i + 16] / v_all, torch.zeros_like(t))
            x_st = ctx.pack_tiles_batched(t_masked).reshape(stripe_tiles, 256)
            phys_st = ctx.pack_tiles_batched(gp[:, i:i + 16] * up_eff[:, i:i + 16] * v_eff_all)
            g_st = (phys_st / phys_st.amax(2, keepdim=True).clamp_min(1e-30)).clamp_min(eff_gain_floor).reshape(stripe_tiles, 256)
            y_st, _ = ctx.search_async(x_st, g_st, k2, codes_out=c_buf, values_out=v_buf, status=status)
            codes_p[:, bi] = c_buf.view(ae, nb_n, 256)
            z_st = ctx.unpack_tiles_batched(y_st, ae, 16, n)
            z_p[:, i:i + 16] = z_st
            errors[:, i:i + 16] = wp[:, i:i + 16] - z_st * up_eff[:, i:i + 16] * v_eff_all

        del errors, gp, L_all, c_buf, v_buf
        if inv_blk_ord is not None:
            codes = codes_p.gather(1, inv_blk_ord[:, :, None, None].expand(-1, -1, nb_n, 256)).contiguous()
            z_out = z_p.gather(1, inv_row_ix[:, :, None].expand(-1, -1, n)).contiguous()
            del wp, codes_p, z_p
        else:
            codes = codes_p.contiguous()
            z_out = z_p.contiguous()
            del codes_p, z_p

        trellis_all = ctx.pack_async(codes, k2, status=status).view(ae, nb_m, nb_n, 8 * k2)
        ctx.verify_status(status, "encode_utq_moe_batch")
        scalars = [float(x) for x in torch.stack(scalar_tensors).tolist()]

        for e, orig_idx in enumerate(active_indices):
            if eff_refit_mode == "diag":
                su, sv, scale_dtype = _refit_diag_quadratic(
                    w_all[e], z_out[e], a_in_all[e], p_all[e], u_all[e], v_all[e],
                    live_in_all[e], live_out_all[e], passes=eff_refit_passes,
                )
            else:
                su, sv, scale_dtype = _refit_full_h_cholesky(
                    w_all[e], z_out[e], h_damped[e], p_all[e], u_all[e], v_all[e],
                    live_in_all[e], live_out_all[e], passes=eff_refit_passes,
                )
            q_rend = _render_q(z_out[e], su, sv, scale_dtype)
            proxy = _full_h_weighted_loss(q_rend, w_all[e], h_damped[e], p_all[e])
            wire_proxy = _wire_proxy_loss(z_out[e], w_all[e], h_damped[e], su, sv)
            out_results[orig_idx] = FastUtqEncoded(
                rate=rate,
                tensors={"ext.trellis": trellis_all[e], "utq1": ctx.marker_cpu.clone(), "su": su, "sv": sv},
                scale_dtype=scale_dtype,
                proxy_error=proxy,
                wire_proxy_error=wire_proxy,
                scalar=scalars[e],
                arm=arm,
            )
    return [r for r in out_results if r is not None]


def encode_utq_linear_chunked(
    ctx: DeviceEncoderContext,
    weight: torch.Tensor,
    gram_factor: GramFactor,
    rate: int | float,
    *,
    arm: str = DEFAULT_ARM,
    col_chunk: int = 8192,
    p_out: torch.Tensor | None = None,
    p_damp: float | None = None,
    gain_src: str | None = None,
    order: int = 6,
    beta: float = 0.5,
    gain_floor: float | None = None,
    cover: str = "none",
    refit_mode: str | None = None,
    refit_passes: int | None = None,
    out_device: torch.device | str | None = None,
) -> FastUtqEncoded:
    """Column-chunked streaming UTQ1 encoder for massive output heads (e.g. DSV4.1 [129280, 5120]).

    Defaults to production arm='m1_a' (M2 P1-4). Uses identical tile-16 FP64 reductions,
    stratified tile selection, dead-channel masking, and column-block-aligned scale refit and
    proxy accumulation so peak VRAM stays bounded by `col_chunk` while matching
    `encode_utq_linear_fast` bit-for-bit.
    """
    k2 = k2_of(rate)
    eff_p_damp, eff_gain_src, eff_gain_floor, eff_refit_mode, eff_refit_passes = _resolve_arm_params(
        arm, p_damp=p_damp, gain_src=gain_src, gain_floor=gain_floor,
        refit_mode=refit_mode, refit_passes=refit_passes,
    )
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("encode_utq_linear_chunked: weight must be a 2D [N, K] tensor")
    n, m = int(weight.shape[0]), int(weight.shape[1])
    if m <= 0 or n <= 0 or m % 16 != 0 or n % 16 != 0:
        raise ValueError(f"encode_utq_linear_chunked: shape {(n, m)} must be positive multiples of 16")
    if gram_factor.h.shape != (m, m):
        raise ValueError(f"GramFactor shape {tuple(gram_factor.h.shape)} != weight K={m}")
    if col_chunk <= 0 or col_chunk % 16 != 0:
        raise ValueError(f"col_chunk must be a positive multiple of 16, got {col_chunk}")
    if cover not in ("none", "select"):
        raise ValueError(f"unsupported cover {cover!r}")
    if not (math.isfinite(beta) and beta >= 0.0):
        raise ValueError(f"beta must be finite nonnegative, got {beta}")

    if n <= col_chunk and out_device is None:
        return encode_utq_linear_fast(
            ctx, weight, gram_factor, rate, arm=arm, p_out=p_out, p_damp=p_damp, gain_src=gain_src,
            order=order, beta=beta, gain_floor=gain_floor, cover=cover,
            refit_mode=refit_mode, refit_passes=refit_passes,
        )

    with _ieee_matmul_ctx():
        _, p_full = _validate_p_out(p_out, n, ctx.device, eff_p_damp, "encode_utq_linear_chunked")
        status = ctx.alloc_status()
        nb_m, nb_n = m // 16, n // 16
        target_dev = ctx.device if out_device is None else _normalize_device(out_device)

        pre = _prepare_pre_feedback_chunked(
            ctx, weight, gram_factor, p_full, k2, status,
            col_chunk=col_chunk, gain_src=eff_gain_src, order=order, gain_floor=eff_gain_floor, cover=cover,
        )
        if pre is None:
            return _encode_zero_operator(ctx, m, n, rate, k2, status, target_dev=target_dev, arm=arm)

        # Pass 2: column-chunked BlockLDLQ + wire pack
        trellis_out = torch.empty((nb_m, nb_n, 8 * k2), dtype=torch.int16, device=target_dev)
        row_ix = gram_factor.row_ix
        if row_ix is not None:
            up, up_eff, lip = pre.u[row_ix], pre.u_eff[row_ix], pre.live_in[row_ix]
        else:
            up, up_eff, lip = pre.u, pre.u_eff, pre.live_in
        L = gram_factor.lower.to(ctx.device)

        for c0 in range(0, n, col_chunk):
            c1 = min(n, c0 + col_chunk)
            nc = c1 - c0
            b0, b1 = c0 // 16, c1 // 16
            wc = weight[c0:c1].detach().to(device=ctx.device, dtype=torch.float32).T
            vc, vc_eff = pre.v_init[:, c0:c1], pre.v_eff[:, c0:c1]
            lo_c = pre.live_out[c0:c1]
            gref_c = pre.a_in * p_full[:, c0:c1].sqrt()
            wp, gp = (wc[row_ix], gref_c[row_ix]) if row_ix is not None else (wc, gref_c)
            b_p = _tile_gains_slice(ctx, gp, up_eff, vc_eff, eff_gain_floor)

            errors = torch.zeros_like(wp)
            codes_p = torch.empty((nb_m, nc // 16, 256), dtype=torch.int16, device=ctx.device)
            v_buf = torch.empty((nc // 16, 256), dtype=torch.float32, device=ctx.device)
            for i in range(m - 16, -1, -16):
                bi = i // 16
                t = wp[i:i + 16] + beta * (L[i + 16:, i:i + 16].T @ errors[i + 16:]) if (beta > 0 and i + 16 < m) else wp[i:i + 16]
                live_st = lip[i:i + 16, None] & lo_c[None, :]
                t_masked = torch.where(live_st, t / up[i:i + 16] / vc, torch.zeros_like(t))
                y_st, _ = ctx.search_async(ctx.pack_tiles(t_masked), b_p[bi], k2,
                                           codes_out=codes_p[bi], values_out=v_buf, status=status)
                z_st = ctx.unpack_tiles(y_st, 16, nc)
                errors[i:i + 16] = wp[i:i + 16] - z_st * up_eff[i:i + 16] * vc_eff

            codes_c = codes_p[gram_factor.inv_blk_ord].contiguous() if gram_factor.inv_blk_ord is not None else codes_p.contiguous()
            trellis_c = ctx.pack_async(codes_c, k2, status=status).view(nb_m, nc // 16, 8 * k2)
            trellis_out[:, b0:b1] = trellis_c.to(target_dev)

        ctx.verify_status(status, "encode_utq_linear_chunked")

        # Pass 3: exact column-chunked scale refit & bit-identical tile-16 proxy losses
        h_dev = gram_factor.h.to(ctx.device)

        def _chunked_full_h_losses(su_c: torch.Tensor, sv_c: torch.Tensor, dt_c: str) -> tuple[float, float]:
            full_tile = torch.empty(nb_n, dtype=torch.float64, device=ctx.device)
            wire_tile = torch.empty(nb_n, dtype=torch.float64, device=ctx.device)
            for c0 in range(0, n, col_chunk):
                c1 = min(n, c0 + col_chunk)
                b0, b1 = c0 // 16, c1 // 16
                wc = weight[c0:c1].detach().to(device=ctx.device, dtype=torch.float32).T
                z_c = ctx.decode_trellis(trellis_out[:, b0:b1], k2)
                q_c = _render_q(z_c, su_c, sv_c[c0:c1], dt_c)
                dw = (q_c - wc) * p_full[:, c0:c1].sqrt()
                ew = wc - z_c * su_c.float()[:, None] * sv_c[c0:c1].float()[None, :]
                full_tile[b0:b1] = _tile16_full_h_quad(dw, h_dev, block_cols=PROXY_BLOCK_COLS)
                wire_tile[b0:b1] = _tile16_full_h_quad(ew, h_dev, block_cols=PROXY_BLOCK_COLS)
            p_val, wp_val = float(full_tile.sum().item()), float(wire_tile.sum().item())
            if not (math.isfinite(p_val) and math.isfinite(wp_val)):
                raise RuntimeError("nonfinite chunked proxy loss")
            return p_val, wp_val

        def _chunked_diag_loss(su_c: torch.Tensor, sv_c: torch.Tensor, dt_c: str) -> float:
            diag_tile = torch.empty(nb_n, dtype=torch.float64, device=ctx.device)
            for c0 in range(0, n, col_chunk):
                c1 = min(n, c0 + col_chunk)
                b0, b1 = c0 // 16, c1 // 16
                wc = weight[c0:c1].detach().to(device=ctx.device, dtype=torch.float32).T
                z_c = ctx.decode_trellis(trellis_out[:, b0:b1], k2)
                q_c = _render_q(z_c, su_c, sv_c[c0:c1], dt_c)
                gref_c = pre.a_in * p_full[:, c0:c1].sqrt()
                diag_tile[b0:b1] = ((q_c - wc) * gref_c).double().square().view(m, b1 - b0, 16).sum(dim=(0, 2))
            val = float(diag_tile.sum().item())
            if not math.isfinite(val):
                raise RuntimeError("nonfinite chunked diagonal refit loss")
            return val

        su1, sv1, dt1 = balance_store_scales(pre.u, pre.v_init, pre.live_in, pre.live_out)
        su, sv, scale_dtype = su1, sv1, dt1

        if eff_refit_mode == "diag":
            if eff_refit_passes > 0:
                dloss1 = _chunked_diag_loss(su1, sv1, dt1)
                h_w = pre.a_in.double().square()
                u_cur = torch.where(pre.live_in[:, None], su1.double()[:, None], torch.zeros((m, 1), dtype=torch.float64, device=ctx.device))
                v_cur = torch.where(pre.live_out[None, :], sv1.double()[None, :], torch.zeros((1, n), dtype=torch.float64, device=ctx.device))
                for _ in range(eff_refit_passes):
                    num_u_tile = torch.empty((m, nb_n), dtype=torch.float64, device=ctx.device)
                    den_u_tile = torch.empty((m, nb_n), dtype=torch.float64, device=ctx.device)
                    for c0 in range(0, n, col_chunk):
                        c1 = min(n, c0 + col_chunk)
                        b0, b1 = c0 // 16, c1 // 16
                        wc = weight[c0:c1].detach().to(device=ctx.device, dtype=torch.float32).T.double()
                        z_c = ctx.decode_trellis(trellis_out[:, b0:b1], k2).double()
                        p_w = p_full[:, c0:c1].double()
                        b1_c = z_c * v_cur[:, c0:c1]
                        num_u_tile[:, b0:b1] = (b1_c * wc * p_w).view(m, b1 - b0, 16).sum(2)
                        den_u_tile[:, b0:b1] = (b1_c.square() * p_w).view(m, b1 - b0, 16).sum(2)
                    num_u = num_u_tile.sum(1, keepdim=True)
                    den_u = den_u_tile.sum(1, keepdim=True)
                    r_u = num_u / torch.where(den_u > 0, den_u, torch.ones_like(den_u))
                    u_cand = r_u.clamp(BF16_NORMAL_MIN, BF16_MAX)
                    u_cur = torch.where(pre.live_in[:, None] & (den_u > 0) & (num_u > 0) & torch.isfinite(r_u), u_cand, u_cur)
                    u_cur = torch.where(pre.live_in[:, None], u_cur, torch.zeros_like(u_cur))

                    for c0 in range(0, n, col_chunk):
                        c1 = min(n, c0 + col_chunk)
                        b0, b1 = c0 // 16, c1 // 16
                        wc = weight[c0:c1].detach().to(device=ctx.device, dtype=torch.float32).T.double()
                        z_c = ctx.decode_trellis(trellis_out[:, b0:b1], k2).double()
                        b2_c = z_c * u_cur
                        num_v = (b2_c * wc * h_w).sum(0, keepdim=True)
                        den_v = (b2_c.square() * h_w).sum(0, keepdim=True)
                        r_v = num_v / torch.where(den_v > 0, den_v, torch.ones_like(den_v))
                        v_cand = r_v.clamp(BF16_NORMAL_MIN, BF16_MAX)
                        lo_c = pre.live_out[None, c0:c1]
                        vc_new = torch.where(lo_c & (den_v > 0) & (num_v > 0) & torch.isfinite(r_v), v_cand, v_cur[:, c0:c1])
                        v_cur[:, c0:c1] = torch.where(lo_c, vc_new, torch.zeros_like(vc_new))

                try:
                    su2, sv2, dt2 = balance_store_scales(u_cur, v_cur, pre.live_in, pre.live_out)
                    dloss2 = _chunked_diag_loss(su2, sv2, dt2)
                    if dloss2 < dloss1:
                        su, sv, scale_dtype = su2, sv2, dt2
                except ValueError:
                    pass
            proxy, wire_proxy = _chunked_full_h_losses(su, sv, scale_dtype)
        else:
            loss1, wire1 = _chunked_full_h_losses(su1, sv1, dt1)
            proxy, wire_proxy = loss1, wire1
            if eff_refit_passes > 0:
                u_cur = torch.where(pre.live_in[:, None], pre.u, torch.zeros_like(pre.u))
                v_cur = torch.where(pre.live_out[None, :], pre.v_init, torch.zeros_like(pre.v_init))
                dead_in = ~pre.live_in
                has_dead_in = bool(dead_in.any().item())
                for _ in range(eff_refit_passes):
                    B_acc = torch.zeros((m, m), dtype=torch.float32, device=ctx.device)
                    rhs_acc = torch.zeros((m, 1), dtype=torch.float32, device=ctx.device)
                    for c0 in range(0, n, col_chunk):
                        c1 = min(n, c0 + col_chunk)
                        b0, b1 = c0 // 16, c1 // 16
                        wc_full = weight[c0:c1].detach().to(device=ctx.device, dtype=torch.float32).T
                        z_full = ctx.decode_trellis(trellis_out[:, b0:b1], k2)
                        for s0 in range(0, c1 - c0, PROXY_BLOCK_COLS):
                            s1 = min(c1 - c0, s0 + PROXY_BLOCK_COLS)
                            gc0, gc1 = c0 + s0, c0 + s1
                            wc = wc_full[:, s0:s1]
                            z_c = z_full[:, s0:s1]
                            hw_c = h_dev @ wc
                            zu = z_c * u_cur
                            num = (zu * hw_c).sum(0, dtype=torch.float64)
                            den = (zu * (h_dev @ zu)).sum(0, dtype=torch.float64)
                            safe_den = torch.where(den > 0, den, torch.ones_like(den))
                            v_cand = (num / safe_den).float()
                            lo_c = pre.live_out[gc0:gc1]
                            vc_new = torch.where(lo_c & (den > 0) & (num > 0), v_cand, v_cur[0, gc0:gc1])
                            vc_new = torch.where(lo_c, vc_new, torch.zeros_like(vc_new))
                            v_cur[0, gc0:gc1] = vc_new

                            zv = z_c * vc_new[None, :]
                            zvp = zv * p_full[:, gc0:gc1]
                            rhs_acc.add_((zvp * hw_c).sum(1, keepdim=True))
                            B_acc.add_(zvp @ zv.T)

                    B_acc.mul_(h_dev)
                    B_acc.add_(B_acc.T.clone()).mul_(0.5)
                    if has_dead_in:
                        B_acc[dead_in, :] = 0.0
                        B_acc[:, dead_in] = 0.0
                        B_acc[dead_in, dead_in] = 1.0
                        rhs_acc[dead_in] = 0.0
                    L_c, info = torch.linalg.cholesky_ex(B_acc)
                    if int(info.item()) == 0:
                        del B_acc
                        solved = torch.cholesky_solve(rhs_acc, L_c)
                        del L_c
                    else:
                        del L_c
                        solved = torch.linalg.lstsq(B_acc, rhs_acc).solution
                        del B_acc
                    u_cur = torch.where(pre.live_in[:, None] & torch.isfinite(solved) & (solved > 0), solved, u_cur)
                    u_cur = torch.where(pre.live_in[:, None], u_cur, torch.zeros_like(u_cur))

                try:
                    su2, sv2, dt2 = balance_store_scales(u_cur, v_cur, pre.live_in, pre.live_out)
                    loss2, wire2 = _chunked_full_h_losses(su2, sv2, dt2)
                    if loss2 < loss1:
                        su, sv, scale_dtype, proxy, wire_proxy = su2, sv2, dt2, loss2, wire2
                except ValueError:
                    pass

    return FastUtqEncoded(
        rate=rate,
        tensors={
            "ext.trellis": trellis_out,
            "utq1": ctx.marker_cpu.clone(),
            "su": su.to(target_dev),
            "sv": sv.to(target_dev),
        },
        scale_dtype=scale_dtype,
        proxy_error=proxy,
        wire_proxy_error=wire_proxy,
        scalar=pre.scalar,
        arm=arm,
    )
