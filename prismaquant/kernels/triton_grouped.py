"""A grouped expert GEMM with no host synchronization.

``grouped_mm(a, b, offs)`` multiplies the rows of group ``g`` (``offs[g-1] <= r < offs[g]``)
of ``a`` (S, K) by ``b[g]`` (K, N). Tile tables are built on the device, so a CUDA graph
can capture every call. ``torch.nn.functional.grouped_mm`` does not qualify on sm121
(GB10): with torch 2.14+cu130 it copies ``offs`` to the host and reads 512 scalars per
call, and graph capture fails (GB10 job f6ydLTbYxi3).

``prismaquant.grouped_experts`` builds the expert block's forward and backward from it.
"""
import os

import torch
import triton
import triton.language as tl

from typing import NamedTuple


class Config(NamedTuple):
    """One deterministic tile schedule. The default won a 33-schedule GB10 sweep on all four Qwen4 expert GEMM
    shapes within noise (f6zrhrHQCjy, f6zsnwCqhmy): 1.5-1.7x the 64x64x32 two-stage schedule, 11-14 TFLOPs."""
    bm: int = 64
    bn: int = 128
    bk: int = 64
    warps: int = 4
    stages: int = 3


@triton.jit
def _grouped_kernel(a, b, c, tile_group, tile_row, tile_end, gather, scale, N,
                    sam, sak, sbe, sbk, sbn, scm, scn,
                    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PRECISION: tl.constexpr,
                    GATHER: tl.constexpr, SCALE: tl.constexpr):
    t = tl.program_id(0)
    # Offsets are int64: an expert's weight offset passes 2**31 elements at 128 experts of 4096 x 4096.
    g = tl.load(tile_group + t).to(tl.int64)
    row0 = tl.load(tile_row + t).to(tl.int64)
    row_end = tl.load(tile_end + t)
    rows = row0 + tl.arange(0, BM)
    cols = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)
    ks = tl.arange(0, BK).to(tl.int64)
    row_ok = rows < row_end
    col_ok = cols < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    # Output row r reads input row gather[r]: the row gather happens in the load, not in a copy.
    source = tl.load(gather + rows, mask=row_ok, other=0).to(tl.int64) if GATHER else rows
    if SCALE:
        factor = tl.load(scale + rows, mask=row_ok, other=0.0)
    # A padding tile has row0 == row_end, so every load is masked out.
    for k0 in range(0, K, BK):
        k = k0 + ks
        x = tl.load(a + source[:, None] * sam + k[None, :] * sak, mask=row_ok[:, None] & (k[None, :] < K), other=0.0)
        if SCALE:
            x = (x * factor[:, None]).to(a.dtype.element_ty)
        w = tl.load(b + g * sbe + k[:, None] * sbk + cols[None, :] * sbn,
                    mask=(k[:, None] < K) & col_ok[None, :], other=0.0)
        acc += tl.dot(x, w, input_precision=PRECISION)
    tl.store(c + rows[:, None] * scm + cols[None, :] * scn, acc.to(c.dtype.element_ty),
             mask=row_ok[:, None] & col_ok[None, :])


def _tiles(offs, rows, BM):
    """Per M tile: (group, first row, end row), padded to the static count ceil(rows/BM) + groups."""
    groups = offs.numel()
    ends = offs.long()
    starts = torch.cat([ends.new_zeros(1), ends[:-1]])
    per_group = (ends - starts + BM - 1) // BM
    last = per_group.cumsum(0)
    capacity = (rows + BM - 1) // BM + groups
    index = torch.arange(capacity, device=offs.device)
    group = torch.searchsorted(last, index, right=True)
    live = group < groups
    group = group.clamp(max=groups - 1)
    row = starts[group] + (index - (last[group] - per_group[group])) * BM
    return group.int(), torch.where(live, row, 0).int(), torch.where(live, ends[group], 0).int(), capacity


def grouped_mm(a, b, *, offs, rows=None, scale=None, config=None):
    """``a`` (S, K) by grouped ``b`` (E, K, N), any strides; rows at or past ``offs[-1]`` are zero.

    With ``rows`` (S,), output row r multiplies input row ``a[rows[r]]``, and with ``scale`` (S,) that row times
    ``scale[r]`` rounded to ``a``'s dtype: the products of ``a[rows] * scale[:, None]``, read inside the kernel.
    """
    if a.dim() != 2 or b.dim() != 3 or offs.dim() != 1 or offs.numel() != b.shape[0] or a.shape[1] != b.shape[1]:
        raise ValueError("grouped_mm takes a (S, K), b (E, K, N) and offs (E,)")
    if scale is not None and (rows is None or scale.shape != rows.shape or scale.dtype != a.dtype):
        raise ValueError("grouped_mm scales gathered rows by one factor of a's dtype per row")
    if (offs.dtype != torch.int32 or a.dtype != b.dtype or len({a.device, b.device, offs.device}) != 1
            or not (a.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")):
        raise ValueError("grouped_mm takes int32 offs and same-dtype CUDA operands (CPU only under TRITON_INTERPRET)")
    out_rows = a.shape[0] if rows is None else rows.numel()
    c = torch.zeros(out_rows, b.shape[2], device=a.device, dtype=a.dtype)
    # The kernel reads rows and scale at unit stride.
    rows, scale = (None if v is None else v.contiguous() for v in (rows, scale))
    # FP32 tiles take twice the bytes: the swept BF16 schedule needs 112 KiB of shared memory there, over
    # GB10's 99 KiB (f6zxn7xGShd), so FP32 halves the K step.
    config = config or (Config(bk=32) if a.dtype == torch.float32 else Config())
    group, row, end, capacity = _tiles(offs, out_rows, config.bm)
    _grouped_kernel[(capacity, triton.cdiv(b.shape[2], config.bn))](
        a, b, c, group, row, end, c if rows is None else rows, c if scale is None else scale, b.shape[2],
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), b.stride(2),
        c.stride(0), c.stride(1), K=a.shape[1], BM=config.bm, BN=config.bn, BK=config.bk,
        GATHER=rows is not None, SCALE=scale is not None, num_warps=config.warps, num_stages=config.stages,
        # FP32 operands keep FP32 products: Triton's default TF32 rounds them to 10 mantissa bits (GB10 f6zX2ZpUw9q).
        PRECISION="ieee" if a.dtype == torch.float32 else "tf32")
    return c
