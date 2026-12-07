"""Grouped expert GEMM and the SiLU-gated expert block, with no host synchronization.

``grouped_mm(a, b, offs)`` multiplies the rows of group ``g`` (``offs[g-1] <= r < offs[g]``)
of ``a`` (S, K) by ``b[g]`` (K, N). Tile tables are built on the device, so a CUDA graph
can capture every call. ``torch.nn.functional.grouped_mm`` does not qualify on sm121
(GB10): with torch 2.14+cu130 it copies ``offs`` to the host and reads 512 scalars per
call, and graph capture fails (GB10 job f6ydLTbYxi3).

``experts(module, hidden, ids, weights)`` is the Transformers SiLU-gated expert block
(``gate_up_proj`` (E, 2I, H), ``down_proj`` (E, H, I)) as one autograd Function. Its
forward and its backward are grouped GEMMs over rows in (expert, slot, token) order, the
eager loop's order. Expert ids at or past ``num_experts`` (expert-parallel sentinels)
contribute nothing, as in the stock grouped forward.
"""
import os
from functools import cache

import torch
import triton
import triton.language as tl

BM, BN, BK = 64, 64, 32


@triton.jit
def _grouped_kernel(a, b, c, tile_group, tile_row, tile_end, N,
                    sam, sak, sbe, sbk, sbn, scm, scn,
                    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    t = tl.program_id(0)
    g = tl.load(tile_group + t)
    row0 = tl.load(tile_row + t)
    row_end = tl.load(tile_end + t)
    rows = row0 + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    row_ok = rows < row_end
    col_ok = cols < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    # A padding tile has row0 == row_end, so every load is masked out.
    for k0 in range(0, K, BK):
        k = k0 + ks
        x = tl.load(a + rows[:, None] * sam + k[None, :] * sak, mask=row_ok[:, None] & (k[None, :] < K), other=0.0)
        w = tl.load(b + g * sbe + k[:, None] * sbk + cols[None, :] * sbn,
                    mask=(k[:, None] < K) & col_ok[None, :], other=0.0)
        acc += tl.dot(x, w)
    tl.store(c + rows[:, None] * scm + cols[None, :] * scn, acc.to(c.dtype.element_ty),
             mask=row_ok[:, None] & col_ok[None, :])


def _tiles(offs, rows):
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


def grouped_mm(a, b, *, offs):
    """``a`` (S, K) by grouped ``b`` (E, K, N), any strides; rows at or past ``offs[-1]`` are zero."""
    if a.dim() != 2 or b.dim() != 3 or offs.dim() != 1 or offs.numel() != b.shape[0] or a.shape[1] != b.shape[1]:
        raise ValueError("grouped_mm takes a (S, K), b (E, K, N) and offs (E,)")
    if (offs.dtype != torch.int32 or a.dtype != b.dtype or len({a.device, b.device, offs.device}) != 1
            or not (a.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")):
        raise ValueError("grouped_mm takes int32 offs and same-dtype CUDA operands (CPU only under TRITON_INTERPRET)")
    c = torch.zeros(a.shape[0], b.shape[2], device=a.device, dtype=a.dtype)
    group, row, end, capacity = _tiles(offs, a.shape[0])
    _grouped_kernel[(capacity, triton.cdiv(b.shape[2], BN))](
        a, b, c, group, row, end, b.shape[2], a.stride(0), a.stride(1), b.stride(0), b.stride(1), b.stride(2),
        c.stride(0), c.stride(1), K=a.shape[1], BM=BM, BN=BN, BK=BK)
    return c


def expert_rows(ids, experts):
    """(token, pair, ends, inverse) for (token, slot) pairs ordered by expert, then slot, then token."""
    tokens, slots = ids.shape
    flat = ids.T.reshape(-1)
    order = torch.sort(flat, stable=True).indices
    ends = torch.searchsorted(flat[order], torch.arange(experts, device=flat.device, dtype=flat.dtype), right=True)
    pairs = order % tokens * slots + order // tokens
    inverse = torch.empty_like(pairs).index_copy_(0, pairs, torch.arange(len(pairs), device=pairs.device))
    return order % tokens, pairs, ends.int(), inverse


@cache
def _function():
    from torch.nn import functional as F

    class Experts(torch.autograd.Function):
        @staticmethod
        def forward(up_w, down_w, hidden, ids, weights):
            tokens, pairs, ends, inverse = expert_rows(ids, up_w.shape[0])
            gate, up = grouped_mm(hidden[tokens], up_w.transpose(-2, -1), offs=ends).chunk(2, -1)
            out = grouped_mm(F.silu(gate) * up, down_w.transpose(-2, -1), offs=ends)
            weighted = out * weights.reshape(-1)[pairs].unsqueeze(-1).to(out.dtype)
            return weighted[inverse].view(*ids.shape, -1).float().sum(-2).to(hidden.dtype)

        @staticmethod
        def setup_context(ctx, inputs, output):
            up_w, down_w, hidden, ids, weights = inputs
            ctx.save_for_backward(up_w, down_w, hidden, ids, weights)

        @staticmethod
        def backward(ctx, grad):
            up_w, down_w, hidden, ids, weights = ctx.saved_tensors
            tokens, pairs, ends, inverse = expert_rows(ids, up_w.shape[0])
            gate, up = grouped_mm(hidden[tokens], up_w.transpose(-2, -1), offs=ends).chunk(2, -1)
            act = F.silu(gate)
            rows = grad[tokens].to(up_w.dtype)
            down = rows * weights.reshape(-1)[pairs].unsqueeze(-1).to(rows.dtype)
            mid = grouped_mm(down, down_w, offs=ends)
            gate_up = torch.cat([torch.ops.aten.silu_backward(mid * up, gate), mid * act], -1)
            d_hidden = d_weights = None
            if ctx.needs_input_grad[2]:
                d_hidden = grouped_mm(gate_up, up_w, offs=ends)[inverse].view(*ids.shape, -1).float().sum(-2)
                d_hidden = d_hidden.to(hidden.dtype)
            if ctx.needs_input_grad[4]:
                out = grouped_mm(act * up, down_w.transpose(-2, -1), offs=ends)
                d_weights = (out.float() * rows.float()).sum(-1)[inverse].view(ids.shape).to(weights.dtype)
            return None, None, d_hidden, None, d_weights

    return Experts


def experts(module, hidden, ids, weights):
    """The block's routed output; ``module`` holds frozen ``gate_up_proj`` and ``down_proj``."""
    if module.gate_up_proj.requires_grad or module.down_proj.requires_grad:
        raise ValueError("grouped experts take frozen weights")
    return _function().apply(module.gate_up_proj, module.down_proj, hidden.to(module.gate_up_proj.dtype),
                             ids, weights)
