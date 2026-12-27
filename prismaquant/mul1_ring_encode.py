"""CPU encoder and reference decoder for PQX mul1_ring token embeddings and PLE tables."""
from functools import cache
import math

import numpy as np
import torch

from .io_engine import ordered_thread_map
from .pqx_spec import (CODEBOOK as MUL1_RING_CODEBOOK, EMBED_GROUP_DIM, FP16_MAX, FP16_SUBNORMAL_MIN,
                       MUL1_MULTIPLIER, MUL1_RING_FORMAT, MUL1_RING_KIND_EMBED, STRICT_INT_RATES as MUL1_RING_RATES,
                       HOST_BF16_FORMAT, MUL1_RING_STREAMED_SUFFIX, TILE, UMA_HOST_REFUSAL, UNDECLARED_HOST_REFUSAL,
                       check_mul1_ring_rate as _check_rate, format_mul1_ring_name, is_mul1_ring_format_name,
                       is_mul1_ring_ple_format_name, is_mul1_ring_streamed_format_name, parse_mul1_ring_format_name,
                       parse_mul1_ring_ple_format_name, pqx_embedding_bytes, pqx_ngram_bytes)

CB_SCALE_FP16_BITS, CB_BIAS_FP16_BITS = 0x1EEE, 0xC931


@cache
def _book():
    h = torch.arange(65536, dtype=torch.int64, device="cpu") * MUL1_MULTIPLIER & 0xFFFFFFFF
    z = (h & 255) + (h >> 8 & 255) + (h >> 16 & 255) + (h >> 24)
    scale, bias = torch.tensor([CB_SCALE_FP16_BITS, CB_BIAS_FP16_BITS], dtype=torch.uint16,
                               device="cpu").view(torch.float16).float()
    return ((1024 + z.float()) * scale + bias).half().float()


def _walsh(x):
    dim = x.size(-1)
    for stage in range(dim.bit_length() - 1):
        a, b = x.reshape(-1, 2, 1 << stage).unbind(1)
        x = torch.stack((a + b, a - b), 1)
    return x.reshape(-1, dim) * (1 / math.sqrt(dim))


def _codewords(symbols, k):
    state = symbols.to(torch.int64, copy=True)
    for shift in range(k, 16, k):
        state |= symbols.roll(shift // k, 1).long() << shift
    return _book()[state & 65535]


def dequant_mul1_ring_rows(packed, k, heads, aux, out, rotate):
    """Write the first U rows of out, with the pqx_ext._ring.ngram_dequant calling convention."""
    _check_rate(k)
    if packed is None or out is None or not all(
            isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.is_contiguous()
            for t in (packed, heads, aux, out) if t is not None):
        raise ValueError("ring tensors must be contiguous CPU tensors")
    if packed.ndim != 2 or packed.dtype != torch.int16 or out.ndim != 2 or out.dtype not in (torch.half, torch.float32):
        raise ValueError("expected 2D I16 packed and F16 or F32 out")
    rows, dim = packed.size(0), out.size(1)
    if (not TILE <= dim <= EMBED_GROUP_DIM or dim % TILE or (rotate and dim & (dim - 1))
            or rows >= 2**31 or out.size(0) < rows or packed.size(1) != 1 + dim * k // TILE):
        raise ValueError("invalid ring dimensions")
    if heads is not None and (aux is None or heads.dtype != torch.int32 or heads.numel() < rows):
        raise ValueError("expected int32 heads and aux")
    if aux is not None and (aux.dtype != torch.half or aux.ndim != 2 or aux.size(1) != dim
                            or aux.size(0) >= 2**31 or (rows and not aux.size(0))):
        raise ValueError("expected F16 aux [heads, dim]")
    if not rows:
        return
    words = packed[:, 1:].int() & 65535
    pairs = words | (words.roll(-1, 1) << 16)
    bit = torch.arange(dim, device="cpu") * k
    symbols = (pairs[:, bit // TILE] >> (bit % TILE)) & ((1 << k) - 1)
    val = _codewords(symbols, k) * packed[:, :1].view(torch.float16).float()
    if rotate:
        val = _walsh(val)
    if aux is not None:
        ids = (torch.arange(rows, device="cpu") % len(aux) if heads is None
               else heads.flatten()[:rows].clamp(0, len(aux) - 1))
        val = val * aux[ids] if rotate else val + aux[ids]
    out[:rows].copy_(val)


def decode_mul1_ring_embedding(trellis, signs, k, *, hidden_size=None, dtype=torch.bfloat16):
    """Decode the vocabulary, including the runtime's FP16 intermediate for BF16 output."""
    _check_rate(k)
    if (not isinstance(trellis, torch.Tensor) or not isinstance(signs, torch.Tensor)
            or trellis.ndim != 2 or signs.ndim != 2 or not trellis.is_contiguous() or not trellis.size(0)
            or not signs.size(0) or signs.size(1) != EMBED_GROUP_DIM or trellis.size(1) != len(signs) * (1 + TILE * k)
            or dtype not in (torch.float16, torch.float32, torch.bfloat16)):
        raise ValueError("invalid ring embedding planes or output dtype")
    width = signs.numel()
    if hidden_size is not None and not (type(hidden_size) is int and width - EMBED_GROUP_DIM < hidden_size <= width):
        raise ValueError("invalid hidden_size")
    rows = trellis.view(-1, 1 + TILE * k)
    out = rows.new_empty((len(rows), EMBED_GROUP_DIM), dtype=torch.half if dtype == torch.bfloat16 else dtype)
    dequant_mul1_ring_rows(rows, k, None, signs, out, True)
    return out.view(len(trellis), width)[:, :hidden_size].to(dtype)


def _viterbi(target, k):
    """Choose a boundary state across the join, then solve exactly with both ends fixed to that state."""
    batch, dim = target.shape
    a, m = 1 << k, 1 << (16 - k)
    book = _book().numpy()
    costs = np.empty((dim + 1, batch, m), np.float32)
    work = np.empty((batch, 65536), np.float32)
    outgoing, incoming = work.reshape(batch, m, a), work.reshape(batch, a, m)
    high = np.arange(a) * m
    rows = np.arange(batch)

    def solve(x, boundary=None):
        # A transition word is (previous << K) | symbol. Its low 16-K bits are the next state.
        if boundary is None:
            costs[0].fill(0)
        else:
            costs[0].fill(np.inf)
            costs[0, rows, boundary] = 0
        for t, y in enumerate(x.T):
            np.subtract(book, y[:, None], out=work)
            np.square(work, out=work)
            outgoing[:] += costs[t, :, :, None]
            incoming.min(axis=1, out=costs[t + 1])
        # Recompute just the A predecessors of the traced state. This avoids a full argmin per step.
        state = costs[x.shape[1]].argmin(1) if boundary is None else boundary
        symbols = np.empty_like(x, dtype=np.uint8)
        for t in reversed(range(x.shape[1])):
            if boundary is None and t < x.shape[1] // 2:
                return state
            symbols[:, t] = state & (a - 1)
            words = state[:, None] + high
            loss = costs[t, rows[:, None], words >> k] + np.square(book[words] - x[:, t, None])
            state = words[rows, loss.argmin(1)] >> k
        return symbols

    span = min(64, dim // 2)
    warm = np.concatenate((target[:, -span:], target[:, :span]), axis=1)
    return solve(target, solve(warm))


def _encode_ring_groups(weight, signs, k, scale_iters, search):
    """Fit nonzero groups. Compare the actual FP32 reconstruction after each FP16 scale rounding."""
    target = weight if signs is None else _walsh(weight / signs)
    scale = target.square().mean(1, keepdim=True).sqrt().clamp(min=FP16_SUBNORMAL_MIN).half()
    if not (scale <= FP16_MAX).all():
        raise ValueError("mul1_ring RMS exceeds FP16 scale range")
    best = weight.square().sum(1, keepdim=True)
    packed = torch.zeros((len(weight), 1 + weight.size(1) * k // TILE), dtype=torch.int16, device="cpu")
    for _ in range(max(1, scale_iters)):
        symbols = torch.as_tensor(search((target / scale).float().numpy(), k), device="cpu")
        if symbols.shape != target.shape or symbols.dtype != torch.uint8 or (k < 8 and (symbols >= 1 << k).any()):
            raise ValueError("invalid mul1_ring backend symbols")
        cw = _codewords(symbols, k)
        candidates = [scale]
        if scale_iters:
            scale = ((target * cw).sum(1, keepdim=True) / cw.double().square().sum(1, keepdim=True))
            scale = scale.clamp(FP16_SUBNORMAL_MIN, FP16_MAX).half()
            if not torch.equal(scale, candidates[0]):
                candidates.append(scale)
        for candidate in candidates:
            decoded = cw * candidate
            if signs is not None:
                decoded = _walsh(decoded) * signs
            error = (decoded - weight).square().sum(1, keepdim=True)
            keep = (error < best).flatten()
            if keep.any():
                bits = symbols[keep, :, None] >> torch.arange(k, device="cpu") & 1
                words = (bits.reshape(len(bits), -1, TILE) << torch.arange(TILE, device="cpu")).sum(2)
                packed[keep, :1] = candidate[keep].view(torch.int16)
                packed[keep, 1:] = words.short()
                best[keep] = error[keep]
        if len(candidates) == 1:
            break
    return packed


def _encode_rows(weight, k, dim, signs, chunk_rows, scale_iters, backend, workers):
    if (type(chunk_rows) is not int or chunk_rows <= 0 or type(scale_iters) is not int or scale_iters < 0
            or type(workers) is not int or workers <= 0):
        raise ValueError("invalid chunk_rows, scale_iters or workers")
    v, h = weight.shape
    ring_words = 1 + dim * k // TILE
    width = h // dim * ring_words
    trellis = torch.zeros((v, width), dtype=torch.int16, device="cpu")
    # Limit the transition scratch to 512 KiB and the K=1 history to one group.
    batch = 1 if k == 1 else 2
    search = _viterbi if backend is None else backend

    def encode_chunk(start):
        end = min(start + chunk_rows, v)
        w = weight[start:end].detach().reshape(-1, dim).double()
        if not torch.isfinite(w).all():
            raise ValueError("mul1_ring weight contains NaN or Inf")
        out = torch.zeros((end - start, width), dtype=torch.int16, device="cpu")
        rings = out.view(-1, ring_words)
        active = w.any(1).nonzero().flatten()
        for ids in active.split(batch):
            if len(ids):
                group_signs = None if signs is None else signs[ids % len(signs)]
                rings[ids] = _encode_ring_groups(w[ids], group_signs, k, scale_iters, search)
        return start, out

    starts = range(0, v, chunk_rows)
    chunks = (map(encode_chunk, starts) if workers == 1 or len(starts) <= 1
              else ordered_thread_map(encode_chunk, starts, max_workers=workers))
    for start, out in chunks:
        trellis[start:start + len(out)] = out
    return trellis


def encode_mul1_ring_ple(weight, k, *, chunk_rows=256, scale_iters=2, backend=None, workers=1):
    """Return the packed I16 table. Each unrotated row has its own scale and circular stream."""
    if not (isinstance(weight, torch.Tensor) and weight.device.type == "cpu" and weight.ndim == 2
            and weight.dtype in (torch.float16, torch.float32, torch.bfloat16, torch.float64)):
        raise ValueError("expected a floating CPU PLE table [R, D]")
    price = pqx_ngram_bytes(*weight.shape, k, streamed=False)
    trellis = _encode_rows(weight, k, weight.size(1), None, chunk_rows, scale_iters, backend, workers)
    if trellis.nbytes != price.disk_bytes:
        raise ValueError("mul1_ring PLE byte mismatch")
    return trellis


def decode_mul1_ring_ple(trellis, k, dim, *, dtype=torch.bfloat16):
    """Decode a PLE table without rotation or head bias. BF16 uses the FP16 intermediate."""
    if not isinstance(trellis, torch.Tensor) or trellis.ndim != 2 or dtype not in (torch.float16, torch.float32, torch.bfloat16):
        raise ValueError("invalid PLE trellis or output dtype")
    pqx_ngram_bytes(len(trellis), dim, k)
    out = torch.empty((len(trellis), dim), dtype=torch.half if dtype == torch.bfloat16 else dtype, device="cpu")
    dequant_mul1_ring_rows(trellis, k, None, None, out, False)
    return out.to(dtype)


def encode_mul1_ring_embedding(weight, k, *, seed=0, chunk_rows=256, signs=None, scale_iters=2, backend=None,
                               workers=1):
    """Encode CPU [V, H]. An optional backend maps (normalized FP32 NumPy groups, K) to uint8 symbols."""
    _check_rate(k)
    if (not isinstance(weight, torch.Tensor) or weight.device.type != "cpu" or weight.ndim != 2
            or not weight.numel() or weight.size(1) % EMBED_GROUP_DIM
            or weight.dtype not in (torch.float16, torch.float32, torch.bfloat16, torch.float64)):
        raise ValueError("expected a floating CPU weight [V, H] with positive dimensions and H % 256 == 0")
    if type(seed) is not int:
        raise ValueError("invalid seed")
    v, h = weight.shape
    price = pqx_embedding_bytes(v, h, mode="trellis", bits=k)
    if signs is None:
        rng = torch.Generator(device="cpu").manual_seed(seed)
        signs = torch.randint(2, price.signs_shape, generator=rng, device="cpu").half().mul_(2).sub_(1)
    elif (not isinstance(signs, torch.Tensor) or signs.device.type != "cpu" or signs.shape != price.signs_shape
          or signs.dtype != torch.half or not (torch.isfinite(signs) & (signs != 0)).all()):
        raise ValueError("expected finite nonzero F16 signs [H // 256, 256]")
    signs = signs.detach().contiguous()
    trellis = _encode_rows(weight, k, EMBED_GROUP_DIM, signs.float(), chunk_rows, scale_iters, backend, workers)
    if trellis.nbytes + signs.nbytes != price.disk_bytes or price.disk_bytes != price.resident_bytes:
        raise ValueError("mul1_ring embedding byte mismatch")
    descriptor = dict(quant_format=MUL1_RING_FORMAT, ring_kind=MUL1_RING_KIND_EMBED, codebook=MUL1_RING_CODEBOOK,
                      bits_per_weight=k, logical_shape=[v, h])
    return descriptor, {"trellis": trellis, "signs": signs}
