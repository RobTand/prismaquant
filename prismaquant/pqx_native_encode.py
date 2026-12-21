"""Deterministic wire-exact native 4-bit and 8-bit encoders for ``pqx-1.0`` checkpoints.

Encodes standalone Linear, stacked QKV/gate_up, and FusedMoE expert weights into the exact physical
tensors verified by ``vllm_pqx.spec_ext.validate_native_leaf``, ``vllm_pqx.delegate.dequant_native_reference``,
and WS-16 ``NATIVE_FP_ABI_VERSION == 1``:

- ``FP8_E4M3``:       per-channel FP8 E4M3FN ``weight [N, K]`` + FP32 ``weight_scale [N, 1]`` (multiplier).
- ``FP8_E4M3_BLOCK``: 128x128 block FP8 E4M3FN ``weight [N, K]`` + FP32 ``weight_scale_inv [ceil(N/128), ceil(K/128)]`` (multiplier).
- ``MXFP8_E4M3``:     group-32 MX FP8 E4M3FN ``weight [N, K]`` + UE8M0 U8 ``weight_scale [N, K/32]`` (never ``0xFF``).
- ``NVFP4``:          group-16 FP4 E2M1 ``weight_packed [N, K/2]`` (low=even, high=odd) + FP8 E4M3FN ``weight_scale [N, K/16]``
                      + FP32 ``weight_global_scale [1]`` (DIVISOR: ``effective_scale = weight_scale / weight_global_scale``).
- ``MXFP4``:          group-32 MX FP4 E2M1 ``weight_packed [N, K/2]`` (low=even, high=odd) + UE8M0 U8 ``weight_scale [N, K/32]`` (never ``0xFF``).
"""
from __future__ import annotations

import math

import torch

from .digests import bytes_sha256hex

FP8_E4M3_MAX = 448.0
FP4_E2M1_MAX = 6.0
FP8_BLOCK_SIZE = 128
UE8M0_BIAS = 127
UE8M0_MAX_VALID = 254  # 0xFF is NaN/invalid in OCP MX and rejected fail-closed.

_E2M1_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

NATIVE_PQX_DESCRIPTORS = {
    "BF16": {"quant_format": "bf16"},
    "FP8_E4M3": {"quant_format": "fp8_e4m3", "scale_strategy": "channel"},
    "FP8_E4M3_BLOCK": {
        "quant_format": "fp8_e4m3",
        "scale_strategy": "block",
        "block_structure": [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE],
    },
    "MXFP8_E4M3": {"quant_format": "mxfp8_e4m3", "scale_strategy": "group", "group_size": 32},
    "NVFP4": {"quant_format": "nvfp4", "scale_strategy": "tensor_group", "group_size": 16},
    "MXFP4": {"quant_format": "mxfp4", "scale_strategy": "group", "group_size": 32},
}


def _plane_sha256(tensor: torch.Tensor) -> str:
    return bytes_sha256hex(tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())


def _require_weight_2d(weight: torch.Tensor, fmt: str) -> torch.Tensor:
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.shape[0] <= 0 or weight.shape[1] <= 0:
        raise ValueError(f"{fmt}: expected non-empty 2D weight tensor [N, K]")
    if not bool(torch.isfinite(weight.float()).all().item()):
        raise ValueError(f"{fmt}: source weight contains NaN or Inf")
    return weight.detach().contiguous()


def _quantize_e2m1_nibbles(scaled: torch.Tensor) -> torch.Tensor:
    """Quantize FP64 tensor [N, K] to E2M1 4-bit nibbles and pack [N, K/2] uint8 (low=even, high=odd)."""
    n, k = scaled.shape
    if k % 2 != 0:
        raise ValueError(f"E2M1 packing requires even K, got {k}")
    sign = (scaled < 0).to(torch.uint8)
    mag = scaled.abs()
    # Nearest E2M1 magnitude index 0..7 using exact midpoint boundaries (ties to even for 0.25/1.25/2.5/3.5).
    code = torch.zeros_like(mag, dtype=torch.uint8)
    for idx, mid in enumerate(_E2M1_MIDPOINTS):
        if idx in (0, 2, 4, 5):  # even target on left (0, 2, 4) or right (6): ties to even
            # idx=0: 0 (even) vs 0.5 (odd) -> strict >
            # idx=2: 1.0 (even) vs 1.5 (odd) -> strict >
            # idx=4: 2.0 (even) vs 3.0 (odd) -> strict >
            # idx=5: 3.0 (odd) vs 4.0 (even) -> >=
            cond = (mag >= mid) if idx == 5 else (mag > mid)
        else:
            # idx=1: 0.5 (odd) vs 1.0 (even) -> >=
            # idx=3: 1.5 (odd) vs 2.0 (even) -> >=
            # idx=6: 4.0 (even) vs 6.0 (odd) -> >
            cond = (mag > mid) if idx == 6 else (mag >= mid)
        code = code + cond.to(torch.uint8)
    # Canonicalize -0.0 to +0.0 (nibble 0).
    nibbles = torch.where(code == 0, torch.zeros_like(code), code | (sign << 3))
    lo = nibbles[:, 0::2]
    hi = nibbles[:, 1::2]
    return (lo | (hi << 4)).contiguous()


def _ue8m0_scales(group_max: torch.Tensor, max_representable: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute OCP MX UE8M0 uint8 exponents (never 0xFF) and exact FP64 2^(e-127) scales."""
    nonzero = group_max > 0
    safe_ratio = torch.where(nonzero, group_max / max_representable, torch.ones_like(group_max))
    exp = torch.ceil(torch.log2(safe_ratio)).to(torch.int64) + UE8M0_BIAS
    exp = exp.clamp(0, UE8M0_MAX_VALID)
    exp = torch.where(nonzero, exp, torch.zeros_like(exp))
    u8 = exp.to(torch.uint8).contiguous()
    eff = torch.ldexp(torch.ones_like(group_max, dtype=torch.float64), exp - UE8M0_BIAS)
    return u8, eff


def encode_fp8_channel(weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """Encode ``[N, K]`` weight into per-channel FP8 E4M3FN + FP32 ``weight_scale [N, 1]``."""
    w = _require_weight_2d(weight, "FP8_E4M3").double()
    row_max = w.abs().amax(dim=1, keepdim=True)
    scale = torch.where(row_max > 0, (row_max / FP8_E4M3_MAX).clamp(min=1e-12), torch.ones_like(row_max)).float()
    q = (w / scale.double()).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    return {"weight": q, "weight_scale": scale.contiguous()}


def encode_fp8_block(weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """Encode ``[N, K]`` weight into 128x128 block FP8 E4M3FN + FP32 ``weight_scale_inv [ceil(N/128), ceil(K/128)]``."""
    w = _require_weight_2d(weight, "FP8_E4M3_BLOCK").double()
    n, k = w.shape
    bn = math.ceil(n / FP8_BLOCK_SIZE)
    bk = math.ceil(k / FP8_BLOCK_SIZE)
    pad_n = bn * FP8_BLOCK_SIZE - n
    pad_k = bk * FP8_BLOCK_SIZE - k
    w_pad = torch.nn.functional.pad(w, (0, pad_k, 0, pad_n)) if (pad_n or pad_k) else w
    blk_max = w_pad.abs().reshape(bn, FP8_BLOCK_SIZE, bk, FP8_BLOCK_SIZE).amax(dim=(1, 3))
    scale_inv = torch.where(blk_max > 0, (blk_max / FP8_E4M3_MAX).clamp(min=1e-12), torch.ones_like(blk_max)).float()
    expanded = (
        scale_inv.double()
        .repeat_interleave(FP8_BLOCK_SIZE, dim=0)[:n, :]
        .repeat_interleave(FP8_BLOCK_SIZE, dim=1)[:, :k]
    )
    q = (w / expanded).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    return {"weight": q, "weight_scale_inv": scale_inv.contiguous()}


def encode_mxfp8(weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """Encode ``[N, K]`` weight into group-32 MXFP8 E4M3FN + UE8M0 U8 ``weight_scale [N, K/32]``."""
    w = _require_weight_2d(weight, "MXFP8_E4M3").double()
    n, k = w.shape
    if k % 32 != 0:
        raise ValueError(f"MXFP8_E4M3 requires K divisible by 32, got {k}")
    blocks = w.reshape(n, k // 32, 32)
    g_max = blocks.abs().amax(dim=-1)
    u8_scales, eff = _ue8m0_scales(g_max, FP8_E4M3_MAX)
    q = (blocks / eff.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    q = torch.where(g_max.unsqueeze(-1) > 0, q, torch.zeros_like(q))
    return {"weight": q.reshape(n, k).to(torch.float8_e4m3fn).contiguous(), "weight_scale": u8_scales}


def encode_nvfp4(weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """Encode ``[N, K]`` weight into NVFP4 E2M1 ``weight_packed [N, K/2]``, FP8 ``weight_scale [N, K/16]``,
    and FP32 ``weight_global_scale [1]`` (divisor convention)."""
    w = _require_weight_2d(weight, "NVFP4").double()
    n, k = w.shape
    if k % 16 != 0:
        raise ValueError(f"NVFP4 requires K divisible by 16, got {k}")
    blocks = w.reshape(n, k // 16, 16)
    g_max = blocks.abs().amax(dim=-1)
    w_max = float(g_max.max().item())
    if w_max == 0.0:
        return {
            "weight_packed": torch.zeros((n, k // 2), dtype=torch.uint8, device=w.device),
            "weight_scale": torch.zeros((n, k // 16), dtype=torch.float8_e4m3fn, device=w.device),
            "weight_global_scale": torch.ones((1,), dtype=torch.float32, device=w.device),
        }
    max_group_scale = w_max / FP4_E2M1_MAX
    gs_val = min(max(FP8_E4M3_MAX / max(max_group_scale, 1e-12), 1e-6), 1e6)
    global_scale = torch.tensor([gs_val], dtype=torch.float32, device=w.device)
    gs_f64 = float(global_scale.item())
    scale_fp8 = ((g_max / FP4_E2M1_MAX) * gs_f64).clamp(0.0, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    eff = scale_fp8.double() / gs_f64
    safe_eff = torch.where(eff > 0, eff, torch.ones_like(eff))
    scaled = torch.where(eff.unsqueeze(-1) > 0, blocks / safe_eff.unsqueeze(-1), torch.zeros_like(blocks))
    packed = _quantize_e2m1_nibbles(scaled.reshape(n, k))
    return {
        "weight_packed": packed,
        "weight_scale": scale_fp8.contiguous(),
        "weight_global_scale": global_scale,
    }


def encode_mxfp4(weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """Encode ``[N, K]`` weight into group-32 MXFP4 E2M1 ``weight_packed [N, K/2]`` + UE8M0 U8 ``weight_scale [N, K/32]``."""
    w = _require_weight_2d(weight, "MXFP4").double()
    n, k = w.shape
    if k % 32 != 0:
        raise ValueError(f"MXFP4 requires K divisible by 32, got {k}")
    blocks = w.reshape(n, k // 32, 32)
    g_max = blocks.abs().amax(dim=-1)
    u8_scales, eff = _ue8m0_scales(g_max, FP4_E2M1_MAX)
    scaled = torch.where(g_max.unsqueeze(-1) > 0, blocks / eff.unsqueeze(-1), torch.zeros_like(blocks))
    packed = _quantize_e2m1_nibbles(scaled.reshape(n, k))
    return {"weight_packed": packed, "weight_scale": u8_scales}


_ENCODERS = {
    "FP8_E4M3": encode_fp8_channel,
    "FP8_E4M3_BLOCK": encode_fp8_block,
    "MXFP8_E4M3": encode_mxfp8,
    "NVFP4": encode_nvfp4,
    "MXFP4": encode_mxfp4,
}


def encode_native_pqx_leaf(
    fmt: str,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
) -> tuple[dict, dict[str, torch.Tensor], dict[str, str]]:
    """Encode one native PQX leaf (BF16 / FP8_E4M3 / FP8_E4M3_BLOCK / MXFP8_E4M3 / NVFP4 / MXFP4).

    Returns ``(descriptor, tensors, pins)`` ready for ``PqxLeaf`` and ``compile_pqx_release``.
    """
    if fmt not in NATIVE_PQX_DESCRIPTORS:
        raise ValueError(f"unknown native PQX format {fmt!r}")
    if fmt == "BF16":
        w = _require_weight_2d(weight, "BF16")
        tensors = {"weight": w.to(torch.bfloat16) if w.dtype != torch.bfloat16 else w}
    else:
        tensors = _ENCODERS[fmt](weight)
    if bias is not None:
        if bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
            raise ValueError(f"{fmt}: invalid bias shape {tuple(bias.shape)} for out_features={weight.shape[0]}")
        tensors["bias"] = bias.detach().contiguous()
    descriptor = dict(NATIVE_PQX_DESCRIPTORS[fmt])
    if "block_structure" in descriptor:
        descriptor["block_structure"] = list(descriptor["block_structure"])
    pins = {k: _plane_sha256(t) for k, t in tensors.items()}
    return descriptor, tensors, pins


def dequant_native_pqx_leaf(fmt: str, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    """Exact FP64 reference dequantization matching ``vllm_pqx.delegate.dequant_native_reference``."""
    if fmt == "BF16":
        return tensors["weight"].double()
    if fmt == "FP8_E4M3":
        w = tensors["weight"].double()
        s = tensors["weight_scale"].double()
        return w * (s[:, None] if s.ndim == 1 else s)
    if fmt == "FP8_E4M3_BLOCK":
        w = tensors["weight"].double()
        n, k = w.shape
        s = (
            tensors["weight_scale_inv"]
            .double()
            .repeat_interleave(FP8_BLOCK_SIZE, dim=0)[:n, :]
            .repeat_interleave(FP8_BLOCK_SIZE, dim=1)[:, :k]
        )
        return w * s
    if fmt == "MXFP8_E4M3":
        w = tensors["weight"].double()
        n, k = w.shape
        u8 = tensors["weight_scale"]
        if bool((u8 == 0xFF).any().item()):
            raise ValueError("MXFP8_E4M3 scale contains invalid 0xFF")
        s = torch.ldexp(torch.ones(u8.shape, dtype=torch.float64, device=u8.device), u8.to(torch.int64) - UE8M0_BIAS)
        return (w.reshape(n, k // 32, 32) * s.unsqueeze(-1)).reshape(n, k)
    if fmt in ("NVFP4", "MXFP4"):
        packed = tensors["weight_packed"].to(torch.int64)
        n, half_k = packed.shape
        k = half_k * 2
        lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float64,
            device=packed.device,
        )
        unpacked = torch.empty((n, k), dtype=torch.float64, device=packed.device)
        unpacked[:, 0::2] = lut[packed & 0x0F]
        unpacked[:, 1::2] = lut[(packed >> 4) & 0x0F]
        if fmt == "NVFP4":
            gs = float(tensors["weight_global_scale"].double().item())
            s = tensors["weight_scale"].double() / gs
            return (unpacked.reshape(n, k // 16, 16) * s.unsqueeze(-1)).reshape(n, k)
        u8 = tensors["weight_scale"]
        if bool((u8 == 0xFF).any().item()):
            raise ValueError("MXFP4 scale contains invalid 0xFF")
        s = torch.ldexp(torch.ones(u8.shape, dtype=torch.float64, device=u8.device), u8.to(torch.int64) - UE8M0_BIAS)
        return (unpacked.reshape(n, k // 32, 32) * s.unsqueeze(-1)).reshape(n, k)
    raise ValueError(f"unknown native PQX format {fmt!r}")


def render_native_pqx_weight(fmt: str, weight: torch.Tensor) -> torch.Tensor:
    """Quantize and dequantize ``weight`` using the exact Stage-3 wire encoder, returning ``weight.dtype``."""
    if fmt == "BF16":
        return weight.detach().clone()
    _, tensors, _ = encode_native_pqx_leaf(fmt, weight)
    return dequant_native_pqx_leaf(fmt, tensors).to(weight.dtype)
