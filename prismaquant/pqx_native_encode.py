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
_F32_TINY = float(torch.finfo(torch.float32).tiny)
_F32_MAX = float(torch.finfo(torch.float32).max)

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


def _validate_fp32_scales(scales: torch.Tensor, nonzero_mask: torch.Tensor, fmt: str) -> torch.Tensor:
    """Ensure every nonzero FP32 scale lies in strictly positive finite FP32 normal range (P1-18)."""
    if bool(nonzero_mask.any().item()):
        nz = scales[nonzero_mask]
        if not bool(torch.isfinite(nz).all().item()):
            raise ValueError(f"{fmt}: scale overflowed FP32 range")
        if bool((nz < _F32_TINY).any().item()) or bool((nz > _F32_MAX).any().item()):
            raise ValueError(f"{fmt}: weight magnitude requires scale outside representable FP32 normal range")
    out = torch.where(nonzero_mask, scales, torch.ones_like(scales)).float()
    if not bool((torch.isfinite(out) & (out > 0)).all().item()):
        raise ValueError(f"{fmt}: computed non-finite or non-positive FP32 scale")
    return out.contiguous()


def encode_fp8_channel(weight: torch.Tensor) -> dict[str, torch.Tensor]:
    """Encode ``[N, K]`` weight into per-channel FP8 E4M3FN + FP32 ``weight_scale [N, 1]``."""
    w = _require_weight_2d(weight, "FP8_E4M3").double()
    row_max = w.abs().amax(dim=1, keepdim=True)
    nonzero = row_max > 0
    scale = _validate_fp32_scales(row_max / FP8_E4M3_MAX, nonzero, "FP8_E4M3")
    q = torch.where(nonzero, (w / scale.double()).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX), torch.zeros_like(w))
    return {"weight": q.to(torch.float8_e4m3fn).contiguous(), "weight_scale": scale}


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
    nonzero = blk_max > 0
    scale_inv = _validate_fp32_scales(blk_max / FP8_E4M3_MAX, nonzero, "FP8_E4M3_BLOCK")
    expanded = (
        scale_inv.double()
        .repeat_interleave(FP8_BLOCK_SIZE, dim=0)[:n, :]
        .repeat_interleave(FP8_BLOCK_SIZE, dim=1)[:, :k]
    )
    nz_exp = (
        nonzero
        .repeat_interleave(FP8_BLOCK_SIZE, dim=0)[:n, :]
        .repeat_interleave(FP8_BLOCK_SIZE, dim=1)[:, :k]
    )
    q = torch.where(nz_exp, (w / expanded).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX), torch.zeros_like(w))
    return {"weight": q.to(torch.float8_e4m3fn).contiguous(), "weight_scale_inv": scale_inv}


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


def compute_nvfp4_global_scale(max_abs: float) -> float:
    """Compute exact representable FP32 NVFP4 global divisor ``FP8_E4M3_MAX / (max_abs / FP4_E2M1_MAX)`` (P1-18)."""
    if not math.isfinite(max_abs) or max_abs < 0.0:
        raise ValueError(f"NVFP4: invalid max_abs {max_abs!r}")
    if max_abs == 0.0:
        return 1.0
    max_group_scale = max_abs / FP4_E2M1_MAX
    gs_val = FP8_E4M3_MAX / max_group_scale
    if not math.isfinite(gs_val) or gs_val < _F32_TINY or gs_val > _F32_MAX:
        raise ValueError(f"NVFP4: weight magnitude {max_abs} requires global_scale {gs_val} outside FP32 normal range")
    return float(torch.tensor([gs_val], dtype=torch.float32).item())


def encode_nvfp4(
    weight: torch.Tensor,
    *,
    weight_global_scale: float | torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Encode ``[N, K]`` weight into NVFP4 E2M1 ``weight_packed [N, K/2]``, FP8 ``weight_scale [N, K/16]``,
    and FP32 ``weight_global_scale [1]`` (divisor convention)."""
    w = _require_weight_2d(weight, "NVFP4").double()
    n, k = w.shape
    if k % 16 != 0:
        raise ValueError(f"NVFP4 requires K divisible by 16, got {k}")
    blocks = w.reshape(n, k // 16, 16)
    g_max = blocks.abs().amax(dim=-1)
    w_max = float(g_max.max().item())
    if weight_global_scale is not None:
        gs_in = float(weight_global_scale.item()) if isinstance(weight_global_scale, torch.Tensor) else float(weight_global_scale)
        if not math.isfinite(gs_in) or gs_in <= 0.0 or gs_in < _F32_TINY or gs_in > _F32_MAX:
            raise ValueError(f"NVFP4: invalid explicit weight_global_scale {gs_in!r}")
        gs_val = float(torch.tensor([gs_in], dtype=torch.float32).item())
    else:
        if w_max == 0.0:
            return {
                "weight_packed": torch.zeros((n, k // 2), dtype=torch.uint8, device=w.device),
                "weight_scale": torch.zeros((n, k // 16), dtype=torch.float8_e4m3fn, device=w.device),
                "weight_global_scale": torch.ones((1,), dtype=torch.float32, device=w.device),
            }
        gs_val = compute_nvfp4_global_scale(w_max)
    global_scale = torch.tensor([gs_val], dtype=torch.float32, device=w.device)
    gs_f64 = float(global_scale.item())
    if w_max == 0.0:
        return {
            "weight_packed": torch.zeros((n, k // 2), dtype=torch.uint8, device=w.device),
            "weight_scale": torch.zeros((n, k // 16), dtype=torch.float8_e4m3fn, device=w.device),
            "weight_global_scale": global_scale,
        }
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
    weight_global_scale: float | torch.Tensor | None = None,
    input_global_scale: float | torch.Tensor | None = None,
    compute_pins: bool = True,
) -> tuple[dict, dict[str, torch.Tensor], dict[str, str]]:
    """Encode one native PQX leaf (BF16 / FP8_E4M3 / FP8_E4M3_BLOCK / MXFP8_E4M3 / NVFP4 / MXFP4).

    Returns ``(descriptor, tensors, pins)`` ready for ``PqxLeaf`` and ``compile_pqx_release``.
    """
    if fmt not in NATIVE_PQX_DESCRIPTORS:
        raise ValueError(f"unknown native PQX format {fmt!r}")
    if input_global_scale is not None and fmt != "NVFP4":
        raise ValueError(f"{fmt}: input_global_scale is only valid for NVFP4")
    if weight_global_scale is not None and fmt != "NVFP4":
        raise ValueError(f"{fmt}: weight_global_scale override is only valid for NVFP4")
    if fmt == "BF16":
        w = _require_weight_2d(weight, "BF16")
        tensors = {"weight": w.to(torch.bfloat16) if w.dtype != torch.bfloat16 else w}
    elif fmt == "NVFP4":
        tensors = encode_nvfp4(weight, weight_global_scale=weight_global_scale)
        if input_global_scale is not None:
            igs = (
                float(input_global_scale.item())
                if isinstance(input_global_scale, torch.Tensor)
                else float(input_global_scale)
            )
            if not math.isfinite(igs) or igs <= 0.0:
                raise ValueError(f"NVFP4: input_global_scale must be finite and > 0, got {igs!r}")
            tensors["input_global_scale"] = torch.tensor([igs], dtype=torch.float32, device=weight.device)
    else:
        tensors = _ENCODERS[fmt](weight)
    if bias is not None:
        if bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
            raise ValueError(f"{fmt}: invalid bias shape {tuple(bias.shape)} for out_features={weight.shape[0]}")
        tensors["bias"] = bias.detach().contiguous()
    descriptor = dict(NATIVE_PQX_DESCRIPTORS[fmt])
    if "block_structure" in descriptor:
        descriptor["block_structure"] = list(descriptor["block_structure"])
    pins = {k: _plane_sha256(t) for k, t in tensors.items()} if compute_pins else {}
    return descriptor, tensors, pins


def dequant_native_pqx_leaf(fmt: str, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    """Exact FP64 reference dequantization matching ``vllm_pqx.delegate.dequant_native_reference``."""
    if fmt == "BF16":
        w = tensors["weight"].double()
        if not bool(torch.isfinite(w).all().item()):
            raise ValueError("BF16 weight contains non-finite values")
        return w
    if fmt == "FP8_E4M3":
        w = tensors["weight"].double()
        s = tensors["weight_scale"].double()
        if not bool(torch.isfinite(w).all().item()) or not bool(torch.isfinite(s).all().item()):
            raise ValueError("FP8_E4M3 weight or scale contains non-finite values")
        return w * (s[:, None] if s.ndim == 1 else s)
    if fmt == "FP8_E4M3_BLOCK":
        w = tensors["weight"].double()
        s_raw = tensors["weight_scale_inv"].double()
        if not bool(torch.isfinite(w).all().item()) or not bool(torch.isfinite(s_raw).all().item()):
            raise ValueError("FP8_E4M3_BLOCK weight or scale contains non-finite values")
        n, k = w.shape
        s = (
            s_raw
            .repeat_interleave(FP8_BLOCK_SIZE, dim=0)[:n, :]
            .repeat_interleave(FP8_BLOCK_SIZE, dim=1)[:, :k]
        )
        return w * s
    if fmt == "MXFP8_E4M3":
        w = tensors["weight"].double()
        if not bool(torch.isfinite(w).all().item()):
            raise ValueError("MXFP8_E4M3 weight contains non-finite values")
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
            gs_t = tensors["weight_global_scale"]
            if gs_t.numel() != 1:
                raise ValueError("NVFP4 weight_global_scale must have exactly 1 element")
            gs = float(gs_t.double().item())
            if not math.isfinite(gs) or gs <= 0.0:
                raise ValueError(f"NVFP4 invalid weight_global_scale {gs!r} (must be finite and > 0)")
            s_raw = tensors["weight_scale"].double()
            if not bool(torch.isfinite(s_raw).all().item()):
                raise ValueError("NVFP4 weight_scale contains non-finite values")
            s = s_raw / gs
            return (unpacked.reshape(n, k // 16, 16) * s.unsqueeze(-1)).reshape(n, k)
        u8 = tensors["weight_scale"]
        if bool((u8 == 0xFF).any().item()):
            raise ValueError("MXFP4 scale contains invalid 0xFF")
        s = torch.ldexp(torch.ones(u8.shape, dtype=torch.float64, device=u8.device), u8.to(torch.int64) - UE8M0_BIAS)
        return (unpacked.reshape(n, k // 32, 32) * s.unsqueeze(-1)).reshape(n, k)
    raise ValueError(f"unknown native PQX format {fmt!r}")


def render_native_pqx_weight(fmt: str, weight: torch.Tensor) -> torch.Tensor:
    """Quantize and dequantize ``weight`` using the exact Stage-3 wire encoder, returning ``weight.dtype``.

    Performs zero CPU transfers and zero SHA-256 release hashing (P2 separation of rendering from export).
    """
    if fmt == "BF16":
        w = _require_weight_2d(weight, "BF16")
        return (w.to(torch.bfloat16) if w.dtype != torch.bfloat16 else w.clone()).to(weight.dtype)
    if fmt not in _ENCODERS:
        raise ValueError(f"unknown native PQX format {fmt!r}")
    tensors = _ENCODERS[fmt](weight)
    return dequant_native_pqx_leaf(fmt, tensors).to(weight.dtype)


def synthesize_pqx_native_format(name: str, *, execution_route: str | None = None):
    """Synthesize a Stage-1/registry ``FormatSpec`` for PQX native formats without mutating stock REGISTRY.

    Supports ``FP8_E4M3_BLOCK`` (W8A16) directly, plus route-bound A16 / HW-TC specs for PQX native
    formats when ``execution_route`` is supplied (P1-12 & P1-13).
    """
    from .stock_formats import FormatSpec, REGISTRY

    upper = str(name).strip().upper()
    if execution_route is not None:
        if execution_route not in ("native_gemv", "dequant_blas", "hw_fp4", "hw_fp8", "bf16_blas"):
            raise ValueError(f"unknown PQX execution_route {execution_route!r}")
        if upper == "BF16":
            if execution_route != "bf16_blas":
                raise ValueError(f"BF16 does not support execution_route={execution_route!r}")
            return REGISTRY["BF16"]
        if upper == "FP8_E4M3_BLOCK":
            if execution_route not in ("native_gemv", "dequant_blas"):
                raise ValueError(f"FP8_E4M3_BLOCK does not support execution_route={execution_route!r} (W8A16 only)")
        elif upper == "MXFP8_E4M3":
            if execution_route not in ("native_gemv", "dequant_blas"):
                raise ValueError(f"MXFP8_E4M3 on WS-16 does not support execution_route={execution_route!r} (W8A16 only)")
            return FormatSpec(
                name="MXFP8_E4M3",
                weight_bits=8, group_size=32, scale_bits=8, scale_dtype_name="uint8_e8m0",
                weight_element_dtype="fp8_e4m3", act_bits=None,
                family="mx", min_capability_sm=80,
                quantize_dequantize=lambda w: render_native_pqx_weight("MXFP8_E4M3", w),
                activation_quantize_dequantize=lambda x: x.clone(),
            )
        elif upper == "FP8_E4M3":
            if execution_route in ("native_gemv", "dequant_blas"):
                return FormatSpec(
                    name="FP8_E4M3",
                    weight_bits=8, group_size=0, scale_bits=32, scale_dtype_name="fp32",
                    weight_element_dtype="fp8_e4m3", act_bits=None,
                    family="fp", min_capability_sm=80,
                    quantize_dequantize=lambda w: render_native_pqx_weight("FP8_E4M3", w),
                    activation_quantize_dequantize=lambda x: x.clone(),
                )
            if execution_route == "hw_fp8":
                return REGISTRY["FP8_E4M3"]
            raise ValueError(f"FP8_E4M3 does not support execution_route={execution_route!r}")
        elif upper == "NVFP4":
            if execution_route in ("native_gemv", "dequant_blas"):
                return FormatSpec(
                    name="NVFP4",
                    weight_bits=4, group_size=16, scale_bits=8, scale_dtype_name="fp8_e4m3",
                    weight_element_dtype="fp4_e2m1", act_bits=None,
                    family="nv", min_capability_sm=80,
                    quantize_dequantize=lambda w: render_native_pqx_weight("NVFP4", w),
                    activation_quantize_dequantize=lambda x: x.clone(),
                )
            if execution_route == "hw_fp4":
                return REGISTRY["NVFP4"]
            raise ValueError(f"NVFP4 does not support execution_route={execution_route!r}")
        elif upper == "MXFP4":
            if execution_route in ("native_gemv", "dequant_blas"):
                return FormatSpec(
                    name="MXFP4",
                    weight_bits=4, group_size=32, scale_bits=8, scale_dtype_name="uint8_e8m0",
                    weight_element_dtype="fp4_e2m1", act_bits=None,
                    family="mx", min_capability_sm=80,
                    quantize_dequantize=lambda w: render_native_pqx_weight("MXFP4", w),
                    activation_quantize_dequantize=lambda x: x.clone(),
                )
            if execution_route == "hw_fp4":
                return REGISTRY["MXFP4"]
            raise ValueError(f"MXFP4 does not support execution_route={execution_route!r}")
        else:
            raise ValueError(f"unknown PQX native format {name!r} for execution_route={execution_route!r}")

    if upper == "FP8_E4M3_BLOCK":
        return FormatSpec(
            name="FP8_E4M3_BLOCK",
            weight_bits=8, group_size=128, scale_bits=32, scale_dtype_name="fp32",
            weight_element_dtype="fp8_e4m3", scale_block_shape=(128, 128),
            act_bits=None, family="fp", min_capability_sm=80,
            quantize_dequantize=lambda w: render_native_pqx_weight("FP8_E4M3_BLOCK", w),
            activation_quantize_dequantize=lambda x: x.clone(),
        )
    return None
