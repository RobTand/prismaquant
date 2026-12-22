"""Deterministic wire-exact native 8-bit encoders for ``pqx-1.0`` checkpoints.

Encodes standalone Linear, stacked QKV/gate_up, and FusedMoE expert weights into the exact physical
tensors verified by ``vllm_pqx.spec_ext.validate_native_leaf``, ``vllm_pqx.delegate.dequant_native_reference``,
and WS-16 ``NATIVE_FP_ABI_VERSION == 1``:

- ``FP8_E4M3``:       per-channel FP8 E4M3FN ``weight [N, K]`` + FP32 ``weight_scale [N, 1]`` (multiplier).
- ``FP8_E4M3_BLOCK``: 128x128 block FP8 E4M3FN ``weight [N, K]`` + FP32 ``weight_scale_inv [ceil(N/128), ceil(K/128)]`` (multiplier).
"""
from __future__ import annotations

import math

import torch

from .digests import bytes_sha256hex

FP8_E4M3_MAX = 448.0
FP8_BLOCK_SIZE = 128
_F32_TINY = float(torch.finfo(torch.float32).tiny)
_F32_MAX = float(torch.finfo(torch.float32).max)

NATIVE_PQX_DESCRIPTORS = {
    "BF16": {"quant_format": "bf16"},
    "FP8_E4M3": {"quant_format": "fp8_e4m3", "scale_strategy": "channel"},
    "FP8_E4M3_BLOCK": {
        "quant_format": "fp8_e4m3",
        "scale_strategy": "block",
        "block_structure": [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE],
    },
}


def _plane_sha256(tensor: torch.Tensor) -> str:
    return bytes_sha256hex(tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())


def _require_weight_2d(weight: torch.Tensor, fmt: str) -> torch.Tensor:
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.shape[0] <= 0 or weight.shape[1] <= 0:
        raise ValueError(f"{fmt}: expected non-empty 2D weight tensor [N, K]")
    if not bool(torch.isfinite(weight.float()).all().item()):
        raise ValueError(f"{fmt}: source weight contains NaN or Inf")
    return weight.detach().contiguous()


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


_ENCODERS = {
    "FP8_E4M3": encode_fp8_channel,
    "FP8_E4M3_BLOCK": encode_fp8_block,
}


def encode_native_pqx_leaf(
    fmt: str,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    compute_pins: bool = True,
) -> tuple[dict, dict[str, torch.Tensor], dict[str, str]]:
    """Encode one native PQX leaf (BF16 / FP8_E4M3 / FP8_E4M3_BLOCK).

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
        if execution_route not in ("native_gemv", "dequant_blas", "hw_fp8", "bf16_blas"):
            raise ValueError(f"unknown PQX execution_route {execution_route!r}")
        if upper == "BF16":
            if execution_route != "bf16_blas":
                raise ValueError(f"BF16 does not support execution_route={execution_route!r}")
            return REGISTRY["BF16"]
        if upper == "FP8_E4M3_BLOCK":
            if execution_route not in ("native_gemv", "dequant_blas"):
                raise ValueError(f"FP8_E4M3_BLOCK does not support execution_route={execution_route!r} (W8A16 only)")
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
