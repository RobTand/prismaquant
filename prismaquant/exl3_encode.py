"""Encode nn.Linear weights with the unmodified exllamav3 1.7.4 quantizer (``exl3_lib.quantize``).

Upstream mutates ``H_data`` (``finalize_capture_H``) and ``quant_args`` in place. This adapter clones the
Hessian unless the caller opts in, and builds new ``quant_args`` for each linear. Upstream ``refit_scales``
(quantize.py:1673-1755) solves ``su`` without the ``out_hessian_diag``/``H_out`` weights and does not check
``isfinite(c)`` (quantize.py:1735). We do not fork exllamav3, so every returned scale pair is checked here.
Upstream casts ``suh``/``svh`` to FP16 itself (quantize.py:1980-1981): an overflow arrives as ``inf`` and is
refused, and the FP16 balance can only repair subnormal scales. A shared Hessian is factored once, by its first
linear, so the linears that share it must agree on ``sigma_reg``, ``seed`` and ``scaled_hessian``.
"""
import copy
from dataclasses import dataclass
import threading

from .exl3_spec import (CODEBOOK, FP16_MAX, FP16_NORMAL_MIN, MUL1_MULTIPLIER, balance_fp16_scales,
                        exl3_linear_bytes)

_NO_SWAP = threading.Lock()
_OPTIONAL_ARGS = frozenset({"seed", "sigma_reg", "sigma_reg_out", "out_sensitivity", "scaled_hessian", "key",
                            "no_pack", "buf_size_k", "device_ratios"})
_FACTOR_ARGS = ("sigma_reg", "seed", "scaled_hessian")
# quantize_exl3_batch reads these from the first linear only.
_BATCH_ARGS = ("K", "devices", "scaled_hessian", "buf_size_k", "device_ratios")


@dataclass(frozen=True)
class EncodedLinear:
    tensors: dict
    proxy_error: float | None
    scale_dtype: str
    in_features: int
    out_features: int
    rate: int | float
    quant_meta: dict
    weight_q: object = None
    exl3_version: str | None = None


@dataclass(frozen=True)
class _Linear:
    weight: object
    h_data: dict
    args: dict
    layout: object
    bias: object
    in_features: int
    out_features: int


def _load_quantize_backend(backend=None):
    """The upstream quantizer module and its version. A test passes a fake ``backend`` and gets no version."""
    if backend is not None:
        return backend, None
    from exllamav3.modules.quant.exl3_lib import quantize
    from exllamav3.version import __version__
    return quantize, __version__


def resolve_no_swap(devices, no_swap=None):
    """A host copy on unified memory is a second copy in one pool, so any unified device requires ``NO_SWAP``."""
    from .memory_management import capability

    unified = any(capability(d).unified for d in devices)
    if no_swap is None:
        return unified
    if type(no_swap) is not bool or unified and not no_swap:
        raise ValueError(f"EXL3 encode refuses NO_SWAP={no_swap!r} on these devices")
    return no_swap


def clone_h_data(h_data, memo=None):
    """Deep copy. One ``memo`` across a batch keeps a shared Hessian shared, as upstream tests ``hd is H_datas[0]``."""
    return copy.deepcopy(h_data, {} if memo is None else memo)


def _pad_h(h_data, in_features, in_pad):
    import torch
    import torch.nn.functional as F

    H = h_data.get("H") if isinstance(h_data, dict) else None
    if not isinstance(H, torch.Tensor):
        raise ValueError("EXL3 H_data needs a tensor H")
    if H.is_meta or h_data.get("packed"):
        return
    sides = (in_pad,) if h_data.get("finalized") else (in_features, in_pad)
    if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] not in sides:
        raise ValueError(f"EXL3 Hessian shape {tuple(H.shape)} does not fit {in_features} inputs")
    if H.shape[0] < in_pad:
        h_data["H"] = F.pad(H, (0, in_pad - H.shape[0]) * 2)


def _finite_side(value, ndim, sides, name):
    import torch

    if (not isinstance(value, torch.Tensor) or value.ndim != ndim or len(set(value.shape)) != 1
            or value.shape[0] not in sides or not value.isfinite().all() or ndim == 1 and (value < 0).any()):
        raise ValueError(f"{name} must be finite with side {sides}")
    return value


def _prepare_linear(weight, H_data, rate, devices, *, bias=None, refit_scales=True, apply_out_scales=None,
             out_hessian_diag=None, H_out=None, codebook=CODEBOOK, allow_mutate_h=False, memo=None, **extra):
    import torch
    import torch.nn.functional as F

    if codebook != CODEBOOK or not extra.keys() <= _OPTIONAL_ARGS or type(refit_scales) is not bool \
            or apply_out_scales is not None and type(apply_out_scales) is not bool:
        raise ValueError(f"EXL3 encode takes codebook {CODEBOOK!r}, boolean switches and {sorted(_OPTIONAL_ARGS)}")
    if type(devices) is not list or not devices:
        raise ValueError("EXL3 encode needs a non-empty device list")
    if (not isinstance(weight, torch.Tensor) or weight.ndim != 2 or not weight.is_floating_point()
            or not weight.isfinite().all()):
        raise ValueError("EXL3 encode needs a finite floating nn.Linear weight (out_features, in_features)")
    out_features, in_features = weight.shape
    layout = exl3_linear_bytes(in_features, out_features, rate, has_bias=bias is not None)
    dense = torch.zeros(layout.in_pad, layout.out_pad, dtype=torch.float32, device=devices[0])
    dense[:in_features, :out_features] = weight.detach().t()
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.shape != (out_features,) or not bias.isfinite().all():
            raise ValueError("EXL3 bias must be a finite (out_features,) vector")
        bias = F.pad(bias.detach().half(), (0, layout.out_pad - out_features))
        if not bias.isfinite().all():
            raise ValueError("EXL3 bias overflows FP16")
    args = dict(extra, K=rate, devices=list(devices), mul1=True, apply_out_scales=apply_out_scales,
                no_refit=not refit_scales)
    if out_hessian_diag is not None:
        args["out_hessian_diag"] = _finite_side(out_hessian_diag, 1, (out_features, layout.out_pad), "out_hessian_diag")
    if H_out is not None:
        n = _finite_side(H_out, 2, (out_features, layout.out_pad), "H_out").shape[0]
        args["H_out"] = F.pad(H_out, (0, layout.out_pad - n) * 2)
    h_data = H_data if allow_mutate_h else clone_h_data(H_data, memo)
    _pad_h(h_data, in_features, layout.in_pad)
    return _Linear(dense, h_data, args, layout, bias, in_features, out_features)


def _within_fp16(x):
    a = x.abs()
    a = a[a != 0]
    return bool(((a >= FP16_NORMAL_MIN) & (a <= FP16_MAX)).all())


def _kept(cast, wide):
    return bool(cast.isfinite().all()) and bool((cast.double().sign() == wide.sign()).all())


def balance_and_cast_scales(su, sv, *, allow_bf16=False):
    """Return ``(su, sv, scale_dtype, alpha)``: each nonzero scale a normal FP16, signs and exact zeros kept.

    ``(su, sv) -> (alpha * su, sv / alpha)`` leaves the weight unchanged. Without a normal FP16 pair the strict
    profile refuses. ``allow_bf16`` stores the unbalanced scales as BF16 (extended ``bf16_scales``)."""
    import torch

    if not (su.isfinite().all() and sv.isfinite().all()):
        raise ValueError("EXL3 scales are not finite")
    if su.dtype == sv.dtype == torch.float16 and _within_fp16(su) and _within_fp16(sv):
        return su, sv, "fp16", 1.0
    wide = su.double(), sv.double()
    extrema = []
    for x in wide:
        a = x.abs()[x != 0]
        extrema += (float(a.min()), float(a.max())) if a.numel() else (None, None)
    plan = balance_fp16_scales(*extrema)
    if plan.feasible:
        cast = (wide[0] * plan.alpha).half(), (wide[1] / plan.alpha).half()
        if all(_kept(c, w) and _within_fp16(c) for c, w in zip(cast, wide)):
            return *cast, "fp16", plan.alpha
    if not allow_bf16:
        raise ValueError("EXL3 scales have no normal FP16 balance, and the strict profile has no BF16 scales")
    cast = su.to(torch.bfloat16), sv.to(torch.bfloat16)
    if not all(_kept(c, w) for c, w in zip(cast, wide)):
        raise ValueError("EXL3 scales do not survive a BF16 cast")
    return *cast, "bf16", 1.0


def _encoded(item, out_tensors, proxy_error, weight_q, version, allow_bf16):
    import torch

    layout, args = item.layout, item.args
    if not {"suh", "svh", "trellis", "mul1"} <= out_tensors.keys() or "mcg" in out_tensors:
        raise ValueError(f"EXL3 encoder returned {sorted(out_tensors)}, not a mul1 linear")
    marker = out_tensors["mul1"]
    if (marker.dtype != torch.int32 or marker.shape != ()
            or bytes(marker.reshape(1).cpu().view(torch.uint8).tolist()) != MUL1_MULTIPLIER.to_bytes(4, "little")):
        raise ValueError("EXL3 encoder returned a wrong mul1 marker")
    trellis, suh, svh = (out_tensors[k] for k in ("trellis", "suh", "svh"))
    if suh.shape != (layout.in_pad,) or svh.shape != (layout.out_pad,) or not args.get("no_pack") and (
            trellis.dtype != torch.int16 or tuple(trellis.shape) != layout.trellis_shape):
        raise ValueError("EXL3 encoder tensors differ from the priced layout")
    suh, svh, scale_dtype, alpha = balance_and_cast_scales(suh, svh, allow_bf16=allow_bf16)
    tensors = dict(out_tensors, suh=suh, svh=svh) | ({} if item.bias is None else {"bias": item.bias})
    meta = {k: args[k] for k in ("apply_out_scales", "out_scales_hessian", "g_scale", "q_fallback") if k in args}
    return EncodedLinear(tensors, proxy_error, scale_dtype, item.in_features, item.out_features, args["K"],
                         meta | {"scale_alpha": alpha}, weight_q, version)


def _with_no_swap(backend, no_swap, fn, *args):
    """``NO_SWAP`` is a process global: hold it for the whole call and restore it after."""
    with _NO_SWAP:
        prior, backend.NO_SWAP = backend.NO_SWAP, no_swap
        try:
            return fn(*args)
        finally:
            backend.NO_SWAP = prior


def encode_linear(weight, H_data, rate, devices, *, return_weight_q=False, allow_bf16=False, no_swap=None,
                  backend=None, **options):
    """Encode ``weight`` (nn.Linear layout ``(out_features, in_features)``) at rate ``K`` with an upstream
    Hessian capture ``H_data``. ``allow_mutate_h`` lets a caller reuse one finalized factor across rates at a
    fixed ``(sigma_reg, seed)``."""
    return encode_linear_batch([dict(options, weight=weight, H_data=H_data, rate=rate, devices=devices)],
                               return_weight_q=return_weight_q, allow_bf16=allow_bf16, no_swap=no_swap,
                               backend=backend)[0]


def encode_linear_batch(requests, *, return_weight_q=False, allow_bf16=False, no_swap=None, backend=None):
    """Encode each request (``encode_linear`` arguments) and return the results in input order.

    One ``quantize_exl3_batch`` call runs when it honours every request. Otherwise each linear runs through
    ``quantize_exl3``, which alone implements ``H_out``, ``no_pack`` and ``return_weight_q``."""
    backend, version = _load_quantize_backend(backend)
    memo, factors = {}, {}
    items = [_prepare_linear(memo=memo, **request) for request in requests]
    if not items:
        return []
    for item in items:
        factor = [item.args.get(k) for k in _FACTOR_ARGS]
        if factors.setdefault(id(item.h_data), factor) != factor:
            raise ValueError(f"linears that share a Hessian must share {_FACTOR_ARGS}")
    no_swap = resolve_no_swap([d for item in items for d in item.args["devices"]], no_swap)
    first = items[0]
    shared = all(item.h_data is first.h_data for item in items)
    if len(items) > 1 and not return_weight_q and all(
            [item.args.get(k) for k in _BATCH_ARGS] == [first.args.get(k) for k in _BATCH_ARGS]
            and item.args.get("H_out") is None and not item.args.get("no_pack")
            and (item.weight.shape == first.weight.shape or shared and item.layout.in_pad == first.layout.in_pad)
            for item in items):
        results = _with_no_swap(backend, no_swap, backend.quantize_exl3_batch, [i.weight for i in items],
                        [i.h_data for i in items], [i.args for i in items])
        return [_encoded(i, out, proxy, None, version, allow_bf16) for i, (proxy, out) in zip(items, results, strict=True)]
    encoded = []
    for item in items:
        weight_q, proxy, out = _with_no_swap(backend, no_swap, backend.quantize_exl3, item.weight, item.h_data, item.args,
                                     return_weight_q)
        encoded.append(_encoded(item, out, proxy, weight_q if return_weight_q else None, version, allow_bf16))
    return encoded
