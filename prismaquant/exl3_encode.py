"""Encode nn.Linear weights with exllamav3. Extended operations require backend support.

Upstream mutates ``H_data`` (``finalize_capture_H``) and ``quant_args`` in place. This adapter clones the
Hessian unless the caller opts in, and builds new ``quant_args`` for each linear. Upstream ``refit_scales``
(quantize.py:1673-1755) solves ``su`` without the ``out_hessian_diag``/``H_out`` weights and does not check
``isfinite(c)`` (quantize.py:1735). We do not fork exllamav3, so every returned scale pair is checked here.
Upstream casts ``suh``/``svh`` to FP16 itself (quantize.py:1980-1981): an overflow arrives as ``inf`` and is
refused, and the FP16 balance can only repair subnormal scales. The first linear factors a shared Hessian once.
All users of that Hessian must agree on ``sigma_reg``, ``seed``, ``scaled_hessian``, input rotation and matmul precision.
"""
import copy
from dataclasses import dataclass
import math
import sys
import threading

from .exl3_backend import _load_quantize_backend, check_exl3_backend_capabilities, exl3_device as _normalize_device
from .exl3_spec import (CODEBOOK, EXTENDED_FORMAT, EXT_TRELLIS_SUFFIX, FP16_MAX,
                        FP16_NORMAL_MIN, MUL1_MULTIPLIER, ExtendedEncodeDescriptor,
                        balance_fp16_scales, trellis_linear_bytes)

_NO_SWAP = threading.Lock()
FACTOR_KEY = "_pq_exl3_factor"
SOURCE_KEY = "_pq_exl3_source_id"
_DEFAULT_SIGMA_REG = 0.025
_DEFAULT_INPUT_ROTATION = ("hadamard", 128, True)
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
    precision: str | None = None
    quant_format: str = CODEBOOK
    ka: int | None = None
    period16_mask: int | None = None
    rotation: dict | None = None
    descriptor: ExtendedEncodeDescriptor | None = None
    source_id: str | None = None


@dataclass(frozen=True)
class _Linear:
    weight: object
    h_data: dict
    args: dict
    layout: object
    bias: object
    in_features: int
    out_features: int
    device: object
    factor: tuple
    live_in: object
    live_out: object
    descriptor: ExtendedEncodeDescriptor
    source_id: str | None
    h_source: str | None


def precision_mode():
    """Return ``tf32`` if CUDA matmuls may use TF32, otherwise ``ieee_fp32``."""
    import torch
    reduced = torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != "highest"
    return "tf32" if reduced else "ieee_fp32"


def resolve_no_swap(devices, no_swap=None):
    """A host copy on unified memory is a second copy in one pool, so any unified device requires ``NO_SWAP``."""
    from .memory_management import capability

    unified = any(capability(d).unified for d in devices)
    if no_swap is None:
        return unified
    if type(no_swap) is not bool or unified and not no_swap:
        raise ValueError(f"EXL3 encode refuses NO_SWAP={no_swap!r} on these devices")
    return no_swap


def _input_rotation_key(descriptor):
    if descriptor is None:
        return _DEFAULT_INPUT_ROTATION
    rot = descriptor.rotation_dict
    return (rot["kind"], rot["block_size"], True) if rot["sides"] in ("in_out", "in_only") else ("none", 0, False)


def _factor_key(args, precision, descriptor=None):
    sigma = args.get("sigma_reg", _DEFAULT_SIGMA_REG)
    if type(sigma) not in (int, float) or not math.isfinite(sigma) or sigma < 0:
        raise ValueError(f"EXL3 encode invalid sigma_reg {sigma!r}")
    base = (0.0 if sigma == 0 else float(sigma), args.get("seed"), bool(args.get("scaled_hessian", False)))
    in_rot = _input_rotation_key(descriptor)
    return base + ((precision,) if in_rot == _DEFAULT_INPUT_ROTATION else (in_rot, precision))


def clone_h_data(h_data):
    """Deep copy one Hessian capture so distinct dicts never share tensor storage with each other or the caller."""
    return copy.deepcopy(h_data)


def _pad_and_stage_h(h_data, in_features, in_pad, device):
    import torch
    import torch.nn.functional as F

    H = h_data.get("H") if isinstance(h_data, dict) else None
    if not isinstance(H, torch.Tensor):
        raise ValueError("EXL3 H_data needs a tensor H")
    if H.is_meta:
        if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] != in_pad:
            raise ValueError(f"EXL3 meta Hessian shape {tuple(H.shape)} must be ({in_pad}, {in_pad})")
        h_data["device"] = device
        return
    packed = bool(h_data.get("packed"))
    if packed:
        n = h_data.get("n")
        if type(n) is not int or n != in_pad:
            raise ValueError(f"EXL3 packed Hessian n={n!r} must be {in_pad}")
    else:
        sides = (in_pad,) if h_data.get("finalized") else (in_features, in_pad)
        if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] not in sides:
            raise ValueError(f"EXL3 Hessian shape {tuple(H.shape)} does not fit {in_features} inputs")
    h_data.pop("H_swap_device", None)
    for field in ("H", "L", "su", "diag"):
        tensor = h_data.get(field)
        if isinstance(tensor, torch.Tensor) and not tensor.is_meta and tensor.device != device:
            h_data[field] = tensor.to(device)
    if not packed and h_data["H"].shape[0] < in_pad:
        pad = in_pad - h_data["H"].shape[0]
        h_data["H"] = F.pad(h_data["H"], (0, pad, 0, pad))


def _check_finalized_h(h_data, factor):
    if h_data.get("finalized") and FACTOR_KEY not in h_data:
        raise ValueError(f"finalized Hessian is missing verified {FACTOR_KEY} metadata")
    if FACTOR_KEY in h_data and h_data[FACTOR_KEY] != factor:
        raise ValueError(f"finalized Hessian factor {h_data[FACTOR_KEY]!r} differs from {factor!r}")
    if h_data.get("finalized") and not h_data.get("q_fallback") and not factor[2] and h_data.get("L") is None:
        raise ValueError("finalized unscaled Hessian is missing factor L")


def _source_auth_module():
    return sys.modules.get(f"{__package__}.fp8_block_decode")


def _source_weight(weight, source_id, hessian_source_id):
    """Verify an authenticated source and bind any shared Hessian id to its members."""
    import torch

    if not isinstance(weight, torch.Tensor):
        mod = _source_auth_module()
        if mod is None:
            raise ValueError("EXL3 encode needs a weight tensor or an authenticated source weight")
        tensor, sid = mod.verify_authenticated_source_weight(weight)
        if source_id not in (None, sid):
            raise ValueError("EXL3 source_id differs from the authenticated source")
        weight, source_id = tensor, sid
    if source_id is not None and (type(source_id) is not str or not source_id):
        raise ValueError("EXL3 source ids must be non-empty strings")
    if hessian_source_id is None:
        h_source = source_id
    elif type(hessian_source_id) is str:
        if not hessian_source_id or hessian_source_id != source_id:
            raise ValueError("EXL3 hessian_source_id must match source_id or be a verified shared identity")
        h_source = hessian_source_id
    else:
        mod = _source_auth_module()
        if mod is None:
            raise ValueError("EXL3 hessian_source_id must match source_id or be a verified shared identity")
        h_source = mod.verify_shared_source_identity(hessian_source_id, source_id)
    return weight, source_id, h_source


def _check_source_h(h_data, h_source):
    if SOURCE_KEY in h_data and h_data[SOURCE_KEY] != h_source:
        raise ValueError(f"EXL3 Hessian source {h_data[SOURCE_KEY]!r} differs from {h_source!r}")
    if h_data.get("finalized") and h_source is not None and SOURCE_KEY not in h_data:
        raise ValueError(f"finalized Hessian is missing verified {SOURCE_KEY} metadata")


def _finite_side(value, ndim, sides, name):
    import torch

    if (not isinstance(value, torch.Tensor) or value.ndim != ndim or len(set(value.shape)) != 1
            or value.shape[0] not in sides or not value.isfinite().all() or ndim == 1 and (value < 0).any()):
        raise ValueError(f"{name} must be finite with side {sides}")
    return value


def _check_backend_descriptor(backend, desc):
    check_exl3_backend_capabilities(backend, desc)


def _prepare_linear(weight, H_data, rate=None, devices=None, *, bias=None, refit_scales=True, apply_out_scales=None,
                    out_hessian_diag=None, H_out=None, codebook=CODEBOOK, allow_mutate_h=False, clones=None,
                    keep_alive=None, precision, descriptor=None, quant_format=None, period16_mask=None, ka=None,
                    rotation=None, scale_dtype=None, allow_bf16=False, source_id=None, hessian_source_id=None, **extra):
    import torch
    import torch.nn.functional as F

    fields = dict(rate=rate, quant_format=quant_format, period16_mask=period16_mask, ka=ka,
                  rotation=rotation, scale_dtype=scale_dtype)
    if descriptor is None:
        fields["quant_format"] = CODEBOOK if quant_format is None else quant_format
        descriptor = ExtendedEncodeDescriptor.from_params(**fields)
    elif isinstance(descriptor, ExtendedEncodeDescriptor):
        descriptor.check_fields({k: v for k, v in fields.items() if v is not None})
    else:
        raise ValueError("invalid EXL3 descriptor")
    if type(allow_bf16) is not bool or descriptor.scale_dtype == "bf16" and not allow_bf16:
        raise ValueError("EXL3 BF16 scales require allow_bf16=True")
    if codebook != CODEBOOK or not extra.keys() <= _OPTIONAL_ARGS or type(refit_scales) is not bool \
            or type(allow_mutate_h) is not bool \
            or apply_out_scales is not None and type(apply_out_scales) is not bool:
        raise ValueError(f"EXL3 encode takes codebook {CODEBOOK!r}, boolean switches and {sorted(_OPTIONAL_ARGS)}")
    if type(devices) is not list or not devices:
        raise ValueError("EXL3 encode needs a non-empty device list")
    if not isinstance(H_data, dict) or not isinstance(H_data.get("H"), torch.Tensor):
        raise ValueError("EXL3 H_data needs a tensor H")
    resolved_devices = [_normalize_device(d) for d in devices]
    primary = resolved_devices[0]
    weight, source_id, h_source = _source_weight(weight, source_id, hessian_source_id)
    if (not isinstance(weight, torch.Tensor) or weight.ndim != 2
            or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            or not weight.isfinite().all()):
        raise ValueError("EXL3 encode needs a finite FP16, BF16, FP32 or FP64 nn.Linear weight "
                         "(out_features, in_features). Decode FP8 and packed sources with their scale planes first.")
    out_features, in_features = weight.shape
    layout = trellis_linear_bytes(in_features, out_features, descriptor.tile_words, has_bias=bias is not None)
    args = dict(extra, K=descriptor.rate, devices=[str(d) for d in resolved_devices], mul1=True,
                apply_out_scales=apply_out_scales, no_refit=not refit_scales)
    if descriptor.quant_format == EXTENDED_FORMAT:
        args["descriptor"] = descriptor
    factor = _factor_key(args, precision, descriptor)
    _check_finalized_h(H_data, factor)
    _check_source_h(H_data, h_source)
    if out_hessian_diag is not None:
        args["out_hessian_diag"] = _finite_side(out_hessian_diag, 1, (out_features, layout.out_pad), "out_hessian_diag")
    if H_out is not None:
        n = _finite_side(H_out, 2, (out_features, layout.out_pad), "H_out").shape[0]
        args["H_out"] = F.pad(H_out, (0, layout.out_pad - n) * 2)
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.shape != (out_features,) or not bias.isfinite().all():
            raise ValueError("EXL3 bias must be a finite (out_features,) vector")
        bias = F.pad(bias.detach().half(), (0, layout.out_pad - out_features))
        if not bias.isfinite().all():
            raise ValueError("EXL3 bias overflows FP16")
    raw = weight.detach()
    live_in, live_out = (raw != 0).any(dim=0), (raw != 0).any(dim=1)
    dense = torch.zeros(layout.in_pad, layout.out_pad, dtype=torch.float32, device=primary)
    dense[:in_features, :out_features] = raw.t()
    if allow_mutate_h:
        h_data = H_data
    elif clones is not None and id(H_data) in clones:
        h_data = clones[id(H_data)]
    else:
        h_data = clone_h_data(H_data)
        if clones is not None:
            clones[id(H_data)] = h_data
            if keep_alive is not None:
                keep_alive.append(H_data)
    _pad_and_stage_h(h_data, in_features, layout.in_pad, primary)
    return _Linear(dense, h_data, args, layout, bias, in_features, out_features, primary, factor, live_in, live_out,
                   descriptor, source_id, h_source)


def _within_fp16(x):
    a = x.abs()
    a = a[a != 0]
    return bool(((a >= FP16_NORMAL_MIN) & (a <= FP16_MAX)).all())


def _kept(cast, wide):
    return bool(cast.isfinite().all()) and bool((cast.double().sign() == wide.sign()).all())


def balance_and_cast_scales(su, sv, *, allow_bf16=False, require_wide=False):
    """Return ``(su, sv, scale_dtype, alpha)``: each nonzero scale a normal FP16, signs and exact zeros kept.

    ``(su, sv) -> (alpha * su, sv / alpha)`` leaves the weight unchanged. Without a normal FP16 pair the strict
    profile refuses. ``allow_bf16`` stores the unbalanced scales as BF16 (extended ``bf16_scales``)."""
    import torch

    if require_wide and torch.float16 in (su.dtype, sv.dtype):
        raise ValueError("EXL3 range recovery requires uncast FP32/FP64 scales")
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


def _encoded(item, out_tensors, proxy_error, weight_q, version, allow_bf16, precision):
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
    if bool((suh[:item.in_features][item.live_in.to(suh.device)] == 0).any()):
        raise ValueError("EXL3 suh is zero on a live input channel")
    if bool((svh[:item.out_features][item.live_out.to(svh.device)] == 0).any()):
        raise ValueError("EXL3 svh is zero on a live output channel")
    tensors = dict(out_tensors, suh=suh, svh=svh)
    desc = item.descriptor
    extended = scale_dtype == "bf16" or not desc.is_strict or desc.quant_format == EXTENDED_FORMAT
    final = ExtendedEncodeDescriptor(EXTENDED_FORMAT if extended else CODEBOOK, desc.ka, desc.period16_mask,
                                     dict(desc.rotation_dict, scale_dtype=scale_dtype), scale_dtype)
    if extended and not args.get("no_pack"):
        tensors[EXT_TRELLIS_SUFFIX.lstrip(".")] = tensors.pop("trellis")
    if item.bias is not None:
        tensors["bias"] = item.bias
    meta = {k: args[k] for k in ("apply_out_scales", "out_scales_hessian", "g_scale", "q_fallback") if k in args}
    return EncodedLinear(tensors, proxy_error, scale_dtype, item.in_features, item.out_features, final.rate,
                         meta | {"scale_alpha": alpha}, weight_q, version, precision, quant_format=final.quant_format,
                         ka=final.ka, period16_mask=final.period16_mask, rotation=final.rotation_dict, descriptor=final,
                         source_id=item.source_id)


def _with_no_swap(backend, no_swap, fn, *args):
    """Hold the process lock through the quantizer call and restore ``NO_SWAP`` on exit.

    Both quantizers call ``torch.manual_seed``. Upstream ``quantize_tiles_multigpu`` also shares the pinned
    tile buffers from ``get_pinned`` without a lock. Concurrent calls can mix seeds or overwrite tiles
    even with the same ``NO_SWAP`` setting. Use one process per device for parallel encoding.
    """
    with _NO_SWAP:
        prior, backend.NO_SWAP = backend.NO_SWAP, no_swap
        try:
            return fn(*args)
        finally:
            backend.NO_SWAP = prior


def encode_linear(weight, H_data, rate=None, devices=None, *, return_weight_q=False, allow_bf16=False, no_swap=None,
                  backend=None, **options):
    """Encode ``weight`` (nn.Linear layout ``(out_features, in_features)``) at rate ``K`` with an upstream
    Hessian capture ``H_data``. ``allow_mutate_h`` lets a caller reuse one finalized factor across rates at a
    fixed regularization, seed, Hessian scaling, input rotation and matmul precision. ``weight`` can be an
    authenticated source (``fp8_block_decode.authenticate_source_weight``). Its ``source_id``, or the one the
    caller passes, goes to ``EncodedLinear.source_id``. The Hessian is stamped with ``hessian_source_id``, or
    else the unit's own id, and refuses any other source."""
    return encode_linear_batch([dict(options, weight=weight, H_data=H_data, rate=rate, devices=devices)],
                               return_weight_q=return_weight_q, allow_bf16=allow_bf16, no_swap=no_swap,
                               backend=backend)[0]


def encode_linear_batch(requests, *, return_weight_q=False, allow_bf16=False, no_swap=None, backend=None):
    """Encode each request (``encode_linear`` arguments) and return the results in input order.

    One ``quantize_exl3_batch`` call runs when it honours every request. Otherwise each linear runs through
    ``quantize_exl3``, which alone implements ``H_out``, ``no_pack`` and ``return_weight_q``."""
    backend, version = _load_quantize_backend(backend)
    clones, keep_alive, factors, owners, sources, mode = {}, [], {}, {}, {}, precision_mode()
    items = [_prepare_linear(clones=clones, keep_alive=keep_alive, precision=mode, allow_bf16=allow_bf16, **request)
             for request in requests]
    if not items:
        return []
    for item in items:
        _check_backend_descriptor(backend, item.descriptor)
        hid = id(item.h_data)
        if factors.setdefault(hid, item.factor) != item.factor:
            raise ValueError(f"linears that share a Hessian must share {_FACTOR_ARGS}, input rotation and matmul precision")
        if owners.setdefault(hid, item.device) != item.device:
            raise ValueError("linears that share a Hessian must target the same primary device")
        if sources.setdefault(hid, item.h_source) != item.h_source:
            raise ValueError("linears that share a Hessian must share its hessian_source_id")
    no_swap = resolve_no_swap([d for item in items for d in item.args["devices"]], no_swap)
    first = items[0]
    shared = all(item.h_data is first.h_data for item in items)
    use_batch = len(items) > 1 and not return_weight_q and all(
        item.descriptor == first.descriptor
        and [item.args.get(k) for k in _BATCH_ARGS] == [first.args.get(k) for k in _BATCH_ARGS]
        and item.args.get("H_out") is None and not item.args.get("no_pack")
        and (item.weight.shape == first.weight.shape or shared and item.layout.in_pad == first.layout.in_pad)
        for item in items)

    def _run():
        import torch

        if precision_mode() != mode:  # checked again under the lock, and after the quantizer returns
            raise ValueError("the FP32 matmul mode changed during the EXL3 encode")

        # Pre-finalize every unfinalized capture once so single and batch paths share the same RNG schedule
        # (quantize_exl3 seeds once before finalize+sv; quantize_exl3_batch re-seeds before sv).
        finalized = set()
        for item in items:
            hid = id(item.h_data)
            if hid in finalized:
                continue
            finalized.add(hid)
            if not item.h_data.get("finalized"):
                if "seed" in item.args:
                    torch.manual_seed(item.args["seed"])
                backend.finalize_capture_H(item.h_data, item.args, False)
                if item.h_data.get("finalized"):
                    item.h_data[FACTOR_KEY] = item.factor
                    if item.h_source is not None:
                        item.h_data[SOURCE_KEY] = item.h_source
            _check_finalized_h(item.h_data, item.factor)
        if use_batch:
            results = backend.quantize_exl3_batch([i.weight for i in items], [i.h_data for i in items],
                                                  [i.args for i in items])
            return [(None, proxy, out) for proxy, out in results]
        return [backend.quantize_exl3(item.weight, item.h_data, item.args, return_weight_q) for item in items]

    raw_results = _with_no_swap(backend, no_swap, _run)
    if precision_mode() != mode:
        raise ValueError("the FP32 matmul mode changed during the EXL3 encode")
    return [_encoded(i, out, proxy, wq if return_weight_q else None, version, allow_bf16, mode)
            for i, (wq, proxy, out) in zip(items, raw_results, strict=True)]
