"""Validate EXL3 safetensors tensor inventory and padded shapes from header metadata."""
from .exl3_spec import (EXTENDED_FORMAT, EXTENDED_HALF_RATES, EXT_TRELLIS_SUFFIX, PAD_TO, exl3_linear_bytes,
                        resolve_extended_rate, trellis_linear_bytes)


def check_exl3_header(header, rate, shape=None):
    _check_header(header, rate, shape, None)


def check_exl3_header_key(header, key, shape=None):
    _check_header(header, key.rate, shape, key)


def _check_header(header, rate, shape, key):
    names = set(header)
    ext = EXT_TRELLIS_SUFFIX.lstrip(".")
    has_ext, has_std = ext in names, "trellis" in names
    if (has_ext == has_std or not {"suh", "svh", "mul1"} <= names
            or not names <= {"trellis", ext, "suh", "svh", "mul1", "bias"}):
        raise ValueError("unexpected EXL3 tensor inventory")
    suh, svh, mul1 = header["suh"], header["svh"], header["mul1"]
    scale_dtype = suh["dtype"]
    if (scale_dtype not in ("F16", "BF16") or svh["dtype"] != scale_dtype
            or mul1["dtype"] != "I32" or mul1["shape"] != []
            or len(suh["shape"]) != 1 or len(svh["shape"]) != 1):
        raise ValueError("invalid EXL3 scale or marker header")
    in_pad, out_pad = suh["shape"][0], svh["shape"][0]
    if not in_pad or not out_pad or in_pad % PAD_TO or out_pad % PAD_TO:
        raise ValueError("unpadded EXL3 scale dimensions")
    extended = key is not None and key.quant_format == EXTENDED_FORMAT
    need_ext = extended if key is not None else scale_dtype == "BF16" or rate in EXTENDED_HALF_RATES
    if has_ext != need_ext:
        raise ValueError("trellis suffix disagrees with scale dtype or rate")
    if key is not None and scale_dtype != ("BF16" if extended and key.scale_dtype == "bf16" else "F16"):
        raise ValueError("EXL3 scale dtype disagrees with cache key")
    trellis = header[ext if has_ext else "trellis"]
    dims = reversed(shape) if shape is not None else (in_pad, out_pad)
    if extended:
        layout = trellis_linear_bytes(*dims, resolve_extended_rate(rate, key.period16_mask).words)
    else:
        layout = exl3_linear_bytes(*dims, rate)
    if shape is not None and has_ext and not extended:
        raise ValueError("EXL3 requires strict FP16 scales padded to the native shape")
    if (in_pad, out_pad) != (layout.in_pad, layout.out_pad):
        raise ValueError("EXL3 scale dimensions are not padded to the native shape")
    if trellis["dtype"] != "I16" or trellis["shape"] != list(layout.trellis_shape):
        raise ValueError("trellis header disagrees with cache key rate or shape")
    if "bias" in header:
        bias = header["bias"]
        lengths = ([out_pad], [shape[0]]) if extended and shape is not None else ([out_pad],)
        if bias["dtype"] not in (("F16", "BF16") if extended else ("F16",)) or bias["shape"] not in lengths:
            raise ValueError("invalid EXL3 bias header")
