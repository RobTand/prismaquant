"""Validate EXL3 safetensors tensor inventory and padded shapes from header metadata."""
from .exl3_spec import EXTENDED_HALF_RATES, PAD_TO, exl3_linear_bytes


def check_exl3_header(header, rate, shape=None):
    names = set(header)
    has_ext, has_std = "trellis_ext" in names, "trellis" in names
    if (has_ext == has_std or not {"suh", "svh", "mul1"} <= names
            or not names <= {"trellis", "trellis_ext", "suh", "svh", "mul1", "bias"}):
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
    need_ext = scale_dtype == "BF16" or rate in EXTENDED_HALF_RATES
    if has_ext != need_ext:
        raise ValueError("trellis suffix disagrees with scale dtype or rate")
    trellis = header["trellis_ext" if has_ext else "trellis"]
    layout = exl3_linear_bytes(*(reversed(shape) if shape is not None else (in_pad, out_pad)), rate)
    if shape is not None and (has_ext or (in_pad, out_pad) != (layout.in_pad, layout.out_pad)):
        raise ValueError("EXL3 requires strict FP16 scales padded to the native shape")
    if trellis["dtype"] != "I16" or trellis["shape"] != list(layout.trellis_shape):
        raise ValueError("trellis header disagrees with cache key rate or shape")
    if "bias" in header and (header["bias"]["dtype"] != "F16" or header["bias"]["shape"] != [out_pad]):
        raise ValueError("invalid EXL3 bias header")
