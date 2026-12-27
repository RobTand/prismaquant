"""Validate the tensor inventory and shapes of one PQX trellis leaf (URTQ1 or legacy) from header metadata."""
from .urtq_spec import QUANT_FORMAT, check_urtq_tensors
from .pqx_spec import (EXTENDED_FORMAT, EXT_TRELLIS_SUFFIX, PAD_TO, ExtendedEncodeDescriptor,
                        trellis_linear_bytes, validate_exl3_rate)


def check_pqx_header(header, rate, shape=None):
    _check_header(header, ExtendedEncodeDescriptor.from_params(validate_exl3_rate(rate)), shape)


def check_pqx_header_key(header, key, shape=None):
    if key.quant_format == QUANT_FORMAT:
        check_urtq_tensors(header, key.rate, key.scale_dtype, shape, allow_v11=True)
        return
    _check_header(header, key.descriptor, shape)


def check_pqx_header_descriptor(header, descriptor, shape=None):
    _check_header(header, descriptor, shape)


def _check_header(header, descriptor, shape):
    names = set(header)
    ext = EXT_TRELLIS_SUFFIX.lstrip(".")
    has_ext, has_std = ext in names, "trellis" in names
    if (has_ext == has_std or not {"suh", "svh", "mul1"} <= names
            or not names <= {"trellis", ext, "suh", "svh", "mul1", "bias"}):
        raise ValueError("unexpected PQX tensor inventory")
    suh, svh, mul1 = header["suh"], header["svh"], header["mul1"]
    scale_dtype = suh["dtype"]
    if (scale_dtype not in ("F16", "BF16") or svh["dtype"] != scale_dtype
            or mul1["dtype"] != "I32" or mul1["shape"] != []
            or len(suh["shape"]) != 1 or len(svh["shape"]) != 1):
        raise ValueError("invalid PQX scale or marker header")
    in_pad, out_pad = suh["shape"][0], svh["shape"][0]
    if not in_pad or not out_pad or in_pad % PAD_TO or out_pad % PAD_TO:
        raise ValueError("unpadded PQX scale dimensions")
    extended = descriptor.quant_format == EXTENDED_FORMAT
    suffix = descriptor.suffix.lstrip(".")
    if suffix not in names:
        if not extended and scale_dtype == "BF16":
            raise ValueError("the strict profile requires FP16 scales padded to the native shape")
        raise ValueError("trellis suffix disagrees with scale dtype or rate")
    if scale_dtype != ("BF16" if extended and descriptor.scale_dtype == "bf16" else "F16"):
        raise ValueError("PQX scale dtype disagrees with cache key")
    trellis = header[suffix]
    dims = reversed(shape) if shape is not None else (in_pad, out_pad)
    layout = trellis_linear_bytes(*dims, descriptor.tile_words)
    if (in_pad, out_pad) != (layout.in_pad, layout.out_pad):
        raise ValueError("PQX scale dimensions are not padded to the native shape")
    if trellis["dtype"] != "I16" or trellis["shape"] != list(layout.trellis_shape):
        raise ValueError("trellis header disagrees with cache key rate or shape")
    if "bias" in header:
        bias = header["bias"]
        lengths = ([out_pad], [shape[0]]) if extended and shape is not None else ([out_pad],)
        if bias["dtype"] not in (("F16", "BF16") if extended else ("F16",)) or bias["shape"] not in lengths:
            raise ValueError("invalid PQX bias header")
