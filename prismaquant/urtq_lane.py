"""Format hooks of the PQX lane and of URTQ1, its trellis format.

``pqx_compile`` writes URTQ1 leaves into a PQX release and ``vllm-pqx`` serves them with ``pqx_ext._urtq``.
The ``EXL3_*`` names are the legacy formats of ``exl3_lane``. No model profile selects this lane for the export pipeline."""
import sys
from dataclasses import dataclass

from . import exl3_lane
from .urtq_names import MXL1, is_mxl1_format_name, parse_mxl1_format_name
from .urtq_spec import (ACTIVATION_CONTRACT, CODEBOOK, FAMILY, URTQ1_MARKER, urtq_linear_bytes, urtq_rate,
                        is_urtq_format_name, parse_urtq_format_name, render_urtq1)


def trellis_lane(fmt):
    """The hook module of a PQX trellis format name (``EXL3_*``, ``MXL1_*`` or ``URTQ1_*``), or ``None``."""
    if exl3_lane.is_exl3_format_name(fmt):
        return exl3_lane
    return sys.modules[__name__] if is_urtq_format_name(fmt) or is_mxl1_format_name(fmt) else None


def pqx_format(fmt):
    """True for every format of the PQX lane: a trellis name or a native leaf (``BF16``, ``FP8_E4M3``, ``FP8_E4M3_BLOCK``)."""
    from .pqx_spec import NATIVE_LEAF_FORMATS

    return trellis_lane(fmt) is not None or fmt in NATIVE_LEAF_FORMATS


def restamp_topology(payload, profile, *, input_sha256=None):
    from .serving_scope import restamp_unit_topology

    return restamp_unit_topology(payload, profile, input_sha256=input_sha256)


def uniform_control_dominance(grid, q256, shape_multiset, *, expected_control_bits=None):
    """Check exact wire bits. Each higher rate adds words to every tile at fixed scale and marker costs."""
    from .pqx_spec import exl3_linear_bytes, q256_to_rate

    price = {CODEBOOK: urtq_linear_bytes, exl3_lane.CODEBOOK: exl3_linear_bytes}.get(grid)
    if price is None:
        raise ValueError(f"unsupported PQX control grid {grid!r}")
    rate = q256_to_rate(q256, allow_extended=grid == CODEBOOK)
    bits = 0
    for rows, cols, count in shape_multiset:
        if type(count) is not int or count <= 0:
            raise ValueError("a control shape needs a positive count")
        bits += 8 * count * price(cols, rows, rate).disk_bytes
    if not bits:
        raise ValueError("an empty control has no priced shapes")
    if expected_control_bits is not None and bits != expected_control_bits:
        raise ValueError(f"control manifest bits {expected_control_bits} disagree with priced wire bits {bits}")
    return None


def _urtq_parse_rung(fmt, *, allow_v11=False):
    if is_mxl1_format_name(fmt):
        return MXL1, int(256 * parse_mxl1_format_name(fmt))
    rate = parse_urtq_format_name(fmt, allow_v11=allow_v11)
    return FAMILY, 16 * urtq_rate(rate, allow_v11=allow_v11).words


def urtq_format_lane(fmt, *, allow_v11=False):
    family, q256 = _urtq_parse_rung(fmt, allow_v11=allow_v11)
    return family, "bf16" if family == MXL1 else ACTIVATION_CONTRACT, q256


def _urtq_render(weight, fmt=None, *, qname=None, activations=None, levers=None):
    """The FP32 operator ``W_hat [N, K]``. Stage 1 scores ``dW`` in FP32 against the source."""
    if is_mxl1_format_name(fmt):
        from .urtq_spec import render_mxl1
        t = (levers or {}).get("mxl1_tensors")
        if not t or set(t) != {"mxl1_trellis", "mxl1_plane"}:
            raise ValueError(f"{qname}: MXL1 render requires the stored pair")
        w = render_mxl1(t["mxl1_trellis"].to(weight.device), t["mxl1_plane"], parse_mxl1_format_name(fmt))
        if w.shape != weight.shape:
            raise ValueError(f"{qname}: MXL1 shape differs from source")
        return w
    if not levers or "urtq_tensors" not in levers:
        raise ValueError(f"{qname}: URTQ1 render requires the encoded urtq_tensors")
    t = levers["urtq_tensors"]
    if "urtq1" in t and int(t["urtq1"]) != URTQ1_MARKER:
        raise ValueError(f"{qname}: invalid URTQ1 marker")
    w = render_urtq1(*(t[k].to(weight.device) for k in ("ext.trellis", "su", "sv")), parse_urtq_format_name(fmt))
    if w.shape != weight.shape:
        raise ValueError(f"{qname}: URTQ1 render shape {tuple(w.shape)} differs from {tuple(weight.shape)}")
    return w


@dataclass(frozen=True, slots=True)
class UrtqShapeBits:
    """``FormatSpec.bits_for_shape_fn`` of one rate on an aligned ``[N, K]`` shape. It pickles."""
    rate: int | float

    def __call__(self, shape):
        return 8 * urtq_linear_bytes(*reversed(shape), self.rate).disk_bytes


def _mxl1_shape_bits(shape):
    raise ValueError(f"MXL1 {shape} requires the actual exponent span and exception count")


def _urtq_format(canonical, *, structure=None):
    from .stock_formats import FormatSpec

    if is_mxl1_format_name(canonical):
        return FormatSpec(canonical, parse_mxl1_format_name(canonical), 32, 8, "uint8_e8m0", "fp4_e2m1",
                          family="mxl1", bits_for_shape_fn=_mxl1_shape_bits, min_capability_sm=121,
                          producer_eligible=False, render_owner="mxl1", requires_production_render=True,
                          quantize_dequantize=_urtq_render)
    rate = parse_urtq_format_name(canonical)
    return FormatSpec(canonical, rate, 16, 16, "fp16", CODEBOOK, family="urtq1", bits_for_shape_fn=UrtqShapeBits(rate),
                      producer_eligible=False, render_owner="urtq1", requires_production_render=True,
                      quantize_dequantize=_urtq_render)


def _urtq_require_family(value, *, owner):
    if value not in (FAMILY, MXL1):
        raise ValueError(f"{owner}: invalid PQX trellis family {value!r}")
    return value


def _urtq_signature(fmt, shared_fields, *, structure=None):
    family, activation, q256 = urtq_format_lane(fmt)
    fields = dict(family=family, grid="mxl1" if family == MXL1 else CODEBOOK, activation_contract=activation, q256=str(q256))
    return tuple((k, v) for k, v in fields.items() if k in shared_fields)


def _urtq_family_of(fmt):
    return _urtq_parse_rung(fmt)[0]


parse_format_name = _urtq_parse_rung
format_lane = urtq_format_lane
render_production = _urtq_render
synthesize_format = _urtq_format
format_admitted_in_contexts = exl3_lane.format_admitted_in_contexts
resolved_serving_lane = exl3_lane.resolved_serving_lane
require_canonical_subfamily = _urtq_require_family
promotion_class = format_subfamily = _urtq_family_of
is_group_option = exl3_lane.is_group_option
fused_signature = _urtq_signature
