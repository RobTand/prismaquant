"""ATGQ1 format hooks, beside ``exl3_lane``. ATGQ1 is research-only: no profile exports it and no runtime serves it."""
import sys
from dataclasses import dataclass

from . import exl3_lane
from .atgq_spec import (ACTIVATION_CONTRACT, CODEBOOK, FAMILY, MARKER, atgq_linear_bytes, atgq_rate,
                        is_atgq_format_name, parse_atgq_format_name, render_atgq1)


def trellis_lane(fmt):
    """The hook module of a PQX trellis format name (``EXL3_*`` or ``ATGQ1_*``), or ``None``."""
    if exl3_lane.is_exl3_format_name(fmt):
        return exl3_lane
    return sys.modules[__name__] if is_atgq_format_name(fmt) else None


def pqx_format(fmt):
    """True for every format of the PQX lane: a trellis name or a native leaf (``BF16``, ``FP8_E4M3``, ``NVFP4``)."""
    from .exl3_spec import NATIVE_LEAF_FORMATS

    return trellis_lane(fmt) is not None or fmt in NATIVE_LEAF_FORMATS


def _atgq_parse_rung(fmt):
    return FAMILY, 16 * atgq_rate(parse_atgq_format_name(fmt)).words


def atgq_format_lane(fmt):
    family, q256 = _atgq_parse_rung(fmt)
    return family, ACTIVATION_CONTRACT, q256


def _atgq_render(weight, fmt=None, *, qname=None, activations=None, levers=None):
    """The FP32 operator ``W_hat [N, K]``. Stage 1 scores ``dW`` in FP32 against the source."""
    if not levers or "atgq_tensors" not in levers:
        raise ValueError(f"{qname}: ATGQ1 render requires the encoded atgq_tensors")
    t = levers["atgq_tensors"]
    if "atgq1" in t and int(t["atgq1"]) != MARKER:
        raise ValueError(f"{qname}: invalid ATGQ1 marker")
    w = render_atgq1(*(t[k].to(weight.device) for k in ("ext.trellis", "su", "sv")), parse_atgq_format_name(fmt))
    if w.shape != weight.shape:
        raise ValueError(f"{qname}: ATGQ1 render shape {tuple(w.shape)} differs from {tuple(weight.shape)}")
    return w


@dataclass(frozen=True, slots=True)
class AtgqShapeBits:
    """``FormatSpec.bits_for_shape_fn`` of one rate on an aligned ``[N, K]`` shape. It pickles."""
    rate: int | float

    def __call__(self, shape):
        return 8 * atgq_linear_bytes(*reversed(shape), self.rate).disk_bytes


def _atgq_format(canonical, *, structure=None):
    from .stock_formats import FormatSpec

    rate = parse_atgq_format_name(canonical)
    return FormatSpec(canonical, rate, 16, 16, "fp16", CODEBOOK, family="atgq1", bits_for_shape_fn=AtgqShapeBits(rate),
                      producer_eligible=False, render_owner="atgq1", requires_production_render=True,
                      quantize_dequantize=_atgq_render)


def _atgq_require_family(value, *, owner):
    if value != FAMILY:
        raise ValueError(f"{owner}: invalid ATGQ1 family {value!r}")
    return value


def _atgq_signature(fmt, shared_fields, *, structure=None):
    family, activation, q256 = atgq_format_lane(fmt)
    fields = dict(family=family, grid=CODEBOOK, activation_contract=activation, q256=str(q256))
    return tuple((k, v) for k, v in fields.items() if k in shared_fields)


def _atgq_family_of(fmt):
    return _atgq_parse_rung(fmt)[0]


parse_format_name = _atgq_parse_rung
format_lane = atgq_format_lane
render_production = _atgq_render
synthesize_format = _atgq_format
format_admitted_in_contexts = exl3_lane.format_admitted_in_contexts
resolved_serving_lane = exl3_lane.resolved_serving_lane
require_canonical_subfamily = _atgq_require_family
promotion_class = format_subfamily = _atgq_family_of
is_group_option = exl3_lane.is_group_option
fused_signature = _atgq_signature
