"""Format hooks of the PQX lane and of UTQ1, its trellis format.

``pqx_compile`` writes UTQ1 leaves into a ``pqx-1.0`` release and ``vllm-pqx`` serves them with ``pqx_ext._utq``.
The ``EXL3_*`` names are the legacy formats of ``exl3_lane``. No model profile selects this lane for the export pipeline."""
import sys
from dataclasses import dataclass

from . import exl3_lane
from .utq_spec import (ACTIVATION_CONTRACT, CODEBOOK, FAMILY, MARKER, utq_linear_bytes, utq_rate,
                        is_utq_format_name, parse_utq_format_name, render_utq1)


def trellis_lane(fmt):
    """The hook module of a PQX trellis format name (``EXL3_*`` or ``UTQ1_*``), or ``None``."""
    if exl3_lane.is_exl3_format_name(fmt):
        return exl3_lane
    return sys.modules[__name__] if is_utq_format_name(fmt) else None


def pqx_format(fmt):
    """True for every format of the PQX lane: a trellis name or a native leaf (``BF16``, ``FP8_E4M3``, ``FP8_E4M3_BLOCK``)."""
    from .pqx_spec import NATIVE_LEAF_FORMATS

    return trellis_lane(fmt) is not None or fmt in NATIVE_LEAF_FORMATS


def _utq_parse_rung(fmt):
    return FAMILY, 16 * utq_rate(parse_utq_format_name(fmt)).words


def utq_format_lane(fmt):
    family, q256 = _utq_parse_rung(fmt)
    return family, ACTIVATION_CONTRACT, q256


def _utq_render(weight, fmt=None, *, qname=None, activations=None, levers=None):
    """The FP32 operator ``W_hat [N, K]``. Stage 1 scores ``dW`` in FP32 against the source."""
    if not levers or "utq_tensors" not in levers:
        raise ValueError(f"{qname}: UTQ1 render requires the encoded utq_tensors")
    t = levers["utq_tensors"]
    if "utq1" in t and int(t["utq1"]) != MARKER:
        raise ValueError(f"{qname}: invalid UTQ1 marker")
    w = render_utq1(*(t[k].to(weight.device) for k in ("ext.trellis", "su", "sv")), parse_utq_format_name(fmt))
    if w.shape != weight.shape:
        raise ValueError(f"{qname}: UTQ1 render shape {tuple(w.shape)} differs from {tuple(weight.shape)}")
    return w


@dataclass(frozen=True, slots=True)
class UtqShapeBits:
    """``FormatSpec.bits_for_shape_fn`` of one rate on an aligned ``[N, K]`` shape. It pickles."""
    rate: int | float

    def __call__(self, shape):
        return 8 * utq_linear_bytes(*reversed(shape), self.rate).disk_bytes


def _utq_format(canonical, *, structure=None):
    from .stock_formats import FormatSpec

    rate = parse_utq_format_name(canonical)
    return FormatSpec(canonical, rate, 16, 16, "fp16", CODEBOOK, family="utq1", bits_for_shape_fn=UtqShapeBits(rate),
                      producer_eligible=False, render_owner="utq1", requires_production_render=True,
                      quantize_dequantize=_utq_render)


def _utq_require_family(value, *, owner):
    if value != FAMILY:
        raise ValueError(f"{owner}: invalid UTQ1 family {value!r}")
    return value


def _utq_signature(fmt, shared_fields, *, structure=None):
    family, activation, q256 = utq_format_lane(fmt)
    fields = dict(family=family, grid=CODEBOOK, activation_contract=activation, q256=str(q256))
    return tuple((k, v) for k, v in fields.items() if k in shared_fields)


def _utq_family_of(fmt):
    return _utq_parse_rung(fmt)[0]


parse_format_name = _utq_parse_rung
format_lane = utq_format_lane
render_production = _utq_render
synthesize_format = _utq_format
format_admitted_in_contexts = exl3_lane.format_admitted_in_contexts
resolved_serving_lane = exl3_lane.resolved_serving_lane
require_canonical_subfamily = _utq_require_family
promotion_class = format_subfamily = _utq_family_of
is_group_option = exl3_lane.is_group_option
fused_signature = _utq_signature
