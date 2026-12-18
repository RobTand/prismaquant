"""EXL3 format hooks. No runtime or export profile is active."""
from dataclasses import dataclass

FAMILY = "EXL3_MUL1"


def is_exl3_format_name(fmt):
    return isinstance(fmt, str) and fmt.startswith("EXL3_")

def _mul1_rung(fmt):
    from .exl3_spec import parse_exl3_format_name, rate_to_q256
    return FAMILY, rate_to_q256(parse_exl3_format_name(fmt))

def exl3_format_lane(fmt):
    family, rate = _mul1_rung(fmt)
    return family, "fp16_unquantized", rate

def raw_passthrough_rate():
    from .exl3_spec import RAW_PASSTHROUGH_Q256
    return FAMILY, RAW_PASSTHROUGH_Q256

def _exl3_render(weight, fmt=None, *, qname=None, activations=None, levers=None):
    from .exl3_pool import decode_linear_tensors
    from .exl3_spec import parse_exl3_format_name

    if not levers or "exl3_tensors" not in levers:
        raise ValueError(f"{qname}: EXL3 render requires the encoded exl3_tensors")
    return decode_linear_tensors(levers["exl3_tensors"], *reversed(weight.shape), parse_exl3_format_name(fmt),
                                 dtype=weight.dtype, device=weight.device, backend=levers.get("exl3_backend"),
                                 exl3_version=levers.get("exl3_version"))


@dataclass(frozen=True, slots=True)
class Exl3ShapeBits:
    """``FormatSpec.bits_for_shape_fn`` of one rate. Two synthesized specs compare equal; this callable pickles."""
    rate: int | float

    def __call__(self, shape):
        from .exl3_spec import exl3_linear_bytes
        return 8 * exl3_linear_bytes(*reversed(shape), self.rate).disk_bytes

def _exl3_format(canonical, *, structure=None):
    from .exl3_spec import PAD_TO, CODEBOOK, parse_exl3_format_name
    from .stock_formats import FormatSpec

    rate = parse_exl3_format_name(canonical)
    return FormatSpec(canonical, rate, PAD_TO, 16, "fp16", CODEBOOK, family="exl3",
                      bits_for_shape_fn=Exl3ShapeBits(rate),
                      producer_eligible=False, render_owner="exl3", requires_production_render=True,
                      quantize_dequantize=render_production)

def _exl3_admitted(canonical, contexts):
    return False

def _exl3_serving(fmt, *, runtime_version, serving_context=None):
    return None

def _require_mul1(value, *, owner):
    if value != FAMILY:
        raise ValueError(f"{owner}: invalid EXL3 family {value!r}")
    return value

def _mul1_family(fmt):
    return _mul1_rung(fmt)[0]

def _exl3_group_option(fmt):
    return False

def _mul1_signature(fmt, shared_fields, *, structure=None):
    family, activation, q256 = exl3_format_lane(fmt)
    fields = dict(family=family, grid="mul1", activation_contract=activation, q256=str(q256))
    return tuple((k, v) for k, v in fields.items() if k in shared_fields)


parse_format_name = _mul1_rung
format_lane = exl3_format_lane
render_production = _exl3_render
synthesize_format = _exl3_format
format_admitted_in_contexts = _exl3_admitted
resolved_serving_lane = _exl3_serving
require_canonical_subfamily = _require_mul1
promotion_class = format_subfamily = _mul1_family
is_group_option = _exl3_group_option
fused_signature = _mul1_signature
