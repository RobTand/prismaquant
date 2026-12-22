"""Format hooks of the legacy ``EXL3_*`` names (mul1 and RTQ1) in the PQX lane: comparison controls, not the PQX product format."""
from dataclasses import dataclass
import re

from .pqx_spec import (CODEBOOK, COMPAT_EXTENDED, EXTENDED_FORMAT, ExtendedEncodeDescriptor, ResolvedRate,
                        extended_leaf_tokens, parse_exl3_format_name)

FAMILY = "EXL3_MUL1"
EXTENDED_FAMILY = "EXL3_EXT"


def is_exl3_format_name(fmt):
    return isinstance(fmt, str) and fmt.startswith("EXL3_")

def _mul1_rung(fmt):
    from .pqx_spec import rate_to_q256
    return FAMILY, rate_to_q256(parse_exl3_format_name(fmt))

def format_extended_name(ka, mask) -> str:
    r = ResolvedRate(ka, mask)
    return f"{EXTENDED_FAMILY}_KA{r.ka}_M{r.mask:04X}"

def parse_extended_format_name(fmt) -> ResolvedRate:
    match = isinstance(fmt, str) and re.fullmatch(r"EXL3_EXT_KA([1-8])_M([0-9A-F]{4})", fmt)
    if not match:
        raise ValueError(f"invalid extended EXL3 format {fmt!r}")
    return ResolvedRate(int(match[1]), int(match[2], 16))

def descriptor_for_format(fmt, descriptor=None, *, compat_profile=None, must_understand=()):
    """Bind the format name to the exact mask. A pool descriptor supplies the rotation and scale type."""
    if descriptor is not None and not isinstance(descriptor, ExtendedEncodeDescriptor):
        raise ValueError("invalid EXL3 descriptor")
    if isinstance(fmt, str) and fmt.startswith("EXL3_EXT_"):
        r = parse_extended_format_name(fmt)
        if descriptor is None:
            descriptor = ExtendedEncodeDescriptor.from_params(r.k, quant_format=EXTENDED_FORMAT, period16_mask=r.mask)
        matches = descriptor.quant_format == EXTENDED_FORMAT and descriptor.resolved == r
        if compat_profile is not None:
            if compat_profile != COMPAT_EXTENDED:
                raise ValueError(f"strict PQX forbids extended format {fmt}")
            required = extended_leaf_tokens(EXTENDED_FORMAT, r.k, r.mask, descriptor.rotation_dict)
            if not required <= frozenset(must_understand):
                raise ValueError(f"{fmt} requires must_understand {sorted(required)}")
    else:
        rate = parse_exl3_format_name(fmt)
        if descriptor is None:
            descriptor = ExtendedEncodeDescriptor.from_params(rate)
        matches = descriptor.quant_format == CODEBOOK and descriptor.rate == rate
    if not matches:
        raise ValueError(f"{fmt}: different PQX cache key or descriptor")
    return descriptor

def extended_format_lane(ka, mask) -> tuple[str, str, int]:
    return EXTENDED_FAMILY, "fp16_unquantized", 16 * ResolvedRate(ka, mask).words

def _parse_rung(fmt):
    if isinstance(fmt, str) and fmt.startswith("EXL3_EXT_"):
        return EXTENDED_FAMILY, 16 * parse_extended_format_name(fmt).words
    return _mul1_rung(fmt)

def exl3_format_lane(fmt):
    family, rate = _parse_rung(fmt)
    return family, "fp16_unquantized", rate

def raw_passthrough_rate():
    from .pqx_spec import RAW_PASSTHROUGH_Q256
    return FAMILY, RAW_PASSTHROUGH_Q256

def _exl3_render(weight, fmt=None, *, qname=None, activations=None, levers=None):
    """The decoded operator in FP32, so Stage 1 prices the served weight and not a source-dtype rounding of it."""
    import torch
    from .pqx_pool import decode_linear_tensors

    if not levers or "exl3_tensors" not in levers:
        raise ValueError(f"{qname}: EXL3 render requires the encoded exl3_tensors")
    desc = descriptor_for_format(fmt, levers.get("exl3_descriptor"))
    return decode_linear_tensors(levers["exl3_tensors"], *reversed(weight.shape), descriptor=desc,
                                 dtype=torch.float32, device=weight.device, backend=levers.get("exl3_backend"),
                                 exl3_version=levers.get("exl3_version"))


@dataclass(frozen=True, slots=True)
class Exl3ShapeBits:
    """``FormatSpec.bits_for_shape_fn`` of one rate. Two synthesized specs compare equal; this callable pickles."""
    rate: int | float
    tile_words: int | None = None

    def __call__(self, shape):
        from .pqx_spec import exl3_linear_bytes, trellis_linear_bytes
        if self.tile_words is not None:
            return 8 * trellis_linear_bytes(*reversed(shape), self.tile_words).disk_bytes
        return 8 * exl3_linear_bytes(*reversed(shape), self.rate).disk_bytes

def _exl3_format(canonical, *, structure=None):
    from .pqx_spec import PAD_TO
    from .stock_formats import FormatSpec

    if isinstance(canonical, str) and canonical.startswith("EXL3_EXT_"):
        r = parse_extended_format_name(canonical)
        rate, words = r.k, r.words
    else:
        rate, words = parse_exl3_format_name(canonical), None
    return FormatSpec(canonical, rate, PAD_TO, 16, "fp16", CODEBOOK, family="exl3",
                      bits_for_shape_fn=Exl3ShapeBits(rate, words),
                      producer_eligible=False, render_owner="exl3", requires_production_render=True,
                      quantize_dequantize=render_production)

def _exl3_admitted(canonical, contexts):
    return False

def _exl3_serving(fmt, *, runtime_version, serving_context=None):
    return None

def _require_family(value, *, owner):
    if value not in (FAMILY, EXTENDED_FAMILY):
        raise ValueError(f"{owner}: invalid EXL3 family {value!r}")
    return value

def _format_family(fmt):
    return _parse_rung(fmt)[0]

def _exl3_group_option(fmt):
    return False

def _mul1_signature(fmt, shared_fields, *, structure=None):
    family, activation, q256 = exl3_format_lane(fmt)
    fields = dict(family=family, grid="mul1", activation_contract=activation, q256=str(q256))
    return tuple((k, v) for k, v in fields.items() if k in shared_fields)


parse_format_name = _parse_rung
format_lane = exl3_format_lane
render_production = _exl3_render
synthesize_format = _exl3_format
format_admitted_in_contexts = _exl3_admitted
resolved_serving_lane = _exl3_serving
require_canonical_subfamily = _require_family
promotion_class = format_subfamily = _format_family
is_group_option = _exl3_group_option
fused_signature = _mul1_signature
