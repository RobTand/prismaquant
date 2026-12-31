"""Exact PQX trellis rates for 16 x 16 tiles, and the ``EXL3_K`` names of the legacy mul1 codec."""
import math
from dataclasses import dataclass

TILE, HALF_MASK = 16, 0xAAAA
URTQ1_QUARTER_RATES_TOKEN = "urtq1_quarter_rates_v1"
MXL1_TOKEN = "dsv41_mxl1_v1"
MXL1_RATES = (2.5, 3, 3.25, 3.5, 3.75)
EXTENDED_RATES_Q16 = range(16, 129)
STRICT_INT_RATES, STRICT_HALF_RATES = tuple(range(1, 9)), (1.5, 2.5, 3.5)
STRICT_RATES = tuple(sorted(STRICT_INT_RATES + STRICT_HALF_RATES))
EXTENDED_HALF_RATES = (4.5, 5.5, 6.5)

def _wire_ok(condition, where):
    if not condition:
        raise ValueError(f"invalid PQX {where}")


def mxl1_q(rate):
    _wire_ok(type(rate) in (int, float) and rate in MXL1_RATES and (type(rate) is int or not rate.is_integer()),
             f"MXL1 rate {rate!r}")
    return int(4 * rate)


@dataclass(frozen=True)
class TileRate:
    ka: int
    mask: int

    @property
    def words(self) -> int:
        return TILE * self.ka + self.mask.bit_count()

    @property
    def k(self) -> int | float:
        return self.words / TILE if self.mask else self.ka


@dataclass(frozen=True)
class ResolvedRate(TileRate):
    def __post_init__(self):
        _wire_ok(type(self.ka) is int and 1 <= self.ka <= 8, "ka")
        _wire_ok(type(self.mask) is int and 0 <= self.mask <= 0xFFFE and (self.ka < 8 or self.mask == 0),
                 "period16_mask")

    @property
    def strict(self) -> bool:
        return self.mask == 0 or (self.mask == HALF_MASK and self.k in STRICT_HALF_RATES)


def resolve_extended_rate(rate, mask=None, *, ka=None) -> ResolvedRate:
    _wire_ok(type(rate) in (int, float) and 1 <= rate <= 8 and math.isfinite(rate)
             and (type(rate) is int or rate != int(rate)), f"rate {rate!r}")
    base = math.floor(rate)
    _wire_ok(ka is None or type(ka) is int and ka == base, f"ka {ka!r} for rate {rate}")
    if mask is None:
        frac = TILE * (rate - base)
        _wire_ok(frac in (0, 8), f"rate {rate} needs an explicit period16_mask")
        mask = HALF_MASK if frac else 0
    resolved = ResolvedRate(base, mask)
    _wire_ok(TILE * rate == resolved.words, f"period16_mask for rate {rate}")
    return resolved


def validate_exl3_rate(rate, *, allow_half_bits=True, allow_extended=False):
    rates = STRICT_RATES if allow_half_bits else STRICT_INT_RATES
    if allow_half_bits and allow_extended:
        rates += EXTENDED_HALF_RATES
    _wire_ok(type(rate) in (int, float) and type(rate) is (int if rate in STRICT_INT_RATES else float) and rate in rates,
             f"rate {rate!r}")
    return rate

def format_exl3_name(rate, *, allow_extended=False):
    k = validate_exl3_rate(rate, allow_extended=allow_extended)
    return f"EXL3_K{k}".replace(".", "P")


_NAMES = {format_exl3_name(k, allow_extended=True): k for k in STRICT_RATES + EXTENDED_HALF_RATES}

def parse_exl3_format_name(name, *, allow_extended=False):
    _wire_ok(type(name) is str and name in _NAMES, f"format {name!r}")
    return validate_exl3_rate(_NAMES[name], allow_extended=allow_extended)


MUL1_MARKER_BYTES = 4  # The L.mul1 I32 marker of a legacy trellis leaf.


@dataclass(frozen=True)
class LinearBytes:
    in_pad: int
    out_pad: int
    trellis_shape: tuple[int, int, int]
    trellis_bytes: int
    suh_bytes: int
    svh_bytes: int
    bias_bytes: int
    resident_bytes: int
    disk_bytes: int
    marker_bytes: int = MUL1_MARKER_BYTES
