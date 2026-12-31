"""Exact URTQ1 tile rates and PACT names."""
from .pqx_rates import HALF_MASK, MXL1_RATES, MXL1_TOKEN, URTQ1_QUARTER_RATES_TOKEN, ResolvedRate, TileRate, mxl1_q

FAMILY = "URTQ1"
RATES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8)
_QUARTERS = {0.5: TileRate(0, 0x5555), 0.75: TileRate(0, 0x7777),
             1.25: TileRate(1, 0x1111), 1.75: TileRate(1, 0x7777)}
QUARTER_RATES = tuple(_QUARTERS)
RATES_V11 = tuple(sorted(RATES + QUARTER_RATES))
_TILES = {k: ResolvedRate(int(k), HALF_MASK if type(k) is float else 0) for k in RATES} | _QUARTERS


def allows_v11(plan) -> bool:
    return URTQ1_QUARTER_RATES_TOKEN in plan.get("must_understand", ())


def is_v11_quarter_rate(rate) -> bool:
    return type(rate) is float and rate in _QUARTERS


def urtq_rate(rate, *, allow_v11=False) -> TileRate:
    if type(rate) not in (int, float) or rate not in _TILES or type(rate) is float and rate.is_integer():
        raise ValueError(f"invalid URTQ1 rate {rate!r}")
    if rate in _QUARTERS and allow_v11 is not True:
        raise ValueError(f"invalid URTQ1 rate {rate!r} without {URTQ1_QUARTER_RATES_TOKEN}")
    return _TILES[rate]


def k2_of(rate) -> int:
    return urtq_rate(rate).words // 8


def k4_of(rate) -> int:
    return urtq_rate(rate, allow_v11=True).words // 4


def format_urtq_name(rate, *, allow_v11=False) -> str:
    r = urtq_rate(rate, allow_v11=allow_v11)
    return f"{FAMILY}_KA{r.ka}_M{r.mask:04X}"


_NAMES = {format_urtq_name(k, allow_v11=True): k for k in RATES_V11}


def is_urtq_format_name(fmt) -> bool:
    return isinstance(fmt, str) and fmt.startswith(FAMILY + "_")


def parse_urtq_format_name(fmt, *, allow_v11=False):
    if not (isinstance(fmt, str) and fmt in _NAMES):
        raise ValueError(f"invalid URTQ1 format {fmt!r}")
    rate = _NAMES[fmt]
    urtq_rate(rate, allow_v11=allow_v11)
    return rate


MXL1 = "MXL1"
_MXL1_NAMES = {f"MXL1_K4_{int(4 * r)}": r for r in MXL1_RATES}


def is_mxl1_format_name(fmt):
    return isinstance(fmt, str) and fmt.startswith("MXL1_")


def format_mxl1_name(rate):
    return f"MXL1_K4_{mxl1_q(rate)}"


def parse_mxl1_format_name(fmt):
    if not is_mxl1_format_name(fmt) or fmt not in _MXL1_NAMES:
        raise ValueError(f"invalid MXL1 format {fmt!r}")
    return _MXL1_NAMES[fmt]
