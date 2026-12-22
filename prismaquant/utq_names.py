"""UTQ1 rates and PACT names (``UTQ1_KA{ka}_M{mask}``). Depends only on ``exl3_rates``."""
from .exl3_rates import HALF_MASK, ResolvedRate

FAMILY = "UTQ1"
RATES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8)


def utq_rate(rate) -> ResolvedRate:
    """The exact rate: integer rates are ``int``, half rates ``float``, and only the 14 rates of ``RATES`` exist."""
    if not (type(rate) in (int, float) and rate in RATES and (type(rate) is int) == (rate == int(rate))):
        raise ValueError(f"invalid UTQ1 rate {rate!r}")
    return ResolvedRate(int(rate), HALF_MASK if type(rate) is float else 0)


def k2_of(rate) -> int:
    return utq_rate(rate).words // 8


def format_utq_name(rate) -> str:
    r = utq_rate(rate)
    return f"{FAMILY}_KA{r.ka}_M{r.mask:04X}"


_NAMES = {format_utq_name(k): k for k in RATES}


def is_utq_format_name(fmt) -> bool:
    return isinstance(fmt, str) and fmt.startswith(FAMILY + "_")


def parse_utq_format_name(fmt):
    if not (isinstance(fmt, str) and fmt in _NAMES):
        raise ValueError(f"invalid UTQ1 format {fmt!r}")
    return _NAMES[fmt]
