"""URTQ1 rates and PACT names (``URTQ1_KA{ka}_M{mask}``). Depends only on ``pqx_rates``."""
from .pqx_rates import HALF_MASK, ResolvedRate

FAMILY = "URTQ1"
RATES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8)


def urtq_rate(rate) -> ResolvedRate:
    """The exact rate: integer rates are ``int``, half rates ``float``, and only the 14 rates of ``RATES`` exist."""
    if not (type(rate) in (int, float) and rate in RATES and (type(rate) is int) == (rate == int(rate))):
        raise ValueError(f"invalid URTQ1 rate {rate!r}")
    return ResolvedRate(int(rate), HALF_MASK if type(rate) is float else 0)


def k2_of(rate) -> int:
    return urtq_rate(rate).words // 8


def format_urtq_name(rate) -> str:
    r = urtq_rate(rate)
    return f"{FAMILY}_KA{r.ka}_M{r.mask:04X}"


_NAMES = {format_urtq_name(k): k for k in RATES}


def is_urtq_format_name(fmt) -> bool:
    return isinstance(fmt, str) and fmt.startswith(FAMILY + "_")


def parse_urtq_format_name(fmt):
    if not (isinstance(fmt, str) and fmt in _NAMES):
        raise ValueError(f"invalid URTQ1 format {fmt!r}")
    return _NAMES[fmt]
