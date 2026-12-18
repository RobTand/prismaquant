"""Canonical EXL3 names and their exact integer or half-integer rates."""
STRICT_INT_RATES, STRICT_HALF_RATES = tuple(range(1, 9)), (1.5, 2.5, 3.5)
STRICT_RATES = tuple(sorted(STRICT_INT_RATES + STRICT_HALF_RATES))
EXTENDED_HALF_RATES = (4.5, 5.5, 6.5)

def _wire_ok(condition, where):
    if not condition:
        raise ValueError(f"invalid EXL3 {where}")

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
