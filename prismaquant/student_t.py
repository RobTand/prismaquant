"""Student's t tail probabilities for measurement gates."""
import math

import torch

# Continued-fraction iteration cap for the regularized incomplete beta below.
# This is a fail-closed numerical guard, not a decision threshold: exceeding it
# raises rather than returning an unconverged tail probability.
_BETA_CF_MAX_ITERATIONS = 1024


def _beta_continued_fraction(a: float, b: float, x: float, error_type) -> float:
    """Lentz evaluation of the continued fraction for the incomplete beta."""
    eps = float(torch.finfo(torch.float64).eps)
    tiny = float(torch.finfo(torch.float64).tiny)
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, _BETA_CF_MAX_ITERATIONS + 1):
        m2 = 2 * m
        for numerator in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + numerator * d
            if abs(d) < tiny:
                d = tiny
            c = 1.0 + numerator / c
            if abs(c) < tiny:
                c = tiny
            d = 1.0 / d
            h *= d * c
        if abs(d * c - 1.0) <= eps:
            return h
    raise error_type(
        "incomplete beta continued fraction did not converge to float64 "
        f"precision within {_BETA_CF_MAX_ITERATIONS} iterations"
    )


def _regularized_incomplete_beta(a: float, b: float, x: float, error_type) -> float:
    """Return I_x(a, b) in float64 without depending on SciPy."""
    if not (math.isfinite(a) and math.isfinite(b)) or a <= 0.0 or b <= 0.0:
        raise error_type("incomplete beta parameters are invalid")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x, error_type) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x, error_type) / b


def student_t_upper_tail(statistic: float, degrees_of_freedom: float, *, error_type=ValueError) -> float:
    """Return P(T > statistic) for the given degrees of freedom."""
    if degrees_of_freedom <= 0.0 or not math.isfinite(degrees_of_freedom):
        raise error_type("Student-t degrees of freedom are invalid")
    if math.isnan(statistic):
        raise error_type("Student-t statistic is not a number")
    if math.isinf(statistic):
        return 0.0 if statistic > 0.0 else 1.0
    half = 0.5 * _regularized_incomplete_beta(
        0.5 * degrees_of_freedom,
        0.5,
        degrees_of_freedom / (degrees_of_freedom + statistic * statistic),
        error_type,
    )
    return half if statistic >= 0.0 else 1.0 - half
