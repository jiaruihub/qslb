"""Certified interval utilities shared by the experiment implementation.

All decisions below compare exact rational endpoints of mpmath's directed
interval arithmetic.  An ordinary floating point residual is never a proof.
Contexts are local, so callers do not mutate mpmath's global precision.
"""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from typing import Callable

from mpmath.ctx_iv import MPIntervalContext


class NumericUnresolved(RuntimeError):
    run_status = "numerically_unresolved"


class ResourceLimit(RuntimeError):
    run_status = "resource_censored"


def rational(value) -> Fraction:
    """Interpret decimal strings and represented binary floats exactly."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, dict) and "numerator" in value:
        return Fraction(int(value["numerator"]), int(value["denominator"]))
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return Fraction(int(value[0]), int(value[1]))
    if isinstance(value, Decimal):
        return Fraction(value)
    if hasattr(value, "item"):
        value = value.item()
    return Fraction(value)


def interval_context(bits=53):
    ctx = MPIntervalContext()
    ctx.prec = int(bits)
    return ctx


def as_interval(ctx, value):
    q = rational(value)
    return ctx.mpf(q.numerator) / ctx.mpf(q.denominator)


def _mpf_rational(mpf_tuple):
    sign, mantissa, exponent, _ = mpf_tuple
    if mantissa == 0:
        if exponent != 0:  # infinities / NaNs are not valid certificates
            raise NumericUnresolved("non-finite interval endpoint")
        return Fraction(0)
    num = -int(mantissa) if sign else int(mantissa)
    return Fraction(num << exponent, 1) if exponent >= 0 else Fraction(num, 1 << -exponent)


def bounds(value):
    """Exact rational endpoints; no rounded float endpoint conversions."""
    return tuple(_mpf_rational(x) for x in value._mpi_)


def enclosure_json(value):
    lo, hi = bounds(value)
    if max(lo.numerator.bit_length(), lo.denominator.bit_length(),
           hi.numerator.bit_length(), hi.denominator.bit_length()) > 10000:
        # Keep extreme-alpha certificates exact without giant decimal strings
        # or changing Python's process-wide integer-string security setting.
        return {"encoding": "exact-dyadic-endpoints",
                "lower_binary": list(value._mpi_[0]),
                "upper_binary": list(value._mpi_[1])}
    return {"lower": str(lo), "upper": str(hi)}


def precision_schedule(resources=None):
    resources = resources or {}
    bits = int(resources.get("precision_bits", 53))
    limit = int(resources.get("max_precision_bits", 848))
    while bits <= limit:
        yield bits
        bits *= 2


def certified_sign(expression: Callable, resources=None):
    """Evaluate an interval-valued expression in successively finer contexts.

    Returns -1, 0 or +1. Zero requires a singleton exact-zero enclosure.
    """
    for bits in precision_schedule(resources):
        value = expression(interval_context(bits))
        lo, hi = bounds(value)
        if lo > 0:
            return 1
        if hi < 0:
            return -1
        if lo == hi == 0:
            return 0
    raise NumericUnresolved("interval comparison remains undecided at precision limit")


def certified_compare(left, right, resources=None):
    """Compare exact represented scalars, or interval expression callbacks."""
    if not callable(left) and not callable(right):
        a, b = rational(left), rational(right)
        return (a > b) - (a < b)
    return certified_sign(lambda ctx: (left(ctx) if callable(left) else as_interval(ctx, left))
                          - (right(ctx) if callable(right) else as_interval(ctx, right)), resources)


def certified_ceil(expression, resources=None):
    for bits in precision_schedule(resources):
        value = expression(interval_context(bits))
        lo, hi = bounds(value)
        lower = -(-lo.numerator // lo.denominator)
        upper = -(-hi.numerator // hi.denominator)
        if lower == upper:
            return lower
    raise NumericUnresolved("integer ceiling remains undecided at precision limit")


def check_resource(resources):
    callback = (resources or {}).get("check")
    if callback is not None:
        callback()
