"""Certified arithmetic, linear algebra, and feasible sphere-action construction."""
from __future__ import annotations

import math
from decimal import Decimal, localcontext, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction

import mpmath as mp
import numpy as np
from .numerical import rational, _mpf_rational, ResourceLimit
from .telemetry import timed, timed_function


class PolicyNumericalError(RuntimeError):
    run_status = "numerically_unresolved"

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details or {}


_RESOURCE_CHECK = None


def set_resource_check(callback):
    """The executor runs one policy per worker process; this is worker local."""
    global _RESOURCE_CHECK
    _RESOURCE_CHECK = callback


def check_resource():
    if _RESOURCE_CHECK is not None:
        _RESOURCE_CHECK()


def interval(value):
    """Enclose the exact represented input (including binary64 inputs)."""
    if hasattr(value, "_mpi_"):
        return value
    if isinstance(value, (float, np.floating)):
        a, b = float(value).as_integer_ratio()
        return mp.iv.mpf(a) / b
    if isinstance(value, Fraction):
        return mp.iv.mpf(value.numerator) / value.denominator
    if isinstance(value,str) and "/" in value:
        q=Fraction(value)
        return mp.iv.mpf(q.numerator)/q.denominator
    if hasattr(value, "_mpf_"):
        return mp.iv.mpf(value)
    return mp.iv.mpf(str(value))


def endpoints(value):
    v = interval(value)
    return mp.mpf(v._mpi_[0]), mp.mpf(v._mpi_[1])


def midpoint(value):
    a, b = endpoints(value)
    return (a + b) / 2


def decimal(value, digits=100):
    return mp.nstr(midpoint(value), digits)


def bound_text(value, upper=True):
    """Outward decimal serialization of an exact mpf endpoint."""
    v=mp.mpf(value)
    if not mp.isfinite(v):
        return str(v)
    sign,mantissa,exponent,_=v._mpf_
    numerator=(-1 if sign else 1)*mantissa
    denominator=1
    if exponent>=0:numerator <<= exponent
    else:denominator <<= -exponent
    with localcontext() as ctx:
        ctx.prec=max(30,int(mp.mp.prec*.30103)+8)
        ctx.rounding=ROUND_CEILING if upper else ROUND_FLOOR
        return str(ctx.divide(Decimal(numerator),Decimal(denominator)))


def set_precision(bits):
    mp.mp.prec = bits
    mp.iv.prec = bits


def decide(expression, relation="gt", max_bits=424):
    """Decide expression() relative to zero using outward rounded intervals."""
    for bits in (53, 106, 212, 424, 848, 1696):
        check_resource()
        if bits > max_bits:
            break
        set_precision(bits)
        a, b = endpoints(expression())
        if a == b == 0:
            return relation in ("ge", "le", "eq")
        if a > 0:
            return relation in ("gt", "ge")
        if b < 0:
            return relation in ("lt", "le")
    raise PolicyNumericalError("interval comparison overlaps its threshold")


def representative(expression, tolerance, max_bits=424):
    """Save a finite decimal and a genuine enclosure of its scalar error."""
    for bits in (106, 212, 424, 848, 1696):
        check_resource()
        if bits > max_bits:
            break
        set_precision(bits)
        result = expression()
        lo, hi = endpoints(result)
        text = mp.nstr((lo + hi) / 2, max(30, int(bits * .30103) - 3))
        error = abs(result - interval(text))
        if endpoints(error)[1] <= endpoints(interval(tolerance))[0]:
            return text, {"precision_bits": bits, "error_upper": bound_text(endpoints(error)[1]),
                          "certificate":"outward_interval_expression_minus_saved_decimal"}
    raise PolicyNumericalError("scalar arithmetic error could not be bounded")


def exact_norm2(action):
    return sum((rational(x) ** 2 for x in action), Fraction(0))


@timed_function("sphere_action")
def sphere_action(vector_expression, tolerance="1e-12", max_bits=424):
    """Return an exactly feasible binary64 approximation to a unit direction.

    Inward rounding is part of the reported construction error.  No tolerance is
    used for feasibility, or to turn a nonzero coordinate into zero.
    """
    for bits in (106, 212, 424, 848):
        check_resource()
        if bits > max_bits:
            break
        set_precision(bits)
        raw = [interval(v) for v in vector_expression()]
        n2 = sum((v * v for v in raw), interval(0))
        if endpoints(n2)[0] <= 0:
            raise PolicyNumericalError("unit direction has unresolved/zero norm")
        ideal = [v / mp.iv.sqrt(n2) for v in raw]
        action = [float(midpoint(v)) for v in ideal]
        norm2 = exact_norm2(action)
        repairs = 0
        while norm2 > 1:
            check_resource()
            largest = max(range(len(action)), key=lambda i: abs(action[i]))
            before = rational(action[largest])
            inward = math.nextafter(action[largest], 0.0)
            after = rational(inward)
            updated = norm2 - before**2 + after**2
            if updated >= norm2:
                raise PolicyNumericalError("sphere feasibility repair made no exact progress")
            action[largest] = inward
            norm2 = updated
            repairs += 1
        err2 = sum(((interval(a) - v) ** 2 for a, v in zip(action, ideal)), interval(0))
        err = mp.iv.sqrt(err2)
        if endpoints(err)[1] <= endpoints(interval(tolerance))[0]:
            return action, {"precision_bits": bits,
                            "l2_rounding_error_upper": bound_text(endpoints(err)[1]),
                            "exact_binary_feasibility": True,
                            "action_encoding": "binary64", "inward_repairs": repairs}
    raise PolicyNumericalError("binary64 action cannot meet construction-error allocation")


@timed_function("rational_sphere_action")
def rational_sphere_action(vector_expression, tolerance, max_bits=424):
    """Feasible finite rational action, without a binary64 round trip.

    A rational common inward scale preserves every nonzero represented component.
    The scale is obtained by an integer upper square root, not a residual test.
    The original interval construction-error allocation remains mandatory.
    """
    for bits in (106, 212, 424, 848):
        check_resource()
        if bits > max_bits:
            break
        set_precision(bits)
        raw = [interval(v) for v in vector_expression()]
        n2 = dot(raw, raw)
        if endpoints(n2)[0] <= 0:
            raise PolicyNumericalError("rational unit direction has unresolved/zero norm")
        ideal = [v/mp.iv.sqrt(n2) for v in raw]
        action = [_mpf_rational(midpoint(v)._mpf_) for v in ideal]
        represented_norm = exact_norm2(action)
        if represented_norm > 1:
            scaled_numerator = represented_norm.numerator << (2*bits)
            denominator = represented_norm.denominator
            upper_root = math.isqrt(scaled_numerator//denominator)
            if upper_root*upper_root*denominator < scaled_numerator:
                upper_root += 1
            scale = Fraction(1 << bits, upper_root)
            action = [q*scale for q in action]
        if exact_norm2(action) > 1:
            raise PolicyNumericalError("rational inward scaling failed exact feasibility")
        err = mp.iv.sqrt(sum(((interval(q)-v)**2 for q,v in zip(action,ideal)), interval(0)))
        if endpoints(err)[1] <= endpoints(interval(tolerance))[0]:
            return [str(q) for q in action], {
                "action_encoding":"rational-v1", "precision_bits":bits,
                "exact_feasibility":True,
                "l2_rounding_error_upper":bound_text(endpoints(err)[1]),
                "certificate":"exact_rational_norm_and_outward_construction_error"}
    raise PolicyNumericalError("rational action cannot meet construction-error allocation")


@timed_function("interval_inverse")
def inverse_interval(matrix):
    """Interval Gauss-Jordan inverse; positive pivots certify SPD elimination."""
    n = len(matrix)
    a = [[interval(x) for x in row] + [interval(int(i == j)) for j in range(n)]
         for i, row in enumerate(matrix)]
    for k in range(n):
        check_resource()
        pivot = a[k][k]
        if endpoints(pivot)[0] <= 0:
            raise PolicyNumericalError("matrix positive definiteness not certified")
        a[k] = [v / pivot for v in a[k]]
        for i in range(n):
            if i != k:
                factor = a[i][k]
                a[i] = [x - factor * y for x, y in zip(a[i], a[k])]
    return [row[n:] for row in a]


def dot(a, b):
    return sum((interval(x) * interval(y) for x, y in zip(a, b)), interval(0))


def matvec(a, x):
    return [dot(row, x) for row in a]



















