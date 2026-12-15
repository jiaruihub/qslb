"""Exact rational-parameter binomial and uniform-multinomial samplers.

The default sampler uses raw random bits and a flat central / geometric-tail
envelope, with interval-loggamma acceptance. It has constant working memory;
neither n raw samples nor an n-entry probability table are constructed.

Proof of the envelope: Binomial probabilities b(k) are log-concave, and
m=floor((n+1)p) is a mode. For any central interval L<=m<=U, b(k)<=b(m)
there. On the left, b(k-1)/b(k)=k(1-p)/((n-k+1)p) increases with k, so for
k<L, b(k)/b(m)<=rL**(L-k), rL=L(1-p)/((n-L+1)p)<1. Similarly the right
tail is bounded by rU**(k-U), rU=(n-U)p/((U+1)(1-p))<1. The envelope's
normalizer is Z=(U-L+1)+rL/(1-rL)+rU/(1-rU). Exact mixture and geometric
draws, followed by acceptance b(k)/(b(m)*envelope(k)), therefore return the
complete Binomial(n,p) law, including all tails. Choosing the half-width as
ceil(sqrt(np(1-p)))+2 keeps rejection effort bounded in the large-n regime.

The separately named corrected_numpy_binomial reference demonstrates the
exact likelihood-ratio correction for parameter rounding. It assumes NumPy's
documented binomial primitive law and is not the default execution path.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import math

from .numerical import (NumericUnresolved, ResourceLimit, rational, bounds,
                        interval_context, as_interval, precision_schedule,
                        check_resource)
from .qae import _extend_uniform, _uniform_bounds


def _integer(value):
    exact = rational(value)
    if exact.denominator != 1:
        raise ValueError("sample and category counts must be integers")
    return exact.numerator


def _accept_rational_power(base, exponent, rng, resources, state):
    if exponent == 0 or base == 1:
        return True
    if base == 0:
        return False
    if not 0 < base < 1 or exponent < 0:
        raise ValueError("invalid binomial envelope acceptance")
    for bits in precision_schedule(resources):
        check_resource(resources)
        while state.get("bits", 0) < bits:
            _extend_uniform(state, rng)
        ctx = interval_context(bits)
        value = ctx.exp(exponent*ctx.ln(as_interval(ctx, base)))
        lo, hi = bounds(value)
        lo, hi = max(Fraction(0), lo), min(Fraction(1), hi)
        ulo, uhi = _uniform_bounds(state)
        if uhi <= lo:
            return True
        if ulo >= hi:
            return False
    raise NumericUnresolved("exact binomial correction comparison is unresolved")


def correction_parameters(n, p, q, k):
    """Return exact acceptance base/exponent for the Binomial(q) envelope."""
    p, q = rational(p), rational(q)
    if p == q:
        return Fraction(1), 0
    if not 0 < p < 1 or not 0 < q < 1:
        raise ValueError("nondegenerate correction requires probabilities in (0,1)")
    if p > q:
        return q*(1-p)/(p*(1-q)), n-k
    return p*(1-q)/(q*(1-p)), k


def corrected_numpy_binomial(n, p, rng, resources=None, state=None):
    """Sample integer Binomial(n,p), correcting the float parameter exactly.

    Partial proposal and acceptance-uniform state are updated in place before
    resource checks can interrupt. Completed calls are idempotent on re-entry.
    This reference API uses the standard NumPy binomial primitive.
    """
    resources = resources or {}
    state = state if state is not None else {}
    n, p = _integer(n), rational(p)
    if n < 0 or not 0 <= p <= 1:
        raise ValueError("requires integer n>=0 and probability in [0,1]")
    if "result" in state:
        return int(state["result"])
    if n > 2**63-1:
        raise ResourceLimit("binomial_integer_domain")
    if n == 0 or p == 0 or p == 1:
        state["result"] = n if p == 1 else 0
        state["stage"] = "completed"
        return state["result"]
    q_float = float(p)
    q = Fraction.from_float(q_float)
    if q in (0, 1):
        raise ResourceLimit("nonendpoint source probability rounds to endpoint in binomial proposal")
    state.setdefault("proposals", 0)
    limit = resources.get("max_sampling_proposals", resources.get("max_proposals_per_vote", 100000))
    while True:
        check_resource(resources)
        if "proposal" not in state:
            if limit is not None and state["proposals"] >= limit:
                raise ResourceLimit("max_sampling_proposals exceeded; binomial output withheld")
            k = int(rng.binomial(n, q_float))
            state["proposal"] = {"k": k, "uniform": {}}
            state["proposals"] += 1
        pending = state["proposal"]
        check_resource(resources)
        k = pending["k"]
        base, exponent = correction_parameters(n, p, q, k)
        accepted = _accept_rational_power(base, exponent, rng, resources, pending["uniform"])
        if accepted:
            state["result"] = k
            state["stage"] = "completed"
            del state["proposal"]
            return k
        del state["proposal"]


def envelope_parameters(n, p):
    """Exact mode, central interval, tail ratios and normalizing weights."""
    p = rational(p)
    if n < 1 or not 0 < p < 1:
        raise ValueError("nondegenerate envelope requires n>=1 and 0<p<1")
    variance = n*p*(1-p)
    root = math.isqrt(variance.numerator//variance.denominator)
    half_width = root+int(root*root < variance)+2
    mode = ((n+1)*p).__floor__()
    # For (n+1)p integer the adjacent mode is also valid. p<1 implies mode<=n.
    lower, upper = max(0, mode-half_width), min(n, mode+half_width)
    left = Fraction(lower)*(1-p)/((n-lower+1)*p) if lower else Fraction(0)
    right = Fraction(n-upper)*p/((upper+1)*(1-p)) if upper < n else Fraction(0)
    if not 0 <= left < 1 or not 0 <= right < 1:
        raise AssertionError("binomial tail envelope ratios must lie in [0,1)")
    width = upper-lower+1
    left_mass, right_mass = left/(1-left), right/(1-right)
    normalizer = width+left_mass+right_mass
    return {"mode": mode, "L": lower, "U": upper, "rL": left, "rU": right,
            "width": width, "Z": normalizer,
            "central_probability": Fraction(width)/normalizer,
            "central_left_probability": (width+left_mass)/normalizer}


def _mixture_component(first, second, rng, resources, state):
    for bits in precision_schedule(resources):
        check_resource(resources)
        while state.get("bits", 0) < bits:
            _extend_uniform(state, rng)
        lo, hi = _uniform_bounds(state)
        if hi <= first:
            return 0
        if lo >= first and hi <= second:
            return 1
        if lo >= second:
            return 2
    raise NumericUnresolved("binomial envelope mixture comparison is unresolved")


def _randbelow(bound, rng, resources, state):
    if bound < 1:
        raise ValueError("uniform integer requires positive bound")
    if bound == 1:
        return 0
    bits = (bound-1).bit_length()
    mask = (1 << bits)-1
    state.setdefault("proposals", 0)
    limit = resources.get("max_sampling_proposals", resources.get("max_proposals_per_vote", 100000))
    while limit is None or state["proposals"] < limit:
        check_resource(resources)
        if "value" not in state:
            value = 0
            for _ in range((bits+63)//64):
                value = (value << 64) | int(rng.bit_generator.random_raw())
            state["value"] = value & mask
            state["proposals"] += 1
        if state["value"] < bound:
            return state["value"]
        del state["value"]
    raise ResourceLimit("uniform integer proposal limit exceeded")


def _geometric_positive(ratio, rng, resources, state):
    """J>=1 with P(J=j)=(1-ratio)*ratio**(j-1), using exact uniform bits."""
    if not 0 < ratio < 1:
        raise ValueError("geometric ratio must lie strictly between zero and one")
    for bits in precision_schedule(resources):
        check_resource(resources)
        while state.get("bits", 0) < bits:
            _extend_uniform(state, rng)
        lo, hi = _uniform_bounds(state)
        if lo == 0 or hi == 1:
            continue
        ctx = interval_context(bits)
        uniform = ctx.make_mpf((as_interval(ctx, lo)._mpi_[0], as_interval(ctx, hi)._mpi_[1]))
        result = ctx.ln(uniform)/ctx.ln(as_interval(ctx, ratio))
        a, b = bounds(result)
        low, high = a.__floor__(), b.__floor__()
        if low == high:
            return low+1
    raise NumericUnresolved("binomial geometric-tail inverse transform is unresolved")


@lru_cache(maxsize=4096)
def _mode_constants(n, p, mode, bits):
    ctx = interval_context(bits)
    constant = ctx.loggamma(ctx.mpf(mode+1))+ctx.loggamma(ctx.mpf(n-mode+1))
    log_odds = ctx.ln(as_interval(ctx, p/(1-p)))
    return constant._mpi_, log_odds._mpi_


def log_envelope_acceptance(ctx, n, p, envelope, k):
    """Validated log of b(k)/(b(mode)*unnormalized_envelope(k))."""
    mode, lower, upper = envelope["mode"], envelope["L"], envelope["U"]
    if k == mode:
        return ctx.mpf(0)
    constant_tuple, odds_tuple = _mode_constants(n, p, mode, ctx.prec)
    value = (ctx.make_mpf(constant_tuple)
             -ctx.loggamma(ctx.mpf(k+1))-ctx.loggamma(ctx.mpf(n-k+1))
             +(k-mode)*ctx.make_mpf(odds_tuple))
    if k < lower:
        value -= (lower-k)*ctx.ln(as_interval(ctx, envelope["rL"]))
    elif k > upper:
        value -= (k-upper)*ctx.ln(as_interval(ctx, envelope["rU"]))
    return value


def _accept_envelope(n, p, envelope, k, rng, resources, state):
    if k == envelope["mode"]:
        return True
    for bits in precision_schedule(resources):
        check_resource(resources)
        while state.get("bits", 0) < bits:
            _extend_uniform(state, rng)
        ctx = interval_context(bits)
        log_value = log_envelope_acceptance(ctx, n, p, envelope, k)
        log_lo, log_hi = bounds(log_value)
        # The envelope proof gives the exact mathematical log acceptance <=0.
        if log_lo > 0:
            raise NumericUnresolved("binomial envelope inequality is violated")
        log_hi = min(Fraction(0), log_hi)
        probability = ctx.exp(ctx.make_mpf((as_interval(ctx, log_lo)._mpi_[0],
                                            as_interval(ctx, log_hi)._mpi_[1])))
        lo, hi = bounds(probability)
        ulo, uhi = _uniform_bounds(state)
        if uhi <= lo:
            return True
        if ulo >= hi:
            return False
    raise NumericUnresolved("exact binomial envelope acceptance is unresolved")


def exact_binomial(n, p, rng, resources=None, state=None):
    """Strict full-law Binomial(n,p), using raw bits and interval arithmetic."""
    resources = resources or {}
    state = state if state is not None else {}
    n, p = _integer(n), rational(p)
    if n < 0 or not 0 <= p <= 1:
        raise ValueError("requires n>=0 and probability in [0,1]")
    if "result" in state:
        return int(state["result"])
    if n == 0 or p in (0, 1):
        state.update(result=n if p == 1 else 0, stage="completed",
                     sampler="exact-binomial-envelope-v1")
        return state["result"]
    envelope = envelope_parameters(n, p)
    state.setdefault("proposals", 0)
    state["sampler"] = "exact-binomial-envelope-v1"
    limit = resources.get("max_sampling_proposals", resources.get("max_proposals_per_vote", 100000))
    while True:
        check_resource(resources)
        if "proposal" not in state:
            if limit is not None and state["proposals"] >= limit:
                raise ResourceLimit("max_sampling_proposals exceeded; exact binomial output withheld")
            state["proposal"] = {}
            state["proposals"] += 1
        pending = state["proposal"]
        if "component" not in pending:
            pending["component"] = _mixture_component(envelope["central_probability"],
                    envelope["central_left_probability"], rng, resources,
                    pending.setdefault("mixture_uniform", {}))
        component = pending["component"]
        if "k" not in pending:
            if component == 0:
                pending["k"] = envelope["L"]+_randbelow(envelope["width"], rng,
                        resources, pending.setdefault("integer_uniform", {}))
            else:
                ratio = envelope["rL"] if component == 1 else envelope["rU"]
                j = _geometric_positive(ratio, rng, resources,
                                         pending.setdefault("geometric_uniform", {}))
                pending["k"] = envelope["L"]-j if component == 1 else envelope["U"]+j
        k = pending["k"]
        check_resource(resources)
        if 0 <= k <= n and _accept_envelope(n, p, envelope, k, rng, resources,
                                           pending.setdefault("accept_uniform", {})):
            state.update(result=k, stage="completed")
            del state["proposal"]
            return k
        del state["proposal"]


def exact_multinomial_uniform(n, m, rng, resources=None, state=None):
    """Uniform multinomial via independent conditional rational binomials.

    Conditional counts use probabilities 1/m, 1/(m-1), ..., 1, preserving the
    exact iid design law for non-power-of-two numbers of design rows as well.
    """
    resources = resources or {}
    state = state if state is not None else {}
    n, m = _integer(n), _integer(m)
    if n < 0 or m < 1:
        raise ValueError("requires n>=0,m>=1")
    state.setdefault("counts", [])
    state.setdefault("remaining_n", n)
    while len(state["counts"]) < m-1:
        check_resource(resources)
        remaining_categories = m-len(state["counts"])
        k = exact_binomial(state["remaining_n"], Fraction(1, remaining_categories),
                           rng, resources, state.setdefault("binomial", {}))
        state["counts"].append(k)
        state["remaining_n"] -= k
        del state["binomial"]
    if len(state["counts"]) == m-1:
        state["counts"].append(state["remaining_n"])
        state["remaining_n"] = 0
    state["stage"] = "completed"
    return list(state["counts"])
