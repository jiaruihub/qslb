"""Full QPE-kernel bounded-reward amplitude estimation with source-call pricing.

The sampler uses O(R) output storage and constant working space per proposal;
it never builds an M-entry probability array or a quantum state vector.
Sampling decisions use directed intervals and extendable random-bit prefixes.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import math
from .telemetry import timed_function

from .numerical import (NumericUnresolved, ResourceLimit, rational, as_interval,
                        bounds, enclosure_json, interval_context,
                        precision_schedule, check_resource)

BACKEND_ID = "bounded-qae-spectral-v1"
ESTIMATOR_VERSION = "qae-v1"
BUDGET_PROFILE = "qae-source-calls-v1"


def _log_tail(ctx, r):
    """Log binomial tail with a certified decreasing-ratio remainder.

    Normalizing by the first term and bounding the remaining series
    geometrically keeps work bounded even for extremely small failure inputs.
    """
    p = 8 / (ctx.pi ** 2)
    k = (r + 1) // 2
    leading_log = ctx.ln(math.comb(r, k)) + k*ctx.ln(1-p)+(r-k)*ctx.ln(p)
    term = total = ctx.mpf(1)
    ell = k
    while ell < r:
        ratio = (ctx.mpf(r-ell)/(ell+1)) * (1-p) / p
        # Consecutive binomial-tail ratios decrease as ell increases.
        remainder = term*ratio/(1-ratio)
        remainder_hi = bounds(remainder)[1]
        if remainder_hi <= Fraction(1, 2**(ctx.prec+8)):
            total += ctx.mpf([0, 1])*as_interval(ctx, remainder_hi)
            break
        term = term * ratio
        total += term
        ell += 1
    return leading_log+ctx.ln(total)


def _tail(ctx, r):
    return ctx.exp(_log_tail(ctx, r))


def _tail_comparison(r, log_alpha, resources=None, exact_alpha=None):
    for bits in precision_schedule(resources):
        ctx = interval_context(bits)
        log_tail = _log_tail(ctx, r)
        log_target = (ctx.ln(as_interval(ctx, exact_alpha)) if exact_alpha is not None
                      else as_interval(ctx, log_alpha)) - ctx.ln(2)
        tlo, thi = bounds(log_tail)
        alo, ahi = bounds(log_target)
        tail, target = ctx.exp(log_tail), ctx.exp(log_target)
        if thi <= alo:
            return True, {"precision_bits": bits, "tail": enclosure_json(tail),
                          "target": enclosure_json(target)}
        if tlo > ahi:
            return False, {"precision_bits": bits, "tail": enclosure_json(tail),
                           "target": enclosure_json(target)}
    raise NumericUnresolved("QAE repetition count is not certifiable")


@lru_cache(maxsize=4096)
def _repetitions_cached(log_alpha, exact_alpha=None):
    # Odd binomial tails decrease with odd r when p > 1/2. Bracket and bisect.
    good, certificate = _tail_comparison(1, log_alpha, exact_alpha=exact_alpha)
    if good:
        return 1, certificate, None
    lower, upper = 0, 1  # r = 2*index+1
    while not _tail_comparison(2*upper+1, log_alpha, exact_alpha=exact_alpha)[0]:
        lower, upper = upper, 2*upper
    while upper-lower > 1:
        middle = (lower+upper)//2
        if _tail_comparison(2*middle+1, log_alpha, exact_alpha=exact_alpha)[0]:
            upper = middle
        else:
            lower = middle
    r = 2*upper+1
    return (r, _tail_comparison(r, log_alpha, exact_alpha=exact_alpha)[1],
            _tail_comparison(r-2, log_alpha, exact_alpha=exact_alpha)[1])


def plan_qae(epsilon, log_alpha, H, sigma, backend=None):
    """Plan certified integer M,R,N,q; arguments preserve declared decimals.

    ``log_alpha`` is the natural logarithm, stored directly to avoid underflow.
    Float inputs denote their exact represented values; decimal strings are
    recommended for external configuration. No policy RNG is consumed.
    """
    backend = backend or {}
    profile = backend.get('budget_profile', BUDGET_PROFILE)
    if profile != BUDGET_PROFILE:raise ValueError('unsupported QAE source-call price')
    if set(backend)-{'backend_id','estimator_version','budget_profile','arithmetic_mode','precision_bits','noise','alpha_fraction'}:
        raise ValueError('unknown QAE backend option')
    for key, expected in (("backend_id", BACKEND_ID),
                          ("estimator_version", ESTIMATOR_VERSION)):
        if backend.get(key, expected) != expected:
            raise ValueError(f"bounded QAE requires {key}={expected}")
    eps, half_range, sig = map(rational, (epsilon, H, sigma))
    la = rational(log_alpha)
    if eps <= 0 or half_range <= 0 or sig < half_range or la >= 0:
        raise ValueError("requires epsilon>0, sigma>=H>0 and log_alpha<0")
    exact_alpha = rational(backend["alpha_fraction"]) if "alpha_fraction" in backend else None
    # At the alpha=1/2 float boundary interpret the conventional log(0.5)
    # encoding as that exact probability; all smaller inputs remain exact.
    if exact_alpha is None and isinstance(log_alpha, float) and log_alpha == math.log(0.5):
        exact_alpha = Fraction(1, 2)
    if exact_alpha is not None and not 0 < exact_alpha <= Fraction(1, 2):
        raise ValueError("bounded QAE requires 0<alpha<=1/2")
    ctx = interval_context(106)
    if exact_alpha is None and bounds(as_interval(ctx, la) + ctx.ln(2))[0] > 0:
        raise ValueError("bounded QAE requires alpha <= 1/2")
    if eps >= half_range:
        M, R, N = 0, 0, 0
        repetition_certificate = None
        previous_certificate = None
        m_certificate = {"range_certificate": "epsilon >= H"}
    else:
        M = None
        for bits in precision_schedule():
            c = interval_context(bits)
            t = as_interval(c, eps/(4*half_range))
            requirement = c.pi*(1+c.sqrt(1+4*t))/(2*t)
            lo, hi = bounds(requirement)
            candidate = 1
            while candidate < hi:
                candidate *= 2
            if candidate//2 < lo:
                M = candidate
                m_certificate = {"requirement": enclosure_json(requirement),
                                 "precision_bits": bits}
                break
        if M is None:
            raise NumericUnresolved("QAE power-of-two resolution is undecided")
        R, repetition_certificate, previous_certificate = _repetitions_cached(la, exact_alpha)
        N = R*(2*M-1)
        c = interval_context(106)
        actual_bound = 2*as_interval(c, half_range)*(c.pi/M+c.pi**2/M**2)
        if bounds(actual_bound)[1] > eps/2:
            raise AssertionError("QAE accuracy planning inequality is not certified")
    q=N
    return {"backend_id": BACKEND_ID, "estimator_version": ESTIMATOR_VERSION,
            "budget_profile": profile,
            "query_unit":"one forward/inverse source invocation, controlled or uncontrolled",
            "epsilon": str(eps), "log_alpha": str(la), "H": str(half_range),
            "alpha_fraction": ([exact_alpha.numerator, exact_alpha.denominator]
                               if exact_alpha is not None else None),
            "sigma_bound": str(sig), "M": M, "R": R, "N": N,
            "q": q, "q_planned": q,
            "per_vote_queries": 0 if M == 0 else 2*M-1,
            "counts": query_counts_for_prefix_raw(M, R, N),
            "resolution_certificate": m_certificate,
            "repetition_certificate": repetition_certificate,
            "previous_odd_tail_certificate": previous_certificate,
            "numerical_allocation": {"source_encoding_mean_bias": "0",
                "kernel_tv_bound": "0 (certified interval random-bit sampler)",
                "kernel_tv_budget_each_log": str(la) + (" - log(2R)" if R else ""),
                "output_absolute_error_budget": str(eps/4)}}


def query_counts_for_prefix_raw(M, R, n):
    """Physical query sequence: prepare, then controlled inverse/forward pairs.

    Controlled and uncontrolled fields are mutually exclusive. No additional
    ``controlled_total`` is summed.
    """
    raw = R*(2*M-1) if M else 0
    if not 0<=int(n)<=raw:raise ValueError('prefix outside source-call sequence')
    active = int(n)
    if M:
        full, residual = divmod(active, 2*M-1)
    else:
        full, residual = 0, 0
    prep = full + int(residual > 0)
    controlled = max(0, residual-1)
    return {"forward_uncontrolled": prep,
            "inverse_uncontrolled": 0,
            "forward_controlled": full*(M-1)+controlled//2,
            "inverse_controlled": full*(M-1)+(controlled+1)//2}


def query_counts_for_prefix(plan, n):
    if not 0 <= n <= plan["q"]:
        raise ValueError("prefix outside planned fixed charge")
    return query_counts_for_prefix_raw(plan["M"], plan["R"], n)


def _raw64(rng):
    return int(rng.bit_generator.random_raw())


def _extend_uniform(state, rng):
    state["prefix"] = (int(state.get("prefix", 0)) << 64) | _raw64(rng)
    state["bits"] = int(state.get("bits", 0))+64


def _uniform_bounds(state):
    n, a = int(state["bits"]), int(state["prefix"])
    return Fraction(a, 1 << n), Fraction(a+1, 1 << n)


def _heavy_magnitude(state, rng, resources):
    """Exact floor(1/(1-U)); its mass is 1/(j(j+1))."""
    for bits in precision_schedule(resources):
        while state.get("bits", 0) < bits:
            _extend_uniform(state, rng)
        denom = 1 << int(state["bits"])
        a = int(state["prefix"])
        lower = denom // (denom-a)
        if denom-a-1 == 0:
            continue
        # U's upper endpoint is open, hence 1/V's upper endpoint is open.
        upper = (denom-1)//(denom-a-1)
        if lower == upper:
            return lower
    raise NumericUnresolved("heavy-tail inverse transform is unresolved")


def _sinc(ctx, x):
    """Validated sin(x)/x including zero, for |x| <= 2.

    Alternating Taylor remainder is at most 2^(2n+2)/(2n+3)!.
    The interval polynomial includes all directed roundoff.
    """
    lo, hi = bounds(x)
    if max(abs(lo), abs(hi)) > 2:
        raise NumericUnresolved("sinc argument exceeds validated domain")
    n = 0
    while Fraction(2**(2*n+2), math.factorial(2*n+3)) > Fraction(1, 2**(ctx.prec+8)):
        n += 1
    total, term = ctx.mpf(1), ctx.mpf(1)
    xx = x*x
    for j in range(1, n+1):
        term = -term*xx/((2*j)*(2*j+1))
        total += term
    remainder = Fraction(2**(2*n+2), math.factorial(2*n+3))
    return total + ctx.mpf([-1, 1])*as_interval(ctx, remainder)


def _phase_t(ctx, p, M, branch):
    if p in (Fraction(0), Fraction(1, 2), Fraction(1)):
        return as_interval(ctx, branch*M*p/2)  # theta/pi = 0,1/4,1/2
    pp = as_interval(ctx, p)
    theta = ctx.atan2(ctx.sqrt(pp), ctx.sqrt(1-pp))
    return branch*M*theta/ctx.pi


def _nearest_grid(t_expression, resources):
    for bits in precision_schedule(resources):
        ctx = interval_context(bits)
        value = t_expression(ctx)
        lo, hi = bounds(value)
        a, b = (lo+Fraction(1, 2)).__floor__(), (hi+Fraction(1, 2)).__floor__()
        if a == b:
            return a, (lo == hi == a), bits
    raise NumericUnresolved("QPE nearest grid point cannot be certified")


def _acceptance(ctx, t_expression, k0, j, M):
    f = t_expression(ctx)-k0
    if j == 0:
        probability = (_sinc(ctx, ctx.pi*f)/_sinc(ctx, ctx.pi*f/M))**2
        g = Fraction(1, 2)
    else:
        probability = (ctx.sin(ctx.pi*f)/(M*ctx.sin(ctx.pi*(f-j)/M)))**2
        g = Fraction(1, 4*abs(j)*(abs(j)+1))
    return probability/as_interval(ctx, 8*g)


def _accept_proposal(t_expression, k0, j, M, uniform, rng, resources):
    for bits in precision_schedule(resources):
        while uniform.get("bits", 0) < bits:
            _extend_uniform(uniform, rng)
        ctx = interval_context(bits)
        lo, hi = bounds(_acceptance(ctx, t_expression, k0, j, M))
        # The envelope theorem proves the mathematical acceptance is in [0,1].
        lo, hi = max(Fraction(0), lo), min(Fraction(1), hi)
        if lo > hi:
            raise NumericUnresolved("QPE rejection envelope is violated")
        ulo, uhi = _uniform_bounds(uniform)
        if uhi <= lo:
            return True, bits
        if ulo >= hi:
            return False, bits
    raise NumericUnresolved("QPE acceptance comparison is unresolved")


@timed_function("qpe_sampling")
def _sample_qpe(t_expression, M, rng, resources, state):
    if "k0" not in state:
        k0, deterministic, bits = _nearest_grid(t_expression, resources)
        state.update(k0=k0, deterministic=deterministic, precision_bits=bits,
                     proposals=0)
    k0 = int(state["k0"])
    if state["deterministic"]:
        return k0 % M
    from .runtime import cap_value
    limit = cap_value(resources,"max_proposals_per_vote",100000)
    while limit is None or state["proposals"] < limit:
        check_resource(resources)
        pending = state.setdefault("proposal", {})
        if "is_zero" not in pending:
            pending["is_zero"] = bool(_raw64(rng) & 1)
        if "j" not in pending:
            if pending["is_zero"]:
                pending["j"] = 0
            else:
                if "sign" not in pending:
                    pending["sign"] = 1 if _raw64(rng) & 1 else -1
                pending["j"] = pending["sign"]*_heavy_magnitude(
                    pending.setdefault("magnitude_uniform", {}), rng, resources)
        j = pending["j"]
        if not -M//2 <= j < M//2:
            accepted, bits = False, 0
        else:
            accepted, bits = _accept_proposal(t_expression, k0, j, M,
                                              pending.setdefault("accept_uniform", {}),
                                              rng, resources)
        state["proposals"] += 1
        state["precision_bits"] = max(state["precision_bits"], bits)
        del state["proposal"]
        if accepted:
            return (k0+j) % M
    raise ResourceLimit("max_proposals_per_vote exceeded; no forced acceptance")


def sample_qpe_grid(phase_fraction, M, rng, resources=None, state=None):
    """Validation entry point: phase/(2*pi) given as an exact rational."""
    if M < 2 or M & (M-1):
        raise ValueError("M must be a positive power of two >=2")
    phase = rational(phase_fraction)
    return _sample_qpe(lambda ctx: as_interval(ctx, M*phase), M, rng,
                       resources or {}, state if state is not None else {})


def _decode(plan, k, resources):
    H, eps, M = rational(plan["H"]), rational(plan["epsilon"]), plan["M"]
    # At exact quarter grids use exact algebra instead of a transcendental
    # enclosure that would not prove an exact-zero output.
    if (4*k) % M == 0:
        exact = H*({0: -1, 1: 0, 2: 1, 3: 0}[(4*k//M) % 4])
        value = float(exact)
        if abs(rational(value)-exact) <= eps/4:
            return value, {"lower": str(exact), "upper": str(exact)}, 53
    for bits in precision_schedule(resources):
        ctx = interval_context(bits)
        decoded = 2*as_interval(ctx, H)*ctx.sin(ctx.pi*k/M)**2-as_interval(ctx, H)
        lo, hi = bounds(decoded)
        value = float((lo+hi)/2)
        exact_float = rational(value)
        error = max(abs(exact_float-lo), abs(exact_float-hi))
        if error <= eps/4:
            return value, enclosure_json(decoded), bits
    raise NumericUnresolved("decoded QAE float cannot meet epsilon/4 arithmetic budget")


@timed_function("qae_sampling")
def sample_qae(plan, p, rng, resources=None, state=None):
    """Sample R independent complete kernels and median, retaining resumable state.

    ``p`` is environment-private and is never copied to returned diagnostics or
    state. ``resources['on_vote']`` runs after the accepted vote and in-memory
    query counters are updated. Its owner groups durable checkpoints and can
    interrupt safely without omitting votes or changing repetitions.
    """
    resources = resources or {}
    state = state if state is not None else {}
    p = rational(p)
    if not 0 <= p <= 1:
        raise ValueError("source probability is outside [0,1]")
    M, R = int(plan["M"]), int(plan["R"])
    from .runtime import exceeds
    if exceeds(resources,"max_qpe_resolution",M,2**40):
        raise ResourceLimit("max_qpe_resolution exceeded")
    if exceeds(resources,"max_votes",R,2000000):
        raise ResourceLimit("max_votes exceeded")
    state.setdefault("votes", [])
    state.setdefault("completed_votes", len(state["votes"]))
    state.setdefault("actual_estimator_queries", len(state["votes"])*plan["per_vote_queries"])
    if not R:
        state["stage"] = "sampled"
        return 0.0, {"range_certified": True, "kernel_tv_bound": "0",
                     "source_encoding_mean_bias": "0", "output_arithmetic_error": "0",
                     "actual_estimator_queries": 0, "completed_votes": 0}
    state.setdefault("total_proposals", 0)
    state.setdefault("max_precision_bits_used", 53)
    while len(state["votes"]) < R:
        check_resource(resources)
        pending = state.setdefault("pending_vote", {})
        if "branch" not in pending:
            pending["branch"] = 1 if _raw64(rng) & 1 else -1
        branch = pending["branch"]
        k = _sample_qpe(lambda ctx: _phase_t(ctx, p, M, branch), M, rng,
                        resources, pending.setdefault("kernel", {}))
        state["total_proposals"] += pending["kernel"]["proposals"]
        state["max_precision_bits_used"] = max(state["max_precision_bits_used"],
                                               pending["kernel"]["precision_bits"])
        state["votes"].append(k)
        state["completed_votes"] = len(state["votes"])
        state["actual_estimator_queries"] = len(state["votes"])*plan["per_vote_queries"]
        del state["pending_vote"]
        callback = resources.get("on_vote")
        if callback is not None:
            callback(plan["per_vote_queries"], state)
    # sin^2 is symmetric under k -> M-k and monotone on 0..M/2, so folding
    # integer grid points gives the exact median before final arithmetic.
    folded = sorted(min(k, M-k) for k in state["votes"])
    median_k = folded[R//2]
    value, output_interval, bits = _decode(plan, median_k, resources)
    state["max_precision_bits_used"] = max(state["max_precision_bits_used"], bits)
    state["stage"] = "sampled"
    return value, {"actual_estimator_queries": state["actual_estimator_queries"],
                   "completed_votes": R, "kernel_tv_bound": "0",
                   "kernel_tv_certificate": "exact interval comparisons with extendable random bits",
                   "source_encoding_mean_bias": "0",
                   "output_arithmetic_error_bound": str(rational(plan["epsilon"])/4),
                   "output_interval": output_interval,
                   "max_precision_bits_used": state["max_precision_bits_used"],
                   "total_rejection_proposals": state["total_proposals"]}
