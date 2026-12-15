"""Original ESTC and (Warm-)PopArt with exact finite-source histograms.

Only ``draw_histogram`` belongs to the private environment.  Estimators and
policies accept observed counts, never reward probabilities or true parameters.
MPIntervalContext provides outward-rounded certificates for mathematical
branches; ordinary floating residuals are reported only as diagnostics.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from fractions import Fraction
from typing import Any

import mpmath
from mpmath.ctx_iv import MPIntervalContext
import numpy as np

from .numerical import NumericUnresolved, ResourceLimit, rational
from .telemetry import timed_function, start_timer, record_timer


def design(d: int, geometry: str) -> np.ndarray:
    """Base rows; choose a row uniformly and an independent global sign."""
    if d < 2:
        raise ValueError("dimension must be >= 2")
    if geometry == "ball":
        return np.eye(d, dtype=np.int8)
    if geometry != "cube":
        raise ValueError("unknown geometry")
    order = 1 << (d - 1).bit_length()
    h = np.ones((1, 1), dtype=np.int8)
    while len(h) < order:
        h = np.block([[h, h], [h, -h]])
    return h[:, :d]


def validate_histogram(hist: dict, rows: np.ndarray | None = None) -> None:
    n = int(hist["n"])
    k, j, dd = ([int(x) for x in hist[key]] for key in ("K", "J", "D"))
    if n < 0 or not (len(k) == len(j) == len(dd)):
        raise ValueError("invalid histogram sizes")
    if rows is not None and len(k) != len(rows):
        raise ValueError("histogram/design mismatch")
    if sum(k) != n:
        raise ValueError("histogram does not account for all observations")
    if any(a < 0 or abs(b) > a or (a - b) % 2 or not 0 <= c <= a
           for a, b, c in zip(k, j, dd)):
        raise ValueError("invalid integer histogram")


@timed_function("histogram_sampling")
def draw_histogram(n: int, base_rows: np.ndarray,
                   reward_probabilities,
                   rng: np.random.Generator, resources=None, state=None, action_rng=None) -> dict:
    """Environment-only exact distribution compression, Section 9.6.

    ``reward_probabilities[a]`` is Pr(xi*Y=+H | base row a).  Given
    K, independent binomials produce J (action signs) and D (transformed
    rewards).  This preserves their joint law and exploration regret.
    """
    n = int(n)
    if not 0 <= n <= np.iinfo(np.int64).max:
        raise ResourceLimit("binomial_integer_domain")
    from .sampling import exact_binomial, exact_multinomial_uniform
    D = len(base_rows)
    p = [rational(x) for x in reward_probabilities]
    if len(p) != D or any(not 0 <= x <= 1 for x in p):
        raise ValueError("invalid private probability vector")
    resources = resources or {}
    action_rng = rng if action_rng is None else action_rng
    if state is None:
        state = {}
    if state and (state.get("n") != n or state.get("rows_count") != D):
        raise ValueError("histogram draw checkpoint does not match frozen block")
    if not state:
        state.update(n=n, rows_count=D, stage="K", multinomial_state={},
                     K=None, J=[], D=[], row_index=0, binomial_state={})
    check = resources.get("check")
    if state["stage"] == "K":
        if check is not None:
            check()
        state["K"] = exact_multinomial_uniform(n, D, action_rng, resources=resources,
                                                state=state["multinomial_state"])
        state["stage"] = "J"
        state["row_index"] = 0
    if state["stage"] == "J":
        for i in range(int(state["row_index"]), D):
            if check is not None:
                check()
            k = int(state["K"][i])
            plus = exact_binomial(k, Fraction(1, 2), action_rng, resources=resources,
                                  state=state["binomial_state"])
            state["J"].append(2*plus-k)
            state["row_index"] = i+1
            state["binomial_state"] = {}
        state["stage"] = "D"
        state["row_index"] = 0
    if state["stage"] == "D":
        for i in range(int(state["row_index"]), D):
            if check is not None:
                check()
            positives = exact_binomial(int(state["K"][i]), p[i], rng, resources=resources,
                                       state=state["binomial_state"])
            state["D"].append(positives)
            state["row_index"] = i+1
            state["binomial_state"] = {}
        state["stage"] = "done"
    return {"n": n, **{key:list(state[key]) for key in ("K", "J", "D")}}


def merge_histograms(a: dict | None, b: dict) -> dict:
    validate_histogram(b)
    if a is None:
        return copy.deepcopy(b)
    validate_histogram(a)
    if len(a["K"]) != len(b["K"]):
        raise ValueError("cannot merge different designs")
    out = {key: [int(x) + int(y) for x, y in zip(a[key], b[key])]
           for key in ("K", "J", "D")}
    out["n"] = int(a["n"]) + int(b["n"])
    return out


def sufficient_statistics(hist: dict, rows: np.ndarray, H: Any):
    """Actual empirical X'X and X'Y, without substituting population nQ."""
    rows = np.asarray(rows, dtype=np.int64)
    validate_histogram(hist, rows)
    k = np.array(hist["K"], dtype=np.int64)
    dd = np.array(hist["D"], dtype=np.int64)
    if hist["n"] > np.iinfo(np.int64).max:
        raise ResourceLimit("integer_sufficient_statistic_domain")
    gram = (rows.T * k) @ rows
    rhs_counts = rows.T @ (dd - (k-dd))
    return gram, float(H) * rhs_counts


def _contexts(bits):
    iv = MPIntervalContext()
    iv.prec = bits
    mp = mpmath.mp.clone()
    mp.prec = bits
    return iv, mp


def _levels(max_bits=848):
    b = 53
    while b <= max_bits:
        yield b
        b *= 2


def _ends(x, mp):
    return mp.make_mpf(x._mpi_[0]), mp.make_mpf(x._mpi_[1])


def _record(x):
    """Exact dyadic enclosure, avoiding an inward decimal serialization."""
    return {"dyadic_lower": [x._mpi_[0][0], str(x._mpi_[0][1]), x._mpi_[0][2]],
            "dyadic_upper": [x._mpi_[1][0], str(x._mpi_[1][1]), x._mpi_[1][2]]}


def _positive(x):
    return x.a > 0


def _negative(x):
    return x.b < 0


def _ceil_certified(fn, max_bits=848):
    for bits in _levels(max_bits):
        iv, mp = _contexts(bits)
        val = fn(iv)
        lo, hi = _ends(val, mp)
        a, b = int(mp.ceil(lo)), int(mp.ceil(hi))
        if a == b:
            return a, {"bits": bits, "input_enclosure": _record(val)}
    raise NumericUnresolved("integer_ceiling_unresolved")


def _lp(iv, public, global_delta=None):
    # Each independent block receives delta_P=global_delta/2 exactly.
    delta=Fraction(1,int(public['T'])**2) if global_delta is None else rational(global_delta)
    if not 0<delta<1:raise ValueError('global confidence must lie in (0,1)')
    return iv.log(iv.mpf(4*int(public['d'])*delta.denominator)/delta.numerator)


def estc_parameters(public: dict, max_bits=848) -> dict:
    d, T = int(public["d"]), int(public["T"])
    s = int(public["sparsity_bound"])
    sigma, R = public["sigma_bound"], public["reward_bound"]
    cmin_den = d if public["geometry"] == "ball" else 1
    if float(R) <= 0 or float(sigma) <= 0 or not 1 <= s <= d:
        raise ValueError("ESTC requires positive public bounds and 1<=s<=d")
    # Cubing the product before taking its cube root avoids uncertain
    # cancellation between separately rounded fractional powers of T.
    def formula(iv):
        return (iv.mpf(T) ** 2 * 2 * iv.mpf(sigma) ** 2 * s ** 2 *
                iv.log(2 * d) * cmin_den ** 2 / iv.mpf(R) ** 2) ** (iv.mpf(1) / 3)
    n_rule, cert = _ceil_certified(formula, max_bits)
    n = min(T, max(1, n_rule))
    iv, mp = _contexts(106)
    lam = 4 * iv.mpf(sigma) * iv.sqrt(iv.log(d) / n)
    return {"n1_rule": n_rule, "n1": n,
            "lambda1_display": str((_ends(lam, mp)[0] + _ends(lam, mp)[1]) / 2),
            "count_certificate": cert, "Cmin": f"1/{cmin_den}",
            "design_id": "iid-signed-coordinates" if cmin_den == d else "iid-signed-hadamard",
            "theory_applicability": {"untruncated": n_rule < T,
                                     "reason": None if n_rule < T else "exploration_truncated_at_T"}}


def warm_parameters(public: dict, max_bits=848, *, global_delta=None) -> dict:
    d, T = int(public["d"]), int(public["T"])
    s = int(public["sparsity_bound"])
    sigma, R = public["sigma_bound"], public["reward_bound"]
    h2 = d if public["geometry"] == "ball" else 1
    if float(R) <= 0 or float(sigma) <= 0 or not 1 <= s <= d:
        raise ValueError("Warm-PopArt requires positive public bounds")
    n0, count_cert = _ceil_certified(
        lambda iv: 4 * (s ** 2 * iv.mpf(sigma) ** 2 * h2 * T ** 2 *
                         _lp(iv, public,global_delta) / iv.mpf(R) ** 2) ** (iv.mpf(1) / 3), max_bits)
    nA, nB = n0 // 2, n0 - n0 // 2
    for bits in _levels(max_bits):
        iv, mp = _contexts(bits)
        sig, r, L = iv.mpf(sigma), iv.mpf(R), _lp(iv, public,global_delta)
        conditions = {
            "horizon_condition": iv.mpf(T) - 16 * iv.sqrt(2) * r *
                (r ** 2 + sig ** 2) ** (iv.mpf(3) / 2) * h2 * s ** 2 * L / sig ** 4,
            "length_condition": iv.mpf(n0) - 32 * s ** 2 * (r ** 2 + sig ** 2) * h2 * L / sig ** 2,
            "block_A_domain": iv.mpf(nA) - 4 * L,
            "block_B_domain": iv.mpf(nB) - 4 * L,
            "pilot_certificate": sig - 4 * s * iv.sqrt(h2 * (r ** 2 + sig ** 2) * L / nA),
        }
        decisions = {}
        for key, x in conditions.items():
            if _positive(x):
                decisions[key] = True
            elif _negative(x):
                decisions[key] = False
        if len(decisions) == len(conditions):
            break
    else:
        raise NumericUnresolved("warm_public_condition_unresolved")
    decisions["n0_within_budget"] = n0 <= T
    return {"n0": n0, "nA": nA, "nB": nB, "H_star_squared": h2,
            "delta_P": str((Fraction(1,T*T) if global_delta is None else rational(global_delta))/2),
            "global_delta":str(Fraction(1,T*T) if global_delta is None else rational(global_delta)),
            "log_failure_source": "exact_T_squared" if global_delta is None else "explicit_global_delta",
            "count_certificate": count_cert,
            "definition_ready": decisions["block_A_domain"] and decisions["block_B_domain"],
            "theory_applicability": {"covered": all(decisions.values()), "conditions": decisions},
            "condition_certificates": {k: _record(v) for k, v in conditions.items()}}


def greedy(estimate: list, geometry: str) -> list:
    """Fixed zero fallback; no access to an instance parameter."""
    mp = mpmath.mp.clone()
    mp.prec = 212
    b = [mp.mpf(x) for x in estimate]
    if geometry == "cube":
        return [int(mp.sign(x)) for x in b]
    norm = mp.sqrt(sum(x*x for x in b))
    if norm == 0:
        return [1.0] + [0.0] * (len(b) - 1)
    out = np.array([float(x / norm) for x in b])
    # The action supplied to the finite-precision environment is feasible.
    while sum(Fraction(float(x))**2 for x in out) > 1:
        i = int(np.argmax(np.abs(out)))
        out[i] = np.nextafter(out[i], 0.0)
    return out.tolist()


def _integer_stats(hist, rows):
    rows = np.asarray(rows, dtype=np.int64)
    k = np.asarray(hist["K"], dtype=np.int64)
    positives = np.asarray(hist["D"], dtype=np.int64)
    z = positives - (k-positives)
    return (rows.T * k) @ rows, rows.T @ z


def lasso(hist: dict, rows: np.ndarray, public: dict, *, max_bits=848,
          max_iterations=10000, resource_check=None,
          state: dict | None = None, numerical_mode='statistical-scale',
          numerical_factor='0.001') -> tuple[list, dict]:
    """Original unstandardized squared-loss Lasso, with reliable certificates.

    For cube the population orthogonality gives the exact bound
    G >= D*min(K)/n I.  A zero bound is not silently repaired with ridge.
    """
    rows = np.asarray(rows, dtype=np.int64)
    factor=rational(numerical_factor)
    if numerical_mode!='statistical-scale' or not 0<factor<=Fraction(1,100):
        raise ValueError('invalid Lasso numerical allocation')
    validate_histogram(hist, rows)
    n, d = int(hist["n"]), int(public["d"])
    if n <= 0:
        raise ValueError("empty Lasso block")
    rawG, rawc = _integer_stats(hist, rows)
    H, sigma, R = public["reward_value_bound"], public["sigma_bound"], public["reward_bound"]
    if state is None:
        state = {}
    data_hash = hashlib.sha256(json.dumps({"hist": hist, "public": public,
                                         "numerical_mode":numerical_mode,"numerical_factor":str(factor)},
                                         sort_keys=True).encode()).hexdigest()
    if state.get("data_hash", data_hash) != data_hash:
        raise ValueError("Lasso resume data mismatch")
    state.setdefault("data_hash", data_hash)
    if public["geometry"] == "ball":
        for bits in _levels(max_bits):
            if resource_check is not None:
                resource_check()
            iv, mp = _contexts(bits)
            lam = 4 * iv.mpf(sigma) * iv.sqrt(iv.log(d) / n)
            out, cert = [], []
            rho=iv.mpf(factor.numerator)/factor.denominator
            rounding_squared=iv.mpf(0)
            unresolved = False
            for i in range(d):
                if resource_check is not None:
                    resource_check()
                k, c = int(rawG[i, i]), int(rawc[i])
                if k == 0 or c == 0:
                    out.append("0")
                    cert.append({"branch": "zero"})
                    continue
                mag = iv.mpf(H) * abs(c) / k - n * lam / (2*k)
                if mag.b < 0:
                    out.append("0")
                    cert.append({"branch": "thresholded", "margin": _record(mag)})
                elif mag.a > 0:
                    lo, hi = _ends(mag, mp)
                    candidate = mp.nstr((lo+hi)/2 * (1 if c > 0 else -1),
                                        int(bits * math.log10(2)) + 8)
                    err = abs(iv.mpf(candidate) - mag * (1 if c > 0 else -1))
                    tolerance=rho*n*lam/(2*k*iv.sqrt(d))
                    if not err.b <= tolerance.a:
                        unresolved = True
                        break
                    out.append(candidate)
                    rounding_squared+=err**2
                    cert.append({"branch": "retained", "solution_enclosure": _record(mag),
                                 "rounding_error": _record(err),"rounding_tolerance":_record(tolerance)})
                else:
                    unresolved = True
                    break
            if not unresolved:
                return out, {"solver_rule": "coordinate-exact-soft-threshold", "bits": bits,
                             "coordinates": cert, "finite_precision_execution": True,
                             "numerical_mode":numerical_mode,"numerical_factor":str(factor),
                             "parameter_error_bound":_record(iv.sqrt(rounding_squared)),
                             "parameter_error_proof":"l2 accumulation of coordinate rounding enclosures"}
        raise NumericUnresolved("ball_soft_threshold_unresolved")
    minK = min(int(k) for k in hist["K"])
    if minK <= 0:
        raise NumericUnresolved("positive_empirical_gram_bound_unresolved")
    for bits in _levels(max_bits):
        if bits < int(state.get("bits", 0)):
            continue
        if resource_check is not None:
            resource_check()
        iv, mp = _contexts(bits)
        G = [[mp.mpf(int(rawG[i, j])) / n for j in range(d)] for i in range(d)]
        c = [mp.mpf(H) * int(rawc[i]) / n for i in range(d)]
        lam = 4 * mp.mpf(sigma) * mp.sqrt(mp.log(d) / n)
        resume_here = bits == int(state.get("bits", 0)) and "iterate" in state
        b = [mp.mpf(x) for x in state["iterate"]] if resume_here else [mp.mpf(0) for _ in range(d)]
        start_iteration = int(state.get("iterations", 0)) if resume_here else 0
        state["bits"] = bits
        mG = iv.mpf(len(rows) * minK) / n
        li = 4 * iv.mpf(sigma) * iv.sqrt(iv.log(d) / n)
        target = (iv.mpf(factor.numerator)/factor.denominator)*li
        for iteration in range(start_iteration, max_iterations):
            if resource_check is not None and iteration % 4 == 0:
                resource_check()
            for i in range(d):
                z = c[i] - sum(G[i][j] * b[j] for j in range(d) if j != i)
                b[i] = mp.sign(z) * max(abs(z) - lam/2, mp.mpf(0)) / G[i][i]
            state["iterate"] = [mp.nstr(x, int(bits * math.log10(2)) + 8) for x in b]
            state["iterations"] = iteration+1
            if iteration < 2 or iteration % 4 == 3:
                continue
            # Certify the actual serialized point, not merely an internal iterate.
            strings = [mp.nstr(x, int(bits * math.log10(2)) + 8) for x in b]
            bi = [iv.mpf(x) for x in strings]
            li = 4 * iv.mpf(sigma) * iv.sqrt(iv.log(d) / n)
            v2 = iv.mpf(0)
            for i in range(d):
                grad = 2 * (sum(iv.mpf(int(rawG[i, j])) * bi[j] for j in range(d)) -
                            iv.mpf(H) * int(rawc[i])) / n
                if b[i] != 0:
                    vi = grad + li * int(mp.sign(b[i]))
                    v2 += vi ** 2
                else:
                    # Minimum-norm subgradient for zero coefficients.
                    excess = abs(grad) - li
                    if excess.b > 0:
                        v2 += iv.mpf([0, excess.b]) ** 2
            vn = iv.sqrt(v2)
            if vn.b <= target.a:
                return strings, {"solver_rule": "kkt-distance-v1", "bits": bits,
                                 "gram_eigen_lower": _record(mG),
                                 "subgradient_norm_upper": _record(vn),
                                 "required_bound": _record(target), "iterations": iteration+1,
                                 "numerical_mode":numerical_mode,"numerical_factor":str(factor),
                                 "parameter_error_bound":_record(vn/(2*mG)),
                                 "parameter_error_proof":"2*mG strong monotonicity of Lasso subgradient",
                                 "finite_precision_execution": True,
                                 "gram_bound_proof": "Hadamard orthogonality and min row count"}
            # Once progress reaches the current arithmetic floor, increase bits.
            if iteration >= 15 and vn.b < iv.mpf(2) ** (-bits // 2):
                break
    raise NumericUnresolved("cube_lasso_kkt_certificate_unresolved")


def psi_float(u):
    u = np.asarray(u, dtype=float)
    return np.sign(u) * np.log1p(np.abs(u) + u*u/2)


def weighted_values(hist: dict, rows: np.ndarray, H: Any, pilot: list,
                    geometry: str, coordinate: int) -> tuple[list, list]:
    """Exact symbolic finite values: (pilot_i, multiplier, residual row dot)."""
    # Public helper intentionally returns decimal-expression terms evaluated
    # by the interval evaluator; no float transform is used in certificates.
    i, d = coordinate, len(pilot)
    if geometry == "ball":
        return [("pilot", i), ("ball+", i), ("ball-", i)], [
            int(hist["n"]) - int(hist["K"][i]), int(hist["D"][i]),
            int(hist["K"][i])-int(hist["D"][i])]
    terms, weights = [], []
    for a in range(len(rows)):
        terms.extend([("cube+", a, i), ("cube-", a, i)])
        weights.extend([int(hist["D"][a]), int(hist["K"][a])-int(hist["D"][a])])
    return terms, weights


def _coordinate_values(iv, hist, rows, H, pilot, geometry, i):
    p = [iv.mpf(x) for x in pilot]
    hh = iv.mpf(H)
    d = len(p)
    if geometry == "ball":
        return [p[i], d*hh-(d-1)*p[i], -d*hh-(d-1)*p[i]], [
            int(hist["n"])-int(hist["K"][i]), int(hist["D"][i]),
            int(hist["K"][i])-int(hist["D"][i])]
    values, weights = [], []
    for a, row in enumerate(rows):
        dot = sum(int(v)*x for v, x in zip(row, p))
        values.extend([p[i]+int(row[i])*(hh-dot), p[i]+int(row[i])*(-hh-dot)])
        weights.extend([int(hist["D"][a]), int(hist["K"][a])-int(hist["D"][a])])
    return values, weights


def _psi_iv(iv, u):
    # Odd monotone function; a zero-crossing interval is split explicitly.
    if u.a >= 0:
        return iv.log(1 + u + u*u/2)
    if u.b <= 0:
        return -iv.log(1-u+u*u/2)
    lower = -iv.log(1-u.a+u.a*u.a/2)
    upper = iv.log(1+u.b+u.b*u.b/2)
    return iv.mpf([lower.a, upper.b])


@timed_function("catoni_fit")
def popart(hist: dict, rows: np.ndarray, H: Any, pilot: list,
           R0: Any, sigma: Any, *, geometry: str,
           delta: Any | None = None, public: dict | None = None,
           max_bits=848, state: dict | None = None, resource_check=None) -> tuple[list, dict]:
    """One Catoni block with original strict hard thresholds (Sections 10.2/7).

    Threshold signs and retained root brackets are certified by interval
    arithmetic.  A precision limit raises NumericUnresolved without a partial
    block result.  ``state`` contains completed coordinates/certificates and is
    safe to persist; arithmetic refinement reuses the same observation data.
    """
    rows = np.asarray(rows, dtype=np.int64)
    validate_histogram(hist, rows)
    n, d = int(hist["n"]), len(pilot)
    if public is None and delta is None:
        raise ValueError("provide exact delta or public T for main delta_P")
    if state is None:
        state = {}
    data_hash = hashlib.sha256(json.dumps({"hist": hist, "pilot": pilot},
                                         sort_keys=True).encode()).hexdigest()
    if state.get("data_hash", data_hash) != data_hash:
        raise ValueError("PopArt resume data mismatch")
    state.setdefault("data_hash", data_hash)
    state.setdefault("coordinate", 0)
    state.setdefault("estimate", [])
    state.setdefault("certificates", [])
    for i in range(int(state["coordinate"]), d):
        coordinate_timer = start_timer()
        if resource_check is not None:
            resource_check()
        resolved = False
        for bits in _levels(max_bits):
            if resource_check is not None:
                resource_check()
            iv, mp = _contexts(bits)
            if delta is not None:
                exact_delta=rational(delta)
                L=iv.log(iv.mpf(2*d*exact_delta.denominator)/exact_delta.numerator)
            else:
                L=_lp(iv,public)
            if (iv.mpf(n)-4*L).b <= 0:
                raise ValueError("undefined Catoni root-precision domain: n must exceed 4 L_P")
            if not (iv.mpf(n)-4*L).a > 0:
                continue
            invdiag = d if geometry == "ball" else 1
            v = (iv.mpf(R0)**2 + iv.mpf(sigma)**2) * invdiag
            alpha = iv.sqrt(2*L / (n*v*(1+2*L/(n-2*L))))
            lam = 2*iv.sqrt(v*L/n)
            bound = iv.sqrt(2*v*L/(n-2*L))
            tol = (lam-bound)/2
            vals, weights = _coordinate_values(iv, hist, rows, H, pilot, geometry, i)
            nz = [(x, k) for x, k in zip(vals, weights) if k]
            def F(y):
                return sum((k * _psi_iv(iv, alpha*(x-y)) for x, k in nz), iv.mpf(0))
            fplus, fminus = F(lam), F(-lam)
            common = {"bits": bits, "lambda": _record(lam), "alpha": _record(alpha),
                      "statistical_error_bound": _record(bound), "root_tolerance": _record(tol),
                      "F_plus_lambda": _record(fplus), "F_minus_lambda": _record(fminus)}
            if _positive(fplus):
                side = 1
            elif _negative(fminus):
                side = -1
            elif fplus.b <= 0 and fminus.a >= 0:
                state["estimate"].append("0")
                state["certificates"].append({**common, "branch": "thresholded"})
                resolved = True
                break
            else:
                continue
            # Endpoints use exact dyadic interval extrema. The mathematical
            # root lies between the smallest and largest actual values.
            low = min(_ends(x, mp)[0] for x, _ in nz)
            high = max(_ends(x, mp)[1] for x, _ in nz)
            if low == high:
                candidate = mp.nstr(low, int(bits*math.log10(2))+8)
                interval = iv.mpf([low, high])
                iterations = 0
            else:
                iterations = 0
                for iterations in range(bits*4 + 64):
                    interval = iv.mpf([low, high])
                    outside = interval.a > lam.b if side == 1 else interval.b < -lam.b
                    if outside and (iv.mpf(high)-iv.mpf(low)).b <= tol.a:
                        break
                    mid = (low+high)/2
                    fm = F(iv.mpf(mid))
                    if _positive(fm):
                        low = mid
                    elif _negative(fm):
                        high = mid
                    elif fm.a == 0 and fm.b == 0:
                        # Exact interval zero proves mathematical equality.
                        low = high = mid
                    else:
                        # A root can equal the midpoint (for example symmetric
                        # observations). Enclose it using two separated, signed
                        # points rather than guessing a side from a tiny residual.
                        quarter_low, quarter_high = (low+mid)/2, (mid+high)/2
                        f_low, f_high = F(iv.mpf(quarter_low)), F(iv.mpf(quarter_high))
                        if _positive(f_low) and _negative(f_high):
                            low, high = quarter_low, quarter_high
                        else:
                            break
                    interval = iv.mpf([low, high])
                    outside = interval.a > lam.b if side == 1 else interval.b < -lam.b
                    if outside and (iv.mpf(high)-iv.mpf(low)).b <= tol.a:
                        break
                else:
                    continue
                interval = iv.mpf([low, high])
                outside = interval.a > lam.b if side == 1 else interval.b < -lam.b
                if not outside or not (iv.mpf(high)-iv.mpf(low)).b <= tol.a:
                    continue
                candidate = mp.nstr((low+high)/2, int(bits*math.log10(2))+8)
            # Include decimal serialization error in the root-location bound.
            err = abs(iv.mpf(candidate)-interval)
            if not err.b <= tol.a:
                continue
            state["estimate"].append(candidate)
            state["certificates"].append({**common, "branch": "retained", "side": side,
                                          "root_interval": _record(interval),
                                          "returned_error": _record(err),
                                          "iterations": iterations+1})
            resolved = True
            break
        if not resolved:
            state["coordinate"] = i
            raise NumericUnresolved(f"Catoni_coordinate_{i}_threshold_or_root_unresolved")
        state["coordinate"] = i+1
        record_timer("completed_catoni_coordinate", coordinate_timer)
    return list(state["estimate"]), {"data_hash": data_hash,
            "certificate_kind": "outward_interval_Catoni_threshold_and_root",
            "coordinates": copy.deepcopy(state["certificates"]), "n": n}


class ClassicalPolicy:
    """Serializable request machine; incomplete blocks never publish output."""

    def __init__(self, public, algorithm, rng, state=None):
        self.public = copy.deepcopy(public)
        self.algorithm = copy.deepcopy(algorithm)
        self.rng = rng
        self.resources = {}
        self.rows = design(int(public['d']), public['geometry'])
        self.algo = algorithm['algo_id'].lower()
        self.max_bits = int(algorithm.get('max_precision_bits', 848))
        if state is None:
            if self.algo == 'estc':
                params = estc_parameters(public, self.max_bits)
            elif self.algo == 'warm-popart':
                params = warm_parameters(public, self.max_bits, global_delta=algorithm.get('global_delta'))
            else:
                raise ValueError('unknown classical policy')
            self.state = {'stage': 'start', 'parameters': params, 'histograms': {}, 'numerical': {}, 'pending': None}
        else:
            self.state = copy.deepcopy(state)

    def _explore(self, n, phase):
        cmd = {'kind': 'explore', 'n': int(n), 'design': self.rows.tolist(), 'phase': phase}
        self.state['pending'] = cmd
        return copy.deepcopy(cmd)

    def _commit(self, estimate):
        self.state['estimate'] = estimate
        self.state['action'] = greedy(estimate, self.public['geometry'])
        self.state['stage'] = 'commit'
        self.state['pending'] = {'kind': 'commit', 'action': self.state['action'], 'phase': 'commit'}
        return copy.deepcopy(self.state['pending'])

    def accept_final_feedback(self, feedback):
        """Record a delivered last block without generating another request."""
        if not feedback.get('completed', False):
            raise ValueError('cannot accept incomplete final feedback')
        pending = self.state['pending']
        if pending is None or pending['kind'] != 'explore':
            raise ValueError('unexpected classical final feedback')
        hist = feedback['histogram']
        validate_histogram(hist, self.rows)
        if int(hist['n']) != int(pending['n']):
            raise ValueError('incomplete histogram delivered as final complete block')
        phase = pending['phase']
        self.state['histograms'][phase] = copy.deepcopy(hist)
        self.state['pending'] = None
        self.state['stage'] = 'fit_' + phase
        self.state['final_feedback_recorded'] = True
        self.state['endpoint_diagnostic_status'] = 'fit_not_required_after_budget_endpoint'

    def next(self, feedback=None):
        s, p, par = (self.state, self.public, self.state['parameters'])
        if feedback is not None:
            if not feedback.get('completed', False):
                return {'kind': 'done'}
            if s['pending'] is None or s['pending']['kind'] != 'explore':
                raise ValueError('unexpected classical feedback')
            phase = s['pending']['phase']
            hist = feedback['histogram']
            validate_histogram(hist, self.rows)
            if hist['n'] != s['pending']['n']:
                raise ValueError('incomplete histogram delivered as complete')
            s['histograms'][phase] = copy.deepcopy(hist)
            s['pending'] = None
            s['stage'] = 'fit_' + phase
        elif s['pending'] is not None:
            return copy.deepcopy(s['pending'])
        if s['stage'] == 'start':
            if self.algo == 'estc':
                s['stage'] = 'exploration'
                return self._explore(par['n1'], 'exploration')
            if not par['definition_ready']:
                s['stage'] = 'undefined_domain'
                raise ValueError('Warm-PopArt Catoni block formula undefined')
            s['stage'] = 'block_A'
            return self._explore(par['nA'], 'block_A')
        if s['stage'] == 'fit_exploration':
            if par['n1'] >= int(p['T']):
                s['stage'] = 'done'
                return {'kind': 'done'}
            estimate, cert = lasso(s['histograms']['exploration'], self.rows, p, max_bits=self.max_bits, resource_check=self.resources.get('check'), numerical_mode=self.algorithm.get('lasso_numerical_mode', 'statistical-scale'), numerical_factor=self.algorithm.get('lasso_numerical_factor', '0.001'), state=s['numerical'].setdefault('lasso_state', {}))
            s['numerical']['lasso'] = cert
            return self._commit(estimate)
        if s['stage'] == 'fit_block_A':
            estimate, cert = popart(s['histograms']['block_A'], self.rows, p['reward_value_bound'], ['0'] * int(p['d']), p['reward_bound'], p['sigma_bound'], geometry=p['geometry'], public=p, delta=par.get('delta_P'), max_bits=self.max_bits, state=s['numerical'].setdefault('block_A_state', {}), resource_check=self.resources.get('check'))
            s['numerical']['block_A'] = cert
            s['pilot'] = estimate
            s['stage'] = 'block_B'
            return self._explore(par['nB'], 'block_B')
        if s['stage'] == 'fit_block_B':
            estimate, cert = popart(s['histograms']['block_B'], self.rows, p['reward_value_bound'], s['pilot'], p['sigma_bound'], p['sigma_bound'], geometry=p['geometry'], public=p, delta=par.get('delta_P'), max_bits=self.max_bits, state=s['numerical'].setdefault('block_B_state', {}), resource_check=self.resources.get('check'))
            s['numerical']['block_B'] = cert
            return self._commit(estimate)
        if s['stage'] == 'commit':
            return {'kind': 'commit', 'action': s['action'], 'phase': 'commit'}
        return {'kind': 'done'}


def make_classical_policy(public, algorithm, rng, state=None):
    return ClassicalPolicy(public, algorithm, rng, state)
