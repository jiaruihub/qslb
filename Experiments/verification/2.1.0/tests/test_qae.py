"""Bounded QAE checks; the independent small-M reference may enumerate."""
import copy
from fractions import Fraction
import math

import numpy as np
import pytest

from banditbench.numerical import (ResourceLimit, NumericUnresolved, interval_context,
                                  bounds, as_interval, certified_sign)
from banditbench.qae import (plan_qae, sample_qae, sample_qpe_grid,
                            query_counts_for_prefix, _repetitions_cached,
                            _acceptance)


def test_smallest_odd_repetitions_and_extreme_alpha_planning():
    # The table in plan 4.1, adjusted because QAE uses alpha/2 internally.
    for target, expected in (("0.001", 21), ("0.000001", 47),
                             ("0.000000000001", 101), ("1e-32", 289)):
        alpha = Fraction(target)*2
        r, cert, previous = _repetitions_cached(Fraction(0), alpha)
        assert r == expected
        assert Fraction(cert["tail"]["upper"]) <= Fraction(target)
        assert Fraction(previous["tail"]["lower"]) > Fraction(target)
    p = plan_qae("1e-15", "-10000", "2", "2")
    assert p["N"] == p["q"]
    assert p["q"] > 10**20
    assert p["R"] % 2 == 1


@pytest.mark.parametrize("eps", ["2", "3", "0.5", "0.25", "1e-12"])
def test_planning_cost_and_range_branch(eps):
    p = plan_qae(eps, math.log(0.01), "2", "2",
                 {"alpha_fraction": [1, 100]})
    assert p["N"] == p["q"]
    assert sum(p["counts"].values()) == p["N"]
    if Fraction(eps) >= 2:
        assert p["N"] == p["M"] == p["R"] == 0
        assert sample_qae(p, Fraction(1, 2), np.random.default_rng(1))[0] == 0
    else:
        ctx = interval_context(106)
        bound = 4*(ctx.pi/p["M"]+ctx.pi**2/p["M"]**2)
        assert bounds(bound)[1] <= Fraction(eps)/2
    for n in {0, min(1, p["q"]), min(2, p["q"]), p["N"], p["q"]}:
        counts = query_counts_for_prefix(p, n)
        assert sum(counts.values()) == n
        assert all(type(x) is int and x >= 0 for x in counts.values())
    assert query_counts_for_prefix(p, p["q"])["inverse_uncontrolled"] == 0


def test_source_price_uses_exact_failure_fraction():
    p = plan_qae("0.5", -100, "2", "2", {"alpha_fraction": [1, 10]})
    assert p["q"] == p["R"]*(2*p["M"]-1)
    assert p["R"] == 7
    with pytest.raises(ValueError):
        plan_qae("1", -1, "2", "1")
    with pytest.raises(ValueError):
        plan_qae("1", -1, "2", "2", {"unknown_coefficient": 1})


def _reference_kernel(phase, M):
    z = M*float(phase)-np.arange(M)
    # Periodic sinc ratio gives the fully enumerated analytic distribution.
    denominator = M*np.sin(np.pi*z/M)
    out = np.empty(M)
    zero = np.isclose(z, 0, atol=0, rtol=0)
    out[zero] = 1
    out[~zero] = (np.sin(np.pi*z[~zero])/denominator[~zero])**2
    return out/out.sum()


@pytest.mark.parametrize("M,phase", [(8, Fraction(1, 16)),
                                      (16, Fraction(31, 32)),
                                      (16, Fraction(9, 64))])
def test_complete_kernel_frequencies_include_every_tail(M, phase):
    # Frequency checks validate moderate-probability behavior; they are not
    # certificates for the external tiny failure probabilities.
    rng = np.random.Generator(np.random.PCG64(2026102601))
    n = 4000
    counts = np.bincount([sample_qpe_grid(phase, M, rng) for _ in range(n)], minlength=M)
    p = _reference_kernel(phase, M)
    assert np.all(abs(counts/n-p) < 6*np.sqrt(p*(1-p)/n)+0.003)
    assert np.all(counts > 0), "full tails must remain possible"


def test_exact_grid_and_envelope_at_wrap_and_half_grid():
    rng = np.random.default_rng(42)
    for k in range(16):
        assert sample_qpe_grid(Fraction(k, 16), 16, rng) == k
    for M in (2, 4, 16, 128):
        for phase in (Fraction(1, 2*M), Fraction(4*M-1, 4*M), Fraction(3, 7)):
            t = M*phase
            k0 = math.floor(t+Fraction(1, 2))
            total_lo = total_hi = Fraction(0)
            ctx = interval_context(212)
            for j in range(-M//2, M//2):
                acceptance = _acceptance(ctx, lambda c: as_interval(c, t), k0, j, M)
                lo, hi = bounds(acceptance)
                assert lo >= 0
                assert hi <= 1
                g = Fraction(1, 2) if j == 0 else Fraction(1, 4*abs(j)*(abs(j)+1))
                total_lo += lo*8*g
                total_hi += hi*8*g
            assert total_lo <= 1 <= total_hi


def test_vote_checkpoint_resume_reuses_all_rng_and_pending_state():
    p = plan_qae("0.25", math.log(0.01), "2", "2")
    initial = np.random.PCG64(91).state
    direct_rng = np.random.Generator(np.random.PCG64())
    direct_rng.bit_generator.state = copy.deepcopy(initial)
    direct_state = {}
    direct = sample_qae(p, Fraction(5, 8), direct_rng, state=direct_state)
    resume_rng = np.random.Generator(np.random.PCG64())
    resume_rng.bit_generator.state = copy.deepcopy(initial)
    state = {}
    def checkpoint(_queries, current):
        if current["completed_votes"] == 3:
            raise ResourceLimit("controlled validation interruption")
    with pytest.raises(ResourceLimit):
        sample_qae(p, Fraction(5, 8), resume_rng, {"on_vote": checkpoint}, state)
    state = copy.deepcopy(state)  # equivalent to exact JSON roundtrip
    rng_state = copy.deepcopy(resume_rng.bit_generator.state)
    resumed_rng = np.random.Generator(np.random.PCG64())
    resumed_rng.bit_generator.state = rng_state
    resumed = sample_qae(p, Fraction(5, 8), resumed_rng, state=state)
    assert resumed == direct
    assert state == direct_state
    assert resumed_rng.bit_generator.state == direct_rng.bit_generator.state


def test_resource_limits_and_numerical_ambiguity_are_explicit():
    p = plan_qae("0.5", math.log(0.1), "2", "2")
    with pytest.raises(ResourceLimit):
        sample_qae(p, Fraction(1, 2), np.random.default_rng(1), {"max_qpe_resolution": 2})
    with pytest.raises(NumericUnresolved):
        certified_sign(lambda c: c.mpf([-1, 1]), {"max_precision_bits": 106})


def test_deterministic_source_flags_and_median_decode():
    p = plan_qae("0.5", math.log(0.1), "2", "2")
    for probability, expected in [(Fraction(0), -2), (Fraction(1, 2), 0), (Fraction(1), 2)]:
        value, diag = sample_qae(p, probability, np.random.default_rng(42))
        assert value == expected
        assert diag["kernel_tv_bound"] == "0"
