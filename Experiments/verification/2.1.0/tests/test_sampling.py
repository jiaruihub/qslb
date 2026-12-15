"""Exact-distribution compression primitives: proof checks and stream checks."""
import copy
from fractions import Fraction
import json
import math

import numpy as np
import pytest

from banditbench.numerical import (ResourceLimit, NumericUnresolved,
                                  interval_context, bounds)
from banditbench.sampling import (exact_binomial, exact_multinomial_uniform,
    envelope_parameters, log_envelope_acceptance, correction_parameters)


def pmf(n, p, k):
    return math.comb(n, k)*p**k*(1-p)**(n-k)


@pytest.mark.parametrize("p", [Fraction(1, 3), Fraction(3, 8), Fraction(1, 100),
                              Fraction(99, 100), Fraction(1, 2)])
def test_envelope_and_interval_acceptance_proof_at_every_small_support_point(p):
    ctx = interval_context(212)
    for n in (1, 2, 7, 16, 32):
        e = envelope_parameters(n, p)
        mode_mass = pmf(n, p, e["mode"])
        assert all(pmf(n, p, k) <= mode_mass for k in range(n+1))
        for k in range(n+1):
            envelope = (e["rL"]**(e["L"]-k) if k < e["L"] else
                        e["rU"]**(k-e["U"]) if k > e["U"] else Fraction(1))
            acceptance = pmf(n, p, k)/(mode_mass*envelope)
            assert 0 < acceptance <= 1
            lo, hi = bounds(ctx.exp(log_envelope_acceptance(ctx, n, p, e, k)))
            assert lo <= acceptance <= hi
        # The infinite geometric tail weights, rather than truncated tails,
        # are used in the exact proposal normalizer.
        assert e["Z"] == e["width"]+e["rL"]/(1-e["rL"])+e["rU"]/(1-e["rU"])


def test_optional_numpy_parameter_correction_likelihood_ratios_exactly():
    for p in (Fraction(1, 3), Fraction(7, 10)):
        q = Fraction.from_float(float(p))
        n = 17
        constants = []
        for k in range(n+1):
            base, exponent = correction_parameters(n, p, q, k)
            acceptance = base**exponent
            assert 0 < acceptance <= 1
            constants.append(pmf(n, q, k)*acceptance/pmf(n, p, k))
        assert all(c == constants[0] for c in constants)


@pytest.mark.parametrize("n,p", [(7, Fraction(1, 3)), (20, Fraction(2, 5))])
def test_exact_binomial_moderate_frequency(n, p):
    repetitions = 5000
    rng = np.random.Generator(np.random.PCG64(2026102601))
    counts = np.bincount([exact_binomial(n, p, rng) for _ in range(repetitions)], minlength=n+1)
    probs = np.array([float(pmf(n, p, k)) for k in range(n+1)])
    assert np.all(abs(counts/repetitions-probs) < 6*np.sqrt(probs*(1-probs)/repetitions)+0.002)


def test_large_count_has_integer_budget_and_reasonable_moments():
    n, p = 10**16, Fraction(1, 3)
    rng = np.random.default_rng(9)
    values = [exact_binomial(n, p, rng) for _ in range(200)]
    assert all(type(k) is int and 0 <= k <= n for k in values)
    centered = np.array([float(Fraction(k)-n*p) for k in values])
    variance = float(n*p*(1-p))
    assert abs(centered.mean()) < 6*math.sqrt(variance/len(values))
    assert 0.65 < np.mean(centered**2)/variance < 1.4


def test_resume_preserves_partial_proposal_random_bits_and_all_stream_state():
    n, p, seed = 10**16, Fraction(1, 3), 91
    direct_rng = np.random.default_rng(seed)
    direct_state = {}
    expected = exact_binomial(n, p, direct_rng, state=direct_state)
    interruptions = 0
    for stop in (1, 2, 3, 4, 5, 6):
        rng = np.random.default_rng(seed)
        state = {}
        calls = 0
        def check():
            nonlocal calls
            calls += 1
            if calls == stop:
                raise ResourceLimit("controlled in-proposal checkpoint")
        try:
            value = exact_binomial(n, p, rng, {"check": check}, state)
        except ResourceLimit:
            interruptions += 1
            state = json.loads(json.dumps(state))
            rng_state = copy.deepcopy(rng.bit_generator.state)
            rng = np.random.default_rng()
            rng.bit_generator.state = rng_state
            value = exact_binomial(n, p, rng, state=state)
        assert value == expected
        assert state == direct_state
        assert rng.bit_generator.state == direct_rng.bit_generator.state
    assert interruptions >= 5


def test_multinomial_non_power_of_two_and_checkpoint():
    rng = np.random.default_rng(5)
    direct_state = {}
    expected = exact_multinomial_uniform(10**16, 7, rng, state=direct_state)
    expected_rng = copy.deepcopy(rng.bit_generator.state)
    assert sum(expected) == 10**16
    assert all(type(k) is int and k >= 0 for k in expected)
    interrupted_rng = np.random.default_rng(5)
    state = {}
    checks = 0
    def check():
        nonlocal checks
        checks += 1
        if checks == 20:
            raise ResourceLimit("controlled multinomial interruption")
    with pytest.raises(ResourceLimit):
        exact_multinomial_uniform(10**16, 7, interrupted_rng, {"check": check}, state)
    restored = json.loads(json.dumps(state))
    actual = exact_multinomial_uniform(10**16, 7, interrupted_rng, state=restored)
    assert actual == expected
    assert restored == direct_state
    assert interrupted_rng.bit_generator.state == expected_rng


def test_degeneracies_and_explicit_limits():
    rng = np.random.default_rng(13)
    assert exact_binomial(0, Fraction(1, 3), rng) == 0
    assert exact_binomial(10**16, Fraction(0), rng) == 0
    assert exact_binomial(10**16, Fraction(1), rng) == 10**16
    assert exact_multinomial_uniform(3, 1, rng) == [3]
    assert exact_multinomial_uniform(0, 7, rng) == [0]*7
    with pytest.raises(ResourceLimit):
        exact_binomial(30, Fraction(1, 3), rng, {"max_sampling_proposals": 0})
    with pytest.raises(NumericUnresolved):
        exact_binomial(10**16, Fraction(1, 3), np.random.default_rng(91),
                       {"max_precision_bits": 53})


def test_strict_sampler_does_not_invoke_numpy_binomial():
    class RawOnlyRNG:
        def __init__(self): self.bit_generator = np.random.PCG64(1)
    rng = RawOnlyRNG()
    assert 0 <= exact_binomial(10**16, Fraction(1, 3), rng) <= 10**16
