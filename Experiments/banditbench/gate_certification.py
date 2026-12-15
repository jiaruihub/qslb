"""Validated noiseless gate evolution and whole-median error certificates.

No ideal QAE kernel generates observations here. The original M/R/q are fixed
before verifying the actual gate law; rare outlier observations are never filtered.
"""
from fractions import Fraction
import math
import numpy as np
from .numerical import (NumericUnresolved, rational, interval_context, as_interval,
                        bounds, enclosure_json, precision_schedule, check_resource)


class UnitaryRoundoff:
    """Compose local binary64 errors using exact gates' unitary operator norm.

    The certified kernels use explicit real adds/multiplies, not BLAS. A full
    ulp u=2^-52, gamma_64, and absolute-matrix norm <=4 dominate each RZ/SX
    output. X/CX are exact permutations. Gradual underflow contributes an
    additional absolute bound. Directed intervals enclose RZ coefficient errors
    relative to the exact unitary with its declared finite angle.
    """
    def __init__(self, dimension, resources=None):
        self.dimension = int(dimension); self.resources = resources or {}
        if np.dtype(float).itemsize != 8 or np.finfo(float).eps != 2.**-52:
            raise NumericUnresolved('unsupported_binary64_arithmetic')
        if np.float64(np.finfo(float).tiny)*np.float64(.5) == 0 or np.nextafter(0., 1.) == 0:
            raise NumericUnresolved('certification_requires_gradual_underflow')
        self.bits = min(212, int(self.resources.get('max_precision_bits', 848)))
        if self.bits < 53: raise NumericUnresolved('insufficient_gate_certificate_precision')
        self.ctx = interval_context(self.bits)
        self.rounded_gates = 0; self.maximum_coefficient_error = Fraction(0); self.cache = {}

    def observe(self, name, params, matrix=None):
        if name in ('x', 'cx'): return
        self.rounded_gates += 1
        if name == 'sx': return
        if name != 'rz': raise NumericUnresolved('uncertified_basis_gate')
        angle = rational(params[0])
        if angle not in self.cache:
            c = self.ctx; half = as_interval(c, angle)/2
            cosine, sine = c.cos(half), c.sin(half); delta = Fraction(0)
            for i, sign in ((0, -1), (1, 1)):
                z = complex(matrix[i, i])
                error = abs(cosine-as_interval(c, rational(z.real)))+abs(sign*sine-as_interval(c, rational(z.imag)))
                delta = max(delta, bounds(error)[1])
            self.cache[angle] = delta
        self.maximum_coefficient_error = max(self.maximum_coefficient_error, self.cache[angle])

    def finish(self, state, phase_qubits):
        if not np.all(np.isfinite(state)): raise NumericUnresolved('nonfinite_certified_gate_state')
        c = self.ctx; count = self.rounded_gates
        u = Fraction(1, 2**52); gamma = 64*u/(1-64*u)
        delta = as_interval(c, self.maximum_coefficient_error)
        a = delta+4*as_interval(c, gamma)*(1+delta)
        b = as_interval(c, Fraction(256*self.dimension, 2**1074))
        # E_next <= E+a(1+E)+b, so E <= exp(count*a)*(1+count*b)-1.
        error = bounds(c.exp(count*a)*(1+count*b)-1)[1] if count else Fraction(0)
        weights = [Fraction(0)]*(1 << len(phase_qubits))
        for index, amplitude in enumerate(state):
            if index % 128 == 0: check_resource(self.resources)
            weight = rational(float(amplitude.real))**2+rational(float(amplitude.imag))**2
            phase = sum(((index >> q)&1) << j for j, q in enumerate(phase_qubits))
            weights[phase] += weight
        total = sum(weights, Fraction(0))
        if total <= 0 or not max(Fraction(0), 1-error)**2 <= total <= (1+error)**2:
            raise NumericUnresolved('gate_forward_error_norm_consistency')
        return [w/total for w in weights], {
            'certificate': 'unitary_forward_error_binary64_real_kernels_v1',
            'arithmetic_model': 'IEEE754 binary64 real add/multiply <=1 ulp; gradual underflow',
            'coefficient_enclosure_bits': self.bits, 'rounded_gate_applications': count,
            'maximum_gate_coefficient_error': str(self.maximum_coefficient_error),
            'state_l2_error_upper': str(error), 'measurement_tv_upper': str(min(Fraction(1), 2*error)),
            'represented_state_norm_squared': str(total),
            'born_weights': 'exact represented amplitude squares and rational normalization'}


def certified_basis_action(state, name, targets, params, n, indices, matrix):
    """Explicit real kernels with a fixed, dimension-independent error model."""
    if name in ('x', 'cx'):
        permutation = (indices ^ (1 << targets[0]) if name == 'x' else
                       indices ^ (((indices >> targets[0]) & 1) << targets[1]))
        return state[permutation]
    result = np.empty_like(state)
    if name == 'rz':
        phase = np.where((indices >> targets[0]) & 1, matrix[1, 1], matrix[0, 0])
        result.real = state.real*phase.real-state.imag*phase.imag
        result.imag = state.real*phase.imag+state.imag*phase.real
        return result
    if name != 'sx': raise NumericUnresolved('uncertified_basis_gate')
    zero = indices[(indices & (1 << targets[0])) == 0]; one = zero | (1 << targets[0])
    a, b = state[zero], state[one]
    sr, si = a.real+b.real, a.imag+b.imag; dr, di = a.real-b.real, a.imag-b.imag
    result.real[zero] = .5*(sr-di); result.imag[zero] = .5*(si+dr)
    result.real[one] = .5*(sr+di); result.imag[one] = .5*(si-dr)
    return result


def _majority_tail(ctx, probability, repetitions):
    if probability == 0: return ctx.mpf(0)
    if probability >= Fraction(1, 2): return ctx.mpf(1)
    p = as_interval(ctx, probability); k = (repetitions+1)//2
    first = ctx.ln(math.comb(repetitions, k))+k*ctx.ln(p)+(repetitions-k)*ctx.ln(1-p)
    term = total = ctx.mpf(1)
    for ell in range(k, repetitions):
        term *= (ctx.mpf(repetitions-ell)/(ell+1))*p/(1-p); total += term
    return ctx.exp(first)*total


def certify_qae_law(plan, probabilities, decoded, source_probability, tv_bound, resources=None):
    """Verify the entire law before sampling, with the unchanged alpha/2 budget.

    The source parameter is private to the oracle service. This certificate
    does not inspect generated samples or change M/R/q, epsilon, alpha or seeds.
    One-sided majority tails cover both the represented and exact circuit laws.
    """
    if len(probabilities) != len(decoded) or len(decoded) != plan['M']:
        raise ValueError('circuit_law_dimension_mismatch')
    weights = [rational(p) for p in probabilities]; total = sum(weights, Fraction(0))
    if total <= 0 or any(p < 0 for p in weights): raise NumericUnresolved('invalid_certified_Born_weights')
    weights = [p/total for p in weights]
    mean = rational(plan['H'])*(2*rational(source_probability)-1)
    epsilon = rational(plan['epsilon']); tv = rational(tv_bound)
    if not 0 <= tv <= 1: raise NumericUnresolved('invalid_gate_TV_certificate')
    low = sum((p for p, v in zip(weights, decoded) if rational(v) < mean-epsilon), Fraction(0))
    high = sum((p for p, v in zip(weights, decoded) if rational(v) > mean+epsilon), Fraction(0))
    low, high = min(Fraction(1), low+tv), min(Fraction(1), high+tv)
    for bits in precision_schedule(resources):
        check_resource(resources); c = interval_context(bits)
        target = (as_interval(c, rational(plan['alpha_fraction']))/2 if plan.get('alpha_fraction')
                  else c.exp(as_interval(c, plan['log_alpha']))/2)
        failure = _majority_tail(c, low, plan['R'])+_majority_tail(c, high, plan['R'])
        if bounds(failure)[1] <= bounds(target)[0]:
            return {'certificate': 'gate_law_one_sided_median_tails_v1',
                    'failure_probability': enclosure_json(failure), 'required_upper_bound': enclosure_json(target),
                    'per_vote_lower_tail_upper': str(low), 'per_vote_upper_tail_upper': str(high),
                    'gate_measurement_tv_upper': str(tv), 'precision_bits': bits,
                    'M': plan['M'], 'R': plan['R'], 'q': plan['q'],
                    'validated_before_sampling': True, 'outcomes_filtered_or_parameters_retuned': False}
    raise NumericUnresolved('gate_circuit_median_failure_bound_unresolved')
