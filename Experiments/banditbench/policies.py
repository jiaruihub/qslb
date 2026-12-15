"""Restartable quantum-policy state machines for the current experiment plan.

Only public inputs and delivered observations enter these classes.  Requests
remain frozen in ``state['pending_command']`` until complete feedback arrives.
The runner owns budgets, charging, private instances and evaluation diagnostics.
"""
from __future__ import annotations

import copy
import math
from decimal import Decimal
from fractions import Fraction

import mpmath as mp
import numpy as np
from .telemetry import timed, timed_function

from .optim import (PolicyNumericalError, bound_text, decide, decimal, dot, endpoints,
                    interval, inverse_interval, matvec, midpoint,
                    representative, set_precision, sphere_action,
                    set_resource_check, check_resource)


def frac(x):
    if isinstance(x, dict) and "numerator" in x:
        return Fraction(x["numerator"], x["denominator"])
    if isinstance(x, (float, np.floating)):
        return Fraction.from_float(float(x))
    return Fraction(x)


def number_text(value):
    """Persist a delivered binary float as its exact decimal value."""
    return str(Decimal.from_float(float(value))) if isinstance(value,(float,np.floating)) else str(value)


def packed_fraction(x):
    x = frac(x)
    return {"numerator":x.numerator,"denominator":x.denominator}


def ceil_log2(x):
    """Exact ceil(log2(x)) for a positive rational, including exact powers."""
    x = frac(x)
    if x <= 0:
        raise ValueError("log2 domain")
    n = x.numerator.bit_length() - x.denominator.bit_length()
    if n >= 0:
        if x.numerator > x.denominator << n:
            n += 1
    elif (x.numerator << -n) > x.denominator:
        n += 1
    return n


def log_fraction(x):
    set_precision(424)
    return decimal(mp.iv.ln(interval(frac(x))), 120)




def norm2_fraction(vector):
    return sum((frac(v) ** 2 for v in vector), Fraction(0))


def legendre_polynomials(c,gamma,ell):
    c,gamma=map(interval,(c,gamma))
    beta = [interval(1),-c]
    for n in range(1,2*ell+1):
        beta.append(((2*n+1)*(-c)*beta[n]-n*beta[n-1])/(n+1))
    z = gamma*gamma
    P = sum((beta[2*j+1]*z**j for j in range(ell+1)),interval(0))
    Q = sum((beta[2*j]*z**j for j in range(ell+1)),interval(0))
    if endpoints(Q)[0] <= 0:
        raise PolicyNumericalError("Legendre denominator not certified positive")
    return P,Q


def corrected_quotient(D, a, c, gamma, ell):
    """Interval full Legendre quotient; retains every small nonzero overlap."""
    D,a,c,gamma = map(interval,(D,a,c,gamma))
    P,Q=legendre_polynomials(c,gamma,ell)
    return (D-a*P)/Q


class _Policy:
    def __init__(self,public,algorithm,rng,state=None):
        self.public = copy.deepcopy(public)
        self.algorithm = copy.deepcopy(algorithm)
        self.rng = rng
        self.d = int(public["d"])
        self.T = int(public["T"])
        self.delta = (frac(algorithm["global_delta"])
                      if algorithm.get("global_delta") is not None else Fraction(1,self.T*self.T))
        self.max_bits = int(algorithm.get("precision_bits_max",424))
        self.state = copy.deepcopy(state) if state is not None else {
            "operation_index":0,"pending_command":None,"diagnostics":{},"version":1}

    def _op(self):
        self.state["operation_index"] += 1
        m = self.state["operation_index"]
        return self.delta/(2*m*m)

    def _signs(self,indices):
        z = np.zeros(self.d,dtype=int)
        z[indices] = self.rng.integers(0,2,len(indices))*2-1
        return z.tolist()

    def _emit(self,action,epsilon,alpha,phase,context,construction=None):
        if callable(epsilon):
            epsilon, cert = representative(epsilon,"1e-100",self.max_bits)
        elif isinstance(epsilon,str):
            cert = {"input_exact_represented":True}
        else:
            set_precision(424)
            source=interval(epsilon)
            epsilon = decimal(source,120)
            cert = {"precision_bits":424,
                    "error_upper":bound_text(endpoints(abs(source-interval(epsilon)))[1]),
                    "certificate":"outward_interval_request_accuracy_representation"}
        command = {"kind":"estimate","action":list(action),"epsilon":epsilon,
                   "log_alpha":log_fraction(alpha),
                   "alpha_fraction":[alpha.numerator,alpha.denominator],
                   "phase":phase,"operation_index":self.state["operation_index"],
                   "arithmetic":cert}
        if construction is not None:
            command["action_arithmetic"] = construction
        self.state["pending_command"] = command
        self.state["pending_context"] = context
        return copy.deepcopy(command)

    def _commit(self,action,reason=None):
        self.state["stage"] = "committed"
        self.state["committed_action"] = list(action)
        if reason:
            self.state["diagnostics"]["fallback_reason"] = reason
        return {"kind":"commit","action":list(action),"phase":"commit"}

    def next(self,feedback=None):
        set_resource_check(getattr(self,"resources",{}).get("check"))
        pending = self.state.get("pending_command")
        if pending is not None:
            if feedback is None or not feedback.get("completed",False):
                return copy.deepcopy(pending)
            self._accept(feedback["value"], self.state["pending_context"])
            self.state["pending_command"] = None
            self.state.pop("pending_context",None)
        elif feedback is not None:
            raise ValueError("feedback without a frozen policy request")
        return self._advance()

    def load_state(self,state):
        self.state = copy.deepcopy(state)

    def accept_final_feedback(self,feedback):
        """Consume a delivered endpoint without drawing/solving the next action.

        The runner calls this only after all T queries have been charged.  It
        finishes the pending atomic observation update and preserves unfinished
        queues/phases, rather than evaluating a future no-budget request.
        """
        set_resource_check(getattr(self,"resources",{}).get("check"))
        if self.state.get("pending_command") is None:
            if feedback is not None:
                raise ValueError("endpoint feedback without a frozen request")
            return
        if feedback is None or not feedback.get("completed",False):
            raise ValueError("endpoint feedback must be complete")
        self._accept(feedback["value"],self.state["pending_context"])
        self.state["pending_command"]=None
        self.state.pop("pending_context",None)

    def _spb_init(self,indices,e):
        self.state["spb"] = {"queue":[sorted(indices)] if indices else [],
            "estimate":["0"]*self.d,"resolution":packed_fraction(e),"pool":None}

    def _spb_advance(self,phase):
        b = self.state["spb"]
        e = frac(b["resolution"])
        while True:
            check_resource()
            if b["pool"] is None:
                if not b["queue"]:
                    return None
                P = b["queue"].pop(0)
                alpha = self._op()
                R = ceil_log2(2/alpha) if len(P)>1 else 1
                b.update(pool=P,repetition=0,R=R,alpha=packed_fraction(alpha),hit=False)
            P = b["pool"]; alpha = frac(b["alpha"])
            if len(P)==1:
                action = [0.0]*self.d; action[P[0]]=1.0
                return self._emit(action,e/4,alpha,phase,"spb_single")
            if b["repetition"] == b["R"]:
                if b["hit"]:
                    half=len(P)//2
                    b["queue"].extend([P[:half],P[half:]])
                b["pool"]=None
                continue
            signs=self._signs(P)
            if self.public["geometry"]=="cube":
                action=list(map(float,signs)); cert=None
                epsilon=e/4
            else:
                action,cert=sphere_action(lambda:[interval(z) for z in signs],
                    tolerance=str(float(e)/(128*float(self.public["reward_bound"])+1)),max_bits=self.max_bits)
                epsilon=lambda:interval(e)/(4*mp.iv.sqrt(len(P)))
            return self._emit(action,epsilon,alpha/(2*b["R"]),phase,"spb_pool",cert)

    def _spb_accept(self,value,context):
        b=self.state["spb"]; P=b["pool"]; e=frac(b["resolution"])
        if context=="spb_single":
            if decide(lambda:abs(interval(value))-interval(e)/2,max_bits=self.max_bits):
                b["estimate"][P[0]]=number_text(value)
            b["pool"]=None
        else:
            rho=(lambda:interval(1)) if self.public["geometry"]=="cube" else (lambda:1/mp.iv.sqrt(len(P)))
            hit=decide(lambda:abs(interval(value))-rho()*interval(e)/2,max_bits=self.max_bits)
            b["hit"]=bool(b["hit"] or hit)
            b["repetition"]+=1


class SignedPoolBisection(_Policy):
    """Standalone callable subroutine with a complete fresh output vector."""
    def __init__(self,public,algorithm,rng,state=None):
        super().__init__(public,algorithm,rng,state)
        if state is None:
            self._spb_init(algorithm.get("indices",list(range(self.d))),frac(algorithm["resolution"]))

    def _advance(self):
        command=self._spb_advance("full_bisection_initialization")
        if command is not None:
            return command
        self.state["output"]=self.state["spb"]["estimate"][:]
        return {"kind":"done","estimate":self.state["output"]}

    def _accept(self,value,context):
        self._spb_accept(value,context)


class PB(_Policy):

    def __init__(self, public, algorithm, rng, state=None):
        super().__init__(public, algorithm, rng, state)
        if public['geometry'] != 'cube':
            raise ValueError('PB requires cube geometry')
        if state is None:
            self.state.update(stage='phase', k=0, support=[], incumbent=[0.0] * self.d, queue=[], pool=None)

    def _advance(self):
        s = self.state
        while True:
            check_resource()
            if s['stage'] == 'committed':
                return {'kind': 'commit', 'action': s['committed_action'], 'phase': 'commit'}
            if s['stage'] == 'phase':
                unknown = [i for i in range(self.d) if i not in s['support']]
                if not unknown:
                    return self._commit(s['incumbent'])
                s['queue'] = [unknown]
                s['stage'] = 'queue'
            if s['pool'] is None:
                if not s['queue']:
                    s['k'] += 1
                    s['stage'] = 'phase'
                    continue
                P = s['queue'].pop(0)
                alpha = self._op()
                s.update(pool=P, R=ceil_log2(2 / alpha) if len(P) > 1 else 1, alpha=packed_fraction(alpha), repetition=0, side=0, hit=False)
            P = s['pool']
            if s['repetition'] == s['R']:
                if len(P) > 1 and s['hit']:
                    h = len(P) // 2
                    s['queue'].extend([P[:h], P[h:]])
                s['pool'] = None
                continue
            if s['side'] == 0:
                s['direction'] = self._signs(P) if len(P) > 1 else [int(i == P[0]) for i in range(self.d)]
            sign = 1 if s['side'] == 0 else -1
            action = [s['incumbent'][i] + sign * s['direction'][i] for i in range(self.d)]
            alpha = frac(s['alpha']) / (4 * s['R'] if len(P) > 1 else 2)
            tau = frac(self.public['sigma_bound']) / 2 ** s['k']
            return self._emit(action, tau / 8, alpha, 'detection', 'pb_pair')

    def _accept(self, value, context):
        s = self.state
        if s['side'] == 0:
            s['plus'] = number_text(value)
            s['side'] = 1
            return
        D = (frac(s['plus']) - frac(value)) / 2
        tau = frac(self.public['sigma_bound']) / 2 ** s['k']
        if len(s['pool']) == 1:
            if abs(D) > 3 * tau / 4:
                i = s['pool'][0]
                s['support'].append(i)
                s['support'].sort()
                s['incumbent'][i] = 1.0 if D > 0 else -1.0
        else:
            s['hit'] = bool(s['hit'] or abs(D) > tau / 2)
        s['repetition'] += 1
        s['side'] = 0


class PDR(_Policy):

    def __init__(self, public, algorithm, rng, state=None):
        super().__init__(public, algorithm, rng, state)
        if public['geometry'] != 'ball':
            raise ValueError('PDR requires ball geometry')
        self.sparsity = int(public['sparsity_bound'])
        if state is None:
            self.state.update(stage='scale_start', e=packed_fraction(frac(public['sigma_bound']) * self.d * self.T), scale_side=0, scale_hit=False, extra_remaining=None, initialization_complete=False, support=[], estimate=['0'] * self.d, incumbent=None, k=0)

    def _e(self):
        return frac(self.state['e'])

    def _rho(self):
        return Fraction(1, 11 * 2 ** self.state['k'])

    def _gamma(self):
        return self._rho() / 8

    def _tau(self):
        return mp.iv.sqrt(interval(frac(self.state['Bhat2']))) * interval(self._rho()) / (16 * mp.iv.sqrt(2 * self.sparsity))

    def _x(self):
        v = [interval(x) for x in self.state['estimate']]
        norm = mp.iv.sqrt(sum((x * x for x in v), interval(0)))
        return [x / norm for x in v]

    def _ell(self):
        return ceil_log2(self.sparsity * self.d) + 4

    def _publish_initial(self):
        s = self.state
        v = s['spb']['estimate'][:]
        s['estimate'] = v
        s['initialization_complete'] = True
        s['diagnostics']['initialization_complete'] = True
        if norm2_fraction(v) == 0:
            return self._commit(s['incumbent'] or [1.0] + [0.0] * (self.d - 1), 'zero_parameter_estimate')
        s['Bhat2'] = packed_fraction(norm2_fraction(v))
        s['support'] = [i for i, x in enumerate(v) if frac(x) != 0]
        s['incumbent'], cert = sphere_action(lambda: [interval(x) for x in v], max_bits=self.max_bits)
        s['diagnostics']['initial_direction_arithmetic'] = cert
        s['stage'] = 'phase_start'
        return None

    def _pair_direction(self):
        s = self.state
        if s['stage'] == 'refine_pair':
            return [interval(int(i == s['refine_index'])) for i in range(self.d)]
        P = s['pool']
        return [interval(z) / mp.iv.sqrt(len(P)) for z in s['direction']]

    def _pair_action(self, sign):
        gamma = self._gamma()

        def vector():
            u = self._pair_direction()
            return [a + sign * interval(gamma) * b for a, b in zip(self._x(), u)]
        r = len(self.state['pool']) if self.state['stage'] == 'detect_pair' else 1
        set_precision(212)
        tolerance = midpoint(self._tau()) * (mp.mpf(gamma.numerator) / gamma.denominator) / (256 * mp.sqrt(r) * mp.mpf(str(self.public['reward_bound'])))
        return sphere_action(vector, str(tolerance), self.max_bits)

    def _pair_value(self):
        s = self.state
        gamma = self._gamma()
        D = (interval(s['plus']) - interval(s['minus'])) / (2 * interval(gamma))
        c = interval(0) if s['stage'] == 'detect_pair' else self._x()[s['refine_index']]
        a = interval(0) if s['stage'] == 'detect_pair' else interval(s['incumbent_mean'])
        return corrected_quotient(D, a, c, interval(gamma), self._ell())

    def _certify_pair_arithmetic(self, saved_rounding_error='0'):
        """Certify the *combined* scalar construction/rounding allocation.

        Source means are Rmax-Lipschitz on the ball.  The interval bound includes
        both represented actions, accuracy serialization, the incumbent action,
        and (for retained refinement coefficients) scalar serialization.
        """
        s = self.state
        set_precision(212)
        r = len(s['pool']) if s['stage'] == 'detect_pair' else 1
        gamma = interval(self._gamma())
        R = interval(frac(self.public['reward_bound']))
        side_errors = []
        for key in ('plus_arithmetic', 'minus_arithmetic'):
            cert = s[key]
            side_errors.append(R * interval(cert['action_error']) + interval(cert['epsilon_error']))
        error = (side_errors[0] + side_errors[1]) / (2 * gamma)
        c = interval(0) if s['stage'] == 'detect_pair' else self._x()[s['refine_index']]
        inc_error = interval(0) if s['stage'] == 'detect_pair' else interval(s['incumbent_arithmetic_error'])
        P, Q = legendre_polynomials(c, gamma, self._ell())
        error = (error + abs(P) * inc_error) / Q
        error += interval(saved_rounding_error)
        allowance = self._tau() / (32 * mp.iv.sqrt(r))
        if endpoints(error)[1] > endpoints(allowance)[0]:
            raise PolicyNumericalError('combined PDR scalar arithmetic exceeds tau/(32 sqrt(r))')
        cert = {'deterministic_scalar_error_upper': bound_text(endpoints(error)[1]), 'allocation_lower': bound_text(endpoints(allowance)[0], False), 'certificate': 'interval_Lipschitz_actions_accuracy_representation_and_Legendre_quotient', 'pool_size': r, 'precision_bits': 212}
        s['diagnostics']['last_pair_arithmetic_certificate'] = cert
        return cert

    def _advance(self):
        s = self.state
        while True:
            check_resource()
            stage = s['stage']
            if stage == 'committed':
                return {'kind': 'commit', 'action': s['committed_action'], 'phase': 'commit'}
            if stage == 'scale_start':
                alpha = self._op()
                s['alpha'] = packed_fraction(alpha)
                s.update(stage='scale', scale_side=0, scale_hit=False)
            if s['stage'] == 'scale':
                if s['scale_side'] == 2:
                    if s['scale_hit']:
                        self._spb_init(list(range(self.d)), self._e())
                        s['stage'] = 'bisection'
                        continue
                    s['e'] = packed_fraction(self._e() / 2)
                    s['stage'] = 'scale_start'
                    continue
                signs = self._signs(list(range(self.d)))
                set_precision(212)
                tolerance = interval(self._e()) / (512 * mp.iv.sqrt(self.d) * interval(frac(self.public['reward_bound'])))
                action, cert = sphere_action(lambda: [interval(x) for x in signs], str(endpoints(tolerance)[0]), max_bits=self.max_bits)
                return self._emit(action, lambda: interval(self._e()) / (4 * mp.iv.sqrt(self.d)), frac(s['alpha']) / 4, 'scale_descent', 'pdr_scale', cert)
            if s['stage'] == 'bisection':
                command = self._spb_advance('full_bisection_initialization')
                if command is not None:
                    return command
                if s['extra_remaining'] is None:
                    trigger = norm2_fraction(s['spb']['estimate']) >= 288 * self.sparsity * self._e() ** 2
                    if trigger:
                        s['extra_remaining'] = 2
                else:
                    s['extra_remaining'] -= 1
                    if s['extra_remaining'] == 0:
                        command = self._publish_initial()
                        if command is not None:
                            return command
                        continue
                s['e'] = packed_fraction(self._e() / 2)
                self._spb_init(list(range(self.d)), self._e())
                continue
            if s['stage'] == 'phase_start':
                unknown = [i for i in range(self.d) if i not in s['support']]
                s['queue'] = [unknown] if unknown else []
                s.update(stage='detect', pool=None, pending_support=s['support'][:], pending_vector=['0'] * self.d)
                s['diagnostics']['published_phase'] = s['k']
            if s['stage'] == 'detect':
                if s['pool'] is None:
                    if not s['queue']:
                        s['pending_support'].sort()
                        alpha = self._op()
                        s['stage'] = 'incumbent'
                        set_precision(212)
                        tol = midpoint(self._tau()) / (128 * mp.mpf(str(self.public['reward_bound'])))
                        action, cert = sphere_action(lambda: self._x(), str(tol), self.max_bits)
                        return self._emit(action, lambda: self._tau() / 2, alpha, 'incumbent_estimation', 'pdr_incumbent', cert)
                    P = s['queue'].pop(0)
                    alpha = self._op()
                    s.update(pool=P, alpha=packed_fraction(alpha), R=ceil_log2(2 / alpha) if len(P) > 1 else 1, repetition=0, side=0, hit=False, stage='detect_pair')
            if s['stage'] == 'detect_pair':
                P = s['pool']
                if s['repetition'] == s['R']:
                    if len(P) > 1 and s['hit']:
                        h = len(P) // 2
                        s['queue'].extend([P[:h], P[h:]])
                    s['pool'] = None
                    s['stage'] = 'detect'
                    continue
                if s['side'] == 0:
                    s['direction'] = self._signs(P) if len(P) > 1 else [int(i == P[0]) for i in range(self.d)]
                action, cert = self._pair_action(1 if s['side'] == 0 else -1)
                alpha = frac(s['alpha']) / (4 * s['R'] if len(P) > 1 else 2)

                def eps():
                    eta = self._tau() / (10 * mp.iv.sqrt(len(P))) if len(P) > 1 else self._tau() / 5
                    return interval(self._gamma()) * eta
                return self._emit(action, eps, alpha, 'detection', 'pdr_pair', cert)
            if s['stage'] == 'refine_start':
                if s['refine_position'] == len(s['pending_support']):
                    v = s['pending_vector'][:]
                    if norm2_fraction(v) == 0:
                        return self._commit(s['incumbent'], 'zero_parameter_estimate')
                    s['estimate'] = v
                    s['support'] = s['pending_support'][:]
                    s['incumbent'], cert = sphere_action(lambda: [interval(x) for x in v], max_bits=self.max_bits)
                    s['diagnostics']['published_direction_arithmetic'] = cert
                    s['k'] += 1
                    s['stage'] = 'phase_start'
                    continue
                alpha = self._op()
                s.update(stage='refine_pair', refine_index=s['pending_support'][s['refine_position']], side=0, alpha=packed_fraction(alpha))
            if s['stage'] == 'refine_pair':
                action, cert = self._pair_action(1 if s['side'] == 0 else -1)

                def eps():
                    eta = self._tau() / 5
                    return interval(self._gamma()) * eta
                return self._emit(action, eps, frac(s['alpha']) / 2, 'refinement', 'pdr_pair', cert)
            if s['stage'] == 'incumbent':
                raise ValueError('incumbent request unexpectedly absent')

    def _accept(self, value, context):
        s = self.state
        if context.startswith('spb_'):
            self._spb_accept(value, context)
            return
        if context == 'pdr_scale':
            hit = decide(lambda: abs(interval(value)) - 3 * interval(self._e()) / (4 * mp.iv.sqrt(self.d)), max_bits=self.max_bits)
            s['scale_hit'] = bool(s['scale_hit'] or hit)
            s['scale_side'] += 1
            return
        if context == 'pdr_incumbent':
            cmd = s['pending_command']
            set_precision(212)
            err = interval(frac(self.public['reward_bound'])) * interval(cmd.get('action_arithmetic', {}).get('l2_rounding_error_upper', '0')) + interval(cmd.get('arithmetic', {}).get('error_upper', '0'))
            s['incumbent_arithmetic_error'] = bound_text(endpoints(err)[1])
            s['incumbent_mean'] = number_text(value)
            s['refine_position'] = 0
            s['stage'] = 'refine_start'
            return
        cmd = s['pending_command']
        cert = {'action_error': cmd.get('action_arithmetic', {}).get('l2_rounding_error_upper', '0'), 'epsilon_error': cmd.get('arithmetic', {}).get('error_upper', '0')}
        if s['side'] == 0:
            s['plus_arithmetic'] = cert
            s['plus'] = number_text(value)
            s['side'] = 1
            return
        s['minus_arithmetic'] = cert
        s['minus'] = number_text(value)
        if s['stage'] == 'detect_pair':
            self._certify_pair_arithmetic()
            P = s['pool']
            threshold = (lambda: 3 * self._tau() / 4) if len(P) == 1 else lambda: self._tau() / (2 * mp.iv.sqrt(len(P)))
            hit = decide(lambda: abs(self._pair_value()) - threshold(), 'ge' if len(P) == 1 else 'gt', self.max_bits)
            if len(P) == 1 and hit and (P[0] not in s['pending_support']):
                s['pending_support'].append(P[0])
            s['hit'] = bool(s['hit'] or hit)
            s['repetition'] += 1
            s['side'] = 0
        else:
            set_precision(212)
            tol = str(midpoint(self._tau()) / 128)
            value, cert = representative(self._pair_value, tol, self.max_bits)
            self._certify_pair_arithmetic(cert['error_upper'])
            s['pending_vector'][s['refine_index']] = value
            s['diagnostics']['last_correction_certificate'] = cert
            s['refine_position'] += 1
            s['stage'] = 'refine_start'




def make_policy(public,algorithm,rng,state=None):
    algo=(algorithm.get("algo_id") or "").lower()
    if algo in ("pb","phasedbisection"):return PB(public,algorithm,rng,state)
    if algo in ("pdr","phaseddirectionrefinement"):return PDR(public,algorithm,rng,state)
    if algo in ("signedpoolbisection","signed-pool-bisection"):
        return SignedPoolBisection(public,algorithm,rng,state)
    raise ValueError(f"unknown quantum policy {algo!r}")
