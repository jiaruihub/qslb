"""Private reward source and evaluation; never handed to a policy."""
from decimal import Decimal, localcontext
from fractions import Fraction
import math
import numpy as np
from .config import digest
from .numerical import rational

def fraction(v):
    return Fraction.from_float(float(v)) if isinstance(v,(float,np.floating)) else Fraction(v)

class Environment:
    def __init__(self, spec, public, rng, theta=None):
        self.geometry=spec['geometry']; self.H=Fraction(spec['reward_half_range'])
        if theta is None:
            d,s=spec['d'],spec['s0']; theta=np.zeros(d)
            # A zero norm still draws its direction and signs; s0 declared positive for direction families.
            if s:
                support=rng.choice(d,s,replace=False); signs=rng.choice([-1,1],s)
                shape=spec['amplitude_shape']; q=float(spec['dynamic_range_q'])
                if shape=='equal': w=np.ones(s)
                elif shape=='log-uniform': w=2.**(-rng.uniform(0,4,s))
                elif shape=='fixed-dynamic-range': w=2.**(-q*np.arange(s)/max(1,s-1))
                else: raise ValueError('unknown amplitude shape')
                w=rng.permutation(w); w=w/(np.sum(w) if self.geometry=='cube' else np.linalg.norm(w))
                theta[support]=signs*w*float(spec['norm'])
            # Round inward to the declared public family bound, with exact represented checks.
            R=Fraction(spec['norm'])
            while (sum(abs(fraction(v)) for v in theta)>R if self.geometry=='cube' else sum(fraction(v)**2 for v in theta)>R*R):
                theta=np.nextafter(theta,np.zeros_like(theta))
        self.theta=np.asarray(theta,dtype=float)
        self._theta=tuple(fraction(v) for v in self.theta)
        self._b1=sum(abs(v) for v in self._theta)
        self._b2sq=sum(v*v for v in self._theta)
        self.instance_id=digest(self.theta.tolist())

    def check_action(self,x):
        if len(x)!=len(self._theta): raise ValueError('invalid action dimension')
        try:
            f=tuple(rational(v) for v in x)
        except (ValueError,TypeError,OverflowError,ZeroDivisionError) as exc:
            raise ValueError('invalid/nonfinite represented action') from exc
        if self.geometry=='cube': valid=all(abs(v)<=1 for v in f)
        else: valid=sum(v*v for v in f)<=1
        if not valid: raise ValueError('action outside represented full action space')
        return f

    def probability(self,x):
        f=self.check_action(x); mu=sum(t*a for t,a in zip(self._theta,f))
        p=(mu+self.H)/(2*self.H)
        if not 0<=p<=1: raise ValueError('source probability invalid')
        return p

    def gap(self,x):
        f=self.check_action(x)
        with localcontext() as ctx:
            ctx.prec=80
            dec=lambda v: Decimal(v.numerator)/Decimal(v.denominator)
            if self.geometry=='cube':
                return sum((dec(abs(t)*(1-(1 if t>0 else -1)*a)) for t,a in zip(self._theta,f) if t),Decimal(0))
            if not self._b2sq: return Decimal(0)
            B=dec(self._b2sq).sqrt(); normsq=sum(v*v for v in f)
            distance=sum((dec(a)-dec(t)/B)**2 for t,a in zip(self._theta,f))
            return B*(distance+dec(1-normsq))/2

    def histogram(self,n,rows,rng,resources=None,state=None,action_rng=None):
        from .classical import draw_histogram
        probs=[self.probability(x) for x in rows]
        return draw_histogram(n,np.asarray(rows),probs,rng,resources=resources,state=state,action_rng=action_rng)

    def histogram_gap(self,hist,rows):
        with localcontext() as ctx:
            ctx.prec=80; regret=Decimal(0)
            for k,j,x in zip(hist['K'],hist['J'],rows):
                # J is a signed sum, not a count of positive actions.
                positive=(int(k)+int(j))//2;negative=(int(k)-int(j))//2
                regret+=positive*self.gap(x)+negative*self.gap([-v for v in x])
            return regret

    def evaluation(self):
        return {'instance_id':self.instance_id,'theta':self.theta.tolist(),
                'true_support':np.flatnonzero(self.theta).tolist(),'true_s0':int(np.count_nonzero(self.theta)),
                'true_l1':float(np.sum(abs(self.theta))),'true_l2':float(np.linalg.norm(self.theta))}
