"""Control-flow fixtures are synthetic observations, never experimental results."""
import copy
import json
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest

from banditbench.optim import decide, endpoints, exact_norm2, interval, set_precision, sphere_action, PolicyNumericalError
from banditbench.policies import PB, PDR, SignedPoolBisection, ceil_log2, corrected_quotient, make_policy, packed_fraction


def public(d=4,geometry="ball",T=1000000):
    return dict(d=d,geometry=geometry,T=T,sigma_bound="2",reward_bound="1",
                reward_value_bound="2",sparsity_bound=min(4,d),l2_bound="1",l1_bound="1")


def observed(command,theta):
    return {"completed":True,"value":str(float(np.dot(command["action"],theta)))}


def test_integer_ceiling_boundaries():
    for k in range(-20,21):
        x=Fraction(2**k) if k>=0 else Fraction(1,2**-k)
        assert ceil_log2(x)==k
        assert ceil_log2(x*Fraction(1001,1000))==k+1


def test_binary_feedback_is_saved_without_decimal_reinterpretation():
    from banditbench.policies import number_text,frac
    assert frac(number_text(0.1))==Fraction.from_float(0.1)
    assert frac(number_text(-0.3))==Fraction.from_float(-0.3)


@pytest.mark.parametrize("d",[4,8,16])
def test_pb_full_certification_commit_and_feasibility(d):
    p=PB(public(d,"cube"),{"algo_id":"pb","variant":"pb"},np.random.default_rng(8))
    theta=np.array([(-1)**i/d for i in range(d)])
    command=p.next()
    # Pooled search repeats full random-sign tests before splitting a pool.
    for _ in range(20000):
        if command["kind"]=="commit":break
        assert max(abs(x) for x in command["action"])<=1
        command=p.next(observed(command,theta))
    assert command["kind"]=="commit"
    assert p.state["support"]==list(range(d))
    assert command["action"]==np.sign(theta).tolist()


def test_pb_pair_atomicity_and_zero_support_continues():
    p=PB(public(4,"cube"),{"algo_id":"pb","variant":"pb"},np.random.default_rng(8))
    first=p.next();before=copy.deepcopy(p.state)
    assert p.next({"completed":False})==first
    assert p.state==before
    second=p.next({"completed":True,"value":"100"})
    assert p.state["support"]==[]
    assert second["action"]==[-x for x in first["action"]]
    # A zero instance never certifies all coordinates or commits from truth.
    p=PB(public(4,"cube"),{"algo_id":"pb"},np.random.default_rng(8))
    command=p.next()
    for _ in range(300):
        assert command["kind"]=="estimate"
        command=p.next({"completed":True,"value":"0"})
    assert p.state["support"]==[]


def test_spb_fresh_output_fifo_and_no_early_repetition_stop():
    p=SignedPoolBisection(public(),{"algo_id":"signed-pool-bisection","resolution":"0.1"},np.random.default_rng(2))
    first=p.next();R=p.state["spb"]["R"]
    command=first
    for j in range(R):
        assert p.state["spb"]["pool"]==[0,1,2,3]
        command=p.next({"completed":True,"value":"1"})
    assert p.state["spb"]["pool"]==[0,1]
    # The right child stays queued while the left child is tested.
    assert p.state["spb"]["queue"]==[[2,3]]


@pytest.mark.parametrize("c",["0","1e-30","-1e-30","0.3","1","-1"])
def test_full_correction_tangent_and_quotient(c):
    set_precision(212)
    a=interval("0.7");D=interval("0.15");ci=interval(c);g=interval("0.01")
    quotient=corrected_quotient(D,a,ci,g,9)
    tangent=quotient-ci*a
    difference=quotient-(tangent+ci*a)
    lo,hi=endpoints(difference)
    assert lo<=0<=hi
    assert max(abs(lo),abs(hi))<mp.mpf("1e-50")


@pytest.mark.parametrize("c",["0","1e-30","-1e-30","0.3","1","-1"])
def test_noiseless_normalized_probes_obey_finite_order_tail(c):
    """Independent closed-form normalized rewards test the recurrence signs."""
    set_precision(424)
    ci=interval(c);g=interval("0.01");a=interval("0.7")
    b=ci*a+mp.iv.sqrt(1-ci*ci)*interval("0.3")
    plus=(a+g*b)/mp.iv.sqrt(1+2*g*ci+g*g)
    minus=(a-g*b)/mp.iv.sqrt(1-2*g*ci+g*g)
    D=(plus-minus)/(2*g)
    actual=corrected_quotient(D,a,ci,g,4)
    error=abs(actual-b)
    B=mp.iv.sqrt(interval("0.7")**2+interval("0.3")**2)
    tail=3*B*g**10
    assert endpoints(error)[1]<=endpoints(tail)[0]


def test_pdr_complete_initialization_two_extra_rounds_then_atomic_phase():
    spec=public();spec["sparsity_bound"]=1
    p=PDR(spec,{"algo_id":"pdr"},np.random.default_rng(11))
    theta=np.array([1.,0,0,0]);command=p.next();resolutions=[]
    previous=None
    for _ in range(10000):
        if p.state["stage"]=="bisection":
            e=p.state["e"]
            if e!=previous:resolutions.append(Fraction(e["numerator"],e["denominator"]));previous=copy.deepcopy(e)
        if p.state["initialization_complete"]:break
        assert exact_norm2(command["action"])<=1
        command=p.next(observed(command,theta))
    assert p.state["initialization_complete"]
    assert p.state["extra_remaining"]==0
    assert resolutions[-1]*2==resolutions[-2]
    assert resolutions[-2]*2==resolutions[-3]
    Bhat=copy.deepcopy(p.state["Bhat2"])
    frozen=copy.deepcopy(p.state["estimate"])
    phase=p.state["k"]
    for _ in range(10000):
        assert exact_norm2(command["action"])<=1
        if p.state["k"]!=phase:break
        assert p.state["estimate"]==frozen
        command=p.next(observed(command,theta))
    assert p.state["k"]==phase+1
    assert p.state["Bhat2"]==Bhat


@pytest.mark.parametrize("d",[4,8,16])
def test_pdr_initialization_at_fixture_dimensions(d):
    p=PDR(public(d),{"algo_id":"pdr","variant":"pdr"},np.random.default_rng(1))
    command=p.next()
    assert command["phase"]=="scale_descent"
    assert p.state["e"]==packed_fraction(2*d*1000000)
    assert exact_norm2(command["action"])<=1
    assert p.state["extra_remaining"] is None












@pytest.mark.parametrize("d", [32, 64, 128, 256, 512, 1024])
def test_sphere_action_feasibility_at_pilot_dimensions(d):
    signs = [1 if i % 3 else -1 for i in range(d)]
    action, cert = sphere_action(lambda: signs, "1e-14", max_bits=848)
    norm = sum((Fraction.from_float(x)**2 for x in action), Fraction(0))
    assert 0 < norm <= 1
    assert all(x*s > 0 for x, s in zip(action, signs))
    assert Fraction(cert["l2_rounding_error_upper"]) <= Fraction("1e-14")
    if d in (128, 512):
        assert cert["inward_repairs"] > 16


def test_binary_sphere_does_not_relax_an_unattainable_error_allocation():
    with pytest.raises(PolicyNumericalError, match="construction-error allocation"):
        sphere_action(lambda: [1]*128, "1e-25", max_bits=848)


@pytest.mark.parametrize("d", [128, 512])
def test_pdr_first_scale_action_no_longer_fails_before_request(d):
    p = PDR(public(d, T=10**8), {"algo_id":"pdr", "precision_bits_max":848},
            np.random.default_rng(1))
    command = p.next()
    assert command["phase"] == "scale_descent"
    assert exact_norm2(command["action"]) <= 1
    assert not p.state["initialization_complete"]


