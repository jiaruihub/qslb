"""Acceptance of original classical formulas and exact data compression."""
import copy
import json
import math
from fractions import Fraction

import mpmath
import numpy as np
import pytest
from scipy.optimize import minimize

from Experiments.banditbench.classical import (
    ClassicalPolicy, _contexts, _coordinate_values, _ends, _psi_iv,
    design, draw_histogram, estc_parameters, greedy, lasso, merge_histograms,
    popart, psi_float, sufficient_statistics, validate_histogram, warm_parameters,
)
from Experiments.banditbench.numerical import NumericUnresolved, ResourceLimit


def public(geometry="ball", d=4, T=10_000_000):
    return dict(geometry=geometry, d=d, T=T, sparsity_bound=1,
                sigma_bound="2", reward_bound="1", reward_value_bound="2")


@pytest.mark.parametrize("geometry", ["ball", "cube"])
@pytest.mark.parametrize("d", [4, 5, 8, 16])
def test_design_population(geometry, d):
    rows = design(d, geometry)
    expected = np.eye(d) / (d if geometry == "ball" else 1)
    np.testing.assert_array_equal(rows.T @ rows / len(rows), expected)
    if geometry == "ball":
        np.testing.assert_array_equal(np.linalg.norm(rows, axis=1), np.ones(d))
    else:
        assert np.all(np.abs(rows) == 1)


def test_plan_counts_original_formulas_and_small_budget():
    p = public()
    ep = estc_parameters(p)
    expected = math.ceil(p["T"] ** (2/3) *
        (2 * 2**2 * math.log(8) * 4**2) ** (1/3))
    assert ep["n1_rule"] == expected
    wp = warm_parameters(p)
    L = math.log(4*4*p["T"]**2)
    expected0 = math.ceil(4*(4*4*p["T"]**2*L)**(1/3))
    assert wp["n0"] == expected0
    assert wp["nA"] + wp["nB"] == wp["n0"]
    assert wp["nA"] == wp["n0"]//2
    assert wp["theory_applicability"]["covered"]
    small = estc_parameters(public(T=10))
    assert small["n1"] == 10
    assert not small["theory_applicability"]["untruncated"]
    assert warm_parameters(public(T=10))["n0"] > 10


def raw_block(rows, n, theta, H, rng):
    ix = rng.integers(len(rows), size=n)
    signs = 2*rng.integers(2, size=n)-1
    x = signs[:, None] * rows[ix]
    y = H * (2*(rng.random(n) < (x@theta+H)/(2*H))-1)
    transformed = signs*y
    k = np.bincount(ix, minlength=len(rows))
    j = np.bincount(ix, weights=signs, minlength=len(rows)).astype(int)
    dd = np.bincount(ix, weights=(transformed > 0), minlength=len(rows)).astype(int)
    return x, y, dict(n=n, K=k.tolist(), J=j.tolist(), D=dd.tolist())


@pytest.mark.parametrize("geometry", ["ball", "cube"])
def test_histogram_exact_sufficient_stats_and_nonlinear_function(geometry):
    rng = np.random.default_rng(45)
    rows = design(4, geometry)
    theta = np.array([.3, -.15, 0, 0])
    H = 2
    x, y, hist = raw_block(rows, 157, theta, H, rng)
    gram, rhs = sufficient_statistics(hist, rows, H)
    np.testing.assert_array_equal(gram, x.T@x)
    np.testing.assert_array_equal(rhs, x.T@y)
    assert not np.array_equal(gram, len(x)*np.eye(4)/(4 if geometry == "ball" else 1))
    pilot = np.array([.1, -.2, .01, -.03])
    invq = 4 if geometry == "ball" else 1
    z = pilot + invq*x*(y-x@pilot)[:, None]
    iv, mp = _contexts(212)
    for i in range(4):
        vals, weights = _coordinate_values(iv, hist, rows, "2", list(pilot), geometry, i)
        for u in (-.5, 0, .2):
            alpha = .17
            fraw = np.sum(psi_float(alpha*(z[:, i]-u)))
            fcert = sum((k*_psi_iv(iv, iv.mpf(alpha)*(v-iv.mpf(u)))
                         for k, v in zip(weights, vals)), iv.mpf(0))
            lo, hi = _ends(fcert, mp)
            assert abs(fraw-float((lo+hi)/2)) < 2e-13


def test_joint_distribution_histogram_compression():
    # Compare the joint law rather than independently comparing marginal means:
    # counts, action-sign sums and transformed reward sums determine regret.
    theta = np.array([.35, -.2, 0, 0])
    rows = design(4, "ball")
    probs = (rows@theta+2)/4
    raw_rng, compressed_rng = np.random.default_rng(70), np.random.default_rng(80)
    samples = []
    for compressed, rng in ((False, raw_rng), (True, compressed_rng)):
        obs = []
        for _ in range(3500):
            if compressed:
                h = draw_histogram(100, rows, probs, rng)
            else:
                _, _, h = raw_block(rows, 100, theta, 2, rng)
            obs.append([h["K"][0], h["J"][0], 2*h["D"][0]-h["K"][0],
                        float(np.dot(h["J"], rows@theta))])
        samples.append(np.array(obs))
    for i in range(4):
        a, b = samples
        se = math.sqrt(a[:,i].var()/len(a)+b[:,i].var()/len(b))
        assert abs(a[:,i].mean()-b[:,i].mean()) < 5*se
    # D independent of J given K is central to the law; this covariance also
    # covers reward/regret dependence mediated through the selected rows.
    ca, cb = (np.cov(x.T) for x in samples)
    np.testing.assert_allclose(ca, cb, atol=2.4, rtol=.22)


def test_large_counts_histogram_integer_domain_and_merge():
    rng = np.random.default_rng(123)
    rows = design(4, "ball")
    h1 = draw_histogram(10**16, rows, np.full(4, .5), rng)
    h2 = draw_histogram(17, rows, np.full(4, .5), rng)
    h = merge_histograms(h1, h2)
    validate_histogram(h)
    assert h["n"] == 10**16 + 17
    assert sum(h["K"]) == h["n"]


@pytest.mark.parametrize("geometry", ["ball", "cube"])
def test_lasso_against_independent_convex_solution(geometry):
    p = public(geometry)
    rows = design(4, geometry)
    hist = draw_histogram(7000, rows, (rows@np.array([.5,-.2,0,0])+2)/4,
                          np.random.default_rng(98))
    out, cert = lasso(hist, rows, p)
    b = np.array(out, dtype=float)
    gram, rhs = sufficient_statistics(hist, rows, 2)
    n = hist["n"]
    lam = 8*math.sqrt(math.log(4)/n)
    # Independent smooth epigraph convex solve, with a different optimization
    # formulation and no dependence on the coordinate-descent implementation.
    objective = lambda w: (w[:4]-w[4:])@gram@(w[:4]-w[4:])/n - \
        2*rhs@(w[:4]-w[4:])/n + lam*np.sum(w)
    def jacobian(w):
        g = 2*(gram@(w[:4]-w[4:])-rhs)/n
        return np.r_[g+lam,-g+lam]
    result = minimize(objective, np.maximum(np.r_[b,-b],0),
                      method="L-BFGS-B", jac=jacobian, bounds=[(0,None)]*8,
                      options={"ftol":1e-14,"gtol":1e-10,"maxiter":2000})
    assert result.success
    reference = result.x[:4]-result.x[4:]
    np.testing.assert_allclose(b, reference, atol=2e-7, rtol=1e-5)
    if geometry == "cube":
        assert cert["solver_rule"] == "kkt-distance-v1"


def test_lasso_singular_gram_reports_unresolved():
    p = public("cube")
    h = dict(n=1000, K=[1000,0,0,0], J=[0,0,0,0], D=[500,0,0,0])
    with pytest.raises(NumericUnresolved, match="gram"):
        lasso(h, design(4,"cube"), p)


@pytest.mark.parametrize("geometry", ["ball", "cube"])
def test_popart_true_root_support_and_accuracy(geometry):
    p = public(geometry)
    rows = design(4, geometry)
    hist = draw_histogram(20000, rows, (rows@np.array([.7,0,0,0])+2)/4,
                          np.random.default_rng(987))
    pilot = ["0.1", "-0.1", "0", "0"]
    result, cert = popart(hist, rows, "2", pilot, "1", "2",
                         geometry=geometry, public=p)
    mp = mpmath.mp.clone()
    mp.dps = 70
    L = mp.log(4*4*p["T"]**2)
    v = 5*(4 if geometry == "ball" else 1)
    alpha = mp.sqrt(2*L/(hist["n"]*v*(1+2*L/(hist["n"]-2*L))))
    lam = 2*mp.sqrt(v*L/hist["n"])
    error = mp.sqrt(2*v*L/(hist["n"]-2*L))
    tol = (lam-error)/2
    for i in range(4):
        iv, ctx = _contexts(424)
        vals, weights = _coordinate_values(iv, hist, rows, "2", pilot, geometry, i)
        values = [mp.make_mpf(x._mpi_[0]) for x in vals]
        psi = lambda u: mp.sign(u)*mp.log(1+abs(u)+u*u/2)
        F = lambda u: sum(k*psi(alpha*(x-u)) for k,x in zip(weights,values))
        # Independent high precision bisection of the same actual data law.
        lo, hi = min(values), max(values)
        for _ in range(220):
            mid=(lo+hi)/2
            if F(mid)>0:
                lo=mid
            else:
                hi=mid
        root=(lo+hi)/2
        if abs(root)>lam:
            assert mp.mpf(result[i]) != 0
            assert abs(mp.mpf(result[i])-root) <= tol
        else:
            assert mp.mpf(result[i]) == 0
    assert cert["certificate_kind"].startswith("outward_interval")


def test_popart_unselected_coordinate_and_domain():
    rows = design(4,"ball")
    h = dict(n=1000,K=[1000,0,0,0],J=[0,0,0,0],D=[500,0,0,0])
    out, _ = popart(h,rows,"2",["0"]*4,"1","2",geometry="ball",delta="0.05")
    assert out == ["0"]*4
    with pytest.raises(ValueError, match="domain"):
        popart(dict(n=1,K=[1,0,0,0],J=[1,0,0,0],D=[1,0,0,0]),
                rows,"2",["0"]*4,"1","2",geometry="ball",delta="0.05")


def test_popart_identical_non_dyadic_samples_and_exact_midpoint_root():
    # The unselected coordinate has n copies of its non-dyadic pilot, and its
    # root is retained at this large n. Interval signs at that exact root need
    # never resolve, so the solver must rely on a valid enclosing bracket.
    rows=design(4,"ball")
    h=dict(n=1000000,K=[1000000,0,0,0],J=[0,0,0,0],D=[500000,0,0,0])
    out,cert=popart(h,rows,"2",["0","0.1","0","0"],"1","2",
                    geometry="ball",delta="0.05")
    assert float(out[1])==pytest.approx(.1)
    assert cert["coordinates"][1]["branch"]=="retained"


def test_catoni_strict_threshold_for_adjacent_histogram_counts_at_large_n():
    # Adjacent exact counts straddle the mathematical threshold. A tolerance
    # on an ordinary floating residual cannot decide this case reliably.
    mp=mpmath.mp.clone()
    mp.dps=100
    n=10**16
    L=mp.log(160)
    v=20
    alpha=mp.sqrt(2*L/(n*v*(1+2*L/(n-2*L))))
    threshold=2*mp.sqrt(v*L/n)
    psi=lambda z:mp.sign(z)*mp.log(1+abs(z)+z*z/2)
    a,b=psi(alpha*(8-threshold)),psi(alpha*(-8-threshold))
    critical_count=-n*b/(a-b)
    below=int(mp.floor(critical_count))
    for count,branch in ((below,"thresholded"),(below+1,"retained")):
        h=dict(n=n,K=[n,0,0,0],J=[0,0,0,0],D=[count,0,0,0])
        out,cert=popart(h,design(4,"ball"),"2",["0"]*4,"1","2",
                        geometry="ball",delta="0.05")
        assert cert["coordinates"][0]["branch"]==branch
        assert (out[0]=="0")== (branch=="thresholded")


def test_warm_machine_frozen_pilot_independent_blocks_and_resume():
    p = public()
    algorithm = {"algo_id":"warm-popart"}
    policy = ClassicalPolicy(p,algorithm,np.random.default_rng(12))
    cmdA=policy.next()
    assert cmdA["phase"]=="block_A"
    rows=design(4,"ball")
    probs=np.array([.7,.5,.5,.5])
    rng=np.random.default_rng(20)
    hA=draw_histogram(cmdA["n"],rows,probs,rng)
    cmdB=policy.next({"completed":True,"histogram":hA})
    pilot=copy.deepcopy(policy.state["pilot"])
    restored=ClassicalPolicy(p,algorithm,np.random.default_rng(12),policy.state)
    assert restored.next()==cmdB
    hB=draw_histogram(cmdB["n"],rows,probs,rng)
    final=policy.next({"completed":True,"histogram":hB})
    resumed=restored.next({"completed":True,"histogram":hB})
    assert final==resumed
    assert policy.state["pilot"]==pilot
    assert policy.state["histograms"]["block_A"]!=policy.state["histograms"]["block_B"]
    assert final["kind"]=="commit"


def test_estc_budget_endpoint_has_no_free_fit_commit():
    p=public(T=10)
    policy=ClassicalPolicy(p,{"algo_id":"estc"},np.random.default_rng(3))
    cmd=policy.next()
    assert cmd["n"]==10
    hist=draw_histogram(10,design(4,"ball"),np.full(4,.5),np.random.default_rng(4))
    assert policy.next({"completed":True,"histogram":hist})=={"kind":"done"}
    assert "estimate" not in policy.state


def test_zero_greedy_fallback_is_public():
    assert greedy(["0"]*4,"ball")==[1,0,0,0]
    assert greedy(["0"]*4,"cube")==[0,0,0,0]


def test_catoni_partial_numerical_state_resumes_without_new_data():
    p=public()
    rows=design(4,"ball")
    hist=draw_histogram(50000,rows,np.array([.7,.5,.5,.5]),np.random.default_rng(49))
    state={}
    calls=0
    def interrupt():
        nonlocal calls
        calls+=1
        if calls==3:
            raise ResourceLimit("test_interruption")
    with pytest.raises(ResourceLimit):
        popart(hist,rows,"2",["0"]*4,"1","2",geometry="ball",public=p,
                state=state,resource_check=interrupt)
    assert state["coordinate"]==1
    resumed,rc=popart(hist,rows,"2",["0"]*4,"1","2",geometry="ball",public=p,state=state)
    continuous,cc=popart(hist,rows,"2",["0"]*4,"1","2",geometry="ball",public=p)
    assert resumed==continuous
    assert rc==cc


def test_lasso_numeric_iteration_checkpoint_resumes():
    p=public("cube")
    rows=design(4,"cube")
    hist=dict(n=1900,K=[1000,200,300,400],J=[0,0,0,0],D=[800,130,100,200])
    state={}
    calls=0
    def interrupt():
        nonlocal calls
        calls+=1
        if calls==3:
            raise ResourceLimit("test_interruption")
    with pytest.raises(ResourceLimit):
        lasso(hist,rows,p,state=state,resource_check=interrupt)
    assert state["iterations"]==4
    assert len(state["iterate"])==4
    resumed,rc=lasso(hist,rows,p,state=state)
    continuous,cc=lasso(hist,rows,p)
    assert resumed==continuous
    assert rc==cc


def test_histogram_draw_resumes_inside_exact_sampler():
    rows=design(4,"ball")
    probs=[Fraction(1,3),Fraction(1,2),Fraction(2,3),Fraction(3,5)]
    rng=np.random.default_rng(617)
    state={}
    calls=0
    def interrupt():
        nonlocal calls
        calls+=1
        if calls==12:
            raise ResourceLimit("test_histogram_sampler_interruption")
    with pytest.raises(ResourceLimit):
        draw_histogram(400,rows,probs,rng,resources={"check":interrupt},state=state)
    restored_state=json.loads(json.dumps(state))
    restored_rng=np.random.default_rng(0)
    restored_rng.bit_generator.state=copy.deepcopy(rng.bit_generator.state)
    resumed=draw_histogram(400,rows,probs,restored_rng,state=restored_state)
    continuous=draw_histogram(400,rows,probs,np.random.default_rng(617))
    assert resumed==continuous
    assert restored_state["stage"]=="done"
    # Completed in-flight requests are idempotent, preserving RNG state.
    frozen_rng=copy.deepcopy(restored_rng.bit_generator.state)
    assert draw_histogram(400,rows,probs,restored_rng,state=restored_state)==continuous
    assert restored_rng.bit_generator.state==frozen_rng


def test_last_full_classical_block_records_without_free_numerical_fit():
    p=public(T=10)
    policy=ClassicalPolicy(p,{"algo_id":"estc"},np.random.default_rng(11))
    request=policy.next()
    hist=draw_histogram(request["n"],design(4,"ball"),[Fraction(1,2)]*4,np.random.default_rng(12))
    policy.accept_final_feedback({"completed":True,"histogram":hist})
    assert policy.state["histograms"]["exploration"]==hist
    assert policy.state["pending"] is None
    assert "estimate" not in policy.state
    assert policy.state["stage"]=="fit_exploration"
