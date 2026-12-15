"""Repeated identical noisy circuits reuse computation, never observations."""
import copy
from fractions import Fraction

import numpy as np
import pytest

from Experiments.banditbench import circuits
from Experiments.banditbench.circuit_estimator import plan_circuit_qae,sample_circuit_qae
from Experiments.banditbench.numerical import ResourceLimit


def test_reuse_preserves_born_law_and_rechecks_engineering_caps():
    circuits._DIAGNOSTIC_GATE_LAWS.clear()
    resources={'reuse_diagnostic_gate_laws':True}
    noise={'mode':'per-gate','p1':'.001','p2':'.01'}
    a,ma=circuits.probability_distribution(Fraction(5,8),3,noise,resources)
    b,mb=circuits.probability_distribution(Fraction(5,8),3,noise,resources)
    assert np.array_equal(a,b)
    assert ma['simulator']['basis_gate_applications']>0
    assert mb['simulator']['basis_gate_applications']==0
    assert mb['compiled_gate_counts_per_vote']==ma['compiled_gate_counts_per_vote']
    assert mb['simulator']['distribution_reused_from_worker_cache']
    for cap,value in [('max_density_qubits',3),('max_circuit_gates',10),('max_circuit_source_calls',10)]:
        with pytest.raises(ResourceLimit):
            circuits.probability_distribution(Fraction(5,8),3,noise,{**resources,cap:value})
    # An altered channel is a different law, not a cache hit.
    _,mc=circuits.probability_distribution(Fraction(5,8),3,{**noise,'p2':'.02'},resources)
    assert not mc['simulator'].get('distribution_reused_from_worker_cache',False)


def test_qae_cache_never_reuses_votes_rng_or_logical_query_charges():
    circuits._DIAGNOSTIC_GATE_LAWS.clear()
    backend={'backend_id':'bounded-qae-circuit-v1','budget_profile':'qae-source-calls-v1',
             'arithmetic_mode':'gate-floating-diagnostic','alpha_fraction':[1,10],
             'noise':{'mode':'per-gate','p1':'.001','p2':'.01'}}
    plan=plan_circuit_qae('1.5','-3','2','2',backend)
    r1=np.random.default_rng(14);s1={}
    direct=sample_circuit_qae(plan,Fraction(5,8),r1,state=s1)
    r2=np.random.default_rng(14);s2={}
    first=sample_circuit_qae(plan,Fraction(5,8),r2,{'reuse_diagnostic_gate_laws':True},s2)
    r3=np.random.default_rng(14);s3={}
    cached=sample_circuit_qae(plan,Fraction(5,8),r3,{'reuse_diagnostic_gate_laws':True},s3)
    assert direct[0]==first[0]==cached[0]
    assert direct[1]['votes']==first[1]['votes']==cached[1]['votes']
    assert r1.bit_generator.state==r2.bit_generator.state==r3.bit_generator.state
    assert first[1]['distribution_evolutions_computed']==1
    assert cached[1]['distribution_evolutions_computed']==0
    for diag in (direct[1],first[1],cached[1]):
        assert diag['actual_estimator_queries']==plan['q']==plan['R']*(2*plan['M']-1)
        assert diag['logical_independent_circuit_repetitions']==plan['R']
    assert first[1]['compiled_gate_counts_logical_request']==cached[1]['compiled_gate_counts_logical_request']
    resumed_rng=np.random.default_rng(14);paused={}
    def interrupt(cost,state):
        if state['completed_votes']==2:raise ResourceLimit('test_vote_pause')
    with pytest.raises(ResourceLimit):
        sample_circuit_qae(plan,Fraction(5,8),resumed_rng,
            {'reuse_diagnostic_gate_laws':True,'on_vote':interrupt},paused)
    circuits._DIAGNOSTIC_GATE_LAWS.clear()
    resumed=sample_circuit_qae(plan,Fraction(5,8),resumed_rng,
        {'reuse_diagnostic_gate_laws':True},copy.deepcopy(paused))
    assert resumed==cached
    assert resumed_rng.bit_generator.state==r3.bit_generator.state
