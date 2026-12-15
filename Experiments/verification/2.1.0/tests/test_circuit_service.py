"""Optional gate service preserves charging, tails and diagnostic boundaries."""
import copy
from fractions import Fraction
import numpy as np
import pytest

from banditbench.circuit_estimator import plan_circuit_qae,sample_born,sample_circuit_qae
from banditbench.numerical import NumericUnresolved,ResourceLimit
from banditbench.config import base_config,validate,freeze_tasks
from banditbench.runner import run_task
from banditbench.storage import load_json

def backend():
    return {'backend_id':'bounded-qae-circuit-v1','arithmetic_mode':'gate-floating-diagnostic',
            'alpha_fraction':[1,10],'noise':{'mode':'none'}}

def test_gate_service_never_claims_spectral_numerical_certificate():
    with pytest.raises(NumericUnresolved):plan_circuit_qae('.5','-3','2','2',{})
    p=plan_circuit_qae('.5','-3','2','2',backend())
    assert p['M']==64 and p['R']==7 and p['N']==p['q']==889
    assert p['backend_id']=='bounded-qae-circuit-v1' and 'uncertified' in p['gate_numerics_guarantee']

def test_born_sampler_preserves_tiny_positive_tail():
    class ZeroPrefix:
        def __init__(self):self.calls=0
        @property
        def bit_generator(self):return self
        def random_raw(self):self.calls+=1;return 0
    rng=ZeroPrefix()
    assert sample_born([2.**-200,1.],rng,{'max_precision_bits':424})==0
    assert rng.calls>=4

def test_noise_requires_explicit_gate_backend():
    c=base_config('cube',4,1,1000000,'pb');c['backend']['noise']={'mode':'per-gate','p2':'.001'}
    with pytest.raises(ValueError,match='noise'):validate(c)

def test_gate_partial_request_executes_without_feedback(tmp_path):
    c=base_config('cube',4,1,20,'pb');c['backend'].update(backend())
    t=freeze_tasks([c],[1])['tasks'][0];out=run_task(t,tmp_path);r=load_json(out['path'])
    assert r['run_status']=='completed_budget_prefix' and r['queries_used']==20
    assert r['pending_request']['prefix_execution']=='physical_gate_prefix'
    assert r['pending_request']['physical_prefix']['source_calls_executed']==20
    assert r['pending_request']['physical_prefix']['basis_gate_applications']>0
    assert r['ledger']['completed_qme_calls']==0 and not r['diagnostics']

def test_actual_gate_qae_vote_resume_matches_continuous():
    p=plan_circuit_qae('.5','-3','2','2',backend())
    r1=np.random.default_rng(2026102601);s1={};direct=sample_circuit_qae(p,Fraction(5,8),r1,state=s1)
    r2=np.random.default_rng(2026102601);s2={}
    def interrupt(n,state):
        if state['completed_votes']==2:raise ResourceLimit('test_vote_boundary')
    with pytest.raises(ResourceLimit):sample_circuit_qae(p,Fraction(5,8),r2,{'on_vote':interrupt},s2)
    s2=copy.deepcopy(s2);resumed=sample_circuit_qae(p,Fraction(5,8),r2,state=s2)
    assert resumed==direct and s1==s2 and r1.bit_generator.state==r2.bit_generator.state
    assert direct[1]['kernel_tv_bound'] is None

def test_range_output_has_no_source_calls_or_noise_evolution():
    b=backend();b['noise']={'mode':'per-oracle','p_oracle':'.001'}
    plan=plan_circuit_qae('2','-3','2','2',b)
    value,diag=sample_circuit_qae(plan,Fraction(5,8),np.random.default_rng(7))
    assert value==0 and plan['N']==plan['q']==0
    assert diag['distribution_evolutions_computed']==0
    assert diag['compiled_gate_counts_logical_request']=={}
    assert diag['logical_noise_channel_locations']==0
    assert diag['circuit']['num_qubits']==0
