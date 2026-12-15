"""Independent numerical/semantic regressions for final gate execution."""
from fractions import Fraction
import copy
import math
import mpmath
import numpy as np
import pytest

from Experiments.banditbench.config import base_config, validate
from Experiments.banditbench.circuits import build_qae_circuit, probability_distribution
from Experiments.banditbench.circuit_estimator import plan_circuit_qae, sample_circuit_qae
from Experiments.banditbench.gate_certification import certify_qae_law, _majority_tail
from Experiments.banditbench.numerical import NumericUnresolved, ResourceLimit, interval_context, bounds
from Experiments.banditbench.ledger import raw_prefix
from Experiments.banditbench.qae import query_counts_for_prefix_raw
from Experiments.banditbench.coverage import lifecycle_coverage, circuit_forecast


def backend(alpha=Fraction(1,10)):
    return {'backend_id':'bounded-qae-circuit-v1','arithmetic_mode':'gate-certified',
            'noise':{'mode':'none'},'alpha_fraction':[alpha.numerator,alpha.denominator]}




@pytest.mark.parametrize('method',['estc','warm-popart'])
def test_classical_definitions_are_not_replaced(method):
    assert not base_config('cube',2,1,10**6,method)['backend']['backend_id'].startswith('bounded')


@pytest.mark.parametrize('m',[1,2,3])
def test_every_query_prefix_matches_actual_source_IR(m):
    _,meta=build_qae_circuit(Fraction(5,8),m)
    sequence=[entry['kind'] for entry in meta['source_calls']]
    for count in range(len(sequence)+1):
        expected={key:sequence[:count].count(key) for key in raw_prefix(0,2**m,1)}
        assert raw_prefix(count,2**m,1)==expected
        assert query_counts_for_prefix_raw(2**m,1,count)==expected


def high_precision_law(circuit):
    """Independent full-matrix-style basis update in 200-bit scalar arithmetic."""
    mp=mpmath.mp.clone();mp.prec=200
    d=2**circuit['num_qubits']; state=[mp.mpc(0) for _ in range(d)];state[0]=mp.mpc(1)
    for gate in circuit['gates']:
        name=gate['name'];q=gate['qubits']
        if name=='barrier':continue
        out=[mp.mpc(0) for _ in range(d)]
        for index,value in enumerate(state):
            if name=='rz':
                angle=Fraction(gate['params'][0]);a=mp.mpf(angle.numerator)/angle.denominator
                out[index]+=value*mp.exp((mp.j if (index>>q[0])&1 else -mp.j)*a/2)
            elif name=='x':out[index^(1<<q[0])]+=value
            elif name=='cx':out[index^((((index>>q[0])&1))<<q[1])]+=value
            elif name=='sx':
                out[index]+=(1+mp.j)*value/2
                out[index^(1<<q[0])]+=(1-mp.j)*value/2
            else:raise AssertionError(name)
        state=out
    result=[mp.mpf(0)]*(2**len(circuit['phase_qubits']))
    for index,value in enumerate(state):
        phase=sum(((index>>q)&1)<<j for j,q in enumerate(circuit['phase_qubits']))
        result[phase]+=abs(value)**2
    return result,mp


@pytest.mark.parametrize('m,p',[(1,Fraction(1,3)),(2,Fraction(5,8)),(3,Fraction(1,2))])
def test_forward_error_encloses_independent_high_precision_evolution(m,p):
    circuit,_=build_qae_circuit(p,m)
    exact,mp=high_precision_law(circuit)
    represented,meta=probability_distribution(p,m,resources={'certify_unitary':True})
    assert all(isinstance(x,Fraction) for x in represented) and sum(represented)==1
    tv=sum(abs(mp.mpf(x.numerator)/x.denominator-y) for x,y in zip(represented,exact))/2
    bound=Fraction(meta['simulator']['forward_error_certificate']['measurement_tv_upper'])
    assert tv<=mp.mpf(bound.numerator)/bound.denominator
    assert 0<bound<Fraction(1,10**8)
    assert meta['simulator']['basis_gate_applications']>0


def test_binomial_bound_matches_exact_rational_tail():
    for n in (1,3,7,21):
        p=Fraction(1,7)
        exact=sum(Fraction(math.comb(n,k))*p**k*(1-p)**(n-k) for k in range((n+1)//2,n+1))
        low,high=bounds(_majority_tail(interval_context(212),p,n))
        assert low<=exact<=high


def test_gate_service_tiny_failure_certificate_without_reference_sampler(monkeypatch):
    import Experiments.banditbench.qae as reference
    def forbidden(*args,**kwargs):raise AssertionError('reference sampler called')
    monkeypatch.setattr(reference,'sample_qae',forbidden)
    monkeypatch.setattr(reference,'_sample_qpe',forbidden)
    plan=plan_circuit_qae('.5','-60','2','2',backend(Fraction(1,10**24)))
    state={};value,diag=sample_circuit_qae(plan,Fraction(5,8),np.random.default_rng(71),state=state)
    assert math.isfinite(value) and diag['completed_votes']==plan['R']
    assert diag['actual_estimator_queries']==plan['N']
    assert diag['statistical_guarantee']=='certified_bounded_QME_interface'
    cert=diag['statistical_certificate']
    assert cert['validated_before_sampling'] and not cert['outcomes_filtered_or_parameters_retuned']
    assert diag['circuit']['simulator']['rigorous_total_variation_certificate']
    assert Fraction(diag['kernel_tv_bound'])>0


def test_certificate_is_not_a_sample_outlier_filter(monkeypatch):
    import Experiments.banditbench.circuit_estimator as service
    plan=plan_circuit_qae('.5','-3','2','2',backend())
    monkeypatch.setattr(service,'sample_born',lambda *args,**kwargs:0)
    value,diag=sample_circuit_qae(plan,Fraction(5,8),np.random.default_rng(2))
    assert value==-2.0  # Intentionally force an extremely rare bad median.
    assert diag['statistical_certificate']['validated_before_sampling']


def test_certified_gate_resume_reuses_samples_and_rng():
    plan=plan_circuit_qae('.5','-3','2','2',backend())
    a=np.random.default_rng(31);sa={};direct=sample_circuit_qae(plan,Fraction(5,8),a,state=sa)
    b=np.random.default_rng(31);sb={}
    def stop(n,state):
        if state['completed_votes']==2:raise ResourceLimit('unit_test_vote_boundary')
    with pytest.raises(ResourceLimit):sample_circuit_qae(plan,Fraction(5,8),b,{'on_vote':stop},sb)
    resumed=sample_circuit_qae(plan,Fraction(5,8),b,state=copy.deepcopy(sb))
    assert direct==resumed and a.bit_generator.state==b.bit_generator.state


def test_bad_law_and_nonzero_noise_cannot_claim_noiseless_guarantee():
    plan=plan_circuit_qae('.5','-3','2','2',backend())
    with pytest.raises(NumericUnresolved):
        certify_qae_law(plan,[1]+[0]*(plan['M']-1),[-2]*plan['M'],Fraction(5,8),0)
    b=backend();b['noise']={'mode':'per-gate','p2':'.001'}
    with pytest.raises(ValueError,match='noise'):plan_circuit_qae('.5','-3','2','2',b)


def test_resource_forecast_preserves_original_hard_request():
    plan=plan_circuit_qae('.01','-3','2','2',backend())
    c=base_config('ball',2,1,10**12,'pdr',resource_profile='test');forecast=circuit_forecast(plan,c['resources'])
    assert forecast['required_phase_qubits']==12
    assert not forecast['checks']['phase_qubits'] and not forecast['initial_request_resource_forecast_passed']
    assert plan['M']==4096


def test_matching_resource_failure_is_not_lifecycle_success():
    c=base_config('ball',2,1,10**12,'pdr')
    r={'config':c,'run_status':'resource_censored','queries_used':0,'policy_state':{'stage':'scale'},'ledger':{'segments':[]},'diagnostics':[]}
    outcome=lifecycle_coverage(r)
    assert not outcome['lifecycle_passed'] and not outcome['certified_gate_execution']


def test_law_artifact_is_immutable_and_hash_checked_on_resume(tmp_path):
    import json
    plan=plan_circuit_qae('.5','-3','2','2',backend())
    r=np.random.default_rng(11);state={};resources={'artifact_dir':str(tmp_path)}
    def stop(n,s):
        if s['completed_votes']==2:raise ResourceLimit('test_boundary')
    with pytest.raises(ResourceLimit):sample_circuit_qae(plan,Fraction(5,8),r,{**resources,'on_vote':stop},state)
    assert 'law_reference' in state and 'probabilities' not in state
    path=tmp_path/state['law_reference']['name'];raw=path.read_bytes()
    direct_rng=np.random.default_rng(11)
    direct=sample_circuit_qae(plan,Fraction(5,8),direct_rng,resources,{})
    resumed=sample_circuit_qae(plan,Fraction(5,8),r,resources,json.loads(json.dumps(state)))
    assert direct==resumed and path.read_bytes()==raw and r.bit_generator.state==direct_rng.bit_generator.state
    with pytest.raises(ValueError,match='identity'):sample_circuit_qae(plan,Fraction(3,8),r,resources,state)
    path.write_bytes(raw+b' ')
    with pytest.raises(ValueError,match='checksum'):sample_circuit_qae(plan,Fraction(5,8),r,resources,state)




def test_cli_default_ideal_and_explicit_circuit_backend(tmp_path):
    import json
    from Experiments.banditbench.cli import main,parser
    from Experiments.banditbench.manifests import generate,assert_execution_role,LIFECYCLE_METHODS
    path=tmp_path/'config.json'
    main(['example','--method','pb','--geometry','cube','--out',str(path)])
    assert json.loads(path.read_text())['backend']['arithmetic_mode']=='certified-interval'
    main(['example','--backend','circuit','--method','pdr','--out',str(path)])
    assert json.loads(path.read_text())['backend']['backend_id']=='bounded-qae-circuit-v1'
    assert parser().parse_args(['manifest','--out','unused']).backend=='ideal'
    m=generate('lifecycle',lifecycle_d=2,lifecycle_T=10**6)
    assert len(m['tasks'])==6 and set(LIFECYCLE_METHODS)==set((t['config']['public']['geometry'],t['config']['algorithm']['variant']) for t in m['tasks'])
    assert_execution_role(m)
    quantum=next(t for t in m['tasks'] if t['config']['backend']['backend_id'].startswith('bounded'))
    quantum['config']['backend']['budget_profile']='unsupported-price'
    with pytest.raises(ValueError,match='price'):assert_execution_role(m)
    path.write_text(json.dumps(quantum['config']))
    with pytest.raises(ValueError,match='price'):main(['single','--config',str(path),'--output',str(tmp_path/'must-not-start')])
    assert not (tmp_path/'must-not-start').exists()


def test_coverage_keeps_missing_censored_and_mismatched_evidence(tmp_path):
    from pathlib import Path
    from Experiments.banditbench.config import freeze_tasks
    from Experiments.banditbench.coverage import check_coverage
    from Experiments.banditbench.storage import atomic_json
    c=base_config('cube',2,1,100,'estc');m=freeze_tasks([c],[2]);t=m['tasks'][0]
    r={'config':t['config'],'config_hash':t['config_hash'],'trial_id':0,'provenance':m['provenance'],
       'run_status':'resource_censored','queries_used':2,'policy_state':{},
       'ledger':{'T':100,'queries_used':2,'regret':'2','segments':[]},'diagnostics':[],'terminal_regret':None}
    path=tmp_path/t['config_hash']/'estc'/'0.json';atomic_json(path,r)
    report=check_coverage(m,tmp_path)
    assert not report['passed'] and len(report['tasks'])==2
    assert [x['run_status'] for x in report['tasks']]==['resource_censored','missing']
    r.update(run_status='completed',queries_used=100,terminal_regret='100',policy_state={'numerical':{'lasso':{}}},
             ledger={'T':100,'queries_used':100,'regret':'100','segments':[{'phase':'commit','queries':98,'end_t':100,'cumulative_regret':'100'}]})
    atomic_json(path,r);assert check_coverage(m,tmp_path)['tasks'][0]['lifecycle_passed']
    r['provenance']={};atomic_json(path,r)
    assert not check_coverage(m,tmp_path)['tasks'][0]['lifecycle_passed']




