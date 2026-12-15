import copy
from decimal import Decimal
from fractions import Fraction
import numpy as np
import pytest
from banditbench.config import base_config,public_view,stream,freeze_tasks,digest,validate
from banditbench.environment import Environment
from banditbench.ledger import Ledger,raw_prefix,COUNTS
from banditbench.runner import run_task
from banditbench.storage import load_json

def test_public_isolation_and_seed_pairing():
    a=base_config('cube',4,1,100000,'pb');b=base_config('cube',4,1,100000,'estc')
    m=freeze_tasks([a,b],[1,1]);c0,c1=[t['config'] for t in m['tasks']]
    assert np.array_equal(stream(c0,0,'instance').integers(2**31,size=40),stream(c1,0,'instance').integers(2**31,size=40))
    assert 'sparsity_bound' not in public_view(a)
    assert not any(k.startswith('true_') or k=='theta' for k in public_view(a))

@pytest.mark.parametrize('geo',['cube','ball'])
def test_environment_fixed_support_public_bounds_and_zero(geo):
    c=base_config(geo,16,4,10000,'pb' if geo=='cube' else 'pdr')
    e=Environment(c['instance'],c['public'],stream(c,0,'instance'))
    x=[1,0]+[0]*14
    p=e.probability(x)
    assert Fraction(1,4)<=p<=Fraction(3,4)
    assert 2*e.H*p-e.H==e._theta[0]
    assert e.gap(x)>=0
    c['instance']['norm']='0';z=Environment(c['instance'],c['public'],stream(c,0,'instance'))
    assert z.evaluation()['true_s0']==0 and z.gap(x)==0 and z.probability(x)==Fraction(1,2)
    if geo=='ball':
        with pytest.raises(ValueError):e.probability([1,1]+[0]*14)

def test_ledger_integer_prefix_ordinary_plays_and_nonmonotone_rejection():
    T=10**16+7;l=Ledger(T)
    c=raw_prefix(17,8,3);assert sum(c.values())==17
    l.charge(17,'init',gap='0.25',counts=c)
    l.charge(T-17,'commit',gap='0.25',counts={**dict.fromkeys(COUNTS,0),'forward_uncontrolled':T-17},ordinary=True)
    assert l.state['queries_used']==T and Decimal(l.state['regret'])==Decimal(T)/4
    l.validate()
    with pytest.raises(ValueError):l.charge(1,'over',gap='0',classical=True)

@pytest.mark.parametrize('geo',['cube','ball'])
def test_histogram_joint_regret_uses_signed_action_sum(geo):
    from banditbench.classical import design
    c=base_config(geo,4,1,10000,'estc');e=Environment(c['instance'],c['public'],stream(c,0,'instance'),theta=[.5,0,0,0])
    rows=design(4,geo).tolist()
    h={'n':10,'K':[10,0,0,0],'J':[0,0,0,0],'D':[5,0,0,0]}
    assert e.histogram_gap(h,rows)==Decimal(5)
    h.update(J=[-4,0,0,0])
    expected=3*e.gap(rows[0])+7*e.gap([-v for v in rows[0]])
    assert e.histogram_gap(h,rows)==expected

def test_atomic_vote_resume_matches_continuous(tmp_path):
    c=base_config('cube',4,1,1000000,'pb')
    task=freeze_tasks([c],[1])['tasks'][0]
    direct=run_task(task,tmp_path/'direct')
    partial=run_task(task,tmp_path/'resumed',stop_after_batches=3)
    assert partial['run_status']=='resource_censored' and partial['queries_used']>0
    resumed=run_task(task,tmp_path/'resumed',resume=True)
    d,r=load_json(direct['path']),load_json(resumed['path'])
    for key in ('run_status','queries_used','terminal_regret','ledger','policy_state','pending_request','diagnostics','evaluation'):
        assert d[key]==r[key],key
    dc=load_json(d['checkpoint']);rc=load_json(r['checkpoint'])
    assert dc['rng']==rc['rng']

def test_small_budget_prefix_has_no_free_feedback(tmp_path):
    c=base_config('cube',4,1,20,'pb');task=freeze_tasks([c],[1])['tasks'][0]
    out=run_task(task,tmp_path);r=load_json(out['path'])
    assert r['run_status']=='completed_budget_prefix' and r['queries_used']==20
    assert r['ledger']['completed_qme_calls']==0 and r['terminal_regret'] is not None
    assert r['pending_request']['stage']=='budget_exhausted'

def test_resume_first_request_exactly_at_fixed_charge_endpoint(tmp_path):
    from banditbench.runner import preflight
    T=250000
    for _ in range(30):
        c=base_config('cube',4,1,T,'pb');newT=preflight(c)['first_request']['q']
        if newT==T:break
        T=newT
    assert newT==T
    task=freeze_tasks([c],[1])['tasks'][0]
    a=run_task(task,tmp_path/'a')
    run_task(task,tmp_path/'b',stop_after_batches=1)
    b=run_task(task,tmp_path/'b',resume=True)
    aa,bb=load_json(a['path']),load_json(b['path'])
    assert aa['ledger']['completed_qme_calls']==bb['ledger']['completed_qme_calls']==1
    assert aa['run_status']==bb['run_status']=='completed'
    for k in ('ledger','policy_state','diagnostics','pending_request'):assert aa[k]==bb[k],k

def test_resource_interrupt_during_classical_fit_does_not_redeliver_histogram(tmp_path,monkeypatch):
    import banditbench.classical as classical
    from banditbench.numerical import ResourceLimit
    c=base_config('cube',4,1,1000000,'estc');task=freeze_tasks([c],[1])['tasks'][0]
    direct=run_task(task,tmp_path/'direct');original=classical.lasso;flag=[True]
    def interrupt_once(*a,**kw):
        if flag[0]:flag[0]=False;raise ResourceLimit('injected_fit_interrupt')
        return original(*a,**kw)
    monkeypatch.setattr(classical,'lasso',interrupt_once)
    out=run_task(task,tmp_path/'resume');cp=load_json(load_json(out['path'])['checkpoint'])
    assert cp['feedback'] is None and cp['policy']['stage']=='fit_exploration'
    resumed=run_task(task,tmp_path/'resume',resume=True)
    a,b=load_json(direct['path']),load_json(resumed['path'])
    for k in ('run_status','ledger','policy_state','pending_request','diagnostics'):assert a[k]==b[k],k


def test_public_known_zero_family_is_separate_from_private_zero_instance(tmp_path):
    c=base_config('ball',4,1,1000,'pdr')
    c['instance']['norm']='0';c['public']['reward_bound']='0'
    t=freeze_tasks([c],[1])['tasks'][0];out=run_task(t,tmp_path);r=load_json(out['path'])
    assert r['run_status']=='completed' and r['queries_used']==1000 and Decimal(r['terminal_regret'])==0
    assert r['theory_applicability']=='trivial_public_mean_bound' and r['ledger']['completed_qme_calls']==0

def test_classical_design_and_reward_rng_streams_are_independent():
    from banditbench.classical import design,draw_histogram
    rows=design(4,'ball')
    a=draw_histogram(100,rows,[Fraction(1,4)]*4,np.random.default_rng(10),action_rng=np.random.default_rng(9))
    b=draw_histogram(100,rows,[Fraction(3,4)]*4,np.random.default_rng(11),action_rng=np.random.default_rng(9))
    assert a['K']==b['K'] and a['J']==b['J']
    assert a['D']!=b['D']


def test_rational_actions_use_exact_oracle_probability_and_feasibility():
    c=base_config('ball',4,1,1000000,'pdr')
    env=Environment(c['instance'],c['public'],stream(c,0,'instance'),theta=[1.,0.,0.,0.])
    assert env.check_action(['3/5','4/5','0','0']) == (Fraction(3,5),Fraction(4,5),0,0)
    assert env.probability(['3/5','4/5','0','0']) == Fraction(13,20)
    # This violation disappears in binary64, but must not disappear in the oracle.
    outside=str(Fraction(1)+Fraction(1,2**200))
    with pytest.raises(ValueError,match='outside'):
        env.check_action([outside,'0','0','0'])
    tiny='1/'+str(2**2000)
    assert env.check_action([tiny,'0','0','0'])[0] == Fraction(1,2**2000)
    for invalid in ('nan','inf','1/0'):
        with pytest.raises(ValueError,match='invalid'):
            env.check_action([invalid,0,0,0])




