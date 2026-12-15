import copy
from fractions import Fraction
from pathlib import Path
import numpy as np
import pytest

from banditbench.config import digest
from banditbench.storage import load_json,atomic_json
from banditbench.circuit_experiments import (generate_circuit_manifest,run_circuit_task,
    summarize_circuits,analytic_kernel)


def small_task(kind='request',noise='per-gate',rate='0',reps=3,mean='1/2'):
    m=generate_circuit_manifest('smoke',noise_mode='both')
    t=copy.deepcopy(next(t for t in m['tasks'] if t['config']['kind']==kind and
       t['config']['private_mean']==mean and t['config']['noise']['mode']==noise and
       t['config']['noise'].get('p2',t['config']['noise'].get('p_oracle'))==rate))
    t['config']['repetitions']=reps;t['config_hash']=digest(t['config'])
    t['seed_sequence']=[2026102601,*[int(t['config_hash'][j:j+8],16) for j in range(0,32,8)],2]
    return t


def manifest_for(task):
    m=generate_circuit_manifest('smoke',noise_mode='both');m['tasks']=[task];return m


def test_preregistered_profiles_and_exact_qae_counts():
    smoke=generate_circuit_manifest('smoke');full=generate_circuit_manifest('full')
    assert len(smoke['tasks'])==8 and len(full['tasks'])==60
    assert not ({t['config_hash'] for t in smoke['tasks']}&{t['config_hash'] for t in full['tasks']})
    assert all(t['config']['repetitions']==1 for t in full['tasks'])
    for task in full['tasks']:
        c,plan=task['config'],task['plan']
        assert digest(c)==task['config_hash']
        assert plan['backend_id']=='bounded-qae-circuit-v1'
        assert c['compiler']['compiler_id']=='self-written-rz-sx-x-cx-v1'
        if c['kind']=='request':
            assert plan['N']<=plan['q'] and plan['N']==plan['R']*(2*plan['M']-1)
            assert plan['numerical_allocation']['kernel_tv_bound'] is None
            assert plan['numerical_allocation']['evolution_error'].startswith('floating')
            if c['epsilon']=='0.5':assert (plan['M'],plan['R'],plan['N'],plan['q'])==(64,7,889,889)
            else:assert (plan['M'],plan['R'],plan['N'],plan['q'])==(128,15,3825,3825)
        else:assert c['phase_qubits'] in (4,6,8) and plan['R']==1 and plan['q']==plan['N']
        if c['noise']['mode']=='per-gate':assert Fraction(c['noise']['p1'])==Fraction(c['noise']['p2'])/10


def test_requests_profile_repetitions_count_complete_estimators():
    manifest=generate_circuit_manifest('requests',repetitions=30)
    assert len(manifest['tasks'])==24
    assert manifest['experiment_scope']=='complete-estimator-requests'
    assert all(t['config']['kind']=='request' for t in manifest['tasks'])
    assert all(t['config']['repetitions']==30 for t in manifest['tasks'])
    assert {t['plan']['R'] for t in manifest['tasks']}=={7,15}
    assert all(t['plan']['q']==t['plan']['R']*(2*t['plan']['M']-1) for t in manifest['tasks'])


def test_doctor_checks_circuit_manifest_without_evolution_or_sampling(monkeypatch):
    from Experiments.banditbench.doctor import inspect_environment
    import Experiments.banditbench.circuits as circuits
    monkeypatch.setattr(circuits,'probability_distribution',lambda *a,**k:pytest.fail('doctor evolved gates'))
    manifest=generate_circuit_manifest('requests')
    report=inspect_environment(manifest)
    assert report['passed'] and report['manifest_kind']=='circuit'
    assert report['experiments_executed'] is False
    bad=copy.deepcopy(manifest);bad['tasks'][0]['config']['repetitions']=0
    assert inspect_environment(bad)['passed'] is False
    bad=copy.deepcopy(manifest);bad['tasks'][0]['plan']['q']+=1
    assert inspect_environment(bad)['passed'] is False


def test_actual_gate_kernel_agreement_artifacts_and_cost(tmp_path):
    task=small_task('kernel',reps=4)
    out=run_circuit_task(task,tmp_path);r=load_json(out['path'])
    assert r['run_status']=='completed' and r['completed_repetitions']==4
    assert r['queries_used']==4*31==sum(r['query_counts'].values())
    assert r['rigorous_simulator_TV_bound'] is None
    assert r['distance_from_noiseless_kernel']['L1']<1e-11
    assert np.allclose(r['probabilities'],analytic_kernel(Fraction(5,8),16),atol=1e-12)
    assert r['metrics']['failures'] is None
    for key in ('ir','text','unitary_qasm3'):assert Path(r['circuit']['export_paths'][key]).exists()
    assert (Path(out['path']).parent/'events.jsonl').exists()


def test_gate_request_vote_checkpoint_and_rng_resume(tmp_path):
    task=small_task(reps=3)
    a=run_circuit_task(task,tmp_path/'a')
    interrupted=run_circuit_task(task,tmp_path/'b',stop_after=2)
    partial=load_json(interrupted['path']);cp=load_json(partial['checkpoint'])
    assert interrupted['run_status']=='resource_censored' and partial['queries_used']==254
    assert len(cp['pending_votes'])==2 and not cp['values'] and cp['completed_repetitions']==0
    b=run_circuit_task(task,tmp_path/'b',resume=True)
    aa,bb=load_json(a['path']),load_json(b['path'])
    for key in ('run_status','plan','metrics','queries_used','query_counts','actual_estimator_queries',
                'total_votes','values','votes','pending_votes','histogram','probabilities',
                'distance_from_noiseless_kernel'):
        assert aa[key]==bb[key],key
    assert aa['queries_used']==3*889 and aa['actual_estimator_queries']==3*889
    assert load_json(aa['checkpoint'])['rng']==load_json(bb['checkpoint'])['rng']


@pytest.mark.parametrize('mode',['per-gate','per-oracle'])
def test_actual_noisy_density_gate_run(mode,tmp_path):
    task=small_task('kernel',noise=mode,rate='0.001',reps=4)
    out=run_circuit_task(task,tmp_path);r=load_json(out['path'])
    assert r['run_status']=='completed'
    assert r['distance_from_noiseless_kernel']['TV']>1e-4
    assert r['circuit']['noise']['mode']==mode
    assert r['queries_used']==124
    expected=124 if mode=='per-oracle' else sum(r['compiled_gate_counts_logical_total'].values())
    assert r['logical_noise_channel_locations']==expected
    assert abs(sum(r['probabilities'])-1)<1e-10


def test_explicit_resource_censoring_and_missing_denominators(tmp_path):
    task=small_task(reps=3);task['config']['resources']['max_phase_qubits']=3
    task['config_hash']=digest(task['config'])
    task['seed_sequence']=[task['config']['seed_root'],*[int(task['config_hash'][j:j+8],16) for j in range(0,32,8)],2]
    out=run_circuit_task(task,tmp_path/'output');r=load_json(out['path'])
    assert r['run_status']=='resource_censored' and r['queries_used']==0
    assert r['metrics']['failure_frequency_completed'] is None
    assert r['metrics']['failure_frequency_all_planned_bounds']==[0,1]
    m=manifest_for(task)
    summary=summarize_circuits(m,tmp_path/'output',tmp_path/'summary')
    assert summary['completed_repetitions']==0 and summary['planned_repetitions']==3
    assert summary['status_counts']=={'resource_censored':1}
    assert len(summary['plots'])==1
    missing=summarize_circuits(m,tmp_path/'missing',tmp_path/'summary-missing')
    assert missing['tasks'][0]['metrics']['failure_frequency_all_planned_bounds']==[0,1]


def test_checkpoint_only_and_invalid_source_are_not_zero_results(tmp_path):
    task=small_task(reps=3)
    out=run_circuit_task(task,tmp_path/'output',stop_after=2);path=Path(out['path'])
    path.unlink();m=manifest_for(task)
    summary=summarize_circuits(m,tmp_path/'output',tmp_path/'summary')
    row=summary['tasks'][0]
    assert row['status']=='resource_censored' and row['queries_used']==254
    assert row['reason']=='interrupted_without_final_result'
    cp=path.parent/'checkpoint.json';record=load_json(cp);record['provenance']['source_sha256']='other'
    atomic_json(cp,record)
    summary=summarize_circuits(m,tmp_path/'output',tmp_path/'bad-summary')
    assert summary['tasks'][0]['status']=='invalid_result'
    assert summary['tasks'][0]['metrics']['failure_frequency_completed'] is None


def test_hash_mismatch_and_changed_source_rejected(tmp_path):
    t=small_task('kernel');bad=copy.deepcopy(t);bad['config']['H']='3'
    with pytest.raises(ValueError,match='hash'):run_circuit_task(bad,tmp_path)
    with pytest.raises(ValueError,match='source'):run_circuit_task(t,tmp_path,expected_source='different')


def test_user_gate_resource_cap_is_not_masked_by_default_alias(tmp_path):
    task=small_task('kernel',reps=2)
    task['config']['resources']['max_circuit_gates']=10
    task['config_hash']=digest(task['config'])
    task['seed_sequence']=[task['config']['seed_root'],*[int(task['config_hash'][j:j+8],16) for j in range(0,32,8)],2]
    out=run_circuit_task(task,tmp_path);r=load_json(out['path'])
    assert r['run_status']=='resource_censored' and r['queries_used']==0
    assert 'gate' in r['censoring_reason'] or 'operation' in r['censoring_reason']

def test_shared_legend_colors_identify_same_series_in_all_panels(tmp_path,monkeypatch):
    from banditbench.circuit_experiments import _plots
    from matplotlib.figure import Figure
    from matplotlib.colors import to_rgba
    captured=[]
    monkeypatch.setattr(Figure,'savefig',lambda self,*a,**k:captured.append(self))
    rows=[]
    for kind,mu,m,eps in [('kernel','0',4,None),('request','1/2',6,'0.5')]:
        rows.append({'config':{'kind':kind,'private_mean':mu,'phase_qubits':m,'epsilon':eps,
                    'noise':{'mode':'per-gate','p2':'0.001'}},'completed_repetitions':1,
            'metrics':{'bias_completed':0.,'rmse_completed':0.,
                'failure_frequency_completed':None if kind=='kernel' else 0.,
                'failure_frequency_binomial_95_interval':[0.,1.]}})
    _plots(rows,tmp_path)
    colors=[]
    for ax in captured[0].axes:
        handles,labels=ax.get_legend_handles_labels()
        handle=next(h for h,label in zip(handles,labels) if label.startswith('request'))
        line=handle.lines[0] if hasattr(handle,'lines') else handle
        colors.append(to_rgba(line.get_color()))
    assert colors[0]==colors[1]==colors[2]

def test_circuit_cli_resources_are_frozen_without_coarsening_statistical_grid(tmp_path,monkeypatch):
    import os
    from banditbench.cli import main
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        monkeypatch.setenv(name,os.environ.get(name,'1'))
    path=tmp_path/'manifest.json'
    main(['--blas-threads','2','circuit-manifest','--profile','full','--out',str(path),
          '--wall-seconds','31','--request-wall-seconds','11','--memory-gib','1','--cpus','2','--max-phase-qubits','6'])
    manifest=load_json(path)
    assert len(manifest['tasks'])==60
    assert any(t['config']['phase_qubits']==8 for t in manifest['tasks'])
    for task in manifest['tasks']:
        r=task['config']['resources']
        assert r['blas_threads']==r['cpus']==2 and r['max_phase_qubits']==6
        assert r['wall_seconds']==31 and r['request_wall_seconds']==11 and r['memory_bytes']==2**30
    with pytest.raises(ValueError,match='blas-threads'):
        main(['circuit-run','--manifest',str(path),'--task-index','0','--output',str(tmp_path/'output')])
