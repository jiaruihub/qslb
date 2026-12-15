"""Protocol, restart and resource-boundary checks for portable QAE experiments."""
from contextlib import contextmanager
from fractions import Fraction
import copy
import json
import signal
import numpy as np
import pytest

from Experiments.banditbench.config import base_config,freeze_tasks,validate,resource_spec,digest
from Experiments.banditbench.qae import plan_qae,sample_qae
from Experiments.banditbench.circuit_estimator import plan_circuit_qae,sample_circuit_qae
from Experiments.banditbench.runner import run_task,make_policy,request_plan
from Experiments.banditbench.storage import load_json,atomic_json,TaskLock
from Experiments.banditbench.runtime import PauseRequested,job_control
from Experiments.banditbench.validation import signature


@pytest.mark.parametrize('epsilon',['.01','.5','2','4'])
def test_source_price_matches_complete_qae_sequence(epsilon):
    plan=plan_qae(epsilon,'-3','2','2',{'alpha_fraction':[1,100]})
    assert plan['q']==plan['N']
    assert plan['q']==(plan['R']*(2*plan['M']-1) if plan['M'] else 0)
    assert sum(plan['counts'].values())==plan['q']


def test_range_certificate_consumes_no_random_bits_or_queries():
    p=plan_qae('2','-3','2','2',{'budget_profile':'qae-source-calls-v1'})
    rng=np.random.default_rng(4);saved=copy.deepcopy(rng.bit_generator.state)
    value,diag=sample_qae(p,Fraction(3,7),rng,resource_spec('formal'))
    assert value==0 and p['q']==0 and p['R']==0
    assert rng.bit_generator.state==saved


def test_formal_limits_are_optional_and_test_limits_are_explicit():
    c=base_config('ball',2,1,1000,'pdr',execution_backend='circuit');validate(c)
    for key in ('wall_seconds','memory_bytes','max_phase_qubits','max_circuit_qubits','max_density_qubits','max_circuit_gates','max_votes'):
        assert c['resources'][key] is None
    assert resource_spec('test')['max_phase_qubits']==8
    assert base_config()['backend']['backend_id']=='bounded-qae-spectral-v1'
    assert c['resources']['execution_profile']=='formal'










def test_signal_requests_pause_without_interrupting_handler_or_changing_T():
    previous=signal.getsignal(signal.SIGTERM)
    with job_control() as check:
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
        with pytest.raises(PauseRequested,match='scheduler_signal'):check()
    assert signal.getsignal(signal.SIGTERM)==previous


@pytest.mark.parametrize('noisy',[False,True])
def test_intermediate_gate_state_resumes_without_replaying_completed_gates(tmp_path,noisy):
    from Experiments.banditbench.circuits import build_qae_circuit
    from Experiments.banditbench.gate_simulator import simulate_circuit
    circuit,_=build_qae_circuit(Fraction(5,8),3,noise={'mode':'per-gate','p2':'.001'} if noisy else None)
    certified=not noisy
    direct=simulate_circuit(circuit,resources={'certify_unitary':certified})
    progress={};events=[]
    def pause(state):
        events.append(state['next_gate_index'])
        raise PauseRequested('test_gate_boundary')
    resources={'certify_unitary':certified,'evolution_dir':str(tmp_path),
               'evolution_state':progress,'checkpoint_every_gates':25,'on_evolution_checkpoint':pause}
    with pytest.raises(PauseRequested):simulate_circuit(circuit,resources=resources)
    assert events==[25] and progress['next_gate_index']==25
    resumed=simulate_circuit(circuit,resources={**resources,'checkpoint_every_gates':None,'on_evolution_checkpoint':None})
    assert list(direct[0])==list(resumed[0]) and direct[1]==resumed[1]
    path=tmp_path/progress['array']['name'];path.write_bytes(path.read_bytes()+b'bad')
    with pytest.raises(ValueError,match='checksum'):simulate_circuit(circuit,resources=resources)


def test_job_session_pause_is_recoverable_with_original_rng(tmp_path,monkeypatch):
    import Experiments.banditbench.runner as runner
    c=base_config('cube',2,1,1000,'pb');task=freeze_tasks([c],[1])['tasks'][0]
    direct=run_task(task,tmp_path/'a')
    @contextmanager
    def short_session(seconds):
        def check():raise PauseRequested('job_session_seconds')
        yield check
    original=runner.job_control;monkeypatch.setattr(runner,'job_control',short_session)
    paused=run_task(task,tmp_path/'b');assert paused['run_status']=='paused'
    monkeypatch.setattr(runner,'job_control',original)
    resumed=run_task(task,tmp_path/'b',resume=True)
    assert signature(direct['path'])==signature(resumed['path'])


def test_slurm_restart_generation_recovers_only_its_own_remote_lock(tmp_path,monkeypatch):
    path=tmp_path/'task.lock'
    atomic_json(path,{'hostname':'other-node','pid':1,'process_started':0,
        'slurm_job_id':'123','slurm_array_task_id':'4','slurm_restart_count':0})
    monkeypatch.setenv('SLURM_JOB_ID','123');monkeypatch.setenv('SLURM_ARRAY_TASK_ID','4')
    monkeypatch.setenv('SLURM_RESTART_COUNT','1')
    with TaskLock(path):assert load_json(path)['slurm_restart_count']==1
    atomic_json(path,{'hostname':'other-node','pid':1,'process_started':0,
        'slurm_job_id':'123','slurm_array_task_id':'5','slurm_restart_count':0})
    with pytest.raises(FileExistsError):
        with TaskLock(path):pass


def test_cli_status_codes_and_nullable_limits():
    from Experiments.banditbench.cli import _exit_status,parser
    assert _exit_status([{'run_status':'paused'}])==75
    assert _exit_status([{'run_status':'implementation_error'}])==2
    assert _exit_status([{'run_status':'completed_budget_prefix'}])==0
    a=parser().parse_args(['manifest','--out','unused','--wall-seconds','none','--max-circuit-qubits','none'])
    assert a.wall_seconds is None and a.max_circuit_qubits is None
    with pytest.raises(SystemExit):parser().parse_args(['manifest','--out','unused','--wall-seconds','0'])


def test_doctor_is_read_only_and_honors_scheduler_allocation(tmp_path,monkeypatch):
    from Experiments.banditbench.doctor import inspect_environment
    from Experiments.banditbench.runtime import allocated_cpus
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','1')
    assert allocated_cpus()==1
    c=base_config('ball',2,1,20000,'pdr')
    manifest=freeze_tasks([c],[1]);before=copy.deepcopy(manifest)
    report=inspect_environment(manifest)
    assert report['passed'] and not report['experiments_executed']
    assert report['manifest_environment_matches'] and manifest==before
    assert list(tmp_path.iterdir())==[]
    manifest['provenance']['source_sha256']='old'
    assert not inspect_environment(manifest)['passed']


def test_cli_short_check_runs_tests_only_and_propagates_status(monkeypatch,tmp_path):
    from Experiments.banditbench.cli import main
    observed=[]
    monkeypatch.setattr(pytest,'main',lambda args:observed.append(args) or 1)
    assert main(['check','--out',str(tmp_path/'check.xml')])==1
    assert 'no:cacheprovider' in observed[0] and '--junitxml' in observed[0]






def test_current_micro_manifest_uses_actual_charge_and_one_manual_repetition():
    from Experiments.banditbench.circuit_experiments import generate_circuit_manifest,_request_plan
    m=generate_circuit_manifest('smoke')
    requests=[t for t in m['tasks'] if t['config']['kind']=='request']
    assert requests and len(m['tasks'])==8
    assert all(t['config']['repetitions']==1 for t in m['tasks'])
    assert all(_request_plan(t['config'])['q']==_request_plan(t['config'])['N'] for t in requests)


def test_noise_summary_keeps_each_rate_and_mode_separate(tmp_path,monkeypatch):
    from Experiments.banditbench.manifests import generate
    import Experiments.banditbench.statistics as statistics
    monkeypatch.setattr(statistics,'_plot',lambda *args:{})
    m=generate('noise',lifecycle_d=2,lifecycle_T=1000,noise_trials=1)
    report=statistics.summarize(m,tmp_path/'missing',tmp_path/'summary')
    assert len(report['groups'])==8 and report['status_counts']=={'missing':8}
    assert report['paired_comparisons']==[]
    assert len({r['family'] for r in report['groups']})==8
    assert not (tmp_path/'missing').exists()
    assert all(g['completed_statistics']['mean'] is None for g in report['groups'])


def test_summary_refuses_mixed_quantum_execution_protocols(tmp_path):
    from Experiments.banditbench.statistics import summarize
    m=freeze_tasks([base_config('ball',2,1,1000,'pdr'),base_config('ball',2,1,1000,'pdr',execution_backend='circuit')],[1,1])
    with pytest.raises(ValueError,match='mixed quantum execution/price'):
        summarize(m,tmp_path/'results',tmp_path/'summary')
