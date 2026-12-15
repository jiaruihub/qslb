"""Protocol, atomic-feedback and reporting regression checks."""
import copy
from decimal import Decimal
from fractions import Fraction
import numpy as np
import pytest
from Experiments.banditbench.config import base_config,freeze_tasks,stream,public_view
from Experiments.banditbench.manifests import generate,query_grid
from Experiments.banditbench.classical import warm_parameters,design,popart,draw_histogram
from Experiments.banditbench.runner import run_task
from Experiments.banditbench.storage import load_json
from Experiments.banditbench.trajectory import TrajectoryRecorder


def test_one_trial_default_and_explicit_30_trial_matrix():
    one=generate('main');formal=generate('main',trials=30)
    assert len(one['tasks'])==6 and len(formal['tasks'])==180
    assert {t['trial_id'] for t in one['tasks']}=={0}
    for t in one['tasks']:
        c=t['config']
        assert (c['public']['d'],c['instance']['s0'],c['public']['sparsity_bound'])==(64,2,2)
        assert c['public']['T']==10**16 and c['instance']['dynamic_range_q']=='1'
        assert c['algorithm']['global_delta']==(None if c['algorithm']['algo_id']=='estc' else '1/100')
        assert c['resources']['evaluation_grid']==query_grid(10**16)
        if c['algorithm']['algo_id']=='pb':assert 'sparsity_bound' not in public_view(c)
    assert one['metadata']['diagnostic_only'] and not formal['metadata']['diagnostic_only']
    assert one['registries']['instance_groups']==formal['registries']['instance_groups']


def test_main_methods_share_instance_stream_and_keep_stable_method_ids():
    from Experiments.banditbench.config import METHOD_IDS
    main=generate('main')
    assert METHOD_IDS=={'pb':0,'pdr':1,'estc':3,'warm-popart':4}
    assert main['registries']['methods']==METHOD_IDS
    for geometry in ('cube','ball'):
        selected=[t['config'] for t in main['tasks'] if t['config']['public']['geometry']==geometry]
        draws=[stream(c,0,'instance').integers(0,2**31,10).tolist() for c in selected]
        assert len(selected)==3 and all(x==draws[0] for x in draws)
        assert all(c['seeds']['method_id']==METHOD_IDS[c['algorithm']['variant']] for c in selected)


def test_warm_confidence_changes_entire_length_rule_and_preserves_original_option():
    p=base_config('cube',64,2,10**16,'warm-popart')['public']
    original=warm_parameters(p)
    same=warm_parameters(p,global_delta=Fraction(1,p['T']**2))
    fixed=warm_parameters(p,global_delta='0.01')
    assert original['n0']==same['n0']
    assert fixed['n0']<original['n0']
    assert fixed['delta_P']=='1/200' and fixed['global_delta']=='1/100'
    assert fixed['nA']+fixed['nB']==fixed['n0']


def test_trajectory_fixed_gap_is_exact_and_random_batches_cannot_cross_grid():
    recorder=TrajectoryRecorder(100,[0,1,10,100])
    recorder.charge(0,'0',100,'25','probe',fixed_gap=Decimal('.25'))
    assert [p['regret'] for p in recorder.state['points']]==['0','0.25','2.50','25']
    with pytest.raises(ValueError,match='unrecorded'):
        TrajectoryRecorder(100,[0,1,10,100]).charge(0,'0',100,'25','exploration')


@pytest.mark.parametrize('method',['estc','pb'])
def test_grid_recording_survives_resume_without_early_feedback(tmp_path,method):
    c=base_config('cube',2,1,1000,method)
    c['resources']['evaluation_grid']=[0,1,2,10,100,1000]
    task=freeze_tasks([c],[1])['tasks'][0]
    direct=load_json(run_task(task,tmp_path/'direct')['path'])
    stopped=run_task(task,tmp_path/'resumed',stop_after_batches=2)
    if stopped['run_status'] not in ('completed','completed_budget_prefix'):
        stopped=run_task(task,tmp_path/'resumed',resume=True)
    resumed=load_json(stopped['path'])
    assert resumed['trajectory']==direct['trajectory']
    assert resumed['ledger']==direct['ledger']
    assert [p['t'] for p in direct['trajectory']['points']]==c['resources']['evaluation_grid']
    if method=='estc':
        state=direct['policy_state']
        assert state['histograms']['exploration']['n']==state['parameters']['n1']
        assert state['stage']=='commit'


def test_sparse_pb_budget_validity_does_not_require_dense_commit():
    from Experiments.banditbench.coverage import lifecycle_coverage
    c=base_config('cube',64,2,100,'pb')
    c['resources']['coverage_profile']='sparse-performance'
    truth=[0]*64;truth[3]=.5;truth[19]=-.25
    incumbent=[0]*64;incumbent[3]=1;incumbent[19]=-1
    result={'config':c,'run_status':'completed_budget_prefix','queries_used':100,
        'policy_state':{'stage':'queue','support':[3,19],'incumbent':incumbent},
        'ledger':{'segments':[{'phase':'detection','queries':100}]},'evaluation':{'theta':truth}}
    report=lifecycle_coverage(result)
    assert report['budget_execution_valid'] and report['target_stages_reached']
    assert not report['dense_commit_branch_reached']
    assert report['support_recovery_diagnostic']['support_exact']


@pytest.mark.parametrize('n',[1,3])
def test_all_trials_share_grid_and_single_trial_has_no_inferential_band(tmp_path,n):
    from Experiments.banditbench.storage import atomic_json
    from Experiments.banditbench.statistics import summarize
    configs=[]
    for method in ('pb','estc'):
        c=base_config('cube',64,2,100,method)
        c['resources']['evaluation_grid']=[0,10,100]
        configs.append(c)
    manifest=freeze_tasks(configs,[n,n],{'trajectory_semantics':'prefixes','diagnostic_only':n==1})
    output=tmp_path/'results'
    for task in manifest['tasks']:
        c=task['config'];factor=1 if c['algorithm']['variant']=='pb' else 2
        endpoint=str(10*factor+task['trial_id'])
        result={'config':c,'config_hash':task['config_hash'],'trial_id':task['trial_id'],
            'provenance':manifest['provenance'],'queries_used':100,'run_status':'completed',
            'terminal_regret':endpoint,'ledger':{'T':100,'regret':endpoint,'segments':[]},
            'evaluation':{'instance_id':str(task['trial_id'])},
            'trajectory':{'T_star':100,'grid':[0,10,100],'points':[
                {'t':0,'regret':'0'},{'t':10,'regret':str(factor)},{'t':100,'regret':endpoint}]}}
        atomic_json(output/task['config_hash']/c['algorithm']['variant']/f"{task['trial_id']}.json",result)
    report=summarize(manifest,output,tmp_path/'summary')
    assert len(report['trajectory_groups'])==2
    for row in report['trajectory_groups']:
        assert row['planned_trials']==n
        assert all(p['available']==n for p in row['points'])
        assert (row['points'][-1]['percentile_05'] is None)==(n==1)
    ci=report['paired_trajectory_differences'][0]['points'][-1]['pointwise_95_mean_difference_ci']
    assert (ci is None)==(n==1)
    assert report['crossovers']['status']=='not_applicable_single_fixed_horizon'
    assert (tmp_path/'summary'/'trajectories-main.png').exists()


@pytest.mark.parametrize('noise',[None,{'mode':'per-gate','p1':.001,'p2':.01},
                                  {'mode':'per-oracle','p_oracle':.01}])
def test_lazy_prefix_matches_full_gate_prefix_without_building_tail(noise):
    from Experiments.banditbench.circuits import build_qae_circuit
    full,_=build_qae_circuit(Fraction(5,8),3,noise=noise)
    for limit in (1,2,5):
        lazy,metadata=build_qae_circuit(Fraction(5,8),3,noise=noise,source_call_limit=limit)
        cut=next(i for i,g in enumerate(full['gates']) if g.get('metadata',{}).get('ordinal')==limit)+1
        if cut<len(full['gates']) and full['gates'][cut]['name']=='depolarize':cut+=1
        assert lazy['gates']==full['gates'][:cut]
        assert len(metadata['source_calls'])==limit
        assert sum(metadata['query_counts'].values())==limit
        assert metadata['M']==8 and metadata['unfinished_prefix']


def test_long_windows_checkpoint_children_and_atomic_temporary_files(tmp_path):
    from Experiments.banditbench.evolution import EvolutionStore
    from Experiments.banditbench.storage import atomic_json,load_json,io_path
    folder=tmp_path/('nested-'*12)/('checkpoint-'*7)
    state={};store=EvolutionStore({'gates':[]},{'evolution_dir':str(folder),'evolution_state':state})
    array=np.array([1+0j,0j],dtype=np.complex128)
    store.save(array,0,{'applied':0})
    assert np.array_equal(store.load(array.shape),array)
    target=folder/'result.json'
    atomic_json(target,{'complete':True},shared=True)
    assert load_json(target)=={'complete':True}




def test_manual_check_creates_output_parent_in_a_clean_workspace(tmp_path,monkeypatch):
    import Experiments.banditbench.config as config
    from Experiments.banditbench.cli import main
    root=tmp_path/'clean-workspace'
    monkeypatch.setattr(config,'ROOT',root)
    captured=[]
    monkeypatch.setattr(pytest,'main',lambda argv:captured.append(argv) or 0)
    assert main(['check'])==0
    assert (root/'Experiments/validation/2.1.0').is_dir()
    assert '--basetemp' in captured[0]
