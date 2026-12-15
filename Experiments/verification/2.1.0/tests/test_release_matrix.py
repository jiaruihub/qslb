"""Matrix pairing and missing-aware release evidence; no performance trials."""
import csv

import numpy as np
import pytest

from Experiments.banditbench.config import base_config, freeze_tasks, stream
from Experiments.banditbench.coverage import check_coverage
from Experiments.banditbench.manifests import generate
from Experiments.banditbench.statistics import summarize
from Experiments.banditbench.storage import atomic_json


@pytest.fixture
def matrix_preflight(monkeypatch):
    monkeypatch.setattr('Experiments.banditbench.runner.preflight',lambda c:{'definition_ready':True})


def test_fixed_dimension_sparsity_matrix_keeps_instance_pairs(matrix_preflight):
    manifest=generate('sparsity',d=16,s_values=[1,2,4,8],trials=2,T=1000)
    assert len(manifest['tasks'])==48
    assert manifest['metadata']['repetition_policy']['trial_ids']==[0,1]
    assert manifest['metadata']['performance_dimensions']=={'d':16,'s0':[1,2,4,8],'sparsity_bound':[1,2,4,8]}
    for geo in ('cube','ball'):
        for s in (1,2,4,8):
            tasks=[t for t in manifest['tasks'] if t['config']['public']['geometry']==geo
                   and t['config']['instance']['s0']==s and t['trial_id']==0]
            assert len(tasks)==3
            draws=[stream(t['config'],0,'instance').integers(2**30,size=8) for t in tasks]
            assert all(np.array_equal(draws[0],draw) for draw in draws[1:])
            assert len({t['config']['seeds']['run_id'] for t in tasks})==1
            assert {t['config']['backend']['budget_profile'] for t in tasks
                    if t['config']['backend']['backend_id'].startswith('bounded')}=={'qae-source-calls-v1'}


def test_main_and_noise_accept_declared_dimensions_and_rates(matrix_preflight):
    main=generate('main',d=8,s=3,T=1000)
    noise=generate('noise',d=8,s=3,T=1000,noise_trials=2,noise_rates=['0','1/1000'])
    assert len(main['tasks'])==6 and len(noise['tasks'])==8
    assert all(t['config']['public']['d']==8 and t['config']['instance']['s0']==3 for t in main['tasks']+noise['tasks'])
    assert noise['metadata']['noise_rates']==['0','1/1000']
    for task in noise['tasks']:
        assert task['config']['backend']['backend_id']=='bounded-qae-circuit-v1'
        assert task['config']['backend']['noise']['mode']=='per-gate'


@pytest.mark.parametrize('kwargs',[
    {'d':True},{'d':0},{'d':4,'s':5},{'s_values':[]},{'s_values':[1,1]},
    {'s_values':[1,True]},{'d':4,'s_values':[1,8]},
])
def test_invalid_sparsity_design_rejected(kwargs,matrix_preflight):
    with pytest.raises(ValueError):generate('sparsity',**kwargs)


@pytest.mark.parametrize('rates',[[],['0','0.0'],['nan'],['-0.01'],['1.01']])
def test_invalid_noise_design_rejected(rates,matrix_preflight):
    with pytest.raises(ValueError):generate('noise',noise_rates=rates)


def _paired_manifest(trials=2):
    configs=[base_config('ball',4,1,100,method) for method in ('pdr','estc')]
    for c in configs:
        c['resources']['coverage_profile']='sparse-performance'
    return freeze_tasks(configs,[trials,trials],{'suite':'main',
        'repetition_policy':{'trials_per_configuration':trials,'trial_ids':list(range(trials))},
        'expected_methods_by_geometry':{'ball':['pdr','estc']}})


def _endpoint(task,manifest,output,*,stage=True,instance='paired-instance',ledger_regret='10'):
    c=task['config'];T=c['public']['T'];method=c['algorithm']['algo_id']
    quantum=method=='pdr'
    state={'initialization_complete':stage,'extra_remaining':0,'k':1 if stage else 0}
    if not quantum:state={'stage':'commit','numerical':{'lasso':{}}}
    result={'config':c,'config_hash':task['config_hash'],'trial_id':task['trial_id'],
        'provenance':manifest['provenance'],'run_status':'completed_budget_prefix',
        'queries_used':T,'terminal_regret':'10','evaluation':{'instance_id':instance},
        'policy_state':state,'diagnostics':[{'estimator':{'kernel_tv_bound':'0'}}] if quantum else [],
        'ledger':{'T':T,'regret':ledger_regret,'queries_used':T,'segments':[{
            'phase':'detection' if quantum else 'commit','queries':T,'end_t':T,'cumulative_regret':ledger_regret}]}}
    path=output/task['config_hash']/c['algorithm']['variant']/f"{task['trial_id']}.json"
    atomic_json(path,result)
    return path


def test_coverage_separates_missing_budget_stages_and_pairing(tmp_path):
    manifest=_paired_manifest();output=tmp_path/'results'
    for task in manifest['tasks']:
        if task['config']['algorithm']['algo_id']=='estc' and task['trial_id']==1:continue
        _endpoint(task,manifest,output,stage=task['trial_id']!=0)
    report=check_coverage(manifest,output)
    assert report['counts']=={'planned_tasks':4,'normal_budget_endpoints':3,
        'valid_budget_endpoints':3,'observed_target_stages':2,'valid_target_stage_endpoints':2,'missing_tasks':1}
    assert not report['budget_execution_passed'] and not report['stage_coverage_passed']
    assert report['planned_matrix_complete']
    pair=report['completion_matrix'][0]['paired_targets'][0]
    assert pair['planned_pair_trial_ids']==[0,1]
    assert pair['valid_endpoint_pair_trial_ids']==[0]
    assert pair['target_stage_pair_trial_ids']==[]


def test_valid_finite_budget_stage_miss_does_not_fail_execution(tmp_path):
    manifest=_paired_manifest(1);output=tmp_path/'results'
    for task in manifest['tasks']:_endpoint(task,manifest,output,stage=False)
    report=check_coverage(manifest,output)
    assert report['passed'] and report['budget_execution_passed']
    assert not report['stage_coverage_passed']
    assert report['counts']['valid_target_stage_endpoints']==1


def test_coverage_rejects_wrong_accounting_and_unpaired_instances(tmp_path):
    manifest=_paired_manifest(1);output=tmp_path/'results'
    for task in manifest['tasks']:
        _endpoint(task,manifest,output,instance=task['config']['algorithm']['algo_id'])
    report=check_coverage(manifest,output)
    assert report['completion_matrix'][0]['paired_targets'][0]['unverified_instance_pair_trial_ids']==[0]
    _endpoint(manifest['tasks'][0],manifest,output,ledger_regret='11')
    report=check_coverage(manifest,output)
    assert not report['passed']
    assert report['tasks'][0]['evidence_status']=='invalid_endpoint_accounting'


def test_endpoint_table_preserves_missing_sparsity_observations(tmp_path,monkeypatch):
    manifest=_paired_manifest(1);output=tmp_path/'results'
    _endpoint(manifest['tasks'][0],manifest,output,stage=False)
    monkeypatch.setattr('Experiments.banditbench.statistics._plot',lambda *args:{})
    report=summarize(manifest,output,tmp_path/'summary')
    rows={r['method']:r for r in report['endpoint_table']}
    assert rows['pdr']['full_budget_endpoints']==1 and rows['pdr']['target_stage_endpoints']==0
    assert rows['estc']['missing']==1 and rows['estc']['completed_subset_mean_regret'] is None
    assert rows['estc']['all_planned_mean_regret_upper']=='200'
    with (tmp_path/'summary/endpoints.csv').open(newline='',encoding='utf-8') as file:
        assert len(list(csv.DictReader(file)))==2
