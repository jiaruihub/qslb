"""Persistence scaling and crash windows, without launching experiment batches."""
import copy
from fractions import Fraction
import json
from pathlib import Path
import numpy as np
import pytest

from Experiments.banditbench.config import base_config,freeze_tasks,digest
from Experiments.banditbench.runner import run_task
from Experiments.banditbench.storage import load_json,io_path,atomic_json
from Experiments.banditbench.persistence import CheckpointStore
from Experiments.banditbench.validation import signature


class PowerLoss(BaseException):pass


def minimal_state():
    return {'diagnostics':[],'ledger':{'segments':[]},'rng':{'counter':0},'event_offset':0}


def update(store,state,n):
    state['diagnostics'].append({'request_id':n,'payload':'kept-'+str(n)})
    state['ledger']['segments'].append({'request_id':n,'queries':n})
    state['rng']['counter']=n
    state['event_offset']=store.events.write({'n':n})


def test_small_checkpoint_retains_all_history_and_mutable_last_segment(tmp_path):
    checkpoint=tmp_path/'checkpoint.json';events=tmp_path/'events.jsonl';state=minimal_state()
    store=CheckpointStore(checkpoint,events,{})
    try:
        for n in range(1,51):
            update(store,state,n);store.publish(state)
        state['ledger']['segments'][-1]['queries']+=100
        store.publish(state)
        assert load_json(checkpoint)==state
        raw=load_json(checkpoint,hydrate=False)
        assert raw['diagnostics']==[] and len(raw['ledger']['segments'])==1
        assert checkpoint.stat().st_size<4096
        assert raw['ledger']['segments'][0]['queries']==150
        entries=[json.loads(line) for line in (tmp_path/'checkpoint.history.jsonl').read_text().splitlines()]
        assert sum(row['field']=='diagnostics' for row in entries)==50
        assert sum(row['field']=='ledger.segments' for row in entries)==49
    finally:store.close()


def test_periodic_progress_is_buffered_until_a_consistent_commit(tmp_path,monkeypatch):
    import Experiments.banditbench.persistence as persistence
    clock=[0.];monkeypatch.setattr(persistence.time,'monotonic',lambda:clock[0])
    cp=tmp_path/'checkpoint.json';ep=tmp_path/'events.jsonl';state=minimal_state()
    store=CheckpointStore(cp,ep,{'checkpoint_interval_seconds':10})
    try:
        store.publish(state);original=cp.read_bytes()
        update(store,state,1);clock[0]=9
        assert not store.due() and cp.read_bytes()==original
        clock[0]=10;assert store.due();store.publish(state)
        assert load_json(cp)==state
    finally:store.close()


@pytest.mark.parametrize('window',['history_sync','event_sync','checkpoint_sync','before_publish','after_publish'])
def test_crash_publication_recovers_one_whole_generation(tmp_path,monkeypatch,window):
    import Experiments.banditbench.persistence as persistence
    cp=tmp_path/'checkpoint.json';ep=tmp_path/'events.jsonl';state=minimal_state()
    store=CheckpointStore(cp,ep,{});store.publish(state);old=copy.deepcopy(state)
    update(store,state,1);new=copy.deepcopy(state)
    original_atomic=persistence.atomic_json;original_sync=persistence.os.fsync;syncs=[0]
    def fail_sync(fd):
        syncs[0]+=1
        if syncs[0]=={'history_sync':1,'event_sync':2,'checkpoint_sync':3}.get(window):raise PowerLoss(window)
        return original_sync(fd)
    def fail_atomic(path,value):
        if window=='before_publish':raise PowerLoss(window)
        original_atomic(path,value)
        if window=='after_publish':raise PowerLoss(window)
    with monkeypatch.context() as patch:
        patch.setattr(persistence.os,'fsync',fail_sync)
        patch.setattr(persistence,'atomic_json',fail_atomic)
        with pytest.raises(PowerLoss):store.publish(state)
    store.close()
    restored=load_json(cp);assert restored==(new if window=='after_publish' else old)
    # Simulate buffered/partial records beyond the last committed offsets.
    with ep.open('ab') as stream:stream.write(b'{uncommitted event')
    hp=tmp_path/'checkpoint.history.jsonl'
    with hp.open('ab') as stream:stream.write(b'{uncommitted history')
    assert load_json(cp)==restored
    resumed=CheckpointStore(cp,ep,{},resume=True,event_offset=restored['event_offset'])
    try:
        update(resumed,restored,2);resumed.publish(restored)
        assert load_json(cp)==restored
        assert ep.read_bytes().endswith(b'\n') and hp.read_bytes().endswith(b'\n')
    finally:resumed.close()


def test_corrupt_committed_history_is_rejected(tmp_path):
    cp=tmp_path/'checkpoint.json';ep=tmp_path/'events.jsonl';state=minimal_state()
    store=CheckpointStore(cp,ep,{});update(store,state,1);store.publish(state);store.close()
    hp=tmp_path/'checkpoint.history.jsonl';data=hp.read_bytes()
    hp.write_bytes(data.replace(b'kept-1',b'lost-1'))
    with pytest.raises(ValueError,match='checksum'):load_json(cp)


@pytest.mark.parametrize('geometry',['cube','ball'])
@pytest.mark.parametrize('method',['estc','warm-popart'])
def test_real_classical_T1e16_commit_does_not_make_ten_thousand_snapshots(tmp_path,geometry,method):
    c=base_config(geometry,2,1,10**16,method)
    task=freeze_tasks([c],[1])['tasks'][0];out=run_task(task,tmp_path)
    r=load_json(out['path']);ledger=r['ledger']
    assert r['run_status']=='completed' and r['queries_used']==10**16
    commits=[s for s in ledger['segments'] if s['phase']=='commit']
    assert len(commits)==1 and commits[0]['queries']>10**15
    assert ledger['classical_rounds']==10**16
    assert r['telemetry']['io_bytes']['checkpoint_json']['writes']<25
    assert r['telemetry']['timings']['event_flush_fsync']['calls']<25


def test_huge_nonzero_regret_commit_is_not_filled_with_zero(tmp_path,monkeypatch):
    import Experiments.banditbench.runner as runner
    class FixedAction:
        # Synthetic action tests accounting only, not the PB learning rule.
        state={'stage':'committed','support':[]}
        def next(self):return {'kind':'commit','action':[0.,0.],'phase':'commit'}
    monkeypatch.setattr(runner,'make_policy',lambda *a,**kw:FixedAction())
    c=base_config('cube',2,1,10**16,'pb');task=freeze_tasks([c],[1])['tasks'][0]
    r=load_json(run_task(task,tmp_path)['path'])
    assert Fraction(r['terminal_regret'])==10**16
    assert r['ledger']['ordinary_queries']==10**16 and r['ledger']['actual_estimator_queries']==0
    assert len(r['ledger']['segments'])==1






def test_gate_array_retirement_requires_durable_acknowledgement(tmp_path):
    from Experiments.banditbench.evolution import EvolutionStore,retire_evolution
    state={};ack=[False];resources={'evolution_dir':str(tmp_path),'evolution_state':state,
        'on_evolution_checkpoint':lambda s:ack[0]}
    store=EvolutionStore({'gates':[]},resources);array=np.array([1+0j,0j])
    store.save(array,0,{});first=tmp_path/state['array']['name']
    store.save(array,1,{});second=tmp_path/state['array']['name']
    assert first.exists() and second.exists()
    ack[0]=True;store.save(array,2,{})
    assert not second.exists()
    latest=tmp_path/state['array']['name']
    owner={'evolution':state}
    retire_evolution({**resources,'on_law_ready':lambda:False},owner)
    assert latest.exists()
    retire_evolution({**resources,'on_law_ready':lambda:True},{'evolution':state})
    assert not latest.exists()




def test_noisy_microbenchmark_replays_lost_votes_and_keeps_immutable_law(tmp_path,monkeypatch):
    import Experiments.banditbench.persistence as persistence
    from Experiments.banditbench.circuit_experiments import generate_circuit_manifest,run_circuit_task
    m=generate_circuit_manifest('smoke',{'checkpoint_interval_seconds':3600},noise_mode='per-oracle')
    task=copy.deepcopy(next(t for t in m['tasks'] if t['config']['kind']=='request'
        and t['config']['private_mean']=='1/2' and t['config']['noise']=={'mode':'per-oracle','p_oracle':'0.001'}))
    task['config']['repetitions']=3;h=digest(task['config']);task['config_hash']=h
    task['seed_sequence']=[task['config']['seed_root'],*[int(h[j:j+8],16) for j in range(0,32,8)],2]
    direct=run_circuit_task(task,tmp_path/'direct')
    original=persistence.CheckpointStore.publish
    def lost_publish(self,state):
        if len(state.get('pending_votes',[]))==2:raise PowerLoss('micro vote loss')
        return original(self,state)
    with monkeypatch.context() as patch:
        patch.setattr(persistence.CheckpointStore,'publish',lost_publish)
        with pytest.raises(PowerLoss):run_circuit_task(task,tmp_path/'resumed',stop_after=2)
    cp=tmp_path/'resumed'/h/'checkpoint.json'
    assert load_json(cp)['pending_votes']==[]
    raw=load_json(cp,hydrate=False)
    assert raw['probabilities'] is None and raw['circuit'] is None
    resumed=run_circuit_task(task,tmp_path/'resumed',resume=True)
    a,b=load_json(direct['path']),load_json(resumed['path'])
    for key in ('run_status','queries_used','votes','values','histogram','query_counts','probabilities'):
        assert a[key]==b[key],key
    ca,cb=copy.deepcopy(a['circuit']),copy.deepcopy(b['circuit'])
    ea,eb=ca.pop('export_paths'),cb.pop('export_paths')
    assert ca==cb and ea.keys()==eb.keys()
    paths=('ir','text','unitary_qasm3')
    for key in paths:assert io_path(ea[key]).read_bytes()==io_path(eb[key]).read_bytes()
    assert {k:v for k,v in ea.items() if k not in paths}=={k:v for k,v in eb.items() if k not in paths}
    assert load_json(a['checkpoint'])['rng']==load_json(b['checkpoint'])['rng']


def test_shortened_event_log_cannot_be_silently_extended_on_resume(tmp_path):
    cp=tmp_path/'checkpoint.json';ep=tmp_path/'events.jsonl';state=minimal_state()
    store=CheckpointStore(cp,ep,{});update(store,state,1);store.publish(state);store.close()
    ep.write_bytes(b'')
    with pytest.raises(ValueError,match='shorter'):
        CheckpointStore(cp,ep,{},resume=True,event_offset=state['event_offset'])


def test_checkpoint_cli_parameters_are_positive_and_explicit():
    from Experiments.banditbench.cli import parser,_resources
    args=parser().parse_args(['manifest','--out','unused','--checkpoint-interval-seconds','12','--checkpoint-policy','per-batch'])
    assert _resources(args)['checkpoint_interval_seconds']==12
    assert _resources(args)['checkpoint_policy']=='per-batch'
    for invalid in ('0','none','nan'):
        with pytest.raises(SystemExit):parser().parse_args(['manifest','--out','unused','--checkpoint-interval-seconds',invalid])
