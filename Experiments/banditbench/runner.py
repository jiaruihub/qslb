"""Atomic-feedback executor with complete policy, ledger and RNG checkpoints."""
from __future__ import annotations
import copy
import math
import os
import time
import traceback
from pathlib import Path
from fractions import Fraction
import psutil
from .config import digest, provenance, public_view, stream, validate
from .environment import Environment
from .ledger import Ledger, COUNTS, raw_prefix
from .storage import atomic_json,load_json,TaskLock,EventLog
from .numerical import ResourceLimit,NumericUnresolved
from .telemetry import collect_timings,timed
from .runtime import job_control,session_metadata,exceeds
from .persistence import CheckpointStore

COMPLETE={'completed','completed_budget_prefix'}

def make_policy(c,rng,state=None):
    from .optim import set_resource_check
    set_resource_check(None)
    if Fraction(c['public']['reward_bound'])==0:
        class KnownZero:
            def __init__(self):self.state=state or {'stage':'public_known_zero','theory_applicability':'trivial_public_mean_bound'}
            def next(self,feedback=None):return {'kind':'commit','action':[0.0]*c['public']['d'],'phase':'commit'}
            def accept_final_feedback(self,feedback):pass
        return KnownZero()
    a=copy.deepcopy(c['algorithm']); a['max_precision_bits']=c['resources']['max_precision_bits']
    a['query_budget_profile']=c['backend'].get('budget_profile')
    a['precision_bits_max']=c['resources']['max_precision_bits']
    if a.get('global_delta')=='T^-2':a['global_delta']=f"1/{c['public']['T']**2}"
    if a['algo_id'] in ('estc','warm-popart'):
        from .classical import make_classical_policy
        return make_classical_policy(public_view(c),a,rng,state=state)
    from .policies import make_policy as factory
    return factory(public_view(c),a,rng,state=state)

def request_plan(cmd,c):
    from .qae import plan_qae
    b=copy.deepcopy(c['backend'])
    if cmd.get('alpha_fraction') is not None:b['alpha_fraction']=cmd['alpha_fraction']
    if b['backend_id']=='bounded-qae-circuit-v1':
        from .circuit_estimator import plan_circuit_qae
        return plan_circuit_qae(cmd['epsilon'],cmd['log_alpha'],c['public']['reward_value_bound'],c['public']['sigma_bound'],b)
    return plan_qae(cmd['epsilon'],cmd['log_alpha'],c['public']['reward_value_bound'],c['public']['sigma_bound'],b)

def preflight(c):
    out={'definition_ready':True,'assumptions_status':'see_algorithm_parameters',
         'budget_profile_verified':True,'resource_forecast':{},'parameters':{}}
    try:
        validate(c); p=make_policy(c,stream(c,0,'policy'))
        out['parameters']=getattr(p,'state',{}).get('parameters',{})
        out['parameters'].update({k:p.state[k] for k in ('e',) if k in p.state})
        if 'theory_applicability' in out['parameters']:out['assumptions_status']=out['parameters']['theory_applicability']
        cmd=p.next()
        if cmd['kind']=='estimate':
            plan=request_plan(cmd,c); out['first_request']=plan
            out['budget_profile_verified']=plan['N']<=plan['q']
            out['resource_forecast']={'first_feedback_budget_feasible':plan['q']<=c['public']['T'],
                'qpe_feasible':not exceeds(c['resources'],'max_qpe_resolution',plan['M']),
                'votes_feasible':not exceeds(c['resources'],'max_votes',plan['R'])}
            if c['backend']['backend_id']=='bounded-qae-circuit-v1':
                from .coverage import circuit_forecast
                out['resource_forecast']['circuit']=circuit_forecast(plan,c['resources'],c['backend'].get('noise'))
                out['resource_forecast']['gate_numerics_guarantee']=plan['gate_numerics_guarantee']
        elif cmd['kind']=='explore': out['resource_forecast']={'first_block_budget_feasible':cmd['n']<=c['public']['T']}
        out['complete_lifecycle_forecast']='adaptive / conditional; not certified by initial-request feasibility'
    except Exception as e:
        out.update(definition_ready=False,preflight_status=getattr(e,'run_status','not_applicable'),reason=str(e))
    return out

def run_task(task,output,*,resume=False,rerun_failed=False,stop_after_batches=None,expected_source=None,recover_lock=False,session_seconds=None):
    c=copy.deepcopy(task['config']); validate(c)
    if task.get('config_hash')!=digest(c): raise ValueError('manifest config hash mismatch')
    trial=int(task['trial_id']); name=c['algorithm']['variant']; base=Path(output)/digest(c)/name
    resultpath=base/f'{trial}.json'; checkpoint=base/f'{trial}.checkpoint.json'
    logpath=base/f'{trial}.events.jsonl'; lockpath=base/f'{trial}.lock'
    prov=provenance()
    if expected_source and expected_source!=prov['source_sha256']: raise ValueError('manifest source hash differs; regenerate manifest before execution')
    if resultpath.exists():
        existing=load_json(resultpath)
        if existing['run_status'] in COMPLETE and existing.get('provenance')==prov:return {'path':str(resultpath),'run_status':'skipped_completed'}
        if existing['run_status'] in COMPLETE and not rerun_failed:raise ValueError('completed output has different source/software/platform; use --rerun-failed to restart')
        if not (resume or rerun_failed):return {'path':str(resultpath),'run_status':'skipped_failed_use_resume_or_rerun_failed'}
    if recover_lock and lockpath.exists():
        import socket
        try:token=load_json(lockpath)
        except (ValueError,OSError):token={}
        if token.get('hostname')==socket.gethostname() and psutil.pid_exists(token['pid']) and abs(psutil.Process(token['pid']).create_time()-token['process_started'])<.01:
            raise ValueError('refusing to remove a live same-host task lock')
        lockpath.unlink()
    with TaskLock(lockpath), collect_timings() as timings, job_control(session_seconds) as check_job:
        saved=load_json(checkpoint) if (resume and checkpoint.exists() and not rerun_failed) else None
        timings.restore(saved.get('telemetry') if saved else None)
        if saved and (saved['config_hash']!=digest(c) or saved['provenance']['source_sha256']!=prov['source_sha256']):
            raise ValueError('checkpoint configuration/source mismatch; restart from fixed seed with --rerun-failed')
        if saved and any(saved['provenance'].get(k)!=prov.get(k) for k in ('python','packages','platform')):
            raise ValueError('checkpoint software/platform differs; restart from fixed seed and compare certificates across platforms')
        prng=stream(c,trial,'policy'); frng=stream(c,trial,'feedback'); irng=stream(c,trial,'instance')
        env=Environment(c['instance'],c['public'],irng,theta=saved['evaluation']['theta'] if saved else None)
        ledger=Ledger(c['public']['T'],saved['ledger'] if saved else None)
        state=saved or {'schema_version':1,'config_hash':digest(c),'task_id':task.get('task_id'),
              'trial_id':trial,'config':c,'provenance':prov,'policy':None,'pending':None,'feedback':None,
              'request_counter':0,'event_offset':0,'elapsed_seconds':0,'cpu_seconds':0,'evaluation':env.evaluation(),
              'preflight':None,'diagnostics':[]}
        from .trajectory import TrajectoryRecorder
        trajectory=TrajectoryRecorder(c['public']['T'],c['resources'].get('evaluation_grid',[]),state.get('trajectory'))
        state['trajectory']=trajectory.state
        if saved:
            prng.bit_generator.state=saved['rng']['policy']; frng.bit_generator.state=saved['rng']['feedback']; irng.bit_generator.state=saved['rng']['instance']
        store=CheckpointStore(checkpoint,logpath,c['resources'],resume=bool(saved),event_offset=state['event_offset'])
        policy=None;log=store.events;start=time.monotonic();cpu=time.process_time()
        elapsed0=state['elapsed_seconds']; cpu0=state['cpu_seconds']; batches=0
        state.pop('exception',None)
        state.setdefault('execution_sessions',[]).append(session_metadata(session_seconds))

        def save(event=None,*,force=False):
            if event:state['event_offset']=log.write(event)
            important=event is not None and event.get('event')!='charged_batch'
            if not store.due(force or important):return False
            state['ledger']=ledger.state
            if policy is not None:
                with timed('checkpoint_policy_copy'):
                    state['policy']=copy.deepcopy(policy.state)
            state['rng']={'policy':prng.bit_generator.state,'feedback':frng.bit_generator.state,'instance':irng.bit_generator.state}
            state['elapsed_seconds']=elapsed0+time.monotonic()-start; state['cpu_seconds']=cpu0+time.process_time()-cpu
            state['telemetry']=timings.snapshot()
            return store.publish(state)

        last_rss=[float('-inf')]
        def check():
            check_job()
            now=time.monotonic()
            if exceeds(c['resources'],'wall_seconds',now-start):raise ResourceLimit('wall_seconds')
            if now-last_rss[0]>=float(c['resources'].get('resource_check_interval_seconds',.25)):
                last_rss[0]=now;rss=psutil.Process().memory_info().rss
                timings.peak_rss_bytes=max(timings.peak_rss_bytes,rss)
                if exceeds(c['resources'],'memory_bytes',rss):raise ResourceLimit('memory_bytes')
            cap=c['resources'].get('max_phases')
            if cap is not None and policy is not None and policy.state.get('k',0)>=cap:raise ResourceLimit('max_phases')

        def after_batch():
            nonlocal batches
            save({'event':'charged_batch','t':ledger.state['queries_used'],'request':state['request_counter']})
            batches+=1
            if not ledger.remaining:return
            if stop_after_batches is not None and batches>=stop_after_batches:raise ResourceLimit('controlled_interruption')
            check()

        def charge(n,cmd,counts=None,*,classical=False,ordinary=False,regret=None):
            start_t=ledger.state['queries_used'];start_regret=ledger.state['regret']
            gap=None if regret is not None else env.gap(cmd['action'])
            ledger.charge(n,cmd.get('phase','unspecified'),gap=gap,
                regret=regret,counts=counts,classical=classical,ordinary=ordinary,
                request_id=state['request_counter'],action=cmd.get('action'))
            trajectory.charge(start_t,start_regret,n,ledger.state['regret'],cmd.get('phase','unspecified'),fixed_gap=gap)

        def gate_resources(req,prefix=False):
            key='prefix_evolution' if prefix else 'evolution'
            owner=req if prefix else req['qae_state']
            return {**c['resources'],'check':check,
                    'artifact_dir':str(base/'gate-laws'),
                    'evolution_dir':str(base/f'{trial}.evolution'),
                    'evolution_state':owner.setdefault(key,{}) if prefix else owner.get(key,{}),
                    'on_evolution_checkpoint':lambda e:save({'event':'evolution_checkpoint','next_gate':e['next_gate_index']}),
                    'on_law_ready':lambda:save({'event':'gate_law_published'})}

        status='implementation_error'; reason=None
        try:
            policy=make_policy(c,prng,state=state['policy'])
            policy.resources={**c['resources'],'check':check}
            if state['preflight'] is None:state['preflight']=preflight(c)
            save({'event':'resumed' if saved else 'started'})
            while True:
                if ledger.remaining:check()
                if state['pending'] is None:
                    # Accept delivered data independently from potentially long
                    # numerical work selecting the next action. This boundary
                    # prevents a resumed fit from accepting the same data twice.
                    if state['feedback'] is not None:
                        policy.accept_final_feedback(state['feedback']);state['feedback']=None
                        save({'event':'feedback_consumed'})
                    if not ledger.remaining:status='completed';break
                    cmd=policy.next()
                    state['request_counter']+=1
                    state['pending']={'command':copy.deepcopy(cmd),'stage':'planned','charged':0}
                    save({'event':'request_frozen','request':state['request_counter'],'command':cmd})
                req=state['pending']; cmd=req['command']; kind=cmd['kind']
                if kind=='done':
                    if ledger.remaining:raise ValueError('policy ended before budget without explicit fallback')
                    status='completed'; break
                if kind=='commit':
                    # Feedback has ended. The fixed-action tail is one exact
                    # ledger segment, independently of T/exploration chunking.
                    n=ledger.remaining
                    if not n:status='completed';break
                    counts={k:0 for k in COUNTS}; counts['forward_uncontrolled']=n
                    # Playing a committed action is an ordinary reward call, not a QAE construction.
                    isclassical=not c['backend']['backend_id'].startswith('bounded')
                    charge(n,cmd,counts if not isclassical else None,classical=isclassical,ordinary=not isclassical)
                    req['charged']+=n; after_batch(); continue
                if kind=='explore':
                    from .classical import merge_histograms
                    left=cmd['n']-req['charged']
                    if left and ledger.remaining:
                        n=min(left,ledger.remaining,c['resources']['ledger_chunk'],
                              trajectory.next_boundary(ledger.state['queries_used'])-ledger.state['queries_used'])
                        h=env.histogram(n,cmd['design'],frng,{**c['resources'],'check':check},req.setdefault('batch_draw_state',{}),action_rng=prng)
                        req.pop('batch_draw_state',None)
                        req['histogram']=merge_histograms(req.get('histogram'),h)
                        dr=env.histogram_gap(h,cmd['design']); charge(n,cmd,classical=True,regret=dr)
                        req['charged']+=n; after_batch();continue
                    if left:
                        status='completed_budget_prefix';reason='unfinished_classical_exploration';break
                    state['feedback']={'completed':True,'histogram':req['histogram']}
                    state['pending']=None;save({'event':'block_delivered','n':cmd['n']});continue
                if kind!='estimate':raise ValueError('unknown command kind '+kind)
                if 'plan' not in req:
                    req['plan']=request_plan(cmd,c);req['qae_state']={};save()
                plan=req['plan']; q=int(plan['q']); backend=c['backend']['backend_id']
                if req['stage']=='planned' and ledger.remaining<q-req['charged']:
                    if backend=='bounded-qae-circuit-v1':
                        from .circuit_estimator import sample_circuit_qae,execute_unmeasured_prefix
                        n=ledger.remaining;price=2*plan['M']-1
                        raw=min(n,max(0,plan['N']-req['charged']))
                        full=(req['charged']+raw)//price if plan['M'] else 0
                        before_votes=req['charged']
                        def prefix_vote(count,s):
                            req['qae_state']=s
                            charge(count,cmd,dict(zip(COUNTS,(1,0,plan['M']-1,plan['M']-1))))
                            req['charged']+=count;after_batch()
                        if full>req['qae_state'].get('completed_votes',0):
                            sample_circuit_qae(plan,env.probability(cmd['action']),frng,
                                {**gate_resources(req),'on_vote':prefix_vote,
                                 'budget_vote_limit':full},req['qae_state'])
                        remainder=raw-(req['charged']-before_votes)
                        if remainder:
                            req['physical_prefix']=execute_unmeasured_prefix(plan,env.probability(cmd['action']),
                                remainder,gate_resources(req,prefix=True))
                            before=raw_prefix(req['charged'],plan['M'],plan['R'])
                            after=raw_prefix(req['charged']+remainder,plan['M'],plan['R'])
                            charge(remainder,cmd,{k:after[k]-before[k] for k in COUNTS})
                            req['charged']+=remainder
                        req.update(stage='budget_exhausted',prefix_execution='physical_gate_prefix')
                        save({'event':'budget_prefix','queries':n,'feedback_delivered':False,
                              'physical_prefix':req.get('physical_prefix')})
                        status='completed_budget_prefix';reason='undelivered_gate_estimate';break
                    n=ledger.remaining
                    raw=min(n,max(0,plan['N']-req['charged']))
                    before=raw_prefix(req['charged'],plan['M'],plan['R']);after=raw_prefix(req['charged']+raw,plan['M'],plan['R'])
                    counts={k:after[k]-before[k] for k in COUNTS}
                    if raw:charge(raw,cmd,counts)
                    req.update(charged=req['charged']+n,stage='budget_exhausted',prefix_execution='ledger-equivalent')
                    save({'event':'budget_prefix','queries':n,'feedback_delivered':False})
                    status='completed_budget_prefix';reason='undelivered_estimate';break
                if req['stage']=='planned':
                    if backend=='bounded-qae-circuit-v1':
                        from .circuit_estimator import sample_circuit_qae as sample_qae
                    else:
                        from .qae import sample_qae
                    def on_vote(n,s):
                        req['qae_state']=s
                        M=plan['M'];cnt=dict(zip(COUNTS,(1,0,M-1,M-1)))
                        charge(n,cmd,cnt);req['charged']+=n;after_batch()
                    resources=(gate_resources(req) if backend=='bounded-qae-circuit-v1' else {**c['resources'],'check':check})
                    value,diagnostics=sample_qae(plan,env.probability(cmd['action']),frng,
                         resources={**resources,'on_vote':on_vote},state=req['qae_state'])
                    req.update(value=value,diagnostics=diagnostics,stage='ready');save()
                if req['stage']=='ready':
                    if req['charged']!=q:raise ValueError('QAE source-call charge mismatch')
                    req['stage']='delivered'
                if req['stage']=='delivered':
                    if req['charged']!=q:raise ValueError('feedback before full charge')
                    ledger.state['completed_qme_calls']+=1
                    # Private evaluation diagnostics are never placed in feedback.
                    true_mu=2*env.H*env.probability(cmd['action'])-env.H
                    state['diagnostics'].append({'request_id':state['request_counter'],'plan':plan,
                        'estimator':req['diagnostics'],'policy_action_certificate':cmd.get('action_arithmetic'),
                        'evaluation_absolute_error':float(abs(Fraction(req['value'])-true_mu))})
                    state['feedback']={'completed':True,'value':req['value']}
                    state['pending']=None;save({'event':'estimate_delivered','q':q});continue
        except Exception as e:
            status=getattr(e,'run_status',None) or ('resource_censored' if isinstance(e,MemoryError) else 'numerically_unresolved' if e.__class__.__name__=='PolicyNumericalError' else 'implementation_error')
            if isinstance(e,ValueError) and any(s in str(e) for s in ('undefined','proof condition')): status='not_applicable'
            reason=str(e)
            state['exception']={'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()}
            if getattr(e,'details',None):
                state['exception']['numerical_details']=copy.deepcopy(e.details)
        finally:
            try:save({'event':'stopped','run_status':status,'reason':reason},force=True)
            finally:store.close()
        ledger.validate()
        result={'schema_version':1,'task_id':task.get('task_id'),'trial_id':trial,'config_hash':digest(c),
            'config':c,'provenance':prov,'run_status':status,'censoring_reason':reason,
            'queries_used':ledger.state['queries_used'],'terminal_regret':ledger.state['regret'] if status in COMPLETE else None,
            'regret_bounds':ledger.bounds(c['public']['reward_bound']),'ledger':ledger.state,
            'evaluation':env.evaluation(),'policy_state':policy.state if policy else None,'pending_request':state['pending'],
            'trajectory':trajectory.state,
            'theory_applicability':policy.state.get('theory_applicability',policy.state.get('parameters',{}).get('theory_applicability','quantum guarantee conditional on declared interface/assumptions')) if policy else 'definition_not_ready',
            'preflight':state['preflight'],'diagnostics':state['diagnostics'],
            'elapsed_seconds':state['elapsed_seconds'],'cpu_seconds':state['cpu_seconds'],
            'telemetry':timings.snapshot(),
            'execution_sessions':state['execution_sessions'],
            'continuation_available':status not in COMPLETE,
            'simulation_mode':'self-written-gate-evolution-and-batch-ledger' if c['backend']['backend_id']=='bounded-qae-circuit-v1' else 'exact-distribution-and-batch-ledger',
            'circuit_resources':None,'checkpoint':str(checkpoint)}
        if 'exception' in state:result['exception']=state['exception']
        if c['backend']['backend_id']=='bounded-qae-circuit-v1':
            result['theory_applicability']=('conditional_on_original_algorithm_assumptions; certified_noiseless_QME_interface'
                if c['backend'].get('arithmetic_mode')=='gate-certified' else
                'diagnostic_gate_numerics_or_noise; original noiseless guarantee not certified')
            result['circuit_resources']=[d['estimator'].get('circuit') for d in state['diagnostics'] if d['estimator'].get('circuit')]
        from .coverage import lifecycle_coverage
        result['coverage']=lifecycle_coverage(result)
        atomic_json(resultpath,result)
        return {'path':str(resultpath),'run_status':status,'queries_used':result['queries_used'],'reason':reason}
