"""Independent gate-level QAE microbenchmarks and noise sweeps.

The Born law is obtained by evolving an actual basis-gate circuit. Reusing that
law for independent measurements reduces classical work only: every repetition,
inverse/controlled oracle call is charged. Floating gate evolution
is diagnostic numerical validation, not a rigorous tiny-TV certificate.
"""
from __future__ import annotations
from collections import Counter
from fractions import Fraction
import copy
import math
import os
from pathlib import Path
import time
import traceback

import numpy as np
import psutil
from scipy.stats import beta

from .config import digest, provenance, resource_spec
from .numerical import NumericUnresolved, ResourceLimit, rational
from .qae import _decode
from .storage import atomic_json, load_json, TaskLock, EventLog
from .runtime import exceeds,job_control,session_metadata
from .persistence import CheckpointStore,MICRO_FIELDS

BACKEND_ID = 'bounded-qae-circuit-v1'
COUNTS = ('forward_uncontrolled', 'inverse_uncontrolled', 'forward_controlled', 'inverse_controlled')
def _request_plan(config):
    if config.get('budget_profile')!='qae-source-calls-v1':raise ValueError('unsupported QAE source-call price')
    if config['kind'] == 'request':
        from .circuit_estimator import plan_circuit_qae
        alpha = Fraction(config['alpha'])
        return plan_circuit_qae(config['epsilon'], str(math.log(float(alpha))), config['H'],
            config['sigma_bound'], {'alpha_fraction':[alpha.numerator,alpha.denominator],
              'backend_id':BACKEND_ID,'arithmetic_mode':'gate-floating-diagnostic','noise':config['noise'],
              'budget_profile':config['budget_profile']})
    if config['kind']!='kernel':raise ValueError('unknown circuit experiment kind')
    M = 2**int(config['phase_qubits']); n = 2*M-1
    return {'M':M, 'R':1, 'N':n, 'q':n,
            'H':config['H'], 'epsilon':'1e-10', 'per_vote_queries':n,
            'backend_id':BACKEND_ID, 'experiment_kind':'kernel-only',
            'statistical_guarantee':'none; fixed register kernel validation',
            'decoder_absolute_error_budget':'2.5e-11'}


def generate_circuit_manifest(profile='smoke', resources=None,*,budget_profile='qae-source-calls-v1',
                              noise_mode='per-gate',repetitions=1):
    """Primary gate-noise grid; manual default is one repetition per config."""
    if profile not in ('smoke','full','requests'): raise ValueError('profile must be smoke, full or requests')
    if budget_profile!='qae-source-calls-v1':raise ValueError('unsupported QAE source-call price')
    if noise_mode not in ('per-gate','per-oracle','both'):raise ValueError('unknown noise mode')
    if type(repetitions) is not int or repetitions<1:raise ValueError('positive repetition count required')
    from .circuits import COMPILER_ID
    root=2026102601 if profile=='smoke' else 2026102602
    res = {**resource_spec('formal'),'request_wall_seconds':None, **(resources or {})}
    means = ('0','1/2') if profile == 'smoke' else ('-1/2','0','1/2')
    bits = (4,) if profile == 'smoke' else (4,6,8)
    requests = (('0.5','0.1'),) if profile == 'smoke' else (('0.5','0.1'),('0.25','0.01'))
    rates = ('0','0.001') if profile == 'smoke' else ('0','0.0001','0.001','0.01')
    configs=[]
    for mu in means:
        settings = ([] if profile=='requests' else [('kernel',b,None,None) for b in bits]) + [('request',None,e,a) for e,a in requests]
        for kind,b,e,a in settings:
            for mode in (('per-gate','per-oracle') if noise_mode=='both' else (noise_mode,)):
                for rate in rates:
                    noise = {'mode':mode}
                    if mode == 'per-gate': noise.update(p2=rate,p1=str(Fraction(rate)/10))
                    else: noise['p_oracle']=rate
                    c = {'kind':kind,'backend_id':BACKEND_ID,'private_mean':mu,'H':'2',
                         'sigma_bound':'2','phase_qubits':b,'epsilon':e,'alpha':a,
                         'repetitions':repetitions,'noise':noise,'resources':copy.deepcopy(res),
                         'seed_root':root,
                         'compiler':{'compiler_id':COMPILER_ID,'basis_gates':['rz','sx','x','cx'],
                                     'optimization_level':1,'compilation_seed':17,'coupling':'all-to-all'},
                         'arithmetic_mode':'gate-floating-diagnostic','budget_profile':budget_profile}
                    plan=_request_plan(c);c['phase_qubits']=plan['M'].bit_length()-1
                    configs.append(c)
    configs.sort(key=digest)
    tasks=[]
    for c in configs:
        h=digest(c)
        seed=[root,*[int(h[j:j+8],16) for j in range(0,32,8)],2]
        tasks.append({'task_id':len(tasks),'config_hash':h,'config':c,
                      'seed_sequence':seed,'plan':_request_plan(c)})
    return {'schema_version':1,'kind':'gate-circuit-noise-experiments','profile':profile,
            'provenance':provenance(),'tasks':tasks,'noise_mode':noise_mode,
            'manual_execution_only':True,'single_repetition_descriptive_only':repetitions==1,
            'experiment_scope':'complete-estimator-requests' if profile=='requests' else 'diagnostic-kernels-and-requests',
            'repetition_unit':'one complete median-amplified estimator request; kernel tasks are one QPE vote',
            'numerical_status':'floating gate evolution; no rigorous end-to-end TV bound',
            'noise_convention':'D_p(rho)=(1-p)rho+p I/2^k; ideal measurement/reset',
            'shot_simulation':'one gate evolution per task; independently sample full represented Born law',
            'seed_rule':'PCG64 SeedSequence(config hash words, fixed profile root); no scheduler IDs'}


def analytic_kernel(p, M):
    """Small-register reference only; this does not generate circuit outputs."""
    theta=math.asin(math.sqrt(float(p)))
    k=np.arange(M,dtype=float)
    result=np.zeros(M)
    for phase in (2*theta,-2*theta):
        wrapped=(phase-2*np.pi*k/M+np.pi)%(2*np.pi)-np.pi
        z=wrapped/(2*np.pi)
        result+=.5*(np.sinc(M*z)/np.sinc(z))**2
    return result/result.sum()


def _interval(k,n):
    return [0.0 if k==0 else float(beta.ppf(.025,k,n-k+1)),
            1.0 if k==n else float(beta.ppf(.975,k+1,n-k))]


def _metrics(config, values):
    planned=int(config['repetitions']);n=len(values);mu=Fraction(config['private_mean'])
    errors=[Fraction.from_float(float(v))-mu for v in values]
    missing=planned-n;bound=Fraction(config['H'])+abs(mu)
    answer={'planned_repetitions':planned,'completed_repetitions':n,'unfinished_repetitions':missing,
            'selection':'completed requests only; censored repetitions are not zero-filled',
            'bias_completed':float(sum(errors,Fraction(0))/n) if n else None,
            'rmse_completed':math.sqrt(float(sum((e*e for e in errors),Fraction(0))/n)) if n else None,
            'median_completed':float(np.median(values)) if n else None,
            'mean_error_all_planned_bounds':[str((sum(errors,Fraction(0))-bound*missing)/planned),
                                              str((sum(errors,Fraction(0))+bound*missing)/planned)]}
    if config['kind']=='request':
        eps=Fraction(config['epsilon']);failures=sum(abs(e)>eps for e in errors)
        answer.update(external_epsilon=config['epsilon'],requested_alpha=config['alpha'],
            failures=failures,failure_frequency_completed=failures/n if n else None,
            failure_frequency_binomial_95_interval=_interval(failures,n) if n else None,
            failure_frequency_all_planned_bounds=[failures/planned,(failures+missing)/planned],
            noisy_theorem_status='not covered by noiseless QAE guarantee')
    else:answer.update(failures=None,failure_frequency_completed=None,
                      noisy_theorem_status='kernel-only; no epsilon/alpha guarantee requested')
    return answer


def run_circuit_task(task,output,*,resume=False,rerun_failed=False,expected_source=None,stop_after=None,session_seconds=None,recover_lock=False):
    """Run one noise point; stop_after interrupts after new accepted vote draws."""
    config=copy.deepcopy(task['config']);h=digest(config)
    if h!=task['config_hash']:raise ValueError('circuit config hash mismatch')
    seed=[config['seed_root'],*[int(h[j:j+8],16) for j in range(0,32,8)],2]
    if task.get('seed_sequence')!=seed:raise ValueError('circuit task seed does not match its frozen configuration')
    if int(config['repetitions'])<1:raise ValueError('positive repetition count required')
    if stop_after is not None and int(stop_after)<1:raise ValueError('stop_after must be positive')
    folder=Path(output)/h;result_path=folder/'result.json';checkpoint=folder/'checkpoint.json'
    current=provenance()
    if expected_source and expected_source!=current['source_sha256']:raise ValueError('circuit manifest source changed; regenerate it')
    if result_path.exists():
        old=load_json(result_path)
        if old['run_status']=='completed' and old['provenance']==current:
            return {'path':str(result_path),'run_status':'skipped_completed'}
        if not (resume or rerun_failed):return {'path':str(result_path),'run_status':'skipped_failed_use_resume_or_rerun_failed'}
    folder.mkdir(parents=True,exist_ok=True)
    if recover_lock:
        from .storage import recover_task_lock
        recover_task_lock(folder/'task.lock')
    with TaskLock(folder/'task.lock'), job_control(session_seconds) as check_job:
        state=load_json(checkpoint) if resume and checkpoint.exists() and not rerun_failed else None
        if state and (state['config_hash']!=h or state['provenance']!=current or state.get('seed_sequence')!=seed):
            raise ValueError('circuit checkpoint source/software/config changed; restart with --rerun-failed')
        plan=_request_plan(config);M,R=plan['M'],plan['R']
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(task['seed_sequence'])))
        if state is None:
            state={'schema_version':1,'config_hash':h,'config':config,'provenance':current,
                   'task_id':task['task_id'],'plan':plan,'elapsed_seconds':0.0,
                   'seed_sequence':seed,
                   'cpu_seconds':0.0,'completed_repetitions':0,'votes':[],
                   'pending_votes':[],'pending_uniform':{},'values':[],
                   'histogram':[0]*M,'total_votes':0,'queries_used':0,
                   'actual_estimator_queries':0,
                   'query_counts':dict.fromkeys(COUNTS,0),'event_index':0,'event_offset':0}
        else:rng.bit_generator.state=state['rng']
        state.pop('exception',None)
        state.setdefault('execution_sessions',[]).append(session_metadata(session_seconds))
        store=CheckpointStore(checkpoint,folder/'events.jsonl',config['resources'],
            resume=resume and checkpoint.exists() and not rerun_failed,
            event_offset=state.get('event_offset',0),fields=MICRO_FIELDS)
        log=store.events
        start=time.monotonic();cpu_start=time.process_time()
        elapsed0=state['elapsed_seconds'];cpu0=state['cpu_seconds'];new_votes=0
        request_started=time.monotonic();request_elapsed0=state.get('request_elapsed_seconds',0.0)
        def save(event,*,force=False):
            state['event_index']+=1;state['last_event']=event
            state['event_offset']=log.write({'event':event,'index':state['event_index'],
                'queries_used':state['queries_used'],'completed_repetitions':state['completed_repetitions']})
            if not store.due(force or event!='charged_vote'):return False
            state['elapsed_seconds']=elapsed0+time.monotonic()-start
            state['cpu_seconds']=cpu0+time.process_time()-cpu_start
            state['request_elapsed_seconds']=request_elapsed0+time.monotonic()-request_started
            state['rng']=rng.bit_generator.state
            return store.publish(state)
        last_rss=[float('-inf')]
        def check():
            check_job();now=time.monotonic()
            if exceeds(config['resources'],'wall_seconds',now-start):raise ResourceLimit('wall_seconds')
            if exceeds(config['resources'],'request_wall_seconds',now-request_started,120):
                raise ResourceLimit('request_wall_seconds')
            if now-last_rss[0]>=float(config['resources'].get('resource_check_interval_seconds',.25)):
                last_rss[0]=now
                if exceeds(config['resources'],'memory_bytes',psutil.Process().memory_info().rss):raise ResourceLimit('memory_bytes')
        resources={**config['resources'],'check':check,'export_path':str((folder/'circuit').resolve()),
                   'evolution_dir':str(folder/'evolution'),'evolution_state':state.setdefault('evolution',{}),
                   'on_evolution_checkpoint':lambda e:save('evolution_checkpoint')}
        status='implementation_error';reason=None
        try:
            if exceeds(config['resources'],'max_phase_qubits',config['phase_qubits']):raise ResourceLimit('max_phase_qubits')
            if 'probabilities' not in state:
                from .circuits import probability_distribution
                p=(Fraction(config['private_mean'])+Fraction(config['H']))/(2*Fraction(config['H']))
                probabilities,metadata=probability_distribution(p,config['phase_qubits'],noise=config['noise'],resources=resources)
                if config['kind']=='request':
                    encoding=metadata.get('source_encoding_probability_error_upper')
                    if encoding is None:raise NumericUnresolved('missing finite-angle source encoding certificate')
                    if 2*Fraction(config['H'])*rational(encoding)>Fraction(config['epsilon'])/4:
                        raise NumericUnresolved('finite-angle source bias exceeds epsilon/4 budget')
                probabilities=np.asarray(probabilities,dtype=float)
                if probabilities.shape!=(M,) or not np.all(np.isfinite(probabilities)) or np.any(probabilities<0):
                    raise NumericUnresolved('invalid gate-evolved Born probabilities')
                mass=float(np.sum(probabilities))
                if abs(mass-1)>1e-8:raise NumericUnresolved('gate-evolved probability mass differs materially from one')
                reference=analytic_kernel(p,M)
                state.update(probabilities=probabilities.tolist(),circuit=metadata,
                    reference_kernel=reference.tolist(),probability_mass=mass,
                    distance_from_noiseless_kernel={'L1':float(np.sum(abs(probabilities/mass-reference))),
                        'TV':float(np.sum(abs(probabilities/mass-reference))/2),
                        'max_absolute':float(np.max(abs(probabilities/mass-reference))),
                        'interpretation':'floating comparison, not rigorous numerical certificate'})
            if 'decoded_values' not in state:
                state['decoded_values']=[_decode(plan,k,resources)[0] for k in range(M)]
            if state.get('evolution') or 'probabilities' not in store.constants:
                from .evolution import retire_evolution
                retire_evolution({**resources,'on_law_ready':lambda:save('gate_distribution_ready')},state)
            else:state.pop('evolution',None)
            from .circuit_estimator import sample_born
            while state['completed_repetitions']<int(config['repetitions']):
                check()
                while len(state['pending_votes'])<R:
                    check()
                    k=sample_born(state['probabilities'],rng,resources,state.setdefault('pending_uniform',{}))
                    state['pending_uniform']={};state['pending_votes'].append(k);state['histogram'][k]+=1
                    state['total_votes']+=1;state['queries_used']+=2*M-1;state['actual_estimator_queries']+=2*M-1
                    state['query_counts']['forward_uncontrolled']+=1
                    state['query_counts']['forward_controlled']+=M-1
                    state['query_counts']['inverse_controlled']+=M-1
                    save('charged_vote');new_votes+=1
                    if stop_after is not None and new_votes>=int(stop_after):raise ResourceLimit('controlled_interruption')
                value=sorted(state['decoded_values'][k] for k in state['pending_votes'])[R//2]
                state['values'].append(value);state['votes'].append(list(state['pending_votes']))
                state['pending_votes']=[];state['completed_repetitions']+=1
                request_started=time.monotonic();request_elapsed0=0.0;state['request_elapsed_seconds']=0.0
                save('request_delivered')
            status='completed'
        except Exception as error:
            status='resource_censored' if isinstance(error,MemoryError) else getattr(error,'run_status','implementation_error');reason=str(error)
            state['exception']={'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()}
        finally:
            try:save('stopped',force=True)
            finally:store.close()
        assert sum(state['query_counts'].values())==state['queries_used']
        assert state['actual_estimator_queries']==state['queries_used']
        assert state['queries_used']==state['completed_repetitions']*plan['q']+len(state['pending_votes'])*(2*M-1)
        metadata=state.get('circuit',{});vote_gates=metadata.get('compiled_gate_counts_per_vote',metadata.get('compiled_gate_counts',{}))
        gates={key:state['total_votes']*int(value) for key,value in vote_gates.items()}
        noise_mode=config['noise']['mode']
        noise_locations=(state['queries_used'] if noise_mode=='per-oracle' else sum(gates.values()) if noise_mode=='per-gate' else 0)
        result={'schema_version':1,'task_id':task['task_id'],'config_hash':h,'config':config,
                'seed_sequence':seed,
                'provenance':current,'run_status':status,'censoring_reason':reason,'plan':plan,
                'execution_sessions':state['execution_sessions'],'continuation_available':status!='completed',
                'metrics':_metrics(config,state['values']),'queries_used':state['queries_used'],
                'query_counts':state['query_counts'],'actual_estimator_queries':state['actual_estimator_queries'],
                'total_votes':state['total_votes'],
                'planned_full_estimator_repetitions':config['repetitions'] if config['kind']=='request' else 0,
                'planned_votes_per_estimator':R,
                'completed_repetitions':state['completed_repetitions'],'values':state['values'],
                'votes':state['votes'],'pending_votes':state['pending_votes'],'histogram':state['histogram'],
                'probabilities':state.get('probabilities'),'reference_kernel':state.get('reference_kernel'),
                'distance_from_noiseless_kernel':state.get('distance_from_noiseless_kernel'),
                'circuit':metadata,'compiled_gate_counts_logical_total':gates,
                'logical_noise_channel_locations':noise_locations,
                'logical_noise_affected_registers':['reward'] if noise_mode=='per-oracle' else ['phase','reward'] if noise_mode=='per-gate' else [],
                'elapsed_seconds':state['elapsed_seconds'],'cpu_seconds':state['cpu_seconds'],
                'checkpoint':str(checkpoint),'numerical_status':'diagnostic_floating_gate_evolution',
                'rigorous_simulator_TV_bound':None,'gate_distribution_evolutions_computed':int('probabilities' in state),
                'sampling':'exact rational normalization of represented full Born weights',
                'shot_law_reuse':'one gate evolution; independent measurements, all R repetitions charged'}
        if status!='completed' and 'exception' in state:result['exception']=state['exception']
        atomic_json(result_path,result)
        return {'path':str(result_path),'run_status':status,'completed_repetitions':state['completed_repetitions'],
                'queries_used':state['queries_used'],'reason':reason}


def summarize_circuits(manifest,output,destination):
    """Summarize only fixed tasks, preserving missing/censored denominators."""
    if not isinstance(manifest,dict):manifest=load_json(manifest)
    output=Path(output);destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    rows=[];runtimes=set()
    for task in manifest['tasks']:
        path=output/task['config_hash']/'result.json';c=task['config']
        if digest(c)!=task['config_hash']:raise ValueError('circuit manifest config hash mismatch')
        row={'task_id':task['task_id'],'config_hash':task['config_hash'],'config':c,'status':'missing',
             'completed_repetitions':0,'planned_repetitions':c['repetitions'],'metrics':_metrics(c,[]),
             'queries_used':0,'reason':'result_file_missing',
             'repetition_unit':'complete-median-estimator' if c['kind']=='request' else 'single-QPE-vote',
             'qae_votes_per_repetition':task['plan']['R'],
             'source_calls_per_repetition':task['plan']['q']}
        checkpoint=path.parent/'checkpoint.json'
        if path.exists() or checkpoint.exists():
            try:
                r=load_json(path if path.exists() else checkpoint)
                if r.get('config_hash')!=task['config_hash'] or digest(r.get('config',{}))!=task['config_hash']:
                    raise ValueError('source/config identity mismatch')
                if r.get('task_id')!=task['task_id']:raise ValueError('task identity mismatch')
                if r.get('seed_sequence')!=task.get('seed_sequence'):raise ValueError('seed identity mismatch')
                if r.get('provenance',{}).get('source_sha256')!=manifest['provenance']['source_sha256']:
                    raise ValueError('source identity mismatch')
                values=r['values'];completed=int(r['completed_repetitions'])
                if not 0<=completed<=int(c['repetitions']) or len(values)!=completed:
                    raise ValueError('invalid completed-request count')
                runtime={k:r['provenance'].get(k) for k in ('python','packages','platform')}
                from .config import canonical
                runtimes.add(canonical(runtime))
                row.update(status=r['run_status'] if path.exists() else 'resource_censored',
                    completed_repetitions=completed,metrics=_metrics(c,values),
                    reason=r.get('censoring_reason') if path.exists() else 'interrupted_without_final_result',
                    queries_used=r['queries_used'],circuit=r.get('circuit',{}),runtime=runtime,
                    distance_from_noiseless_kernel=r.get('distance_from_noiseless_kernel'))
            except (ValueError,TypeError,KeyError,OSError,ArithmeticError) as error:
                row.update(status='invalid_result',reason=str(error))
        rows.append(row)
    if len(runtimes)>1:raise ValueError('mixed actual runtimes in circuit comparison; use separate output directories')
    report={'schema_version':1,'provenance':manifest['provenance'],'analysis_provenance':provenance(),'profile':manifest['profile'],
            'planned_tasks':len(rows),'status_counts':dict(Counter(r['status'] for r in rows)),
            'planned_repetitions':sum(r['planned_repetitions'] for r in rows),
            'completed_repetitions':sum(r['completed_repetitions'] for r in rows),'tasks':rows,
            'experiment_scope':manifest.get('experiment_scope'),
            'planned_full_estimator_repetitions':sum(r['planned_repetitions'] for r in rows if r['config']['kind']=='request'),
            'completed_full_estimator_repetitions':sum(r['completed_repetitions'] for r in rows if r['config']['kind']=='request'),
            'interpretation':'small gate/noise numerical validation; not hardware execution or a noisy regret theorem'}
    report['plots']=_plots(rows,destination)
    atomic_json(destination/'summary.json',report);return report


def _plots(rows,destination):
    os.environ.setdefault('MPLCONFIGDIR',str(destination/'.matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups={}
    for row in rows:
        c=row['config'];key=(c['kind'],c['private_mean'],c['phase_qubits'],c['epsilon'],c['noise']['mode'])
        groups.setdefault(key,[]).append(row)
    paths=[]
    for mode in ('per-gate','per-oracle'):
        selected=sorted((item for item in groups.items() if item[0][-1]==mode),key=lambda x:str(x[0]))
        for offset in range(0,len(selected),6):
            fig,axs=plt.subplots(1,3,figsize=(15,4.5))
            for series_index,(key,group) in enumerate(selected[offset:offset+6]):
                color=f'C{series_index}'
                label=f'{key[0]}, mu={key[1]}, m={key[2]}'
                points=[]
                for row in group:
                    c=row['config'];noise=c['noise'];rate=float(Fraction(noise.get('p2',noise.get('p_oracle','0'))))
                    if row['metrics'] and row['completed_repetitions']:
                        met=row['metrics'];points.append((rate,met['bias_completed'],met['rmse_completed'],
                            met['failure_frequency_completed'],met.get('failure_frequency_binomial_95_interval')))
                points.sort()
                if points:
                    x=[p[0] for p in points]
                    axs[0].plot(x,[p[1] for p in points],'o-',label=label,markersize=3,color=color)
                    axs[1].plot(x,[p[2] for p in points],'o-',label=label,markersize=3,color=color)
                    pp=[p for p in points if p[3] is not None]
                    if pp:
                        yy=[p[3] for p in pp]
                        error=np.array([[p[3]-p[4][0] for p in pp],[p[4][1]-p[3] for p in pp]])
                        axs[2].errorbar([p[0] for p in pp],yy,yerr=np.maximum(error,0),fmt='o-',label=label,markersize=3,capsize=2,color=color)
            for ax,title in zip(axs,('Signed mean bias','RMSE','External-epsilon failures (95% binomial CI)')):
                ax.set_xscale('symlog',linthresh=1e-5);ax.set_xlabel('p2 (p1=p2/10)' if mode=='per-gate' else 'p_oracle (reward register only)')
                ax.set_title(title);ax.grid(alpha=.25)
            if not axs[2].get_legend_handles_labels()[1]:
                axs[2].text(.5,.5,'No completed accuracy-request observations\nBasic kernels have no requested epsilon/alpha',
                            ha='center',va='center',transform=axs[2].transAxes,fontsize=9)
            handles,labels=axs[0].get_legend_handles_labels()
            if handles:fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.13),ncol=3,fontsize=7)
            fig.suptitle(f'{mode}: gate-evolved QAE; completed requests only; full censoring denominators in summary.json')
            fig.tight_layout();name=f'noise-{mode}-{offset//6+1}.png'
            fig.savefig(destination/name,dpi=150,bbox_inches='tight');plt.close(fig);paths.append(name)
    return paths
