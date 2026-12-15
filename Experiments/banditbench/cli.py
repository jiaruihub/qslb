"""Portable CLI; set BLAS limits before importing numerical libraries."""
import argparse
import json
import os
from pathlib import Path

from . import __version__

OUTPUT_ROOT = Path('Experiments')
RESULTS = OUTPUT_ROOT / 'results' / __version__
CIRCUIT_RESULTS = OUTPUT_ROOT / 'circuit-results' / __version__
VALIDATION = OUTPUT_ROOT / 'validation' / __version__
TESTS = OUTPUT_ROOT / 'verification' / __version__ / 'tests'

def _optional_int(value):
    if value.lower() in ('none','unlimited'):return None
    n=int(value)
    if n<1:raise argparse.ArgumentTypeError('positive integer or none required')
    return n

def _optional_float(value):
    if value.lower() in ('none','unlimited'):return None
    n=float(value)
    import math
    if not math.isfinite(n) or n<=0:raise argparse.ArgumentTypeError('positive finite number or none required')
    return n


def _positive_float(value):
    number=_optional_float(value)
    if number is None:raise argparse.ArgumentTypeError('positive finite number required')
    return number

def _grid(values, convert):
    """Accept comma-separated or space-separated grid values."""
    if values is None:
        return None
    return [convert(item.strip()) for value in values for item in value.split(',')]


def _task_options(command):
    selector = command.add_mutually_exclusive_group()
    selector.add_argument('--task-index', type=int)
    selector.add_argument('--indices', help='comma-separated zero-based task indices')


def _selected_tasks(tasks, args):
    if args.task_index is None and args.indices is None:
        return tasks
    indices = [args.task_index] if args.task_index is not None else _grid([args.indices], int)
    if len(set(indices)) != len(indices) or any(not 0 <= i < len(tasks) for i in indices):
        raise ValueError('task indices must be unique and within the manifest')
    return [tasks[i] for i in indices]


def _backend_options(p):
    p.add_argument('--backend',choices=['ideal','circuit'],default='ideal',
                   help='ideal complete-QAE law (default), or actual self-written gates')
    p.add_argument('--resource-profile',choices=['formal','test'],default='formal')
    p.add_argument('--checkpoint-interval-seconds',type=_positive_float,default=argparse.SUPPRESS)
    p.add_argument('--checkpoint-policy',choices=['periodic','per-batch'],default=argparse.SUPPRESS)
    for key in ('max-phase-qubits','max-circuit-qubits','max-density-qubits','max-circuit-gates','max-circuit-source-calls'):
        p.add_argument('--'+key,type=_optional_int,default=argparse.SUPPRESS)

def _gate_resources(args):
    return {key:getattr(args,key) for key in ('max_phase_qubits','max_circuit_qubits',
        'max_density_qubits','max_circuit_gates','max_circuit_source_calls') if hasattr(args,key)}


def _resources(args):
    r=_gate_resources(args)
    for key in ('wall_seconds','cpus','blas_threads','checkpoint_interval_seconds','checkpoint_policy'):
        if hasattr(args,key):r[key]=getattr(args,key)
    if hasattr(args,'memory_gib'):r['memory_bytes']=None if args.memory_gib is None else int(args.memory_gib*2**30)
    return r

def _exit_status(results):
    statuses=[r['run_status'] for r in results]
    if any(s not in ('completed','completed_budget_prefix','skipped_completed','paused') for s in statuses):return 2
    return 75 if 'paused' in statuses else 0

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version', action='version', version=__version__)
    p.add_argument('--blas-threads',type=int,default=1)
    sub=p.add_subparsers(dest='command',required=True)
    doctor=sub.add_parser('doctor');doctor.add_argument('--manifest')
    check=sub.add_parser('check');check.add_argument('--out',help='optional JUnit XML path')
    g=sub.add_parser('manifest');g.add_argument('--suite',choices=['smoke','lifecycle','noise','main','sparsity'],default='main')
    g.add_argument('--out',required=True);g.add_argument('--wall-seconds',type=_optional_float,default=argparse.SUPPRESS);g.add_argument('--memory-gib',type=_optional_float,default=argparse.SUPPRESS);g.add_argument('--cpus',type=int,default=1)
    g.add_argument('--lifecycle-d',type=int,default=4);g.add_argument('--lifecycle-T',type=int,default=10**6)
    g.add_argument('--noise-trials',type=int,default=1);_backend_options(g)
    g.add_argument('--trials',type=int,default=1);g.add_argument('--T',type=int,default=10**16)
    g.add_argument('--d',type=int,default=64);g.add_argument('--s',type=int,default=2)
    g.add_argument('--s-values',nargs='+',help='sparsity suite grid, default 1,2,4,8')
    g.add_argument('--global-delta',default='0.01');g.add_argument('--confidence-rule',choices=['fixed','T^-2'],default='fixed')
    g.add_argument('--dynamic-range-q',default='1')
    g.add_argument('--estc-numerical-factor',default='0.001')
    g.add_argument('--noise-mode',choices=['per-gate','per-oracle'],default='per-gate')
    g.add_argument('--noise-rates',nargs='+',help='noise suite rates, default 0,0.0001,0.001,0.01')
    s=sub.add_parser('single');s.add_argument('--config',required=True);s.add_argument('--trial',type=int,default=0)
    s.add_argument('--role',choices=['final','noise','diagnostic'],default='final')
    run=sub.add_parser('run');run.add_argument('--manifest',required=True);_task_options(run)
    run.add_argument('--workers',type=int,default=1);run.add_argument('--failed-only',action='store_true')
    for r in (s,run):
        r.add_argument('--session-seconds',type=_optional_float,default=None)
        r.add_argument('--output',default=str(RESULTS));r.add_argument('--resume',action='store_true');r.add_argument('--rerun-failed',action='store_true');r.add_argument('--stop-after-batches',type=int)
        r.add_argument('--recover-lock',action='store_true',help='Explicitly remove a former task lock; refuses live same-host processes')
    pre=sub.add_parser('preflight');pre.add_argument('--manifest',required=True);pre.add_argument('--out',required=True)
    summ=sub.add_parser('summarize');summ.add_argument('--manifest',required=True);summ.add_argument('--output',default=str(RESULTS));summ.add_argument('--out',required=True)
    cov=sub.add_parser('check-coverage');cov.add_argument('--manifest',required=True);cov.add_argument('--output',required=True);cov.add_argument('--out',required=True)
    validate=sub.add_parser('validate');validate.add_argument('--out',default=str(VALIDATION));validate.add_argument('--micro-repetitions',type=int,default=200)
    _backend_options(validate)
    ex=sub.add_parser('example');ex.add_argument('--out',required=True);ex.add_argument('--geometry',choices=['cube','ball'],default='ball');ex.add_argument('--method',default='pdr');ex.add_argument('--d',type=int,default=64);ex.add_argument('--s',type=int,default=2);ex.add_argument('--T',type=int,default=10**16)
    ex.add_argument('--global-delta',default='0.01');ex.add_argument('--confidence-rule',choices=['fixed','T^-2'],default='fixed')
    ex.add_argument('--dynamic-range-q',default='1')
    _backend_options(ex)
    for r in (ex,validate):
        r.add_argument('--wall-seconds',type=_optional_float,default=argparse.SUPPRESS)
        r.add_argument('--memory-gib',type=_optional_float,default=argparse.SUPPRESS)
    ex.add_argument('--noise-mode',choices=['none','per-gate','per-oracle'],default='none');ex.add_argument('--noise-rate',default='0')
    cm=sub.add_parser('circuit-manifest');cm.add_argument('--profile',choices=['smoke','full','requests'],default='requests');cm.add_argument('--out',required=True)
    cm.add_argument('--wall-seconds',type=_optional_float,default=argparse.SUPPRESS);cm.add_argument('--request-wall-seconds',type=_optional_float,default=argparse.SUPPRESS)
    cm.add_argument('--memory-gib',type=_optional_float,default=argparse.SUPPRESS);cm.add_argument('--cpus',type=int,default=1)
    cm.add_argument('--noise-mode',choices=['per-gate','per-oracle','both'],default='per-gate')
    cm.add_argument('--repetitions',type=int,default=1)
    _backend_options(cm)
    cr=sub.add_parser('circuit-run');cr.add_argument('--manifest',required=True);_task_options(cr);cr.add_argument('--workers',type=int,default=1)
    cr.add_argument('--output',default=str(CIRCUIT_RESULTS));cr.add_argument('--resume',action='store_true');cr.add_argument('--rerun-failed',action='store_true');cr.add_argument('--stop-after',type=int)
    cr.add_argument('--session-seconds',type=_optional_float,default=None)
    cr.add_argument('--recover-lock',action='store_true')
    cs=sub.add_parser('circuit-summarize');cs.add_argument('--manifest',required=True);cs.add_argument('--output',default=str(CIRCUIT_RESULTS));cs.add_argument('--out',required=True)
    cv=sub.add_parser('circuit-validate');cv.add_argument('--out',default=str(VALIDATION / 'circuits'))
    ce=sub.add_parser('circuit-export');ce.add_argument('--probability',default='5/8');ce.add_argument('--phase-qubits',type=int,default=4);ce.add_argument('--out',required=True)
    return p

def _execute(args):
    task,output,kw=args
    from .runner import run_task
    return run_task(task,output,**kw)

def _execute_circuit(args):
    task,output,kw=args
    from .circuit_experiments import run_circuit_task
    return run_circuit_task(task,output,**kw)

def main(argv=None):
    args=parser().parse_args(argv)
    if args.blas_threads<1:raise ValueError('BLAS threads must be positive')
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[key]=str(args.blas_threads)
    from .config import base_config,digest,provenance,validate
    from .storage import atomic_json,load_json
    from .runner import run_task,preflight
    if args.command=='doctor':
        from .doctor import inspect_environment
        result=inspect_environment(load_json(args.manifest) if args.manifest else None)
        print(json.dumps(result));return 0 if result['passed'] else 2
    if args.command=='check':
        import pytest
        from tempfile import TemporaryDirectory
        from .config import ROOT
        test_output=ROOT/VALIDATION
        test_output.mkdir(parents=True,exist_ok=True)
        argv=[str(ROOT/TESTS),'-q','-p','no:cacheprovider','-o','junit_family=xunit1']
        if args.out:argv.extend(['--junitxml',args.out])
        cleanup_root=str(test_output.absolute())
        if os.name=='nt' and not cleanup_root.startswith('\\\\?\\'):
            cleanup_root=('\\\\?\\UNC\\'+cleanup_root[2:] if cleanup_root.startswith('\\\\')
                          else '\\\\?\\'+cleanup_root)
        # Test fixtures include extended-length paths on Windows. Use an
        # extended-length root for recursive cleanup as well as for I/O.
        with TemporaryDirectory(prefix='checks-', dir=cleanup_root) as checks:
            return pytest.main([*argv, '--basetemp', str(Path(checks) / 'pytest')])
    if args.command.startswith('circuit-'):
        from .circuit_experiments import generate_circuit_manifest,run_circuit_task,summarize_circuits
        if args.command=='circuit-manifest':
            from .config import resource_spec
            resources={**resource_spec(args.resource_profile),**_resources(args)}
            resources['request_wall_seconds']=getattr(args,'request_wall_seconds',120 if args.resource_profile=='test' else None)
            m=generate_circuit_manifest(args.profile,resources,
                                       noise_mode=args.noise_mode,repetitions=args.repetitions);atomic_json(args.out,m)
            print(json.dumps({'manifest':args.out,'tasks':len(m['tasks'])}));return
        if args.command=='circuit-export':
            from fractions import Fraction
            from .circuits import build_qae_circuit,export_circuit
            circuit,metadata=build_qae_circuit(Fraction(args.probability),args.phase_qubits)
            paths=export_circuit(circuit,args.out)
            atomic_json(args.out,{'circuit':circuit,'metadata':metadata,'exports':paths});print(json.dumps({'out':args.out,'exports':paths}));return
        if args.command=='circuit-validate':
            from .circuit_validation import validate_gate_experiments
            result=validate_gate_experiments(Path(args.out))
            print(json.dumps(result));return 0 if result['passed'] else 2
        m=load_json(args.manifest)
        if args.command=='circuit-summarize':
            result=summarize_circuits(m,Path(args.output),Path(args.out));print(json.dumps({'out':args.out,'status':result.get('status','saved')}));return
        tasks=_selected_tasks(m['tasks'],args)
        if any(t['config']['resources']['blas_threads']!=args.blas_threads for t in tasks):raise ValueError('--blas-threads must match frozen ResourceSpec')
        if m['provenance'] != provenance():
            raise ValueError('manifest source or environment differs; regenerate on this environment before running')
        from .runtime import allocated_cpus
        if args.workers<1 or args.workers*args.blas_threads>allocated_cpus():raise ValueError('invalid worker/BLAS allocation')
        kw=dict(resume=args.resume,rerun_failed=args.rerun_failed,stop_after=args.stop_after,
                session_seconds=args.session_seconds,
                recover_lock=args.recover_lock,
                expected_source=m['provenance']['source_sha256'])
        if args.workers==1:results=[run_circuit_task(t,args.output,**kw) for t in tasks]
        else:
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing
            with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
                results=list(pool.map(_execute_circuit,[(t,args.output,kw) for t in tasks]))
        for result in results:print(json.dumps(result))
        return _exit_status(results)
    if args.command=='example':
        c=base_config(args.geometry,args.d,args.s,args.T,args.method,execution_backend=args.backend,
                      resource_profile=args.resource_profile)
        from fractions import Fraction
        c['instance']['dynamic_range_q']=args.dynamic_range_q
        c['algorithm'].update(global_delta=None if args.method=='estc' else
            str(Fraction(args.global_delta) if args.confidence_rule=='fixed' else Fraction(1,args.T**2)),
            confidence_rule=args.confidence_rule)
        from .manifests import query_grid
        c['resources'].update(evaluation_grid=query_grid(args.T),coverage_profile='sparse-performance')
        c['resources'].update(_resources(args))
        if args.noise_mode=='none' and Fraction(args.noise_rate)!=0:
            raise ValueError('select a noise mode when providing a nonzero noise rate')
        if c['backend']['backend_id']=='bounded-qae-circuit-v1':
            from decimal import Decimal
            noise={'mode':args.noise_mode}
            if args.noise_mode=='per-gate':noise.update(p2=args.noise_rate,p1=str(Decimal(args.noise_rate)/10))
            elif args.noise_mode=='per-oracle':noise['p_oracle']=args.noise_rate
            c['backend'].update(arithmetic_mode='gate-certified' if args.noise_mode=='none' else 'gate-floating-diagnostic',noise=noise)
            c['resources'].update(_gate_resources(args))
        elif args.noise_mode!='none':raise ValueError('noise requires --backend circuit and a quantum method')
        validate(c)
        atomic_json(args.out,c);print(args.out);return
    if args.command=='manifest':
        from .manifests import generate
        m=generate(args.suite,_resources(args),execution_backend=args.backend,lifecycle_d=args.lifecycle_d,lifecycle_T=args.lifecycle_T,
                   resource_profile=args.resource_profile,noise_trials=args.noise_trials,
                   trials=args.trials,T=args.T,global_delta=args.global_delta,dynamic_range_q=args.dynamic_range_q,
                   confidence_rule=args.confidence_rule,noise_mode=args.noise_mode,
                   estc_numerical_factor=args.estc_numerical_factor,d=args.d,s=args.s,
                   s_values=_grid(args.s_values,int),noise_rates=_grid(args.noise_rates,str))
        atomic_json(args.out,m);print(json.dumps({'manifest':args.out,'tasks':len(m['tasks']),'source_sha256':m['provenance']['source_sha256']}));return
    if args.command=='single':
        c=load_json(args.config);task={'task_id':0,'trial_id':args.trial,'config_hash':digest(c),'config':c}
        from .manifests import assert_execution_role
        assert_execution_role({'metadata':{'execution_role':args.role},'tasks':[task]})
        if args.blas_threads!=c['resources']['blas_threads']:raise ValueError('--blas-threads must match frozen ResourceSpec')
        result=run_task(task,args.output,resume=args.resume,rerun_failed=args.rerun_failed,stop_after_batches=args.stop_after_batches,recover_lock=args.recover_lock,session_seconds=args.session_seconds)
        print(json.dumps(result));return _exit_status([result])
    if args.command=='validate':
        from .validation import validate_all
        result=validate_all(Path(args.out),args.micro_repetitions,execution_backend=args.backend,
                            gate_resources=_resources(args),resource_profile=args.resource_profile);print(json.dumps(result));return 0 if result['passed'] else 2
    m=load_json(args.manifest)
    if args.command=='preflight':
        unique={t['config_hash']:t['config'] for t in m['tasks']}
        report={h:preflight(c) for h,c in unique.items()};atomic_json(args.out,report);print(json.dumps({'configurations':len(report),'out':args.out}));return
    if args.command=='summarize':
        from .statistics import summarize
        result=summarize(m,Path(args.output),Path(args.out));print(json.dumps({'out':args.out,'groups':len(result.get('groups',[]))}));return
    if args.command=='check-coverage':
        from .coverage import check_coverage
        result=check_coverage(m,Path(args.output));atomic_json(args.out,result)
        print(json.dumps({'out':args.out,'passed':result['passed'],'tasks':len(result['tasks'])}));return 0 if result['passed'] else 2
    from .manifests import assert_execution_role
    assert_execution_role(m)
    tasks=_selected_tasks(m['tasks'],args)
    current_provenance=provenance()
    if m['provenance'] != current_provenance:
        raise ValueError('manifest source or environment differs; regenerate on this environment before running')
    if args.failed_only:
        from .runner import COMPLETE
        def failed(t):
            p=Path(args.output)/t['config_hash']/t['config']['algorithm']['variant']/f"{t['trial_id']}.json"
            if not p.exists():return False
            result=load_json(p)
            return result['run_status'] not in COMPLETE or result.get('provenance')!=current_provenance
        tasks=[t for t in tasks if failed(t)]
    if args.workers<1:raise ValueError('workers must be positive')
    if any(t['config']['resources']['blas_threads']!=args.blas_threads for t in tasks):raise ValueError('--blas-threads must match frozen ResourceSpec')
    from .runtime import allocated_cpus
    if args.workers*args.blas_threads>allocated_cpus():raise ValueError('workers * BLAS threads exceeds allocated CPUs')
    kw={'resume':args.resume,'rerun_failed':args.rerun_failed,'stop_after_batches':args.stop_after_batches,'expected_source':m['provenance']['source_sha256'],'recover_lock':args.recover_lock,'session_seconds':args.session_seconds}
    if args.workers==1:
        results=[run_task(t,args.output,**kw) for t in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            results=list(pool.map(_execute,[(t,args.output,kw) for t in tasks]))
    for result in results:print(json.dumps(result))
    return _exit_status(results)

if __name__=='__main__':raise SystemExit(main())
