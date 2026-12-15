"""Small, predeclared acceptance campaign for the SDK-free circuit implementation."""
from __future__ import annotations
import copy
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import multiprocessing
from pathlib import Path
import numpy as np

from .config import provenance
from .storage import atomic_json,load_json

def _execute(item):
    from .circuit_experiments import run_circuit_task
    task,output=item
    return run_circuit_task(task,output)

def _signature(result):
    return {k:result[k] for k in ('run_status','values','votes','pending_votes','histogram',
        'probabilities','query_counts','queries_used','actual_estimator_queries',
        'compiled_gate_counts_logical_total')}

def validate_gate_experiments(destination):
    """Run real gates, noise points and reproducibility checks, not large bandits.

    All sample counts and selected points are fixed before looking at outputs.
    Floating agreement is implementation evidence, not a tiny-TV proof.
    """
    from .circuits import probability_distribution
    from .circuit_experiments import generate_circuit_manifest,run_circuit_task,analytic_kernel,summarize_circuits
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    prov=provenance();kernel_checks=[]
    for m in (4,6,8):
        for p in (Fraction(3,8),Fraction(1,2),Fraction(5,8)):
            actual,meta=probability_distribution(p,m)
            reference=analytic_kernel(p,2**m)
            difference=float(np.max(np.abs(actual-reference)))
            kernel_checks.append({'phase_qubits':m,'p':str(p),'maximum_absolute_difference':difference,
                'L1_difference':float(np.sum(abs(actual-reference))),
                'query_count':meta['total_sampler_queries'],
                'compiled_gate_counts':meta['compiled_gate_counts_per_vote'],
                'source_encoding_probability_error_upper':meta['source_encoding_probability_error_upper'],
                'passed':difference<1e-10 and meta['total_sampler_queries']==2**(m+1)-1})
    atomic_json(destination/'noiseless-kernel-checks.json',{'provenance':prov,'cases':kernel_checks,
        'interpretation':'floating comparison of actual gate evolution and analytic reference; not rigorous tiny-TV certification'})
    full=generate_circuit_manifest('full');smoke=generate_circuit_manifest('smoke')
    subset=copy.deepcopy(full)
    subset['tasks']=[t for t in full['tasks'] if
        (t['config']['kind']=='kernel' and t['config']['phase_qubits']==4) or
        (t['config']['kind']=='request' and t['config']['noise']['mode']=='per-gate'
         and Fraction(t['config']['noise']['p2'])==0)]
    subset['acceptance_selection']='24 four-bit noise kernels plus six prescribed noiseless full requests'
    atomic_json(destination/'full-manifest.json',full)
    atomic_json(destination/'acceptance-subset.json',subset)
    atomic_json(destination/'smoke-manifest.json',smoke)
    full_results=[run_circuit_task(t,destination/'full-subset') for t in subset['tasks']]
    smoke_results=[run_circuit_task(t,destination/'smoke') for t in smoke['tasks']]
    full_summary=summarize_circuits(subset,destination/'full-subset',destination/'full-subset-summary')
    smoke_summary=summarize_circuits(smoke,destination/'smoke',destination/'smoke-summary')
    selected=[t for t in smoke['tasks'] if t['config']['kind']=='kernel' and t['config']['private_mean']=='1/2']
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn')) as pool:
        parallel=list(pool.map(_execute,[(t,destination/'parallel') for t in selected]))
    equality=[]
    for task,parallel_result in zip(selected,parallel):
        serial=load_json(destination/'smoke'/task['config_hash']/'result.json')
        other=load_json(parallel_result['path'])
        rng_equal=load_json(serial['checkpoint'])['rng']==load_json(other['checkpoint'])['rng']
        equality.append({'config_hash':task['config_hash'],'equal':_signature(serial)==_signature(other) and rng_equal})
    task=next(t for t in smoke['tasks'] if t['config']['kind']=='request'
              and t['config']['private_mean']=='1/2' and t['config']['noise']['mode']=='per-gate'
              and Fraction(t['config']['noise']['p2'])==Fraction(1,1000))
    interrupted=run_circuit_task(task,destination/'resumed',stop_after=3)
    resumed=run_circuit_task(task,destination/'resumed',resume=True)
    direct=load_json(destination/'smoke'/task['config_hash']/'result.json');after=load_json(resumed['path'])
    resume_equal=_signature(direct)==_signature(after) and load_json(direct['checkpoint'])['rng']==load_json(after['checkpoint'])['rng']
    records=[load_json(r['path']) for r in full_results+smoke_results]
    requests=[r for r in records if r['config']['kind']=='request' and r['config']['noise']['mode']=='per-gate'
              and Fraction(r['config']['noise']['p2'])==0 and r['config']['seed_root']==2026102602]
    no_errors=all(r['run_status']=='completed' for r in records)
    effect=[r['distance_from_noiseless_kernel']['TV'] for r in records if r['config']['kind']=='kernel'
            and r['config']['private_mean']=='1/2' and
            Fraction(r['config']['noise'].get('p2',r['config']['noise'].get('p_oracle','0')))==Fraction(1,100)]
    report={'provenance':prov,'passed':all(x['passed'] for x in kernel_checks) and no_errors
        and all(x['equal'] for x in equality) and resume_equal and bool(effect) and all(v>1e-6 for v in effect),
        'noiseless_kernel_cases':len(kernel_checks),'acceptance_tasks':len(records),
        'completed_tasks':sum(r['run_status']=='completed' for r in records),
        'completed_repetitions':sum(r['completed_repetitions'] for r in records),
        'prescribed_noiseless_request_cases':len(requests),
        'prescribed_noiseless_failures':[{'mean':r['config']['private_mean'],'epsilon':r['config']['epsilon'],
            'n':r['completed_repetitions'],'failures':r['metrics']['failures']} for r in requests],
        'serial_parallel_checks':equality,'resume_equal':resume_equal,'interrupted_status':interrupted['run_status'],
        'nonzero_noise_TV_examples':effect,'status_counts':{'full_subset':full_summary['status_counts'],'smoke':smoke_summary['status_counts']},
        'scope':'self-written gate/density numerical validation; no quantum SDK or hardware execution'}
    atomic_json(destination/'acceptance.json',report)
    return {'passed':report['passed'],'tasks':report['acceptance_tasks'],
            'serial_parallel_equal':all(x['equal'] for x in equality),'resume_equal':resume_equal,
            'report':str(destination/'acceptance.json')}
