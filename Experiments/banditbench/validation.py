"""Reproducible acceptance run, separate from formal testing seeds."""
import copy
from fractions import Fraction
from pathlib import Path
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import beta
from .config import base_config,freeze_tasks,provenance,resource_spec
from .runner import run_task
from .storage import atomic_json,load_json

def _run(item):
    t,out=item;return run_task(t,out)

def signature(path):
    r=load_json(path)
    return {k:r[k] for k in ('run_status','queries_used','terminal_regret','ledger','policy_state','pending_request','diagnostics','evaluation')}

def validate_all(destination:Path,micro_repetitions=200,*,execution_backend='ideal',gate_resources=None,
                 resource_profile='formal',budget_profile='qae-source-calls-v1'):
    if micro_repetitions<1:raise ValueError('positive micro_repetitions required')
    if execution_backend=='circuit':
        from .circuit_estimator import plan_circuit_qae as plan_qae, sample_circuit_qae as sample_qae
    elif execution_backend=='ideal':
        from .qae import plan_qae,sample_qae
    else:raise ValueError('unknown execution backend')
    from .coverage import lifecycle_coverage
    resources={**resource_spec(resource_profile),**(gate_resources or {})}
    destination.mkdir(parents=True,exist_ok=True)
    micro=[]
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026102601,901,2])))
    for mu in (Fraction(-1,2),Fraction(0),Fraction(1,2)):
        for eps,alpha in (('0.5',Fraction(1,10)),('0.25',Fraction(1,100))):
            b=base_config(execution_backend=execution_backend,resource_profile=resource_profile,budget_profile=budget_profile)['backend']
            b['alpha_fraction']=[alpha.numerator,alpha.denominator]
            plan=plan_qae(eps,math.log(float(alpha)),'2','2',b)
            failures=0;values=[]
            law={}
            for _ in range(micro_repetitions):
                if execution_backend=='circuit':
                    # Reuse the immutable circuit law, retaining fresh random bits
                    # and all R independent votes for each independent replicate.
                    for key in ('votes','completed_votes','actual_estimator_queries','pending_uniform'):law.pop(key,None)
                    value,diag=sample_qae(plan,(mu+2)/4,rng,resources,law)
                else:value,diag=sample_qae(plan,(mu+2)/4,rng,resources)
                failures+=abs(Fraction.from_float(value)-mu)>Fraction(eps);values.append(value)
            n=micro_repetitions;k=int(failures)
            interval=[0 if k==0 else float(beta.ppf(.025,k,n-k+1)),1 if k==n else float(beta.ppf(.975,k+1,n-k))]
            micro.append({'mu':str(mu),'epsilon':eps,'alpha':str(alpha),'plan':plan,'repetitions':n,
                          'failures':k,'binomial_95_interval':interval,'values':values,
                          'backend':b,'numerical_certificate':diag.get('statistical_certificate')})
    atomic_json(destination/'qae_microbenchmarks.json',{'provenance':provenance(),'cases':micro,
        'interpretation':'Moderate-probability implementation validation; not a proof of tiny failure rates.'})
    configs=[]
    for d,s in ((4,1),(8,2),(16,4)):
        for geo,method in [('cube','pb'),('cube','estc'),('cube','warm-popart'),
                           ('ball','pdr'),('ball','estc'),('ball','warm-popart')]:
            c=base_config(geo,d,s,10**6,method,execution_backend=execution_backend,resource_profile=resource_profile,budget_profile=budget_profile)
            c['resources'].update(resources)
            configs.append(c)
    manifest=freeze_tasks(configs,[1]*len(configs),{'suite':'implementation-validation',
        'execution_role':'final'})
    atomic_json(destination/'manifest.json',manifest)
    serial=[run_task(t,destination/'serial') for t in manifest['tasks']]
    with ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn')) as pool:
        parallel=list(pool.map(_run,[(t,destination/'parallel') for t in manifest['tasks']]))
    equal=[]
    for a,b in zip(serial,parallel):equal.append(signature(a['path'])==signature(b['path']))
    # Interrupt inside QAE (accepted vote) and exact classical blocks.
    resume_checks=[]
    for method,geo in [('pb','cube'),('pdr','ball'),('estc','cube'),('warm-popart','ball')]:
        c=base_config(geo,4,1,10**6,method,execution_backend=execution_backend,resource_profile=resource_profile,budget_profile=budget_profile)
        c['resources'].update(resources)
        c['resources']['ledger_chunk']=100000
        task=freeze_tasks([c],[1])['tasks'][0]
        uninterrupted=run_task(task,destination/'continuous')
        interrupted=run_task(task,destination/'resumed',stop_after_batches=3)
        resumed=run_task(task,destination/'resumed',resume=True)
        ok=signature(uninterrupted['path'])==signature(resumed['path'])
        a=load_json(load_json(uninterrupted['path'])['checkpoint']);b=load_json(load_json(resumed['path'])['checkpoint'])
        resume_checks.append({'method':method,'interrupted_status':interrupted['run_status'],
                              'equal':ok and a['rng']==b['rng']})
    errors=[r for r in serial if r['run_status'] in ('implementation_error','invalid_policy_state')]
    coverage=[lifecycle_coverage(load_json(r['path'])) for r in serial]
    reproducible=all(equal) and all(x['equal'] for x in resume_checks)
    accounting=reproducible and not errors and all(x['normal_budget_endpoint'] for x in coverage)
    covered=all(x['lifecycle_passed'] for x in coverage)
    report={'provenance':provenance(),'execution_backend':execution_backend,
            'microbenchmark_cases':len(micro),'microbenchmark_repetitions_each':micro_repetitions,
            'end_to_end_tasks':serial,'serial_parallel_equal':all(equal),'serial_parallel_pairs':len(equal),
            'resume_checks':resume_checks,'implementation_errors':errors,
            'reproducibility_passed':reproducible,'accounting_passed':accounting,
            'lifecycle_coverage':coverage,'coverage_passed':covered,
            'passed':accounting,
            'interpretation':'Execution acceptance requires reproducibility and normal T endpoints. Stage coverage is independent; incomplete initialization is not an implementation failure. Matching resource failures do not pass accounting.'}
    atomic_json(destination/'acceptance.json',report)
    return {'passed':report['passed'],'serial_parallel_equal':report['serial_parallel_equal'],
            'resume_equal':all(x['equal'] for x in resume_checks),'tasks':len(serial),'report':str(destination/'acceptance.json')}
