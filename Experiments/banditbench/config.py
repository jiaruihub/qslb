"""Six immutable configuration layers, public views, stable IDs and provenance."""
from __future__ import annotations
import copy
import hashlib
import importlib.metadata
import json
import platform
import os
from decimal import Decimal
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# IDs are immutable random-stream labels; gaps retain retired labels.
METHOD_IDS = {'pb':0,'pdr':1,'estc':3,'warm-popart':4}
METHODS = tuple(METHOD_IDS)
RESOURCES = dict(wall_seconds=600, memory_bytes=2147483648,
                 max_reward_support=256, max_qpe_resolution=2**40,
                 max_votes=2000000, max_proposals_per_vote=100000,
                 precision_bits=53, max_precision_bits=848, max_phases=None,
                 cpus=1, blas_threads=1, ledger_chunk=10**12)

def resource_spec(profile='formal'):
    if profile not in ('formal','test'):raise ValueError('resource profile must be formal or test')
    r=copy.deepcopy(RESOURCES)
    r.update(execution_profile=profile,max_phase_qubits=8,max_circuit_qubits=9,
             max_density_qubits=9,max_circuit_gates=100000,max_circuit_source_calls=100000,
             evolution_checkpoint_seconds=60,resource_check_interval_seconds=.25)
    r.update(checkpoint_interval_seconds=10,checkpoint_policy='periodic')
    if profile=='formal':
        for key in ('wall_seconds','memory_bytes','max_reward_support','max_qpe_resolution',
                    'max_votes','max_proposals_per_vote','max_phase_qubits','max_circuit_qubits',
                    'max_density_qubits','max_circuit_gates','max_circuit_source_calls'):
            r[key]=None
    return r

def jsonable(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, Decimal): return str(x)
    if isinstance(x, Path): return str(x)
    if isinstance(x, dict): return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x, (tuple,list)): return [jsonable(v) for v in x]
    return x

def canonical(x):
    return json.dumps(jsonable(x), sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)

def digest(x): return hashlib.sha256(canonical(x).encode()).hexdigest()

def provenance():
    from . import __version__
    experiment_root=ROOT/'Experiments'
    paths=list(experiment_root.glob('*.py'))
    for active in (experiment_root/'banditbench',experiment_root/'cluster',
                   experiment_root/'verification'/__version__):
        for directory,dirs,files in os.walk(active):
            dirs[:]=[d for d in dirs if d not in ('.venv','__pycache__','.pytest_cache')]
            paths.extend(Path(directory)/f for f in files if f.endswith(('.py','.sh')))
    paths.sort()
    protocol=ROOT/'Experiments'/'PROTOCOL.md'
    paths += [ROOT/'Experiments'/'requirements.lock.txt', protocol]
    h = hashlib.sha256()
    for p in paths:
        h.update(p.relative_to(ROOT).as_posix().encode()+b'\0'+p.read_bytes())
    packages = {}
    for name in ('numpy','scipy','mpmath','matplotlib','psutil','pytest'):
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = None
    return {'source_sha256':h.hexdigest(),'implementation_version':__version__, 'python':platform.python_version(),
            'platform':platform.platform(), 'packages':packages,
            'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest()}

def base_config(geometry='ball', d=4, s=1, T=100000, method=None, root=2026102601,
                execution_backend='ideal',resource_profile='formal',
                budget_profile='qae-source-calls-v1'):
    if budget_profile!='qae-source-calls-v1':raise ValueError('unsupported QAE source-call price')
    method = method or ('pb' if geometry=='cube' else 'pdr')
    if method not in METHOD_IDS:raise ValueError('Unknown algorithm variant')
    parent = 'warm-popart' if method=='warm-popart' else method.split('-')[0]
    if execution_backend not in ('circuit','ideal'):
        raise ValueError('execution_backend must be circuit or ideal')
    backend = 'classical-samples' if parent in ('estc','warm-popart') else 'bounded-qae-spectral-v1'
    if backend=='bounded-qae-spectral-v1' and execution_backend=='circuit':backend='bounded-qae-circuit-v1'
    config = {'instance':dict(family_id='normalized',geometry=geometry,d=d,s0=s,norm='1',
                amplitude_shape='fixed-dynamic-range',dynamic_range_q='4',
                reward_model='signed-bernoulli',reward_half_range='2'),
            'public':dict(geometry=geometry,d=d,T=int(T),sigma_bound='2',reward_bound='1',
                reward_value_bound='2',sparsity_bound=s,l1_bound='1' if geometry=='cube' else str(d),l2_bound='1'),
            'algorithm':dict(algo_id=parent,variant=method,
                global_delta=None if parent in ('estc','warm-popart') else f'1/{int(T)**2}'),
            'backend':dict(backend_id=backend,estimator_version='qae-v1' if backend.startswith('bounded') else None,
                budget_profile=budget_profile if backend.startswith('bounded') else None,
                arithmetic_mode='gate-certified' if backend=='bounded-qae-circuit-v1' else 'certified-interval',precision_bits=53),
            'resources':resource_spec(resource_profile),
            'seeds':dict(test_root=root,bootstrap_root=2026102603,instance_group_id=0,run_id=0,
                method_id=METHOD_IDS[method])}
    if parent=='estc':
        config['algorithm'].update(lasso_numerical_mode='statistical-scale',
                                   lasso_numerical_factor='0.001')
    if backend=='bounded-qae-circuit-v1':
        config['backend']['noise']={'mode':'none'}
    return config

def validate(c):
    if set(c)!= {'instance','public','algorithm','backend','resources','seeds'}:
        raise ValueError('Expected exactly six configuration layers')
    p,i,a,b = c['public'],c['instance'],c['algorithm'],c['backend']
    for layer,keys in ((p,('sigma_bound','reward_bound','reward_value_bound','l1_bound','l2_bound')),
                       (i,('norm','dynamic_range_q','reward_half_range'))):
        if any(not isinstance(layer[k],str) for k in keys):raise ValueError('statistical decimal configuration values must be original strings')
    d,T=p['d'],p['T']
    if type(d) is not int or d<2 or type(T) is not int or T<2: raise ValueError('integer d>=2,T>=2 required')
    if p['geometry'] not in ('cube','ball') or (i['geometry'],i['d'])!=(p['geometry'],d): raise ValueError('geometry/d mismatch')
    if not 0<=i['s0']<=p['sparsity_bound']<=d or p['sparsity_bound']<1: raise ValueError('sparsity bounds')
    if a['variant'] not in METHODS: raise ValueError('Unknown algorithm variant')
    if a['algo_id']=='pb' and p['geometry']!='cube': raise ValueError('PB requires cube')
    if a['algo_id']=='pdr' and p['geometry']!='ball': raise ValueError('PDR requires ball')
    H,R,sigma = map(Decimal,(p['reward_value_bound'],p['reward_bound'],p['sigma_bound']))
    if R<0 or not sigma>=H>=2*R or H<=0: raise ValueError('main family requires sigma>=H>0,H>=2 Rmax>=0')
    if Decimal(i['reward_half_range'])!=H or i['reward_model']!='signed-bernoulli': raise ValueError('source mismatch')
    if not 0<=Decimal(i['norm'])<=R: raise ValueError('family norm exceeds public reward bound')
    if b['backend_id'].startswith('bounded'):
        if b['backend_id'] not in ('bounded-qae-spectral-v1','bounded-qae-circuit-v1') or b['estimator_version']!='qae-v1':raise ValueError('QAE version mismatch')
        if b['budget_profile']!='qae-source-calls-v1':
            raise ValueError('QAE price profile mismatch')
        if set(b)-{'backend_id','estimator_version','budget_profile','arithmetic_mode','precision_bits','noise','alpha_fraction'}:
            raise ValueError('unknown QAE backend option')
    for key,choices in (('lasso_numerical_mode',('statistical-scale',)),):
        if key in a and a[key] not in choices:raise ValueError('unknown numerical mode: '+key)
    for key in ('lasso_numerical_factor',):
        if key in a and not 0<Decimal(a[key])<=Decimal('0.01'):
            raise ValueError('numerical factor must lie in (0,0.01]: '+key)
    if a.get('global_delta') is not None and a['global_delta']!='T^-2':
        from fractions import Fraction
        if not 0<Fraction(a['global_delta'])<1:raise ValueError('global_delta must lie in (0,1)')
    expected_parent=('warm-popart' if a['variant']=='warm-popart' else a['variant'].split('-')[0])
    if a['algo_id']!=expected_parent:raise ValueError('algo_id/variant mismatch')
    if c['seeds']['method_id']!=METHOD_IDS[a['variant']]:raise ValueError('method seed registry mismatch')
    expected_backend=('classical-samples' if expected_parent in ('estc','warm-popart') else 'bounded-qae-spectral-v1')
    if b['backend_id']!=expected_backend and not (expected_backend=='bounded-qae-spectral-v1' and b['backend_id']=='bounded-qae-circuit-v1'):raise ValueError('algorithm/backend mismatch')
    if b['backend_id']=='bounded-qae-circuit-v1' and b.get('arithmetic_mode') not in ('gate-certified','gate-floating-diagnostic'):
        raise ValueError('circuit simulation requires certified or explicit noisy diagnostic arithmetic')
    if b['backend_id']=='bounded-qae-circuit-v1' and b.get('arithmetic_mode')=='gate-certified':
        from .circuits import normalize_noise
        noise=normalize_noise(b.get('noise'))
        if any(noise[k] for k in ('p1','p2','p_oracle')):raise ValueError('certified gate backend is noiseless; label noise diagnostics explicitly')
    if b.get('noise') and b['backend_id']!='bounded-qae-circuit-v1':raise ValueError('noise is only defined for the circuit backend')
    family_bound=p['l1_bound'] if p['geometry']=='cube' else p['l2_bound']
    if Decimal(family_bound)<R:raise ValueError('public norm bound does not cover family')
    if any(type(v) is not int or v<0 for v in c['seeds'].values()):raise ValueError('nonnegative integer seed identifiers required')
    for key in ('cpus','blas_threads','ledger_chunk','max_precision_bits'):
        if int(c['resources'][key])<1: raise ValueError('nonpositive resource '+key)
    for key in ('wall_seconds','memory_bytes','max_qpe_resolution','max_votes','max_proposals_per_vote',
                'max_phase_qubits','max_circuit_qubits','max_density_qubits','max_circuit_gates','max_circuit_source_calls'):
        value=c['resources'].get(key)
        if value is not None and value<=0:raise ValueError('resource limit must be positive or null: '+key)
    import math
    period=float(c['resources'].get('checkpoint_interval_seconds',10))
    if not math.isfinite(period) or period<=0 or c['resources'].get('checkpoint_policy','periodic') not in ('periodic','per-batch'):
        raise ValueError('invalid checkpoint durability policy')
    return c

def public_view(c):
    p=copy.deepcopy(c['public']); algo=c['algorithm']['algo_id']
    if algo=='pb':
        for key in ('sparsity_bound','l1_bound','l2_bound'): p.pop(key,None)
    elif algo=='pdr':
        for key in ('l1_bound','l2_bound'): p.pop(key,None)
    return p

def stream(c, trial, kind):
    s=c['seeds']; root=s['test_root']
    ids = [root,s['instance_group_id'],trial,0] if kind=='instance' else [root,s['run_id'],trial,s['method_id'], {'policy':1,'feedback':2}[kind]]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(ids)))

def instance_key(c):
    i=c['instance']; return canonical({k:i[k] for k in ('geometry','d','s0','amplitude_shape','dynamic_range_q')})

def run_key(c):
    return canonical({'instance':c['instance'],'public':c['public']})

def freeze_tasks(configs, repetitions, metadata=None):
    groups=sorted(set(map(instance_key,configs))); runs=sorted(set(map(run_key,configs)))
    registry={'instance_groups':groups,'runs':runs,'methods':dict(METHOD_IDS)}
    tasks=[]
    for c,reps in zip(configs,repetitions):
        c=copy.deepcopy(c); c['seeds']['instance_group_id']=groups.index(instance_key(c))
        c['seeds']['run_id']=runs.index(run_key(c)); validate(c)
        for trial in range(reps): tasks.append({'task_id':len(tasks),'trial_id':trial,'config_hash':digest(c),'config':c})
    return {'schema_version':1,'provenance':provenance(),'registries':registry,'metadata':metadata or {},'tasks':tasks}
