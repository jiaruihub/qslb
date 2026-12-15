"""Predeclared paired experiment matrices. Generation never executes a trial."""
from fractions import Fraction
from .config import base_config,freeze_tasks,canonical

DEFAULT_T=10**16
HORIZONS=[DEFAULT_T]
DEFAULT_S_VALUES=(1,2,4,8)
DEFAULT_NOISE_RATES=('0','0.0001','0.001','0.01')
LIFECYCLE_METHODS=[('cube',m) for m in ('pb','estc','warm-popart')]+[
 ('ball',m) for m in ('pdr','estc','warm-popart')]

def methods(geometry):
    return ['pb' if geometry=='cube' else 'pdr','estc','warm-popart']

def query_grid(T):
    """Exact integer grid shared by every trial of a fixed-T policy."""
    return sorted({0,int(T)}|{m*10**k for k in range(len(str(T)))
                              for m in range(1,10) if m*10**k<=T})

def _sparsities(d, s, s_values, suite):
    if type(d) is not int or d<1:raise ValueError('positive integer d required')
    if type(s) is not int or not 1<=s<=d:raise ValueError('integer s with 1<=s<=d required')
    if suite!='sparsity' and s_values is not None:
        raise ValueError('s_values applies only to the sparsity suite')
    if s_values is not None and not isinstance(s_values,(list,tuple)):
        raise ValueError('s_values must be a list of integers')
    values=list(s_values) if s_values is not None else [x for x in DEFAULT_S_VALUES if x<=d]
    if not values or any(type(x) is not int or not 1<=x<=d for x in values):
        raise ValueError('s_values must contain integers in [1,d]')
    if len(set(values))!=len(values):raise ValueError('duplicate s_values are not allowed')
    return values if suite=='sparsity' else [s]

def _noise_rates(values):
    if values is not None and not isinstance(values,(list,tuple)):
        raise ValueError('noise_rates must be a list of rational values')
    values=list(DEFAULT_NOISE_RATES if values is None else values)
    if not values:raise ValueError('at least one noise rate required')
    try:
        rates=[Fraction(x) for x in values]
    except (ValueError,TypeError,ZeroDivisionError,OverflowError) as error:
        raise ValueError('noise rates must be rational values in [0,1]') from error
    if any(isinstance(x,bool) for x in values) or any(not 0<=x<=1 for x in rates):
        raise ValueError('noise rates must lie in [0,1]')
    if len(set(rates))!=len(rates):raise ValueError('duplicate noise rates are not allowed')
    return [(str(value),rate) for value,rate in zip(values,rates)]

def assert_execution_role(manifest):
    role=manifest.get('metadata',{}).get('execution_role','final')
    if role=='diagnostic':return
    if role not in ('final','noise'):raise ValueError('unknown manifest execution role')
    for task in manifest['tasks']:
        b=task['config']['backend']
        if not b['backend_id'].startswith('bounded'):continue
        if b.get('budget_profile')!='qae-source-calls-v1':
            raise ValueError('execution requires the current QAE source-call price')
        if role=='noise':
            if b['backend_id']!='bounded-qae-circuit-v1' or b.get('arithmetic_mode')!='gate-floating-diagnostic':
                raise ValueError('noise experiments require the actual noisy QAE gate backend')
        elif not ((b['backend_id']=='bounded-qae-spectral-v1' and b.get('arithmetic_mode')=='certified-interval') or
                  (b['backend_id']=='bounded-qae-circuit-v1' and b.get('arithmetic_mode')=='gate-certified')):
            raise ValueError('final noiseless execution requires validated ideal QAE or certified noiseless gates')

def generate(suite='main',resources=None,execution_backend='ideal',lifecycle_d=4,lifecycle_T=10**6,
 resource_profile='formal',budget_profile='qae-source-calls-v1',noise_trials=1,
 trials=1,T=DEFAULT_T,global_delta='0.01',dynamic_range_q='1',confidence_rule='fixed',noise_mode='per-gate',
 estc_numerical_mode='statistical-scale',estc_numerical_factor='0.001',
 d=64,s=2,s_values=None,noise_rates=None):
    """One trial by default; 30 needs explicit selection. Fixtures are separate."""
    if suite not in ('main','smoke','lifecycle','noise','sparsity'):
        raise ValueError('unknown suite; choose main, smoke, lifecycle, noise or sparsity')
    if budget_profile!='qae-source-calls-v1':raise ValueError('current QAE source-call price required')
    if estc_numerical_mode!='statistical-scale':raise ValueError('ESTC requires statistical-scale numerical accuracy')
    sparsities=_sparsities(d,s,s_values,suite)
    rates=_noise_rates(noise_rates)
    if noise_rates is not None and suite!='noise':raise ValueError('noise_rates applies only to the noise suite')
    if type(trials) is not int or trials<1 or type(noise_trials) is not int or noise_trials<1:
        raise ValueError('positive integer trial count required')
    if type(T) is not int or T<2:raise ValueError('integer T>=2 required')
    if confidence_rule not in ('fixed','T^-2'):raise ValueError('unknown confidence rule')
    if noise_mode not in ('per-gate','per-oracle'):raise ValueError('unknown noise mode')
    delta=Fraction(global_delta) if confidence_rule=='fixed' else Fraction(1,T*T)
    if not 0<delta<1:raise ValueError('global confidence must lie in (0,1)')
    configs=[];repetitions=[];labels=[]
    def add(geo,d,s,horizon,method,count,label,**changes):
        fixture=suite in ('smoke','lifecycle')
        c=base_config(geo,d,s,horizon,method,root=2026102901 if fixture else 2026102902,
            execution_backend='circuit' if suite=='noise' else execution_backend,
            resource_profile=resource_profile,budget_profile=budget_profile)
        selected_delta=Fraction(1,horizon*horizon) if confidence_rule=='T^-2' else delta
        c['instance']['dynamic_range_q']=str(dynamic_range_q)
        c['algorithm'].update(global_delta=None if method=='estc' else str(selected_delta),
            confidence_rule=confidence_rule)
        if c['algorithm']['algo_id']=='estc':
            c['algorithm'].update(lasso_numerical_mode=estc_numerical_mode,lasso_numerical_factor=estc_numerical_factor)
        c['resources']['coverage_profile']='dense-branch' if fixture else 'sparse-performance'
        if not fixture:c['resources']['evaluation_grid']=query_grid(horizon)
        for layer,values in changes.items():c[layer].update(values)
        if resources:c['resources'].update(resources)
        configs.append(c);repetitions.append(count);labels.append(label)
    if suite in ('main','sparsity'):
        for sparsity in sparsities:
            for geo in ('cube','ball'):
                for method in methods(geo):add(geo,d,sparsity,T,method,trials,suite)
    if suite in ('lifecycle','smoke'):
        for geo,method in LIFECYCLE_METHODS:
            add(geo,lifecycle_d,lifecycle_d if method.startswith('pb') else 1,
                lifecycle_T,method,1,'implementation-branch-fixture')
    if suite=='noise':
        for geo,method in [('cube','pb'),('ball','pdr')]:
            for rate,fraction in rates:
                noise={'mode':noise_mode}
                if noise_mode=='per-gate':noise.update(p2=rate,p1=str(fraction/10))
                else:noise['p_oracle']=rate
                add(geo,d,s,T,method,noise_trials,'noise',
                    backend={'arithmetic_mode':'gate-floating-diagnostic','noise':noise},
                    resources={'reuse_diagnostic_gate_laws':True})
    unique={}
    for c,n,label in zip(configs,repetitions,labels):
        key=canonical(c)
        if key not in unique:unique[key]=[c,n,[label]]
        else:unique[key][1]=max(unique[key][1],n);unique[key][2].append(label)
    values=list(unique.values())
    dimensions=sorted({c['public']['d'] for c in configs})
    true_sparsities=sorted({c['instance']['s0'] for c in configs})
    diagnostic=suite in ('smoke','lifecycle') or max(repetitions,default=1)==1
    metadata={'suite':suite,'execution_role':'noise' if suite=='noise' else 'final','diagnostic_only':diagnostic,
        'purpose':'local-one-trial-pilot' if diagnostic else 'predeclared-paired-comparison',
        'execution_backend':'circuit' if suite=='noise' else execution_backend,
        'budget_profile':budget_profile,'slices_by_config_index':[v[2] for v in values],
        'horizons':[lifecycle_T] if suite in ('smoke','lifecycle') else [T],
        'trajectory_semantics':'prefixes R(t;T_star), not independent smaller-horizon policies',
        'confidence_rule':confidence_rule,'global_delta':str(delta),'dynamic_range_q':str(dynamic_range_q),
        'numerical_protocol':{'estc_numerical_mode':estc_numerical_mode,'estc_numerical_factor':estc_numerical_factor},
        'bootstrap_repetitions':2000,'manual_execution_only':True,
        'performance_dimensions':{'d':dimensions[0] if len(dimensions)==1 else dimensions,
            's0':true_sparsities if suite=='sparsity' or len(true_sparsities)!=1 else true_sparsities[0],
            'sparsity_bound':true_sparsities if suite=='sparsity' or len(true_sparsities)!=1 else true_sparsities[0]},
        'parameter_matrix':[{'geometry':geo,'d':dimension,'s0':sparsity,'T':horizon}
            for geo,dimension,sparsity,horizon in sorted({(c['public']['geometry'],c['public']['d'],
                c['instance']['s0'],c['public']['T']) for c in configs})],
        'repetition_policy':{'trials_per_configuration':max(repetitions,default=0),
                             'trial_ids':list(range(max(repetitions,default=0))),
                             'selection':'all predeclared trials; no completed-subset replacement'},
        'expected_methods_by_geometry':{geo:([('pb' if geo=='cube' else 'pdr')] if suite=='noise' else methods(geo))
                                        for geo in ('cube','ball')},
        'expected_regret_theorem':'original T^-2 schedule' if confidence_rule=='T^-2' else
            'fixed-confidence empirical protocol; original expected polylog guarantee not asserted',
        'noise_mode':noise_mode if suite=='noise' else None,
        'noise_rates':[rate for rate,_ in rates] if suite=='noise' else None}
    manifest=freeze_tasks([v[0] for v in values],[v[1] for v in values],metadata)
    from .runner import preflight
    manifest['preflight']={t['config_hash']:preflight(t['config']) for t in
                           {t['config_hash']:t for t in manifest['tasks']}.values()}
    return manifest
