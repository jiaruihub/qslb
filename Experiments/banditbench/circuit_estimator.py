"""Self-written gate QAE with certified noiseless and explicit noisy modes.

The circuit is evolved gate by gate by our NumPy simulator. Reusing its Born
law for independent repetitions saves classical compute only: all repetitions
retain their full source-call charge. The noiseless mode
certifies the whole median law before sampling; noisy mode remains diagnostic.
"""
from __future__ import annotations
from bisect import bisect_right
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import hashlib
import json

from .numerical import NumericUnresolved, ResourceLimit, rational, precision_schedule, check_resource
from .qae import plan_qae, _extend_uniform, _uniform_bounds, _decode
from .storage import io_path

BACKEND_ID='bounded-qae-circuit-v1'

def plan_circuit_qae(epsilon,log_alpha,H,sigma,backend=None):
    backend=backend or {}
    if backend.get('backend_id',BACKEND_ID)!=BACKEND_ID:raise ValueError('incorrect gate circuit backend')
    mode=backend.get('arithmetic_mode')
    if mode not in ('gate-certified','gate-floating-diagnostic'):
        raise NumericUnresolved('select gate-certified or explicit gate-floating-diagnostic arithmetic')
    if mode=='gate-certified':
        from .circuits import normalize_noise
        noise=normalize_noise(backend.get('noise'))
        if any(noise[k] for k in ('p1','p2','p_oracle')):
            raise ValueError('nonzero noise requires separately labelled gate-floating-diagnostic mode')
    core=dict(backend);core['backend_id']='bounded-qae-spectral-v1'
    plan=plan_qae(epsilon,log_alpha,H,sigma,core)
    plan.update(backend_id=BACKEND_ID,execution_kind='self-written-gate-simulation',
        arithmetic_mode=mode,noise=backend.get('noise',{'mode':'none'}),
        gate_numerics_guarantee='certify_noiseless_circuit_and_median_before_sampling' if mode=='gate-certified'
                                else 'uncertified_simulator_TV; diagnostic numerical experiment')
    plan['numerical_allocation'].update(kernel_tv_bound=None,
        source_encoding_mean_bias='certify_from_finite_angle_at_execution',
        evolution_error='certified_unitary_forward_error_and_direct_median_tail' if mode=='gate-certified'
                        else 'floating_gate_evolution; no_rigorous_TV_certificate')
    return plan

@lru_cache(maxsize=8)
def _cumulative(probabilities):
    values=[rational(p) for p in probabilities]
    if not values or any(p<0 for p in values):raise NumericUnresolved('invalid circuit Born probabilities')
    total=sum(values,Fraction(0))
    if not total:raise NumericUnresolved('zero circuit probability mass')
    running=Fraction(0);out=[]
    for p in values:running+=p/total;out.append(running)
    return tuple(out)

def sample_born(probabilities,rng,resources=None,state=None):
    """Draw from all represented Born weights using extendable random bits.

    Rational normalization and exact cumulative comparisons avoid erasing small
    positive tails through a float cumulative sum. This certifies only sampling
    the supplied floating distribution, not the preceding gate evolution.
    """
    state={} if state is None else state;resources=resources or {}
    cumulative=_cumulative(tuple(probabilities))
    for bits in precision_schedule(resources):
        check_resource(resources)
        while state.get('bits',0)<bits:_extend_uniform(state,rng)
        lo,hi=_uniform_bounds(state);k=bisect_right(cumulative,lo)
        if k<len(cumulative) and hi<=cumulative[k]:return k
    raise NumericUnresolved('circuit Born sampling boundary remains unresolved')

def sample_circuit_qae(plan,p,rng,resources=None,state=None):
    resources=resources or {};state={} if state is None else state
    certified=plan.get('arithmetic_mode')=='gate-certified'
    from .config import digest
    identity=digest({'p':str(rational(p)),'M':plan['M'],'R':plan['R'],
        'epsilon':plan['epsilon'],'H':plan['H'],'log_alpha':plan['log_alpha'],
        'alpha_fraction':plan.get('alpha_fraction'),'noise':plan.get('noise'),
        'arithmetic_mode':plan.get('arithmetic_mode'),'budget_profile':plan.get('budget_profile'),'q':plan['q']})
    if state.get('law_identity',identity)!=identity:raise ValueError('gate_law_request_identity_mismatch')
    state['law_identity']=identity
    M,R=int(plan['M']),int(plan['R'])
    from .runtime import exceeds
    if M and exceeds(resources,'max_phase_qubits',M.bit_length()-1,8):raise ResourceLimit('max_phase_qubits')
    if exceeds(resources,'max_qpe_resolution',M,2**40):raise ResourceLimit('max_qpe_resolution')
    if exceeds(resources,'max_votes',R,2000000):raise ResourceLimit('max_votes')
    if not M:
        from .circuits import normalize_noise,COMPILER_ID
        noise=normalize_noise(plan.get('noise'))
        metadata={'backend_id':BACKEND_ID,'compiler_id':COMPILER_ID,
            'execution_kind':'deterministic-range-certificate',
            'qubits':0,'num_qubits':0,'phase_qubits':0,'M':0,
            'compiled_gate_counts_per_vote':{},'compiled_depth':0,
            'noise':noise,'affected_registers':{'noise':[]},
            'simulator':{'simulation_mode':'not_run_range_certificate','basis_gate_applications':0}}
        return 0.0,{'backend_id':BACKEND_ID,'range_certificate':'epsilon>=H',
            'statistical_guarantee':'deterministic_range_certificate',
            'actual_estimator_queries':0,'kernel_tv_bound':'0_range_output',
            'circuit':metadata,'noise':noise,
            'compiled_gate_counts_logical_request':{},
            'logical_noise_channel_locations':0,
            'distribution_evolutions_computed':0,'logical_independent_circuit_repetitions':0}
    law=state
    if 'law_reference' in state:
        reference=state['law_reference'];name=reference['name']
        if Path(name).name!=name or not name.startswith('gate-law-'):raise ValueError('invalid_gate_law_reference')
        if not resources.get('artifact_dir'):raise ValueError('missing_gate_law_artifact_directory')
        raw=io_path(Path(resources['artifact_dir'])/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=reference['sha256']:raise ValueError('gate_law_artifact_checksum_mismatch')
        law=json.loads(raw.decode('utf-8'))
        if law['law_identity']!=identity:raise ValueError('gate_law_artifact_identity_mismatch')
    if 'probabilities' not in law:
        from .circuits import probability_distribution
        probabilities,metadata=probability_distribution(p,M.bit_length()-1,
                         noise=plan.get('noise'),resources={**resources,'certify_unitary':certified,
                             'evolution_state':state.setdefault('evolution',{})})
        encoding=metadata.get('source_encoding_probability_error_upper')
        if encoding is None:raise NumericUnresolved('missing finite-angle source encoding certificate')
        if 2*rational(plan['H'])*rational(encoding)>rational(plan['epsilon'])/4:
            raise NumericUnresolved('finite-angle source bias exceeds allocated epsilon/4')
        law['probabilities']=[str(rational(v)) for v in probabilities] if certified else [float(v) for v in probabilities]
        law['circuit_metadata']=metadata
        law['decoded_values']=[_decode(plan,k,resources)[0] for k in range(M)]
        if certified:
            from .gate_certification import certify_qae_law
            certificate=metadata['simulator']['forward_error_certificate']
            law['statistical_certificate']=certify_qae_law(plan,law['probabilities'],
                law['decoded_values'],p,certificate['measurement_tv_upper'],resources)
    if certified and 'statistical_certificate' not in law:
        raise NumericUnresolved('missing_gate_median_certificate')
    if resources.get('artifact_dir') and 'law_reference' not in state:
        # Freeze large immutable tables once. The owner checkpoints evolving
        # votes/counters/RNG in groups; law publication must be acknowledged
        # durably before retiring the former evolution array.
        from .storage import atomic_json
        payload={key:law[key] for key in ('law_identity','probabilities','circuit_metadata','decoded_values')}
        if 'statistical_certificate' in law:payload['statistical_certificate']=law['statistical_certificate']
        path=io_path(Path(resources['artifact_dir'])/('gate-law-'+digest(payload)+'.json'))
        if not path.exists():atomic_json(path,payload,shared=True)
        raw=path.read_bytes()
        if json.loads(raw.decode('utf-8'))!=payload:raise ValueError('gate_law_artifact_content_mismatch')
        state['law_reference']={'name':path.name,'sha256':hashlib.sha256(raw).hexdigest()}
        law=payload
        for key in ('probabilities','circuit_metadata','decoded_values','statistical_certificate'):state.pop(key,None)
        from .evolution import retire_evolution
        retire_evolution(resources,state)
    state.setdefault('votes',[]);state.setdefault('completed_votes',len(state['votes']))
    state.setdefault('actual_estimator_queries',len(state['votes'])*(2*M-1))
    limit=int(resources.get('budget_vote_limit',R))
    if not len(state['votes'])<=limit<=R:raise ValueError('invalid physical budget vote limit')
    while len(state['votes'])<limit:
        check_resource(resources)
        k=sample_born(law['probabilities'],rng,resources,state.setdefault('pending_uniform',{}))
        state.pop('pending_uniform',None);state['votes'].append(k)
        state['completed_votes']=len(state['votes']);state['actual_estimator_queries']+=2*M-1
        callback=resources.get('on_vote')
        if callback is not None:callback(2*M-1,state)
    if limit<R:
        return None,{'incomplete_budget_prefix':True,'completed_votes':len(state['votes']),
                     'original_required_votes':R,'feedback_delivered':False,
                     'actual_estimator_queries':state['actual_estimator_queries']}
    values=[law['decoded_values'][k] for k in state['votes']]
    value=sorted(values)[R//2]
    metadata=law['circuit_metadata']
    vote_gates=metadata.get('compiled_gate_counts_per_vote',{})
    request_gates={k:R*int(v) for k,v in vote_gates.items()}
    noise=metadata.get('noise',{})
    locations=plan['q'] if noise.get('mode')=='per-oracle' else sum(request_gates.values()) if noise.get('mode')=='per-gate' else 0
    reported_metadata=metadata
    if state.get('law_reference'):
        reported_metadata={key:value for key,value in metadata.items() if key!='source_calls'}
        reported_metadata.update(source_call_count=len(metadata.get('source_calls',[])),law_reference=state['law_reference'])
    return value,{'backend_id':BACKEND_ID,'actual_estimator_queries':plan['N'],
        'votes':list(state['votes']),'completed_votes':R,
        'circuit':reported_metadata,'noise':plan.get('noise'),
        'numerical_status':'certified_noiseless_gate_QME' if certified else 'diagnostic_floating_gate_evolution',
        'kernel_tv_bound':metadata['simulator']['forward_error_certificate']['measurement_tv_upper'] if certified else None,
        'statistical_guarantee':'certified_bounded_QME_interface' if certified else 'uncovered_by_noiseless_interval_QAE_theorem',
        'statistical_certificate':law.get('statistical_certificate'),
        'born_sampler':'exact_rational_normalization_of_represented_full_distribution',
        'distribution_evolutions_computed':int(not metadata.get('simulator',{}).get('distribution_reused_from_worker_cache',False)),
        'logical_independent_circuit_repetitions':R,
        'compiled_gate_counts_logical_request':request_gates,
        'logical_noise_channel_locations':locations}


def execute_unmeasured_prefix(plan,p,source_calls,resources=None):
    """Evolve exactly one unfinished vote up to its charged source boundary.

    The physical prefix has no decoded observation or estimator feedback. It
    leaves M/R/q unchanged and is used only when the total query budget ends.
    """
    from .circuits import build_qae_circuit
    from .gate_simulator import simulate_circuit
    resources=resources or {};M=int(plan['M'])
    if not 0<source_calls<2*M-1:raise ValueError('invalid unfinished vote prefix')
    circuit,metadata=build_qae_circuit(p,M.bit_length()-1,noise=plan.get('noise'),resources=resources,
                                     source_call_limit=int(source_calls))
    seen=len(metadata['source_calls'])
    if seen!=source_calls:raise ValueError('missing physical source boundary')
    _,diag=simulate_circuit(circuit,resources={**resources,'certify_unitary':plan['arithmetic_mode']=='gate-certified'})
    return {'source_calls_executed':seen,'original_M':M,'original_R':plan['R'],
            'basis_gate_applications':diag['basis_gate_applications'],
            'feedback_delivered':False,'simulation':diag,'stop':'unmeasured_source_boundary'}
