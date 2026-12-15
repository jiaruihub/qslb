"""Self-written gate-level signed-Bernoulli QAE, with no quantum SDK.

Every Grover iterate is expanded.  In particular, a controlled power is not
replaced by one large-angle rotation: its inverse/forward source calls remain
physical gate blocks and separate oracle-noise locations.  The output is a
small-circuit IR understood by :mod:`gate_simulator`.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path

from .numerical import (ResourceLimit, NumericUnresolved, rational, bounds,
                        interval_context, as_interval, check_resource)

BASIS = ('rz', 'sx', 'x', 'cx')
BACKEND_ID = 'bounded-qae-circuit-v1'
COMPILER_ID = 'self-written-rz-sx-x-cx-v1'


def _gate(name, qubits, *params, **metadata):
    result = {'name': name, 'qubits': list(qubits), 'params': list(params)}
    if metadata: result['metadata'] = metadata
    return result


def ry_gates(angle, qubit):
    """An SU(2)-exact decomposition, without a hidden conditional phase.

    Chronological SX,RZ(a),SX,X gives SX† RZ(a) SX = RY(a), because
    X SX = SX†.  No approximate pi constants are needed for this identity.
    """
    return [_gate('sx', [qubit]), _gate('rz', [qubit], float(angle)),
            _gate('sx', [qubit]), _gate('x', [qubit])]


def _cry(angle, control, target):
    # The two RY half angles are exact binary opposites, so source phases cancel.
    return (ry_gates(float(angle)/2, target)+[_gate('cx', [control, target])]
            +ry_gates(-float(angle)/2, target)+[_gate('cx', [control, target])])


def _h(qubit):
    # RZ(pi/2) SX RZ(pi/2) = exp(-i*pi/4) H.  This global phase is
    # unconditional, including when this block conjugates a controlled X.
    return [_gate('rz', [qubit], math.pi/2), _gate('sx', [qubit]),
            _gate('rz', [qubit], math.pi/2)]


def _cz(control, target):
    return _h(target)+[_gate('cx', [control, target])]+_h(target)


def _cp(angle, control, target):
    # Controlled phase up to one unconditional circuit-wide global phase.
    return [_gate('rz', [control], angle/2), _gate('rz', [target], angle/2),
            _gate('cx', [control, target]), _gate('rz', [target], -angle/2),
            _gate('cx', [control, target])]


def compile_gates(gates, optimization_level=1):
    """Deterministic local compiler. This is not an SDK's optimization level.

    Level 1 folds adjacent same-wire SX pairs into X, cancels X pairs, and
    combines RZ angles only when their represented sum is exact. Barriers,
    source-call boundaries and noise instructions are never crossed.
    """
    if optimization_level not in (0, 1): raise ValueError('compiler level must be 0 or 1')
    if optimization_level == 0: return [dict(g) for g in gates]
    out = []
    for gate in gates:
        gate = dict(gate)
        if out and gate['qubits'] == out[-1]['qubits'] and gate['name'] in BASIS:
            previous = out[-1]
            if gate['name'] == previous['name'] == 'sx':
                out.pop(); gate = _gate('x', gate['qubits'])
                if out and out[-1]['name'] == 'x' and out[-1]['qubits'] == gate['qubits']:
                    out.pop(); continue
            elif gate['name'] == previous['name'] == 'x':
                out.pop(); continue
            elif gate['name'] == previous['name'] == 'rz':
                exact = rational(gate['params'][0])+rational(previous['params'][0])
                value = float(exact)
                if rational(value) == exact:
                    out.pop()
                    if exact == 0: continue
                    gate = _gate('rz', gate['qubits'], value)
        out.append(gate)
    return out


def normalize_noise(noise=None):
    noise = dict(noise or {})
    mode = noise.get('mode', noise.get('model', 'none'))
    aliases = {'ideal':'none', 'gate':'per-gate', 'oracle':'per-oracle'}
    mode = aliases.get(mode, mode)
    if mode not in ('none','per-gate','per-oracle'): raise ValueError('unknown circuit noise mode')
    p2 = rational(noise.get('p2', 0)); p1 = rational(noise.get('p1', p2/10))
    po = rational(noise.get('p_oracle', noise.get('probability', 0)))
    if any(not 0 <= p <= 1 for p in (p1,p2,po)): raise ValueError('noise probabilities must lie in [0,1]')
    if mode == 'none' and any((p1,p2,po)): raise ValueError('nonzero noise with mode none')
    if mode == 'per-gate' and po: raise ValueError('per-gate and per-oracle groups must remain separate')
    if mode == 'per-oracle' and any((p1,p2)): raise ValueError('per-oracle and per-gate groups must remain separate')
    return {'mode':mode, 'model':mode, 'p1':float(p1), 'p2':float(p2),
            'p_oracle':float(po), 'channel':'(1-p)*rho+p*I/2^k',
            'measurement':'ideal','reset':'ideal'}


def _angle_and_source_certificate(p):
    """Certify the probability of the actual compiled four-gate source."""
    p = rational(p)
    if not 0 <= p <= 1: raise ValueError('source probability must lie in [0,1]')
    ctx = interval_context(212)
    pp = as_interval(ctx,p)
    if p == 0: angle = 0.0
    elif p == 1: angle = math.pi
    else:
        raw = 2*ctx.atan2(ctx.sqrt(pp),ctx.sqrt(1-pp))
        lo,hi = bounds(raw);angle = float((lo+hi)/2)
    gates = compile_gates(ry_gates(angle,0))
    # Complex interval vectors represented as (real interval, imag interval).
    def add(a,b): return a[0]+b[0],a[1]+b[1]
    def mul(a,b): return a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0]
    half = ctx.mpf(1)/2
    sx = [[(half,half),(half,-half)],[(half,-half),(half,half)]]
    v = [(ctx.mpf(1),ctx.mpf(0)),(ctx.mpf(0),ctx.mpf(0))]
    for g in gates:
        if g['name']=='x':v=v[::-1]
        elif g['name']=='sx':
            v=[add(mul(sx[i][0],v[0]),mul(sx[i][1],v[1])) for i in range(2)]
        elif g['name']=='rz':
            a=as_interval(ctx,g['params'][0])/2
            v=[mul((ctx.cos(a),-ctx.sin(a)),v[0]),mul((ctx.cos(a),ctx.sin(a)),v[1])]
        else:raise AssertionError('unexpected source compiler output')
    error = abs(v[1][0]**2+v[1][1]**2-pp)
    upper=bounds(error)[1]
    return angle, {'source_encoding_probability_error_upper':str(upper),
                   'source_certificate':'outward_interval_evolution_of_actual_compiled_preparation',
                   'source_certificate_precision_bits':212,
                   'preparation_gate_counts':dict(Counter(g['name'] for g in gates)),
                   'preparation_depth':len(gates)}


def preparation_gate_counts(p=None):
    """Source gate cost; p is accepted only for uniform caller conventions."""
    return {'sx':2,'rz':1,'x':1}


def _preflight(m, resources, density=False,source_call_limit=None):
    from .runtime import exceeds
    if type(m) is not int or m<1: raise ValueError('phase_qubits must be an integer >=1')
    maximum=resources.get('max_phase_qubits',resources.get('max_circuit_phase_qubits',8))
    if maximum is not None and m>maximum: raise ResourceLimit('max_circuit_phase_qubits')
    M=1<<m;n=m+1
    if exceeds(resources,'max_circuit_qubits',n,maximum+1 if maximum is not None else None): raise ResourceLimit('max_circuit_qubits')
    if exceeds(resources,'max_qpe_resolution',M,2**40):raise ResourceLimit('max_qpe_resolution')
    calls=2*M-1 if source_call_limit is None else source_call_limit
    if exceeds(resources,'max_circuit_source_calls',calls,100000): raise ResourceLimit('max_circuit_source_calls')
    state_bytes=16*(4**n if density else 2**n)
    estimate=8*state_bytes+1000*(64*(M if source_call_limit is None else calls)+8*m*m+100)
    if exceeds(resources,'memory_bytes',estimate,2**31):raise ResourceLimit('circuit_memory_forecast')
    return {'state_bytes':state_bytes,'conservative_working_memory_forecast':estimate}


def _depth(gates,n,include_noise=False):
    clocks=[0]*n
    for g in gates:
        if g['name'] not in BASIS and not (include_noise and g['name']=='depolarize'):continue
        tick=max(clocks[q] for q in g['qubits'])+1
        for q in g['qubits']:clocks[q]=tick
    return max(clocks,default=0)


def build_qae_circuit(p,phase_qubits,noise=None,compile=True,resources=None,*,source_call_limit=None):
    """Build actual basis gates and source-boundary noise instructions."""
    resources=resources or {};check_resource(resources)
    noise=normalize_noise(noise);m=phase_qubits
    density=any(noise[k] for k in ('p1','p2','p_oracle'))
    if source_call_limit is not None and (type(source_call_limit) is not int or not 0<source_call_limit<2*(1<<m)-1):
        raise ValueError('source prefix must be a positive proper vote prefix')
    memory=_preflight(m,resources,density,source_call_limit)
    angle,certificate=_angle_and_source_certificate(p)
    M=1<<m;reward=m;gates=[];source_calls=[]
    class PrefixComplete(Exception):pass
    def source(inverse=False,control=None):
        kind=('inverse' if inverse else 'forward')+('_controlled' if control is not None else '_uncontrolled')
        gates.extend(ry_gates(-angle if inverse else angle,reward) if control is None
                     else _cry(-angle if inverse else angle,control,reward))
        source_calls.append({'kind':kind,'reward_qubits':[reward],
                             'control_qubits':[] if control is None else [control]})
        gates.append(_gate('barrier',list(range(m+1)),source_call=kind,ordinal=len(source_calls)))
        if noise['mode']=='per-oracle' and noise['p_oracle']:
            gates.append(_gate('depolarize',[reward],noise['p_oracle'],source_call=kind))
        if source_call_limit is not None and len(source_calls)==source_call_limit:raise PrefixComplete()
    try:
        source()
        for q in range(m):gates.extend(_h(q))
        for control in range(m):
            for _ in range(1<<control):
                check_resource(resources)
                gates.extend(_cz(control,reward));source(True,control)
                gates.extend(_cz(control,reward));source(False,control)
        # Inverse QFT is never built for an unfinished physical prefix.
        for q in range(m//2):
            r=m-1-q;gates.extend([_gate('cx',[q,r]),_gate('cx',[r,q]),_gate('cx',[q,r])])
        for j in range(m):
            for k in range(j):gates.extend(_cp(-math.pi/(1<<(j-k)),k,j))
            gates.extend(_h(j))
    except PrefixComplete:
        pass
    before=len(gates)
    if compile:gates=compile_gates(gates,1)
    counts=Counter(g['name'] for g in gates if g['name'] in BASIS)
    qcounts={kind:sum(s['kind']==kind for s in source_calls) for kind in
             ('forward_uncontrolled','inverse_uncontrolled','forward_controlled','inverse_controlled')}
    channels=sum(g['name']=='depolarize' for g in gates)
    ir={'schema_version':1,'num_qubits':m+1,'phase_qubits':list(range(m)),
        'reward_qubits':[reward],'gates':gates,'noise':noise}
    metadata={'backend_id':BACKEND_ID,'compiler_id':COMPILER_ID,'basis_gates':list(BASIS),
        'optimization_level':1 if compile else 0,'optimization_definition':'deterministic adjacent exact folds with protected source boundaries',
        'compilation_seed':17,'compilation_is_deterministic_seed_unused':True,
        'coupling_graph':'all-to-all','routing_overhead':0,'num_qubits':m+1,'qubits':m+1,
        'phase_qubits':m,'reward_qubits':[reward],'M':M,
        'query_counts':qcounts,'logical_queries_counts':qcounts,'total_sampler_queries':len(source_calls),
        'original_full_vote_queries':2*M-1,'unfinished_prefix':source_call_limit is not None,
        'source_calls':source_calls,'physical_source_sequence':'prepare; (inverse_controlled, forward_controlled) per Grover iterate',
        'compiled_gate_counts':dict(counts),'compiled_gate_counts_per_vote':dict(counts),
        'compiled_depth':_depth(gates,m+1),'compiled_depth_with_channels':_depth(gates,m+1,True),
        'uncompiled_instruction_count':before,'compiled_instruction_count':len(gates),
        'num_1q_gates':sum(counts[g] for g in ('rz','sx','x')),'num_2q_gates':counts['cx'],
        'cx_count':counts['cx'],'noise':noise,'noise_channel_instances':channels,
        'noise_locations':len(source_calls) if noise['mode']=='per-oracle' else sum(counts.values()) if noise['mode']=='per-gate' else 0,
        'affected_registers':{'noise':['reward'] if noise['mode']=='per-oracle' else ['phase','reward'] if noise['mode']=='per-gate' else [],
                              'reward_qubit':reward,'phase_qubits':list(range(m))},
        'numerical_validation':{'source_encoding':'certified_interval',
             'compiled_gate_evolution':'floating_point_diagnostic_not_a_rigorous_kernel_TV_certificate',
             'noise_guarantee':'uncovered' if noise['mode']!='none' else 'noiseless_numerical_validation_only'},
        **memory,**certificate}
    check_resource(resources)
    if resources.get('export_path'):metadata['export_paths']=export_circuit(ir,resources['export_path'])
    return ir,metadata


def export_circuit(circuit,path):
    """Save the actual SDK-free IR. Its gate angles are environment-side data."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    from .storage import atomic_json
    jsonpath=path.with_suffix('.circuit.json');atomic_json(jsonpath,circuit)
    textpath=path.with_suffix('.circuit.txt')
    textpath.write_text('\n'.join(f"{i:06d} {g['name']} q={g['qubits']} params={g['params']} {g.get('metadata',{})}"
                               for i,g in enumerate(circuit['gates']))+'\n',encoding='utf-8')
    # QASM describes the unitary gate skeleton. Channels remain explicit in IR.
    qasm=['OPENQASM 3.0;',
          '// Self-contained definitions using the language-native U and gphase.',
          'gate rz(theta) a { gphase(-theta/2); U(0,0,theta) a; }',
          'gate sx a { gphase(pi/4); U(pi/2,-pi/2,pi/2) a; }',
          'gate x a { U(pi,0,pi) a; }',
          'gate cx a,b { ctrl @ x a,b; }',f"qubit[{circuit['num_qubits']}] q;",
          '// Noise channels are in the .circuit.json IR, not this unitary skeleton.']
    for g in circuit['gates']:
        name=g['name'];qs=', '.join(f'q[{q}]' for q in g['qubits'])
        if name=='barrier':qasm.append(f'barrier {qs};')
        elif name=='depolarize':qasm.append('// depolarize '+str(g['params'][0])+' '+qs)
        elif name=='rz':qasm.append(f"rz({repr(g['params'][0])}) {qs};")
        else:qasm.append(f'{name} {qs};')
    qpath=path.with_suffix('.unitary.qasm3');qpath.write_text('\n'.join(qasm)+'\n',encoding='utf-8')
    return {'ir':str(jsonpath),'text':str(textpath),'unitary_qasm3':str(qpath),
            'qasm_includes_noise_channels':False}


_DIAGNOSTIC_GATE_LAWS = __import__('collections').OrderedDict()


def probability_distribution(p,phase_qubits,noise=None,resources=None):
    """Evolve the actual constructed gate list, never a replacement QAE law."""
    import copy
    import hashlib
    import json
    resources=resources or {}
    circuit,metadata=build_qae_circuit(p,phase_qubits,noise,True,resources)
    # Repeated PB/PDR requests often have exactly the same circuit. Reusing its
    # deterministic Born law saves classical evolution only. Votes, RNG draws,
    # full request price and noise locations remain fresh/logically unchanged.
    # The builder still checks this request's resource caps before lookup.
    use_cache=(resources.get('reuse_diagnostic_gate_laws',False)
               and not resources.get('certify_unitary',False)
               and not resources.get('evolution_state',{}).get('array'))
    if use_cache:
        from .runtime import exceeds
        from .numerical import ResourceLimit
        noisy=any(metadata['noise'].get(k,0) for k in ('p1','p2','p_oracle'))
        if noisy and exceeds(resources,'max_density_qubits',circuit['num_qubits'],9):
            raise ResourceLimit('max_density_qubits')
        if exceeds(resources,'max_circuit_operations',len(circuit['gates']),resources.get('max_circuit_gates',200000)):
            raise ResourceLimit('max_circuit_gates')
        key=hashlib.sha256(json.dumps({'circuit':circuit,
            'validation_tolerance':resources.get('simulation_validation_tolerance',1e-8)},
            sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if key in _DIAGNOSTIC_GATE_LAWS:
            probabilities,simulator=copy.deepcopy(_DIAGNOSTIC_GATE_LAWS[key])
            _DIAGNOSTIC_GATE_LAWS.move_to_end(key)
            metadata['simulator']=simulator
            for field in ('basis_gate_applications','noise_channel_applications',
                          'one_qubit_gate_noise_channels','two_qubit_gate_noise_channels',
                          'explicit_oracle_noise_channels'):
                simulator['template_'+field]=simulator.get(field,0)
                simulator[field]=0
            simulator['distribution_reused_from_worker_cache']=True
            return probabilities,metadata
    from .gate_simulator import simulate_circuit
    probabilities,diagnostics=simulate_circuit(circuit,noise=metadata['noise'],resources=resources)
    metadata['simulator']=diagnostics
    if diagnostics.get('rigorous_total_variation_certificate'):
        metadata['numerical_validation'].update(compiled_gate_evolution='certified_unitary_forward_error',
                                                noise_guarantee='noiseless_unitary_certificate')
    if use_cache:
        _DIAGNOSTIC_GATE_LAWS[key]=copy.deepcopy((probabilities,diagnostics))
        while len(_DIAGNOSTIC_GATE_LAWS)>16:
            _DIAGNOSTIC_GATE_LAWS.popitem(last=False)
    return probabilities,metadata


circuit_distribution=probability_distribution
