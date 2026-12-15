"""Gate-construction acceptance independent of the spectral sampler."""
from fractions import Fraction
import math
import json

import numpy as np
import pytest

from banditbench.circuits import (build_qae_circuit,probability_distribution,
    ry_gates,compile_gates,normalize_noise,preparation_gate_counts,export_circuit)
from banditbench.gate_simulator import gate_matrix,apply_unitary_statevector
from banditbench.numerical import ResourceLimit


def analytic(p,m):
    M=1<<m
    if p==0:
        result=np.zeros(M);result[0]=1;return result
    if p==1:
        result=np.zeros(M);result[M//2]=1;return result
    theta=math.asin(math.sqrt(float(p)))
    k=np.arange(M)
    def kernel(t):
        z=M*t-k
        return (np.sinc(z)/np.sinc(z/M))**2
    return (kernel(theta/math.pi)+kernel(-theta/math.pi))/2


@pytest.mark.parametrize('m',[4,6,8])
@pytest.mark.parametrize('p',[Fraction(1,4),Fraction(3,8),Fraction(1,2),Fraction(3,4)])
def test_actual_basis_gate_evolution_matches_complete_kernel(m,p):
    probs,meta=probability_distribution(p,m)
    assert len(probs)==1<<m
    assert np.max(abs(probs-analytic(p,m)))<2e-12
    assert abs(probs.sum()-1)<1e-13
    assert meta['total_sampler_queries']==2*(1<<m)-1
    assert sum(meta['logical_queries_counts'].values())==2*(1<<m)-1
    assert meta['simulator']['rigorous_total_variation_certificate'] is False


@pytest.mark.parametrize('p',[Fraction(0),Fraction(1),Fraction(1,2)])
def test_exact_grid_and_endian_convention(p):
    probs,_=probability_distribution(p,4)
    reference=analytic(p,4)
    assert np.max(abs(probs-reference))<2e-13


@pytest.mark.parametrize('angle',[0.,.2,-.9,math.pi])
def test_source_decomposition_is_SU2_Ry_not_an_untracked_phase(angle):
    matrix=np.eye(2,dtype=complex)
    for g in ry_gates(angle,0):
        matrix=gate_matrix(g['name'],g['params'])@matrix
    reference=np.array([[math.cos(angle/2),-math.sin(angle/2)],
                        [math.sin(angle/2),math.cos(angle/2)]])
    assert np.max(abs(matrix-reference))<3e-16
    assert abs(np.linalg.det(matrix)-1)<5e-16


def test_source_encoding_certificate_encloses_compiled_rotation_error():
    import mpmath as mp
    mp.mp.prec=300
    for p in [Fraction(0),Fraction(1,4),Fraction(3,8),Fraction(1,2),Fraction(1)]:
        circuit,meta=build_qae_circuit(p,2)
        initial=[]
        for g in circuit['gates']:
            if g['name']=='barrier':break
            initial.append(g)
        angle=next(g['params'][0] for g in initial if g['name']=='rz')
        af=Fraction.from_float(angle)
        exact_angle=mp.mpf(af.numerator)/af.denominator
        error=abs(mp.sin(exact_angle/2)**2-mp.mpf(p.numerator)/p.denominator)
        bound=Fraction(meta['source_encoding_probability_error_upper'])
        assert error<=mp.mpf(bound.numerator)/bound.denominator
        assert sum(meta['preparation_gate_counts'].values())==4


def test_controlled_source_calls_and_oracle_noise_locations_are_retained():
    circuit,meta=build_qae_circuit(Fraction(3,8),4,{'mode':'per-oracle','p_oracle':'0.001'})
    sources=[g for g in circuit['gates'] if g['name']=='barrier' and g.get('metadata',{}).get('source_call')]
    channels=[g for g in circuit['gates'] if g['name']=='depolarize']
    assert len(sources)==len(channels)==31
    assert sources[0]['metadata']['source_call']=='forward_uncontrolled'
    assert [g['metadata']['source_call'] for g in sources[1:3]]==['inverse_controlled','forward_controlled']
    assert all(g['qubits']==[4] for g in channels)
    assert meta['noise_channel_instances']==31
    assert set(meta['compiled_gate_counts'])<= {'rz','sx','x','cx'}
    assert len(channels)==meta['simulator']['explicit_oracle_noise_channels'] if 'simulator' in meta else True


@pytest.mark.parametrize('mode,key',[('per-gate','p2'),('per-oracle','p_oracle')])
def test_noise_is_actual_channel_evolution_and_zero_noise_agrees(mode,key):
    p=Fraction(3,8)
    ideal,_=probability_distribution(p,3)
    zero,zmeta=probability_distribution(p,3,{'mode':mode,key:'0'})
    noisy,nmeta=probability_distribution(p,3,{'mode':mode,key:'0.01'})
    assert np.array_equal(zero,ideal)
    assert np.max(abs(noisy-ideal))>1e-4
    assert nmeta['simulator']['simulation_mode']=='density_matrix'
    assert nmeta['simulator']['noise_channel_applications']>0
    assert nmeta['numerical_validation']['noise_guarantee']=='uncovered'
    assert zmeta['noise']['measurement']=='ideal'


def test_compiler_respects_source_and_noise_boundaries():
    sx={'name':'sx','qubits':[0],'params':[]}
    marker={'name':'barrier','qubits':[0],'params':[]}
    assert compile_gates([sx,sx])[0]['name']=='x'
    assert [g['name'] for g in compile_gates([sx,marker,sx])]==['sx','barrier','sx']
    with pytest.raises(ValueError):normalize_noise({'mode':'none','p2':'.001'})
    with pytest.raises(ValueError):normalize_noise({'mode':'per-oracle','p_oracle':'.1','p2':'.1'})
    with pytest.raises(ResourceLimit):build_qae_circuit(Fraction(1,2),12)
    with pytest.raises(ResourceLimit):build_qae_circuit(Fraction(1,2),8,resources={'memory_bytes':1000})


def test_exports_are_actual_sdk_free_gate_IR(tmp_path):
    circuit,meta=build_qae_circuit(Fraction(3,8),3,resources={'export_path':str(tmp_path/'test')})
    paths=meta['export_paths'];saved=json.loads(open(paths['ir'],encoding='utf-8').read())
    assert saved==circuit
    assert paths['qasm_includes_noise_channels'] is False
    assert 'OPENQASM 3.0' in open(paths['unitary_qasm3'],encoding='utf-8').read()
    assert preparation_gate_counts()==meta['preparation_gate_counts']
