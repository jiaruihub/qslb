"""Independent full-Kronecker references for the small local gate interpreter."""
import copy
import itertools

import numpy as np
import pytest

from banditbench.gate_simulator import (gate_matrix, apply_unitary_statevector,
    apply_unitary_density, depolarize_density, phase_marginal, simulate_circuit)
from banditbench.numerical import ResourceLimit


def lift(matrix, qubits, n):
    """Slow reference using explicit basis-bit arithmetic, not tensor reshapes."""
    out=np.zeros((2**n,2**n),dtype=complex)
    for source in range(2**n):
        local=sum(((source>>q)&1)<<j for j,q in enumerate(qubits))
        cleared=source
        for q in qubits:cleared&=~(1<<q)
        for target in range(2**len(qubits)):
            destination=cleared+sum(((target>>j)&1)<<q for j,q in enumerate(qubits))
            out[destination,source]=matrix[target,local]
    return out


@pytest.mark.parametrize('name,qubits,params',[
    ('rz',[0],[.731]),('rz',[2],[-1.912]),('sx',[1],[]),('x',[2],[]),
    ('cx',[0,2],[]),('cx',[2,0],[]),('cx',[1,2],[])])
def test_local_unitaries_match_full_lift_on_state_and_density(name,qubits,params):
    rng=np.random.default_rng(2026102601)
    psi=rng.normal(size=8)+1j*rng.normal(size=8);psi/=np.linalg.norm(psi)
    rho=np.outer(psi,psi.conj())
    matrix=gate_matrix(name,params);full=lift(matrix,qubits,3)
    actual=apply_unitary_statevector(psi,matrix,qubits,3)
    actual_rho=apply_unitary_density(rho,matrix,qubits,3)
    np.testing.assert_allclose(actual,full@psi,atol=3e-15,rtol=0)
    np.testing.assert_allclose(actual_rho,full@rho@full.conj().T,atol=3e-15,rtol=0)


def pauli_twirl(rho,targets,n):
    paulis=[np.eye(2),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
    result=np.zeros_like(rho)
    for selected in itertools.product(paulis,repeat=len(targets)):
        local=np.array([[1]],dtype=complex)
        for matrix in reversed(selected):local=np.kron(local,matrix)
        full=lift(local,targets,n)
        result+=full@rho@full.conj().T/(4**len(targets))
    return result


@pytest.mark.parametrize('targets',[[0],[2],[0,2],[2,1],[0,1,2]])
@pytest.mark.parametrize('p',[0.,.2,1.])
def test_local_depolarization_matches_independent_pauli_twirl(targets,p):
    rng=np.random.default_rng(16)
    raw=rng.normal(size=(8,4))+1j*rng.normal(size=(8,4))
    rho=raw@raw.conj().T;rho/=np.trace(rho)
    result=depolarize_density(rho,targets,p,3)
    expected=(1-p)*rho+p*pauli_twirl(rho,targets,3)
    np.testing.assert_allclose(result,expected,atol=3e-15,rtol=0)
    assert abs(np.trace(result)-1)<3e-15
    assert np.linalg.eigvalsh(result)[0]>-3e-15


def test_partial_replacement_preserves_remote_product_state_and_bell_marginal():
    product=np.zeros((4,4),complex);product[0,0]=1
    expected=np.diag([.5,.5,0,0])
    np.testing.assert_allclose(depolarize_density(product,[0],1,2),expected,atol=0,rtol=0)
    bell=np.array([1,0,0,1],complex)/np.sqrt(2)
    np.testing.assert_allclose(depolarize_density(np.outer(bell,bell.conj()),[1],1,2),np.eye(4)/4,atol=2e-16,rtol=0)


def test_phase_register_order_is_little_endian_and_not_assumed_contiguous():
    values=np.arange(8,dtype=float);values/=values.sum()
    expected=np.zeros(4)
    for index,value in enumerate(values):expected[((index>>2)&1)+2*((index>>0)&1)]+=value
    np.testing.assert_array_equal(phase_marginal(values,[2,0],3),expected)
    c={'num_qubits':3,'phase_qubits':[2,0],'reward_qubits':[1],
       'gates':[{'name':'x','qubits':[2],'params':[]}]}
    probs,diag=simulate_circuit(c)
    np.testing.assert_array_equal(probs,[0,1,0,0])
    assert diag['simulation_mode']=='statevector'


def test_per_gate_channels_follow_each_physical_basis_gate():
    gates=[{'name':'sx','qubits':[0],'params':[]},
           {'name':'cx','qubits':[0,1],'params':[]},
           {'name':'rz','qubits':[1],'params':[.4]},
           {'name':'x','qubits':[0],'params':[]}]
    circuit={'num_qubits':2,'phase_qubits':[0,1],'reward_qubits':[1],'gates':gates}
    probabilities,diag=simulate_circuit(circuit,{'mode':'per-gate','p1':.02,'p2':.2})
    rho=np.zeros((4,4),complex);rho[0,0]=1
    for gate in gates:
        full=lift(gate_matrix(gate['name'],gate['params']),gate['qubits'],2)
        rho=full@rho@full.conj().T
        p=.2 if gate['name']=='cx' else .02
        rho=(1-p)*rho+p*pauli_twirl(rho,gate['qubits'],2)
    np.testing.assert_allclose(probabilities,np.diag(rho).real,atol=4e-15,rtol=0)
    assert diag['one_qubit_gate_noise_channels']==3
    assert diag['two_qubit_gate_noise_channels']==1
    assert diag['noise_channel_applications']==4
    assert diag['rigorous_total_variation_certificate'] is False


def test_explicit_oracle_channel_only_touches_reward_register():
    # Phase q0 is |1>; replacing reward q1 must never flip it.
    c={'num_qubits':2,'phase_qubits':[0],'reward_qubits':[1],
       'noise':{'mode':'per-oracle','p_oracle':1},
       'gates':[{'name':'x','qubits':[0],'params':[]},
                {'name':'depolarize','qubits':[1],'params':[1]}]}
    probabilities,diag=simulate_circuit(c)
    np.testing.assert_array_equal(probabilities,[0,1])
    assert diag['explicit_oracle_noise_channels']==1
    assert diag['one_qubit_gate_noise_channels']==0
    c0=copy.deepcopy(c);c0['gates'][1]['params']=[0];c0['noise']['p_oracle']=0
    ideal,diag0=simulate_circuit(c0)
    np.testing.assert_array_equal(ideal,probabilities)
    assert diag0['simulation_mode']=='statevector'


def test_resource_and_input_failures_are_explicit():
    c={'num_qubits':3,'phase_qubits':[0],'reward_qubits':[2],
       'gates':[{'name':'x','qubits':[0]}]}
    with pytest.raises(ResourceLimit):simulate_circuit(c,resources={'max_circuit_qubits':2})
    with pytest.raises(ResourceLimit):simulate_circuit(c,resources={'memory_bytes':1})
    calls=[]
    def check():
        calls.append(1)
        if len(calls)==2:raise ResourceLimit('injected gate boundary stop')
    with pytest.raises(ResourceLimit):simulate_circuit(c,resources={'check':check})
    bad=copy.deepcopy(c);bad['gates'][0]['qubits']=[0,0]
    with pytest.raises(ValueError):simulate_circuit(bad)
    with pytest.raises(ValueError):simulate_circuit(c,noise={'mode':'per-oracle','p_oracle':'1/1000'})


def test_rational_noise_rates_are_accepted_without_changing_the_channel():
    c={'num_qubits':1,'phase_qubits':[0],'reward_qubits':[],
       'gates':[{'name':'x','qubits':[0],'params':[]}]}
    a,metadata=simulate_circuit(c,noise={'mode':'per-gate','p1':'1/10','p2':'1/100'})
    np.testing.assert_allclose(a,[.05,.95],atol=2e-16,rtol=0)
    assert metadata['noise']['p1']==.1


def test_compiled_oracle_channels_follow_each_actual_source_call():
    from fractions import Fraction
    from banditbench.circuits import build_qae_circuit
    circuit,metadata=build_qae_circuit(Fraction(3,8),3,
        noise={'mode':'per-oracle','p_oracle':'1/1000'})
    gates=circuit['gates'];markers=[]
    for index,gate in enumerate(gates):
        if gate['name']=='barrier' and 'source_call' in gate.get('metadata',{}):
            markers.append(gate['metadata']['source_call'])
            following=gates[index+1]
            assert following['name']=='depolarize'
            assert following['qubits']==[3]
            assert following['params']==[.001]
            assert following['metadata']['source_call']==markers[-1]
    assert markers[0]=='forward_uncontrolled'
    assert markers[1:]==['inverse_controlled','forward_controlled']*7
    assert len(markers)==metadata['total_sampler_queries']==15
    assert all(g['name'] in ('rz','sx','x','cx','barrier','depolarize') for g in gates)
