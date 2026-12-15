"""Small gate-by-gate statevector and density-matrix simulator, using NumPy.

This module interprets the public gate IR and does not call the spectral QAE
kernel. Qubit zero is the least significant bit of a computational basis index.
Only local 2x2/4x4 operators are materialized. A local depolarizing channel is
(1-p) rho + p I_target/d_target tensor Tr_target(rho), including correlations
with all other registers. Numerical diagnostics below are floating-point
validation checks, not a rigorous bound on total-variation error.
"""
from __future__ import annotations

import math
import time
from typing import Sequence

import numpy as np
import psutil

from .numerical import NumericUnresolved, ResourceLimit, rational


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or int(value) != value:
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _qubits(qubits: Sequence[int], n: int):
    result = tuple(_integer(v, "qubit") for v in qubits)
    if len(result) != len(set(result)) or any(v < 0 or v >= n for v in result):
        raise ValueError("qubits must be distinct indices inside the circuit")
    return result


def gate_matrix(name: str, params=None):
    """Return a small local operator; qubits[0] is the local least-significant bit."""
    params = [] if params is None else params
    if name == "rz":
        if len(params) != 1 or not math.isfinite(float(rational(params[0]))):
            raise ValueError("rz requires one finite angle")
        angle = float(rational(params[0]))
        return np.diag([np.exp(-.5j*angle), np.exp(.5j*angle)])
    if name == "sx":
        return .5*np.array([[1+1j, 1-1j], [1-1j, 1+1j]], dtype=complex)
    if name == "x":
        return np.array([[0, 1], [1, 0]], dtype=complex)
    if name == "cx":
        # Local bit zero is the control, bit one is the target.
        return np.array([[1, 0, 0, 0], [0, 0, 0, 1],
                         [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)
    raise ValueError(f"unsupported unitary gate {name!r}")


def _tensor_action(tensor, matrix, axes):
    moved = np.moveaxis(tensor, axes, tuple(range(len(axes))))
    result = (matrix @ moved.reshape(matrix.shape[0], -1)).reshape(moved.shape)
    return np.moveaxis(result, tuple(range(len(axes))), axes)


def apply_unitary_statevector(state, matrix, qubits, n):
    """Apply a local operator without constructing its 2**n dimensional lift."""
    qubits = _qubits(qubits, n)
    matrix = np.asarray(matrix, dtype=complex)
    if matrix.shape != (2**len(qubits),)*2:
        raise ValueError("local operator dimension does not match qubits")
    state = np.asarray(state, dtype=complex)
    if state.shape != (2**n,):
        raise ValueError("invalid statevector dimension")
    axes = tuple(n-1-q for q in reversed(qubits))
    return _tensor_action(state.reshape((2,)*n), matrix, axes).reshape(-1)


def apply_unitary_density(rho, matrix, qubits, n):
    """Apply U rho U-dagger on the selected subsystem, preserving entanglement."""
    qubits = _qubits(qubits, n)
    matrix = np.asarray(matrix, dtype=complex)
    if matrix.shape != (2**len(qubits),)*2:
        raise ValueError("local operator dimension does not match qubits")
    rho = np.asarray(rho, dtype=complex)
    if rho.shape != (2**n, 2**n):
        raise ValueError("invalid density-matrix dimension")
    axes = tuple(n-1-q for q in reversed(qubits))
    tensor = _tensor_action(rho.reshape((2,)*(2*n)), matrix, axes)
    tensor = _tensor_action(tensor, matrix.conjugate(), tuple(n+a for a in axes))
    return tensor.reshape(rho.shape)


def depolarize_density(rho, qubits, probability, n):
    """Apply local replacement depolarization with its exact partial-trace form."""
    qubits = _qubits(qubits, n)
    p = float(rational(probability))
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("depolarizing replacement probability must be in [0,1]")
    if not qubits:
        raise ValueError("a depolarizing channel needs at least one target qubit")
    rho = np.asarray(rho, dtype=complex)
    if rho.shape != (2**n, 2**n):
        raise ValueError("invalid density-matrix dimension")
    if p == 0:
        return rho.copy()
    target_axes = tuple(n-1-q for q in reversed(qubits))
    other_axes = tuple(a for a in range(n) if a not in target_axes)
    permutation = other_axes+target_axes+tuple(n+a for a in other_axes)+tuple(n+a for a in target_axes)
    target_size, other_size = 2**len(qubits), 2**(n-len(qubits))
    grouped = rho.reshape((2,)*(2*n)).transpose(permutation).reshape(other_size, target_size, other_size, target_size)
    reduced = np.trace(grouped, axis1=1, axis2=3)
    replacement = reduced[:, None, :, None]*np.eye(target_size)[None, :, None, :]/target_size
    mixed = (1-p)*grouped+p*replacement
    inverse = np.argsort(permutation)
    return mixed.reshape((2,)*(2*n)).transpose(inverse).reshape(rho.shape)


def _noise(noise):
    value = dict(noise or {})
    mode = value.get("mode", value.get("model", "none"))
    aliases = {"ideal":"none", "gate":"per-gate", "oracle":"per-oracle"}
    mode = aliases.get(mode, mode)
    if mode not in ("none", "per-gate", "per-oracle"):
        raise ValueError("noise mode must be none, per-gate or per-oracle")
    p2 = float(rational(value.get("p2", 0)))
    p1 = float(rational(value.get("p1", rational(value.get("p2", 0))/10)))
    oracle = float(rational(value.get("p_oracle", value.get("probability", 0))))
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in (p1,p2,oracle)):
        raise ValueError("noise probabilities must be in [0,1]")
    return {"mode":mode, "p1":p1, "p2":p2, "p_oracle":oracle}


def _channel_probability(gate):
    if "probability" in gate:
        value=gate["probability"]
    else:
        params=gate.get("params",[])
        if len(params)!=1:
            raise ValueError("depolarize requires exactly one replacement probability")
        value=params[0]
    result=float(rational(value))
    if not math.isfinite(result) or not 0<=result<=1:
        raise ValueError("invalid explicit depolarizing probability")
    return result


def phase_marginal(weights, phase_qubits, n):
    """Marginal indexed by sum(bit(phase_qubits[j])*2**j)."""
    phase_qubits = _qubits(phase_qubits, n)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (2**n,):
        raise ValueError("invalid computational probability vector")
    indices = np.arange(2**n, dtype=np.int64)
    phase_indices = np.zeros(2**n, dtype=np.int64)
    for j,q in enumerate(phase_qubits):
        phase_indices |= ((indices >> q)&1) << j
    return np.bincount(phase_indices, weights=weights, minlength=2**len(phase_qubits))


def _basis_action(state,name,targets,params,n,density,indices):
    """Execute one physical gate with its local diagonal/permutation structure.

    This avoids lifting a 2x2/4x4 matrix for diagonal RZ and reversible X/CX;
    no gates are combined and the noise boundary after each gate is preserved.
    """
    if name=='rz':
        matrix=gate_matrix(name,params)
        phase=np.where((indices>>targets[0])&1,matrix[1,1],matrix[0,0])
        if density:
            state*=phase[:,None]
            state*=phase.conjugate()[None,:]
        else:
            state*=phase
        return state
    if name in ('x','cx'):
        permutation=(indices^(1<<targets[0]) if name=='x' else
                     indices^(((indices>>targets[0])&1)<<targets[1]))
        return state[permutation[:,None],permutation[None,:]] if density else state[permutation]
    matrix=gate_matrix(name,params)
    return (apply_unitary_density(state,matrix,targets,n) if density else
            apply_unitary_statevector(state,matrix,targets,n))


def simulate_circuit(circuit, noise=None, resources=None):
    """Execute actual basis gates/channels and return the full phase Born law.

    A density matrix is used exactly when a nonzero local channel is present.
    ``resources['check']`` may checkpoint/interrupt at every gate boundary.
    Internal memory/wall checks also run when no external callback is supplied.
    """
    resources = dict(resources or {})
    from .runtime import exceeds
    noise = _noise(circuit.get("noise", {}) if noise is None else noise)
    n = _integer(circuit["num_qubits"], "num_qubits")
    if n < 1:
        raise ValueError("a circuit needs at least one qubit")
    if exceeds(resources,"max_circuit_qubits",n,9):
        raise ResourceLimit("max_circuit_qubits")
    phases = _qubits(circuit["phase_qubits"], n)
    rewards=_qubits(circuit.get("reward_qubits", []), n)
    gates = circuit["gates"]
    if exceeds(resources,"max_circuit_operations",len(gates),resources.get("max_circuit_gates",200000)):
        raise ResourceLimit("max_circuit_gates")
    start = time.monotonic()
    process = psutil.Process()
    wall_limit = resources.get("wall_seconds", 120)
    memory_limit = resources.get("memory_bytes", 2*2**30)
    tolerance = float(resources.get("simulation_validation_tolerance", 1e-8))
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("simulation validation tolerance must be finite and positive")
    channel_gates=[g for g in gates if g['name']=='depolarize']
    channel_rates=[_channel_probability(g) for g in channel_gates]
    explicit_nonzero=any(channel_rates)
    if noise['mode']=='per-oracle':
        if noise['p_oracle'] and not explicit_nonzero:
            raise ValueError('per-oracle noise requires explicit channels at source-call boundaries')
        if any(p!=noise['p_oracle'] for p in channel_rates):
            raise ValueError('configured per-oracle rate differs from the compiled channel IR')
        if any(set(g['qubits'])!=set(rewards) for g in channel_gates):
            raise ValueError('per-oracle channels must target reward/workspace only')
        markers=sum(g['name']=='barrier' and 'source_call' in g.get('metadata',{}) for g in gates)
        if markers and noise['p_oracle'] and len(channel_gates)!=markers:
            raise ValueError('per-oracle channels do not cover every source-call boundary')
    if noise['mode']=='per-gate' and explicit_nonzero:
        raise ValueError('per-gate and explicit oracle channels are separate experiment groups')
    noisy_gates = noise["mode"] == "per-gate" and (noise["p1"] > 0 or noise["p2"] > 0)
    density = explicit_nonzero or noisy_gates
    certified = bool(resources.get('certify_unitary', False))
    if certified and density:
        raise NumericUnresolved('certified_unitary_backend_requires_noiseless_circuit')
    if density and exceeds(resources,'max_density_qubits',n,9):
        raise ResourceLimit('max_density_qubits')
    dimension = 2**n
    single_state_bytes = 16*(dimension**2 if density else dimension)
    # Local tensor transforms and partial traces may simultaneously own several
    # copies; the factor is an engineering preflight, not an asymptotic claim.
    working_bytes = 8*single_state_bytes
    if memory_limit is not None and process.memory_info().rss+working_bytes > memory_limit:
        raise ResourceLimit("circuit_memory_forecast")

    from .evolution import EvolutionStore
    store=EvolutionStore(circuit,resources)
    state=None;verifier=None;position=[0]
    applied, channels, one_noise, two_noise, explicit_noise = 0,0,0,0,0
    def snapshot():
        if state is not None:
            store.save(state,position[0],{'applied':applied,'channels':channels,
                'one_noise':one_noise,'two_noise':two_noise,'explicit_noise':explicit_noise},verifier)
    last_memory_check=[float('-inf')]
    def check():
        try:
            callback = resources.get("check")
            if callback is not None:callback()
            now=time.monotonic()
            if wall_limit is not None and now-start > wall_limit:raise ResourceLimit("circuit_wall_seconds")
            if now-last_memory_check[0]>=float(resources.get('resource_check_interval_seconds',.25)):
                last_memory_check[0]=now
                if memory_limit is not None and process.memory_info().rss > memory_limit:raise ResourceLimit("circuit_memory_bytes")
        except ResourceLimit:
            snapshot();raise

    check()
    restored=store.load((dimension,dimension) if density else (dimension,))
    if restored is not None:
        state=restored;position[0]=int(store.state['next_gate_index'])
        if not 0<=position[0]<=len(gates):raise ValueError('invalid evolution gate index')
        counters=store.state['counters']
        applied,channels,one_noise,two_noise,explicit_noise=[int(counters[k]) for k in ('applied','channels','one_noise','two_noise','explicit_noise')]
    elif density:
        state = np.zeros((dimension, dimension), dtype=complex);state[0,0] = 1
    else:
        state = np.zeros(dimension, dtype=complex);state[0] = 1
    basis_indices=np.arange(dimension,dtype=np.int64)
    if certified:
        from .gate_certification import UnitaryRoundoff, certified_basis_action
        verifier = UnitaryRoundoff(dimension, {**resources,'check':check})
        if restored is not None:
            from fractions import Fraction
            verifier.rounded_gates=int(store.state['roundoff']['rounded_gates'])
            verifier.maximum_coefficient_error=Fraction(store.state['roundoff']['maximum_coefficient_error'])
    first=position[0]
    for index,gate in enumerate(gates):
        if index<first:continue
        if store.due(index):snapshot()
        check()
        name = gate["name"]
        if name == "barrier":
            position[0]=index+1
            continue
        targets = _qubits(gate["qubits"], n)
        if name == "depolarize":
            probability = _channel_probability(gate)
            if probability:
                if not density:
                    raise ValueError("nonzero channel was omitted from density preflight")
                state = depolarize_density(state, targets, probability, n)
                channels += 1;explicit_noise += 1
            position[0]=index+1
            continue
        if name not in ("rz", "sx", "x", "cx"):
            raise ValueError(f"unsupported gate {name!r}; physical IR must use rz,sx,x,cx")
        expected = 2 if name == "cx" else 1
        if len(targets) != expected:
            raise ValueError("gate arity mismatch")
        if certified:
            matrix = gate_matrix(name, gate.get('params', []))
            verifier.observe(name, gate.get('params', []), matrix)
            state = certified_basis_action(state, name, targets, gate.get('params', []), n, basis_indices, matrix)
        else:
            state=_basis_action(state,name,targets,gate.get('params',[]),n,density,basis_indices)
        applied += 1
        probability = noise["p2"] if name == "cx" else noise["p1"]
        if noise["mode"] == "per-gate" and probability:
            state = depolarize_density(state,targets,probability,n)
            channels += 1
            if expected == 1:one_noise += 1
            else:two_noise += 1
        position[0]=index+1
    check()
    if density:
        trace = complex(np.trace(state))
        norm_error = abs(trace-1)
        hermitian_error = float(np.max(abs(state-state.conjugate().T)))
        if norm_error > tolerance or hermitian_error > tolerance:
            raise NumericUnresolved("density_trace_or_Hermiticity_residual")
        if dimension <= int(resources.get("max_psd_dimension",1024)):
            minimum_eigenvalue = float(np.linalg.eigvalsh((state+state.conjugate().T)/2)[0])
            if minimum_eigenvalue < -tolerance:
                raise NumericUnresolved("density_PSD_residual")
            psd_status = "floating_eigenvalue_diagnostic"
        else:
            minimum_eigenvalue = None;psd_status = "not_computed_dimension_limit"
        weights = np.diag(state).real
    else:
        trace = complex(np.vdot(state,state));norm_error = abs(trace-1)
        hermitian_error = 0.;minimum_eigenvalue = None;psd_status = "pure_state_by_construction"
        weights = abs(state)**2
    check()
    raw = phase_marginal(weights,phases,n)
    total = float(np.sum(raw));minimum_probability = float(np.min(raw))
    if (not np.all(np.isfinite(raw)) or norm_error > tolerance or
            minimum_probability < -tolerance or abs(total-1) > tolerance or total <= 0):
        raise NumericUnresolved("Born_probability_validation_residual")
    probabilities = np.maximum(raw,0)
    probabilities /= probabilities.sum()
    correction_l1 = float(np.sum(abs(probabilities-raw)))
    diagnostics = {"simulator":"numpy-gate-statevector-density-v1",
        "unitary_application_kernel":"local_tensor_diagonal_permutation_no_gate_combining",
        "simulation_mode":"density_matrix" if density else "statevector",
        "num_qubits":n,"dimension":dimension,"phase_qubits":list(phases),
        "basis_gate_applications":applied,"noise_channel_applications":channels,
        "one_qubit_gate_noise_channels":one_noise,"two_qubit_gate_noise_channels":two_noise,
        "explicit_oracle_noise_channels":explicit_noise,"noise":noise,
        "state_bytes":single_state_bytes,"working_memory_forecast_bytes":working_bytes,
        "trace_real":trace.real,"trace_imag":trace.imag,
        "norm_or_trace_error":norm_error,"Hermiticity_max_residual":hermitian_error,
        "minimum_eigenvalue":minimum_eigenvalue,"PSD_diagnostic":psd_status,
        "minimum_raw_phase_probability":minimum_probability,
        "raw_probability_sum":total,"probability_correction_l1":correction_l1,
        "simulation_validation_tolerance":tolerance,
        "numerical_status":"floating_point_validation_only",
        "rigorous_total_variation_certificate":False}
    if certified:
        probabilities, certificate = verifier.finish(state, phases)
        diagnostics.update(numerical_status='certified_noiseless_unitary_forward_error',
                           rigorous_total_variation_certificate=True, forward_error_certificate=certificate)
    return probabilities,diagnostics


# Short alias for callers implementing alternative experiment front ends.
simulate = simulate_circuit
