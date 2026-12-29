"""Amplitude estimation of the linear-stage growth factor, gate level.

A = W(t) on n system qubits + 1 ancilla (the linear-stage circuit). Good
subspace: ancilla = 0, probability a = p(t), growth g = Gmax sqrt(a).
Grover operator Q = -A S0 A^dag S_good. We (1) simulate Q^m A|0> gate by gate
and check P_good(m) = sin^2((2m+1) theta_a); (2) run maximum-likelihood
amplitude estimation (Suzuki et al. 2020) with an exponential schedule, using
binomial samples drawn from the gate-level probabilities, and compare the error
against plain sampling at equal numbers of calls to A.
"""
import sys, json, time, numpy as np
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_DATA = _os.path.join(_HERE, '..', '..', 'data', 'qcb_ext')
sys.path.insert(0, _os.path.join(_HERE, '..', 'qcb_1d')); sys.path.insert(0, _HERE)
from qcb_linear_circuit import build_circuit, initial_perturbation, classical_linear
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize_scalar

def grover_parts(n, t):
    N = 2**n; eta0 = initial_perturbation(N)
    A, Gmax = build_circuit(eta0, t)
    A = transpile(A, basis_gates=['cx', 'u'], optimization_level=1)
    anc = n
    Sg = QuantumCircuit(n+1); Sg.x(anc); Sg.z(anc); Sg.x(anc)          # -1 on ancilla |0>
    S0 = QuantumCircuit(n+1); S0.x(range(n+1)); S0.h(n); S0.mcx(list(range(n)), n); S0.h(n); S0.x(range(n+1))
    Q = QuantumCircuit(n+1); Q.compose(Sg, inplace=True); Q.compose(A.inverse(), inplace=True)
    Q.compose(S0, inplace=True); Q.compose(A, inplace=True)
    Q = transpile(Q, basis_gates=['cx', 'u'], optimization_level=1)
    g_exact = np.linalg.norm(classical_linear(eta0, t)) / np.linalg.norm(eta0)
    return A, Q, Gmax, g_exact

def p_good(sv, n):
    v = sv.data; N = 2**n
    return float(np.vdot(v[:N], v[:N]).real)     # ancilla is the top qubit

def mlae(ms, hits, shots):
    def nll(th):
        P = np.clip(np.sin((2*np.asarray(ms)+1)*th)**2, 1e-15, 1-1e-15)
        return -np.sum(hits*np.log(P) + (shots-hits)*np.log(1-P))
    grid = np.linspace(1e-4, np.pi/2-1e-4, 20000)
    # vectorised grid search then local refinement
    M = (2*np.asarray(ms)+1)[:, None]
    P = np.clip(np.sin(M*grid[None, :])**2, 1e-15, 1-1e-15)
    L = -(hits[:, None]*np.log(P) + (shots-hits[:, None])*np.log(1-P)).sum(0)
    i = int(np.argmin(L)); d = grid[1]-grid[0]
    r = minimize_scalar(nll, bounds=(grid[max(i-1,0)], grid[min(i+1,len(grid)-1)]), method='bounded',
                        options=dict(xatol=1e-12))
    return np.sin(r.x)**2

if __name__ == '__main__':
    out = dict(checks=[], mlae=[])
    for n, t in [(8, 10.0), (8, 20.0), (6, 10.0)]:
        t0 = time.time()
        A, Q, Gmax, g_exact = grover_parts(n, t)
        sv = Statevector.from_label('0'*(n+1)).evolve(A)
        a = p_good(sv, n); th = np.arcsin(np.sqrt(a))
        Pm = [a]; mmax = 512
        for m in range(1, mmax+1):
            sv = sv.evolve(Q); Pm.append(p_good(sv, n))
        Pm = np.array(Pm); pred = np.sin((2*np.arange(mmax+1)+1)*th)**2
        chk = dict(n=n, t=t, a=a, Gmax=float(Gmax), g_exact=float(g_exact), g_from_a=float(Gmax*np.sqrt(a)),
                   A_cx=int(A.count_ops().get('cx', 0)), Q_cx=int(Q.count_ops().get('cx', 0)),
                   max_dev_Pm=float(np.abs(Pm-pred).max()), Pm=Pm.tolist(), secs=time.time()-t0)
        out['checks'].append(chk); print({k: v for k, v in chk.items() if k != 'Pm'}, flush=True)
        rng = np.random.default_rng(7)
        for shots in [10, 30, 100]:
            for K in range(0, 10):
                ms = np.array([0] + [2**j for j in range(K)])
                calls = int(np.sum(shots*(2*ms+1)))
                ea = []; eg = []; es = []
                for trial in range(300):
                    hits = rng.binomial(shots, Pm[ms])
                    ah = mlae(ms, hits, shots)
                    ea.append(ah - a); eg.append(np.sqrt(ah/a) - 1)
                    hs = rng.binomial(calls, a) / calls
                    es.append(hs - a)
                row = dict(n=n, t=t, a=a, shots=shots, K=K, calls=calls,
                           rms_abs_err_a_mlae=float(np.sqrt(np.mean(np.square(ea)))),
                           rms_rel_err_g_mlae=float(np.sqrt(np.mean(np.square(eg)))),
                           rms_abs_err_a_sampling=float(np.sqrt(np.mean(np.square(es)))),
                           max_A_calls_per_circuit=int(2*ms.max()+1))
                row['C_mlae'] = row['rms_abs_err_a_mlae']*calls
                out['mlae'].append(row); print(n, t, shots, K, calls, round(row['C_mlae'], 3), row['rms_abs_err_a_mlae'], row['rms_abs_err_a_sampling'], flush=True)
    json.dump(out, open(_os.path.join(_DATA, f'ae.json'), 'w'), indent=1)
