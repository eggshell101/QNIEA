"""Linear-stage circuit under depolarizing gate noise.
Exact noisy probabilities (density-matrix simulation, Aer), growth-factor bias,
and zero-noise extrapolation by global folding A -> A (A^dag A)^k."""
import sys, json, time, numpy as np
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_DATA = _os.path.join(_HERE, '..', '..', 'data', 'qcb_ext')
sys.path.insert(0, _os.path.join(_HERE, '..', 'qcb_1d')); sys.path.insert(0, _HERE)
from qcb_linear_circuit import build_circuit, initial_perturbation, classical_linear
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

def noise_model(p2):
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p2/10, 1), ['u'])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ['cx'])
    return nm

def p_anc0(A, n, p2, fold):
    qc = QuantumCircuit(n+1)
    qc.compose(A, inplace=True)
    for _ in range(fold):
        qc.barrier(); qc.compose(A.inverse(), inplace=True); qc.barrier(); qc.compose(A, inplace=True)
    qc.save_probabilities(qubits=[n])
    sim = AerSimulator(method='density_matrix', noise_model=noise_model(p2) if p2 > 0 else None)
    r = sim.run(qc, optimization_level=0).result()
    return float(r.data()['probabilities'][0])

if __name__ == '__main__':
    rows = []
    for n, t in [(5, 10.0), (6, 10.0), (7, 10.0), (8, 10.0), (8, 20.0)]:
        eta0 = initial_perturbation(2**n)
        A, Gmax = build_circuit(eta0, t)
        A = transpile(A, basis_gates=['cx', 'u'], optimization_level=1)
        cx = int(A.count_ops().get('cx', 0))
        g_ex = np.linalg.norm(classical_linear(eta0, t))/np.linalg.norm(eta0)
        p_id = p_anc0(A, n, 0.0, 0)
        for p2 in [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]:
            t0 = time.time()
            ps = [p_anc0(A, n, p2, k) for k in (0, 1, 2)]
            lam = np.array([1, 3, 5])
            y = np.log(np.abs(np.array(ps) - 0.5)); c = np.polyfit(lam, y, 1)
            p_zne = 0.5 + np.sign(ps[0]-0.5)*np.exp(c[1])
            p_rich = float(np.polyval(np.polyfit(lam, ps, 2), 0))
            row = dict(n=n, t=t, cx=cx, p2=p2, p_ideal=p_id, p_noisy=ps[0], p_fold3=ps[1], p_fold5=ps[2],
                       g_exact=float(g_ex), bias_g_raw=float(np.sqrt(ps[0]/p_id)-1),
                       bias_g_zne_exp=float(np.sqrt(p_zne/p_id)-1), bias_g_zne_rich=float(np.sqrt(max(p_rich,1e-12)/p_id)-1),
                       secs=time.time()-t0)
            rows.append(row); print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    json.dump(rows, open(_os.path.join(_DATA, f'noise.json'), 'w'), indent=1)
