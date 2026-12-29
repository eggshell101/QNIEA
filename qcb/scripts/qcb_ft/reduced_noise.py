"""Depolarizing noise and zero-noise extrapolation on the reduced (N-independent) readout circuit."""
import os, sys, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, '..', '..', 'data'); sys.path.insert(0, H)
from theorem_check import *
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from scipy.optimize import curve_fit
rows = []
for t in [5., 10., 20.]:
    w = fractions(initial_perturbation(256, seed=1)); qc, Gm = reduced_circuit(w, t, 0.1); g = np.sqrt(growth2(w, t, 0.1))
    W = transpile(qc, basis_gates=['cx', 'u'], optimization_level=1); cx = W.count_ops()['cx']
    for p2 in [1e-4, 3e-4, 1e-3, 3e-3]:
        nm = NoiseModel(); nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ['cx']); nm.add_all_qubit_quantum_error(depolarizing_error(p2/10, 1), ['u'])
        sim = AerSimulator(method='density_matrix', noise_model=nm); y = []
        for k in range(3):
            c = W.copy()
            for _ in range(k): c = c.compose(W.inverse()).compose(W)
            c = transpile(c, basis_gates=['cx', 'u'], optimization_level=0); c.save_probabilities([KAP]); y.append(sim.run(c).result().data()['probabilities'][0])
        y = np.array(y) - 0.5; s = np.array([1, 3, 5.]); b = np.polyfit(s, np.log(np.abs(y)), 1); z = 0.5 + np.sign(y[0])*np.exp(b[1])
        rows.append(dict(t=t, p2=p2, cx=cx, raw=Gm*np.sqrt(y[0]+.5)/g-1, zne=Gm*np.sqrt(max(z, 0))/g-1)); print(rows[-1])
json.dump(rows, open(f'{D}/qcb_ft/reduced_noise.json', 'w'), indent=1, default=float)
