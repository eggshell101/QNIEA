"""CNOT counts of MPS loaders (sequential staircase of (b+1)-qubit unitaries, chi = 2^b)."""
import os
import numpy as np, json, sys
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import random_unitary

def loader(nq, b, seed=0):
    qc = QuantumCircuit(nq)
    for j in range(nq - b):
        U = random_unitary(2**(b+1), seed=seed+j)
        qc.append(UnitaryGate(U), list(range(j, j+b+1)))
    return qc

if __name__ == '__main__':
    out = []
    for b in [1, 2, 3, 4]:
        for nq in [10, 14]:
            if b == 4 and nq == 14: continue
            t = transpile(loader(nq, b), basis_gates=['cx', 'u'], optimization_level=1)
            cx = t.count_ops().get('cx', 0)
            out.append(dict(chi=2**b, nq=nq, cx=int(cx), per_unitary=cx/(nq-b), depth=t.depth()))
            print(out[-1], flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'qcb_3d', 'loader_counts.json'), 'w'), indent=1)
