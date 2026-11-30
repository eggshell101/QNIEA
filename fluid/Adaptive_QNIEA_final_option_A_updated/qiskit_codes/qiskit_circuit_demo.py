#!/usr/bin/env python3
"""Standalone Qiskit circuit demo for the proposed two-qubit latent propagator."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, SparsePauliOp
from qiskit import transpile
from qiskit_aer import AerSimulator


def build_circuit(z, theta=None):
    """Build two-qubit data encoding plus two variational rotation/CX layers.

    z: two input coordinates scaled to [-1, 1].
    theta: 8 trainable angles (2 layers x 2 qubits x Ry/Rz); defaults to zeros.
    """
    z = np.asarray(z, dtype=float).reshape(2)
    if np.any(z < -1.000001) or np.any(z > 1.000001):
        raise ValueError("Input z must be scaled to [-1, 1].")
    if theta is None:
        theta = np.zeros(8, dtype=float)
    theta = np.asarray(theta, dtype=float).reshape(8)

    qc = QuantumCircuit(2, name="Adaptive-QNIEA")
    for q in range(2):
        qc.ry(np.pi * z[q], q)
        qc.rz(np.pi * z[q] / 2.0, q)
    k = 0
    for _ in range(2):
        for q in range(2):
            qc.ry(theta[k], q); k += 1
            qc.rz(theta[k], q); k += 1
        qc.cx(0, 1)
        qc.cx(1, 0)
    return qc


def observables():
    # Qiskit Pauli strings use q_(n-1)...q_0 order.
    return {
        "Z0": SparsePauliOp.from_list([("IZ", 1.0)]),
        "Z1": SparsePauliOp.from_list([("ZI", 1.0)]),
        "X0": SparsePauliOp.from_list([("IX", 1.0)]),
        "X1": SparsePauliOp.from_list([("XI", 1.0)]),
    }


def exact_expectations(qc):
    state = Statevector.from_instruction(qc)
    return {name: float(np.real(state.expectation_value(op)))
            for name, op in observables().items()}


def sampled_expectations(qc, shots=8192, seed=7):
    """Estimate each Pauli expectation with separate Z- and X-basis circuits."""
    backend = AerSimulator()
    result = {}
    for basis in ("Z", "X"):
        measured = qc.copy()
        if basis == "X":
            measured.h(0)
            measured.h(1)
        measured.measure_all()
        compiled = transpile(measured, backend, optimization_level=1)
        counts = backend.run(compiled, shots=shots, seed_simulator=seed).result().get_counts()
        n = sum(counts.values())
        # Qiskit count strings are c1c0; rightmost bit is q0.
        means = [0.0, 0.0]
        for bitstring, count in counts.items():
            bits = bitstring.replace(" ", "")
            q0, q1 = int(bits[-1]), int(bits[-2])
            means[0] += count * (1 - 2*q0) / n
            means[1] += count * (1 - 2*q1) / n
        result[f"{basis}0"] = means[0]
        result[f"{basis}1"] = means[1]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--z0", type=float, default=0.2)
    parser.add_argument("--z1", type=float, default=-0.35)
    parser.add_argument("--shots", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=Path("qiskit_demo_output"))
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    qc = build_circuit([args.z0, args.z1])
    (out / "proposed_circuit.txt").write_text(str(qc.draw(output="text")), encoding="utf-8")
    try:
        qc.draw(output="mpl", fold=-1).savefig(out / "proposed_circuit.png", dpi=300, bbox_inches="tight")
    except Exception as exc:
        print(f"Matplotlib circuit rendering unavailable: {exc}")

    print("Circuit:")
    print(qc.draw(output="text"))
    print("\nExact statevector expectations:")
    print(exact_expectations(qc))
    try:
        print(f"\nFinite-shot Aer estimates ({args.shots} shots per basis):")
        print(sampled_expectations(qc, shots=args.shots, seed=args.seed))
    except Exception as exc:
        print("\nFinite-shot demonstration skipped. Install qiskit-aer to enable it.")
        print(f"Reason: {exc}")
    print(f"\nSaved files in: {out.resolve()}")


if __name__ == "__main__":
    main()
