#!/usr/bin/env python3
"""
Adaptive-QNIEA proposed two-qubit latent propagator (Option A).

This is a NEW, proposed architecture. It is NOT the implementation that
produced the manuscript's previously reported ~51% MSE reduction. The
existing benchmark is preserved in the paper as a separately reported result.

Input CSV format:
  z0,z1,next_z0,next_z1
Each row is one one-step transition in normalized/standardized two-mode latent
coordinates. Optionally include a 'trajectory_id' column; the current script
uses a chronological row split unless --group-column is provided.

Dependencies:
  pip install numpy scipy pandas qiskit

The code uses Qiskit's exact Statevector simulator (no finite-shot noise).
The reported test MSE from this script is a NEW experimental result and must
not be substituted for the manuscript's existing benchmark without a matched
re-evaluation of the classical baseline.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

try:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector, SparsePauliOp
except ImportError as exc:
    raise SystemExit(
        "Qiskit is required. Install with: pip install qiskit numpy scipy pandas"
    ) from exc

INPUT_COLS = ["z0", "z1"]
TARGET_COLS = ["next_z0", "next_z1"]
N_QUBITS = 2
N_LAYERS = 2
N_EXPECTATIONS = 4  # <Z0>, <Z1>, <X0>, <X1>
N_CIRCUIT_PARAMS = N_LAYERS * N_QUBITS * 2  # Ry/Rz for each qubit per layer
N_PARAMS = N_CIRCUIT_PARAMS + N_EXPECTATIONS * 2 + 2  # circuit + linear readout


def _observable(label: str) -> SparsePauliOp:
    """Qiskit Pauli labels are written in q_(n-1)...q_0 order."""
    return SparsePauliOp.from_list([(label, 1.0)])


OBSERVABLES = [
    _observable("IZ"),  # Z on q0
    _observable("ZI"),  # Z on q1
    _observable("IX"),  # X on q0
    _observable("XI"),  # X on q1
]


def make_circuit(x: np.ndarray, theta: np.ndarray) -> QuantumCircuit:
    """
    x: two normalized input latent coordinates, nominally scaled to [-1, 1].
    theta: 8 trainable angles, 2 layers x 2 qubits x (Ry,Rz).
    """
    x = np.asarray(x, dtype=float).reshape(2)
    theta = np.asarray(theta, dtype=float).reshape(N_CIRCUIT_PARAMS)
    qc = QuantumCircuit(N_QUBITS)
    # Data encoding: each latent coordinate drives its own qubit.
    for q in range(N_QUBITS):
        qc.ry(np.pi * x[q], q)
        qc.rz(0.5 * np.pi * x[q], q)
    # Alternating trainable rotations and entanglers.
    p = 0
    for _layer in range(N_LAYERS):
        for q in range(N_QUBITS):
            qc.ry(theta[p], q); p += 1
            qc.rz(theta[p], q); p += 1
        qc.cx(0, 1)
        qc.cx(1, 0)
    return qc


def quantum_features(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Exact expectation values; returns [<Z0>, <Z1>, <X0>, <X1>]."""
    state = Statevector.from_instruction(make_circuit(x, theta))
    return np.asarray([np.real(state.expectation_value(op)) for op in OBSERVABLES])


def unpack_params(p: np.ndarray):
    theta = p[:N_CIRCUIT_PARAMS]
    offset = N_CIRCUIT_PARAMS
    W = p[offset:offset + N_EXPECTATIONS * 2].reshape(N_EXPECTATIONS, 2)
    b = p[offset + N_EXPECTATIONS * 2:offset + N_EXPECTATIONS * 2 + 2]
    return theta, W, b


def predict_one(x: np.ndarray, params: np.ndarray) -> np.ndarray:
    theta, W, b = unpack_params(params)
    return quantum_features(x, theta) @ W + b


def predict(X: np.ndarray, params: np.ndarray) -> np.ndarray:
    return np.vstack([predict_one(x, params) for x in X])


def standardize_train_test(Xtr, Xte, Ytr, Yte):
    # Statistics are fitted on training data only to avoid leakage.
    xm, xs = Xtr.mean(axis=0), Xtr.std(axis=0)
    ym, ys = Ytr.mean(axis=0), Ytr.std(axis=0)
    xs[xs < 1e-12] = 1.0
    ys[ys < 1e-12] = 1.0
    return ((Xtr-xm)/xs, (Xte-xm)/xs, (Ytr-ym)/ys, (Yte-ym)/ys,
            {"x_mean": xm.tolist(), "x_scale": xs.tolist(),
             "y_mean": ym.tolist(), "y_scale": ys.tolist()})


def load_data(path: Path, test_fraction: float, group_column: str | None):
    df = pd.read_csv(path)
    required = INPUT_COLS + TARGET_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}; expected {required}")
    df = df.dropna(subset=required).reset_index(drop=True)
    if len(df) < 10:
        raise ValueError("Need at least 10 transition rows for a minimally useful split.")
    if group_column:
        if group_column not in df.columns:
            raise ValueError(f"Group column {group_column!r} is not in the CSV.")
        groups = df[group_column].astype(str).to_numpy()
        unique = list(dict.fromkeys(groups))
        if len(unique) < 2:
            raise ValueError("Group split requires at least two distinct groups.")
        n_test_groups = max(1, int(round(len(unique) * test_fraction)))
        test_groups = set(unique[-n_test_groups:])
        test_mask = np.array([g in test_groups for g in groups])
        train_mask = ~test_mask
        if not train_mask.any() or not test_mask.any():
            raise ValueError("Group split produced an empty partition.")
        Xtr = df.loc[train_mask, INPUT_COLS].to_numpy(float)
        Ytr = df.loc[train_mask, TARGET_COLS].to_numpy(float)
        Xte = df.loc[test_mask, INPUT_COLS].to_numpy(float)
        Yte = df.loc[test_mask, TARGET_COLS].to_numpy(float)
    else:
        # Chronological split; caller must sort rows by time/trajectory first.
        cut = int((1.0-test_fraction) * len(df))
        if cut < 5 or len(df)-cut < 2:
            raise ValueError("Split too small; provide more data or adjust --test-fraction.")
        X = df[INPUT_COLS].to_numpy(float)
        Y = df[TARGET_COLS].to_numpy(float)
        Xtr, Xte, Ytr, Yte = X[:cut], X[cut:], Y[:cut], Y[cut:]
    return Xtr, Xte, Ytr, Yte, len(df)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="CSV with z0,z1,next_z0,next_z1 columns.")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--group-column", default=None,
                        help="Optional trajectory/group ID column; holds out final groups.")
    parser.add_argument("--maxiter", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("adaptive_qniea_proposed_results"))
    args = parser.parse_args()
    if not 0.05 <= args.test_fraction <= 0.5:
        raise ValueError("--test-fraction must be between 0.05 and 0.5.")
    rng = np.random.default_rng(args.seed)
    Xtr, Xte, Ytr, Yte, nrows = load_data(args.data, args.test_fraction, args.group_column)
    Xtr, Xte, Ytr, Yte, scalers = standardize_train_test(Xtr, Xte, Ytr, Yte)

    # Normalize input angles to [-1,1] using training range only.
    x_max = np.maximum(np.max(np.abs(Xtr), axis=0), 1e-12)
    Xtr = np.clip(Xtr / x_max, -1.0, 1.0)
    Xte = np.clip(Xte / x_max, -1.0, 1.0)
    scalers["input_angle_scale"] = x_max.tolist()

    def objective(params):
        yp = predict(Xtr, params)
        return float(np.mean((yp - Ytr) ** 2))

    # Small random angles and linear readout; all parameters are trained jointly.
    p0 = np.zeros(N_PARAMS)
    p0[:N_CIRCUIT_PARAMS] = rng.normal(0.0, 0.15, N_CIRCUIT_PARAMS)
    p0[N_CIRCUIT_PARAMS:] = rng.normal(0.0, 0.05, N_PARAMS-N_CIRCUIT_PARAMS)
    result = minimize(objective, p0, method="COBYLA",
                      options={"maxiter": args.maxiter, "rhobeg": 0.3, "tol": 1e-5})
    yhat = predict(Xte, result.x)
    test_mse = float(np.mean((yhat-Yte)**2))
    train_mse = float(objective(result.x))

    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"target_z0": Yte[:,0], "pred_z0": yhat[:,0],
                  "target_z1": Yte[:,1], "pred_z1": yhat[:,1]}).to_csv(
                      args.output / "test_predictions.csv", index=False)
    np.save(args.output / "trained_parameters.npy", result.x)
    report = {
        "status": "PROPOSED_ARCHITECTURE_EXPERIMENT; NOT THE HISTORICAL_51_PERCENT_BENCHMARK",
        "n_rows": nrows, "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
        "n_qubits": N_QUBITS, "n_layers": N_LAYERS,
        "n_trainable_parameters": int(N_PARAMS),
        "measurement_observables": ["Z0", "Z1", "X0", "X1"],
        "simulator": "Qiskit Statevector (exact expectation values; noiseless)",
        "optimizer": "COBYLA", "maxiter": int(args.maxiter),
        "seed": int(args.seed), "train_mse_standardized": train_mse,
        "test_mse_standardized": test_mse, "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message), "scalers": scalers,
        "warning": "Do not compare this test MSE to the manuscript's historical MSE unless data, target scaling, split, and baseline protocol are matched."
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved outputs to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
