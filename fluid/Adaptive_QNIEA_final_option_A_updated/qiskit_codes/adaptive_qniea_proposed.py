
#!/usr/bin/env python3
"""
Adaptive-QNIEA: proposed two-qubit latent propagator.

Accepts either:
1. Latent-transition CSV:
   z0,z1,next_z0,next_z1

2. Physical-measurement CSV:
   LR,Umax,Rmin

For physical data, consecutive LR and Umax observations are converted
into transitions. This is a preliminary debugging experiment, not a
validated POD latent-space model.

IMPORTANT:
This proposed architecture is NOT the implementation that produced
the manuscript's historical approximately 51% MSE reduction.
Do not claim that this script reproduces that result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

try:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector, SparsePauliOp
except ImportError as exc:
    raise SystemExit(
        "Qiskit is required. Install dependencies with:\n"
        "python -m pip install numpy pandas scipy qiskit"
    ) from exc


# ============================================================
# Model configuration
# ============================================================

INPUT_COLS = ["z0", "z1"]
TARGET_COLS = ["next_z0", "next_z1"]

N_QUBITS = 2
N_LAYERS = 2
N_EXPECTATIONS = 4

# Two trainable rotations (Ry, Rz) per qubit per layer.
N_CIRCUIT_PARAMS = N_LAYERS * N_QUBITS * 2

# Circuit angles + linear readout weights + two biases.
N_PARAMS = N_CIRCUIT_PARAMS + N_EXPECTATIONS * 2 + 2


def observable(label: str) -> SparsePauliOp:
    return SparsePauliOp.from_list([(label, 1.0)])


# Qiskit Pauli labels are ordered q_(n-1)...q_0.
OBSERVABLES = [
    observable("IZ"),  # Z on qubit 0
    observable("ZI"),  # Z on qubit 1
    observable("IX"),  # X on qubit 0
    observable("XI"),  # X on qubit 1
]


# ============================================================
# Quantum circuit
# ============================================================

def make_circuit(x: np.ndarray, theta: np.ndarray) -> QuantumCircuit:
    """Build the two-qubit variational circuit."""

    x = np.asarray(x, dtype=float).reshape(2)
    theta = np.asarray(theta, dtype=float).reshape(N_CIRCUIT_PARAMS)

    qc = QuantumCircuit(N_QUBITS)

    # Encode two input coordinates.
    for q in range(N_QUBITS):
        qc.ry(np.pi * x[q], q)
        qc.rz(0.5 * np.pi * x[q], q)

    # Trainable rotations and entangling gates.
    p = 0

    for _ in range(N_LAYERS):
        for q in range(N_QUBITS):
            qc.ry(theta[p], q)
            p += 1

            qc.rz(theta[p], q)
            p += 1

        qc.cx(0, 1)
        qc.cx(1, 0)

    return qc


def quantum_features(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Return [<Z0>, <Z1>, <X0>, <X1>] using exact statevector values."""

    state = Statevector.from_instruction(make_circuit(x, theta))

    return np.asarray([
        float(np.real(state.expectation_value(op)))
        for op in OBSERVABLES
    ])


def unpack_params(params: np.ndarray):
    """Separate circuit angles, readout weights, and bias."""

    theta = params[:N_CIRCUIT_PARAMS]

    offset = N_CIRCUIT_PARAMS

    W = params[
        offset:offset + N_EXPECTATIONS * 2
    ].reshape(N_EXPECTATIONS, 2)

    b = params[
        offset + N_EXPECTATIONS * 2:
        offset + N_EXPECTATIONS * 2 + 2
    ]

    return theta, W, b


def predict_one(x: np.ndarray, params: np.ndarray) -> np.ndarray:
    theta, W, b = unpack_params(params)
    return quantum_features(x, theta) @ W + b


def predict(X: np.ndarray, params: np.ndarray) -> np.ndarray:
    return np.vstack([predict_one(x, params) for x in X])


# ============================================================
# Data loading and conversion
# ============================================================

def load_data(
    path: Path,
    test_fraction: float,
    group_column: str | None = None,
):
    """
    Load latent transitions or convert LR,Umax,Rmin physical observations.

    For physical measurements, each row is paired with the following row:
        z0      = current LR
        z1      = current Umax
        next_z0 = next LR
        next_z1 = next Umax

    Rmin is retained in the source file but is not used in this
    initial two-input model.
    """

    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    original = pd.read_csv(path)

    required = INPUT_COLS + TARGET_COLS

    if all(col in original.columns for col in required):
        df = original.copy()

        if group_column and group_column not in df.columns:
            raise ValueError(
                f"Group column {group_column!r} was not found in the CSV."
            )

        df = df.dropna(subset=required).reset_index(drop=True)

        if group_column:
            df["_group"] = df[group_column].astype(str)

    elif {"LR", "Umax", "Rmin"}.issubset(original.columns):
        print("Detected physical-measurement CSV: LR, Umax, Rmin.")

        physical = original[["LR", "Umax", "Rmin"]].copy()

        for col in ["LR", "Umax", "Rmin"]:
            physical[col] = pd.to_numeric(
                physical[col], errors="coerce"
            )

        physical = (
            physical.dropna()
            .sort_values("LR")
            .reset_index(drop=True)
        )

        if len(physical) < 5:
            raise ValueError(
                "At least five physical observations are required "
                "for this preliminary debugging run."
            )

        df = pd.DataFrame({
            "z0": physical["LR"].iloc[:-1].to_numpy(),
            "z1": physical["Umax"].iloc[:-1].to_numpy(),
            "next_z0": physical["LR"].iloc[1:].to_numpy(),
            "next_z1": physical["Umax"].iloc[1:].to_numpy(),
        })

        # These observations are ordered by LR, not by time.
        # Do not treat them as a time-resolved physical trajectory.
        if group_column:
            print(
                "Note: group splitting is unavailable for generated "
                "physical transitions; using an ordered split."
            )

        print(f"Created {len(df)} consecutive-point transitions.")
        print(
            "Inputs: LR and Umax. Rmin is not used by this model."
        )

    else:
        raise ValueError(
            "CSV format not recognized.\n"
            "Expected either columns:\n"
            "  z0,z1,next_z0,next_z1\n"
            "or physical columns:\n"
            "  LR,Umax,Rmin\n"
            f"Columns found: {list(original.columns)}"
        )

    if len(df) < 4:
        raise ValueError(
            f"Need at least 4 transition rows for a debugging run; "
            f"found {len(df)}."
        )

    X = df[INPUT_COLS].to_numpy(dtype=float)
    Y = df[TARGET_COLS].to_numpy(dtype=float)

    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("Input data contains NaN or infinite values.")

    # Use an ordered split to avoid randomly mixing adjacent rows.
    cut = int((1.0 - test_fraction) * len(df))
    cut = max(2, min(cut, len(df) - 1))

    Xtr, Xte = X[:cut], X[cut:]
    Ytr, Yte = Y[:cut], Y[cut:]

    print(f"Total transitions: {len(df)}")
    print(f"Training transitions: {len(Xtr)}")
    print(f"Test transitions: {len(Xte)}")

    if len(df) < 10:
        print(
            "WARNING: Very small dataset. Results are for debugging "
            "only and are not reliable evidence of generalization."
        )

    return Xtr, Xte, Ytr, Yte, len(df)


# ============================================================
# Scaling
# ============================================================

def standardize_train_test(Xtr, Xte, Ytr, Yte):
    """Fit scaling statistics on training data only."""

    xm = Xtr.mean(axis=0)
    xs = Xtr.std(axis=0)

    ym = Ytr.mean(axis=0)
    ys = Ytr.std(axis=0)

    xs[xs < 1e-12] = 1.0
    ys[ys < 1e-12] = 1.0

    Xtr_s = (Xtr - xm) / xs
    Xte_s = (Xte - xm) / xs

    Ytr_s = (Ytr - ym) / ys
    Yte_s = (Yte - ym) / ys

    scalers = {
        "x_mean": xm.tolist(),
        "x_scale": xs.tolist(),
        "y_mean": ym.tolist(),
        "y_scale": ys.tolist(),
    }

    return Xtr_s, Xte_s, Ytr_s, Yte_s, scalers


# ============================================================
# Training and output
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train the proposed Adaptive-QNIEA circuit."
    )

    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Input transition CSV or physical LR,Umax,Rmin CSV.",
    )

    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.33,
        help="Fraction of ordered transitions reserved for testing.",
    )

    parser.add_argument(
        "--group-column",
        default=None,
        help="Optional group column for an existing latent-transition CSV.",
    )

    parser.add_argument("--maxiter", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("adaptive_qniea_proposed_results"),
    )

    args = parser.parse_args()

    if not 0.05 <= args.test_fraction <= 0.5:
        raise ValueError(
            "--test-fraction must be between 0.05 and 0.5."
        )

    rng = np.random.default_rng(args.seed)

    Xtr, Xte, Ytr, Yte, nrows = load_data(
        args.data,
        args.test_fraction,
        args.group_column,
    )

    Xtr, Xte, Ytr, Yte, scalers = standardize_train_test(
        Xtr, Xte, Ytr, Yte
    )

    # Map standardized inputs to the circuit angle range.
    x_max = np.maximum(np.max(np.abs(Xtr), axis=0), 1e-12)

    Xtr = np.clip(Xtr / x_max, -1.0, 1.0)
    Xte = np.clip(Xte / x_max, -1.0, 1.0)

    scalers["input_angle_scale"] = x_max.tolist()

    def objective(params):
        yp = predict(Xtr, params)
        return float(np.mean((yp - Ytr) ** 2))

    # Initialize circuit angles and linear readout.
    p0 = np.zeros(N_PARAMS)

    p0[:N_CIRCUIT_PARAMS] = rng.normal(
        0.0, 0.15, N_CIRCUIT_PARAMS
    )

    p0[N_CIRCUIT_PARAMS:] = rng.normal(
        0.0, 0.05, N_PARAMS - N_CIRCUIT_PARAMS
    )

    print("\nStarting Qiskit Statevector training...")
    print(f"Optimizer: COBYLA")
    print(f"Maximum iterations: {args.maxiter}")
    print(f"Trainable parameters: {N_PARAMS}")

    result = minimize(
        objective,
        p0,
        method="COBYLA",
        options={
            "maxiter": args.maxiter,
            "rhobeg": 0.3,
            "tol": 1e-5,
        },
    )

    yhat = predict(Xte, result.x)

    train_mse = float(objective(result.x))
    test_mse = float(np.mean((yhat - Yte) ** 2))

    # Create output directory.
    args.output.mkdir(parents=True, exist_ok=True)

    # Save predictions in standardized coordinates.
    pd.DataFrame({
        "target_z0_standardized": Yte[:, 0],
        "pred_z0_standardized": yhat[:, 0],
        "target_z1_standardized": Yte[:, 1],
        "pred_z1_standardized": yhat[:, 1],
    }).to_csv(
        args.output / "test_predictions.csv",
        index=False,
    )

    np.save(
        args.output / "trained_parameters.npy",
        result.x,
    )

    report = {
        "status": (
            "PRELIMINARY_PROPOSED_ARCHITECTURE_DEBUG_RUN; "
            "NOT_THE_HISTORICAL_51_PERCENT_BENCHMARK"
        ),
        "input_file": str(args.data.resolve()),
        "n_rows": int(nrows),
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "n_qubits": N_QUBITS,
        "n_layers": N_LAYERS,
        "n_trainable_parameters": int(N_PARAMS),
        "measurement_observables": ["Z0", "Z1", "X0", "X1"],
        "simulator": "Qiskit Statevector; exact noiseless expectations",
        "optimizer": "COBYLA",
        "maxiter": int(args.maxiter),
        "seed": int(args.seed),
        "train_mse_standardized": train_mse,
        "test_mse_standardized": test_mse,
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "scalers": scalers,
        "warning": (
            "This tiny dataset is for execution/debugging only. "
            "It is not a time-resolved POD dataset and cannot validate "
            "the historical 51% MSE improvement. The physical data are "
            "ordered by LR, not by time."
        ),
    }

    with open(args.output / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nTraining run finished.")
    print(json.dumps(report, indent=2))
    print(f"\nOutputs saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
