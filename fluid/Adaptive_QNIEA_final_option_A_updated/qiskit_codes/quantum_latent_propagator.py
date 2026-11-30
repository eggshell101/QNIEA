#!/usr/bin/env python3
"""Importable class wrapper for the proposed two-qubit QNIEA latent map."""
from __future__ import annotations
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, SparsePauliOp
from scipy.optimize import minimize

OBSERVABLES = (
    SparsePauliOp.from_list([("IZ", 1.0)]),  # Z0
    SparsePauliOp.from_list([("ZI", 1.0)]),  # Z1
    SparsePauliOp.from_list([("IX", 1.0)]),  # X0
    SparsePauliOp.from_list([("XI", 1.0)]),  # X1
)


class QuantumLatentPropagator:
    """Two-input/two-output latent map; exact statevector, classical optimizer.

    This is a proposed model and is not claimed to reproduce the historical
    51% benchmark from the manuscript.
    """
    def __init__(self, n_layers=2, seed=7, maxiter=300):
        if n_layers != 2:
            raise ValueError("This reference implementation currently specifies 2 layers.")
        self.n_layers = n_layers
        self.rng = np.random.default_rng(seed)
        self.maxiter = int(maxiter)
        self.theta_ = None
        self.W_ = None
        self.b_ = None
        self.x_mean_ = self.x_scale_ = None
        self.y_mean_ = self.y_scale_ = None
        self.input_angle_scale_ = None
        self.optimization_result_ = None

    @staticmethod
    def circuit(z, theta):
        z = np.asarray(z, dtype=float).reshape(2)
        theta = np.asarray(theta, dtype=float).reshape(8)
        qc = QuantumCircuit(2)
        for q in range(2):
            qc.ry(np.pi*z[q], q)
            qc.rz(np.pi*z[q]/2, q)
        j = 0
        for _ in range(2):
            for q in range(2):
                qc.ry(theta[j], q); j += 1
                qc.rz(theta[j], q); j += 1
            qc.cx(0, 1)
            qc.cx(1, 0)
        return qc

    @classmethod
    def features(cls, z, theta):
        state = Statevector.from_instruction(cls.circuit(z, theta))
        return np.asarray([np.real(state.expectation_value(op)) for op in OBSERVABLES])

    @staticmethod
    def _unpack(p):
        theta = p[:8]
        W = p[8:16].reshape(4, 2)
        b = p[16:18]
        return theta, W, b

    @classmethod
    def _predict_standardized(cls, X, p):
        theta, W, b = cls._unpack(p)
        return np.vstack([cls.features(row, theta) @ W + b for row in X])

    def fit(self, X, Y):
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if X.ndim != 2 or X.shape[1] != 2 or Y.shape != X.shape:
            raise ValueError("X and Y must both have shape (n_samples, 2).")
        if len(X) < 5:
            raise ValueError("Provide at least five transitions for fitting.")
        self.x_mean_, self.x_scale_ = X.mean(0), X.std(0)
        self.y_mean_, self.y_scale_ = Y.mean(0), Y.std(0)
        self.x_scale_[self.x_scale_ < 1e-12] = 1
        self.y_scale_[self.y_scale_ < 1e-12] = 1
        Xs, Ys = (X-self.x_mean_)/self.x_scale_, (Y-self.y_mean_)/self.y_scale_
        self.input_angle_scale_ = np.maximum(np.max(np.abs(Xs), axis=0), 1e-12)
        Xe = np.clip(Xs/self.input_angle_scale_, -1, 1)

        def loss(p):
            pred = self._predict_standardized(Xe, p)
            return float(np.mean((pred-Ys)**2))

        p0 = np.zeros(18)
        p0[:8] = self.rng.normal(0, .15, 8)
        p0[8:] = self.rng.normal(0, .05, 10)
        self.optimization_result_ = minimize(
            loss, p0, method="COBYLA",
            options={"maxiter": self.maxiter, "rhobeg": .3, "tol": 1e-5}
        )
        self.theta_, self.W_, self.b_ = self._unpack(self.optimization_result_.x)
        return self

    def predict(self, X):
        if self.optimization_result_ is None:
            raise RuntimeError("Call fit(X, Y) before predict(X).")
        X = np.asarray(X, dtype=float)
        Xs = (X-self.x_mean_)/self.x_scale_
        Xe = np.clip(Xs/self.input_angle_scale_, -1, 1)
        pred_s = self._predict_standardized(Xe, self.optimization_result_.x)
        return pred_s*self.y_scale_ + self.y_mean_
