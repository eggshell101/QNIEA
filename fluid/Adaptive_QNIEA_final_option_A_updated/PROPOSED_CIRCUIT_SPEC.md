# Proposed Adaptive-QNIEA circuit (Option A)

This circuit is a new proposal and is not asserted to be the implementation that produced the previously reported ~51% MSE reduction.

## Architecture
- Input: two normalized POD latent coordinates `z0,z1`.
- Encoding: for qubit j, `Ry(pi*z_j)` followed by `Rz(pi*z_j/2)`.
- Two variational layers. Each layer applies `Ry(theta)` and `Rz(theta)` on each qubit, then `CX(0,1)` and `CX(1,0)`.
- Readout: exact expectations `<Z0>, <Z1>, <X0>, <X1>`.
- Classical linear decoder: `z_hat_next = f(x) W + b`.
- Optimizer: COBYLA, with a fixed random seed.
- Simulator: Qiskit Statevector (exact, noiseless expectation values).

The two latent coordinates are an explicit minimal demonstration. If the retained POD rank exceeds two, the model must be extended (more qubits, windowed latent inputs, or a separately justified projection) before applying it to the full dataset.

## Important scope distinction
The historical MSE values in the manuscript remain a previously reported benchmark. They are not outputs from this proposed circuit. The proposed code reports its own training/test MSE on the user's actual latent-transition CSV. Do not claim the 51% reduction for this new architecture until a matched evaluation is completed.
