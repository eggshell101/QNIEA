# Adaptive-QNIEA manuscript package — Option A

## Main files
- `main.tex`: manuscript with an explicit proposed two-qubit variational latent propagator, numbered centered equations, and a new circuit figure.
- `main.pdf`: compiled manuscript preview.
- `adaptive_qniea_proposed.py`: executable Qiskit reference implementation of the **new proposed architecture**.
- `PROPOSED_CIRCUIT_SPEC.md`: compact architecture and scope notes.
- `figures/fig09_proposed_quantum_circuit.pdf` and `.png`: vector and high-resolution circuit diagram.
- `figures/`: prior manuscript figures, including the user-supplied temporal diagnostics.
- `source_data/latent_transition_template.csv`: empty CSV template showing the required input schema.

## Option A and the historical 51% benchmark
The manuscript retains the previously reported values: classical MSE about 1.295e-3 and quantum-model MSE about 6.34e-4, corresponding arithmetically to about 51.0% relative reduction. These are explicitly labelled as a historical reported benchmark whose implementation details were not supplied.

The new proposed circuit and code do **not** claim to reproduce that benchmark. They define a separate experiment. Do not label a new result as the historical 51% improvement unless the original evaluation is reproduced with matching data, split, scaling, baseline, and metric.

## Proposed model
- Two latent inputs and two predicted latent outputs.
- Two qubits, two trainable layers.
- Input encoding: `Ry(pi*z_j)` then `Rz(pi*z_j/2)`.
- Each trainable layer: `Ry/Rz` rotations per qubit, then `CX(0,1)` and `CX(1,0)`.
- Readout observables: `<Z0>, <Z1>, <X0>, <X1>`.
- Classical affine readout; 18 trainable real parameters total.
- Qiskit exact `Statevector` simulation and COBYLA optimization; no finite-shot noise or hardware execution.

This two-dimensional implementation is a minimal proposal. If the actual retained POD rank exceeds two, extend the model or explicitly validate a projection before applying it to all latent coordinates.

## Install and run
```bash
pip install numpy scipy pandas qiskit
python adaptive_qniea_proposed.py --data your_latent_transitions.csv --maxiter 300 --seed 7
```
The CSV must contain `z0,z1,next_z0,next_z1`; an optional `trajectory_id` can be used with `--group-column trajectory_id`. Sort chronological rows before using the default time-ordered split. For scientific evaluation, split by entire trajectories whenever possible.

The script writes a JSON report, test predictions, and trained parameters. Its MSE is calculated on standardized targets and is a new experiment, not directly comparable to the historical MSE unless the original protocol is matched.

## Build manuscript
Run twice:
```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## Scientific caveats
- The critical-scaling exponent uses three points and assumed critical ratio 7.30; it remains preliminary.
- The temporal diagnostic plots are supplied visualizations and were not independently regenerated from raw trajectories.
- The new quantum architecture is a proposed model, not a demonstrated quantum advantage.
- Exact statevector simulation does not model finite-shot measurement noise or hardware noise.
