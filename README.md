# QNIEA

Code, data and figures for my work on how liquid threads break into drops, and on what a quantum computer could contribute to computing it.

| Folder | Contents |
|---|---|
| [`qcb/`](qcb) | Quantum compressed breakup: code and data for the paper *A quantum algorithm for capillary breakup and its end-to-end cost*. |
| [`fluid/`](fluid) | The earlier Adaptive-QNIEA project: capillary-bridge simulations, Basilisk data and manuscript drafts. |

## qcb

A thin liquid thread pinches into drops because surface tension favours a smaller area. QCB stores the thread's whole radius profile in the amplitudes of a few qubits and follows it towards pinch-off. Every part of the algorithm runs in simulation here. No quantum hardware was used.

What came out:

- The growth factor of a disturbance with 20 Fourier modes needs six qubits and 62 CNOT gates, whatever the grid size, and it comes with a proven error bound.
- One fixed time shift turns that linear result into a nonlinear breakup time. The error is 2.3% rms over 60 cases, with the Ohnesorge number running from 0.01 to 1.
- One-dimensional breakup compresses to a bond dimension of 8 or less. Three-dimensional jets need 70 to 179 on the fine grid.
- Restarted Carleman linearisation reaches pinch-off without an optimiser, at the price of a full readout at every restart.
- There is no speed-up. With error correction included, a classical solver is faster at every stage we costed.

To run it:

```
cd qcb
pip install -r requirements.txt
cd scripts/qcb_1d
python qcb_linear_circuit.py
python fig_qcb.py .. ../../data/qcb_1d
```

[`qcb/README.md`](qcb/README.md) lists the scripts. [`qcb/supplementary.pdf`](qcb/supplementary.pdf) goes further: it explains every file, maps each figure and table to its script, and prints the central pieces of code.

## fluid

This folder holds the work that came first. A two-qubit variational circuit advanced a reduced description of a capillary bridge, using Basilisk simulations as training data. The drafts there report a lower error than one classical model. Later checks found a classical regression on the same Fourier features that matched the circuit, so those drafts should not be read as evidence of a quantum advantage. The `qcb/` work grew out of that result.

## Author

Kantipudi Charan Sai Sree
