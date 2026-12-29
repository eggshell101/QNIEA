# One-dimensional tests (Sections 3.1 to 3.3)

Run these from this folder. Outputs go to `../../data/qcb_1d/`.

```
python run_reference.py 512     # slender-jet run on the full grid; the paper also uses 256, 1024 and 2048
python run_qtt.py 1024 6        # same solver held to bond dimension 6
python qcb_linear_circuit.py    # linear-stage circuit: exactness, gate counts, shots
python qcb_breakup_time.py      # breakup time from the circuit against the nonlinear solver, 8 disturbances
python qcb_compression.py ../../data/qcb_1d/ref_N1024.npz ../../data/qcb_1d/compression_N1024.json
python fig_qcb.py .. ../../data/qcb_1d    # Figures 2 and 4
```

`qcb_core.py` holds the solver and the matrix-product tools that the rest import. The run at N = 2048 takes about 25 minutes. `basilisk_breakup.npz` is the Basilisk profile set used in Figure 4.
