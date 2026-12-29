# Three-dimensional breakup and the cost comparison (Sections 3.6 and 3.7)

Run these from this folder. Outputs go to `../../data/qcb_3d/`.

Fields first. Each fine run takes about 1.5 hours.

```
python modelh3d.py single 128 34 0.005      # coarse grid; also twin and quad
python modelh3d.py single 256 34 0.004      # fine grid; also twin and quad
EPS_FIXED=0.16875 TAG=_fixeps python modelh3d.py single 256 33 0.004   # interface width held at the coarse value
```

For `twin` and `quad` the fixed-width runs use `EPS_FIXED=0.225` and end time 26.

Then the bond dimensions and the costs:

```
python analyse_chi.py ../../data/qcb_3d/single_256.npz 2 sep 0.1,0.01
python analyse_chi.py ../../data/qcb_3d/single_256_fixeps.npz 1 sep 0.01
python spray.py
python qloader.py
python cost_model.py single128:17:26 twin128:17:39 quad128:17:67 single256:20:70 twin256:20:108 quad256:20:179
COST_OUT=../../data/qcb_3d/cost_rule_fixedwidth.json python cost_model.py single256fw:20:32 twin256fw:20:45 quad256fw:20:67
python fig_3d.py .. ../../data/qcb_3d 256    # Figures 7 and 8
```

Each argument of `cost_model.py` reads name:qubits:bond dimension.

The full fields take about 370 MB and are not stored here. `fields_3d_fine_keyframes.npz` holds the key frames. `PROTOCOL.md` in the data folder is the comparison rule as it was written down before the runs were analysed.
