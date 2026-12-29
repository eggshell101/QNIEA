# Error bounds, fault-tolerant cost and breakup statistics (Sections 2.2.4, 3.1 and 3.8)

Run these from this folder, in this order. Outputs go to `../../data/qcb_ft/`.

```
python theorem_check.py    # Propositions 1 and 2 on the 60 cases
python reduced_noise.py    # noise study on the reduced circuit
python ft_estimate.py      # surface-code estimates and breakup statistics (needs qsharp)
python fig_ft.py           # Figure 9
```

`ft_estimate.py` times a few classical kernels, so those numbers depend on your machine.
