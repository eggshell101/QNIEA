# Amplitude estimation, noise, breakup time and the variational step (Sections 3.1, 3.2 and 3.4)

Run these from this folder. Outputs go to `../../data/qcb_ext/`.

```
python qcb_ae.py                # Grover operator gate by gate, then maximum-likelihood amplitude estimation
python qcb_ae_vs_a.py           # error constant against the target probability
python qcb_noise.py             # depolarizing noise and zero-noise extrapolation
python qcb_calib.py             # 60 nonlinear breakup times, Oh = 0.01 to 1 (about 1 h on 2 cores)
python calib_fit.py             # readout corrections compared, including the fixed shift
python qcb_variational2.py 2    # variational step with finite shots, bond dimension 2^b for b = 1, 2, 3
python fig_ext.py               # Figures 3 and 5
```

In these scripts `a` is the success probability that the paper calls p.
