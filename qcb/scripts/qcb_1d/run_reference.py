"""Slender-jet reference run on a uniform grid, down to h_min = 0.02.
Usage: python run_reference.py N"""
import os, sys, numpy as np, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcb_core import SlenderJet
N = int(sys.argv[1])
H_LEVELS = [0.9, 0.6, 0.4, 0.2, 0.1, 0.05, 0.03, 0.02]
sj = SlenderJet(N)
A, v = sj.init(); t = 0.0; hist = []; snaps = {}; n = 0
t0 = time.time()
while True:
    dt = sj.dt(A, v)
    k1 = sj.rhs(A, v); k2 = sj.rhs(A+.5*dt*k1[0], v+.5*dt*k1[1])
    k3 = sj.rhs(A+.5*dt*k2[0], v+.5*dt*k2[1]); k4 = sj.rhs(A+dt*k3[0], v+dt*k3[1])
    A = A+dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); v = v+dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
    A, v = sj.filt(A), sj.filt(v); t += dt; n += 1
    hmin = np.sqrt(A.min())
    if n % 20 == 0: hist.append((t, hmin))
    for hl in H_LEVELS:
        if hmin < hl and hl not in snaps:
            snaps[hl] = (t, np.sqrt(A), v.copy())
    if hmin < 0.02 or not np.isfinite(hmin): break
hist.append((t, hmin))
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../data/qcb_1d/') + f'ref_N{N}.npz', z=sj.z, hist=np.array(hist), t_end=t, steps=n,
         levels=np.array(sorted(snaps, reverse=True)),
         ts=np.array([snaps[k][0] for k in sorted(snaps, reverse=True)]),
         H=np.array([snaps[k][1] for k in sorted(snaps, reverse=True)]),
         V=np.array([snaps[k][2] for k in sorted(snaps, reverse=True)]))
print(N, t, n, time.time()-t0)
