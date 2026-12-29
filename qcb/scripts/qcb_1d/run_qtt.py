"""Slender-jet run with A and v projected onto MPS bond dimension chi after every step.
Usage: python run_qtt.py N chi"""
import os, sys, numpy as np, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcb_core import SlenderJet, tt_svd, tt_full, tt_params
N, chi = int(sys.argv[1]), int(sys.argv[2])
H_LEVELS = [0.9, 0.6, 0.4, 0.2, 0.1, 0.05, 0.03, 0.02]
sj = SlenderJet(N)
maxp = [0]
def proj(A, v):
    ca = tt_svd(A, chi=chi); cv = tt_svd(v, chi=chi) if np.any(v) else None
    p = tt_params(ca) + (tt_params(cv) if cv is not None else 0)
    maxp[0] = max(maxp[0], p)
    return tt_full(ca), (tt_full(cv) if cv is not None else v)
A, v = sj.init(); A, v = proj(A, v); t = 0.0; hist = []; snaps = {}; n = 0
t0 = time.time()
while t < 40:
    dt = sj.dt(A, v)
    k1 = sj.rhs(A, v); k2 = sj.rhs(A+.5*dt*k1[0], v+.5*dt*k1[1])
    k3 = sj.rhs(A+.5*dt*k2[0], v+.5*dt*k2[1]); k4 = sj.rhs(A+dt*k3[0], v+dt*k3[1])
    A = A+dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]); v = v+dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
    A, v = sj.filt(A), sj.filt(v); A, v = proj(A, v); t += dt; n += 1
    if A.min() <= 0 or not np.isfinite(A).all(): hmin = 0.0; break
    hmin = np.sqrt(A.min())
    if n % 20 == 0: hist.append((t, hmin))
    for hl in H_LEVELS:
        if hmin < hl and hl not in snaps: snaps[hl] = (t, np.sqrt(A), v.copy())
    if hmin < 0.02: break
hist.append((t, hmin))
lv = sorted(snaps, reverse=True)
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../data/qcb_1d/') + f'qtt_N{N}_chi{chi}.npz', z=sj.z, hist=np.array(hist), t_end=t, steps=n,
         max_params=maxp[0], levels=np.array(lv), ts=np.array([snaps[k][0] for k in lv]),
         H=np.array([snaps[k][1] for k in lv]), V=np.array([snaps[k][2] for k in lv]))
print(N, chi, t, n, hmin, maxp[0], time.time()-t0)
