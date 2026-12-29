"""Rate-scaled breakup readout on the 60 random multi-mode cases of the calibration study.
Neck depth from the circuit output: a(t) = sqrt(2) eta_rms g(t). For a threshold depth a_c the
readout is t_b = t_c + c (1-a_c)/a'(t_c), with one constant c; compared with t_b = t_lin - Delta."""
import sys, os, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, '..', 'qcb_1d')); sys.path.insert(0, os.path.join(H, '..', 'qcb_ext'))
from qcb_calib import growth
from qcb_linear_circuit import initial_perturbation
runs = json.load(open(os.path.join(H, '..', '..', 'data', 'qcb_ext', 'calib_runs.json')))
out = []
for r in runs:
    eta0 = initial_perturbation(256, eps=r['eps'], seed=r['seed']); e = np.sqrt(np.mean(eta0**2))
    a = lambda t: np.sqrt(2)*e*growth(eta0, t, r['Oh'])
    row = dict(Oh=r['Oh'], eps=r['eps'], seed=r['seed'], tb=r['t_nl'], t_lin=r['t_lin'])
    for ac in [0.3, 0.5, 0.7, 1.0]:
        lo, hi = 0.0, 2000.0
        for _ in range(60):
            mid = 0.5*(lo+hi)
            if a(mid) > ac: hi = mid
            else: lo = mid
        tc = 0.5*(lo+hi); dt = 1e-3; rate = (a(tc+dt)-a(tc-dt))/(2*dt)
        row[f'tc{ac}'] = tc; row[f'tau{ac}'] = (1-ac+1e-12)/rate if ac < 1 else 1/rate
    out.append(row)
json.dump(out, open(os.path.join(H, '..', '..', 'data', 'qcb_carleman', 'rate_readout_60.json'), 'w'), indent=1)
tb = np.array([o['tb'] for o in out]); Oh = np.array([o['Oh'] for o in out]); seed = np.array([o['seed'] for o in out])
def pred(x, tau, mode, m):
    if mode == 'shift': return x + np.mean((tb-x)[m])
    if mode == 'rate': c = np.sum(((tb-x)*tau)[m])/np.sum((tau**2)[m]); return x + c*tau
    A = np.c_[tau, np.ones_like(tau)]; p = np.linalg.lstsq(A[m], (tb-x)[m], rcond=None)[0]; return x + A@p
def sc(x, tau, mode):
    e = (pred(x, tau, mode, np.ones(len(tb), bool))-tb)/tb
    eo = np.zeros(len(tb))
    for o in np.unique(Oh):
        m = Oh != o; eo[~m] = ((pred(x, tau, mode, m)-tb)/tb)[~m]
    m = seed <= 2; es = ((pred(x, tau, mode, m)-tb)/tb)[~m]
    return 100*np.sqrt(np.mean(e**2)), 100*abs(e).max(), 100*np.sqrt(np.mean(eo**2)), 100*np.sqrt(np.mean(es**2)), [round(100*np.sqrt(np.mean(e[Oh == o]**2)), 2) for o in np.unique(Oh)]
print('paper shift (t_lin - Delta):', sc(np.array([o['t_lin'] for o in out]), None, 'shift'))
for ac in [0.3, 0.5, 0.7, 1.0]:
    x = np.array([o[f'tc{ac}'] for o in out]); tau = np.array([o[f'tau{ac}'] for o in out])
    for mode in ['shift', 'rate', 'rate+shift']:
        print(ac, mode, ['%.2f' % v if not isinstance(v, list) else v for v in sc(x, tau, mode)])
