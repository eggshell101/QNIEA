"""Breakup-time readout across Ohnesorge numbers and disturbance amplitudes.
Nonlinear slender-jet breakup time (N=512, h_min=0.02) vs the linear estimate
from the growth factor g(t) that the circuit returns (sqrt(2) eta_rms g = A*)."""
import sys, json, time, numpy as np
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_DATA = _os.path.join(_HERE, '..', '..', 'data', 'qcb_ext')
from multiprocessing import Pool
sys.path.insert(0, _os.path.join(_HERE, '..', 'qcb_1d')); sys.path.insert(0, _HERE)
from qcb_core import SlenderJet
from qcb_linear_circuit import initial_perturbation, response, wavenumbers, L
from qcb_breakup_time import interp_periodic

class LongJet(SlenderJet):
    def __init__(self, N, eta0, Oh):
        super().__init__(N, Oh=Oh, xk=2*np.pi/L); self.eta0 = eta0
    def init(self):
        return (1 + self.eta0)**2, np.zeros(self.N)

def growth(eta0, t, Oh):
    G = response(wavenumbers(eta0.size), t, Oh=Oh)
    return np.linalg.norm(np.real(np.fft.ifft(G*np.fft.fft(eta0))))/np.linalg.norm(eta0)

def t_lin(eta0, Oh, Astar=1.0):
    e = np.sqrt(np.mean(eta0**2)); lo, hi = 0.0, 2000.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if np.sqrt(2)*e*growth(eta0, mid, Oh) > Astar: hi = mid
        else: lo = mid
    return 0.5*(lo+hi)

def sigma_max(Oh):
    k = np.linspace(1e-3, 0.999, 4000); b = 3*Oh*k**2; c = -0.5*k**2*(1-k**2)
    return float(((-b + np.sqrt(b**2 - 4*c))/2).max())

def case(args):
    Oh, eps, seed = args; t0 = time.time()
    eta0 = initial_perturbation(256, eps=eps, seed=seed)
    tl = t_lin(eta0, Oh)
    sj = LongJet(512, interp_periodic(eta0, 512), Oh)
    r = sj.run(h_stop=0.02, t_max=6*tl + 50)
    row = dict(Oh=Oh, eps=eps, seed=seed, sigma_max=sigma_max(Oh), t_lin=tl, t_nl=r['t_end'],
               steps=r['steps'], secs=time.time()-t0)
    print(row, flush=True); return row

if __name__ == '__main__':
    jobs = [(Oh, eps, s) for Oh in [0.01, 0.03, 0.1, 0.3, 1.0] for eps in [0.003, 0.01, 0.03] for s in [1, 2, 3, 4]]
    jobs.sort(key=lambda j: -j[0])   # slow (viscous) cases first
    with Pool(2) as p: rows = p.map(case, jobs, chunksize=1)
    json.dump(rows, open(_os.path.join(_DATA, f'calib_runs.json'), 'w'), indent=1)
