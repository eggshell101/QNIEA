"""Breakup-time prediction: quantum linear propagator (shots) vs exact linear
vs the nonlinear slender-jet solution, for random multi-mode perturbations on
a domain of 8 Rayleigh wavelengths."""
import os, sys, json, numpy as np, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcb_core import SlenderJet
from qcb_linear_circuit import (initial_perturbation, classical_linear, shot_estimate, L, OH)
from qiskit_aer import AerSimulator

class LongJet(SlenderJet):
    def __init__(self, N, eta0):
        super().__init__(N, Oh=OH, xk=2*np.pi/L); self.eta0 = eta0
    def init(self):
        h = 1 + self.eta0
        return h**2, np.zeros(self.N)

def nonlinear_tb(eta_fine, N):
    sj = LongJet(N, eta_fine)
    r = sj.run(h_stop=0.02, t_max=80)
    return r['t_end']

def interp_periodic(eta, N):
    F = np.fft.rfft(eta); M = eta.size
    G = np.zeros(N//2 + 1, complex); G[:len(F)] = F
    return np.fft.irfft(G, N) * N / M

def linear_tb_exact(eta0):
    """first t with min(1+eta) = 0, i.e. max(-eta) = 1"""
    ts = np.linspace(0, 80, 8001)
    for t in ts:
        if (-classical_linear(eta0, t)).max() >= 1: return t
    return np.nan

if __name__ == '__main__':
    n = 8; N = 2**n; sim = AerSimulator(method='statevector')
    rows = []
    for seed in range(1, 9):
        eta0 = initial_perturbation(N, eps=0.01, seed=seed)
        t0 = time.time()
        tb_lin = linear_tb_exact(eta0)
        # quantum: growth of rms amplitude g(t); breakup when sqrt(2)*eps_rms*g = 1
        eps_rms = np.sqrt(np.mean(eta0**2))
        def f(t, shots):
            g, p, hist, _ = shot_estimate(eta0, t, shots, sim, seed=int(t*1000)+seed)
            return np.sqrt(2) * eps_rms * g - 1, p
        lo, hi = 5.0, 60.0
        nq = 0
        for _ in range(14):
            mid = 0.5*(lo+hi); val, p = f(mid, 8192); nq += 1
            if val > 0: hi = mid
            else: lo = mid
        tb_q = 0.5*(lo+hi)
        # classical rms-based estimate (same approximation, no shot noise)
        lo2, hi2 = 5.0, 60.0
        for _ in range(40):
            mid = 0.5*(lo2+hi2)
            g = np.linalg.norm(classical_linear(eta0, mid))/np.linalg.norm(eta0)
            if np.sqrt(2)*eps_rms*g > 1: hi2 = mid
            else: lo2 = mid
        tb_rms = 0.5*(lo2+hi2)
        tb_nl = {}
        for Nn in [512, 1024]:
            tb_nl[Nn] = nonlinear_tb(interp_periodic(eta0, Nn), Nn)
        row = dict(seed=seed, tb_linear_max=tb_lin, tb_linear_rms=tb_rms, tb_quantum=tb_q,
                   circuits=nq, p_success_last=p, tb_nonlinear_512=tb_nl[512], tb_nonlinear_1024=tb_nl[1024],
                   secs=time.time()-t0)
        rows.append(row); print(row, flush=True)
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../data/qcb_1d/') + 'breakup_time.json', 'w'), indent=1)
