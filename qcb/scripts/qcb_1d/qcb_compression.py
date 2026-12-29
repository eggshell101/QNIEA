"""Test 1: how many numbers does a breakup profile need?
Compare quantum (QTT/MPS amplitude encoding on n qubits) against classical
representations at fixed maximum-norm error."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcb_core import tt_svd, tt_full, tt_params, tt_ranks


def err_inf(a, b):
    return np.abs(a - b).max()


def qtt_cost(h, eps):
    """smallest QTT (by tolerance bisection) with max error <= eps"""
    lo, hi = 1e-12, 1.0
    best = None
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        c = tt_svd(h, tol=mid)
        if err_inf(tt_full(c), h) <= eps:
            best = c; lo = mid
        else:
            hi = mid
    if best is None:
        best = tt_svd(h, tol=1e-14)
    return tt_params(best), max(tt_ranks(best)), best


def fourier_cost(h, eps):
    F = np.fft.rfft(h); N = h.size
    order = np.argsort(-np.abs(F))
    lo, hi = 1, len(F)
    while lo < hi:
        m = (lo + hi) // 2
        G = np.zeros_like(F); G[order[:m]] = F[order[:m]]
        if err_inf(np.fft.irfft(G, N), h) <= eps: hi = m
        else: lo = m + 1
    return 2 * lo   # complex coefficients (index is implicit for low modes; conservative)


def uniform_cost(h, eps, periodic=True):
    """uniform subsampling to M points + spectral (periodic) or linear interpolation"""
    N = h.size; x = np.arange(N) / N
    for M in sorted(set([int(round(N / 2**s)) for s in np.arange(9, -0.01, -0.25)])):
        if M < 4: continue
        xs = np.arange(M) / M
        hs = np.interp(xs, x, h, period=1)
        rec = np.interp(x, xs, hs, period=1)
        if err_inf(rec, h) <= eps:
            return M
    return N


def adaptive_cost(h, eps):
    """greedy piecewise-linear knots (2 numbers per knot), periodic"""
    N = h.size; x = np.arange(N + 1); y = np.append(h, h[0])
    knots = [0, N // 2, N]
    while True:
        rec = np.interp(x, knots, y[knots])
        e = np.abs(rec - y)
        if e.max() <= eps: return 2 * (len(knots) - 1)
        # insert at worst point
        knots = sorted(set(knots + [int(np.argmax(e))]))
        if len(knots) > N: return 2 * N


def analyse(h, eps_list):
    rows = []
    for eps in eps_list:
        q, chi, _ = qtt_cost(h, eps)
        rows.append(dict(eps=eps, qtt=q, qtt_maxrank=chi, fourier=fourier_cost(h, eps),
                         uniform=uniform_cost(h, eps), adaptive=adaptive_cost(h, eps), N=h.size))
    return rows


if __name__ == '__main__':
    out = {'slender_jet': [], 'basilisk': []}
    EPS = [1e-2, 1e-3, 1e-4]
    ref = np.load(sys.argv[1])
    for lvl, t, h in zip(ref['levels'], ref['ts'], ref['H']):
        r = analyse(h, EPS)
        out['slender_jet'].append(dict(hmin_level=float(lvl), t=float(t), hmin=float(h.min()), rows=r))
        print('SJ', lvl, h.size, [(x['eps'], x['qtt'], x['qtt_maxrank'], x['fourier'], x['uniform'], x['adaptive']) for x in r])
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../data/qcb_1d/') + 'basilisk_breakup.npz'); z = d['z']; R = d['R']
    zz = np.linspace(z[0], z[-1], 512, endpoint=False)
    for i in [0, 300, 600, 800, 860, 880, 888]:
        h = np.interp(zz, z, R[i])
        r = analyse(h, EPS)
        out['basilisk'].append(dict(index=i, hmin=float(R[i].min()), rows=r))
        print('BAS', i, R[i].min(), [(x['eps'], x['qtt'], x['qtt_maxrank'], x['fourier'], x['uniform'], x['adaptive']) for x in r])
    json.dump(out, open(sys.argv[2], 'w'), indent=1)
