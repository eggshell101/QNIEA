"""Tensor-train tools for 3-D fields: bit orderings, compression, products and rounding, with timing."""
import os
import numpy as np, time

def bits_order(shape, order):
    """permutation of the binary axes. shape: (nx,ny,nz) powers of two.
    'sep': x bits, then y bits, then z bits (most significant first).
    'morton': interleave, most significant first."""
    b = [int(np.log2(s)) for s in shape]
    axes = []; off = 0; lists = []
    for d in range(3):
        lists.append(list(range(off, off + b[d]))); off += b[d]
    if order == 'sep':
        return sum(lists, [])
    perm = []
    mx = max(b)
    for lvl in range(mx):
        for d in range(3):
            # align least significant bits: dims with fewer bits start later
            j = lvl - (mx - b[d])
            if j >= 0: perm.append(lists[d][j])
    return perm

def to_qtt_vector(phi, order):
    b = [int(np.log2(s)) for s in phi.shape]
    t = phi.reshape([2]*sum(b))
    return np.ascontiguousarray(t.transpose(bits_order(phi.shape, order))).reshape(-1)

def tt_svd(f, chi=None, tol_abs=None):
    """sequential SVD; tol_abs: Frobenius budget per cut (absolute)."""
    N = f.size; n = int(round(np.log2(N)))
    cores = []; r = 1; C = f.reshape(1, N); ranks = []
    for k in range(n-1):
        C = C.reshape(r*2, -1)
        if C.shape[0] * 4 < C.shape[1]:
            # wide matrix: eigen-decomposition of the small Gram matrix
            w, U = np.linalg.eigh(C @ C.T)
            w, U = w[::-1], U[:, ::-1]
            s = np.sqrt(np.maximum(w, 0))
            nz = s > s[0] * 1e-7
            U, s = U[:, nz], s[nz]
            Vt = (U.T @ C) / s[:, None]
        else:
            U, s, Vt = np.linalg.svd(C, full_matrices=False)
        keep = len(s)
        if tol_abs is not None:
            tail = np.sqrt(np.cumsum(s[::-1]**2))[::-1]
            ok = np.where(tail <= tol_abs)[0]
            if len(ok): keep = max(1, ok[0])
        if chi is not None: keep = min(keep, chi)
        cores.append(U[:, :keep].reshape(r, 2, keep))
        C = s[:keep, None]*Vt[:keep]; r = keep; ranks.append(keep)
    cores.append(C.reshape(r, 2, 1))
    return cores, ranks

def tt_full(cores):
    v = cores[0]
    for G in cores[1:]:
        v = np.tensordot(v, G, axes=([-1], [0]))
    return v.reshape(-1)

def chi_for_maxerr(f, eps, iters=22):
    """smallest Frobenius budget giving max error <= eps (bisection) -> ranks"""
    n = int(round(np.log2(f.size)))
    lo, hi = 1e-8*np.linalg.norm(f), np.linalg.norm(f)
    best = None
    for _ in range(iters):
        mid = np.sqrt(lo*hi)
        cores, ranks = tt_svd(f, tol_abs=mid/np.sqrt(n-1))
        e = np.abs(tt_full(cores)-f).max()
        if e <= eps: best = (ranks, sum(c.size for c in cores), e); lo = mid
        else: hi = mid
    return best

# ---- classical TT kernels -----------------------------------------------
def hadamard(A, B):
    return [np.einsum('aib,cid->acibd', a, b).reshape(a.shape[0]*b.shape[0], 2, a.shape[2]*b.shape[2]) for a, b in zip(A, B)]

def round_tt(cores, chi):
    cores = [c.copy() for c in cores]; n = len(cores)
    for k in range(n-1, 0, -1):   # right-orthogonalise
        r0, m, r1 = cores[k].shape
        Q, R = np.linalg.qr(cores[k].reshape(r0, m*r1).T)
        cores[k] = Q.T.reshape(-1, m, r1)
        cores[k-1] = np.tensordot(cores[k-1], R.T, axes=([2], [0]))
    for k in range(n-1):          # truncate left to right
        r0, m, r1 = cores[k].shape
        U, s, Vt = np.linalg.svd(cores[k].reshape(r0*m, r1), full_matrices=False)
        kk = min(chi, len(s))
        cores[k] = U[:, :kk].reshape(r0, m, kk)
        cores[k+1] = np.tensordot(s[:kk, None]*Vt[:kk], cores[k+1], axes=([1], [0]))
    return cores

def time_hadamard_round(n, chi, reps=1, seed=0):
    rng = np.random.default_rng(seed)
    def rand_tt():
        rs = [1] + [min(chi, 2**min(k+1, n-k-1)) for k in range(n-1)] + [1]
        return [rng.normal(size=(rs[k], 2, rs[k+1])) for k in range(n)]
    A, B = rand_tt(), rand_tt()
    t0 = time.perf_counter()
    for _ in range(reps):
        C = round_tt(hadamard(A, B), chi)
    return (time.perf_counter()-t0)/reps
