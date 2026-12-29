"""Gate-level variational step for the nonlinear stage, with finite shots.

State: amplitude-encoded radius h(z) on n qubits. Ansatz: the MPS loader
itself, a staircase of n-b general real (b+1)-qubit blocks (bond dimension
chi = 2^b). Each block is U_j = R_j(x) U_j^ref with R_j a product of Givens
(two-level) rotations, so every parameter enters a gate as a rotation angle
and the cost is a trigonometric polynomial of degree 2 in it.

One step: given the circuit for psi_t, find the circuit for the next state
phi (the reference solution at t+dt, i.e. what an exact step would deliver).
The cost is F = |<phi|psi(x)>|^2 = P(0...0) of the compute-uncompute circuit
U_phi^dag U(x)|0>. Optimiser: sequential exact fits (5 circuits per
parameter, degree-2 trig fit, global maximum), re-centred after every
sweep. Every cost evaluation is drawn as S binomial shots from the exact
circuit probability; the circuit itself is checked against Qiskit.
"""
import sys, json, time, numpy as np
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_DATA = _os.path.join(_HERE, '..', '..', 'data', 'qcb_ext')
sys.path.insert(0, _os.path.join(_HERE, '..', 'qcb_1d')); sys.path.insert(0, _HERE)
from qcb_core import SlenderJet, tt_svd, tt_full

def tt_right(f, chi):
    """right-canonical TT cores B_k (r_{k-1},2,r_k), truncated to chi; B_1 carries the norm."""
    n = int(round(np.log2(f.size))); cores = [None]*n; C = f.reshape(-1, 2); r = 1
    for k in range(n-1, 0, -1):
        C = C.reshape(2**k, 2*r)
        U, s, Vt = np.linalg.svd(C, full_matrices=False)
        keep = min(chi, len(s)); cores[k] = Vt[:keep].reshape(keep, 2, r)
        C = (U[:, :keep]*s[:keep]); r = keep
    cores[0] = C.reshape(1, 2, r)
    return cores

def complete(cols, vecs, D, rng):
    """orthogonal DxD matrix whose columns `cols` are the orthonormal `vecs`"""
    M = np.zeros((D, D)); M[:, cols] = vecs
    rest = [c for c in range(D) if c not in cols]
    R = rng.normal(size=(D, len(rest)))
    R -= vecs @ (vecs.T @ R); Q, _ = np.linalg.qr(R)
    Q -= vecs @ (vecs.T @ Q); Q, _ = np.linalg.qr(Q)
    M[:, rest] = Q; return M

def mps_to_staircase(f, b, seed=0):
    """exact staircase blocks for the chi=2^b truncation of f (normalised)."""
    n = int(round(np.log2(f.size))); chi = 2**b; D = 2**(b+1); rng = np.random.default_rng(seed)
    B = tt_right(f/np.linalg.norm(f), chi)
    nb = n - b; blocks = []
    pad = lambda A, r0, r1: np.pad(A, ((0, r0-A.shape[0]), (0, 0), (0, r1-A.shape[2])))
    # tail: last b cores contracted -> T[beta, tail]
    T = B[n-1]
    for k in range(n-2, n-b-1, -1):
        T = np.tensordot(B[k], T, axes=([2], [0]))
    T = T.reshape(T.shape[0], -1)                    # (r_{n-b}, 2^b)
    for j in range(1, nb+1):
        Bj = B[j-1]
        if j == 1:
            v = Bj[0]                                 # (2, r1)
            if nb == 1: v = np.tensordot(v, T, axes=([1], [0]))
            else: v = np.pad(v, ((0, 0), (0, chi - v.shape[1])))
            v = v.reshape(D, 1); v /= np.linalg.norm(v)
            blocks.append(complete([0], v, D, rng)); continue
        r0 = Bj.shape[0]
        if j < nb:
            A = pad(Bj, r0, chi)                      # (r0, 2, chi)
        else:
            A = np.tensordot(Bj, T, axes=([2], [0]))  # (r0, 2, 2^b)
        V = A.reshape(r0, D).T                        # column alpha: output index s*2^b + beta
        cols = [2*a for a in range(r0)]
        blocks.append(complete(cols, V, D, rng))
    return blocks

def apply(blocks, n, b):
    psi = np.zeros(2**n); psi[0] = 1; psi = psi.reshape((2,)*n); k = b+1
    for j, U in enumerate(blocks):
        Ut = U.reshape((2,)*(2*k)); ax = list(range(j, j+k))
        psi = np.tensordot(Ut, psi, axes=(list(range(k, 2*k)), ax))
        psi = np.moveaxis(psi, list(range(k)), ax)
    return psi.reshape(-1)

def givens(D, a, c, x):
    G = np.eye(D); G[a, a] = G[c, c] = np.cos(x); G[a, c] = -np.sin(x); G[c, a] = np.sin(x); return G

def qiskit_state(blocks, n, b):
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Statevector
    qc = QuantumCircuit(n)
    for j, U in enumerate(blocks):
        # block acts on MSB-first positions j..j+b; qiskit index = n-1-position; UnitaryGate's
        # first qubit is its least significant bit -> list from the block's LSB to MSB
        qc.append(UnitaryGate(U), [n-1-(j+q) for q in range(b, -1, -1)])
    t = transpile(qc, basis_gates=['cx', 'u'], optimization_level=1)
    return Statevector(t).data.real, int(t.count_ops().get('cx', 0))

def sweep(blocks, phi, n, b, shots, rng):
    D = 2**(b+1); pairs = [(a, c) for a in range(D) for c in range(a+1, D)]
    xs = 2*np.pi*np.arange(5)/5
    M = np.array([[1, np.cos(x), np.sin(x), np.cos(2*x), np.sin(2*x)] for x in xs]); Minv = np.linalg.inv(M)
    grid = np.linspace(-np.pi, np.pi, 721)
    Bg = np.array([np.ones_like(grid), np.cos(grid), np.sin(grid), np.cos(2*grid), np.sin(2*grid)])
    circuits = 0
    for j in range(len(blocks)):
        for (a, c) in pairs:
            vals = []
            for x in xs:
                trial = list(blocks); trial[j] = givens(D, a, c, x) @ blocks[j]
                F = float(np.dot(apply(trial, n, b), phi)**2)
                vals.append(rng.binomial(shots, min(max(F, 0.0), 1.0))/shots if shots else F)
            circuits += 5
            coef = Minv @ np.array(vals)
            xbest = grid[np.argmax(coef @ Bg)]
            blocks[j] = givens(D, a, c, xbest) @ blocks[j]
    return blocks, circuits

def snapshots(N=256, dt=0.5, t_end=11.0):
    sj = SlenderJet(N); ts = np.arange(0, t_end+1e-9, dt)
    r = sj.run(h_stop=0.02, t_save=list(ts))
    return [(t, h) for t, h, v in r['snaps']]

def infid(blocks, phi, n, b): return 1 - float(np.dot(apply(blocks, n, b), phi)**2)

if __name__ == '__main__':
    b = int(sys.argv[1]); sweeps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    n, N = 8, 256
    snaps = snapshots(N); ts = [t for t, h in snaps]; phis = [h/np.linalg.norm(h) for t, h in snaps]
    blocks0 = mps_to_staircase(phis[0], b)
    proj0 = tt_full(tt_svd(phis[0], chi=2**b)); f_proj0 = 1 - np.dot(proj0, phis[0])**2/np.dot(proj0, proj0)
    sv_q, cx = qiskit_state(blocks0, n, b)
    check = dict(init_infid=infid(blocks0, phis[0], n, b), ttsvd_infid=float(f_proj0),
                 numpy_vs_qiskit=float(np.abs(sv_q - apply(blocks0, n, b)).max()), loader_cx=cx)
    print('check', check, flush=True)
    out = dict(b=b, chi=2**b, n=n, params=(n-b)*(2**(b+1))*(2**(b+1)-1)//2, sweeps=sweeps, check=check, runs=[])
    for shots in [0, 100000, 10000, 1000]:
        rng = np.random.default_rng(3); blocks = [U.copy() for U in blocks0]; steps = []; t0 = time.time()
        for k in range(1, len(phis)):
            phi = phis[k]
            proj = tt_full(tt_svd(phi, chi=2**b)); f_proj = float(1 - np.dot(proj, phi)**2/np.dot(proj, proj))
            f0 = infid(blocks, phi, n, b); trace = []; circ = 0
            for s in range(sweeps):
                blocks, c = sweep(blocks, phi, n, b, shots, rng); circ += c; trace.append(infid(blocks, phi, n, b))
            psi = apply(blocks, n, b); h = snaps[k][1]; sc = np.linalg.norm(h)
            steps.append(dict(t=float(ts[k]), infid_start=f0, infid_sweeps=trace, infid_ttsvd=f_proj, circuits=circ,
                              shots=circ*shots, hmin_ref=float(h.min()), hmin_var=float((np.sign(psi @ phi)*psi*sc).min())))
            print(shots, round(ts[k], 2), f'{f0:.1e}', [f'{v:.1e}' for v in trace], f'{f_proj:.1e}', circ,
                  round(float(h.min()), 4), round(steps[-1]['hmin_var'], 4), round(time.time()-t0), flush=True)
        out['runs'].append(dict(shots_per_circuit=shots, steps=steps))
        json.dump(out, open(_os.path.join(_DATA, f'var_steps_b{b}.json'), 'w'), indent=1)
