"""Gate-level restarted Carleman for the slender-jet Galerkin model (M=4 modes, level K=2).

Each restart: expand about the current state u*, build the affine Carleman matrix A
(levels 0,1,2: 1+8+64 = 73, embedded in 256 = 2^8 with level 1 on the single-bit indices), and form the one-ancilla unitary dilation of
T = exp(A tau)/s,  U = [[T, (I-TT^T)^{1/2}], [(I-T^T T)^{1/2}, -T^T]].
U acting on |0>_anc |0>_sys gives T|0> on ancilla 0; the level-0 amplitude is 1/s exactly, so the
state update is delta_i = T_{i0}/T_{00}. The real update entries, with their signs, are read
against the level-0 amplitude with d+1 measurement settings: Z on all qubits, and a Hadamard on
one system qubit at a time.
"""
import numpy as np, json, os, time
from scipy.linalg import expm
from scipy.integrate import solve_ivp
import carleman_test as C0
from carleman_restart import tensors_at, carleman_affine, fd_step

NQ = 8; DIM = 2**NQ

def layout(nc, d):
    """Place level 0 at index 0 and the d level-1 entries at the single-bit indices 2^m,
    so every update entry is read against index 0 with one Hadamard setting."""
    pos = [0] + [1 << m for m in range(d)]
    rest = [i for i in range(DIM) if i not in pos]
    return np.array(pos + rest[:nc-1-d])

def dilation(T):
    I = np.eye(T.shape[0])
    W, sv, Vt = np.linalg.svd(T); c = np.sqrt(np.clip(1 - sv**2, 0, None))
    a = (W*c)@W.T; b = (Vt.T*c)@Vt
    return np.block([[T, a], [b, -T.T]])

def settings_probs(U):
    """Exact outcome distributions (ancilla x system, 256 outcomes) for Z and the NQ Hadamard settings."""
    psi = U[:, 0]
    out = {'Z': np.abs(psi)**2}
    H = np.array([[1, 1], [1, -1]])/np.sqrt(2)
    for q in range(NQ):
        # system qubit q (little-endian within the 7-qubit system index); ancilla is the top bit
        Hq = np.kron(np.eye(2), np.kron(np.eye(2**(NQ-1-q)), np.kron(H, np.eye(2**q))))
        out[q] = np.abs(Hq@psi)**2
    return out

def readout(P, d, rng, shots, s):
    """Estimate T_{i0}/T_{00} for i=1..d from (sampled) setting distributions, ancilla = 0 outcomes."""
    Q = {}
    for key, p in P.items():
        p = p/p.sum()
        Q[key] = p if shots is None else rng.multinomial(shots, p)/shots
    # a_0 = 1/s is known exactly (level 0 of the Carleman vector is the constant 1).
    # Interference with index 0 gives a_0 a_m = (Q_m[0] - Q_m[2^m])/2, hence a_m with its sign;
    # once |a_m| > a_0 the Z setting gives a less noisy magnitude, and interference only the sign.
    a0 = 1/s
    am = np.array([(Q[m][0] - Q[m][1 << m])/2 for m in range(d)])/a0
    mag = np.sqrt(np.array([Q['Z'][1 << m] for m in range(d)]))
    am = np.where(mag > a0, np.sign(am)*mag, am)
    return am/a0, Q['Z'][:DIM].sum()

def run(shots, seed=0, M=4, K=2, amp=0.05, Oh=0.1, cfac=float(os.environ.get('CFAC', 1.0)), verify=False):
    C0.Oh = Oh
    rhs, C, S = C0.make_model(M); d = 2*M
    f = lambda x: rhs(x, 'full'); neck = lambda y: (1+y[:M]@C).min()
    rng = np.random.default_rng(seed)
    u = np.zeros(d); u[1] = -amp; t = 0.0; hist = [(0.0, neck(u))]; info = []
    while neck(u) > 0.02 and len(info) < 60:
        tau = cfac*neck(u)
        f0, F1, F2, F3 = tensors_at(f, u, d, s=fd_step(neck(u)))
        A = carleman_affine(f0, F1, F2, F3, d, K).toarray()
        nc = A.shape[0]; L = layout(nc, d)
        lev = np.r_[0, np.ones(d), 2*np.ones(nc-1-d)]
        # rescale level j by gamma^j (a change of variables); the shot noise of the update is
        # s/(gamma sqrt(S)), so gamma is chosen to minimise s/gamma
        X = expm(A*tau); lgs = np.linspace(-2, 8, 101)
        def scaled(lg):
            Dg = np.exp(lg*lev); return (Dg[:, None]*X)/Dg[None, :]
        cost = [np.linalg.norm(scaled(lg), 2)/np.exp(lg) for lg in lgs]
        lg = lgs[int(np.argmin(cost))]; Es = scaled(lg); s = max(np.linalg.norm(Es, 2), 1.0)
        gamma = np.exp(lg)
        E = np.eye(DIM); E[np.ix_(L, L)] = Es
        s = s*1.0000001
        U = dilation(E/s)
        rec = {'t': t, 'tau': tau, 's': s, 'gamma': gamma, 'noise_unit': s/gamma}
        if verify:
            from qiskit import QuantumCircuit, transpile
            from qiskit.circuit.library import UnitaryGate
            from qiskit.quantum_info import Statevector
            qc = QuantumCircuit(NQ+1); qc.append(UnitaryGate(U), range(NQ+1))
            tq = transpile(qc, basis_gates=['cx', 'u'], optimization_level=1)
            sv = Statevector(tq).data
            ph = sv[0]/abs(sv[0]) if abs(sv[0]) > 0 else 1
            rec['cx'] = int(tq.count_ops().get('cx', 0)); rec['sv_err'] = float(np.abs(sv/ph - U[:, 0]).max())
            verify = False
        P = settings_probs(U)
        delta, psucc = readout(P, d, rng, shots, s); delta = delta/gamma
        rec['p_anc0'] = float(psucc)
        u = u + delta; t += tau; info.append(rec)
        hist.append((t, neck(u)))
        if not np.isfinite(u).all(): break
    th = np.array([h[0] for h in hist]); nh = np.array([h[1] for h in hist])
    i = np.where(nh <= 0.02)[0]
    tb = float(th[i[0]-1] + (th[i[0]]-th[i[0]-1])*(nh[i[0]-1]-0.02)/(nh[i[0]-1]-nh[i[0]])) if len(i) else None
    return dict(shots=shots, seed=seed, tb=tb, restarts=len(info), t=th.tolist(), neck=nh.tolist(), info=info)

def job(a):
    shots, seed, cfac = a
    try:
        r = run(shots, seed=seed, cfac=cfac)
    except (np.linalg.LinAlgError, ValueError) as err:      # the noisy state left the model's domain
        r = dict(shots=shots, seed=seed, tb=None, failed=str(err))
    r['cfac'] = cfac
    return r

if __name__ == '__main__':
    from multiprocessing import Pool
    NS = int(os.environ.get('NSEED', 12)); cf = 1.0
    C0.Oh = 0.1; rhs, C, S = C0.make_model(4)
    stop = lambda tt, y: (1+y[:4]@C).min() - 0.02; stop.terminal = True
    g = solve_ivp(lambda tt, y: rhs(y, 'full'), (0, 100), np.r_[0, -0.05, np.zeros(6)], rtol=1e-10, atol=1e-12, method='LSODA', events=stop, dense_output=True)
    res = {'tb_direct': float(g.t_events[0][0]), 'cfac': cf}
    tt = np.linspace(0, g.t[-1], 400); res['direct_t'] = tt.tolist(); res['direct_neck'] = [float((1+g.sol(x)[:4]@C).min()) for x in tt]
    res['exact'] = run(None, cfac=cf, verify=os.environ.get('VERIFY', '1') == '1')
    e = res['exact']; print('direct', res['tb_direct'], 'exact', e['tb'], e['restarts'], {k: e['info'][0].get(k) for k in ('cx', 'sv_err', 's', 'p_anc0')}, flush=True)
    jobs = [(S, sd, cf) for S in [10**4, 10**5, 10**6, 10**7] for sd in range(NS)]
    with Pool(4) as p: out = p.map(job, jobs, chunksize=1)
    for S in [10**4, 10**5, 10**6, 10**7]:
        rs = [r for r in out if r['shots'] == S]; res[f'S{S}'] = rs
        ok = np.array([r['tb'] for r in rs if r['tb'] is not None]); er = 100*(ok/e['tb']-1)
        print('S', S, 'reached', len(ok), '/', len(rs), 'tb err %% median |e| %.2f rms %.2f max %.2f' % (np.median(abs(er)), np.sqrt(np.mean(er**2)), abs(er).max()), np.round(er, 2), flush=True)
    json.dump(res, open(os.environ.get('OUT', '../../data/qcb_carleman/carleman_gate.json'), 'w'), default=float)
