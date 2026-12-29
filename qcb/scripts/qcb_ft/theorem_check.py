"""Numerical checks of Propositions 1 and 2 (error bound and cost of the linear readout).

Reduced circuit: only the energy fractions w_m, m=1..K, of the initial disturbance enter the growth
factor, so |0> -> sum_m sqrt(w_m)|m> on kappa = ceil(log2(K+1)) qubits followed by the multiplexed
R_y(theta_m) on one ancilla gives the same success probability as the full-grid circuit."""
import os, sys, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, '..', '..', 'data')
sys.path.insert(0, os.path.join(H, '..', 'qcb_1d'))
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UCRYGate
from qiskit.quantum_info import Statevector
from qcb_linear_circuit import initial_perturbation, response, L, build_circuit

K = 20; KAP = int(np.ceil(np.log2(K+1))); km = 2*np.pi*np.arange(2**KAP)/L
def fractions(eta0):
    c = np.abs(np.fft.fft(eta0))**2; w = np.zeros(2**KAP); w[1:K+1] = 2*c[1:K+1]; return w/w.sum()
def growth2(w, t, Oh): return float(np.sum(w*response(km, t, Oh)**2))
def tree_angles(amp):
    """R_y angles of the binary-tree loader for a real non-negative vector (2^kappa - 1 rotations)."""
    out = []; v = amp.copy()
    while v.size > 1:
        r = np.hypot(v[0::2], v[1::2]); out.append(2*np.arctan2(v[1::2], v[0::2])); v = r
    return out[::-1]                                  # level 0 = root, most significant qubit
def reduced_circuit(w, t, Oh, pert=0.0, rng=None):
    G = response(km, t, Oh); G = np.where(w > 0, G, 0); Gm = np.abs(G).max()
    qc = QuantumCircuit(KAP+1); jig = (lambda a: a + pert*rng.choice([-1, 1], size=a.shape)) if pert else (lambda a: a)
    for lev, a in enumerate(tree_angles(np.sqrt(w))):
        q = KAP-1-lev; a = jig(a)
        if lev == 0: qc.ry(a[0], q)
        else: qc.append(UCRYGate(list(a)), [q] + list(range(q+1, KAP)))
    qc.append(UCRYGate(list(jig(2*np.arccos(np.clip(G/Gm, -1, 1))))), [KAP] + list(range(KAP)))
    return qc, Gm
def amp0(qc): return float(np.linalg.norm(Statevector(qc).data[:2**KAP]))

if __name__ == '__main__':
    out = {}; rng = np.random.default_rng(0)
    # (a) reduced circuit = full-grid circuit, any N
    rows = []
    for n in [6, 8, 10]:
        for t in [5., 10., 20.]:
            e = initial_perturbation(2**n, seed=1); w = fractions(e); qc, Gm = reduced_circuit(w, t, 0.1)
            exact = np.linalg.norm(np.fft.ifft(response(2*np.pi*np.minimum(np.arange(2**n), 2**n-np.arange(2**n))/L, t)*np.fft.fft(e)))/np.linalg.norm(e)
            rows.append(abs(Gm*amp0(qc)/exact-1))
    tq = transpile(qc, basis_gates=['cx', 'u'], optimization_level=1); o = tq.count_ops()
    full, _ = build_circuit(initial_perturbation(256, seed=1), 10.); of = transpile(full, basis_gates=['cx', 'u'], optimization_level=1).count_ops()
    out['reduced'] = dict(max_rel_err_g=max(rows), qubits=KAP+1, rotations=2**(KAP+1)-1, cx=int(o['cx']), u=int(o['u']), full_n8_cx=int(of['cx']), full_n8_u=int(of['u']))
    # (b),(c) over the 60 calibration cases
    runs = json.load(open(f'{D}/qcb_ext/calib_runs.json')); R = 2**(KAP+1)-1; cases = []
    for r in runs:
        e = initial_perturbation(256, eps=r['eps'], seed=r['seed']); w = fractions(e); Oh, eps = r['Oh'], r['eps']
        lg = lambda t: 0.5*np.log(growth2(w, t, Oh)); tgt = -np.log(np.sqrt(2)*eps); tl = r['t_lin']
        G = np.abs(np.where(w > 0, response(km, tl, Oh), 0)); ws = w[G.argmax()]; p = growth2(w, tl, Oh)/G.max()**2
        row = dict(Oh=Oh, eps=eps, seed=r['seed'], t_lin=tl, root_check=lg(tl)-tgt, w_star=ws, p=p)
        # gate errors: every angle off by +-2 eps_r (operator-norm error <= eps_r per rotation)
        eps_r = 1e-3; qc, Gm = reduced_circuit(w, tl, Oh); a0 = amp0(qc)
        worst = max(abs(amp0(reduced_circuit(w, tl, Oh, 2*eps_r, rng)[0]) - a0) for _ in range(3))
        row['gate_ratio'] = worst/(R*eps_r)
        # breakup time with adversarial relative error delta in every growth evaluation
        for dl in [0.01, 0.05]:
            lam = -np.log(1-dl); tt = np.linspace(max(tl-60*dl/0.1, 0), tl+60*dl/0.1, 8001); y = np.array([lg(x) for x in tt[::20]])
            tt = tt[::20]; I = np.abs(y-tgt) <= lam; sm = np.gradient(y, tt)[I].min(); row[f'sig_{dl}'] = float(sm)
            dev = 0
            for sgn in (1, -1, 0):
                lo, hi = 5., 80.
                while hi-lo > 1e-2:
                    m = (lo+hi)/2; er = dl*(sgn if sgn else rng.choice([-1, 1]))
                    if lg(m) + np.log1p(er) > tgt: hi = m
                    else: lo = m
                dev = max(dev, abs((lo+hi)/2 - tl))
            row[f'dt_{dl}'] = dev; row[f'bound_{dl}'] = lam/sm + 0.005
        cases.append(row)
    A = lambda k: np.array([c[k] for c in cases])
    out['cases'] = cases
    out['summary'] = dict(root_check=float(abs(A('root_check')).max()), w_star=[float(f(A('w_star'))) for f in (np.min, np.median, np.max)], p=[float(f(A('p'))) for f in (np.min, np.median, np.max)],
        p_ge_wstar=bool((A('p') >= A('w_star')-1e-12).all()), gate_ratio_max=float(A('gate_ratio').max()),
        **{f'time_{d}': dict(max_ratio=float((A(f'dt_{d}')/A(f'bound_{d}')).max()), median_bound=float(np.median(A(f'bound_{d}'))), max_bound=float(A(f'bound_{d}').max()), max_bound_rel=float((A(f'bound_{d}')/A('t_lin')).max())) for d in (0.01, 0.05)})
    json.dump(out, open(f'{D}/qcb_ft/theorem_check.json', 'w'), indent=1); print(json.dumps({k: out[k] for k in ('reduced', 'summary')}, indent=1))
