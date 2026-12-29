"""Gate-level quantum spectral propagator for the linear (Rayleigh-Plateau)
stage of capillary breakup, simulated with Qiskit Aer.

Circuit on n system qubits + 1 ancilla:
  |0> --[StatePrep(eta0)]--[QFT]--[UCRY(theta_k) -> ancilla]--[QFT^-1]--
Post-selecting ancilla=0 leaves the amplitude-encoded linear solution
eta(z, t) = F^-1 G_k(t) F eta0, with G_k the exact slender-jet linear
response to an initial displacement at rest.  The success probability gives
the growth factor ||eta(t)||/||eta0|| = Gmax sqrt(p).
"""
import os, sys, json, numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UCRYGate, QFTGate, StatePreparation
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

OH, XK0, NWAVE = 0.1, 0.7, 8
L = NWAVE * 2 * np.pi / XK0


def response(k, t, Oh=OH):
    """eta_k(t)/eta_k(0) for the linearised slender-jet equations, eta_t(0)=0.
    lambda^2 + 3 Oh k^2 lambda - k^2 (1-k^2)/2 = 0."""
    k = np.asarray(k, float)
    b = 3 * Oh * k**2
    c = -0.5 * k**2 * (1 - k**2)
    disc = np.sqrt((b**2 - 4 * c).astype(complex))
    l1, l2 = (-b + disc) / 2, (-b - disc) / 2
    with np.errstate(invalid='ignore', divide='ignore'):
        G = (l1 * np.exp(l2 * t) - l2 * np.exp(l1 * t)) / (l1 - l2)
    G = np.where(np.abs(l1 - l2) < 1e-14, 1.0, G)
    return np.real(G)


def wavenumbers(N):
    m = np.arange(N); m = np.minimum(m, N - m)
    return 2 * np.pi * m / L


def initial_perturbation(N, eps=0.01, mmax=20, seed=1):
    rng = np.random.default_rng(seed)
    z = np.arange(N) * L / N
    eta = np.zeros(N)
    for m in range(1, mmax + 1):
        eta += rng.normal() * np.cos(2*np.pi*m*z/L + rng.uniform(0, 2*np.pi))
    return eps * eta / np.sqrt(np.mean(eta**2))   # rms amplitude eps


def classical_linear(eta0, t):
    N = eta0.size
    return np.real(np.fft.ifft(response(wavenumbers(N), t) * np.fft.fft(eta0)))


def build_circuit(eta0, t, inverse_qft=True, measure=False):
    N = eta0.size; n = int(np.log2(N))
    G = response(wavenumbers(N), t)
    Gmax = np.abs(G).max()
    theta = 2 * np.arccos(np.clip(G / Gmax, -1, 1))
    qc = QuantumCircuit(n + 1, n + 1 if measure else 0)
    sysq = list(range(n)); anc = n
    qc.append(StatePreparation(eta0 / np.linalg.norm(eta0)), sysq)
    qc.append(QFTGate(n), sysq)
    qc.append(UCRYGate(list(theta)), [anc] + sysq)
    if inverse_qft:
        qc.append(QFTGate(n).inverse(), sysq)
    if measure:
        qc.measure(list(range(n + 1)), list(range(n + 1)))
    return qc, Gmax


def statevector_check(eta0, t):
    qc, Gmax = build_circuit(eta0, t)
    sv = Statevector(qc).data
    N = eta0.size
    branch = sv[:N]          # ancilla (most significant qubit) = 0
    p = np.vdot(branch, branch).real
    eta_q = branch / np.sqrt(p)
    eta_c = classical_linear(eta0, t)
    # global phase/sign: align
    ph = np.vdot(eta_q, eta_c / np.linalg.norm(eta_c))
    fid = abs(ph)**2
    growth_q = Gmax * np.sqrt(p)
    growth_c = np.linalg.norm(eta_c) / np.linalg.norm(eta0)
    return dict(fidelity=float(fid), p_success=float(p), growth_q=float(growth_q),
                growth_c=float(growth_c))


def shot_estimate(eta0, t, shots, sim, seed=0, spectrum=True):
    """Measure ancilla + k register (no inverse QFT) -> growth and spectrum."""
    qc, Gmax = build_circuit(eta0, t, inverse_qft=not spectrum, measure=True)
    tq = transpile(qc, sim, optimization_level=1)
    res = sim.run(tq, shots=shots, seed_simulator=seed).result().get_counts()
    N = eta0.size; n = int(np.log2(N))
    ok = {}; n_ok = 0
    for key, c in res.items():
        bits = key.replace(' ', '')
        a = int(bits[0]); idx = int(bits[1:], 2)
        if a == 0:
            ok[idx] = ok.get(idx, 0) + c; n_ok += c
    p = n_ok / shots
    hist = np.zeros(N)
    for idx, c in ok.items(): hist[idx] = c
    return Gmax * np.sqrt(p), p, hist, tq


if __name__ == '__main__':
    out = {}
    sim = AerSimulator(method='statevector')
    # 1. exactness check across sizes and times
    chk = []
    for n in [5, 6, 7, 8, 9, 10]:
        N = 2**n
        eta0 = initial_perturbation(N)
        for t in [5.0, 10.0, 20.0]:
            r = statevector_check(eta0, t); r.update(n=n, t=t); chk.append(r)
            print('check', n, t, r)
    out['statevector_check'] = chk
    # 2. gate counts
    gc = []
    for n in [5, 6, 7, 8, 9, 10]:
        N = 2**n; eta0 = initial_perturbation(N)
        qc, _ = build_circuit(eta0, 10.0)
        tq = transpile(qc, basis_gates=['cx', 'u'], optimization_level=1)
        ops = tq.count_ops()
        qft = transpile(QuantumCircuit(n).compose(QFTGate(n)), basis_gates=['cx','u'], optimization_level=1)
        uc = QuantumCircuit(n+1); uc.append(UCRYGate([0.3]*N), [n]+list(range(n)))
        uct = transpile(uc, basis_gates=['cx','u'], optimization_level=1)
        sp = QuantumCircuit(n); sp.append(StatePreparation(eta0/np.linalg.norm(eta0)), range(n))
        spt = transpile(sp, basis_gates=['cx','u'], optimization_level=1)
        gc.append(dict(n=n, total_cx=int(ops.get('cx', 0)), depth=int(tq.depth()),
                       qft_cx=int(qft.count_ops().get('cx', 0)),
                       ucry_cx=int(uct.count_ops().get('cx', 0)),
                       stateprep_cx=int(spt.count_ops().get('cx', 0))))
        print('gates', gc[-1])
    out['gate_counts'] = gc
    # 3. shot-based growth curve and dominant mode, n = 8
    n = 8; N = 2**n; eta0 = initial_perturbation(N)
    ts = np.arange(0, 26.01, 2.0)
    curve = []
    for i, t in enumerate(ts):
        row = dict(t=float(t), growth_exact=float(np.linalg.norm(classical_linear(eta0, t))/np.linalg.norm(eta0)))
        for shots in [1024, 8192]:
            gs = []; kdom = []
            for s in range(5):
                g, p, hist, _ = shot_estimate(eta0, t, shots, sim, seed=100*i+s)
                gs.append(g); kdom.append(float(wavenumbers(N)[np.argmax(hist)]))
            row[f'growth_q_{shots}'] = [float(x) for x in gs]
            row[f'kdom_{shots}'] = kdom
        row['p_success'] = float(p)
        curve.append(row); print('curve', row['t'], row['growth_exact'], np.mean(row['growth_q_8192']), row['kdom_8192'][:2])
    out['growth_curve'] = curve
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../data/qcb_1d/') + 'linear_circuit.json', 'w'), indent=1)
