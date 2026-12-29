"""Apply the comparison rule of PROTOCOL.md: per-step cost of dense spectral (C1), classical TT (C2) and
quantum MPS (Q) at the measured bond dimensions."""
import json, numpy as np, sys, os
OUT = os.environ.get('COST_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'qcb_3d', 'cost_rule.json'))

def cx_unitary(k):          # Shende-Bullock-Markov count for a generic k-qubit unitary (matches transpiled counts)
    return 23/48*4**k - 1.5*2**k + 4/3

def q_eval(nbits, chi):     # one evaluation: 3 copies of an MPS loader with bond chi
    b = int(np.ceil(np.log2(max(chi, 2))))
    return 3 * (nbits - b) * cx_unitary(b + 1)

def c1_dense(N):            # 26 real FFTs per step (counted in ModelH.step) + ~100 pointwise ops per point
    return 26 * 2.5 * N * np.log2(N) + 100 * N

def c2_best(nbits, chi, c=100):   # O(n chi^3) rounding/cross schemes, ~c flops per n chi^3 per step
    return c * nbits * chi**3

def c2_naive(nbits, chi, c=10):   # Hadamard product + QR/SVD rounding: O(n chi^6)
    return c * nbits * chi**6

KAPPA = 18.0      # measured MLAE constant: rms error in a probability a = KAPPA sqrt(a(1-a)) / M  (qcb_ext/ae_vs_a.json)
C_VAR = 0.8       # measured optimiser law: infidelity per step = C_VAR * P * var(one cost evaluation)  (qcb_ext/var_steps_b*.json)

def reps_ae_measured(delta, a):
    return KAPPA*np.sqrt(a*(1-a))/delta

def params_real(nbits, chi):
    b = int(np.ceil(np.log2(max(chi, 2)))); D = 2**(b+1)
    return (nbits - b) * D*(D-1)//2

def q_var_step(nbits, chi, eps_step=1e-4, sweeps=2):
    """one variational step: sweeps*5 circuits per parameter, each repeated M times (amplitude estimation,
    cost-evaluation variance (KAPPA*0.5/M)^2 at F~1/2), M chosen so that C_VAR*P*var = eps_step"""
    P = params_real(nbits, chi)
    M = np.sqrt(C_VAR*P*(KAPPA*0.5)**2/eps_step)
    return 5*sweeps*P*M*q_eval(nbits, chi), P, M

if __name__ == '__main__':
    delta = 1e-3
    rows = []
    for name, nbits, chi in [(a, int(b), int(c)) for a, b, c in (s.split(':') for s in sys.argv[1:])]:
        N = 2**nbits
        q = q_eval(nbits, chi)
        b = int(np.ceil(np.log2(max(chi, 2)))); P = (nbits - b) * 4**(b+1)
        row = dict(case=name, nbits=nbits, chi=chi, N=N, C1=c1_dense(N), C2_best=c2_best(nbits, chi),
                   C2_naive=c2_naive(nbits, chi), Q_eval=q, Q_AE=q/delta, Q_sampling=q/delta**2,
                   Q_variational_step=q/delta * 2*P * 100, params=P)
        row['rule_met_AE'] = bool(row['Q_AE'] < row['C1'] and row['Q_AE'] < row['C2_naive'])
        row['Q_AE_meas_a0.999'] = q*reps_ae_measured(delta, 0.999); row['Q_AE_meas_a0.5'] = q*reps_ae_measured(delta, 0.5)
        for tag in ['a0.999', 'a0.5']:
            row[f'rule_met_meas_{tag}'] = bool(row[f'Q_AE_meas_{tag}'] < row['C1'] and row[f'Q_AE_meas_{tag}'] < row['C2_naive'])
            row[f'beats_best_TT_meas_{tag}'] = bool(row[f'Q_AE_meas_{tag}'] < row['C2_best'])
        qv, Pr, M = q_var_step(nbits, chi); row.update(Q_var_step_measured_law=qv, params_real=Pr, M_per_circuit=M)
        row['beats_best_TT'] = bool(row['Q_AE'] < row['C2_best'])
        rows.append(row)
        print({k: (f'{v:.2e}' if isinstance(v, float) else v) for k, v in row.items()})
    # crossover chi where Q_AE < C2_best, for each nbits
    for nbits in [17, 20, 30]:
        xs = [c for c in range(2, 2**(nbits//2)+1) if q_eval(nbits, c)/delta < c2_best(nbits, c)]
        print('crossover vs best TT, nbits', nbits, xs[0] if xs else None, 'max possible chi', 2**(nbits//2))
        for a in [0.999, 0.5]:
            xs = [c for c in range(2, 2**(nbits//2)+1) if q_eval(nbits, c)*reps_ae_measured(delta, a) < c2_best(nbits, c)]
            print('  measured AE constant, a =', a, 'crossover', xs[0] if xs else None)
    json.dump(rows, open(OUT, 'w'), indent=1)
