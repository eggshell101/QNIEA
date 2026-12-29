"""Breakup time from Carleman-linearised slender-jet dynamics, over Oh and amplitude.
For each case: reference breakup time (full model, 32 even modes, h_min = 0.02);
time t_K(h_c) at which the level-K Carleman neck reaches h_c; then t_b ~ t_K(h_c) + Delta_K
with one constant Delta_K fitted over all cases. K = 1 is the linear readout of the paper."""
import numpy as np, json, os, time
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import expm_multiply
import carleman_test as C0

M = int(os.environ.get('M', 6)); KMAX = int(os.environ.get('KMAX', 4))
HC = [0.8, 0.7, 0.6, 0.5]
AMPS = [float(a) for a in os.environ.get('AMPS', '0.01,0.03,0.05').split(',')]
OHS = [float(a) for a in os.environ.get('OHS', '0.01,0.03,0.1,0.3,1.0').split(',')]
rows = []
for Oh in OHS:
    for amp in AMPS:
        C0.Oh = Oh
        rhsF, CF, SF = C0.make_model(32)
        u0F = np.zeros(64); u0F[1] = -amp
        stop = lambda t, y: (1+y[:32]@CF).min() - 0.02; stop.terminal = True
        ref = solve_ivp(lambda t, y: rhsF(y, 'full'), (0, 200), u0F, rtol=1e-10, atol=1e-12, method='LSODA', events=stop)
        tb = float(ref.t_events[0][0])
        rhs, C, S = C0.make_model(M); d = 2*M
        f0, F1, F2, F3 = C0.taylor_tensors(lambda x: rhs(x, 'cubic'), d)
        u0 = np.zeros(d); u0[1] = -amp
        ts = np.linspace(0, tb, 801)
        row = {'Oh': Oh, 'amp': amp, 'tb': tb, 'ts': ts.tolist(), 'ref_t': ref.t.tolist(), 'ref_neck': [float((1+y[:32]@CF).min()) for y in ref.y.T]}
        for K in range(1, KMAX+1):
            A = C0.carleman_matrix(F1, F2, F3, d, K)
            ys = [u0]; y = u0
            for j in range(2, K+1):
                y = np.kron(y, u0); ys.append(y)
            Y = expm_multiply(A, np.concatenate(ys), start=0, stop=tb, num=len(ts), endpoint=True)
            nk = np.array([(1+u[:M]@C).min() for u in Y[:, :d]])
            row[f'K{K}_neck'] = nk.tolist()
            for hc in HC:
                i = np.where(nk <= hc)[0]
                if len(i):
                    j = i[0]; tc = ts[j-1] + (ts[j]-ts[j-1])*(nk[j-1]-hc)/(nk[j-1]-nk[j])
                else:
                    tc = None
                row[f'K{K}_h{hc}'] = tc
            # linear readout of the paper: time at which K=1 neck reaches 0 (extrapolate exponential if needed)
        # exact linear time to h=0: amp*G(t)=1
        rows.append(row); print(Oh, amp, 'tb %.3f' % tb, flush=True)
json.dump(rows, open(os.environ.get('OUT', '../../data/qcb_carleman/carleman_tb.json'), 'w'), indent=1)
