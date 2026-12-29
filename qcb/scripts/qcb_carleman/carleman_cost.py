"""Costs that go with the gate-level restarted Carleman run: neck error against shots, circuit runs
and CNOTs per step against the variational step, and the classical work for the same 8 unknowns."""
import json, numpy as np
from scipy.integrate import solve_ivp
import carleman_test as C0
D = '../../data/qcb_carleman/'
r = json.load(open(D+'carleman_gate.json')); d = 8; out = {}
dt, dn = np.array(r['direct_t']), np.array(r['direct_neck'])
for S in ['S10000', 'S100000', 'S1000000', 'S10000000']:
    e = []
    for x in r[S]:
        if 't' not in x: continue
        t, n = np.array(x['t']), np.array(x['neck']); k = np.interp(t, dt, dn); m = (t <= dt[-1]) & (k > 0.19)
        e.append(np.abs(n[m]-k[m]).max())
    out[S] = dict(runs=len(e), median_max_neck_err_to_0p19=float(np.median(e)))
C0.Oh = 0.1; rhs, C, _ = C0.make_model(4); cnt = [0]
def f(t, y): cnt[0] += 1; return rhs(y, 'full')
stop = lambda t, y: (1+y[:4]@C).min() - 0.02; stop.terminal = True
for tol in [1e-3, 1e-4, 1e-6]:
    cnt[0] = 0; g = solve_ivp(f, (0, 100), np.r_[0, -0.05, np.zeros(6)], rtol=tol, atol=tol*1e-2, events=stop)
    out[f'rk45_rtol{tol:g}'] = dict(tb=float(g.t_events[0][0]), err_pct=100*(g.t_events[0][0]/r['tb_direct']-1), rhs_evals=cnt[0])
out['tensor_rhs_evals_per_restart'] = {'f0,F1,F2 (K=2)': 1+4*d+4*d*(d+1)//2, 'with F3 (K=3)': 1+4*d+4*d*(d+1)//2+8*d*(d+1)*(d+2)//6}
out['restarts'] = r['exact']['restarts']; cx = r['exact']['info'][0]['cx']
out['carleman_per_restart'] = {S: dict(runs=9*S, cnots=9*S*cx) for S in [10**5, 10**6]}
out['variational_per_step_chi4'] = {S: dict(runs=1680*S, cnots=1680*S*2*114) for S in [10**5, 2*10**6]}
json.dump(out, open(D+'carleman_cost.json', 'w'), indent=1); print(json.dumps(out, indent=1))
