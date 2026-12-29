"""Fit and cross-validate breakup-time readout models on calib_runs.json."""
import json, numpy as np, sys
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_DATA = _os.path.join(_HERE, '..', '..', 'data', 'qcb_ext')
sys.path.insert(0, _HERE)
from qcb_calib import t_lin
from qcb_linear_circuit import initial_perturbation
from scipy.optimize import brentq, minimize_scalar
R = json.load(open(_os.path.join(_DATA, f'calib_runs.json')))
eta = {(r['eps'], r['seed']): initial_perturbation(256, eps=r['eps'], seed=r['seed']) for r in R}
def pred(r, model, p):
    if model == 'ratio': return p[0]*r['t_lin']
    if model == 'threshold': return t_lin(eta[(r['eps'], r['seed'])], r['Oh'], Astar=p[0])
    if model == 'offset': return r['t_lin'] - p[0]/r['sigma_max']
    if model == 'shift': return r['t_lin'] - p[0]
def fit(rows, model):
    f = lambda x: np.mean([(pred(r, model, [x])/r['t_nl'] - 1)**2 for r in rows])
    b = {'shift': (-2, 6), 'ratio': (0.5, 1.5), 'threshold': (0.05, 2.0), 'offset': (-3, 5)}[model]
    return minimize_scalar(f, bounds=b, method='bounded').x
out = {}
for model in ['ratio', 'offset', 'threshold', 'shift']:
    p = fit(R, model)
    err_all = [pred(r, model, [p])/r['t_nl'] - 1 for r in R]
    # train on seeds 1-2, test on 3-4
    ptr = fit([r for r in R if r['seed'] <= 2], model)
    te = [pred(r, model, [ptr])/r['t_nl'] - 1 for r in R if r['seed'] > 2]
    # leave one Oh out
    lo = []
    for Oh in sorted(set(r['Oh'] for r in R)):
        po = fit([r for r in R if r['Oh'] != Oh], model)
        lo += [pred(r, model, [po])/r['t_nl'] - 1 for r in R if r['Oh'] == Oh]
    raw = [r['t_lin']/r['t_nl'] - 1 for r in R]
    out[model] = dict(param_all=float(p), param_train=float(ptr), rms_fit=float(np.sqrt(np.mean(np.square(err_all)))),
                      max_fit=float(np.max(np.abs(err_all))), rms_test_seeds=float(np.sqrt(np.mean(np.square(te)))),
                      max_test_seeds=float(np.max(np.abs(te))), rms_leave_one_Oh_out=float(np.sqrt(np.mean(np.square(lo)))),
                      max_leave_one_Oh_out=float(np.max(np.abs(lo))))
    out[model]['by_Oh_rms'] = {str(Oh): float(np.sqrt(np.mean([(pred(r, model, [p])/r['t_nl']-1)**2 for r in R if r['Oh']==Oh]))) for Oh in sorted(set(r['Oh'] for r in R))}
    print(model, out[model])
out['raw'] = dict(rms=float(np.sqrt(np.mean(np.square(raw)))), max=float(np.max(np.abs(raw))))
# per Oh / eps table of raw ratio
tab = {}
for Oh in sorted(set(r['Oh'] for r in R)):
    for e in sorted(set(r['eps'] for r in R)):
        rr = [r for r in R if r['Oh'] == Oh and r['eps'] == e]
        tab[f'{Oh}_{e}'] = dict(ratio_mean=float(np.mean([r['t_nl']/r['t_lin'] for r in rr])), t_nl_mean=float(np.mean([r['t_nl'] for r in rr])))
        print(Oh, e, round(tab[f'{Oh}_{e}']['ratio_mean'], 3), round(tab[f'{Oh}_{e}']['t_nl_mean'], 2), [round(r['t_lin']-r['t_nl'], 2) for r in rr], [round((r['t_lin']-r['t_nl'])*r['sigma_max'], 2) for r in rr])
out['raw_table'] = tab; print(out['raw'])
json.dump(out, open(_os.path.join(_DATA, f'calib_fit.json'), 'w'), indent=1)
