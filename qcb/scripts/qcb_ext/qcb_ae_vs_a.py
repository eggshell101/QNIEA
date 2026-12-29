"""MLAE error constant versus the target probability a, using the Grover law
P(m) = sin^2((2m+1) theta_a) verified gate by gate in qcb_ae.py."""
import json, numpy as np
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_DATA = _os.path.join(_HERE, '..', '..', 'data', 'qcb_ext')
from qcb_ae import mlae
rng = np.random.default_rng(11); out = []
for a in [0.05, 0.2, 0.5, 0.9, 0.99, 0.999]:
    th = np.arcsin(np.sqrt(a))
    for shots in [100]:
        for K in [6, 8, 10]:
            ms = np.array([0] + [2**j for j in range(K)]); calls = int(np.sum(shots*(2*ms+1)))
            P = np.sin((2*ms+1)*th)**2
            e = [mlae(ms, rng.binomial(shots, P), shots) - a for _ in range(300)]
            err = float(np.sqrt(np.mean(np.square(e))))
            row = dict(a=a, shots=shots, K=K, calls=calls, rms_err=err, C=err*calls,
                       kappa=err*calls/np.sqrt(a*(1-a)), sampling_err=float(np.sqrt(a*(1-a)/calls)))
            out.append(row); print(row, flush=True)
json.dump(out, open(_os.path.join(_DATA, f'ae_vs_a.json'), 'w'), indent=1)
