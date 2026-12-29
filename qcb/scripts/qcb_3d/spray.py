"""How does the bond dimension grow with the number of drops? Random non-overlapping
spheres (tanh interface, width as in the model-H runs) in a periodic 64^3 box."""
import os
import sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tt3d import to_qtt_vector, chi_for_maxerr
n = 64; L = 6.0; dx = L/n; eps = 1.2*dx
x = np.arange(n)*dx
X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
out = []
for K in [1, 2, 4, 8, 16, 32, 64, 128]:
    for seed in [0]:
        rng = np.random.default_rng(seed)
        R = 0.9 * (L**3 * 0.08 / K / (4/3*np.pi))**(1/3)   # 8% liquid volume fraction
        phi = -np.ones((n, n, n)); centres = []
        tries = 0
        while len(centres) < K and tries < 100000:
            c = rng.uniform(0, L, 3); tries += 1
            if all(np.linalg.norm(((c-d)+L/2) % L - L/2) > 2.2*R for d in centres): centres.append(c)
        for c in centres:
            d = [((A - ci) + L/2) % L - L/2 for A, ci in zip((X, Y, Z), c)]
            r = np.sqrt(d[0]**2 + d[1]**2 + d[2]**2)
            phi = np.maximum(phi, np.tanh((R - r)/(np.sqrt(2)*eps)))
        row = dict(K=len(centres), seed=seed, R=R)
        for order in ['sep']:
            v = to_qtt_vector(phi, order)
            r = chi_for_maxerr(v, 1e-2, iters=14)
            row[f'{order}_maxrank'] = int(max(r[0])); row[f'{order}_params'] = int(r[1])
        out.append(row); print(row, flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'qcb_3d', 'spray_chi.json'), 'w'), indent=1)
