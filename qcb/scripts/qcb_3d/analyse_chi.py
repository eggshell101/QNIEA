"""Smallest MPS bond dimension that meets a maximum error, for each stored snapshot.
Usage: python analyse_chi.py <fields.npz> <stride> <orders> <errors>, e.g. single_256.npz 2 sep 0.1,0.01"""
import os
import sys, json, numpy as np, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tt3d import to_qtt_vector, chi_for_maxerr
f = sys.argv[1]; stride = int(sys.argv[2]); ORDERS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['morton','sep']; EPSS = [float(e) for e in sys.argv[4].split(',')] if len(sys.argv) > 4 else [1e-1, 1e-2]
d = np.load(f); snaps = d['snaps']; hist = d['hist']
out = []
for i in range(0, len(snaps), stride):
    phi = snaps[i].astype(float)
    row = dict(t=float(hist[min(i, len(hist)-1), 0]), neck=float(hist[min(i, len(hist)-1), 1]), N=int(phi.size))
    for order in ORDERS:
        v = to_qtt_vector(phi, order)
        for eps in EPSS:
            r = chi_for_maxerr(v, eps, iters=14)
            row[f'{order}_{eps}_maxrank'] = int(max(r[0])); row[f'{order}_{eps}_params'] = int(r[1])
            row[f'{order}_{eps}_ranks'] = [int(x) for x in r[0]]
    out.append(row); print({k: v for k, v in row.items() if 'ranks' not in k}, flush=True)
json.dump(out, open(f.replace('.npz', '_chi.json'), 'w'), indent=1)
