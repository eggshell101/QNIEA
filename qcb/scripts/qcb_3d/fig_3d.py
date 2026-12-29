"""Figures 7 and 8: 3-D breakup, bond dimension and cost comparison.
Usage: python fig_3d.py .. ../../data/qcb_3d 256  (needs the full fields written by modelh3d.py)"""
import os
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1]); D = sys.argv[2]; RES = sys.argv[3] if len(sys.argv) > 3 else '256'
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes
import figstyle as fs
from figstyle import NAVY, ORANGE, TEAL, CRIMSON, GREY, INK, LIQUID
sys.path.insert(0, D)
from cost_model import q_eval, c1_dense, c2_best, c2_naive
fs.setup()

# ---- Fig 20: renders -------------------------------------------------------
cases = [('single', 'one jet'), ('twin', 'two jets'), ('quad', 'four jets')]
fig = plt.figure(figsize=(fs.COL2, 4.6))
k = 0
for row, (c, lab) in enumerate(cases):
    d = np.load(f'{D}/{c}_{RES}.npz'); S = d['snaps']; L = d['L']; n = d['n']; hist = d['hist']
    tb_idx = np.argmax(hist[:, 1] <= 1e-6) if (hist[:, 1] <= 1e-6).any() else len(S)-1
    idx = [0, max(tb_idx - 4, 1), tb_idx, min(tb_idx + 4, len(S)-1)]
    for col, i in enumerate(idx):
        k += 1
        ax = fig.add_subplot(3, 4, k, projection='3d')
        phi = S[i].astype(float)
        sp = [L[j]/n[j] for j in range(3)]
        try:
            verts, faces, nrm, _ = marching_cubes(phi, 0.0, spacing=sp, step_size=2 if RES == '256' else 1)
            mesh = Poly3DCollection(verts[faces], linewidths=0)
            light = np.array([0.4, -0.5, 0.75]); light /= np.linalg.norm(light)
            fn = np.cross(verts[faces][:, 1]-verts[faces][:, 0], verts[faces][:, 2]-verts[faces][:, 0])
            fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
            sh = 0.35 + 0.65*np.abs(fn @ light)
            base = np.array(matplotlib.colors.to_rgb(NAVY)); hi = np.array(matplotlib.colors.to_rgb(LIQUID))
            mesh.set_facecolor(np.clip(base[None]*(1-sh[:, None]) + hi[None]*sh[:, None], 0, 1))
            ax.add_collection3d(mesh)
        except Exception as e:
            print('render fail', c, i, e)
        ax.set_xlim(0, L[0]); ax.set_ylim(0, L[1]); ax.set_zlim(0, L[2])
        ax.set_box_aspect((L[0], L[1], L[2]*0.55))
        ax.view_init(elev=12, azim=-60)
        ax.set_axis_off()
        ax.set_title(rf'$t={hist[min(i, len(hist)-1), 0]:.0f}$', fontsize=8, pad=-4)
        if col == 0:
            ax.text2D(-0.05, 0.5, lab, transform=ax.transAxes, rotation=90, va='center', fontsize=8.5)
fig.subplots_adjust(wspace=-0.35, hspace=0.02, left=0.02, right=0.98, top=0.97, bottom=0.01)
fs.save(fig, 'fig7_3d_breakup')

# ---- Fig 21: bond dimension and cost ------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(fs.COL2, 2.4))
a = ax[0]
for (c, lab), colr, mk in zip(cases, [NAVY, ORANGE, TEAL], ['o', 's', '^']):
    for res, ls, mfc in [('128', '--', 'white'), (RES, '-', None)]:
        try: r = json.load(open(f'{D}/{c}_{res}_chi.json'))
        except Exception: continue
        t = [x['t'] for x in r]; ch = [x['sep_0.01_maxrank'] for x in r]
        a.plot(t, ch, ls=ls, marker=mk, ms=3, color=colr, mfc=mfc or colr, lw=1.0,
               label=f'{lab}, {"$2^{17}$" if res=="128" else "$2^{20}$"} pts')
for (c, lab), colr, mk in zip(cases, [NAVY, ORANGE, TEAL], ['o', 's', '^']):
    try: r = json.load(open(f'{D}/{c}_{RES}_fixeps_chi.json'))
    except Exception: continue
    a.plot([x['t'] for x in r], [x['sep_0.01_maxrank'] for x in r], ls=':', marker='x', ms=3, color=colr, lw=1.0,
           label=f'{lab}, $2^{{20}}$ pts, fixed width')
a.set_xlabel(r'$t$'); a.set_ylabel(r'bond dimension $\chi$')
from matplotlib.lines import Line2D
h1 = [Line2D([], [], color=c_, lw=1.2) for c_ in [NAVY, ORANGE, TEAL]]
l1 = a.legend(h1, ['one jet', 'two jets', 'four jets'], fontsize=5.6, loc='upper left')
a.add_artist(l1)
h2 = [Line2D([], [], color=GREY, ls='--', marker='o', mfc='white', ms=3), Line2D([], [], color=GREY, ls='-', marker='o', ms=3),
      Line2D([], [], color=GREY, ls=':', marker='x', ms=3)]
a.legend(h2, [r'$2^{17}$ pts', r'$2^{20}$ pts', r'$2^{20}$, fixed width'], fontsize=5.6, loc='upper right')
a.set_ylim(0, 260)
fs.panel(a, 'a', x=-0.25)
a = ax[1]
sp = json.load(open(f'{D}/spray_chi.json'))
K = np.array([s['K'] for s in sp]); ch = np.array([s['sep_maxrank'] for s in sp]); pr = np.array([s['sep_params'] for s in sp])
a.loglog(K, ch, 'o-', color=NAVY, mfc='white', ms=3.5, label=r'$\chi$ needed')
pf = np.polyfit(np.log(K), np.log(ch), 1)
a.loglog(K, np.exp(pf[1])*K**pf[0], ':', color=GREY, lw=0.9, label=rf'$\propto K^{{{pf[0]:.2f}}}$')
print('spray slope', pf[0])
a.axhline(512, color=CRIMSON, lw=0.8, ls='--'); a.text(1.1, 600, r'largest possible $\chi$', fontsize=6, color=CRIMSON)
a2 = a.twinx(); a2.loglog(K, pr / 64**3, 's--', color=ORANGE, ms=3, mfc='white', lw=0.9)
a2.axhline(1, color=ORANGE, lw=0.6, ls=':'); a2.set_ylabel('MPS size / grid size', color=ORANGE)
a2.tick_params(axis='y', colors=ORANGE)
a.set_xlabel('number of drops $K$'); a.set_ylabel(r'bond dimension $\chi$')
a.set_ylim(10, 1500); a.legend(fontsize=6, loc='lower right')
fs.panel(a, 'b', x=-0.25)
a2.set_ylim(1e-2, 3)
a = ax[2]
chis = np.arange(4, 1025).astype(float)
nb = 20
a.loglog(chis, [c1_dense(2**nb)]*len(chis), '-', color=INK, lw=1.0, label=r'dense spectral, $2^{20}$ pts')
a.loglog(chis, c2_best(nb, chis), '--', color=TEAL, lw=1.0, label=r'classical MPS, $O(n\chi^3)$')
a.loglog(chis, c2_naive(nb, chis), ':', color=TEAL, lw=1.0, label=r'classical MPS, $O(n\chi^6)$')
qa = np.array([q_eval(nb, c) for c in chis])
a.loglog(chis, qa*1e3, '-', color=NAVY, lw=1.2, label=r'quantum, amplitude est.')
a.loglog(chis, qa*1e6, '-.', color=ORANGE, lw=1.0, label=r'quantum, sampling')
for c, colr in zip(['single', 'twin', 'quad'], [NAVY, ORANGE, TEAL]):
    try:
        r = json.load(open(f'{D}/{c}_{RES}_chi.json')); m = max(x['sep_0.01_maxrank'] for x in r)
        a.axvline(m, color=colr, lw=0.7, alpha=0.8, ls=(0, (2, 2)))
        a.text(m*1.04, 2e6, c, rotation=90, fontsize=5.5, color=colr, va='bottom')
    except Exception: pass
a.set_ylim(1e6, 1e16); a.set_xlim(4, 1024)
a.set_xlabel(r'bond dimension $\chi$'); a.set_ylabel('operations per time step')
a.legend(fontsize=5.4, loc='upper left')
fs.panel(a, 'c', x=-0.25)
fig.tight_layout(w_pad=0.6)
fs.save(fig, 'fig8_3d_bond_dimension_cost')
