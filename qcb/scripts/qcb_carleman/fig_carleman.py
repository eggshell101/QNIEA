"""Figure for the Carleman tests. Run from this folder: python fig_carleman.py"""
import os, sys, json, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
D = os.path.join(HERE, '..', '..', 'data', 'qcb_carleman')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import figstyle as fs
from figstyle import NAVY, ORANGE, TEAL, CRIMSON, GREY, INK
fs.setup()

def crossing(t, n, h):
    t, n = np.array(t), np.array(n); i = np.where(n <= h)[0]
    if not len(i): return np.nan
    i = i[0]; return t[i-1] + (t[i]-t[i-1])*(n[i-1]-h)/(n[i-1]-n[i])

fig, ax = plt.subplots(1, 3, figsize=(fs.COL2, 2.45))
a = ax[0]; r = json.load(open(f'{D}/carl_M8_a0.05.json')); t = np.array(r['t'])
a.plot(t[:len(r['ref_neck'])], r['ref_neck'], color='k', lw=1.4, label='nonlinear')
for K, c, ls in [(1, GREY, '--'), (2, TEAL, '-.'), (3, ORANGE, '--'), (4, NAVY, '-')]:
    a.plot(t, r[f'carl{K}_neck'], color=c, ls=ls, lw=1.0, label=rf'$J={K}$')
a.set_xlim(4, 12); a.set_ylim(0, 1); a.set_xlabel(r'$t$'); a.set_ylabel(r'neck radius $h_{\min}$')
a.legend(fontsize=6, loc='lower left'); fs.panel(a, 'a', x=-0.24)

a = ax[1]
for K, c, mk in [(1, GREY, 'o'), (2, TEAL, '^'), (3, ORANGE, 's')]:
    for M, fc, ls in [(4, c, '-'), (8, 'white', ':')]:
        rr = sorted([json.load(open(f)) for f in glob.glob(f'{D}/conv/M{M}_K{K}_c*.json')], key=lambda x: x['restarts'])
        a.loglog([x['restarts'] for x in rr], [100*abs(x['tb_carleman']/x['tb_gal']-1) for x in rr], marker=mk, color=c,
                 mfc=fc, ls=ls, ms=3.6, lw=1.0, label=rf'$J={K}$' if M == 4 else None)
a.set_xticks([20, 40, 80]); a.set_xticklabels(['20', '40', '80']); a.minorticks_off()
a.set_xlabel('restarts to pinch-off'); a.set_ylabel(r'error in $t_b$ (%)')
a.legend(fontsize=6, loc='lower left'); fs.panel(a, 'b', x=-0.30)

a = ax[2]; g = json.load(open(f'{D}/carleman_gate.json')); S = [10**4, 10**5, 10**6, 10**7]; stats = {}
for h, c, mk in [(0.2, TEAL, '^'), (0.1, NAVY, 'o'), (0.02, CRIMSON, 'D')]:
    e0 = crossing(g['exact']['t'], g['exact']['neck'], h); y = []
    for s in S:
        v = np.array([crossing(x['t'], x['neck'], h) if 't' in x else np.nan for x in g[f'S{s}']])
        e = 100*(v/e0-1); y.append(np.sqrt(np.nanmean(e**2)))
        stats[f'h{h}_S{s}'] = dict(reached=int(np.isfinite(e).sum()), of=len(e), rms_pct=float(y[-1]), median_abs_pct=float(np.nanmedian(abs(e))), max_pct=float(np.nanmax(abs(e))))
    a.loglog(S, y, marker=mk, color=c, ms=3.6, lw=1.0, label=rf'$h_{{\min}}={h:g}$')
x = np.array([1e5, 1e7]); a.loglog(x, 0.12*(x/1e5)**-0.5, ':', color=GREY, lw=0.9); a.text(1.6e5, 0.022, r'$\propto S^{-1/2}$', fontsize=6.5, color=GREY)
a.set_xlabel(r'shots per setting, $S$'); a.set_ylabel(r'rms error in time to $h_{\min}$ (%)'); a.set_ylim(8e-3, 60)
a.legend(fontsize=6, loc='upper right'); fs.panel(a, 'c', x=-0.27)
fig.tight_layout(w_pad=0.8)
for e in ('pdf', 'png'): fig.savefig(os.path.join(HERE, '..', '..', 'figures', f'fig6_carleman.{e}'), dpi=300)
json.dump(stats, open(f'{D}/gate_stats.json', 'w'), indent=1)
for k, v in stats.items(): print(k, v)
