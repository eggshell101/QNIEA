"""Figure: reduced readout circuit, fault-tolerant run time, breakup statistics."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); D = os.path.join(HERE, '..', '..', 'data')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import figstyle as fs
from figstyle import NAVY, ORANGE, TEAL, CRIMSON, GREY, INK
fs.setup(); fig, ax = plt.subplots(1, 3, figsize=(fs.COL2, 2.45))
E = json.load(open(f'{D}/qcb_ft/ft_estimate.json'))
a = ax[0]; r = json.load(open(f'{D}/qcb_ft/reduced_noise.json')); ps = sorted({x['p2'] for x in r})
for t, mk, c in [(5., '^', TEAL), (10., 'o', NAVY), (20., 's', ORANGE)]:
    q = [x for x in r if x['t'] == t]
    a.loglog(ps, [100*x['raw'] for x in q], mk+'--', color=c, mfc='white', ms=3.6, lw=.9)
    a.loglog(ps, [100*abs(x['zne']) for x in q], mk+'-', color=c, ms=3.6, lw=1, label=rf'$t={t:g}$')
a.set_xlabel(r'two-qubit error rate $p_2$'); a.set_ylabel(r'error in growth factor $g$ (%)'); a.set_ylim(3e-4, 200)
a.text(1.1e-4, 9, 'raw', fontsize=6.5); a.text(1.1e-4, 0.05, 'extrapolated', fontsize=6.5); a.legend(fontsize=6, loc='lower right'); fs.panel(a, 'a', x=-0.27)
a = ax[1]; dl = np.array([1e-2, 1e-3, 1e-4])
for mod, c, mk in [('1e-3', NAVY, 'o'), ('1e-4', TEAL, '^')]:
    a.loglog(100*dl, [E['linear'][f'{x:g}'][mod]['total_runtime_s'] for x in dl], mk+'-', color=c, ms=3.8, lw=1, label=rf'quantum, $10^{{-{mod[-1]}}}$')
a.axhline(E['linear']['classical_s_per_g_with_G'], color=CRIMSON, lw=1, label='classical (exact)')
a.set_xlabel(r'relative error in $g$ (%)'); a.set_ylabel('time per growth factor (s)'); a.set_ylim(1e-6, 1e5); a.legend(fontsize=6, loc='center right'); fs.panel(a, 'b', x=-0.29)
a = ax[2]; s = E['statistics']; e = np.logspace(-10, -2, 50)
a.loglog(e, 9*s['1e-3']['sec_per_call']/e, color=NAVY, label='quantum')
for nc, ls in [(1, '-'), (1000, '--')]: a.loglog(e, .25/e**2/(s['mc_samples_per_s_core']*nc), color=ORANGE, ls=ls, label=f'Monte Carlo, {nc} core'+('s' if nc > 1 else ''))
q = max(x['seconds'] for x in s['check']); a.loglog([1e-10, 1e-2], [q, q], color=CRIMSON, label='classical integral')
a.axhline(3.156e7, color=GREY, lw=.7, ls=':'); a.text(3e-4, 6e7, '1 year', fontsize=6.5, color=GREY)
a.set_xlabel(r'error in $\Pr[t_{\rm lin}<T]$'); a.set_ylabel('time (s)'); a.set_ylim(1e-4, 1e14); a.legend(fontsize=5.8, loc='upper right'); a.set_xticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2]); fs.panel(a, 'c', x=-0.29)
fig.tight_layout(w_pad=0.8)
for x in ('pdf', 'png'): fig.savefig(os.path.join(HERE, '..', '..', 'figures', f'fig9_fault_tolerant.{x}'), dpi=300)
