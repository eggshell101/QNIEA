"""Figures 2 and 4: linear-stage circuit and compressed breakup.
Usage: python fig_qcb.py .. ../../data/qcb_1d"""
import os, sys, json, glob, numpy as np
sys.path.insert(0, sys.argv[1])           # paper scripts dir (figstyle)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import figstyle as fs
from figstyle import NAVY, ORANGE, TEAL, CRIMSON, GREY, INK
D = sys.argv[2]                            # qcb data dir
fs.setup()

# ---------------- Fig 18: gate-level linear propagator ---------------------
lc = json.load(open(f'{D}/linear_circuit.json'))
bt = json.load(open(f'{D}/breakup_time.json'))
fig, ax = plt.subplots(1, 3, figsize=(fs.COL2, 2.35))
c = lc['growth_curve']
t = np.array([r['t'] for r in c]); ge = np.array([r['growth_exact'] for r in c])
tt = np.linspace(0, 26, 300)
a = ax[0]
a.semilogy(t, ge, '-', color=INK, lw=1.0, label='exact (FFT)')
for shots, col, mk, off in [(1024, ORANGE, 's', -0.25), (8192, NAVY, 'o', 0.25)]:
    g = np.array([r[f'growth_q_{shots}'] for r in c])
    a.errorbar(t + off, g.mean(1), yerr=g.std(1), fmt=mk, ms=3.2, color=col, mfc='white', mew=0.9,
               elinewidth=0.8, capsize=1.5, label=f'circuit, {shots} shots')
a.set_xlabel(r'$t$ (capillary units)'); a.set_ylabel(r'$\|\eta(t)\|/\|\eta_0\|$')
a.legend(loc='upper left', fontsize=7)
fs.panel(a, 'a', x=-0.27)
a = ax[1]
gc = lc['gate_counts']; n = np.array([g['n'] for g in gc])
for key, col, mk, lab in [('stateprep_cx', TEAL, '^', 'state preparation'), ('qft_cx', ORANGE, 's', 'QFT'),
                          ('ucry_cx', CRIMSON, 'D', r'growth multiplexor $G_k(t)$'), ('total_cx', NAVY, 'o', 'whole circuit')]:
    a.semilogy(n, [g[key] for g in gc], marker=mk, color=col, ms=3.5, mfc='white', mew=0.9, label=lab)
a.semilogy(n, 2.0**n, ':', color=GREY, lw=0.9, label=r'$N=2^n$')
a.semilogy(n, 0.5*n**2+n, '--', color=GREY, lw=0.9, label=r'$\sim n^2$')
a.set_xlabel(r'qubits $n$ (grid $N=2^n$)'); a.set_ylabel('CNOT count')
a.legend(fontsize=6.0, loc='upper left', ncol=1, bbox_to_anchor=(0.0, 1.0))
a.set_ylim(10, 2e4)
fs.panel(a, 'b', x=-0.27)
a = ax[2]
ae = json.load(open(os.path.join(D, '..', 'qcb_ext', 'ae.json')))
for (n_, t_), colr, mk in [((8, 10.0), NAVY, 'o'), ((8, 20.0), ORANGE, 's')]:
    rr = [r for r in ae['mlae'] if r['n'] == n_ and r['t'] == t_ and r['shots'] == 100]
    M = np.array([r['calls'] for r in rr])
    a.loglog(M, [r['rms_abs_err_a_mlae'] for r in rr], marker=mk, color=colr, ms=3.4, lw=1.1,
             label=rf'amplitude est., $t={t_:.0f}$')
    a.loglog(M, [r['rms_abs_err_a_sampling'] for r in rr], marker=mk, color=colr, ms=3.4, mfc='white',
             ls='--', lw=0.9, label=rf'plain sampling, $t={t_:.0f}$')
Mg = np.logspace(2, 5.1, 20)
a.loglog(Mg, 4.0/Mg, ':', color=GREY, lw=0.9); a.text(2.5e2, 1.4e-3, r'$\propto M^{-1}$', fontsize=7, color=GREY)
a.loglog(Mg, 0.25/np.sqrt(Mg), ':', color=GREY, lw=0.9); a.text(1.5e4, 3.2e-3, r'$\propto M^{-1/2}$', fontsize=7, color=GREY)
a.set_xlabel(r'calls to the circuit, $M$'); a.set_ylabel(r'rms error in $p$')
a.legend(fontsize=5.6, loc='lower left')
fs.panel(a, 'c', x=-0.27)
fig.tight_layout(w_pad=1.0)
fs.save(fig, 'fig2_linear_circuit')

# ---------------- Fig 19: compression and compressed dynamics --------------
cp = json.load(open(f'{D}/compression_N1024.json'))
fig, ax = plt.subplots(1, 3, figsize=(fs.COL2, 2.35))
a = ax[0]
sj = cp['slender_jet']
hm = np.array([s['hmin'] for s in sj])
def col(key, eps, src=sj):
    return np.array([[r[key] for r in s['rows'] if r['eps'] == eps][0] for s in src])
eps = 1e-4
for key, colr, mk, lab in [('uniform', GREY, 'v', 'uniform grid'), ('adaptive', TEAL, '^', 'adaptive grid'),
                           ('fourier', ORANGE, 's', 'Fourier modes'), ('qtt', NAVY, 'o', r'quantum MPS ($n=10$)')]:
    a.loglog(hm, col(key, eps), marker=mk, color=colr, ms=3.5, mfc='white', mew=0.9, label=lab)
a.invert_xaxis()
a.set_xlabel(r'neck radius $h_{\min}$'); a.set_ylabel(r'stored values, $\|e\|_\infty\leq10^{-4}$')
a.set_ylim(3, 1e4)
a.legend(fontsize=6.0, loc='upper left', ncol=2, columnspacing=0.8)
fs.panel(a, 'a', x=-0.27)
a = ax[1]
for e, colr, mk in [(1e-2, TEAL, '^'), (1e-3, ORANGE, 's'), (1e-4, NAVY, 'o')]:
    a.semilogx(hm, col('qtt_maxrank', e), marker=mk, color=colr, ms=3.5, mfc='white', mew=0.9,
               label=rf'slender jet, $\varepsilon=10^{{{int(np.log10(e))}}}$')
bas = cp['basilisk']; hb = np.array([b['hmin'] for b in bas])
a.semilogx(hb / 0.5, col('qtt_maxrank', 1e-4, bas), marker='*', ls='--', color=CRIMSON, ms=5, lw=0.9,
           label=r'Basilisk, $\varepsilon=10^{-4}$')
a.invert_xaxis(); a.set_ylim(0, 10)
a.set_xlabel(r'neck radius $h_{\min}/R_0$'); a.set_ylabel(r'bond dimension $\chi$ needed')
a.legend(fontsize=6.2, loc='upper left')
fs.panel(a, 'b', x=-0.22)
a = ax[2]
ref = np.load(f'{D}/ref_N1024.npz')
a.semilogy(ref['hist'][:, 0], ref['hist'][:, 1], '-', color=INK, lw=1.6, label='full grid, $N=1024$')
for chi, colr, ls in [(2, GREY, ':'), (3, CRIMSON, '-.'), (4, ORANGE, '--'), (6, TEAL, '-'), (8, NAVY, (0, (1, 1)))]:
    f = f'{D}/qtt_N1024_chi{chi}.npz'
    try: q = np.load(f)
    except Exception:
        q = np.load(f'{D}/qtt_N512_chi{chi}.npz')
    a.semilogy(q['hist'][:, 0], q['hist'][:, 1], ls=ls, color=colr, lw=1.1, label=rf'MPS $\chi={chi}$')
a.set_xlim(6, 12); a.set_ylim(0.015, 1.3)
a.set_xlabel(r'$t$'); a.set_ylabel(r'$h_{\min}(t)$')
a.legend(fontsize=6.3, loc='lower left')
fs.panel(a, 'c', x=-0.22)
fig.tight_layout(w_pad=1.0)
fs.save(fig, 'fig4_compressed_breakup')
