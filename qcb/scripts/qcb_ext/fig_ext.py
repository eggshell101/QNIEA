"""Figures for the stress tests: noise, breakup-time readout across Oh,
gate-level variational step. Run from this folder: python fig_ext.py"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
D = os.path.join(HERE, '..', '..', 'data', 'qcb_ext')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import figstyle as fs
from figstyle import NAVY, ORANGE, TEAL, CRIMSON, GREY, INK, SEQ
fs.setup()

# ---- noise and breakup-time readout ---------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(fs.COL2, 2.35))
nz = json.load(open(f'{D}/noise.json'))
a = ax[0]
for (n_, t_), colr, mk in [((5, 10.0), TEAL, '^'), ((6, 10.0), ORANGE, 's'), ((7, 10.0), CRIMSON, 'D'), ((8, 10.0), NAVY, 'o')]:
    rr = [r for r in nz if r['n'] == n_ and r['t'] == t_]
    x = np.array([r['p2']*r['cx'] for r in rr])
    a.loglog(x, [abs(r['bias_g_raw']) for r in rr], marker=mk, color=colr, ms=3.3, mfc='white', ls='--', lw=0.8)
    a.loglog(x, [max(abs(r['bias_g_zne_exp']), 1e-6) for r in rr], marker=mk, color=colr, ms=3.3, lw=1.1,
             label=rf'$n={n_}$ ({rr[0]["cx"]} CNOTs)')
a.axhline(0.01, color=GREY, lw=0.7, ls=':')
a.text(2.5, 0.013, '1%', fontsize=6.5, color=GREY)
a.text(0.012, 0.6, 'raw (dashed)', fontsize=6.5, color=INK)
a.text(0.012, 2.4e-3, 'zero-noise\nextrapolated', fontsize=6.5, color=INK)
a.set_xlabel(r'$p_2\times$ CNOT count'); a.set_ylabel(r'error in growth factor $g$')
a.set_ylim(1e-5, 8); a.legend(fontsize=5.6, loc='lower right')
fs.panel(a, 'a', x=-0.27)

R = json.load(open(f'{D}/calib_runs.json')); fit = json.load(open(f'{D}/calib_fit.json'))
shift = fit['shift']['param_all']; ratio = fit['ratio']['param_all']
Ohs = sorted(set(r['Oh'] for r in R)); cols = [SEQ(0.25 + 0.75*i/(len(Ohs)-1)) for i in range(len(Ohs))]
mks = {0.003: 'o', 0.01: 's', 0.03: '^'}
a = ax[1]
lo, hi = 8, 68
a.plot([lo, hi], [lo, hi], '-', color=GREY, lw=0.8)
for Oh, c in zip(Ohs, cols):
    for e, mk in mks.items():
        rr = [r for r in R if r['Oh'] == Oh and r['eps'] == e]
        a.plot([r['t_nl'] for r in rr], [r['t_lin'] - shift for r in rr], mk, color=c, ms=3.2, mew=0.5,
               mec='white', label=rf'$Oh={Oh:g}$' if e == 0.01 else None)
a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(lo, hi); a.set_ylim(lo, hi)
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
for axis in (a.xaxis, a.yaxis):
    axis.set_major_locator(FixedLocator([10, 20, 40, 60])); axis.set_major_formatter(FixedFormatter(['10', '20', '40', '60'])); axis.set_minor_locator(NullLocator())
a.set_xlabel(r'$t_b$, nonlinear slender jet'); a.set_ylabel(r'$t_b$ from circuit, $t_{\rm lin}-\Delta$')
a.legend(fontsize=5.8, loc='upper left')
fs.panel(a, 'b', x=-0.27)

a = ax[2]
x = np.arange(len(Ohs))
for model, colr, mk, lab, off in [('raw', GREY, 'v', 'no correction', -0.2), ('ratio', ORANGE, 's', r'factor $c$', 0.0),
                                  ('shift', NAVY, 'o', r'shift $\Delta$', 0.2)]:
    if model == 'raw':
        e = [np.sqrt(np.mean([(r['t_lin']/r['t_nl']-1)**2 for r in R if r['Oh'] == Oh])) for Oh in Ohs]
    else:
        e = [fit[model]['by_Oh_rms'][str(Oh)] for Oh in Ohs]
    a.semilogy(x + off, np.array(e)*100, mk, color=colr, ms=4, label=lab)
a.set_xticks(x); a.set_xticklabels([f'{o:g}' for o in Ohs])
a.set_xlabel(r'$Oh$'); a.set_ylabel(r'rms error in $t_b$ (%)')
a.set_ylim(0.4, 30); a.legend(fontsize=6.2, loc='upper left')
fs.panel(a, 'c', x=-0.24)
fig.tight_layout(w_pad=0.8)
fs.save(fig, 'fig3_noise_breakup_time')

# ---- gate-level variational step ------------------------------------------
files = {b: f'{D}/var_steps_b{b}.json' for b in (1, 2, 3)}
V = {b: json.load(open(f)) for b, f in files.items() if os.path.exists(f)}
if 2 in V:
    fig, ax = plt.subplots(1, 3, figsize=(fs.COL2, 2.35))
    v = V[2]; a = ax[0]
    for run, colr, mk in zip(v['runs'], [INK, NAVY, ORANGE, CRIMSON], ['', 'o', 's', '^']):
        S = run['shots_per_circuit']; st = run['steps']
        a.semilogy([s['t'] for s in st], [s['infid_sweeps'][-1] for s in st], marker=mk or None, color=colr, ms=3,
                   lw=1.0, mfc='white', label='exact cost' if S == 0 else rf'$S=10^{{{int(np.log10(S))}}}$ shots')
    st = v['runs'][0]['steps']
    a.semilogy([s['t'] for s in st], [max(s['infid_ttsvd'], 1e-16) for s in st], ':', color=TEAL, lw=1.1, label=r'best $\chi=4$ state')
    a.set_xlabel(r'$t$'); a.set_ylabel(r'infidelity per step, $1-F$'); a.set_ylim(1e-15, 1)
    a.legend(fontsize=5.6, loc='lower right', ncol=1)
    fs.panel(a, 'a', x=-0.27)
    a = ax[1]
    st = v['runs'][0]['steps']
    a.plot([s['t'] for s in st], [s['hmin_ref'] for s in st], '-', color=INK, lw=1.6, label='reference')
    for run, colr, mk in zip(v['runs'], [TEAL, NAVY, ORANGE, CRIMSON], ['x', 'o', 's', '^']):
        S = run['shots_per_circuit']; st = run['steps']
        a.plot([s['t'] for s in st], [s['hmin_var'] for s in st], mk, color=colr, ms=3, mfc='white', mew=0.8,
               label='exact cost' if S == 0 else rf'$S=10^{{{int(np.log10(S))}}}$')
    a.set_xlabel(r'$t$'); a.set_ylabel(r'neck radius $h_{\min}$'); a.set_ylim(-0.2, 1.05)
    a.legend(fontsize=5.6, loc='lower left')
    fs.panel(a, 'b', x=-0.27)
    a = ax[2]
    for b, colr, mk in [(1, TEAL, '^'), (2, NAVY, 'o'), (3, ORANGE, 's')]:
        if b not in V: continue
        P = V[b]['params']; Ss, med = [], []
        for run in V[b]['runs']:
            S = run['shots_per_circuit']
            if S == 0: continue
            Ss.append(S); med.append(np.median([s['infid_sweeps'][-1] for s in run['steps']]))
        a.loglog(Ss, med, marker=mk, color=colr, ms=3.6, lw=1.1, label=rf'$\chi={2**b}$, {P} parameters')
    Sg = np.logspace(3, 5, 10)
    a.set_xlabel(r'shots per circuit, $S$'); a.set_ylabel(r'median infidelity per step')
    a.legend(fontsize=5.8, loc='upper right')
    fs.panel(a, 'c', x=-0.27)
    fig.tight_layout(w_pad=0.8)
    fs.save(fig, 'fig5_variational_step')
