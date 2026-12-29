"""Graphical abstract (not a manuscript figure). Uses the real 3-D breakup fields and the real circuit data.
Usage: python graphical_abstract.py <path to single_256.npz>"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patches
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes
from figstyle import NAVY, ORANGE, TEAL, CRIMSON, GREY, INK, LIQUID, setup
setup()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lc = json.load(open(os.path.join(ROOT, 'data', 'qcb_1d', 'linear_circuit.json')))

def render(ax, phi, L, n, step=2, elev=8, azim=-60):
    sp = [L[j]/n[j] for j in range(3)]
    v, f, _, _ = marching_cubes(phi, 0.0, spacing=sp, step_size=step)
    tri = v[f]
    fn = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    light = np.array([0.5, -0.6, 0.6]); light /= np.linalg.norm(light)
    sh = 0.25 + 0.75*np.abs(fn @ light)
    base = np.array(matplotlib.colors.to_rgb('#0E2747')); hi = np.array(matplotlib.colors.to_rgb('#9CC3E6'))
    m = Poly3DCollection(tri, linewidths=0)
    m.set_facecolor(np.clip(base*(1-sh[:, None]) + hi*sh[:, None], 0, 1))
    ax.add_collection3d(m)
    ax.set_xlim(0, L[0]); ax.set_ylim(0, L[1]); ax.set_zlim(0, L[2])
    ax.set_box_aspect((L[0], L[1], L[2]*0.6), zoom=1.25); ax.view_init(elev=elev, azim=azim); ax.set_axis_off()

fig = plt.figure(figsize=(8.0, 3.2), facecolor='white')
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 8); bg.set_ylim(0, 3.2); bg.axis('off')
bg.text(0.18, 2.98, 'A quantum algorithm for capillary breakup and its end-to-end cost', fontsize=12.5, color=INK, va='center')
bg.plot([0.18, 7.82], [2.78, 2.78], color=GREY, lw=0.5)

# --- left: real 3-D breakup -----------------------------------------------------
d = np.load(sys.argv[1]); S = d['snaps']; L = d['L']; n = d['n']; hist = d['hist']
i_b = int(np.argmax(hist[:, 1] <= 1e-6))
import io
from PIL import Image
frames = []
for i in [0, i_b - 6, i_b - 2, i_b + 3]:
    f3 = plt.figure(figsize=(3.0, 7.0)); a3 = f3.add_axes([0, 0, 1, 1], projection='3d')
    render(a3, S[i].astype(float), L, n)
    a3.set_box_aspect((L[0], L[1], L[2]*0.6), zoom=1.0)
    buf = io.BytesIO(); f3.savefig(buf, dpi=300, transparent=True); plt.close(f3); buf.seek(0)
    im = np.array(Image.open(buf)); alpha = im[..., 3] > 0
    rows = np.where(alpha.any(1))[0]; cols = np.where(alpha.any(0))[0]
    frames.append(im)
# common crop so all frames share one scale
al = np.any([fr[..., 3] > 0 for fr in frames], axis=0)
r = np.where(al.any(1))[0]; c = np.where(al.any(0))[0]
for k, fr in enumerate(frames):
    ax = fig.add_axes([0.03 + 0.07*k, 0.13, 0.065, 0.66])
    ax.imshow(fr[r[0]:r[-1]+1, c[0]:c[-1]+1]); ax.axis('off')
bg.text(1.25, 0.22, 'thread  $\\rightarrow$  neck  $\\rightarrow$  drops', ha='center', fontsize=8, color=GREY)
bg.text(1.25, 2.55, 'Navier-Stokes, $2^{20}$ grid points', ha='center', fontsize=8, color=GREY)

bg.annotate('', xy=(2.78, 1.5), xytext=(2.5, 1.5), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.9, mutation_scale=10))

# --- middle: register and circuit ------------------------------------------------
bg.text(4.1, 2.55, '$N=2^n$ points  $\\rightarrow$  $n$ qubits', ha='center', fontsize=9.5, color=NAVY)
ys = [2.12, 1.86, 1.60, 1.34]; ya = 0.98
for y in ys + [ya]:
    bg.plot([2.85, 5.35], [y, y], color=INK, lw=0.7, zorder=1)
bg.text(2.8, ya, '$a$', ha='right', va='center', fontsize=7.5)
def blk(x, w, lab, fc, ec):
    bg.add_patch(patches.Rectangle((x, ys[-1]-0.1), w, ys[0]-ys[-1]+0.2, fc=fc, ec=ec, lw=0.8, zorder=3))
    bg.text(x + w/2, (ys[0]+ys[-1])/2, lab, ha='center', va='center', fontsize=7.5, zorder=4)
blk(2.95, 0.38, '$|h\\rangle$', '#D7EFEC', TEAL)
blk(3.48, 0.42, 'QFT', '#DCE6F3', NAVY)
xm = 4.18
for y in ys:
    bg.add_patch(patches.Rectangle((xm-0.04, y-0.04), 0.08, 0.08, fc='white', ec=CRIMSON, lw=0.8, zorder=5))
bg.plot([xm, xm], [ys[0], ya+0.1], color=CRIMSON, lw=0.8, zorder=4)
bg.add_patch(patches.Rectangle((xm-0.17, ya-0.1), 0.34, 0.2, fc='#FBEFF1', ec=CRIMSON, lw=0.8, zorder=5))
bg.text(xm, ya, '$R_y$', ha='center', va='center', fontsize=6.5, zorder=6)
blk(4.47, 0.42, 'QFT$^\\dagger$', '#DCE6F3', NAVY)
for y in ys[:1] + [ya]:
    pass
bg.add_patch(patches.Rectangle((5.06, ya-0.1), 0.2, 0.2, fc='white', ec=INK, lw=0.7, zorder=5))
bg.add_patch(patches.Arc((5.16, ya-0.05), 0.13, 0.13, theta1=0, theta2=180, lw=0.6, color=INK, zorder=6))
bg.text(4.1, 0.62, 'one circuit gives the linear growth at any time', ha='center', fontsize=7.2, color=GREY)
# MPS chain
for k in range(6):
    x = 3.05 + 0.4*k
    bg.add_patch(patches.Circle((x, 0.3), 0.09, fc='#D7EFEC', ec=TEAL, lw=0.8, zorder=4))
    bg.plot([x, x], [0.21, 0.13], color=TEAL, lw=0.7)
    if k < 5: bg.plot([x+0.09, x+0.31], [0.3, 0.3], color=TEAL, lw=1.6, zorder=3)
bg.text(5.35, 0.3, 'nonlinear stage:\nbond dim. $\\chi$', ha='left', va='center', fontsize=7, color=TEAL)

bg.annotate('', xy=(6.18, 1.5), xytext=(5.9, 1.5), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.9, mutation_scale=10))

# --- right: real result ---------------------------------------------------------------
ax = fig.add_axes([0.80, 0.42, 0.18, 0.38])
c = lc['growth_curve']; t = np.array([r['t'] for r in c]); ge = np.array([r['growth_exact'] for r in c])
g = np.array([r['growth_q_8192'] for r in c])
ax.semilogy(t, ge, '-', color=INK, lw=1.0)
ax.errorbar(t, g.mean(1), yerr=g.std(1), fmt='o', ms=2.8, color=ORANGE, mfc='white', mew=0.8, elinewidth=0.7)
ax.set_xlabel('$t$', fontsize=7, labelpad=1); ax.set_ylabel('growth', fontsize=7, labelpad=1)
ax.tick_params(labelsize=6, length=2)
ax.set_title('circuit (dots) vs exact (line)', fontsize=6.8, color=GREY, pad=3)
for k, (txt, col) in enumerate([('breakup time to 2.3% over $Oh=0.01$-$1$', NAVY),
                                 ('1-D profiles: $\\chi\\leq8$', TEAL),
                                 ('3-D jets: $70\\leq\\chi\\leq179$', TEAL),
                                 ('every stage costed end to end:\nno speed-up over classical solvers', CRIMSON)]):
    bg.text(6.35, 0.95 - 0.21*k - (0.06 if k == 3 else 0), txt, fontsize=7.1, color=col, va='center')
fig.savefig(os.path.join(ROOT, 'graphical_abstract.png'), dpi=300)
fig.savefig(os.path.join(ROOT, 'graphical_abstract.pdf'))
print('saved')
