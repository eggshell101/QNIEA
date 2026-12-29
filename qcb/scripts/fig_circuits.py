"""Figure 1: the QCB circuits, drawn with matplotlib.
(a) linear-stage circuit W(t); (b) matrix-product-state loader for the nonlinear stage."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patches
from figstyle import COL2, CRIMSON, GREY, INK, NAVY, ORANGE, TEAL, setup, save
setup()
ENC_FC, VAR_FC, MUX_FC, RO_FC = "#D7EFEC", "#DCE6F3", "#F6DDE1", "#FBE6D4"


def gate(ax, x, y, w, h, text, fc, ec=INK, fs=8, rot=0):
    ax.add_patch(patches.FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                        fc=fc, ec=ec, lw=0.8, zorder=4))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=5, rotation=rot)


def meter(ax, x, y):
    ax.add_patch(patches.FancyBboxPatch((x - 0.3, y - 0.25), 0.6, 0.5, boxstyle="round,pad=0.01,rounding_size=0.05",
                                        fc="white", ec=INK, lw=0.8, zorder=4))
    ax.add_patch(patches.Arc((x, y - 0.12), 0.4, 0.4, theta1=0, theta2=180, lw=0.8, color=INK, zorder=5))
    ax.annotate("", xy=(x + 0.15, y + 0.15), xytext=(x, y - 0.12),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=5), zorder=6)


def frame(ax, x0, x1, y0, y1, col, label, ly):
    ax.add_patch(patches.FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                        fc="none", ec=col, lw=0.9, ls="--", zorder=2))
    ax.text((x0 + x1)/2, ly, label, ha="center", fontsize=8.3, color=col)


fig = plt.figure(figsize=(COL2, 4.1))
# ---------------- (a) linear stage ------------------------------------------
ax = fig.add_axes([0.0, 0.43, 1.0, 0.57])
ys = [2.4, 1.8, 0.9, 0.3]           # q_{n-1}, q_{n-2}, ..., q_0
ya = -0.75                           # ancilla
xe = 10.75
labels = [r"$q_{n-1}$", r"$q_{n-2}$", r"$q_{1}$", r"$q_{0}$"]
for y, l in zip(ys, labels):
    ax.plot([0.7, xe], [y, y], color=INK, lw=0.9, zorder=1)
    ax.text(0.55, y, l, ha="right", va="center", fontsize=8.5)
ax.text(0.35, 1.38, r"$\vdots$", ha="center", va="center", fontsize=10)
ax.plot([0.7, xe], [ya, ya], color=INK, lw=0.9, zorder=1)
ax.text(0.55, ya, r"$|0\rangle_{a}$", ha="right", va="center", fontsize=8.5)
ax.text(-0.35, 1.35, r"$|0\rangle^{\otimes n}$", ha="right", va="center", fontsize=9)
ax.plot([-0.25, -0.15, -0.15, -0.25], [2.55, 2.55, 0.15, 0.15], color=INK, lw=0.7)
# state preparation
gate(ax, 1.7, 1.35, 1.25, 2.5, r"$U_{\eta_0}$", ENC_FC, fs=9)
frame(ax, 0.88, 2.52, -0.05, 2.75, TEAL, r"load $|\eta_0\rangle$", 2.95)
# QFT
gate(ax, 3.75, 1.35, 1.25, 2.5, "QFT", VAR_FC, fs=8.5)
frame(ax, 2.93, 4.57, -0.05, 2.75, NAVY, "to $k$-space", 2.95)
# multiplexed rotation: register controls drawn as open squares, target R_y on ancilla
xm = 6.15
for y in ys:
    ax.add_patch(patches.Rectangle((xm - 0.11, y - 0.11), 0.22, 0.22, fc="white", ec=CRIMSON, lw=1.0, zorder=5))
ax.plot([xm, xm], [ys[-1], ya + 0.26], color=CRIMSON, lw=1.0, zorder=3)
ax.plot([xm, xm], [ys[0], ys[-1]], color=CRIMSON, lw=1.0, zorder=3)
gate(ax, xm, ya, 1.25, 0.52, r"$R_y(\theta_k)$", "#FBEFF1", ec=CRIMSON, fs=7.8)
frame(ax, 5.25, 7.05, -1.2, 2.75, CRIMSON, r"growth $G_k(t)$", 2.95)
ax.text(xm - 0.25, 0.6, r"$|k\rangle$", ha="right", va="center", fontsize=8, color=CRIMSON)
# inverse QFT
gate(ax, 8.55, 1.35, 1.25, 2.5, r"QFT$^{\dagger}$", VAR_FC, fs=8.5)
frame(ax, 7.73, 9.37, -0.05, 2.75, NAVY, r"back to $z$", 2.95)
# measurement
meter(ax, 10.25, ya)
for y in ys:
    meter(ax, 10.25, y)
ax.text(10.25, 2.95, "measure", ha="center", fontsize=8.3)
# readout box
ax.annotate("", xy=(11.45, 0.85), xytext=(10.7, 0.85), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK, mutation_scale=8))
ax.add_patch(patches.FancyBboxPatch((11.5, -0.45), 4.3, 2.6, boxstyle="round,pad=0.03,rounding_size=0.12",
                                    fc=RO_FC, ec=ORANGE, lw=0.9, zorder=3))
ax.text(13.65, 1.83, "classical post-processing", ha="center", fontsize=8, color="#8A4A12")
ax.text(13.65, 1.28, r"$p(t)=\Pr[a=0]$", ha="center", fontsize=8.3)
ax.text(13.65, 0.75, r"$\|\eta(t)\|/\|\eta_0\|=G_{\max}\sqrt{p}$", ha="center", fontsize=8.3)
ax.text(13.65, 0.2, r"$t_b$: bisection on $t$", ha="center", fontsize=8.0)
ax.text(13.65, -0.22, r"(omit QFT$^\dagger$ to sample $k$)", ha="center", fontsize=7.0, color=GREY)
ax.text(7.5, -1.75, r"$\cos(\theta_k/2)=G_k(t)/G_{\max}(t)$, one rotation angle per Fourier mode;  "
        r"$n$ system qubits $+$ 1 ancilla;  the same circuit serves every $t$",
        ha="center", fontsize=7.4, color=GREY)
ax.text(-1.6, 3.25, "(a)", fontsize=10, fontweight="bold")
ax.set_xlim(-1.7, 16.0); ax.set_ylim(-1.95, 3.3); ax.set_aspect("equal"); ax.axis("off")

# ---------------- (b) MPS loader ----------------------------------------------
ax = fig.add_axes([0.0, 0.0, 1.0, 0.42])
n = 7; b = 2
yq = [2.7 - 0.5*i for i in range(n)]
for i, y in enumerate(yq):
    ax.plot([0.7, 11.0], [y, y], color=INK, lw=0.9, zorder=1)
    ax.text(0.55, y, rf"$|0\rangle$", ha="right", va="center", fontsize=8.3)
    ax.text(11.15, y, rf"$j_{{{n-1-i}}}$", ha="left", va="center", fontsize=8)
for s in range(n - b):
    x = 1.6 + 1.75*s
    top, bot = yq[s], yq[s + b]
    gate(ax, x, (top + bot)/2, 1.1, top - bot + 0.42, rf"$U^{{({s+1})}}$", ENC_FC if s % 2 == 0 else "#E6F4F1", fs=8)
frame(ax, 0.88, 10.7, yq[-1] - 0.45, yq[0] + 0.4, TEAL, r"staircase loader:  $n-b$ unitaries on $b+1$ neighbouring qubits", yq[0] + 0.6)
ax.annotate("", xy=(12.35, 1.2), xytext=(11.7, 1.2), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK, mutation_scale=8))
ax.add_patch(patches.FancyBboxPatch((12.4, -0.15), 3.4, 2.7, boxstyle="round,pad=0.03,rounding_size=0.12",
                                    fc=VAR_FC, ec=NAVY, lw=0.9, zorder=3))
ax.text(14.1, 2.15, "matrix-product state", ha="center", fontsize=8, color=NAVY)
ax.text(14.1, 1.6, r"$h_{j}=A^{(1)}[j_{n-1}]\cdots A^{(n)}[j_0]$", ha="center", fontsize=8)
ax.text(14.1, 1.05, r"bond dimension $\chi=2^{b}$", ha="center", fontsize=8)
ax.text(14.1, 0.5, r"$O(n\chi^2)$ CNOTs", ha="center", fontsize=8)
ax.text(14.1, 0.05, r"(here $n=7$, $b=2$, $\chi=4$)", ha="center", fontsize=7.0, color=GREY)
ax.text(-1.6, 3.25, "(b)", fontsize=10, fontweight="bold")
ax.set_xlim(-1.7, 16.0); ax.set_ylim(-0.95, 3.6); ax.set_aspect("equal"); ax.axis("off")
save(fig, "fig1_qcb_circuits")
