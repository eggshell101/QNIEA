"""Shared publication style for all manuscript figures."""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures')

# Categorical order (fixed, never cycled).  Every categorical use also
# carries a marker or line style so the figures survive grey-scale print.
NAVY, ORANGE, TEAL, CRIMSON, GREY = "#1F4E89", "#D1702A", "#2A9D8F", "#B5384B", "#6B7280"
CAT = [NAVY, ORANGE, TEAL, CRIMSON]
INK = "#222222"
LIQUID = "#9CC3E6"

# single-hue sequential ramp (light -> dark navy) for time / magnitude
SEQ = LinearSegmentedColormap.from_list("seq", ["#DCE8F5", "#8DB3DB", "#3F74AE", "#1F4E89", "#0E2747"])
# diverging: crimson - light grey - navy
DIV = LinearSegmentedColormap.from_list("div", ["#7A1F2E", "#C9606F", "#F2F2F2", "#5F8FC6", "#163E70"])

COL1, COL2 = 3.4, 7.0   # single / double column widths (inches)


def setup():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.5,
        "legend.fontsize": 8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.7,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.4,
        "lines.markersize": 5,
        "legend.frameon": False,
        "legend.handlelength": 2.0,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "axes.spines.top": True,
        "axes.spines.right": True,
    })


def panel(ax, letter, x=-0.16, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left", color=INK)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300)
    plt.close(fig)
    print("saved", name)
