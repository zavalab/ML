"""Common plotting style of the paper figures: serif text (LaTeX when available), large fonts, no titles,
panel letters on a common baseline per row of panels."""
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def latex_available():
    return all(shutil.which(p) for p in ("latex", "dvipng"))


def apply_style(usetex=None):
    usetex = latex_available() if usetex is None else usetex
    plt.rcParams.update({
        "text.usetex": usetex, "font.family": "serif", "mathtext.fontset": "cm",
        "axes.labelsize": 20, "xtick.labelsize": 18, "ytick.labelsize": 18, "axes.titlesize": 24,
        "legend.fontsize": 16, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 1.2, "xtick.major.width": 1.2, "ytick.major.width": 1.2, "xtick.major.size": 6, "ytick.major.size": 6,
        "savefig.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
        "text.latex.preamble": r"\usepackage{amsmath}"})
    return usetex


C_FAST, C_SLOW = "#2c7fb8", "#d95f0e"     # first-stage clusters
C_SUB = ["#fdae6b", "#a63603"]            # second-stage clusters
C_CAE = "#7b3294"
VIR5 = plt.cm.viridis(np.linspace(0.05, 0.9, 5))


def bold(s):
    return r"\textbf{%s}" % s if plt.rcParams["text.usetex"] else s


def letters(fig, items, dy=0.012):
    """items: (axes, letter, row). Letters at the left edge of each panel's tight box, on one baseline per row."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted(); rows = {}
    for ax, l, row in items:
        rows.setdefault(row, []).append((l, ax.get_tightbbox(r).transformed(inv)))
    for row, lst in rows.items():
        top = max(b.y1 for _, b in lst)
        for l, b in lst:
            fig.text(b.x0, top + dy, bold(l), fontsize=26, ha="left", va="bottom", fontweight="bold")
