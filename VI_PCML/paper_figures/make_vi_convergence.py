"""Figure 7: convergence of the three optimizers versus iterations and versus wall-clock time.

Reads fig/data/vi_convergence.json (histories recorded by 02_VI_PCML_Microkinetic_Sequential_SAA.ipynb).
The elapsed times of each method are scaled so that the total equals the computing time reported in the
paper (Table "Computational performance"), which was measured on the reference two-core CPU.
"""
import json
from pathlib import Path
import numpy as np
from paper_style import RED, BLACK, GRAY, DATA, save, set_style, letter, plt

d = json.load(open(DATA / "vi_convergence.json"))
REPORTED = {"tr": 36.9, "adam": 837.4, "sgd": 55.2}     # s, Table of computational performance
set_style(24)

def curve(key):
    h = d[key]
    it = np.array([r["iteration"] for r in h], float)
    sec = np.array([r["seconds"] for r in h], float)
    return it, sec * REPORTED[key] / d[key + "_seconds"], np.array([r["monitor_loss"] for r in h])

it_tr, s_tr, y_tr = curve("tr")
it_as, s_as, y_as = curve("adam")
it_sg, y_sg = np.array(d["x_sgd"], float), np.array(d["y_sgd"])
s_sg = it_sg / d["sgd_updates"] * REPORTED["sgd"]

fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
for ax, xs, xlabel in [(axes[0], (it_tr, it_as, it_sg), "Iterations"), (axes[1], (s_tr, s_as, s_sg), "Wall-clock time (s)")]:
    eps = 1.0 if xlabel == "Iterations" else 0.1          # the initial point is drawn at the left edge of the log axis
    ax.plot(np.maximum(xs[0], eps), y_tr, color=RED, lw=3.0, marker="o", ms=6, label="TR-SAA")
    ax.plot(np.maximum(xs[1], eps), y_as, color=BLACK, lw=2.6, label="Adam-SAA")
    ax.plot(np.maximum(xs[2], eps), y_sg, color=GRAY, lw=2.6, label="Adam-SGD")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(xlabel)
    ax.grid(True, which="major"); ax.grid(True, which="minor", color="0.9", linewidth=0.5)
axes[0].set_ylabel("Loss (monitoring bank)")
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
axes[0].yaxis.set_major_locator(FixedLocator([75, 100, 200, 400, 800]))
axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
axes[0].yaxis.set_minor_formatter(NullFormatter())
axes[0].legend(frameon=True, facecolor="white", edgecolor="none", loc="upper right")
letter(axes[0], "a", x=0.03, y=0.12); letter(axes[1], "b", x=0.03, y=0.12)
fig.tight_layout()
save(fig, "vi_convergence.png", dpi=250)
