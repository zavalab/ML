"""Figure 6: unconstrained NODEs versus VI-PCML.

Reads results/figure_data/node_vs_vipcml.npz, written by 03_NODE_vs_VI_PCML.ipynb.
"""
import numpy as np
from paper_style import RED, BLACK, GRAY, DATA, save, set_style, plt

set_style(30)
plt.rcParams.update({"axes.labelsize": 34})
d = np.load(DATA / "node_vs_vipcml.npz")
T, y_true, y_node = d["T"], d["y_true"], d["y_node"]
LABELS = [r"$\phi_{CO}$", r"$\phi_{O}$", r"$\phi_{CO_2}$", r"$\phi_{S}$"]
COLORS = [RED, GRAY, None, BLACK]          # CO, O, (CO2 is not shown), S
SHOW = [0, 1, 3]

fig, axes = plt.subplots(2, 2, figsize=(17, 12.5), sharex=True, sharey=True)
for k, ax in enumerate(axes.ravel()):
    for n, j in enumerate(SHOW):
        ax.plot(T, y_true[:, j], ":", color=BLACK, lw=2.2, zorder=4, label="True" if n == 0 else None)
        if k == 0:
            ax.scatter(T, y_node[:, j], s=36, color=COLORS[j], edgecolor="k", linewidth=0.3, alpha=0.8,
                       zorder=3, label=LABELS[j])
            continue
        key = ["single", "ens", "vi"][k - 1]
        if f"{key}_lo" in d.files:
            ax.fill_between(T, d[f"{key}_lo"][:, j], d[f"{key}_hi"][:, j], color=COLORS[j], alpha=0.25, lw=0, zorder=2)
        ax.plot(T, d[f"{key}_mean"][:, j], color=COLORS[j], lw=3.0, zorder=3, label=LABELS[j])
    ax.text(0.03, 0.93, f"({'abcd'[k]})", transform=ax.transAxes, fontsize=32, va="top")
    ax.legend(frameon=False, ncol=2, fontsize=28, loc="upper right", columnspacing=1.0, handlelength=1.6,
              markerscale=1.6, borderaxespad=0.2)
for ax in axes[1]:
    ax.set_xlabel("Time")
for ax in axes[:, 0]:
    ax.set_ylabel(r"Coverage $(\phi)$")
axes[0, 0].set_xlim(0, 10)
axes[0, 0].set_ylim(-0.05, 1.32)
fig.tight_layout()
save(fig, "node_vs_vipcml.png", dpi=300)
