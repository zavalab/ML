"""Figure 6: unconstrained NODEs versus VI-PCML, inside and outside the training range.

Reads results/figure_data/node_vs_vipcml.npz, written by 03_NODE_vs_VI_PCML.ipynb.
Top row: predictions on the training range, t in [0, 10]. Bottom row: predictions beyond it, t in [10, 20].
"""
import numpy as np
from paper_style import RED, BLACK, GRAY, DATA, save, set_style, letter, layout, plt

set_style(30)
plt.rcParams.update({"axes.labelsize": 34})
d = np.load(DATA / "node_vs_vipcml.npz")
T, y_node = d["T"], d["y_node"]
T_EXT, y_true = d["T_ext"], d["y_true_ext"]
T_TRAIN = float(T[-1])
LABELS = [r"$\phi_{CO}$", r"$\phi_{O}$", r"$\phi_{CO_2}$", r"$\phi_{S}$"]
COLORS = [RED, GRAY, None, BLACK]          # CO, O, (CO2 is not shown), S
SHOW = [0, 1, 3]
KEYS = ["single", "ens", "vi"]             # columns: single NODE, NODE ensemble, VI-PCML

fig, axes = plt.subplots(2, 3, figsize=(20, 11), sharey="row")
for row, (t0, t1) in enumerate([(0.0, T_TRAIN), (T_TRAIN, float(T_EXT[-1]))]):
    m = (T_EXT >= t0) & (T_EXT <= t1)
    for col, key in enumerate(KEYS):
        ax = axes[row, col]
        for n, j in enumerate(SHOW):
            if row == 0 and col < 2:       # measurements used to train the NODEs
                ax.scatter(T, y_node[:, j], s=16, color=COLORS[j], alpha=0.30, lw=0, zorder=1)
            if f"{key}_ext_lo" in d.files:
                ax.fill_between(T_EXT[m], d[f"{key}_ext_lo"][m, j], d[f"{key}_ext_hi"][m, j], color=COLORS[j],
                                alpha=0.25, lw=0, zorder=2)
            ax.plot(T_EXT[m], d[f"{key}_ext_mean"][m, j], color=COLORS[j], lw=3.0, zorder=3, label=LABELS[j])
            ax.plot(T_EXT[m], y_true[m, j], ":", color=BLACK, lw=2.2, zorder=4, label="True" if n == 2 else None)
        ax.set_xlim(t0, t1)
        letter(ax, "abcdef"[3 * row + col], size=34)
        if col == 0:
            ax.set_ylabel(r"Coverage $(\phi)$")
        if row == 0 and col == 0:
            ax.legend(frameon=False, ncol=2, fontsize=28, loc="upper right", columnspacing=1.0, handlelength=1.6,
                      borderaxespad=0.2)
        if row == 1:
            ax.set_xlabel("Time")
axes[0, 0].set_ylim(-0.05, 1.32)
axes[1, 0].set_ylim(-0.35, 1.45)
layout(fig)
save(fig, "node_vs_vipcml.png", dpi=300)
