"""Figure 5: marginal variational posteriors of the MKM rate constants.

Reads results/vi_posteriors.npz, written by 02_VI_PCML_Microkinetic_Sequential_SAA.ipynb.
"""
import numpy as np
from matplotlib.ticker import MaxNLocator
from paper_style import RED, BLACK, GRAY, DATA, save, set_style, plt

set_style(20)
d = np.load(DATA.parent / "vi_posteriors.npz")
K_TRUE = np.array([0.5, 0.2, 0.7, 0.8])
posteriors = {"TR-SAA": (d["tr_saa_mu"], d["tr_saa_sd"], RED, "-"),
              "Adam-SAA": (d["adam_saa_mu"], d["adam_saa_sd"], BLACK, "-"),
              "Adam-SGD": (d["adam_sgd_mu"], d["adam_sgd_sd"], GRAY, "-")}
z90 = 1.6448536269514722


def pdf(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
for j, ax in enumerate(axes):
    lo = min(min(m[j] - 4.2 * s[j] for m, s, _, _ in posteriors.values()), K_TRUE[j])
    hi = max(max(m[j] + 4.2 * s[j] for m, s, _, _ in posteriors.values()), K_TRUE[j])
    grid = np.linspace(lo, hi, 600)
    for name, (m, s, c, ls) in posteriors.items():
        ax.plot(grid, pdf(grid, m[j], s[j]), color=c, ls=ls, lw=2.4, label=name)
    m, s, _, _ = posteriors["TR-SAA"]
    band = np.linspace(m[j] - z90 * s[j], m[j] + z90 * s[j], 200)
    ax.fill_between(band, 0, pdf(band, m[j], s[j]), color=RED, alpha=0.15, lw=0)
    ax.axvline(K_TRUE[j], color=BLACK, ls="--", lw=1.8, label="True" if j == 0 else None)
    ax.set_xlabel(rf"$k_{j + 1}$")
    ax.set_yticks([])
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MaxNLocator(4))
axes[0].set_ylabel(r"$q(k_j \mid {\bf w}^*)$")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=20, bbox_to_anchor=(0.5, 1.08))
fig.tight_layout()
save(fig, "vi_posterior_marginals.pdf")
