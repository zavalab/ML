"""Figures of the VLE case study: (i) learned activity model and parameter posteriors, (ii) predictive uncertainty.

Reads results/figure_data/vle.npz, written by 07_VLE_VI_PCML.ipynb.
"""
import numpy as np
from paper_style import RED, BLACK, GRAY, DATA, save, set_style, letter, plt

d = np.load(DATA / "vle.npz")
xf, P_EVAL = d["xf"], d["P_EVAL"]
set_style()

# ------------------------------------------------------------------ learned closure and posteriors
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
ax = axes[0]
for j, ls in enumerate(["-", "--"]):
    ax.fill_between(xf, d["lg_full_lo"][:, j], d["lg_full_hi"][:, j], color=RED, alpha=0.2, lw=0)
    ax.plot(xf, d["lg_marg"][:, j], color=GRAY, lw=2.6, ls=ls)
    ax.plot(xf, d["lg_pcml"][:, j], color=RED, lw=2.8, ls=ls)
    ax.plot(xf, d["lg_true"][:, j], color=BLACK, lw=2.0, ls=":")
for c, lab in [(RED, "PCML (NN)"), (GRAY, "Mechanistic (Margules)"), (BLACK, "True")]:
    ax.plot([], [], color=c, lw=2.6, ls=":" if lab == "True" else "-", label=lab)
ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$\ln\gamma_1$ (solid), $\ln\gamma_2$ (dashed)"); ax.legend(frameon=False, loc="upper center")
P, PM = int(d["P"]), int(d["PM"])
for ax, j, label in [(axes[1], 0, r"Antoine constant $A_1$ (ethanol)"), (axes[2], 1, r"Antoine constant $A_2$ (water)")]:
    for name, wv, pdim, c in [("PCML", d["w_h"], P, RED), ("Mechanistic", d["w_m"], PM, GRAY)]:
        m, s = d["A_REF"][j] + wv[j], np.exp(wv[pdim + j])
        g = np.linspace(m - 4.5*s, m + 4.5*s, 300)
        pdf = np.exp(-0.5*((g - m)/s)**2)
        ax.plot(g, pdf, color=c, lw=2.8, label=name); ax.fill_between(g, 0, pdf, color=c, alpha=0.18, lw=0)
    ax.axvline(d["A_TRUE"][j], color=BLACK, ls="--", lw=2, label="True")
    ax.set_xlabel(label); ax.set_ylabel("Posterior density"); ax.set_yticklabels([]); ax.set_ylim(0, 1.45)
    ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=17, columnspacing=1.0, handlelength=1.4)
for ax, s in zip(axes, "abc"):
    letter(ax, s, x=0.03, y=0.08)
fig.tight_layout()
save(fig, "vle_closure_posteriors.png")

# ------------------------------------------------------------------ predictive uncertainty at held-out pressures
# top: vapor composition relative to the diagonal (y1 - x1; the azeotrope is its zero); bottom: prediction error of the
# bubble-point temperature with 90% bands
MODELS = [("margules", "Mechanistic (Margules)", GRAY, "-"), ("nn", "NN ensemble", BLACK, "-."), ("pcml_full", "PCML", RED, "-")]
cases = [(0, "interpolation"), (3, "extrapolation")]
fig = plt.figure(figsize=(20, 11))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.85])
axes = np.array([[fig.add_subplot(gs[i, j]) for j in range(2)] for i in range(2)])
ax_az = fig.add_subplot(gs[:, 2])
for n, (k, kind) in enumerate(cases):
    truth = d["truth"][k]
    ax = axes[0, n]
    for key, name, c, ls in MODELS:
        ax.fill_between(xf, d[key + "_lo"][k, :, 1] - xf, d[key + "_hi"][k, :, 1] - xf, color=c, alpha=0.22, lw=0)
        ax.plot(xf, d[key + "_mean"][k, :, 1] - xf, color=c, ls=ls, lw=2.3, label=name)
    ax.plot(xf, truth[:, 1] - xf, color=BLACK, ls=":", lw=2.4, label="True")
    ax.axhline(0, color=BLACK, lw=0.8)
    ax.set_xlim(0.6, 1.0); ax.set_ylim(-0.035, 0.08); ax.set_xlabel(r"$x_1$")
    ax.text(0.97, 0.95, fr"$P$ = {P_EVAL[k]:.0f} kPa ({kind})", transform=ax.transAxes, ha="right", va="top", fontsize=19,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85))
    ax = axes[1, n]
    ax.axhline(0, color=BLACK, ls=":", lw=2.4)
    for key, name, c, ls in MODELS:
        ax.fill_between(xf, d[key + "_lo"][k, :, 0] - truth[:, 0], d[key + "_hi"][k, :, 0] - truth[:, 0], color=c, alpha=0.25, lw=0)
        ax.plot(xf, d[key + "_mean"][k, :, 0] - truth[:, 0], color=c, ls=ls, lw=2.3)
    ax.set_ylim(-1.6, 1.6); ax.set_xlabel(r"$x_1$")
axes[0, 0].set_ylabel(r"$y_1 - x_1$"); axes[1, 0].set_ylabel(r"Prediction error of $T$ (K)")
# azeotropic composition at the four held-out pressures: 90% intervals
ax = ax_az
order = np.argsort(P_EVAL)
for off, (key, name, c, ls) in zip([-0.22, 0.0, 0.22], MODELS):
    az = d["az_" + key]
    for i, k in enumerate(order):
        a = az[:, k][np.isfinite(az[:, k])]
        ax.plot([np.percentile(a, 5), np.percentile(a, 95)], [i + off, i + off], color=c, lw=5, solid_capstyle="butt")
        ax.plot(np.median(a), i + off, "o", color=c, ms=9, mec="white", mew=1.2)
for i, k in enumerate(order):
    ax.plot([d["AZ_TRUE"][k]]*2, [i - 0.4, i + 0.4], color=BLACK, ls=":", lw=2.6)
ax.set_yticks(range(4), [f"{P_EVAL[k]:.0f}" for k in order]); ax.set_ylabel(r"$P$ (kPa)"); ax.set_xlabel(r"Azeotropic composition $x_1^{az}$")
ax.set_xlim(0.66, 1.0); ax.set_ylim(-0.6, 4.3)
for key, name, c, ls in MODELS:
    ax.plot([], [], color=c, ls=ls, lw=2.6, label=name)
ax.plot([], [], color=BLACK, ls=":", lw=2.6, label="True")
ax.legend(frameon=True, facecolor="white", edgecolor="none", loc="upper left", fontsize=18)
for ax, s in zip([axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]], "abcd"):
    letter(ax, s, x=0.03, y=0.12)
letter(ax_az, "e", x=0.86, y=0.06)
fig.tight_layout()
save(fig, "vle_predictive.png")
