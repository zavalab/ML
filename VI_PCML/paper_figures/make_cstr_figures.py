"""Figures of the CSTR case study: (i) learned closure and parameter posteriors, (ii) predictive uncertainty.

Reads results/figure_data/cstr.npz, written by 05_CSTR_Hybrid_VI_PCML.ipynb.
"""
import numpy as np
from paper_style import RED, BLACK, GRAY, DATA, save, set_style, letter, layout, plt

d = np.load(DATA / "cstr.npz")
t = d["T_FINE"]
set_style()


def lognormal_pdf(g, ref, m, s):
    return np.exp(-0.5 * ((np.log(g / ref) - m) / s) ** 2) / (s * np.sqrt(2 * np.pi)) / g


# ------------------------------------------------------------------ learned closure and posteriors
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
ax = axes[0]
ax.axvspan(1000 / d["T_train_max"], 1000 / d["T_train_min"], color="0.9", lw=0, label="Training range")
ax.plot(1000 / d["Tg"], d["lnk_true"], color=BLACK, ls="--", lw=2.2, label="True")
ax.plot(1000 / d["Tg"], d["lnk_h"], color=RED, lw=2.8, label="PCML (NN)")
ax.plot(1000 / d["Tg"], d["lnk_mech"], color=GRAY, lw=2.8, label="Mechanistic (Arrhenius)")
ax.set_xlabel(r"$1000/T$ (K$^{-1}$)"); ax.set_ylabel(r"$\ln k$ (min$^{-1}$)"); ax.legend(frameon=False, loc="lower left")
P, PM = int(d["P"]), int(d["PM"])
for ax, j, label in [(axes[1], 0, r"$b = (-\Delta H)/(\rho c_p)$ (K L/mol)"), (axes[2], 1, r"$c = UA/(V\rho c_p)$ (min$^{-1}$)")]:
    for name, wv, pdim, c in [("PCML", d["w_hyb"], P, RED), ("Mechanistic", d["w_mech"], PM, GRAY)]:
        m, s, ref = wv[j], np.exp(wv[pdim + j]), d["refs"][j]
        g = np.linspace(ref * np.exp(m - 4.5 * s), ref * np.exp(m + 4.5 * s), 400)
        ax.plot(g, lognormal_pdf(g, ref, m, s), color=c, lw=2.8, label=name)
        ax.fill_between(g, 0, lognormal_pdf(g, ref, m, s), color=c, alpha=0.18, lw=0)
    ax.axvline(d["trues"][j], color=BLACK, ls="--", lw=2, label="True")
    ax.set_xlabel(label); ax.set_ylabel("Posterior density"); ax.set_yticklabels([]); ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper center")
for ax, s in zip(axes, "abc"):
    letter(ax, s)
layout(fig)
save(fig, "cstr_closure_posteriors.png")

# ------------------------------------------------------------------ predictive uncertainty at held-out conditions
# top: temperature trajectories; bottom: prediction error (prediction - truth) with 90% bands, which makes the
# width and the location of the bands visible (a calibrated band contains the zero line 90% of the time)
MODELS = [("mech", "Mechanistic", GRAY, "-"), ("node", "NODE ensemble", BLACK, "-."), ("hyb", r"PCML (VI on $\theta_P$)", RED, "-")]
cases = [(288.0, "interpolation"), (302.0, "extrapolation")]
fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), sharex=True)
for n, (Tc, kind) in enumerate(cases):
    i = int(np.where(d["TC_EVAL"] == Tc)[0][0])
    truth = d["Y_eval_true"][i, :, 1]
    ax = axes[0, n]
    for key, name, c, ls in MODELS:
        ax.fill_between(t, d[key + "_lo"][i, :, 1], d[key + "_hi"][i, :, 1], color=c, alpha=0.2, lw=0)
        ax.plot(t, d[key + "_mean"][i, :, 1], color=c, ls=ls, lw=2.3, label=name)
    ax.plot(t, truth, color=BLACK, ls=":", lw=2.4, label="True")
    ypos, va = (0.95, "top") if n == 0 else (0.06, "baseline")      # keep the label clear of the bands
    ax.text(0.97, ypos, fr"$T_c$ = {Tc:.0f} K ({kind})", transform=ax.transAxes, ha="right", va=va, fontsize=19,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85))
    ax = axes[1, n]
    ax.axhline(0, color=BLACK, ls=":", lw=2.4)
    for key, name, c, ls in MODELS:
        ax.fill_between(t, d[key + "_lo"][i, :, 1] - truth, d[key + "_hi"][i, :, 1] - truth, color=c, alpha=0.25, lw=0)
        ax.plot(t, d[key + "_mean"][i, :, 1] - truth, color=c, ls=ls, lw=2.3)
    ax.plot(t, d["full_lo"][i, :, 1] - truth, color=RED, ls="--", lw=1.8, label=r"PCML (VI on $\theta_P$ and NN), 90" + ("\\%" if plt.rcParams["text.usetex"] else "%") + " band")
    ax.plot(t, d["full_hi"][i, :, 1] - truth, color=RED, ls="--", lw=1.8)
    ax.set_xlabel("Time (min)")
axes[0, 0].set_ylabel(r"$T$ (K)"); axes[1, 0].set_ylabel(r"Prediction error of $T$ (K)")
axes[0, 0].legend(frameon=False, loc="center right"); axes[1, 0].legend(frameon=False, loc="lower right", fontsize=17)
lim = max(abs(v) for ax in axes[1] for v in ax.get_ylim())
for ax in axes[1]:
    ax.set_ylim(-lim, lim)
for ax, s in zip(axes.ravel(), "abcd"):
    letter(ax, s)
layout(fig)
save(fig, "cstr_predictive.png")
