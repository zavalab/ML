"""Figures of the membrane case study: (i) learned closure and parameter posteriors, (ii) predictive uncertainty.

Reads results/figure_data/membrane.npz, written by 06_Membrane_Fouling_VI_PCML.ipynb.
"""
from pathlib import Path
import numpy as np
from paper_style import RED, BLACK, GRAY, DATA, save, set_style, letter, plt

d = np.load(DATA / "membrane.npz")
t = d["T_FINE"]
set_style()

# ------------------------------------------------------------------ learned closure and posteriors
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(16, 6.2))
for k, ((dP, c0), c) in enumerate(zip(d["RUNS_EVAL"], [RED, BLACK, GRAY])):
    ax_a.plot(d[f"a_Rf_{k}"], d[f"a_true_{k}"], "--", lw=2.2, color=c)
    ax_a.plot(d[f"a_Rf_{k}"], d[f"a_nn_{k}"], "-", lw=2.8, color=c, label=fr"$\Delta P$ = {dP:.1f} bar")
ax_a.axhline(float(d["alpha_mech"]), color=BLACK, lw=2.0, ls="-.", label="Mechanistic (constant)")
ax_a.set_xlabel(r"$R_f$ (bar/LMH)"); ax_a.set_ylabel(r"$\alpha\times10^{3}$")
ax_a.legend(frameon=False, loc="upper right", title="solid: NN, dashed: true", title_fontsize=18)

P, PM = int(d["P"]), int(d["PM"])
xs = np.linspace(0.955, 1.125, 1500)
def dens(m, s):
    v = np.exp(-0.5 * ((np.log(xs) - m) / s) ** 2) / xs
    return 0.8 * v / v.max()
for name, wv, pdim, c in [("PCML", d["w_hyb"], P, RED), ("Mechanistic", d["w_mech"], PM, GRAY)]:
    for j in range(3):
        y = dens(wv[j] + np.log(d["refs"][j] / d["trues"][j]), np.exp(wv[pdim + j]))
        ax_b.fill_between(xs, j, j + y, color=c, alpha=0.25, lw=0)
        ax_b.plot(xs, j + y, color=c, lw=2.4, label=name if j == 0 else None)
for j in range(3):
    y = dens(d["w_oracle"][j] + np.log(d["refs"][j] / d["trues"][j]), np.exp(d["w_oracle"][P + j]))
    ax_b.plot(xs, j + y, color=BLACK, lw=1.8, ls=":", label="Reference (true law)" if j == 0 else None)
ax_b.axvline(1.0, color=BLACK, ls="--", lw=2, label="True")
ax_b.set_yticks([0.35, 1.35, 2.35], [r"$R_m$", r"$\gamma$", r"$B$"])
ax_b.set_xlabel("Parameter / true value")
ax_b.set_xlim(xs[0], xs[-1]); ax_b.set_ylim(0, 2.95)
ax_b.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, loc="center", bbox_to_anchor=(0.62, 0.5))
letter(ax_a, "a", x=0.03, y=0.12); letter(ax_b, "b", x=0.92)
fig.tight_layout()
save(fig, "membrane_closure_posteriors.png")

# ------------------------------------------------------------------ predictive uncertainty at held-out runs
# top: flux trajectories; bottom: prediction error (prediction - truth) with 90% bands
MODELS = [("mech", "Mechanistic", GRAY, "-"), ("node", "NODE ensemble", BLACK, "-."), ("hyb", "PCML", RED, "-")]
notes = ["interpolation", "extrapolation in $c_b(0)$", r"extrapolation in $\Delta P$"]
set_style(20)
fig, axes = plt.subplots(2, 3, figsize=(17, 10.5), sharex=True)
for j in range(3):
    dP, c0 = d["RUNS_EVAL"][j]
    truth = d["Y_eval_true"][j, :, 0]
    ax = axes[0, j]
    for key, name, c, ls in MODELS:
        ax.fill_between(t, d[key + "_lo"][j, :, 0], d[key + "_hi"][j, :, 0], color=c, alpha=0.2, lw=0)
        ax.plot(t, d[key + "_mean"][j, :, 0], color=c, ls=ls, lw=2.3, label=name)
    ax.plot(t, truth, color=BLACK, ls=":", lw=2.4, label="True")
    ax.text(0.97, 0.96, fr"$\Delta P$ = {dP:.1f} bar, $c_b(0)$ = {c0:.1f} g/L" + "\n" + notes[j], transform=ax.transAxes,
            ha="right", va="top", fontsize=16, bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85))
    ax = axes[1, j]
    ax.axhline(0, color=BLACK, ls=":", lw=2.4)
    for key, name, c, ls in MODELS:
        ax.fill_between(t, d[key + "_lo"][j, :, 0] - truth, d[key + "_hi"][j, :, 0] - truth, color=c, alpha=0.25, lw=0)
        ax.plot(t, d[key + "_mean"][j, :, 0] - truth, color=c, ls=ls, lw=2.3)
    ax.set_ylim(-4.5, 4.5)                      # the NODE ensemble leaves this range (see the top row)
    ax.set_xlabel("Time (h)")
axes[0, 0].set_ylabel(r"$J$ (LMH)"); axes[1, 0].set_ylabel(r"Prediction error of $J$ (LMH)")
axes[0, 0].legend(frameon=False, fontsize=16, loc="lower left")
for ax, s in zip(axes[0], "abc"):
    letter(ax, s, x=0.86, y=0.14) if s == "a" else letter(ax, s, x=0.03, y=0.14)
for ax, s in zip(axes[1], "def"):
    letter(ax, s, x=0.03, y=0.14)
fig.tight_layout()
save(fig, "membrane_predictive.png")
