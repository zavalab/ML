"""Draw the data figures of the paper and SI from the files in results/ (and the simulated ECM data in data/ECM_MD).

Usage (from the repository root, after running notebooks 01-05):
    python paper_figures/make_paper_figures.py [--no-usetex] [--out figures]
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import apply_style, letters, C_FAST, C_SLOW, C_SUB, C_CAE, VIR5
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import MaxNLocator, FixedLocator, NullLocator
from scipy.cluster.hierarchy import dendrogram
from tda_ccs import clip_percentile, moving_windows, ec_vectorized, kww, normalized_decay

ap = argparse.ArgumentParser(); ap.add_argument("--no-usetex", action="store_true"); ap.add_argument("--out", default="figures")
args = ap.parse_args(); apply_style(False if args.no_usetex else None); OUT = args.out; os.makedirs(OUT, exist_ok=True)
TAU_REF, BETA_REF, T_AINERD = 411.0, 0.68, 45 * 60.0      # ensemble values of the MD simulation; AI-NERD GPU time (Horwath et al. 2024)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("wrote", os.path.join(OUT, name))


# ------------------------------------------------------------------ XPCS (Figures 3-5, SI Figure S1)
X = np.load("results/XPCS/xpcs_tda.npz"); F = np.load("results/XPCS/xpcs_figure_ttcfs.npz")
img = dict(zip(F["ids"], F["images"])); dt = float(X["dt"]); T = 256 * dt
labT, labA, sk, tk, G2 = X["labT"], X["labA"], X["sector"], X["start"], X["G2"]
# Figure 5d uses the timings reported in the paper; set PAPER_TIMING = False to use those of your own run of notebook 01
PAPER_TIMING = True
tm = pd.read_csv("results/XPCS/xpcs_timing_paper.csv" if PAPER_TIMING else "results/XPCS/xpcs_timing.csv")
lag = np.arange(256) * dt; cm5 = ListedColormap(VIR5); nm5 = BoundaryNorm(np.arange(-.5, 5.5), 5)
def tau1e(g): gg = normalized_decay(g); i = np.flatnonzero(gg <= np.exp(-1)); return (i[0] if len(i) else len(g)) * dt
def grid(lab):
    ts = np.unique(tk); G = np.full((18, len(ts)), np.nan)
    for l, s, t_ in zip(lab, sk, tk): G[int(s) - 1, np.searchsorted(ts, t_)] = l
    return G, ts
def ttcf(ax, im):
    lo, hi = np.percentile(im, [1, 99]); ax.imshow(im, origin="lower", cmap="inferno", vmin=lo, vmax=hi); ax.set_xticks([]); ax.set_yticks([])

# Figure 3: TTCF image, its manifold, and the EC curve of the sublevel-set filtration
plot_data = img[int(X["slide"])].astype(np.float64); lev = np.linspace(0, 1, 201); ecS = ec_vectorized(plot_data[None], lev)[0]
th = [0.12, 0.215, 0.6]; cols3 = ["#1b9e77", "#d95f02", "#7570b3"]
fig = plt.figure(figsize=(25, 7.6)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.25, 1.35], wspace=.35)
a1 = fig.add_subplot(gs[0, 0]); a1.imshow(plot_data, origin="lower", cmap="viridis", extent=[0, T, 0, T]); a1.set_xlabel(r"$t_1$ (s)"); a1.set_ylabel(r"$t_2$ (s)")
a2 = fig.add_subplot(gs[0, 1], projection="3d"); Z = plot_data.T; H, Wd_ = Z.shape; Xg, Yg = np.meshgrid(np.arange(Wd_), np.arange(H))
a2.plot_surface(Xg, Yg, Z, cmap="viridis", linewidth=0, antialiased=True)
a2.plot_surface(Xg, Yg, np.full_like(Z, th[2]), color="lightsteelblue", alpha=.35, linewidth=0, rcount=2, ccount=2)
a2.set_xticklabels([]); a2.set_yticklabels([]); a2.set_xlabel(r"$t_1$", labelpad=-6); a2.set_ylabel(r"$t_2$", labelpad=-6)
a2.set_zlabel(r"$\ell$", labelpad=12, fontsize=26); a2.zaxis.set_rotate_label(False); a2.zaxis.label.set_rotation(90)
a2.view_init(elev=30, azim=-30); a2.invert_yaxis(); a2.tick_params(axis="z", labelsize=15)
a3 = fig.add_subplot(gs[0, 2]); a3.plot(lev, ecS, color="k", lw=2.4)
for t_, cc in zip(th, cols3): a3.axvline(t_, color=cc, ls="--", lw=2)
a3.set_xlabel(r"threshold $\ell$"); a3.set_ylabel("Euler characteristic"); a3.set_xlim(0, 1); rg = ecS.max() - ecS.min(); a3.set_ylim(ecS.min() - .08 * rg, ecS.max() + .12 * rg)
for px, t_, cc in zip([0.30, 0.53, 0.76], th, cols3):
    ia = a3.inset_axes([px, 0.55, 0.2, 0.3]); ia.imshow(np.where(plot_data <= t_, 0.55, 1.0), origin="lower", cmap="viridis", vmin=0, vmax=1, interpolation="nearest"); ia.set_xticks([]); ia.set_yticks([])
    for s in ia.spines.values(): s.set_visible(True); s.set_color(cc); s.set_linewidth(3)
letters(fig, [(a1, "a", 0), (a2, "b", 0), (a3, "c", 0)]); save(fig, "tda_concept.png")

# Figure 4: XPCS overview
fig = plt.figure(figsize=(18, 10.5)); gs = fig.add_gridspec(2, 12, height_ratios=[1, 1.1], hspace=.35, wspace=1.2); top = []
for j, c in enumerate([0, 1, 2, 4]):
    a = fig.add_subplot(gs[0, 3 * j:3 * j + 3]); im_ = img[int(X["repT"][c, 0])]; lo, hi = np.percentile(im_, [1, 99])
    a.imshow(im_, origin="lower", cmap="inferno", vmin=lo, vmax=hi, extent=[0, T, 0, T]); a.set_xlabel(r"$t_1$ (s)"); a.set_title(f"C{c+1}")
    if j == 0: a.set_ylabel(r"$t_2$ (s)")
    else: a.set_yticklabels([])
    top.append(a)
b = fig.add_subplot(gs[1, 0:5]); G, ts = grid(labT)
b.imshow(G, aspect="auto", origin="lower", cmap=cm5, norm=nm5, interpolation="nearest", extent=[-.5, len(ts) - .5, .5, 18.5])
xt = np.arange(0, len(ts), 9); b.set_xticks(xt); b.set_xticklabels([f"{ts[i]:.0f}" for i in xt]); b.set_xlabel("start time after shear cessation (s)"); b.set_ylabel("sector")
for c in range(5): b.plot([], [], "s", color=VIR5[c], ms=12, label=f"C{c+1}")
b.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handletextpad=.2)
c_ = fig.add_subplot(gs[1, 7:10]); pE = X["pE"]
for c in range(5): m = labT == c; c_.scatter(pE[m, 0], pE[m, 1], s=14, color=VIR5[c], alpha=.8, lw=0)
c_.set_xlabel("PC1"); c_.set_ylabel("PC2")
d = fig.add_subplot(gs[1, 10:12]); d.plot(X["ks"], X["J"] / 1e3, "o-", color="0.25", ms=5); d.axvline(int(X["knee"]), color=C_SLOW, ls="--", lw=1.5)
d.set_xlabel(r"$k$"); d.set_ylabel(r"WCSS $J_k$ ($\times10^3$)"); d.text(int(X["knee"]) + .4, 1.5, r"$k=%d$" % int(X["knee"]), color=C_SLOW, fontsize=18)
letters(fig, [(top[0], "a", 0), (b, "b", 1), (c_, "c", 1), (d, "d", 1)]); save(fig, "xpcs_overview.png")

def cluster_grid(rep, lab, prefix, name, tail):
    fig = plt.figure(figsize=(20, 12.4)); gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 1.25], hspace=.25, wspace=.12); first = None
    for c in range(5):
        for r in range(2):
            a = fig.add_subplot(gs[r, c]); ttcf(a, img[int(rep[c, r])])
            if r == 0: a.set_title(f"{prefix}{c+1} ($n={np.sum(lab == c)}$)")
            if c == 0: a.set_ylabel(r"$t_2$")
            if r == 1: a.set_xlabel(r"$t_1$")
            if r == 0 and c == 0: first = a
    letters(fig, [(first, "a", 0)] + tail(fig, gs)); save(fig, name)

def tail_clusters(fig, gs):
    sub = gs[2, :].subgridspec(1, 6, width_ratios=[1, .9, 1, .9, .8, .02], wspace=.05); out = []
    for j, (L, p) in enumerate([(labT, "C"), (labA, "A")]):
        a = fig.add_subplot(sub[0, 2 * j])
        for c in range(5):
            g = G2[L == c].mean(0); a.plot(lag[1:], normalized_decay(g)[1:], color=VIR5[c], lw=2.2, label=f"{p}{c+1}: {tau1e(g):.1f} s")
        a.axhline(np.exp(-1), color="0.6", ls=":", lw=1.2); a.set_xscale("log"); a.set_xlim(lag[1], lag[-1]); a.set_xlabel(r"delay $\Delta t$ (s)"); a.set_ylabel(r"normalized $g_2-1$")
        a.legend(loc="upper left", bbox_to_anchor=(1.04, 1.02), title=r"$\tau_{1/e}$", title_fontsize=16, handlelength=1.2); out.append((a, "bc"[j], 1))
    a = fig.add_subplot(sub[0, 4]); t_ = [T_AINERD, float(tm.seconds[1]), float(tm.seconds[0])]
    a.bar([0, 1, 2], t_, color=["0.6", C_SLOW, C_SLOW], width=.6); a.set_yscale("log"); a.set_ylim(1, 5e4)
    for x, v, s in zip([0, 1, 2], t_, ["45 min", "%.1f min" % (t_[1] / 60), "%.1f s" % t_[2]]): a.text(x, v * 1.4, s, ha="center", fontsize=16)
    a.set_xticks([0, 1, 2]); a.set_xticklabels(["AI-NERD\n(GPU)", "TDA\n(GUDHI)", "TDA\n(vector.)"], fontsize=16); a.set_ylabel("wall-clock time (s)")
    return out + [(a, "d", 1)]
cluster_grid(X["repT"], labT, "C", "xpcs_clusters.png", tail_clusters)

def tail_ainerd(fig, gs):
    sub = gs[2, :].subgridspec(1, 3, width_ratios=[1.6, .25, .9], wspace=.15)
    b = fig.add_subplot(sub[0, 0]); G, ts = grid(labA)
    b.imshow(G, aspect="auto", origin="lower", cmap=cm5, norm=nm5, interpolation="nearest", extent=[-.5, len(ts) - .5, .5, 18.5])
    xt = np.arange(0, len(ts), 9); b.set_xticks(xt); b.set_xticklabels([f"{ts[i]:.0f}" for i in xt]); b.set_xlabel("start time after shear cessation (s)"); b.set_ylabel("sector")
    for c in range(5): b.plot([], [], "s", color=VIR5[c], ms=12, label=f"A{c+1}")
    b.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handletextpad=.2)
    c_ = fig.add_subplot(sub[0, 2]); CT = X["CT"]; c_.imshow(CT, cmap="Greys", vmin=0, vmax=CT.max() * 1.3)
    for i in range(5):
        for j in range(5): c_.text(j, i, str(CT[i, j]), ha="center", va="center", fontsize=16, color="w" if CT[i, j] > CT.max() * .65 else "k")
    c_.set_xticks(range(5)); c_.set_xticklabels([f"A{i+1}" for i in range(5)]); c_.set_yticks(range(5)); c_.set_yticklabels([f"C{i+1}" for i in range(5)])
    c_.set_xlabel("AI-NERD cluster"); c_.set_ylabel("TDA cluster")
    return [(b, "b", 1), (c_, "c", 1)]
cluster_grid(X["repA"], labA, "A", "si_xpcs_ainerd_comparison.png", tail_ainerd)

# ------------------------------------------------------------------ simulated ECM (Figures 1, 6, 7; SI Figures S2-S3)
raw = np.load("data/ECM_MD/rect_data_resampled.npy").reshape(-1, 382, 100); t = np.load("data/ECM_MD/time_resampled.npy")
imgs = clip_percentile(raw, 95); W, _, _ = moving_windows(imgs, 8, 2)
S1 = np.load("results/ECM_MD/md_tda_stage1.npz"); S2 = np.load("results/ECM_MD/md_tda_stage2.npz"); lab = S1["lab"]
lab2 = np.full(len(lab), -1); lab2[S2["idx2"]] = S2["lab2"]

# Figure 1: data preparation of the simulated ECM data (one probe position)
p, r0 = 100, 150; tlin = 20 * np.arange(1, 101)
le = np.log(t); te = np.exp(np.r_[le[0] - (le[1] - le[0]) / 2, (le[1:] + le[:-1]) / 2, le[-1] + (le[-1] - le[-2]) / 2])
lin_path = "data/ECM_MD/rect_data.npy"
fig, ax = plt.subplots(1, 4 if os.path.exists(lin_path) else 3, figsize=(22, 5.8) if os.path.exists(lin_path) else (17, 5.8), gridspec_kw=dict(wspace=.42))
k0 = 0
if os.path.exists(lin_path):                        # optional: TTCF on the original linear delay grid
    lin = np.load(lin_path).reshape(-1, 382, 100)
    ax[0].imshow(lin[p], aspect="auto", origin="lower", cmap="viridis", extent=[tlin[0], tlin[-1], 0, 382 * 20], vmax=np.percentile(lin[p], 95))
    ax[0].set_xlabel(r"delay $\Delta t$ (ps)"); ax[0].set_ylabel(r"aging time $t_w$ (ps)"); k0 = 1
ax[k0].pcolormesh(te, np.arange(383) * 20, imgs[p], cmap="viridis", shading="flat", rasterized=True); ax[k0].set_xscale("log"); ax[k0].set_xlabel(r"delay $\Delta t$ (ps)")
if k0 == 0: ax[k0].set_ylabel(r"aging time $t_w$ (ps)")
ax[k0].add_patch(plt.Rectangle((te[0] * 1.05, r0 * 20), te[-1] * .93 - te[0], 8 * 20, fill=False, ec="r", lw=2.5))
for r, c in zip([50, 190, 330], ["#1b9e77", "#d95f02", "#7570b3"]): ax[k0 + 1].semilogx(t, imgs[p, r], color=c, lw=2, label=fr"$t_w={r*20}$ ps")
ax[k0 + 1].set_xlabel(r"delay $\Delta t$ (ps)"); ax[k0 + 1].set_ylabel(r"$g_2-1$"); ax[k0 + 1].legend(loc="upper right")
ax[k0 + 2].pcolormesh(te, np.arange(9) * 20 + r0 * 20, imgs[p, r0:r0 + 8], cmap="viridis", shading="flat"); ax[k0 + 2].set_xscale("log"); ax[k0 + 2].set_xlabel(r"delay $\Delta t$ (ps)"); ax[k0 + 2].set_ylabel(r"$t_w$ (ps)")
letters(fig, [(a, "abcd"[i], 0) for i, a in enumerate(ax)]); save(fig, "ecm_md_ttcf_prep.png")

# Figure 6: TDA and consensus Ward clustering of the simulated ECM data
ECn = S1["EC"] / np.abs(S1["EC"]).max(); lev1 = S1["levels"]; conf = S1["P"].max(1); Zs1 = S1["Z"]; rng = np.random.default_rng(1)
fits = np.vstack([S1["fit"], S2["fit2"]]); fa = S1["fitall"]; longd = W.mean(1)[:, -15:].mean(1)
groups = [(lab == 0, 0, C_FAST, "fast", "o"), (lab == 1, 1, C_SLOW, "slow", "o"), (lab2 == 0, 2, C_SUB[0], "slow type 1", "s"), (lab2 == 1, 3, C_SUB[1], "slow type 2", "s")]
fig = plt.figure(figsize=(21, 12.5)); gs = fig.add_gridspec(2, 6, hspace=.38, wspace=1.6)
pa = fig.add_subplot(gs[0, 0:2])
for c, col in [(0, C_FAST), (1, C_SLOW)]:
    for i in rng.choice(np.flatnonzero(lab == c), 60, replace=False): pa.plot(lev1, ECn[i], color=col, lw=.5, alpha=.35)
for c, col, nm in [(0, C_FAST, "fast"), (1, C_SLOW, "slow")]: pa.plot(lev1, np.median(ECn[lab == c], 0), color=col, lw=3.5, label=nm)
pa.set_xlim(-0.06, 0.08); pa.set_xlabel(r"threshold $\ell$ ($g_2-1$)"); pa.set_ylabel("normalized EC"); pa.xaxis.set_major_locator(MaxNLocator(4)); pa.set_ylim(top=0.75); pa.legend(loc="upper left", ncol=2)
b = fig.add_subplot(gs[0, 2:4]); sel = rng.choice(len(lab), 12000, replace=False)
for c, col in [(0, C_FAST), (1, C_SLOW)]:
    s = sel[lab[sel] == c]; lo = s[conf[s] < .7]; hi = s[conf[s] >= .7]
    b.scatter(Zs1[lo, 0], Zs1[lo, 1], s=3, color=col, alpha=.12, lw=0, rasterized=True); b.scatter(Zs1[hi, 0], Zs1[hi, 1], s=3, color=col, alpha=.6, lw=0, rasterized=True)
b.set_xlabel("PC1"); b.set_ylabel("PC2")
sub = gs[0, 4:6].subgridspec(1, 2, wspace=.12); cen = [W[lab == c].mean(0) for c in (0, 1)]; vmin, vmax = np.percentile(np.stack(cen), [1, 99])
tkk = [99 * np.log10(200 / 20) / np.log10(99), 99 * np.log10(1000 / 20) / np.log10(99)]
for j in range(2):
    a = fig.add_subplot(sub[0, j]); a.imshow(cen[j], aspect="auto", origin="lower", cmap="viridis", vmin=vmin, vmax=vmax, extent=[0, 99, 0, 8])
    a.set_xticks(tkk); a.set_xticklabels(["200", "1000"]); a.set_xlabel(r"$\Delta t$ (ps)"); a.set_yticks([0, 4, 8] if j == 0 else [])
    if j == 0: a.set_ylabel("row in window"); pc = a
d = fig.add_subplot(gs[1, 0:2])
for msk, i_, col, nm, mk in groups: d.plot(t, W[msk].mean((0, 1)), mk, ms=3.5, color=col, alpha=.5); d.plot(t, kww(t, *fits[i_, :3]), "-", color=col, lw=2, label=nm)
d.set_xscale("log"); d.set_xlabel(r"delay $\Delta t$ (ps)"); d.set_ylabel(r"$g_2-1$"); d.legend(loc="lower left")
e = fig.add_subplot(gs[1, 2:4])
for msk, i_, col, nm, mk in groups: e.errorbar(fits[i_, 0], fits[i_, 1], xerr=fits[i_, 3], yerr=fits[i_, 4], fmt=mk, color=col, mec="k", mew=.8, ms=13, capsize=3, label=nm)
e.plot(fa[0], fa[1], "D", color="0.5", mec="k", mew=.8, ms=11, label="all patches"); e.plot(TAU_REF, BETA_REF, "*", color="k", ms=20, label="reference")
e.set_xlabel(r"KWW $\tau$ (ps)"); e.set_ylabel(r"KWW $\beta$"); e.set_xlim(370, 560); e.set_ylim(0.60, 0.80); e.legend(loc="upper right", fontsize=15, handletextpad=.3, borderaxespad=.2)
f = fig.add_subplot(gs[1, 4:6]); bins = np.linspace(np.percentile(longd, .5), np.percentile(longd, 99.5), 50)
for c, col, nm in [(0, C_FAST, "fast"), (1, C_SLOW, "slow")]: f.hist(longd[lab == c], bins, color=col, alpha=.6, density=True, label=nm)
f.xaxis.set_major_locator(MaxNLocator(4)); f.set_xlabel(r"long-delay $g_2-1$"); f.set_ylabel("density"); f.set_ylim(top=f.get_ylim()[1] * 1.25); f.legend(loc="upper right")
letters(fig, [(pa, "a", 0), (b, "b", 0), (pc, "c", 0), (d, "d", 1), (e, "e", 1), (f, "f", 1)]); save(fig, "ecm_md_results.png")

# Figure 7: TDA versus CAE
from sklearn.metrics import roc_auc_score
Cc = np.load("results/ECM_MD/md_cae_clusters.npz"); labC, fitC = Cc["lab"], Cc["fit"]; fitT = S1["fit"]
kM = pd.read_csv("results/ECM_MD/md_descriptor_kww.csv"); g2k = kM[kM.method == "age-averaged g2, k-means"]
# Figure 7d uses the timings reported in the paper (one idle CPU core); set PAPER_COST = False to use those of your own run of notebook 03
PAPER_COST = True
cost = pd.read_csv("results/ECM_MD/md_cost_paper.csv" if PAPER_COST else "results/ECM_MD/md_cost.csv", index_col=0); KP = np.load("results/ECM_MD/md_window_kww.npz")["KP"]
props = [np.log10(KP[:, 0]), KP[:, 1], W[:, :, :3].mean((1, 2)), W[:, :, -15:].mean((1, 2))]
fig = plt.figure(figsize=(22, 12)); gs = fig.add_gridspec(2, 2, hspace=.35, wspace=.42)
a = fig.add_subplot(gs[0, 0])
for c, col, nm, mk in [(0, C_FAST, "CAE fast", "o"), (1, C_SLOW, "CAE slow", "s")]:
    a.plot(t, W[labC == c].mean((0, 1)), mk, ms=4, color=col, alpha=.5); a.plot(t, kww(t, *fitC[c, :3]), "-", color=col, lw=2.4, label=nm)
for c, col, nm in [(0, C_FAST, "TDA fast"), (1, C_SLOW, "TDA slow")]: a.plot(t, kww(t, *fitT[c, :3]), "--", color=col, lw=2, label=nm)
a.set_xscale("log"); a.set_xlabel(r"delay $\Delta t$ (ps)"); a.set_ylabel(r"$g_2-1$"); a.legend(loc="lower left")
b = fig.add_subplot(gs[0, 1])
for nm, Fm in [("TDA", fitT), ("CAE", fitC)]:
    for i, mk, cc in [(0, "o", C_FAST), (1, "s", C_SLOW)]:
        kw = dict(color=cc, mec="k", mew=.8) if nm == "TDA" else dict(color="w", mec=C_CAE, mew=2)
        b.errorbar(Fm[i, 0], Fm[i, 1], xerr=Fm[i, 3], yerr=Fm[i, 4], fmt=mk, ms=13, capsize=3, label=f"{nm} {'fast' if i == 0 else 'slow'}", **kw)
b.plot(g2k.tau.values[0], g2k.beta.values[0], "o", color="#9ecae1", mec="k", mew=.8, ms=11, label=r"$g_2$ k-means fast")
b.plot(g2k.tau.values[1], g2k.beta.values[1], "s", color="#9ecae1", mec="k", mew=.8, ms=11, label=r"$g_2$ k-means slow")
b.plot(fa[0], fa[1], "D", color="0.5", mec="k", mew=.8, ms=11, label="all patches"); b.plot(TAU_REF, BETA_REF, "*", color="k", ms=22, label="reference")
b.set_xlabel(r"KWW $\tau$ (ps)"); b.set_ylabel(r"KWW $\beta$"); b.set_xlim(290, 580); b.set_ylim(0.58, 0.95); b.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=15)
c_ = fig.add_subplot(gs[1, 0]); xx = np.arange(4); wd = .36
c_.bar(xx - wd / 2, [roc_auc_score(lab == 1, v) for v in props], wd, color=C_SLOW, label="TDA"); c_.bar(xx + wd / 2, [roc_auc_score(labC == 1, v) for v in props], wd, color=C_CAE, label="CAE")
c_.axhline(.5, color="0.4", ls=":", lw=1.5); c_.set_xticks(xx); c_.set_xticklabels([r"$\log_{10}\tau$", r"$\beta$", "short-delay\namplitude", "long-delay\nlevel"], fontsize=17)
c_.set_ylabel("AUC (slow vs. fast)"); c_.set_ylim(0, 1.18); c_.legend(loc="upper left", ncol=2)
d = fig.add_subplot(gs[1, 1]); left = np.zeros(2)
for nm, col in [("descriptor (s)", "#bdbdbd"), ("PCA (s)", "#737373"), ("consensus Ward (s)", "#252525")]:
    v = [cost.loc["TDA", nm], cost.loc["CAE", nm]]; d.barh([1, 0], v, left=left, color=col, height=.5, label=nm.replace(" (s)", "")); left += np.array(v)
for y, tot in zip([1, 0], left): d.text(tot + 25, y, f"{tot/60:.1f} min", va="center", fontsize=17)
d.set_yticks([1, 0]); d.set_yticklabels(["TDA", "CAE"]); d.set_xlabel("wall-clock time on one CPU core (s)"); d.set_xlim(0, left.max() * 1.25); d.set_ylim(-.6, 2.0); d.legend(loc="upper right", ncol=3, fontsize=15)
letters(fig, [(a, "a", 0), (b, "b", 0), (c_, "c", 1), (d, "d", 1)]); save(fig, "ecm_md_cae_comparison.png")

# SI Figures S2 and S4: selection of the number of clusters and consensus confidence
def kpanel(axd, axc, L, ks, crit):
    dendrogram(L, ax=axd, truncate_mode="lastp", p=30, no_labels=True, color_threshold=0, above_threshold_color="0.3"); axd.set_ylabel("merge distance")
    h = L[-15:, 2]; kg = max(int((15 - np.arange(14))[np.argmax(np.diff(h))]), 2); axd.axhline(0.5 * (L[-kg, 2] + L[-kg + 1, 2]), color=C_SLOW, ls="--", lw=1.5)
    for j, (nm, col, fn) in enumerate([("silhouette", "#1b9e77", np.nanargmax), ("CH / max", "#7570b3", np.nanargmax), ("DB / max", "#d95f02", np.nanargmin)]):
        y = crit[:, j] / (1 if j == 0 else np.nanmax(crit[:, j])); axc.plot(ks, y, "o-", ms=5, lw=1.8, color=col, label=nm); i = fn(crit[:, j]); axc.plot(ks[i], y[i], "o", ms=15, mfc="none", mec=col, mew=2)
    axc.set_xlabel(r"number of clusters $k$"); axc.set_ylim(-0.05, 1.45); axc.legend(loc="upper right", fontsize=14)
def conf_panel(a, P1, P2, ari1, ari2):
    bins = np.linspace(0.5, 1, 11)
    a.hist(P1.max(1), bins, alpha=.7, color="0.4", label=f"stage 1 (median ARI {np.median(ari1):.2f})"); a.hist(P2.max(1), bins, alpha=.6, color=C_SLOW, label=f"stage 2 (median ARI {np.median(ari2):.2f})")
    a.set_xlabel("assignment confidence"); a.set_ylabel("patches"); a.set_ylim(top=a.get_ylim()[1] * 1.35); a.legend(loc="upper left", fontsize=15)

fig = plt.figure(figsize=(22, 12)); gs = fig.add_gridspec(2, 4, hspace=.38, wspace=.45); A = [fig.add_subplot(gs[0, i]) for i in range(4)]
kpanel(A[0], A[1], S1["Lnk"], S1["ks"], S1["crit"]); kpanel(A[2], A[3], S2["Lnk2"], S2["ks2"], S2["crit2"])
c_ = fig.add_subplot(gs[1, 0:2]); lg = S1["lag_ps"]; c_.plot(lg, S1["acf"], "o-", ms=4, color="0.3", label="mean ACF")
L_ = np.linspace(100, lg[-1], 100); c_.plot(L_, float(S1["a0"]) * np.exp(-L_ / float(S1["xi"])), "--", lw=2, color=C_SLOW, label=fr"fit, $\xi={float(S1['xi']):.0f}$ ps")
c_.axvspan(0, 100, color="0.9", zorder=0, label="excluded (shared frames)"); c_.axvline(8 * 20, color="k", ls=":", lw=1.5, label="window: 8 rows (160 ps)"); c_.axhline(0, color="0.6", lw=.8)
c_.set_xlabel("aging-time lag (ps)"); c_.set_ylabel("autocorrelation"); c_.set_ylim(-0.15, 1.5); c_.legend(loc="upper right", fontsize=15)
d = fig.add_subplot(gs[1, 2:4]); conf_panel(d, S1["P"], S2["P2"], S1["ari"], S2["ari2"])
letters(fig, [(A[0], "a", 0), (A[2], "b", 0), (c_, "c", 1), (d, "d", 1)]); save(fig, "si_md_k_selection.png")

# SI Figure S3: sensitivity and descriptor comparison
sM = pd.read_csv("results/ECM_MD/md_sensitivity.csv"); aM = pd.read_csv("results/ECM_MD/md_descriptor_auc.csv")
fig = plt.figure(figsize=(22, 13)); gs = fig.add_gridspec(2, 6, hspace=.55, wspace=1.5); top = []
for j, (tst, xl, lg_) in enumerate([("added noise (x residual s.d.)", r"added noise ($\times$ residual s.d.)", False), ("filtration levels", r"filtration levels $L$", True), ("window length (rows)", "window length (rows)", False)]):
    a = fig.add_subplot(gs[0, 2 * j:2 * j + 2]); dd = sM[sM.test == tst]
    if tst.startswith("added"): dd = pd.concat([sM[sM.test == "baseline"], dd])
    if tst == "filtration levels": dd = pd.concat([dd, sM[sM.test == "baseline"].assign(param=201)]).sort_values("param")
    a.plot(dd.param, dd.ARI_vs_baseline, "o-", color="0.3", ms=7, lw=2, label="labels (ARI)"); a.plot(dd.param, dd.abs_spearman_PC1_logtau, "s-", color=C_SLOW, ms=7, lw=2, label=r"PC1 vs.\ $\tau_{1/e}$ ($|\rho|$)" if plt.rcParams["text.usetex"] else r"PC1 vs. $\tau_{1/e}$ ($|\rho|$)")
    if lg_:
        a.set_xscale("log"); tv = sorted(dd.param.unique()); a.xaxis.set_major_locator(FixedLocator(tv)); a.xaxis.set_minor_locator(NullLocator()); a.set_xticklabels([f"{int(v)}" for v in tv])
    a.set_xlabel(xl); a.set_ylim(0, 1.45); a.legend(loc="upper right", fontsize=14)
    if j == 0: a.set_ylabel("agreement")
    top.append(a)
hm = fig.add_subplot(gs[1, 0:4]); cols = [c for c in aM.columns if c.startswith("AUC")]; Mx = aM[cols].values
hm.imshow(Mx, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
hm.set_xticks(range(len(cols))); hm.set_xticklabels([r"$\log_{10}\tau$", r"$\beta$", r"contrast $A$", "short-delay\namplitude", "long-delay\nlevel", "aging\nfluctuation"], fontsize=16)
hm.set_yticks(range(len(aM))); hm.set_yticklabels(["EC, consensus Ward", "EC, k-means", "Betti curves, k-means", r"$g_2$ vector, k-means", "raw pixels, k-means"], fontsize=16)
for i in range(Mx.shape[0]):
    for jj in range(Mx.shape[1]): hm.text(jj, i, f"{Mx[i, jj]:.2f}", ha="center", va="center", fontsize=16, color="w" if abs(Mx[i, jj] - .5) > .3 else "k")
for s in hm.spines.values(): s.set_visible(False)
e = fig.add_subplot(gs[1, 4:6])
for nm, (col, lb) in {"EC (TDA), consensus Ward": ("#d95f0e", "EC, Ward"), "EC (TDA), k-means": ("#fdae6b", "EC, k-means"), "Betti0+Betti1 (TDA), k-means": ("#e6550d", "Betti, k-means"), "age-averaged g2, k-means": ("#3182bd", r"$g_2$, k-means")}.items():
    dd = kM[kM.method == nm]; e.plot(dd.tau, dd.beta, "-", color=col, lw=1.2)
    for _, rw in dd.iterrows(): e.plot(rw.tau, rw.beta, "o" if rw.cluster == "fast" else "s", color=col, ms=11, mec="k", mew=.6)
    e.plot([], [], "-", color=col, lw=3, label=lb)
e.plot(fitC[:, 0], fitC[:, 1], "-", color=C_CAE, lw=1.2); e.plot(fitC[0, 0], fitC[0, 1], "o", color=C_CAE, ms=11, mec="k", mew=.6); e.plot(fitC[1, 0], fitC[1, 1], "s", color=C_CAE, ms=11, mec="k", mew=.6); e.plot([], [], "-", color=C_CAE, lw=3, label="CAE, Ward")
e.plot(TAU_REF, BETA_REF, "*", color="k", ms=20); e.set_xlabel(r"KWW $\tau$ (ps)"); e.set_ylabel(r"KWW $\beta$"); e.set_xlim(290, 580); e.set_ylim(0.6, 1.08)
e.legend(loc="upper left", fontsize=13, ncol=2, handlelength=1.0, columnspacing=.8)
letters(fig, [(top[0], "a", 0), (top[1], "b", 0), (top[2], "c", 0), (hm, "d", 1), (e, "e", 1)]); save(fig, "si_md_sensitivity_descriptors.png")

# ------------------------------------------------------------------ experimental ECM (Figure 8, SI Figure S4)
E1 = np.load("results/ECM_Exp/ecm_exp_stage1.npz"); E2 = np.load("results/ECM_Exp/ecm_exp_stage2.npz"); Ex = np.load("results/ECM_Exp/ecm_exp_figure_data.npz")
Mp = np.load("results/ECM_Exp/ecm_exp_maps.npz"); shp = tuple(Mp["shape"])
fig = plt.figure(figsize=(22, 12)); gs = fig.add_gridspec(2, 4, hspace=.38, wspace=.45); A = [fig.add_subplot(gs[0, i]) for i in range(4)]
kpanel(A[0], A[1], E1["Lnk"], E1["ks"], E1["crit"]); kpanel(A[2], A[3], E2["Lnk"], E2["ks"], E2["crit"])
c_ = fig.add_subplot(gs[1, 1:3]); conf_panel(c_, E1["P"], E2["P"], E1["ari"], E2["ari"])
letters(fig, [(A[0], "a", 0), (A[2], "b", 0), (c_, "c", 1)]); save(fig, "si_exp_k_selection.png")

tR = Ex["t"]; fE = E1["fit"]; fL = E2["fit"]; Zx = Ex["Zsel"]; lZ = Ex["labsel"]
vmin, vmax = np.percentile(Ex["cen"], [1, 99]); nT = len(tR); tkx = [np.argmin(np.abs(tR - v)) for v in (10, 100)]
fig = plt.figure(figsize=(21, 12.5)); gs = fig.add_gridspec(2, 6, hspace=.38, wspace=1.7)
a = fig.add_subplot(gs[0, 0:2])
for c, col in [(0, C_FAST), (1, C_SLOW)]: a.scatter(Zx[lZ == c, 0], Zx[lZ == c, 1], s=3, color=col, alpha=.5, lw=0, rasterized=True)
a.set_xlabel("PC1"); a.set_ylabel("PC2")
sub = gs[0, 2:4].subgridspec(1, 2, wspace=.12)
for j in range(2):
    bb = fig.add_subplot(sub[0, j]); bb.imshow(Ex["cen"][j], aspect="auto", origin="lower", cmap="viridis", vmin=vmin, vmax=vmax, extent=[0, nT, 0, Ex["cen"].shape[1]])
    bb.set_xticks(tkx); bb.set_xticklabels(["10", "100"]); bb.set_xlabel(r"$\Delta t$ (s)"); bb.set_yticks([0, 15, 30] if j == 0 else [])
    if j == 0: bb.set_ylabel("row in window"); pb = bb
c_ = fig.add_subplot(gs[0, 4:6])
for c, col, nm in [(0, C_FAST, "fast (liquid)"), (1, C_SLOW, "slow")]: c_.plot(tR, Ex["gE"][c], "o", ms=4, color=col, alpha=.6); c_.plot(tR, kww(tR, *fE[c, :3]), "-", color=col, lw=2.2, label=nm)
c_.set_xscale("log"); c_.set_xlabel(r"delay $\Delta t$ (s)"); c_.set_ylabel(r"$g_2-1$"); c_.set_ylim(top=c_.get_ylim()[1] * 1.15); c_.legend(loc="upper right")
mp = []
for j, (key, lab_) in enumerate([("fslow", "slow-cluster fraction"), ("longc", r"long-delay $g_2-1$")]):
    m_ = fig.add_subplot(gs[1, 2 * j:2 * j + 2]); im = m_.imshow(Mp[key].reshape(shp), origin="lower", cmap="magma"); m_.set_xticks([]); m_.set_yticks([])
    cb = fig.colorbar(im, ax=m_, fraction=.046, pad=.03); cb.set_label(lab_, fontsize=18); cb.ax.tick_params(labelsize=15)
    for s in m_.spines.values(): s.set_visible(True)
    mp.append(m_)
sub = gs[1, 4:6].subgridspec(1, 2, wspace=.6)
f_ = fig.add_subplot(sub[0, 0])
for c, col, nm in [(0, C_SUB[0], "type 1"), (1, C_SUB[1], "type 2")]: f_.plot(tR, Ex["gL"][c] / fL[c, 2], "o", ms=3, color=col, alpha=.6); f_.plot(tR, kww(tR, *fL[c, :2], 1.0), "-", color=col, lw=2, label=nm)
f_.set_xscale("log"); f_.set_xlabel(r"$\Delta t$ (s)"); f_.set_ylabel(r"$(g_2-1)/A$"); f_.set_ylim(top=0.95); f_.legend(loc="upper right", fontsize=14)
g_ = fig.add_subplot(sub[0, 1])
for ff, col, mk in [(fL[0], C_SUB[0], "s"), (fL[1], C_SUB[1], "s"), (fE[0], C_FAST, "o")]: g_.errorbar(ff[0], ff[1], xerr=ff[3], yerr=ff[4], fmt=mk, color=col, mec="k", mew=.8, ms=11, capsize=3)
g_.plot(95, 0.39, "*", color="k", ms=18); g_.set_xlim(88, 128); g_.set_ylim(0.36, 0.56); g_.set_xlabel(r"$\tau$ (s)"); g_.set_ylabel(r"$\beta$")
g_.text(97.2, 0.372, "liquid avg.", fontsize=13)
for ff, t_ in [(fE[0], "stage 1"), (fL[0], "type 1"), (fL[1], "type 2")]: g_.text(ff[0] + ff[3] + 1.8, ff[1] + 0.004, t_, fontsize=13)
letters(fig, [(a, "a", 0), (pb, "b", 0), (c_, "c", 0), (mp[0], "d", 1), (mp[1], "e", 1), (f_, "f", 1), (g_, "g", 1)]); save(fig, "ecm_exp_results.png")
