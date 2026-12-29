# `results/`

Outputs of the notebooks. They are included so that the figures can be redrawn, and the results inspected, without re-running the analyses or obtaining the raw XPCS and experimental ECM data. Running a notebook overwrites its files. The `.npz` files can be opened with `numpy.load(path)`; the keys are listed below.

## `XPCS/` (written by notebook 01)

| File | Read by | Contents |
|---|---|---|
| `xpcs_tda.npz` | `paper_figures` | `EC` (828 × 201 EC curves), `levels` (thresholds), `keep` (mask of the 900 TTCFs that were retained), `G2` (one-time correlations), `ks`, `J`, `knee` (k-means elbow), `labT` (TDA labels C1-C5 = 0-4, slow to fast), `labA`, `labA900` (AI-NERD labels on the retained and on all TTCFs), `tau` ($1/e$ times), `meanI` (mean intensities), `pE`, `pL` (first two PCs of the EC curves and AI-NERD latents), `sector`, `start`, `dt`, `CT` (contingency table TDA × AI-NERD), `repT`, `repA` (indices of the representative TTCFs of each cluster), `slide` (index of the TTCF in Figure 3) |
| `xpcs_figure_ttcfs.npz` | `paper_figures` | `ids`, `images`: the TTCFs shown in the figures (so that the figures can be drawn without `data/XPCS/`) |
| `xpcs_cluster_table.csv` | | Size, $1/e$ time and median measurement start time of each TDA cluster, with the size and $1/e$ time of the matching AI-NERD cluster |
| `xpcs_descriptor_variants.csv` | | SI Table S2: ARI with the AI-NERD clusters and $\eta^2$ of $\log\tau_{1/e}$ and the mean intensity for six descriptors |
| `xpcs_timing.csv` | | Wall-clock time of the vectorized EC curves, GUDHI EC + Betti curves and k-means, measured in your run of notebook 01 |
| `xpcs_timing_paper.csv` | `paper_figures` | The EC timings reported in the paper (Figure 5d, Table 2); Figure 5d uses this file by default (`PAPER_TIMING = True` in `make_paper_figures.py`) |

## `ECM_MD/` (simulated ECM data)

| File | Written by | Read by | Contents |
|---|---|---|---|
| `md_tda_stage1.npz` | 02 | 03, 04, `paper_figures` | `EC` (31,772 × 201, int16), `levels`, `coords` and `starts` (probe and first aging row of each patch), `WL`, `ST` (window length and step), `xi`, `a0`, `acf`, `lag_ps` (aging-time autocorrelation that sets the window length), `Z`, `cum` (PCA scores and cumulative variance), `lab` (0 = fast, 1 = slow), `P` (fraction of repetitions assigning each patch to each cluster), `runs` (labels of the 20 repetitions), `k`, `votes`, `ari`, `crit`, `ks`, `Lnk` (selection of $k$, ARI between repetitions, linkage of subsample 0), `fit`, `fitall` (KWW fits of the clusters and of all patches), `t_ec`, `t_pca`, `t_cl` (timings) |
| `md_tda_stage2.npz` | 02 | `paper_figures` | Same quantities for the re-clustering of the slow cluster (`idx2` = indices of its patches; keys end in `2`) |
| `md_window_kww.npz` | 02 | 04, `paper_figures` | `KP` (KWW $\tau$, $\beta$, $A$ of every patch), `nrmse`, `tau1e` |
| `md_kww_clusters.csv` | 02 | | KWW parameters (± standard error) of all patches, the two clusters and the two slow sub-populations (SI Table S3) |
| `cae_8x100_best.pth` | 03 (`TRAIN = True`) | 03 | Trained CAE weights (PyTorch state dict) |
| `md_cae_8x100.npz` | 03 | 03, `paper_figures` | `latents` (31,772 × 64), `log` (training log per epoch), `t_train`, `t_epoch`, `t_enc` (timings) |
| `md_cae_clusters.npz` | 03 | `paper_figures` | Consensus Ward clustering of the standardized CAE latents: `Z`, `cum`, `lab`, `P`, `runs`, `k`, `votes`, `ari`, `crit`, `ks`, `Lnk`, `fit`, `t_pca`, `t_cl` (as in `md_tda_stage1.npz`) |
| `md_cost.csv` | 03 | `paper_figures` | Wall-clock time (one CPU core) of descriptor extraction, PCA and consensus Ward clustering for TDA and the CAE, measured in your run of notebook 03 |
| `md_cost_paper.csv` | (reference) | `paper_figures` | The same timings as reported in the paper (Table 2, Figure 7d), measured on one idle core; Figure 7d uses this file by default (`PAPER_COST = True` in `make_paper_figures.py`) |
| `md_sensitivity.csv` | 04 | `paper_figures` | ARI and Spearman correlation versus added noise, number of thresholds and window length |
| `md_descriptor_kww.csv` | 04 | `paper_figures` | KWW parameters of the k-means ($k=2$) clusters of each descriptor (EC, Betti, $g_2$, raw pixels) |
| `md_descriptor_auc.csv` | 04 | `paper_figures` | AUC of the slow-versus-fast labels of each descriptor for six patch properties |
| `md_regression.csv` | 04 | | Cross-validated $R^2$ of per-patch $\log\tau$ and $\beta$ on each descriptor (SI Table S4) |

## `ECM_Exp/` (written by notebook 05)

| File | Read by | Contents |
|---|---|---|
| `ecm_exp_stage1.npz` | `paper_figures` | First stage (37,210 patches): `EC`, `levels`, `coords`, `starts`, `WL`, `ST`, `Z`, `cum`, `lab` (0 = liquid/fast, 1 = crystal-containing/slow), `P`, `runs`, `k`, `votes`, `ari`, `fit`, `crit`, `ks`, `Lnk`, `t_ec`, `t_cl` (as in `md_tda_stage1.npz`) |
| `ecm_exp_stage2.npz` | `paper_figures` | Re-clustering of the liquid patches: `idxL` (indices of the liquid patches), `Z`, `cum`, `lab`, `P`, `runs`, `k`, `votes`, `ari`, `fit`, `crit`, `ks`, `Lnk`, `t_cl` |
| `ecm_exp_maps.npz` | `paper_figures` | `fslow` (fraction of slow-cluster patches per probe), `longc`, `shortc` (mean TTCF over the longest and shortest delays per probe), `shape` (61 × 61) |
| `ecm_exp_figure_data.npz` | `paper_figures` | `t` (delays), `Zsel`, `labsel` (PCA scores and labels of the patches shown in Figure 8a), `cen` (centroid patches), `gE`, `gL` (cluster-level $g_2-1$ of both stages) |
| `ecm_exp_kww.csv` | | KWW parameters (± standard error) of the clusters of both stages (SI Table S5) |
