# `paper_figures/`

Scripts that draw the data figures of the paper and the Supporting Information (SI) from the files in `results/` and the simulated ECM data in `data/ECM_MD/`.

```bash
# from the repository root
python paper_figures/make_paper_figures.py               # LaTeX text rendering if latex and dvipng are available
python paper_figures/make_paper_figures.py --no-usetex   # matplotlib mathtext (no LaTeX installation needed)
python paper_figures/make_paper_figures.py --out myfigs  # another output folder (default: figures/)
```

| File | Paper item | Content |
|---|---|---|
| `ecm_md_ttcf_prep.png` | Figure 1 | Simulated ECM data preparation: rectangular TTCF on the linear delay grid, after logarithmic resampling and clipping, delay profiles of three aging rows, one $8\times100$ window |
| `tda_concept.png` | Figure 3 | One XPCS TTCF, the same image as a manifold with one filtration threshold, and its EC curve with sublevel-set insets |
| `xpcs_overview.png` | Figure 4 | XPCS: representative TTCFs, cluster of each TTCF over sector and start time, PCA of the EC curves, kneedle elbow |
| `xpcs_clusters.png` | Figure 5 | XPCS: the two most representative TTCFs of clusters C1-C5, one-time correlations of the TDA and AI-NERD clusters, wall-clock time |
| `ecm_md_results.png` | Figure 6 | Simulated ECM: EC curves, PCA, centroid patches, cluster-level $g_2-1$ with KWW fits for both stages, AUC of patch properties |
| `ecm_md_cae_comparison.png` | Figure 7 | Simulated ECM: KWW fits of the CAE clusters, $\tau$-$\beta$ of all groupings, AUC of TDA and CAE labels, wall-clock cost |
| `ecm_exp_results.png` | Figure 8 | Experimental ECM: PCA, centroid patches, KWW fits, slow-cluster fraction and long-delay correlation on the probe grid, re-clustering of the liquid |
| `si_xpcs_ainerd_comparison.png` | SI Figure S1 | XPCS: representative TTCFs of the AI-NERD clusters A1-A5, their sector/start-time map, contingency table with C1-C5 |
| `si_md_k_selection.png` | SI Figure S2 | Simulated ECM: dendrograms and internal criteria for both stages, aging-time autocorrelation and window length, consensus confidence |
| `si_md_sensitivity_descriptors.png` | SI Figure S3 | Simulated ECM: sensitivity to noise, number of thresholds and window length; AUC and KWW parameters of other descriptors |
| `si_exp_k_selection.png` | SI Figure S4 | Experimental ECM: dendrograms and internal criteria for both stages, consensus confidence |

Figure 2 (variance map and region-averaged TTCFs of the experimental nanowire) was provided by the experimental collaborators and is not drawn here.

`paper_style.py` holds the shared matplotlib settings (serif fonts; axis labels 20 pt, tick labels 18 pt, titles 24 pt; LaTeX text when available) and the color palettes. Panel (a) of `ecm_md_ttcf_prep.png` needs the optional file `data/ECM_MD/rect_data.npy` (TTCFs on the linear delay grid, not included). Without it, the figure is drawn with the other three panels.
