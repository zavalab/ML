# Mapping Between the Manuscript and the Code

| Manuscript item | Produced by |
|---|---|
| Figure 1 (workflow) | schematic; no script |
| Figures 2-4, S1-S3 (descriptor screening) | `scripts/extract_features.py` on the 10-protein screening subset; plots from `protein_tda.plotting` |
| Figures 5-6 (qualitative surface comparisons) | per-vertex propensities from `scripts/evaluate_all_vertices.py`, rendered in PyMOL |
| Figure 7 (test ROC curves) | `scripts/make_figures.py` -> `roc_test_weighted` |
| Figure 8 (AUC versus cost) | `scripts/make_figures.py` -> `auc_vs_cost` |
| Table 3 (descriptor-set comparison) | `scripts/collect_results.py` |
| Table S1 (implementation details) | `protein_tda/config.py` |
| Table S2 (selected configurations) | `results/<run>/summary.json`, `config_selection.csv` |
| Table S3 (evaluation modes) | `scripts/evaluate_all_vertices.py` with `--tda-fraction 1.0` versus the default |
| Table S4 (paired statistics) | `scripts/paired_statistics.py` |
| Figure S4 (mean weighted EC functions) | `ec_weighted` arrays of the feature files |
| Figure S5 (PCA of the weighted descriptors) | `DescriptorBuilder.variance_table()` and `protein_tda.plotting.plot_pca_projection` |
| Figure S6 (validation curves) | `scripts/make_figures.py` -> `val_auc_training` |
| Figure S7 (per-protein AUC distributions) | `scripts/make_figures.py` -> `per_protein_auc_box` |
| Figure S8 (example-protein ROC curves) | `per_protein_test_auc.csv` and the per-vertex scores of the example proteins |

## Pipeline in order

1. **Surfaces.** The protein surface CSV files provide the local point clouds, the
   chemical features, and the interface labels (`docs/data_prep.md`).
2. **Descriptors.** `scripts/extract_features.py` computes, for every patch center,
   the EC function of the unweighted alpha complex, the EC functions of the three
   chemically weighted alpha complexes, and the cumulative radial chemical averages.
3. **Projection.** `scripts/train_nn.py` standardizes each block, fits a PCA on the
   training patches only, and retains the components reaching 90% of the cumulative
   variance.
4. **Model selection.** The same script evaluates the configuration grid and selects
   the configuration and the training epoch on the validation proteins, then retrains
   with five random seeds.
5. **Evaluation.** `scripts/evaluate_all_vertices.py` scores every surface vertex of
   every test protein with the ensemble and reports per-protein AUC, average
   precision, and preprocessing time.
6. **Reporting.** `scripts/collect_results.py`, `scripts/paired_statistics.py`, and
   `scripts/make_figures.py` produce the tables and figures.

## Benchmarks

MaSIF-site and dMaSIF-site were run from their public implementations with their
default settings on the same train/test split; their accuracy and cost appear in
Table 3 of the manuscript and in `BASELINES` of `scripts/make_figures.py`. Their
training code is not redistributed here.
