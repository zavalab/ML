# TDA_Spectro: Topological Data Analysis for Complex Correlation Spectroscopy Data

## Fast, Training-Free Analysis of Two-Time Correlation Functions using Euler Characteristic Curves

This repository contains the source code, notebooks, processed results and the simulated dataset needed to reproduce the analyses of the accompanying manuscript. In that manuscript, topological data analysis (TDA) is used to analyze two-time correlation functions (TTCFs) from X-ray photon correlation spectroscopy (XPCS) and electron correlation microscopy (ECM).

Author: Angan Mukherjee (amukherjee43@wisc.edu)

## Publication

This repository consists of scripts and notebooks for all analyses discussed in the research paper:

**Mukherjee, A.**, Kung, P.-C., Annamareddy, A., Morgan, D., Voyles, P. M., and Zavala, V. M. "Topological Data Analysis for Complex Correlation Spectroscopy Data", *npj Computational Materials* (2026, in preparation).

<!-- DOI and preprint links to be added upon publication -->

## Repository Overview

Correlation spectroscopy techniques such as XPCS and ECM measure how a material's structure decorrelates in time. They summarize these dynamics as TTCFs, which are images of the correlation between every pair of measurement times. Modern detectors and simulations produce thousands to tens of thousands of TTCFs per experiment. Some of them show non-equilibrium, heterogeneous or intermittent dynamics that ensemble averages and Kohlrausch-Williams-Watts (KWW) fits of averaged data hide. Deep learning methods, such as autoencoders, can find structure in such data, but they need training (often on GPUs), careful tuning and large training sets.

This repository implements a **training-free** alternative. Each TTCF (or each moving window of a TTCF) is treated as a function on a 2D grid and summarized by the **Euler characteristic (EC) curve** of its sublevel-set filtration. The EC curve counts the connected components minus the holes of the set of pixels below a threshold, over a sweep of thresholds. It reduces a high-dimensional image to a short curve (201 values) that encodes the morphology of the correlated regions, such as bands, fringes, blocks and residual long-time correlation. The EC curves are then reduced with principal component analysis (PCA) and clustered. The relaxation dynamics of each cluster are then characterized by KWW fits of the cluster-averaged correlation.

The workflow is applied to three case studies of increasing noise and complexity:

1. **XPCS benchmark (AI-NERD).** 828 TTCFs of a colloidal suspension after cessation of shear. The EC curves are clustered with k-means and compared with the clusters of the AI-NERD autoencoder (Horwath *et al.*, *Nat. Commun.* 2024).
2. **Simulated ECM data (molecular dynamics of a CuZr supercooled liquid).** 31,772 moving-window patches ($8\times100$ pixels) from 169 probe positions. Clustering uses a consensus Ward procedure in two stages, with KWW fits of each cluster. The results are compared with a convolutional autoencoder (CAE) trained on the same patches, and a sensitivity analysis is included.
3. **Experimental ECM data (Pt-based metallic supercooled-liquid nanowire).** 37,210 patches from 3,721 probe positions. A first stage separates crystal-containing from liquid regions, and a second stage re-clusters the liquid patches.

All computations run on CPUs; no GPU is needed at any stage.

## Contents

```
TDA_Spectro/
├── README.md                                   # this file
├── LICENSE                                     # MIT license
├── requirements.txt                            # Python dependencies (tested versions)
├── tda_ccs/                                    # small Python package used by all notebooks
│   ├── __init__.py
│   ├── preprocessing.py                        # percentile clipping, moving windows, aging-time correlation length
│   ├── ec.py                                   # vectorized EC curves; GUDHI reference EC and Betti curves
│   ├── clustering.py                           # PCA, k-means elbow, Ward majority vote, consensus Ward, cluster ordering
│   ├── kww.py                                  # KWW model and fit, 1/e time, one-time correlation
│   └── cae.py                                  # convolutional autoencoder baseline (PyTorch)
├── 01_XPCS_TDA_vs_AI-NERD.ipynb                # case study 1
├── 02_ECM_MD_TDA_Consensus_Ward.ipynb          # case study 2: TDA workflow
├── 03_ECM_MD_CAE_Baseline.ipynb                # case study 2: CAE baseline and computational cost
├── 04_ECM_MD_Sensitivity_and_Descriptors.ipynb # case study 2: sensitivity and other descriptors
├── 05_ECM_Experiments_TDA.ipynb                # case study 3
├── data/                                       # input data (see data/README.md)
│   ├── README.md
│   ├── XPCS/                                   # AI-NERD benchmark files (not redistributed)
│   ├── ECM_MD/                                 # simulated ECM TTCFs (included)
│   └── ECM_Exp/                                # experimental ECM delays (included); raw TTCFs on request
├── results/                                    # outputs of the notebooks (see results/README.md)
│   ├── XPCS/
│   ├── ECM_MD/
│   └── ECM_Exp/
└── paper_figures/                              # scripts that draw the data figures of the paper and SI
    ├── README.md
    ├── paper_style.py
    └── make_paper_figures.py
```

## Notebooks

Run all notebooks from the repository root. Each notebook adds the root to `sys.path` so that `tda_ccs` can be imported without installation. The runtimes below include all steps of each notebook. Notebooks 01, 02, 04 and 05 were run one after another on a laptop (MacBook Pro 2018, 2.6 GHz Intel Core i7, in a Linux virtual machine) with all numerical libraries limited to one thread; notebook 03, which needs PyTorch, was run on a cloud virtual machine (Intel Xeon, 2.3 GHz).

| Notebook | What it does | Paper items | Reads | Writes (`results/`) | Runtime |
|---|---|---|---|---|---|
| `01_XPCS_TDA_vs_AI-NERD.ipynb` | EC curves of 828 XPCS TTCFs (checked against GUDHI); k-means with kneedle elbow ($k=5$); comparison with the AI-NERD clusters; descriptor variants | Sec. 4.1; Figs. 3-5; SI Fig. S1, Table S2 | `data/XPCS/*` | `XPCS/xpcs_tda.npz`, `xpcs_figure_ttcfs.npz`, `xpcs_cluster_table.csv`, `xpcs_descriptor_variants.csv`, `xpcs_timing.csv` | ~2 min |
| `02_ECM_MD_TDA_Consensus_Ward.ipynb` | Window length from the aging-time correlation; EC curves of 31,772 patches; PCA; two-stage consensus Ward clustering; cluster and per-patch KWW fits; AUC of patch properties | Sec. 4.2; Figs. 1, 6; SI Fig. S2, Table S3 | `data/ECM_MD/*` | `ECM_MD/md_tda_stage1.npz`, `md_tda_stage2.npz`, `md_window_kww.npz`, `md_kww_clusters.csv` | ~11 min |
| `03_ECM_MD_CAE_Baseline.ipynb` | CAE on the same patches (loads trained weights by default); consensus Ward on the CAE latents; AUC comparison; wall-clock cost of TDA vs. CAE | Sec. 4.2, 4.4; Fig. 7; Table 2 | `data/ECM_MD/*`, results of 02 | `ECM_MD/md_cae_8x100.npz`, `md_cae_clusters.npz`, `md_cost.csv` | ~6 min (`TRAIN = False`); ~25 min with `TRAIN = True` |
| `04_ECM_MD_Sensitivity_and_Descriptors.ipynb` | Sensitivity to noise, number of thresholds, clipping percentile and window length; k-means on EC, Betti, $g_2$ and raw-pixel descriptors; regression of per-patch KWW parameters | SI Fig. S3, Tables S3-S4 | `data/ECM_MD/*`, results of 02 | `ECM_MD/md_sensitivity.csv`, `md_descriptor_kww.csv`, `md_descriptor_auc.csv`, `md_regression.csv` | ~8 min |
| `05_ECM_Experiments_TDA.ipynb` | EC curves of 37,210 experimental patches; consensus Ward: crystal-containing vs. liquid, then re-clustering of the liquid; maps and KWW fits | Sec. 4.3; Fig. 8; SI Fig. S4, Table S5 | `data/ECM_Exp/*` | `ECM_Exp/ecm_exp_stage1.npz`, `ecm_exp_stage2.npz`, `ecm_exp_maps.npz`, `ecm_exp_figure_data.npz`, `ecm_exp_kww.csv` | ~9 min |

### Run order

```
01  (independent)
02  ->  03, 04
05  (independent)
```

Notebooks 03 and 04 read the EC curves, PCA scores and cluster labels written by 02. The processed results of all notebooks are already included in `results/`. As a result, each notebook can be inspected, and the figures can be redrawn, without running anything first.

## Installation

The code was tested with Python 3.10 and 3.13 on macOS and Linux, CPU only.

```bash
git clone https://github.com/zavalab/ML.git
cd ML/TDA_Spectro
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
jupyter lab
```

`gudhi` is used only to verify the vectorized EC curves and to compute Betti curves; `torch` is needed only for notebook 03.

## Data

See [`data/README.md`](data/README.md) for the layout, shapes and sources of all input files. In short:

- **Simulated ECM data** (`data/ECM_MD/`, 25.8 MB) are included.
- **XPCS data** are from the AI-NERD study (Horwath *et al.*, *Nat. Commun.* 15, 5945, 2024) and are not redistributed. Obtain them from the original authors and place them in `data/XPCS/`. The EC curves, labels and the TTCFs shown in the figures are included in `results/XPCS/`.
- **Experimental ECM TTCFs** (377 MB) exceed GitHub's file-size limit and are available from the authors on reasonable request. The delays, and all derived results needed for the figures, are included.

## Figures

After the notebooks have been run (or with the included `results/`), the data figures of the paper and SI can be redrawn with

```bash
python paper_figures/make_paper_figures.py              # LaTeX text rendering if latex and dvipng are installed
python paper_figures/make_paper_figures.py --no-usetex  # matplotlib mathtext instead
```

The figures are written to `figures/` (not tracked by Git). See [`paper_figures/README.md`](paper_figures/README.md) for the list of figures. Figure 2 of the paper (experimental variance map and region-averaged TTCFs) was provided by the experimental collaborators and is not generated here.

## Key Results

| Case study | Descriptor + clustering | Result |
|---|---|---|
| XPCS (828 TTCFs) | EC curves + k-means, $k=5$ (elbow) | Clusters C1-C5 with $\tau_{1/e}$ = 28.9, 18.6, 7.6, 6.6 and 0.6 s, ordered in time after shear cessation; EC computation 7 s for all TTCFs on one CPU core vs. about 45 min of GPU training for AI-NERD |
| Simulated ECM (31,772 patches) | EC curves + consensus Ward | Fast cluster $\tau=392$ ps, $\beta=0.74$; slow cluster $\tau=447$ ps, $\beta=0.65$; re-clustering of the slow cluster isolates a population with $\tau=529$ ps, $\beta=0.63$ (ensemble reference $\tau=411$ ps, $\beta=0.68$) |
| Simulated ECM, CAE baseline | CAE latents + the same consensus Ward | $\tau=346$ and 543 ps, $\beta=0.63$ and 0.92; ARI with the TDA partition 0.009 |
| Simulated ECM, cost (same CPU core) | | TDA about 3 min in total vs. about 20 min for the CAE |
| Experimental ECM (37,210 patches) | EC curves + consensus Ward | Liquid ($\tau=108$ s, $\beta=0.47$) vs. crystal-containing patches; two liquid sub-populations with similar $\tau$ and $\beta=0.51$ vs. 0.41 |

## Reproducibility

- **Random seeds.** k-means for XPCS: `random_state=0`; consensus Ward subsamples: seeds 0-19; CAE: seed 2025 (90/10 train/validation split, one CPU thread); noise in the sensitivity analysis: seed 7; gradient boosting and k-means in notebook 04: seed 0; patches sampled for the figures: seed 1.
- **Timings.** Wall-clock times depend on the hardware and on other load. The TDA timings in the paper were measured on one core of the laptop described above (notebooks 01, 02 and 05). The comparison of TDA and the CAE (Table 2 values marked $a$, Figure 7d) was timed on one idle core of the cloud machine used to train the CAE, so that both workflows run on the same hardware; these timings are stored in `results/ECM_MD/md_cost_paper.csv`, and the EC timings of Figure 5d in `results/XPCS/xpcs_timing_paper.csv`. The figure script uses both files by default. Your own run of notebook 03 writes its timings to `results/ECM_MD/md_cost.csv` (in our re-run on a busier cloud machine, about 4 and 26 min instead of 3.0 and 20.5 min, with the same ratio of about 7).
- **Exactness.** The vectorized EC curves are identical to those computed with GUDHI cubical complexes for all XPCS TTCFs, and this is asserted in notebook 01. Clustering, PCA and KWW fits are deterministic given the seeds; the re-executed notebooks reproduce all cluster sizes, KWW parameters, ARIs and AUCs reported in the paper.
- **CAE.** Notebook 03 loads the trained weights in `results/ECM_MD/cae_8x100_best.pth` by default. Setting `TRAIN = True` retrains the CAE (about 18 min on one CPU core). The retrained weights, and therefore the CAE clusters, can differ slightly across PyTorch versions and hardware.
- **Precision.** The simulated TTCFs are stored in single precision. The EC curves differ from those computed from the double-precision original by one unit at one threshold in one of the 31,772 patches.

## Notes and Limitations

- The partition of the simulated ECM patches is not sharp. About half of the patches are assigned to the same cluster in at least 90% of the consensus repetitions, and the median ARI between repetitions is 0.21. The EC curves of these patches vary along a continuum. The consensus procedure and the per-patch confidence are reported for this reason.
- The TDA and AI-NERD clusterings of the XPCS data agree only weakly (ARI = 0.07). The AI-NERD latent vectors mainly encode the mean intensity of a TTCF, whereas the EC curves also encode the morphology of the correlated regions. Notebook 01 quantifies this.
- The AI-NERD clusters were obtained with an unseeded k-means. The cluster sizes reproduced here from the published latent vectors (23, 115, 229, 261, 272) are close to, but not identical with, the published ones (23, 115, 244, 257, 261).
- The patches of the experimental data span delays of at most 538 s. The fitted relaxation time of the crystal-containing cluster is therefore a lower bound.
- The clusters are characterized by their relaxation dynamics. They are not attributed to specific atomic-scale relaxation mechanisms, which would require an analysis of the atomic trajectories.

## BibTeX

```bibtex
@article{mukherjee2026tdaccs,
  title   = {{Topological data analysis for complex correlation spectroscopy data}},
  author  = {Mukherjee, Angan and Kung, Po-Cheng and Annamareddy, Ajay and Morgan, Dane and Voyles, Paul M. and Zavala, Victor M.},
  journal = {npj Computational Materials},
  year    = {2026},
  note    = {In preparation}
}
```

Please also cite the AI-NERD study if you use the XPCS benchmark:

```bibtex
@article{horwath2024ainerd,
  title   = {{AI-NERD: Elucidation of relaxation dynamics beyond equilibrium through AI-informed X-ray photon correlation spectroscopy}},
  author  = {Horwath, James P. and Lin, Xiao-Min and He, Hongrui and Zhang, Qingteng and Dufresne, Eric M. and Chu, Miaoqi and Sankaranarayanan, Subramanian K. R. S. and Chen, Wei and Narayanan, Suresh and Cherukara, Mathew J.},
  journal = {Nature Communications},
  volume  = {15},
  pages   = {5945},
  year    = {2024},
  doi     = {10.1038/s41467-024-49381-z}
}
```

## Acknowledgments

This work was supported by the National Science Foundation through the University of Wisconsin Materials Research Science and Engineering Center (UW MRSEC, DMR-2309000). We thank J. P. Horwath and co-workers for making the AI-NERD data and code publicly available.

## Authors

Angan Mukherjee, Po-Cheng Kung, Ajay Annamareddy, Dane Morgan, Paul M. Voyles, and Victor M. Zavala

## Contact

For questions about the code, please open an issue or contact Angan Mukherjee (amukherjee43@wisc.edu). Requests for the experimental ECM data should be addressed to the corresponding authors.
