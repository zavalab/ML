# `results/`

Intermediate results written by the notebooks and read by later ones. They are included so that each notebook can be run on its own; rerunning a notebook overwrites its files.

| File | Written by | Read by | Contents |
|---|---|---|---|
| `adam_sgd.npz` | `01_VI_PCML_Microkinetic_Model.ipynb` | `02_...Sequential_SAA.ipynb` | Adam-SGD solution: `mu`, `s` (variational mean and log standard deviation of $[k_1,k_2,k_3,k_4]$); initial point `mu0`, `s0`; per-epoch history `hist_mu`, `hist_s` (shape `[1000, 4]`) and stochastic epoch loss `hist_loss`; `seconds` (computing time, excluding compilation); `n_updates`; settings `n_samples`, `lr`, `n_epochs` |
| `vi_posteriors.npz` | `02_...Sequential_SAA.ipynb` | `03_NODE_vs_VI_PCML.ipynb` | Posterior mean and standard deviation of the rate constants for each optimizer: `tr_saa_mu`, `tr_saa_sd`, `adam_saa_mu`, `adam_saa_sd`, `adam_sgd_mu`, `adam_sgd_sd` |
| `figure_data/` | `02`, `03`, `05`, `06`, `07` | `paper_figures/*.py` | Curves plotted in the figures of the paper |
| `optimizer_summary.json` | `02_...Sequential_SAA.ipynb` | – | Entries of Table 2 for each optimizer: iterations, termination, computing time (s), audit objective (mean and Monte Carlo standard error); for TR-SAA also the numbers of objective/gradient and Gauss-Newton evaluations |
| `cstr_results.json` | `05_CSTR_Hybrid_VI_PCML.ipynb` | – | CSTR case study: posterior median, 90% interval, coefficient of variation and truth of $b$ and $c$ for the PCML model (point-estimated NN and full VI), the Arrhenius-only model, and the reference model; audit objectives; held-out RMSE, 90%-band coverage and width (interpolation and extrapolation) for all four models; energy-material balance violation of each NODE member; TR-SAA iterations, times and stage summaries |
| `membrane_results.json` | `06_Membrane_Fouling_VI_PCML.ipynb` | – | Membrane case study: posterior summaries of $R_m$, $\gamma$, $B$ for the PCML, constant-$\alpha$ and reference models; audit objectives; held-out RMSE, coverage and width; fractions of predicted trajectories with rising flux or negative permeate concentration; TR-SAA iterations, times and stage summaries |
| `vle_results.json` | `07_VLE_VI_PCML.ipynb` | – | VLE case study: posteriors of the Antoine constants for all models; held-out RMSE, coverage and width of the temperature and vapor-composition bands and azeotropic composition (median and 90% interval) at each held-out pressure; TR-SAA iterations, times, stage summaries and audit objectives |
| `supplementary_checks.txt` | `supplementary_checks.py` | – | Log of the two supplementary checks (Adam-SGD time breakdown; Laplace correlation of the Antoine constants) |
| `vle_seeds.json` | `07_VLE_VI_PCML.ipynb` | – | Six noise realizations of the VLE study (seeds 31-36): Antoine-constant intervals, azeotrope errors and intervals, and temperature coverage for the PCML (both variants) and reference models, with aggregate counts |

Notebooks 05, 06 and 07 are self-contained: their JSON files are written for reference only. Load an `.npz` file with `np.load("results/adam_sgd.npz")`; the standard deviations are `np.exp(s)`.
