# VI-PCML: Simultaneous Estimation and Uncertainty Quantification for Physics-Constrained Machine Learning using Variational Inference

This repository contains the code and data needed to reproduce the results of the paper

> A. Mukherjee and V. M. Zavala, *Simultaneous Estimation and Uncertainty Quantification for Physics-Constrained Machine Learning using Variational Inference*, Computers & Chemical Engineering (under review), 2026.

**VI-PCML** estimates the parameters of a physics-constrained machine learning (PCML) model **and** their uncertainty in a single optimization problem. The physics is imposed as a hard constraint in the forward pass (every sampled parameter vector is propagated through the governing differential equations), and variational inference (VI) approximates the Bayesian posterior of the parameters by minimizing the reverse Kullback-Leibler (KL) divergence. Because VI replaces sampling (MCMC) with optimization, it can exploit the full machinery of nonlinear programming. In particular, we show that a **second-order trust-region method applied to a sequential sample average approximation (TR-SAA)** of the VI objective converges to a verifiable stationary point in far fewer iterations and less computing time than first-order Adam (for the MKM, 55 versus 3,000 iterations and about 27 times less computing time on the same sample banks).

Four case studies are included:

1. **CO-oxidation microkinetic model (MKM)** (notebooks 01-04): four elementary steps, four rate constants, and an exact site balance. The physics are fully known; VI quantifies the uncertainty of the rate constants, first- and second-order optimizers are compared, and VI-PCML is compared with unconstrained neural ODEs (NODEs) on the training range and beyond it.
2. **CSTR with unknown kinetics** (notebook 05): a PCML model in which a small neural network (NN) learns the temperature dependence of the rate constant inside exact material and energy balances, while VI quantifies the uncertainty of the energy-balance parameters $(-\Delta H)/(\rho c_p)$ and $UA/(V\rho c_p)$.
3. **Membrane filtration with fouling** (notebook 06): a PCML model in which a positive NN learns the specific fouling resistance inside exact transport laws (resistance in series, osmotic pressure, solution-diffusion) and volume and solute balances, while VI quantifies the uncertainty of the membrane resistance, the osmotic coefficient, and the solute permeance.
4. **Vapor-liquid equilibrium of ethanol-water** (notebook 07): a steady-state PCML model in which an NN learns the excess Gibbs energy inside exact phase-equilibrium conditions (Raoult's law and the one-parameter Margules model are wrong or partially wrong for this azeotropic mixture), while VI quantifies the uncertainty of the Antoine constants (and, in a second variant, of the NN parameters). The notebook also repeats the study for five additional noise realizations.

In the CSTR and membrane PCML models, the NN enters as a positive multiplier of a mechanistic term (as in the physics-constrained NODEs of Thompson et al., PNAS 2026), so the physics fix the sign and the conservation structure of the dynamics. The NN weights are estimated jointly with the variational parameters as point (MAP) estimates; notebooks 05 and 07 also run full mean-field VI over the NN weights for comparison. In the VLE model, the NN enters the excess Gibbs energy as $g^E/RT = x_1 x_2\,g_{NN}(x_1, T)$, and the activity coefficients are obtained from it by automatic differentiation, so that the Gibbs-Duhem equation holds for any NN.

---

## Contents

```
VI_PCML/
├── README.md
├── .gitignore                                          # excludes the local figures/ folder
├── requirements.txt
├── 01_VI_PCML_Microkinetic_Model.ipynb                 # MKM, VI formulation, first-order stochastic VI (Adam-SGD)
├── 02_VI_PCML_Microkinetic_Sequential_SAA.ipynb        # sequential SAA: TR-SAA vs Adam-SAA vs Adam-SGD
├── 03_NODE_vs_VI_PCML.ipynb                            # unconstrained neural ODEs vs VI-PCML
├── 04_MKM_Parametric_to_Predictive_Uncertainty.ipynb   # how parameter uncertainty propagates in the MKM
├── 05_CSTR_Hybrid_VI_PCML.ipynb                        # PCML CSTR: NN kinetics inside exact balances
├── 06_Membrane_Fouling_VI_PCML.ipynb                   # PCML membrane: NN fouling law inside exact transport and balances
├── 07_VLE_VI_PCML.ipynb                                # PCML VLE (steady state): NN excess Gibbs energy inside exact phase equilibrium
├── pcml_vi.py                                          # SAA objective, TR-SAA, and audit used by notebook 07
├── supplementary_checks.py                             # Adam-SGD time breakdown and VLE Laplace correlation (log in results/)
├── paper_figures/                                      # scripts that draw the figures of the paper (red/black/gray palette, no titles, grids)
└── results/                                            # intermediate results passed between notebooks; results/figure_data holds the plotted curves
    └── README.md
```

All notebooks are stored **with their outputs** (all seven were executed on the same machine), so the results, including the figures of the paper, can be inspected on GitHub without running anything. When a notebook is run, it also saves its figures to a local `figures/` folder, which is created automatically and is not tracked by git.

| Notebook | What it does | Paper items reproduced | Reads | Writes | Runtime* |
|---|---|---|---|---|---|
| `01_VI_PCML_Microkinetic_Model` | Mechanism and MKM equations; synthetic data; reverse-KL objective; Adam-SGD with fresh samples; posterior and predictive distribution | Table 2 (Adam-SGD column); Table 3 (Adam-SGD time and iterations) | – | `results/adam_sgd.npz` | ~2.5 min |
| `02_VI_PCML_Microkinetic_Sequential_SAA` | Sequential SAA with nested sample banks; Gauss-Newton trust region (TR-SAA) and Adam-SAA; independent audit; comparison of all three optimizers | Tables 2-4; Figs. 5 and 7; Sec. 4.1.1 and 4.1.3; MKM row of Table 11 | `results/adam_sgd.npz` | `results/vi_posteriors.npz`, `results/optimizer_summary.json` | ~32 min |
| `03_NODE_vs_VI_PCML` | Single NODE and 10-member NODE ensemble trained on 4x more data; comparison with the VI-PCML posterior predictive on the training range and beyond it ($t \le 20$) | Fig. 6; Sec. 4.1.2 | `results/vi_posteriors.npz` | – | <1 min |
| `04_MKM_Parametric_to_Predictive_Uncertainty` | Propagation of an illustrative parameter distribution through the MKM; local sensitivities | Fig. 4; sensitivities of Sec. 3.1.2 | – | – | <1 min |
| `05_CSTR_Hybrid_VI_PCML` | CSTR with non-Arrhenius (deactivating) kinetics; PCML model (NN rate constant, VI on $b$, $c$) by TR-SAA; Arrhenius-only baseline; 10-member NODE ensemble; full VI over the NN weights; held-out predictions | Tables 5-6; Figs. 8-9; Sec. 4.2; CSTR rows of Table 11 | – | `results/cstr_results.json` | ~2 min |
| `06_Membrane_Fouling_VI_PCML` | Batch crossflow filtration with fouling; PCML model (NN specific fouling resistance, VI on $R_m$, $\gamma$, $B$) by TR-SAA; constant-$\alpha$ baseline; reference model with the true fouling law; 10-member NODE ensemble; held-out predictions and physical checks | Tables 7-8; Figs. 10-11; Sec. 4.3; membrane rows of Table 11 | – | `results/membrane_results.json` | ~15 min |
| `07_VLE_VI_PCML` | Ethanol-water VLE; PCML model (NN excess Gibbs energy, VI on the Antoine constants, and a variant with VI over the NN parameters); Margules, Raoult and reference (NRTL) models; 10-member NN ensemble; held-out pressures and azeotrope; five additional noise realizations | Tables 9-10; Figs. 12-13; Sec. 4.4; VLE rows of Table 11 | – | `results/vle_results.json`, `results/vle_seeds.json` | ~31 min |

`supplementary_checks.py` (about 3 min) reproduces two numbers that are not computed in the notebooks: the Adam-SGD column of Table 4 (time breakdown) and the correlation of the Antoine constants quoted in Sec. 4.4; its log is `results/supplementary_checks.txt`.

\*Wall time to execute the whole notebook on the machine used for the paper (a four-core virtual machine on a laptop CPU, no GPU). Most of notebook 02 is Adam-SAA (about 21 min) and the monitoring of its convergence; most of notebook 07 is the five additional noise realizations (about 25 min). The computing times reported inside the notebooks exclude JAX compilation and convergence monitoring.

**Figures of the paper.** Notebooks 02, 03, 05, 06, and 07 save the plotted curves to `results/figure_data/` and call the scripts in `paper_figures/`, which draw the figures of the paper in a common style and save them to `figures/`. The scripts can also be run on their own (`python paper_figures/make_cstr_figures.py`). The case-study figures emphasize predictive uncertainty at held-out conditions (trajectories and prediction errors with 90% bands) rather than the training fits. Text is rendered with LaTeX when matplotlib can do so (this requires `latex`, `dvipng`, and the `cm-super` fonts); otherwise the scripts fall back automatically to matplotlib's Computer Modern mathtext with the same sizes. The figures stored in the notebooks were drawn with the fallback; those of the paper were drawn with LaTeX from the same `results/figure_data/` files.

**Run order:** `01` → `02` → `03`. Notebooks `04`, `05`, `06`, and `07` are independent (`07` imports `pcml_vi.py`, so run it from this folder). The files in `results/` are included, so `02` and `03` can also be run on their own.

---

## Case study 1 (MKM) in brief

**Mechanism.** CO adsorption ($r_1 = k_1\phi_S$), dissociative O$_2$ adsorption ($r_2 = k_2\phi_S^2$), Langmuir-Hinshelwood surface reaction ($r_3 = k_3\phi_{CO}\phi_O$), and CO$_2$ desorption ($r_4 = k_4\phi_{CO_2}$), giving

$$\dot{\boldsymbol{\phi}} = {\bf S}\,{\bf r}(\boldsymbol{\phi};\boldsymbol{\theta}),\qquad \mathbf{1}^\top{\bf S} = \mathbf{0}^\top \;\Rightarrow\; \phi_{CO}+\phi_O+\phi_{CO_2}+\phi_S = 1 \ \text{for all } t \text{ and all } \boldsymbol{\theta}.$$

**Data.** $\boldsymbol{\theta}^{\rm true} = [0.5,\,0.2,\,0.7,\,0.8]$, clean initial surface $\boldsymbol{\phi}(0) = [0,0,0,1]$, all four coverages measured at 30 times on $[0,10]$ with Gaussian noise $\beta = 0.04$; the noise-free initial point is excluded, so $N = 29$.

**VI-PCML.** Prior $\mathcal{N}(\mathbf{0}, \alpha^2{\bf I})$ with $\alpha = 10$; mean-field Gaussian family $q(\boldsymbol{\theta}\mid{\bf w}) = \mathcal{N}(\boldsymbol{\mu}, \mathrm{diag}(e^{2{\bf s}}))$; reparameterization $\boldsymbol{\theta} = \boldsymbol{\mu} + e^{\bf s}\odot\boldsymbol{\epsilon}$; Monte Carlo reverse-KL objective

$$J_K(\boldsymbol{\mu},{\bf s}) = \frac{1}{K}\sum_{k=1}^{K}\left[\sum_{i=1}^{N}\frac{\|{\bf y}_i - \hat{\bf y}_i(\boldsymbol{\mu} + e^{\bf s}\odot\boldsymbol{\epsilon}^{(k)})\|^2}{2\beta^2} + \frac{\|\boldsymbol{\mu} + e^{\bf s}\odot\boldsymbol{\epsilon}^{(k)}\|^2}{2\alpha^2}\right] - \sum_j s_j,$$

where $\hat{\bf y}_i$ is obtained by integrating the MKM. Derivatives are computed with JAX automatic differentiation through an adaptive ODE solver.

**Optimizers compared.**

| | Adam-SGD | Adam-SAA | TR-SAA |
|---|---|---|---|
| Order | first | first | second (Gauss-Newton) |
| Monte Carlo samples | $K = 3$, fresh at every update | nested frozen banks $K = 8\to32\to128$ | nested frozen banks $K = 8\to32\to128$ |
| Data per update | one measurement | all | all |
| Initialization | $\boldsymbol{\mu} = 0.5$, ${\bf s} = -3$ | $\boldsymbol{\mu} = 0.5$, ${\bf s} = -3$ | $\boldsymbol{\mu} = 0.5$, ${\bf s} = -3$ |
| Settings | lr $10^{-3}$, 1,000 epochs (29,000 updates), gradient clipping | lr $10^{-3}$, 1,000 iterations per stage | `scipy` `trust-exact`, radius 0.1 (max 10), $\le$100 iterations per stage, gtol $10^{-3}$ then $10^{-4}$ |
| Stopping | iteration budget | iteration budget | gradient tolerance |

All final solutions are compared on an independent audit bank of 512 samples.

---

## Key results (from the stored notebook outputs)

**Microkinetic model (notebooks 01-03, Tables 2-4).**

**Variational posteriors (Table 2).** Posterior mean $\pm$ standard deviation (coefficient of variation):

| | True | TR-SAA | Adam-SAA | Adam-SGD |
|---|---|---|---|---|
| $k_1$ | 0.5 | 0.4982 $\pm$ 0.0072 (1.5%) | 0.5032 $\pm$ 0.0133 (2.6%) | 0.4914 $\pm$ 0.0086 (1.7%) |
| $k_2$ | 0.2 | 0.2044 $\pm$ 0.0072 (3.5%) | 0.2094 $\pm$ 0.0144 (6.9%) | 0.1911 $\pm$ 0.0074 (3.8%) |
| $k_3$ | 0.7 | 0.6650 $\pm$ 0.0570 (8.6%) | 0.6710 $\pm$ 0.0586 (8.7%) | 0.6159 $\pm$ 0.0535 (8.7%) |
| $k_4$ | 0.8 | 0.8729 $\pm$ 0.1437 (16.5%) | 0.8928 $\pm$ 0.1483 (16.6%) | 0.7399 $\pm$ 0.1097 (14.8%) |

The adsorption constants $k_1$, $k_2$ are sharply identified; the surface-reaction and desorption constants $k_3$, $k_4$ much less so. All true values lie inside the 90% marginal credible intervals.

**First- versus second-order optimization (Table 3).** All three methods start from $\boldsymbol{\mu} = 0.5$, ${\bf s} = -3$.

| | Adam-SGD | Adam-SAA | TR-SAA |
|---|---|---|---|
| Iterations | 29,000 | 3,000 (budget) | 55 (57 objective/gradient and 57 Gauss-Newton evaluations) |
| Termination | iteration budget | iteration budget | converged (gtol $10^{-4}$) |
| Computing time (s)† | 132.2 | 1,257.3 | 46.1 |
| Audit objective (512 samples) | 76.07 $\pm$ 0.10 | 77.23 $\pm$ 0.25 | **75.42 $\pm$ 0.08** |

†Four-core virtual machine on a laptop CPU, excluding compilation and monitoring; absolute times depend on the hardware.

Paired audit differences: TR-SAA $-$ Adam-SAA $= -1.82 \pm 0.18$; Adam-SGD $-$ TR-SAA $= 0.66 \pm 0.04$. TR-SAA reaches the best solution with 55 times fewer iterations and 27 times less computing time than Adam-SAA, and in 2.9 times less time than Adam-SGD (the latter ratio depends on the hardware and implementation).

**Posterior predictive (500 draws).** RMSE of the predictive mean with respect to the noise-free trajectories: 0.0041 (TR-SAA), 0.0045 (Adam-SAA), 0.0053 (Adam-SGD). The TR-SAA 90% bands contain the true trajectories of all species at all times; every sampled trajectory satisfies the site balance to $10^{-15}$.

**Unconstrained NODEs (notebook 03, trained on 4x more data).** The single NODE and the 10-member NODE ensemble violate the site balance (by up to 0.03 and 0.08) and predict negative O coverages. The ensemble mean is about five times less accurate than the VI-PCML predictive mean (RMSE 0.020 versus 0.0041). Its percentile band is about as wide as the VI-PCML band but overconfident: it contains the true trajectory at only 12-48% of the time points for CO, O, and free sites, whereas the VI-PCML band contains it at all time points. Beyond the training range ($10 < t \le 20$, no retraining), the ensemble band widens but never contains the true free-site coverage, and its members violate the site balance by up to 0.86; the VI-PCML band narrows (widths 0.004-0.019), still contains the true trajectories, and its mean has an RMSE of 0.0025 (versus 0.079 for the ensemble mean).

**CSTR with unknown kinetics (notebook 05, Tables 5-6).** Posterior median and 90% interval (true $b = 209.2$ K L/mol, $c = 2.092$ min$^{-1}$):

| Model | $b$ | $c$ |
|---|---|---|
| PCML (VI on $b$, $c$; NN point estimate) | 212.1 [209.1, 215.2] | 2.091 [2.078, 2.104] |
| PCML (VI on $b$, $c$ and NN) | 210.0 [207.0, 212.9] | 2.082 [2.070, 2.093] |
| Mechanistic (Arrhenius) | 236.1 [233.6, 238.5] | 2.190 [2.179, 2.200] |
| Reference (true kinetics) | 211.5 [208.7, 214.4] | 2.103 [2.091, 2.114] |

The Arrhenius-only model is biased and overconfident (its intervals exclude the truth); the PCML model recovers both parameters. Held-out temperature RMSE (interpolation / extrapolation): PCML 0.19 / 0.66 K, NODE ensemble 0.28 / 0.74 K, Arrhenius-only 0.61 / 1.36 K. The NODE members violate the energy-material balance relation by up to 2.4-8.8 K/min.

**Membrane filtration with fouling (notebook 06, Tables 7-8).** Posterior median and 90% interval (true $R_m = 0.20$, $\gamma = 0.75$, $B = 1.2$):

| Model | $R_m$ | $\gamma$ | $B$ |
|---|---|---|---|
| PCML (VI on $R_m$, $\gamma$, $B$; NN point estimate) | 0.2007 [0.1999, 0.2014] | 0.7481 [0.7424, 0.7539] | 1.2068 [1.2016, 1.2121] |
| Mechanistic (constant $\alpha$) | 0.2227 [0.2221, 0.2232] | 0.7201 [0.7144, 0.7258] | 1.1923 [1.1873, 1.1974] |
| Reference (true fouling law) | 0.2007 [0.2001, 0.2013] | 0.7462 [0.7410, 0.7514] | 1.2049 [1.1996, 1.2102] |

The PCML posterior follows that of the reference model with the true fouling law; the constant-$\alpha$ model biases $R_m$ by +11.3% and $\gamma$ by -4.0%, with intervals that exclude the true values. Held-out flux RMSE (runs A / B / C): PCML 0.16 / 0.38 / 0.62 LMH, constant-$\alpha$ 0.82 / 1.09 / 1.90 LMH, NODE ensemble 4.19 / 12.01 / 3.82 LMH; 20% of the NODE trajectories show a rising flux and 10% a negative permeate concentration (none for the PCML model).

**Vapor-liquid equilibrium of ethanol-water (notebook 07, Tables 9-10).** Posterior mean $\pm$ half-width of the 90% interval (true $A_1 = 16.8958$, $A_2 = 16.3872$):

| Model | $A_1$ | $A_2$ | Audit objective |
|---|---|---|---|
| PCML (VI on $A_1$, $A_2$; NN point estimate) | 16.8947 $\pm$ 0.0013 | 16.3884 $\pm$ 0.0025 | 51.8 |
| PCML (VI on $A_1$, $A_2$ and NN) | 16.8924 $\pm$ 0.0014 | 16.3888 $\pm$ 0.0021 | 147.2 |
| Mechanistic (Margules) | 16.8347 $\pm$ 0.0014 | 16.4486 $\pm$ 0.0021 | 2,085 |
| Raoult's law | 17.0479 $\pm$ 0.0014 | 16.7864 $\pm$ 0.0020 | 28,477 |
| Reference (true NRTL) | 16.8958 $\pm$ 0.0013 | 16.3868 $\pm$ 0.0025 | 51.3 |

At the held-out pressures, the PCML model predicts the bubble-point temperature to within 0.1 K (Margules 0.5-1.0 K, Raoult 1.8-2.7 K, NN ensemble 1.9-13.5 K). With VI over the NN parameters, the temperature bands contain the truth at 78-97% of the compositions, but the 90% intervals of the azeotropic composition narrowly miss the true values (medians 0.012-0.016 too low). Across six noise realizations, these intervals contain the truth in 10 of 24 cases (4 of 24 with point-estimated NN parameters, 12 of 24 for the reference model): the mean-field posteriors are too narrow even for the reference model, because they neglect the correlation of the two Antoine constants.

**Computing times (Table 11).** TR-SAA met the stationarity tolerance in all three stages of all 13 VI problems (4 to 70 variables), in 1.1 s to 13 min. Embedding an NN closure increases the computing time by factors of about 6 (CSTR), 12 (VLE), and 95 (membrane) relative to the reference models with the true constitutive relations.

---

## Installation

A CPU is sufficient. Create an environment and install the requirements:

```bash
python -m venv .venv && source .venv/bin/activate        # or: conda create -n vipcml python=3.12
pip install -r requirements.txt
jupyter lab
```

**LaTeX (optional).** The figures use the plot style of the paper (serif fonts). If matplotlib can render text with LaTeX (`latex`, `dvipng`, and `cm-super` installed), it is used (`text.usetex`); otherwise the notebooks and scripts fall back automatically to matplotlib's Computer Modern mathtext, with identical sizes.

**JAX ODE solver.** Notebooks 01-02 use `jax.experimental.ode.odeint` (adaptive Dormand-Prince). It is available in the tested JAX version (0.12.1); if a future JAX release removes it, the same model can be written with `diffrax` (as in notebook 03).

To execute all notebooks from the command line (outputs are written into the notebooks):

```bash
for nb in 0[1-7]_*.ipynb; do
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb"
done
```

---

## Reproducibility

All random numbers are seeded:

| Seed | Used for |
|---|---|
| 2026 | measurement noise of the 30-point VI-PCML data set |
| 42 | Adam-SGD shuffling and samples (01); nested SAA training banks (02); noise of the 120-point NODE data set (03) |
| 20261023 | monitoring bank, 128 samples (02; convergence plot only) |
| 928374 | audit bank, 512 samples (02; final comparison only) |
| 2027 | 500 posterior predictive draws (01-03) |
| 123, 0-9 | initialization of the single NODE and of the 10 ensemble members (03) |
| 0 | illustrative parameter samples (04) |
| 26 | measurement noise of the CSTR data (05) |
| 2026 | measurement noise of the membrane data (06) |
| 31; 32-36 | measurement noise of the VLE data (07; main study; additional realizations) |
| 42, 928374, 2027 | SAA banks, audit bank, and predictive draws of the PCML case studies (05-07) |
| 0-9 | initialization of the NODE ensemble members (05, 06) |
| 0, 1 | initialization of the PCML-model NNs (05: `PRNGKey(0)`; 06: `PRNGKey(1)`) |

Posterior estimates, objective values, and iteration counts are deterministic for a given software stack, but can differ in the last digits across JAX/XLA versions and hardware (floating-point reductions are not bitwise reproducible across platforms). Computing times depend on the hardware; their ratios are the meaningful quantity.

---

## Notes and limitations

* **Positivity (MKM).** The Gaussian family is placed on the rate constants themselves and does not enforce $k_j > 0$. Posterior predictive draws with a non-positive rate constant are discarded (none occur for the fitted posteriors); the VI objective itself is not modified. The CSTR and membrane models use a log-parameterization of the physical parameters, which gives a strictly positive support.
* **SAA.** For a fixed bank, the SAA objective is a smooth deterministic NLP, so its stationarity can be verified and any NLP solver (trust-region, interior-point) can be used. Small banks can bias the solution (e.g., underestimate variances); sequential SAA refines it with larger banks, and the independent audit bank provides an unbiased check.
* **Gauss-Newton.** The curvature matrix of TR-SAA is the Gauss-Newton matrix of the misfit and prior residuals (the entropy term is linear in ${\bf s}$ and has zero Hessian). SciPy's method name `trust-exact` refers to the subproblem solver, not to the use of the exact Hessian.
* **PCML models: what the bands mean.** With point-estimated NN weights, the predictive bands of the PCML models reflect only the uncertainty of the physical parameters, conditional on the learned closure; they do not cover the error of the learned closure away from the data. Notebooks 05 and 07 show how full VI over the NN weights widens the bands; in the VLE case, it restores the coverage of the temperature bands (78-97%), but the azeotrope intervals still narrowly miss the true values.
* **Bounded positive closures.** The NN closures of the CSTR and membrane models are `ref * exp(3 * tanh(NN / 3))`: positive, and within a factor $e^{\pm 3}$ of a reference value, which keeps the ODEs well behaved for parameter samples far from the posterior mode. Failed ODE solves return `inf`, which the trust region rejects.
* **Mean-field posteriors.** The mean-field Gaussian family neglects parameter correlations and can underestimate marginal variances: in the VLE case, the 90% intervals of the reference model with the true activity coefficients contain the true $A_1$ in only 3 of 6 noise realizations (notebook 07).
* **NODE ensemble.** The ensemble band (pointwise 5th-95th percentiles across 10 randomly initialized NODEs) reflects training variability; it is a heuristic and not a Bayesian posterior.

---

## Citation

If you use this code, please cite:

```bibtex
@article{mukherjee2026vipcml,
  title   = {Simultaneous Estimation and Uncertainty Quantification for Physics-Constrained Machine Learning using Variational Inference},
  author  = {Mukherjee, Angan and Zavala, Victor M.},
  journal = {Computers \& Chemical Engineering},
  year    = {2026},
  note    = {Under review}
}
```

## Acknowledgments

We acknowledge support from the U.S. National Science Foundation (NSF) under award CBET-2315963.

## Contact

Angan Mukherjee and Victor M. Zavala, Department of Chemical and Biological Engineering, University of Wisconsin-Madison ([zavalab.engr.wisc.edu](https://zavalab.engr.wisc.edu/)).
