"""Paired statistical comparisons between descriptor sets.

Differences between descriptor sets are assessed over the test proteins with paired
Wilcoxon signed-rank tests and protein-level bootstrap confidence intervals, as
reported in Table S4 of the Supporting Information.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def paired_comparison(auc_a: np.ndarray, auc_b: np.ndarray, n_boot: int = 10_000,
                      seed: int = 0) -> dict:
    """Compare two descriptor sets over the same proteins.

    Parameters
    ----------
    auc_a, auc_b:
        per-protein ROC AUC values of the two models, aligned protein by protein.

    Returns
    -------
    dictionary with the mean paired difference, a bootstrap 95% confidence interval,
    the two-sided Wilcoxon p-value, and the fraction of proteins on which the first
    model is better.
    """

    auc_a = np.asarray(auc_a, dtype=float)
    auc_b = np.asarray(auc_b, dtype=float)
    mask = np.isfinite(auc_a) & np.isfinite(auc_b)
    a, b = auc_a[mask], auc_b[mask]
    delta = a - b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, delta.size, size=(n_boot, delta.size))
    boot = delta[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    p = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue) if np.any(delta) else 1.0
    return {
        "n_proteins": int(delta.size),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta_auc": float(delta.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "wilcoxon_p": p,
        "fraction_proteins_better": float(np.mean(delta > 0)),
    }
