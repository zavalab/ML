"""All-vertex evaluation of a trained (ensemble) model.

Test performance is reported over **all** surface vertices of every test protein.
Because the patches of neighboring surface vertices overlap almost entirely, the
topological descriptors are computed at a uniform random subset of
:data:`protein_tda.config.TEST_TDA_FRACTION` of the vertices and every vertex is
assigned the descriptor of the nearest such vertex, whereas the chemical descriptors
are computed at every vertex.  Computing the topological descriptors exactly at each
vertex changes the mean test AUC by at most 0.01 (Table S3).
"""

from __future__ import annotations

import time

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .config import TEST_TDA_FRACTION
from .descriptors import CHANNEL_INDEX, blocks_from_features
from .features import (
    chemical_radial_averages,
    ec_grid,
    patch_ec,
    random_subset,
    vertex_weights,
)
from .training import predict


def _needed_channels(tda_blocks) -> tuple[bool, list[int]]:
    """Which EC functions a descriptor set requires."""

    need_unweighted = "unweighted" in tda_blocks
    channels: list[int] = []
    if "weighted_all" in tda_blocks:
        channels = [0, 1, 2]
    else:
        channels = sorted({CHANNEL_INDEX[b] for b in tda_blocks if b in CHANNEL_INDEX})
    return need_unweighted, channels


def protein_descriptors(
    df,
    builder,
    patch_radius: float,
    tda_fraction: float = TEST_TDA_FRACTION,
    protein_id: str = "protein",
    chem_radii=None,
):
    """Descriptors of every surface vertex of one protein (test-time protocol).

    Returns ``(descriptors, labels, seconds)``, where ``seconds`` is the wall-clock
    preprocessing time of this protein (descriptor computation and projection,
    excluding molecular-surface generation and chemical-feature calculation).
    """

    from .config import CHEM_RADII

    chem_radii = CHEM_RADII if chem_radii is None else chem_radii
    tic = time.time()

    coords = df[["x", "y", "z"]].to_numpy(dtype=np.float32).astype(np.float64)
    raw_chem = df[["charge", "hbond", "hphob"]].to_numpy(dtype=np.float32)
    labels = df["iface"].to_numpy(dtype=np.int64)
    n_points = coords.shape[0]

    need_unweighted, channels = _needed_channels(builder.tda_blocks)
    grid = ec_grid()
    resolution = grid.shape[0]
    ec_unw = np.zeros((n_points, resolution), dtype=np.int16)
    ec_w = np.zeros((n_points, 3, resolution), dtype=np.int16)
    sizes = np.ones(n_points, dtype=np.int32)

    if need_unweighted or channels:
        subset = (np.arange(n_points) if tda_fraction >= 1.0
                  else random_subset(protein_id, n_points, tda_fraction))
        weights = vertex_weights(raw_chem)
        tree = cKDTree(coords)
        patches = tree.query_ball_point(coords[subset], r=patch_radius, workers=-1)

        sub_unw = np.zeros((subset.size, resolution), dtype=np.int16)
        sub_w = np.zeros((subset.size, 3, resolution), dtype=np.int16)
        sub_sizes = np.zeros(subset.size, dtype=np.int32)
        for j, idx in enumerate(patches):
            idx = np.asarray(idx, dtype=np.int64)
            points = coords[idx]
            sub_sizes[j] = idx.size
            if need_unweighted:
                sub_unw[j] = patch_ec(points, None, grid)
            for c in channels:
                sub_w[j, c] = patch_ec(points, weights[idx, c], grid)

        # every vertex inherits the descriptor of the nearest evaluated center
        nearest = cKDTree(coords[subset]).query(coords, k=1, workers=-1)[1]
        ec_unw = sub_unw[nearest]
        ec_w = sub_w[nearest]
        sizes = sub_sizes[nearest]

    chemical = chemical_radial_averages(coords, raw_chem, radii=chem_radii)
    arrays = {
        "ec_unweighted": ec_unw,
        "ec_weighted": ec_w,
        "chemical": chemical,
        "patch_sizes": sizes,
    }
    x = builder.transform(blocks_from_features(arrays, patch_radius))
    return x, labels, float(time.time() - tic)


def ensemble_scores(models, x: np.ndarray) -> np.ndarray:
    """Mean interface propensity over the ensemble members."""

    return np.mean([predict(model, x) for model in models], axis=0)


def protein_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Per-protein ROC AUC and average precision."""

    if np.unique(labels).size < 2:
        return {"auc": np.nan, "ap": np.nan, "n_points": int(labels.size)}
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "n_points": int(labels.size),
    }


def mean_roc_curve(curves: list[tuple[np.ndarray, np.ndarray]], n_grid: int = 201):
    """Vertical average of per-protein ROC curves on a common false-positive grid."""

    fpr_grid = np.linspace(0.0, 1.0, n_grid)
    tprs = [np.interp(fpr_grid, fpr, tpr) for fpr, tpr in curves]
    return fpr_grid, np.mean(tprs, axis=0)


def roc_points(scores: np.ndarray, labels: np.ndarray):
    """False-positive and true-positive rates of one protein."""

    fpr, tpr, _ = roc_curve(labels, scores)
    return fpr, tpr
