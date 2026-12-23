"""Topological and chemical descriptors of localized protein-surface patches.

For each patch center (a surface vertex), the patch is the set of *all* surface
vertices within a Euclidean radius ``patch_radius`` of the center; no cap is placed
on the number of points per patch.  From each patch we compute

* the Euler characteristic (EC) function of the unweighted alpha complex, and
* the EC function of the alpha complex weighted by each chemical channel
  (electrostatic potential, hydrogen-bond potential, hydropathy).

The weighted alpha complex is the alpha complex of the power distance
:math:`\\pi_k(y) = \\|y - x_k\\|^2 - w_k`, so that a vertex with a larger weight carries
a larger ball and connects to its neighbors earlier in the filtration.  The weights are

.. math::
    w_k = \\left(\\frac{1 + \\mathrm{clip}(f_c(x_k) / s_c,\\,-1,\\,1)}{2}\\right)^2 ,

with channel scales :math:`s_c` given by :data:`protein_tda.config.WEIGHT_SCALES`.

EC functions are evaluated on a fixed grid over ``[EC_GRID_MIN, EC_GRID_MAX]``
(squared Angstrom), stored as integer counts, and divided by the number of points in
the patch when the descriptors are assembled.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import gudhi as gd
import numpy as np
from scipy.spatial import cKDTree

from .config import (
    ALPHA_PRECISION,
    CHEM_RADII,
    EC_GRID_MAX,
    EC_GRID_MIN,
    EC_RESOLUTION,
    WEIGHT_SCALES,
)


def ec_grid(resolution: int = EC_RESOLUTION) -> np.ndarray:
    """Fixed filtration grid of the EC functions (squared Angstrom)."""

    return np.linspace(EC_GRID_MIN, EC_GRID_MAX, resolution)


@dataclass(frozen=True)
class ProteinFeatures:
    """Descriptors of the selected patch centers of one protein chain."""

    centers: np.ndarray        # (k,) vertex indices of the patch centers
    coords: np.ndarray         # (k, 3) coordinates of the centers
    labels: np.ndarray         # (k,) interface labels of the centers
    ec_unweighted: np.ndarray  # (k, L) integer EC counts, unweighted alpha complex
    ec_weighted: np.ndarray    # (k, 3, L) integer EC counts, one per chemical channel
    chemical: np.ndarray       # (k, 3 * len(chem_radii)) cumulative radial averages
    patch_sizes: np.ndarray    # (k,) number of surface vertices in each patch
    filtration_grid: np.ndarray


# --------------------------------------------------------------------- weights
def vertex_weights(chemical_values: np.ndarray, scales=WEIGHT_SCALES) -> np.ndarray:
    """Vertex weights of the weighted alpha complexes.

    Parameters
    ----------
    chemical_values:
        ``(n, 3)`` array of raw per-vertex chemical features in the order
        (charge, hydrogen bond, hydropathy).

    Returns
    -------
    ``(n, 3)`` array of non-negative weights in ``[0, 1]`` (squared Angstrom).
    """

    scaled = np.clip(np.asarray(chemical_values, dtype=np.float64) / np.asarray(scales), -1.0, 1.0)
    return ((1.0 + scaled) / 2.0) ** 2


# ------------------------------------------------------------------ EC curves
def ec_from_diagrams(diagrams: list[np.ndarray], grid: np.ndarray) -> np.ndarray:
    """Euler characteristic function from finite persistence intervals.

    ``EC(l) = beta_0(l) - beta_1(l) + beta_2(l)`` evaluated on ``grid``.
    """

    resolution = grid.shape[0]
    if all(d.size == 0 for d in diagrams):
        return np.zeros(resolution, dtype=np.int16)
    ec = np.zeros(resolution, dtype=np.int64)
    for dim, intervals in enumerate(diagrams):
        if intervals.size == 0:
            continue
        born = np.searchsorted(np.sort(intervals[:, 0]), grid, "right")
        died = np.searchsorted(np.sort(intervals[:, 1]), grid, "right")
        betti = born - died
        ec += betti if dim % 2 == 0 else -betti
    return np.clip(ec, -32000, 32000).astype(np.int16)


def finite_diagrams(points: np.ndarray, weights: np.ndarray | None = None) -> list[np.ndarray]:
    """Finite H0/H1/H2 persistence intervals of an (optionally weighted) alpha complex."""

    tree = gd.AlphaComplex(
        points=points, weights=None if weights is None else list(weights), precision=ALPHA_PRECISION
    ).create_simplex_tree()
    tree.compute_persistence()
    out = []
    for dim in range(3):
        intervals = np.asarray(tree.persistence_intervals_in_dimension(dim), dtype=float).reshape(-1, 2)
        out.append(intervals[np.isfinite(intervals[:, 1])])
    return out


def patch_ec(points: np.ndarray, weights: np.ndarray | None, grid: np.ndarray) -> np.ndarray:
    """EC function of one patch; returns zeros if the complex cannot be built."""

    if points.shape[0] < 4:
        return np.zeros(grid.shape[0], dtype=np.int16)
    try:
        return ec_from_diagrams(finite_diagrams(points, weights), grid)
    except Exception:  # pragma: no cover - degenerate point clouds
        return np.zeros(grid.shape[0], dtype=np.int16)


# ------------------------------------------------------------- chemical block
def chemical_radial_averages(
    coords: np.ndarray, chemical_values: np.ndarray, radii=CHEM_RADII
) -> np.ndarray:
    """Cumulative averages of the chemical features over nested radial neighborhoods.

    The neighborhoods are cumulative (not shell-wise): the block for radius ``r``
    averages every surface point within ``r`` of the center, so that points closer to
    the center contribute to several blocks.  A radius of zero returns the value at
    the center itself.
    """

    tree = cKDTree(coords)
    blocks = []
    for radius in radii:
        idxs = tree.query_ball_point(coords, r=radius, workers=-1)
        block = np.zeros((coords.shape[0], chemical_values.shape[1]), dtype=np.float32)
        for i, idx in enumerate(idxs):
            block[i] = chemical_values[idx].mean(axis=0)
        blocks.append(block)
    return np.concatenate(blocks, axis=1)


# ----------------------------------------------------------------- centers
def sample_centers(protein_id: str, labels: np.ndarray, per_class: int | None) -> np.ndarray:
    """Balanced patch centers of one protein.

    Up to ``per_class`` interface and ``per_class`` non-interface vertices are drawn
    with a per-protein seed, so that every descriptor set of a protein uses exactly the
    same centers.  ``per_class=None`` returns every surface vertex.
    """

    labels = np.asarray(labels)
    if per_class is None:
        return np.arange(labels.shape[0], dtype=np.int64)
    rng = np.random.default_rng(zlib.crc32(protein_id.encode()))
    chosen = []
    for value in (1, 0):
        idx = np.flatnonzero(labels == value)
        if idx.size > per_class:
            idx = rng.choice(idx, size=per_class, replace=False)
        chosen.append(idx)
    return np.sort(np.concatenate(chosen)).astype(np.int64)


def random_subset(protein_id: str, n_points: int, fraction: float) -> np.ndarray:
    """Uniform random subset of the surface vertices (used for test-time TDA)."""

    rng = np.random.default_rng(zlib.crc32(("tda-subset:" + protein_id).encode()))
    size = max(1, int(round(fraction * n_points)))
    return np.sort(rng.choice(n_points, size=min(size, n_points), replace=False)).astype(np.int64)


# ------------------------------------------------------------------- driver
def extract_protein_features(
    df,
    patch_radius: float,
    centers: np.ndarray | None = None,
    chem_radii=CHEM_RADII,
    resolution: int = EC_RESOLUTION,
    with_weighted: bool = True,
    with_unweighted: bool = True,
) -> ProteinFeatures:
    """Compute the topological and chemical descriptors of one protein chain."""

    coords = df[["x", "y", "z"]].to_numpy(dtype=np.float32).astype(np.float64)
    raw_chem = df[["charge", "hbond", "hphob"]].to_numpy(dtype=np.float32)
    labels = df["iface"].to_numpy(dtype=np.int64)
    n_points = coords.shape[0]

    if centers is None:
        centers = np.arange(n_points, dtype=np.int64)
    centers = np.asarray(centers, dtype=np.int64)

    grid = ec_grid(resolution)
    weights = vertex_weights(raw_chem)
    chemical = chemical_radial_averages(coords, raw_chem, radii=chem_radii)

    tree = cKDTree(coords)
    patches = tree.query_ball_point(coords[centers], r=patch_radius, workers=-1)

    k = centers.shape[0]
    ec_unw = np.zeros((k, resolution), dtype=np.int16)
    ec_w = np.zeros((k, 3, resolution), dtype=np.int16)
    sizes = np.zeros(k, dtype=np.int32)

    for j, idx in enumerate(patches):
        idx = np.asarray(idx, dtype=np.int64)
        points = coords[idx]
        sizes[j] = idx.size
        if with_unweighted:
            ec_unw[j] = patch_ec(points, None, grid)
        if with_weighted:
            for c in range(3):
                ec_w[j, c] = patch_ec(points, weights[idx, c], grid)

    return ProteinFeatures(
        centers=centers,
        coords=coords[centers].astype(np.float32),
        labels=labels[centers],
        ec_unweighted=ec_unw,
        ec_weighted=ec_w,
        chemical=chemical[centers],
        patch_sizes=sizes,
        filtration_grid=grid.astype(np.float32),
    )
