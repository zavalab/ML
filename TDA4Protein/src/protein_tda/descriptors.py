"""Assembly of the descriptor sets compared in the manuscript.

Each descriptor set is built from blocks:

======================  =====================================================
block                   content
======================  =====================================================
``unweighted``          normalized EC function of the unweighted alpha complex
``weighted_elec``       normalized EC function weighted by the electrostatics
``weighted_hb``         normalized EC function weighted by the H-bond potential
``weighted_hphob``      normalized EC function weighted by the hydropathy
``weighted_all``        concatenation of the three weighted EC functions
``chemical``            cumulative radial averages of the chemical features
======================  =====================================================

Every topological block is standardized and projected with a PCA that is **fitted on
the training patches only**; the number of retained components is the smallest number
reaching :data:`protein_tda.config.PCA_VARIANCE_THRESHOLD` of the cumulative variance.
The chemical block is standardized on the training patches and is not projected.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import FEATURE_SETS, PCA_MAX_FIT_ROWS, PCA_VARIANCE_THRESHOLD, chem_columns_for_radius
from .io import load_npz

CHANNEL_INDEX = {"weighted_elec": 0, "weighted_hb": 1, "weighted_hphob": 2}

#: topological blocks and chemical flag of each descriptor set
FEATURE_SET_BLOCKS = {
    "unweighted": (("unweighted",), False),
    "chemical": ((), True),
    "weighted_elec": (("weighted_elec",), False),
    "weighted_hb": (("weighted_hb",), False),
    "weighted_hphob": (("weighted_hphob",), False),
    "weighted_all": (("weighted_all",), False),
    "weighted_all_chem": (("weighted_all",), True),
}


def blocks_from_features(arrays: dict[str, np.ndarray], patch_radius: float) -> dict[str, np.ndarray]:
    """Build every descriptor block of one protein from its feature NPZ contents."""

    sizes = np.maximum(arrays["patch_sizes"].astype(np.float32), 1.0)[:, None]
    out: dict[str, np.ndarray] = {}
    if "ec_unweighted" in arrays:
        out["unweighted"] = arrays["ec_unweighted"].astype(np.float32) / sizes
    if "ec_weighted" in arrays:
        weighted = arrays["ec_weighted"].astype(np.float32)
        for name, channel in CHANNEL_INDEX.items():
            out[name] = weighted[:, channel, :] / sizes
        out["weighted_all"] = weighted.reshape(weighted.shape[0], -1) / sizes
    out["chemical"] = arrays["chemical"][:, chem_columns_for_radius(patch_radius)].astype(np.float32)
    return out


class DescriptorBuilder:
    """Standardizer + PCA projection of the blocks of one descriptor set."""

    def __init__(self, feature_set: str, patch_radius: float,
                 variance_threshold: float = PCA_VARIANCE_THRESHOLD):
        if feature_set not in FEATURE_SET_BLOCKS:
            raise ValueError(f"feature_set must be one of {sorted(FEATURE_SET_BLOCKS)}")
        self.feature_set = feature_set
        self.patch_radius = float(patch_radius)
        self.variance_threshold = float(variance_threshold)
        self.tda_blocks, self.use_chemical = FEATURE_SET_BLOCKS[feature_set]
        self.scalers: dict[str, StandardScaler] = {}
        self.pcas: dict[str, PCA] = {}
        self.n_components: dict[str, int] = {}
        self.chem_scaler: StandardScaler | None = None
        self.input_dim: int | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, train_blocks: list[dict[str, np.ndarray]], seed: int = 0,
            max_fit_rows: int = PCA_MAX_FIT_ROWS) -> "DescriptorBuilder":
        """Fit the standardizers and PCA projections on training patches."""

        rng = np.random.default_rng(seed)
        for block in self.tda_blocks:
            matrix = np.concatenate([b[block] for b in train_blocks], axis=0)
            if matrix.shape[0] > max_fit_rows:
                matrix = matrix[rng.choice(matrix.shape[0], size=max_fit_rows, replace=False)]
            scaler = StandardScaler().fit(matrix)
            pca = PCA(random_state=seed).fit(scaler.transform(matrix))
            cumulative = np.cumsum(pca.explained_variance_ratio_)
            k = int(np.searchsorted(cumulative, self.variance_threshold) + 1)
            self.scalers[block], self.pcas[block], self.n_components[block] = scaler, pca, k
        if self.use_chemical:
            matrix = np.concatenate([b["chemical"] for b in train_blocks], axis=0)
            self.chem_scaler = StandardScaler().fit(matrix)
        self.input_dim = int(sum(self.n_components.values()) + (
            self.chem_scaler.mean_.shape[0] if self.chem_scaler is not None else 0))
        return self

    # ------------------------------------------------------------ transform
    def transform(self, blocks: dict[str, np.ndarray]) -> np.ndarray:
        """Project one protein's blocks into the descriptor space."""

        parts = []
        for block in self.tda_blocks:
            k = self.n_components[block]
            projected = self.pcas[block].transform(self.scalers[block].transform(blocks[block]))
            parts.append(projected[:, :k])
        if self.use_chemical:
            parts.append(self.chem_scaler.transform(blocks["chemical"]))
        return np.concatenate(parts, axis=1).astype(np.float32)

    # ---------------------------------------------------------------- io
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "DescriptorBuilder":
        return joblib.load(path)

    def variance_table(self) -> dict[str, np.ndarray]:
        """Cumulative explained variance of every topological block."""

        return {b: np.cumsum(self.pcas[b].explained_variance_ratio_) for b in self.tda_blocks}


def load_blocks(feature_dir: str | Path, protein_ids: list[str], patch_radius: float):
    """Yield ``(protein_id, blocks, labels)`` for every protein of a split."""

    feature_dir = Path(feature_dir)
    for protein_id in protein_ids:
        path = feature_dir / f"{protein_id}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing feature file: {path}")
        arrays = load_npz(path)
        yield protein_id, blocks_from_features(arrays, patch_radius), arrays["labels"].astype(np.int64)


def available_feature_sets() -> tuple[str, ...]:
    """Names of the descriptor sets compared in the manuscript."""

    return FEATURE_SETS
