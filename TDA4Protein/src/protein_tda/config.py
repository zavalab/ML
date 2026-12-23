"""Shared defaults of the weighted TDA-NN pipeline.

The values below are the ones used for the results reported in the manuscript
(Tables 3, S1 and S2).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# ----------------------------------------------------------------- data layout
TRAIN_LIST = REPO_ROOT / "data" / "splits" / "training.txt"
TEST_LIST = REPO_ROOT / "data" / "splits" / "testing.txt"
CSV_DIR = REPO_ROOT / "data" / "protein_csvs"

# ----------------------------------------------------------------- descriptors
PATCH_RADII = (9.0, 12.0)
#: nested radii used for the cumulative chemical averages (sliced at the patch radius)
CHEM_RADII = (0.0, 3.0, 6.0, 9.0, 12.0)
#: number of grid points of an Euler characteristic (EC) function
EC_RESOLUTION = 100
#: fixed filtration grid of the (weighted) alpha complexes, in squared Angstrom
EC_GRID_MIN = -1.0
EC_GRID_MAX = 8.0
#: chemical channels used as vertex weights and the scale s_c of each channel
CHEM_CHANNELS = ("elec", "hb", "hphob")
WEIGHT_SCALES = (3.4, 1.0, 4.5)
#: GUDHI alpha-complex precision ('fast' gives EC functions identical to 'safe' here)
ALPHA_PRECISION = "fast"

# ----------------------------------------------------------------- patch centers
#: interface / non-interface centers sampled per training (and validation) protein
TRAIN_CENTERS_PER_CLASS = {9.0: 200, 12.0: 100}
#: centers sampled per test protein for the sampled-patch evaluation
TEST_CENTERS_PER_CLASS = 300
#: fraction of the surface vertices at which TDA descriptors are computed at test time
TEST_TDA_FRACTION = 0.0625

# ----------------------------------------------------------------- PCA
PCA_VARIANCE_THRESHOLD = 0.90
#: cap on the number of training patches used to fit the PCA projection
PCA_MAX_FIT_ROWS = 400_000

# ----------------------------------------------------------------- neural network
#: candidate configurations of the architecture grid (Table S1).  All configurations
#: use at most 64 units per hidden layer so that the model size stays comparable to
#: that of MaSIF-site (9,267 trainable parameters).
NN_CONFIGS = {
    "a": dict(hidden=(40, 20, 5, 4), act="relu", dropout=0.0, wd=1e-4, lr=1e-3, cosine=False),
    "b": dict(hidden=(64, 32, 16), act="silu", dropout=0.0, wd=1e-4, lr=1e-3, cosine=True),
    "c": dict(hidden=(64, 32, 16), act="silu", dropout=0.3, wd=1e-2, lr=5e-4, cosine=True),
}
EPOCHS = 20
BATCH_SIZE = 1024
#: random seeds of the ensemble members
SEEDS = (0, 1, 2, 3, 4)
#: fraction of the training proteins held out as a protein-level validation set
VAL_FRACTION = 0.10
SPLIT_SEED = 0

# ----------------------------------------------------------------- feature sets
#: the seven descriptor sets compared in the manuscript (Table 3)
FEATURE_SETS = (
    "unweighted",       # EC function of the unweighted alpha complex
    "chemical",         # radially averaged chemical descriptors only
    "weighted_elec",    # EC function weighted by the electrostatic potential
    "weighted_hb",      # EC function weighted by the hydrogen-bond potential
    "weighted_hphob",   # EC function weighted by the hydropathy
    "weighted_all",     # concatenation of the three weighted EC functions
    "weighted_all_chem",  # weighted EC functions + radial chemical descriptors
)


@dataclass(frozen=True)
class PipelineConfig:
    """Convenience container for the defaults above."""

    patch_radius: float = 9.0
    chem_radii: tuple = CHEM_RADII
    ec_resolution: int = EC_RESOLUTION
    pca_variance_threshold: float = PCA_VARIANCE_THRESHOLD
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    seeds: tuple = SEEDS


def ensure_dir(path: Path) -> Path:
    """Create a directory if needed and return it."""

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def chem_columns_for_radius(radius: float, chem_radii=CHEM_RADII):
    """Column indices of the stored chemical block that belong to a patch radius.

    The chemical block stores three features (charge, H-bond, hydropathy) for each
    nested radius; only the radii up to the patch radius are used.
    """

    import numpy as np

    keep = [i for i, r in enumerate(chem_radii) if r <= radius + 1e-9]
    return np.concatenate([np.arange(3 * i, 3 * i + 3) for i in keep])
