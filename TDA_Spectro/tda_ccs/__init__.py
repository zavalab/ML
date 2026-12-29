"""TDA_Spectro: topological data analysis of two-time correlation functions (TTCFs) from
complex correlation spectroscopy (XPCS and electron correlation microscopy, ECM).

Modules
-------
preprocessing : clipping, moving windows along the aging time, aging-time autocorrelation
ec            : vectorized Euler characteristic (EC) curves of cubical sublevel filtrations,
                and the GUDHI reference implementation used to verify them
clustering    : PCA, k-means with the kneedle elbow, Ward clustering with majority-vote k,
                and consensus Ward clustering over random subsamples (Hungarian alignment)
kww           : Kohlrausch-Williams-Watts (KWW) fits, 1/e relaxation times, one-time correlations
cae           : convolutional autoencoder (CAE) baseline used for the comparison with TDA
"""
from .preprocessing import clip_percentile, moving_windows, aging_acf_window
from .ec import ec_curves, ec_vectorized, betti_gudhi, ec_gudhi, normalize_ec
from .clustering import (pca_features, kmeans_elbow, ward_vote, labels_at_k, consensus_ward,
                         order_by_relaxation)
from .kww import kww, kww_fit, tau_1e, one_time_correlation, normalized_decay

__all__ = [
    "clip_percentile", "moving_windows", "aging_acf_window",
    "ec_curves", "ec_vectorized", "betti_gudhi", "ec_gudhi", "normalize_ec",
    "pca_features", "kmeans_elbow", "ward_vote", "labels_at_k", "consensus_ward", "order_by_relaxation",
    "kww", "kww_fit", "tau_1e", "one_time_correlation", "normalized_decay",
]
__version__ = "1.0.0"
