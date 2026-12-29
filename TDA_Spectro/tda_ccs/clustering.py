"""Dimensionality reduction and clustering of topological descriptors."""
import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree, fcluster
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier

from .kww import tau_1e


def pca_features(X, var=0.90, max_pc=50):
    """Project descriptors onto the leading principal components that explain `var` of the variance (at most `max_pc`).

    returns scores (n, n_pc), fitted PCA, cumulative explained variance ratio of all components
    """
    X = X[:, X.std(0) > 1e-12]; Xc = X - X.mean(0)
    cum = np.cumsum(PCA().fit(Xc).explained_variance_ratio_)
    n_pc = int(min(np.searchsorted(cum, var) + 1, max_pc))
    pca = PCA(n_components=n_pc).fit(Xc)
    return pca.transform(Xc), pca, cum


def kmeans_elbow(X, k_max=15, n_init=20, seed=0):
    """Within-cluster sum of squares J_k for k = 1..k_max and the kneedle elbow (largest distance of the
    normalized J_k curve from the straight line between its end points)."""
    ks = np.arange(1, k_max + 1)
    J = np.array([KMeans(k, n_init=n_init, random_state=seed).fit(X).inertia_ for k in ks])
    xn = (ks - ks[0]) / (ks[-1] - ks[0]); yn = (J - J.min()) / (J.max() - J.min())
    return ks, J, int(ks[np.argmax((1 - xn) - yn)])


def ward_vote(Z, seed, n_sub=10000, k_max=15, min_frac=0.005):
    """Ward clustering of a random subsample and the number of clusters by majority vote.

    Four criteria vote for k in 2..k_max: largest gap of the merge heights of the dendrogram, silhouette
    (on 5,000 points), Calinski-Harabasz and Davies-Bouldin; partitions with a cluster smaller than
    `min_frac` of the subsample are not eligible.

    returns linkage, subsample indices, ks, criteria (len(ks), 3), votes per criterion, majority k
    """
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(Z), min(n_sub, len(Z)), replace=False)
    L = linkage(Z[sub], "ward")
    ks = np.arange(2, k_max + 1); lab_by_k = cut_tree(L, n_clusters=ks)
    crit, smallest = [], []
    for j, k in enumerate(ks):
        lab = lab_by_k[:, j]; smallest.append(np.bincount(lab).min())
        s = rng.choice(len(sub), min(5000, len(sub)), replace=False)
        crit.append((silhouette_score(Z[sub][s], lab[s]), calinski_harabasz_score(Z[sub], lab), davies_bouldin_score(Z[sub], lab)))
    crit = np.array(crit); crit[np.array(smallest) < min_frac * len(sub)] = np.nan
    votes = {"silhouette": int(ks[np.nanargmax(crit[:, 0])]), "CH": int(ks[np.nanargmax(crit[:, 1])]),
             "DB": int(ks[np.nanargmin(crit[:, 2])])}
    h = L[-k_max:, 2]
    votes["gap"] = max(int((k_max - np.arange(k_max - 1))[np.argmax(np.diff(h))]), 2)
    k = int(np.bincount(list(votes.values())).argmax())
    return L, sub, ks, crit, votes, k


def labels_at_k(Z, L, sub, k, n_neighbors=15):
    """Cut the dendrogram of a subsample at k clusters and extend the labels to all points by k-nearest neighbours."""
    ls = fcluster(L, k, criterion="maxclust") - 1
    lab = KNeighborsClassifier(n_neighbors).fit(Z[sub], ls).predict(Z)
    lab[sub] = ls
    return lab


def _align_to_first(runs, k):
    """Relabel every run to match run 0 (maximum overlap, Hungarian algorithm)."""
    ref = runs[0]; out = [ref]
    for r in runs[1:]:
        C = np.array([[np.sum((ref == a) & (r == b)) for b in range(k)] for a in range(k)])
        ri, ci = linear_sum_assignment(-C)
        mp = {ci[j]: ri[j] for j in range(k)}
        out.append(np.array([mp[x] for x in r]))
    return np.array(out)


def order_by_relaxation(lab, windows, t, fastest_first=True):
    """Renumber clusters by the 1/e time of their mean window (cluster 0 = fastest unless fastest_first=False)."""
    ids = np.unique(lab)
    tc = [tau_1e(windows[lab == c].mean((0, 1)), t) for c in ids]
    order = ids[np.argsort(tc)] if fastest_first else ids[np.argsort(tc)[::-1]]
    rm = {c: i for i, c in enumerate(order)}
    return np.array([rm[c] for c in lab])


def consensus_ward(Z, windows, t, n_runs=20, **kw):
    """Consensus Ward clustering.

    Ward clustering with majority-vote k (`ward_vote`) is repeated on `n_runs` random subsamples
    (seeds 0..n_runs-1); k is the most frequent vote; each run is cut at k and extended to all points;
    the runs are aligned to run 0 (Hungarian algorithm) and each point takes its majority label.
    Clusters are numbered from fast to slow relaxation.

    returns dict(labels, confidence, P, runs, k, votes, ari, first=(L, sub, ks, crit, votes, k))
      confidence : fraction of runs that agree with the majority label of each point
      ari        : adjusted Rand index of runs 1..n_runs-1 with run 0
    """
    out = [ward_vote(Z, s, **kw) for s in range(n_runs)]
    votes = [o[5] for o in out]; k = int(np.bincount(votes).argmax())
    runs = _align_to_first(np.array([labels_at_k(Z, o[0], o[1], k) for o in out]), k)
    P = np.stack([(runs == c).mean(0) for c in range(k)], 1)
    labels = order_by_relaxation(P.argmax(1), windows, t)
    ari = [adjusted_rand_score(runs[0], r) for r in runs[1:]]
    return dict(labels=labels, confidence=P.max(1), P=P, runs=runs, k=k, votes=votes, ari=np.array(ari), first=out[0])
