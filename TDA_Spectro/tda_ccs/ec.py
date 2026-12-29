"""Euler characteristic (EC) curves of images (cubical complexes, sublevel-set filtration).

For an image h (n_rows x n_cols), the sublevel complex K(l) contains every pixel with h <= l together
with its edges and vertices. A vertex enters the filtration at the minimum of its (up to four) adjacent
pixels and an edge at the minimum of its (up to two) adjacent pixels. Hence

    chi(l) = n_V(l) - n_E(l) + n_F(l),

where n_V, n_E, n_F count the vertices, edges and pixels with entry value <= l. All counts are obtained
for all thresholds at once from one histogram and a cumulative sum (`ec_vectorized`). The result is
identical to beta_0 - beta_1 computed with GUDHI (`ec_gudhi`), which is much slower.
"""
import numpy as np


def ec_vectorized(stack, levels):
    """EC curves of a batch of images.

    stack  : array (n, n_rows, n_cols)
    levels : increasing thresholds (L,)
    returns int array (n, L)
    """
    stack = np.asarray(stack)
    n = stack.shape[0]; L = len(levels)
    P = np.pad(stack, ((0, 0), (1, 1), (1, 1)), constant_values=np.inf)
    V = np.minimum(np.minimum(P[:, :-1, :-1], P[:, :-1, 1:]), np.minimum(P[:, 1:, :-1], P[:, 1:, 1:]))   # vertices
    Eh = np.minimum(P[:, :-1, 1:-1], P[:, 1:, 1:-1])                                                    # horizontal edges
    Ev = np.minimum(P[:, 1:-1, :-1], P[:, 1:-1, 1:])                                                    # vertical edges

    def count(a):
        idx = np.searchsorted(levels, a.reshape(n, -1), side="left") + np.arange(n)[:, None] * (L + 1)
        return np.cumsum(np.bincount(idx.ravel(), minlength=n * (L + 1)).reshape(n, L + 1), 1)[:, :L]

    return count(V) - count(Eh) - count(Ev) + count(stack)


def ec_curves(images, levels, batch=2000):
    """EC curves of many images, processed in batches to limit memory."""
    return np.concatenate([ec_vectorized(images[i:i + batch], levels) for i in range(0, len(images), batch)])


def normalize_ec(ec):
    """Scale EC curves by the largest absolute EC value of the whole data set."""
    return ec / np.abs(ec).max()


def betti_gudhi(image, levels):
    """Betti curves (beta_0, beta_1) at each threshold with GUDHI (reference implementation)."""
    import gudhi as gd
    cc = gd.CubicalComplex(dimensions=[image.shape[1], image.shape[0]], top_dimensional_cells=np.asarray(image).ravel())
    cc.compute_persistence()
    return np.array([cc.persistent_betti_numbers(l, l) for l in levels])


def ec_gudhi(image, levels):
    """EC curve beta_0 - beta_1 with GUDHI (for verification of `ec_vectorized`)."""
    b = betti_gudhi(image, levels)
    return b[:, 0] - b[:, 1]
