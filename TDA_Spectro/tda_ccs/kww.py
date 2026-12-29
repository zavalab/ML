"""Relaxation analysis: KWW fits, 1/e times and one-time correlations."""
import numpy as np
from scipy.optimize import curve_fit


def kww(t, tau, beta, A):
    """Kohlrausch-Williams-Watts form of the intensity correlation, g2 - 1 = A exp[-2 (t / tau)^beta]."""
    return A * np.exp(-2.0 * np.power(t / tau, beta))


def kww_fit(g2, t, tau_guess=300.0, skip_first=1, skip_last=10):
    """Fit `kww` to a decay g2(t) - 1, excluding the first `skip_first` and the last `skip_last` delays.

    Bounds: tau >= 0.1, 0.1 <= beta <= 10, A in [A0 / 2, 2 A0] with A0 = g2[0].
    returns array [tau, beta, A, se_tau, se_beta, se_A] (NaN if the fit fails)
    """
    g2 = np.asarray(g2, float); A0 = g2[0]
    tt = t[skip_first:-skip_last]; gg = g2[skip_first:-skip_last]
    ok = (~np.isnan(gg)) & (np.abs(gg) <= A0)
    try:
        p, c = curve_fit(kww, tt[ok], gg[ok], p0=[tau_guess, 1.0, A0],
                         bounds=([0.1, 0.1, A0 / 2], [np.inf, 10.0, A0 * 2]), maxfev=20000)
        return np.r_[p, np.sqrt(np.diag(c))]
    except Exception:
        return np.full(6, np.nan)


def tau_1e(decay, t):
    """Delay at which a decay (normalized by its first value) first crosses 1/e (log-linear interpolation)."""
    d = np.asarray(decay, float); d = d / d[0]
    i = np.flatnonzero(d <= np.exp(-1))
    if len(i) == 0:
        return t[-1]
    i = i[0]
    if i == 0:
        return t[0]
    f = (d[i - 1] - np.exp(-1)) / (d[i - 1] - d[i])
    return np.exp(np.log(t[i - 1]) + f * np.log(t[i] / t[i - 1]))


def one_time_correlation(ttcf):
    """One-time correlation of a square TTCF: average along lines of constant delay (diagonals)."""
    n = ttcf.shape[0]
    return np.array([np.diagonal(ttcf, k).mean() for k in range(n)])


def normalized_decay(g, tail=20):
    """Normalize a one-time correlation by its zero-delay value and the mean of its last `tail` delays."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (g - g[-tail:].mean()) / (g[0] - g[-tail:].mean())
