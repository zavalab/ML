"""Preprocessing of rectangular TTCFs (aging time x delay)."""
import numpy as np


def clip_percentile(images, q=95.0):
    """Clip every TTCF at its own q-th percentile (suppresses the few very large values near zero delay).

    images : array (n_images, n_rows, n_delays)
    returns float32 array of the same shape
    """
    images = np.asarray(images)
    cap = np.percentile(images, q, axis=(1, 2))
    return np.minimum(images, cap[:, None, None]).astype(np.float32)


def moving_windows(images, length, step):
    """Cut every TTCF into overlapping windows (patches) along the aging-time axis.

    images : array (n_images, n_rows, n_delays)
    length : window length in rows; step : shift between windows in rows
    returns windows (n_images * n_windows, length, n_delays),
            coords (n_images * n_windows, 2) = (image index, first row of the window),
            starts (first rows of the windows)
    """
    starts = np.arange(0, images.shape[1] - length + 1, step)
    windows = np.stack([images[:, s:s + length, :] for s in starts], 1).reshape(-1, length, images.shape[2])
    coords = np.array([(p, s) for p in range(len(images)) for s in starts])
    return windows, coords, starts


def _acf(x, max_lag):
    x = x - x.mean(); v = np.mean(x * x)
    return np.array([1.0] + [np.mean(x[:-k] * x[k:]) / v for k in range(1, max_lag + 1)])


def aging_acf_window(images_raw, delays, row_time, band=(40.0, 100.0), min_lag=100.0, floor=0.05, max_lag=75):
    """Aging-time correlation length used to choose the window length (simulated ECM data).

    Every aging row of the (unclipped) TTCF is averaged over the delays in `band`; the autocorrelation
    of this row profile along the aging time is averaged over all TTCFs, and an exponential
    a0 exp(-lag / xi) is fitted (log-linear) to the contiguous lags >= `min_lag` at which the ACF > `floor`.
    Lags shorter than `min_lag` are excluded because neighbouring rows share frames.

    returns dict(lags, acf, xi, a0, rows) with rows = round(xi / row_time)
    """
    sel = (delays >= band[0]) & (delays <= band[1])
    acf = np.mean([_acf(im[:, sel].mean(1), max_lag) for im in images_raw], 0)
    lags = np.arange(max_lag + 1) * row_time
    run = []
    for i in np.flatnonzero(lags >= min_lag):
        if acf[i] <= floor:
            break
        run.append(i)
    slope, icpt = np.polyfit(lags[run], np.log(acf[run]), 1)
    xi = -1.0 / slope
    return dict(lags=lags, acf=acf, xi=xi, a0=np.exp(icpt), rows=int(round(xi / row_time)))
