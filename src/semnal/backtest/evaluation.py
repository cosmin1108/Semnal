"""Forecast evaluation: RMSE relative to a benchmark, Diebold-Mariano, interval coverage."""

from __future__ import annotations

import numpy as np
from scipy import stats


def rmse(errors: np.ndarray) -> float:
    e = np.asarray(errors, dtype=float)
    return float(np.sqrt(np.nanmean(e**2)))


def relative_rmse(model_errors: np.ndarray, benchmark_errors: np.ndarray) -> float:
    """< 1 means the model beats the benchmark."""
    return rmse(model_errors) / rmse(benchmark_errors)


def diebold_mariano(
    model_errors: np.ndarray, benchmark_errors: np.ndarray, h: int = 1
) -> tuple[float, float]:
    """DM test with the Harvey-Leybourne-Newbold small-sample correction, squared loss.

    Returns (statistic, two-sided p-value). Negative statistic favours the model.
    """
    e1 = np.asarray(model_errors, dtype=float)
    e2 = np.asarray(benchmark_errors, dtype=float)
    mask = ~(np.isnan(e1) | np.isnan(e2))
    d = e1[mask] ** 2 - e2[mask] ** 2
    n = len(d)
    if n < 3:
        raise ValueError("need at least 3 paired errors")
    d_bar = d.mean()
    gamma = [np.mean((d[k:] - d_bar) * (d[: n - k] - d_bar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    dm = d_bar / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = float(dm * hln)
    p = float(2 * stats.t.sf(abs(stat), df=n - 1))
    return stat, p


def coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Share of actuals inside the interval; an 80% interval should give about 0.8."""
    a, lo, up = (np.asarray(x, dtype=float) for x in (actual, lower, upper))
    mask = ~np.isnan(a)
    return float(np.mean((a[mask] >= lo[mask]) & (a[mask] <= up[mask])))
