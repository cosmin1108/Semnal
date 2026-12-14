"""Simple benchmarks. Every real model must beat one of these in the backtest.

A forecaster takes the history known at the forecast origin (a pd.Series indexed by
period start) and a horizon h (in periods), and returns the point forecast for h ahead.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg

Forecaster = Callable[[pd.Series, int], float]


def random_walk(history: pd.Series, h: int = 1) -> float:
    """Next value = last observed value."""
    return float(history.dropna().iloc[-1])


def historical_mean(history: pd.Series, h: int = 1) -> float:
    return float(history.dropna().mean())


def seasonal_mean(history: pd.Series, h: int = 1, period: int | None = None) -> float:
    """Mean of past values in the same season (month or quarter) as the target."""
    y = history.dropna()
    if period is None:
        median_days = y.index.to_series().diff().dt.days.median()
        period = 4 if pd.notna(median_days) and median_days >= 45 else 12
    target_pos = len(y) - 1 + h
    same_season = y.iloc[[i for i in range(len(y)) if (target_pos - i) % period == 0]]
    return float(same_season.mean()) if len(same_season) else float(y.mean())


def ar(history: pd.Series, h: int = 1, lags: int = 1) -> float:
    y = history.dropna().to_numpy(dtype=float)
    if len(y) <= 2 * lags + 1:
        return float(np.mean(y))
    res = AutoReg(y, lags=lags, trend="c").fit()
    return float(res.forecast(steps=h)[-1])


BENCHMARKS: dict[str, Forecaster] = {
    "random_walk": random_walk,
    "historical_mean": historical_mean,
    "seasonal_mean": seasonal_mean,
    "ar1": ar,
}
