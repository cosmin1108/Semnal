"""Rolling-origin backtest that only uses data published by each forecast origin."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

import pandas as pd

from semnal.models.benchmarks import Forecaster
from semnal.storage import VintageStore


def rolling_origin(
    store: VintageStore,
    series_id: str,
    forecaster: Forecaster,
    origins: Iterable[date],
    target: str = "first_release",
) -> pd.DataFrame:
    """Forecast the first period not yet published at each origin.

    target: 'first_release' scores against the first published value (e.g. INS flash),
            'latest' against today's revised value. Report both for GDP.
    """
    truth = store.first_release(series_id) if target == "first_release" else store.latest(series_id)
    rows = []
    for origin in origins:
        history = store.as_of(series_id, origin)  # vintage-correct: no look-ahead
        if len(history) < 3:
            continue
        step = pd.DateOffset(months=1 if _looks_monthly(history) else 3)
        target_period = history.index[-1] + step
        rows.append(
            {
                "origin": pd.Timestamp(origin),
                "period": target_period,
                "forecast": forecaster(history, 1),
                "actual": truth.get(target_period),
            }
        )
    out = pd.DataFrame(rows, columns=["origin", "period", "forecast", "actual"])
    out["error"] = out["forecast"] - out["actual"]
    return out


def _looks_monthly(s: pd.Series) -> bool:
    return s.index.to_series().diff().dt.days.median() < 45
