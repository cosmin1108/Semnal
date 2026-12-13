import numpy as np
import pandas as pd

from semnal.backtest import coverage, diebold_mariano, relative_rmse, rolling_origin
from semnal.models import random_walk
from semnal.storage import VintageStore


def test_rolling_origin_uses_only_published_data():
    store = VintageStore(":memory:")
    periods = pd.date_range("2025-01-01", periods=12, freq="MS")
    df = pd.DataFrame(
        {
            "series_id": "cpi",
            "period": periods,
            "value": np.arange(12, dtype=float),
            # each month is published on the 12th of the next month
            "vintage_date": periods + pd.DateOffset(months=1, days=11),
        }
    )
    store.write_observations(df)
    res = rolling_origin(store, "cpi", random_walk, [pd.Timestamp("2025-06-01").date()])
    row = res.iloc[0]
    # On 1 June the latest published month is April (published 12 May): forecast May.
    assert row["period"] == pd.Timestamp("2025-05-01")
    assert row["forecast"] == 3.0
    assert row["actual"] == 4.0


def test_evaluation_metrics():
    model = np.array([0.1, -0.2, 0.1, 0.0, 0.2])
    bench = np.array([0.5, -0.6, 0.4, 0.3, -0.5])
    assert relative_rmse(model, bench) < 1
    stat, p = diebold_mariano(model, bench)
    assert stat < 0 and 0 <= p <= 1
    assert coverage([1, 2, 3, 4], [0, 0, 0, 0], [2, 2, 2, 5]) == 0.75
