from datetime import date

import numpy as np
import pandas as pd

from semnal.backtest import (
    audit_vintages,
    coverage,
    diebold_mariano,
    ragged_edge_snapshot,
    relative_rmse,
    rolling_origin,
    run_benchmark_backtest,
    simulated_as_of,
    summarize_benchmarks,
)
from semnal.models import random_walk, seasonal_mean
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


def test_seasonal_mean_infers_quarterly_period():
    q_idx = pd.date_range("2020-01-01", periods=8, freq="QS")
    # Values strictly depend on quarter-of-year (Q1=1, Q2=2, Q3=3, Q4=4).
    q_series = pd.Series([1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0], index=q_idx)
    assert seasonal_mean(q_series, h=1) == 1.0
    assert seasonal_mean(q_series, h=2) == 2.0


def test_audit_vintages_and_simulated_as_of():
    store = VintageStore(":memory:")
    store.upsert_series("ins_cpi_yoy", "ins_press", "CPI YoY", "M", "%", True)
    store.upsert_series("ins_retail_trade", "ins_tempo", "Retail", "M", "index", True)

    periods = pd.date_range("2025-01-01", periods=4, freq="MS")
    cpi_df = pd.DataFrame(
        {
            "series_id": "ins_cpi_yoy",
            "period": periods,
            "value": [4.9, 5.0, 4.8, 4.9],
            "vintage_date": [
                date(2025, 2, 12),
                date(2025, 3, 12),
                date(2025, 4, 11),
                date(2025, 5, 13),
            ],
        }
    )
    # Snapshot-only API stamps every historical period with today's fetch date.
    retail_df = pd.DataFrame(
        {
            "series_id": "ins_retail_trade",
            "period": periods,
            "value": [120.0, 121.0, 122.0, 123.0],
            "vintage_date": [date(2026, 12, 14)] * 4,
        }
    )
    store.write_observations(cpi_df)
    store.write_observations(retail_df)

    audit = audit_vintages(store).set_index("series_id")
    assert audit.loc["ins_cpi_yoy", "vintage_regime"] == "real_vintages"
    assert not bool(audit.loc["ins_cpi_yoy", "lookahead_risk"])
    assert audit.loc["ins_retail_trade", "vintage_regime"] == "snapshot_only"
    assert bool(audit.loc["ins_retail_trade", "lookahead_risk"])

    # Raw store.as_of on 2025-04-01 sees 0 rows for snapshot series, whereas simulated_as_of
    # enforces typical_lag_days=42: Jan (end 2025-01-31 + 42d = 2025-03-14) is visible, Feb is not.
    assert store.as_of("ins_retail_trade", date(2025, 4, 1)).empty
    sim, regime = simulated_as_of(store, "ins_retail_trade", date(2025, 4, 1))
    assert regime == "pseudo_real_time"
    assert list(sim.index.date) == [date(2025, 1, 1)]


def test_ragged_edge_and_horizon_benchmark_suite():
    store = VintageStore(":memory:")
    store.upsert_series("ins_gdp_qoq_sa", "ins_press", "GDP QoQ SA", "Q", "%", True)
    store.upsert_series("ec_esi_ro", "ec_esi", "ESI RO", "M", "index", True)

    q_periods = pd.date_range("2022-01-01", periods=16, freq="QS")
    rows: list[dict[str, object]] = []
    for idx, p in enumerate(q_periods):
        # Flash release ~45 days after quarter end
        q_end = (p + pd.DateOffset(months=3) - pd.DateOffset(days=1)).date()
        flash_date = (pd.Timestamp(q_end) + pd.DateOffset(days=45)).date()
        flash_val = 0.5 + 0.1 * (idx % 4)
        rows.append(
            {
                "series_id": "ins_gdp_qoq_sa",
                "period": p.date(),
                "value": flash_val,
                "vintage_date": flash_date,
            }
        )
        # Revision +0.2pp ~100 days later
        rows.append(
            {
                "series_id": "ins_gdp_qoq_sa",
                "period": p.date(),
                "value": flash_val + 0.2,
                "vintage_date": (pd.Timestamp(q_end) + pd.DateOffset(days=145)).date(),
            }
        )
    store.write_observations(pd.DataFrame(rows))

    esi_periods = pd.date_range("2025-01-01", periods=12, freq="MS")
    store.write_observations(
        pd.DataFrame(
            {
                "series_id": "ec_esi_ro",
                "period": esi_periods.date,
                "value": np.linspace(100.0, 105.0, len(esi_periods)),
                "vintage_date": [date(2026, 12, 14)] * len(esi_periods),
            }
        )
    )

    re_df = ragged_edge_snapshot(store, target_series_id="ins_gdp_qoq_sa", horizons=(30, 14, 7, 2))
    assert set(re_df["series_id"]) == {"ins_gdp_qoq_sa", "ec_esi_ro"}
    assert {"T-30", "T-14", "T-7", "T-2"} <= set(re_df.columns)

    preds = run_benchmark_backtest(
        store, targets=("ins_gdp_qoq_sa",), horizons=(30, 14, 7, 2), min_train_obs=8
    )
    assert not preds.empty
    assert set(preds["eval_target"]) == {"first_release", "latest"}
    # Latest truth differs from first_release truth due to simulated revision.
    first_mae = preds[preds["eval_target"] == "first_release"]["error"].abs().mean()
    latest_mae = preds[preds["eval_target"] == "latest"]["error"].abs().mean()
    assert first_mae != latest_mae

    summary = summarize_benchmarks(preds)
    assert set(summary["model"]) == {"random_walk", "historical_mean", "seasonal_mean", "ar1"}
    assert set(summary["horizon_days"]) == {30, 14, 7, 2}
