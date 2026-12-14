"""Horizon-aware benchmark backtest suite (2015-2026) using strict as_of() vintages."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from datetime import date, timedelta

import numpy as np
import pandas as pd

from semnal.backtest.audit import period_end
from semnal.backtest.evaluation import diebold_mariano, relative_rmse, rmse
from semnal.models.benchmarks import BENCHMARKS, Forecaster
from semnal.storage import VintageStore

BENCHMARK_TARGETS: tuple[str, ...] = (
    "ins_cpi_yoy",
    "ins_cpi_mom",
    "ins_gdp_qoq_sa",
    "ins_gdp_yoy_sa",
)
DEFAULT_HORIZONS: tuple[int, ...] = (30, 14, 7, 2)


def _steps_between(last_period: date, target_period: date, frequency: str) -> int:
    months_diff = (target_period.year - last_period.year) * 12 + (
        target_period.month - last_period.month
    )
    if frequency == "M":
        return months_diff
    if frequency == "Q":
        return months_diff // 3
    raise ValueError(f"Unsupported frequency for horizon benchmark: {frequency}")


def release_schedule(
    store: VintageStore,
    series_id: str,
    *,
    max_release_lag_days: int = 90,
) -> pd.DataFrame:
    """Return real-time target periods paired with their first post-period release date."""
    row = store.con.execute(
        "SELECT frequency FROM series WHERE series_id = ?", [series_id]
    ).fetchone()
    if row is None:
        raise KeyError(f"Unknown series_id: {series_id}")
    freq = str(row[0])

    raw = store.con.execute(
        """
        SELECT period, vintage_date, value
        FROM observations
        WHERE series_id = ?
        ORDER BY period, vintage_date
        """,
        [series_id],
    ).df()
    if raw.empty:
        return pd.DataFrame(columns=["period", "release_date", "first_value"])

    records: list[dict[str, object]] = []
    for p_val, grp in raw.groupby("period", sort=True):
        p_date = pd.Timestamp(p_val).date()
        pend = period_end(p_date, freq)
        valid = grp[pd.to_datetime(grp["vintage_date"]).dt.date > pend]
        if valid.empty:
            continue
        first_row = valid.iloc[0]
        rel_date = pd.Timestamp(first_row["vintage_date"]).date()
        if (rel_date - pend).days > max_release_lag_days:
            # Exclude historical backfills stamped years after the reference period.
            continue
        records.append(
            {
                "period": p_date,
                "release_date": rel_date,
                "first_value": float(first_row["value"]),
                "frequency": freq,
            }
        )
    return pd.DataFrame(records)


def run_benchmark_backtest(
    store: VintageStore,
    targets: tuple[str, ...] = BENCHMARK_TARGETS,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    models: Mapping[str, Forecaster] | None = None,
    min_train_obs: int = 12,
    start_period: date | None = None,
) -> pd.DataFrame:
    """Run vintage-safe benchmarks across targets, horizons (T-30/14/7/2), and truth defs."""
    model_map = BENCHMARKS if models is None else models
    pred_rows: list[dict[str, object]] = []

    for series_id in targets:
        sched = release_schedule(store, series_id)
        if sched.empty:
            continue
        if start_period is not None:
            sched = sched[sched["period"] >= start_period]
        latest_truth = store.latest(series_id)

        for rec in sched.to_dict("records"):
            target_p: date = rec["period"]
            rel_date: date = rec["release_date"]
            freq: str = str(rec["frequency"])
            first_val = float(rec["first_value"])
            latest_val = float(latest_truth.loc[pd.Timestamp(target_p)])

            for h_days in horizons:
                origin = rel_date - timedelta(days=h_days)
                history = store.as_of(series_id, origin)
                # Keep only observations up to target_p - 1 period (defensive guard).
                history = history[history.index < pd.Timestamp(target_p)]
                if len(history) < min_train_obs:
                    continue

                last_p = history.index[-1].date()
                steps = _steps_between(last_p, target_p, freq)
                if steps < 1:
                    continue

                for model_name, forecaster in model_map.items():
                    fcst = float(forecaster(history, steps))
                    for eval_target, actual in (
                        ("first_release", first_val),
                        ("latest", latest_val),
                    ):
                        pred_rows.append(
                            {
                                "target_id": series_id,
                                "eval_target": eval_target,
                                "horizon_days": h_days,
                                "model": model_name,
                                "origin": origin,
                                "release_date": rel_date,
                                "period": target_p,
                                "steps_ahead": steps,
                                "forecast": fcst,
                                "actual": actual,
                                "error": fcst - actual,
                            }
                        )

    return pd.DataFrame(pred_rows)


def summarize_benchmarks(predictions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate benchmark predictions into an accuracy table vs Random Walk and AR(1)."""
    if predictions.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for (target_id, eval_target, h_days), grp in predictions.groupby(
        ["target_id", "eval_target", "horizon_days"], sort=True
    ):
        pivoted = grp.pivot(index="period", columns="model", values="error")
        rw_err = pivoted["random_walk"].to_numpy(dtype=float) if "random_walk" in pivoted else None
        ar1_err = pivoted["ar1"].to_numpy(dtype=float) if "ar1" in pivoted else None

        for model_name, m_grp in grp.groupby("model", sort=True):
            errs = m_grp["error"].to_numpy(dtype=float)
            model_rmse = rmse(errs)
            model_mae = float(np.nanmean(np.abs(errs)))

            rel_rw = np.nan
            dm_stat = np.nan
            dm_p = np.nan
            if rw_err is not None and model_name in pivoted:
                m_aligned = pivoted[model_name].to_numpy(dtype=float)
                rel_rw = relative_rmse(m_aligned, rw_err)
                if model_name != "random_walk":
                    with contextlib.suppress(ValueError):
                        dm_stat, dm_p = diebold_mariano(m_aligned, rw_err, h=1)

            rel_ar1 = np.nan
            if ar1_err is not None and model_name in pivoted:
                rel_ar1 = relative_rmse(pivoted[model_name].to_numpy(dtype=float), ar1_err)

            rows.append(
                {
                    "target_id": target_id,
                    "eval_target": eval_target,
                    "horizon_days": int(h_days),
                    "model": model_name,
                    "n_obs": int(len(m_grp)),
                    "first_period": m_grp["period"].min(),
                    "last_period": m_grp["period"].max(),
                    "rmse": model_rmse,
                    "mae": model_mae,
                    "rel_rmse_vs_rw": rel_rw,
                    "rel_rmse_vs_ar1": rel_ar1,
                    "dm_stat_vs_rw": dm_stat,
                    "dm_p_vs_rw": dm_p,
                }
            )

    out = pd.DataFrame(rows)
    return out.sort_values(
        ["target_id", "eval_target", "horizon_days", "rmse"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)
