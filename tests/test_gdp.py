from datetime import date

import numpy as np
import pandas as pd
import pytest

from semnal.models import (
    GDP_MODELS,
    GDP_PREDICTOR_IDS,
    VintageCache,
    decompose_dfm_news,
    nowcast_latest_gdp,
    run_gdp_backtest,
    summarize_gdp_subperiods,
)
from semnal.models.gdp import (
    _chain_yoy_sa,
    _fit_bridge,
    _fit_dfm_and_predict,
    _fit_midas,
    _kalman_filter_smoother,
)
from semnal.storage import VintageStore


def _populate_synthetic_gdp_store(store: VintageStore) -> None:
    quarters = pd.date_range("2012-01-01", "2026-07-01", freq="QS")
    rng = np.random.default_rng(17)

    # Underlying common monthly factor driving both monthly indicators and quarterly GDP
    months = pd.date_range("2008-01-01", "2026-10-01", freq="MS")
    factor = np.zeros(len(months))
    for i in range(1, len(months)):
        factor[i] = 0.7 * factor[i - 1] + rng.normal(0.0, 0.6)

    f_ser = pd.Series(factor, index=months)
    f_q = f_ser.resample("QS").mean()

    qoq_vals = (0.7 + 0.6 * f_q.reindex(quarters).to_numpy() + rng.normal(0.0, 0.2, len(quarters)))
    qoq_ser = pd.Series(qoq_vals, index=quarters)
    yoy_ser = ((1.0 + qoq_ser / 100.0).rolling(4).apply(lambda x: x.prod(), raw=True) - 1.0) * 100.0

    for sid, freq in (
        ("ins_gdp_qoq_sa", "Q"),
        ("ins_gdp_yoy_sa", "Q"),
        ("eurostat_gdp_ea_qoq_sa", "Q"),
        ("bnr_eur_ron", "D"),
    ):
        src = "ins_press" if sid.startswith("ins_") else "eurostat"
        store.upsert_series(sid, src, sid, freq, "%", True)

    q_end_rel = (quarters + pd.DateOffset(months=3) + pd.DateOffset(days=44)).date
    store.write_observations(
        pd.DataFrame(
            {
                "series_id": "ins_gdp_qoq_sa",
                "period": quarters.date,
                "value": qoq_vals,
                "vintage_date": q_end_rel,
            }
        )
    )
    # Add post-flash revisions +0.15pp ~100 days later for realism
    store.write_observations(
        pd.DataFrame(
            {
                "series_id": "ins_gdp_qoq_sa",
                "period": quarters.date,
                "value": qoq_vals + 0.15,
                "vintage_date": (quarters + pd.DateOffset(months=6)).date,
            }
        )
    )
    yoy_valid = yoy_ser.dropna()
    store.write_observations(
        pd.DataFrame(
            {
                "series_id": "ins_gdp_yoy_sa",
                "period": yoy_valid.index.date,
                "value": yoy_valid.to_numpy(),
                "vintage_date": (yoy_valid.index + pd.DateOffset(months=3, days=44)).date,
            }
        )
    )
    store.write_observations(
        pd.DataFrame(
            {
                "series_id": "eurostat_gdp_ea_qoq_sa",
                "period": quarters.date,
                "value": 0.3 + 0.4 * qoq_vals,
                "vintage_date": [date(2026, 12, 14)] * len(quarters),
            }
        )
    )

    # Monthly levels & surveys
    for sid in GDP_PREDICTOR_IDS:
        if sid in ("ins_gdp_qoq_sa", "ins_gdp_yoy_sa", "eurostat_gdp_ea_qoq_sa", "bnr_eur_ron"):
            continue
        is_survey = sid.startswith("ec_") or sid == "ins_unemployment_rate"
        if sid.startswith("ec_"):
            src = "ec_esi"
        elif sid.startswith("ro_"):
            src = "eurostat"
        else:
            src = "ins_tempo"
        store.upsert_series(sid, src, sid, "M", "bal" if is_survey else "index", True)
        if is_survey:
            slope = -0.4 if sid == "ins_unemployment_rate" else 1.2
            vals = 100.0 + factor * slope + rng.normal(0, 0.2, len(months))
        else:
            growth = 0.25 + 0.5 * factor + rng.normal(0, 0.15, len(months))
            vals = 100.0 * np.cumprod(1.0 + growth / 100.0)
        # Keep snapshot_only date realistic
        store.write_observations(
            pd.DataFrame(
                {
                    "series_id": sid,
                    "period": months.date,
                    "value": vals,
                    "vintage_date": [date(2026, 12, 14)] * len(months),
                }
            )
        )

    days = pd.date_range("2020-01-01", "2026-12-15", freq="B")
    store.write_observations(
        pd.DataFrame(
            {
                "series_id": "bnr_eur_ron",
                "period": days.date,
                "value": 4.97 + rng.normal(0.0, 0.01, len(days)),
                "vintage_date": days.date,
            }
        )
    )


def test_kalman_filter_smoother_handles_missing_ragged_edge():
    rng = np.random.default_rng(42)
    T, N, K = 30, 4, 1
    Lambda = np.ones((N, K))
    A = np.array([[0.7]])
    Q = np.array([[0.3]])
    R_diag = np.full(N, 0.2)
    Y = rng.normal(0.0, 1.0, size=(T, N))
    # Simulate ragged edge in final two months
    Y[-2, :2] = np.nan
    Y[-1, :] = np.nan
    f_smooth, P_smooth = _kalman_filter_smoother(Y, Lambda, A, Q, R_diag)
    assert f_smooth.shape == (T, K)
    assert np.all(np.isfinite(f_smooth))
    assert P_smooth[-1, 0, 0] > 0.0


def test_chain_yoy_sa_matches_exact_compounding():
    idx = pd.date_range("2024-01-01", periods=3, freq="QS")
    qoq = pd.Series([1.0, 2.0, -0.5], index=idx)
    yoy = _chain_yoy_sa(qoq, pd.Timestamp("2024-10-01"), 1.5)
    expected = (1.01 * 1.02 * 0.995 * 1.015 - 1.0) * 100.0
    assert yoy == pytest.approx(expected)


def test_gdp_models_backtest_news_and_live_nowcast():
    store = VintageStore(":memory:")
    _populate_synthetic_gdp_store(store)
    cache = VintageCache(store, series_ids=GDP_PREDICTOR_IDS)

    target_q = pd.Timestamp("2026-07-01")
    origin = date(2026, 11, 6)
    b = _fit_bridge(cache, origin, target_q)
    m = _fit_midas(cache, origin, target_q)
    d = _fit_dfm_and_predict(cache, origin, target_q).qoq_pred
    assert all(np.isfinite(v) for v in (b, m, d))

    # News decomposition between T-30 and T-2 must reconcile exactly to DFM prediction move
    prev_res, curr_res, news_df = decompose_dfm_news(
        cache, target_q.date(), date(2026, 10, 15), date(2026, 11, 11)
    )
    assert not news_df.empty
    assert news_df["impact_qoq_pp"].sum() == pytest.approx(
        curr_res.qoq_pred - prev_res.qoq_pred, abs=1e-3
    )

    bt = run_gdp_backtest(store, horizons=(30, 7), min_train_quarters=16)
    assert not bt.empty
    assert set(bt["target_id"]) == {"ins_gdp_qoq_sa", "ins_gdp_yoy_sa"}
    assert set(bt["eval_target"]) == {"first_release", "latest"}
    assert set(bt["model"]) == set(GDP_MODELS)
    assert (bt["lower_80"] < bt["forecast"]).all() and (bt["forecast"] < bt["upper_80"]).all()

    fcst, live_news, intervals = nowcast_latest_gdp(
        store, target_period=date(2026, 10, 1), as_of_date=date(2026, 12, 15), backtest_preds=bt
    )
    assert fcst.period == date(2026, 10, 1)
    assert np.isfinite(fcst.qoq_sa) and np.isfinite(fcst.yoy_sa)
    assert sum(fcst.ensemble_weights.values()) == pytest.approx(1.0)
    assert intervals["ins_gdp_qoq_sa"][0] < fcst.qoq_sa < intervals["ins_gdp_qoq_sa"][1]
    assert isinstance(live_news, pd.DataFrame)

    bench = bt[bt["model"] == "bridge"].assign(model="historical_mean")
    sub_df = summarize_gdp_subperiods(bt, bench, horizon_days=7)
    assert set(sub_df["subperiod"]) == {"all", "ex_covid"}
    assert "gdp_equal" in set(sub_df["model"])
