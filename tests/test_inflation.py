from datetime import date

import numpy as np
import pandas as pd
import pytest

from semnal.backtest import simulated_as_of
from semnal.models import (
    CPI_COMPONENTS,
    VintageCache,
    build_monthly_shock_panel,
    explain_nowcast_move,
    nowcast_cpi_at_origin,
    run_inflation_backtest,
)
from semnal.storage import VintageStore


def test_fiscal_calendar_shock_panel_maps_verified_events():
    panel = build_monthly_shock_panel("2015-01-01", "2026-12-01")
    assert panel.loc[pd.Timestamp("2015-06-01"), "food_tax_wedge_pp"] < -5.0
    assert panel.loc[pd.Timestamp("2015-06-01"), "food_admin_regime"] == 1.0
    assert panel.loc[pd.Timestamp("2015-07-01"), "food_prev_admin_regime"] == 1.0
    assert panel.loc[pd.Timestamp("2025-07-01"), "energy_admin_regime"] == 1.0
    assert panel.loc[pd.Timestamp("2025-08-01"), "nonfood_core_tax_wedge_pp"] > 1.0
    assert panel.loc[pd.Timestamp("2025-08-01"), "food_tax_wedge_pp"] > 1.0
    assert panel.loc[pd.Timestamp("2025-08-01"), "services_tax_wedge_pp"] > 1.0


def test_vintage_cache_matches_simulated_as_of():
    store = VintageStore(":memory:")
    store.upsert_series("ins_cpi_yoy", "ins_press", "CPI YoY", "M", "%", True)
    store.upsert_series("ec_price_exp_retail_ro", "ec_esi", "Price exp", "M", "bal", True)

    months = pd.date_range("2025-01-01", periods=6, freq="MS")
    store.write_observations(
        pd.DataFrame(
            {
                "series_id": "ins_cpi_yoy",
                "period": months.date,
                "value": [4.9, 5.0, 4.8, 4.9, 5.4, 5.7],
                "vintage_date": (months + pd.DateOffset(months=1, days=11)).date,
            }
        )
    )
    store.write_observations(
        pd.DataFrame(
            {
                "series_id": "ec_price_exp_retail_ro",
                "period": months.date,
                "value": [10.0, 12.0, 11.0, 13.0, 14.0, 15.0],
                "vintage_date": [date(2026, 12, 15)] * len(months),
            }
        )
    )

    cache = VintageCache(store, ("ins_cpi_yoy", "ec_price_exp_retail_ro"))
    cutoff = date(2025, 5, 1)
    for sid in ("ins_cpi_yoy", "ec_price_exp_retail_ro"):
        expected, _ = simulated_as_of(store, sid, cutoff)
        actual = cache.as_of(sid, cutoff)
        pd.testing.assert_series_equal(actual, expected, check_freq=False)


def _populate_synthetic_cpi_store(store: VintageStore) -> None:
    months = pd.date_range("2024-01-01", periods=30, freq="MS")
    rel_dates = (months + pd.DateOffset(months=1, days=11)).date

    series_defs = [
        ("ins_cpi_yoy", "ins_press", "M"),
        ("ins_cpi_mom", "ins_press", "M"),
        ("ins_cpi_food_mom", "ins_press", "M"),
        ("ins_cpi_food_weight", "ins_press", "M"),
        ("ins_cpi_nonfood_mom", "ins_press", "M"),
        ("ins_cpi_nonfood_weight", "ins_press", "M"),
        ("ins_cpi_services_mom", "ins_press", "M"),
        ("ins_cpi_services_weight", "ins_press", "M"),
        ("ins_cpi_fuels_mom", "ins_press", "M"),
        ("ins_cpi_fuels_weight", "ins_press", "M"),
        ("ins_cpi_energy_mom", "ins_press", "M"),
        ("ins_cpi_energy_weight", "ins_press", "M"),
        ("ec_oil_ro_euro95_ron", "ec_oil", "W"),
        ("ec_oil_ro_diesel_ron", "ec_oil", "W"),
        ("bnr_eur_ron", "bnr", "D"),
        ("bnr_usd_ron", "bnr", "D"),
        ("fred_brent_usd", "fred", "D"),
        ("fred_ttf_gas_usd", "fred", "M"),
        ("fao_food_price_index", "fao", "M"),
        ("ec_price_exp_retail_ro", "ec_esi", "M"),
        ("ec_price_exp_industry_ro", "ec_esi", "M"),
        ("ec_price_exp_services_ro", "ec_esi", "M"),
        ("ec_price_exp_consumer_ro", "ec_esi", "M"),
        ("ins_net_wage", "ins_tempo", "M"),
    ]
    for sid, src, freq in series_defs:
        store.upsert_series(sid, src, sid, freq, "%", True)

    rng = np.random.default_rng(7)
    fuels = 0.2 + rng.normal(0.0, 0.8, len(months))
    food = 0.3 + 0.15 * np.sin(2 * np.pi * months.month / 12.0) + rng.normal(0.0, 0.2, len(months))
    energy = 0.1 + rng.normal(0.0, 0.15, len(months))
    core_nf = 0.25 + rng.normal(0.0, 0.1, len(months))
    services = 0.4 + rng.normal(0.0, 0.12, len(months))
    nonfood = (8.0 * fuels + 7.0 * energy + 32.0 * core_nf) / 47.0
    headline_mom = (32.0 * food + 47.0 * nonfood + 21.0 * services) / 100.0
    headline_yoy = 5.0 + np.cumsum(rng.normal(0.0, 0.15, len(months)))

    cpi_data = {
        "ins_cpi_yoy": headline_yoy,
        "ins_cpi_mom": headline_mom,
        "ins_cpi_food_mom": food,
        "ins_cpi_food_weight": np.full(len(months), 32.0),
        "ins_cpi_nonfood_mom": nonfood,
        "ins_cpi_nonfood_weight": np.full(len(months), 47.0),
        "ins_cpi_services_mom": services,
        "ins_cpi_services_weight": np.full(len(months), 21.0),
        "ins_cpi_fuels_mom": fuels,
        "ins_cpi_fuels_weight": np.full(len(months), 8.0),
        "ins_cpi_energy_mom": energy,
        "ins_cpi_energy_weight": np.full(len(months), 7.0),
    }
    for sid, vals in cpi_data.items():
        store.write_observations(
            pd.DataFrame(
                {
                    "series_id": sid,
                    "period": months.date,
                    "value": vals,
                    "vintage_date": rel_dates,
                }
            )
        )

    # Weekly pump & daily FX/Brent through end of synthetic span
    weeks = pd.date_range("2024-01-01", "2026-07-01", freq="W-MON")
    pump_vals = 7.0 + np.cumsum(rng.normal(0.0, 0.05, len(weeks)))
    for sid in ("ec_oil_ro_euro95_ron", "ec_oil_ro_diesel_ron"):
        store.write_observations(
            pd.DataFrame(
                {
                    "series_id": sid,
                    "period": weeks.date,
                    "value": pump_vals,
                    "vintage_date": (weeks + pd.DateOffset(days=3)).date,
                }
            )
        )

    days = pd.date_range("2024-01-01", "2026-07-01", freq="B")
    for sid, base in (("bnr_eur_ron", 4.97), ("bnr_usd_ron", 4.60), ("fred_brent_usd", 78.0)):
        store.write_observations(
            pd.DataFrame(
                {
                    "series_id": sid,
                    "period": days.date,
                    "value": base + np.cumsum(rng.normal(0.0, 0.01, len(days))),
                    "vintage_date": days.date,
                }
            )
        )

    for sid, base in (
        ("fred_ttf_gas_usd", 12.0),
        ("fao_food_price_index", 122.0),
        ("ec_price_exp_retail_ro", 15.0),
        ("ec_price_exp_industry_ro", 12.0),
        ("ec_price_exp_services_ro", 18.0),
        ("ec_price_exp_consumer_ro", 22.0),
        ("ins_net_wage", 5100.0),
    ):
        store.write_observations(
            pd.DataFrame(
                {
                    "series_id": sid,
                    "period": months.date,
                    "value": base + np.linspace(0.0, 4.0, len(months)),
                    "vintage_date": (months + pd.DateOffset(days=7)).date,
                }
            )
        )


def test_bottom_up_cpi_forecast_backtest_and_explain():
    store = VintageStore(":memory:")
    _populate_synthetic_cpi_store(store)
    cache = VintageCache(store)

    # Before Apr release (May 12), last published month on May 10 is Mar 2026 -> 2-step chain.
    fcst_early = nowcast_cpi_at_origin(cache, date(2026, 5, 1), date(2026, 5, 10))
    assert fcst_early.last_cpi_period == date(2026, 3, 1)
    # 3-step chain (targeting Jun 2026 on May 10) also resolves cleanly without KeyError.
    fcst_three = nowcast_cpi_at_origin(cache, date(2026, 6, 1), date(2026, 5, 10))
    assert fcst_three.last_cpi_period == date(2026, 3, 1)
    assert set(fcst_early.components_mom) == set(CPI_COMPONENTS)
    assert np.isfinite(fcst_early.cpi_yoy)
    assert np.isfinite(fcst_early.cpi_mom)

    bt = run_inflation_backtest(store, horizons=(30, 7), min_train_obs=18)
    assert not bt.empty
    assert set(bt["target_id"]) == {"ins_cpi_mom", "ins_cpi_yoy"}
    assert (bt["lower_90"] <= bt["lower_80"]).all()
    assert (bt["lower_80"] < bt["forecast"]).all()
    assert (bt["forecast"] < bt["upper_80"]).all()
    assert (bt["upper_80"] <= bt["upper_90"]).all()

    curr, prev, comp_df, intervals = explain_nowcast_move(
        store,
        target_period=date(2026, 7, 1),
        as_of_date=date(2026, 6, 30),
        backtest_preds=bt,
    )
    assert curr.period == date(2026, 7, 1)
    assert prev.origin == date(2026, 6, 23)
    assert set(comp_df["component"]) == set(CPI_COMPONENTS)
    assert intervals["ins_cpi_yoy"][0] < curr.cpi_yoy < intervals["ins_cpi_yoy"][1]
    reconciled = float(
        comp_df["move_7d_yoy_pp"].sum() + comp_df["prev_ins_surprise_yoy_pp"].iloc[0]
    )
    assert reconciled == pytest.approx(curr.cpi_yoy - prev.cpi_yoy, abs=1e-4)


def test_shock_panel_respects_announced_date():
    before = build_monthly_shock_panel("2025-01-01", "2025-09-01", as_of_date=date(2025, 2, 1))
    after = build_monthly_shock_panel("2025-01-01", "2025-09-01", as_of_date=date(2025, 3, 5))
    assert before.loc[pd.Timestamp("2025-07-01"), "energy_tax_wedge_pp"] == 0.0
    assert after.loc[pd.Timestamp("2025-07-01"), "energy_tax_wedge_pp"] > 20.0
