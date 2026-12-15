from datetime import date

import numpy as np
import pandas as pd

from semnal.models import (
    GDP_PREDICTOR_IDS,
    run_gdp_backtest,
    run_inflation_backtest,
    summarize_gdp_subperiods,
    summarize_inflation_subperiods,
)
from semnal.models.gdp import summarize_gdp_vs_benchmarks
from semnal.models.inflation import summarize_inflation_vs_benchmarks
from semnal.site import build_site
from semnal.storage import VintageStore


def _populate_synthetic_site_store(store: VintageStore) -> None:
    rng = np.random.default_rng(17)
    months_cpi = pd.date_range("2024-01-01", periods=30, freq="MS")
    rel_cpi = (months_cpi + pd.DateOffset(months=1, days=11)).date

    for sid in (
        "ins_cpi_yoy",
        "ins_cpi_mom",
        "ins_cpi_food_mom",
        "ins_cpi_food_weight",
        "ins_cpi_nonfood_mom",
        "ins_cpi_nonfood_weight",
        "ins_cpi_services_mom",
        "ins_cpi_services_weight",
        "ins_cpi_fuels_mom",
        "ins_cpi_fuels_weight",
        "ins_cpi_energy_mom",
        "ins_cpi_energy_weight",
    ):
        store.upsert_series(sid, "ins_press", sid, "M", "%", True)

    fuels = 0.2 + rng.normal(0.0, 0.8, len(months_cpi))
    food = 0.3 + 0.15 * np.sin(2 * np.pi * months_cpi.month / 12.0)
    energy = 0.1 + rng.normal(0.0, 0.15, len(months_cpi))
    core_nf = 0.25 + rng.normal(0.0, 0.1, len(months_cpi))
    services = 0.4 + rng.normal(0.0, 0.12, len(months_cpi))
    nonfood = (8.0 * fuels + 7.0 * energy + 32.0 * core_nf) / 47.0
    cpi_data = {
        "ins_cpi_yoy": 5.0 + np.cumsum(rng.normal(0.0, 0.15, len(months_cpi))),
        "ins_cpi_mom": (32.0 * food + 47.0 * nonfood + 21.0 * services) / 100.0,
        "ins_cpi_food_mom": food,
        "ins_cpi_food_weight": np.full(len(months_cpi), 32.0),
        "ins_cpi_nonfood_mom": nonfood,
        "ins_cpi_nonfood_weight": np.full(len(months_cpi), 47.0),
        "ins_cpi_services_mom": services,
        "ins_cpi_services_weight": np.full(len(months_cpi), 21.0),
        "ins_cpi_fuels_mom": fuels,
        "ins_cpi_fuels_weight": np.full(len(months_cpi), 8.0),
        "ins_cpi_energy_mom": energy,
        "ins_cpi_energy_weight": np.full(len(months_cpi), 7.0),
    }
    for sid, vals in cpi_data.items():
        store.write_observations(
            pd.DataFrame(
                {
                    "series_id": sid,
                    "period": months_cpi.date,
                    "value": vals,
                    "vintage_date": rel_cpi,
                }
            )
        )

    weeks = pd.date_range("2024-01-01", "2026-07-01", freq="W-MON")
    pump = 7.0 + np.cumsum(rng.normal(0.0, 0.05, len(weeks)))
    for sid in ("ec_oil_ro_euro95_ron", "ec_oil_ro_diesel_ron"):
        store.upsert_series(sid, "ec_oil", sid, "W", "RON", True)
        store.write_observations(
            pd.DataFrame(
                {
                    "series_id": sid,
                    "period": weeks.date,
                    "value": pump,
                    "vintage_date": (weeks + pd.DateOffset(days=3)).date,
                }
            )
        )

    days = pd.date_range("2020-01-01", "2026-12-15", freq="B")
    for sid, src, base in (
        ("bnr_eur_ron", "bnr", 4.97),
        ("bnr_usd_ron", "bnr", 4.60),
        ("fred_brent_usd", "fred", 78.0),
    ):
        store.upsert_series(sid, src, sid, "D", "unit", True)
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

    for sid, src, base in (
        ("fred_ttf_gas_usd", "fred", 12.0),
        ("fao_food_price_index", "fao", 122.0),
        ("ec_price_exp_retail_ro", "ec_esi", 15.0),
        ("ec_price_exp_industry_ro", "ec_esi", 12.0),
        ("ec_price_exp_services_ro", "ec_esi", 18.0),
        ("ec_price_exp_consumer_ro", "ec_esi", 22.0),
        ("ins_net_wage", "ins_tempo", 5100.0),
    ):
        store.upsert_series(sid, src, sid, "M", "unit", True)
        store.write_observations(
            pd.DataFrame(
                {
                    "series_id": sid,
                    "period": months_cpi.date,
                    "value": base + np.linspace(0.0, 4.0, len(months_cpi)),
                    "vintage_date": (months_cpi + pd.DateOffset(days=7)).date,
                }
            )
        )

    quarters = pd.date_range("2012-01-01", "2026-07-01", freq="QS")
    months = pd.date_range("2008-01-01", "2026-10-01", freq="MS")
    factor = np.zeros(len(months))
    for i in range(1, len(months)):
        factor[i] = 0.7 * factor[i - 1] + rng.normal(0.0, 0.6)
    f_q = pd.Series(factor, index=months).resample("QS").mean()
    qoq_vals = 0.7 + 0.6 * f_q.reindex(quarters).to_numpy() + rng.normal(0.0, 0.2, len(quarters))
    yoy_ser = (
        (1.0 + pd.Series(qoq_vals, index=quarters) / 100.0)
        .rolling(4)
        .apply(lambda x: x.prod(), raw=True)
        - 1.0
    ) * 100.0

    for sid, src in (
        ("ins_gdp_qoq_sa", "ins_press"),
        ("ins_gdp_yoy_sa", "ins_press"),
        ("eurostat_gdp_ea_qoq_sa", "eurostat"),
    ):
        store.upsert_series(sid, src, sid, "Q", "%", True)

    q_rel = (quarters + pd.DateOffset(months=3, days=44)).date
    store.write_observations(
        pd.DataFrame(
            {
                "series_id": "ins_gdp_qoq_sa",
                "period": quarters.date,
                "value": qoq_vals,
                "vintage_date": q_rel,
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

    for sid in GDP_PREDICTOR_IDS:
        if sid in ("ins_gdp_qoq_sa", "ins_gdp_yoy_sa", "eurostat_gdp_ea_qoq_sa", "bnr_eur_ron"):
            continue
        is_survey = sid.startswith("ec_") or sid == "ins_unemployment_rate"
        src = (
            "ec_esi"
            if sid.startswith("ec_")
            else ("eurostat" if sid.startswith("ro_") else "ins")
        )
        store.upsert_series(sid, src, sid, "M", "bal" if is_survey else "idx", True)
        if is_survey:
            slope = -0.4 if sid == "ins_unemployment_rate" else 1.2
            vals = 100.0 + factor * slope + rng.normal(0, 0.2, len(months))
        else:
            growth = 0.25 + 0.5 * factor + rng.normal(0, 0.15, len(months))
            vals = 100.0 * np.cumprod(1.0 + growth / 100.0)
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


def test_build_site_generates_html_cards_and_csvs(tmp_path):
    db_path = tmp_path / "semnal.duckdb"
    pq_dir = tmp_path / "parquet"
    out_dir = tmp_path / "site"
    pq_dir.mkdir()

    with VintageStore(db_path) as store:
        _populate_synthetic_site_store(store)

        inf_bt = run_inflation_backtest(store, horizons=(30, 7), min_train_obs=18)
        gdp_bt = run_gdp_backtest(store, horizons=(30, 7), min_train_quarters=16)

        bench = pd.concat(
            [
                inf_bt.assign(model="random_walk", eval_target="first_release"),
                inf_bt.assign(model="ar1", eval_target="first_release"),
                gdp_bt[gdp_bt["model"] == "bridge"].assign(model="random_walk"),
                gdp_bt[gdp_bt["model"] == "bridge"].assign(model="ar1"),
                gdp_bt[gdp_bt["model"] == "bridge"].assign(model="historical_mean"),
            ],
            ignore_index=True,
        )
        inf_sum = summarize_inflation_vs_benchmarks(inf_bt, bench)
        inf_sub = summarize_inflation_subperiods(inf_bt, bench)
        gdp_sum = summarize_gdp_vs_benchmarks(gdp_bt, bench)
        gdp_sub = summarize_gdp_subperiods(gdp_bt, bench)

        inf_bt.to_parquet(pq_dir / "inflation_backtest.parquet", index=False)
        inf_sum.to_parquet(pq_dir / "inflation_summary.parquet", index=False)
        inf_sub.to_parquet(pq_dir / "inflation_subperiods.parquet", index=False)
        gdp_bt.to_parquet(pq_dir / "gdp_backtest.parquet", index=False)
        gdp_sum.to_parquet(pq_dir / "gdp_summary.parquet", index=False)
        gdp_sub.to_parquet(pq_dir / "gdp_subperiods.parquet", index=False)
        store.save_nowcast(
            "cpi_yoy", date(2026, 7, 1), date(2026, 6, 30), "bottom_up_ridge", 5.8, 5.1, 6.5
        )
        store.export_parquet(pq_dir)

    index_path = build_site(
        db_path=db_path,
        parquet_dir=pq_dir,
        out_dir=out_dir,
        as_of_date=date(2026, 6, 30),
    )

    assert index_path.exists()
    html_text = index_path.read_text(encoding="utf-8")
    assert "Semnal — Nowcasting macroeconomic pentru România" in html_text
    assert "dinuandreicosmin" in html_text
    assert 'property="og:image"' in html_text
    assert "Experimental" in html_text
    assert "<details" in html_text
    assert "<svg" in html_text
    assert (out_dir / ".nojekyll").exists()
    assert (out_dir / "cards" / "cpi_card.svg").exists()
    assert (out_dir / "cards" / "gdp_card.svg").exists()
    assert (out_dir / "cards" / "cpi_card.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (out_dir / "cards" / "gdp_card.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (out_dir / "data" / "inflation_backtest.csv").exists()
    assert (out_dir / "data" / "gdp_backtest.csv").exists()
    assert (out_dir / "data" / "nowcasts.csv").exists()
    assert (out_dir / "data" / "administrative_measures.csv").exists()
