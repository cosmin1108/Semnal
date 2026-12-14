# Raport Etapa 2 — Audit Vintage & Benchmark Suite

Generat din `data/semnal.duckdb` cu `semnal benchmark --save` și `semnal audit`.
Toate estimările folosesc strict `store.as_of(...)` la orizonturile `T-30`, `T-14`, `T-7` și `T-2` zile înaintea comunicatului INS.

## 1. Auditul surselor (*vintage* & risc de *look-ahead*)

| source | vintage_regime | lookahead_risk | n_series | min_hist_yr | max_hist_yr | med_lag_d |
| --- | --- | --- | --- | --- | --- | --- |
| bnr | real_vintages | False | 2 | 21.9 | 21.9 | 0.0 |
| ec_esi | snapshot_only | True | 13 | 23.5 | 46.8 | - |
| ec_oil | real_vintages | False | 4 | 18.9 | 18.9 | 3.0 |
| energy_ro | real_vintages | False | 3 | 0.4 | 0.4 | 0.0 |
| eurostat | snapshot_only | True | 12 | 18.7 | 35.6 | - |
| fao | proxy_lag | False | 6 | 36.8 | 36.8 | 7.0 |
| fred | proxy_lag | False | 2 | 34.7 | 39.6 | 6.0 |
| ins_press | real_vintages | False | 20 | 11.7 | 16.5 | 12.0 |
| ins_tempo | snapshot_only | True | 11 | 1.7 | 29.7 | - |

## 2. Simulare *ragged edge* — disponibilitatea indicatorilor cheie

### IPC (`ins_cpi_yoy` — ultimul comunicat)

| series_id | source | freq | target_period | release_date | regime | T-30 | T-14 | T-7 | T-2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bnr_eur_ron | bnr | D | 2026-11-01 | 2026-12-14 | real_vintages | 2026-11-13 | 2026-11-27 | 2026-12-07 | 2026-12-11 |
| ec_esi_ro | ec_esi | M | 2026-11-01 | 2026-12-14 | pseudo_real_time | 2026-10-01 | 2026-11-01 | 2026-11-01 | 2026-11-01 |
| ec_oil_ro_diesel_ron | ec_oil | W | 2026-11-01 | 2026-12-14 | real_vintages | 2026-11-09 | 2026-11-23 | 2026-11-30 | 2026-12-07 |
| ro_grid_consumption_mw | energy_ro | D | 2026-11-01 | 2026-12-14 | real_vintages | 2026-11-14 | 2026-11-30 | 2026-12-07 | 2026-12-12 |
| ro_rate_3m | eurostat | M | 2026-11-01 | 2026-12-14 | pseudo_real_time | 2026-10-01 | 2026-10-01 | 2026-10-01 | 2026-11-01 |
| fao_food_price_index | fao | M | 2026-11-01 | 2026-12-14 | proxy_lag | 2026-09-01 | 2026-09-01 | 2026-11-01 | 2026-11-01 |
| fred_brent_usd | fred | D | 2026-11-01 | 2026-12-14 | proxy_lag | 2026-11-10 | 2026-11-26 | 2026-12-03 | 2026-12-08 |
| ins_cpi_yoy | ins_press | M | 2026-11-01 | 2026-12-14 | real_vintages | 2026-10-01 | 2026-10-01 | 2026-10-01 | 2026-10-01 |
| ins_retail_trade | ins_tempo | M | 2026-11-01 | 2026-12-14 | pseudo_real_time | 2026-09-01 | 2026-09-01 | 2026-09-01 | 2026-10-01 |

### PIB (`ins_gdp_qoq_sa` — ultimul comunicat)

| series_id | source | freq | target_period | release_date | regime | T-30 | T-14 | T-7 | T-2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bnr_eur_ron | bnr | D | 2026-07-01 | 2026-11-13 | real_vintages | 2026-10-14 | 2026-10-30 | 2026-11-06 | 2026-11-11 |
| ec_esi_ro | ec_esi | M | 2026-07-01 | 2026-11-13 | pseudo_real_time | 2026-09-01 | 2026-09-01 | 2026-10-01 | 2026-10-01 |
| eurostat_gdp_ea_qoq_sa | eurostat | Q | 2026-07-01 | 2026-11-13 | pseudo_real_time | 2026-04-01 | 2026-07-01 | 2026-07-01 | 2026-07-01 |
| ro_electricity_aim_gwh | eurostat | M | 2026-07-01 | 2026-11-13 | pseudo_real_time | 2026-08-01 | 2026-08-01 | 2026-08-01 | 2026-09-01 |
| ins_cpi_yoy | ins_press | M | 2026-07-01 | 2026-11-13 | real_vintages | 2026-09-01 | 2026-09-01 | 2026-09-01 | 2026-09-01 |
| ins_gdp_qoq_sa | ins_press | Q | 2026-07-01 | 2026-11-13 | real_vintages | 2026-04-01 | 2026-04-01 | 2026-04-01 | 2026-04-01 |
| ins_construction | ins_tempo | M | 2026-07-01 | 2026-11-13 | pseudo_real_time | 2026-08-01 | 2026-08-01 | 2026-08-01 | 2026-09-01 |
| ins_exports_sa | ins_tempo | M | 2026-07-01 | 2026-11-13 | pseudo_real_time | 2026-08-01 | 2026-08-01 | 2026-08-01 | 2026-09-01 |
| ins_industrial_production | ins_tempo | M | 2026-07-01 | 2026-11-13 | pseudo_real_time | 2026-08-01 | 2026-08-01 | 2026-08-01 | 2026-09-01 |
| ins_retail_trade | ins_tempo | M | 2026-07-01 | 2026-11-13 | pseudo_real_time | 2026-08-01 | 2026-08-01 | 2026-08-01 | 2026-09-01 |

## 3. Tabelul complet de erori benchmark (`2016–2026`, `first_release` și `latest`)

| target_id | eval_target | horizon_days | model | n_obs | first_period | last_period | rmse | mae | rel_rmse_vs_rw | rel_rmse_vs_ar1 | dm_stat_vs_rw | dm_p_vs_rw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ins_cpi_mom | first_release | 30 | ar1 | 129 | 2016-03-01 | 2026-11-01 | 0.576 | 0.378 | 0.910 | 1.000 | -1.121 | 0.264 |
| ins_cpi_mom | first_release | 30 | historical_mean | 129 | 2016-03-01 | 2026-11-01 | 0.602 | 0.389 | 0.952 | 1.046 | -0.542 | 0.589 |
| ins_cpi_mom | first_release | 30 | random_walk | 129 | 2016-03-01 | 2026-11-01 | 0.633 | 0.424 | 1.000 | 1.098 | - | - |
| ins_cpi_mom | first_release | 30 | seasonal_mean | 129 | 2016-03-01 | 2026-11-01 | 0.693 | 0.451 | 1.096 | 1.204 | 0.843 | 0.401 |
| ins_cpi_mom | first_release | 14 | ar1 | 130 | 2016-02-01 | 2026-11-01 | 0.538 | 0.350 | 0.923 | 1.000 | -0.714 | 0.477 |
| ins_cpi_mom | first_release | 14 | random_walk | 130 | 2016-02-01 | 2026-11-01 | 0.584 | 0.405 | 1.000 | 1.084 | - | - |
| ins_cpi_mom | first_release | 14 | historical_mean | 130 | 2016-02-01 | 2026-11-01 | 0.598 | 0.385 | 1.025 | 1.111 | 0.187 | 0.852 |
| ins_cpi_mom | first_release | 14 | seasonal_mean | 130 | 2016-02-01 | 2026-11-01 | 0.693 | 0.453 | 1.188 | 1.287 | 1.259 | 0.210 |
| ins_cpi_mom | first_release | 7 | ar1 | 130 | 2016-02-01 | 2026-11-01 | 0.538 | 0.350 | 0.923 | 1.000 | -0.714 | 0.477 |
| ins_cpi_mom | first_release | 7 | random_walk | 130 | 2016-02-01 | 2026-11-01 | 0.584 | 0.405 | 1.000 | 1.084 | - | - |
| ins_cpi_mom | first_release | 7 | historical_mean | 130 | 2016-02-01 | 2026-11-01 | 0.598 | 0.385 | 1.025 | 1.111 | 0.187 | 0.852 |
| ins_cpi_mom | first_release | 7 | seasonal_mean | 130 | 2016-02-01 | 2026-11-01 | 0.693 | 0.453 | 1.188 | 1.287 | 1.259 | 0.210 |
| ins_cpi_mom | first_release | 2 | ar1 | 130 | 2016-02-01 | 2026-11-01 | 0.538 | 0.350 | 0.923 | 1.000 | -0.714 | 0.477 |
| ins_cpi_mom | first_release | 2 | random_walk | 130 | 2016-02-01 | 2026-11-01 | 0.584 | 0.405 | 1.000 | 1.084 | - | - |
| ins_cpi_mom | first_release | 2 | historical_mean | 130 | 2016-02-01 | 2026-11-01 | 0.598 | 0.385 | 1.025 | 1.111 | 0.187 | 0.852 |
| ins_cpi_mom | first_release | 2 | seasonal_mean | 130 | 2016-02-01 | 2026-11-01 | 0.693 | 0.453 | 1.188 | 1.287 | 1.259 | 0.210 |
| ins_cpi_mom | latest | 30 | ar1 | 129 | 2016-03-01 | 2026-11-01 | 0.576 | 0.378 | 0.910 | 1.000 | -1.121 | 0.264 |
| ins_cpi_mom | latest | 30 | historical_mean | 129 | 2016-03-01 | 2026-11-01 | 0.602 | 0.389 | 0.952 | 1.046 | -0.542 | 0.589 |
| ins_cpi_mom | latest | 30 | random_walk | 129 | 2016-03-01 | 2026-11-01 | 0.633 | 0.424 | 1.000 | 1.098 | - | - |
| ins_cpi_mom | latest | 30 | seasonal_mean | 129 | 2016-03-01 | 2026-11-01 | 0.693 | 0.451 | 1.096 | 1.204 | 0.843 | 0.401 |
| ins_cpi_mom | latest | 14 | ar1 | 130 | 2016-02-01 | 2026-11-01 | 0.538 | 0.350 | 0.923 | 1.000 | -0.714 | 0.477 |
| ins_cpi_mom | latest | 14 | random_walk | 130 | 2016-02-01 | 2026-11-01 | 0.584 | 0.405 | 1.000 | 1.084 | - | - |
| ins_cpi_mom | latest | 14 | historical_mean | 130 | 2016-02-01 | 2026-11-01 | 0.598 | 0.385 | 1.025 | 1.111 | 0.187 | 0.852 |
| ins_cpi_mom | latest | 14 | seasonal_mean | 130 | 2016-02-01 | 2026-11-01 | 0.693 | 0.453 | 1.188 | 1.287 | 1.259 | 0.210 |
| ins_cpi_mom | latest | 7 | ar1 | 130 | 2016-02-01 | 2026-11-01 | 0.538 | 0.350 | 0.923 | 1.000 | -0.714 | 0.477 |
| ins_cpi_mom | latest | 7 | random_walk | 130 | 2016-02-01 | 2026-11-01 | 0.584 | 0.405 | 1.000 | 1.084 | - | - |
| ins_cpi_mom | latest | 7 | historical_mean | 130 | 2016-02-01 | 2026-11-01 | 0.598 | 0.385 | 1.025 | 1.111 | 0.187 | 0.852 |
| ins_cpi_mom | latest | 7 | seasonal_mean | 130 | 2016-02-01 | 2026-11-01 | 0.693 | 0.453 | 1.188 | 1.287 | 1.259 | 0.210 |
| ins_cpi_mom | latest | 2 | ar1 | 130 | 2016-02-01 | 2026-11-01 | 0.538 | 0.350 | 0.923 | 1.000 | -0.714 | 0.477 |
| ins_cpi_mom | latest | 2 | random_walk | 130 | 2016-02-01 | 2026-11-01 | 0.584 | 0.405 | 1.000 | 1.084 | - | - |
| ins_cpi_mom | latest | 2 | historical_mean | 130 | 2016-02-01 | 2026-11-01 | 0.598 | 0.385 | 1.025 | 1.111 | 0.187 | 0.852 |
| ins_cpi_mom | latest | 2 | seasonal_mean | 130 | 2016-02-01 | 2026-11-01 | 0.693 | 0.453 | 1.188 | 1.287 | 1.259 | 0.210 |
| ins_cpi_yoy | first_release | 30 | random_walk | 129 | 2016-03-01 | 2026-11-01 | 0.979 | 0.617 | 1.000 | 0.941 | - | - |
| ins_cpi_yoy | first_release | 30 | ar1 | 129 | 2016-03-01 | 2026-11-01 | 1.040 | 0.668 | 1.062 | 1.000 | 1.889 | 0.061 |
| ins_cpi_yoy | first_release | 30 | historical_mean | 129 | 2016-03-01 | 2026-11-01 | 4.874 | 3.610 | 4.979 | 4.686 | 6.292 | 0.000 |
| ins_cpi_yoy | first_release | 30 | seasonal_mean | 129 | 2016-03-01 | 2026-11-01 | 5.229 | 3.926 | 5.341 | 5.027 | 6.493 | 0.000 |
| ins_cpi_yoy | first_release | 14 | random_walk | 130 | 2016-02-01 | 2026-11-01 | 0.800 | 0.515 | 1.000 | 0.963 | - | - |
| ins_cpi_yoy | first_release | 14 | ar1 | 130 | 2016-02-01 | 2026-11-01 | 0.831 | 0.543 | 1.038 | 1.000 | 1.626 | 0.106 |
| ins_cpi_yoy | first_release | 14 | historical_mean | 130 | 2016-02-01 | 2026-11-01 | 4.843 | 3.580 | 6.050 | 5.828 | 6.315 | 0.000 |
| ins_cpi_yoy | first_release | 14 | seasonal_mean | 130 | 2016-02-01 | 2026-11-01 | 5.216 | 3.920 | 6.516 | 6.277 | 6.550 | 0.000 |
| ins_cpi_yoy | first_release | 7 | random_walk | 130 | 2016-02-01 | 2026-11-01 | 0.800 | 0.515 | 1.000 | 0.963 | - | - |
| ins_cpi_yoy | first_release | 7 | ar1 | 130 | 2016-02-01 | 2026-11-01 | 0.831 | 0.543 | 1.038 | 1.000 | 1.626 | 0.106 |
| ins_cpi_yoy | first_release | 7 | historical_mean | 130 | 2016-02-01 | 2026-11-01 | 4.843 | 3.580 | 6.050 | 5.828 | 6.315 | 0.000 |
| ins_cpi_yoy | first_release | 7 | seasonal_mean | 130 | 2016-02-01 | 2026-11-01 | 5.216 | 3.920 | 6.516 | 6.277 | 6.550 | 0.000 |
| ins_cpi_yoy | first_release | 2 | random_walk | 130 | 2016-02-01 | 2026-11-01 | 0.800 | 0.515 | 1.000 | 0.963 | - | - |
| ins_cpi_yoy | first_release | 2 | ar1 | 130 | 2016-02-01 | 2026-11-01 | 0.831 | 0.543 | 1.038 | 1.000 | 1.626 | 0.106 |
| ins_cpi_yoy | first_release | 2 | historical_mean | 130 | 2016-02-01 | 2026-11-01 | 4.843 | 3.580 | 6.050 | 5.828 | 6.315 | 0.000 |
| ins_cpi_yoy | first_release | 2 | seasonal_mean | 130 | 2016-02-01 | 2026-11-01 | 5.216 | 3.920 | 6.516 | 6.277 | 6.550 | 0.000 |
| ins_cpi_yoy | latest | 30 | random_walk | 129 | 2016-03-01 | 2026-11-01 | 0.979 | 0.617 | 1.000 | 0.941 | - | - |
| ins_cpi_yoy | latest | 30 | ar1 | 129 | 2016-03-01 | 2026-11-01 | 1.040 | 0.668 | 1.062 | 1.000 | 1.889 | 0.061 |
| ins_cpi_yoy | latest | 30 | historical_mean | 129 | 2016-03-01 | 2026-11-01 | 4.874 | 3.610 | 4.979 | 4.686 | 6.292 | 0.000 |
| ins_cpi_yoy | latest | 30 | seasonal_mean | 129 | 2016-03-01 | 2026-11-01 | 5.229 | 3.926 | 5.341 | 5.027 | 6.493 | 0.000 |
| ins_cpi_yoy | latest | 14 | random_walk | 130 | 2016-02-01 | 2026-11-01 | 0.800 | 0.515 | 1.000 | 0.963 | - | - |
| ins_cpi_yoy | latest | 14 | ar1 | 130 | 2016-02-01 | 2026-11-01 | 0.831 | 0.543 | 1.038 | 1.000 | 1.626 | 0.106 |
| ins_cpi_yoy | latest | 14 | historical_mean | 130 | 2016-02-01 | 2026-11-01 | 4.843 | 3.580 | 6.050 | 5.828 | 6.315 | 0.000 |
| ins_cpi_yoy | latest | 14 | seasonal_mean | 130 | 2016-02-01 | 2026-11-01 | 5.216 | 3.920 | 6.516 | 6.277 | 6.550 | 0.000 |
| ins_cpi_yoy | latest | 7 | random_walk | 130 | 2016-02-01 | 2026-11-01 | 0.800 | 0.515 | 1.000 | 0.963 | - | - |
| ins_cpi_yoy | latest | 7 | ar1 | 130 | 2016-02-01 | 2026-11-01 | 0.831 | 0.543 | 1.038 | 1.000 | 1.626 | 0.106 |
| ins_cpi_yoy | latest | 7 | historical_mean | 130 | 2016-02-01 | 2026-11-01 | 4.843 | 3.580 | 6.050 | 5.828 | 6.315 | 0.000 |
| ins_cpi_yoy | latest | 7 | seasonal_mean | 130 | 2016-02-01 | 2026-11-01 | 5.216 | 3.920 | 6.516 | 6.277 | 6.550 | 0.000 |
| ins_cpi_yoy | latest | 2 | random_walk | 130 | 2016-02-01 | 2026-11-01 | 0.800 | 0.515 | 1.000 | 0.963 | - | - |
| ins_cpi_yoy | latest | 2 | ar1 | 130 | 2016-02-01 | 2026-11-01 | 0.831 | 0.543 | 1.038 | 1.000 | 1.626 | 0.106 |
| ins_cpi_yoy | latest | 2 | historical_mean | 130 | 2016-02-01 | 2026-11-01 | 4.843 | 3.580 | 6.050 | 5.828 | 6.315 | 0.000 |
| ins_cpi_yoy | latest | 2 | seasonal_mean | 130 | 2016-02-01 | 2026-11-01 | 5.216 | 3.920 | 6.516 | 6.277 | 6.550 | 0.000 |
| ins_gdp_qoq_sa | first_release | 30 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 2.515 | 1.278 | 0.707 | 0.724 | -0.959 | 0.343 |
| ins_gdp_qoq_sa | first_release | 30 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 2.522 | 1.401 | 0.709 | 0.727 | -0.939 | 0.353 |
| ins_gdp_qoq_sa | first_release | 30 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.471 | 1.630 | 0.976 | 1.000 | -0.341 | 0.735 |
| ins_gdp_qoq_sa | first_release | 30 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.557 | 1.692 | 1.000 | 1.025 | - | - |
| ins_gdp_qoq_sa | first_release | 14 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 2.515 | 1.278 | 0.707 | 0.724 | -0.959 | 0.343 |
| ins_gdp_qoq_sa | first_release | 14 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 2.522 | 1.401 | 0.709 | 0.727 | -0.939 | 0.353 |
| ins_gdp_qoq_sa | first_release | 14 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.471 | 1.630 | 0.976 | 1.000 | -0.341 | 0.735 |
| ins_gdp_qoq_sa | first_release | 14 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.557 | 1.692 | 1.000 | 1.025 | - | - |
| ins_gdp_qoq_sa | first_release | 7 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 2.515 | 1.278 | 0.707 | 0.724 | -0.959 | 0.343 |
| ins_gdp_qoq_sa | first_release | 7 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 2.522 | 1.401 | 0.709 | 0.727 | -0.939 | 0.353 |
| ins_gdp_qoq_sa | first_release | 7 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.471 | 1.630 | 0.976 | 1.000 | -0.341 | 0.735 |
| ins_gdp_qoq_sa | first_release | 7 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.557 | 1.692 | 1.000 | 1.025 | - | - |
| ins_gdp_qoq_sa | first_release | 2 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 2.515 | 1.278 | 0.707 | 0.724 | -0.959 | 0.343 |
| ins_gdp_qoq_sa | first_release | 2 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 2.522 | 1.401 | 0.709 | 0.727 | -0.939 | 0.353 |
| ins_gdp_qoq_sa | first_release | 2 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.471 | 1.630 | 0.976 | 1.000 | -0.341 | 0.735 |
| ins_gdp_qoq_sa | first_release | 2 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.557 | 1.692 | 1.000 | 1.025 | - | - |
| ins_gdp_qoq_sa | latest | 30 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 2.118 | 1.436 | 0.632 | 0.687 | -1.143 | 0.260 |
| ins_gdp_qoq_sa | latest | 30 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 2.137 | 1.381 | 0.638 | 0.693 | -1.144 | 0.259 |
| ins_gdp_qoq_sa | latest | 30 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.084 | 1.704 | 0.920 | 1.000 | -1.043 | 0.303 |
| ins_gdp_qoq_sa | latest | 30 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.351 | 1.962 | 1.000 | 1.087 | - | - |
| ins_gdp_qoq_sa | latest | 14 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 2.118 | 1.436 | 0.632 | 0.687 | -1.143 | 0.260 |
| ins_gdp_qoq_sa | latest | 14 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 2.137 | 1.381 | 0.638 | 0.693 | -1.144 | 0.259 |
| ins_gdp_qoq_sa | latest | 14 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.084 | 1.704 | 0.920 | 1.000 | -1.043 | 0.303 |
| ins_gdp_qoq_sa | latest | 14 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.351 | 1.962 | 1.000 | 1.087 | - | - |
| ins_gdp_qoq_sa | latest | 7 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 2.118 | 1.436 | 0.632 | 0.687 | -1.143 | 0.260 |
| ins_gdp_qoq_sa | latest | 7 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 2.137 | 1.381 | 0.638 | 0.693 | -1.144 | 0.259 |
| ins_gdp_qoq_sa | latest | 7 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.084 | 1.704 | 0.920 | 1.000 | -1.043 | 0.303 |
| ins_gdp_qoq_sa | latest | 7 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.351 | 1.962 | 1.000 | 1.087 | - | - |
| ins_gdp_qoq_sa | latest | 2 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 2.118 | 1.436 | 0.632 | 0.687 | -1.143 | 0.260 |
| ins_gdp_qoq_sa | latest | 2 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 2.137 | 1.381 | 0.638 | 0.693 | -1.144 | 0.259 |
| ins_gdp_qoq_sa | latest | 2 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.084 | 1.704 | 0.920 | 1.000 | -1.043 | 0.303 |
| ins_gdp_qoq_sa | latest | 2 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.351 | 1.962 | 1.000 | 1.087 | - | - |
| ins_gdp_yoy_sa | first_release | 30 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.319 | 1.900 | 0.944 | 1.000 | -1.097 | 0.279 |
| ins_gdp_yoy_sa | first_release | 30 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.517 | 2.035 | 1.000 | 1.059 | - | - |
| ins_gdp_yoy_sa | first_release | 30 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 3.853 | 2.552 | 1.096 | 1.161 | 0.813 | 0.421 |
| ins_gdp_yoy_sa | first_release | 30 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 4.028 | 2.709 | 1.145 | 1.213 | 1.275 | 0.209 |
| ins_gdp_yoy_sa | first_release | 14 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.319 | 1.900 | 0.944 | 1.000 | -1.097 | 0.279 |
| ins_gdp_yoy_sa | first_release | 14 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.517 | 2.035 | 1.000 | 1.059 | - | - |
| ins_gdp_yoy_sa | first_release | 14 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 3.853 | 2.552 | 1.096 | 1.161 | 0.813 | 0.421 |
| ins_gdp_yoy_sa | first_release | 14 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 4.028 | 2.709 | 1.145 | 1.213 | 1.275 | 0.209 |
| ins_gdp_yoy_sa | first_release | 7 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.319 | 1.900 | 0.944 | 1.000 | -1.097 | 0.279 |
| ins_gdp_yoy_sa | first_release | 7 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.517 | 2.035 | 1.000 | 1.059 | - | - |
| ins_gdp_yoy_sa | first_release | 7 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 3.853 | 2.552 | 1.096 | 1.161 | 0.813 | 0.421 |
| ins_gdp_yoy_sa | first_release | 7 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 4.028 | 2.709 | 1.145 | 1.213 | 1.275 | 0.209 |
| ins_gdp_yoy_sa | first_release | 2 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.319 | 1.900 | 0.944 | 1.000 | -1.097 | 0.279 |
| ins_gdp_yoy_sa | first_release | 2 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.517 | 2.035 | 1.000 | 1.059 | - | - |
| ins_gdp_yoy_sa | first_release | 2 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 3.853 | 2.552 | 1.096 | 1.161 | 0.813 | 0.421 |
| ins_gdp_yoy_sa | first_release | 2 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 4.028 | 2.709 | 1.145 | 1.213 | 1.275 | 0.209 |
| ins_gdp_yoy_sa | latest | 30 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.148 | 1.966 | 0.923 | 1.000 | -1.400 | 0.169 |
| ins_gdp_yoy_sa | latest | 30 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.409 | 2.214 | 1.000 | 1.083 | - | - |
| ins_gdp_yoy_sa | latest | 30 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 3.616 | 2.477 | 1.061 | 1.149 | 0.543 | 0.590 |
| ins_gdp_yoy_sa | latest | 30 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 3.774 | 2.590 | 1.107 | 1.199 | 0.983 | 0.331 |
| ins_gdp_yoy_sa | latest | 14 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.148 | 1.966 | 0.923 | 1.000 | -1.400 | 0.169 |
| ins_gdp_yoy_sa | latest | 14 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.409 | 2.214 | 1.000 | 1.083 | - | - |
| ins_gdp_yoy_sa | latest | 14 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 3.616 | 2.477 | 1.061 | 1.149 | 0.543 | 0.590 |
| ins_gdp_yoy_sa | latest | 14 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 3.774 | 2.590 | 1.107 | 1.199 | 0.983 | 0.331 |
| ins_gdp_yoy_sa | latest | 7 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.148 | 1.966 | 0.923 | 1.000 | -1.400 | 0.169 |
| ins_gdp_yoy_sa | latest | 7 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.409 | 2.214 | 1.000 | 1.083 | - | - |
| ins_gdp_yoy_sa | latest | 7 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 3.616 | 2.477 | 1.061 | 1.149 | 0.543 | 0.590 |
| ins_gdp_yoy_sa | latest | 7 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 3.774 | 2.590 | 1.107 | 1.199 | 0.983 | 0.331 |
| ins_gdp_yoy_sa | latest | 2 | ar1 | 43 | 2016-01-01 | 2026-07-01 | 3.148 | 1.966 | 0.923 | 1.000 | -1.400 | 0.169 |
| ins_gdp_yoy_sa | latest | 2 | random_walk | 43 | 2016-01-01 | 2026-07-01 | 3.409 | 2.214 | 1.000 | 1.083 | - | - |
| ins_gdp_yoy_sa | latest | 2 | historical_mean | 43 | 2016-01-01 | 2026-07-01 | 3.616 | 2.477 | 1.061 | 1.149 | 0.543 | 0.590 |
| ins_gdp_yoy_sa | latest | 2 | seasonal_mean | 43 | 2016-01-01 | 2026-07-01 | 3.774 | 2.590 | 1.107 | 1.199 | 0.983 | 0.331 |
