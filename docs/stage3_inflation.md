# Raport Etapa 3 — Modelul de Inflație (Bottom-Up + Calendar Fiscal)

Generat din `data/semnal.duckdb` cu `semnal inflation --save --live`.
Fiecare dintre cele 5 componente (`food`, `fuels`, `energy`, `nonfood_core`, `services`) este modelată separat cu Ridge pe serii `as_of(...)` / *pseudo-real-time* + șocuri ex-ante din `calendar/administrative_measures.csv`, apoi agregată cu ponderile oficiale INS.

## 1. Performanța *out-of-sample* (`2016–2026`, `n=124` luni) față de benchmark-uri

| target_id | horizon_days | model | n_obs | rmse | mae | rw_rmse | ar1_rmse | rel_rmse_vs_rw | rel_rmse_vs_ar1 | dm_p_vs_rw | dm_p_vs_ar1 | cov_80 | cov_90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ins_cpi_mom | 30 | bottom_up_ridge | 124 | 0.494 | 0.301 | 0.643 | 0.585 | 0.769 | 0.845 | 0.009 | 0.000 | 0.790 | 0.895 |
| ins_cpi_mom | 14 | bottom_up_ridge | 124 | 0.457 | 0.276 | 0.592 | 0.549 | 0.771 | 0.832 | 0.073 | 0.000 | 0.782 | 0.887 |
| ins_cpi_mom | 7 | bottom_up_ridge | 124 | 0.449 | 0.277 | 0.592 | 0.549 | 0.758 | 0.818 | 0.063 | 0.000 | 0.798 | 0.887 |
| ins_cpi_mom | 2 | bottom_up_ridge | 124 | 0.449 | 0.277 | 0.592 | 0.549 | 0.758 | 0.818 | 0.063 | 0.000 | 0.798 | 0.887 |
| ins_cpi_yoy | 30 | bottom_up_ridge | 124 | 0.602 | 0.363 | 0.966 | 1.029 | 0.624 | 0.585 | 0.002 | 0.002 | 0.782 | 0.903 |
| ins_cpi_yoy | 14 | bottom_up_ridge | 124 | 0.488 | 0.291 | 0.779 | 0.809 | 0.627 | 0.603 | 0.001 | 0.001 | 0.774 | 0.887 |
| ins_cpi_yoy | 7 | bottom_up_ridge | 124 | 0.480 | 0.293 | 0.779 | 0.809 | 0.617 | 0.593 | 0.001 | 0.001 | 0.798 | 0.879 |
| ins_cpi_yoy | 2 | bottom_up_ridge | 124 | 0.480 | 0.293 | 0.779 | 0.809 | 0.617 | 0.593 | 0.001 | 0.001 | 0.798 | 0.879 |

## 2. Acuratețea pe componente la orizontul `T-7` (`m/m`, pp)

| component | model_rmse | rw_rmse | rel_rmse |
| --- | --- | --- | --- |
| food | 0.487 | 0.613 | 0.794 |
| fuels | 0.762 | 2.361 | 0.323 |
| energy | 4.579 | 6.527 | 0.701 |
| nonfood_core | 0.356 | 0.493 | 0.722 |
| services | 0.378 | 0.535 | 0.707 |

## 3. Ultimele 12 luni (`ins_cpi_yoy`, orizont `T-7`)

| period | forecast | actual | error | lower_80 | upper_80 |
| --- | --- | --- | --- | --- | --- |
| 2025-12-01 | 9.92 | 9.69 | 0.23 | 9.48 | 10.36 |
| 2026-01-01 | 9.50 | 9.62 | -0.12 | 9.07 | 9.94 |
| 2026-02-01 | 9.62 | 9.31 | 0.31 | 9.18 | 10.05 |
| 2026-03-01 | 10.35 | 9.87 | 0.48 | 9.92 | 10.78 |
| 2026-04-01 | 10.49 | 10.71 | -0.22 | 10.05 | 10.93 |
| 2026-05-01 | 11.16 | 10.85 | 0.31 | 10.72 | 11.60 |
| 2026-06-01 | 10.58 | 10.42 | 0.16 | 10.14 | 11.01 |
| 2026-07-01 | 7.88 | 8.16 | -0.28 | 7.44 | 8.31 |
| 2026-08-01 | 6.77 | 6.17 | 0.60 | 6.34 | 7.21 |
| 2026-09-01 | 6.27 | 6.61 | -0.34 | 5.83 | 6.71 |
| 2026-10-01 | 6.78 | 6.94 | -0.16 | 6.34 | 7.22 |
| 2026-11-01 | 6.85 | 6.74 | 0.11 | 6.41 | 7.28 |

## 4. Nowcast live pentru `2026-12-01` (calculat la `2026-12-15`, ultimul comunicat INS `2026-11-01`)

- **IPC anual (`y/y`):** `6.94%` (interval 80%: `[6.43%, 7.46%]`, mișcare 7 zile: `-0.14 pp`)
- **IPC lunar (`m/m`):** `0.41%` (interval 80%: `[-0.02%, 0.84%]`, mișcare 7 zile: `-0.03 pp`)

| component | weight_pct | pred_mom_pct | tax_prior_pp | contrib_mom_pp | prev_contrib_pp | move_7d_pp |
| --- | --- | --- | --- | --- | --- | --- |
| food | 32.490 | 0.776 | 0.000 | 0.252 | 0.260 | -0.008 |
| fuels | 8.380 | -1.676 | 0.000 | -0.140 | -0.127 | -0.014 |
| energy | 6.510 | 0.771 | 0.000 | 0.050 | 0.050 | 0.000 |
| nonfood_core | 31.970 | 0.449 | 0.000 | 0.144 | 0.147 | -0.004 |
| services | 20.650 | 0.517 | 0.000 | 0.107 | 0.116 | -0.010 |
