"""Bottom-up Romanian CPI inflation nowcaster on five basket components + fiscal calendar.

Models each component (`food`, `fuels`, `energy`, `nonfood_core`, `services`) separately
with Ridge regression on vintage-safe (`as_of` / simulated-lag) predictors, combines them
using the latest official INS basket weights, applies ex-ante fiscal tax wedges from
`calendar/administrative_measures.csv`, calibrates 80%/90% empirical intervals, and
decomposes forecast updates by component & driver.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from semnal.backtest.audit import get_vintage_rule, period_end
from semnal.backtest.evaluation import coverage, diebold_mariano, relative_rmse, rmse
from semnal.backtest.suite import release_schedule
from semnal.models.fiscal_calendar import CPI_COMPONENTS, build_monthly_shock_panel
from semnal.storage import VintageStore

CPI_PREDICTOR_IDS: tuple[str, ...] = (
    # CPI targets, components, and annual basket weights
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
    # High-frequency & monthly predictors
    "ec_oil_ro_euro95_ron",
    "ec_oil_ro_diesel_ron",
    "bnr_eur_ron",
    "bnr_usd_ron",
    "fred_brent_usd",
    "fred_ttf_gas_usd",
    "fao_food_price_index",
    "ec_price_exp_retail_ro",
    "ec_price_exp_industry_ro",
    "ec_price_exp_services_ro",
    "ec_price_exp_consumer_ro",
    "ins_net_wage",
)


class VintageCache:
    """In-memory vintage index equivalent to `simulated_as_of(store, sid, date)`.

    Avoids repeating thousands of DuckDB queries during rolling backtests while preserving
    exact point-in-time `vintage_date` filtering for real/proxy series and publication-lag
    gating for snapshot-only series.
    """

    def __init__(self, store: VintageStore, series_ids: tuple[str, ...] = CPI_PREDICTOR_IDS):
        self.meta: dict[str, tuple[str, str]] = {}
        self.frames: dict[str, pd.DataFrame] = {}

        placeholders = ", ".join("?" for _ in series_ids)
        meta_rows = store.con.execute(
            f"SELECT series_id, source, frequency FROM series WHERE series_id IN ({placeholders})",
            list(series_ids),
        ).fetchall()
        for sid, source, freq in meta_rows:
            self.meta[str(sid)] = (str(source), str(freq))

        obs = store.con.execute(
            f"""
            SELECT series_id, period, value, vintage_date
            FROM observations
            WHERE series_id IN ({placeholders})
            ORDER BY series_id, period, vintage_date
            """,
            list(series_ids),
        ).df()

        if not obs.empty:
            obs["period"] = pd.to_datetime(obs["period"])
            obs["vintage_date"] = pd.to_datetime(obs["vintage_date"]).dt.date

        for sid, (source, freq) in self.meta.items():
            sub = obs[obs["series_id"] == sid].copy() if not obs.empty else pd.DataFrame()
            if sub.empty:
                self.frames[sid] = pd.DataFrame(columns=["period", "value", "visible_date"])
                continue
            rule = get_vintage_rule(source, sid)
            if rule.vintage_regime == "snapshot_only":
                sub = sub.drop_duplicates(subset=["period"], keep="last").copy()
                lag = timedelta(days=rule.typical_lag_days)
                sub["visible_date"] = [period_end(ts.date(), freq) + lag for ts in sub["period"]]
            else:
                sub["visible_date"] = sub["vintage_date"]
            self.frames[sid] = sub[["period", "value", "visible_date"]].reset_index(drop=True)

    def as_of(self, series_id: str, as_of_date: date | pd.Timestamp) -> pd.Series:
        """Return observations visible on or before `as_of_date`, latest vintage per period."""
        cutoff = pd.Timestamp(as_of_date).date()
        df = self.frames.get(series_id)
        if df is None or df.empty:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="period"), name=series_id)
        sub = df[df["visible_date"] <= cutoff]
        if sub.empty:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="period"), name=series_id)
        latest = sub.drop_duplicates(subset=["period"], keep="last")
        ser = pd.Series(
            latest["value"].to_numpy(dtype=float),
            index=pd.DatetimeIndex(latest["period"], name="period"),
            name=series_id,
        )
        return ser.sort_index()


def _mechanical_tax_prior(comp: str, wedge_pp: float) -> float:
    """Asymmetric pass-through prior for ex-ante statutory VAT/excise shocks."""
    if abs(wedge_pp) < 1e-9:
        return 0.0
    if comp == "fuels":
        # Fuel prices rely on EC Oil Bulletin pump prices WITH taxes.
        return 0.0
    if comp == "energy":
        return wedge_pp * (0.95 if wedge_pp > 0 else 0.90)
    if comp == "food":
        return wedge_pp * 0.85
    if comp == "services":
        return wedge_pp * (1.05 if wedge_pp > 0 else 0.45)
    return wedge_pp * (1.00 if wedge_pp > 0 else 0.35)


def _derive_component_history(
    cache: VintageCache, as_of_date: date
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Reconstruct vintage-safe 5-component CPI history and latest normalized weights."""
    m_food = cache.as_of("ins_cpi_food_mom", as_of_date)
    w_food = cache.as_of("ins_cpi_food_weight", as_of_date)
    m_nf = cache.as_of("ins_cpi_nonfood_mom", as_of_date)
    w_nf = cache.as_of("ins_cpi_nonfood_weight", as_of_date)
    m_serv = cache.as_of("ins_cpi_services_mom", as_of_date)
    w_serv = cache.as_of("ins_cpi_services_weight", as_of_date)
    m_fuels = cache.as_of("ins_cpi_fuels_mom", as_of_date)
    w_fuels = cache.as_of("ins_cpi_fuels_weight", as_of_date)
    m_eng = cache.as_of("ins_cpi_energy_mom", as_of_date)
    w_eng = cache.as_of("ins_cpi_energy_weight", as_of_date)

    w_core = (w_nf - w_fuels - w_eng).clip(lower=1.0)
    m_core = (w_nf * m_nf - w_fuels * m_fuels - w_eng * m_eng) / w_core

    comp_df = pd.concat(
        [
            m_food.rename("food"),
            m_fuels.rename("fuels"),
            m_eng.rename("energy"),
            m_core.rename("nonfood_core"),
            m_serv.rename("services"),
            cache.as_of("ins_cpi_mom", as_of_date).rename("headline_mom"),
            cache.as_of("ins_cpi_yoy", as_of_date).rename("headline_yoy"),
        ],
        axis=1,
        sort=True,
    )

    latest_weights = {
        "food": float(w_food.iloc[-1]),
        "fuels": float(w_fuels.iloc[-1]),
        "energy": float(w_eng.iloc[-1]),
        "nonfood_core": float(w_core.iloc[-1]),
        "services": float(w_serv.iloc[-1]),
    }
    total_w = sum(latest_weights.values())
    norm_weights = {k: (v / total_w) * 100.0 for k, v in latest_weights.items()}
    return comp_df, norm_weights


def _monthly_level_or_mtd_mom(
    series: pd.Series, target_month: pd.Timestamp, *, min_obs_current: int = 1
) -> pd.Series:
    """Compute monthly % change series; for `target_month`, uses available MTD observations."""
    if series.empty:
        return pd.Series(dtype=float)
    m_means = series.resample("MS").mean()
    hist_means = m_means[m_means.index < target_month]
    cur_obs = series[
        (series.index >= target_month)
        & (series.index < target_month + pd.DateOffset(months=1))
    ]
    if len(cur_obs) >= min_obs_current:
        comb = pd.concat([hist_means, pd.Series([float(cur_obs.mean())], index=[target_month])])
    else:
        before = series[series.index < target_month]
        if before.empty:
            comb = hist_means
        else:
            comb = pd.concat(
                [hist_means, pd.Series([float(before.iloc[-1])], index=[target_month])]
            )
    return comb.pct_change() * 100.0


def _build_predictor_panel(
    cache: VintageCache,
    as_of_date: date,
    target_month: pd.Timestamp,
) -> pd.DataFrame:
    """Assemble monthly predictor matrix using only data visible on `as_of_date`."""
    gas95 = cache.as_of("ec_oil_ro_euro95_ron", as_of_date)
    diesel = cache.as_of("ec_oil_ro_diesel_ron", as_of_date)
    eur = cache.as_of("bnr_eur_ron", as_of_date)
    usd = cache.as_of("bnr_usd_ron", as_of_date)
    brent = cache.as_of("fred_brent_usd", as_of_date)
    ttf = cache.as_of("fred_ttf_gas_usd", as_of_date)
    fao = cache.as_of("fao_food_price_index", as_of_date)
    pe_ret = cache.as_of("ec_price_exp_retail_ro", as_of_date)
    pe_ind = cache.as_of("ec_price_exp_industry_ro", as_of_date)
    pe_srv = cache.as_of("ec_price_exp_services_ro", as_of_date)
    pe_con = cache.as_of("ec_price_exp_consumer_ro", as_of_date)
    wage = cache.as_of("ins_net_wage", as_of_date)

    fuel_pump_mom = 0.5 * _monthly_level_or_mtd_mom(
        gas95, target_month
    ) + 0.5 * _monthly_level_or_mtd_mom(diesel, target_month)
    eur_mom = _monthly_level_or_mtd_mom(eur, target_month)
    brent_mom = _monthly_level_or_mtd_mom(brent, target_month)
    usd_m = _monthly_level_or_mtd_mom(usd, target_month)
    brent_ron_mom = brent_mom + usd_m

    fao_mom = (fao.pct_change() * 100.0) if not fao.empty else pd.Series(dtype=float)
    ttf_mom = (ttf.pct_change() * 100.0) if not ttf.empty else pd.Series(dtype=float)
    wage_yoy = (wage.pct_change(12) * 100.0) if not wage.empty else pd.Series(dtype=float)

    idx = pd.date_range("2015-01-01", target_month, freq="MS")
    panel = pd.DataFrame(index=idx)
    panel["ec_oil_mom"] = fuel_pump_mom.reindex(idx)
    panel["ec_oil_mom_lag1"] = panel["ec_oil_mom"].shift(1)
    panel["brent_ron_mom"] = brent_ron_mom.reindex(idx)
    panel["brent_ron_mom_lag1"] = panel["brent_ron_mom"].shift(1)
    panel["eur_mom"] = eur_mom.reindex(idx)
    panel["eur_mom_lag1"] = panel["eur_mom"].shift(1)

    panel["fao_mom_lag1"] = fao_mom.reindex(idx).shift(1)
    panel["fao_mom_lag2"] = fao_mom.reindex(idx).shift(2)
    panel["ttf_mom_lag2"] = ttf_mom.reindex(idx).shift(2)
    panel["wage_yoy_lag2"] = wage_yoy.reindex(idx).shift(2).ffill(limit=2)

    for col_name, ser in (
        ("pe_ret", pe_ret),
        ("pe_ind", pe_ind),
        ("pe_srv", pe_srv),
        ("pe_con", pe_con),
    ):
        s_re = ser.reindex(idx)
        panel[col_name] = s_re.ffill(limit=1)
        panel[f"{col_name}_lag1"] = s_re.shift(1).ffill(limit=1)

    months = idx.month.to_numpy(dtype=float)
    panel["sin1"] = np.sin(2 * np.pi * months / 12.0)
    panel["cos1"] = np.cos(2 * np.pi * months / 12.0)
    panel["sin2"] = np.sin(4 * np.pi * months / 12.0)
    panel["cos2"] = np.cos(4 * np.pi * months / 12.0)
    panel["is_jan"] = (idx.month == 1).astype(float)
    return panel


@dataclass(frozen=True)
class ComponentSpec:
    features: tuple[str, ...]
    alpha: float
    downweight_admin: bool = False


COMPONENT_SPECS: dict[str, ComponentSpec] = {
    "fuels": ComponentSpec(
        features=("ec_oil_mom", "ec_oil_mom_lag1", "brent_ron_mom", "brent_ron_mom_lag1"),
        alpha=0.5,
    ),
    "food": ComponentSpec(
        features=(
            "lag1_clean",
            "lag2_clean",
            "pe_ret",
            "fao_mom_lag1",
            "fao_mom_lag2",
            "eur_mom",
            "ec_oil_mom",
            "sin1",
            "cos1",
            "sin2",
            "cos2",
        ),
        alpha=6.0,
        downweight_admin=True,
    ),
    "nonfood_core": ComponentSpec(
        features=(
            "lag1_clean",
            "ma3_clean",
            "pe_ret",
            "pe_ind",
            "eur_mom",
            "eur_mom_lag1",
            "ec_oil_mom",
            "sin1",
            "cos1",
        ),
        alpha=8.0,
        downweight_admin=True,
    ),
    "services": ComponentSpec(
        features=(
            "lag1_clean",
            "ma3_clean",
            "pe_srv",
            "eur_mom",
            "eur_mom_lag1",
            "wage_yoy_lag2",
            "is_jan",
            "sin1",
            "cos1",
        ),
        alpha=10.0,
        downweight_admin=True,
    ),
    "energy": ComponentSpec(
        features=(
            "lag1_clean",
            "ma3_clean",
            "ttf_mom_lag2",
            "brent_ron_mom_lag1",
            "eur_mom_lag1",
            "pe_con",
            "sin1",
            "cos1",
        ),
        alpha=15.0,
        downweight_admin=True,
    ),
}


@dataclass(frozen=True)
class InflationForecast:
    period: date
    origin: date
    cpi_mom: float
    cpi_yoy: float
    components_mom: dict[str, float]
    weights: dict[str, float]
    contributions_mom: dict[str, float]
    prior_pp: dict[str, float]
    feature_attributions: dict[str, dict[str, float]]
    last_cpi_period: date


def _fit_and_predict_component(
    comp: str,
    y_series: pd.Series,
    pred_panel: pd.DataFrame,
    shock_panel: pd.DataFrame,
    month_to_predict: pd.Timestamp,
) -> tuple[float, float, dict[str, float]]:
    """Fit Ridge on clean historical component MoM and predict `month_to_predict`."""
    spec = COMPONENT_SPECS[comp]
    priors = shock_panel[f"{comp}_tax_wedge_pp"].map(
        lambda w: _mechanical_tax_prior(comp, float(w))
    )
    admin = shock_panel[f"{comp}_admin_regime"].reindex(pred_panel.index).fillna(0.0)

    y_clean = y_series - priors.reindex(y_series.index).fillna(0.0)
    lag_source = y_clean.copy()
    if comp in ("energy", "food"):
        admin_obs = admin.reindex(lag_source.index).fillna(0.0) > 0.5
        lag_source[admin_obs] = 0.0
    if comp == "energy":
        lag_source[lag_source.abs() > 4.0] = 0.0

    df = pred_panel.copy()
    df["lag1_clean"] = lag_source.reindex(df.index).shift(1)
    df["lag2_clean"] = lag_source.reindex(df.index).shift(2)
    df["ma3_clean"] = lag_source.reindex(df.index).shift(1).rolling(3, min_periods=1).mean()
    df["y_clean"] = y_clean.reindex(df.index)

    feat_cols = list(spec.features)
    train_df = df.loc[df.index < month_to_predict, feat_cols + ["y_clean"]].dropna()
    target_row = df.loc[[month_to_predict], feat_cols].copy()

    medians = train_df[feat_cols].median()
    target_row = target_row.fillna(medians)

    X_train = train_df[feat_cols].to_numpy(dtype=float)
    y_train = train_df["y_clean"].to_numpy(dtype=float)

    weights = np.ones(len(train_df), dtype=float)
    if spec.downweight_admin:
        is_adm = admin.reindex(train_df.index).fillna(0.0).to_numpy() > 0.5
        weights[is_adm] = 0.05
    if comp == "energy":
        weights[np.abs(y_train) > 4.0] = 0.05

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_train)
    reg = Ridge(alpha=spec.alpha)
    reg.fit(X_sc, y_train, sample_weight=weights)

    x_pred_sc = scaler.transform(target_row.to_numpy(dtype=float))
    clean_pred = float(reg.predict(x_pred_sc)[0])
    prior_val = float(priors.get(month_to_predict, 0.0))

    contribs = {
        fname: float(reg.coef_[i] * x_pred_sc[0, i]) for i, fname in enumerate(feat_cols)
    }
    contribs["tax_prior_pp"] = prior_val
    return clean_pred + prior_val, prior_val, contribs


def nowcast_cpi_at_origin(
    cache: VintageCache,
    target_period: date,
    origin: date,
    shock_panel: pd.DataFrame | None = None,
) -> InflationForecast:
    """Produce a vintage-safe bottom-up CPI forecast for `target_period` as of `origin`."""
    target_ts = pd.Timestamp(target_period)
    if shock_panel is None:
        shock_panel = build_monthly_shock_panel("2015-01-01", "2027-12-01", as_of_date=origin)

    comp_df, norm_weights = _derive_component_history(cache, origin)
    published_mask = comp_df["headline_mom"].notna() & (comp_df.index < target_ts)
    last_cpi_ts = comp_df.index[published_mask].max()

    solve_months = list(
        pd.date_range(last_cpi_ts + pd.DateOffset(months=1), target_ts, freq="MS")
    )
    if not solve_months:
        solve_months = [target_ts]

    working_comp = comp_df[list(CPI_COMPONENTS)].copy()
    headline_mom_hist = comp_df["headline_mom"].dropna().copy()
    last_details: tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]]] = (
        {},
        {},
        {},
    )

    for solve_ts in solve_months:
        pred_panel = _build_predictor_panel(cache, origin, solve_ts)
        preds_m: dict[str, float] = {}
        priors_m: dict[str, float] = {}
        attrs_m: dict[str, dict[str, float]] = {}
        for comp in CPI_COMPONENTS:
            yhat, prior_val, attrs = _fit_and_predict_component(
                comp,
                working_comp[comp].dropna(),
                pred_panel,
                shock_panel,
                solve_ts,
            )
            preds_m[comp] = yhat
            priors_m[comp] = prior_val
            attrs_m[comp] = attrs
            working_comp.loc[solve_ts, comp] = yhat
        working_comp = working_comp.sort_index()
        if solve_ts < target_ts:
            headline_mom_hist.loc[solve_ts] = sum(
                preds_m[c] * norm_weights[c] / 100.0 for c in CPI_COMPONENTS
            )
        last_details = (preds_m, priors_m, attrs_m)

    comp_preds, prior_preds, feat_attrs = last_details
    contribs = {c: comp_preds[c] * norm_weights[c] / 100.0 for c in CPI_COMPONENTS}
    cpi_mom_hat = float(sum(contribs.values()))
    headline_mom_hist = headline_mom_hist.sort_index()

    headline_yoy_hist = comp_df["headline_yoy"].dropna()
    last_yoy_ts = headline_yoy_hist.index[headline_yoy_hist.index < target_ts].max()
    yoy_level = float(headline_yoy_hist.loc[last_yoy_ts])

    cur_ts = last_yoy_ts + pd.DateOffset(months=1)
    factor = 1.0 + yoy_level / 100.0
    while cur_ts <= target_ts:
        m_cur = cpi_mom_hat if cur_ts == target_ts else float(headline_mom_hist.loc[cur_ts])
        m_year_ago_ts = cur_ts - pd.DateOffset(months=12)
        m_old = (
            float(headline_mom_hist.loc[m_year_ago_ts])
            if m_year_ago_ts in headline_mom_hist.index
            else 0.0
        )
        factor *= (1.0 + m_cur / 100.0) / (1.0 + m_old / 100.0)
        cur_ts += pd.DateOffset(months=1)

    cpi_yoy_hat = float((factor - 1.0) * 100.0)
    return InflationForecast(
        period=target_ts.date(),
        origin=origin,
        cpi_mom=cpi_mom_hat,
        cpi_yoy=cpi_yoy_hat,
        components_mom=comp_preds,
        weights=norm_weights,
        contributions_mom=contribs,
        prior_pp=prior_preds,
        feature_attributions=feat_attrs,
        last_cpi_period=last_cpi_ts.date(),
    )


def _conformal_radius(abs_errs: np.ndarray, q: float, fallback: float) -> float:
    if len(abs_errs) < 12:
        return fallback
    n = len(abs_errs)
    adj_q = min(1.0, q * (1.0 + 1.0 / n))
    return float(np.quantile(abs_errs, adj_q))


def add_empirical_intervals(predictions: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly out-of-sample expanding 80% & 90% empirical error intervals."""
    if predictions.empty:
        return predictions
    df = predictions.sort_values(["target_id", "horizon_days", "period"]).reset_index(drop=True)
    lo80 = np.full(len(df), np.nan)
    hi80 = np.full(len(df), np.nan)
    lo90 = np.full(len(df), np.nan)
    hi90 = np.full(len(df), np.nan)

    for (tid, _), grp in df.groupby(["target_id", "horizon_days"], sort=False):
        fallback80 = 0.65 if tid == "ins_cpi_mom" else 0.85
        fallback90 = 0.90 if tid == "ins_cpi_mom" else 1.25
        past_abs: list[float] = []
        for idx_pos, row in grp.iterrows():
            r80 = _conformal_radius(np.asarray(past_abs, dtype=float), 0.80, fallback80)
            r90 = _conformal_radius(np.asarray(past_abs, dtype=float), 0.90, fallback90)
            fcst = float(row["forecast"])
            lo80[idx_pos] = fcst - r80
            hi80[idx_pos] = fcst + r80
            lo90[idx_pos] = fcst - r90
            hi90[idx_pos] = fcst + r90
            past_abs.append(abs(float(row["error"])))

    df["lower_80"] = lo80
    df["upper_80"] = hi80
    df["lower_90"] = lo90
    df["upper_90"] = hi90
    return df


def run_inflation_backtest(
    store: VintageStore,
    horizons: tuple[int, ...] = (30, 14, 7, 2),
    min_train_obs: int = 18,
) -> pd.DataFrame:
    """Run rolling-origin bottom-up CPI backtest across 2016-2026 at T-30/14/7/2."""
    cache = VintageCache(store)
    sched = release_schedule(store, "ins_cpi_yoy")
    yoy_latest = store.latest("ins_cpi_yoy")
    mom_latest = store.latest("ins_cpi_mom")

    rows: list[dict[str, object]] = []
    for rec in sched.to_dict("records"):
        target_p: date = rec["period"]
        rel_date: date = rec["release_date"]
        yoy_actual = float(yoy_latest.loc[pd.Timestamp(target_p)])
        mom_actual = float(mom_latest.loc[pd.Timestamp(target_p)])

        for h_days in horizons:
            origin = rel_date - timedelta(days=h_days)
            cpi_hist = cache.as_of("ins_cpi_mom", origin)
            cpi_hist = cpi_hist[cpi_hist.index < pd.Timestamp(target_p)]
            if len(cpi_hist) < min_train_obs:
                continue

            shock_panel = build_monthly_shock_panel("2015-01-01", "2027-12-01", as_of_date=origin)
            fcst = nowcast_cpi_at_origin(cache, target_p, origin, shock_panel=shock_panel)
            for tid, fval, aval in (
                ("ins_cpi_mom", fcst.cpi_mom, mom_actual),
                ("ins_cpi_yoy", fcst.cpi_yoy, yoy_actual),
            ):
                rows.append(
                    {
                        "target_id": tid,
                        "eval_target": "first_release",
                        "horizon_days": h_days,
                        "model": "bottom_up_ridge",
                        "origin": origin,
                        "release_date": rel_date,
                        "period": target_p,
                        "forecast": fval,
                        "actual": aval,
                        "error": fval - aval,
                        "food_mom": fcst.components_mom["food"],
                        "fuels_mom": fcst.components_mom["fuels"],
                        "energy_mom": fcst.components_mom["energy"],
                        "nonfood_core_mom": fcst.components_mom["nonfood_core"],
                        "services_mom": fcst.components_mom["services"],
                    }
                )

    raw = pd.DataFrame(rows).reset_index(drop=True)
    return add_empirical_intervals(raw)


def summarize_inflation_vs_benchmarks(
    inf_preds: pd.DataFrame, bench_preds: pd.DataFrame
) -> pd.DataFrame:
    """Compare bottom-up CPI accuracy & coverage against Stage 2 benchmarks."""
    rows: list[dict[str, object]] = []
    for (tid, h_days), m_sub in inf_preds.groupby(["target_id", "horizon_days"], sort=True):
        b_sub = bench_preds[
            (bench_preds["target_id"] == tid)
            & (bench_preds["eval_target"] == "first_release")
            & (bench_preds["horizon_days"] == h_days)
        ]
        common = sorted(set(m_sub["period"]).intersection(b_sub["period"]))
        m_al = m_sub[m_sub["period"].isin(common)].sort_values("period")
        e_m = m_al["error"].to_numpy(dtype=float)

        b_rw = b_sub[
            (b_sub["model"] == "random_walk") & (b_sub["period"].isin(common))
        ].sort_values("period")
        b_ar = b_sub[(b_sub["model"] == "ar1") & (b_sub["period"].isin(common))].sort_values(
            "period"
        )
        e_rw = b_rw["error"].to_numpy(dtype=float)
        e_ar = b_ar["error"].to_numpy(dtype=float)

        dm_rw_s, dm_rw_p = np.nan, np.nan
        dm_ar_s, dm_ar_p = np.nan, np.nan
        with contextlib.suppress(ValueError):
            dm_rw_s, dm_rw_p = diebold_mariano(e_m, e_rw, h=1)
            dm_ar_s, dm_ar_p = diebold_mariano(e_m, e_ar, h=1)

        cov80 = coverage(
            m_al["actual"].to_numpy(),
            m_al["lower_80"].to_numpy(),
            m_al["upper_80"].to_numpy(),
        )
        cov90 = coverage(
            m_al["actual"].to_numpy(),
            m_al["lower_90"].to_numpy(),
            m_al["upper_90"].to_numpy(),
        )
        rows.append(
            {
                "target_id": tid,
                "horizon_days": int(h_days),
                "model": "bottom_up_ridge",
                "n_obs": len(common),
                "rmse": rmse(e_m),
                "mae": float(np.nanmean(np.abs(e_m))),
                "rw_rmse": rmse(e_rw),
                "ar1_rmse": rmse(e_ar),
                "rel_rmse_vs_rw": relative_rmse(e_m, e_rw),
                "rel_rmse_vs_ar1": relative_rmse(e_m, e_ar),
                "dm_p_vs_rw": dm_rw_p,
                "dm_p_vs_ar1": dm_ar_p,
                "cov_80": cov80,
                "cov_90": cov90,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["target_id", "horizon_days"], ascending=[True, False])
        .reset_index(drop=True)
    )


def summarize_inflation_subperiods(
    inf_preds: pd.DataFrame, bench_preds: pd.DataFrame, *, horizon_days: int = 7
) -> pd.DataFrame:
    """Compare CPI accuracy across normal months vs fiscal/energy shock months."""
    shock_panel = build_monthly_shock_panel("2015-01-01", "2027-12-01")
    adm_cols = [c for c in shock_panel.columns if c.endswith("_admin_regime")]
    wedge_cols = [c for c in shock_panel.columns if c.endswith("_tax_wedge_pp")]
    is_cal_shock = (shock_panel[adm_cols].max(axis=1) > 0.5) | (
        shock_panel[wedge_cols].abs().sum(axis=1) >= 1.0
    )
    shock_months = set(shock_panel.index[is_cal_shock])

    rows: list[dict[str, object]] = []
    for tid in ("ins_cpi_yoy", "ins_cpi_mom"):
        m_sub = inf_preds[
            (inf_preds["target_id"] == tid) & (inf_preds["horizon_days"] == horizon_days)
        ].copy()
        b_sub = bench_preds[
            (bench_preds["target_id"] == tid)
            & (bench_preds["eval_target"] == "first_release")
            & (bench_preds["horizon_days"] == horizon_days)
            & (bench_preds["model"] == "random_walk")
        ]
        merged = m_sub.merge(
            b_sub[["period", "error"]].rename(columns={"error": "rw_error"}),
            on="period",
            how="inner",
        )
        if merged.empty:
            continue
        p_ts = pd.to_datetime(merged["period"])
        is_shock = p_ts.isin(shock_months) | (p_ts.dt.year == 2022)
        masks = [
            ("all", "Toată perioada (2016–2026)", pd.Series(True, index=merged.index)),
            ("normal", "Luni normale (fără șocuri fiscale)", ~is_shock),
            ("shocks", "Luni cu șocuri fiscale / energie", is_shock),
        ]
        for code, label, mask in masks:
            part = merged[mask]
            if part.empty:
                continue
            em = part["error"].to_numpy(dtype=float)
            erw = part["rw_error"].to_numpy(dtype=float)
            rows.append(
                {
                    "target_id": tid,
                    "subperiod": code,
                    "label": label,
                    "n_obs": len(part),
                    "rmse": rmse(em),
                    "mae": float(np.nanmean(np.abs(em))),
                    "rw_rmse": rmse(erw),
                    "rel_rmse_vs_rw": relative_rmse(em, erw),
                }
            )
    return pd.DataFrame(rows)


def explain_nowcast_move(
    store: VintageStore,
    target_period: date | None = None,
    as_of_date: date | None = None,
    lookback_days: int = 7,
    backtest_preds: pd.DataFrame | None = None,
) -> tuple[InflationForecast, InflationForecast, pd.DataFrame, dict[str, tuple[float, float]]]:
    """Produce live CPI nowcast, reconcile 7-day MoM & YoY moves cleanly, and calibrate bands."""
    origin = as_of_date or date.today()
    prev_origin = origin - timedelta(days=lookback_days)
    cache = VintageCache(store)
    shock_curr = build_monthly_shock_panel("2015-01-01", "2027-12-01", as_of_date=origin)
    shock_prev = build_monthly_shock_panel("2015-01-01", "2027-12-01", as_of_date=prev_origin)

    cpi_hist = cache.as_of("ins_cpi_mom", origin)
    if target_period is None:
        last_rel = cpi_hist.index.max()
        target_period = (last_rel + pd.DateOffset(months=1)).date()

    curr = nowcast_cpi_at_origin(cache, target_period, origin, shock_panel=shock_curr)
    prev = nowcast_cpi_at_origin(cache, target_period, prev_origin, shock_panel=shock_prev)

    # Reconcile total 7-day YoY move = target-month MoM revision scaled to YoY + prior INS surprise
    yoy_scale = (1.0 + curr.cpi_yoy / 100.0) / max(1e-6, 1.0 + curr.cpi_mom / 100.0)
    mom_move_tot = curr.cpi_mom - prev.cpi_mom
    yoy_from_target_mom = yoy_scale * mom_move_tot
    prev_ins_surprise_yoy = (curr.cpi_yoy - prev.cpi_yoy) - yoy_from_target_mom

    comp_rows = []
    for comp in CPI_COMPONENTS:
        c_curr = curr.contributions_mom[comp]
        c_prev = prev.contributions_mom[comp]
        m_diff = c_curr - c_prev
        comp_rows.append(
            {
                "component": comp,
                "weight_pct": curr.weights[comp],
                "pred_mom_pct": curr.components_mom[comp],
                "tax_prior_pp": curr.prior_pp[comp],
                "contrib_mom_pp": c_curr,
                "prev_contrib_pp": c_prev,
                "move_7d_pp": m_diff,
                "move_7d_yoy_pp": yoy_scale * m_diff,
                "prev_ins_surprise_yoy_pp": prev_ins_surprise_yoy,
            }
        )
    comp_table = pd.DataFrame(comp_rows)

    # Calibrate 80% interval from nearest backtest horizon (~30d, 14d, 7d, 2d).
    intervals: dict[str, tuple[float, float]] = {}
    est_rel = period_end(target_period, "M") + timedelta(days=12)
    days_left = max(0, (est_rel - origin).days)
    nearest_h = min((30, 14, 7, 2), key=lambda h: abs(h - days_left))

    if backtest_preds is not None and not backtest_preds.empty:
        for tid, val in (("ins_cpi_mom", curr.cpi_mom), ("ins_cpi_yoy", curr.cpi_yoy)):
            sub = backtest_preds[
                (backtest_preds["target_id"] == tid) & (backtest_preds["horizon_days"] == nearest_h)
            ]
            rad = _conformal_radius(sub["error"].abs().to_numpy(dtype=float), 0.80, 0.70)
            intervals[tid] = (val - rad, val + rad)
    else:
        intervals["ins_cpi_mom"] = (curr.cpi_mom - 0.65, curr.cpi_mom + 0.65)
        intervals["ins_cpi_yoy"] = (curr.cpi_yoy - 0.80, curr.cpi_yoy + 0.80)

    return curr, prev, comp_table, intervals
