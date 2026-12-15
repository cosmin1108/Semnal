"""Quarterly Romanian GDP nowcasting: Bridge equations, MIDAS, DFM/Kalman, and Ensemble.

All models consume strictly `VintageCache.as_of(...)` data (equivalent to `simulated_as_of`),
evaluate against both INS `first_release` ('semnal') and `latest` (revised) truth across
T-30, T-14, T-7, and T-2 days before INS flash release, and provide Kalman news decomposition.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from semnal.backtest.audit import period_end
from semnal.backtest.evaluation import coverage, diebold_mariano, relative_rmse, rmse
from semnal.backtest.suite import release_schedule
from semnal.models.inflation import VintageCache, _conformal_radius
from semnal.storage import VintageStore

GDP_MONTHLY_LEVELS: tuple[str, ...] = (
    "ins_industrial_production",
    "ins_retail_trade",
    "ins_retail_nonfood",
    "ins_construction",
    "ins_exports_sa",
    "ins_imports_sa",
    "ro_motor_trade_sa",
)
GDP_PRESS_MOM_MAP: dict[str, str] = {
    "ins_retail_trade": "ins_retail_mom_sa",
    "ins_industrial_production": "ins_ip_mom_sa",
}
GDP_MONTHLY_DIFFS: tuple[str, ...] = (
    "ins_unemployment_rate",
    "ec_esi_ro",
    "ec_industry_confidence_ro",
    "ec_services_confidence_ro",
    "ec_retail_confidence_ro",
    "ec_construction_confidence_ro",
    "ec_consumer_confidence_ro",
    "ec_orders_industry_ro",
    "ec_esi_ea",
    "ec_esi_de",
)
GDP_QUARTERLY_IDS: tuple[str, ...] = ("ins_gdp_qoq_sa", "ins_gdp_yoy_sa", "eurostat_gdp_ea_qoq_sa")
GDP_DAILY_IDS: tuple[str, ...] = ("bnr_eur_ron",)
GDP_PREDICTOR_IDS: tuple[str, ...] = (
    GDP_QUARTERLY_IDS
    + GDP_MONTHLY_LEVELS
    + tuple(GDP_PRESS_MOM_MAP.values())
    + GDP_MONTHLY_DIFFS
    + GDP_DAILY_IDS
)
GDP_MODELS: tuple[str, ...] = ("bridge", "midas", "dfm", "gdp_equal", "gdp_ensemble")


def _monthly_sa_series(cache: VintageCache, origin: date, sid: str) -> pd.Series:
    """Return SA level index, splicing real `ins_press` MoM vintages when available."""
    lvl = cache.as_of(sid, origin)
    mom_sid = GDP_PRESS_MOM_MAP.get(sid)
    if not mom_sid:
        return lvl
    mom = cache.as_of(mom_sid, origin)
    if len(mom) < 6:
        return lvl
    lvl_mom = (lvl.pct_change() * 100.0).dropna() if not lvl.empty else pd.Series(dtype=float)
    pre = lvl_mom[lvl_mom.index < mom.index.min()]
    comb_mom = pd.concat([pre, mom]).sort_index()
    comb_mom = comb_mom[~comb_mom.index.duplicated(keep="last")]
    idx_lvl = (1.0 + comb_mom / 100.0).cumprod() * 100.0
    if not comb_mom.empty:
        anchor = comb_mom.index.min() - pd.DateOffset(months=1)
        idx_lvl = pd.concat([pd.Series([100.0], index=[anchor]), idx_lvl]).sort_index()
    return idx_lvl


@dataclass(frozen=True)
class GdpForecast:
    period: date
    origin: date
    qoq_sa: float
    yoy_sa: float
    model_preds_qoq: dict[str, float]
    model_preds_yoy: dict[str, float]
    ensemble_weights: dict[str, float]
    last_gdp_period: date


def _quarter_months(q_start: pd.Timestamp) -> list[pd.Timestamp]:
    return [q_start + pd.DateOffset(months=i) for i in range(3)]


def _ar1_fill_month(ser: pd.Series, target_m: pd.Timestamp) -> pd.Series:
    """Fill missing monthly observations up to `target_m` using damped AR(1) on diffs."""
    s = ser.sort_index().copy()
    last_ts = s.index.max()
    if last_ts >= target_m:
        return s
    diffs = s.diff().dropna()
    phi = float(diffs.autocorr(lag=1)) if len(diffs) >= 6 else 0.0
    if not np.isfinite(phi):
        phi = 0.0
    phi = float(np.clip(phi, -0.5, 0.7))
    mean_d = float(diffs.tail(24).mean()) if len(diffs) else 0.0
    prev_d = float(diffs.iloc[-1]) if len(diffs) else 0.0
    cur_val = float(s.iloc[-1])
    cur_ts = last_ts + pd.DateOffset(months=1)
    while cur_ts <= target_m:
        next_d = mean_d + phi * (prev_d - mean_d)
        cur_val += next_d
        s.loc[cur_ts] = cur_val
        prev_d = next_d
        cur_ts += pd.DateOffset(months=1)
    return s.sort_index()


def _chain_yoy_sa(
    qoq_hist: pd.Series, target_q: pd.Timestamp, qoq_pred: float
) -> float:
    """Exact quarterly identity: (1+yoy) = prod_{k=0..3} (1+qoq_{Q-k})."""
    q_s = qoq_hist[qoq_hist.index < target_q].sort_index().copy()
    # Fill any gap between last published GDP quarter and target_q with persistence if needed
    last_q = q_s.index.max()
    cur = last_q + pd.DateOffset(months=3)
    while cur < target_q:
        q_s.loc[cur] = float(q_s.tail(4).mean())
        cur += pd.DateOffset(months=3)
    q_s.loc[target_q] = qoq_pred
    last4 = [q_s.loc[target_q - pd.DateOffset(months=3 * k)] for k in range(4)]
    factor = 1.0
    for val in last4:
        factor *= 1.0 + float(val) / 100.0
    return float((factor - 1.0) * 100.0)


def _bridge_feature_table(
    cache: VintageCache,
    origin: date,
    target_q: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.Series]:
    """Quarterly bridge matrix up to `target_q` with AR(1)-filled incomplete quarters."""
    q_idx = pd.date_range("2010-01-01", target_q, freq="QS")
    last_m_needed = target_q + pd.DateOffset(months=2)

    bridge_levels = (
        "ins_retail_trade",
        "ins_industrial_production",
        "ins_exports_sa",
    )
    bridge_diffs = ("ec_esi_ro",)

    feats = pd.DataFrame(index=q_idx)
    for sid in bridge_levels:
        ser = _monthly_sa_series(cache, origin, sid)
        if ser.empty:
            continue
        filled = _ar1_fill_month(ser, last_m_needed)
        q_lvl = filled.resample("QS").mean()
        feats[f"{sid}_qoq"] = (q_lvl.pct_change() * 100.0).reindex(q_idx)

    for sid in bridge_diffs:
        ser = cache.as_of(sid, origin)
        if ser.empty:
            continue
        filled = _ar1_fill_month(ser, last_m_needed)
        q_lvl = filled.resample("QS").mean()
        feats[f"{sid}_qdiff"] = q_lvl.diff().reindex(q_idx)

    ea_gdp = cache.as_of("eurostat_gdp_ea_qoq_sa", origin)
    if not ea_gdp.empty:
        # If target_q EA GDP is not yet out (e.g. at T-30), bridge from ec_esi_ea diff.
        ea_filled = ea_gdp.reindex(q_idx)
        if pd.isna(ea_filled.loc[target_q]):
            esi_ea = cache.as_of("ec_esi_ea", origin)
            if not esi_ea.empty:
                esi_q = _ar1_fill_month(esi_ea, last_m_needed).resample("QS").mean().diff()
                valid = pd.concat(
                    [ea_gdp.rename("ea"), esi_q.rename("esi")], axis=1, sort=True
                ).dropna()
                if len(valid) >= 8:
                    slope, intercept = np.polyfit(valid["esi"], valid["ea"], 1)
                    ea_filled.loc[target_q] = float(intercept + slope * esi_q.loc[target_q])
        feats["ea_gdp_qoq"] = ea_filled

    gdp_hist = cache.as_of("ins_gdp_qoq_sa", origin)
    feats["gdp_lag1"] = gdp_hist.reindex(q_idx).shift(1)
    return feats, gdp_hist


def _fit_bridge(
    cache: VintageCache,
    origin: date,
    target_q: pd.Timestamp,
) -> float:
    feats, gdp_hist = _bridge_feature_table(cache, origin, target_q)
    feats["y"] = gdp_hist.reindex(feats.index)
    feat_cols = [c for c in feats.columns if c != "y"]
    train = feats.loc[feats.index < target_q, feat_cols + ["y"]].dropna()
    if len(train) < 10:
        return float(gdp_hist.dropna().tail(4).mean())

    x_target = feats.loc[[target_q], feat_cols].fillna(train[feat_cols].median())
    X_tr = train[feat_cols].to_numpy(dtype=float)
    y_tr = train["y"].to_numpy(dtype=float)

    # Mildly downweight extreme 2020Q2-Q3 COVID structural break quarters
    w = np.ones(len(train), dtype=float)
    is_covid = train.index.isin(pd.to_datetime(["2020-04-01", "2020-07-01"]))
    w[is_covid] = 0.25

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_tr)
    reg = Ridge(alpha=15.0)
    reg.fit(X_sc, y_tr, sample_weight=w)
    return float(reg.predict(scaler.transform(x_target.to_numpy(dtype=float)))[0])


def _midas_almon_series(
    ser: pd.Series,
    q_idx: pd.DatetimeIndex,
    avail_months_in_q: int,
    *,
    is_level: bool,
    decay: float = 0.45,
) -> pd.Series:
    """Almon-weighted MIDAS aggregator aligned to the exact horizon slot lag at `origin`.

    Combines up to 4 lagged monthly signals with exponentially decaying weights
    w_k proportional to exp(-decay * k), yielding one low-variance predictor per series.
    """
    m_sig = (ser.pct_change(3) * 100.0) if is_level else ser.diff(3)
    max_offset = avail_months_in_q - 1
    raw_weights = np.array([np.exp(-decay * k) for k in range(3)], dtype=float)
    raw_weights = raw_weights / raw_weights.sum()

    vals: list[float] = []
    for q in q_idx:
        acc = 0.0
        w_sum = 0.0
        for step in range(3):
            v = m_sig.get(q + pd.DateOffset(months=max_offset - step), np.nan)
            if pd.notna(v):
                acc += raw_weights[step] * float(v)
                w_sum += raw_weights[step]
        vals.append(acc / w_sum if w_sum > 0 else np.nan)
    return pd.Series(vals, index=q_idx)


def _fit_midas(
    cache: VintageCache,
    origin: date,
    target_q: pd.Timestamp,
) -> float:
    q_idx = pd.date_range("2010-01-01", target_q, freq="QS")
    gdp_hist = cache.as_of("ins_gdp_qoq_sa", origin)

    midas_series = (
        ("ins_retail_trade", True),
        ("ins_industrial_production", True),
        ("ec_esi_ro", False),
        ("ins_unemployment_rate", False),
    )

    feats = pd.DataFrame(index=q_idx)
    for sid, is_lvl in midas_series:
        ser = _monthly_sa_series(cache, origin, sid) if is_lvl else cache.as_of(sid, origin)
        if ser.empty:
            continue
        q_months = _quarter_months(target_q)
        avail = sum(1 for m in q_months if m in ser.index)
        feats[f"{sid}_almon"] = _midas_almon_series(ser, q_idx, avail, is_level=is_lvl)

    feats["gdp_lag1"] = gdp_hist.reindex(q_idx).shift(1)
    feats["y"] = gdp_hist.reindex(q_idx)

    feat_cols = [c for c in feats.columns if c != "y"]
    train = feats.loc[feats.index < target_q, feat_cols + ["y"]].dropna()
    if len(train) < 10:
        return float(gdp_hist.dropna().tail(4).mean())

    x_target = feats.loc[[target_q], feat_cols].fillna(train[feat_cols].median())
    w = np.ones(len(train), dtype=float)
    w[train.index.isin(pd.to_datetime(["2020-04-01", "2020-07-01"]))] = 0.25

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(train[feat_cols].to_numpy(dtype=float))
    reg = Ridge(alpha=15.0)
    reg.fit(X_sc, train["y"].to_numpy(dtype=float), sample_weight=w)
    return float(reg.predict(scaler.transform(x_target.to_numpy(dtype=float)))[0])


DFM_PANEL_SPECS: tuple[tuple[str, bool], ...] = (
    ("ins_industrial_production", True),
    ("ins_retail_trade", True),
    ("ins_retail_nonfood", True),
    ("ins_construction", True),
    ("ins_exports_sa", True),
    ("ins_imports_sa", True),
    ("ro_motor_trade_sa", True),
    ("ins_unemployment_rate", False),
    ("ec_esi_ro", False),
    ("ec_industry_confidence_ro", False),
    ("ec_services_confidence_ro", False),
    ("ec_retail_confidence_ro", False),
    ("ec_construction_confidence_ro", False),
    ("ec_esi_ea", False),
)


@dataclass
class KalmanDfmResult:
    """State-space Dynamic Factor Model fit + smoothed monthly factors."""

    panel_index: pd.DatetimeIndex
    columns: list[str]
    standardized_obs: np.ndarray  # (T, N), NaN where unpublished
    means: np.ndarray
    stds: np.ndarray
    loadings: np.ndarray  # (N, K)
    transition: np.ndarray  # (K, K)
    obs_var: np.ndarray  # (N,)
    state_cov: np.ndarray  # (K, K)
    smoothed_factors: np.ndarray  # (T, K)
    predicted_obs: np.ndarray  # (T, N) = smoothed_factors @ loadings.T
    ridge_coef: np.ndarray  # weights mapping [f1_q, f2_q, f1_q_lag1, gdp_lag1] -> QoQ SA
    ridge_intercept: float
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    q_idx: pd.DatetimeIndex
    qoq_pred: float


def _build_dfm_monthly_matrix(
    cache: VintageCache, origin: date, end_month: pd.Timestamp
) -> pd.DataFrame:
    """Build stationary monthly panel from 2005-01 through `end_month` strictly <= origin."""
    m_idx = pd.date_range("2005-01-01", end_month, freq="MS")
    cols: dict[str, pd.Series] = {}
    for sid, is_lvl in DFM_PANEL_SPECS:
        ser = _monthly_sa_series(cache, origin, sid) if is_lvl else cache.as_of(sid, origin)
        if ser.empty:
            cols[sid] = pd.Series(np.nan, index=m_idx)
            continue
        # 3-month % change (annualized/cumulative MoM smoothness) vs 3-month survey change
        cols[sid] = (
            (ser.pct_change(3) * 100.0).reindex(m_idx)
            if is_lvl
            else ser.diff(3).reindex(m_idx)
        )
    return pd.DataFrame(cols, index=m_idx)


def _kalman_filter_smoother(
    Y: np.ndarray,
    Lambda: np.ndarray,
    A: np.ndarray,
    Q: np.ndarray,
    R_diag: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run linear Kalman filter and RTS smoother with ragged-edge missing observations."""
    T, _ = Y.shape
    K = Lambda.shape[1]

    f_pred = np.zeros((T, K), dtype=float)
    P_pred = np.zeros((T, K, K), dtype=float)
    f_filt = np.zeros((T, K), dtype=float)
    P_filt = np.zeros((T, K, K), dtype=float)

    f_prev = np.zeros(K, dtype=float)
    P_prev = np.eye(K, dtype=float) * 2.0

    for t in range(T):
        fp = f_prev if t == 0 else A @ f_prev
        Pp = P_prev if t == 0 else A @ P_prev @ A.T + Q
        f_pred[t] = fp
        P_pred[t] = Pp

        obs_mask = ~np.isnan(Y[t])
        if np.any(obs_mask):
            C = Lambda[obs_mask]
            y_t = Y[t, obs_mask]
            r_sub = np.diag(R_diag[obs_mask])
            innov = y_t - C @ fp
            S = C @ Pp @ C.T + r_sub
            # Solve stably rather than raw inverse
            KG = np.linalg.solve(S.T, (Pp @ C.T).T).T
            ff = fp + KG @ innov
            Pf = (np.eye(K) - KG @ C) @ Pp
            Pf = 0.5 * (Pf + Pf.T)
        else:
            ff = fp
            Pf = Pp
        f_filt[t] = ff
        P_filt[t] = Pf
        f_prev, P_prev = ff, Pf

    # Rauch-Tung-Striebel backward smoother
    f_smooth = f_filt.copy()
    P_smooth = P_filt.copy()
    for t in range(T - 2, -1, -1):
        J = np.linalg.solve(P_pred[t + 1].T, (P_filt[t] @ A.T).T).T
        f_smooth[t] = f_filt[t] + J @ (f_smooth[t + 1] - f_pred[t + 1])
        P_smooth[t] = P_filt[t] + J @ (P_smooth[t + 1] - P_pred[t + 1]) @ J.T
    return f_smooth, P_smooth


def _fit_dfm_and_predict(
    cache: VintageCache,
    origin: date,
    target_q: pd.Timestamp,
    n_factors: int = 2,
) -> KalmanDfmResult:
    """Estimate 2-factor Kalman DFM using only data visible on `origin` and forecast `target_q`."""
    end_month = target_q + pd.DateOffset(months=2)
    panel = _build_dfm_monthly_matrix(cache, origin, end_month)
    cols = list(panel.columns)

    # Standardize strictly using available observations <= origin
    raw = panel.to_numpy(dtype=float)
    means = np.nanmean(raw, axis=0)
    stds = np.nanstd(raw, axis=0)
    stds = np.where((stds < 1e-6) | ~np.isfinite(stds), 1.0, stds)
    Z = (raw - means) / stds
    Z = np.clip(Z, -6.0, 6.0)

    # Complete-ish balanced block (impute internal missing with 0 for initial SVD only)
    has_data = np.sum(~np.isnan(Z), axis=1) >= max(4, len(cols) // 2)
    Z_est = np.where(np.isnan(Z[has_data]), 0.0, Z[has_data])
    _, _, vt = np.linalg.svd(Z_est, full_matrices=False)
    K = min(n_factors, vt.shape[0])
    Lambda = vt[:K].T  # (N, K)
    F_init = Z_est @ Lambda  # (T_est, K)
    F_std = np.std(F_init, axis=0)
    F_std = np.where(F_std < 1e-6, 1.0, F_std)
    F_init = F_init / F_std
    Lambda = Lambda * F_std

    # VAR(1) dynamics for latent factors: f_t = A f_{t-1} + u_t
    if len(F_init) >= 6:
        X_f = F_init[:-1]
        Y_f = F_init[1:]
        A = np.linalg.solve(X_f.T @ X_f + 0.5 * np.eye(K), X_f.T @ Y_f).T
        # Enforce stationarity of A
        eigvals = np.linalg.eigvals(A)
        max_eig = float(np.max(np.abs(eigvals)))
        if max_eig >= 0.96:
            A = A * (0.95 / max_eig)
        resid_f = Y_f - X_f @ A.T
        Q = np.cov(resid_f.T) if K > 1 else np.array([[np.var(resid_f)]])
        Q = np.atleast_2d(Q) + 0.05 * np.eye(K)
    else:
        A = 0.7 * np.eye(K)
        Q = 0.3 * np.eye(K)

    resid_obs = Z_est - F_init @ Lambda.T
    R_diag = np.clip(np.var(resid_obs, axis=0), 0.15, 2.5)

    # One EM-like refinement pass using Kalman smoothed factors
    f_smooth, _ = _kalman_filter_smoother(Z, Lambda, A, Q, R_diag)
    f_ser = pd.DataFrame(f_smooth, index=panel.index, columns=[f"f{k + 1}" for k in range(K)])
    f_q = f_ser.resample("QS").mean()

    q_idx = pd.date_range("2010-01-01", target_q, freq="QS")
    gdp_hist = cache.as_of("ins_gdp_qoq_sa", origin)

    q_df = pd.DataFrame(index=q_idx)
    for k in range(K):
        col = f"f{k + 1}"
        q_df[col] = f_q[col].reindex(q_idx)
        q_df[f"{col}_lag1"] = q_df[col].shift(1)
    q_df["gdp_lag1"] = gdp_hist.reindex(q_idx).shift(1)
    q_df["y"] = gdp_hist.reindex(q_idx)

    feat_cols = [c for c in q_df.columns if c != "y"]
    train = q_df.loc[q_df.index < target_q, feat_cols + ["y"]].dropna()
    x_target = q_df.loc[[target_q], feat_cols].fillna(train[feat_cols].median())

    if len(train) < 10:
        fallback = float(gdp_hist.dropna().tail(4).mean())
        return KalmanDfmResult(
            panel_index=panel.index,
            columns=cols,
            standardized_obs=Z,
            means=means,
            stds=stds,
            loadings=Lambda,
            transition=A,
            obs_var=R_diag,
            state_cov=Q,
            smoothed_factors=f_smooth,
            predicted_obs=f_smooth @ Lambda.T,
            ridge_coef=np.zeros(len(feat_cols)),
            ridge_intercept=fallback,
            scaler_mean=np.zeros(len(feat_cols)),
            scaler_scale=np.ones(len(feat_cols)),
            q_idx=q_idx,
            qoq_pred=fallback,
        )

    w = np.ones(len(train), dtype=float)
    w[train.index.isin(pd.to_datetime(["2020-04-01", "2020-07-01"]))] = 0.25

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(train[feat_cols].to_numpy(dtype=float))
    reg = Ridge(alpha=10.0)
    reg.fit(X_sc, train["y"].to_numpy(dtype=float), sample_weight=w)
    pred = float(reg.predict(scaler.transform(x_target.to_numpy(dtype=float)))[0])

    return KalmanDfmResult(
        panel_index=panel.index,
        columns=cols,
        standardized_obs=Z,
        means=means,
        stds=stds,
        loadings=Lambda,
        transition=A,
        obs_var=R_diag,
        state_cov=Q,
        smoothed_factors=f_smooth,
        predicted_obs=f_smooth @ Lambda.T,
        ridge_coef=reg.coef_.copy(),
        ridge_intercept=float(reg.intercept_),
        scaler_mean=scaler.mean_.copy(),
        scaler_scale=scaler.scale_.copy(),
        q_idx=q_idx,
        qoq_pred=pred,
    )


def decompose_dfm_news(
    cache: VintageCache,
    target_period: date,
    prev_origin: date,
    curr_origin: date,
) -> tuple[KalmanDfmResult, KalmanDfmResult, pd.DataFrame]:
    """Compute exact Kalman news decomposition between `prev_origin` and `curr_origin`.

    Shows which newly released or revised monthly indicators moved the DFM GDP nowcast
    for `target_period`, plus any parameter-reestimation / prior GDP lag revision residual.
    """
    target_q = pd.Timestamp(target_period)
    prev_res = _fit_dfm_and_predict(cache, prev_origin, target_q)
    curr_res = _fit_dfm_and_predict(cache, curr_origin, target_q)

    # Identify observations newly visible or revised between prev_origin and curr_origin
    Z_prev = prev_res.standardized_obs
    Z_curr = curr_res.standardized_obs

    # Build synthetic panel from Z_prev (re-standardized in curr units for apples-to-apples)
    raw_prev = Z_prev * prev_res.stds + prev_res.means
    raw_curr = Z_curr * curr_res.stds + curr_res.means
    Z_prev_in_curr = np.where(
        np.isnan(raw_prev),
        np.nan,
        np.clip((raw_prev - curr_res.means) / curr_res.stds, -6.0, 6.0),
    )

    changed_cells: list[tuple[int, int, pd.Timestamp, str, float, float]] = []
    T, N = Z_curr.shape
    for t in range(T):
        for j in range(N):
            c_val = Z_curr[t, j]
            if np.isnan(c_val):
                continue
            p_val = Z_prev_in_curr[t, j]
            if np.isnan(p_val) or abs(c_val - p_val) > 1e-6:
                expected_z = float(prev_res.predicted_obs[t, j])
                changed_cells.append(
                    (
                        t,
                        j,
                        curr_res.panel_index[t],
                        curr_res.columns[j],
                        float(raw_curr[t, j]),
                        float(expected_z * curr_res.stds[j] + curr_res.means[j]),
                    )
                )

    # Measure incremental Kalman filter effect sequentially per changed (series, month)
    # holding curr_res parameters & prior GDP fixed to isolate pure data news!
    gdp_curr_hist = cache.as_of("ins_gdp_qoq_sa", curr_origin)
    q_lag1_ts = target_q - pd.DateOffset(months=3)
    gdp_lag1_val = float(gdp_curr_hist.get(q_lag1_ts, np.nan))
    if not np.isfinite(gdp_lag1_val):
        gdp_lag1_val = float(gdp_curr_hist.dropna().iloc[-1])

    def _dfm_qoq_from_obs(Z_mat: np.ndarray) -> float:
        f_sm, _ = _kalman_filter_smoother(
            Z_mat, curr_res.loadings, curr_res.transition, curr_res.state_cov, curr_res.obs_var
        )
        K = curr_res.loadings.shape[1]
        f_df = pd.DataFrame(f_sm, index=curr_res.panel_index)
        f_q = f_df.resample("QS").mean()
        vec = []
        for k in range(K):
            vec.append(float(f_q[k].loc[target_q]))
            vec.append(float(f_q[k].loc[q_lag1_ts]))
        vec.append(gdp_lag1_val)
        x_sc = (np.asarray(vec, dtype=float) - curr_res.scaler_mean) / curr_res.scaler_scale
        return float(curr_res.ridge_intercept + np.dot(curr_res.ridge_coef, x_sc))

    Z_work = Z_prev_in_curr.copy()
    base_with_curr_params = _dfm_qoq_from_obs(Z_work)
    news_rows: list[dict[str, object]] = []
    running = base_with_curr_params

    # Order updates chronologically by (month, series)
    for t, j, ts, sid, act_raw, exp_raw in changed_cells:
        Z_work[t, j] = Z_curr[t, j]
        nxt = _dfm_qoq_from_obs(Z_work)
        impact = nxt - running
        running = nxt
        if abs(impact) > 1e-5:
            news_rows.append(
                {
                    "series_id": sid,
                    "month": ts.date(),
                    "actual_3m": act_raw,
                    "expected_3m": exp_raw,
                    "surprise": act_raw - exp_raw,
                    "impact_qoq_pp": impact,
                }
            )

    # Residual prev_res.qoq_pred -> base_with_curr_params captures parameter/lag revisions.
    reest_effect = base_with_curr_params - prev_res.qoq_pred
    if abs(reest_effect) > 1e-5:
        news_rows.append(
            {
                "series_id": "model_reestimation_and_gdp_lag",
                "month": curr_origin,
                "actual_3m": np.nan,
                "expected_3m": np.nan,
                "surprise": np.nan,
                "impact_qoq_pp": reest_effect,
            }
        )

    news_df = pd.DataFrame(news_rows)
    if not news_df.empty:
        news_df = news_df.reindex(news_df["impact_qoq_pp"].abs().sort_values(ascending=False).index)
    return prev_res, curr_res, news_df.reset_index(drop=True)


def run_gdp_backtest(
    store: VintageStore,
    horizons: tuple[int, ...] = (30, 14, 7, 2),
    min_train_quarters: int = 12,
) -> pd.DataFrame:
    """Run rolling-origin GDP backtest (2016-2026) for Bridge, MIDAS, DFM & Ensemble."""
    cache = VintageCache(store, series_ids=GDP_PREDICTOR_IDS)
    sched = release_schedule(store, "ins_gdp_qoq_sa")
    qoq_latest = store.latest("ins_gdp_qoq_sa")
    yoy_first = store.first_release("ins_gdp_yoy_sa")
    yoy_latest = store.latest("ins_gdp_yoy_sa")

    # Collect individual model forecasts first
    base_rows: list[dict[str, object]] = []
    for rec in sched.to_dict("records"):
        target_p: date = rec["period"]
        rel_date: date = rec["release_date"]
        target_ts = pd.Timestamp(target_p)
        qoq_1st = float(rec["first_value"])
        qoq_lat = float(qoq_latest.get(target_ts, np.nan))
        yoy_1st = float(yoy_first.get(target_ts, np.nan))
        yoy_lat = float(yoy_latest.get(target_ts, np.nan))

        for h_days in horizons:
            origin = rel_date - timedelta(days=h_days)
            gdp_hist = cache.as_of("ins_gdp_qoq_sa", origin)
            gdp_hist = gdp_hist[gdp_hist.index < target_ts]
            if len(gdp_hist) < min_train_quarters:
                continue

            preds_qoq = {
                "bridge": _fit_bridge(cache, origin, target_ts),
                "midas": _fit_midas(cache, origin, target_ts),
                "dfm": _fit_dfm_and_predict(cache, origin, target_ts).qoq_pred,
            }

            for m_name, q_hat in preds_qoq.items():
                y_hat = _chain_yoy_sa(gdp_hist, target_ts, q_hat)
                for eval_t, q_act, y_act in (
                    ("first_release", qoq_1st, yoy_1st),
                    ("latest", qoq_lat, yoy_lat),
                ):
                    if np.isfinite(q_act):
                        base_rows.append(
                            {
                                "target_id": "ins_gdp_qoq_sa",
                                "eval_target": eval_t,
                                "horizon_days": h_days,
                                "model": m_name,
                                "origin": origin,
                                "release_date": rel_date,
                                "period": target_p,
                                "forecast": q_hat,
                                "actual": q_act,
                                "error": q_hat - q_act,
                            }
                        )
                    if np.isfinite(y_act):
                        base_rows.append(
                            {
                                "target_id": "ins_gdp_yoy_sa",
                                "eval_target": eval_t,
                                "horizon_days": h_days,
                                "model": m_name,
                                "origin": origin,
                                "release_date": rel_date,
                                "period": target_p,
                                "forecast": y_hat,
                                "actual": y_act,
                                "error": y_hat - y_act,
                            }
                        )

    base_df = pd.DataFrame(base_rows)
    if base_df.empty:
        return base_df

    # Compute out-of-sample expanding inverse-MSE ensemble strictly from past errors < period
    ens_rows: list[dict[str, object]] = []
    base_models = ("bridge", "midas", "dfm")
    for (tid, eval_t, h_days), grp in base_df.groupby(
        ["target_id", "eval_target", "horizon_days"], sort=True
    ):
        piv_f = grp.pivot(index="period", columns="model", values="forecast").sort_index()
        piv_e = grp.pivot(index="period", columns="model", values="error").sort_index()
        meta = grp.drop_duplicates("period").set_index("period")

        for i, p_dt in enumerate(piv_f.index):
            if i < 6:
                # Warmup before OOS gating: equal blend of Bridge and DFM (lowest-variance priors)
                weights = {"bridge": 0.5, "midas": 0.0, "dfm": 0.5}
            else:
                past_e = piv_e.iloc[:i]
                # Compare against simple expanding historical mean error strictly on < p_dt
                hist_actuals = meta["actual"].iloc[:i].to_numpy(dtype=float)
                bench_err = np.array(
                    [
                        hist_actuals[k] - np.mean(hist_actuals[:k])
                        for k in range(1, len(hist_actuals))
                    ]
                )
                bench_mse = float(np.nanmean(bench_err**2)) if len(bench_err) else float("inf")

                mses = {
                    m: max(0.05, float(np.nanmean(past_e[m].to_numpy() ** 2)))
                    for m in base_models
                }
                # Only admit models that beat the expanding simple benchmark in OOS backtest
                qualified = {m: v for m, v in mses.items() if v < bench_mse}
                pool = qualified if qualified else mses
                inv = {m: 1.0 / (v**2) for m, v in pool.items()}
                tot = sum(inv.values())
                weights = {m: (inv[m] / tot if m in inv else 0.0) for m in base_models}

            fcst = float(sum(weights[m] * float(piv_f.loc[p_dt, m]) for m in base_models))
            eq_fcst = float(np.mean([float(piv_f.loc[p_dt, m]) for m in base_models]))
            act = float(meta.loc[p_dt, "actual"])
            for m_out, val_out in (("gdp_ensemble", fcst), ("gdp_equal", eq_fcst)):
                ens_rows.append(
                    {
                        "target_id": tid,
                        "eval_target": eval_t,
                        "horizon_days": int(h_days),
                        "model": m_out,
                        "origin": meta.loc[p_dt, "origin"],
                        "release_date": meta.loc[p_dt, "release_date"],
                        "period": p_dt,
                        "forecast": val_out,
                        "actual": act,
                        "error": val_out - act,
                    }
                )

    full = pd.concat([base_df, pd.DataFrame(ens_rows)], ignore_index=True)
    return _add_gdp_intervals(full)


def _add_gdp_intervals(predictions: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly out-of-sample 80% and 90% expanding conformal intervals."""
    if predictions.empty:
        return predictions
    df = predictions.sort_values(
        ["target_id", "eval_target", "horizon_days", "model", "period"]
    ).reset_index(drop=True)
    lo80 = np.full(len(df), np.nan)
    hi80 = np.full(len(df), np.nan)
    lo90 = np.full(len(df), np.nan)
    hi90 = np.full(len(df), np.nan)

    for (tid, _, _, _), grp in df.groupby(
        ["target_id", "eval_target", "horizon_days", "model"], sort=False
    ):
        fb80 = 1.6 if tid == "ins_gdp_qoq_sa" else 2.2
        fb90 = 2.4 if tid == "ins_gdp_qoq_sa" else 3.2
        past_abs: list[float] = []
        for idx_pos, row in grp.iterrows():
            r80 = _conformal_radius(np.asarray(past_abs, dtype=float), 0.80, fb80)
            r90 = _conformal_radius(np.asarray(past_abs, dtype=float), 0.90, fb90)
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


def summarize_gdp_vs_benchmarks(
    gdp_preds: pd.DataFrame, bench_preds: pd.DataFrame
) -> pd.DataFrame:
    """Compare Bridge, MIDAS, DFM, and Ensemble accuracy against Stage 2 benchmarks."""
    rows: list[dict[str, object]] = []
    for (tid, eval_t, h_days), grp in gdp_preds.groupby(
        ["target_id", "eval_target", "horizon_days"], sort=True
    ):
        b_sub = bench_preds[
            (bench_preds["target_id"] == tid)
            & (bench_preds["eval_target"] == eval_t)
            & (bench_preds["horizon_days"] == h_days)
        ]
        for model_name, m_sub in grp.groupby("model", sort=True):
            common = sorted(set(m_sub["period"]).intersection(b_sub["period"]))
            if not common:
                continue
            m_al = m_sub[m_sub["period"].isin(common)].sort_values("period")
            e_m = m_al["error"].to_numpy(dtype=float)

            b_rw = b_sub[
                (b_sub["model"] == "random_walk") & (b_sub["period"].isin(common))
            ].sort_values("period")
            b_ar = b_sub[(b_sub["model"] == "ar1") & (b_sub["period"].isin(common))].sort_values(
                "period"
            )
            b_hm = b_sub[
                (b_sub["model"] == "historical_mean") & (b_sub["period"].isin(common))
            ].sort_values("period")
            e_rw = b_rw["error"].to_numpy(dtype=float)
            e_ar = b_ar["error"].to_numpy(dtype=float)
            e_hm = b_hm["error"].to_numpy(dtype=float)

            dm_rw_p, dm_hm_p = np.nan, np.nan
            with contextlib.suppress(ValueError):
                _, dm_rw_p = diebold_mariano(e_m, e_rw, h=1)
                _, dm_hm_p = diebold_mariano(e_m, e_hm, h=1)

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
                    "eval_target": eval_t,
                    "horizon_days": int(h_days),
                    "model": model_name,
                    "n_obs": len(common),
                    "rmse": rmse(e_m),
                    "mae": float(np.nanmean(np.abs(e_m))),
                    "rw_rmse": rmse(e_rw),
                    "ar1_rmse": rmse(e_ar),
                    "hist_mean_rmse": rmse(e_hm),
                    "rel_rmse_vs_rw": relative_rmse(e_m, e_rw),
                    "rel_rmse_vs_ar1": relative_rmse(e_m, e_ar),
                    "rel_rmse_vs_hm": relative_rmse(e_m, e_hm),
                    "dm_p_vs_rw": dm_rw_p,
                    "dm_p_vs_hm": dm_hm_p,
                    "cov_80": cov80,
                    "cov_90": cov90,
                }
            )
    return (
        pd.DataFrame(rows)
        .sort_values(
            ["target_id", "eval_target", "horizon_days", "rmse"],
            ascending=[True, True, False, True],
        )
        .reset_index(drop=True)
    )


def summarize_gdp_subperiods(
    gdp_preds: pd.DataFrame, bench_preds: pd.DataFrame, *, horizon_days: int = 7
) -> pd.DataFrame:
    """Evaluate GDP models on Full vs Ex-COVID (2016-2019, 2022-2026) vs historical mean."""
    rows: list[dict[str, object]] = []
    for tid in ("ins_gdp_qoq_sa", "ins_gdp_yoy_sa"):
        b_hm = bench_preds[
            (bench_preds["target_id"] == tid)
            & (bench_preds["eval_target"] == "first_release")
            & (bench_preds["horizon_days"] == horizon_days)
            & (bench_preds["model"] == "historical_mean")
        ][["period", "error"]].rename(columns={"error": "hm_error"})
        for model_name in ("gdp_ensemble", "gdp_equal", "bridge", "dfm", "midas"):
            m_sub = gdp_preds[
                (gdp_preds["target_id"] == tid)
                & (gdp_preds["eval_target"] == "first_release")
                & (gdp_preds["horizon_days"] == horizon_days)
                & (gdp_preds["model"] == model_name)
            ].merge(b_hm, on="period", how="inner")
            if m_sub.empty:
                continue
            years = pd.to_datetime(m_sub["period"]).dt.year
            ex_cov = ~years.isin([2020, 2021])
            for code, label, mask in (
                ("all", "Toată perioada (2016–2026)", pd.Series(True, index=m_sub.index)),
                ("ex_covid", "Excl. COVID (2016–2019, 2022–2026)", ex_cov),
            ):
                part = m_sub[mask]
                if part.empty:
                    continue
                em = part["error"].to_numpy(dtype=float)
                ehm = part["hm_error"].to_numpy(dtype=float)
                dm_hm_p = np.nan
                with contextlib.suppress(ValueError):
                    _, dm_hm_p = diebold_mariano(em, ehm, h=1)
                rows.append(
                    {
                        "target_id": tid,
                        "subperiod": code,
                        "label": label,
                        "model": model_name,
                        "n_obs": len(part),
                        "rmse": rmse(em),
                        "mae": float(np.nanmean(np.abs(em))),
                        "hist_mean_rmse": rmse(ehm),
                        "rel_rmse_vs_hm": relative_rmse(em, ehm),
                        "dm_p_vs_hm": dm_hm_p,
                    }
                )
    return pd.DataFrame(rows)


def nowcast_latest_gdp(
    store: VintageStore,
    target_period: date | None = None,
    as_of_date: date | None = None,
    lookback_days: int = 7,
    backtest_preds: pd.DataFrame | None = None,
) -> tuple[GdpForecast, pd.DataFrame, dict[str, tuple[float, float]]]:
    """Produce live GDP nowcast (Bridge + MIDAS + DFM -> Ensemble) and 7-day Kalman news."""
    origin = as_of_date or date.today()
    cache = VintageCache(store, series_ids=GDP_PREDICTOR_IDS)
    gdp_hist = cache.as_of("ins_gdp_qoq_sa", origin)
    last_gdp = gdp_hist.index.max()
    if target_period is None:
        target_ts = last_gdp + pd.DateOffset(months=3)
        target_period = target_ts.date()
    else:
        target_ts = pd.Timestamp(target_period)

    bridge_q = _fit_bridge(cache, origin, target_ts)
    midas_q = _fit_midas(cache, origin, target_ts)
    prev_dfm, curr_dfm, news_df = decompose_dfm_news(
        cache, target_period, origin - timedelta(days=lookback_days), origin
    )

    model_preds_qoq = {"bridge": bridge_q, "midas": midas_q, "dfm": curr_dfm.qoq_pred}

    # Estimate horizon nearest to expected flash release (~45d after quarter end)
    est_rel = period_end(target_period, "Q") + timedelta(days=45)
    days_left = max(0, (est_rel - origin).days)
    nearest_h = min((30, 14, 7, 2), key=lambda h: abs(h - days_left))

    weights = {"bridge": 1 / 3, "midas": 1 / 3, "dfm": 1 / 3}
    if backtest_preds is not None and not backtest_preds.empty:
        sub = backtest_preds[
            (backtest_preds["target_id"] == "ins_gdp_qoq_sa")
            & (backtest_preds["eval_target"] == "first_release")
            & (backtest_preds["horizon_days"] == nearest_h)
            & (backtest_preds["model"].isin(["bridge", "midas", "dfm"]))
        ]
        if not sub.empty:
            mses = {
                m: max(0.05, float(np.nanmean(sub[sub["model"] == m]["error"].to_numpy() ** 2)))
                for m in ("bridge", "midas", "dfm")
            }
            inv = {m: 1.0 / (v**2) for m, v in mses.items()}
            tot = sum(inv.values())
            weights = {m: v / tot for m, v in inv.items()}

    ens_qoq = float(sum(weights[m] * model_preds_qoq[m] for m in ("bridge", "midas", "dfm")))
    model_preds_qoq["gdp_ensemble"] = ens_qoq

    model_preds_yoy = {
        m: _chain_yoy_sa(gdp_hist, target_ts, qv) for m, qv in model_preds_qoq.items()
    }

    intervals: dict[str, tuple[float, float]] = {}
    if backtest_preds is not None and not backtest_preds.empty:
        for tid, val in (
            ("ins_gdp_qoq_sa", ens_qoq),
            ("ins_gdp_yoy_sa", model_preds_yoy["gdp_ensemble"]),
        ):
            sub = backtest_preds[
                (backtest_preds["target_id"] == tid)
                & (backtest_preds["eval_target"] == "first_release")
                & (backtest_preds["horizon_days"] == nearest_h)
                & (backtest_preds["model"] == "gdp_ensemble")
            ]
            rad = _conformal_radius(sub["error"].abs().to_numpy(dtype=float), 0.80, 1.8)
            intervals[tid] = (val - rad, val + rad)
    else:
        intervals["ins_gdp_qoq_sa"] = (ens_qoq - 1.6, ens_qoq + 1.6)
        intervals["ins_gdp_yoy_sa"] = (
            model_preds_yoy["gdp_ensemble"] - 2.2,
            model_preds_yoy["gdp_ensemble"] + 2.2,
        )

    fcst = GdpForecast(
        period=target_period,
        origin=origin,
        qoq_sa=ens_qoq,
        yoy_sa=model_preds_yoy["gdp_ensemble"],
        model_preds_qoq=model_preds_qoq,
        model_preds_yoy=model_preds_yoy,
        ensemble_weights=weights,
        last_gdp_period=last_gdp.date(),
    )
    return fcst, news_df, intervals
