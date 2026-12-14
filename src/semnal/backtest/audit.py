"""Vintage quality audit and ragged-edge publication lag simulator.

Distinguishes true point-in-time vintages (`ins_press`, `bnr`, `ec_oil`, `energy_ro`),
conservative proxy-lagged histories (`fao`, `fred`), and snapshot-only APIs (`ec_esi`,
`eurostat`, `ins_tempo`) that carry historical look-ahead/revision risk unless gated
by simulated publication lags.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from semnal.storage import VintageStore


@dataclass(frozen=True)
class VintageRule:
    vintage_regime: str  # "real_vintages" | "proxy_lag" | "snapshot_only"
    lookahead_risk: bool
    typical_lag_days: int
    note: str = ""


SOURCE_RULES: dict[str, VintageRule] = {
    "bnr": VintageRule("real_vintages", False, 0, "Daily official FX; never revised."),
    "energy_ro": VintageRule(
        "real_vintages",
        False,
        0,
        "Daily Transelectrica grid telemetry; short history (from 2026-08).",
    ),
    "ec_oil": VintageRule("real_vintages", False, 3, "Weekly Monday quotes released ~Thu."),
    "fao": VintageRule(
        "proxy_lag",
        False,
        7,
        "Conservative +7d lag proxy; pre-ingest revisions not archived.",
    ),
    "fred": VintageRule(
        "proxy_lag",
        False,
        4,
        "Conservative lag proxy (4d Brent, 7d after month-end TTF).",
    ),
}

SERIES_RULES: dict[str, VintageRule] = {
    # INS press releases
    "ins_gdp_qoq_sa": VintageRule(
        "real_vintages", False, 45, "INS Excel releases; 2010-2014 backfilled in 2015-05."
    ),
    "ins_gdp_yoy_sa": VintageRule(
        "real_vintages", False, 45, "INS Excel releases; 2010-2014 backfilled in 2015-05."
    ),
    "ins_gdp_yoy": VintageRule(
        "real_vintages", False, 45, "INS Excel releases; unadjusted YoY from 2013."
    ),
    # FRED monthly series override
    "fred_ttf_gas_usd": VintageRule(
        "proxy_lag", False, 7, "IMF EU TTF gas; +7d monthly lag proxy."
    ),
    # Eurostat snapshot-only series (look-ahead/revision risk)
    "eurostat_hicp_ro_yoy": VintageRule("snapshot_only", True, 17, "Eurostat HICP ~T+17d."),
    "eurostat_hicp_ro_food_yoy": VintageRule("snapshot_only", True, 17, "Eurostat HICP ~T+17d."),
    "eurostat_hicp_ro_energy_yoy": VintageRule("snapshot_only", True, 17, "Eurostat HICP ~T+17d."),
    "eurostat_hicp_ro_goods_yoy": VintageRule("snapshot_only", True, 17, "Eurostat HICP ~T+17d."),
    "eurostat_hicp_ro_services_yoy": VintageRule(
        "snapshot_only", True, 17, "Eurostat HICP ~T+17d."
    ),
    "eurostat_gdp_ea_qoq_sa": VintageRule("snapshot_only", True, 30, "EA GDP flash ~T+30d."),
    "eurostat_ip_ea_mom_sa": VintageRule("snapshot_only", True, 43, "EA IP ~T+43d."),
    "ro_rate_3m": VintageRule("snapshot_only", True, 11, "RO 3M interbank ~T+11d."),
    "ro_rate_6m": VintageRule("snapshot_only", True, 11, "RO 6M interbank ~T+11d."),
    "ro_yield_10y": VintageRule("snapshot_only", True, 11, "RO 10Y yield ~T+11d."),
    "ro_electricity_aim_gwh": VintageRule("snapshot_only", True, 42, "Electricity AIM ~T+42d."),
    "ro_motor_trade_sa": VintageRule("snapshot_only", True, 42, "Motor trade ~T+42d."),
    # INS TEMPO snapshot-only series (look-ahead/revision risk)
    "ins_unemployment_rate": VintageRule("snapshot_only", True, 32, "RO unemployment ~T+32d."),
    "ins_employees": VintageRule(
        "snapshot_only",
        True,
        42,
        "Short history (from 2025-01) from api-ins.gov2.ro; ~T+42d.",
    ),
}


def get_vintage_rule(source: str, series_id: str) -> VintageRule:
    """Return the vintage classification and typical release lag rule for a series."""
    if series_id in SERIES_RULES:
        return SERIES_RULES[series_id]
    if source in SOURCE_RULES:
        return SOURCE_RULES[source]
    if source == "ins_press":
        return VintageRule("real_vintages", False, 12, "INS monthly CPI press Excel archive.")
    if source == "ec_esi":
        return VintageRule(
            "snapshot_only",
            True,
            0,
            "EC BCS surveys released ~2d before month end; snapshot-only API.",
        )
    if source == "ins_tempo":
        return VintageRule(
            "snapshot_only",
            True,
            42,
            "Snapshot-only indicator; ~T+42d real-time release lag.",
        )
    if source == "eurostat":
        return VintageRule("snapshot_only", True, 30, "Snapshot-only Eurostat JSON-stat API.")
    return VintageRule("snapshot_only", True, 30, "Unclassified snapshot series.")


def period_end(period_start: date, frequency: str) -> date:
    """Return the calendar end date for a period start ('D', 'W', 'M', 'Q')."""
    if frequency in ("D", "W"):
        return period_start
    if frequency == "M":
        next_month = (period_start.replace(day=28) + timedelta(days=4)).replace(day=1)
        return next_month - timedelta(days=1)
    if frequency == "Q":
        # Quarter start months are 1, 4, 7, 10
        after_q = (pd.Timestamp(period_start) + pd.DateOffset(months=3)).date().replace(day=1)
        return after_q - timedelta(days=1)
    raise ValueError(f"Unsupported frequency: {frequency}")


def audit_vintages(store: VintageStore) -> pd.DataFrame:
    """Audit all series in `store` for vintage depth, release lags, and look-ahead risk."""
    meta = store.con.execute(
        """
        WITH per_period AS (
            SELECT
                o.series_id,
                o.period,
                min(o.vintage_date) AS first_vintage,
                count(*) AS period_vintages
            FROM observations o
            GROUP BY o.series_id, o.period
        )
        SELECT
            s.series_id,
            s.source,
            s.frequency,
            s.verified,
            count(o.value) AS n_obs,
            count(DISTINCT o.vintage_date) AS n_vintages,
            min(o.period) AS min_period,
            max(o.period) AS max_period,
            max(p.period_vintages) AS max_vintages_per_period
        FROM series s
        LEFT JOIN observations o USING (series_id)
        LEFT JOIN per_period p ON p.series_id = o.series_id AND p.period = o.period
        GROUP BY ALL
        ORDER BY s.source, s.series_id
        """
    ).df()

    rows: list[dict[str, object]] = []
    for rec in meta.to_dict("records"):
        sid = str(rec["series_id"])
        source = str(rec["source"])
        freq = str(rec["frequency"])
        rule = get_vintage_rule(source, sid)

        med_lag: float | None = None
        if rec["n_obs"] and rule.vintage_regime != "snapshot_only":
            firsts = store.con.execute(
                """
                SELECT period, min(vintage_date) AS first_v
                FROM observations
                WHERE series_id = ?
                GROUP BY period
                """,
                [sid],
            ).fetchall()
            lags = []
            for p_start, first_v in firsts:
                p_date = pd.Timestamp(p_start).date()
                v_date = pd.Timestamp(first_v).date()
                # Exclude pre-2015 GDP backfill entries and aberrant same-month stamps
                if sid.startswith("ins_gdp_") and p_date < date(2015, 1, 1):
                    continue
                pend = period_end(p_date, freq)
                lag = (v_date - pend).days
                if lag >= 0:
                    lags.append(lag)
            if lags:
                med_lag = float(pd.Series(lags).median())

        min_p = pd.Timestamp(rec["min_period"]).date() if pd.notna(rec["min_period"]) else None
        max_p = pd.Timestamp(rec["max_period"]).date() if pd.notna(rec["max_period"]) else None
        hist_years = round((max_p - min_p).days / 365.25, 1) if (min_p and max_p) else 0.0

        rows.append(
            {
                "series_id": sid,
                "source": source,
                "freq": freq,
                "n_obs": int(rec["n_obs"]),
                "n_vintages": int(rec["n_vintages"]),
                "min_period": min_p,
                "max_period": max_p,
                "history_years": hist_years,
                "vintage_regime": rule.vintage_regime,
                "lookahead_risk": rule.lookahead_risk,
                "typical_lag_days": rule.typical_lag_days,
                "observed_med_lag_days": med_lag,
                "notes": rule.note,
            }
        )

    return pd.DataFrame(rows)


def simulated_as_of(
    store: VintageStore,
    series_id: str,
    as_of_date: date | str,
    *,
    use_simulated_lag_for_snapshots: bool = True,
) -> tuple[pd.Series, str]:
    """Return a series visible at `as_of_date`, gating snapshot series by publication lag."""
    cutoff = pd.Timestamp(as_of_date).date()
    row = store.con.execute(
        "SELECT source, frequency FROM series WHERE series_id = ?", [series_id]
    ).fetchone()
    if row is None:
        raise KeyError(f"Unknown series_id: {series_id}")
    source, freq = str(row[0]), str(row[1])
    rule = get_vintage_rule(source, series_id)

    if rule.vintage_regime == "snapshot_only" and use_simulated_lag_for_snapshots:
        latest = store.latest(series_id)
        keep_idx = [
            ts
            for ts in latest.index
            if period_end(ts.date(), freq) + timedelta(days=rule.typical_lag_days) <= cutoff
        ]
        return latest.loc[keep_idx], "pseudo_real_time"

    return store.as_of(series_id, cutoff), rule.vintage_regime


def _latest_valid_release(
    store: VintageStore, target_series_id: str, freq: str
) -> tuple[date, date]:
    rows = store.con.execute(
        """
        SELECT period, min(vintage_date) AS first_v
        FROM observations
        WHERE series_id = ?
        GROUP BY period
        ORDER BY period DESC
        """,
        [target_series_id],
    ).fetchall()
    for p_raw, v_raw in rows:
        p = pd.Timestamp(p_raw).date()
        v = pd.Timestamp(v_raw).date()
        if v > period_end(p, freq):
            return p, v
    raise ValueError(f"No valid release date found for {target_series_id}")


def ragged_edge_snapshot(
    store: VintageStore,
    target_series_id: str = "ins_cpi_yoy",
    horizons: tuple[int, ...] = (30, 14, 7, 2),
    ref_period: date | None = None,
) -> pd.DataFrame:
    """Summarize which series are visible at T-30, T-14, T-7, T-2 before INS release."""
    t_row = store.con.execute(
        "SELECT frequency FROM series WHERE series_id = ?", [target_series_id]
    ).fetchone()
    if t_row is None:
        raise KeyError(f"Unknown target series: {target_series_id}")
    target_freq = str(t_row[0])

    if ref_period is None:
        target_period, release_date = _latest_valid_release(store, target_series_id, target_freq)
    else:
        target_period = pd.Timestamp(ref_period).date()
        v_row = store.con.execute(
            """
            SELECT min(vintage_date) FROM observations
            WHERE series_id = ? AND period = ? AND vintage_date > ?
            """,
            [target_series_id, target_period, period_end(target_period, target_freq)],
        ).fetchone()
        if not v_row or v_row[0] is None:
            raise ValueError(f"No valid release found for {target_series_id} at {target_period}")
        release_date = pd.Timestamp(v_row[0]).date()

    series_meta = store.con.execute(
        "SELECT series_id, source, frequency FROM series ORDER BY source, series_id"
    ).fetchall()

    out_rows: list[dict[str, object]] = []
    for sid, source, freq in series_meta:
        rule = get_vintage_rule(source, sid)
        entry: dict[str, object] = {
            "series_id": sid,
            "source": source,
            "freq": freq,
            "target_period": target_period,
            "release_date": release_date,
            "regime": "pseudo_real_time"
            if rule.vintage_regime == "snapshot_only"
            else rule.vintage_regime,
        }
        for h in horizons:
            origin = release_date - timedelta(days=h)
            ser, _ = simulated_as_of(store, sid, origin)
            col_name = f"T-{h}"
            if ser.empty:
                entry[col_name] = None
            else:
                last_p = ser.index[-1].date()
                entry[col_name] = last_p
        out_rows.append(entry)

    return pd.DataFrame(out_rows)
