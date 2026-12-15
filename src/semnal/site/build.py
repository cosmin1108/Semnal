"""Static site and shareable card generator for Semnal.

Reads exported Parquet files (`data/parquet/`), the local `VintageStore`, and the fiscal
calendar to generate a self-contained static website in `site/` (zero JS framework deps)
with live nowcasts, historical accuracy tables, component & Kalman news waterfalls,
open-data CSV exports, and SVG social cards for LinkedIn / economic journalists.
"""

from __future__ import annotations

import html
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from semnal.config import CALENDAR_PATH, DB_PATH, PARQUET_DIR, REPO_ROOT
from semnal.models import explain_nowcast_move, nowcast_latest_gdp
from semnal.storage import VintageStore

DEFAULT_SITE_DIR = REPO_ROOT / "site"

_COMP_RO = {
    "food": "Alimentare",
    "nonfood_core": "Nealimentare (fără energie/comb.)",
    "services": "Servicii",
    "fuels": "Combustibili",
    "energy": "Energie (electricitate & gaze)",
}

_SERIES_RO = {
    "ins_retail_trade": "Comerț cu amănuntul (SA)",
    "ins_industrial_production": "Producție industrială (SA)",
    "ins_retail_nonfood": "Comerț nealimentar (SA)",
    "ins_construction": "Lucrări de construcții (SA)",
    "ins_exports_sa": "Exporturi bunuri (SA)",
    "ins_imports_sa": "Importuri bunuri (SA)",
    "ro_motor_trade_sa": "Comerț autovehicule (SA)",
    "ins_unemployment_rate": "Rata șomajului BIM",
    "ec_esi_ro": "Sentiment economic (ESI RO)",
    "ec_industry_confidence_ro": "Încredere industrie (EC)",
    "ec_services_confidence_ro": "Încredere servicii (EC)",
    "ec_retail_confidence_ro": "Încredere comerț (EC)",
    "ec_construction_confidence_ro": "Încredere construcții (EC)",
    "ec_esi_ea": "Sentiment Zona Euro (ESI EA)",
    "model_reestimation_and_gdp_lag": "Re-estimare & revizuire PIB anterior",
}


def _svg_line_chart(
    dates: list[str],
    actual: list[float | None],
    forecast: list[float],
    lo80: list[float],
    hi80: list[float],
    *,
    title: str,
    unit: str = "%",
    width: int = 620,
    height: int = 240,
) -> str:
    """Render an inline responsive SVG time-series chart with 80% fan band."""
    pad_l, pad_r, pad_t, pad_b = 46, 18, 28, 32
    cw = width - pad_l - pad_r
    ch = height - pad_t - pad_b

    all_vals = [v for v in actual if v is not None and np.isfinite(v)]
    all_vals.extend([v for v in forecast if np.isfinite(v)])
    all_vals.extend([v for v in lo80 if np.isfinite(v)])
    all_vals.extend([v for v in hi80 if np.isfinite(v)])
    y_min = min(all_vals)
    y_max = max(all_vals)
    margin = max(0.5, (y_max - y_min) * 0.12)
    y_lo, y_hi = y_min - margin, y_max + margin

    n = max(1, len(dates))

    def x_pos(i: int) -> float:
        return pad_l + (i / max(1, n - 1)) * cw

    def y_pos(v: float) -> float:
        return pad_t + ch - ((v - y_lo) / max(1e-6, y_hi - y_lo)) * ch

    grid_parts: list[str] = []
    for k in range(5):
        yv = y_lo + (y_hi - y_lo) * (k / 4.0)
        yp = y_pos(yv)
        grid_parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{yp + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b">{yv:.1f}{html.escape(unit)}</text>'
        )
    if y_lo < 0 < y_hi:
        yz = y_pos(0.0)
        grid_parts.append(
            f'<line x1="{pad_l}" y1="{yz:.1f}" x2="{width - pad_r}" y2="{yz:.1f}" '
            'stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1"/>'
        )

    upper_pts = [
        f"{x_pos(i):.1f},{y_pos(hi80[i]):.1f}" for i in range(n) if np.isfinite(hi80[i])
    ]
    lower_pts = [
        f"{x_pos(i):.1f},{y_pos(lo80[i]):.1f}"
        for i in range(n - 1, -1, -1)
        if np.isfinite(lo80[i])
    ]
    band_poly = ""
    if upper_pts and lower_pts:
        band_poly = (
            f'<polygon points="{" ".join(upper_pts + lower_pts)}" '
            'fill="#0f766e" fill-opacity="0.14"/>'
        )

    fcst_pts = " ".join(f"{x_pos(i):.1f},{y_pos(forecast[i]):.1f}" for i in range(n))
    act_pts = " ".join(
        f"{x_pos(i):.1f},{y_pos(actual[i]):.1f}"
        for i in range(n)
        if actual[i] is not None and np.isfinite(actual[i])
    )
    act_dots = "".join(
        f'<circle cx="{x_pos(i):.1f}" cy="{y_pos(actual[i]):.1f}" r="2.8" fill="#0f172a"/>'
        for i in range(n)
        if actual[i] is not None and np.isfinite(actual[i])
    )
    live_dot = (
        f'<circle cx="{x_pos(n - 1):.1f}" cy="{y_pos(forecast[-1]):.1f}" r="4.5" '
        'fill="#0f766e" stroke="#ffffff" stroke-width="1.5"/>'
    )

    tick_idx = sorted({0, n // 3, (2 * n) // 3, n - 1})
    x_labels = "".join(
        f'<text x="{x_pos(i):.1f}" y="{height - 8}" text-anchor="middle" '
        f'font-size="11" fill="#64748b">{html.escape(dates[i][:7])}</text>'
        for i in tick_idx
    )

    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" '
        f'aria-label="{html.escape(title)}">'
        f'<text x="{pad_l}" y="16" font-size="12" font-weight="600" fill="#334155">'
        f"{html.escape(title)}</text>"
        + "".join(grid_parts)
        + band_poly
        + f'<polyline fill="none" stroke="#0f766e" stroke-width="2.2" points="{fcst_pts}"/>'
        + f'<polyline fill="none" stroke="#0f172a" stroke-width="2" '
        f'stroke-dasharray="4,3" points="{act_pts}"/>'
        + act_dots
        + live_dot
        + x_labels
        + "</svg>"
    )


def _svg_bar_chart(
    items: list[tuple[str, float]],
    *,
    title: str,
    unit: str = "pp",
    width: int = 620,
    row_h: int = 32,
) -> str:
    """Horizontal diverging bar chart SVG for component contributions or Kalman news."""
    pad_l, pad_r, pad_t, pad_b = 215, 70, 30, 16
    height = pad_t + pad_b + max(1, len(items)) * row_h
    cw = width - pad_l - pad_r

    if not items:
        return (
            f'<svg viewBox="0 0 {width} 76" class="chart-svg">'
            f'<text x="16" y="42" font-size="13" fill="#64748b">'
            f"{html.escape(title)}: fără modificări semnificative în ultimele 7 zile."
            "</text></svg>"
        )

    max_abs = max(0.05, max(abs(v) for _, v in items)) * 1.15
    zero_x = pad_l + cw / 2.0

    parts = [
        f'<text x="12" y="18" font-size="12" font-weight="600" fill="#334155">'
        f"{html.escape(title)}</text>",
        f'<line x1="{zero_x:.1f}" y1="{pad_t}" x2="{zero_x:.1f}" '
        f'y2="{height - pad_b}" stroke="#94a3b8" stroke-width="1"/>',
    ]

    for idx, (label, val) in enumerate(items):
        cy = pad_t + idx * row_h + row_h / 2.0
        bar_w = (abs(val) / max_abs) * (cw / 2.0)
        bx = zero_x if val >= 0 else zero_x - bar_w
        color = "#b91c1c" if val > 0 else "#0f766e"
        val_x = (zero_x + bar_w + 6) if val >= 0 else (zero_x - bar_w - 6)
        anchor = "start" if val >= 0 else "end"
        parts.append(
            f'<text x="{pad_l - 10}" y="{cy + 4:.1f}" text-anchor="end" '
            f'font-size="12" fill="#1e293b">{html.escape(label)}</text>'
            f'<rect x="{bx:.1f}" y="{cy - 9:.1f}" width="{max(1.5, bar_w):.1f}" '
            f'height="18" rx="3" fill="{color}" fill-opacity="0.88"/>'
            f'<text x="{val_x:.1f}" y="{cy + 4:.1f}" text-anchor="{anchor}" '
            f'font-size="11.5" font-weight="600" fill="#0f172a">'
            f"{val:+.3f} {html.escape(unit)}</text>"
        )

    return f'<svg viewBox="0 0 {width} {height}" class="chart-svg">' + "".join(parts) + "</svg>"


def _render_social_card_svg(
    *,
    tag: str,
    headline: str,
    main_val: str,
    sub_val: str,
    interval_txt: str,
    move_txt: str,
    detail_rows: list[tuple[str, str]],
    footer: str,
) -> str:
    """Render a 1200x630 LinkedIn-ready SVG graphic card."""
    rows_svg = ""
    for i, (k, v) in enumerate(detail_rows[:5]):
        y = 330 + i * 44
        rows_svg += (
            f'<rect x="64" y="{y - 24}" width="1072" height="36" rx="6" fill="#1e293b"/>'
            f'<text x="84" y="{y}" font-family="Inter, system-ui, sans-serif" '
            f'font-size="20" fill="#cbd5e1">{html.escape(k)}</text>'
            f'<text x="1116" y="{y}" text-anchor="end" '
            'font-family="JetBrains Mono, monospace" font-size="20" font-weight="700" '
            f'fill="#f8fafc">{html.escape(v)}</text>'
        )

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630"',
        '     viewBox="0 0 1200 630">',
        '  <rect width="1200" height="630" fill="#0f172a"/>',
        '  <rect x="36" y="36" width="1128" height="558" rx="18"',
        '        fill="#111c33" stroke="#1e293b" stroke-width="2"/>',
        '  <text x="64" y="88" font-family="Inter, system-ui, sans-serif"',
        '        font-size="20" font-weight="700" fill="#2dd4bf"',
        f'        letter-spacing="1.5">SEMNAL • {html.escape(tag)}</text>',
        '  <text x="64" y="136" font-family="Inter, system-ui, sans-serif"',
        f'        font-size="34" font-weight="700" fill="#f8fafc">'
        f"{html.escape(headline)}</text>",
        '  <text x="64" y="232" font-family="Inter, system-ui, sans-serif"',
        f'        font-size="84" font-weight="800" fill="#ffffff">'
        f"{html.escape(main_val)}</text>",
        '  <text x="410" y="198" font-family="Inter, system-ui, sans-serif"',
        f'        font-size="24" font-weight="600" fill="#94a3b8">'
        f"{html.escape(sub_val)}</text>",
        '  <text x="410" y="234" font-family="Inter, system-ui, sans-serif"',
        f'        font-size="22" fill="#2dd4bf">{html.escape(interval_txt)}</text>',
        '  <text x="410" y="268" font-family="Inter, system-ui, sans-serif"',
        f'        font-size="20" fill="#cbd5e1">{html.escape(move_txt)}</text>',
        f"  {rows_svg}",
        '  <text x="64" y="566" font-family="Inter, system-ui, sans-serif"',
        f'        font-size="18" fill="#64748b">{html.escape(footer)}</text>',
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def _df_html_table(df: pd.DataFrame) -> str:
    ths = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    trs = []
    for row in df.itertuples(index=False, name=None):
        tds = "".join(f"<td>{html.escape(str(v))}</td>" for v in row)
        trs.append(f"<tr>{tds}</tr>")
    return (
        f'<div class="table-wrap"><table><thead><tr>{ths}</tr></thead>'
        f"<tbody>{''.join(trs)}</tbody></table></div>"
    )


def build_site(
    *,
    db_path: Path = DB_PATH,
    parquet_dir: Path = PARQUET_DIR,
    calendar_path: Path = CALENDAR_PATH,
    out_dir: Path = DEFAULT_SITE_DIR,
    as_of_date: date | None = None,
) -> Path:
    """Build the complete static site (`index.html`, SVG cards, CSV open-data exports)."""
    origin = as_of_date or date.today()
    out_dir.mkdir(parents=True, exist_ok=True)
    cards_dir = out_dir / "cards"
    data_dir = out_dir / "data"
    cards_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    inf_bt = pd.read_parquet(parquet_dir / "inflation_backtest.parquet")
    inf_sum = pd.read_parquet(parquet_dir / "inflation_summary.parquet")
    gdp_bt = pd.read_parquet(parquet_dir / "gdp_backtest.parquet")
    gdp_sum = pd.read_parquet(parquet_dir / "gdp_summary.parquet")
    nowcasts_df = (
        pd.read_parquet(parquet_dir / "nowcasts.parquet")
        if (parquet_dir / "nowcasts.parquet").exists()
        else pd.DataFrame()
    )

    with VintageStore(db_path) as store:
        cpi_curr, cpi_prev, cpi_comp_df, cpi_int = explain_nowcast_move(
            store, as_of_date=origin, backtest_preds=inf_bt
        )
        gdp_fcst, gdp_news_df, gdp_int = nowcast_latest_gdp(
            store, as_of_date=origin, backtest_preds=gdp_bt
        )
        last_cpi_yoy = float(store.latest("ins_cpi_yoy").iloc[-1])
        last_gdp_qoq = float(store.latest("ins_gdp_qoq_sa").iloc[-1])
        n_series = int(store.con.execute("SELECT count(*) FROM series").fetchone()[0])
        n_obs = int(store.con.execute("SELECT count(*) FROM observations").fetchone()[0])

    inf_bt.to_csv(data_dir / "inflation_backtest.csv", index=False)
    gdp_bt.to_csv(data_dir / "gdp_backtest.csv", index=False)
    if not nowcasts_df.empty:
        nowcasts_df.to_csv(data_dir / "nowcasts.csv", index=False)
    if calendar_path.exists():
        (data_dir / "administrative_measures.csv").write_text(
            calendar_path.read_text(encoding="utf-8"), encoding="utf-8"
        )

    cpi_t7 = inf_bt[
        (inf_bt["target_id"] == "ins_cpi_yoy") & (inf_bt["horizon_days"] == 7)
    ].tail(24)
    lo_y, hi_y = cpi_int["ins_cpi_yoy"]
    lo_m, hi_m = cpi_int["ins_cpi_mom"]
    svg_cpi_chart = _svg_line_chart(
        [str(p) for p in cpi_t7["period"]] + [str(cpi_curr.period)],
        [float(x) for x in cpi_t7["actual"]] + [None],
        [float(x) for x in cpi_t7["forecast"]] + [cpi_curr.cpi_yoy],
        [float(x) for x in cpi_t7["lower_80"]] + [lo_y],
        [float(x) for x in cpi_t7["upper_80"]] + [hi_y],
        title="Inflație IPC anuală (T-7 vs INS) + nowcast live (bandă 80%)",
    )

    gdp_t7 = gdp_bt[
        (gdp_bt["target_id"] == "ins_gdp_qoq_sa")
        & (gdp_bt["eval_target"] == "first_release")
        & (gdp_bt["horizon_days"] == 7)
        & (gdp_bt["model"] == "gdp_ensemble")
    ].tail(16)
    lo_gq, hi_gq = gdp_int["ins_gdp_qoq_sa"]
    lo_gy, hi_gy = gdp_int["ins_gdp_yoy_sa"]
    svg_gdp_chart = _svg_line_chart(
        [str(p) for p in gdp_t7["period"]] + [str(gdp_fcst.period)],
        [float(x) for x in gdp_t7["actual"]] + [None],
        [float(x) for x in gdp_t7["forecast"]] + [gdp_fcst.qoq_sa],
        [float(x) for x in gdp_t7["lower_80"]] + [lo_gq],
        [float(x) for x in gdp_t7["upper_80"]] + [hi_gq],
        title="PIB trimestrial q/q SA (Ansamblu T-7 vs semnal INS) + nowcast live",
    )

    cpi_contribs = [
        (_COMP_RO.get(r["component"], r["component"]), float(r["contrib_mom_pp"]))
        for _, r in cpi_comp_df.iterrows()
    ]
    svg_cpi_bars = _svg_bar_chart(
        cpi_contribs,
        title=f"Contribuții componente la IPC lunar ({cpi_curr.period.strftime('%Y-%m')})",
    )
    cpi_moves = [
        (_COMP_RO.get(r["component"], r["component"]), float(r["move_7d_pp"]))
        for _, r in cpi_comp_df.iterrows()
    ]
    svg_cpi_move = _svg_bar_chart(
        cpi_moves,
        title="Ce a mișcat estimarea IPC în ultimele 7 zile",
    )
    gdp_news_items = [
        (
            f"{_SERIES_RO.get(r['series_id'], r['series_id'])} ({str(r['month'])[:7]})",
            float(r["impact_qoq_pp"]),
        )
        for _, r in gdp_news_df.head(8).iterrows()
    ]
    svg_gdp_news = _svg_bar_chart(
        gdp_news_items,
        title="Ce a mișcat estimarea PIB (știri Kalman, ultimele 7 zile)",
    )

    cpi_sub = (
        f"IPC lunar: {cpi_curr.cpi_mom:+.2f}% | "
        f"Ultimul INS ({cpi_curr.last_cpi_period.strftime('%Y-%m')}): {last_cpi_yoy:.2f}%"
    )
    (cards_dir / "cpi_card.svg").write_text(
        _render_social_card_svg(
            tag=f"NOWCAST INFLAȚIE {cpi_curr.period.strftime('%Y-%m')}",
            headline=f"Estimare IPC anual (calculată la {cpi_curr.origin})",
            main_val=f"{cpi_curr.cpi_yoy:.2f}%",
            sub_val=cpi_sub,
            interval_txt=f"Interval 80%: {lo_y:.2f}% .. {hi_y:.2f}%",
            move_txt=f"Schimbare pe 7 zile: {cpi_curr.cpi_yoy - cpi_prev.cpi_yoy:+.2f} pp",
            detail_rows=[
                (
                    f"{_COMP_RO.get(r['component'], r['component'])} ({r['weight_pct']:.1f}% coș)",
                    f"{r['pred_mom_pct']:+.2f}% m/m  ({r['contrib_mom_pp']:+.3f} pp)",
                )
                for _, r in cpi_comp_df.iterrows()
            ],
            footer="semnal • Date deschise BNR, INS, Eurostat, CE, FAO, FRED • CC-BY 4.0",
        ),
        encoding="utf-8",
    )

    mq = gdp_fcst.model_preds_qoq
    mw = gdp_fcst.ensemble_weights
    gdp_sub = (
        f"Ritm anual: {gdp_fcst.yoy_sa:+.2f}% y/y SA | "
        f"Ultimul INS ({gdp_fcst.last_gdp_period.strftime('%Y-%m')}): {last_gdp_qoq:+.2f}%"
    )
    gdp_move = (
        f"Bridge {mq['bridge']:+.2f}% • DFM {mq['dfm']:+.2f}% • MIDAS {mq['midas']:+.2f}%"
    )
    (cards_dir / "gdp_card.svg").write_text(
        _render_social_card_svg(
            tag=f"NOWCAST PIB {gdp_fcst.period.strftime('%Y-%m')}",
            headline=f"Creștere economică trimestrială q/q SA (la {gdp_fcst.origin})",
            main_val=f"{gdp_fcst.qoq_sa:+.2f}%",
            sub_val=gdp_sub,
            interval_txt=f"Interval 80% q/q: {lo_gq:+.2f}% .. {hi_gq:+.2f}%",
            move_txt=gdp_move,
            detail_rows=[
                ("Bridge equations", f"{mq['bridge']:+.2f}%  (pondere {mw['bridge']:.2f})"),
                ("DFM + Filtru Kalman", f"{mq['dfm']:+.2f}%  (pondere {mw['dfm']:.2f})"),
                ("Almon MIDAS", f"{mq['midas']:+.2f}%  (pondere {mw['midas']:.2f})"),
            ],
            footer="semnal • Evaluat pe semnal INS și revizuit • CC-BY 4.0",
        ),
        encoding="utf-8",
    )

    inf_tbl = inf_sum[
        [
            "target_id",
            "horizon_days",
            "n_obs",
            "rmse",
            "rw_rmse",
            "ar1_rmse",
            "rel_rmse_vs_rw",
            "dm_p_vs_rw",
            "cov_80",
        ]
    ].copy()
    inf_tbl.columns = [
        "Țintă",
        "Orizont (T-zile)",
        "Luni",
        "RMSE Model",
        "RMSE RW",
        "RMSE AR(1)",
        "Rel vs RW",
        "DM p-val",
        "Acoperire 80%",
    ]
    for c in ("RMSE Model", "RMSE RW", "RMSE AR(1)", "Rel vs RW", "DM p-val", "Acoperire 80%"):
        inf_tbl[c] = inf_tbl[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "-")

    gdp_tbl = gdp_sum[
        (gdp_sum["model"].isin(["gdp_ensemble", "bridge", "dfm", "midas"]))
        & (gdp_sum["horizon_days"].isin([30, 14, 7]))
    ][
        [
            "target_id",
            "eval_target",
            "horizon_days",
            "model",
            "rmse",
            "rw_rmse",
            "hist_mean_rmse",
            "rel_rmse_vs_rw",
            "rel_rmse_vs_hm",
            "cov_80",
        ]
    ].copy()
    gdp_tbl.columns = [
        "Țintă",
        "Adevăr INS",
        "T-zile",
        "Model",
        "RMSE Model",
        "RMSE RW",
        "RMSE Medie",
        "Rel vs RW",
        "Rel vs Medie",
        "Acoperire 80%",
    ]
    for c in ("RMSE Model", "RMSE RW", "RMSE Medie", "Rel vs RW", "Rel vs Medie", "Acoperire 80%"):
        gdp_tbl[c] = gdp_tbl[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "-")

    now_cols = ["target_id", "period", "made_at", "model", "value", "lower_80", "upper_80"]
    now_tbl = (
        nowcasts_df.sort_values(["made_at", "target_id"], ascending=[False, True]).head(12)
        if not nowcasts_df.empty
        else pd.DataFrame(columns=now_cols)
    ).copy()
    if not now_tbl.empty:
        now_tbl = now_tbl[now_cols]
        for c in ("value", "lower_80", "upper_80"):
            now_tbl[c] = now_tbl[c].map(lambda x: f"{x:.2f}" if pd.notna(x) else "-")

    inf_html_tbl = _df_html_table(inf_tbl)
    gdp_html_tbl = _df_html_table(gdp_tbl)
    now_html_tbl = _df_html_table(now_tbl)

    cpi_p_str = html.escape(cpi_curr.period.strftime("%Y-%m"))
    gdp_p_str = html.escape(gdp_fcst.period.strftime("%Y-%m"))
    cpi_move_7d = cpi_curr.cpi_yoy - cpi_prev.cpi_yoy

    html_parts = [
        '<!doctype html><html lang="ro"><head><meta charset="utf-8"/>',
        '<meta name="viewport" content="width=device-width, initial-scale=1"/>',
        "<title>Semnal — Nowcasting macroeconomic România (IPC &amp; PIB)</title>",
        '<style>',
        ":root{--bg:#faf9f6;--surface:#fff;--ink:#0f172a;--muted:#475569;",
        "--border:#e2e8f0;--accent:#0f766e;--accent-soft:#ccfbf1;}",
        "*{box-sizing:border-box;}",
        "body{margin:0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;",
        "background:var(--bg);color:var(--ink);line-height:1.55;}",
        "header{border-bottom:1px solid var(--border);background:#0f172a;",
        "color:#f8fafc;padding:28px 20px;}",
        ".wrap{max-width:1120px;margin:0 auto;padding:0 20px;}",
        "header h1{margin:0 0 6px;font-size:28px;letter-spacing:-0.02em;}",
        "header p{margin:0;color:#cbd5e1;max-width:760px;font-size:15px;}",
        ".meta-bar{margin-top:12px;display:flex;flex-wrap:wrap;gap:10px;",
        "font-size:13px;color:#94a3b8;}",
        ".pill{background:#1e293b;color:#5eead4;padding:3px 10px;",
        "border-radius:999px;font-weight:600;}",
        "main{padding:28px 0 56px;}",
        "h2{font-size:21px;margin:36px 0 14px;border-bottom:1px solid var(--border);",
        "padding-bottom:6px;}",
        ".grid-2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:20px;}",
        ".card{background:var(--surface);border:1px solid var(--border);border-radius:12px;",
        "padding:22px;box-shadow:0 1px 2px rgba(15,23,42,0.04);}",
        ".kicker{font-size:12px;font-weight:700;text-transform:uppercase;",
        "letter-spacing:0.06em;color:var(--accent);}",
        ".big-num{font-size:42px;font-weight:800;letter-spacing:-0.03em;margin:6px 0;}",
        ".sub-metric{font-size:14px;color:var(--muted);margin:4px 0;}",
        ".band{display:inline-block;margin-top:8px;padding:3px 9px;",
        "background:var(--accent-soft);color:#115e59;border-radius:6px;",
        "font-size:13px;font-weight:600;}",
        ".chart-svg{width:100%;height:auto;display:block;margin-top:14px;",
        "background:#fcfcfd;border:1px solid #f1f5f9;border-radius:8px;}",
        ".actions{margin-top:14px;display:flex;flex-wrap:wrap;gap:10px;}",
        ".btn{display:inline-block;padding:6px 12px;font-size:13px;font-weight:600;",
        "border-radius:6px;border:1px solid var(--border);color:var(--ink);",
        "text-decoration:none;background:#f8fafc;}",
        ".btn:hover{background:#f1f5f9;}",
        ".table-wrap{overflow-x:auto;background:var(--surface);border:1px solid var(--border);",
        "border-radius:10px;}",
        "table{width:100%;border-collapse:collapse;font-size:13px;}",
        "th,td{padding:9px 12px;text-align:left;border-bottom:1px solid var(--border);",
        "white-space:nowrap;}",
        "th{background:#f8fafc;font-weight:600;color:#334155;}",
        "tr:last-child td{border-bottom:none;}",
        ".method-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));",
        "gap:16px;}",
        "footer{border-top:1px solid var(--border);padding:24px 20px;",
        "font-size:13px;color:var(--muted);}",
        "</style></head><body>",
        '<header><div class="wrap">',
        "<h1>Semnal — Nowcasting macroeconomic pentru România</h1>",
        "<p>Estimări săptămânale pentru inflația (IPC) și creșterea PIB-ului, ",
        "construite din surse oficiale cu stocare point-in-time (fără look-ahead).</p>",
        '<div class="meta-bar">',
        f'<span class="pill">Actualizat la {html.escape(str(origin))}</span>',
        f"<span>{n_series} serii verificate • {n_obs:,} observații</span>",
        f"<span>Ultimul IPC INS: {html.escape(str(cpi_curr.last_cpi_period))} "
        f"({last_cpi_yoy:.2f}%)</span>",
        f"<span>Ultimul PIB INS: {html.escape(str(gdp_fcst.last_gdp_period))} "
        f"({last_gdp_qoq:+.2f}% q/q)</span>",
        "</div></div></header>",
        '<main class="wrap"><section class="grid-2">',
        '<article class="card">',
        f'<div class="kicker">Nowcast Inflație IPC • {cpi_p_str}</div>',
        f'<div class="big-num">{cpi_curr.cpi_yoy:.2f}% '
        '<span style="font-size:18px;font-weight:600;color:#475569;">y/y</span></div>',
        f'<div class="sub-metric">Ritm lunar: <strong>{cpi_curr.cpi_mom:+.2f}% m/m</strong> '
        f"(interval 80%: {lo_m:+.2f}% .. {hi_m:+.2f}%)</div>",
        f'<div class="sub-metric">Variație 7 zile: <strong>{cpi_move_7d:+.2f} pp</strong></div>',
        f'<div class="band">Interval empiric 80% y/y: {lo_y:.2f}% .. {hi_y:.2f}%</div>',
        svg_cpi_chart,
        '<div class="actions">',
        '<a class="btn" href="cards/cpi_card.svg" target="_blank">Card grafic IPC (SVG)</a>',
        '<a class="btn" href="data/inflation_backtest.csv">Backtest IPC (CSV)</a>',
        "</div></article>",
        '<article class="card">',
        f'<div class="kicker">Nowcast PIB • {gdp_p_str}</div>',
        f'<div class="big-num">{gdp_fcst.qoq_sa:+.2f}% '
        '<span style="font-size:18px;font-weight:600;color:#475569;">q/q SA</span></div>',
        f'<div class="sub-metric">Ritm anual: <strong>{gdp_fcst.yoy_sa:+.2f}% y/y SA</strong> '
        f"(interval 80%: {lo_gy:+.2f}% .. {hi_gy:+.2f}%)</div>",
        f'<div class="sub-metric">{html.escape(gdp_move)}</div>',
        f'<div class="band">Interval empiric 80% q/q: {lo_gq:+.2f}% .. {hi_gq:+.2f}%</div>',
        svg_gdp_chart,
        '<div class="actions">',
        '<a class="btn" href="cards/gdp_card.svg" target="_blank">Card grafic PIB (SVG)</a>',
        '<a class="btn" href="data/gdp_backtest.csv">Backtest PIB (CSV)</a>',
        "</div></article></section>",
        "<h2>Ce a mișcat estimarea</h2>",
        '<section class="grid-2">',
        f'<div class="card">{svg_cpi_bars}{svg_cpi_move}</div>',
        f'<div class="card">{svg_gdp_news}</div>',
        "</section>",
        "<h2>Tabloul public de acuratețe (out-of-sample 2016–2026)</h2>",
        '<p class="sub-metric">Evaluare strictă as_of(...): fiecare model intră ',
        "în produs doar dacă bate benchmark-urile (RMSE relativ &lt; 1.0).</p>",
        "<h3>Inflație IPC — Bottom-Up pe 5 componente + calendar fiscal</h3>",
        inf_html_tbl,
        '<h3 style="margin-top:22px;">PIB — Bridge, MIDAS, DFM Kalman și Ansamblu</h3>',
        gdp_html_tbl,
        "<h2>Istoricul public al estimărilor salvate (nowcasts.parquet)</h2>",
        now_html_tbl,
        "<h2>Metodologie &amp; Date deschise</h2>",
        '<div class="method-grid">',
        '<div class="card"><h3>Principiul vintage</h3><p class="sub-metric">',
        "Revizuirile PIB sunt salvate ca rânduri distincte cu vintage_date; seriile fără ",
        "arhivă de revizuiri primesc decalajul calendaristic real.</p></div>",
        '<div class="card"><h3>Inflație bottom-up</h3><p class="sub-metric">',
        "Modelăm separat alimentele, combustibilii, energia, mărfurile nealimentare ",
        'și serviciile cu șocuri fiscale din <a href="data/administrative_measures.csv">',
        "calendarul oficial</a>.</p></div>",
        '<div class="card"><h3>Date deschise (CC-BY 4.0)</h3><p class="sub-metric">',
        'Descarcă <a href="data/nowcasts.csv">nowcasts.csv</a>, ',
        '<a href="data/inflation_backtest.csv">inflation_backtest.csv</a> și ',
        '<a href="data/gdp_backtest.csv">gdp_backtest.csv</a>.</p></div>',
        "</div></main>",
        '<footer><div class="wrap">Semnal • Cod MIT • Date CC-BY 4.0 • ',
        '<a href="https://github.com/cosmin1108/Semnal">GitHub cosmin1108/Semnal</a>',
        "</div></footer></body></html>",
    ]
    index_path = out_dir / "index.html"
    index_path.write_text("\n".join(html_parts), encoding="utf-8")
    return index_path
