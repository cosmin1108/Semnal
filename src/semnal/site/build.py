"""Static site and shareable card generator for Semnal.

Reads exported Parquet files (`data/parquet/`), the local `VintageStore`, and the fiscal
calendar to generate a self-contained static website in `site/` (zero external JS deps)
with interactive nowcast charts, HTML component & Kalman news breakdowns, readable
out-of-sample accuracy tables, open-data CSV exports, and LinkedIn-ready SVG cards.
"""

from __future__ import annotations

import html
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from semnal.config import CALENDAR_PATH, DB_PATH, PARQUET_DIR, REPO_ROOT
from semnal.models import explain_nowcast_move, nowcast_latest_gdp
from semnal.storage import VintageStore

DEFAULT_SITE_DIR = REPO_ROOT / "site"

_MONTHS_RO = (
    "",
    "ianuarie",
    "februarie",
    "martie",
    "aprilie",
    "mai",
    "iunie",
    "iulie",
    "august",
    "septembrie",
    "octombrie",
    "noiembrie",
    "decembrie",
)

_MONTHS_SHORT_RO = (
    "",
    "ian",
    "feb",
    "mar",
    "apr",
    "mai",
    "iun",
    "iul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
)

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

_TARGET_RO = {
    "ins_cpi_yoy": "Inflație anuală (an/an)",
    "ins_cpi_mom": "Inflație lunară (m/m)",
    "ins_gdp_qoq_sa": "PIB trimestrial (t/t SA)",
    "ins_gdp_yoy_sa": "PIB anual (an/an SA)",
    "cpi_yoy": "Inflație anuală (an/an)",
    "cpi_mom": "Inflație lunară (m/m)",
    "gdp_qoq_sa": "PIB trimestrial (t/t SA)",
    "gdp_yoy_sa": "PIB anual (an/an SA)",
}

_EVAL_RO = {
    "first_release": "Semnal INS (prima estimare)",
    "latest": "Date finale revizuite",
}

_MODEL_RO = {
    "bottom_up_ridge": "Ridge 5 componente",
    "gdp_ensemble": "Ansamblu Semnal",
    "bridge": "Bridge",
    "dfm": "DFM Kalman",
    "midas": "Almon MIDAS",
}


def _to_date(val: object) -> date:
    if isinstance(val, date):
        return val
    return pd.Timestamp(str(val)).date()


def _fmt_month_ro(val: object, *, short: bool = False) -> str:
    d = _to_date(val)
    if short:
        return f"{_MONTHS_SHORT_RO[d.month]} '{d.year % 100:02d}"
    return f"{_MONTHS_RO[d.month]} {d.year}"


def _fmt_quarter_ro(val: object, *, short: bool = False) -> str:
    d = _to_date(val)
    q = (d.month - 1) // 3 + 1
    if short:
        return f"T{q} '{d.year % 100:02d}"
    return f"T{q} {d.year}"


def _fmt_date_ro(val: object) -> str:
    d = _to_date(val)
    return f"{d.day} {_MONTHS_SHORT_RO[d.month]} {d.year}"


def _svg_line_chart(
    chart_id: str,
    labels_short: list[str],
    labels_full: list[str],
    actual: list[float | None],
    forecast: list[float],
    lo80: list[float],
    hi80: list[float],
    *,
    unit: str = "%",
    accent: str = "#0f766e",
    width: int = 640,
    height: int = 250,
) -> str:
    """Render an interactive inline SVG line chart with 80% fan band and hover targets."""
    pad_l, pad_r, pad_t, pad_b = 50, 18, 18, 34
    cw = width - pad_l - pad_r
    ch = height - pad_t - pad_b

    all_vals = [v for v in actual if v is not None and np.isfinite(v)]
    all_vals.extend([v for v in forecast if np.isfinite(v)])
    all_vals.extend([v for v in lo80 if np.isfinite(v)])
    all_vals.extend([v for v in hi80 if np.isfinite(v)])
    y_min = min(all_vals)
    y_max = max(all_vals)
    margin = max(0.4, (y_max - y_min) * 0.14)
    y_lo, y_hi = y_min - margin, y_max + margin

    n = max(1, len(labels_short))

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
            'stroke="#e5e1d8" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#6b7280">{yv:.1f}{html.escape(unit)}</text>'
        )
    if y_lo < 0 < y_hi:
        yz = y_pos(0.0)
        grid_parts.append(
            f'<line x1="{pad_l}" y1="{yz:.1f}" x2="{width - pad_r}" y2="{yz:.1f}" '
            'stroke="#9ca3af" stroke-dasharray="4,3" stroke-width="1.2"/>'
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
            f'fill="{accent}" fill-opacity="0.11"/>'
        )

    base_y = pad_t + ch
    area_pts = (
        f"{x_pos(0):.1f},{base_y:.1f} "
        + " ".join(f"{x_pos(i):.1f},{y_pos(forecast[i]):.1f}" for i in range(n))
        + f" {x_pos(n - 1):.1f},{base_y:.1f}"
    )
    fcst_pts = " ".join(f"{x_pos(i):.1f},{y_pos(forecast[i]):.1f}" for i in range(n))
    act_pts = " ".join(
        f"{x_pos(i):.1f},{y_pos(actual[i]):.1f}"
        for i in range(n)
        if actual[i] is not None and np.isfinite(actual[i])
    )
    act_dots = "".join(
        f'<circle cx="{x_pos(i):.1f}" cy="{y_pos(actual[i]):.1f}" r="3" '
        'fill="#0b192c" stroke="#ffffff" stroke-width="1"/>'
        for i in range(n)
        if actual[i] is not None and np.isfinite(actual[i])
    )
    lx, ly = x_pos(n - 1), y_pos(forecast[-1])
    live_dot = (
        f'<circle class="live-halo" cx="{lx:.1f}" cy="{ly:.1f}" r="9" '
        f'fill="{accent}" fill-opacity="0.26"/>'
        f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="5.2" '
        f'fill="{accent}" stroke="#ffffff" stroke-width="2"/>'
    )

    step = max(1, (n - 1) // 4)
    tick_idx = sorted({*range(0, n, step), n - 1})
    if len(tick_idx) >= 2 and (tick_idx[-1] - tick_idx[-2]) < max(2, n // 8):
        tick_idx.pop(-2)
    x_labels = "".join(
        f'<text x="{x_pos(i):.1f}" y="{height - 9}" text-anchor="middle" '
        f'font-size="11" fill="#6b7280">{html.escape(labels_short[i])}</text>'
        for i in tick_idx
    )

    slice_w = cw / max(1, n - 1) if n > 1 else cw
    hit_rects = "".join(
        f'<rect class="pt-hit" data-chart="{html.escape(chart_id)}" data-idx="{i}" '
        f'x="{max(pad_l, x_pos(i) - slice_w / 2):.1f}" y="{pad_t}" '
        f'width="{slice_w:.1f}" height="{ch}" fill="transparent"/>'
        for i in range(n)
    )

    payload = [
        {
            "label": labels_full[i],
            "fcst": round(float(forecast[i]), 2),
            "act": (
                None
                if actual[i] is None or not np.isfinite(actual[i])
                else round(float(actual[i]), 2)
            ),
            "lo": round(float(lo80[i]), 2),
            "hi": round(float(hi80[i]), 2),
            "x": round(x_pos(i), 1),
            "y": round(y_pos(forecast[i]), 1),
            "isLive": i == n - 1,
        }
        for i in range(n)
    ]

    grad_id = f"grad-{html.escape(chart_id)}"
    return (
        f'<div class="chart-wrap" data-chart-wrap="{html.escape(chart_id)}">'
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img">'
        "<defs>"
        f'<linearGradient id="{grad_id}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{accent}" stop-opacity="0.18"/>'
        f'<stop offset="100%" stop-color="{accent}" stop-opacity="0.0"/>'
        "</linearGradient>"
        "</defs>"
        + "".join(grid_parts)
        + f'<polygon points="{area_pts}" fill="url(#{grad_id})"/>'
        + band_poly
        + f'<polyline fill="none" stroke="{accent}" stroke-width="2.6" points="{fcst_pts}"/>'
        + f'<polyline fill="none" stroke="#0b192c" stroke-width="2" '
        f'stroke-dasharray="4,3" points="{act_pts}"/>'
        + act_dots
        + live_dot
        + f'<line class="hover-line" x1="0" y1="{pad_t}" x2="0" y2="{pad_t + ch}" '
        f'stroke="{accent}" stroke-width="1.2" stroke-dasharray="3,2" visibility="hidden"/>'
        + f'<circle class="hover-dot" cx="0" cy="0" r="5" fill="{accent}" '
        'stroke="#ffffff" stroke-width="2" visibility="hidden"/>'
        + x_labels
        + hit_rects
        + "</svg>"
        + f'<div class="chart-tooltip" id="tip-{html.escape(chart_id)}"></div>'
        + f'<script type="application/json" id="data-{html.escape(chart_id)}">'
        + json.dumps(payload, ensure_ascii=False)
        + "</script></div>"
    )


def _html_div_rows(
    items: list[tuple[str, str, float]],
    *,
    unit: str = "pp",
    empty_msg: str = "Fără modificări semnificative în ultimele 7 zile.",
) -> str:
    """Render crisp, unclipped HTML diverging bar rows around a central 0 axis."""
    if not items:
        return f'<p class="empty-note">{html.escape(empty_msg)}</p>'

    max_abs = max(0.05, max(abs(v) for _, _, v in items))
    rows: list[str] = []
    for label, meta, val in items:
        pct = min(100.0, (abs(val) / max_abs) * 100.0)
        is_pos = val > 0.0005
        is_neg = val < -0.0005
        cls = "pos" if is_pos else ("neg" if is_neg else "flat")
        left_w = f"{pct:.1f}%" if is_neg else "0%"
        right_w = f"{pct:.1f}%" if is_pos else "0%"
        meta_html = f'<span class="row-meta">{html.escape(meta)}</span>' if meta else ""
        rows.append(
            '<div class="div-row">'
            '<div class="div-head">'
            f'<span class="div-label">{html.escape(label)}{meta_html}</span>'
            f'<span class="div-val {cls}">{val:+.3f} {html.escape(unit)}</span>'
            "</div>"
            '<div class="div-track">'
            '<div class="div-half left">'
            f'<div class="div-fill neg" data-target-w="{left_w}" style="width:0%"></div>'
            "</div>"
            '<div class="div-zero"></div>'
            '<div class="div-half right">'
            f'<div class="div-fill pos" data-target-w="{right_w}" style="width:0%"></div>'
            "</div></div></div>"
        )
    return '<div class="div-list">' + "".join(rows) + "</div>"


def _render_social_card_svg(
    *,
    tag: str,
    headline: str,
    main_val: str,
    main_unit: str,
    sub_val: str,
    interval_txt: str,
    move_txt: str,
    detail_rows: list[tuple[str, str, float]],
    footer: str,
    accent: str = "#2dd4bf",
) -> str:
    """Render a 1200x630 LinkedIn-ready SVG card with gradient canvas and inline bars."""
    max_abs = max([0.05] + [abs(v) for _, _, v in detail_rows[:5]])
    rows_svg = ""
    for i, (k, v, mag) in enumerate(detail_rows[:5]):
        y = 342 + i * 44
        bar_w = min(210.0, (abs(mag) / max_abs) * 210.0)
        bar_fill = "#fb7185" if mag > 0 else "#2dd4bf"
        rows_svg += (
            f'<rect x="64" y="{y - 25}" width="1072" height="36" rx="8" '
            'fill="#16294a" fill-opacity="0.9"/>'
            f'<text x="84" y="{y}" font-family="Plus Jakarta Sans, Inter, sans-serif" '
            f'font-size="19" fill="#e2e8f0">{html.escape(k)}</text>'
            f'<rect x="620" y="{y - 14}" width="210" height="8" rx="4" fill="#091529"/>'
            f'<rect x="620" y="{y - 14}" width="{max(4.0, bar_w):.1f}" height="8" rx="4" '
            f'fill="{bar_fill}"/>'
            f'<text x="1116" y="{y}" text-anchor="end" '
            'font-family="JetBrains Mono, ui-monospace, monospace" font-size="19" '
            f'font-weight="700" fill="#f8fafc">{html.escape(v)}</text>'
        )

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630"',
        '     viewBox="0 0 1200 630">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#071324"/>',
        '      <stop offset="100%" stop-color="#102544"/>',
        "    </linearGradient>",
        "  </defs>",
        '  <rect width="1200" height="630" fill="url(#bgGrad)"/>',
        f'  <circle cx="1060" cy="110" r="190" fill="{accent}" fill-opacity="0.10"/>',
        '  <rect x="34" y="34" width="1132" height="562" rx="18"',
        '        fill="#0d1d36" fill-opacity="0.86" stroke="#223b66" stroke-width="1.5"/>',
        f'  <rect x="34" y="34" width="1132" height="6" rx="3" fill="{accent}"/>',
        '  <text x="64" y="84" font-family="Plus Jakarta Sans, Inter, sans-serif"',
        f'        font-size="18" font-weight="800" fill="{accent}"',
        f'        letter-spacing="1.6">SEMNAL • {html.escape(tag)}</text>',
        '  <text x="64" y="130" font-family="Plus Jakarta Sans, Inter, sans-serif"',
        f'        font-size="32" font-weight="700" fill="#f8fafc">'
        f"{html.escape(headline)}</text>",
        '  <text x="64" y="230" font-family="Plus Jakarta Sans, Inter, sans-serif"',
        f'        font-size="78" font-weight="800" fill="#ffffff">'
        f"{html.escape(main_val)}</text>",
        '  <text x="64" y="264" font-family="Plus Jakarta Sans, Inter, sans-serif"',
        f'        font-size="19" font-weight="600" fill="#94a3b8">'
        f"{html.escape(main_unit)}</text>",
        '  <line x1="420" y1="164" x2="420" y2="276" stroke="#243b61" stroke-width="2"/>',
        '  <text x="452" y="190" font-family="Plus Jakarta Sans, Inter, sans-serif"',
        f'        font-size="22" font-weight="600" fill="#e2e8f0">'
        f"{html.escape(sub_val)}</text>",
        '  <text x="452" y="228" font-family="Plus Jakarta Sans, Inter, sans-serif"',
        f'        font-size="21" font-weight="700" fill="{accent}">'
        f"{html.escape(interval_txt)}</text>",
        '  <text x="452" y="264" font-family="Plus Jakarta Sans, Inter, sans-serif"',
        f'        font-size="19" fill="#cbd5e1">{html.escape(move_txt)}</text>',
        f"  {rows_svg}",
        '  <text x="64" y="574" font-family="Plus Jakarta Sans, Inter, sans-serif"',
        f'        font-size="17" fill="#64748b">{html.escape(footer)}</text>',
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def _badge_rel(val: object) -> str:
    if pd.isna(val):
        return "-"
    num = float(val)
    txt = f"{num:.3f}×"
    if num < 1.0:
        return f'<span class="badge-good">{txt}</span>'
    return f'<span class="badge-warn">{txt}</span>'


def _badge_dm(val: object) -> str:
    if pd.isna(val):
        return "-"
    num = float(val)
    if num < 0.05:
        return f'<span class="badge-good">{num:.3f} ★</span>'
    return f"{num:.3f}"


def _df_html_table(
    headers: list[str],
    rows_html: list[list[str]],
    *,
    highlight_rows: set[int] | None = None,
    row_attrs: list[str] | None = None,
    table_id: str = "",
) -> str:
    ths = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs: list[str] = []
    hi = highlight_rows or set()
    for idx, cells in enumerate(rows_html):
        cls = ' class="row-hi"' if idx in hi else ""
        extra = f" {row_attrs[idx]}" if row_attrs and idx < len(row_attrs) else ""
        tds = "".join(f"<td>{c}</td>" for c in cells)
        trs.append(f"<tr{cls}{extra}>{tds}</tr>")
    id_attr = f' id="{html.escape(table_id)}"' if table_id else ""
    return (
        f'<div class="table-wrap"><table{id_attr}><thead><tr>{ths}</tr></thead>'
        f"<tbody>{''.join(trs)}</tbody></table></div>"
    )


def _metric_summary_cards(inf_sum: pd.DataFrame, gdp_sum: pd.DataFrame) -> str:
    cards: list[str] = []
    for tid, label in (
        ("ins_cpi_yoy", "Inflație anuală (T-7 zile)"),
        ("ins_cpi_mom", "Inflație lunară (T-7 zile)"),
    ):
        sub = inf_sum[(inf_sum["target_id"] == tid) & (inf_sum["horizon_days"] == 7)]
        if sub.empty:
            continue
        r = sub.iloc[0]
        rel = float(r["rel_rmse_vs_rw"])
        pct_gain = (1.0 - rel) * 100.0
        gain_txt = (
            f"Cu {pct_gain:.0f}% eroare mai mică vs. Random Walk"
            if pct_gain > 0
            else f"{rel:.2f}× față de Random Walk"
        )
        cards.append(
            '<div class="kpi-mini">'
            f'<div class="kpi-mini-k">{label}</div>'
            f'<div class="kpi-mini-v">{float(r["rmse"]):.2f} pp '
            '<span>RMSE</span></div>'
            f'<div class="kpi-mini-s">{gain_txt} · Acoperire 80%: '
            f'{float(r["cov_80"]) * 100:.0f}%</div>'
            "</div>"
        )

    gsub = gdp_sum[
        (gdp_sum["target_id"] == "ins_gdp_qoq_sa")
        & (gdp_sum["eval_target"] == "first_release")
        & (gdp_sum["horizon_days"] == 7)
        & (gdp_sum["model"] == "gdp_ensemble")
    ]
    if not gsub.empty:
        r = gsub.iloc[0]
        rel = float(r["rel_rmse_vs_rw"])
        pct_gain = (1.0 - rel) * 100.0
        gain_txt = (
            f"Cu {pct_gain:.0f}% eroare mai mică vs. Random Walk"
            if pct_gain > 0
            else f"{rel:.2f}× față de Random Walk"
        )
        cards.append(
            '<div class="kpi-mini">'
            '<div class="kpi-mini-k">PIB trimestrial Ansamblu (T-7 zile)</div>'
            f'<div class="kpi-mini-v">{float(r["rmse"]):.2f} pp <span>RMSE</span></div>'
            f'<div class="kpi-mini-s">{gain_txt} · Acoperire 80%: '
            f'{float(r["cov_80"]) * 100:.0f}%</div>'
            "</div>"
        )
    return '<div class="grid-3">' + "".join(cards) + "</div>"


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
    cpi_periods = list(cpi_t7["period"]) + [cpi_curr.period]
    svg_cpi_chart = _svg_line_chart(
        "cpi",
        [_fmt_month_ro(p, short=True) for p in cpi_periods],
        [_fmt_month_ro(p).capitalize() for p in cpi_periods],
        [float(x) for x in cpi_t7["actual"]] + [None],
        [float(x) for x in cpi_t7["forecast"]] + [cpi_curr.cpi_yoy],
        [float(x) for x in cpi_t7["lower_80"]] + [lo_y],
        [float(x) for x in cpi_t7["upper_80"]] + [hi_y],
        accent="#d97706",
    )

    gdp_t7 = gdp_bt[
        (gdp_bt["target_id"] == "ins_gdp_qoq_sa")
        & (gdp_bt["eval_target"] == "first_release")
        & (gdp_bt["horizon_days"] == 7)
        & (gdp_bt["model"] == "gdp_ensemble")
    ].tail(16)
    lo_gq, hi_gq = gdp_int["ins_gdp_qoq_sa"]
    lo_gy, hi_gy = gdp_int["ins_gdp_yoy_sa"]
    gdp_periods = list(gdp_t7["period"]) + [gdp_fcst.period]
    svg_gdp_chart = _svg_line_chart(
        "gdp",
        [_fmt_quarter_ro(p, short=True) for p in gdp_periods],
        [_fmt_quarter_ro(p) for p in gdp_periods],
        [float(x) for x in gdp_t7["actual"]] + [None],
        [float(x) for x in gdp_t7["forecast"]] + [gdp_fcst.qoq_sa],
        [float(x) for x in gdp_t7["lower_80"]] + [lo_gq],
        [float(x) for x in gdp_t7["upper_80"]] + [hi_gq],
        accent="#2563eb",
    )

    cpi_contrib_html = _html_div_rows(
        [
            (
                _COMP_RO.get(r["component"], r["component"]),
                f"{r['weight_pct']:.1f}% coș · {r['pred_mom_pct']:+.2f}% m/m",
                float(r["contrib_mom_pp"]),
            )
            for _, r in cpi_comp_df.iterrows()
        ]
    )
    cpi_move_html = _html_div_rows(
        [
            (
                _COMP_RO.get(r["component"], r["component"]),
                "",
                float(r["move_7d_pp"]),
            )
            for _, r in cpi_comp_df.iterrows()
        ]
    )
    gdp_news_html = _html_div_rows(
        [
            (
                _SERIES_RO.get(r["series_id"], r["series_id"]),
                _fmt_month_ro(r["month"], short=True),
                float(r["impact_qoq_pp"]),
            )
            for _, r in gdp_news_df.head(8).iterrows()
        ],
        empty_msg="Nu au apărut date lunare noi pentru PIB în ultimele 7 zile.",
    )
    gdp_news_net = float(gdp_news_df["impact_qoq_pp"].sum()) if not gdp_news_df.empty else 0.0

    cpi_period_ro = _fmt_month_ro(cpi_curr.period)
    cpi_last_ro = _fmt_month_ro(cpi_curr.last_cpi_period, short=True)
    gdp_period_ro = _fmt_quarter_ro(gdp_fcst.period)
    gdp_last_ro = _fmt_quarter_ro(gdp_fcst.last_gdp_period)
    cpi_move_7d = cpi_curr.cpi_yoy - cpi_prev.cpi_yoy
    cpi_vs_ins = cpi_curr.cpi_yoy - last_cpi_yoy

    if cpi_vs_ins > 0.05:
        cpi_delta_pill = (
            f"▲ +{cpi_vs_ins:.2f} pp față de ultimul INS ({cpi_last_ro}: {last_cpi_yoy:.2f}%)"
        )
        cpi_delta_cls = "delta-up"
    elif cpi_vs_ins < -0.05:
        cpi_delta_pill = (
            f"▼ {cpi_vs_ins:.2f} pp față de ultimul INS ({cpi_last_ro}: {last_cpi_yoy:.2f}%)"
        )
        cpi_delta_cls = "delta-down"
    else:
        cpi_delta_pill = f"● Aproape neschimbată vs. INS ({cpi_last_ro}: {last_cpi_yoy:.2f}%)"
        cpi_delta_cls = "delta-flat"

    cpi_sub = (
        f"Ritm lunar: {cpi_curr.cpi_mom:+.2f}% | Ultimul INS ({cpi_last_ro}): {last_cpi_yoy:.2f}%"
    )
    (cards_dir / "cpi_card.svg").write_text(
        _render_social_card_svg(
            tag=f"NOWCAST INFLAȚIE • {cpi_period_ro.upper()}",
            headline=f"Estimare IPC anual (calculată la {_fmt_date_ro(cpi_curr.origin)})",
            main_val=f"{cpi_curr.cpi_yoy:.2f}%",
            main_unit="ritm anual (an/an)",
            sub_val=cpi_sub,
            interval_txt=f"Interval plauzibil 80%: {lo_y:.2f}% – {hi_y:.2f}%",
            move_txt=f"Schimbare pe 7 zile: {cpi_move_7d:+.2f} pp",
            detail_rows=[
                (
                    f"{_COMP_RO.get(r['component'], r['component'])} ({r['weight_pct']:.1f}%)",
                    f"{r['pred_mom_pct']:+.2f}% m/m  ({r['contrib_mom_pp']:+.3f} pp)",
                    float(r["contrib_mom_pp"]),
                )
                for _, r in cpi_comp_df.iterrows()
            ],
            footer="semnal.github.io • BNR, INS, Eurostat, CE, FAO, FRED • CC-BY 4.0",
            accent="#f59e0b",
        ),
        encoding="utf-8",
    )

    mq = gdp_fcst.model_preds_qoq
    mw = gdp_fcst.ensemble_weights
    gdp_sub = (
        f"Ritm anual: {gdp_fcst.yoy_sa:+.2f}% an/an | "
        f"Ultimul INS ({gdp_last_ro}): {last_gdp_qoq:+.2f}% t/t"
    )
    gdp_weights_txt = (
        f"DFM {mw['dfm']*100:.0f}% · Bridge {mw['bridge']*100:.0f}% · MIDAS {mw['midas']*100:.0f}%"
    )
    gdp_move_txt = (
        f"Bridge {mq['bridge']:+.2f}% · DFM {mq['dfm']:+.2f}% · MIDAS {mq['midas']:+.2f}%"
    )
    (cards_dir / "gdp_card.svg").write_text(
        _render_social_card_svg(
            tag=f"NOWCAST PIB • {gdp_period_ro.upper()}",
            headline=f"Creștere PIB trimestrială t/t SA (la {_fmt_date_ro(gdp_fcst.origin)})",
            main_val=f"{gdp_fcst.qoq_sa:+.2f}%",
            main_unit="trimestrial ajustat sezonier",
            sub_val=gdp_sub,
            interval_txt=f"Interval plauzibil 80% t/t: {lo_gq:+.2f}% – {hi_gq:+.2f}%",
            move_txt=gdp_move_txt,
            detail_rows=[
                (
                    f"DFM + Filtru Kalman (pondere {mw['dfm']*100:.0f}%)",
                    f"{mq['dfm']:+.2f}% t/t",
                    float(mq["dfm"]),
                ),
                (
                    f"Bridge Equations (pondere {mw['bridge']*100:.0f}%)",
                    f"{mq['bridge']:+.2f}% t/t",
                    float(mq["bridge"]),
                ),
                (
                    f"Almon Exponential MIDAS (pondere {mw['midas']*100:.0f}%)",
                    f"{mq['midas']:+.2f}% t/t",
                    float(mq["midas"]),
                ),
            ],
            footer="semnal • Evaluat pe semnal INS și revizuit • CC-BY 4.0",
            accent="#38bdf8",
        ),
        encoding="utf-8",
    )

    inf_rows: list[list[str]] = []
    for _, r in inf_sum.iterrows():
        inf_rows.append(
            [
                html.escape(_TARGET_RO.get(r["target_id"], str(r["target_id"]))),
                f"T-{int(r['horizon_days'])} zile",
                str(int(r["n_obs"])),
                f"<strong>{float(r['rmse']):.3f} pp</strong>",
                f"{float(r['rw_rmse']):.3f} pp",
                f"{float(r['ar1_rmse']):.3f} pp",
                _badge_rel(r["rel_rmse_vs_rw"]),
                _badge_dm(r["dm_p_vs_rw"]),
                f"{float(r['cov_80']) * 100:.1f}%",
            ]
        )
    inf_html_tbl = _df_html_table(
        [
            "Indicator",
            "Moment estimare",
            "Luni evaluate",
            "Eroare model (RMSE)",
            "Random Walk",
            "AR(1)",
            "Vs. Random Walk",
            "Test DM (p-val)",
            "Acoperire 80%",
        ],
        inf_rows,
    )

    gdp_sub = gdp_sum[
        (gdp_sum["model"].isin(["gdp_ensemble", "bridge", "dfm", "midas"]))
        & (gdp_sum["horizon_days"].isin([30, 14, 7]))
    ].reset_index(drop=True)
    gdp_rows: list[list[str]] = []
    gdp_hi: set[int] = set()
    gdp_attrs: list[str] = []
    for idx, r in gdp_sub.iterrows():
        if r["model"] == "gdp_ensemble":
            gdp_hi.add(int(idx))
        gdp_attrs.append(
            f'data-model="{html.escape(str(r["model"]))}" '
            f'data-horizon="{int(r["horizon_days"])}"'
        )
        gdp_rows.append(
            [
                html.escape(_TARGET_RO.get(r["target_id"], str(r["target_id"]))),
                html.escape(_EVAL_RO.get(r["eval_target"], str(r["eval_target"]))),
                f"T-{int(r['horizon_days'])} zile",
                f"<strong>{html.escape(_MODEL_RO.get(r['model'], str(r['model'])))}</strong>"
                if r["model"] == "gdp_ensemble"
                else html.escape(_MODEL_RO.get(r["model"], str(r["model"]))),
                f"<strong>{float(r['rmse']):.3f} pp</strong>",
                f"{float(r['rw_rmse']):.3f} pp",
                f"{float(r['hist_mean_rmse']):.3f} pp",
                _badge_rel(r["rel_rmse_vs_rw"]),
                _badge_rel(r["rel_rmse_vs_hm"]),
                f"{float(r['cov_80']) * 100:.1f}%",
            ]
        )
    gdp_html_tbl = _df_html_table(
        [
            "Indicator",
            "Tip adevăr INS",
            "Moment",
            "Model",
            "Eroare model (RMSE)",
            "Random Walk",
            "Medie istorică",
            "Vs. RW",
            "Vs. Medie",
            "Acoperire 80%",
        ],
        gdp_rows,
        highlight_rows=gdp_hi,
        row_attrs=gdp_attrs,
        table_id="gdp-acc-table",
    )

    now_rows: list[list[str]] = []
    if not nowcasts_df.empty:
        sub_now = nowcasts_df.sort_values(
            ["made_at", "target_id"], ascending=[False, True]
        ).head(12)
        for _, r in sub_now.iterrows():
            tid = str(r["target_id"])
            p_fmt = (
                _fmt_quarter_ro(r["period"])
                if "gdp" in tid
                else _fmt_month_ro(r["period"])
            )
            lo_s = f"{float(r['lower_80']):.2f}%" if pd.notna(r["lower_80"]) else "-"
            hi_s = f"{float(r['upper_80']):.2f}%" if pd.notna(r["upper_80"]) else "-"
            tag_cls = "tag-gdp" if "gdp" in tid else "tag-cpi"
            tag_lbl = html.escape(_TARGET_RO.get(tid, tid))
            now_rows.append(
                [
                    f'<span class="ind-tag {tag_cls}">{tag_lbl}</span>',
                    html.escape(p_fmt),
                    html.escape(_fmt_date_ro(r["made_at"])),
                    html.escape(_MODEL_RO.get(str(r["model"]), str(r["model"]))),
                    f"<strong>{float(r['value']):.2f}%</strong>",
                    f"{lo_s} – {hi_s}",
                ]
            )
    now_html_tbl = _df_html_table(
        ["Indicator", "Perioadă țintă", "Calculat la", "Model", "Estimare", "Interval 80%"],
        now_rows,
    )

    cpi_mom_note = (
        f"Prețurile lunare sunt estimate să urce cu {cpi_curr.cpi_mom:+.2f}% "
        "față de luna anterioară."
        if cpi_curr.cpi_mom >= 0.05
        else (
            f"Prețurile lunare sunt estimate să coboare ușor ({cpi_curr.cpi_mom:+.2f}% "
            "față de luna anterioară)."
            if cpi_curr.cpi_mom <= -0.05
            else f"Prețurile lunare rămân aproape stabile ({cpi_curr.cpi_mom:+.2f}% m/m)."
        )
    )
    gdp_note = (
        "Economia continuă să crească moderat trimestru-pe-trimestru, "
        "confirmată de toate cele 3 modele."
        if gdp_fcst.qoq_sa >= 0.1
        else (
            "Indicatorii lunari sugerează o stagnare sau ușoară contracție trimestrială."
            if gdp_fcst.qoq_sa <= -0.1
            else "Indicatorii lunari indică o evoluție aproape stagnantă trimestru-pe-trimestru."
        )
    )

    html_doc = f"""<!doctype html>
<html lang="ro">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Semnal — Nowcasting macroeconomic pentru România (IPC &amp; PIB)</title>
  <link rel="preconnect" href="https://fonts.googleapis.com"/>
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
  <link
    href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&amp;display=swap"
    rel="stylesheet"/>
  <link
    href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&amp;display=swap"
    rel="stylesheet"/>
  <style>
    :root {{
      --bg: #f4f1ea;
      --surface: #ffffff;
      --surface-alt: #f9f7f2;
      --navy: #071324;
      --navy-soft: #102544;
      --ink: #0f172a;
      --muted: #475569;
      --subtle: #64748b;
      --border: #e3ded4;
      --teal: #0f766e;
      --teal-soft: #e6f6f4;
      --amber: #d97706;
      --amber-soft: #fef3c7;
      --cobalt: #2563eb;
      --cobalt-soft: #eff6ff;
      --coral: #e11d48;
      --coral-soft: #fff1f2;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      background:
        radial-gradient(900px 420px at 10% 0%, rgba(217, 119, 6, 0.045), transparent 60%),
        radial-gradient(900px 420px at 90% 8%, rgba(37, 99, 235, 0.055), transparent 60%),
        var(--bg);
      color: var(--ink);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }}
    @keyframes pulseRing {{
      0% {{ transform: scale(0.95); opacity: 0.7; }}
      70% {{ transform: scale(1.6); opacity: 0; }}
      100% {{ transform: scale(1.6); opacity: 0; }}
    }}
    @keyframes riseIn {{
      from {{ opacity: 0; transform: translateY(14px); }}
      to {{ opacity: 1; transform: translateY(0); }}
    }}
    .live-halo {{
      transform-box: fill-box;
      transform-origin: center;
      animation: pulseRing 2.4s cubic-bezier(0.2, 0.6, 0.3, 1) infinite;
    }}
    .wrap {{ max-width: 1200px; margin: 0 auto; padding: 0 22px; }}
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 30;
      background: rgba(7, 19, 36, 0.92);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid rgba(255, 255, 255, 0.09);
    }}
    .topbar-inner {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      min-height: 56px;
    }}
    .brand {{
      color: #ffffff;
      font-weight: 800;
      font-size: 16.5px;
      letter-spacing: -0.02em;
      text-decoration: none;
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .brand-dot {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: #2dd4bf;
      position: relative;
      box-shadow: 0 0 12px rgba(45, 212, 191, 0.75);
    }}
    .brand-dot::after {{
      content: "";
      position: absolute;
      inset: -3px;
      border-radius: 50%;
      border: 2px solid #2dd4bf;
      animation: pulseRing 2.2s ease-out infinite;
    }}
    .nav-links {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}
    .nav-links a {{
      color: #cbd5e1;
      text-decoration: none;
      font-size: 13.5px;
      font-weight: 600;
      padding: 6px 11px;
      border-radius: 8px;
      transition: background 0.18s ease, color 0.18s ease;
    }}
    .nav-links a:hover {{
      color: #ffffff;
      background: rgba(255, 255, 255, 0.09);
    }}
    header.hero {{
      position: relative;
      overflow: hidden;
      background:
        radial-gradient(620px 320px at 86% 20%, rgba(37, 99, 235, 0.25), transparent 70%),
        radial-gradient(520px 260px at 14% 85%, rgba(217, 119, 6, 0.16), transparent 70%),
        linear-gradient(135deg, #06101f 0%, #0d213f 56%, #122d4e 100%);
      color: #f8fafc;
      padding: 40px 0 42px;
      border-bottom: 1px solid #1e355b;
    }}
    header.hero::before {{
      content: "";
      position: absolute;
      inset: 0;
      background-image: radial-gradient(rgba(255, 255, 255, 0.08) 1px, transparent 1px);
      background-size: 24px 24px;
      pointer-events: none;
    }}
    header.hero .wrap {{ position: relative; z-index: 1; }}
    .hero-eyebrow {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: #5eead4;
      margin-bottom: 10px;
    }}
    header.hero h1 {{
      margin: 0 0 10px;
      font-size: clamp(26px, 3.2vw, 38px);
      font-weight: 800;
      letter-spacing: -0.03em;
      line-height: 1.15;
    }}
    header.hero p {{
      margin: 0;
      color: #cbd5e1;
      max-width: 760px;
      font-size: 16px;
    }}
    .meta-bar {{
      margin-top: 20px;
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      font-size: 13px;
      color: #e2e8f0;
      align-items: center;
    }}
    .meta-chip {{
      background: rgba(16, 37, 68, 0.78);
      border: 1px solid rgba(148, 163, 184, 0.22);
      padding: 6px 13px;
      border-radius: 999px;
      backdrop-filter: blur(6px);
    }}
    .meta-chip.live {{
      background: rgba(45, 212, 191, 0.16);
      border-color: rgba(45, 212, 191, 0.45);
      color: #5eead4;
      font-weight: 700;
    }}
    .brief-strip {{
      margin: -16px auto 28px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 4px solid var(--teal);
      border-radius: 14px;
      padding: 16px 20px;
      box-shadow: 0 10px 26px rgba(7, 19, 36, 0.06);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      position: relative;
      z-index: 5;
      animation: riseIn 0.45s ease both;
    }}
    .brief-title {{
      font-size: 12px;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--teal);
      margin-bottom: 3px;
    }}
    .brief-text {{
      margin: 0;
      font-size: 15px;
      color: var(--ink);
      font-weight: 500;
    }}
    .hl-amber {{
      background: var(--amber-soft);
      color: #92400e;
      padding: 1px 7px;
      border-radius: 6px;
      font-weight: 700;
    }}
    .hl-cobalt {{
      background: var(--cobalt-soft);
      color: #1e40af;
      padding: 1px 7px;
      border-radius: 6px;
      font-weight: 700;
    }}
    main {{ padding: 28px 0 64px; }}
    section {{ margin-bottom: 44px; }}
    .section-head {{
      margin-bottom: 16px;
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      justify-content: space-between;
      gap: 8px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 10px;
    }}
    .section-head h2 {{
      margin: 0;
      font-size: 22px;
      font-weight: 750;
      letter-spacing: -0.02em;
    }}
    .section-sub {{
      margin: 0;
      color: var(--muted);
      font-size: 14px;
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
      gap: 22px;
    }}
    .grid-3 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 18px;
    }}
    .card {{
      position: relative;
      overflow: hidden;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 24px;
      box-shadow: 0 3px 12px rgba(7, 19, 36, 0.04);
      display: flex;
      flex-direction: column;
      transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
      animation: riseIn 0.55s ease both;
    }}
    .card:hover {{
      transform: translateY(-3px);
      box-shadow: 0 14px 30px rgba(7, 19, 36, 0.08);
      border-color: #d2ccc0;
    }}
    .card-ipc::before, .card-gdp::before {{
      content: "";
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      height: 4px;
    }}
    .card-ipc::before {{ background: linear-gradient(90deg, #d97706, #e11d48); }}
    .card-gdp::before {{ background: linear-gradient(90deg, #2563eb, #0d9488); }}
    .card-top {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 10px;
    }}
    .kicker {{
      font-size: 12px;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--teal);
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }}
    .card-ipc .kicker {{ color: var(--amber); }}
    .card-gdp .kicker {{ color: var(--cobalt); }}
    .model-tag {{
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
      background: var(--surface-alt);
      border: 1px solid var(--border);
      padding: 2px 9px;
      border-radius: 999px;
    }}
    .hero-val-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      gap: 10px;
      margin: 2px 0 8px;
    }}
    .big-num {{
      font-size: 46px;
      font-weight: 800;
      letter-spacing: -0.035em;
      line-height: 1.05;
      font-variant-numeric: tabular-nums;
      color: var(--navy);
    }}
    .big-unit {{
      font-size: 16px;
      font-weight: 600;
      color: var(--muted);
    }}
    .delta-pill {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 6px;
      font-size: 13px;
      font-weight: 600;
      margin-bottom: 10px;
      align-self: flex-start;
    }}
    .delta-up {{ background: var(--coral-soft); color: var(--coral); }}
    .delta-down {{ background: var(--teal-soft); color: var(--teal); }}
    .delta-flat {{ background: var(--surface-alt); color: var(--muted); }}
    .plain-note {{
      margin: 0 0 16px;
      font-size: 14.5px;
      color: var(--muted);
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 16px;
    }}
    .kpi-cell {{
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
    }}
    .kpi-label {{
      font-size: 11.5px;
      color: var(--subtle);
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    .kpi-val {{
      font-size: 15px;
      font-weight: 700;
      color: var(--ink);
      margin-top: 2px;
      font-variant-numeric: tabular-nums;
    }}
    .chart-legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 12.5px;
      color: var(--muted);
      margin-bottom: 6px;
      align-items: center;
    }}
    .leg-item {{ display: inline-flex; align-items: center; gap: 6px; }}
    .sw-line {{ width: 16px; height: 3px; background: var(--teal); border-radius: 2px; }}
    .sw-dash {{
      width: 16px;
      height: 0;
      border-top: 2px dashed var(--navy);
    }}
    .sw-band {{
      width: 14px;
      height: 10px;
      background: rgba(15, 118, 110, 0.18);
      border-radius: 2px;
    }}
    .chart-wrap {{ position: relative; }}
    .chart-svg {{
      width: 100%;
      height: auto;
      display: block;
      background: #fcfbf8;
      border: 1px solid var(--border);
      border-radius: 10px;
      cursor: crosshair;
    }}
    .chart-tooltip {{
      position: absolute;
      pointer-events: none;
      display: none;
      background: rgba(11, 25, 44, 0.96);
      color: #f8fafc;
      padding: 8px 11px;
      border-radius: 8px;
      font-size: 12.5px;
      line-height: 1.45;
      box-shadow: 0 8px 20px rgba(0, 0, 0, 0.22);
      z-index: 20;
      min-width: 175px;
      font-variant-numeric: tabular-nums;
    }}
    .chart-hint {{
      margin-top: 6px;
      font-size: 12px;
      color: var(--subtle);
    }}
    .actions {{
      margin-top: auto;
      padding-top: 14px;
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }}
    .btn {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 8px 14px;
      font-size: 13px;
      font-weight: 600;
      border-radius: 9px;
      border: 1px solid var(--border);
      color: var(--ink);
      text-decoration: none;
      background: var(--surface-alt);
      transition: transform 0.15s ease, background 0.15s ease, box-shadow 0.15s ease;
    }}
    .btn:hover {{ background: #eeeae1; transform: translateY(-1px); }}
    .btn-primary {{
      background: var(--navy);
      color: #ffffff;
      border-color: var(--navy);
      box-shadow: 0 3px 10px rgba(7, 19, 36, 0.15);
    }}
    .btn-primary:hover {{
      background: var(--navy-soft);
      box-shadow: 0 6px 14px rgba(7, 19, 36, 0.22);
    }}
    .card-title {{
      margin: 0 0 4px;
      font-size: 16.5px;
      font-weight: 750;
      color: var(--navy);
    }}
    .card-desc {{
      margin: 0 0 16px;
      font-size: 13.5px;
      color: var(--muted);
    }}
    .div-list {{ display: flex; flex-direction: column; gap: 13px; }}
    .div-row {{ display: flex; flex-direction: column; gap: 5px; }}
    .div-head {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 10px;
      font-size: 13.5px;
    }}
    .div-label {{ font-weight: 600; color: var(--ink); }}
    .row-meta {{
      display: inline-block;
      margin-left: 6px;
      font-weight: 500;
      font-size: 12px;
      color: var(--subtle);
    }}
    .div-val {{
      font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 13px;
      font-weight: 700;
      white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }}
    .div-val.pos {{ color: var(--coral); }}
    .div-val.neg {{ color: var(--teal); }}
    .div-val.flat {{ color: var(--subtle); }}
    .div-track {{
      display: flex;
      align-items: center;
      height: 11px;
      background: #efece4;
      border-radius: 999px;
      overflow: hidden;
    }}
    .div-half {{
      flex: 1;
      height: 100%;
      display: flex;
      align-items: center;
    }}
    .div-half.left {{ justify-content: flex-end; }}
    .div-half.right {{ justify-content: flex-start; }}
    .div-zero {{ width: 2px; height: 100%; background: #94a3b8; flex-shrink: 0; }}
    .div-fill {{
      height: 100%;
      border-radius: 999px;
      transition: width 0.75s cubic-bezier(0.22, 1, 0.36, 1);
    }}
    .div-fill.pos {{ background: linear-gradient(90deg, #f43f5e, #be123c); }}
    .div-fill.neg {{ background: linear-gradient(90deg, #0d9488, #14b8a6); }}
    .ind-tag {{
      display: inline-block;
      padding: 2px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
    }}
    .tag-cpi {{ background: var(--amber-soft); color: #92400e; }}
    .tag-gdp {{ background: var(--cobalt-soft); color: #1e40af; }}
    .filter-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin: 26px 0 10px;
    }}
    .filter-row .subhead {{ margin: 0; }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .pill-btn {{
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      font-family: inherit;
      transition: all 0.15s ease;
    }}
    .pill-btn:hover {{ background: var(--surface-alt); color: var(--ink); }}
    .pill-btn.active {{
      background: var(--navy);
      color: #ffffff;
      border-color: var(--navy);
    }}
    .card-foot-note {{
      margin-top: auto;
      padding-top: 14px;
      border-top: 1px dashed var(--border);
      font-size: 13px;
      color: var(--muted);
    }}
    .empty-note {{ color: var(--subtle); font-size: 14px; margin: 8px 0; }}
    .kpi-mini {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
    }}
    .kpi-mini-k {{
      font-size: 12.5px;
      font-weight: 700;
      color: var(--teal);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .kpi-mini-v {{
      font-size: 28px;
      font-weight: 800;
      color: var(--navy);
      margin: 4px 0;
      font-variant-numeric: tabular-nums;
    }}
    .kpi-mini-v span {{ font-size: 14px; font-weight: 600; color: var(--subtle); }}
    .kpi-mini-s {{ font-size: 13.5px; color: var(--muted); }}
    .subhead {{ margin: 26px 0 10px; font-size: 17px; font-weight: 700; color: var(--navy); }}
    .glossary {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 16px;
      font-size: 13px;
      color: var(--muted);
      margin: 16px 0 6px;
    }}
    .table-wrap {{
      overflow-x: auto;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13.5px;
      font-variant-numeric: tabular-nums;
    }}
    th, td {{
      padding: 10px 14px;
      text-align: left;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    th {{
      background: var(--surface-alt);
      font-weight: 700;
      font-size: 12.5px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    tr:last-child td {{ border-bottom: none; }}
    tr.row-hi td {{ background: #f0fdfa; }}
    .badge-good {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      background: var(--teal-soft);
      color: var(--teal);
    }}
    .badge-warn {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      background: var(--amber-soft);
      color: #92400e;
    }}
    footer {{
      border-top: 1px solid var(--border);
      background: var(--surface);
      padding: 26px 0;
      font-size: 13.5px;
      color: var(--muted);
    }}
    @media (max-width: 680px) {{
      .grid-2 {{ grid-template-columns: 1fr; }}
      .kpi-grid {{ grid-template-columns: 1fr; }}
      .nav-links {{ display: none; }}
    }}
  </style>
</head>
<body>
  <nav class="topbar">
    <div class="wrap topbar-inner">
      <a class="brand" href="#top"><span class="brand-dot"></span>Semnal România</a>
      <div class="nav-links">
        <a href="#live">Estimări live</a>
        <a href="#drivers">Ce mișcă estimarea</a>
        <a href="#accuracy">Acuratețe</a>
        <a href="#history">Istoric</a>
        <a href="#method">Metodologie &amp; Date</a>
      </div>
    </div>
  </nav>

  <header class="hero" id="top">
    <div class="wrap">
      <div class="hero-eyebrow">Inteligență macroeconomică deschisă · România</div>
      <h1>Semnal — Nowcasting macroeconomic pentru România</h1>
      <p>Estimări în timp real pentru inflație (IPC) și creșterea economiei (PIB) înainte de
      comunicatele oficiale INS, construite cu date point-in-time fără bias retroactiv.</p>
      <div class="meta-bar">
        <span class="meta-chip live">LIVE · Actualizat la {_fmt_date_ro(origin)}</span>
        <span class="meta-chip">{n_series} serii verificate · {n_obs:,} observații</span>
        <span class="meta-chip">Ultimul IPC INS ({cpi_last_ro}): {last_cpi_yoy:.2f}% an/an</span>
        <span class="meta-chip">Ultimul PIB INS ({gdp_last_ro}): {last_gdp_qoq:+.2f}% t/t</span>
      </div>
    </div>
  </header>

  <main class="wrap">
    <div class="brief-strip">
      <div>
        <div class="brief-title">Pe scurt azi ({_fmt_date_ro(origin)})</div>
        <p class="brief-text">
          Pentru <strong>{html.escape(cpi_period_ro)}</strong>, Semnal indică o inflație de
          <span class="hl-amber">{cpi_curr.cpi_yoy:.2f}% an/an</span>
          ({cpi_vs_ins:+.2f} pp vs. INS {cpi_last_ro}), iar pentru
          <strong>{html.escape(gdp_period_ro)}</strong> o creștere PIB de
          <span class="hl-cobalt">{gdp_fcst.qoq_sa:+.2f}% t/t</span>
          ({gdp_fcst.yoy_sa:+.2f}% an/an).
        </p>
      </div>
    </div>

    <section id="live">
      <div class="section-head">
        <h2>Estimări live înaintea comunicatelor INS</h2>
        <p class="section-sub">Fiecare estimare include banda de incertitudine empirică 80%.</p>
      </div>
      <div class="grid-2">
        <article class="card card-ipc">
          <div class="card-top">
            <span class="kicker">Inflație IPC · {html.escape(cpi_period_ro)}</span>
            <span class="model-tag">Ridge 5 componente</span>
          </div>
          <div class="hero-val-row">
            <span class="big-num">{cpi_curr.cpi_yoy:.2f}%</span>
            <span class="big-unit">ritm anual (an/an)</span>
          </div>
          <div class="delta-pill {cpi_delta_cls}">{html.escape(cpi_delta_pill)}</div>
          <p class="plain-note">{html.escape(cpi_mom_note)}</p>
          <div class="kpi-grid">
            <div class="kpi-cell">
              <div class="kpi-label">Ritm lunar (m/m)</div>
              <div class="kpi-val">{cpi_curr.cpi_mom:+.2f}%</div>
            </div>
            <div class="kpi-cell">
              <div class="kpi-label">Interval 80% an/an</div>
              <div class="kpi-val">{lo_y:.2f}% – {hi_y:.2f}%</div>
            </div>
            <div class="kpi-cell">
              <div class="kpi-label">Schimbare în 7 zile</div>
              <div class="kpi-val">{cpi_move_7d:+.2f} pp</div>
            </div>
            <div class="kpi-cell">
              <div class="kpi-label">Interval 80% lunar</div>
              <div class="kpi-val">{lo_m:+.2f}% – {hi_m:+.2f}%</div>
            </div>
          </div>
          <div class="chart-legend">
            <span class="leg-item">
              <span class="sw-line" style="background:#d97706;"></span>Estimare Semnal (T-7)
            </span>
            <span class="leg-item"><span class="sw-dash"></span>Realizat INS</span>
            <span class="leg-item">
              <span class="sw-band" style="background:rgba(217,119,6,0.2);"></span>Interval 80%
            </span>
          </div>
          {svg_cpi_chart}
          <div class="chart-hint">Mișcă cursorul (sau atinge graficul) pentru valorile lunare.</div>
          <div class="actions">
            <a class="btn btn-primary" href="cards/cpi_card.svg" target="_blank">
              Card LinkedIn IPC
            </a>
            <a class="btn" href="data/inflation_backtest.csv">Descarcă backtest (CSV)</a>
          </div>
        </article>

        <article class="card card-gdp">
          <div class="card-top">
            <span class="kicker">Creștere PIB · {html.escape(gdp_period_ro)}</span>
            <span class="model-tag">Ansamblu 3 modele</span>
          </div>
          <div class="hero-val-row">
            <span class="big-num">{gdp_fcst.qoq_sa:+.2f}%</span>
            <span class="big-unit">trimestrial (t/t SA)</span>
          </div>
          <div class="delta-pill delta-down">
            Ritm anual echivalent: {gdp_fcst.yoy_sa:+.2f}% an/an SA
          </div>
          <p class="plain-note">{html.escape(gdp_note)}</p>
          <div class="kpi-grid">
            <div class="kpi-cell">
              <div class="kpi-label">Interval 80% t/t</div>
              <div class="kpi-val">{lo_gq:+.2f}% – {hi_gq:+.2f}%</div>
            </div>
            <div class="kpi-cell">
              <div class="kpi-label">Interval 80% an/an</div>
              <div class="kpi-val">{lo_gy:+.2f}% – {hi_gy:+.2f}%</div>
            </div>
            <div class="kpi-cell">
              <div class="kpi-label">Modele (t/t)</div>
              <div class="kpi-val">DFM {mq['dfm']:+.2f}% · Bridge {mq['bridge']:+.2f}%</div>
            </div>
            <div class="kpi-cell">
              <div class="kpi-label">Ponderi ansamblu</div>
              <div class="kpi-val">{html.escape(gdp_weights_txt)}</div>
            </div>
          </div>
          <div class="chart-legend">
            <span class="leg-item">
              <span class="sw-line" style="background:#2563eb;"></span>Ansamblu Semnal (T-7)
            </span>
            <span class="leg-item"><span class="sw-dash"></span>Semnal INS</span>
            <span class="leg-item">
              <span class="sw-band" style="background:rgba(37,99,235,0.18);"></span>Interval 80%
            </span>
          </div>
          {svg_gdp_chart}
          <div class="chart-hint">
            Mișcă cursorul (sau atinge graficul) pentru valorile trimestriale.
          </div>
          <div class="actions">
            <a class="btn btn-primary" href="cards/gdp_card.svg" target="_blank">
              Card LinkedIn PIB
            </a>
            <a class="btn" href="data/gdp_backtest.csv">Descarcă backtest (CSV)</a>
          </div>
        </article>
      </div>
    </section>

    <section id="drivers">
      <div class="section-head">
        <h2>De ce estimează modelul asta?</h2>
        <p class="section-sub">
          Roșu = împinge estimarea în sus · Verde = trage estimarea în jos.
        </p>
      </div>
      <div class="grid-3">
        <article class="card">
          <h3 class="card-title">Structura inflației lunare ({html.escape(cpi_period_ro)})</h3>
          <p class="card-desc">
            Contribuția fiecărui coș la ritmul lunar estimat de {cpi_curr.cpi_mom:+.2f}%.
          </p>
          {cpi_contrib_html}
          <div class="card-foot-note">
            Total estimat m/m: <strong>{cpi_curr.cpi_mom:+.2f}%</strong>
          </div>
        </article>

        <article class="card">
          <h3 class="card-title">Ce a mișcat IPC în ultimele 7 zile</h3>
          <p class="card-desc">
            Efectul datelor noi (carburanți, curs, energie, așteptări) asupra estimării anuale.
          </p>
          {cpi_move_html}
          <div class="card-foot-note">
            Variație netă 7 zile: <strong>{cpi_move_7d:+.2f} pp</strong>
          </div>
        </article>

        <article class="card">
          <h3 class="card-title">Știri PIB în ultimele 7 zile</h3>
          <p class="card-desc">
            Impactul seriilor lunare noi asupra factorului Kalman pentru
            {html.escape(gdp_period_ro)}.
          </p>
          {gdp_news_html}
          <div class="card-foot-note">
            Impact net Kalman: <strong>{gdp_news_net:+.3f} pp</strong> ·
            MIDAS: <strong>{mq['midas']:+.2f}%</strong>
          </div>
        </article>
      </div>
    </section>

    <section id="accuracy">
      <div class="section-head">
        <h2>Cât de precis este Semnal? (out-of-sample 2016–2026)</h2>
        <p class="section-sub">
          Evaluare strictă cu date disponibile la momentul estimării (fără look-ahead).
        </p>
      </div>
      {_metric_summary_cards(inf_sum, gdp_sum)}
      <div class="glossary">
        <strong>Cum citești tabelul:</strong>
        <strong>RMSE</strong> = eroarea medie în puncte procentuale (mai mic = mai bine) ·
        <strong>Vs. Random Walk &lt; 1.00×</strong> = bate prognoza naivă (ultimul INS) ·
        <strong>★</strong> = diferență statistic semnificativă (Diebold-Mariano, p &lt; 0.05).
      </div>
      <h3 class="subhead">Inflație IPC — model pe 5 componente + calendar fiscal</h3>
      {inf_html_tbl}
      <div class="filter-row">
        <h3 class="subhead">PIB — Bridge, Almon MIDAS, DFM Kalman și Ansamblu</h3>
        <div class="pills" id="gdp-filters">
          <button type="button" class="pill-btn active" data-filter="all">Toate</button>
          <button type="button" class="pill-btn" data-filter="ensemble">Doar Ansamblu</button>
          <button type="button" class="pill-btn" data-filter="t7">Doar T-7 zile</button>
        </div>
      </div>
      {gdp_html_tbl}
    </section>

    <section id="history">
      <div class="section-head">
        <h2>Istoric public al estimărilor salvate</h2>
        <p class="section-sub">
          Arhivă timestampată din <code>nowcasts.parquet</code> pentru verificare retroactivă.
        </p>
      </div>
      {now_html_tbl}
    </section>

    <section id="method">
      <div class="section-head">
        <h2>Metodologie &amp; Date deschise</h2>
        <p class="section-sub">
          Cod deschis (MIT) și date publice (CC-BY 4.0) actualizate săptămânal.
        </p>
      </div>
      <div class="grid-3">
        <div class="card">
          <h3 class="card-title">Fără „privit în viitor” (Vintage)</h3>
          <p class="card-desc">
            Revizuirile PIB sunt păstrate cu data exactă a publicării. Seriile fără arhivă
            de revizuiri primesc automat decalajul calendaristic real.
          </p>
        </div>
        <div class="card">
          <h3 class="card-title">Calendar fiscal explicit</h3>
          <p class="card-desc">
            Modificările de TVA, accize la carburanți și plafoane la energie sunt separate
            de inflația de bază folosind
            <a href="data/administrative_measures.csv">calendarul de măsuri</a>.
          </p>
        </div>
        <div class="card">
          <h3 class="card-title">Date deschise (CSV)</h3>
          <p class="card-desc">
            <a href="data/nowcasts.csv">nowcasts.csv</a> ·
            <a href="data/inflation_backtest.csv">inflation_backtest.csv</a> ·
            <a href="data/gdp_backtest.csv">gdp_backtest.csv</a> ·
            <a href="data/administrative_measures.csv">administrative_measures.csv</a>
          </p>
        </div>
      </div>
    </section>
  </main>

  <footer>
    <div class="wrap">
      Semnal România • Cod MIT • Date CC-BY 4.0 •
      <a href="https://github.com/cosmin1108/Semnal">GitHub cosmin1108/Semnal</a>
    </div>
  </footer>

  <script>
    (function () {{
      document.querySelectorAll('[data-chart-wrap]').forEach(function (wrap) {{
        var id = wrap.getAttribute('data-chart-wrap');
        var dataEl = document.getElementById('data-' + id);
        var tip = document.getElementById('tip-' + id);
        if (!dataEl || !tip) return;
        var pts = JSON.parse(dataEl.textContent);
        var svg = wrap.querySelector('svg');
        var hLine = svg.querySelector('.hover-line');
        var hDot = svg.querySelector('.hover-dot');

        function show(idx) {{
          var p = pts[idx];
          if (!p) return;
          hLine.setAttribute('x1', p.x);
          hLine.setAttribute('x2', p.x);
          hLine.setAttribute('visibility', 'visible');
          hDot.setAttribute('cx', p.x);
          hDot.setAttribute('cy', p.y);
          hDot.setAttribute('visibility', 'visible');

          var actLine = p.act === null
            ? 'Realizat INS: <em>în așteptare</em>'
            : 'Realizat INS: <strong>' + p.act.toFixed(2) + '%</strong>';
          var title = p.isLive ? p.label + ' (Live)' : p.label;
          tip.innerHTML =
            '<div style="font-weight:700;margin-bottom:3px;">' + title + '</div>' +
            '<div>Estimare: <strong>' + p.fcst.toFixed(2) + '%</strong></div>' +
            '<div>' + actLine + '</div>' +
            '<div style="color:#94a3b8;">Bandă 80%: ' +
            p.lo.toFixed(2) + '% .. ' + p.hi.toFixed(2) + '%</div>';

          var xPct = (p.x / 640) * 100;
          tip.style.display = 'block';
          tip.style.top = '12px';
          if (xPct > 58) {{
            tip.style.left = 'auto';
            tip.style.right = (100 - xPct + 3) + '%';
          }} else {{
            tip.style.right = 'auto';
            tip.style.left = (xPct + 3) + '%';
          }}
        }}

        function hide() {{
          hLine.setAttribute('visibility', 'hidden');
          hDot.setAttribute('visibility', 'hidden');
          tip.style.display = 'none';
        }}

        svg.querySelectorAll('.pt-hit').forEach(function (rect) {{
          var idx = parseInt(rect.getAttribute('data-idx'), 10);
          rect.addEventListener('mouseenter', function () {{ show(idx); }});
          rect.addEventListener('touchstart', function () {{ show(idx); }}, {{ passive: true }});
        }});
        svg.addEventListener('mouseleave', hide);
      }});

      var barFills = document.querySelectorAll('.div-fill[data-target-w]');
      function fillAll() {{
        barFills.forEach(function (el) {{
          el.style.width = el.getAttribute('data-target-w');
        }});
      }}
      if ('IntersectionObserver' in window) {{
        var obs = new IntersectionObserver(function (entries) {{
          entries.forEach(function (e) {{
            if (e.isIntersecting) {{
              e.target.querySelectorAll('.div-fill[data-target-w]').forEach(function (el) {{
                el.style.width = el.getAttribute('data-target-w');
              }});
              obs.unobserve(e.target);
            }}
          }});
        }}, {{ threshold: 0.15 }});
        document.querySelectorAll('.div-list').forEach(function (list) {{ obs.observe(list); }});
      }} else {{
        fillAll();
      }}

      var filterWrap = document.getElementById('gdp-filters');
      var gdpTable = document.getElementById('gdp-acc-table');
      if (filterWrap && gdpTable) {{
        filterWrap.querySelectorAll('.pill-btn').forEach(function (btn) {{
          btn.addEventListener('click', function () {{
            filterWrap.querySelectorAll('.pill-btn').forEach(function (b) {{
              b.classList.remove('active');
            }});
            btn.classList.add('active');
            var mode = btn.getAttribute('data-filter');
            gdpTable.querySelectorAll('tbody tr').forEach(function (tr) {{
              var m = tr.getAttribute('data-model');
              var h = tr.getAttribute('data-horizon');
              var visible = mode === 'all'
                || (mode === 'ensemble' && m === 'gdp_ensemble')
                || (mode === 't7' && h === '7');
              tr.style.display = visible ? '' : 'none';
            }});
          }});
        }});
      }}
    }})();
  </script>
</body>
</html>
"""

    index_path = out_dir / "index.html"
    index_path.write_text(html_doc, encoding="utf-8")
    return index_path
