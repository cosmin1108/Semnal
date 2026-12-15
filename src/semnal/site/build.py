"""Static site and shareable SVG/PNG card generator for Semnal.

Reads exported Parquet files (`data/parquet/`), the local `VintageStore`, and the fiscal
calendar to generate a self-contained static website in `site/` (zero external JS deps)
with OpenGraph metadata, author section, PNG + SVG LinkedIn cards, interactive nowcast
charts, reconciled 7-day move breakdowns, compact accuracy tables, and live tracking.
"""

from __future__ import annotations

import html
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import resvg_py

from semnal.backtest import audit_vintages
from semnal.backtest.audit import period_end
from semnal.config import CALENDAR_PATH, DB_PATH, PARQUET_DIR, REPO_ROOT
from semnal.models import (
    explain_nowcast_move,
    nowcast_latest_gdp,
    summarize_gdp_subperiods,
    summarize_inflation_subperiods,
)
from semnal.storage import VintageStore

DEFAULT_SITE_DIR = REPO_ROOT / "site"
SITE_URL = "https://cosmin1108.github.io/Semnal/"
AUTHOR_NAME = "Dinu Andrei Cosmin"
AUTHOR_LINKEDIN = "https://www.linkedin.com/in/dinuandreicosmin/"
AUTHOR_GITHUB = "https://github.com/cosmin1108/Semnal"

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
    "ins_retail_mom_sa": "Comerț cu amănuntul (comunicat INS)",
    "ins_industrial_production": "Producție industrială (SA)",
    "ins_ip_mom_sa": "Producție industrială (comunicat INS)",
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
    "gdp_ensemble": "Ansamblu Semnal (1/MSE²)",
    "gdp_equal": "Ansamblu ponderi egale",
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


def _abbr(term: str, tip: str) -> str:
    return f'<abbr title="{html.escape(tip)}">{html.escape(term)}</abbr>'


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
    height: int = 248,
) -> str:
    """Render an interactive inline SVG chart with gradient fill and hover targets."""
    pad_l, pad_r, pad_t, pad_b = 50, 18, 18, 34
    cw = width - pad_l - pad_r
    ch = height - pad_t - pad_b

    all_vals = [v for v in actual if v is not None and np.isfinite(v)]
    all_vals.extend([v for v in forecast if np.isfinite(v)])
    all_vals.extend([v for v in lo80 if np.isfinite(v)])
    all_vals.extend([v for v in hi80 if np.isfinite(v)])
    y_min, y_max = min(all_vals), max(all_vals)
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
    band_poly = (
        f'<polygon points="{" ".join(upper_pts + lower_pts)}" fill="{accent}" fill-opacity="0.11"/>'
        if upper_pts and lower_pts
        else ""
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
    """Render diverging bars scaled tightly to observed magnitudes."""
    if not items:
        return f'<p class="empty-note">{html.escape(empty_msg)}</p>'

    max_abs = max(0.005, max(abs(v) for _, _, v in items) * 1.05)
    rows: list[str] = []
    for label, meta, val in items:
        pct = min(100.0, (abs(val) / max_abs) * 100.0)
        is_pos = val > 0.0004
        is_neg = val < -0.0004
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
    """Render a 1200x630 LinkedIn-ready SVG card with universal font fallbacks."""
    max_abs = max([0.05] + [abs(v) for _, _, v in detail_rows[:5]])
    sans = "DejaVu Sans, Liberation Sans, Arial, Helvetica, sans-serif"
    mono = "DejaVu Sans Mono, Liberation Mono, monospace"
    rows_svg = ""
    for i, (k, v, mag) in enumerate(detail_rows[:5]):
        y = 342 + i * 44
        bar_w = min(210.0, (abs(mag) / max_abs) * 210.0)
        bar_fill = "#fb7185" if mag > 0 else "#2dd4bf"
        rows_svg += (
            f'<rect x="64" y="{y - 25}" width="1072" height="36" rx="8" '
            'fill="#16294a" fill-opacity="0.9"/>'
            f'<text x="84" y="{y}" font-family="{sans}" '
            f'font-size="18" fill="#e2e8f0">{html.escape(k)}</text>'
            f'<rect x="620" y="{y - 14}" width="210" height="8" rx="4" fill="#091529"/>'
            f'<rect x="620" y="{y - 14}" width="{max(4.0, bar_w):.1f}" height="8" rx="4" '
            f'fill="{bar_fill}"/>'
            f'<text x="1116" y="{y}" text-anchor="end" '
            f'font-family="{mono}" font-size="18" font-weight="700" '
            f'fill="#f8fafc">{html.escape(v)}</text>'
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
        '        fill="#0d1d36" fill-opacity="0.88" stroke="#223b66" stroke-width="1.5"/>',
        f'  <rect x="34" y="34" width="1132" height="6" rx="3" fill="{accent}"/>',
        f'  <text x="64" y="84" font-family="{sans}" font-size="18" font-weight="700"',
        f'        fill="{accent}" letter-spacing="1.4">SEMNAL • {html.escape(tag)}</text>',
        f'  <text x="64" y="130" font-family="{sans}" font-size="30" font-weight="700"',
        f'        fill="#f8fafc">{html.escape(headline)}</text>',
        f'  <text x="64" y="230" font-family="{sans}" font-size="76" font-weight="800"',
        f'        fill="#ffffff">{html.escape(main_val)}</text>',
        f'  <text x="64" y="264" font-family="{sans}" font-size="18" font-weight="600"',
        f'        fill="#94a3b8">{html.escape(main_unit)}</text>',
        '  <line x1="420" y1="164" x2="420" y2="276" stroke="#243b61" stroke-width="2"/>',
        f'  <text x="452" y="190" font-family="{sans}" font-size="21" font-weight="600"',
        f'        fill="#e2e8f0">{html.escape(sub_val)}</text>',
        f'  <text x="452" y="228" font-family="{sans}" font-size="20" font-weight="700"',
        f'        fill="{accent}">{html.escape(interval_txt)}</text>',
        f'  <text x="452" y="264" font-family="{sans}" font-size="18"',
        f'        fill="#cbd5e1">{html.escape(move_txt)}</text>',
        f"  {rows_svg}",
        f'  <text x="64" y="574" font-family="{sans}" font-size="16"',
        f'        fill="#64748b">{html.escape(footer)}</text>',
        "</svg>",
    ]
    return "\n".join(lines) + "\n"


def _write_card_svg_and_png(cards_dir: Path, stem: str, svg_text: str) -> None:
    (cards_dir / f"{stem}.svg").write_text(svg_text, encoding="utf-8")
    png_bytes = resvg_py.svg_to_bytes(
        svg_string=svg_text,
        sans_serif_family="DejaVu Sans",
        monospace_family="DejaVu Sans Mono",
    )
    (cards_dir / f"{stem}.png").write_bytes(png_bytes)


def _badge_rel(val: object) -> str:
    if pd.isna(val):
        return "-"
    num = float(val)
    txt = f"{num:.3f}×"
    return (
        f'<span class="badge-good">{txt}</span>'
        if num < 1.0
        else f'<span class="badge-warn">{txt}</span>'
    )


def _badge_dm(val: object) -> str:
    if pd.isna(val):
        return "-"
    num = float(val)
    return f'<span class="badge-good">{num:.3f} ★</span>' if num < 0.05 else f"{num:.3f}"


def _df_html_table(
    headers: list[str],
    rows_html: list[list[str]],
    *,
    highlight_rows: set[int] | None = None,
    row_attrs: list[str] | None = None,
    table_id: str = "",
) -> str:
    ths = "".join(f"<th>{h}</th>" for h in headers)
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


def _live_scoreboard_html(
    store: VintageStore,
    nowcasts_df: pd.DataFrame,
    cpi_period: date,
    gdp_period: date,
    origin: date,
) -> str:
    """Build the INS release countdown + timestamped 'Semnal vs. INS' verification section."""
    next_cpi_est = period_end(cpi_period, "M") + timedelta(days=12)
    next_gdp_est = period_end(gdp_period, "Q") + timedelta(days=45)
    cpi_days = (next_cpi_est - origin).days
    gdp_days = (next_gdp_est - origin).days

    countdown = (
        '<div class="grid-2" style="margin-bottom:18px;">'
        '<div class="mini-banner banner-ipc">'
        '<div class="banner-k">Următorul comunicat INS · Inflație IPC</div>'
        f'<div class="banner-v">~{_fmt_date_ro(next_cpi_est)} '
        f'<span>({max(0, cpi_days)} zile rămase)</span></div>'
        f'<div class="banner-s">Referință: <strong>{_fmt_month_ro(cpi_period)}</strong> · '
        'După publicare, estimarea salvată va fi comparată automat cu cifra INS.</div>'
        "</div>"
        '<div class="mini-banner banner-gdp">'
        '<div class="banner-k">Următorul comunicat INS · PIB Semnal</div>'
        f'<div class="banner-v">~{_fmt_date_ro(next_gdp_est)} '
        f'<span>({max(0, gdp_days)} zile rămase)</span></div>'
        f'<div class="banner-s">Referință: <strong>{_fmt_quarter_ro(gdp_period)}</strong> · '
        'Estimarea este etichetată <em>Experimental</em> și va fi verificată public '
        'la comunicat.</div>'
        "</div></div>"
    )

    # Match timestamped live nowcasts against realized INS prints strictly <= origin
    series_map = {
        "cpi_yoy": "ins_cpi_yoy",
        "cpi_mom": "ins_cpi_mom",
        "gdp_qoq_sa": "ins_gdp_qoq_sa",
        "gdp_yoy_sa": "ins_gdp_yoy_sa",
    }
    matched_cards: list[str] = []
    if not nowcasts_df.empty:
        latest_per_target = nowcasts_df.sort_values("made_at").drop_duplicates(
            subset=["target_id", "period"], keep="last"
        )
        for _, r in latest_per_target.iterrows():
            tid = str(r["target_id"])
            ins_sid = series_map.get(tid)
            if not ins_sid:
                continue
            p_dt = _to_date(r["period"])
            ser = store.latest(ins_sid)
            p_ts = pd.Timestamp(p_dt)
            if p_ts not in ser.index:
                continue
            actual = float(ser.loc[p_ts])
            est = float(r["value"])
            err = est - actual
            p_lbl = _fmt_quarter_ro(p_dt) if "gdp" in tid else _fmt_month_ro(p_dt)
            matched_cards.append(
                '<div class="kpi-mini">'
                f'<div class="kpi-mini-k">{html.escape(_TARGET_RO.get(tid, tid))} · '
                f'{html.escape(p_lbl)}</div>'
                f'<div class="kpi-mini-v">Semnal {est:.2f}% vs. INS {actual:.2f}%</div>'
                f'<div class="kpi-mini-s">Diferență: <strong>{err:+.2f} pp</strong> · '
                f'Salvat la {_fmt_date_ro(r["made_at"])}</div>'
                "</div>"
            )

    verdict_html = (
        '<div class="grid-2" style="margin-bottom:18px;">' + "".join(matched_cards[:4]) + "</div>"
        if matched_cards
        else (
            '<div class="callout-wait">'
            '<strong>Verificare live „Semnal vs. INS”:</strong> Sistemul de arhivare live '
            f'cu marcaj de timp a fost activat pe <strong>{_fmt_date_ro(origin)}</strong>. '
            f'Primele estimări salvate (pentru <strong>{_fmt_month_ro(cpi_period)}</strong> '
            f'și <strong>{_fmt_quarter_ro(gdp_period)}</strong>) așteaptă comunicatele INS '
            'din ianuarie și februarie; până atunci, acuratețea de mai jos provine din '
            '<strong>backtest istoric simulat</strong>.'
            "</div>"
        )
    )
    return countdown + verdict_html


def _accuracy_summary_cards(
    inf_sum: pd.DataFrame,
    gdp_subperiods: pd.DataFrame,
) -> str:
    cards: list[str] = []
    for tid, label in (
        ("ins_cpi_yoy", "Backtest Inflație anuală (T-7)"),
        ("ins_cpi_mom", "Backtest Inflație lunară (T-7)"),
    ):
        sub = inf_sum[(inf_sum["target_id"] == tid) & (inf_sum["horizon_days"] == 7)]
        if sub.empty:
            continue
        r = sub.iloc[0]
        pct_gain = (1.0 - float(r["rel_rmse_vs_rw"])) * 100.0
        cards.append(
            '<div class="kpi-mini">'
            f'<div class="kpi-mini-k">{label}</div>'
            f'<div class="kpi-mini-v">{float(r["rmse"]):.2f} pp '
            f'<span>RMSE (MAE {float(r["mae"]):.2f})</span></div>'
            f'<div class="kpi-mini-s">Cu {pct_gain:.0f}% eroare mai mică vs. Random Walk · '
            f'Acoperire 80%: {float(r["cov_80"]) * 100:.0f}%</div>'
            "</div>"
        )

    gsub = (
        gdp_subperiods[
            (gdp_subperiods["target_id"] == "ins_gdp_qoq_sa")
            & (gdp_subperiods["subperiod"] == "ex_covid")
            & (gdp_subperiods["model"] == "gdp_equal")
        ]
        if not gdp_subperiods.empty
        else pd.DataFrame()
    )
    if not gsub.empty:
        r = gsub.iloc[0]
        rel_hm = float(r["rel_rmse_vs_hm"])
        cards.append(
            '<div class="kpi-mini kpi-exp">'
            '<div class="kpi-mini-k">Backtest PIB t/t Excl. COVID (Experimental)</div>'
            f'<div class="kpi-mini-v">{float(r["rmse"]):.2f} pp '
            f'<span>RMSE (Medie ist. {float(r["hist_mean_rmse"]):.2f})</span></div>'
            f'<div class="kpi-mini-s">{rel_hm:.3f}× vs. Media istorică '
            f'(p = {float(r["dm_p_vs_hm"]):.2f}) · Câștig încă modest față de medie</div>'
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
    """Build the complete static site (`index.html`, SVG + PNG cards, CSV open-data exports)."""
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
    bench_path = parquet_dir / "benchmark_predictions.parquet"
    bench_preds = pd.read_parquet(bench_path) if bench_path.exists() else pd.DataFrame()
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
        aud = audit_vintages(store)
        regime_counts = aud["vintage_regime"].value_counts().to_dict()
        live_board_html = _live_scoreboard_html(
            store, nowcasts_df, cpi_curr.period, gdp_fcst.period, origin
        )

    inf_sub_path = parquet_dir / "inflation_subperiods.parquet"
    if inf_sub_path.exists():
        inf_subperiods = pd.read_parquet(inf_sub_path)
    elif not bench_preds.empty:
        inf_subperiods = summarize_inflation_subperiods(inf_bt, bench_preds)
    else:
        inf_subperiods = pd.DataFrame()

    gdp_sub_path = parquet_dir / "gdp_subperiods.parquet"
    if gdp_sub_path.exists():
        gdp_subperiods = pd.read_parquet(gdp_sub_path)
    elif not bench_preds.empty:
        gdp_subperiods = summarize_gdp_subperiods(gdp_bt, bench_preds)
    else:
        gdp_subperiods = pd.DataFrame()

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

    # Reconciled 7-day YoY move breakdown (exact sum == cpi_curr.cpi_yoy - cpi_prev.cpi_yoy)
    yoy_scale = (1.0 + cpi_curr.cpi_yoy / 100.0) / max(1e-6, 1.0 + cpi_curr.cpi_mom / 100.0)
    move_yoy_col = (
        cpi_comp_df["move_7d_yoy_pp"]
        if "move_7d_yoy_pp" in cpi_comp_df.columns
        else cpi_comp_df["move_7d_pp"] * yoy_scale
    )
    prev_surp = (
        float(cpi_comp_df["prev_ins_surprise_yoy_pp"].iloc[0])
        if "prev_ins_surprise_yoy_pp" in cpi_comp_df.columns and not cpi_comp_df.empty
        else (cpi_curr.cpi_yoy - cpi_prev.cpi_yoy) - float(move_yoy_col.sum())
    )
    cpi_move_items: list[tuple[str, str, float]] = [
        (
            _COMP_RO.get(r["component"], r["component"]),
            f"luna curentă ({float(r['move_7d_pp']):+.3f} m/m)",
            float(move_yoy_col.iloc[idx]),
        )
        for idx, (_, r) in enumerate(cpi_comp_df.iterrows())
    ]
    if abs(prev_surp) >= 0.005:
        cpi_move_items.insert(
            0,
            (
                f"Comunicat INS ({_fmt_month_ro(cpi_curr.last_cpi_period, short=True)})",
                "surpriză față de estimarea acum 7 zile",
                prev_surp,
            ),
        )
    cpi_move_html = _html_div_rows(cpi_move_items)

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
    _write_card_svg_and_png(
        cards_dir,
        "cpi_card",
        _render_social_card_svg(
            tag=f"NOWCAST INFLAȚIE • {cpi_period_ro.upper()}",
            headline=f"Estimare IPC anual (calculată la {_fmt_date_ro(cpi_curr.origin)})",
            main_val=f"{cpi_curr.cpi_yoy:.2f}%",
            main_unit="ritm anual (an/an)",
            sub_val=cpi_sub,
            interval_txt=f"Interval empiric 80%: {lo_y:.2f}% – {hi_y:.2f}%",
            move_txt=f"Schimbare pe 7 zile (an/an): {cpi_move_7d:+.2f} pp",
            detail_rows=[
                (
                    f"{_COMP_RO.get(r['component'], r['component'])} ({r['weight_pct']:.1f}%)",
                    f"{r['pred_mom_pct']:+.2f}% m/m  ({r['contrib_mom_pp']:+.3f} pp)",
                    float(r["contrib_mom_pp"]),
                )
                for _, r in cpi_comp_df.iterrows()
            ],
            footer=f"Semnal • {AUTHOR_NAME} • BNR, INS, Eurostat, CE, FAO, FRED • CC-BY 4.0",
            accent="#f59e0b",
        ),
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
    _write_card_svg_and_png(
        cards_dir,
        "gdp_card",
        _render_social_card_svg(
            tag=f"NOWCAST PIB (EXPERIMENTAL) • {gdp_period_ro.upper()}",
            headline=f"Creștere PIB trimestrială t/t SA (la {_fmt_date_ro(gdp_fcst.origin)})",
            main_val=f"{gdp_fcst.qoq_sa:+.2f}%",
            main_unit="trimestrial ajustat sezonier",
            sub_val=gdp_sub,
            interval_txt=f"Interval empiric 80% t/t: {lo_gq:+.2f}% – {hi_gq:+.2f}%",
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
            footer=f"Semnal • {AUTHOR_NAME} • Evaluat pe semnal INS și revizuit • CC-BY 4.0",
            accent="#38bdf8",
        ),
    )

    # Compact default CPI accuracy table (T-7 + T-30 primary) + details for all horizons
    inf_main_df = inf_sum[inf_sum["horizon_days"].isin([30, 7])]
    def _build_inf_tbl(df: pd.DataFrame) -> str:
        rows = [
            [
                html.escape(_TARGET_RO.get(r["target_id"], str(r["target_id"]))),
                f"T-{int(r['horizon_days'])} zile",
                str(int(r["n_obs"])),
                f"<strong>{float(r['rmse']):.3f} pp</strong>",
                f"{float(r['mae']):.3f} pp",
                f"{float(r['rw_rmse']):.3f} pp",
                _badge_rel(r["rel_rmse_vs_rw"]),
                _badge_dm(r["dm_p_vs_rw"]),
                f"{float(r['cov_80']) * 100:.0f}%",
            ]
            for _, r in df.iterrows()
        ]
        return _df_html_table(
            [
                "Indicator",
                _abbr("Orizont", "Zile calendaristice înainte de comunicatul oficial INS"),
                "Luni",
                _abbr("RMSE", "Root Mean Squared Error — eroarea tipică în puncte procentuale"),
                _abbr("MAE", "Mean Absolute Error — eroarea medie absolută"),
                _abbr("Random Walk", "Prognoza naivă: ultima valoare publicată de INS"),
                "Vs. RW",
                _abbr("DM p", "Test Diebold-Mariano vs Random Walk (< 0.05 = semnificativ)"),
                "Acop. 80%",
            ],
            rows,
        )

    inf_html_tbl = _build_inf_tbl(inf_main_df)
    inf_full_tbl = _build_inf_tbl(inf_sum)

    # Inflation subperiods table (normal months vs fiscal/energy shocks)
    inf_sub_tbl = ""
    if not inf_subperiods.empty:
        srows = [
            [
                html.escape(_TARGET_RO.get(r["target_id"], str(r["target_id"]))),
                html.escape(str(r["label"])),
                str(int(r["n_obs"])),
                f"<strong>{float(r['rmse']):.3f} pp</strong>",
                f"{float(r['mae']):.3f} pp",
                f"{float(r['rw_rmse']):.3f} pp",
                _badge_rel(r["rel_rmse_vs_rw"]),
            ]
            for _, r in inf_subperiods.iterrows()
        ]
        inf_sub_tbl = _df_html_table(
            [
                "Indicator",
                "Regim calendaristic (T-7)",
                "Luni",
                "RMSE",
                "MAE",
                "Random Walk",
                "Vs. RW",
            ],
            srows,
        )

    # Compact GDP view: Excl. COVID & Full at T-7 vs Historical Mean (not COVID-inflated RW)
    gdp_compact_rows: list[list[str]] = []
    if not gdp_subperiods.empty:
        sub_show = gdp_subperiods[
            gdp_subperiods["model"].isin(["gdp_ensemble", "gdp_equal", "bridge"])
            & (gdp_subperiods["target_id"] == "ins_gdp_qoq_sa")
        ]
        for _, r in sub_show.iterrows():
            gdp_compact_rows.append(
                [
                    html.escape(str(r["label"])),
                    html.escape(_MODEL_RO.get(r["model"], str(r["model"]))),
                    str(int(r["n_obs"])),
                    f"<strong>{float(r['rmse']):.3f} pp</strong>",
                    f"{float(r['mae']):.3f} pp",
                    f"{float(r['hist_mean_rmse']):.3f} pp",
                    _badge_rel(r["rel_rmse_vs_hm"]),
                    _badge_dm(r["dm_p_vs_hm"]),
                ]
            )
    gdp_compact_tbl = _df_html_table(
        [
            "Subperioadă (PIB t/t SA · Semnal INS, T-7)",
            "Model",
            "Trim.",
            "RMSE",
            "MAE",
            _abbr("Medie ist.", "Media istorică expansivă a PIB — benchmark-ul realist ex-COVID"),
            "Vs. Medie ist.",
            "DM p",
        ],
        gdp_compact_rows,
    )

    gdp_full_sub = gdp_sum[
        (gdp_sum["model"].isin(["gdp_ensemble", "gdp_equal", "bridge", "dfm", "midas"]))
        & (gdp_sum["horizon_days"].isin([30, 14, 7, 2]))
    ].reset_index(drop=True)
    gdp_full_rows: list[list[str]] = []
    gdp_hi: set[int] = set()
    for idx, r in gdp_full_sub.iterrows():
        if r["model"] in ("gdp_ensemble", "gdp_equal"):
            gdp_hi.add(int(idx))
        gdp_full_rows.append(
            [
                html.escape(_TARGET_RO.get(r["target_id"], str(r["target_id"]))),
                html.escape(_EVAL_RO.get(r["eval_target"], str(r["eval_target"]))),
                f"T-{int(r['horizon_days'])}",
                html.escape(_MODEL_RO.get(r["model"], str(r["model"]))),
                f"<strong>{float(r['rmse']):.3f} pp</strong>",
                f"{float(r['hist_mean_rmse']):.3f} pp",
                _badge_rel(r["rel_rmse_vs_hm"]),
                _badge_dm(r["dm_p_vs_hm"]),
                f"{float(r['cov_80']) * 100:.0f}%",
            ]
        )
    gdp_full_tbl = _df_html_table(
        [
            "Indicator",
            "Adevăr INS",
            "Orizont",
            "Model",
            "RMSE",
            "Medie ist.",
            "Vs. Medie",
            "DM p",
            "Acop. 80%",
        ],
        gdp_full_rows,
        highlight_rows=gdp_hi,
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
        ["Indicator", "Perioadă țintă", "Salvat la", "Model", "Estimare", "Interval 80%"],
        now_rows,
    )

    cpi_mom_note = (
        f"Prețurile lunare sunt estimate să urce cu {cpi_curr.cpi_mom:+.2f}% "
        "față de luna anterioară."
        if cpi_curr.cpi_mom >= 0.05
        else (
            f"Prețurile lunare sunt estimate să coboare ușor ({cpi_curr.cpi_mom:+.2f}% m/m)."
            if cpi_curr.cpi_mom <= -0.05
            else f"Prețurile lunare rămân aproape stabile ({cpi_curr.cpi_mom:+.2f}% m/m)."
        )
    )
    if lo_gq < 0 < hi_gq:
        gdp_note = (
            f"Estimarea centrală indică {gdp_fcst.qoq_sa:+.2f}% t/t, dar intervalul "
            f"de incertitudine 80% ({lo_gq:+.2f}% – {hi_gq:+.2f}%) include și valori negative."
        )
    elif gdp_fcst.qoq_sa >= 0.1:
        gdp_note = "Indicatorii lunari disponibili sugerează creștere trimestrială moderată."
    else:
        gdp_note = "Indicatorii lunari sugerează o evoluție slabă sau negativă."

    n_real = int(regime_counts.get("real_vintages", 0))
    n_proxy = int(regime_counts.get("proxy_lag", 0))
    n_snap = int(regime_counts.get("snapshot_only", 0))

    meta_desc = (
        f"Nowcast live România: inflație {cpi_period_ro} ({cpi_curr.cpi_yoy:.2f}% an/an) "
        f"și PIB {gdp_period_ro} ({gdp_fcst.qoq_sa:+.2f}% t/t) înaintea INS. "
        f"Proiect open-source de {AUTHOR_NAME}."
    )
    og_title = (
        f"Semnal — Inflație {cpi_curr.cpi_yoy:.2f}% ({cpi_period_ro}) "
        f"&amp; PIB {gdp_fcst.qoq_sa:+.2f}% ({gdp_period_ro})"
    )
    ridge_pill = _abbr(
        "Ridge 5 componente",
        "Regresie Ridge separată pe 5 grupe de consum + calendar fiscal",
    )
    t7_abbr = _abbr("T-7", "Estimare calculată cu 7 zile înainte de comunicatul INS")
    qoq_abbr = _abbr("t/t SA", "Trimestru-pe-trimestru ajustat sezonier")
    kalman_abbr = _abbr(
        "Kalman",
        "Filtru Kalman ce măsoară impactul fiecărui indicator nou față de așteptare",
    )
    sub_hdr = (
        f'<h3 class="subhead">Inflație IPC — luni normale vs. șocuri fiscale</h3>{inf_sub_tbl}'
        if inf_sub_tbl
        else ""
    )

    html_doc = f"""<!doctype html>
<html lang="ro">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Semnal — Nowcasting macroeconomic pentru România (IPC &amp; PIB)</title>
  <meta name="description" content="{html.escape(meta_desc)}"/>
  <meta name="author" content="{html.escape(AUTHOR_NAME)}"/>
  <link rel="canonical" href="{SITE_URL}"/>
  <meta property="og:type" content="website"/>
  <meta property="og:url" content="{SITE_URL}"/>
  <meta property="og:title" content="{og_title}"/>
  <meta property="og:description" content="{html.escape(meta_desc)}"/>
  <meta property="og:image" content="{SITE_URL}cards/cpi_card.png"/>
  <meta property="og:image:width" content="1200"/>
  <meta property="og:image:height" content="630"/>
  <meta name="twitter:card" content="summary_large_image"/>
  <meta name="twitter:title" content="Semnal — Nowcasting macroeconomic România"/>
  <meta name="twitter:description" content="{html.escape(meta_desc)}"/>
  <meta name="twitter:image" content="{SITE_URL}cards/cpi_card.png"/>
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
    abbr {{ text-decoration: underline dotted var(--subtle); cursor: help; }}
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
    .wrap {{ max-width: 1180px; margin: 0 auto; padding: 0 22px; }}
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 30;
      background: rgba(7, 19, 36, 0.94);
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
    .nav-links {{ display: flex; flex-wrap: wrap; gap: 4px; }}
    .nav-links a {{
      color: #cbd5e1;
      text-decoration: none;
      font-size: 13.5px;
      font-weight: 600;
      padding: 6px 10px;
      border-radius: 8px;
      transition: background 0.18s ease, color 0.18s ease;
    }}
    .nav-links a:hover {{ color: #ffffff; background: rgba(255, 255, 255, 0.09); }}
    header.hero {{
      position: relative;
      overflow: hidden;
      background:
        radial-gradient(620px 320px at 86% 20%, rgba(37, 99, 235, 0.25), transparent 70%),
        radial-gradient(520px 260px at 14% 85%, rgba(217, 119, 6, 0.16), transparent 70%),
        linear-gradient(135deg, #06101f 0%, #0d213f 56%, #122d4e 100%);
      color: #f8fafc;
      padding: 36px 0 42px;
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
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: #5eead4;
      margin-bottom: 10px;
    }}
    .hero-author-link {{ color: #fde68a; text-decoration: none; }}
    .hero-author-link:hover {{ text-decoration: underline; }}
    header.hero h1 {{
      margin: 0 0 10px;
      font-size: clamp(26px, 3.2vw, 37px);
      font-weight: 800;
      letter-spacing: -0.03em;
      line-height: 1.15;
    }}
    header.hero p {{ margin: 0; color: #cbd5e1; max-width: 780px; font-size: 15.5px; }}
    .meta-bar {{
      margin-top: 18px;
      display: flex;
      flex-wrap: wrap;
      gap: 9px;
      font-size: 13px;
      color: #e2e8f0;
      align-items: center;
    }}
    .meta-chip {{
      background: rgba(16, 37, 68, 0.78);
      border: 1px solid rgba(148, 163, 184, 0.22);
      padding: 5px 12px;
      border-radius: 999px;
    }}
    .meta-chip.live {{
      background: rgba(45, 212, 191, 0.16);
      border-color: rgba(45, 212, 191, 0.45);
      color: #5eead4;
      font-weight: 700;
    }}
    .brief-strip {{
      margin: -18px auto 26px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 4px solid var(--teal);
      border-radius: 14px;
      padding: 15px 20px;
      box-shadow: 0 10px 26px rgba(7, 19, 36, 0.06);
      position: relative;
      z-index: 5;
      animation: riseIn 0.45s ease both;
    }}
    .brief-title {{
      font-size: 11.5px;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--teal);
      margin-bottom: 3px;
    }}
    .brief-text {{ margin: 0; font-size: 15px; color: var(--ink); font-weight: 500; }}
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
    main {{ padding: 20px 0 64px; }}
    section {{ margin-bottom: 42px; }}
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
    .section-head h2 {{ margin: 0; font-size: 21.5px; font-weight: 800; letter-spacing: -0.02em; }}
    .section-sub {{ margin: 0; color: var(--muted); font-size: 14px; }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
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
    }}
    .card-ipc .kicker {{ color: var(--amber); }}
    .card-gdp .kicker {{ color: var(--cobalt); }}
    .tag-row {{ display: flex; gap: 6px; align-items: center; }}
    .model-tag {{
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
      background: var(--surface-alt);
      border: 1px solid var(--border);
      padding: 2px 9px;
      border-radius: 999px;
    }}
    .exp-badge {{
      font-size: 11px;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      background: var(--amber-soft);
      color: #92400e;
      padding: 2px 8px;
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
    .big-unit {{ font-size: 15.5px; font-weight: 600; color: var(--muted); }}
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
    .plain-note {{ margin: 0 0 16px; font-size: 14px; color: var(--muted); }}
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
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    .kpi-val {{
      font-size: 14.5px;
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
    .sw-line {{ width: 16px; height: 3px; border-radius: 2px; }}
    .sw-dash {{ width: 16px; height: 0; border-top: 2px dashed var(--navy); }}
    .sw-band {{ width: 14px; height: 10px; border-radius: 2px; }}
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
      background: rgba(7, 19, 36, 0.96);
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
    .chart-hint {{ margin-top: 6px; font-size: 12px; color: var(--subtle); }}
    .actions {{ margin-top: auto; padding-top: 14px; display: flex; flex-wrap: wrap; gap: 9px; }}
    .btn {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 7px 13px;
      font-size: 13px;
      font-weight: 600;
      border-radius: 9px;
      border: 1px solid var(--border);
      color: var(--ink);
      text-decoration: none;
      background: var(--surface-alt);
      transition: transform 0.15s ease, background 0.15s ease;
    }}
    .btn:hover {{ background: #eeeae1; transform: translateY(-1px); }}
    .btn-primary {{
      background: var(--navy);
      color: #ffffff;
      border-color: var(--navy);
      box-shadow: 0 3px 10px rgba(7, 19, 36, 0.15);
    }}
    .btn-primary:hover {{ background: var(--navy-soft); }}
    .mini-banner {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 15px 18px;
      border-left: 4px solid var(--teal);
    }}
    .banner-ipc {{ border-left-color: var(--amber); }}
    .banner-gdp {{ border-left-color: var(--cobalt); }}
    .banner-k {{
      font-size: 11.5px;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--subtle);
    }}
    .banner-v {{ font-size: 20px; font-weight: 800; color: var(--navy); margin: 3px 0; }}
    .banner-v span {{ font-size: 13.5px; font-weight: 600; color: var(--muted); }}
    .banner-s {{ font-size: 13px; color: var(--muted); }}
    .callout-wait {{
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      border-radius: 12px;
      padding: 14px 18px;
      font-size: 13.5px;
      color: #1e3a8a;
      margin-bottom: 18px;
    }}
    .card-title {{ margin: 0 0 4px; font-size: 16.5px; font-weight: 750; color: var(--navy); }}
    .card-desc {{ margin: 0 0 16px; font-size: 13.5px; color: var(--muted); }}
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
      font-family: 'JetBrains Mono', ui-monospace, monospace;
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
    .div-half {{ flex: 1; height: 100%; display: flex; align-items: center; }}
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
    .kpi-mini.kpi-exp {{ border-top: 3px solid var(--amber); }}
    .kpi-mini-k {{
      font-size: 12px;
      font-weight: 700;
      color: var(--teal);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .kpi-mini.kpi-exp .kpi-mini-k {{ color: var(--amber); }}
    .kpi-mini-v {{
      font-size: 26px;
      font-weight: 800;
      color: var(--navy);
      margin: 4px 0;
      font-variant-numeric: tabular-nums;
    }}
    .kpi-mini-v span {{ font-size: 13px; font-weight: 600; color: var(--subtle); }}
    .kpi-mini-s {{ font-size: 13px; color: var(--muted); }}
    .subhead {{ margin: 24px 0 10px; font-size: 16.5px; font-weight: 750; color: var(--navy); }}
    .glossary {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 16px;
      font-size: 13px;
      color: var(--muted);
      margin: 16px 0 6px;
    }}
    details.more-details {{ margin-top: 12px; }}
    details.more-details summary {{
      cursor: pointer;
      font-size: 13.5px;
      font-weight: 600;
      color: var(--cobalt);
      padding: 8px 2px;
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
      font-size: 13px;
      font-variant-numeric: tabular-nums;
    }}
    th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); }}
    th {{
      background: var(--surface-alt);
      font-weight: 700;
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }}
    tr:last-child td {{ border-bottom: none; }}
    tr.row-hi td {{ background: #f0fdfa; }}
    .badge-good, .badge-warn, .ind-tag {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
    }}
    .badge-good {{ background: var(--teal-soft); color: var(--teal); }}
    .badge-warn {{ background: var(--amber-soft); color: #92400e; }}
    .tag-cpi {{ background: var(--amber-soft); color: #92400e; }}
    .tag-gdp {{ background: var(--cobalt-soft); color: #1e40af; }}
    .author-card {{
      background: linear-gradient(135deg, #071324 0%, #102544 100%);
      color: #f8fafc;
      border-radius: 16px;
      padding: 26px 28px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
    }}
    .author-card h3 {{ margin: 0 0 6px; font-size: 20px; color: #ffffff; }}
    .author-card p {{ margin: 0; color: #cbd5e1; max-width: 680px; font-size: 14.5px; }}
    .author-links {{ display: flex; flex-wrap: wrap; gap: 10px; }}
    .author-btn {{
      display: inline-flex;
      align-items: center;
      padding: 9px 16px;
      border-radius: 9px;
      font-size: 13.5px;
      font-weight: 700;
      text-decoration: none;
    }}
    .author-btn.li {{ background: #2563eb; color: #ffffff; }}
    .author-btn.gh {{
      background: rgba(255, 255, 255, 0.12);
      color: #ffffff;
      border: 1px solid rgba(255, 255, 255, 0.25);
    }}
    footer {{
      border-top: 1px solid var(--border);
      background: var(--surface);
      padding: 24px 0;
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
        <a href="#schedule">Istoric &amp; INS</a>
        <a href="#drivers">Ce mișcă estimarea</a>
        <a href="#accuracy">Backtest</a>
        <a href="#author">Despre autor</a>
      </div>
    </div>
  </nav>

  <header class="hero" id="top">
    <div class="wrap">
      <div class="hero-eyebrow">
        Nowcasting macroeconomic open-source · de
        <a class="hero-author-link" href="{AUTHOR_LINKEDIN}" target="_blank" rel="noopener">
          {html.escape(AUTHOR_NAME)}
        </a>
      </div>
      <h1>Semnal — Nowcasting macroeconomic pentru România</h1>
      <p>Estimări săptămânale pentru inflație (IPC) și creșterea PIB-ului înainte de
      comunicatele INS, stocate cu istoric de publicare (*vintage*).</p>
      <div class="meta-bar">
        <span class="meta-chip live">LIVE · Actualizat la {_fmt_date_ro(origin)}</span>
        <span class="meta-chip">
          {n_series} serii · {n_real} vintage-uri reale, {n_proxy} proxy, {n_snap} snapshot
        </span>
        <span class="meta-chip">{n_obs:,} observații</span>
        <span class="meta-chip">Ultimul IPC INS ({cpi_last_ro}): {last_cpi_yoy:.2f}%</span>
        <span class="meta-chip">Ultimul PIB INS ({gdp_last_ro}): {last_gdp_qoq:+.2f}%</span>
      </div>
    </div>
  </header>

  <main class="wrap">
    <div class="brief-strip">
      <div class="brief-title">Pe scurt azi ({_fmt_date_ro(origin)})</div>
      <p class="brief-text">
        Pentru <strong>{html.escape(cpi_period_ro)}</strong>, Semnal indică o inflație de
        <span class="hl-amber">{cpi_curr.cpi_yoy:.2f}% an/an</span>
        ({cpi_vs_ins:+.2f} pp vs. INS {cpi_last_ro}), iar pentru
        <strong>{html.escape(gdp_period_ro)}</strong> o creștere PIB <em>(experimental)</em> de
        <span class="hl-cobalt">{gdp_fcst.qoq_sa:+.2f}% {qoq_abbr}</span>
        ({gdp_fcst.yoy_sa:+.2f}% an/an).
      </p>
    </div>

    <section id="live">
      <div class="section-head">
        <h2>Estimări live înaintea comunicatelor INS</h2>
        <p class="section-sub">
          Fiecare estimare include banda empirică 80% din erorile backtest-ului.
        </p>
      </div>
      <div class="grid-2">
        <article class="card card-ipc">
          <div class="card-top">
            <span class="kicker">Inflație IPC · {html.escape(cpi_period_ro)}</span>
            <span class="model-tag">{ridge_pill}</span>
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
              <div class="kpi-label">Schimbare 7 zile (an/an)</div>
              <div class="kpi-val">{cpi_move_7d:+.2f} pp</div>
            </div>
            <div class="kpi-cell">
              <div class="kpi-label">Interval 80% lunar</div>
              <div class="kpi-val">{lo_m:+.2f}% – {hi_m:+.2f}%</div>
            </div>
          </div>
          <div class="chart-legend">
            <span class="leg-item">
              <span class="sw-line" style="background:#d97706;"></span>Estimare Semnal ({t7_abbr})
            </span>
            <span class="leg-item"><span class="sw-dash"></span>Realizat INS</span>
            <span class="leg-item">
              <span class="sw-band" style="background:rgba(217,119,6,0.2);"></span>Interval 80%
            </span>
          </div>
          {svg_cpi_chart}
          <div class="chart-hint">Mișcă cursorul pe grafic pentru detalii lunare.</div>
          <div class="actions">
            <a class="btn btn-primary" href="cards/cpi_card.png" download="semnal_ipc.png">
              Card LinkedIn (PNG)
            </a>
            <a class="btn" href="cards/cpi_card.svg" target="_blank">SVG</a>
            <a class="btn" href="data/inflation_backtest.csv">Backtest (CSV)</a>
          </div>
        </article>

        <article class="card card-gdp">
          <div class="card-top">
            <span class="kicker">Creștere PIB · {html.escape(gdp_period_ro)}</span>
            <div class="tag-row">
              <span class="exp-badge">Experimental</span>
              <span class="model-tag">3 modele</span>
            </div>
          </div>
          <div class="hero-val-row">
            <span class="big-num">{gdp_fcst.qoq_sa:+.2f}%</span>
            <span class="big-unit">{qoq_abbr}</span>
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
              <div class="kpi-label">Cele 3 modele (t/t)</div>
              <div class="kpi-val">
                DFM {mq['dfm']:+.2f}% · Bridge {mq['bridge']:+.2f}% · MIDAS {mq['midas']:+.2f}%
              </div>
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
          <div class="chart-hint">Mișcă cursorul pe grafic pentru detalii trimestriale.</div>
          <div class="actions">
            <a class="btn btn-primary" href="cards/gdp_card.png" download="semnal_pib.png">
              Card LinkedIn (PNG)
            </a>
            <a class="btn" href="cards/gdp_card.svg" target="_blank">SVG</a>
            <a class="btn" href="data/gdp_backtest.csv">Backtest (CSV)</a>
          </div>
        </article>
      </div>
    </section>

    <section id="schedule">
      <div class="section-head">
        <h2>Următorul comunicat INS &amp; Istoric public live</h2>
        <p class="section-sub">
          Fiecare estimare live este salvată cu marcaj de timp în
          <code>nowcasts.parquet</code> înaintea publicării INS.
        </p>
      </div>
      {live_board_html}
      {now_html_tbl}
    </section>

    <section id="drivers">
      <div class="section-head">
        <h2>Ce determină și ce a mișcat estimarea?</h2>
        <p class="section-sub">
          Roșu = împinge în sus · Verde = trage în jos
          (componentele 7 zile includ și surpriza comunicatului INS anterior).
        </p>
      </div>
      <div class="grid-3">
        <article class="card">
          <h3 class="card-title">Structura inflației lunare ({html.escape(cpi_period_ro)})</h3>
          <p class="card-desc">
            Contribuția fiecărei grupe la ritmul lunar estimat de {cpi_curr.cpi_mom:+.2f}% m/m.
          </p>
          {cpi_contrib_html}
          <div class="card-foot-note">
            Total estimat m/m: <strong>{cpi_curr.cpi_mom:+.2f}%</strong>
          </div>
        </article>

        <article class="card">
          <h3 class="card-title">Ce a mișcat IPC an/an (ultimele 7 zile)</h3>
          <p class="card-desc">
            Reconciliere exactă în pp pe rata anuală: surpriza INS anterioară + datele noi.
          </p>
          {cpi_move_html}
          <div class="card-foot-note">
            Variație totală an/an (7 zile): <strong>{cpi_move_7d:+.2f} pp</strong>
          </div>
        </article>

        <article class="card">
          <h3 class="card-title">Știri {kalman_abbr} PIB (7 zile)</h3>
          <p class="card-desc">
            Impactul indicatorilor lunari noi asupra estimării pentru
            {html.escape(gdp_period_ro)}.
          </p>
          {gdp_news_html}
          <div class="card-foot-note">
            Impact net Kalman: <strong>{gdp_news_net:+.3f} pp</strong>
          </div>
        </article>
      </div>
    </section>

    <section id="accuracy">
      <div class="section-head">
        <h2>Acuratețe în backtest istoric (simulat 2016–2026)</h2>
        <p class="section-sub">
          Evaluare out-of-sample simulată (nu estimări live); PIB-ul este <em>Experimental</em>.
        </p>
      </div>
      {_accuracy_summary_cards(inf_sum, gdp_subperiods)}
      <div class="glossary">
        <strong>Cum citești metricile:</strong>
        {_abbr('RMSE', 'Eroarea pătratică medie în pp — penalizează deviațiile mari')} ·
        {_abbr('MAE', 'Eroarea medie absolută în pp')} ·
        <strong>Vs. benchmark &lt; 1.00×</strong> = bate benchmark-ul ·
        <strong>★</strong> = diferență semnificativă (<em>Diebold-Mariano</em> p &lt; 0.05).
      </div>
      <h3 class="subhead">Inflație IPC — orizont principal (T-7 &amp; T-30)</h3>
      {inf_html_tbl}
      <details class="more-details">
        <summary>Vezi toate orizonturile IPC (T-30, T-14, T-7, T-2)</summary>
        {inf_full_tbl}
      </details>
      {sub_hdr}
      <h3 class="subhead">PIB (Experimental) — Excl. COVID vs. Media istorică</h3>
      {gdp_compact_tbl if gdp_compact_rows else gdp_full_tbl}
      <details class="more-details">
        <summary>
          Vezi toate cele {len(gdp_full_rows)} combinații PIB (modele, T-30/14/7/2, revizuiri)
        </summary>
        {gdp_full_tbl}
      </details>
    </section>

    <section id="method">
      <div class="section-head">
        <h2>Metodologie &amp; Date deschise</h2>
        <p class="section-sub">
          Transparență totală asupra limitărilor, decalajelor de publicare și datelor.
        </p>
      </div>
      <div class="grid-3">
        <div class="card">
          <h3 class="card-title">Transparența vintage-urilor</h3>
          <p class="card-desc">
            Din {n_series} serii: <strong>{n_real}</strong> au istoric real de publicare
            (INS IPC/PIB/comerț/industrie, BNR, EC Oil), <strong>{n_proxy}</strong> au lag proxy
            și <strong>{n_snap}</strong> sunt snapshot-uri blocate prin lag calendaristic.
          </p>
        </div>
        <div class="card">
          <h3 class="card-title">Calendar fiscal &amp; ANRE</h3>
          <p class="card-desc">
            TVA, accizele și deciziile pe energie folosesc atât <code>announced_date</code>,
            cât și <code>effective_date</code> din
            <a href="data/administrative_measures.csv">calendarul oficial</a>.
          </p>
        </div>
        <div class="card">
          <h3 class="card-title">Date deschise (CC-BY 4.0)</h3>
          <p class="card-desc">
            <a href="data/nowcasts.csv">nowcasts.csv</a> ·
            <a href="data/inflation_backtest.csv">inflation_backtest.csv</a> ·
            <a href="data/gdp_backtest.csv">gdp_backtest.csv</a> ·
            <a href="data/administrative_measures.csv">administrative_measures.csv</a>
          </p>
        </div>
      </div>
    </section>

    <section id="author">
      <div class="author-card">
        <div>
          <h3>Despre autor — {html.escape(AUTHOR_NAME)}</h3>
          <p>
            Proiect open-source de macroeconometrie aplicată și data science pe date românești.
            Public estimări săptămânale pentru inflație și PIB cu arhivă verificabilă public
            înaintea comunicatelor INS.
          </p>
        </div>
        <div class="author-links">
          <a class="author-btn li" href="{AUTHOR_LINKEDIN}" target="_blank" rel="noopener">
            LinkedIn
          </a>
          <a class="author-btn gh" href="{AUTHOR_GITHUB}" target="_blank" rel="noopener">
            GitHub Repo
          </a>
        </div>
      </div>
    </section>
  </main>

  <footer>
    <div class="wrap">
      Semnal România • Autor:
      <a href="{AUTHOR_LINKEDIN}" target="_blank" rel="noopener">{html.escape(AUTHOR_NAME)}</a>
      • Cod MIT • Date CC-BY 4.0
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
        }}, {{ threshold: 0.1 }});
        document.querySelectorAll('.div-list').forEach(function (list) {{ obs.observe(list); }});
      }} else {{
        fillAll();
      }}
    }})();
  </script>
</body>
</html>
"""

    index_path = out_dir / "index.html"
    index_path.write_text(html_doc, encoding="utf-8")
    return index_path
