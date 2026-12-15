"""Static site and shareable SVG/PNG card generator for Semnal.

Reads exported Parquet files (`data/parquet/`), the local `VintageStore`, and the fiscal
calendar to generate a self-contained static website in `site/` (no JS dependencies):
live CPI and GDP nowcasts with their 80% ranges, what moved them, historical accuracy,
the public log of saved nowcasts, methodology notes, the author section, LinkedIn cards
(SVG + PNG) and open-data CSV exports.

Copy is written in Romanian and numbers use the Romanian decimal comma.
"""

from __future__ import annotations

import html
import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import resvg_py

from semnal.backtest import audit_vintages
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
SITE_URL_SHORT = "cosmin1108.github.io/Semnal"
AUTHOR_NAME = "Dinu Andrei Cosmin"
AUTHOR_LINKEDIN = "https://www.linkedin.com/in/dinuandreicosmin/"
AUTHOR_GITHUB = "https://github.com/cosmin1108/Semnal"
# Code licence sentence shown in the site footer (keep in sync with README).
CODE_LICENSE_NOTE = "Codul: toate drepturile rezervate."
# Short bio shown in the "Despre mine" section; edit freely.
AUTHOR_BIO = (
    "Studiez la FSEGA, în Cluj, și lucrez cu date. Mă interesează econometria "
    "aplicată pe economia României. Am construit Semnal ca să văd cât de bine poate fi "
    "anticipată inflația din date publice și ca să arăt deschis unde greșesc modelele."
)

# Palette shared by the page, the inline charts and the social cards.
INK = "#1C2233"
MUTED = "#5B6375"
RULE = "#DCDFE6"
PAPER = "#F6F7F9"
SIGNAL = "#D4890F"
GDP_BLUE = "#2F5DA8"
UP = "#B03A2E"
DOWN = "#23715F"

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
    "", "ian", "feb", "mar", "apr", "mai", "iun", "iul", "aug", "sep", "oct", "nov", "dec"
)
_WEEKDAYS_RO = ("luni", "marți", "miercuri", "joi", "vineri", "sâmbătă", "duminică")

_COMP_RO = {
    "food": "Alimente",
    "nonfood_core": "Alte bunuri",
    "services": "Servicii",
    "fuels": "Carburanți",
    "energy": "Electricitate și gaze",
}

_SERIES_RO = {
    "ins_retail_trade": "Comerț cu amănuntul",
    "ins_retail_mom_sa": "Comerț cu amănuntul (comunicat INS)",
    "ins_industrial_production": "Producție industrială",
    "ins_ip_mom_sa": "Producție industrială (comunicat INS)",
    "ins_retail_nonfood": "Comerț nealimentar",
    "ins_construction": "Construcții",
    "ins_exports_sa": "Exporturi de bunuri",
    "ins_imports_sa": "Importuri de bunuri",
    "ro_motor_trade_sa": "Comerț cu autovehicule",
    "ins_unemployment_rate": "Rata șomajului",
    "ec_esi_ro": "Sentimentul economic (CE)",
    "ec_industry_confidence_ro": "Încrederea în industrie (CE)",
    "ec_services_confidence_ro": "Încrederea în servicii (CE)",
    "ec_retail_confidence_ro": "Încrederea în comerț (CE)",
    "ec_construction_confidence_ro": "Încrederea în construcții (CE)",
    "ec_esi_ea": "Sentimentul economic, zona euro",
    "model_reestimation_and_gdp_lag": "Reestimarea modelului și revizuiri PIB",
}

_TARGET_RO = {
    "ins_cpi_yoy": "Inflație anuală",
    "ins_cpi_mom": "Inflație lunară",
    "ins_gdp_qoq_sa": "PIB, față de trimestrul anterior",
    "ins_gdp_yoy_sa": "PIB, față de anul anterior",
    "cpi_yoy": "Inflație anuală",
    "cpi_mom": "Inflație lunară",
    "gdp_qoq_sa": "PIB, față de trimestrul anterior",
    "gdp_yoy_sa": "PIB, față de anul anterior",
}

_EVAL_RO = {
    "first_release": "prima estimare INS",
    "latest": "date revizuite",
}

_MODEL_RO = {
    "bottom_up_ridge": "Pe componente",
    "gdp_ensemble": "Combinat (ponderi după eroare)",
    "gdp_equal": "Combinat (ponderi egale)",
    "bridge": "Bridge",
    "dfm": "Model cu factori",
    "midas": "MIDAS",
}


# --------------------------------------------------------------------------- formatting


def _to_date(val: object) -> date:
    if isinstance(val, date):
        return val
    return pd.Timestamp(str(val)).date()


def _num(val: float, digits: int = 2, *, sign: bool = False) -> str:
    """Format a number the Romanian way: decimal comma and a true minus sign."""
    txt = f"{val:+.{digits}f}" if sign else f"{val:.{digits}f}"
    if txt.lstrip("+-") == f"{0:.{digits}f}":
        txt = txt.lstrip("+-")
    return txt.replace("-", "−").replace(".", ",")


def _pct(val: float, digits: int = 2, *, sign: bool = False) -> str:
    return f"{_num(val, digits, sign=sign)}%"


def _pp(val: float, digits: int = 2, *, sign: bool = False) -> str:
    return f"{_num(val, digits, sign=sign)} pp"


def _fmt_month_ro(val: object, *, short: bool = False) -> str:
    d = _to_date(val)
    if short:
        return f"{_MONTHS_SHORT_RO[d.month]} {d.year % 100:02d}"
    return f"{_MONTHS_RO[d.month]} {d.year}"


def _fmt_quarter_ro(val: object, *, short: bool = False) -> str:
    d = _to_date(val)
    q = (d.month - 1) // 3 + 1
    if short:
        return f"T{q} {d.year % 100:02d}"
    return f"trimestrul {q} din {d.year}"


def _fmt_quarter_tag(val: object) -> str:
    d = _to_date(val)
    return f"T{(d.month - 1) // 3 + 1} {d.year}"


def _fmt_date_ro(val: object, *, weekday: bool = False) -> str:
    d = _to_date(val)
    txt = f"{d.day} {_MONTHS_RO[d.month]} {d.year}"
    return f"{_WEEKDAYS_RO[d.weekday()]}, {txt}" if weekday else txt


def _month_after(val: object, months: int) -> str:
    d = _to_date(val)
    idx = d.month - 1 + months
    return _MONTHS_RO[idx % 12 + 1]


def _abbr(term: str, tip: str) -> str:
    return f'<abbr title="{html.escape(tip)}">{html.escape(term)}</abbr>'


# --------------------------------------------------------------------------- page parts


def _range_ruler(
    *,
    ruler_id: str,
    est: float,
    lo: float,
    hi: float,
    ref: float,
    ref_label: str,
    color: str,
) -> str:
    """Horizontal scale showing the estimate, its 80% range and the last official print."""
    lo_s, hi_s = min(lo, ref, est), max(hi, ref, est)
    pad = max(0.25, (hi_s - lo_s) * 0.3)
    span = hi_s - lo_s + 2 * pad
    step = 0.25 if span <= 2 else (0.5 if span <= 5 else 1.0)
    a = math.floor((lo_s - pad) / step) * step
    b = math.ceil((hi_s + pad) / step) * step

    def pos(v: float) -> float:
        return (v - a) / max(1e-9, b - a) * 100.0

    n_ticks = int(round((b - a) / step))
    label_every = max(1, math.ceil(n_ticks / 8))
    ticks = []
    for k in range(n_ticks + 1):
        v = a + k * step
        lbl = (
            f'<span class="tick-lbl">{_num(v, 2 if step < 0.5 else 1)}</span>'
            if k % label_every == 0
            else ""
        )
        ticks.append(f'<span class="tick" style="left:{pos(v):.2f}%">{lbl}</span>')

    aria = (
        f"Estimare {_pct(est)}, interval de 80% între {_pct(lo)} și {_pct(hi)}, "
        f"{ref_label} {_pct(ref)}"
    )
    return (
        f'<figure class="ruler" id="{ruler_id}" style="--c:{color}" role="img" '
        f'aria-label="{html.escape(aria)}">'
        '<div class="ruler-track">'
        f'<span class="ruler-band" style="left:{pos(lo):.2f}%;width:{pos(hi) - pos(lo):.2f}%">'
        "</span>"
        f'<span class="ruler-ref{" flip" if pos(ref) > 55 else ""}" '
        f'style="left:{pos(ref):.2f}%">'
        f'<span class="ruler-ref-lbl">{html.escape(ref_label)}: {_pct(ref)}</span></span>'
        f'<span class="ruler-est" style="left:{pos(est):.2f}%"></span>'
        + "".join(ticks)
        + "</div>"
        '<figcaption class="ruler-key">'
        '<span><i class="k-est"></i>estimarea Semnal</span>'
        '<span><i class="k-band"></i>interval de 80%</span>'
        f'<span><i class="k-ref"></i>{html.escape(ref_label)}</span>'
        "</figcaption></figure>"
    )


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
    accent: str = SIGNAL,
    width: int = 640,
    height: int = 260,
) -> str:
    """Render an inline SVG chart: estimate line, 80% band, official prints, hover targets."""
    pad_l, pad_r, pad_t, pad_b = 46, 14, 14, 30
    cw = width - pad_l - pad_r
    ch = height - pad_t - pad_b

    all_vals = [v for v in actual if v is not None and np.isfinite(v)]
    for seq in (forecast, lo80, hi80):
        all_vals.extend([v for v in seq if np.isfinite(v)])
    y_min, y_max = min(all_vals), max(all_vals)
    margin = max(0.3, (y_max - y_min) * 0.1)
    y_lo, y_hi = y_min - margin, y_max + margin
    n = max(1, len(labels_short))

    def x_pos(i: int) -> float:
        return pad_l + (i / max(1, n - 1)) * cw

    def y_pos(v: float) -> float:
        return pad_t + ch - ((v - y_lo) / max(1e-6, y_hi - y_lo)) * ch

    grid: list[str] = []
    for k in range(5):
        yv = y_lo + (y_hi - y_lo) * (k / 4.0)
        yp = y_pos(yv)
        grid.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" '
            f'stroke="{RULE}" stroke-width="1"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" class="ax">'
            f"{_num(yv, 1)}{html.escape(unit)}</text>"
        )
    if y_lo < 0 < y_hi:
        yz = y_pos(0.0)
        grid.append(
            f'<line x1="{pad_l}" y1="{yz:.1f}" x2="{width - pad_r}" y2="{yz:.1f}" '
            f'stroke="{MUTED}" stroke-width="1"/>'
        )

    upper = [f"{x_pos(i):.1f},{y_pos(hi80[i]):.1f}" for i in range(n) if np.isfinite(hi80[i])]
    lower = [
        f"{x_pos(i):.1f},{y_pos(lo80[i]):.1f}" for i in range(n - 1, -1, -1) if np.isfinite(lo80[i])
    ]
    band = (
        f'<polygon points="{" ".join(upper + lower)}" fill="{accent}" fill-opacity="0.16"/>'
        if upper and lower
        else ""
    )
    fcst_pts = " ".join(f"{x_pos(i):.1f},{y_pos(forecast[i]):.1f}" for i in range(n))
    act_dots = "".join(
        f'<circle cx="{x_pos(i):.1f}" cy="{y_pos(actual[i]):.1f}" r="2.8" fill="{INK}"/>'
        for i in range(n)
        if actual[i] is not None and np.isfinite(actual[i])
    )
    lx, ly = x_pos(n - 1), y_pos(forecast[-1])
    live = (
        f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="5.5" fill="#fff" stroke="{accent}" '
        'stroke-width="2.5"/>'
    )

    step = max(1, (n - 1) // 4)
    tick_idx = sorted({*range(0, n, step), n - 1})
    if len(tick_idx) >= 2 and (tick_idx[-1] - tick_idx[-2]) < max(2, n // 8):
        tick_idx.pop(-2)
    x_labels = "".join(
        f'<text x="{x_pos(i):.1f}" y="{height - 8}" text-anchor="middle" class="ax">'
        f"{html.escape(labels_short[i])}</text>"
        for i in tick_idx
    )
    slice_w = cw / max(1, n - 1) if n > 1 else cw
    hits = "".join(
        f'<rect class="pt-hit" data-idx="{i}" x="{max(pad_l, x_pos(i) - slice_w / 2):.1f}" '
        f'y="{pad_t}" width="{slice_w:.1f}" height="{ch}" fill="transparent"/>'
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
            "w": width,
            "isLive": i == n - 1,
        }
        for i in range(n)
    ]
    cid = html.escape(chart_id)
    return (
        f'<div class="chart" data-chart-wrap="{cid}">'
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Estimările Semnal comparate cu cifrele INS">'
        + "".join(grid)
        + band
        + f'<polyline fill="none" stroke="{accent}" stroke-width="2.2" '
        f'stroke-linejoin="round" points="{fcst_pts}"/>'
        + act_dots
        + live
        + f'<line class="hover-line" x1="0" y1="{pad_t}" x2="0" y2="{pad_t + ch}" '
        f'stroke="{INK}" stroke-width="1" visibility="hidden"/>'
        + x_labels
        + hits
        + "</svg>"
        + f'<div class="chart-tip" id="tip-{cid}" hidden></div>'
        + f'<script type="application/json" id="data-{cid}">'
        + json.dumps(payload, ensure_ascii=False)
        + "</script></div>"
    )


def _bar_rows(
    items: list[tuple[str, str, float]],
    *,
    empty_msg: str,
    digits: int = 2,
) -> str:
    """Diverging bars around zero: brick pushes up, green pulls down."""
    if not items:
        return f'<p class="empty">{html.escape(empty_msg)}</p>'
    max_abs = max(0.005, max(abs(v) for _, _, v in items))
    rows: list[str] = []
    for label, meta, val in items:
        width = min(50.0, abs(val) / max_abs * 50.0)
        cls = "up" if val > 0.0005 else ("down" if val < -0.0005 else "flat")
        left = 50.0 - width if cls == "down" else 50.0
        meta_html = f'<span class="bar-meta">{html.escape(meta)}</span>' if meta else ""
        rows.append(
            '<li class="bar-row">'
            f'<span class="bar-label">{html.escape(label)}{meta_html}</span>'
            '<span class="bar-track" aria-hidden="true">'
            f'<span class="bar-fill {cls}" style="left:{left:.1f}%;width:{width:.1f}%"></span>'
            "</span>"
            f'<span class="bar-val {cls}">{_pp(val, digits, sign=True)}</span>'
            "</li>"
        )
    return '<ul class="bars">' + "".join(rows) + "</ul>"


def _render_social_card_svg(
    *,
    kicker: str,
    headline: str,
    main_val: str,
    range_txt: str,
    ref_txt: str,
    rows: list[tuple[str, str, float]],
    note: str,
    accent: str,
) -> str:
    """Render a 1200x630 LinkedIn card in the site's light style (DejaVu fonts for CI)."""
    sans = "DejaVu Sans, Liberation Sans, Arial, sans-serif"
    serif = "DejaVu Serif, Liberation Serif, Georgia, serif"
    max_abs = max([0.05] + [abs(v) for _, _, v in rows[:5]])
    rows_svg = ""
    for i, (label, val_txt, mag) in enumerate(rows[:5]):
        y = 372 + i * 40
        w = min(150.0, abs(mag) / max_abs * 150.0)
        x0 = 760.0 if mag >= 0 else 760.0 - w
        fill = UP if mag > 0 else DOWN
        rows_svg += (
            f'<text x="80" y="{y}" font-family="{sans}" font-size="21" fill="{INK}">'
            f"{html.escape(label)}</text>"
            f'<line x1="760" y1="{y - 20}" x2="760" y2="{y + 6}" stroke="{RULE}" '
            'stroke-width="2"/>'
            f'<rect x="{x0:.1f}" y="{y - 14}" width="{max(3.0, w):.1f}" height="12" '
            f'fill="{fill}"/>'
            f'<text x="1120" y="{y}" text-anchor="end" font-family="{sans}" font-size="21" '
            f'font-weight="bold" fill="{INK}">{html.escape(val_txt)}</text>'
        )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" '
        'viewBox="0 0 1200 630">\n'
        f'<rect width="1200" height="630" fill="{PAPER}"/>\n'
        f'<rect x="0" y="0" width="14" height="630" fill="{accent}"/>\n'
        f'<text x="80" y="92" font-family="{serif}" font-size="34" font-weight="bold" '
        f'fill="{INK}">Semnal</text>\n'
        f'<text x="1120" y="92" text-anchor="end" font-family="{sans}" font-size="20" '
        f'fill="{MUTED}">{html.escape(kicker)}</text>\n'
        f'<text x="80" y="156" font-family="{sans}" font-size="28" fill="{INK}">'
        f"{html.escape(headline)}</text>\n"
        f'<text x="76" y="262" font-family="{serif}" font-size="104" font-weight="bold" '
        f'fill="{INK}">{html.escape(main_val)}</text>\n'
        f'<text x="560" y="214" font-family="{sans}" font-size="23" fill="{INK}">'
        f"{html.escape(range_txt)}</text>\n"
        f'<text x="560" y="252" font-family="{sans}" font-size="23" fill="{MUTED}">'
        f"{html.escape(ref_txt)}</text>\n"
        f'<line x1="80" y1="310" x2="1120" y2="310" stroke="{RULE}" stroke-width="2"/>\n'
        f"{rows_svg}\n"
        f'<text x="80" y="590" font-family="{sans}" font-size="19" fill="{MUTED}">'
        f"{html.escape(note)}</text>\n"
        f'<text x="1120" y="590" text-anchor="end" font-family="{sans}" font-size="19" '
        f'font-weight="bold" fill="{INK}">{html.escape(AUTHOR_NAME)} · '
        f"{html.escape(SITE_URL_SHORT)}</text>\n"
        "</svg>\n"
    )


def _write_card_svg_and_png(cards_dir: Path, stem: str, svg_text: str) -> None:
    (cards_dir / f"{stem}.svg").write_text(svg_text, encoding="utf-8")
    png_bytes = resvg_py.svg_to_bytes(
        svg_string=svg_text,
        sans_serif_family="DejaVu Sans",
        serif_family="DejaVu Serif",
    )
    (cards_dir / f"{stem}.png").write_bytes(png_bytes)


def _gain_cell(rel: object) -> str:
    """Show a relative RMSE as '% smaller error than the benchmark'."""
    if pd.isna(rel):
        return "–"
    gain = (1.0 - float(rel)) * 100.0
    if gain >= 0:
        return f'<span class="good">cu {_num(gain, 0)}% mai mică</span>'
    return f'<span class="bad">cu {_num(-gain, 0)}% mai mare</span>'


def _p_cell(val: object) -> str:
    if pd.isna(val):
        return "–"
    num = float(val)
    txt = "<0,001" if num < 0.001 else _num(num, 3)
    return f'<span class="good">{txt}</span>' if num < 0.05 else txt


def _table(headers: list[str], rows: list[list[str]], *, num_from: int = 1) -> str:
    """Plain data table; columns from `num_from` on are right-aligned numbers."""
    ths = "".join(
        f'<th class="{"n" if i >= num_from else ""}">{h}</th>' for i, h in enumerate(headers)
    )
    trs = "".join(
        "<tr>"
        + "".join(
            f'<td class="{"n" if i >= num_from else ""}">{c}</td>' for i, c in enumerate(cells)
        )
        + "</tr>"
        for cells in rows
    )
    return (
        f'<div class="table-wrap"><table><thead><tr>{ths}</tr></thead>'
        f"<tbody>{trs}</tbody></table></div>"
    )


def _live_log_html(
    store: VintageStore,
    nowcasts_df: pd.DataFrame,
    cpi_period: date,
    gdp_period: date,
    origin: date,
) -> str:
    """Saved live nowcasts, matched to the official INS print once it exists."""
    series_map = {
        "cpi_yoy": "ins_cpi_yoy",
        "cpi_mom": "ins_cpi_mom",
        "gdp_qoq_sa": "ins_gdp_qoq_sa",
        "gdp_yoy_sa": "ins_gdp_yoy_sa",
    }
    rows: list[list[str]] = []
    n_checked = 0
    if not nowcasts_df.empty:
        log = nowcasts_df.sort_values(["made_at", "target_id"], ascending=[False, True]).head(16)
        for _, r in log.iterrows():
            tid = str(r["target_id"])
            p_dt = _to_date(r["period"])
            p_lbl = _fmt_quarter_tag(p_dt) if "gdp" in tid else _fmt_month_ro(p_dt)
            actual_txt, diff_txt = "în așteptare", ""
            ins_sid = series_map.get(tid)
            if ins_sid:
                ser = store.latest(ins_sid)
                p_ts = pd.Timestamp(p_dt)
                if p_ts in ser.index:
                    actual = float(ser.loc[p_ts])
                    actual_txt = _pct(actual, sign="gdp" in tid)
                    diff_txt = _pp(float(r["value"]) - actual, sign=True)
                    n_checked += 1
            sg = "gdp" in tid
            lo_s = _pct(float(r["lower_80"]), sign=sg) if pd.notna(r["lower_80"]) else "–"
            hi_s = _pct(float(r["upper_80"]), sign=sg) if pd.notna(r["upper_80"]) else "–"
            rows.append(
                [
                    html.escape(_TARGET_RO.get(tid, tid)),
                    html.escape(p_lbl),
                    html.escape(_fmt_date_ro(r["made_at"])),
                    f"<strong>{_pct(float(r['value']), sign=sg)}</strong>",
                    f"{lo_s} – {hi_s}",
                    actual_txt,
                    diff_txt,
                ]
            )

    if n_checked:
        intro = (
            "<p>Fiecare estimare e salvată în ziua în care e calculată, cu tot cu interval. "
            "După comunicatul INS o pun lângă cifra oficială, fără să o mai modific.</p>"
        )
    else:
        intro = (
            "<p>Fiecare estimare e salvată în ziua în care e calculată, cu tot cu interval, "
            "și rămâne publică așa cum a fost. Jurnalul a pornit pe "
            f"{_fmt_date_ro(origin)}. Prima verificare vine când INS publică inflația pentru "
            f"{_fmt_month_ro(cpi_period)}, la mijlocul lunii {_month_after(cpi_period, 1)}. "
            f"Estimarea PIB pentru {_fmt_quarter_tag(gdp_period)} se verifică la estimarea "
            f"semnal a INS, la mijlocul lunii {_month_after(gdp_period, 4)}.</p>"
        )
    table = _table(
        ["Ce", "Pentru", "Salvată pe", "Estimare", "Interval 80%", "INS", "Diferență"],
        rows,
        num_from=3,
    )
    return intro + (table if rows else "")


# --------------------------------------------------------------------------- page CSS / JS

_CSS = """
:root {
  --ink: #1C2233; --muted: #5B6375; --rule: #DCDFE6; --paper: #F6F7F9; --surface: #FFFFFF;
  --signal: #D4890F; --signal-ink: #8A5300; --gdp: #2F5DA8; --up: #B03A2E; --down: #23715F;
  --serif: "Newsreader", Georgia, "Times New Roman", serif;
  --sans: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
body {
  margin: 0; background: var(--paper); color: var(--ink);
  font: 400 17px/1.6 var(--sans); font-feature-settings: "tnum" 1;
  -webkit-font-smoothing: antialiased;
}
a { color: inherit; text-decoration-thickness: 1px; text-underline-offset: 3px; }
a:hover { color: var(--gdp); }
:focus-visible { outline: 2px solid var(--gdp); outline-offset: 3px; }
abbr { text-decoration: underline dotted; text-underline-offset: 3px; cursor: help; }
.wrap { max-width: 1080px; margin: 0 auto; padding: 0 28px; }
.prose { max-width: 66ch; }

/* header */
.top { border-bottom: 1px solid var(--rule); background: var(--surface); }
.top .wrap { display: flex; align-items: baseline; gap: 32px; padding-top: 16px;
  padding-bottom: 14px; flex-wrap: wrap; }
.wordmark { font: 600 26px/1 var(--serif); text-decoration: none; letter-spacing: -0.01em; }
.wordmark span { color: var(--signal); }
.top nav { display: flex; gap: 22px; font-size: 15px; }
.top nav a { text-decoration: none; color: var(--muted); }
.top nav a:hover { color: var(--ink); }
.byline-top { margin-left: auto; font-size: 15px; color: var(--muted); }
.byline-top a { color: var(--ink); }

/* hero */
.hero { padding-top: 64px; padding-bottom: 40px; }
.stamp { font-size: 15px; color: var(--muted); margin: 0 0 18px; }
.hero h1 {
  font: 500 clamp(36px, 5.4vw, 64px)/1.08 var(--serif); letter-spacing: -0.02em;
  margin: 0 0 8px; max-width: 21ch;
}
.hero h1 .fig { font-weight: 600; white-space: nowrap; }
.lede { font-size: 19px; color: var(--muted); margin: 18px 0 0; max-width: 60ch; }

/* ruler: the one signature element */
.ruler { margin: 44px 0 8px; padding: 0 2px; }
.ruler-track { position: relative; height: 64px; border-bottom: 2px solid var(--ink); }
.ruler-band { position: absolute; bottom: 0; height: 30px; background: var(--c);
  opacity: 0.22; }
.ruler-est { position: absolute; bottom: -9px; width: 16px; height: 16px; margin-left: -8px;
  border-radius: 50%; background: var(--c); border: 3px solid var(--surface);
  box-shadow: 0 0 0 1px var(--c); }
.ruler-ref { position: absolute; bottom: 0; height: 52px; border-left: 2px dashed var(--ink); }
.ruler-ref-lbl { position: absolute; top: -6px; left: 8px; white-space: nowrap; font-size: 14px;
  color: var(--ink); }
.ruler-ref.flip .ruler-ref-lbl { left: auto; right: 8px; }
.tick { position: absolute; bottom: -8px; width: 1px; height: 6px; background: var(--ink);
  transform: translateY(100%); }
.tick-lbl { position: absolute; top: 9px; left: 0; transform: translateX(-50%);
  font-size: 13px; color: var(--muted); white-space: nowrap; }
.ruler-key { display: flex; flex-wrap: wrap; gap: 20px; margin-top: 44px; font-size: 14px;
  color: var(--muted); }
.ruler-key i { display: inline-block; vertical-align: -1px; margin-right: 7px; }
.k-est { width: 11px; height: 11px; border-radius: 50%; background: var(--c); }
.k-band { width: 22px; height: 11px; background: var(--c); opacity: 0.25; }
.k-ref { width: 0; height: 13px; border-left: 2px dashed var(--ink); }

.facts { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0;
  margin-top: 36px; border-top: 1px solid var(--rule); }
.facts > div { padding: 18px 24px 4px 0; }
.facts > div + div { padding-left: 24px; border-left: 1px solid var(--rule); }
.facts dt { font-size: 14px; color: var(--muted); margin: 0 0 4px; }
.facts dd { margin: 0; font-size: 22px; font-weight: 500; }
.facts dd small { display: block; font-size: 14px; color: var(--muted); font-weight: 400; }

/* sections */
section { padding: 72px 0; border-top: 1px solid var(--rule); }
section.tinted { background: var(--surface); }
h2 { font: 500 clamp(28px, 3.4vw, 38px)/1.15 var(--serif); letter-spacing: -0.015em;
  margin: 0 0 14px; max-width: 26ch; }
h3 { font: 600 18px/1.35 var(--sans); margin: 0 0 6px; }
.sub { color: var(--muted); margin: 0 0 28px; max-width: 64ch; }
.cols { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 56px; }
.cols-wide { display: grid; grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); gap: 56px;
  align-items: start; }
.note { font-size: 15px; color: var(--muted); }
.tag { display: inline-block; font: 500 14px/1 var(--sans); color: var(--gdp);
  border: 1px solid var(--gdp); border-radius: 999px; padding: 5px 10px;
  vertical-align: middle; margin-left: 10px; }

/* bars */
.bars { list-style: none; margin: 18px 0 0; padding: 0; }
.bar-row { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr) 84px;
  align-items: center; gap: 16px; padding: 10px 0; border-bottom: 1px solid var(--rule); }
.bar-label { font-size: 16px; }
.bar-meta { display: block; font-size: 13.5px; color: var(--muted); }
.bar-track { position: relative; height: 14px; }
.bar-track::before { content: ""; position: absolute; left: 50%; top: -5px; bottom: -5px;
  width: 1px; background: var(--ink); }
.bar-fill { position: absolute; top: 0; bottom: 0; }
.bar-fill.up { background: var(--up); }
.bar-fill.down { background: var(--down); }
.bar-val { text-align: right; font-size: 15.5px; font-weight: 500; white-space: nowrap; }
.bar-val.up { color: var(--up); }
.bar-val.down { color: var(--down); }
.bar-val.flat { color: var(--muted); }
.bar-total { display: flex; justify-content: space-between; padding-top: 12px; font-size: 15px; }
.empty { color: var(--muted); font-size: 15px; }

/* charts */
.chart { position: relative; margin-top: 8px; }
.chart svg { width: 100%; height: auto; display: block; overflow: visible; }
.chart .ax { font: 12px var(--sans); fill: var(--muted); }
.chart-tip { position: absolute; top: 8px; min-width: 170px; padding: 10px 12px;
  background: var(--ink); color: #fff; font-size: 13.5px; line-height: 1.45;
  border-radius: 4px; pointer-events: none; }
.chart-tip b { font-weight: 600; }
.legend { display: flex; flex-wrap: wrap; gap: 18px; font-size: 14px; color: var(--muted);
  margin: 6px 0 0; }
.legend i { display: inline-block; margin-right: 7px; vertical-align: 2px; }
.l-line { width: 20px; height: 2px; }
.l-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--ink); }

.verdict { font: 400 clamp(24px, 2.6vw, 30px)/1.3 var(--serif); margin: 0 0 4px; }
.verdict b { font-weight: 600; }

/* tables */
.table-wrap { overflow-x: auto; margin: 14px 0 8px; }
table { width: 100%; border-collapse: collapse; font-size: 15px; }
th { text-align: left; font-weight: 500; color: var(--muted); font-size: 14px;
  padding: 0 14px 10px 0; border-bottom: 1px solid var(--ink); vertical-align: bottom; }
td { padding: 11px 14px 11px 0; border-bottom: 1px solid var(--rule); vertical-align: top; }
th.n, td.n { text-align: right; white-space: nowrap; }
td .good { color: var(--down); font-weight: 500; }
td .bad { color: var(--up); font-weight: 500; }
details { margin: 10px 0 0; }
summary { cursor: pointer; color: var(--gdp); font-size: 15px; padding: 6px 0; }
.findings { margin: 0 0 8px; padding: 0; list-style: none; max-width: 70ch; }
.findings li { padding: 14px 0; border-bottom: 1px solid var(--rule); }
.findings li:first-child { border-top: 1px solid var(--rule); }
.findings b { font-weight: 600; }

/* method + about */
.method p { margin: 0 0 16px; }
.downloads { list-style: none; padding: 0; margin: 8px 0 0; }
.downloads li { padding: 9px 0; border-bottom: 1px solid var(--rule); font-size: 15.5px; }
.downloads li span { color: var(--muted); }
.about { background: var(--ink); color: #fff; }
.about h2 { color: #fff; }
.about p { color: #D5D9E2; }
.about .who { font: 500 22px/1.3 var(--serif); color: #fff; margin: 0 0 14px; }
.btns { display: flex; flex-wrap: wrap; gap: 12px; margin: 26px 0 0; }
.btn { display: inline-block; padding: 11px 18px; border-radius: 4px; font-weight: 500;
  font-size: 15.5px; text-decoration: none; border: 1px solid currentColor; }
.btn.solid { background: #fff; color: var(--ink); border-color: #fff; }
.about .btn:not(.solid) { color: #fff; }
.about .btn:hover { color: var(--signal); }
.btn.solid:hover { color: var(--ink); background: #F2D49B; border-color: #F2D49B; }
.cite { margin-top: 0; padding: 18px 20px; background: rgba(255,255,255,0.06);
  border-left: 3px solid var(--signal); font-size: 15px; color: #D5D9E2; }
.cite p { margin: 0 0 6px; }
.share { display: flex; flex-wrap: wrap; gap: 10px 18px; margin-top: 18px; font-size: 15px; }
footer { padding: 28px 0 40px; font-size: 14px; color: var(--muted); }

@media (max-width: 860px) {
  .cols, .cols-wide { grid-template-columns: 1fr; gap: 40px; }
  .byline-top { margin-left: 0; width: 100%; }
}
@media (max-width: 640px) {
  body { font-size: 16px; }
  .wrap { padding: 0 20px; }
  .top nav { display: none; }
  .hero { padding-top: 40px; }
  .ruler-track { margin: 0 12px; }
  section { padding: 52px 0; }
  .facts { grid-template-columns: 1fr; }
  .facts > div + div { padding-left: 0; border-left: 0; border-top: 1px solid var(--rule); }
  .bar-row { grid-template-columns: minmax(0, 1fr) 76px; }
  .bar-track { grid-column: 1 / -1; grid-row: 2; }
  .ruler-ref-lbl { font-size: 13px; }
}
"""

_JS = """
(function () {
  function fmt(v) { return v.toFixed(2).replace('-', '\\u2212').replace('.', ',') + '%'; }
  document.querySelectorAll('[data-chart-wrap]').forEach(function (wrap) {
    var id = wrap.getAttribute('data-chart-wrap');
    var pts = JSON.parse(document.getElementById('data-' + id).textContent);
    var tip = document.getElementById('tip-' + id);
    var svg = wrap.querySelector('svg');
    var line = svg.querySelector('.hover-line');
    function show(i) {
      var p = pts[i]; if (!p) return;
      line.setAttribute('x1', p.x); line.setAttribute('x2', p.x);
      line.setAttribute('visibility', 'visible');
      var act = p.act === null ? 'INS: încă nepublicat' : 'INS: <b>' + fmt(p.act) + '</b>';
      tip.innerHTML = '<b>' + p.label + (p.isLive ? ' (estimarea de azi)' : '') + '</b><br>' +
        'Semnal: <b>' + fmt(p.fcst) + '</b><br>' + act + '<br>' +
        'Interval 80%: ' + fmt(p.lo) + ' – ' + fmt(p.hi);
      var xPct = p.x / p.w * 100;
      if (xPct > 55) { tip.style.left = 'auto'; tip.style.right = (100 - xPct + 2) + '%'; }
      else { tip.style.right = 'auto'; tip.style.left = (xPct + 2) + '%'; }
      tip.hidden = false;
    }
    function hide() { line.setAttribute('visibility', 'hidden'); tip.hidden = true; }
    svg.querySelectorAll('.pt-hit').forEach(function (r) {
      var i = parseInt(r.getAttribute('data-idx'), 10);
      r.addEventListener('mouseenter', function () { show(i); });
      r.addEventListener('touchstart', function () { show(i); }, { passive: true });
    });
    svg.addEventListener('mouseleave', hide);
  });
})();
"""


# --------------------------------------------------------------------------- build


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
    nowcasts_path = parquet_dir / "nowcasts.parquet"
    nowcasts_df = pd.read_parquet(nowcasts_path) if nowcasts_path.exists() else pd.DataFrame()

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
        aud = audit_vintages(store)
        regime_counts = aud["vintage_regime"].value_counts().to_dict()
        live_log_html = _live_log_html(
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

    # ---- labels and headline numbers
    cpi_month = _fmt_month_ro(cpi_curr.period)
    cpi_last_month = _fmt_month_ro(cpi_curr.last_cpi_period)
    gdp_q_tag = _fmt_quarter_tag(gdp_fcst.period)
    gdp_last_tag = _fmt_quarter_tag(gdp_fcst.last_gdp_period)
    lo_y, hi_y = cpi_int["ins_cpi_yoy"]
    lo_m, hi_m = cpi_int["ins_cpi_mom"]
    lo_gq, hi_gq = gdp_int["ins_gdp_qoq_sa"]
    lo_gy, hi_gy = gdp_int["ins_gdp_yoy_sa"]
    cpi_move_7d = cpi_curr.cpi_yoy - cpi_prev.cpi_yoy
    mq = gdp_fcst.model_preds_qoq
    mw = gdp_fcst.ensemble_weights

    # ---- charts and rulers
    cpi_t7 = inf_bt[(inf_bt["target_id"] == "ins_cpi_yoy") & (inf_bt["horizon_days"] == 7)].tail(
        24
    )
    cpi_periods = list(cpi_t7["period"]) + [cpi_curr.period]
    svg_cpi_chart = _svg_line_chart(
        "cpi",
        [_fmt_month_ro(p, short=True) for p in cpi_periods],
        [_fmt_month_ro(p).capitalize() for p in cpi_periods],
        [float(x) for x in cpi_t7["actual"]] + [None],
        [float(x) for x in cpi_t7["forecast"]] + [cpi_curr.cpi_yoy],
        [float(x) for x in cpi_t7["lower_80"]] + [lo_y],
        [float(x) for x in cpi_t7["upper_80"]] + [hi_y],
        accent=SIGNAL,
    )
    gdp_t7 = gdp_bt[
        (gdp_bt["target_id"] == "ins_gdp_qoq_sa")
        & (gdp_bt["eval_target"] == "first_release")
        & (gdp_bt["horizon_days"] == 7)
        & (gdp_bt["model"] == "gdp_ensemble")
    ].tail(16)
    gdp_periods = list(gdp_t7["period"]) + [gdp_fcst.period]
    svg_gdp_chart = _svg_line_chart(
        "gdp",
        [_fmt_quarter_ro(p, short=True) for p in gdp_periods],
        [_fmt_quarter_tag(p) for p in gdp_periods],
        [float(x) for x in gdp_t7["actual"]] + [None],
        [float(x) for x in gdp_t7["forecast"]] + [gdp_fcst.qoq_sa],
        [float(x) for x in gdp_t7["lower_80"]] + [lo_gq],
        [float(x) for x in gdp_t7["upper_80"]] + [hi_gq],
        accent=GDP_BLUE,
    )
    cpi_ruler = _range_ruler(
        ruler_id="ruler-cpi",
        est=cpi_curr.cpi_yoy,
        lo=lo_y,
        hi=hi_y,
        ref=last_cpi_yoy,
        ref_label=f"INS, {_fmt_month_ro(cpi_curr.last_cpi_period, short=True)}",
        color=SIGNAL,
    )
    gdp_ruler = _range_ruler(
        ruler_id="ruler-gdp",
        est=gdp_fcst.qoq_sa,
        lo=lo_gq,
        hi=hi_gq,
        ref=last_gdp_qoq,
        ref_label=f"INS, {gdp_last_tag}",
        color=GDP_BLUE,
    )

    # ---- what drives the CPI estimate
    comp_sorted = cpi_comp_df.sort_values("contrib_mom_pp", ascending=False)
    cpi_contrib_html = _bar_rows(
        [
            (
                _COMP_RO.get(r["component"], r["component"]),
                f"{_num(r['weight_pct'], 1)}% din coș, "
                f"prețuri {_pct(r['pred_mom_pct'], sign=True)}",
                float(r["contrib_mom_pp"]),
            )
            for _, r in comp_sorted.iterrows()
        ],
        empty_msg="Nu există încă o descompunere pentru luna aceasta.",
    )
    biggest = comp_sorted.iloc[0] if not comp_sorted.empty else None
    biggest_txt = (
        f"Cel mai mult contează {_COMP_RO.get(biggest['component'], '').lower()}: "
        f"{_pp(float(biggest['contrib_mom_pp']), sign=True)} din total."
        if biggest is not None
        else ""
    )

    # 7-day move on the annual rate (components + surprise of the latest INS print)
    yoy_scale = (1.0 + cpi_curr.cpi_yoy / 100.0) / max(1e-6, 1.0 + cpi_curr.cpi_mom / 100.0)
    move_yoy = (
        cpi_comp_df["move_7d_yoy_pp"]
        if "move_7d_yoy_pp" in cpi_comp_df.columns
        else cpi_comp_df["move_7d_pp"] * yoy_scale
    )
    prev_surp = (
        float(cpi_comp_df["prev_ins_surprise_yoy_pp"].iloc[0])
        if "prev_ins_surprise_yoy_pp" in cpi_comp_df.columns and not cpi_comp_df.empty
        else (cpi_curr.cpi_yoy - cpi_prev.cpi_yoy) - float(move_yoy.sum())
    )
    move_items = [
        (_COMP_RO.get(r["component"], r["component"]), "", float(move_yoy.iloc[i]))
        for i, (_, r) in enumerate(cpi_comp_df.iterrows())
    ]
    if abs(prev_surp) >= 0.005:
        move_items.insert(
            0,
            (
                f"Cifra INS pentru {cpi_last_month}",
                "diferența față de ce estimam acum o săptămână",
                prev_surp,
            ),
        )
    cpi_move_html = _bar_rows(
        move_items, empty_msg="Estimarea nu s-a mișcat în ultima săptămână."
    )
    if abs(cpi_move_7d) < 0.005:
        move_sentence = "Față de acum o săptămână, estimarea a rămas pe loc."
    else:
        verb = "a urcat" if cpi_move_7d > 0 else "a coborât"
        move_sentence = (
            f"Față de acum o săptămână, estimarea {verb} cu {_pp(abs(cpi_move_7d))}."
        )

    gdp_news_html = _bar_rows(
        [
            (
                _SERIES_RO.get(r["series_id"], r["series_id"]),
                f"date pentru {_fmt_month_ro(r['month'])}"
                if r["series_id"] != "model_reestimation_and_gdp_lag"
                else "",
                float(r["impact_qoq_pp"]),
            )
            for _, r in gdp_news_df.head(8).iterrows()
        ],
        empty_msg="Nu au apărut date lunare noi pentru PIB în ultima săptămână.",
        digits=3,
    )

    # ---- social cards
    _write_card_svg_and_png(
        cards_dir,
        "cpi_card",
        _render_social_card_svg(
            kicker=f"Estimare din {_fmt_date_ro(cpi_curr.origin)}",
            headline=f"Inflația anuală pentru {cpi_month}",
            main_val=_pct(cpi_curr.cpi_yoy),
            range_txt=f"Interval de 80%: {_pct(lo_y)} – {_pct(hi_y)}",
            ref_txt=f"Ultima cifră INS ({cpi_last_month}): {_pct(last_cpi_yoy)}",
            rows=[
                (
                    _COMP_RO.get(r["component"], r["component"]),
                    _pp(float(r["contrib_mom_pp"]), sign=True),
                    float(r["contrib_mom_pp"]),
                )
                for _, r in comp_sorted.iterrows()
            ],
            note="Contribuții la creșterea lunară a prețurilor",
            accent=SIGNAL,
        ),
    )
    _write_card_svg_and_png(
        cards_dir,
        "gdp_card",
        _render_social_card_svg(
            kicker=f"Experimental · {_fmt_date_ro(gdp_fcst.origin)}",
            headline=f"Creșterea PIB în {gdp_q_tag}, față de trimestrul anterior",
            main_val=_pct(gdp_fcst.qoq_sa, sign=True),
            range_txt=f"Interval de 80%: {_pct(lo_gq, sign=True)} – {_pct(hi_gq, sign=True)}",
            ref_txt=f"Ultima cifră INS ({gdp_last_tag}): {_pct(last_gdp_qoq, sign=True)}",
            rows=[
                (
                    f"{_MODEL_RO[m]} (pondere {_num(mw[m] * 100, 0)}%)",
                    _pct(mq[m], sign=True),
                    float(mq[m]),
                )
                for m in ("bridge", "dfm", "midas")
            ],
            note="Estimările celor trei modele, serie ajustată sezonier",
            accent=GDP_BLUE,
        ),
    )

    # ---- accuracy: plain findings first, tables after
    def _inf_row(tid: str, h: int) -> pd.Series | None:
        sub = inf_sum[(inf_sum["target_id"] == tid) & (inf_sum["horizon_days"] == h)]
        return None if sub.empty else sub.iloc[0]

    findings: list[str] = []
    r_y7 = _inf_row("ins_cpi_yoy", 7)
    if r_y7 is not None:
        gain = (1.0 - float(r_y7["rel_rmse_vs_rw"])) * 100.0
        findings.append(
            f"<li><b>Inflația anuală.</b> Cu o săptămână înainte de comunicat, eroarea tipică "
            f"a fost de {_pp(float(r_y7['rmse']))}, cu {_num(gain, 0)}% mai mică decât dacă ai "
            "presupune că rămâne cifra din luna precedentă. Cifra INS a căzut în intervalul de "
            f"80% în {_num(float(r_y7['cov_80']) * 100, 0)}% din luni.</li>"
        )
    if not inf_subperiods.empty:
        shock = inf_subperiods[
            (inf_subperiods["target_id"] == "ins_cpi_yoy")
            & (inf_subperiods["subperiod"] == "shocks")
        ]
        normal = inf_subperiods[
            (inf_subperiods["target_id"] == "ins_cpi_yoy")
            & (inf_subperiods["subperiod"] == "normal")
        ]
        if not shock.empty and not normal.empty:
            findings.append(
                "<li><b>Lunile cu schimbări de taxe sunt cele grele.</b> În lunile normale "
                f"eroarea tipică a fost {_pp(float(normal.iloc[0]['rmse']))}. În cele "
                f"{int(shock.iloc[0]['n_obs'])} de luni cu modificări de TVA, accize sau "
                f"tarife la energie a crescut la {_pp(float(shock.iloc[0]['rmse']))}.</li>"
            )
    gdp_ex = (
        gdp_subperiods[
            (gdp_subperiods["target_id"] == "ins_gdp_qoq_sa")
            & (gdp_subperiods["subperiod"] == "ex_covid")
            & (gdp_subperiods["model"] == "gdp_ensemble")
        ]
        if not gdp_subperiods.empty
        else pd.DataFrame()
    )
    gdp_gain_txt = ""
    if not gdp_ex.empty:
        g = gdp_ex.iloc[0]
        gdp_gain = (1.0 - float(g["rel_rmse_vs_hm"])) * 100.0
        gdp_gain_txt = (
            f"Fără anii de pandemie, modelul combinat greșește cu {_num(gdp_gain, 0)}% mai "
            "puțin decât media istorică a creșterii"
            if gdp_gain > 0
            else "Fără anii de pandemie, modelul combinat nu bate media istorică a creșterii"
        )
        findings.append(
            f"<li><b>PIB-ul e mai greu.</b> {gdp_gain_txt}, iar diferența nu e "
            f"semnificativă statistic (p = {_num(float(g['dm_p_vs_hm']), 2)}). De aceea "
            "estimarea PIB e marcată ca experimentală.</li>"
        )

    inf_rows = [
        [
            html.escape(_TARGET_RO.get(r["target_id"], str(r["target_id"]))),
            f"{int(r['horizon_days'])} zile",
            str(int(r["n_obs"])),
            _pp(float(r["rmse"])),
            _pp(float(r["rw_rmse"])),
            _gain_cell(r["rel_rmse_vs_rw"]),
            _p_cell(r["dm_p_vs_rw"]),
            f"{_num(float(r['cov_80']) * 100, 0)}%",
        ]
        for _, r in inf_sum.sort_values(
            ["target_id", "horizon_days"], ascending=[False, False]
        ).iterrows()
    ]
    inf_headers = [
        "Indicator",
        "Înainte de comunicat",
        "Luni",
        _abbr("Eroare tipică", "RMSE, în puncte procentuale"),
        _abbr("Metoda naivă", "Eroarea dacă presupui că rămâne ultima cifră INS"),
        "Eroare față de metoda naivă",
        _abbr("p", "Testul Diebold-Mariano; sub 0,05 diferența e semnificativă"),
        _abbr("În interval", "Cât de des a căzut cifra INS în intervalul de 80%"),
    ]
    inf_main_tbl = _table(
        inf_headers,
        [row for row in inf_rows if row[1] in ("7 zile", "30 zile")],
        num_from=2,
    )
    inf_full_tbl = _table(inf_headers, inf_rows, num_from=2)

    gdp_rows: list[list[str]] = []
    if not gdp_subperiods.empty:
        for _, r in gdp_subperiods[
            (gdp_subperiods["target_id"] == "ins_gdp_qoq_sa")
            & gdp_subperiods["model"].isin(["gdp_ensemble", "gdp_equal"])
        ].iterrows():
            gdp_rows.append(
                [
                    html.escape(_MODEL_RO.get(r["model"], str(r["model"]))),
                    "fără 2020–2021" if r["subperiod"] == "ex_covid" else "2016–2026",
                    str(int(r["n_obs"])),
                    _pp(float(r["rmse"])),
                    _pp(float(r["hist_mean_rmse"])),
                    _gain_cell(r["rel_rmse_vs_hm"]),
                    _p_cell(r["dm_p_vs_hm"]),
                ]
            )
    gdp_tbl = _table(
        [
            "Model",
            "Perioadă",
            "Trimestre",
            _abbr("Eroare tipică", "RMSE, în puncte procentuale"),
            _abbr("Media istorică", "Eroarea dacă estimezi creșterea medie de până atunci"),
            "Eroare față de medie",
            _abbr("p", "Testul Diebold-Mariano; sub 0,05 diferența e semnificativă"),
        ],
        gdp_rows,
        num_from=2,
    )
    gdp_full = gdp_sum[
        gdp_sum["model"].isin(["gdp_ensemble", "gdp_equal", "bridge", "dfm", "midas"])
    ]
    gdp_full_tbl = _table(
        ["Indicator", "Comparat cu", "Model", "Zile", "Eroare tipică", "Media istorică",
         "Eroare față de medie", "În interval"],
        [
            [
                html.escape(_TARGET_RO.get(r["target_id"], str(r["target_id"]))),
                html.escape(_EVAL_RO.get(r["eval_target"], str(r["eval_target"]))),
                html.escape(_MODEL_RO.get(r["model"], str(r["model"]))),
                str(int(r["horizon_days"])),
                _pp(float(r["rmse"])),
                _pp(float(r["hist_mean_rmse"])),
                _gain_cell(r["rel_rmse_vs_hm"]),
                f"{_num(float(r['cov_80']) * 100, 0)}%",
            ]
            for _, r in gdp_full.iterrows()
        ],
        num_from=3,
    )

    # ---- prose bits that depend on numbers
    if cpi_curr.cpi_mom >= 0.05:
        mom_sentence = f"De la o lună la alta, prețurile ar urca cu {_pct(cpi_curr.cpi_mom)}."
    elif cpi_curr.cpi_mom <= -0.05:
        mom_sentence = (
            f"De la o lună la alta, prețurile ar scădea cu {_pct(abs(cpi_curr.cpi_mom))}."
        )
    else:
        mom_sentence = "De la o lună la alta, prețurile ar rămâne cam pe loc."
    if lo_gq < 0 < hi_gq:
        gdp_range_sentence = (
            f"Intervalul de 80% merge de la {_pct(lo_gq, sign=True)} la "
            f"{_pct(hi_gq, sign=True)}, așa că nici o scădere nu poate fi exclusă."
        )
    else:
        gdp_range_sentence = (
            f"Intervalul de 80% merge de la {_pct(lo_gq, sign=True)} la "
            f"{_pct(hi_gq, sign=True)}."
        )
    n_real = int(regime_counts.get("real_vintages", 0))
    n_other = n_series - n_real
    meta_desc = (
        f"Inflația din {cpi_month}, estimată de Semnal: {_pct(cpi_curr.cpi_yoy)}. "
        f"PIB {gdp_q_tag}: {_pct(gdp_fcst.qoq_sa, sign=True)} față de trimestrul anterior. "
        f"Estimări săptămânale înainte de INS, de {AUTHOR_NAME}."
    )
    og_title = f"Inflația din {cpi_month}, estimată înainte de INS: {_pct(cpi_curr.cpi_yoy)}"
    year = origin.year

    html_doc = f"""<!doctype html>
<html lang="ro">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Semnal: inflația și PIB-ul României, estimate înainte de INS</title>
<meta name="description" content="{html.escape(meta_desc)}"/>
<meta name="author" content="{html.escape(AUTHOR_NAME)}"/>
<link rel="canonical" href="{SITE_URL}"/>
<meta property="og:type" content="website"/>
<meta property="og:locale" content="ro_RO"/>
<meta property="og:url" content="{SITE_URL}"/>
<meta property="og:title" content="{html.escape(og_title)}"/>
<meta property="og:description" content="{html.escape(meta_desc)}"/>
<meta property="og:image" content="{SITE_URL}cards/cpi_card.png"/>
<meta property="og:image:width" content="1200"/>
<meta property="og:image:height" content="630"/>
<meta name="twitter:card" content="summary_large_image"/>
<meta name="twitter:title" content="{html.escape(og_title)}"/>
<meta name="twitter:description" content="{html.escape(meta_desc)}"/>
<meta name="twitter:image" content="{SITE_URL}cards/cpi_card.png"/>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&display=swap"/>
<style>{_CSS}</style>
</head>
<body>
<header class="top">
  <div class="wrap">
    <a class="wordmark" href="#">Semnal<span>.</span></a>
    <nav aria-label="Secțiuni">
      <a href="#inflatie">Inflație</a>
      <a href="#pib">PIB</a>
      <a href="#acuratete">Acuratețe</a>
      <a href="#metoda">Cum funcționează</a>
      <a href="#despre">Despre</a>
    </nav>
    <p class="byline-top">de <a href="#despre">{html.escape(AUTHOR_NAME)}</a></p>
  </div>
</header>

<main>
<div class="wrap hero" id="inflatie">
  <p class="stamp">Actualizat {_fmt_date_ro(origin, weekday=True)}</p>
  <h1>Inflația pentru {html.escape(cpi_month)} ar trebui să iasă în jur de
    <span class="fig">{_pct(cpi_curr.cpi_yoy)}</span></h1>
  <p class="lede">Semnal estimează în fiecare săptămână inflația și creșterea economică a
    României, înainte ca INS să publice cifrele oficiale. Fiecare estimare rămâne publică,
    ca să poată fi verificată după comunicat.</p>
  {cpi_ruler}
  <dl class="facts">
    <div><dt>Interval de 80%</dt>
      <dd>{_pct(lo_y)} – {_pct(hi_y)}<small>cât de larg a fost necesar în trecut ca să
      prindă cifra INS 8 luni din 10</small></dd></div>
    <div><dt>Ultima cifră INS</dt>
      <dd>{_pct(last_cpi_yoy)}<small>pentru {html.escape(cpi_last_month)}</small></dd></div>
    <div><dt>Comunicatul INS pentru {html.escape(cpi_month)}</dt>
      <dd>mijlocul lui {_month_after(cpi_curr.period, 1)}<small>{html.escape(move_sentence)}
      </small></dd></div>
  </dl>
</div>

<section class="tinted" id="ce-misca">
  <div class="wrap">
    <h2>Ce urcă și ce coboară prețurile în {html.escape(cpi_month)}</h2>
    <p class="sub">{html.escape(mom_sentence)} Inflația e estimată separat pentru cinci grupe
      din coșul INS și apoi adunată cu ponderile oficiale. {html.escape(biggest_txt)}</p>
    <div class="cols">
      <div>
        <h3>Contribuția fiecărei grupe la luna aceasta</h3>
        <p class="note">În puncte procentuale din creșterea lunară de
          {_pct(cpi_curr.cpi_mom, sign=True)}. Interval de 80%: {_pct(lo_m, sign=True)} –
          {_pct(hi_m, sign=True)}.</p>
        {cpi_contrib_html}
      </div>
      <div>
        <h3>Ce s-a schimbat față de săptămâna trecută</h3>
        <p class="note">Efectul datelor noi asupra inflației anuale. Totalul este
          {_pp(cpi_move_7d, sign=True)}.</p>
        {cpi_move_html}
      </div>
    </div>
  </div>
</section>

<section id="istoric-ipc">
  <div class="wrap cols-wide">
    <div>
      <h2>Cum ar fi arătat estimările în ultimii doi ani</h2>
      <div class="legend">
        <span><i class="l-line" style="background:{SIGNAL}"></i>Semnal, cu 7 zile înainte</span>
        <span><i class="l-dot"></i>cifra INS</span>
      </div>
      {svg_cpi_chart}
    </div>
    <div class="prose">
      <p>Linia arată ce ar fi estimat modelul cu o săptămână înainte de fiecare comunicat,
        folosind doar datele publicate până în acea zi. Punctele sunt cifrele anunțate de
        INS.</p>
      <p class="note">Sunt rezultate dintr-un test pe date istorice. Estimările făcute în
        timp real se adună în <a href="#jurnal">jurnalul de mai jos</a>.</p>
      <p class="note"><a href="cards/cpi_card.png" download="semnal-inflatie.png">Descarcă
        imaginea pentru LinkedIn</a> · <a href="data/inflation_backtest.csv">datele (CSV)</a>
      </p>
    </div>
  </div>
</section>

<section class="tinted" id="pib">
  <div class="wrap">
    <h2>Economia în {html.escape(gdp_q_tag)}<span class="tag">experimental</span></h2>
    <p class="verdict">Estimarea pentru creșterea față de trimestrul anterior este
      <b>{_pct(gdp_fcst.qoq_sa, sign=True)}</b>.</p>
    <p class="sub">{html.escape(gdp_range_sentence)} Față de același trimestru de anul trecut,
      creșterea ar fi {_pct(gdp_fcst.yoy_sa, sign=True)} (interval {_pct(lo_gy, sign=True)} –
      {_pct(hi_gy, sign=True)}).</p>
    {gdp_ruler}
    <div class="cols" style="margin-top:48px">
      <div>
        <h3>De ce e experimental</h3>
        <p>{html.escape(gdp_gain_txt + "." if gdp_gain_txt else "")} O parte din indicatorii
          lunari folosiți nu au încă istoric real de publicare, așa că testul pe date istorice
          e probabil puțin mai optimist decât realitatea. Îl public pentru că e util, dar nu îl
          tratez la fel de serios ca estimarea de inflație.</p>
        <p class="note">Cele trei modele dau: Bridge {_pct(mq['bridge'], sign=True)},
          model cu factori {_pct(mq['dfm'], sign=True)}, MIDAS {_pct(mq['midas'], sign=True)}.
          Estimarea finală le combină după cât de bine au mers recent.</p>
        <h3 style="margin-top:28px">Date noi în ultima săptămână</h3>
        {gdp_news_html}
      </div>
      <div>
        <h3>Estimări și cifre INS, ultimii patru ani</h3>
        <div class="legend">
          <span><i class="l-line" style="background:{GDP_BLUE}"></i>Semnal, cu 7 zile
            înainte</span>
          <span><i class="l-dot"></i>prima estimare INS</span>
        </div>
        {svg_gdp_chart}
        <p class="note"><a href="cards/gdp_card.png" download="semnal-pib.png">Imaginea
          pentru LinkedIn</a> · <a href="data/gdp_backtest.csv">datele (CSV)</a></p>
      </div>
    </div>
  </div>
</section>

<section id="acuratete">
  <div class="wrap">
    <h2>Cât de bine a nimerit</h2>
    <p class="sub">Până la primele comunicate verificate în timp real, cifrele de aici vin
      dintr-un test pe 2016–2026: pentru fiecare lună, modelul a primit doar datele
      publicate până atunci și a fost comparat cu metode simple.</p>
    <ul class="findings">{"".join(findings)}</ul>
    <h3 style="margin-top:36px">Inflație</h3>
    {inf_main_tbl}
    <details><summary>Toate orizonturile (30, 14, 7 și 2 zile)</summary>{inf_full_tbl}</details>
    <h3 style="margin-top:36px">PIB, față de trimestrul anterior (cu 7 zile înainte)</h3>
    {gdp_tbl}
    <details><summary>Toate combinațiile de model, orizont și revizuiri</summary>
      {gdp_full_tbl}</details>

    <h3 style="margin-top:56px" id="jurnal">Jurnalul estimărilor</h3>
    {live_log_html}
  </div>
</section>

<section class="tinted method" id="metoda">
  <div class="wrap cols-wide">
    <div class="prose">
      <h2>Cum funcționează</h2>
      <p>Inflația e estimată separat pentru alimente, carburanți, electricitate și gaze,
        alte bunuri și servicii, apoi adunată cu ponderile din coșul INS. Carburanții vin din
        prețurile săptămânale raportate Comisiei Europene. Schimbările de TVA, accize și
        tarife la energie vin dintr-un calendar construit de mână, cu data la care au fost
        anunțate și data la care intră în vigoare.</p>
      <p>Pentru PIB folosesc trei modele clasice de nowcasting: ecuații bridge, MIDAS și un
        model dinamic cu factori. Indicatorii lunari sunt producția industrială, comerțul,
        construcțiile, exporturile și anchetele Comisiei Europene.</p>
      <p>Fiecare valoare din baza de date are data la care a fost publicată, ca testele să nu
        folosească informații care nu existau la momentul respectiv. Din {n_series} de serii,
        {n_real} au istoric real de publicare. Pentru celelalte {n_other} simulez
        întârzierea obișnuită de publicare, dar folosesc valorile revizuite.</p>
    </div>
    <div>
      <h3>Date deschise</h3>
      <p class="note">Licență CC-BY 4.0: le poți folosi oricum, cu mențiunea sursei.</p>
      <ul class="downloads">
        <li><a href="data/nowcasts.csv">nowcasts.csv</a> <span>toate estimările salvate</span></li>
        <li><a href="data/inflation_backtest.csv">inflation_backtest.csv</a>
          <span>testul istoric pentru inflație</span></li>
        <li><a href="data/gdp_backtest.csv">gdp_backtest.csv</a>
          <span>testul istoric pentru PIB</span></li>
        <li><a href="data/administrative_measures.csv">administrative_measures.csv</a>
          <span>calendarul de taxe și tarife</span></li>
      </ul>
      <p class="note" style="margin-top:18px">Surse: INS, BNR, Eurostat, Comisia Europeană,
        FAO, FRED. Codul e pe <a href="{AUTHOR_GITHUB}">GitHub</a>.</p>
    </div>
  </div>
</section>

<section class="about" id="despre">
  <div class="wrap cols-wide">
    <div class="prose">
      <h2>Despre mine</h2>
      <p class="who">Salut, sunt {html.escape(AUTHOR_NAME)}. Semnal e proiectul meu personal.</p>
      <p>{html.escape(AUTHOR_BIO)}</p>
      <p>Dacă scrii despre economie, lucrezi cu prognoze sau ai găsit o greșeală, scrie-mi.
        Răspund la orice mesaj despre proiect.</p>
      <div class="btns">
        <a class="btn solid" href="{AUTHOR_LINKEDIN}" target="_blank" rel="noopener">Scrie-mi
          pe LinkedIn</a>
        <a class="btn" href="{AUTHOR_GITHUB}" target="_blank" rel="noopener">Vezi codul pe
          GitHub</a>
      </div>
    </div>
    <div>
      <div class="cite">
        <p><strong>Dacă folosești datele, te rog să citezi:</strong></p>
        <p>{html.escape(AUTHOR_NAME)} ({year}). <em>Semnal: estimări săptămânale pentru inflația
          și PIB-ul României.</em> {SITE_URL}</p>
      </div>
      <div class="share">
        <a href="https://www.linkedin.com/sharing/share-offsite/?url={SITE_URL}"
          target="_blank" rel="noopener">Distribuie pe LinkedIn</a>
        <a href="cards/cpi_card.png" download="semnal-inflatie.png">Imaginea cu estimarea</a>
      </div>
    </div>
  </div>
</section>
</main>

<footer>
  <div class="wrap">© {year} {html.escape(AUTHOR_NAME)}. Datele și metodologia sunt sub
    licență CC-BY 4.0. {CODE_LICENSE_NOTE} Semnal nu e afiliat cu INS sau BNR.</div>
</footer>
<script>{_JS}</script>
</body>
</html>
"""

    index_path = out_dir / "index.html"
    index_path.write_text(html_doc, encoding="utf-8")
    return index_path
