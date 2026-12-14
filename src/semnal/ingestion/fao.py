"""FAO Food Price Index: monthly global food and commodity sub-indices (2014-2016=100).

Verified against fao.org on 2026-12-14.
Published monthly in the first week of the following month; for historical rows,
vintage_date is set conservatively to the 7th of the following month (and the
HTTP Last-Modified date for the most recent two months so revisions are tracked).
"""

from __future__ import annotations

import csv
import re
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from io import StringIO

import httpx
import pandas as pd

from semnal.ingestion.base import Ingestor, SeriesSpec

FAO_LANDING_URL = "https://www.fao.org/worldfoodsituation/foodpricesindex/en/"

_COLUMNS = {
    "Food Price Index": ("fao_food_price_index", "FAO Food Price Index (2014-2016=100)"),
    "Meat": ("fao_meat_index", "FAO Meat Price Index (2014-2016=100)"),
    "Dairy": ("fao_dairy_index", "FAO Dairy Price Index (2014-2016=100)"),
    "Cereals": ("fao_cereals_index", "FAO Cereals Price Index (2014-2016=100)"),
    "Oils": ("fao_oils_index", "FAO Vegetable Oils Price Index (2014-2016=100)"),
    "Sugar": ("fao_sugar_index", "FAO Sugar Price Index (2014-2016=100)"),
}
_OBS_COLUMNS = ["series_id", "period", "value", "vintage_date"]


class FaoFoodIngestor(Ingestor):
    source = "fao"
    vintage_note = (
        "Published in the first week of the following month; historical rows use the 7th of "
        "the following month and recent months use the HTTP Last-Modified date."
    )
    series = tuple(
        SeriesSpec(sid, name, "M", "index", col, True) for col, (sid, name) in _COLUMNS.items()
    )

    def fetch(self, client: httpx.Client) -> pd.DataFrame:
        landing = client.get(FAO_LANDING_URL)
        landing.raise_for_status()
        csv_url = extract_fao_csv_url(landing.text)
        resp = client.get(csv_url)
        resp.raise_for_status()
        last_mod = _parse_last_modified(resp.headers.get("last-modified"))
        return parse_fao_csv(resp.text, last_modified=last_mod)


def extract_fao_csv_url(html: str) -> str:
    match = re.search(r'href="([^"]*food_price_indices_data\.csv[^"]*)"', html, re.I)
    if not match:
        raise ValueError("fao: could not find food_price_indices_data.csv link on landing page")
    url = match.group(1).replace("&amp;", "&").strip()
    if url.startswith("/"):
        return f"https://www.fao.org{url}"
    return url


def parse_fao_csv(csv_text: str, last_modified: date | None = None) -> pd.DataFrame:
    ref_date = last_modified or date.today()
    recent_cutoff = ref_date - timedelta(days=65)
    reader = csv.reader(StringIO(csv_text))
    header_map: dict[str, int] | None = None
    rows: list[dict] = []

    for raw in reader:
        if not raw:
            continue
        first = raw[0].strip()
        if header_map is None:
            if first == "Date":
                header_map = {col.strip(): idx for idx, col in enumerate(raw) if col.strip()}
            continue
        if not re.fullmatch(r"\d{4}-\d{2}", first):
            continue
        period = pd.Period(first, freq="M").start_time.date()
        # Next month's 7th day as historical publication proxy; HTTP Last-Modified for latest.
        next_month_7 = (pd.Timestamp(period) + pd.DateOffset(months=1)).date().replace(day=7)
        vintage = ref_date if period >= recent_cutoff else min(next_month_7, ref_date)
        for col_name, (series_id, _) in _COLUMNS.items():
            idx = header_map.get(col_name)
            if idx is None or idx >= len(raw):
                continue
            txt = raw[idx].strip()
            if not txt:
                continue
            rows.append(
                {
                    "series_id": series_id,
                    "period": period,
                    "value": float(txt),
                    "vintage_date": vintage,
                }
            )
    if not rows:
        return pd.DataFrame(columns=_OBS_COLUMNS)
    return pd.DataFrame(rows, columns=_OBS_COLUMNS)


def _parse_last_modified(header: str | None) -> date | None:
    if not header:
        return None
    try:
        return parsedate_to_datetime(header).date()
    except (TypeError, ValueError):
        return None
