"""European Commission Weekly Oil Bulletin: Romania weekly pump fuel prices.

Verified against energy.ec.europa.eu on 2026-12-14.
The EC publishes `Weekly_Oil_Bulletin_Prices_History_maticni_4web.xlsx` weekly; prices
are reported in EUR per 1,000 litres alongside `RO_exchange_rate` (EUR per 1 RON), so
`price / RO_exchange_rate / 1000` yields exact RON per litre.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from io import BytesIO

import httpx
import pandas as pd

from semnal.ingestion.base import Ingestor, SeriesSpec, make_client

OIL_LANDING_URL = "https://energy.ec.europa.eu/data-and-analysis/weekly-oil-bulletin_en"

_SHEETS = (
    (
        "Prices with taxes",
        {
            "RO_price_with_tax_euro95": "ec_oil_ro_euro95_ron",
            "RO_price_with_tax_diesel": "ec_oil_ro_diesel_ron",
        },
    ),
    (
        "Prices wo taxes",
        {
            "RO_price_wo_tax_euro95": "ec_oil_ro_euro95_notax_ron",
            "RO_price_wo_tax_diesel": "ec_oil_ro_diesel_notax_ron",
        },
    ),
)

_OBS_COLUMNS = ["series_id", "period", "value", "vintage_date"]


class EcOilIngestor(Ingestor):
    source = "ec_oil"
    vintage_note = (
        "Weekly Monday pump prices are distributed by EC on Thursday; vintage = period + 3 days."
    )
    series = (
        SeriesSpec(
            "ec_oil_ro_euro95_ron",
            "Euro-super 95 pump price incl. taxes, Romania",
            "W",
            "RON/L",
            "RO_price_with_tax_euro95",
            True,
        ),
        SeriesSpec(
            "ec_oil_ro_diesel_ron",
            "Automotive diesel pump price incl. taxes, Romania",
            "W",
            "RON/L",
            "RO_price_with_tax_diesel",
            True,
        ),
        SeriesSpec(
            "ec_oil_ro_euro95_notax_ron",
            "Euro-super 95 pump price excl. taxes, Romania",
            "W",
            "RON/L",
            "RO_price_wo_tax_euro95",
            True,
        ),
        SeriesSpec(
            "ec_oil_ro_diesel_notax_ron",
            "Automotive diesel pump price excl. taxes, Romania",
            "W",
            "RON/L",
            "RO_price_wo_tax_diesel",
            True,
        ),
    )

    def fetch(self, client: httpx.Client, max_rows: int | None = 12) -> pd.DataFrame:
        landing = client.get(OIL_LANDING_URL)
        landing.raise_for_status()
        history_url = extract_oil_history_url(landing.text)
        resp = client.get(history_url)
        resp.raise_for_status()
        return parse_oil_bulletin_excel(resp.content, max_rows=max_rows)

    def run_history(self, client: httpx.Client | None = None) -> pd.DataFrame:
        own_client = client is None
        client = client or make_client()
        try:
            df = self.fetch(client, max_rows=None)
        finally:
            if own_client:
                client.close()
        self.validate(df)
        return df


def extract_oil_history_url(html: str) -> str:
    match = re.search(r'href="([^"]*Prices_History[^"]*)"', html, re.I)
    if not match:
        raise ValueError("ec_oil: could not find Weekly Oil Bulletin history link on landing page")
    url = match.group(1).strip()
    if url.startswith("/"):
        return f"https://energy.ec.europa.eu{url}"
    return url


def parse_oil_bulletin_excel(content: bytes, max_rows: int | None = None) -> pd.DataFrame:
    xl = pd.ExcelFile(BytesIO(content), engine="openpyxl")
    today = date.today()
    rows: list[dict] = []

    for sheet_name, col_map in _SHEETS:
        if sheet_name not in xl.sheet_names:
            continue
        df = pd.read_excel(xl, sheet_name=sheet_name, header=None)
        col_headers = {str(v).strip(): idx for idx, v in enumerate(df.iloc[0]) if pd.notna(v)}
        fx_col = col_headers.get("RO_exchange_rate")
        if fx_col is None:
            continue

        target_cols = {sid: col_headers[col] for col, sid in col_map.items() if col in col_headers}
        if not target_cols:
            continue

        # Data rows start right after the Date/unit header rows (rows 0..2).
        start_row = 3
        end_row = len(df) if max_rows is None else min(len(df), start_row + max_rows)
        for r_idx in range(start_row, end_row):
            raw_dt = df.iloc[r_idx, 0]
            if pd.isna(raw_dt):
                continue
            try:
                period = pd.Timestamp(raw_dt).date()
            except (ValueError, TypeError):
                continue
            fx = _pos_float(df.iloc[r_idx, fx_col])
            if fx is None:
                continue
            vintage = min(period + timedelta(days=3), today)
            for series_id, col_idx in target_cols.items():
                eur_1000l = _pos_float(df.iloc[r_idx, col_idx])
                if eur_1000l is None:
                    continue
                rows.append(
                    {
                        "series_id": series_id,
                        "period": period,
                        "value": eur_1000l / fx / 1000.0,
                        "vintage_date": vintage,
                    }
                )

    if not rows:
        return pd.DataFrame(columns=_OBS_COLUMNS)
    return pd.DataFrame(rows, columns=_OBS_COLUMNS)


def _pos_float(val: object) -> float | None:
    if val is None or isinstance(val, bool) or pd.isna(val):
        return None
    try:
        num = float(val)
    except (ValueError, TypeError):
        return None
    return num if num > 0 else None
