"""FRED commodity price ingestor (Brent crude oil and European TTF natural gas)."""

from __future__ import annotations

import csv
import io
from datetime import date, timedelta

import httpx
import pandas as pd

from semnal.ingestion.base import Ingestor, SeriesSpec

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

FRED_SERIES: tuple[SeriesSpec, ...] = (
    SeriesSpec(
        series_id="fred_brent_usd",
        name="Brent crude oil (Europe, FOB)",
        frequency="D",
        unit="USD/bbl",
        source_code="DCOILBRENTEU",
        verified=True,
        notes="FRED DCOILBRENTEU daily spot price; missing '.' holidays skipped.",
    ),
    SeriesSpec(
        series_id="fred_ttf_gas_usd",
        name="EU natural gas (Dutch TTF)",
        frequency="M",
        unit="USD/MMBtu",
        source_code="PNGASEUUSDM",
        verified=True,
        notes="FRED PNGASEUUSDM IMF monthly EU natural gas price.",
    ),
)


def _conservative_vintage(period_date: date, frequency: str, cap_date: date) -> date:
    if frequency == "D":
        candidate = period_date + timedelta(days=4)
    elif frequency == "M":
        if period_date.month == 12:
            next_month = date(period_date.year + 1, 1, 1)
        else:
            next_month = date(period_date.year, period_date.month + 1, 1)
        candidate = next_month + timedelta(days=7)
    else:
        candidate = period_date + timedelta(days=7)
    return min(candidate, cap_date)


def parse_fred_csv(
    text: str,
    spec: SeriesSpec,
    *,
    cap_date: date | None = None,
) -> pd.DataFrame:
    """Parse a FRED fredgraph CSV response into the canonical observation frame."""
    today = cap_date or date.today()
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or len(reader.fieldnames) < 2:
        raise ValueError(f"Unexpected FRED CSV header for {spec.series_id}: {reader.fieldnames}")

    date_col = (
        "observation_date" if "observation_date" in reader.fieldnames else reader.fieldnames[0]
    )
    val_col = (
        spec.source_code
        if spec.source_code and spec.source_code in reader.fieldnames
        else reader.fieldnames[1]
    )

    rows: list[dict[str, object]] = []
    for rec in reader:
        raw_date = (rec.get(date_col) or "").strip()
        raw_val = (rec.get(val_col) or "").strip()
        if not raw_date or not raw_val or raw_val == ".":
            continue
        try:
            period_date = date.fromisoformat(raw_date)
            value = float(raw_val)
        except ValueError:
            continue
        rows.append(
            {
                "series_id": spec.series_id,
                "period": period_date,
                "value": value,
                "vintage_date": _conservative_vintage(period_date, spec.frequency, today),
            }
        )

    return pd.DataFrame(rows, columns=["series_id", "period", "value", "vintage_date"])


class FredCommoditiesIngestor(Ingestor):
    source = "fred"
    series = FRED_SERIES
    vintage_note = (
        "FRED CSV endpoints omit per-observation publication dates; a conservative lag is "
        "applied (4d for daily Brent spot, 7d after month-end for monthly EU TTF natural gas)."
    )

    def fetch(self, client: httpx.Client) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for spec in self.series:
            url = FRED_CSV_URL.format(series_id=spec.source_code)
            resp = client.get(url)
            resp.raise_for_status()
            frames.append(parse_fred_csv(resp.text, spec))
        return pd.concat(frames, ignore_index=True)
