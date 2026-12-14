"""Eurostat: HICP for Romania via the JSON-stat 2.0 Statistics API.

Verified against ec.europa.eu on 2026-12-14. Note: Eurostat discontinued
`prc_hicp_manr` in February 2026 and replaced it with `prc_hicp_minr`
(ECOICOP ver. 2, dimension `coicop18=TOTAL`, `unit=RCH_A`).

Vintages: the API returns the current data only, with the dataset's last update time.
We use that update date as the vintage for values that are new or changed. Real
historical vintages (what was known in 2015) need a separate backfill (month 2).
"""

from __future__ import annotations

import httpx
import pandas as pd

from semnal.ingestion.base import Ingestor, SeriesSpec

API_BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"

# series_id -> (dataset, filters)
QUERIES: dict[str, tuple[str, dict[str, str]]] = {
    "eurostat_hicp_ro_yoy": (
        "prc_hicp_minr",
        {"geo": "RO", "coicop18": "TOTAL", "unit": "RCH_A"},
    ),
}


class EurostatIngestor(Ingestor):
    source = "eurostat"
    vintage_note = "Vintage = dataset 'updated' timestamp; no historical vintages from this API."
    series = (
        SeriesSpec(
            series_id="eurostat_hicp_ro_yoy",
            name="HICP Romania, annual rate of change",
            frequency="M",
            unit="%",
            source_code="prc_hicp_minr/TOTAL/RCH_A",
            verified=True,
        ),
    )

    def fetch(self, client: httpx.Client) -> pd.DataFrame:
        frames = []
        for series_id, (dataset, filters) in QUERIES.items():
            resp = client.get(
                f"{API_BASE}/{dataset}", params={**filters, "format": "JSON", "lang": "EN"}
            )
            resp.raise_for_status()
            frames.append(parse_jsonstat(resp.json(), series_id))
        return pd.concat(frames, ignore_index=True)


def parse_jsonstat(payload: dict, series_id: str) -> pd.DataFrame:
    """Parse a JSON-stat 2.0 response filtered down to a single series (time varies only)."""
    sizes = payload["size"]
    ids = payload["id"]
    non_time = [d for d, n in zip(ids, sizes, strict=True) if d != "time" and n != 1]
    if non_time:
        raise ValueError(f"query for {series_id} is not a single series: {non_time} vary")

    time_index: dict[str, int] = payload["dimension"]["time"]["category"]["index"]
    values = payload.get("value", {})
    updated = pd.Timestamp(payload["updated"]).date()

    rows = []
    for label, pos in time_index.items():
        value = values.get(str(pos)) if isinstance(values, dict) else values[pos]
        if value is None:
            continue
        rows.append(
            {
                "series_id": series_id,
                "period": _period_start(label),
                "value": float(value),
                "vintage_date": updated,
            }
        )
    return pd.DataFrame(rows, columns=["series_id", "period", "value", "vintage_date"])


def _period_start(label: str) -> pd.Timestamp:
    # Eurostat time labels: '2025-03' (monthly), '2025-Q1' (quarterly), '2025' (annual)
    if "-Q" in label:
        return pd.Period(label.replace("-", ""), freq="Q").start_time
    return pd.Period(label).start_time
