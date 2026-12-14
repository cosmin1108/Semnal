"""Romanian electricity grid daily consumption, production, and net balance.

Verified against energiaromaniei.ro on 2026-12-14 (mirrors Transelectrica SEN
real-time telemetry aggregated to daily MW averages).
"""

from __future__ import annotations

import csv
from io import StringIO

import httpx
import pandas as pd

from semnal.ingestion.base import Ingestor, SeriesSpec

FEED_URL = "https://www.energiaromaniei.ro/api/v1/serie?bucket=1d&zile=3650&format=csv"

_METRICS = (
    ("consum", "ro_grid_consumption_mw", "Romania electricity grid daily consumption (MW)"),
    ("productie", "ro_grid_production_mw", "Romania electricity grid daily production (MW)"),
    ("sold", "ro_grid_net_import_mw", "Romania electricity grid daily net balance (MW)"),
)
_OBS_COLUMNS = ["series_id", "period", "value", "vintage_date"]


class EnergyRoIngestor(Ingestor):
    source = "energy_ro"
    vintage_note = "Real-time grid telemetry aggregated daily; vintage = observation date."
    series = tuple(
        SeriesSpec(sid, name, "D", "MW", col, True) for col, sid, name in _METRICS
    )

    def fetch(self, client: httpx.Client) -> pd.DataFrame:
        resp = client.get(FEED_URL)
        resp.raise_for_status()
        return parse_energy_ro_csv(resp.text)


def parse_energy_ro_csv(csv_text: str) -> pd.DataFrame:
    reader = csv.DictReader(StringIO(csv_text))
    rows: list[dict] = []
    for rec in reader:
        ts = (rec.get("ts") or "").strip()
        if not ts:
            continue
        day = pd.Timestamp(ts).date()
        for col, series_id, _ in _METRICS:
            raw = (rec.get(col) or "").strip()
            if not raw:
                continue
            rows.append(
                {
                    "series_id": series_id,
                    "period": day,
                    "value": float(raw),
                    "vintage_date": day,
                }
            )
    if not rows:
        return pd.DataFrame(columns=_OBS_COLUMNS)
    return pd.DataFrame(rows, columns=_OBS_COLUMNS)
