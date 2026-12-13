"""Common interface for all ingestors: one ingestor per data source.

Each ingestor returns a long DataFrame with columns
    series_id, period, value, vintage_date
where vintage_date is the date the value was *published*, not the download date.
If a source does not expose a publication date, the ingestor must say so in
`vintage_note` and use the most conservative date available.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx
import pandas as pd

from semnal.config import HTTP_TIMEOUT_SECONDS, USER_AGENT


@dataclass(frozen=True)
class SeriesSpec:
    series_id: str  # Semnal's internal id, e.g. 'bnr_eur_ron'
    name: str
    frequency: str  # 'D', 'W', 'M', 'Q'
    unit: str | None = None
    source_code: str | None = None  # code at the source; None until verified
    verified: bool = False  # True only after a human checked code and URL
    notes: str | None = None


class Ingestor(ABC):
    source: str
    series: tuple[SeriesSpec, ...]
    vintage_note: str = ""

    @abstractmethod
    def fetch(self, client: httpx.Client) -> pd.DataFrame:
        """Download and return observations in the long format above."""

    def run(self, client: httpx.Client | None = None) -> pd.DataFrame:
        own_client = client is None
        client = client or make_client()
        try:
            df = self.fetch(client)
        finally:
            if own_client:
                client.close()
        self.validate(df)
        return df

    def validate(self, df: pd.DataFrame) -> None:
        required = {"series_id", "period", "value", "vintage_date"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{self.source}: missing columns {sorted(missing)}")
        known = {s.series_id for s in self.series}
        unknown = set(df["series_id"]) - known
        if unknown:
            raise ValueError(f"{self.source}: unknown series {sorted(unknown)}")
        if df.empty:
            raise ValueError(f"{self.source}: no data returned (format change?)")


def make_client() -> httpx.Client:
    return httpx.Client(
        timeout=HTTP_TIMEOUT_SECONDS,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    )
