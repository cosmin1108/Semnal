"""BNR: official EUR/RON and USD/RON reference rates, published daily.

Verified against curs.bnr.ro on 2026-12-14 (BNR moved XML feeds from www.bnr.ro
to curs.bnr.ro in August 2026). The regular feed uses the 10-day XML so weekly
runs do not miss business days; yearly XML archives exist from 2005 onward.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import date

import httpx
import pandas as pd

from semnal.ingestion.base import Ingestor, SeriesSpec, make_client

FEED_URL = "https://curs.bnr.ro/nbrfxrates10days.xml"
DAILY_FEED_URL = "https://curs.bnr.ro/nbrfxrates.xml"
YEARLY_FEED_URL = "https://curs.bnr.ro/files/xml/years/nbrfxrates{year}.xml"
FIRST_ARCHIVE_YEAR = 2005

CURRENCIES = {"EUR": "bnr_eur_ron", "USD": "bnr_usd_ron"}


class BnrFxIngestor(Ingestor):
    source = "bnr"
    vintage_note = "Reference rate is published on the rate date (~13:00), so vintage = rate date."
    series = tuple(
        SeriesSpec(
            series_id=sid,
            name=f"BNR reference rate {cur}/RON",
            frequency="D",
            unit="RON",
            source_code=cur,
            verified=True,
        )
        for cur, sid in CURRENCIES.items()
    )

    def fetch(self, client: httpx.Client) -> pd.DataFrame:
        resp = client.get(FEED_URL)
        resp.raise_for_status()
        return parse_bnr_xml(resp.text)

    def fetch_history(
        self,
        client: httpx.Client,
        start_year: int = FIRST_ARCHIVE_YEAR,
        end_year: int | None = None,
    ) -> pd.DataFrame:
        """Download annual BNR XML archives from `start_year` through `end_year`."""
        end = end_year or date.today().year
        frames = []
        for year in range(start_year, end + 1):
            resp = client.get(YEARLY_FEED_URL.format(year=year))
            resp.raise_for_status()
            frames.append(parse_bnr_xml(resp.text))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def run_history(
        self,
        client: httpx.Client | None = None,
        start_year: int = FIRST_ARCHIVE_YEAR,
        end_year: int | None = None,
    ) -> pd.DataFrame:
        own_client = client is None
        client = client or make_client()
        try:
            df = self.fetch_history(client, start_year=start_year, end_year=end_year)
        finally:
            if own_client:
                client.close()
        self.validate(df)
        return df


def parse_bnr_xml(xml_text: str) -> pd.DataFrame:
    root = ET.fromstring(xml_text)
    rows = []
    for cube in root.iter():
        if _local(cube.tag) != "Cube":
            continue
        day = pd.Timestamp(cube.attrib["date"]).date()
        for rate in cube:
            if _local(rate.tag) != "Rate":
                continue
            currency = rate.attrib.get("currency")
            if currency not in CURRENCIES:
                continue
            multiplier = float(rate.attrib.get("multiplier", 1))
            rows.append(
                {
                    "series_id": CURRENCIES[currency],
                    "period": day,
                    "value": float(rate.text) / multiplier,
                    "vintage_date": day,
                }
            )
    return pd.DataFrame(rows, columns=["series_id", "period", "value", "vintage_date"])


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]
