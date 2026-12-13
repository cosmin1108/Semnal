"""BNR: official EUR/RON (and other) reference rates, published daily.

TODO(verify): the feed URL below must be confirmed on bnr.ro before the first live run.
The parser expects the BNR XML layout (DataSet > Body > Cube[@date] > Rate[@currency,
@multiplier]); tests/fixtures/bnr_sample.xml is a hand-written sample of that layout,
so check it against a real download as well.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import httpx
import pandas as pd

from semnal.ingestion.base import Ingestor, SeriesSpec

# TODO(verify): daily feed URL on bnr.ro. A history feed per year also exists according
# to BNR's site; confirm its URL before using it to backfill.
FEED_URL = "https://www.bnr.ro/nbrfxrates.xml"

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
            verified=False,
        )
        for cur, sid in CURRENCIES.items()
    )

    def fetch(self, client: httpx.Client) -> pd.DataFrame:
        resp = client.get(FEED_URL)
        resp.raise_for_status()
        return parse_bnr_xml(resp.text)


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
