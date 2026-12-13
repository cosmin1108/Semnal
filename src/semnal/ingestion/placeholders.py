"""Sources planned for month 1 whose access details are not verified yet.

Each one raises NotImplementedError until someone checks the real URL, file format and
series codes. Do not fill these in from memory.
"""

from __future__ import annotations

import httpx
import pandas as pd

from semnal.ingestion.base import Ingestor, SeriesSpec


class _NotYetImplemented(Ingestor):
    todo: str = ""

    def fetch(self, client: httpx.Client) -> pd.DataFrame:
        raise NotImplementedError(f"{self.source}: {self.todo}")


class InsPressReleaseIngestor(_NotYetImplemented):
    """INS press releases: CPI (target) with component weights, GDP flash 'semnal' (target)."""

    source = "ins_press"
    vintage_note = "Vintage = press release date."
    todo = (
        "TODO: locate the XLS attached to the monthly CPI and quarterly GDP releases on "
        "insse.ro, record their URL pattern and sheet layout, then parse."
    )
    series = (
        SeriesSpec("ins_cpi_yoy", "CPI, annual rate (INS)", "M", "%"),
        SeriesSpec("ins_cpi_mom", "CPI, monthly rate (INS)", "M", "%"),
        SeriesSpec("ins_cpi_food_yoy", "CPI food, annual rate (INS)", "M", "%"),
        SeriesSpec("ins_cpi_nonfood_yoy", "CPI non-food goods, annual rate (INS)", "M", "%"),
        SeriesSpec("ins_cpi_services_yoy", "CPI services, annual rate (INS)", "M", "%"),
        SeriesSpec("ins_gdp_qoq_sa", "GDP, q/q growth, seasonally adjusted (INS)", "Q", "%"),
    )


class InsTempoIngestor(_NotYetImplemented):
    """INS TEMPO Online: industrial production, retail trade, construction, wages."""

    source = "ins_tempo"
    vintage_note = (
        "TEMPO shows current data only; vintage = download date unless a release date "
        "can be matched. Flag as look-ahead risk in backtests until month 2 backfill."
    )
    todo = (
        "TODO: pick TEMPO matrix codes for each indicator and decide between the CSV export "
        "and the unofficial SDMX wrapper (ins.gov2.ro). Verify both."
    )
    series = (
        SeriesSpec("ins_industrial_production", "Industrial production index", "M"),
        SeriesSpec("ins_retail_trade", "Retail trade volume index", "M"),
        SeriesSpec("ins_construction", "Construction works volume index", "M"),
        SeriesSpec("ins_net_wage", "Average net monthly wage", "M", "RON"),
    )


class EcEsiIngestor(_NotYetImplemented):
    """European Commission business and consumer surveys: ESI and consumer confidence."""

    source = "ec_esi"
    vintage_note = "Vintage = EC release date (end of the reference month)."
    todo = "TODO: find the downloadable file URL and the Romania columns, then parse."
    series = (
        SeriesSpec("ec_esi_ro", "Economic Sentiment Indicator, Romania", "M"),
        SeriesSpec("ec_consumer_confidence_ro", "Consumer confidence, Romania", "M"),
    )
