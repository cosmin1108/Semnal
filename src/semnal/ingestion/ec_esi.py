"""European Commission Business & Consumer Surveys (DG ECFIN), via Eurostat JSON-stat API.

Verified against ec.europa.eu on 2026-12-14 (`ei_bssi_m_r2`, `ei_bsco_m`, `ei_bsin_m_r2`,
`ei_bsse_m_r2`, `ei_bsrt_m_r2`). Note: Euro Area ESI uses `geo=EA21` since Jan 2026.
"""

from __future__ import annotations

import httpx
import pandas as pd

from semnal.ingestion.base import Ingestor, SeriesSpec
from semnal.ingestion.eurostat import fetch_jsonstat_queries

QUERIES: dict[str, tuple[str, dict[str, str]]] = {
    "ec_esi_ro": ("ei_bssi_m_r2", {"indic": "BS-ESI-I", "s_adj": "SA", "geo": "RO"}),
    "ec_consumer_confidence_ro": (
        "ei_bssi_m_r2",
        {"indic": "BS-CSMCI-BAL", "s_adj": "SA", "geo": "RO"},
    ),
    "ec_industry_confidence_ro": (
        "ei_bssi_m_r2",
        {"indic": "BS-ICI-BAL", "s_adj": "SA", "geo": "RO"},
    ),
    "ec_services_confidence_ro": (
        "ei_bssi_m_r2",
        {"indic": "BS-SCI-BAL", "s_adj": "SA", "geo": "RO"},
    ),
    "ec_retail_confidence_ro": (
        "ei_bssi_m_r2",
        {"indic": "BS-RCI-BAL", "s_adj": "SA", "geo": "RO"},
    ),
    "ec_construction_confidence_ro": (
        "ei_bssi_m_r2",
        {"indic": "BS-CCI-BAL", "s_adj": "SA", "geo": "RO"},
    ),
    "ec_price_exp_consumer_ro": (
        "ei_bsco_m",
        {"indic": "BS-PT-NY", "s_adj": "SA", "unit": "BAL", "geo": "RO"},
    ),
    "ec_price_exp_industry_ro": (
        "ei_bsin_m_r2",
        {"indic": "BS-ISPE", "s_adj": "SA", "unit": "BAL", "geo": "RO"},
    ),
    "ec_price_exp_services_ro": (
        "ei_bsse_m_r2",
        {"indic": "BS-PE3M", "s_adj": "SA", "unit": "BAL", "geo": "RO"},
    ),
    "ec_price_exp_retail_ro": (
        "ei_bsrt_m_r2",
        {"indic": "BS-RPE", "s_adj": "SA", "unit": "BAL", "geo": "RO"},
    ),
    "ec_orders_industry_ro": (
        "ei_bsin_m_r2",
        {"indic": "BS-IOB", "s_adj": "SA", "unit": "BAL", "geo": "RO"},
    ),
    "ec_esi_ea": ("ei_bssi_m_r2", {"indic": "BS-ESI-I", "s_adj": "SA", "geo": "EA21"}),
    "ec_esi_de": ("ei_bssi_m_r2", {"indic": "BS-ESI-I", "s_adj": "SA", "geo": "DE"}),
}


class EcEsiIngestor(Ingestor):
    source = "ec_esi"
    vintage_note = "Vintage = dataset 'updated' timestamp (published at end of reference month)."
    series = (
        SeriesSpec(
            "ec_esi_ro",
            "Economic Sentiment Indicator, Romania (SA)",
            "M",
            "index",
            "ei_bssi_m_r2/BS-ESI-I/RO",
            True,
        ),
        SeriesSpec(
            "ec_consumer_confidence_ro",
            "Consumer confidence, Romania (SA)",
            "M",
            "balance",
            "ei_bssi_m_r2/BS-CSMCI-BAL/RO",
            True,
        ),
        SeriesSpec(
            "ec_industry_confidence_ro",
            "Industrial confidence, Romania (SA)",
            "M",
            "balance",
            "ei_bssi_m_r2/BS-ICI-BAL/RO",
            True,
        ),
        SeriesSpec(
            "ec_services_confidence_ro",
            "Services confidence, Romania (SA)",
            "M",
            "balance",
            "ei_bssi_m_r2/BS-SCI-BAL/RO",
            True,
        ),
        SeriesSpec(
            "ec_retail_confidence_ro",
            "Retail confidence, Romania (SA)",
            "M",
            "balance",
            "ei_bssi_m_r2/BS-RCI-BAL/RO",
            True,
        ),
        SeriesSpec(
            "ec_construction_confidence_ro",
            "Construction confidence, Romania (SA)",
            "M",
            "balance",
            "ei_bssi_m_r2/BS-CCI-BAL/RO",
            True,
        ),
        SeriesSpec(
            "ec_price_exp_consumer_ro",
            "Consumer price expectations next 12M, Romania (SA)",
            "M",
            "balance",
            "ei_bsco_m/BS-PT-NY/RO",
            True,
        ),
        SeriesSpec(
            "ec_price_exp_industry_ro",
            "Industry selling price expectations next 3M, Romania (SA)",
            "M",
            "balance",
            "ei_bsin_m_r2/BS-ISPE/RO",
            True,
        ),
        SeriesSpec(
            "ec_price_exp_services_ro",
            "Services price expectations next 3M, Romania (SA)",
            "M",
            "balance",
            "ei_bsse_m_r2/BS-PE3M/RO",
            True,
        ),
        SeriesSpec(
            "ec_price_exp_retail_ro",
            "Retail price expectations next 3M, Romania (SA)",
            "M",
            "balance",
            "ei_bsrt_m_r2/BS-RPE/RO",
            True,
        ),
        SeriesSpec(
            "ec_orders_industry_ro",
            "Industry order-book assessment, Romania (SA)",
            "M",
            "balance",
            "ei_bsin_m_r2/BS-IOB/RO",
            True,
        ),
        SeriesSpec(
            "ec_esi_ea",
            "Economic Sentiment Indicator, Euro Area 21 (SA)",
            "M",
            "index",
            "ei_bssi_m_r2/BS-ESI-I/EA21",
            True,
        ),
        SeriesSpec(
            "ec_esi_de",
            "Economic Sentiment Indicator, Germany (SA)",
            "M",
            "index",
            "ei_bssi_m_r2/BS-ESI-I/DE",
            True,
        ),
    )

    def fetch(self, client: httpx.Client) -> pd.DataFrame:
        return fetch_jsonstat_queries(client, QUERIES)
