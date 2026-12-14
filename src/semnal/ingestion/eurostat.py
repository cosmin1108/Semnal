"""Eurostat: HICP components for Romania and Euro Area macro indicators via JSON-stat 2.0.

Verified against ec.europa.eu on 2026-12-14. Note: Eurostat discontinued
`prc_hicp_manr` in February 2026 and replaced it with `prc_hicp_minr`
(ECOICOP ver. 2, dimension `coicop18`, `unit=RCH_A`).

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
    "eurostat_hicp_ro_food_yoy": (
        "prc_hicp_minr",
        {"geo": "RO", "coicop18": "FOOD", "unit": "RCH_A"},
    ),
    "eurostat_hicp_ro_energy_yoy": (
        "prc_hicp_minr",
        {"geo": "RO", "coicop18": "NRG", "unit": "RCH_A"},
    ),
    "eurostat_hicp_ro_goods_yoy": (
        "prc_hicp_minr",
        {"geo": "RO", "coicop18": "IGD_NNRG", "unit": "RCH_A"},
    ),
    "eurostat_hicp_ro_services_yoy": (
        "prc_hicp_minr",
        {"geo": "RO", "coicop18": "SERV", "unit": "RCH_A"},
    ),
    "eurostat_gdp_ea_qoq_sa": (
        "namq_10_gdp",
        {"geo": "EA20", "unit": "CLV_PCH_PRE", "s_adj": "SCA", "na_item": "B1GQ"},
    ),
    "eurostat_ip_ea_mom_sa": (
        "sts_inpr_m",
        {"geo": "EA20", "nace_r2": "B-D", "s_adj": "SCA", "unit": "PCH_PRE"},
    ),
    "ro_rate_3m": ("irt_st_m", {"geo": "RO", "int_rt": "IRT_M3"}),
    "ro_rate_6m": ("irt_st_m", {"geo": "RO", "int_rt": "IRT_M6"}),
    "ro_yield_10y": ("irt_lt_mcby_m", {"geo": "RO", "int_rt": "MCBY"}),
    "ro_electricity_aim_gwh": (
        "nrg_cb_em",
        {"geo": "RO", "nrg_bal": "AIM", "siec": "E7000", "unit": "GWH"},
    ),
    "ro_motor_trade_sa": (
        "sts_trtu_m",
        {"geo": "RO", "nace_r2": "G45", "s_adj": "SCA", "unit": "I21", "indic_bt": "VOL_SLS"},
    ),
}


class EurostatIngestor(Ingestor):
    source = "eurostat"
    vintage_note = "Vintage = dataset 'updated' timestamp; no historical vintages from this API."
    series = (
        SeriesSpec(
            "eurostat_hicp_ro_yoy",
            "HICP Romania, annual rate of change",
            "M",
            "%",
            "prc_hicp_minr/TOTAL/RCH_A",
            True,
        ),
        SeriesSpec(
            "eurostat_hicp_ro_food_yoy",
            "HICP Romania food, annual rate of change",
            "M",
            "%",
            "prc_hicp_minr/FOOD/RCH_A",
            True,
        ),
        SeriesSpec(
            "eurostat_hicp_ro_energy_yoy",
            "HICP Romania energy, annual rate of change",
            "M",
            "%",
            "prc_hicp_minr/NRG/RCH_A",
            True,
        ),
        SeriesSpec(
            "eurostat_hicp_ro_goods_yoy",
            "HICP Romania non-energy industrial goods, annual rate of change",
            "M",
            "%",
            "prc_hicp_minr/IGD_NNRG/RCH_A",
            True,
        ),
        SeriesSpec(
            "eurostat_hicp_ro_services_yoy",
            "HICP Romania services, annual rate of change",
            "M",
            "%",
            "prc_hicp_minr/SERV/RCH_A",
            True,
        ),
        SeriesSpec(
            "eurostat_gdp_ea_qoq_sa",
            "Euro Area 20 GDP, q/q growth, SA",
            "Q",
            "%",
            "namq_10_gdp/EA20/B1GQ/CLV_PCH_PRE",
            True,
        ),
        SeriesSpec(
            "eurostat_ip_ea_mom_sa",
            "Euro Area 20 industrial production, m/m growth, SA",
            "M",
            "%",
            "sts_inpr_m/EA20/B-D/PCH_PRE",
            True,
        ),
        SeriesSpec(
            "ro_rate_3m",
            "Romania 3-month money market interest rate",
            "M",
            "%",
            "irt_st_m/RO/IRT_M3",
            True,
        ),
        SeriesSpec(
            "ro_rate_6m",
            "Romania 6-month money market interest rate",
            "M",
            "%",
            "irt_st_m/RO/IRT_M6",
            True,
        ),
        SeriesSpec(
            "ro_yield_10y",
            "Romania 10-year government bond yield (Maastricht)",
            "M",
            "%",
            "irt_lt_mcby_m/RO/MCBY",
            True,
        ),
        SeriesSpec(
            "ro_electricity_aim_gwh",
            "Romania electricity available to internal market",
            "M",
            "GWh",
            "nrg_cb_em/RO/AIM/E7000",
            True,
        ),
        SeriesSpec(
            "ro_motor_trade_sa",
            "Romania motor vehicles trade volume index (SCA, 2021=100)",
            "M",
            "index",
            "sts_trtu_m/RO/G45/VOL_SLS",
            True,
        ),
    )

    def fetch(self, client: httpx.Client) -> pd.DataFrame:
        return fetch_jsonstat_queries(client, QUERIES)


def fetch_jsonstat_queries(
    client: httpx.Client, queries: dict[str, tuple[str, dict[str, str]]]
) -> pd.DataFrame:
    frames = []
    for series_id, (dataset, filters) in queries.items():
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
