"""INS monthly activity, labour, wage, and external trade indicators.

Verified on 2026-12-14 across three official/mirrored endpoints:
  1. Eurostat JSON-stat (official INS monthly short-term statistics transmitted to
     Eurostat, SA/SCA, 2021=100): `sts_inpr_m`, `sts_trtu_m`, `sts_copr_m`,
     `une_rt_m`, `ei_eteu27_2020_m`.
  2. INS website historical monthly net wage table (RON from 2005 onward):
     https://insse.ro/cms/ro/content/câștiguri-salariale-din-1991-serie-lunară
  3. INS TEMPO API mirror (`https://api-ins.gov2.ro/api`) for retail sub-sectors
     (`COM1072`) and monthly employees count (`FOM105I`).

Look-ahead note: TEMPO/Eurostat expose current revised series rather than historical
pre-revision snapshots. Backtests on 2010-2025 must enforce realistic ~35-45 day
publication lags and flag these series as pseudo-real-time.
"""

from __future__ import annotations

import json
import re
from datetime import date

import httpx
import pandas as pd

from semnal.ingestion.base import Ingestor, SeriesSpec, make_client
from semnal.ingestion.eurostat import fetch_jsonstat_queries
from semnal.ingestion.ins_press import make_ins_client

INS_WAGE_URL = (
    "https://insse.ro/cms/ro/content/c%C3%A2%C8%99tiguri-salariale-din-1991-serie-lunar%C4%83"
)
GOV2_API_BASE = "https://api-ins.gov2.ro/api/datasets"

_EUROSTAT_QUERIES: dict[str, tuple[str, dict[str, str]]] = {
    "ins_industrial_production": (
        "sts_inpr_m",
        {"geo": "RO", "nace_r2": "B-D", "s_adj": "SCA", "unit": "I21", "indic_bt": "PRD"},
    ),
    "ins_retail_trade": (
        "sts_trtu_m",
        {"geo": "RO", "nace_r2": "G47", "s_adj": "SCA", "unit": "I21", "indic_bt": "VOL_SLS"},
    ),
    "ins_construction": (
        "sts_copr_m",
        {"geo": "RO", "nace_r2": "F", "s_adj": "SCA", "unit": "I21", "indic_bt": "PRD"},
    ),
    "ins_unemployment_rate": (
        "une_rt_m",
        {"geo": "RO", "s_adj": "SA", "age": "TOTAL", "sex": "T", "unit": "PC_ACT"},
    ),
    "ins_exports_sa": (
        "ei_eteu27_2020_m",
        {
            "geo": "RO",
            "stk_flow": "EXP",
            "unit": "MIO-EUR-SA",
            "partner": "WORLD",
            "indic": "ET-T",
        },
    ),
    "ins_imports_sa": (
        "ei_eteu27_2020_m",
        {
            "geo": "RO",
            "stk_flow": "IMP",
            "unit": "MIO-EUR-SA",
            "partner": "WORLD",
            "indic": "ET-T",
        },
    ),
}

_GOV2_QUERIES: dict[str, tuple[str, dict[str, list[str]]]] = {
    "ins_retail_food": (
        "COM1072",
        {
            "COMERT_CU_AMANUNTUL_CU_EXCEPTIA_COMERTUL": [
                "- Cu vanzare predominanta de produse alimentare, bauturi si tutun"
            ]
        },
    ),
    "ins_retail_nonfood": (
        "COM1072",
        {
            "COMERT_CU_AMANUNTUL_CU_EXCEPTIA_COMERTUL": [
                "- Cu vanzare predominanta de produse nealimentare"
            ]
        },
    ),
    "ins_retail_fuels": (
        "COM1072",
        {
            "COMERT_CU_AMANUNTUL_CU_EXCEPTIA_COMERTUL": [
                "- Comertul cu amanuntul al carburantilor pentru autovehicule, "
                "in magazine specializate"
            ]
        },
    ),
    "ins_employees": ("FOM105I", {"ECON_ACTIVITY": ["TOTAL ECONOMIE"]}),
}

_OBS_COLUMNS = ["series_id", "period", "value", "vintage_date"]


class InsTempoIngestor(Ingestor):
    source = "ins_tempo"
    vintage_note = (
        "Pseudo-real-time for historical backtests: current revised series with dataset "
        "update/download date as vintage_date. Apply realistic ~40-day lag in backtests."
    )
    series = (
        SeriesSpec(
            "ins_industrial_production",
            "Industrial production index, Romania (SCA, 2021=100)",
            "M",
            "index",
            "sts_inpr_m/RO/B-D/I21",
            True,
        ),
        SeriesSpec(
            "ins_retail_trade",
            "Retail trade volume index, Romania (SCA, 2021=100)",
            "M",
            "index",
            "sts_trtu_m/RO/G47/VOL_SLS",
            True,
        ),
        SeriesSpec(
            "ins_construction",
            "Construction production index, Romania (SCA, 2021=100)",
            "M",
            "index",
            "sts_copr_m/RO/F/I21",
            True,
        ),
        SeriesSpec(
            "ins_net_wage",
            "Average net monthly wage, Romania (RON)",
            "M",
            "RON",
            "insse/net_wage_monthly",
            True,
        ),
        SeriesSpec(
            "ins_unemployment_rate",
            "Unemployment rate, Romania (SA)",
            "M",
            "%",
            "une_rt_m/RO/SA",
            True,
        ),
        SeriesSpec(
            "ins_exports_sa",
            "Goods exports, Romania (SA, million EUR)",
            "M",
            "MEUR",
            "ei_eteu27_2020_m/RO/EXP/MIO-EUR-SA",
            True,
        ),
        SeriesSpec(
            "ins_imports_sa",
            "Goods imports, Romania (SA, million EUR)",
            "M",
            "MEUR",
            "ei_eteu27_2020_m/RO/IMP/MIO-EUR-SA",
            True,
        ),
        SeriesSpec(
            "ins_retail_food",
            "Retail trade volume index, food/beverages/tobacco (SA, 2021=100)",
            "M",
            "index",
            "COM1072/food",
            True,
        ),
        SeriesSpec(
            "ins_retail_nonfood",
            "Retail trade volume index, non-food goods (SA, 2021=100)",
            "M",
            "index",
            "COM1072/nonfood",
            True,
        ),
        SeriesSpec(
            "ins_retail_fuels",
            "Retail trade volume index, automotive fuels (SA, 2021=100)",
            "M",
            "index",
            "COM1072/fuels",
            True,
        ),
        SeriesSpec(
            "ins_employees",
            "Employees count end of month, Romania (thousand persons)",
            "M",
            "thousand",
            "FOM105I/TOTAL_ECONOMIE",
            True,
        ),
    )

    def run(self, client: httpx.Client | None = None) -> pd.DataFrame:
        own_client = client is None
        client = client or make_client()
        try:
            df = self.fetch(client, use_ins_client=own_client)
        finally:
            if own_client:
                client.close()
        self.validate(df)
        return df

    def fetch(self, client: httpx.Client, use_ins_client: bool = False) -> pd.DataFrame:
        frames = [fetch_jsonstat_queries(client, _EUROSTAT_QUERIES)]

        if use_ins_client:
            with make_ins_client() as ins_client:
                wage_html = ins_client.get(INS_WAGE_URL)
                wage_html.raise_for_status()
        else:
            wage_html = client.get(INS_WAGE_URL)
            wage_html.raise_for_status()
        frames.append(parse_ins_wage_html(wage_html.text))

        # Cache dataset update dates by matrix code to avoid redundant metadata requests.
        updated_cache: dict[str, date] = {}
        for series_id, (matrix_code, filters) in _GOV2_QUERIES.items():
            if matrix_code not in updated_cache:
                meta = client.get(f"{GOV2_API_BASE}/{matrix_code}", params={"lang": "ro"})
                meta.raise_for_status()
                updated_cache[matrix_code] = pd.Timestamp(
                    meta.json()["ultima_actualizare"]
                ).date()
            data_resp = client.get(
                f"{GOV2_API_BASE}/{matrix_code}/data",
                params={"filters": json.dumps(filters), "limit": 1000},
            )
            data_resp.raise_for_status()
            frames.append(
                parse_gov2_rows(
                    data_resp.json(),
                    series_id=series_id,
                    vintage_date=updated_cache[matrix_code],
                )
            )

        return pd.concat(frames, ignore_index=True)


def parse_ins_wage_html(html: str, vintage_date: date | None = None) -> pd.DataFrame:
    """Parse INS's 1991-present monthly net wage HTML table (RON values from 2005 onward)."""
    tables = re.findall(r"<table\b.*?</table>", html, re.S)
    if not tables:
        return pd.DataFrame(columns=_OBS_COLUMNS)

    v_date = vintage_date or date.today()
    rows: list[dict] = []
    for tr in re.findall(r"<tr\b.*?</tr>", tables[0], re.S):
        cells = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", td)).strip()
            for td in re.findall(r"<td\b.*?</td>", tr, re.S)
        ]
        if len(cells) < 13:
            continue
        year_m = re.search(r"\b(20\d{2})\b", cells[0])
        if not year_m:
            continue
        year = int(year_m.group(1))
        if year < 2005:  # Pre-2005 figures are in pre-redenomination ROL.
            continue
        for month, raw_val in enumerate(cells[1:13], start=1):
            cleaned = raw_val.replace(" ", "").replace(",", ".")
            if not cleaned:
                continue
            try:
                val = float(cleaned)
            except ValueError:
                continue
            rows.append(
                {
                    "series_id": "ins_net_wage",
                    "period": date(year, month, 1),
                    "value": val,
                    "vintage_date": v_date,
                }
            )
    if not rows:
        return pd.DataFrame(columns=_OBS_COLUMNS)
    return pd.DataFrame(rows, columns=_OBS_COLUMNS)


def parse_gov2_rows(payload: dict, series_id: str, vintage_date: date) -> pd.DataFrame:
    """Parse `/api/datasets/{code}/data` JSON rows into Semnal observation format."""
    cols = payload.get("columns", [])
    time_idx = cols.index("TIME_PERIOD")
    val_idx = len(cols) - 1  # value is always the final column after UNIT_MEASURE
    rows: list[dict] = []
    for row in payload.get("rows", []):
        period_str = str(row[time_idx])
        if not re.fullmatch(r"\d{4}-\d{2}", period_str):
            continue
        val = row[val_idx]
        if val is None:
            continue
        rows.append(
            {
                "series_id": series_id,
                "period": pd.Period(period_str, freq="M").start_time.date(),
                "value": float(val),
                "vintage_date": vintage_date,
            }
        )
    if not rows:
        return pd.DataFrame(columns=_OBS_COLUMNS)
    return pd.DataFrame(rows, columns=_OBS_COLUMNS)
