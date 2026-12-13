from pathlib import Path

import pytest

from semnal.ingestion import INGESTORS, get_ingestor
from semnal.ingestion.bnr import parse_bnr_xml
from semnal.ingestion.eurostat import parse_jsonstat

FIXTURES = Path(__file__).parent / "fixtures"


def test_bnr_parser_applies_multiplier_and_filters_currencies():
    df = parse_bnr_xml((FIXTURES / "bnr_sample.xml").read_text())
    assert set(df["series_id"]) == {"bnr_eur_ron", "bnr_usd_ron"}
    eur = df.loc[df["series_id"] == "bnr_eur_ron"].iloc[0]
    assert eur["value"] == pytest.approx(5.09)
    assert str(eur["vintage_date"]) == "2026-12-11"


def test_jsonstat_parser_single_series():
    payload = {
        "id": ["freq", "unit", "coicop", "geo", "time"],
        "size": [1, 1, 1, 1, 3],
        "updated": "2026-12-01T11:00:00+0100",
        "value": {"0": 8.1, "2": 7.5},
        "dimension": {"time": {"category": {"index": {"2026-08": 0, "2026-09": 1, "2026-10": 2}}}},
    }
    df = parse_jsonstat(payload, "eurostat_hicp_ro_yoy")
    assert len(df) == 2  # missing value for 2026-09 is skipped
    assert str(df["vintage_date"].iloc[0]) == "2026-12-01"


def test_month_one_sources_are_registered():
    assert {"ins_press", "ins_tempo", "bnr", "eurostat", "ec_esi"} <= set(INGESTORS)


def test_unverified_sources_are_flagged():
    for source in INGESTORS:
        for spec in get_ingestor(source).series:
            assert spec.verified is False, f"{spec.series_id} marked verified without review"
