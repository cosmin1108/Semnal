import csv
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALENDAR_CSV = ROOT / "calendar" / "administrative_measures.csv"
ALLOWED_COMPONENTS = {"food", "nonfood", "services", "energy", "fuel"}
EXPECTED_COLUMNS = [
    "effective_date",
    "announced_date",
    "measure",
    "component",
    "description",
    "source_url",
    "verified",
]


def test_administrative_measures_calendar_is_valid_and_verified():
    assert CALENDAR_CSV.exists()
    with CALENDAR_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == EXPECTED_COLUMNS
        rows = list(reader)

    assert len(rows) >= 20
    seen_keys: set[tuple[str, str, str]] = set()
    dates: list[date] = []
    for row in rows:
        eff_date = date.fromisoformat(row["effective_date"])
        ann_date = date.fromisoformat(row["announced_date"])
        assert ann_date <= eff_date, f"announced_date > effective_date on {row}"
        dates.append(eff_date)
        assert row["measure"].strip()
        assert row["component"] in ALLOWED_COMPONENTS
        assert row["description"].strip()
        assert row["source_url"].startswith("https://")
        assert row["verified"] == "true"
        key = (row["effective_date"], row["measure"], row["component"])
        assert key not in seen_keys, f"Duplicate calendar key: {key}"
        seen_keys.add(key)

    assert dates == sorted(dates), "Calendar rows should be sorted chronologically"
