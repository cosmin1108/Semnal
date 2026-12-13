from datetime import date

import pandas as pd
import pytest

from semnal.storage import VintageStore


def obs(rows):
    return pd.DataFrame(rows, columns=["series_id", "period", "value", "vintage_date"])


@pytest.fixture
def store():
    s = VintageStore(":memory:")
    yield s
    s.close()


def test_revision_is_kept_as_new_vintage(store):
    store.write_observations(obs([("gdp", "2026-04-01", 0.5, "2026-08-14")]))
    store.write_observations(obs([("gdp", "2026-04-01", 0.7, "2026-10-07")]))

    assert store.as_of("gdp", date(2026, 9, 1)).iloc[0] == 0.5
    assert store.as_of("gdp", date(2026, 11, 1)).iloc[0] == 0.7
    assert store.first_release("gdp").iloc[0] == 0.5
    assert len(store.vintages("gdp")) == 2


def test_unchanged_value_is_not_duplicated(store):
    assert store.write_observations(obs([("cpi", "2026-10-01", 7.9, "2026-11-12")])) == 1
    assert store.write_observations(obs([("cpi", "2026-10-01", 7.9, "2026-12-01")])) == 0
    assert store.write_observations(obs([("cpi", "2026-10-01", 7.9, "2026-11-12")])) == 0


def test_as_of_hides_unpublished_periods(store):
    store.write_observations(
        obs(
            [
                ("cpi", "2026-09-01", 8.0, "2026-10-13"),
                ("cpi", "2026-10-01", 7.9, "2026-11-12"),
            ]
        )
    )
    known = store.as_of("cpi", date(2026, 11, 1))
    assert list(known.index) == [pd.Timestamp("2026-09-01")]


def test_missing_vintage_date_is_rejected(store):
    with pytest.raises(ValueError):
        store.write_observations(obs([("cpi", "2026-10-01", 7.9, None)]))


def test_export_parquet(store, tmp_path):
    store.write_observations(obs([("cpi", "2026-10-01", 7.9, "2026-11-12")]))
    paths = store.export_parquet(tmp_path)
    assert {p.name for p in paths} == {"series.parquet", "observations.parquet", "nowcasts.parquet"}
    assert len(pd.read_parquet(tmp_path / "observations.parquet")) == 1


def test_full_cycle_with_metadata_nowcast_and_restore(tmp_path):
    db = tmp_path / "a.duckdb"
    with VintageStore(db) as s:
        s.upsert_series("cpi", "ins_press", "CPI", "M", "%")
        s.upsert_series("cpi", "ins_press", "CPI annual", "M", "%")
        s.write_observations(obs([("cpi", "2026-10-01", 7.9, "2026-11-12")]))
        s.save_nowcast("cpi_yoy", date(2026, 11, 1), date(2026, 12, 7), "random_walk", 7.9)
        s.export_parquet(tmp_path / "pq")
        assert s.list_series()["name"].tolist() == ["CPI annual"]

    with VintageStore(tmp_path / "b.duckdb") as s2:
        for table in ("series", "observations", "nowcasts"):
            path = tmp_path / "pq" / f"{table}.parquet"
            s2.con.execute(
                f"INSERT INTO {table} SELECT * FROM read_parquet(?)", [str(path)]
            ).fetchall()
        assert s2.latest("cpi").iloc[0] == 7.9
