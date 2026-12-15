"""DuckDB storage that keeps every published value together with its publication date.

The key query is `as_of`: it returns a series exactly as it was known on a given date,
which is what backtests must use to avoid look-ahead bias.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import duckdb
import pandas as pd

from semnal.config import DB_PATH

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
OBSERVATION_COLUMNS = ["series_id", "period", "value", "vintage_date"]


class VintageStore:
    def __init__(self, path: str | Path = DB_PATH) -> None:
        path = str(path)
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(path)
        self.con.execute(SCHEMA_PATH.read_text()).fetchall()

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> VintageStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- metadata -------------------------------------------------------------

    def upsert_series(
        self,
        series_id: str,
        source: str,
        name: str,
        frequency: str,
        unit: str | None = None,
        verified: bool = False,
        notes: str | None = None,
    ) -> None:
        self.con.execute(
            """
            INSERT OR REPLACE INTO series
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [series_id, source, name, frequency, unit, verified, notes],
        ).fetchall()

    def list_series(self) -> pd.DataFrame:
        return self.con.execute("SELECT * FROM series ORDER BY series_id").df()

    # ---- writing --------------------------------------------------------------

    def write_observations(self, df: pd.DataFrame) -> int:
        """Insert values that are new or differ from the latest known vintage.

        `df` needs columns series_id, period, value, vintage_date. Returns rows inserted.
        Re-downloading unchanged data inserts nothing, so ingestion is idempotent.
        """
        missing = set(OBSERVATION_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        if df["vintage_date"].isna().any():
            raise ValueError("every observation needs a vintage_date (publication date)")
        if df.empty:
            return 0

        incoming = df[OBSERVATION_COLUMNS].copy()
        incoming["period"] = pd.to_datetime(incoming["period"]).dt.date
        incoming["vintage_date"] = pd.to_datetime(incoming["vintage_date"]).dt.date
        incoming["value"] = incoming["value"].astype("float64")
        incoming = incoming.drop_duplicates(["series_id", "period", "vintage_date"], keep="last")
        incoming["retrieved_at"] = datetime.now()

        self.con.register("incoming", incoming)
        try:
            before = self._count()
            # Keep a row only if no earlier-or-equal vintage already holds the same value.
            self.con.execute(
                """
                INSERT INTO observations
                SELECT i.series_id, i.period, i.value, i.vintage_date, i.retrieved_at
                FROM incoming i
                LEFT JOIN LATERAL (
                    SELECT o.value
                    FROM observations o
                    WHERE o.series_id = i.series_id
                      AND o.period = i.period
                      AND o.vintage_date <= i.vintage_date
                    ORDER BY o.vintage_date DESC
                    LIMIT 1
                ) prev ON TRUE
                WHERE prev.value IS DISTINCT FROM i.value
                  AND NOT EXISTS (
                    SELECT 1 FROM observations o
                    WHERE o.series_id = i.series_id
                      AND o.period = i.period
                      AND o.vintage_date = i.vintage_date
                  )
                """
            ).fetchall()
            return self._count() - before
        finally:
            self.con.unregister("incoming")

    def _count(self) -> int:
        return self.con.execute("SELECT count(*) FROM observations").fetchall()[0][0]

    # ---- reading --------------------------------------------------------------

    def as_of(self, series_id: str, as_of_date: date | str) -> pd.Series:
        """The series as it was known on `as_of_date` (latest vintage per period)."""
        df = self.con.execute(
            """
            SELECT period, value
            FROM observations
            WHERE series_id = ? AND vintage_date <= ?
            QUALIFY row_number() OVER (PARTITION BY period ORDER BY vintage_date DESC) = 1
            ORDER BY period
            """,
            [series_id, pd.Timestamp(as_of_date).date()],
        ).df()
        return _to_series(df, series_id)

    def latest(self, series_id: str) -> pd.Series:
        return self.as_of(series_id, date.max)

    def first_release(self, series_id: str) -> pd.Series:
        """First published value for each period (e.g. the INS 'semnal' GDP estimate)."""
        df = self.con.execute(
            """
            SELECT period, value
            FROM observations
            WHERE series_id = ?
            QUALIFY row_number() OVER (PARTITION BY period ORDER BY vintage_date ASC) = 1
            ORDER BY period
            """,
            [series_id],
        ).df()
        return _to_series(df, series_id)

    def vintages(self, series_id: str) -> pd.DataFrame:
        """All rows of a series, one per (period, vintage)."""
        return self.con.execute(
            "SELECT * FROM observations WHERE series_id = ? ORDER BY period, vintage_date",
            [series_id],
        ).df()

    # ---- nowcasts ---------------------------------------------------------------

    def save_nowcast(
        self,
        target_id: str,
        period: date,
        made_at: date,
        model: str,
        value: float,
        lower_80: float | None = None,
        upper_80: float | None = None,
    ) -> None:
        self.con.execute(
            "INSERT OR REPLACE INTO nowcasts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [target_id, period, made_at, model, value, lower_80, upper_80, datetime.now()],
        ).fetchall()

    # ---- export -----------------------------------------------------------------

    def export_parquet(self, out_dir: str | Path) -> list[Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = []
        for table in ("series", "observations", "nowcasts"):
            path = out / f"{table}.parquet"
            self.con.execute(f"COPY {table} TO '{path.as_posix()}' (FORMAT PARQUET)").fetchall()
            paths.append(path)
        return paths


def _to_series(df: pd.DataFrame, name: str) -> pd.Series:
    s = pd.Series(df["value"].to_numpy(), index=pd.DatetimeIndex(df["period"]), name=name)
    s.index.name = "period"
    return s
