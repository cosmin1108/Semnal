"""Rebuild the local DuckDB store from the committed Parquet export (used in CI)."""

from __future__ import annotations

from semnal.config import DB_PATH, PARQUET_DIR
from semnal.storage import VintageStore


def main() -> None:
    with VintageStore(DB_PATH) as store:
        for table in ("series", "observations", "nowcasts"):
            path = PARQUET_DIR / f"{table}.parquet"
            if path.exists():
                store.con.execute(
                    f"INSERT INTO {table} SELECT * FROM read_parquet(?)", [str(path)]
                ).fetchall()
                print(f"restored {table} from {path}")


if __name__ == "__main__":
    main()
