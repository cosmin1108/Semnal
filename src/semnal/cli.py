"""Command line entry point: `uv run semnal ingest`, `uv run semnal status`."""

from __future__ import annotations

import argparse
import logging
import sys

from semnal.config import DB_PATH, PARQUET_DIR
from semnal.ingestion import INGESTORS, get_ingestor
from semnal.storage import VintageStore

log = logging.getLogger("semnal")


def cmd_ingest(args: argparse.Namespace) -> int:
    sources = args.source or list(INGESTORS)
    failures = 0
    with VintageStore(args.db) as store:
        for source in sources:
            ingestor = get_ingestor(source)
            for spec in ingestor.series:
                store.upsert_series(
                    spec.series_id,
                    ingestor.source,
                    spec.name,
                    spec.frequency,
                    spec.unit,
                    spec.verified,
                    spec.notes,
                )
            try:
                if args.backfill and hasattr(ingestor, "run_history"):
                    df = ingestor.run_history()
                else:
                    df = ingestor.run()
            except NotImplementedError as exc:
                log.warning("skipped %s: %s", source, exc)
                continue
            except Exception:
                log.exception("failed %s", source)
                failures += 1
                continue
            inserted = store.write_observations(df)
            log.info("%s: %d rows fetched, %d new or revised", source, len(df), inserted)
        if args.export:
            store.export_parquet(PARQUET_DIR)
            log.info("exported Parquet to %s", PARQUET_DIR)
    return 1 if failures and args.strict else 0


def cmd_status(args: argparse.Namespace) -> int:
    with VintageStore(args.db) as store:
        df = store.con.execute(
            """
            SELECT s.source, s.series_id, s.verified,
                   count(o.value) AS n_rows,
                   max(o.period) AS last_period,
                   max(o.vintage_date) AS last_vintage
            FROM series s LEFT JOIN observations o USING (series_id)
            GROUP BY ALL ORDER BY s.source, s.series_id
            """
        ).df()
    print(df.to_string(index=False) if not df.empty else "no series yet: run `semnal ingest`")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="semnal")
    parser.add_argument("--db", default=str(DB_PATH), help="DuckDB file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="download all sources into the vintage store")
    p_ingest.add_argument("--source", action="append", choices=sorted(INGESTORS))
    p_ingest.add_argument(
        "--backfill", action="store_true", help="download full history where supported"
    )
    p_ingest.add_argument("--export", action="store_true", help="also write Parquet files")
    p_ingest.add_argument("--strict", action="store_true", help="exit 1 if any source fails")
    p_ingest.set_defaults(func=cmd_ingest)

    p_status = sub.add_parser("status", help="show what is stored per series")
    p_status.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
