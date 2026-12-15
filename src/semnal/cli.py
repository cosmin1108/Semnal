"""Command line entry point: `uv run semnal ingest`, `uv run semnal status`."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from semnal.backtest import (
    BENCHMARK_TARGETS,
    audit_vintages,
    ragged_edge_snapshot,
    run_benchmark_backtest,
    summarize_benchmarks,
)
from semnal.config import DB_PATH, PARQUET_DIR
from semnal.ingestion import INGESTORS, get_ingestor
from semnal.models import (
    explain_nowcast_move,
    nowcast_latest_gdp,
    run_gdp_backtest,
    run_inflation_backtest,
    summarize_gdp_subperiods,
    summarize_gdp_vs_benchmarks,
    summarize_inflation_subperiods,
    summarize_inflation_vs_benchmarks,
)
from semnal.site import build_site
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


def cmd_audit(args: argparse.Namespace) -> int:
    with VintageStore(args.db) as store:
        aud = audit_vintages(store)
        if args.ragged_edge:
            re_df = ragged_edge_snapshot(store, target_series_id=args.ragged_edge)
            print(re_df.to_string(index=False))
            return 0
    summary = (
        aud.groupby(["source", "vintage_regime", "lookahead_risk"], dropna=False)
        .agg(
            n_series=("series_id", "count"),
            min_hist_yr=("history_years", "min"),
            max_hist_yr=("history_years", "max"),
            med_lag_d=("observed_med_lag_days", "median"),
        )
        .reset_index()
    )
    print("=== Source Vintage Audit ===")
    print(summary.to_string(index=False))
    if args.full:
        print("\n=== Per-Series Audit ===")
        cols = [
            "series_id",
            "source",
            "freq",
            "n_obs",
            "n_vintages",
            "history_years",
            "vintage_regime",
            "lookahead_risk",
            "typical_lag_days",
            "observed_med_lag_days",
        ]
        print(aud[cols].to_string(index=False))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    targets = tuple(args.target) if args.target else BENCHMARK_TARGETS
    with VintageStore(args.db) as store:
        preds = run_benchmark_backtest(store, targets=targets)
    summary = summarize_benchmarks(preds)
    if summary.empty:
        print("no benchmark predictions generated: run `semnal ingest --backfill` first")
        return 1
    display = summary.copy()
    for col in ("rmse", "mae", "rel_rmse_vs_rw", "rel_rmse_vs_ar1", "dm_stat_vs_rw", "dm_p_vs_rw"):
        display[col] = display[col].map(lambda x: f"{x:.3f}" if x == x else "-")
    print(display.to_string(index=False))
    if args.save:
        PARQUET_DIR.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(PARQUET_DIR / "benchmark_predictions.parquet", index=False)
        summary.to_parquet(PARQUET_DIR / "benchmark_summary.parquet", index=False)
        log.info("saved benchmark Parquet outputs to %s", PARQUET_DIR)
    return 0


def cmd_inflation(args: argparse.Namespace) -> int:
    with VintageStore(args.db) as store:
        preds = run_inflation_backtest(store)
        bench_path = PARQUET_DIR / "benchmark_predictions.parquet"
        if bench_path.exists():
            bench = pd.read_parquet(bench_path)
        else:
            bench = run_benchmark_backtest(store, targets=("ins_cpi_mom", "ins_cpi_yoy"))
        summary = summarize_inflation_vs_benchmarks(preds, bench)
        subperiods = summarize_inflation_subperiods(preds, bench)

        display = summary.copy()
        for col in (
            "rmse",
            "mae",
            "rw_rmse",
            "ar1_rmse",
            "rel_rmse_vs_rw",
            "rel_rmse_vs_ar1",
            "dm_p_vs_rw",
            "dm_p_vs_ar1",
            "cov_80",
            "cov_90",
        ):
            display[col] = display[col].map(lambda x: f"{x:.3f}" if x == x else "-")
        print("=== Bottom-Up CPI Backtest vs Benchmarks (2016-2026) ===")
        print(display.to_string(index=False))

        as_of_dt = date.fromisoformat(args.as_of) if args.as_of else date.today()
        curr, prev, comp_df, intervals = explain_nowcast_move(
            store, as_of_date=as_of_dt, backtest_preds=preds
        )
        lo_y, hi_y = intervals["ins_cpi_yoy"]
        lo_m, hi_m = intervals["ins_cpi_mom"]
        print(
            f"\n=== Live CPI Nowcast for {curr.period} (as of {curr.origin}, "
            f"last INS release {curr.last_cpi_period}) ==="
        )
        print(
            f"CPI YoY: {curr.cpi_yoy:.2f}% [80%: {lo_y:.2f}% .. {hi_y:.2f}%] "
            f"(7d move: {curr.cpi_yoy - prev.cpi_yoy:+.2f} pp)"
        )
        print(
            f"CPI MoM: {curr.cpi_mom:.2f}% [80%: {lo_m:.2f}% .. {hi_m:.2f}%] "
            f"(7d move: {curr.cpi_mom - prev.cpi_mom:+.2f} pp)"
        )
        print("\n--- Component Breakdown ---")
        print(comp_df.round(3).to_string(index=False))

        if args.save:
            PARQUET_DIR.mkdir(parents=True, exist_ok=True)
            preds.to_parquet(PARQUET_DIR / "inflation_backtest.parquet", index=False)
            summary.to_parquet(PARQUET_DIR / "inflation_summary.parquet", index=False)
            subperiods.to_parquet(PARQUET_DIR / "inflation_subperiods.parquet", index=False)
            if args.live:
                store.save_nowcast(
                    "cpi_yoy",
                    curr.period,
                    curr.origin,
                    "bottom_up_ridge",
                    curr.cpi_yoy,
                    lo_y,
                    hi_y,
                )
                store.save_nowcast(
                    "cpi_mom",
                    curr.period,
                    curr.origin,
                    "bottom_up_ridge",
                    curr.cpi_mom,
                    lo_m,
                    hi_m,
                )
                store.export_parquet(PARQUET_DIR)
            log.info("saved inflation outputs to %s", PARQUET_DIR)
    return 0


def cmd_gdp(args: argparse.Namespace) -> int:
    with VintageStore(args.db) as store:
        preds = run_gdp_backtest(store)
        bench_path = PARQUET_DIR / "benchmark_predictions.parquet"
        if bench_path.exists():
            bench = pd.read_parquet(bench_path)
        else:
            bench = run_benchmark_backtest(store, targets=("ins_gdp_qoq_sa", "ins_gdp_yoy_sa"))
        summary = summarize_gdp_vs_benchmarks(preds, bench)
        subperiods = summarize_gdp_subperiods(preds, bench)

        display = summary.copy()
        for col in (
            "rmse",
            "mae",
            "rw_rmse",
            "ar1_rmse",
            "hist_mean_rmse",
            "rel_rmse_vs_rw",
            "rel_rmse_vs_ar1",
            "rel_rmse_vs_hm",
            "dm_p_vs_rw",
            "dm_p_vs_hm",
            "cov_80",
            "cov_90",
        ):
            display[col] = display[col].map(lambda x: f"{x:.3f}" if x == x else "-")
        print("=== GDP Models Backtest vs Benchmarks (2016-2026) ===")
        print(display.to_string(index=False))

        as_of_dt = date.fromisoformat(args.as_of) if args.as_of else date.today()
        fcst, news_df, intervals = nowcast_latest_gdp(
            store, as_of_date=as_of_dt, backtest_preds=preds
        )
        lo_q, hi_q = intervals["ins_gdp_qoq_sa"]
        lo_y, hi_y = intervals["ins_gdp_yoy_sa"]
        print(
            f"\n=== Live GDP Nowcast for {fcst.period} (as of {fcst.origin}, "
            f"last INS release {fcst.last_gdp_period}) ==="
        )
        print(f"GDP QoQ SA: {fcst.qoq_sa:.2f}% [80%: {lo_q:.2f}% .. {hi_q:.2f}%]")
        print(f"GDP YoY SA: {fcst.yoy_sa:.2f}% [80%: {lo_y:.2f}% .. {hi_y:.2f}%]")
        print(
            "Model breakdown QoQ SA:",
            {k: round(v, 3) for k, v in fcst.model_preds_qoq.items()},
        )
        print("Ensemble weights:", {k: round(v, 3) for k, v in fcst.ensemble_weights.items()})
        print("\n--- Kalman News Decomposition (last 7 days) ---")
        if news_df.empty:
            print("No newly published or revised monthly indicators in the last 7 days.")
        else:
            print(news_df.head(12).round(3).to_string(index=False))

        if args.save:
            PARQUET_DIR.mkdir(parents=True, exist_ok=True)
            preds.to_parquet(PARQUET_DIR / "gdp_backtest.parquet", index=False)
            summary.to_parquet(PARQUET_DIR / "gdp_summary.parquet", index=False)
            subperiods.to_parquet(PARQUET_DIR / "gdp_subperiods.parquet", index=False)
            if args.live:
                store.save_nowcast(
                    "gdp_qoq_sa",
                    fcst.period,
                    fcst.origin,
                    "gdp_ensemble",
                    fcst.qoq_sa,
                    lo_q,
                    hi_q,
                )
                store.save_nowcast(
                    "gdp_yoy_sa",
                    fcst.period,
                    fcst.origin,
                    "gdp_ensemble",
                    fcst.yoy_sa,
                    lo_y,
                    hi_y,
                )
                store.export_parquet(PARQUET_DIR)
            log.info("saved GDP outputs to %s", PARQUET_DIR)
    return 0


def cmd_build_site(args: argparse.Namespace) -> int:
    as_of_dt = date.fromisoformat(args.as_of) if args.as_of else None
    out_path = build_site(
        db_path=Path(args.db),
        parquet_dir=PARQUET_DIR,
        out_dir=Path(args.out),
        as_of_date=as_of_dt,
    )
    log.info("built static site at %s", out_path)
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

    p_audit = sub.add_parser("audit", help="audit vintage regimes, release lags, and ragged edge")
    p_audit.add_argument("--full", action="store_true", help="print per-series audit table")
    p_audit.add_argument(
        "--ragged-edge",
        metavar="SERIES_ID",
        help="show simulated T-30/14/7/2 availability before target release",
    )
    p_audit.set_defaults(func=cmd_audit)

    p_bench = sub.add_parser("benchmark", help="run rolling-origin benchmark suite (2015-2026)")
    p_bench.add_argument("--target", action="append", choices=BENCHMARK_TARGETS)
    p_bench.add_argument(
        "--save", action="store_true", help="save predictions & summary to Parquet"
    )
    p_bench.set_defaults(func=cmd_benchmark)

    p_inf = sub.add_parser(
        "inflation", help="run bottom-up CPI backtest and live nowcast with components"
    )
    p_inf.add_argument("--as-of", help="override information-set date YYYY-MM-DD")
    p_inf.add_argument("--live", action="store_true", help="record live nowcast in DuckDB/Parquet")
    p_inf.add_argument(
        "--save", action="store_true", help="save backtest & summary Parquet outputs"
    )
    p_inf.set_defaults(func=cmd_inflation)

    p_gdp = sub.add_parser(
        "gdp", help="run Bridge/MIDAS/DFM/Ensemble GDP backtest and live nowcast"
    )
    p_gdp.add_argument("--as-of", help="override information-set date YYYY-MM-DD")
    p_gdp.add_argument("--live", action="store_true", help="record live nowcast in DuckDB/Parquet")
    p_gdp.add_argument(
        "--save", action="store_true", help="save backtest & summary Parquet outputs"
    )
    p_gdp.set_defaults(func=cmd_gdp)

    p_site = sub.add_parser("build-site", help="generate static public site, charts, and CSVs")
    p_site.add_argument("--out", default="site", help="output directory (default: site)")
    p_site.add_argument("--as-of", help="override information-set date YYYY-MM-DD")
    p_site.set_defaults(func=cmd_build_site)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
