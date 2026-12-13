# Semnal – notes for Claude

- Reply to Cosmin in Romanian; code, identifiers and comments in English.
- Stack: Python 3.12, uv, DuckDB + Parquet, pandas/polars, statsmodels, scikit-learn, LightGBM.
- Every value is stored with its publication date (`vintage_date`). Backtests read data only via
  `VintageStore.as_of`. Flag any look-ahead risk.
- Never invent URLs, series codes or release dates. Unverified items stay `TODO(verify)` and
  `SeriesSpec.verified=False`.
- Every model is compared with a benchmark from `semnal.models.benchmarks`; say openly when it loses.
- Stay within launch scope (see README); flag anything outside it.
- Commands: `uv sync`, `uv run pytest`, `uv run ruff check .`, `uv run semnal ingest --export`.
