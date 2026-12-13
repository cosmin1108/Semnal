"""Project paths and settings. Override locations with environment variables."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SEMNAL_DATA_DIR", REPO_ROOT / "data"))
DB_PATH = Path(os.environ.get("SEMNAL_DB_PATH", DATA_DIR / "semnal.duckdb"))
PARQUET_DIR = Path(os.environ.get("SEMNAL_PARQUET_DIR", DATA_DIR / "parquet"))
CALENDAR_PATH = REPO_ROOT / "calendar" / "administrative_measures.csv"

HTTP_TIMEOUT_SECONDS = 60.0
USER_AGENT = "semnal-nowcast/0.1 (research project)"
