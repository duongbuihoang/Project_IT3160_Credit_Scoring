"""Centralized configuration and path resolution for the Credit Scoring service."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
STATIC_DIR = PROJECT_ROOT / "static"

MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(OUTPUTS_DIR / "credit_model.pkl")))
SUMMARY_PATH = Path(os.environ.get("SUMMARY_PATH", str(OUTPUTS_DIR / "summary.json")))
COMPARISON_PATH = Path(os.environ.get("COMPARISON_PATH", str(OUTPUTS_DIR / "model_comparison.json")))
HISTORY_DB_PATH = Path(os.environ.get("HISTORY_DB_PATH", str(OUTPUTS_DIR / "history.db")))
INDEX_PATH = STATIC_DIR / "index.html"

DATA_ZIP_PATH = DATA_DIR / "cs-training.csv.zip"
DATA_CSV_PATH = DATA_DIR / "cs-training.csv"

CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
