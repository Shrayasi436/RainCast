"""End-to-end Stage 2 runner: API schema check, dataset download, cleaning, and ML training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import RAW_DATASET_PATH  # noqa: E402
from src.data_pipeline import (  # noqa: E402
    check_feature_compatibility,
    clean_and_prepare_dataset,
    download_all_cities_historical,
)
from src.train_model import train_and_evaluate  # noqa: E402


def run_fetch() -> None:
    print("=== 1. Checking Archive vs Forecast API Feature Compatibility ===")
    compat = check_feature_compatibility(sample_city="Kolkata")
    print(json.dumps(compat, indent=2))
    if not compat["compatible"]:
        raise RuntimeError("Feature compatibility check failed between Archive and Forecast APIs.")

    print("\n=== 2. Downloading Genuine ERA5 Historical Data (6 Cities) ===")
    raw_df = download_all_cities_historical(save_raw=True)
    print(f"Downloaded raw rows: {len(raw_df):,}")


def run_train() -> None:
    if not RAW_DATASET_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at {RAW_DATASET_PATH}. Run with --fetch-only first.")

    raw_df = pd.read_csv(RAW_DATASET_PATH)

    print("=== 3. Cleaning, Validating & Engineering Features ===")
    processed_df, report = clean_and_prepare_dataset(raw_df, save_processed=True)
    print(json.dumps(report, indent=2))

    print("\n=== 4. Training & Evaluating Chronological ML Models ===")
    metadata = train_and_evaluate(processed_df, save_artifacts=True)
    summary = {
        "split_date": metadata["split_date"],
        "train_date_range": metadata["train_date_range"],
        "test_date_range": metadata["test_date_range"],
        "train_rows": metadata["train_rows"],
        "test_rows": metadata["test_rows"],
        "selected_model": metadata["selected_model"],
        "selected_metrics": metadata["selected_metrics"],
        "candidate_comparison": metadata["candidate_comparison"],
        "per_city_test_metrics": metadata["per_city_test_metrics"],
        "top_10_features": metadata["feature_importances"][:10],
    }
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="RainCast Stage 2 data and ML pipeline.")
    parser.add_argument("--fetch-only", action="store_true", help="Only verify API compatibility and download raw data.")
    parser.add_argument("--train-only", action="store_true", help="Only clean local raw data and train/evaluate ML models.")
    args = parser.parse_args()

    if args.fetch_only:
        run_fetch()
    elif args.train_only:
        run_train()
    else:
        run_fetch()
        run_train()


if __name__ == "__main__":
    main()
