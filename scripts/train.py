"""Fit, compare, evaluate, explain, and save JusticeClock survival models."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import polars as pl

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from justiceclock.config import (  # noqa: E402
    BEST_MODEL_PATH,
    METRICS_PATH,
    REAL_DATASET_PATH,
    SYNTHETIC_DATASET_PATH,
)
from justiceclock.training import train_and_evaluate  # noqa: E402
from justiceclock.utils import configure_logging, is_synthetic_cases  # noqa: E402


def main() -> None:
    """Parse options and run the complete survival-model pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Train on the processed synthetic dataset (never report as real results).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Optional processed Parquet path; overrides the default input.",
    )
    parser.add_argument(
        "--test-start-year",
        type=int,
        help="First held-out filing year; defaults to the latest year in the data.",
    )
    parser.add_argument("--model-output", type=Path, default=BEST_MODEL_PATH)
    parser.add_argument("--metrics-output", type=Path, default=METRICS_PATH)
    args = parser.parse_args()

    data_path = args.input or (
        SYNTHETIC_DATASET_PATH if args.sample else REAL_DATASET_PATH
    )
    if not data_path.is_file():
        parser.error(
            f"Processed data file not found: {data_path}. Build it first with "
            "'python scripts/build_dataset.py --sample' or the real-data command."
        )
    configure_logging(logging.INFO)
    cases = pl.read_parquet(data_path)
    if args.sample and not is_synthetic_cases(cases):
        parser.error(
            "--sample requires a Parquet file marked with a synthetic state code."
        )
    train_and_evaluate(
        cases,
        test_start_year=args.test_start_year,
        model_output_path=args.model_output,
        metrics_output_path=args.metrics_output,
    )


if __name__ == "__main__":
    main()
