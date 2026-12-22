"""Export compact, synthetic-aware Parquet and JSON files for Streamlit."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from justiceclock.config import (  # noqa: E402
    APP_DATA_DIR,
    REAL_DATASET_PATH,
    SYNTHETIC_DATASET_PATH,
)
from justiceclock.export import export_app_data  # noqa: E402
from justiceclock.utils import configure_logging  # noqa: E402


def main() -> None:
    """Parse input options and export precomputed app data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output-dir", type=Path, default=APP_DATA_DIR)
    args = parser.parse_args()
    input_path = args.input or (
        SYNTHETIC_DATASET_PATH if args.sample else REAL_DATASET_PATH
    )
    configure_logging(logging.INFO)
    export_app_data(input_path, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
