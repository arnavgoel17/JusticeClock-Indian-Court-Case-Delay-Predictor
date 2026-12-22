"""Clean source or synthetic case files and save the result as Parquet."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from justiceclock.config import RAW_DATA_DIR  # noqa: E402
from justiceclock.dataset import build_dataset  # noqa: E402
from justiceclock.utils import configure_logging  # noqa: E402


def main() -> None:
    """Parse command-line options and build the processed Parquet file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use generated synthetic data instead of real source CSVs.",
    )
    parser.add_argument("--input-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    configure_logging(logging.INFO)
    build_dataset(args.sample, input_dir=args.input_dir, output_path=args.output)


if __name__ == "__main__":
    main()
