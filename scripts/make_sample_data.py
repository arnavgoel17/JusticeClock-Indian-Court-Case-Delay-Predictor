"""Generate clearly labeled synthetic cases for pipeline and UI development."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from justiceclock.config import (  # noqa: E402
    SAMPLE_DATA_PATH,
    SAMPLE_RANDOM_SEED,
    SAMPLE_ROW_COUNT,
)
from justiceclock.sample_data import write_sample_data  # noqa: E402
from justiceclock.utils import configure_logging  # noqa: E402


def main() -> None:
    """Parse command-line options and generate the synthetic sample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=SAMPLE_ROW_COUNT)
    parser.add_argument("--seed", type=int, default=SAMPLE_RANDOM_SEED)
    parser.add_argument("--output", type=Path, default=SAMPLE_DATA_PATH)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be at least 1")

    configure_logging(logging.INFO)
    write_sample_data(args.output, row_count=args.rows, seed=args.seed)


if __name__ == "__main__":
    main()
