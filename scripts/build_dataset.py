"""Clean source or synthetic case files and save the result as Parquet."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import polars as pl

from justiceclock.clean import clean_cases
from justiceclock.config import (
    FILING_YEAR,
    FILING_YEAR_END,
    FILING_YEAR_START,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SAMPLE_DATA_PATH,
    SOURCE_DATE_FORMAT,
    SYNTHETIC_DATE_FORMAT,
)
from justiceclock.load import scan_case_files, scan_sample_cases

LOGGER = logging.getLogger(__name__)
DEFAULT_OUTPUT = PROCESSED_DATA_DIR / "rajasthan_cases_2010_2012.parquet"
SYNTHETIC_DEFAULT_OUTPUT = (
    PROCESSED_DATA_DIR / "synthetic_rajasthan_cases_2010_2012.parquet"
)


def build_dataset(
    use_sample: bool,
    input_dir: Path = RAW_DATA_DIR,
    output_path: Path | None = None,
) -> Path:
    """Clean cases, apply the initial Rajasthan/year scope, and write Parquet."""
    if output_path is None:
        output_path = SYNTHETIC_DEFAULT_OUTPUT if use_sample else DEFAULT_OUTPUT

    if use_sample:
        cases = scan_sample_cases(SAMPLE_DATA_PATH)
        date_format = SYNTHETIC_DATE_FORMAT
    else:
        if SOURCE_DATE_FORMAT is None:
            raise ValueError(
                "Set SOURCE_DATE_FORMAT in justiceclock.config after inspecting "
                "the real filing and decision date values."
            )
        date_format = SOURCE_DATE_FORMAT
        case_paths = [
            input_dir / f"cases_{year}.csv"
            for year in range(FILING_YEAR_START, FILING_YEAR_END + 1)
        ]
        missing_files = [path for path in case_paths if not path.is_file()]
        if missing_files:
            missing_list = ", ".join(str(path) for path in missing_files)
            raise FileNotFoundError(
                f"Required yearly case files not found: {missing_list}"
            )
        cases = scan_case_files(case_paths)

    clean_result = clean_cases(cases, date_format=date_format)
    scoped = clean_result.cases.filter(
        pl.col(FILING_YEAR).is_between(FILING_YEAR_START, FILING_YEAR_END)
    )
    scoped_count = int(scoped.select(pl.len()).collect().item())
    if scoped_count == 0:
        raise ValueError(
            "No Rajasthan cases matched the configured state label. Check the "
            "inspected state mapping/lookup; no Parquet file was written."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scoped.sink_parquet(output_path, maintain_order=False)
    LOGGER.info(
        "Wrote %d in-scope cases to %s (synthetic=%s)",
        scoped_count,
        output_path,
        use_sample,
    )
    return output_path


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

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    build_dataset(args.sample, input_dir=args.input_dir, output_path=args.output)


if __name__ == "__main__":
    main()
