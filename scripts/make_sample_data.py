"""Generate clearly labeled synthetic cases for pipeline and UI development."""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from justiceclock.config import (
    ACT_SECTION_CATEGORY,
    CASE_ID,
    CASE_NATURE,
    CASE_NATURES,
    CASE_TYPE,
    CIVIL,
    COURT_ID,
    COURT_TYPE,
    DATASET_END_DATE,
    DECISION_DATE,
    DISTRICT,
    DURATION_DAYS,
    EVENT,
    FILING_DATE,
    FILING_MONTH,
    FILING_YEAR,
    FILING_YEAR_END,
    FILING_YEAR_START,
    PETITIONER_GENDER,
    RAJASTHAN_DISTRICTS,
    RESPONDENT_GENDER,
    SAMPLE_DATA_PATH,
    SAMPLE_PENDING_FRACTION,
    SAMPLE_RANDOM_SEED,
    SAMPLE_ROW_COUNT,
    STATE,
    STATE_CODE,
    SYNTHETIC_STATE_CODE,
    TARGET_STATE,
    ACT_SECTION_TEXT,
)

LOGGER = logging.getLogger(__name__)

CIVIL_CASE_TYPES = ("Civil suit", "Family matter", "Property dispute")
CRIMINAL_CASE_TYPES = ("Criminal trial", "Bail application", "Cheque-related case")
COURT_TYPES = ("District court", "Sessions court", "Civil court", "Magistrate court")
GENDER_CATEGORIES = ("female", "male", "unknown")


def generate_sample_data(
    row_count: int = SAMPLE_ROW_COUNT,
    seed: int = SAMPLE_RANDOM_SEED,
) -> pl.DataFrame:
    """Create reproducible synthetic case records with right-censored pending cases."""
    if row_count < 1:
        raise ValueError("row_count must be at least 1")

    rng = np.random.default_rng(seed)
    start_date = date(FILING_YEAR_START, 1, 1)
    end_date_exclusive = date(FILING_YEAR_END + 1, 1, 1)
    filing_span_days = (end_date_exclusive - start_date).days
    filing_dates = [
        start_date + timedelta(days=int(offset))
        for offset in rng.integers(0, filing_span_days, size=row_count)
    ]
    follow_up_days = np.array(
        [(DATASET_END_DATE - filing_date).days for filing_date in filing_dates]
    )

    pending_count = round(row_count * SAMPLE_PENDING_FRACTION)
    is_pending = np.zeros(row_count, dtype=bool)
    is_pending[:pending_count] = True
    rng.shuffle(is_pending)
    event = (~is_pending).astype(int)

    # Draw varied durations for decided cases, capped at each case's available follow-up.
    drawn_durations = rng.lognormal(mean=np.log(900), sigma=0.65, size=row_count)
    drawn_durations = np.maximum(drawn_durations.astype(int), 1)
    durations = np.where(
        is_pending,
        follow_up_days,
        np.minimum(drawn_durations, follow_up_days),
    )
    decision_dates = [
        filing_date + timedelta(days=int(duration)) if occurred else None
        for filing_date, duration, occurred in zip(filing_dates, durations, event)
    ]

    case_natures = rng.choice(CASE_NATURES, size=row_count)
    case_types = [
        str(rng.choice(CIVIL_CASE_TYPES if nature == CIVIL else CRIMINAL_CASE_TYPES))
        for nature in case_natures
    ]
    act_categories = [
        str(
            rng.choice(
                ("Civil procedure", "Property", "Family law")
                if nature == CIVIL
                else ("Criminal law", "Traffic", "Unknown")
            )
        )
        for nature in case_natures
    ]
    districts = rng.choice(RAJASTHAN_DISTRICTS, size=row_count).tolist()
    court_types = rng.choice(COURT_TYPES, size=row_count).tolist()
    court_ids = [
        f"SYN-{district.upper().replace(' ', '-')}-{court_type.upper().replace(' ', '-')}"
        for district, court_type in zip(districts, court_types)
    ]

    return pl.DataFrame(
        {
            CASE_ID: [f"SYN-{index:06d}" for index in range(row_count)],
            STATE: [TARGET_STATE] * row_count,
            STATE_CODE: [SYNTHETIC_STATE_CODE] * row_count,
            DISTRICT: districts,
            COURT_ID: court_ids,
            COURT_TYPE: court_types,
            CASE_NATURE: case_natures.tolist(),
            CASE_TYPE: case_types,
            ACT_SECTION_TEXT: act_categories,
            ACT_SECTION_CATEGORY: act_categories,
            FILING_DATE: filing_dates,
            DECISION_DATE: decision_dates,
            EVENT: event.tolist(),
            DURATION_DAYS: durations.tolist(),
            FILING_YEAR: [filing_date.year for filing_date in filing_dates],
            FILING_MONTH: [filing_date.month for filing_date in filing_dates],
            PETITIONER_GENDER: rng.choice(GENDER_CATEGORIES, size=row_count).tolist(),
            RESPONDENT_GENDER: rng.choice(GENDER_CATEGORIES, size=row_count).tolist(),
        }
    )


def write_sample_data(
    output_path: Path = SAMPLE_DATA_PATH,
    row_count: int = SAMPLE_ROW_COUNT,
    seed: int = SAMPLE_RANDOM_SEED,
) -> Path:
    """Write the synthetic sample CSV and return its path."""
    sample = generate_sample_data(row_count=row_count, seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample.write_csv(output_path)
    LOGGER.info(
        "Wrote %d synthetic cases (%d pending) to %s",
        sample.height,
        sample.filter(pl.col(EVENT) == 0).height,
        output_path,
    )
    return output_path


def main() -> None:
    """Parse command-line options and generate the synthetic sample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=SAMPLE_ROW_COUNT)
    parser.add_argument("--seed", type=int, default=SAMPLE_RANDOM_SEED)
    parser.add_argument("--output", type=Path, default=SAMPLE_DATA_PATH)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be at least 1")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    write_sample_data(args.output, row_count=args.rows, seed=args.seed)


if __name__ == "__main__":
    main()
