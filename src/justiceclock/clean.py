"""Date validation, duplicate handling, and right-censoring for case records."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

import polars as pl

from justiceclock.config import (
    CASE_ID,
    DATASET_END_DATE,
    DECISION_DATE,
    DURATION_DAYS,
    EVENT,
    FILING_DATE,
    FILING_MONTH,
    FILING_YEAR,
    RAW_DECISION_DATE_VALUE,
    RAW_FILING_DATE_VALUE,
    SOURCE_DATE_FORMAT,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CleaningReport:
    """Counts for each mutually exclusive row-removal rule."""

    rows_in: int
    missing_or_invalid_filing_date: int
    missing_case_id: int
    invalid_decision_date: int
    future_date: int
    decision_before_filing: int
    duplicate_case_id: int
    rows_out: int

    @property
    def rows_removed(self) -> int:
        """Return the total number of rows removed during cleaning."""
        return self.rows_in - self.rows_out


@dataclass(frozen=True)
class CleanResult:
    """A lazy cleaned dataset and its eagerly computed quality counts."""

    cases: pl.LazyFrame
    report: CleaningReport


def clean_cases(
    cases: pl.LazyFrame | pl.DataFrame,
    dataset_end_date: date = DATASET_END_DATE,
    date_format: str | None = SOURCE_DATE_FORMAT,
) -> CleanResult:
    """Validate dates and derive event/duration while retaining pending cases.

    An event is a recorded decision (1). A case without a decision is right-censored
    (0) at the dataset end date, so its observed duration is still included.
    """
    lazy_cases = cases.lazy() if isinstance(cases, pl.DataFrame) else cases
    required = {CASE_ID, FILING_DATE, DECISION_DATE}
    available = set(lazy_cases.collect_schema().names())
    missing = sorted(required - available)
    if missing:
        raise ValueError(
            f"Cleaning input is missing canonical columns: {', '.join(missing)}"
        )

    prepared = lazy_cases.with_columns(
        pl.col(CASE_ID).cast(pl.String).str.strip_chars().alias(CASE_ID),
        pl.col(FILING_DATE)
        .cast(pl.String)
        .str.strip_chars()
        .alias(RAW_FILING_DATE_VALUE),
        pl.col(DECISION_DATE)
        .cast(pl.String)
        .str.strip_chars()
        .alias(RAW_DECISION_DATE_VALUE),
    ).with_columns(
        pl.col(RAW_FILING_DATE_VALUE)
        .str.to_date(format=date_format, strict=False)
        .alias(FILING_DATE),
        pl.col(RAW_DECISION_DATE_VALUE)
        .str.to_date(format=date_format, strict=False)
        .alias(DECISION_DATE),
    )

    missing_filing = pl.col(FILING_DATE).is_null()
    missing_id = pl.col(CASE_ID).is_null() | (pl.col(CASE_ID) == "")
    decision_value_present = (
        pl.col(RAW_DECISION_DATE_VALUE).is_not_null()
        & (pl.col(RAW_DECISION_DATE_VALUE).str.strip_chars() != "")
    ).fill_null(False)
    invalid_decision = (
        decision_value_present & pl.col(DECISION_DATE).is_null()
    ).fill_null(False)
    future_date = (
        pl.col(FILING_DATE) > pl.lit(dataset_end_date, dtype=pl.Date)
    ).fill_null(False) | (
        pl.col(DECISION_DATE) > pl.lit(dataset_end_date, dtype=pl.Date)
    ).fill_null(
        False
    )
    decision_before_filing = (
        pl.col(DECISION_DATE).is_not_null()
        & (pl.col(DECISION_DATE) < pl.col(FILING_DATE))
    ).fill_null(False)
    valid = ~(
        missing_filing
        | missing_id
        | invalid_decision
        | future_date
        | decision_before_filing
    )

    missing_id_reason = ~missing_filing & missing_id
    invalid_decision_reason = ~missing_filing & ~missing_id & invalid_decision
    future_date_reason = ~missing_filing & ~missing_id & ~invalid_decision & future_date
    before_filing_reason = (
        ~missing_filing
        & ~missing_id
        & ~invalid_decision
        & ~future_date
        & decision_before_filing
    )

    summary = (
        prepared.select(
            pl.len().alias("_rows_in"),
            missing_filing.cast(pl.UInt64).sum().fill_null(0).alias("_missing_filing"),
            missing_id_reason.cast(pl.UInt64).sum().fill_null(0).alias("_missing_id"),
            invalid_decision_reason.cast(pl.UInt64)
            .sum()
            .fill_null(0)
            .alias("_invalid_decision"),
            future_date_reason.cast(pl.UInt64).sum().fill_null(0).alias("_future_date"),
            before_filing_reason.cast(pl.UInt64)
            .sum()
            .fill_null(0)
            .alias("_before_filing"),
            valid.cast(pl.UInt64).sum().fill_null(0).alias("_valid_rows"),
            pl.col(CASE_ID).filter(valid).n_unique().alias("_unique_case_ids"),
        )
        .collect()
        .row(0, named=True)
    )

    rows_in = int(summary["_rows_in"])
    valid_rows = int(summary["_valid_rows"])
    unique_case_ids = int(summary["_unique_case_ids"])
    duplicate_count = valid_rows - unique_case_ids
    report = CleaningReport(
        rows_in=rows_in,
        missing_or_invalid_filing_date=int(summary["_missing_filing"]),
        missing_case_id=int(summary["_missing_id"]),
        invalid_decision_date=int(summary["_invalid_decision"]),
        future_date=int(summary["_future_date"]),
        decision_before_filing=int(summary["_before_filing"]),
        duplicate_case_id=duplicate_count,
        rows_out=unique_case_ids,
    )
    LOGGER.info(
        "Removed rows: missing/unparseable filing date=%d, missing case ID=%d, "
        "invalid decision date=%d, future date=%d, decision before filing=%d, "
        "duplicate case ID=%d; kept=%d of %d",
        report.missing_or_invalid_filing_date,
        report.missing_case_id,
        report.invalid_decision_date,
        report.future_date,
        report.decision_before_filing,
        report.duplicate_case_id,
        report.rows_out,
        report.rows_in,
    )

    cleaned = (
        prepared.filter(valid)
        .unique(subset=[CASE_ID], keep="first", maintain_order=False)
        .with_columns(
            pl.when(pl.col(DECISION_DATE).is_not_null())
            .then((pl.col(DECISION_DATE) - pl.col(FILING_DATE)).dt.total_days())
            .otherwise(
                (
                    pl.lit(dataset_end_date, dtype=pl.Date) - pl.col(FILING_DATE)
                ).dt.total_days()
            )
            .cast(pl.Int64)
            .alias(DURATION_DAYS),
            pl.col(DECISION_DATE).is_not_null().cast(pl.Int8).alias(EVENT),
            pl.col(FILING_DATE).dt.year().alias(FILING_YEAR),
            pl.col(FILING_DATE).dt.month().alias(FILING_MONTH),
        )
        .drop(RAW_FILING_DATE_VALUE, RAW_DECISION_DATE_VALUE)
    )
    return CleanResult(cases=cleaned, report=report)
