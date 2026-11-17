"""Tests for invalid-date handling, deduplication, and survival censoring."""

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from justiceclock.clean import clean_cases
from justiceclock.config import (
    CASE_ID,
    DATASET_END_DATE,
    DECISION_DATE,
    DURATION_DAYS,
    EVENT,
    FILING_DATE,
    RAW_CASE_COLUMN_MAP,
    STATE,
    STATE_CODE,
)
from justiceclock.load import ColumnMappingError, scan_case_files


def _case_frame(
    case_ids: list[str | None],
    filing_dates: list[str | None],
    decision_dates: list[str | None],
) -> pl.DataFrame:
    """Build minimal canonical records for focused cleaning tests."""
    return pl.DataFrame(
        {
            CASE_ID: case_ids,
            FILING_DATE: filing_dates,
            DECISION_DATE: decision_dates,
        },
        schema_overrides={
            CASE_ID: pl.String,
            FILING_DATE: pl.String,
            DECISION_DATE: pl.String,
        },
    )


def test_decided_and_pending_cases_have_correct_event_and_duration() -> None:
    cases = _case_frame(
        ["decided", "pending"],
        ["2012-01-01", "2012-01-01"],
        ["2012-02-10", None],
    )

    result = clean_cases(cases)
    output = result.cases.collect().sort(CASE_ID)
    decided, pending = output.iter_rows(named=True)

    assert decided[EVENT] == 1
    assert decided[DURATION_DAYS] == 40
    assert decided[DECISION_DATE] == date(2012, 2, 10)
    assert pending[EVENT] == 0
    assert pending[DECISION_DATE] is None
    assert pending[DURATION_DAYS] == (DATASET_END_DATE - date(2012, 1, 1)).days
    assert result.report.rows_out == 2


def test_invalid_dates_are_removed_and_reported_by_rule() -> None:
    cases = _case_frame(
        [
            "valid",
            "missing-filing",
            "bad-decision",
            "future-filing",
            "future-decision",
            "decision-before-filing",
        ],
        [
            "2012-01-01",
            None,
            "2012-01-01",
            "2019-01-01",
            "2012-01-01",
            "2012-02-01",
        ],
        [
            None,
            None,
            "not-a-date",
            None,
            "2019-01-01",
            "2012-01-31",
        ],
    )

    result = clean_cases(cases)
    output = result.cases.collect()

    assert output.get_column(CASE_ID).to_list() == ["valid"]
    assert result.report.rows_in == 6
    assert result.report.missing_or_invalid_filing_date == 1
    assert result.report.invalid_decision_date == 1
    assert result.report.future_date == 2
    assert result.report.decision_before_filing == 1
    assert result.report.rows_out == 1


def test_duplicate_case_ids_are_removed_and_counted() -> None:
    cases = _case_frame(
        ["repeat", "repeat", "unique"],
        ["2012-01-01", "2012-01-01", "2012-02-01"],
        [None, None, None],
    )

    result = clean_cases(cases)

    assert result.cases.collect().height == 2
    assert result.report.duplicate_case_id == 1
    assert result.report.rows_removed == 1


def test_raw_loader_uses_explicit_column_mapping(tmp_path: Path) -> None:
    source_path = tmp_path / "arbitrary_source_names.csv"
    source_path.write_text(
        "record_ref,state_key,filing_col,decision_col\n"
        "A-1,rj-code,2012-01-01,\n"
        "A-2,other-code,2012-01-01,\n",
        encoding="utf-8",
    )
    source_map = {
        CASE_ID: "record_ref",
        STATE_CODE: "state_key",
        FILING_DATE: "filing_col",
        DECISION_DATE: "decision_col",
    }

    loaded = scan_case_files(
        [source_path],
        column_map=source_map,
        target_state_code="rj-code",
    ).collect()

    assert loaded.height == 1
    assert loaded.columns == [CASE_ID, STATE, STATE_CODE, FILING_DATE, DECISION_DATE]
    assert loaded.get_column(CASE_ID).to_list() == ["A-1"]
    assert loaded.get_column(STATE).to_list() == ["Rajasthan"]


def test_raw_loader_fails_until_required_mappings_are_set() -> None:
    with pytest.raises(ColumnMappingError, match="RAW_CASE_COLUMN_MAP"):
        scan_case_files(
            [Path("not-opened.csv")],
            column_map=RAW_CASE_COLUMN_MAP,
            target_state_code="rj-code",
        )
