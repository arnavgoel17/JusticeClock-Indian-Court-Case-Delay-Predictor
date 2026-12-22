"""Tests for filing-time feature engineering and train-fitted encoding."""

from datetime import date

import polars as pl
import pytest

from justiceclock.config import (
    ACT_SECTION_CATEGORY,
    ACT_SECTION_TEXT,
    CASE_ID,
    CASE_NATURE,
    CASE_TYPE,
    COURT_ID,
    COURT_TYPE,
    COURT_WORKLOAD_AT_FILING,
    DISTRICT,
    FILING_DATE,
    FILING_MONTH,
    FILING_YEAR,
    PETITIONER_FEMALE,
    PETITIONER_GENDER,
    RESPONDENT_FEMALE,
    RESPONDENT_GENDER,
)
from justiceclock.features import (
    engineer_features,
    fit_one_hot_encoder,
    one_hot_encode,
)


def _feature_input() -> pl.DataFrame:
    """Create deliberately shuffled, same-day cases at two courts."""
    return pl.DataFrame(
        {
            CASE_ID: ["later", "first-a", "other-court", "first-b"],
            COURT_ID: ["court-1", "court-1", "court-2", "court-1"],
            COURT_TYPE: ["District", "District", "Sessions", "District"],
            CASE_NATURE: ["civil", "civil", "criminal", "civil"],
            CASE_TYPE: ["Civil suit", "Civil suit", "Criminal trial", "Family matter"],
            DISTRICT: ["Jaipur", "Jaipur", "Kota", "Jaipur"],
            ACT_SECTION_TEXT: [
                "Indian Penal Code",
                "Code of Civil Procedure",
                "Motor Vehicles Act",
                "Family and maintenance",
            ],
            FILING_DATE: [
                date(2012, 1, 2),
                date(2012, 1, 1),
                date(2012, 1, 1),
                date(2012, 1, 1),
            ],
            PETITIONER_GENDER: ["female", "male", None, "F"],
            RESPONDENT_GENDER: ["male", "female", "unknown", "M"],
        }
    )


def test_workload_counts_only_strictly_earlier_filings_at_same_court() -> None:
    output = engineer_features(_feature_input()).collect().sort(CASE_ID)
    workload_by_id = dict(
        zip(
            output.get_column(CASE_ID).to_list(),
            output.get_column(COURT_WORKLOAD_AT_FILING).to_list(),
            strict=True,
        )
    )

    assert workload_by_id == {
        "first-a": 0,
        "first-b": 0,
        "later": 2,
        "other-court": 0,
    }


def test_features_map_act_text_dates_and_nullable_gender_flags() -> None:
    output = engineer_features(_feature_input()).collect().sort(CASE_ID)
    by_id = {row[CASE_ID]: row for row in output.iter_rows(named=True)}

    assert by_id["first-a"][ACT_SECTION_CATEGORY] == "Civil procedure"
    assert by_id["first-b"][ACT_SECTION_CATEGORY] == "Family law"
    assert by_id["later"][ACT_SECTION_CATEGORY] == "Criminal law"
    assert by_id["later"][FILING_YEAR] == 2012
    assert by_id["later"][FILING_MONTH] == 1
    assert by_id["first-a"][PETITIONER_FEMALE] == 0
    assert by_id["first-b"][PETITIONER_FEMALE] == 1
    assert by_id["other-court"][PETITIONER_FEMALE] is None
    assert by_id["other-court"][RESPONDENT_FEMALE] is None


def test_one_hot_encoder_ignores_categories_not_seen_during_training() -> None:
    training = pl.DataFrame({CASE_TYPE: ["Civil suit", "Civil suit"]})
    held_out = pl.DataFrame({CASE_TYPE: ["Unseen case type"]})

    encoder = fit_one_hot_encoder(training, categorical_columns=(CASE_TYPE,))
    encoded = one_hot_encode(
        held_out,
        encoder,
        categorical_columns=(CASE_TYPE,),
    )

    assert encoded.shape == (1, 1)
    assert encoded.row(0) == (0,)


def test_feature_engineering_requires_canonical_columns() -> None:
    with pytest.raises(ValueError, match="missing canonical columns"):
        engineer_features(pl.DataFrame({ACT_SECTION_TEXT: ["Civil"]}))
