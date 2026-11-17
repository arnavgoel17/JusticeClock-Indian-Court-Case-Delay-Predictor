"""Leakage-aware feature engineering for case-at-filing predictions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from sklearn.preprocessing import OneHotEncoder

from justiceclock.config import (
    ACT_CATEGORY_UNKNOWN,
    ACT_SECTION_CATEGORY,
    ACT_SECTION_RULES,
    ACT_SECTION_TEXT,
    CASE_ID,
    CASE_NATURE,
    CASES_FILED_ON_DATE,
    CASE_TYPE,
    CATEGORICAL_FEATURES,
    COURT_ID,
    COURT_TYPE,
    COURT_WORKLOAD_AT_FILING,
    CUMULATIVE_CASES,
    DISTRICT,
    FEMALE_GENDER_VALUES,
    FILING_DATE,
    FILING_MONTH,
    FILING_YEAR,
    MALE_GENDER_VALUES,
    PETITIONER_FEMALE,
    PETITIONER_GENDER,
    RESPONDENT_FEMALE,
    RESPONDENT_GENDER,
)


def _act_category_expression() -> pl.Expr:
    """Build the rule-based text-to-category expression used by Polars."""
    act_text = (
        pl.col(ACT_SECTION_TEXT)
        .cast(pl.String)
        .fill_null("")
        .str.to_lowercase()
    )
    category = pl.lit(ACT_CATEGORY_UNKNOWN)
    for label, pattern in reversed(ACT_SECTION_RULES):
        category = pl.when(act_text.str.contains(pattern)).then(pl.lit(label)).otherwise(
            category
        )
    return category.alias(ACT_SECTION_CATEGORY)


def _female_flag_expression(gender_column: str, output_column: str) -> pl.Expr:
    """Return 1 for female, 0 for male, and null for unrecognized values."""
    gender = (
        pl.col(gender_column)
        .cast(pl.String)
        .str.strip_chars()
        .str.to_lowercase()
    )
    return (
        pl.when(gender.is_in(FEMALE_GENDER_VALUES))
        .then(pl.lit(1, dtype=pl.Int8))
        .when(gender.is_in(MALE_GENDER_VALUES))
        .then(pl.lit(0, dtype=pl.Int8))
        .otherwise(None)
        .cast(pl.Int8)
        .alias(output_column)
    )


def engineer_features(cases: pl.LazyFrame | pl.DataFrame) -> pl.LazyFrame:
    """Add filing-time features without reading outcomes or same-day cases.

    Court workload counts input-cohort cases filed at the same court on strictly
    earlier filing dates. Cases filed on the same day do not count toward each
    other's workload, and decision dates are never used in this calculation.
    """
    lazy_cases = cases.lazy() if isinstance(cases, pl.DataFrame) else cases
    required = {
        CASE_ID,
        COURT_ID,
        COURT_TYPE,
        CASE_NATURE,
        CASE_TYPE,
        DISTRICT,
        ACT_SECTION_TEXT,
        FILING_DATE,
        PETITIONER_GENDER,
        RESPONDENT_GENDER,
    }
    schema = lazy_cases.collect_schema()
    missing = sorted(required - set(schema.names()))
    if missing:
        raise ValueError(
            f"Feature input is missing canonical columns: {', '.join(missing)}"
        )
    if schema[FILING_DATE] != pl.Date:
        raise ValueError("Run clean_cases before feature engineering; filing_date must be Date.")

    base = lazy_cases
    if COURT_WORKLOAD_AT_FILING in schema:
        base = base.drop(COURT_WORKLOAD_AT_FILING)

    daily_counts = (
        base.group_by([COURT_ID, FILING_DATE])
        .agg(pl.len().cast(pl.Int64).alias(CASES_FILED_ON_DATE))
        .sort([COURT_ID, FILING_DATE])
        .with_columns(
            pl.col(CASES_FILED_ON_DATE)
            .cum_sum()
            .over(COURT_ID, order_by=FILING_DATE)
            .alias(CUMULATIVE_CASES)
        )
        .with_columns(
            (pl.col(CUMULATIVE_CASES) - pl.col(CASES_FILED_ON_DATE)).alias(
                COURT_WORKLOAD_AT_FILING
            )
        )
        .select([COURT_ID, FILING_DATE, COURT_WORKLOAD_AT_FILING])
    )

    return (
        base.with_columns(
            _act_category_expression(),
            _female_flag_expression(PETITIONER_GENDER, PETITIONER_FEMALE),
            _female_flag_expression(RESPONDENT_GENDER, RESPONDENT_FEMALE),
            pl.col(FILING_DATE).dt.year().alias(FILING_YEAR),
            pl.col(FILING_DATE).dt.month().alias(FILING_MONTH),
        )
        .join(daily_counts, on=[COURT_ID, FILING_DATE], how="left")
    )


def _categorical_matrix(
    features: pl.DataFrame,
    categorical_columns: Sequence[str],
) -> np.ndarray:
    """Convert selected categoricals to a stable string matrix."""
    if features.height == 0:
        raise ValueError("Cannot fit or transform categorical features on zero rows.")
    missing = sorted(set(categorical_columns) - set(features.columns))
    if missing:
        raise ValueError(f"Missing categorical columns: {', '.join(missing)}")
    return features.select(
        [
            pl.col(column).cast(pl.String).fill_null("Unknown")
            for column in categorical_columns
        ]
    ).to_numpy()


def fit_one_hot_encoder(
    training_features: pl.DataFrame,
    categorical_columns: Sequence[str] = CATEGORICAL_FEATURES,
) -> OneHotEncoder:
    """Fit categories on training rows only; reuse the encoder for validation/test."""
    columns = tuple(categorical_columns)
    if not columns:
        raise ValueError("At least one categorical feature column is required.")
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype=np.int8,
    )
    encoder.fit(_categorical_matrix(training_features, columns))
    return encoder


def one_hot_encode(
    features: pl.DataFrame,
    encoder: OneHotEncoder,
    categorical_columns: Sequence[str] = CATEGORICAL_FEATURES,
) -> pl.DataFrame:
    """Transform categoricals using a training-fitted encoder."""
    columns = tuple(categorical_columns)
    matrix = _categorical_matrix(features, columns)
    encoded = encoder.transform(matrix)
    names = encoder.get_feature_names_out(columns)
    return pl.DataFrame(
        {
            name: encoded[:, index].astype(np.int8)
            for index, name in enumerate(names)
        }
    )
