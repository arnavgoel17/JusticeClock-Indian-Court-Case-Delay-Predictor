"""Tests for chronological splitting and survival-target preparation."""

import numpy as np
import polars as pl
import pytest

from justiceclock.config import DURATION_DAYS, EVENT, FILING_YEAR
from justiceclock.model import (
    aft_label_bounds,
    extract_survival_targets,
    time_based_split,
)


def test_time_split_holds_out_latest_filing_years() -> None:
    cases = pl.DataFrame(
        {
            FILING_YEAR: [2012, 2010, 2011, 2012, 2010],
            "case_id": ["a", "b", "c", "d", "e"],
        }
    )

    split = time_based_split(cases)

    assert split.train_years == (2010, 2011)
    assert split.test_years == (2012,)
    assert (
        split.train.get_column(FILING_YEAR).max()
        < split.test.get_column(FILING_YEAR).min()
    )


def test_time_split_requires_distinct_train_and_test_years() -> None:
    cases = pl.DataFrame({FILING_YEAR: [2012, 2012]})

    with pytest.raises(ValueError, match="at least two distinct filing years"):
        time_based_split(cases)


def test_zero_day_duration_is_floored_only_in_model_targets() -> None:
    cases = pl.DataFrame(
        {
            DURATION_DAYS: [0, 30],
            EVENT: [1, 0],
        }
    )

    durations, events = extract_survival_targets(cases)

    assert durations.tolist() == [1.0, 30.0]
    assert events.tolist() == [True, False]
    assert cases.get_column(DURATION_DAYS).to_list() == [0, 30]


def test_aft_bounds_represent_right_censoring_as_open_ended() -> None:
    lower, upper = aft_label_bounds(
        np.array([10.0, 20.0]),
        np.array([True, False]),
    )

    assert lower.tolist() == [10.0, 20.0]
    assert upper[0] == 10.0
    assert np.isinf(upper[1])
