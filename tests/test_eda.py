"""Tests for censoring-aware EDA outputs."""

import polars as pl

from justiceclock.config import (
    CASE_NATURE,
    CASE_TYPE,
    DISTRICT,
    DURATION_DAYS,
    EVENT,
    FILING_YEAR,
    STATE_CODE,
)
from justiceclock.eda import log_rank_test, plot_kaplan_meier


def _survival_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            DURATION_DAYS: [10, 20, 30, 40],
            EVENT: [1, 0, 1, 1],
            CASE_TYPE: ["Civil", "Civil", "Criminal", "Criminal"],
            CASE_NATURE: ["civil", "civil", "criminal", "criminal"],
            DISTRICT: ["Jaipur", "Jaipur", "Kota", "Kota"],
            FILING_YEAR: [2010, 2010, 2011, 2011],
            STATE_CODE: ["SYNTHETIC_RJ"] * 4,
        }
    )


def test_kaplan_meier_plot_is_saved_for_synthetic_frame(tmp_path) -> None:
    path = tmp_path / "km.png"

    saved_path = plot_kaplan_meier(_survival_frame(), CASE_TYPE, path)

    assert saved_path == path
    assert path.is_file()
    assert path.stat().st_size > 0


def test_log_rank_test_returns_group_count_and_valid_probability() -> None:
    result = log_rank_test(_survival_frame(), CASE_TYPE)

    assert result["group_column"] == CASE_TYPE
    assert result["group_count"] == 2
    assert 0.0 <= result["p_value"] <= 1.0
