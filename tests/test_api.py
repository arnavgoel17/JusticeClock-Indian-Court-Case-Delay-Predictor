"""Tests for the high-level programmatic API."""

import json
from pathlib import Path

import polars as pl
import pytest

from justiceclock.api import load_app_data
from justiceclock.config import (
    APP_SUMMARY_PATH,
    DISTRICT_SURVIVAL_PATH,
    OVERALL_SURVIVAL_PATH,
    WORKLOAD_PROFILES_PATH,
)


def test_load_app_data_reports_all_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Streamlit app data is missing"):
        load_app_data(tmp_path)


def test_load_app_data_reads_summary_and_tables(tmp_path: Path) -> None:
    summary = {"cases_analyzed": 3, "synthetic_demo_data": True}
    (tmp_path / APP_SUMMARY_PATH.name).write_text(
        json.dumps(summary),
        encoding="utf-8",
    )
    table = pl.DataFrame({"district": ["Jaipur"], "case_count": [3]})
    for path in (
        DISTRICT_SURVIVAL_PATH,
        OVERALL_SURVIVAL_PATH,
        WORKLOAD_PROFILES_PATH,
    ):
        table.write_parquet(tmp_path / path.name)

    data = load_app_data(tmp_path)

    assert data.summary == summary
    assert data.district_survival["case_count"].tolist() == [3]
    assert data.as_tuple()[0] == summary
