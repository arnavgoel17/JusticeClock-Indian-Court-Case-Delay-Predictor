"""Tests for shared utility helpers."""

from pathlib import Path

import polars as pl

from justiceclock.config import STATE_CODE
from justiceclock.utils import is_synthetic_cases, read_json, safe_filename, write_json


def test_is_synthetic_cases_detects_synthetic_state_codes() -> None:
    synthetic = pl.DataFrame({STATE_CODE: ["SYNTHETIC_RJ", "SYNTHETIC_RJ"]})
    real = pl.DataFrame({STATE_CODE: ["RJ", "RJ"]})

    assert is_synthetic_cases(synthetic) is True
    assert is_synthetic_cases(real) is False


def test_is_synthetic_cases_handles_missing_state_column() -> None:
    assert is_synthetic_cases(pl.DataFrame({"case_id": ["a"]})) is False


def test_safe_filename_normalizes_labels() -> None:
    assert safe_filename("Case Type / Court") == "case_type_court"


def test_write_json_and_read_json_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "payload.json"

    written = write_json(path, {"value": 1})

    assert written == path
    assert read_json(path) == {"value": 1}
