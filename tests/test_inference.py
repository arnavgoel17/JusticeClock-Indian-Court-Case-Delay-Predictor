"""Tests for model-bundle validation and survival-curve summaries."""

from pathlib import Path

import numpy as np
import pytest

from justiceclock.inference import (
    estimate_curve_summary,
    load_model_bundle,
    validate_model_bundle,
)


def test_validate_model_bundle_rejects_missing_keys() -> None:
    with pytest.raises(ValueError, match="missing keys"):
        validate_model_bundle({"model_type": "cox_ph"})


def test_load_model_bundle_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Trained model not found"):
        load_model_bundle(tmp_path / "missing.joblib")


def test_estimate_curve_summary_reads_median_crossing() -> None:
    time_grid = np.array([1.0, 100.0, 200.0, 365.25, 730.5])
    survival_curve = np.array([1.0, 0.8, 0.4, 0.3, 0.1])

    median_days, resolution = estimate_curve_summary(
        survival_curve,
        time_grid,
        horizons_years=(1, 2),
    )

    assert median_days == 200.0
    assert resolution == pytest.approx((1.0 - 0.3, 1.0 - 0.1))


def test_estimate_curve_summary_returns_none_when_median_not_reached() -> None:
    time_grid = np.array([1.0, 100.0, 200.0])
    median_days, _ = estimate_curve_summary(
        np.array([1.0, 0.9, 0.8]),
        time_grid,
    )

    assert median_days is None


def test_estimate_curve_summary_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="equal-length"):
        estimate_curve_summary(np.array([1.0, 0.5]), np.array([1.0]))
