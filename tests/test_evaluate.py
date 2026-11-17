"""Tests for held-out survival metrics under right censoring."""

import numpy as np

from justiceclock.evaluate import (
    evaluate_survival_predictions,
    make_metric_time_grid,
)


def test_evaluate_returns_concordance_brier_and_censor_aware_calibration() -> None:
    train_durations = np.arange(100, 2500, 100, dtype=float)
    train_events = np.tile([True, True, False], 8)[: len(train_durations)]
    test_durations = np.array([200, 400, 600, 800, 1000, 1200, 1400, 1600], dtype=float)
    test_events = np.array([True, False, True, True, False, True, False, True])
    time_grid = make_metric_time_grid(train_durations, test_durations, points=30)
    survival = np.tile(np.exp(-time_grid / 1800.0), (len(test_durations), 1))
    horizons = np.array([365.25, 730.5, 1095.75])
    calibration_survival = np.tile(
        np.exp(-horizons / 1800.0),
        (len(test_durations), 1),
    )

    metrics = evaluate_survival_predictions(
        train_durations,
        train_events,
        test_durations,
        test_events,
        risk_scores=-test_durations,
        survival_probabilities=survival,
        times_days=time_grid,
        n_calibration_bins=5,
        calibration_survival_probabilities=calibration_survival,
    )

    assert 0.0 <= metrics["harrell_c_index"] <= 1.0
    assert 0.0 <= metrics["uno_c_index"] <= 1.0
    assert metrics["integrated_brier_score"] >= 0.0
    assert len(metrics["calibration_in_the_large"]) == 3
    assert len(metrics["calibration_bins"]) == 15
