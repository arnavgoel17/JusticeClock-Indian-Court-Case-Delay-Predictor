"""Censoring-aware metrics and calibration summaries for survival models."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from lifelines import KaplanMeierFitter
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    integrated_brier_score,
)
from sksurv.util import Surv


def make_survival_target(
    durations: np.ndarray,
    events: np.ndarray,
) -> np.ndarray:
    """Create scikit-survival's structured outcome after validating inputs."""
    duration_values = np.asarray(durations, dtype=np.float64)
    raw_events = np.asarray(events)
    if not np.isin(raw_events, [0, 1, False, True]).all():
        raise ValueError("Event indicators must contain only 0 or 1.")
    event_values = raw_events.astype(bool)
    if duration_values.ndim != 1 or event_values.ndim != 1:
        raise ValueError("Durations and event indicators must be one-dimensional.")
    if duration_values.size != event_values.size or duration_values.size == 0:
        raise ValueError(
            "Durations and events must be non-empty arrays of equal length."
        )
    if not np.isfinite(duration_values).all() or (duration_values <= 0).any():
        raise ValueError("Model durations must be finite and greater than zero.")
    return Surv.from_arrays(event=event_values, time=duration_values)


def _calibration_at_horizons(
    durations: np.ndarray,
    events: np.ndarray,
    predicted_survival_at_horizons: np.ndarray,
    horizons_years: Sequence[int],
    n_bins: int,
) -> tuple[list[dict[str, float | int]], list[dict[str, float | int]]]:
    """Compare mean predicted resolution with Kaplan-Meier observed resolution."""
    horizon_years_values = tuple(int(year) for year in horizons_years)
    calibration: list[dict[str, float | int]] = []
    calibration_bins: list[dict[str, float | int]] = []
    if n_bins < 1:
        raise ValueError("n_bins must be at least one.")
    if not horizon_years_values or any(year <= 0 for year in horizon_years_values):
        raise ValueError(
            "Calibration horizons must be a non-empty sequence of positive years."
        )
    if predicted_survival_at_horizons.shape != (
        len(durations),
        len(horizon_years_values),
    ):
        raise ValueError("Calibration predictions must have one column per horizon.")

    kmf = KaplanMeierFitter().fit(durations, event_observed=events)
    for horizon_index, horizon_years in enumerate(horizon_years_values):
        horizon_days = float(horizon_years) * 365.25
        survival_at_horizon = predicted_survival_at_horizons[:, horizon_index]
        predicted_resolution = 1.0 - survival_at_horizon
        observed_resolution = float(1.0 - kmf.predict(float(horizon_days)))
        calibration.append(
            {
                "horizon_years": int(horizon_years),
                "mean_predicted_resolution": float(predicted_resolution.mean()),
                "km_observed_resolution": observed_resolution,
                "absolute_gap": float(
                    abs(predicted_resolution.mean() - observed_resolution)
                ),
            }
        )

        order = np.argsort(predicted_resolution, kind="stable")
        for bin_index, indices in enumerate(
            np.array_split(order, min(n_bins, len(order))), 1
        ):
            bin_kmf = KaplanMeierFitter().fit(
                durations[indices],
                event_observed=events[indices],
            )
            bin_observed = float(1.0 - bin_kmf.predict(float(horizon_days)))
            bin_predicted = float(predicted_resolution[indices].mean())
            calibration_bins.append(
                {
                    "horizon_years": int(horizon_years),
                    "bin": bin_index,
                    "n_cases": int(indices.size),
                    "mean_predicted_resolution": bin_predicted,
                    "km_observed_resolution": bin_observed,
                    "absolute_gap": abs(bin_predicted - bin_observed),
                }
            )
    return calibration, calibration_bins


def evaluate_survival_predictions(
    train_durations: np.ndarray,
    train_events: np.ndarray,
    test_durations: np.ndarray,
    test_events: np.ndarray,
    risk_scores: np.ndarray,
    survival_probabilities: np.ndarray,
    times_days: np.ndarray,
    *,
    horizons_years: Sequence[int] = (1, 2, 3),
    n_calibration_bins: int = 10,
    calibration_survival_probabilities: np.ndarray | None = None,
) -> dict[str, object]:
    """Calculate Harrell/Uno C-index, integrated Brier score, and calibration.

    ``risk_scores`` must increase with the hazard (shorter expected duration).
    Survival probabilities have shape ``(test_cases, time_points)``.
    """
    horizons_years = tuple(int(year) for year in horizons_years)
    if not horizons_years or any(year <= 0 for year in horizons_years):
        raise ValueError(
            "Calibration horizons must be a non-empty sequence of positive years."
        )
    train_y = make_survival_target(train_durations, train_events)
    test_y = make_survival_target(test_durations, test_events)
    train_time = np.asarray(train_durations, dtype=np.float64)
    test_time = np.asarray(test_durations, dtype=np.float64)
    test_event = np.asarray(test_events, dtype=bool)
    risk = np.asarray(risk_scores, dtype=np.float64)
    survival = np.asarray(survival_probabilities, dtype=np.float64)
    time_grid = np.asarray(times_days, dtype=np.float64)
    if risk.shape != test_time.shape:
        raise ValueError("One risk score is required for every test case.")
    if survival.shape != (test_time.size, time_grid.size):
        raise ValueError(
            "Survival probabilities must have shape (test_cases, time_points)."
        )
    if (
        time_grid.ndim != 1
        or time_grid.size < 2
        or not np.isfinite(time_grid).all()
        or (time_grid <= 0).any()
        or (np.diff(time_grid) <= 0).any()
    ):
        raise ValueError("Metric time points must be finite, positive, and increasing.")
    if calibration_survival_probabilities is None:
        horizon_times = np.asarray(horizons_years, dtype=np.float64) * 365.25
        if (horizon_times < time_grid[0]).any() or (
            horizon_times > time_grid[-1]
        ).any():
            raise ValueError(
                "Provide survival predictions at each requested calibration horizon."
            )
        calibration_survival = np.column_stack(
            [
                np.asarray(
                    [
                        np.interp(horizon, time_grid, case_curve)
                        for case_curve in survival
                    ]
                )
                for horizon in horizon_times
            ]
        )
    else:
        calibration_survival = np.asarray(
            calibration_survival_probabilities,
            dtype=np.float64,
        )

    if calibration_survival.shape != (test_time.size, len(horizons_years)):
        raise ValueError(
            "Calibration predictions must have shape (test_cases, horizons)."
        )
    if not np.isfinite(risk).all() or not np.isfinite(survival).all():
        raise ValueError("Predictions must contain only finite values.")
    if not np.isfinite(calibration_survival).all():
        raise ValueError("Calibration predictions must contain only finite values.")
    if ((survival < 0) | (survival > 1)).any():
        raise ValueError("Survival probabilities must lie between zero and one.")
    if ((calibration_survival < 0) | (calibration_survival > 1)).any():
        raise ValueError("Calibration probabilities must lie between zero and one.")
    common_upper = min(float(train_time.max()), float(test_time.max()))
    tau = float(np.nextafter(common_upper, -np.inf))
    if tau <= max(float(train_time.min()), float(test_time.min())):
        raise ValueError(
            "Train and test follow-up have insufficient overlap for Uno's C-index."
        )

    harrell_c = float(concordance_index_censored(test_event, test_time, risk)[0])
    uno_c = float(concordance_index_ipcw(train_y, test_y, risk, tau=tau)[0])
    ibs = float(integrated_brier_score(train_y, test_y, survival, time_grid))
    calibration, calibration_bins = _calibration_at_horizons(
        test_time,
        test_event,
        calibration_survival,
        horizons_years,
        n_calibration_bins,
    )
    weighted_bin_gap = sum(
        row["absolute_gap"] * row["n_cases"] for row in calibration_bins
    ) / sum(row["n_cases"] for row in calibration_bins)
    return {
        "harrell_c_index": harrell_c,
        "uno_c_index": uno_c,
        "integrated_brier_score": ibs,
        "calibration_mean_absolute_gap": float(weighted_bin_gap),
        "calibration_in_the_large": calibration,
        "calibration_bins": calibration_bins,
    }


def make_metric_time_grid(
    train_durations: np.ndarray,
    test_durations: np.ndarray,
    *,
    points: int = 100,
) -> np.ndarray:
    """Build an integrated-Brier time grid within common train/test follow-up."""
    train_time = np.asarray(train_durations, dtype=np.float64)
    test_time = np.asarray(test_durations, dtype=np.float64)
    if train_time.size == 0 or test_time.size == 0:
        raise ValueError("Cannot build a metric time grid for empty cohorts.")
    if (
        not np.isfinite(train_time).all()
        or not np.isfinite(test_time).all()
        or (train_time <= 0).any()
        or (test_time <= 0).any()
    ):
        raise ValueError("Metric durations must be finite and positive.")
    if points < 2:
        raise ValueError("At least two metric time points are required.")
    lower = max(float(train_time.min()), float(test_time.min()))
    upper = min(float(train_time.max()), float(test_time.max()))
    upper_exclusive = float(np.nextafter(upper, lower))
    if not np.isfinite([lower, upper_exclusive]).all() or upper_exclusive <= lower:
        raise ValueError("Train and test follow-up have insufficient overlap for IBS.")
    return np.linspace(lower, upper_exclusive, points)
