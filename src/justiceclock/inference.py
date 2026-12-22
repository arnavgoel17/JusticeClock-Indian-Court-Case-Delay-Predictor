"""Model loading, case-profile inference, and local explanations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl

from justiceclock.config import (
    APP_EXPLANATION_TOP_N,
    APP_TIME_GRID_END_DAYS,
    APP_TIME_GRID_POINTS,
    APP_TIME_GRID_START_DAYS,
    CALIBRATION_HORIZONS_YEARS,
)
from justiceclock.explain import summarize_shap_values
from justiceclock.model import XGBoostAFTModel, predict_survival_probabilities

REQUIRED_BUNDLE_KEYS = frozenset({"model_type", "model", "preprocessor"})
DAYS_PER_YEAR = 365.25


@dataclass(frozen=True)
class CasePrediction:
    """Survival curve and local SHAP summary for one case profile."""

    time_grid: np.ndarray
    survival_probabilities: np.ndarray
    median_days: float | None
    resolution_probabilities: tuple[float, ...]
    shap_summary: pd.DataFrame


def default_time_grid() -> np.ndarray:
    """Return the standard app prediction grid from one day to ten years."""
    return np.linspace(
        APP_TIME_GRID_START_DAYS,
        APP_TIME_GRID_END_DAYS,
        APP_TIME_GRID_POINTS,
    )


def validate_model_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Validate that a deserialized model bundle has all required keys."""
    if not isinstance(bundle, Mapping):
        raise TypeError("Model bundle must be a mapping.")
    missing = REQUIRED_BUNDLE_KEYS - set(bundle)
    if missing:
        raise ValueError(f"Model bundle is missing keys: {', '.join(sorted(missing))}")
    return dict(bundle)


def load_model_bundle(path: str | Path) -> dict[str, Any]:
    """Load and validate a serialized model bundle from disk."""
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    return validate_model_bundle(joblib.load(model_path))


def estimate_curve_summary(
    survival_curve: np.ndarray,
    time_grid: np.ndarray,
    *,
    horizons_years: tuple[int, ...] = CALIBRATION_HORIZONS_YEARS,
) -> tuple[float | None, tuple[float, ...]]:
    """Return the median crossing time and resolution probabilities by horizon."""
    curve = np.asarray(survival_curve, dtype=np.float64)
    grid = np.asarray(time_grid, dtype=np.float64)
    if curve.ndim != 1 or grid.ndim != 1 or curve.size != grid.size:
        raise ValueError("Survival curve and time grid must be equal-length vectors.")
    if curve.size == 0 or (grid <= 0).any() or (np.diff(grid) <= 0).any():
        raise ValueError("Time grid must be positive and strictly increasing.")
    crossing = np.flatnonzero(curve <= 0.5)
    median_days = float(grid[crossing[0]]) if crossing.size else None
    resolution_probabilities = tuple(
        float(1.0 - np.interp(year * DAYS_PER_YEAR, grid, curve))
        for year in horizons_years
    )
    return median_days, resolution_probabilities


def explain_case_profile(
    explanation_bundle: Mapping[str, Any],
    profile: pl.DataFrame,
    *,
    top_n: int = APP_EXPLANATION_TOP_N,
) -> pd.DataFrame:
    """Compute local SHAP contributions for one case profile."""
    bundle = validate_model_bundle(explanation_bundle)
    model = bundle["model"]
    if not isinstance(model, XGBoostAFTModel):
        raise TypeError("Local explanations require a fitted XGBoostAFTModel.")
    features = bundle["preprocessor"].transform(profile)
    import shap

    explainer = shap.TreeExplainer(model.booster)
    local_shap = explainer.shap_values(features, check_additivity=False)
    return summarize_shap_values(
        local_shap,
        features.columns.tolist(),
        top_n=top_n,
    )


def predict_case_profile(
    profile: pl.DataFrame,
    best_bundle: Mapping[str, Any],
    explanation_bundle: Mapping[str, Any],
    *,
    time_grid: np.ndarray | None = None,
    top_n: int = APP_EXPLANATION_TOP_N,
) -> CasePrediction:
    """Estimate survival probabilities and local SHAP values for one profile."""
    best = validate_model_bundle(best_bundle)
    grid = default_time_grid() if time_grid is None else np.asarray(time_grid)
    features = best["preprocessor"].transform(profile)
    survival = predict_survival_probabilities(
        best["model_type"],
        best["model"],
        features,
        grid,
    )[0]
    median_days, resolution = estimate_curve_summary(survival, grid)
    shap_summary = explain_case_profile(explanation_bundle, profile, top_n=top_n)
    return CasePrediction(
        time_grid=grid,
        survival_probabilities=survival,
        median_days=median_days,
        resolution_probabilities=resolution,
        shap_summary=shap_summary,
    )
