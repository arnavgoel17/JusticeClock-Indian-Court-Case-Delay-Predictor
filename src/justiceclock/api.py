"""High-level programmatic API for JusticeClock data access and inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from justiceclock.config import (
    APP_DATA_DIR,
    APP_SUMMARY_PATH,
    BEST_MODEL_PATH,
    DISTRICT_SURVIVAL_PATH,
    OVERALL_SURVIVAL_PATH,
    WORKLOAD_PROFILES_PATH,
    XGBOOST_EXPLANATION_MODEL_PATH,
)
from justiceclock.inference import (
    CasePrediction,
    load_model_bundle,
    predict_case_profile,
)
from justiceclock.utils import read_json


@dataclass(frozen=True)
class AppData:
    """Precomputed tables exported for the Streamlit application."""

    summary: dict[str, Any]
    district_survival: pd.DataFrame
    overall_survival: pd.DataFrame
    workload_profiles: pd.DataFrame

    def as_tuple(
        self,
    ) -> tuple[
        dict[str, Any],
        pd.DataFrame,
        pd.DataFrame,
        pd.DataFrame,
    ]:
        """Return fields in the order used by Streamlit page helpers."""
        return (
            self.summary,
            self.district_survival,
            self.overall_survival,
            self.workload_profiles,
        )


def load_app_data(app_data_dir: Path = APP_DATA_DIR) -> AppData:
    """Load precomputed app tables and raise an actionable error when missing."""
    required_paths = (
        app_data_dir / APP_SUMMARY_PATH.name,
        app_data_dir / DISTRICT_SURVIVAL_PATH.name,
        app_data_dir / OVERALL_SURVIVAL_PATH.name,
        app_data_dir / WORKLOAD_PROFILES_PATH.name,
    )
    missing = [path for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Streamlit app data is missing: "
            + ", ".join(str(path) for path in missing)
            + ". Run `PYTHONPATH=src python scripts/export_app_data.py --sample`."
        )
    return AppData(
        summary=read_json(required_paths[0]),
        district_survival=pd.DataFrame(
            pl.read_parquet(required_paths[1]).to_dict(as_series=False)
        ),
        overall_survival=pd.DataFrame(
            pl.read_parquet(required_paths[2]).to_dict(as_series=False)
        ),
        workload_profiles=pd.DataFrame(
            pl.read_parquet(required_paths[3]).to_dict(as_series=False)
        ),
    )


def predict_profile(
    profile: pl.DataFrame,
    *,
    best_model_path: Path = BEST_MODEL_PATH,
    explanation_model_path: Path = XGBOOST_EXPLANATION_MODEL_PATH,
    time_grid: np.ndarray | None = None,
    top_n: int | None = None,
) -> CasePrediction:
    """Load trained bundles from disk and estimate one case profile."""
    best_bundle = load_model_bundle(best_model_path)
    explanation_bundle = load_model_bundle(explanation_model_path)
    kwargs: dict[str, Any] = {"time_grid": time_grid}
    if top_n is not None:
        kwargs["top_n"] = top_n
    return predict_case_profile(
        profile,
        best_bundle,
        explanation_bundle,
        **kwargs,
    )
