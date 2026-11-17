"""Cox hazard ratios and plain-language XGBoost AFT explanations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from justiceclock.config import (
    ACT_SECTION_CATEGORY,
    CASE_NATURE,
    CASE_TYPE,
    CATEGORICAL_FEATURES,
    COURT_TYPE,
    COURT_WORKLOAD_AT_FILING,
    DISTRICT,
    FILING_MONTH,
    FILING_YEAR,
    PETITIONER_FEMALE,
    RESPONDENT_FEMALE,
    RANDOM_SEED,
)
from justiceclock.model import XGBoostAFTModel

FEATURE_LABELS = {
    CASE_NATURE: "case nature",
    CASE_TYPE: "case type",
    ACT_SECTION_CATEGORY: "act/section category",
    COURT_TYPE: "court type",
    DISTRICT: "district",
    FILING_YEAR: "filing year",
    FILING_MONTH: "filing month",
    COURT_WORKLOAD_AT_FILING: "court workload at filing",
    PETITIONER_FEMALE: "female-petitioner indicator",
    RESPONDENT_FEMALE: "female-respondent indicator",
}


def _shap_array(values: object) -> np.ndarray:
    """Accept a SHAP Explanation or array and validate its regression shape."""
    raw_values = getattr(values, "values", values)
    array = np.asarray(raw_values, dtype=np.float64)
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("SHAP values must be a finite 2D (cases, features) array.")
    return array


def _feature_sentence(feature_name: str, mean_shap: float) -> str:
    """Explain a feature's average direction on the AFT log-time scale."""
    direction = (
        "longer"
        if mean_shap > 0
        else "shorter"
        if mean_shap < 0
        else "not consistently longer or shorter"
    )
    feature = feature_name.removeprefix("numeric__").removeprefix("categorical__")
    for categorical in CATEGORICAL_FEATURES:
        prefix = f"{categorical}_"
        if feature.startswith(prefix):
            category = feature[len(prefix) :].replace("_", " ")
            if categorical == CASE_NATURE:
                subject = f"{category} cases"
            elif categorical == CASE_TYPE:
                subject = f"Cases of type {category}"
            elif categorical == ACT_SECTION_CATEGORY:
                subject = f"Cases in the {category} act/section category"
            elif categorical == COURT_TYPE:
                subject = f"Cases in {category} courts"
            elif categorical == DISTRICT:
                subject = f"Cases filed in {category} district"
            else:
                label = FEATURE_LABELS.get(
                    categorical,
                    categorical.replace("_", " "),
                )
                subject = f"Cases in the {category} {label} group"
            if mean_shap == 0:
                return (
                    f"{subject} have no consistent direction "
                    "in this SHAP summary."
                )
            return (
                f"{subject} are associated with a shift toward {direction} "
                "model-estimated times relative to the reference group."
            )

    label = FEATURE_LABELS.get(feature, feature.replace("_", " "))
    if mean_shap == 0:
        return f"{label.title()} has no consistent direction in this SHAP summary."
    if feature in (PETITIONER_FEMALE, RESPONDENT_FEMALE):
        subject = (
            "A female petitioner"
            if feature == PETITIONER_FEMALE
            else "A female respondent"
        )
        return (
            f"{subject} (indicator = 1) is associated with a shift toward "
            f"{direction} model-estimated times in this model."
        )
    return (
        f"Higher {label} values are associated with a shift toward "
        f"{direction} model-estimated times in this model."
    )


def summarize_shap_values(
    shap_values: object,
    feature_names: Sequence[str],
    *,
    top_n: int = 10,
) -> pd.DataFrame:
    """Summarize global SHAP importance and direction for an AFT tree model."""
    values = _shap_array(shap_values)
    names = tuple(feature_names)
    if values.shape[1] != len(names):
        raise ValueError("Feature-name count must match the SHAP matrix width.")
    if top_n < 1:
        raise ValueError("top_n must be positive.")
    mean_shap = values.mean(axis=0)
    mean_abs_shap = np.abs(values).mean(axis=0)
    order = np.argsort(mean_abs_shap)[::-1][:top_n]
    rows = [
        {
            "feature": names[index],
            "mean_abs_shap": float(mean_abs_shap[index]),
            "mean_shap": float(mean_shap[index]),
            "plain_english": _feature_sentence(names[index], float(mean_shap[index])),
        }
        for index in order
    ]
    return pd.DataFrame(rows)


def shap_to_plain_english(
    shap_values: object,
    feature_names: Sequence[str],
    *,
    top_n: int = 5,
) -> list[str]:
    """Convert the highest-impact global SHAP features into readable sentences."""
    summary = summarize_shap_values(shap_values, feature_names, top_n=top_n)
    return summary["plain_english"].tolist()


def explain_xgboost_aft(
    model: XGBoostAFTModel,
    training_features: pd.DataFrame,
    *,
    max_samples: int = 500,
    top_n: int = 10,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Compute global TreeSHAP summaries on a reproducible training-row sample."""
    if max_samples < 1:
        raise ValueError("max_samples must be positive.")
    if training_features.empty:
        raise ValueError("Cannot calculate SHAP values for an empty training set.")
    sample = (
        training_features
        if len(training_features) <= max_samples
        else training_features.sample(n=max_samples, random_state=random_state)
    )
    import shap

    explainer = shap.TreeExplainer(model.booster)
    values = explainer.shap_values(sample, check_additivity=False)
    return summarize_shap_values(
        values,
        training_features.columns.tolist(),
        top_n=top_n,
    )
