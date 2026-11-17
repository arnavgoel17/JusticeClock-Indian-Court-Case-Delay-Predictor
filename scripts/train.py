"""Fit, compare, evaluate, explain, and save JusticeClock survival models."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sksurv.metrics import concordance_index_censored

from justiceclock.config import (
    BEST_MODEL_PATH,
    CALIBRATION_HORIZONS_YEARS,
    COX_ASSUMPTIONS_PATH,
    COX_HAZARD_RATIOS_PATH,
    DURATION_DAYS,
    METRICS_PATH,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    SHAP_EXPLANATIONS_PATH,
    SHAP_IMPORTANCE_PATH,
    STATE_CODE,
    XGBOOST_EXPLANATION_MODEL_PATH,
)
from justiceclock.evaluate import (
    evaluate_survival_predictions,
    make_metric_time_grid,
)
from justiceclock.explain import explain_xgboost_aft
from justiceclock.features import engineer_features
from justiceclock.model import (
    CoxPHFitter,
    FittedSurvivalModel,
    SurvivalPreprocessor,
    XGBoostAFTModel,
    check_cox_ph_assumptions,
    cox_hazard_ratio_table,
    extract_survival_targets,
    fit_cox_ph,
    fit_kaplan_meier_baseline,
    fit_random_survival_forest,
    fit_xgboost_aft,
    predict_risk_scores,
    predict_survival_probabilities,
    save_model_bundle,
    time_based_split,
    tune_cox_penalizer,
)

LOGGER = logging.getLogger(__name__)
MODEL_ORDER = ("kaplan_meier", "cox_ph", "random_survival_forest", "xgboost_aft")
MODEL_LABELS = {
    "kaplan_meier": "Kaplan-Meier",
    "cox_ph": "Cox PH",
    "random_survival_forest": "Random Survival Forest",
    "xgboost_aft": "XGBoost AFT",
}
SYNTHETIC_DEFAULT_DATA = (
    PROCESSED_DATA_DIR / "synthetic_rajasthan_cases_2010_2012.parquet"
)
REAL_DEFAULT_DATA = PROCESSED_DATA_DIR / "rajasthan_cases_2010_2012.parquet"


def _is_synthetic(cases: pl.DataFrame) -> bool:
    if STATE_CODE not in cases.columns:
        return False
    return bool(
        cases.select(
            pl.col(STATE_CODE)
            .cast(pl.String)
            .str.starts_with("SYNTHETIC_")
            .any()
        ).item()
    )


def _harrell_c_index(
    durations: np.ndarray,
    events: np.ndarray,
    risk: np.ndarray,
) -> float:
    """Score validation predictions with higher values meaning higher hazard."""
    return float(concordance_index_censored(events, durations, risk)[0])


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, allow_nan=False)
        file.write("\n")


def _fit_validation_candidates(
    training_cases: pl.DataFrame,
    validation_cases: pl.DataFrame,
) -> tuple[dict[str, float], float, list[dict[str, float]]]:
    """Fit candidates on early inner years and select the Cox penalty."""
    preprocessor = SurvivalPreprocessor.fit(training_cases)
    train_features = preprocessor.transform(training_cases)
    validation_features = preprocessor.transform(validation_cases)
    train_durations, train_events = extract_survival_targets(training_cases)
    validation_durations, validation_events = extract_survival_targets(
        validation_cases
    )

    scores: dict[str, float] = {}
    baseline = fit_kaplan_meier_baseline(train_durations, train_events)
    scores["kaplan_meier"] = _harrell_c_index(
        validation_durations,
        validation_events,
        predict_risk_scores("kaplan_meier", baseline, validation_features),
    )

    best_penalizer, cox_search = tune_cox_penalizer(
        train_features,
        train_durations,
        train_events,
        validation_features,
        validation_durations,
        validation_events,
    )
    scores["cox_ph"] = max(
        row["validation_harrell_c_index"] for row in cox_search
    )

    forest = fit_random_survival_forest(
        train_features,
        train_durations,
        train_events,
        random_state=RANDOM_SEED,
    )
    scores["random_survival_forest"] = _harrell_c_index(
        validation_durations,
        validation_events,
        predict_risk_scores("random_survival_forest", forest, validation_features),
    )

    aft = fit_xgboost_aft(
        train_features,
        train_durations,
        train_events,
        random_state=RANDOM_SEED,
    )
    scores["xgboost_aft"] = _harrell_c_index(
        validation_durations,
        validation_events,
        predict_risk_scores("xgboost_aft", aft, validation_features),
    )
    return scores, best_penalizer, cox_search


def train_and_evaluate(
    cases: pl.DataFrame,
    *,
    test_start_year: int | None = None,
    model_output_path: Path = BEST_MODEL_PATH,
    metrics_output_path: Path = METRICS_PATH,
) -> pd.DataFrame:
    """Run nested chronological validation, final test evaluation, and exports."""
    cases = engineer_features(cases).collect()
    outer_split = time_based_split(cases, test_start_year=test_start_year)
    inner_split = time_based_split(outer_split.train)
    validation_scores, cox_penalizer, cox_search = _fit_validation_candidates(
        inner_split.train,
        inner_split.test,
    )
    best_model_type = max(
        MODEL_ORDER,
        key=lambda model_type: validation_scores[model_type],
    )

    preprocessor = SurvivalPreprocessor.fit(outer_split.train)
    train_features = preprocessor.transform(outer_split.train)
    test_features = preprocessor.transform(outer_split.test)
    train_durations, train_events = extract_survival_targets(outer_split.train)
    test_durations, test_events = extract_survival_targets(outer_split.test)

    fitted_models: dict[str, FittedSurvivalModel] = {
        "kaplan_meier": fit_kaplan_meier_baseline(train_durations, train_events),
        "cox_ph": fit_cox_ph(
            train_features,
            train_durations,
            train_events,
            penalizer=cox_penalizer,
        ),
        "random_survival_forest": fit_random_survival_forest(
            train_features,
            train_durations,
            train_events,
            random_state=RANDOM_SEED,
        ),
        "xgboost_aft": fit_xgboost_aft(
            train_features,
            train_durations,
            train_events,
            random_state=RANDOM_SEED,
        ),
    }

    cox_model = fitted_models["cox_ph"]
    aft_model = fitted_models["xgboost_aft"]
    if not isinstance(cox_model, CoxPHFitter):
        raise TypeError("The fitted cox_ph candidate has an unexpected estimator type.")
    if not isinstance(aft_model, XGBoostAFTModel):
        raise TypeError("The fitted xgboost_aft candidate has an unexpected estimator type.")
    cox_report = check_cox_ph_assumptions(
        cox_model,
        train_features,
        train_durations,
        train_events,
    )
    COX_ASSUMPTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    COX_ASSUMPTIONS_PATH.write_text(cox_report, encoding="utf-8")
    hazard_ratios = cox_hazard_ratio_table(cox_model)
    COX_HAZARD_RATIOS_PATH.parent.mkdir(parents=True, exist_ok=True)
    hazard_ratios.to_csv(COX_HAZARD_RATIOS_PATH, index=False)

    shap_summary = explain_xgboost_aft(
        aft_model,
        train_features,
        max_samples=500,
    )
    SHAP_IMPORTANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    shap_summary.to_csv(SHAP_IMPORTANCE_PATH, index=False)
    SHAP_EXPLANATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SHAP_EXPLANATIONS_PATH.write_text(
        json.dumps(shap_summary["plain_english"].tolist(), indent=2) + "\n",
        encoding="utf-8",
    )

    metric_times = make_metric_time_grid(train_durations, test_durations)
    horizons_days = np.asarray(CALIBRATION_HORIZONS_YEARS, dtype=np.float64) * 365.25
    comparison_rows: list[dict[str, float | str]] = []
    model_metrics: dict[str, object] = {}
    for model_type in MODEL_ORDER:
        model = fitted_models[model_type]
        risk = predict_risk_scores(model_type, model, test_features)
        test_survival = predict_survival_probabilities(
            model_type,
            model,
            test_features,
            metric_times,
        )
        calibration_survival = predict_survival_probabilities(
            model_type,
            model,
            test_features,
            horizons_days,
        )
        metrics = evaluate_survival_predictions(
            train_durations,
            train_events,
            test_durations,
            test_events,
            risk,
            test_survival,
            metric_times,
            horizons_years=CALIBRATION_HORIZONS_YEARS,
            calibration_survival_probabilities=calibration_survival,
        )
        model_metrics[model_type] = metrics
        comparison_rows.append(
            {
                "model": MODEL_LABELS[model_type],
                "validation_c_index": validation_scores[model_type],
                "test_harrell_c": metrics["harrell_c_index"],
                "test_uno_c": metrics["uno_c_index"],
                "test_ibs": metrics["integrated_brier_score"],
                "calibration_gap": metrics["calibration_mean_absolute_gap"],
            }
        )

    save_model_bundle(
        best_model_type,
        fitted_models[best_model_type],
        preprocessor,
        model_output_path,
    )
    save_model_bundle(
        "xgboost_aft",
        aft_model,
        preprocessor,
        XGBOOST_EXPLANATION_MODEL_PATH,
    )
    synthetic = _is_synthetic(cases)
    report: dict[str, object] = {
        "synthetic_demo_data": synthetic,
        "data_rows": cases.height,
        "zero_day_durations_floored_to_one_day_for_modeling": int(
            cases.filter(pl.col(DURATION_DAYS) == 0).height
        ),
        "time_split": {
            "train_years": list(outer_split.train_years),
            "test_years": list(outer_split.test_years),
            "test_start_year": outer_split.test_start_year,
            "train_rows": outer_split.train.height,
            "test_rows": outer_split.test.height,
            "inner_validation_years": list(inner_split.test_years),
        },
        "best_model": best_model_type,
        "selection_metric": "inner-validation Harrell C-index",
        "validation_harrell_c_index": validation_scores,
        "cox_penalizer_search": cox_search,
        "cox_selected_penalizer": cox_penalizer,
        "cox_ph_assumption_report": str(COX_ASSUMPTIONS_PATH),
        "cox_hazard_ratios": str(COX_HAZARD_RATIOS_PATH),
        "shap_importance": str(SHAP_IMPORTANCE_PATH),
        "shap_explanations": str(SHAP_EXPLANATIONS_PATH),
        "model_artifact": str(model_output_path),
        "xgboost_explanation_model_artifact": str(XGBOOST_EXPLANATION_MODEL_PATH),
        "models": model_metrics,
        "metric_definitions": {
            "harrell_c_index": "Concordance on the chronological held-out test set.",
            "uno_c_index": "Inverse-probability-of-censoring weighted concordance.",
            "integrated_brier_score": "Integrated prediction error over common follow-up.",
            "calibration": (
                "Kaplan-Meier observed resolution probability compared with model "
                "predictions, globally and in prediction-ranked bins."
            ),
        },
        "data_notice": (
            "Synthetic demo metrics are for pipeline verification only; do not report "
            "them as empirical JusticeClock results."
            if synthetic
            else "Results describe historical patterns and are not legal advice."
        ),
    }
    _write_json(metrics_output_path, report)
    comparison = pd.DataFrame(comparison_rows)
    print("\nModel comparison on chronological held-out test data")
    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )
    print(f"\nSelected on inner validation: {MODEL_LABELS[best_model_type]}")
    print(f"Metrics: {metrics_output_path}")
    print(f"Saved model: {model_output_path}")
    LOGGER.info(
        "Completed training on %d rows; synthetic_demo_data=%s; best_model=%s",
        cases.height,
        synthetic,
        best_model_type,
    )
    return comparison


def main() -> None:
    """Parse options and run the complete survival-model pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Train on the processed synthetic dataset (never report as real results).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Optional processed Parquet path; overrides the default input.",
    )
    parser.add_argument(
        "--test-start-year",
        type=int,
        help="First held-out filing year; defaults to the latest year in the data.",
    )
    parser.add_argument("--model-output", type=Path, default=BEST_MODEL_PATH)
    parser.add_argument("--metrics-output", type=Path, default=METRICS_PATH)
    args = parser.parse_args()

    data_path = args.input or (
        SYNTHETIC_DEFAULT_DATA if args.sample else REAL_DEFAULT_DATA
    )
    if not data_path.is_file():
        parser.error(
            f"Processed data file not found: {data_path}. Build it first with "
            "'python scripts/build_dataset.py --sample' or the real-data command."
        )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    cases = pl.read_parquet(data_path)
    if args.sample and not _is_synthetic(cases):
        parser.error("--sample requires a Parquet file marked with a synthetic state code.")
    train_and_evaluate(
        cases,
        test_start_year=args.test_start_year,
        model_output_path=args.model_output,
        metrics_output_path=args.metrics_output,
    )


if __name__ == "__main__":
    main()
