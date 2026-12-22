"""Time-aware survival-model preparation, fitting, and prediction helpers."""

from __future__ import annotations

import logging
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import TypeAlias

import joblib
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy.special import expit, ndtr
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored

from justiceclock.config import (
    CATEGORICAL_FEATURES,
    DURATION_DAYS,
    EVENT,
    FILING_YEAR,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_SEED,
)
from justiceclock.evaluate import make_survival_target
from justiceclock.features import fit_one_hot_encoder, one_hot_encode

LOGGER = logging.getLogger(__name__)
MODEL_DURATION_FLOOR_DAYS = 1.0
COX_PENALIZER_GRID = (0.01, 0.1, 1.0)
XGBOOST_AFT_SCALE = 1.0
XGBOOST_AFT_DISTRIBUTION = "normal"
XGBOOST_AFT_ROUNDS = 120


@dataclass(frozen=True)
class TimeSplit:
    """Chronological train/test partition, including the first held-out year."""

    train: pl.DataFrame
    test: pl.DataFrame
    test_start_year: int
    train_years: tuple[int, ...]
    test_years: tuple[int, ...]


@dataclass
class SurvivalPreprocessor:
    """Train-fitted numeric scaling and one-hot encoding for survival models."""

    categorical_encoder: OneHotEncoder
    numeric_imputer: SimpleImputer
    numeric_scaler: StandardScaler
    feature_names: tuple[str, ...]

    @classmethod
    def fit(cls, training_cases: pl.DataFrame) -> SurvivalPreprocessor:
        """Fit all preprocessing steps using training rows only."""
        _validate_model_features(training_cases)
        encoder = fit_one_hot_encoder(training_cases, CATEGORICAL_FEATURES)
        numeric = _numeric_feature_matrix(training_cases)
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        imputed = imputer.fit_transform(numeric)
        scaler = StandardScaler()
        scaler.fit(imputed)
        names = tuple(NUMERIC_FEATURES) + tuple(
            encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
        )
        return cls(encoder, imputer, scaler, names)

    def transform(self, cases: pl.DataFrame) -> pd.DataFrame:
        """Transform cases with the already-fitted training preprocessor."""
        _validate_model_features(cases)
        numeric = self.numeric_scaler.transform(
            self.numeric_imputer.transform(_numeric_feature_matrix(cases))
        )
        categorical = (
            one_hot_encode(
                cases,
                self.categorical_encoder,
                CATEGORICAL_FEATURES,
            )
            .to_numpy()
            .astype(np.float64, copy=False)
        )
        matrix = np.column_stack((numeric, categorical))
        return pd.DataFrame(matrix, columns=self.feature_names)


@dataclass
class XGBoostAFTModel:
    """XGBoost accelerated-failure-time model and survival distribution settings."""

    booster: xgb.Booster
    scale: float = XGBOOST_AFT_SCALE
    distribution: str = XGBOOST_AFT_DISTRIBUTION

    def predict_log_time(self, features: pd.DataFrame) -> np.ndarray:
        """Return the AFT location parameter (predicted log-time)."""
        matrix = xgb.DMatrix(features, feature_names=list(features.columns))
        return self.booster.predict(matrix, output_margin=True).astype(np.float64)

    def predict_survival(
        self,
        features: pd.DataFrame,
        times_days: np.ndarray,
    ) -> np.ndarray:
        """Evaluate the fitted AFT survival distribution at requested times."""
        log_time = self.predict_log_time(features)[:, None]
        times = np.asarray(times_days, dtype=np.float64)[None, :]
        standardized = (np.log(times) - log_time) / self.scale
        if self.distribution == "normal":
            return 1.0 - ndtr(standardized)
        if self.distribution == "logistic":
            return expit(-standardized)
        if self.distribution == "weibull":
            return np.exp(-np.exp(standardized))
        raise ValueError(f"Unsupported XGBoost AFT distribution: {self.distribution}")


FittedSurvivalModel: TypeAlias = (
    KaplanMeierFitter | CoxPHFitter | RandomSurvivalForest | XGBoostAFTModel
)


def _validate_model_features(cases: pl.DataFrame) -> None:
    if cases.height == 0:
        raise ValueError("Cannot prepare model features from zero cases.")
    missing = sorted(set(MODEL_FEATURES) - set(cases.columns))
    if missing:
        raise ValueError(
            "Model input is missing engineered feature columns: "
            f"{', '.join(missing)}"
        )


def _numeric_feature_matrix(cases: pl.DataFrame) -> np.ndarray:
    """Extract numeric inputs while preserving missing values for imputation."""
    return (
        cases.select(
            [
                pl.col(column).cast(pl.Float64, strict=False).alias(column)
                for column in NUMERIC_FEATURES
            ]
        )
        .to_numpy()
        .astype(np.float64, copy=False)
    )


def time_based_split(
    cases: pl.DataFrame | pl.LazyFrame,
    test_start_year: int | None = None,
) -> TimeSplit:
    """Hold out later filing years; never shuffle cases across time."""
    frame = cases.collect() if isinstance(cases, pl.LazyFrame) else cases
    if FILING_YEAR not in frame.columns:
        raise ValueError(f"Time split requires the {FILING_YEAR!r} column.")
    if frame.get_column(FILING_YEAR).null_count():
        raise ValueError("Filing years must not be missing for a chronological split.")
    years = frame.get_column(FILING_YEAR).drop_nulls().unique().sort().to_list()
    if len(years) < 2:
        raise ValueError(
            "A time-based split requires at least two distinct filing years."
        )
    cutoff = int(test_start_year if test_start_year is not None else years[-1])
    train_years = tuple(int(year) for year in years if int(year) < cutoff)
    test_years = tuple(int(year) for year in years if int(year) >= cutoff)
    if not train_years or not test_years:
        raise ValueError(
            f"Split year {cutoff} must leave at least one earlier train year "
            "and one test year."
        )
    train = frame.filter(pl.col(FILING_YEAR) < cutoff)
    test = frame.filter(pl.col(FILING_YEAR) >= cutoff)
    if train.height == 0 or test.height == 0:
        raise ValueError("Time-based split produced an empty train or test cohort.")
    if train.get_column(FILING_YEAR).max() >= test.get_column(FILING_YEAR).min():
        raise RuntimeError(
            "Time split invariant failed: training is not strictly earlier."
        )
    return TimeSplit(train, test, cutoff, train_years, test_years)


def extract_survival_targets(cases: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Read outcomes and floor zero-day cases to one day for model compatibility.

    The cleaned ``duration_days`` column is not changed. The one-day floor is
    applied only to model arrays because log-time AFT models and scikit-survival
    require strictly positive durations.
    """
    if DURATION_DAYS not in cases.columns or EVENT not in cases.columns:
        raise ValueError("Cases must include cleaned duration_days and event columns.")
    durations = cases.get_column(DURATION_DAYS).cast(pl.Float64).to_numpy()
    events_raw = cases.get_column(EVENT).to_numpy()
    if not np.isfinite(durations).all() or (durations < 0).any():
        raise ValueError("Cleaned durations must be finite and nonnegative.")
    if not np.isin(events_raw, [0, 1]).all():
        raise ValueError(
            "Event indicators must contain only 0 (censored) or 1 (decided)."
        )
    zero_count = int((durations == 0).sum())
    if zero_count:
        LOGGER.warning(
            "Floored %d zero-day durations to one day in model arrays; "
            "cleaned source durations remain unchanged.",
            zero_count,
        )
        durations = np.maximum(durations, MODEL_DURATION_FLOOR_DAYS)
    return durations, events_raw.astype(bool)


def aft_label_bounds(
    durations: np.ndarray,
    events: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode exact and right-censored labels for XGBoost's AFT objective."""
    duration_values = np.asarray(durations, dtype=np.float32)
    event_values = np.asarray(events, dtype=bool)
    if duration_values.ndim != 1 or duration_values.size != event_values.size:
        raise ValueError("AFT durations and events must be equal-length vectors.")
    if not np.isin(events, [0, 1, False, True]).all():
        raise ValueError("AFT event indicators must contain only 0 or 1.")
    if duration_values.size == 0 or not np.isfinite(duration_values).all():
        raise ValueError("AFT requires non-empty finite duration values.")
    if (duration_values <= 0).any():
        raise ValueError("AFT durations must be greater than zero.")
    lower = duration_values.copy()
    upper = np.where(event_values, duration_values, np.inf).astype(np.float32)
    return lower, upper


def fit_kaplan_meier_baseline(
    durations: np.ndarray,
    events: np.ndarray,
) -> KaplanMeierFitter:
    """Fit the non-covariate Kaplan-Meier survival baseline."""
    return KaplanMeierFitter().fit(
        durations,
        event_observed=events,
        label="Kaplan-Meier baseline",
    )


def tune_cox_penalizer(
    training_features: pd.DataFrame,
    training_durations: np.ndarray,
    training_events: np.ndarray,
    validation_features: pd.DataFrame,
    validation_durations: np.ndarray,
    validation_events: np.ndarray,
    penalizers: tuple[float, ...] = COX_PENALIZER_GRID,
) -> tuple[float, list[dict[str, float]]]:
    """Choose Cox regularization on the later inner-validation year."""
    if not penalizers or any(value <= 0 for value in penalizers):
        raise ValueError("Cox penalizers must be a non-empty tuple of positive values.")
    validation_rows: list[dict[str, float]] = []
    for penalizer in penalizers:
        model = fit_cox_ph(
            training_features,
            training_durations,
            training_events,
            penalizer=penalizer,
        )
        model_features = validation_features.loc[:, model.params_.index]
        risk = model.predict_partial_hazard(model_features).to_numpy().ravel()
        c_index = float(
            concordance_index_censored(
                np.asarray(validation_events, dtype=bool),
                np.asarray(validation_durations, dtype=np.float64),
                risk,
            )[0]
        )
        validation_rows.append(
            {"penalizer": float(penalizer), "validation_harrell_c_index": c_index}
        )
    best = max(
        validation_rows,
        key=lambda row: (row["validation_harrell_c_index"], -row["penalizer"]),
    )
    return best["penalizer"], validation_rows


def fit_cox_ph(
    features: pd.DataFrame,
    durations: np.ndarray,
    events: np.ndarray,
    *,
    penalizer: float,
) -> CoxPHFitter:
    """Fit Cox proportional hazards; a positive penalizer stabilizes estimates."""
    if penalizer <= 0:
        raise ValueError("Cox penalizer must be greater than zero.")
    varying_columns = features.columns[features.nunique(dropna=False) > 1]
    if len(varying_columns) == 0:
        raise ValueError("Cox PH requires at least one non-constant model feature.")
    dropped_columns = sorted(set(features.columns) - set(varying_columns))
    if dropped_columns:
        LOGGER.info(
            "Excluded %d constant Cox covariates: %s",
            len(dropped_columns),
            ", ".join(dropped_columns),
        )
    training = features.loc[:, varying_columns].copy()
    training[DURATION_DAYS] = durations
    training[EVENT] = np.asarray(events, dtype=np.int8)
    model = CoxPHFitter(penalizer=penalizer)
    model.fit(training, duration_col=DURATION_DAYS, event_col=EVENT)
    return model


def check_cox_ph_assumptions(
    model: CoxPHFitter,
    features: pd.DataFrame,
    durations: np.ndarray,
    events: np.ndarray,
    *,
    p_value_threshold: float = 0.05,
) -> str:
    """Run lifelines' Schoenfeld-residual PH checks and return its full report."""
    model_features = features.loc[:, model.params_.index]
    training = model_features.copy()
    training[DURATION_DAYS] = durations
    training[EVENT] = np.asarray(events, dtype=np.int8)
    report = StringIO()
    with redirect_stdout(report):
        model.check_assumptions(
            training,
            p_value_threshold=p_value_threshold,
            show_plots=False,
        )
    return report.getvalue()


def fit_random_survival_forest(
    features: pd.DataFrame,
    durations: np.ndarray,
    events: np.ndarray,
    *,
    n_estimators: int = 100,
    random_state: int = RANDOM_SEED,
) -> RandomSurvivalForest:
    """Fit a random survival forest to right-censored outcomes."""
    if n_estimators < 1:
        raise ValueError("n_estimators must be positive.")
    model = RandomSurvivalForest(
        n_estimators=n_estimators,
        min_samples_leaf=15,
        max_features="sqrt",
        n_jobs=-1,
        random_state=random_state,
    )
    model.fit(features.to_numpy(), make_survival_target(durations, events))
    return model


def fit_xgboost_aft(
    features: pd.DataFrame,
    durations: np.ndarray,
    events: np.ndarray,
    *,
    num_boost_round: int = XGBOOST_AFT_ROUNDS,
    random_state: int = RANDOM_SEED,
) -> XGBoostAFTModel:
    """Fit XGBoost AFT using interval bounds for censored observations."""
    if num_boost_round < 1:
        raise ValueError("num_boost_round must be positive.")
    lower, upper = aft_label_bounds(durations, events)
    training = xgb.DMatrix(features, feature_names=list(features.columns))
    training.set_float_info("label_lower_bound", lower)
    training.set_float_info("label_upper_bound", upper)
    booster = xgb.train(
        {
            "objective": "survival:aft",
            "eval_metric": "aft-nloglik",
            "aft_loss_distribution": XGBOOST_AFT_DISTRIBUTION,
            "aft_loss_distribution_scale": XGBOOST_AFT_SCALE,
            "tree_method": "hist",
            "max_depth": 4,
            "eta": 0.05,
            "subsample": 0.8,
            "colsample_bynode": 0.8,
            "lambda": 1.0,
            "seed": random_state,
            "nthread": -1,
        },
        training,
        num_boost_round=num_boost_round,
    )
    return XGBoostAFTModel(booster)


def predict_risk_scores(
    model_type: str,
    model: FittedSurvivalModel,
    features: pd.DataFrame,
) -> np.ndarray:
    """Return scores oriented so larger values mean greater event hazard."""
    if model_type == "kaplan_meier":
        return np.zeros(len(features), dtype=np.float64)
    if model_type == "cox_ph":
        if not isinstance(model, CoxPHFitter):
            raise TypeError("cox_ph prediction requires a CoxPHFitter.")
        return (
            model.predict_partial_hazard(features.loc[:, model.params_.index])
            .to_numpy()
            .ravel()
        )
    if model_type == "random_survival_forest":
        if not isinstance(model, RandomSurvivalForest):
            raise TypeError(
                "random_survival_forest prediction requires its fitted estimator."
            )
        return model.predict(features.to_numpy())
    if model_type == "xgboost_aft":
        if not isinstance(model, XGBoostAFTModel):
            raise TypeError("xgboost_aft prediction requires an XGBoostAFTModel.")
        return -model.predict_log_time(features)
    raise ValueError(f"Unknown survival model type: {model_type}")


def predict_survival_probabilities(
    model_type: str,
    model: FittedSurvivalModel,
    features: pd.DataFrame,
    times_days: np.ndarray,
) -> np.ndarray:
    """Return rows of predicted probability of remaining unresolved over time."""
    times = np.asarray(times_days, dtype=np.float64)
    if (times <= 0).any() or not np.isfinite(times).all():
        raise ValueError("Survival prediction times must be finite and positive.")
    if model_type == "kaplan_meier":
        if not isinstance(model, KaplanMeierFitter):
            raise TypeError("kaplan_meier prediction requires a KaplanMeierFitter.")
        curve = model.predict(times).to_numpy(dtype=np.float64)
        return np.tile(curve, (len(features), 1))
    if model_type == "cox_ph":
        if not isinstance(model, CoxPHFitter):
            raise TypeError("cox_ph prediction requires a CoxPHFitter.")
        return (
            model.predict_survival_function(
                features.loc[:, model.params_.index],
                times=times,
            )
            .to_numpy()
            .T
        )
    if model_type == "random_survival_forest":
        if not isinstance(model, RandomSurvivalForest):
            raise TypeError(
                "random_survival_forest prediction requires its fitted estimator."
            )
        functions = model.predict_survival_function(features.to_numpy())
        return np.vstack([function(times) for function in functions])
    if model_type == "xgboost_aft":
        if not isinstance(model, XGBoostAFTModel):
            raise TypeError("xgboost_aft prediction requires an XGBoostAFTModel.")
        return model.predict_survival(features, times)
    raise ValueError(f"Unknown survival model type: {model_type}")


def cox_hazard_ratio_table(model: CoxPHFitter) -> pd.DataFrame:
    """Return Cox hazard ratios and exponentiated 95% confidence intervals."""
    summary = model.summary.reset_index()
    covariate_column = "covariate" if "covariate" in summary.columns else "index"
    return summary[
        [
            covariate_column,
            "coef",
            "exp(coef)",
            "exp(coef) lower 95%",
            "exp(coef) upper 95%",
            "p",
        ]
    ].rename(
        columns={
            covariate_column: "feature",
            "exp(coef)": "hazard_ratio",
            "exp(coef) lower 95%": "hazard_ratio_ci_lower_95",
            "exp(coef) upper 95%": "hazard_ratio_ci_upper_95",
            "p": "p_value",
        }
    )


def save_model_bundle(
    model_type: str,
    model: FittedSurvivalModel,
    preprocessor: SurvivalPreprocessor,
    output_path: str | Path,
) -> Path:
    """Persist the estimator together with its training-fitted preprocessor."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_type": model_type,
            "model": model,
            "preprocessor": preprocessor,
            "feature_names": preprocessor.feature_names,
        },
        output,
    )
    return output
