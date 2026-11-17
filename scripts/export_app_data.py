"""Export compact, synthetic-aware Parquet and JSON files for Streamlit."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
from lifelines import KaplanMeierFitter

from justiceclock.config import (
    ACT_SECTION_CATEGORY,
    ACTIVE_COURT_COUNT,
    ALL_GROUPS,
    APP_DATA_DIR,
    APP_SUMMARY_PATH,
    CASE_COUNT,
    CASE_ID,
    CASE_NATURE,
    CASE_TYPE,
    COURT_ID,
    COURT_TYPE,
    COURT_WORKLOAD_AT_FILING,
    CURVE_TIME_DAYS,
    DATASET_END_DATE,
    DISTRICT,
    DISTRICT_SURVIVAL_PATH,
    DURATION_DAYS,
    EVENT,
    FILING_DATE,
    FILING_MONTH,
    FILING_YEAR,
    KM_MEDIAN_DAYS,
    OVERALL_SURVIVAL_PATH,
    PENDING_RATE,
    PRIOR_CASE_COUNT,
    PROCESSED_DATA_DIR,
    STATE_CODE,
    SURVIVAL_PROBABILITY,
    WORKLOAD_PROFILES_PATH,
    BEST_MODEL_PATH,
    METRICS_PATH,
    XGBOOST_EXPLANATION_MODEL_PATH,
)
from justiceclock.features import engineer_features

LOGGER = logging.getLogger(__name__)
DEFAULT_SAMPLE_INPUT = (
    PROCESSED_DATA_DIR / "synthetic_rajasthan_cases_2010_2012.parquet"
)
DEFAULT_REAL_INPUT = PROCESSED_DATA_DIR / "rajasthan_cases_2010_2012.parquet"
CURVE_MAX_DAYS = 3652
CURVE_STEP_DAYS = 182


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


def _normalise_categories(cases: pl.DataFrame) -> pl.DataFrame:
    """Make group labels stable for app selectors and output file keys."""
    required = {
        CASE_ID,
        COURT_ID,
        COURT_TYPE,
        DISTRICT,
        CASE_NATURE,
        CASE_TYPE,
        FILING_DATE,
        FILING_YEAR,
        FILING_MONTH,
        DURATION_DAYS,
        EVENT,
    }
    missing = sorted(required - set(cases.columns))
    if missing:
        raise ValueError(
            "App export input is missing canonical features/outcomes: "
            f"{', '.join(missing)}"
        )
    category_columns = [
        column
        for column in (
            DISTRICT,
            COURT_TYPE,
            CASE_NATURE,
            CASE_TYPE,
            ACT_SECTION_CATEGORY,
            COURT_ID,
        )
        if column in cases.columns
    ]
    return cases.with_columns(
        [
            pl.col(column).cast(pl.String).fill_null("Unknown").alias(column)
            for column in category_columns
        ]
    )


def _curve_rows(
    cases: pl.DataFrame,
    grouping_columns: tuple[str, ...],
    fixed_values: dict[str, str],
    output_dimensions: tuple[str, ...],
    time_grid: np.ndarray,
) -> list[dict[str, object]]:
    """Build group-wise KM curves at fixed points for compact app rendering."""
    rows: list[dict[str, object]] = []
    for key, group in cases.group_by(list(grouping_columns), maintain_order=True):
        key_values = key if isinstance(key, tuple) else (key,)
        dimensions = dict(zip(grouping_columns, key_values, strict=True))
        dimensions.update(fixed_values)
        durations = group.get_column(DURATION_DAYS).cast(pl.Float64).to_numpy()
        events = group.get_column(EVENT).cast(pl.Int8).to_numpy().astype(bool)
        kmf = KaplanMeierFitter().fit(durations, event_observed=events)
        survival = kmf.survival_function_at_times(time_grid).to_numpy()
        median = float(kmf.median_survival_time_)
        median_value = median if np.isfinite(median) else None
        case_count = group.height
        pending_rate = float((~events).mean())
        for day, probability in zip(time_grid, survival, strict=True):
            row: dict[str, object] = {
                column: dimensions[column] for column in output_dimensions
            }
            row.update(
                {
                    CURVE_TIME_DAYS: int(day),
                    SURVIVAL_PROBABILITY: float(probability),
                    CASE_COUNT: case_count,
                    PENDING_RATE: pending_rate,
                    KM_MEDIAN_DAYS: median_value,
                }
            )
            rows.append(row)
    return rows


def _district_curve_table(cases: pl.DataFrame, time_grid: np.ndarray) -> pl.DataFrame:
    output_dimensions = (
        DISTRICT,
        FILING_YEAR,
        CASE_NATURE,
        CASE_TYPE,
    )
    specs = (
        ((DISTRICT, FILING_YEAR, CASE_NATURE, CASE_TYPE), {}),
        ((DISTRICT, FILING_YEAR, CASE_NATURE), {CASE_TYPE: ALL_GROUPS}),
        ((DISTRICT, FILING_YEAR, CASE_TYPE), {CASE_NATURE: ALL_GROUPS}),
        (
            (DISTRICT, FILING_YEAR),
            {CASE_NATURE: ALL_GROUPS, CASE_TYPE: ALL_GROUPS},
        ),
    )
    rows: list[dict[str, object]] = []
    for grouping, fixed in specs:
        rows.extend(
            _curve_rows(
                cases,
                grouping,
                fixed,
                output_dimensions,
                time_grid,
            )
        )
    return pl.DataFrame(rows)


def _overall_curve_table(cases: pl.DataFrame, time_grid: np.ndarray) -> pl.DataFrame:
    output_dimensions = (FILING_YEAR, CASE_NATURE, CASE_TYPE)
    specs = (
        ((FILING_YEAR, CASE_NATURE, CASE_TYPE), {}),
        ((FILING_YEAR, CASE_NATURE), {CASE_TYPE: ALL_GROUPS}),
        ((FILING_YEAR, CASE_TYPE), {CASE_NATURE: ALL_GROUPS}),
        ((FILING_YEAR,), {CASE_NATURE: ALL_GROUPS, CASE_TYPE: ALL_GROUPS}),
    )
    rows: list[dict[str, object]] = []
    for grouping, fixed in specs:
        rows.extend(
            _curve_rows(cases, grouping, fixed, output_dimensions, time_grid)
        )
    return pl.DataFrame(rows)


def _workload_profile_table(cases: pl.DataFrame) -> pl.DataFrame:
    """Estimate workload from prior whole months only, never current/future cases."""
    years = sorted(
        int(year)
        for year in cases.get_column(FILING_YEAR).unique().to_list()
    )
    year_months = [
        (year, month)
        for year in range(years[0], years[-1] + 1)
        for month in range(1, 13)
    ]
    rows: list[dict[str, object]] = []
    for (district, court_type), district_courts in cases.group_by(
        [DISTRICT, COURT_TYPE],
        maintain_order=True,
    ):
        monthly_counts: dict[tuple[str, int, int], int] = {}
        for row in (
            district_courts.group_by([COURT_ID, FILING_YEAR, FILING_MONTH])
            .agg(pl.len().alias(CASE_COUNT))
            .iter_rows(named=True)
        ):
            monthly_counts[
                (str(row[COURT_ID]), int(row[FILING_YEAR]), int(row[FILING_MONTH]))
            ] = int(row[CASE_COUNT])

        prior_by_court: dict[str, int] = {}
        for year, month in year_months:
            prior_cases = sum(prior_by_court.values())
            active_courts = len(prior_by_court)
            rows.append(
                {
                    DISTRICT: district,
                    COURT_TYPE: court_type,
                    FILING_YEAR: year,
                    FILING_MONTH: month,
                    COURT_WORKLOAD_AT_FILING: (
                        float(prior_cases / active_courts) if active_courts else 0.0
                    ),
                    PRIOR_CASE_COUNT: prior_cases,
                    ACTIVE_COURT_COUNT: active_courts,
                }
            )
            for court_id in district_courts.get_column(COURT_ID).unique().to_list():
                monthly_count = monthly_counts.get((str(court_id), year, month), 0)
                if monthly_count:
                    prior_by_court[str(court_id)] = (
                        prior_by_court.get(str(court_id), 0) + monthly_count
                    )
    return pl.DataFrame(rows)


def export_app_data(
    input_path: Path,
    output_dir: Path = APP_DATA_DIR,
) -> dict[str, Path]:
    """Write all compact, precomputed files required by the Streamlit app."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Processed case data not found: {input_path}")
    if not METRICS_PATH.is_file():
        raise FileNotFoundError(
            f"Model metrics not found: {METRICS_PATH}; run scripts/train.py first."
        )
    for model_path in (BEST_MODEL_PATH, XGBOOST_EXPLANATION_MODEL_PATH):
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Required trained model not found: {model_path}; run scripts/train.py first."
            )

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    cases = engineer_features(pl.read_parquet(input_path)).collect()
    cases = _normalise_categories(cases)
    synthetic = _is_synthetic(cases)
    if bool(metrics.get("synthetic_demo_data")) != synthetic:
        raise ValueError(
            "Training metrics and app-export data do not have matching synthetic/real "
            "status. Train on the same data cohort before exporting app data."
        )

    time_grid = np.arange(
        0,
        CURVE_MAX_DAYS + 1,
        CURVE_STEP_DAYS,
        dtype=np.float64,
    )
    district_curves = _district_curve_table(cases, time_grid)
    overall_curves = _overall_curve_table(cases, time_grid)
    workload_profiles = _workload_profile_table(cases)

    global_km = KaplanMeierFitter().fit(
        cases.get_column(DURATION_DAYS).cast(pl.Float64).to_numpy(),
        event_observed=cases.get_column(EVENT).cast(pl.Int8).to_numpy().astype(bool),
    )
    median_days = float(global_km.median_survival_time_)
    summary = {
        "synthetic_demo_data": synthetic,
        "cases_analyzed": cases.height,
        "median_duration_days": median_days if np.isfinite(median_days) else None,
        "pending_fraction": float(
            (cases.get_column(EVENT).cast(pl.Int8).to_numpy() == 0).mean()
        ),
        "districts_covered": int(cases.get_column(DISTRICT).n_unique()),
        "districts": sorted(cases.get_column(DISTRICT).unique().to_list()),
        "court_types": sorted(cases.get_column(COURT_TYPE).unique().to_list()),
        "case_natures": sorted(cases.get_column(CASE_NATURE).unique().to_list()),
        "case_types": sorted(cases.get_column(CASE_TYPE).unique().to_list()),
        "act_section_categories": sorted(
            cases.get_column(ACT_SECTION_CATEGORY).unique().to_list()
        ),
        "filing_years": sorted(
            int(year) for year in cases.get_column(FILING_YEAR).unique().to_list()
        ),
        "data_end_date": DATASET_END_DATE.isoformat(),
        "model_metrics": metrics,
        "workload_note": (
            "Workload proxy is the mean number of cases per court observed before "
            "the selected filing month, within the available input cohort."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / APP_SUMMARY_PATH.name
    district_path = output_dir / DISTRICT_SURVIVAL_PATH.name
    overall_path = output_dir / OVERALL_SURVIVAL_PATH.name
    workload_path = output_dir / WORKLOAD_PROFILES_PATH.name
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    district_curves.write_parquet(district_path, compression="zstd")
    overall_curves.write_parquet(overall_path, compression="zstd")
    workload_profiles.write_parquet(workload_path, compression="zstd")

    paths = {
        "summary": summary_path,
        "district_survival": district_path,
        "overall_survival": overall_path,
        "workload_profiles": workload_path,
    }
    LOGGER.info(
        "Exported compact app data for %d cases (synthetic=%s): %s",
        cases.height,
        synthetic,
        ", ".join(str(path) for path in paths.values()),
    )
    return paths


def main() -> None:
    """Parse input options and export precomputed app data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output-dir", type=Path, default=APP_DATA_DIR)
    args = parser.parse_args()
    input_path = args.input or (
        DEFAULT_SAMPLE_INPUT if args.sample else DEFAULT_REAL_INPUT
    )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    export_app_data(input_path, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
