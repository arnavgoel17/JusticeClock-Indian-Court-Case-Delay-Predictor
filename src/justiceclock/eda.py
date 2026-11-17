"""Censoring-aware exploratory plots and group-comparison tests."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

from justiceclock.config import (
    CASE_NATURE,
    CASE_TYPE,
    DATASET_END_DATE,
    DISTRICT,
    DURATION_DAYS,
    EVENT,
    FIGURES_DIR,
    FILING_YEAR,
    STATE_CODE,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_GROUP_COLUMNS = (CASE_TYPE, CASE_NATURE, DISTRICT, FILING_YEAR)


def _as_frame(cases: pl.LazyFrame | pl.DataFrame) -> pl.DataFrame:
    return cases.collect() if isinstance(cases, pl.LazyFrame) else cases


def _validate_survival_columns(cases: pl.DataFrame, group_column: str) -> None:
    required = {DURATION_DAYS, EVENT, group_column}
    missing = sorted(required - set(cases.columns))
    if missing:
        raise ValueError(f"EDA input is missing columns: {', '.join(missing)}")
    if cases.height == 0:
        raise ValueError("EDA input contains no cases.")
    if cases.filter(
        pl.col(DURATION_DAYS).is_null()
        | pl.col(EVENT).is_null()
        | (pl.col(DURATION_DAYS) < 0)
        | ~pl.col(EVENT).is_in([0, 1])
    ).height:
        raise ValueError("EDA requires non-null nonnegative durations and binary event flags.")


def _is_synthetic(cases: pl.DataFrame) -> bool:
    if STATE_CODE not in cases.columns:
        return False
    return cases.select(
        pl.col(STATE_CODE)
        .cast(pl.String)
        .str.starts_with("SYNTHETIC_")
        .any()
    ).item()


def _safe_filename(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def plot_kaplan_meier(
    cases: pl.LazyFrame | pl.DataFrame,
    group_column: str,
    output_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Plot survival probability, where survival means the case remains pending."""
    frame = _as_frame(cases)
    _validate_survival_columns(frame, group_column)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    labeled_groups = frame.with_columns(
        pl.col(group_column).cast(pl.String).fill_null("Unknown").alias(group_column)
    )
    durations = labeled_groups[DURATION_DAYS].to_numpy()
    events = labeled_groups[EVENT].to_numpy().astype(bool)
    groups = labeled_groups[group_column].to_numpy()

    figure, axis = plt.subplots(figsize=(10, 6))
    for group in sorted(set(groups)):
        mask = groups == group
        KaplanMeierFitter().fit(
            durations[mask],
            event_observed=events[mask],
            label=f"{group} (n={int(mask.sum()):,})",
        ).plot_survival_function(ax=axis, ci_show=False)

    display_title = title or f"Case survival by {group_column.replace('_', ' ').title()}"
    if _is_synthetic(frame):
        display_title = f"SYNTHETIC DEMO DATA — {display_title}"
    axis.set_title(display_title)
    axis.set_xlabel("Days since filing")
    axis.set_ylabel("Probability case is still pending")
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.2)
    axis.legend(title=group_column.replace("_", " ").title(), loc="best")
    figure.tight_layout()
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)
    LOGGER.info("Saved Kaplan-Meier plot for %s to %s", group_column, output)
    return output


def log_rank_test(
    cases: pl.LazyFrame | pl.DataFrame,
    group_column: str,
) -> dict[str, float | int | str]:
    """Compare group survival curves with the multivariate log-rank test."""
    frame = _as_frame(cases)
    _validate_survival_columns(frame, group_column)
    frame = frame.with_columns(
        pl.col(group_column).cast(pl.String).fill_null("Unknown").alias(group_column)
    )
    if frame[group_column].n_unique() < 2:
        raise ValueError(f"Log-rank test for {group_column!r} requires at least two groups.")

    result = multivariate_logrank_test(
        frame[DURATION_DAYS].to_numpy(),
        frame[group_column].to_numpy(),
        event_observed=frame[EVENT].to_numpy().astype(bool),
    )
    return {
        "group_column": group_column,
        "group_count": int(frame[group_column].n_unique()),
        "test_statistic": float(result.test_statistic),
        "p_value": float(result.p_value),
    }


def save_eda_figures(
    cases: pl.LazyFrame | pl.DataFrame,
    output_dir: str | Path = FIGURES_DIR,
    group_columns: Sequence[str] = DEFAULT_GROUP_COLUMNS,
) -> dict[str, Path]:
    """Save KM figures for the requested case groups and filing years."""
    if not group_columns:
        raise ValueError("At least one EDA grouping column is required.")
    frame = _as_frame(cases)
    _validate_survival_columns(frame, group_columns[0])
    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    figures: dict[str, Path] = {}
    prefix = "synthetic_" if _is_synthetic(frame) else ""
    for column in group_columns:
        if column not in frame.columns:
            raise ValueError(f"EDA input is missing grouping column: {column}")
        path = output_directory / f"{prefix}km_{_safe_filename(column)}.png"
        figures[column] = plot_kaplan_meier(frame, column, path)
    return figures


def save_log_rank_results(
    cases: pl.LazyFrame | pl.DataFrame,
    group_columns: Sequence[str] = DEFAULT_GROUP_COLUMNS,
) -> pl.DataFrame:
    """Run log-rank comparisons and return tidy, exportable result rows."""
    if not group_columns:
        raise ValueError("At least one log-rank grouping column is required.")
    frame = _as_frame(cases)
    results = [log_rank_test(frame, column) for column in group_columns]
    return pl.DataFrame(results)


def plot_yearly_km(
    cases: pl.LazyFrame | pl.DataFrame,
    output_path: str | Path | None = None,
) -> Path:
    """Plot a KM curve per filing year, retaining right-censored observations."""
    frame = _as_frame(cases)
    if output_path is None:
        prefix = "synthetic_" if _is_synthetic(frame) else ""
        path = FIGURES_DIR / f"{prefix}km_filing_year.png"
    else:
        path = Path(output_path)
    return plot_kaplan_meier(
        frame,
        FILING_YEAR,
        path,
        title=f"Case survival by filing year (follow-up through {DATASET_END_DATE})",
    )
