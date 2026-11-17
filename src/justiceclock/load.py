"""Lazy CSV readers for real source files and the synthetic demo dataset."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import polars as pl

from justiceclock.config import (
    CASE_ID,
    CANONICAL_COLUMNS,
    DECISION_DATE,
    FILING_DATE,
    RAW_CASE_COLUMN_MAP,
    STATE,
    STATE_CODE,
    SYNTHETIC_STATE_CODE,
    TARGET_STATE,
    TARGET_STATE_CODE,
)

REQUIRED_CASE_FIELDS = (CASE_ID, STATE_CODE, FILING_DATE, DECISION_DATE)


class ColumnMappingError(ValueError):
    """Raised when source columns have not been mapped after inspection."""


def scan_case_files(
    paths: Sequence[Path],
    column_map: Mapping[str, str | None] = RAW_CASE_COLUMN_MAP,
    target_state_code: str | None = TARGET_STATE_CODE,
) -> pl.LazyFrame:
    """Lazily scan raw CSVs, filter by the configured state code, and normalize."""
    if not paths:
        raise ValueError("At least one raw case CSV path is required.")

    if target_state_code is None:
        raise ValueError(
            "Set TARGET_STATE_CODE in justiceclock.config from the inspected "
            "state lookup before loading real cases."
        )

    unmapped = [field for field in REQUIRED_CASE_FIELDS if not column_map.get(field)]
    if unmapped:
        raise ColumnMappingError(
            "Map these required canonical fields in RAW_CASE_COLUMN_MAP after "
            f"inspecting the real files: {', '.join(unmapped)}"
        )

    selected_fields = [
        (canonical_name, source_name)
        for canonical_name, source_name in column_map.items()
        if source_name is not None
    ]
    selected_names = {canonical_name for canonical_name, _ in selected_fields}
    output_names = selected_names | {STATE}
    frames: list[pl.LazyFrame] = []
    for path in paths:
        source_path = Path(path)
        if not source_path.is_file():
            raise FileNotFoundError(f"Case CSV not found: {source_path}")

        source = pl.scan_csv(source_path, infer_schema_length=0, low_memory=True)
        source_columns = set(source.collect_schema().names())
        missing_columns = [
            source_name
            for _, source_name in selected_fields
            if source_name not in source_columns
        ]
        if missing_columns:
            raise ValueError(
                f"{source_path} is missing mapped source columns: "
                f"{', '.join(missing_columns)}"
            )

        frames.append(
            source.select(
                [
                    pl.col(source_name).alias(canonical_name)
                    for canonical_name, source_name in selected_fields
                ]
            )
            .filter(pl.col(STATE_CODE) == str(target_state_code))
            .with_columns(pl.lit(TARGET_STATE).alias(STATE))
            .select([field for field in CANONICAL_COLUMNS if field in output_names])
        )

    return pl.concat(frames, how="vertical")


def scan_sample_cases(
    path: Path,
    state_code: str = SYNTHETIC_STATE_CODE,
) -> pl.LazyFrame:
    """Lazily scan synthetic cases and retain only the configured demo state code."""
    if not path.is_file():
        raise FileNotFoundError(f"Synthetic sample CSV not found: {path}")

    sample = pl.scan_csv(path, infer_schema_length=0, low_memory=True)
    sample_columns = set(sample.collect_schema().names())
    missing_fields = [
        field for field in REQUIRED_CASE_FIELDS if field not in sample_columns
    ]
    if missing_fields:
        raise ValueError(
            f"Synthetic sample is missing canonical columns: {', '.join(missing_fields)}"
        )
    return sample.filter(pl.col(STATE_CODE) == state_code)
