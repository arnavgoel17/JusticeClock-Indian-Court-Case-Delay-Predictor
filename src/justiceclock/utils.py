"""Reusable helpers shared by data, training, export, and app modules."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import polars as pl

from justiceclock.config import STATE_CODE


def is_synthetic_cases(cases: pl.DataFrame | pl.LazyFrame) -> bool:
    """Return True when any case carries a synthetic state code.

    Synthetic cohorts use state codes that start with ``SYNTHETIC_`` so that
    demo data can never be mistaken for real judicial records.
    """
    frame = cases.collect() if isinstance(cases, pl.LazyFrame) else cases
    if STATE_CODE not in frame.columns:
        return False
    return bool(
        frame.select(
            pl.col(STATE_CODE).cast(pl.String).str.starts_with("SYNTHETIC_").any()
        ).item()
    )


def write_json(path: str | Path, payload: Any) -> Path:
    """Write JSON with stable formatting and create parent directories."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, allow_nan=False)
        file.write("\n")
    return output


def read_json(path: str | Path) -> Any:
    """Read and decode a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe_filename(value: str) -> str:
    """Convert an arbitrary label into a lowercase filesystem-safe token."""
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def configure_logging(level: int = logging.INFO) -> None:
    """Configure the root logger in a consistent format for CLI entry points."""
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")
