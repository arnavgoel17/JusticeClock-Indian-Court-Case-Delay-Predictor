"""Shared JusticeClock styling, cached data access, and layout helpers."""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = str(PROJECT_ROOT / "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from justiceclock.api import load_app_data as read_app_data  # noqa: E402
from justiceclock.config import (  # noqa: E402
    BEST_MODEL_PATH,
    SHAP_EXPLANATIONS_PATH,
    SHAP_IMPORTANCE_PATH,
    XGBOOST_EXPLANATION_MODEL_PATH,
)
from justiceclock.inference import (  # noqa: E402
    load_model_bundle as read_model_bundle,
)
from justiceclock.utils import read_json  # noqa: E402


@st.cache_data(show_spinner=False)
def load_app_data() -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Load only precomputed, compact Parquet tables and their JSON summary."""
    return read_app_data().as_tuple()


@st.cache_resource(show_spinner="Loading the trained survival model...")
def load_model_bundle(path: str) -> dict[str, Any]:
    """Cache a serialized model and fitted preprocessor across page reruns."""
    return read_model_bundle(path)


@st.cache_data(show_spinner=False)
def load_shap_report() -> tuple[pd.DataFrame, list[str]]:
    """Load the small precomputed global SHAP report for model context."""
    if not SHAP_IMPORTANCE_PATH.is_file() or not SHAP_EXPLANATIONS_PATH.is_file():
        raise FileNotFoundError(
            "SHAP reports are missing. Run `PYTHONPATH=src python scripts/train.py`."
        )
    importance = pd.read_csv(SHAP_IMPORTANCE_PATH)
    explanations = read_json(SHAP_EXPLANATIONS_PATH)
    return importance, explanations


def require_app_data() -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Show an actionable error if export has not been run, then stop the page."""
    try:
        return load_app_data()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()


def apply_styles() -> None:
    """Apply consistent responsive card and spacing styles."""
    st.markdown(
        """
        <style>
        .block-container {max-width: 1220px; padding-top: 1.8rem; padding-bottom: 3rem;}
        .jc-header {padding: 1.2rem 1.5rem; border-radius: 18px; color: #fff;
          background: linear-gradient(120deg, #1B3B6F 0%, #315B91 100%);
          margin-bottom: 1.25rem; box-shadow: 0 8px 26px rgba(27,59,111,.14);}
        .jc-brand {font-size: 1.65rem; font-weight: 750; margin: 0;}
        .jc-tagline {margin: .25rem 0 0; opacity: .9; font-size: .98rem;}
        .jc-kpi {background: #fff; border: 1px solid #E6EAF0; border-radius: 16px;
          padding: 1rem 1.15rem; min-height: 108px;
          box-shadow: 0 5px 18px rgba(27,59,111,.06);}
        .jc-kpi-label {color: #657187; font-size: .82rem; margin-bottom: .35rem;}
        .jc-kpi-value {color: #1B3B6F; font-size: 1.55rem; font-weight: 740;}
        .jc-kpi-note {color: #7A8494; font-size: .76rem; margin-top: .2rem;}
        .jc-card {background: #fff; border: 1px solid #E6EAF0; border-radius: 16px;
          padding: 1.1rem 1.25rem; box-shadow: 0 5px 18px rgba(27,59,111,.05);}
        .jc-muted {color: #657187; font-size: .9rem;}
        .jc-small {color: #657187; font-size: .78rem;}
        div[data-testid="stMetric"] {background: #fff; border: 1px solid #E6EAF0;
          padding: .8rem 1rem; border-radius: 14px; box-shadow: 0 4px 14px rgba(27,59,111,.05);}
        @media (max-width: 680px) {
          .block-container {padding-left: 1rem; padding-right: 1rem;}
          .jc-brand {font-size: 1.35rem;}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(title: str, subtitle: str) -> None:
    """Render the project identity and current page title."""
    apply_styles()
    st.markdown(
        f"""
        <div class="jc-header">
          <p class="jc-brand">⚖️ JusticeClock</p>
          <p class="jc-tagline">How long will this case take? Survival analysis on India's lower courts.</p>
        </div>
        <h1 style="color:#1B3B6F; margin:.2rem 0 .25rem;">{html.escape(title)}</h1>
        <p class="jc-muted">{html.escape(subtitle)}</p>
        """,
        unsafe_allow_html=True,
    )


def render_synthetic_banner(summary: dict[str, Any]) -> None:
    """Prominently label the UI when its currently exported data is synthetic."""
    if summary.get("synthetic_demo_data", False):
        st.warning(
            "Synthetic demo data — this is for testing the app only. "
            "These outputs are not findings about Indian courts."
        )


def render_kpi(label: str, value: str, note: str = "") -> None:
    """Render a reusable, accessible KPI card."""
    st.markdown(
        f"""
        <div class="jc-kpi">
          <div class="jc-kpi-label">{html.escape(label)}</div>
          <div class="jc-kpi-value">{html.escape(value)}</div>
          <div class="jc-kpi-note">{html.escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def require_model(path: Path = BEST_MODEL_PATH) -> dict[str, Any]:
    """Load the cached best model or stop with an actionable message."""
    try:
        return load_model_bundle(str(path))
    except FileNotFoundError as error:
        st.error(
            f"{error}. Train the model with `PYTHONPATH=src python scripts/train.py`."
        )
        st.stop()


def require_explanation_model() -> dict[str, Any]:
    """Load the companion tree model used for case-level SHAP explanations."""
    try:
        return load_model_bundle(str(XGBOOST_EXPLANATION_MODEL_PATH))
    except FileNotFoundError as error:
        st.error(
            f"{error}. Re-run `PYTHONPATH=src python scripts/train.py` to export "
            "the explanation model."
        )
        st.stop()
