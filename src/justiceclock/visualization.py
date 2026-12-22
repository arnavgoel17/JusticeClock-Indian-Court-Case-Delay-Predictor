"""Reusable Plotly visualizations for the JusticeClock app."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from justiceclock.config import (
    CASE_COUNT,
    DISTRICT,
    KM_MEDIAN_DAYS,
    PENDING_RATE,
)

NAVY = "#1B3B6F"
BLUE = "#4E79A7"
TEAL = "#44A6A0"
GREY = "#AEB8C5"


def survival_curve_chart(
    times_years: list[float],
    case_survival: list[float],
    district_survival: list[float] | None = None,
    district_label: str = "District historical average",
) -> go.Figure:
    """Plot survival probability, which is the probability a case remains pending."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=times_years,
            y=case_survival,
            mode="lines",
            name="This case profile",
            line={"color": NAVY, "width": 3},
            hovertemplate="Year %{x:.1f}<br>Still pending: %{y:.1%}<extra></extra>",
        )
    )
    if district_survival is not None:
        figure.add_trace(
            go.Scatter(
                x=times_years,
                y=district_survival,
                mode="lines",
                name=district_label,
                line={"color": TEAL, "width": 2, "dash": "dash"},
                hovertemplate="Year %{x:.1f}<br>Still pending: %{y:.1%}<extra></extra>",
            )
        )
    figure.update_layout(
        title="Probability case is still pending over time",
        xaxis_title="Years since filing",
        yaxis_title="Probability still pending",
        yaxis={"range": [0, 1], "tickformat": ".0%"},
        xaxis={"rangemode": "tozero"},
        legend={"orientation": "h", "y": -0.2},
        margin={"l": 10, "r": 10, "t": 55, "b": 45},
        template="plotly_white",
    )
    return figure


def shap_bar_chart(summary: pd.DataFrame) -> go.Figure:
    """Plot signed local SHAP contributions on the XGBoost log-time scale."""
    ordered = summary.sort_values("mean_shap")
    colors = [TEAL if value < 0 else NAVY for value in ordered["mean_shap"]]
    figure = go.Figure(
        go.Bar(
            x=ordered["mean_shap"],
            y=ordered["feature"],
            orientation="h",
            marker_color=colors,
            customdata=ordered["plain_english"],
            hovertemplate="%{y}<br>SHAP: %{x:.3f}<br>%{customdata}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Case-level SHAP contributions (XGBoost AFT)",
        xaxis_title="Contribution to predicted log-duration",
        yaxis_title="Feature",
        template="plotly_white",
        margin={"l": 10, "r": 10, "t": 55, "b": 30},
    )
    figure.add_vline(x=0, line_color=GREY, line_dash="dot")
    return figure


def district_delay_chart(
    district_stats: pd.DataFrame,
    geojson: dict[str, Any] | None = None,
    feature_id_key: str | None = None,
) -> go.Figure:
    """Render a GeoJSON choropleth when supplied, otherwise a district bar chart."""
    if district_stats.empty:
        raise ValueError(
            "No district statistics are available for the selected filters."
        )
    if geojson is not None and feature_id_key is not None:
        figure = px.choropleth(
            district_stats,
            geojson=geojson,
            locations=DISTRICT,
            featureidkey=feature_id_key,
            color=KM_MEDIAN_DAYS,
            hover_name=DISTRICT,
            hover_data={
                CASE_COUNT: True,
                PENDING_RATE: ":.1%",
                KM_MEDIAN_DAYS: ":.0f",
            },
            color_continuous_scale="Blues",
            labels={
                KM_MEDIAN_DAYS: "KM median (days)",
                CASE_COUNT: "Cases",
                PENDING_RATE: "Pending at data end",
            },
        )
        figure.update_geos(fitbounds="locations", visible=False)
        figure.update_layout(
            template="plotly_white", margin={"l": 0, "r": 0, "t": 20, "b": 0}
        )
        return figure

    ordered = district_stats.sort_values(KM_MEDIAN_DAYS, na_position="last")
    figure = px.bar(
        ordered,
        x=KM_MEDIAN_DAYS,
        y=DISTRICT,
        orientation="h",
        color=KM_MEDIAN_DAYS,
        color_continuous_scale="Blues",
        hover_data={
            CASE_COUNT: True,
            PENDING_RATE: ":.1%",
            KM_MEDIAN_DAYS: ":.0f",
        },
        labels={
            KM_MEDIAN_DAYS: "KM median (days)",
            CASE_COUNT: "Cases",
            PENDING_RATE: "Pending at data end",
        },
    )
    figure.update_layout(
        title="District Kaplan–Meier median duration",
        yaxis={"categoryorder": "total ascending"},
        template="plotly_white",
        coloraxis_showscale=False,
        margin={"l": 10, "r": 10, "t": 50, "b": 20},
    )
    return figure


def line_chart(
    frame: pd.DataFrame,
    *,
    x: str,
    y: str,
    color: str | None = None,
    title: str,
    x_label: str,
    y_label: str,
) -> go.Figure:
    """Make a consistently styled line chart for precomputed EDA tables."""
    figure = px.line(
        frame,
        x=x,
        y=y,
        color=color,
        markers=True,
        labels={x: x_label, y: y_label},
        title=title,
        color_discrete_sequence=[NAVY, TEAL, BLUE],
    )
    figure.update_layout(
        template="plotly_white", margin={"l": 10, "r": 10, "t": 55, "b": 35}
    )
    return figure
