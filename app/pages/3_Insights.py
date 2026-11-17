"""Censoring-aware EDA charts for the exported Rajasthan cohort."""

from __future__ import annotations

import numpy as np
import streamlit as st

from components.charts import line_chart
from components.ui import (
    render_header,
    render_synthetic_banner,
    require_app_data,
)
from justiceclock.config import (
    ALL_GROUPS,
    CASE_NATURE,
    CASE_TYPE,
    CURVE_TIME_DAYS,
    FILING_YEAR,
    KM_MEDIAN_DAYS,
    SURVIVAL_PROBABILITY,
)

st.set_page_config(
    page_title="Insights | JusticeClock",
    page_icon="📊",
    layout="wide",
)

summary, _, overall_curves, _ = require_app_data()
render_header(
    "Insights",
    "Kaplan–Meier curves preserve pending cases as right-censored observations.",
)
render_synthetic_banner(summary)

filters = st.columns(2)
with filters[0]:
    selected_year = st.selectbox("Filing year", summary["filing_years"])
with filters[1]:
    selected_type = st.selectbox(
        "Case type",
        [ALL_GROUPS, *summary["case_types"]],
    )

survival_rows = overall_curves[
    (overall_curves[FILING_YEAR].astype(int) == int(selected_year))
    & (overall_curves[CASE_NATURE].isin(["civil", "criminal"]))
    & (overall_curves[CASE_TYPE] == selected_type)
].copy()
if survival_rows.empty:
    st.warning("No survival curves match these filters.")
else:
    survival_rows["time_years"] = survival_rows[CURVE_TIME_DAYS] / 365.25
    figure = line_chart(
        survival_rows,
        x="time_years",
        y=SURVIVAL_PROBABILITY,
        color=CASE_NATURE,
        title=f"Kaplan–Meier survival by case nature · filing year {selected_year}",
        x_label="Years since filing",
        y_label="Probability case is still pending",
    )
    figure.update_yaxes(range=[0, 1], tickformat=".0%")
    st.plotly_chart(figure, use_container_width=True)

    three_year = survival_rows[
        np.isclose(survival_rows[CURVE_TIME_DAYS], 1092)
    ]
    if not three_year.empty:
        remaining = {
            row[CASE_NATURE]: row[SURVIVAL_PROBABILITY]
            for _, row in three_year.iterrows()
        }
        if len(remaining) == 2:
            st.markdown(
                "**Takeaway:** At roughly three years, the displayed curves estimate "
                f"{remaining['civil']:.1%} of civil and {remaining['criminal']:.1%} "
                "of criminal cases remain pending in this filtered historical cohort."
            )
        else:
            st.caption("Curves show estimated probability of remaining unresolved.")

st.markdown("### Filing-year trend")
year_summary = (
    overall_curves[
        (overall_curves[CASE_NATURE] == ALL_GROUPS)
        & (overall_curves[CASE_TYPE] == ALL_GROUPS)
    ]
    .drop_duplicates(subset=[FILING_YEAR])
    .sort_values(FILING_YEAR)
    .copy()
)
year_summary = year_summary[year_summary[KM_MEDIAN_DAYS].notna()]
if year_summary.empty:
    st.info("The Kaplan–Meier median was not reached for the available yearly cohorts.")
else:
    year_summary["median_years"] = year_summary[KM_MEDIAN_DAYS] / 365.25
    trend = line_chart(
        year_summary,
        x=FILING_YEAR,
        y="median_years",
        title="Kaplan–Meier median duration by filing year",
        x_label="Filing year",
        y_label="KM median duration (years)",
    )
    st.plotly_chart(trend, use_container_width=True)
    first = year_summary.iloc[0]
    last = year_summary.iloc[-1]
    delta = last["median_years"] - first["median_years"]
    direction = "higher" if delta > 0 else "lower" if delta < 0 else "unchanged"
    st.markdown(
        f"**Takeaway:** The estimated median is {direction} by "
        f"{abs(delta):.2f} years from {int(first[FILING_YEAR])} to "
        f"{int(last[FILING_YEAR])}, among cohorts where the median is reached."
    )

st.caption(
    "Kaplan–Meier estimates account for right-censoring. Group differences are descriptive, "
    "not causal; small groups can produce unstable curves."
)
