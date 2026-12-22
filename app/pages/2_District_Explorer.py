"""Explore district-level historical case-duration patterns."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st
from components.charts import district_delay_chart
from components.ui import (
    render_header,
    render_synthetic_banner,
    require_app_data,
)

from justiceclock.config import (
    ALL_GROUPS,
    APP_DATA_DIR,
    CASE_COUNT,
    CASE_NATURE,
    CASE_TYPE,
    CURVE_TIME_DAYS,
    DISTRICT,
    FILING_YEAR,
    KM_MEDIAN_DAYS,
    PENDING_RATE,
    RAJASTHAN_GEOJSON_PATH,
    SURVIVAL_PROBABILITY,
)

st.set_page_config(
    page_title="District Explorer | JusticeClock",
    page_icon="🗺️",
    layout="wide",
)

summary, district_curves, _, _ = require_app_data()
render_header(
    "District Explorer",
    "Compare censoring-aware duration patterns and pending shares across Rajasthan.",
)
render_synthetic_banner(summary)

with st.sidebar:
    st.subheader("Filters")
    year_choice = st.selectbox(
        "Filing year",
        ["All years", *summary["filing_years"]],
    )
    nature_choice = st.selectbox(
        "Case nature",
        [ALL_GROUPS, *summary["case_natures"]],
    )
    type_choice = st.selectbox(
        "Case type",
        [ALL_GROUPS, *summary["case_types"]],
    )

if year_choice == "All years":
    selected_year_curves = district_curves
else:
    selected_year_curves = district_curves[
        district_curves[FILING_YEAR].astype(int) == int(year_choice)
    ]
selected_curves = selected_year_curves[
    (selected_year_curves[CASE_NATURE] == nature_choice)
    & (selected_year_curves[CASE_TYPE] == type_choice)
]

if selected_curves.empty:
    st.warning("No district curves match these filters. Try a broader selection.")
    st.stop()

selected_curves = selected_curves.copy()
selected_curves["_weighted_survival"] = (
    selected_curves[SURVIVAL_PROBABILITY] * selected_curves[CASE_COUNT]
)
curve_mix = selected_curves.groupby(
    [DISTRICT, CURVE_TIME_DAYS],
    as_index=False,
).agg(
    weighted_survival=("_weighted_survival", "sum"),
    total_weight=(CASE_COUNT, "sum"),
)
curve_mix[SURVIVAL_PROBABILITY] = (
    curve_mix["weighted_survival"] / curve_mix["total_weight"]
)

stats_rows: list[dict[str, object]] = []
for district, district_curve in curve_mix.groupby(DISTRICT):
    profile_rows = selected_curves[
        selected_curves[DISTRICT] == district
    ].drop_duplicates(subset=[DISTRICT, FILING_YEAR, CASE_NATURE, CASE_TYPE])
    profile_rows = profile_rows.copy()
    profile_rows["_weighted_pending"] = (
        profile_rows[PENDING_RATE] * profile_rows[CASE_COUNT]
    )
    case_count = int(profile_rows[CASE_COUNT].sum())
    pending_rate = float(profile_rows["_weighted_pending"].sum() / case_count)
    ordered_curve = district_curve.sort_values(CURVE_TIME_DAYS)
    median_crossing = ordered_curve.loc[
        ordered_curve[SURVIVAL_PROBABILITY] <= 0.5,
        CURVE_TIME_DAYS,
    ]
    median_days = (
        float(median_crossing.iloc[0]) if not median_crossing.empty else np.nan
    )
    stats_rows.append(
        {
            DISTRICT: district,
            CASE_COUNT: case_count,
            PENDING_RATE: pending_rate,
            KM_MEDIAN_DAYS: median_days,
        }
    )

district_stats = pd.DataFrame(stats_rows).sort_values(
    [KM_MEDIAN_DAYS, PENDING_RATE, CASE_COUNT],
    ascending=[False, False, False],
    na_position="last",
)

geojson = None
feature_id_key = None
if RAJASTHAN_GEOJSON_PATH.is_file():
    geojson = json.loads(RAJASTHAN_GEOJSON_PATH.read_text(encoding="utf-8"))
    features = geojson.get("features", [])
    if features:
        property_names = features[0].get("properties", {}).keys()
        name_key = next(
            (
                key
                for key in property_names
                if key.lower() in {"district", "name_2", "name"}
            ),
            None,
        )
        if name_key is None:
            raise ValueError(
                f"GeoJSON has no district-name property: {RAJASTHAN_GEOJSON_PATH}"
            )
        feature_id_key = f"properties.{name_key}"
else:
    st.info(
        f"District GeoJSON is not present in `{APP_DATA_DIR}`; showing the "
        "interactive district ranking chart instead."
    )

st.plotly_chart(
    district_delay_chart(district_stats, geojson, feature_id_key),
    use_container_width=True,
)

st.markdown("### District ranking")
st.caption(
    "Median is read from the Kaplan–Meier curve; if it is not reached during follow-up, "
    "the value is left blank rather than substituted with a raw median."
)
display_table = district_stats.rename(
    columns={
        DISTRICT: "District",
        CASE_COUNT: "Cases",
        PENDING_RATE: "Pending at data end",
        KM_MEDIAN_DAYS: "KM median (days)",
    }
)
st.dataframe(
    display_table,
    hide_index=True,
    use_container_width=True,
    column_config={
        "Pending at data end": st.column_config.NumberColumn(format="%.1%"),
        "KM median (days)": st.column_config.NumberColumn(format="%.0f"),
    },
)
