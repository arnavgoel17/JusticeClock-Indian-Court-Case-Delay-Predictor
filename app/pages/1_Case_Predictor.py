"""Interactive survival-curve estimate for a selected case profile."""

from __future__ import annotations

import numpy as np
import polars as pl
import streamlit as st

from components.charts import shap_bar_chart, survival_curve_chart
from components.ui import (
    render_header,
    render_synthetic_banner,
    require_app_data,
    require_explanation_model,
    require_model,
)
from justiceclock.config import (
    ACT_SECTION_CATEGORY,
    CASE_COUNT,
    CASE_NATURE,
    CASE_TYPE,
    COURT_TYPE,
    COURT_WORKLOAD_AT_FILING,
    CURVE_TIME_DAYS,
    DISTRICT,
    FILING_MONTH,
    FILING_YEAR,
    PETITIONER_FEMALE,
    RESPONDENT_FEMALE,
    SURVIVAL_PROBABILITY,
)
from justiceclock.explain import summarize_shap_values
from justiceclock.model import predict_survival_probabilities

st.set_page_config(
    page_title="Case Predictor | JusticeClock",
    page_icon="⏱️",
    layout="wide",
)

summary, district_curves, _, workload_profiles = require_app_data()
render_header(
    "Case Predictor",
    "Create a case profile to explore historical time-to-resolution patterns.",
)
render_synthetic_banner(summary)

years = summary["filing_years"]
districts = summary["districts"]
if not years or not districts:
    st.error("No filing-year or district options are available in the exported app data.")
    st.stop()

with st.sidebar:
    st.subheader("Case profile")
    with st.form("case_profile_form"):
        district = st.selectbox("District", districts)
        district_court_types = sorted(
            workload_profiles.loc[
                workload_profiles[DISTRICT] == district,
                COURT_TYPE,
            ].unique()
        )
        if not district_court_types:
            st.error("No court type is available for this district in the app data.")
            st.stop()
        court_type = st.selectbox("Court type", district_court_types)
        case_nature = st.radio(
            "Case nature",
            ["civil", "criminal"],
            horizontal=True,
        )
        case_type = st.selectbox("Case type", summary["case_types"])
        act_category = st.selectbox(
            "Act / section category",
            summary["act_section_categories"],
        )
        filing_year = st.selectbox("Filing year", years, index=len(years) - 1)
        filing_month = st.selectbox("Filing month", list(range(1, 13)), index=0)
        submitted = st.form_submit_button(
            "Estimate historical pattern",
            type="primary",
            use_container_width=True,
        )
    st.caption(summary["workload_note"])


def _district_reference_curve(
    curves,
    district_name: str,
    year: int,
    nature: str,
):
    """Find district KM curves for the selected year/nature, with visible fallback."""
    selection = curves[
        (curves[DISTRICT] == district_name)
        & (curves[FILING_YEAR].astype(int) == year)
        & (curves[CASE_NATURE] == nature)
        & (curves[CASE_TYPE] == "All")
    ]
    label = f"{district_name} historical average · {year} · {nature}"
    if not selection.empty:
        return selection, label
    selection = curves[
        (curves[DISTRICT] == district_name)
        & (curves[CASE_NATURE] == "All")
        & (curves[CASE_TYPE] == "All")
    ]
    if not selection.empty:
        return selection, f"{district_name} historical average · all years and case types"
    return selection, label


def _weighted_curve(curves):
    """Weight available precomputed subgroup survival curves by case counts."""
    if curves.empty:
        return None, None, 0
    curves = curves.copy()
    curves[CASE_COUNT] = curves[CASE_COUNT].astype(float)
    curves["_weighted_survival"] = (
        curves[SURVIVAL_PROBABILITY] * curves[CASE_COUNT]
    )
    by_time = curves.groupby(CURVE_TIME_DAYS, as_index=False).agg(
        weighted_survival=("_weighted_survival", "sum"),
        case_weight=(CASE_COUNT, "sum"),
    )
    by_time[SURVIVAL_PROBABILITY] = (
        by_time["weighted_survival"] / by_time["case_weight"]
    )
    group_counts = curves.drop_duplicates(
        subset=[DISTRICT, FILING_YEAR, CASE_NATURE, CASE_TYPE]
    )
    return (
        by_time[CURVE_TIME_DAYS].to_numpy(dtype=float),
        by_time[SURVIVAL_PROBABILITY].to_numpy(dtype=float),
        int(group_counts[CASE_COUNT].sum()),
    )


if submitted:
    selected_profile = workload_profiles[
        (workload_profiles[DISTRICT] == district)
        & (workload_profiles[COURT_TYPE] == court_type)
        & (workload_profiles[FILING_YEAR].astype(int) == int(filing_year))
        & (workload_profiles[FILING_MONTH].astype(int) == int(filing_month))
    ]
    if selected_profile.empty:
        st.error("No leakage-safe workload profile exists for this selection.")
        st.stop()

    profile = selected_profile.iloc[0]
    workload = float(profile[COURT_WORKLOAD_AT_FILING])
    model_input = pl.DataFrame(
        {
            FILING_YEAR: [int(filing_year)],
            FILING_MONTH: [int(filing_month)],
            COURT_WORKLOAD_AT_FILING: [workload],
            PETITIONER_FEMALE: [None],
            RESPONDENT_FEMALE: [None],
            CASE_NATURE: [case_nature],
            CASE_TYPE: [case_type],
            ACT_SECTION_CATEGORY: [act_category],
            COURT_TYPE: [court_type],
            DISTRICT: [district],
        }
    )

    best_bundle = require_model()
    explanation_bundle = require_explanation_model()
    model_features = best_bundle["preprocessor"].transform(model_input)
    explanation_features = explanation_bundle["preprocessor"].transform(model_input)
    time_grid = np.linspace(1.0, 3652.0, 121)

    with st.spinner("Calculating survival estimates and case-level explanations..."):
        case_survival = predict_survival_probabilities(
            best_bundle["model_type"],
            best_bundle["model"],
            model_features,
            time_grid,
        )[0]
        import shap

        explainer = shap.TreeExplainer(explanation_bundle["model"].booster)
        local_shap = explainer.shap_values(
            explanation_features,
            check_additivity=False,
        )
        shap_summary = summarize_shap_values(
            local_shap,
            explanation_features.columns.tolist(),
            top_n=6,
        )

    crossing = np.flatnonzero(case_survival <= 0.5)
    median_days = float(time_grid[crossing[0]]) if crossing.size else None
    if median_days is None:
        median_text = "Not reached in 10 years"
    else:
        whole_years = int(median_days // 365.25)
        months = int((median_days - whole_years * 365.25) / 30.4375)
        median_text = f"{whole_years}y {months}m"
    resolution_probabilities = [
        float(1 - np.interp(year * 365.25, time_grid, case_survival))
        for year in (1, 2, 3)
    ]

    reference, reference_label = _district_reference_curve(
        district_curves,
        district,
        int(filing_year),
        case_nature,
    )
    district_times, district_survival, reference_cases = _weighted_curve(reference)

    st.markdown("### Estimated pattern")
    metrics = st.columns(4, gap="medium")
    with metrics[0]:
        st.metric("Median predicted duration", median_text)
    for column, year, probability in zip(metrics[1:], (1, 2, 3), resolution_probabilities):
        with column:
            st.metric(f"Resolved within {year} year{'s' if year > 1 else ''}", f"{probability:.1%}")

    st.caption(
        f"Historical workload proxy: {workload:.1f} prior cases per active court "
        f"({int(profile['prior_case_count']):,} prior filings across "
        f"{int(profile['active_court_count']):,} observed courts)."
    )
    if int(profile["prior_case_count"]) == 0:
        st.info(
            "No earlier filing-month history exists in the available cohort for this "
            "workload proxy; the model receives zero for this feature."
        )

    if district_times is not None and district_survival is not None:
        district_at_grid = np.interp(time_grid, district_times, district_survival)
        figure = survival_curve_chart(
            (time_grid / 365.25).tolist(),
            case_survival.tolist(),
            district_at_grid.tolist(),
            district_label=f"{reference_label} (n={reference_cases:,})",
        )
    else:
        st.info("No district historical curve is available for this selection.")
        figure = survival_curve_chart(
            (time_grid / 365.25).tolist(),
            case_survival.tolist(),
        )
    st.plotly_chart(figure, use_container_width=True)

    st.markdown("### Factors associated with this profile")
    if best_bundle["model_type"] != "xgboost_aft":
        st.info(
            f"The displayed survival curve uses {best_bundle['model_type']}. "
            "The local SHAP factors below explain the companion XGBoost AFT model, "
            "not a decomposition of the selected model's prediction."
        )
    st.plotly_chart(shap_bar_chart(shap_summary), use_container_width=True)
    for explanation in shap_summary["plain_english"].tolist():
        st.markdown(f"- {explanation}")

    st.caption(
        "SHAP describes model associations, not causes. Estimates are historical and "
        "uncertain; no individual-case confidence interval is available."
    )
