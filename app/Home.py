"""JusticeClock landing page."""

import streamlit as st
from components.ui import (
    render_header,
    render_kpi,
    render_synthetic_banner,
    require_app_data,
)

from justiceclock.config import APP_DATA_DIR

st.set_page_config(
    page_title="JusticeClock | Court case delay",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

summary, _, _, _ = require_app_data()
render_header(
    "How long will this case take?",
    "Explore historical case-duration patterns across Rajasthan's lower courts.",
)
render_synthetic_banner(summary)

median_days = summary.get("median_duration_days")
median_label = (
    f"{median_days / 365.25:.1f} years" if median_days is not None else "Not reached"
)
pending_label = f"{summary['pending_fraction']:.1%}"

columns = st.columns(4, gap="medium")
with columns[0]:
    render_kpi(
        "Cases analysed", f"{summary['cases_analyzed']:,}", "In the selected dataset"
    )
with columns[1]:
    render_kpi("KM median duration", median_label, "Censoring-aware estimate")
with columns[2]:
    render_kpi("Still pending", pending_label, "At the dataset end date")
with columns[3]:
    render_kpi("Districts covered", str(summary["districts_covered"]), "Rajasthan")

st.markdown("### How JusticeClock works")
steps = st.columns(3, gap="medium")
with steps[0]:
    st.markdown(
        "**1 · Historical data**  \n"
        "Anonymized case records are cleaned and pending cases are retained as censored observations."
    )
with steps[1]:
    st.markdown(
        "**2 · Survival analysis**  \n"
        "Models estimate the probability that a case remains unresolved as time passes."
    )
with steps[2]:
    st.markdown(
        "**3 · Explore patterns**  \n"
        "Compare case profiles with historical district patterns; this is not an individual case outcome."
    )

st.page_link(
    "pages/1_Case_Predictor.py",
    label="⏱️ Open the Case Predictor",
    icon="⏱️",
    use_container_width=True,
)

st.info(
    "JusticeClock estimates time-to-resolution patterns, not the result of a case. "
    "See **About & Ethics** for data limits and the full disclaimer."
)
st.caption(f"Data end date: {summary['data_end_date']} · App files: `{APP_DATA_DIR}`")
