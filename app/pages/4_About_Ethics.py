"""About JusticeClock, its methodology, and its ethical limits."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.ui import (
    render_header,
    render_synthetic_banner,
    require_app_data,
)

st.set_page_config(
    page_title="About & Ethics | JusticeClock",
    page_icon="ℹ️",
    layout="wide",
)

summary, _, _, _ = require_app_data()
render_header(
    "About & Ethics",
    "A transparent research prototype for historical case-duration patterns.",
)
render_synthetic_banner(summary)

st.markdown("### Data source")
st.markdown(
    """
    JusticeClock is designed around the anonymized lower-court case data published by
    **Development Data Lab** at [devdatalab.org/judicial-data](https://devdatalab.org/judicial-data).
    The source is licensed **CC BY-NC-SA 4.0**: provide attribution, use it for
    non-commercial purposes, and share adaptations under the same license.
    """
)

st.markdown("### Methodology")
st.markdown(
    """
    - A decided case's duration is the number of days from filing to decision.
    - A pending case is right-censored at the dataset end date; it is retained rather
      than treated as if it had already resolved.
    - A chronological filing-year split is used. Preprocessing is fitted on training
      years only; later years are held out for evaluation.
    - The app shows survival probability (probability the case remains pending) and
      compares the selected profile with historical district curves.
    """
)

model_metrics = summary.get("model_metrics", {})
if model_metrics:
    if model_metrics.get("synthetic_demo_data", False):
        st.warning(
            "The metrics below were generated from synthetic demo data for pipeline "
            "verification. They are not empirical performance results."
        )
    st.markdown("### Model evaluation")
    model_rows = []
    for model_name, values in model_metrics.get("models", {}).items():
        model_rows.append(
            {
                "Model": model_name,
                "Harrell C-index": values.get("harrell_c_index"),
                "Uno C-index": values.get("uno_c_index"),
                "Integrated Brier score": values.get("integrated_brier_score"),
                "Calibration gap": values.get("calibration_mean_absolute_gap"),
            }
        )
    if model_rows:
        st.dataframe(
            pd.DataFrame(model_rows),
            hide_index=True,
            use_container_width=True,
            column_config={
                "Harrell C-index": st.column_config.NumberColumn(format="%.3f"),
                "Uno C-index": st.column_config.NumberColumn(format="%.3f"),
                "Integrated Brier score": st.column_config.NumberColumn(format="%.3f"),
                "Calibration gap": st.column_config.NumberColumn(format="%.3f"),
            },
        )
    st.caption(
        f"Best model selected on inner validation: `{model_metrics.get('best_model', 'not recorded')}`."
    )
else:
    st.info("Model evaluation metrics have not been exported.")

st.markdown("### Limitations and ethics")
st.markdown(
    """
    - The first release is scoped to Rajasthan and a limited filing-year cohort; results
      may not generalize to other courts, places, or time periods.
    - Court records may reflect historical institutional delays and unequal access.
      Anonymization does not remove all risks of bias.
    - The court-workload input is a prior-month proxy built only from the available
      cohort; it does not measure the full court docket or pre-cohort backlog.
    - SHAP explanations describe model associations, not causes. The companion tree
      explanation may not decompose the selected best model's estimate.
    - Synthetic demo data is only for testing software behavior and must never be
      presented as evidence about real cases.
    """
)

st.error(
    "JusticeClock is a research tool based on historical patterns. It is not legal advice "
    "and does not predict the outcome of any individual case."
)
