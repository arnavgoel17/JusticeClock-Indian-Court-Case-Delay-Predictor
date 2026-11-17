"""Tests for converting global SHAP values into cautious explanations."""

import numpy as np

from justiceclock.explain import summarize_shap_values


def test_shap_summary_explains_direction_on_aft_duration_scale() -> None:
    summary = summarize_shap_values(
        np.array([[0.5, -0.1], [0.7, -0.3], [0.3, 0.1]]),
        ["case_nature_criminal", "court_workload_at_filing"],
        top_n=2,
    )

    assert summary.iloc[0]["feature"] == "case_nature_criminal"
    assert "criminal cases" in summary.iloc[0]["plain_english"].lower()
    assert "longer" in summary.iloc[0]["plain_english"]
    assert "shorter" in summary.iloc[1]["plain_english"]
