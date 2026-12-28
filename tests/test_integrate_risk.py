import pandas as pd
import pytest

from src.integrate_risk import join_segment_risk, summarize_risk


def test_join_checks_id_coverage_and_summarizes_high_risk_spending():
    segments = pd.DataFrame({
        "customer_id": ["C000001", "C000002"], "segment": [0, 0],
        "segment_label": ["Group A", "Group A"], "monthly_spend": [35.0, 25.0],
    })
    scores = pd.DataFrame({
        "customer_id": ["C000002", "C000001"],
        "churn_probability": [0.10, 0.30], "risk_band": ["Low", "High"],
    })
    with pytest.raises(ValueError, match="Customer ID mismatch"):
        join_segment_risk(segments, scores.iloc[:1])
    with pytest.raises(pd.errors.MergeError):
        join_segment_risk(segments, pd.concat([scores, scores.iloc[:1]]))

    joined = join_segment_risk(segments, scores)
    assert joined["estimated_churn_probability"].tolist() == [0.30, 0.10]
    summary = summarize_risk(joined).iloc[0]
    assert summary["customers"] == 2
    assert summary["high_risk_customers"] == 1
    assert summary["high_risk_monthly_spend"] == 35.0
