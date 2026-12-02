"""Part B and C output tests."""
import pandas as pd
import joblib
import json


def test_test_scores_and_segments():
    scores = pd.read_csv("outputs/test_scores.csv")
    segments = pd.read_csv("outputs/segments.csv")
    assert len(scores) == 480
    assert list(scores.columns) == ["subscriber_id","churn_probability","churned"]
    assert len(segments) == 2400
    joblib.load("outputs/churn_model.joblib")
    spend=json.load(open("outputs/spend_report.json",encoding="utf-8"))
    assert spend["lasso"]["best_alpha"]==0.1
    assert set(["tenure_months","hours_watched_per_week","channels_watched"]) >= {x["feature"] for x in spend["lasso_zero_coefficients"]}
