"""Combine churn probabilities and spend predictions into revenue at risk."""
from pathlib import Path
import joblib
import pandas as pd
from .features import build_churn_features
from .spend_model import SPEND_FEATURES


def run_revenue_at_risk(subscribers: pd.DataFrame, recharges: pd.DataFrame, test_scores: pd.DataFrame,
                        segments: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Create the 15 highest-revenue-risk subscriber priority rows."""
    table=build_churn_features(subscribers,recharges)
    scores=test_scores.merge(table.drop(columns=["churned"]),on="subscriber_id",how="left")
    ridge=joblib.load(output_dir/"ridge_spend_model.joblib")
    scores["predicted_next_recharge_inr"]=ridge.predict(scores[SPEND_FEATURES])
    scores["revenue_at_risk_inr"]=scores["churn_probability"]*scores["predicted_next_recharge_inr"]
    scores=scores.merge(segments[["subscriber_id","segment_name"]],on="subscriber_id",how="left")
    priority=scores.sort_values("revenue_at_risk_inr",ascending=False).head(15)
    result=priority[["subscriber_id","churn_probability","predicted_next_recharge_inr","revenue_at_risk_inr","segment_name","churned"]].copy()
    result.to_csv(output_dir/"retention_priority.csv",index=False)
    return result
