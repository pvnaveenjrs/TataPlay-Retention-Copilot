"""Shared feature engineering for churn and recharge-risk models."""
import pandas as pd

NUMERIC_FEATURES = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d", "n_success_6m",
    "n_failed_6m", "recency_days",
]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]


def build_churn_features(subscribers: pd.DataFrame, recharges: pd.DataFrame, snapshot="2026-03-31") -> pd.DataFrame:
    """Join recharge-derived features known on or before the observation snapshot."""
    snap = pd.Timestamp(snapshot)
    rech = recharges.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"], errors="coerce")
    rech = rech[rech["recharge_date"] <= snap]
    agg = rech.groupby("subscriber_id").agg(
        n_success_6m=("status", lambda s: int((s == "success").sum())),
        n_failed_6m=("status", lambda s: int((s == "failed").sum())),
    )
    success = rech[rech["status"] == "success"].groupby("subscriber_id")["recharge_date"].max()
    agg["recency_days"] = (snap - success.reindex(agg.index)).dt.days
    df = subscribers.copy()
    df = df.merge(agg, on="subscriber_id", how="left")
    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    return df


def build_feature_row(subscriber_id: str, subscribers: pd.DataFrame, recharges: pd.DataFrame) -> pd.DataFrame:
    """Build one complete Part B feature row for a subscriber."""
    table = build_churn_features(subscribers, recharges)
    row = table.loc[table["subscriber_id"] == subscriber_id]
    if row.empty:
        raise KeyError(f"Unknown subscriber_id: {subscriber_id}")
    return row
