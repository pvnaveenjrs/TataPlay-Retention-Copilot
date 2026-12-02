"""Feature-engineering tests."""
from src.features import build_churn_features
import pandas as pd


def test_feature_counts():
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    table = build_churn_features(subs, rech)
    assert len(table) == 2400
    assert table["n_success_6m"].ge(0).all()
