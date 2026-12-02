"""Data-pipeline tests."""
import pandas as pd


def test_clean_data_counts():
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    recharges = pd.read_csv("data/clean/recharges.csv")
    assert len(subscribers) == 2400
    assert len(recharges) == 12985
    assert set(subscribers["city"]) == {"Chennai","Mumbai","Bengaluru","Delhi","Hyderabad","Pune","Kolkata"}
