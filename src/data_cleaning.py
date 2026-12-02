"""Clean and audit the raw Part A data."""
from pathlib import Path
import pandas as pd


def audit(subscribers: pd.DataFrame, recharges: pd.DataFrame) -> dict:
    """Return audit counts and data-type/missing-value summaries."""
    city_map = {"madras":"Chennai","bombay":"Mumbai","bangalore":"Bengaluru","new delhi":"Delhi","hyd":"Hyderabad","calcutta":"Kolkata"}
    return {
        "subscribers_shape": subscribers.shape,
        "recharges_shape": recharges.shape,
        "subscriber_missing": subscribers.isna().sum().to_dict(),
        "recharge_missing": recharges.isna().sum().to_dict(),
        "subscriber_exact_duplicates": int(subscribers.duplicated().sum()),
        "recharge_exact_duplicates": int(recharges.duplicated().sum()),
        "distinct_subscriber_ids": int(subscribers["subscriber_id"].nunique()),
        "distinct_recharge_ids": int(recharges["recharge_id"].nunique()),
        "raw_city_spellings": int(subscribers["city"].nunique()),
        "raw_auto_renew_spellings": int(subscribers["auto_renew"].nunique()),
    }


def clean_subscribers(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove duplicate subscribers and normalize Part A categorical and age fields."""
    df = raw.copy()
    exact_removed = int(df.duplicated().sum())
    df = df.drop_duplicates()
    def city_name(value):
        if pd.isna(value):
            return value
        key = str(value).strip().lower()
        alias = {"madras":"Chennai","bombay":"Mumbai","bangalore":"Bengaluru","new delhi":"Delhi","hyd":"Hyderabad","calcutta":"Kolkata"}
        if key in alias:
            return alias[key]
        canonical = {"chennai":"Chennai","mumbai":"Mumbai","bengaluru":"Bengaluru","delhi":"Delhi","hyderabad":"Hyderabad","pune":"Pune","kolkata":"Kolkata"}
        return canonical.get(key, str(value).strip().title())
    df["city"] = df["city"].map(city_name)
    renew_map = {"yes":"Yes","y":"Yes","no":"No","n":"No"}
    df["auto_renew"] = df["auto_renew"].astype("string").str.strip().str.lower().map(renew_map)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    invalid_age = int((df["age"].notna() & ~df["age"].between(10, 100)).sum())
    df.loc[~df["age"].between(10, 100), "age"] = pd.NA
    return df, {"exact_removed": exact_removed, "invalid_age": invalid_age}


def clean_recharges(raw: pd.DataFrame, subscribers: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean recharges, rebuild malformed amounts, and remove orphan records."""
    df = raw.copy()
    exact_removed = int(df.duplicated().sum())
    df = df.drop_duplicates()
    orphan_count = int((~df["subscriber_id"].isin(subscribers["subscriber_id"])).sum())
    df = df[df["subscriber_id"].isin(subscribers["subscriber_id"])].copy()
    df["status"] = df["status"].astype("string").str.lower()
    plain = pd.to_numeric(df["amount_inr"], errors="coerce")
    rebuilt = plain.isna()
    amounts = subscribers.set_index("subscriber_id")["monthly_recharge_inr"]
    plain = plain.where(~rebuilt, df["subscriber_id"].map(amounts))
    df["amount_inr"] = pd.to_numeric(plain, errors="coerce")
    df["recharge_date"] = pd.to_datetime(df["recharge_date"], errors="coerce").dt.date
    return df, {"exact_removed": exact_removed, "orphan_removed": orphan_count, "rebuilt_amounts": int(rebuilt.sum())}
