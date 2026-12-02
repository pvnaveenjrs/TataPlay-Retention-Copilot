"""SQLite database creation and SQL query execution."""
import sqlite3
from pathlib import Path
import pandas as pd


def build_database(subscribers: pd.DataFrame, recharges: pd.DataFrame, plans: pd.DataFrame, db_path: Path) -> None:
    """Write cleaned tables to SQLite, replacing existing tables."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
        recharges.to_sql("recharges", conn, if_exists="replace", index=False)
        plans.to_sql("plans", conn, if_exists="replace", index=False)


def run_named_query(db_path: Path, sql_text: str, marker: str) -> pd.DataFrame:
    """Execute one named SQL statement from a query file."""
    start = sql_text.find(marker)
    if start < 0:
        raise ValueError(f"Missing SQL marker: {marker}")
    next_marker = sql_text.find("-- Q", start + len(marker))
    statement = sql_text[start:next_marker if next_marker >= 0 else None]
    statement = statement.split(";")[0] + ";"
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(statement, conn)
