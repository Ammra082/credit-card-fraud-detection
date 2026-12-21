"""Standalone SQL analysis. No training dependency on the SQL summaries."""
import sqlite3
from contextlib import closing

import pandas as pd

from src.data_loader import ROOT, load_data


def build_db(conn, df):
    for name in ("create_tables", "extract_transactions", "feature_aggregations"):
        conn.executescript((ROOT / "sql" / f"{name}.sql").read_text(encoding="utf8"))
    conn.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?)",
                     df[["Time", "Amount", "Class"]].itertuples(name=None))


def run():
    data = load_data()
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    with closing(sqlite3.connect(":memory:")) as conn:
        build_db(conn, data)
        for view in ("amount_summary", "hourly_summary"):
            table = pd.read_sql_query(f"SELECT * FROM {view}", conn)
            table.to_csv(out / f"{view}.csv", index=False)
        profile = pd.read_sql_query("""
            SELECT prior_count, COUNT(*) AS transactions,
                   ROUND(AVG(ABS(deviation)), 2) AS mean_absolute_deviation
            FROM prior_activity WHERE time_elapsed < 86400
            GROUP BY prior_count
            ORDER BY prior_count
        """, conn)
        profile.to_csv(out / "prior_activity.csv", index=False)


if __name__ == "__main__":
    run()
