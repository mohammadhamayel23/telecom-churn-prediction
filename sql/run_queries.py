"""Load the Telco CSV into an in-memory SQLite table and run every .sql file here.

Usage:  python sql/run_queries.py
Expects data/WA_Fn-UseC_-Telco-Customer-Churn.csv (not committed, see the README).
"""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(CSV)
con = sqlite3.connect(":memory:")
df.to_sql("telco", con, index=False)

for path in sorted(Path(__file__).parent.glob("*.sql")):
    print(f"\n=== {path.name} ===")
    print(pd.read_sql_query(path.read_text(), con).to_string(index=False))
