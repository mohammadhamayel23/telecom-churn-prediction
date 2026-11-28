"""Load, clean and split the Telco churn data the same way in every notebook."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.schema import TELCO_SCHEMA

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_raw(path=DATA_PATH):
    return pd.read_csv(path)


def clean(df):
    df = df.copy()
    # 11 customers with tenure 0 have a blank TotalCharges because they have not been billed yet.
    df["TotalCharges"] = df["TotalCharges"].replace(" ", "0").astype(float)
    # lazy=True lists every failing column and row at once instead of stopping at the first.
    TELCO_SCHEMA.validate(df, lazy=True)
    df = df.drop(columns=["customerID"])
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def load_clean(path=DATA_PATH):
    return clean(load_raw(path))


def split(df):
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


def load_split(path=DATA_PATH):
    """Return X_train, X_test, y_train, y_test from the raw CSV."""
    return split(load_clean(path))
