"""Pandera schema for the raw Telco CSV after the TotalCharges fix in src/data.py.

The allowed values and ranges are the ones in the public dataset. A file with a new
contract type, a negative charge or a missing column stops before anything is fitted.
"""

import pandera.pandas as pa

YES_NO = ["No", "Yes"]
NO_PHONE = ["No", "No phone service", "Yes"]
NO_INTERNET = ["No", "No internet service", "Yes"]


def category(values):
    return pa.Column(str, pa.Check.isin(values))


TELCO_SCHEMA = pa.DataFrameSchema(
    {
        "customerID": pa.Column(str, unique=True),
        "gender": category(["Female", "Male"]),
        "SeniorCitizen": pa.Column(int, pa.Check.isin([0, 1])),
        "Partner": category(YES_NO),
        "Dependents": category(YES_NO),
        "tenure": pa.Column(int, pa.Check.in_range(0, 72)),
        "PhoneService": category(YES_NO),
        "MultipleLines": category(NO_PHONE),
        "InternetService": category(["DSL", "Fiber optic", "No"]),
        "OnlineSecurity": category(NO_INTERNET),
        "OnlineBackup": category(NO_INTERNET),
        "DeviceProtection": category(NO_INTERNET),
        "TechSupport": category(NO_INTERNET),
        "StreamingTV": category(NO_INTERNET),
        "StreamingMovies": category(NO_INTERNET),
        "Contract": category(["Month-to-month", "One year", "Two year"]),
        "PaperlessBilling": category(YES_NO),
        "PaymentMethod": category([
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check",
        ]),
        "MonthlyCharges": pa.Column(float, pa.Check.gt(0)),
        "TotalCharges": pa.Column(float, pa.Check.ge(0)),
        "Churn": category(YES_NO),
    },
    # A column that is added, renamed or dropped is an error too.
    strict=True,
)
