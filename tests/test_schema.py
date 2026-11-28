import pandas as pd
import pandera.errors as pe
import pytest

from src.data import DATA_PATH, clean, load_raw
from src.schema import TELCO_SCHEMA

# TEST FIXTURES. Three hand-written customers in the CSV's format, after the TotalCharges fix.
# They are made up for these tests and are not rows from the dataset.
FIXTURE_ROWS = [
    {
        "customerID": "TEST-0001", "gender": "Female", "SeniorCitizen": 0, "Partner": "No",
        "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.5, "TotalCharges": 190.0, "Churn": "Yes",
    },
    {
        "customerID": "TEST-0002", "gender": "Male", "SeniorCitizen": 1, "Partner": "Yes",
        "Dependents": "Yes", "tenure": 72, "PhoneService": "Yes", "MultipleLines": "Yes",
        "InternetService": "No", "OnlineSecurity": "No internet service",
        "OnlineBackup": "No internet service", "DeviceProtection": "No internet service",
        "TechSupport": "No internet service", "StreamingTV": "No internet service",
        "StreamingMovies": "No internet service", "Contract": "Two year", "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 25.0, "TotalCharges": 1800.0,
        "Churn": "No",
    },
    # A new customer with tenure 0. The raw CSV has a blank TotalCharges here, which the fix sets to 0.
    {
        "customerID": "TEST-0003", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
        "Dependents": "No", "tenure": 0, "PhoneService": "No", "MultipleLines": "No phone service",
        "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "No",
        "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "One year", "PaperlessBilling": "Yes", "PaymentMethod": "Mailed check",
        "MonthlyCharges": 52.55, "TotalCharges": 0.0, "Churn": "No",
    },
]


def fixture_frame():
    return pd.DataFrame(FIXTURE_ROWS)


def test_fixture_rows_pass():
    TELCO_SCHEMA.validate(fixture_frame(), lazy=True)


@pytest.mark.parametrize(
    "column, bad_value",
    [
        ("Contract", "Weekly"),
        ("PaymentMethod", "Cryptocurrency"),
        ("InternetService", "Satellite"),
        ("gender", "Other"),
        ("Churn", "Maybe"),
        ("SeniorCitizen", 2),
        ("tenure", 73),
        ("tenure", -1),
        ("MonthlyCharges", 0.0),
        ("TotalCharges", -10.0),
    ],
)
def test_value_outside_the_allowed_set_or_range_is_rejected(column, bad_value):
    df = fixture_frame()
    df.loc[0, column] = bad_value
    with pytest.raises(pe.SchemaErrors) as error:
        TELCO_SCHEMA.validate(df, lazy=True)
    assert set(error.value.failure_cases["column"]) == {column}


def test_total_charges_as_text_is_rejected():
    df = fixture_frame()
    df["TotalCharges"] = df["TotalCharges"].astype(str)
    with pytest.raises(pe.SchemaErrors):
        TELCO_SCHEMA.validate(df, lazy=True)


def test_missing_and_extra_columns_are_rejected():
    with pytest.raises(pe.SchemaErrors):
        TELCO_SCHEMA.validate(fixture_frame().drop(columns=["tenure"]), lazy=True)
    with pytest.raises(pe.SchemaErrors):
        TELCO_SCHEMA.validate(fixture_frame().assign(Region="North"), lazy=True)


def test_duplicate_customer_id_is_rejected():
    df = fixture_frame()
    df.loc[1, "customerID"] = "TEST-0001"
    with pytest.raises(pe.SchemaErrors):
        TELCO_SCHEMA.validate(df, lazy=True)


def test_clean_applies_the_fix_before_validating():
    raw = fixture_frame()
    raw["TotalCharges"] = ["190.0", "1800.0", " "]
    cleaned = clean(raw)
    assert cleaned["TotalCharges"].tolist() == [190.0, 1800.0, 0.0]
    assert cleaned["Churn"].tolist() == [1, 0, 0]


def test_clean_stops_on_a_bad_row():
    raw = fixture_frame()
    raw.loc[2, "Contract"] = "Weekly"
    with pytest.raises(pe.SchemaErrors):
        clean(raw)


@pytest.mark.skipif(not DATA_PATH.exists(), reason="The Telco CSV is not in the repository. See the README.")
def test_every_row_of_the_real_csv_passes():
    raw = load_raw()
    assert len(raw) == 7043
    clean(raw)
