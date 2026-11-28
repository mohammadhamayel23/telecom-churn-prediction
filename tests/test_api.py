from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import DEFAULT_MODEL_PATH, app

# A made-up customer with the risk profile notebook 05 points to: new, month-to-month, fiber, electronic check.
CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5,
    "TotalCharges": 190.0,
}

# A long-standing two-year customer with phone only, who should not be worth an offer.
LOW_RISK = {
    **CUSTOMER,
    "tenure": 70,
    "InternetService": "No",
    "OnlineSecurity": "No internet service",
    "OnlineBackup": "No internet service",
    "DeviceProtection": "No internet service",
    "TechSupport": "No internet service",
    "StreamingTV": "No internet service",
    "StreamingMovies": "No internet service",
    "Contract": "Two year",
    "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 20.0,
    "TotalCharges": 1400.0,
}


@pytest.fixture(scope="module")
def client():
    # A module level skip collects no tests, and pytest exits with code 5 on that, which would fail CI.
    if not Path(DEFAULT_MODEL_PATH).exists():
        pytest.skip("models/churn_model.joblib is missing. Run python -m src.train first.")
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_valid_customer(client):
    response = client.post("/predict", json=CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["warnings"] == []


def test_recommend_marks_simulated_numbers(client):
    response = client.post("/recommend", json=CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert body["customer_value"] == pytest.approx(95.5 * 12)
    assert body["best_offer"]["name"] in {"contract_upgrade", "service_bundle", "loyalty_credit", "autopay_switch"}
    assert body["contact"] == (body["best_offer"]["expected_value"] > 0)
    assert "best_offer.expected_value" in body["simulated_fields"]
    assert "simulated" in body["simulated_note"]


def test_missing_field_is_rejected(client):
    customer = {k: v for k, v in CUSTOMER.items() if k != "tenure"}
    response = client.post("/predict", json=customer)
    assert response.status_code == 422
    assert {"field": "tenure", "problem": "Field required"} in response.json()["problems"]


def test_wrong_type_is_rejected(client):
    response = client.post("/predict", json={**CUSTOMER, "MonthlyCharges": "95.5"})
    assert response.status_code == 422
    assert response.json()["problems"][0]["field"] == "MonthlyCharges"


def test_unseen_category_does_not_crash(client):
    response = client.post("/recommend", json={**CUSTOMER, "Contract": "Weekly"})
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert "Weekly" in body["warnings"][0]


def test_unknown_gender_is_rejected_with_allowed_values(client):
    response = client.post("/predict", json={**CUSTOMER, "gender": "Other"})
    assert response.status_code == 422
    problem = response.json()["problems"][0]
    assert problem["field"] == "gender"
    assert problem["allowed_values"] == ["Female", "Male"]


@pytest.mark.parametrize("field", ["Partner", "Dependents", "PhoneService", "PaperlessBilling"])
def test_unknown_yes_no_value_is_rejected(client, field):
    response = client.post("/recommend", json={**CUSTOMER, field: "Maybe"})
    assert response.status_code == 422
    assert response.json()["problems"] == [
        {"field": field, "problem": "Input should be 'No' or 'Yes'", "allowed_values": ["No", "Yes"]}
    ]


def test_senior_citizen_outside_zero_and_one_is_rejected(client):
    response = client.post("/predict", json={**CUSTOMER, "SeniorCitizen": 2})
    assert response.status_code == 422
    assert response.json()["problems"][0]["allowed_values"] == [0, 1]


def test_unknown_two_value_field_is_rejected_inside_rank(client):
    customers = [CUSTOMER, {**CUSTOMER, "gender": "Other"}]
    response = client.post("/rank", json={"budget_calls": 2, "customers": customers})
    assert response.status_code == 422
    assert response.json()["problems"][0]["field"] == "customers.1.gender"


def test_known_gender_still_works(client):
    for gender in ["Female", "Male"]:
        response = client.post("/predict", json={**CUSTOMER, "gender": gender})
        assert response.status_code == 200
        assert response.json()["warnings"] == []


def test_new_payment_method_returns_warning(client):
    response = client.post("/recommend", json={**CUSTOMER, "PaymentMethod": "Cryptocurrency"})
    assert response.status_code == 200
    warning = response.json()["warnings"][0]
    assert "PaymentMethod='Cryptocurrency'" in warning
    assert "none of the column's known values" in warning


def test_rank_orders_by_expected_value_within_budget(client):
    customers = [
        {**LOW_RISK, "customerID": "low"},
        {**CUSTOMER, "customerID": "high"},
        {**CUSTOMER, "MonthlyCharges": 70.0, "customerID": "medium"},
    ]
    response = client.post("/rank", json={"budget_calls": 2, "customers": customers})
    assert response.status_code == 200
    body = response.json()
    calls = body["calls"]
    assert body["customers_received"] == 3
    assert len(calls) <= 2
    values = [call["best_offer"]["expected_value"] for call in calls]
    assert values == sorted(values, reverse=True)
    assert all(value > 0 for value in values)
    assert "low" not in [call["customerID"] for call in calls]
