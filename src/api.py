"""Churn prediction and next best offer API.

Run from the project root:
    uvicorn src.api:app

The model is the tuned LightGBM pipeline from notebook 04 (rebuild it with python -m src.train).
Offer acceptance rates, offer costs and expected values come from src/offers.py and are
simulated assumptions. Every response that contains them says so.
"""

import os
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, get_args, get_origin

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.offers import OFFERS, VALUE_MONTHS, best_offers, plan_calls

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_model.joblib"

SIMULATED_NOTE = (
    "Offer acceptance rates (works), offer costs and expected values are simulated assumptions "
    "from src/offers.py. The dataset has no offer response data, so they are not measured results."
)
SIMULATED_FIELDS = ["best_offer.works", "best_offer.cost", "best_offer.expected_value"]


YesNo = Literal["No", "Yes"]


class Customer(BaseModel):
    """The 19 raw fields of one customer, as in the CSV without customerID and Churn.

    Two-value columns only accept their known values. The encoder would turn an unknown value
    in such a column into its first known value without any sign, so it is rejected here.
    Columns with more values accept anything and warn, because an unknown value there is
    encoded as none of the known values.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0)
    PhoneService: YesNo
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: YesNo
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class RankedCustomer(Customer):
    customerID: str | None = None


class RankRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    budget_calls: int = Field(ge=0)
    customers: list[RankedCustomer] = Field(min_length=1, max_length=10_000)


state = {}


def allowed_values(field):
    annotation = Customer.model_fields[field].annotation if field in Customer.model_fields else None
    return list(get_args(annotation)) if get_origin(annotation) is Literal else None


def check_two_value_columns(encoder):
    """Stop at startup if the model's two-value columns differ from what the API accepts."""
    for column, categories, dropped in zip(encoder.feature_names_in_, encoder.categories_, encoder.drop_idx_):
        if dropped is None:
            continue
        accepted = allowed_values(column)
        if accepted is None or sorted(accepted) != sorted(categories):
            raise RuntimeError(f"{column} is a two-value column in the model with values {list(categories)}, "
                               f"but the API accepts {accepted}.")


@asynccontextmanager
async def lifespan(app):
    path = Path(os.environ.get("CHURN_MODEL_PATH", DEFAULT_MODEL_PATH))
    if not path.exists():
        raise RuntimeError(f"Model file not found at {path}. Run python -m src.train first.")
    model = joblib.load(path)
    encoder = model.named_steps["preprocess"].named_transformers_["categorical"]
    check_two_value_columns(encoder)
    state["model"] = model
    state["known_categories"] = {
        column: set(categories) for column, categories in zip(encoder.feature_names_in_, encoder.categories_)
    }
    yield
    state.clear()


app = FastAPI(title="Churn retention API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    problems = []
    for error in exc.errors():
        problem = {"field": ".".join(str(part) for part in error["loc"] if part != "body"), "problem": error["msg"]}
        allowed = allowed_values(str(error["loc"][-1])) if error["type"] == "literal_error" else None
        if allowed:
            problem["allowed_values"] = allowed
        problems.append(problem)
    return JSONResponse(status_code=422, content={"error": "Invalid customer data", "problems": problems})


def to_frame(customers):
    return pd.DataFrame([c.model_dump(exclude={"customerID"}) for c in customers])


def unseen_categories(customer):
    return {
        column: value
        for column, value in customer.model_dump().items()
        if column in state["known_categories"] and value not in state["known_categories"][column]
    }


def unseen_warning(unseen):
    if not unseen:
        return []
    listed = ", ".join(f"{column}={value!r}" for column, value in unseen.items())
    return [
        f"Values not seen in training: {listed}. The model encodes an unknown value as none of the column's "
        "known values, a pattern it never saw in training. Treat this prediction as less reliable."
    ]


def predict(frame):
    with warnings.catch_warnings():
        # The encoder warns about unknown categories; the response reports them instead.
        warnings.filterwarnings("ignore", message=".*unknown categories.*")
        return state["model"].predict_proba(frame)[:, 1]


def recommendations(frame):
    probs = predict(frame)
    return best_offers(frame, probs)


def offer_details(row):
    offer = row["best_offer"]
    return {
        "name": offer,
        "description": OFFERS.at[offer, "description"],
        "works": round(float(OFFERS.at[offer, "works"]), 3),
        "cost": round(float(row["offer_cost"]), 2),
        "expected_value": round(float(row["expected_value"]), 2),
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict")
def predict_one(customer: Customer):
    prob = predict(to_frame([customer]))[0]
    return {"churn_probability": round(float(prob), 4), "warnings": unseen_warning(unseen_categories(customer))}


@app.post("/recommend")
def recommend_one(customer: Customer):
    row = recommendations(to_frame([customer])).iloc[0]
    return {
        "churn_probability": round(float(row["churn_prob"]), 4),
        "customer_value": round(float(row["customer_value"]), 2),
        "customer_value_months": VALUE_MONTHS,
        "best_offer": offer_details(row),
        "contact": bool(row["expected_value"] > 0),
        "simulated_fields": SIMULATED_FIELDS,
        "simulated_note": SIMULATED_NOTE,
        "warnings": unseen_warning(unseen_categories(customer)),
    }


@app.post("/rank")
def rank(request: RankRequest):
    recs = recommendations(to_frame(request.customers))
    chosen = plan_calls(recs, request.budget_calls)
    calls = []
    for order, (position, row) in enumerate(chosen.iterrows(), start=1):
        customer = request.customers[position]
        calls.append({
            "call_order": order,
            "position_in_request": int(position),
            "customerID": customer.customerID,
            "churn_probability": round(float(row["churn_prob"]), 4),
            "customer_value": round(float(row["customer_value"]), 2),
            "best_offer": offer_details(row),
            "warnings": unseen_warning(unseen_categories(customer)),
        })
    return {
        "customers_received": len(request.customers),
        "customers_with_positive_expected_value": int((recs["expected_value"] > 0).sum()),
        "budget_calls": request.budget_calls,
        "calls": calls,
        "simulated_fields": [f"calls[].{field}" for field in SIMULATED_FIELDS],
        "simulated_note": SIMULATED_NOTE,
    }
