"""Retention offers and the expected value of offering them.

The dataset has no offer-response data. Every acceptance rate and offer cost below
is a simulated assumption, chosen to be plausible, and must be replaced by results
from a real campaign or A/B test before any decision is based on it.
"""

import numpy as np
import pandas as pd

# Customer value: the revenue a customer brings over the next 12 months if they stay.
VALUE_MONTHS = 12

# SIMULATED ASSUMPTIONS. "works" is the probability that the offer keeps a customer
# who would otherwise churn. Costs are in the same units as MonthlyCharges.
OFFERS = pd.DataFrame(
    [
        {
            "offer": "contract_upgrade",
            "description": "15% off the monthly bill for 12 months when moving to a one-year contract",
            "eligible_if": "month-to-month contract",
            "works": 0.30,
            "fixed_cost": 0.0,
            "share_of_monthly_cost": 0.15 * 12,
        },
        {
            "offer": "service_bundle",
            "description": "Online security and tech support free for 6 months",
            "eligible_if": "has internet and lacks online security or tech support",
            "works": 0.25,
            "fixed_cost": 60.0,
            "share_of_monthly_cost": 0.0,
        },
        {
            "offer": "loyalty_credit",
            "description": "One-time 50 credit on the bill",
            "eligible_if": "every customer",
            "works": 0.15,
            "fixed_cost": 50.0,
            "share_of_monthly_cost": 0.0,
        },
        {
            "offer": "autopay_switch",
            "description": "One-time 20 credit for moving to automatic payment",
            "eligible_if": "pays by electronic or mailed check",
            "works": 0.10,
            "fixed_cost": 20.0,
            "share_of_monthly_cost": 0.0,
        },
    ]
).set_index("offer")


def customer_value(customers, months=VALUE_MONTHS):
    return customers["MonthlyCharges"] * months


def eligibility(customers):
    """One True/False column per offer."""
    has_internet = customers["InternetService"] != "No"
    return pd.DataFrame(
        {
            "contract_upgrade": customers["Contract"] == "Month-to-month",
            "service_bundle": has_internet & ((customers["OnlineSecurity"] == "No") | (customers["TechSupport"] == "No")),
            "loyalty_credit": pd.Series(True, index=customers.index),
            "autopay_switch": customers["PaymentMethod"].isin(["Electronic check", "Mailed check"]),
        },
        index=customers.index,
    )[OFFERS.index]


def offer_costs(customers, offers=OFFERS):
    monthly = customers["MonthlyCharges"].to_numpy()[:, None]
    costs = offers["fixed_cost"].to_numpy() + offers["share_of_monthly_cost"].to_numpy() * monthly
    return pd.DataFrame(costs, columns=offers.index, index=customers.index)


def expected_values(customers, churn_prob, offers=OFFERS, months=VALUE_MONTHS):
    """Expected value of each offer for each customer: P(churn) x value x P(works) - cost.

    Offers a customer is not eligible for get NaN.
    """
    value = customer_value(customers, months).to_numpy()[:, None]
    prob = np.asarray(churn_prob)[:, None]
    gain = prob * value * offers["works"].to_numpy()
    ev = pd.DataFrame(gain, columns=offers.index, index=customers.index) - offer_costs(customers, offers)
    return ev.where(eligibility(customers)[offers.index])


def best_offers(customers, churn_prob, offers=OFFERS, months=VALUE_MONTHS):
    """Best eligible offer per customer, with its expected value and cost."""
    ev = expected_values(customers, churn_prob, offers, months)
    best = ev.idxmax(axis=1)
    costs = offer_costs(customers, offers)
    return pd.DataFrame(
        {
            "churn_prob": np.asarray(churn_prob),
            "customer_value": customer_value(customers, months),
            "best_offer": best,
            "expected_value": ev.max(axis=1),
            "offer_cost": [costs.at[i, o] for i, o in best.items()],
        },
        index=customers.index,
    )


def plan_calls(recommendations, budget_calls):
    """Customers with positive expected value, highest first, up to the call budget."""
    positive = recommendations[recommendations["expected_value"] > 0]
    return positive.sort_values("expected_value", ascending=False).head(budget_calls)
