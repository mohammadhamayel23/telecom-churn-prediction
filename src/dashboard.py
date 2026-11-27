"""Retention dashboard with an executive view and an agent view.

Run from the project root:
    streamlit run src/dashboard.py

Needs data/WA_Fn-UseC_-Telco-Customer-Churn.csv (not in the repository) and
models/churn_model.joblib (build it with python -m src.train).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.data import DATA_PATH, load_raw, split, clean
from src.offers import OFFERS, VALUE_MONTHS, best_offers, plan_calls
from src.simulation import N_REPS, STRATEGIES, ACCEPTANCE_GRID, break_even, net_by_acceptance, net_value_curves, summarize_curves
from src.train import MODEL_PATH

COLORS = {"Expected value ranking": "tab:blue", "Churn probability ranking": "tab:orange", "Random targeting": "tab:gray"}

LIMITS = """
The dataset has no record of offers or how customers responded. Offer acceptance rates and offer costs
are simulated assumptions, so every revenue protected, cost, net value and expected value on this page is simulated.

The values are revenue (12 months of the current monthly charge), not profit. The dataset has no cost data.

Everything is measured on one test set of 1,409 customers, 374 of whom churned. The 95% intervals cover the
luck of which offers work, not the luck of which customers ended up in the test set.

There is no real campaign data and no control group. A saved customer is assumed to stay for the whole
12 months at the same charge.
"""

st.set_page_config(page_title="Retention dashboard", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_test_set():
    raw = load_raw()
    X_train, X_test, y_train, y_test = split(clean(raw))
    customer_ids = raw.loc[X_test.index, "customerID"]
    return X_test, y_test, customer_ids


@st.cache_data
def scored_test_set():
    X_test, y_test, customer_ids = load_test_set()
    churn_prob = load_model().predict_proba(X_test)[:, 1]
    plan = best_offers(X_test, churn_prob)
    plan.insert(0, "customerID", customer_ids)
    return X_test, y_test, churn_prob, plan


@st.cache_data
def curve_summary():
    X_test, y_test, churn_prob, plan = scored_test_set()
    return summarize_curves(net_value_curves(plan, y_test, X_test["MonthlyCharges"], churn_prob))


@st.cache_data
def acceptance_sweep(budget):
    X_test, y_test, churn_prob, plan = scored_test_set()
    nets = net_by_acceptance(plan, y_test, X_test["MonthlyCharges"], churn_prob, budget)
    means = pd.DataFrame({name: net.mean(axis=1) for name, net in nets.items()}, index=ACCEPTANCE_GRID)
    return means, break_even(nets)


def money(x):
    return f"{x:,.0f}"


def check_inputs():
    if not DATA_PATH.exists():
        st.error(
            "The dataset is missing. Download the IBM Telco Customer Churn CSV and save it as "
            "data/WA_Fn-UseC_-Telco-Customer-Churn.csv in the project folder. The data is not stored in the repository."
        )
        st.stop()
    if not MODEL_PATH.exists():
        st.error("The model file models/churn_model.joblib is missing. Build it with: python -m src.train")
        st.stop()


def executive_view():
    st.title("Retention program value on the test set")
    st.write(
        "Real: who churned among the 1,409 test customers, their monthly charges and the model's churn probabilities. "
        f"Simulated: whether an offer works and what it costs. Each point is the mean of {N_REPS:,} simulated "
        "repetitions with a fixed seed, and the band is the 95% interval."
    )

    summary = curve_summary()
    max_calls = int(summary["calls"].max())
    budget = st.slider("Number of calls", min_value=10, max_value=max_calls, value=500, step=10)

    at_budget = summary[summary["calls"] == budget].set_index("strategy")
    n_positive = int(summary.loc[summary["strategy"] == "Expected value ranking", "calls"].max())
    st.caption(f"Net value at {budget} calls (simulated)")
    columns = st.columns(4)
    columns[0].metric("No action", "0")
    for column, name in zip(columns[1:], STRATEGIES):
        if name in at_budget.index:
            row = at_budget.loc[name]
            column.metric(name, money(row["mean"]))
            column.caption(f"95% interval {money(row['low'])} to {money(row['high'])} (simulated)")
        else:
            row = summary[summary["strategy"] == name].iloc[-1]
            column.metric(name, money(row["mean"]))
            column.caption(f"Stops at {n_positive} calls, the customers with a positive expected value (simulated)")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name in STRATEGIES:
        part = summary[summary["strategy"] == name]
        ax.plot(part["calls"], part["mean"], color=COLORS[name], label=name)
        ax.fill_between(part["calls"], part["low"], part["high"], color=COLORS[name], alpha=0.2)
    ax.axhline(0, color="black", linewidth=1, label="No action")
    ax.axvline(budget, color="black", linestyle=":", label=f"Selected budget ({budget} calls)")
    ax.set_title("Net value by number of calls, 1,409 test customers (simulated acceptance and costs)")
    ax.set_xlabel("Calls made")
    ax.set_ylabel("Revenue protected minus offer cost (simulated)")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader(f"How low can acceptance fall at {budget} calls? (simulated)")
    means, table = acceptance_sweep(budget)

    fig, ax = plt.subplots(figsize=(9, 4))
    for name in STRATEGIES:
        ax.plot(means.index, means[name], color=COLORS[name], label=name)
        if not np.isnan(table.at[name, "break_even"]):
            ax.axvline(table.at[name, "break_even"], color=COLORS[name], linestyle=":")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title(f"Mean net value at {budget} calls as every offer's acceptance rate is scaled (simulated)")
    ax.set_xlabel("Acceptance rate (times the assumed rate in src/offers.py)")
    ax.set_ylabel("Revenue protected minus offer cost (simulated)")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    shown = pd.DataFrame({
        "Break even acceptance scale (simulated)": table["break_even"].map(lambda x: f"{x:.2f}"),
        "95% interval (simulated)": [f"{low:.2f} to {high:.2f}" for low, high in zip(table["low"], table["high"])],
        "Service bundle rate at break even (simulated)": (table["break_even"] * OFFERS.at["service_bundle", "works"]).map(lambda x: f"{x:.3f}"),
    })
    shown.index.name = "Strategy"
    st.dataframe(shown)

    ev, random = table.at["Expected value ranking", "break_even"], table.at["Random targeting", "break_even"]
    st.write(
        f"At {budget} calls, expected value ranking loses money on average if every offer works less than "
        f"{ev:.2f} times as often as assumed (simulated). Random targeting needs {random:.2f} times the assumed rates. "
        "Below the break even point the program costs more than it protects. Costs and the 12 month horizon "
        "are held at their assumed values here."
    )


def agent_view():
    st.title("Who to call")
    X_test, y_test, churn_prob, plan = scored_test_set()
    n_positive = int((plan["expected_value"] > 0).sum())
    st.write(
        f"The 1,409 test customers, ranked by expected value. Only the {n_positive} customers with a positive "
        "expected value (simulated) are listed: for the others the offer is expected to cost more than it saves. "
        f"Churn probability comes from the model and customer value is {VALUE_MONTHS} months of the real monthly charge. "
        "Offer cost and expected value are simulated."
    )
    budget = st.number_input("Call budget", min_value=1, max_value=len(plan), value=100, step=10)
    calls = plan_calls(plan, int(budget))

    table = pd.DataFrame({
        "Call order": np.arange(1, len(calls) + 1),
        "Customer": calls["customerID"].to_numpy(),
        "Churn probability (model)": calls["churn_prob"].round(3).to_numpy(),
        "Customer value, 12 months": calls["customer_value"].round(2).to_numpy(),
        "Best offer": calls["best_offer"].map(OFFERS["description"]).to_numpy(),
        "Offer cost (simulated)": calls["offer_cost"].round(2).to_numpy(),
        "Expected value (simulated)": calls["expected_value"].round(2).to_numpy(),
    })
    if budget > n_positive:
        st.info(f"The budget is larger than the {n_positive} customers worth an offer, so the list stops at {n_positive}.")
    st.write(
        f"{len(calls)} calls, total expected value {money(calls['expected_value'].sum())} (simulated), "
        f"total offer cost {money(calls['offer_cost'].sum())} (simulated)."
    )
    st.dataframe(table, hide_index=True, width="stretch")


check_inputs()
view = st.sidebar.radio("View", ["Executive view", "Agent view"])
st.sidebar.caption("Offer rates, offer costs and every value that depends on them are simulated.")
if view == "Executive view":
    executive_view()
else:
    agent_view()
st.subheader("Limits")
st.info(LIMITS)
