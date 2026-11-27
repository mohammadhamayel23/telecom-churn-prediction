"""Monte Carlo of the retention program on the test set, the same method as notebook 07.

Real: who churned (the Churn column), monthly charges and model probabilities.
Simulated: whether an offer works (a random draw with the rate from src/offers.py) and its cost.
A called customer adds revenue only if they really churned and the offer worked. Every called
customer costs their offer.
"""

import numpy as np
import pandas as pd

from src.data import RANDOM_STATE
from src.offers import OFFERS, VALUE_MONTHS, plan_calls

N_REPS = 1000
STRATEGIES = ["Expected value ranking", "Churn probability ranking", "Random targeting"]
ACCEPTANCE_GRID = np.round(np.arange(0.0, 2.001, 0.01), 2)


def draws(n_customers, n_reps=N_REPS, seed=RANDOM_STATE):
    """Shared random numbers, drawn in the same order as notebook 07 so the results match."""
    rng = np.random.default_rng(seed)
    uniforms = rng.random((n_reps, n_customers))
    random_orders = np.argsort(rng.random((n_reps, n_customers)), axis=1)
    return uniforms, random_orders


def call_orders(plan, churn_prob):
    """Positions of customers in calling order. Expected value ranking stops at the last positive one."""
    positions = pd.Series(np.arange(len(plan)), index=plan.index)
    return {
        "Expected value ranking": positions[plan_calls(plan, len(plan)).index].to_numpy(),
        "Churn probability ranking": np.argsort(-np.asarray(churn_prob), kind="stable"),
    }


def _inputs(plan, churned, monthly, months):
    works = OFFERS["works"].reindex(plan["best_offer"]).to_numpy()
    value_if_saved = np.asarray(churned) * np.asarray(monthly) * months
    return works, value_if_saved, plan["offer_cost"].to_numpy()


def net_value_curves(plan, churned, monthly, churn_prob, months=VALUE_MONTHS):
    """Net value after each call, one row per repetition, for every strategy (simulated)."""
    uniforms, random_orders = draws(len(plan))
    works, value_if_saved, cost = _inputs(plan, churned, monthly, months)
    net = (uniforms < works) * value_if_saved - cost
    curves = {name: net[:, order].cumsum(axis=1) for name, order in call_orders(plan, churn_prob).items()}
    curves["Random targeting"] = np.take_along_axis(net, random_orders, axis=1).cumsum(axis=1)
    return curves


def summarize_curves(curves):
    rows = []
    for name, curve in curves.items():
        low, high = np.percentile(curve, [2.5, 97.5], axis=0)
        rows.append(pd.DataFrame({
            "calls": np.arange(1, curve.shape[1] + 1),
            "strategy": name,
            "mean": curve.mean(axis=0),
            "low": low,
            "high": high,
        }))
    return pd.concat(rows, ignore_index=True)


def net_by_acceptance(plan, churned, monthly, churn_prob, budget, grid=ACCEPTANCE_GRID, months=VALUE_MONTHS):
    """Net value per repetition at one budget, with every offer's rate scaled by each grid value.

    Returns {strategy: array of shape (len(grid), N_REPS)}.
    """
    uniforms, random_orders = draws(len(plan))
    works, value_if_saved, cost = _inputs(plan, churned, monthly, months)
    chosen = {name: np.broadcast_to(order[:budget], (N_REPS, len(order[:budget])))
              for name, order in call_orders(plan, churn_prob).items()}
    chosen["Random targeting"] = random_orders[:, :budget]

    results = {}
    for name, idx in chosen.items():
        u = np.take_along_axis(uniforms, idx, axis=1)
        w = works[idx]
        v = value_if_saved[idx]
        spent = cost[idx].sum(axis=1)
        # Only real churners can add revenue, so the others are dropped before the grid loop.
        keep = v > 0
        u, w, v = u[keep].reshape(-1), w[keep].reshape(-1), v[keep].reshape(-1)
        rep = np.repeat(np.arange(N_REPS), keep.sum(axis=1))
        results[name] = np.array([
            np.bincount(rep, weights=v * (u < np.minimum(w * s, 1.0)), minlength=N_REPS) - spent for s in grid
        ])
    return results


def break_even(nets, grid=ACCEPTANCE_GRID):
    """Lowest acceptance scale with positive mean net value, and its 95% interval over repetitions."""
    rows = []
    for name, net in nets.items():
        mean_positive = net.mean(axis=1) > 0
        above = net > 0
        per_rep = np.where(above.any(axis=0), grid[above.argmax(axis=0)], np.nan)
        low, high = np.nanpercentile(per_rep, [2.5, 97.5])
        rows.append({
            "strategy": name,
            "break_even": grid[mean_positive.argmax()] if mean_positive.any() else np.nan,
            "low": low,
            "high": high,
        })
    return pd.DataFrame(rows).set_index("strategy")
