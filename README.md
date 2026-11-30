# Telecom Customer Churn Prediction and Retention Offers

[![tests](https://github.com/mohammadhamayel23/telecom-churn-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/mohammadhamayel23/telecom-churn-prediction/actions/workflows/tests.yml)

I built this project to estimate which telecom customers are likely to leave, choose a retention offer for each one, and estimate how much revenue a calling campaign could protect. It uses the public IBM Telco Customer Churn dataset (7,043 customers). The work is in seven notebooks, a small Python package in `src/`, a FastAPI service and a Streamlit dashboard, all of which run locally.

The dataset has no record of offers or how customers responded to them. Every offer acceptance rate and offer cost in this project is a simulated assumption, and every number that depends on them is labeled simulated.

![One-page overview: the system, what the simulation found, and the call list](docs/overview.png)

## Summary

Contract type and tenure drive churn. Month-to-month customers churn at 42.7%, against 2.8% on two year contracts, and customers in their first 6 months churn at 52.9%. A tuned LightGBM model ranks churners better than a logistic regression baseline (PR-AUC 0.665 against 0.634 on 1,409 test customers), but the gain is small and the two models tie in the top 10%. In a simulated campaign, ranking customers by the model beats random targeting under every assumption I tested, and the program loses money if offers work less than about 0.46 times as often as assumed.

## The problem and the approach

A retention team has a limited number of calls. Calling the customers most likely to churn is a start, but a customer can be very likely to leave and still be worth little, and an offer costs money whether or not it works. I split the problem into three steps.

1. Churn probability. A LightGBM model, tuned with cross validation on the training set only, gives each customer a probability of churning (notebooks 02 to 04).
2. Customer value and offer choice. Customer value is 12 months of the customer's current monthly charge. For each eligible offer I compute

   ```
   expected value = churn probability x customer value x P(offer works) - offer cost
   ```

   and keep the offer with the highest expected value. Customers whose best expected value is 0 or below get no call. The four offers and their rates and costs are in `src/offers.py` and are simulated (notebook 06).
3. Revenue estimate. A Monte Carlo simulation on the test set uses the real churn outcomes and draws whether each offer works, then compares no action, random targeting, churn probability ranking and expected value ranking at several call budgets, and tests how far the assumptions can move before the program loses money (notebook 07).

The data is split 80/20 (5,634 training and 1,409 test customers), stratified on churn with `random_state=42`, before anything is fitted. The split lives in `src/data.py` so every notebook and script uses the same customers.

## Results

All numbers are measured on the 1,409 test customers, 374 of whom churned (26.5%). Model choices were made with 5 fold cross validation on the training set only. Source: notebook 04.

| Metric | Logistic regression baseline | LightGBM, tuned (final) | Reference |
|---|---|---|---|
| PR-AUC | 0.634 | 0.665 | 0.265 (random ranking) |
| Lift in top 10% (140 customers) | 2.83 | 2.83 | 1.0 (random targeting) |
| Recall at 0.5 | 56.1% | 52.9% | 0% for always predicting "stayed" |
| Precision at 0.5 | 65.8% | 67.3% | |
| Brier score (lower is better) | 0.1381 | 0.1343 | |

The gain from LightGBM is small. Its test PR-AUC is 0.031 higher than the baseline, with a 95% bootstrap interval from 0.012 to 0.052, and in cross validation the gap was only 0.010 (0.672 against 0.662). In the top 10% the two models are tied: 75% of the 140 highest ranked customers churned for both. LightGBM flags fewer customers at the 0.5 cut-off, so it finds about 12 fewer churners and wastes fewer offers. That cut-off was never tuned for either model.

With default settings LightGBM was worse than the baseline, at a cross validated PR-AUC of 0.645 against 0.662. It only moved ahead after a random search over 50 settings.

To make the comparison fair I also tuned the baseline, searching 21 values of the regularization strength `C` from 0.001 to 100. The search picked `C=1`, the default, so the tuned baseline is the same model with identical test probabilities and the table above does not change.

I checked calibration because the expected value formula multiplies by the probability. Both models were already close to calibrated. Sigmoid and isotonic calibration improved the cross validated Brier score by at most 0.0003, against a spread of 0.005 between folds, so I kept the uncalibrated LightGBM.

## What drives churn

Notebook 05 explains the final model with SHAP on the 1,409 test customers. Contract type has the largest effect (mean absolute SHAP 0.790 in log odds), followed by tenure (0.305), online security (0.258), internet type (0.241), monthly charges (0.190) and tech support (0.179). Gender (0.011) and partner (0.001) carry almost no weight.

The model learned the same patterns I found in the raw data in notebook 01:

| Driver | Effect in the model (mean SHAP, test set) | Churn rate in the data |
|---|---|---|
| Month-to-month contract | +0.813 | 42.7%, against 2.8% for two year contracts (notebook 01) |
| Tenure of 0 to 6 months | +0.534 | 52.9%, against 9.5% after 4 years (notebook 01) |
| Fiber optic internet | +0.274 | 42.1% (training set) |
| No online security | +0.254 | 41.9% (training set) |
| Electronic check payment | +0.203 | 45.7% (training set) |

The customers the model sees as riskiest are new, on month-to-month contracts, on fiber optic internet without security or support add-ons, and pay by electronic check. These drivers are where the four offers in notebook 06 come from. SHAP describes what the model does. It does not show that changing a contract would cause a customer to stay.

## Business simulation

Source: notebooks 06 and 07. Churn outcomes, monthly charges and model probabilities are real. Offer acceptance rates and costs are simulated assumptions, so every value below that depends on them is simulated. The 374 test churners pay 326,579 over 12 months, which is the real revenue at risk and the upper limit on what any program could protect here.

Under the base assumptions, 558 of the 1,409 test customers have a positive expected value and 476 of them get the service bundle as their best offer (simulated).

Net value at 500 calls (revenue protected minus offer cost), mean of 1,000 simulated repetitions with the 95% interval:

| Strategy | Net value, base assumptions (simulated) | 95% interval (simulated) | Range over one-at-a-time changes to acceptance, cost and horizon (simulated) |
|---|---|---|---|
| No action | 0 | | 0 |
| Random targeting | 4,116 | -4,613 to 13,738 | -18,127 to 30,474 |
| Churn probability ranking | 34,226 | 20,893 to 48,499 | 3,219 to 96,240 |
| Expected value ranking | 34,934 | 21,183 to 49,797 | 2,925 to 98,952 |

Ranking customers by the model beat random targeting under every assumption I tested. Churn probability ranking was above random targeting in every one-at-a-time scenario. Expected value ranking came out ahead of random targeting in at least 98.9% of repetitions at every budget from 50 to 750 calls, by 7,384 to 30,818 on average (simulated). Its advantage never flipped when I scaled acceptance or cost anywhere from 0.3 to 3 times the assumed values.

Expected value ranking and churn probability ranking cannot be told apart at 500 calls. The two lists share 437 of 500 customers. The mean gap is 708 with a 95% interval from -3,080 to 4,814 (simulated), and when I bootstrap the test customers it is 755 with an interval from -1,165 to 2,881 (simulated). Both intervals include 0.

The program loses money if offers work much worse than assumed. At 500 calls, with base costs and the 12 month horizon, expected value ranking breaks even when every offer works 0.46 times as often as assumed (95% interval 0.32 to 0.64, simulated). At that point the service bundle keeps 11.5% of churners instead of the assumed 25%. Random targeting needs 0.85 times the assumed rates (interval 0.57 to 1.19, simulated). Combined changes also push the ranked program below 0: acceptance at 0.5 times with costs at 1.25 times gives -4,246, and acceptance at 0.9 times with costs at 2 times gives -532 (simulated).

## What I would take from this

Under the simulated assumptions, a team with about 500 calls should work down the expected value list. It would have no reason to call past the 558 customers with a positive expected value, because for everyone below them the offer is expected to cost more than it saves. At this budget, calling in order of churn probability gives about the same result, so a team that wants a simpler rule loses little. The assumptions are the weak point. The program stops paying if offers work about half as well as I assumed, so a real team should first run a small campaign with a randomly held out control group and replace the numbers in `src/offers.py` with what it measures.

## Dashboard

Run `streamlit run src/dashboard.py` to see these. The churn outcomes, monthly charges and model probabilities are real, and everything that depends on offer acceptance or cost is simulated.

![Net value by number of calls for the 1,409 test customers. Expected value ranking and churn probability ranking rise together to about 35,000 at 500 calls, random targeting stays far below, and the shaded bands show the 95% interval (simulated).](docs/dashboard_net_value.png)

Net value by number of calls for the four strategies, with the 95% interval as a band. The dotted line marks the selected budget of 500 calls.

![Mean net value at 500 calls as every offer's acceptance rate is scaled from 0 to 2 times the assumed rate. The ranked strategies cross zero at about 0.46 and random targeting at about 0.85 (simulated).](docs/dashboard_acceptance_test.png)

Mean net value at 500 calls as every offer's acceptance rate is scaled. The ranked strategies cross zero at about 0.46 times the assumed rate, and random targeting at about 0.85.

![Agent view of the dashboard: a call list with customer, churn probability, customer value, best offer, simulated offer cost and expected value.](docs/dashboard_call_list.png)

The agent view lists the customers with a positive expected value in call order, with the offer and its simulated cost.

## Architecture

![C4 container diagram. The retention team uses a Streamlit dashboard, and a hypothetical client system calls a FastAPI scoring API. Both load a LightGBM model file that a training script builds from the Telco CSV. The dashboard also reads the CSV for the test set.](docs/architecture.svg)

The dashboard and the API both load the same saved model. The dashboard does not call the API, so it runs on its own for a local demo, and the API is there for other systems. The training script refuses to save a model unless it reproduces the test PR-AUC from notebook 04. All offer assumptions sit in `src/offers.py`, so real campaign data would replace one file.

| Part | What it does |
|---|---|
| `src/data.py` | Loads the CSV, sets the 11 blank `TotalCharges` values to 0, checks the data against `src/schema.py`, and makes the stratified 80/20 split with `random_state=42` |
| `src/schema.py` | Pandera schema for the CSV after the `TotalCharges` fix: column types, the allowed values of every text column, `tenure` from 0 to 72, `MonthlyCharges` above 0 and `TotalCharges` of 0 or more. All 7,043 rows pass |
| `src/train.py` | Rebuilds the tuned LightGBM pipeline from notebook 04, checks that it reproduces the test PR-AUC of 0.665, saves it to `models/churn_model.joblib` and logs the run to MLflow in `mlruns/` |
| `src/offers.py` | The four offers with their simulated acceptance rates and costs, eligibility rules, expected value and the call list |
| `src/simulation.py` | The Monte Carlo from notebook 07: net value by number of calls and the break-even acceptance |
| `src/api.py` | FastAPI service with `/health`, `/predict`, `/recommend` and `/rank`. It validates input and labels the simulated fields in every response |
| `src/dashboard.py` | Streamlit dashboard with an executive view (simulated net value and break-even) and an agent view (who to call and with which offer) |

## How to run

I used Python 3.12 on Windows. Run every command from the project root.

1. Clone the repository.

   ```
   git clone https://github.com/mohammadhamayel23/telecom-churn-prediction.git
   cd telecom-churn-prediction
   ```

2. Create and activate a virtual environment.

   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```

   On Mac or Linux use `source .venv/bin/activate`.

3. Install the requirements.

   ```
   pip install -r requirements.txt
   ```

4. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and save it as `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`. The data is not stored in this repository.

5. Train and save the model.

   ```
   python -m src.train
   ```

   It worked if it prints `Test PR-AUC: 0.665 (notebook 04: 0.665)` and `Saved to models/churn_model.joblib`. If the PR-AUC differs, the script stops without saving.

   Each run also logs its parameters, the test PR-AUC and the saved model to `mlruns/` with MLflow. To view the runs, start `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db` and open http://127.0.0.1:5000.

6. Start the API.

   ```
   uvicorn src.api:app
   ```

   It worked if http://127.0.0.1:8000/health returns `{"status":"ok","model_loaded":true}`. The interactive docs are at http://127.0.0.1:8000/docs.

7. Start the dashboard in a second terminal.

   ```
   streamlit run src/dashboard.py
   ```

   It worked if http://localhost:8501 shows "Retention program value on the test set" with expected value ranking at 34,934 (simulated) for 500 calls.

8. Run the tests.

   ```
   pytest
   ```

   It worked if it reports 33 passed. The 16 API tests are skipped if `models/churn_model.joblib` is missing, so run step 5 first. The schema tests use three hand-written test customers, plus one test that checks every row of the real CSV and is skipped if the CSV is missing.

   GitHub Actions runs pytest on Python 3.12 on every push and pull request (`.github/workflows/tests.yml`). The dataset and the model are not in the repository, so the API tests and the real CSV test are skipped in CI, and pytest reports 16 passed and 17 skipped. The CI run checks that the requirements install on Linux and that `src/api.py` imports. It also runs the schema tests on the hand-written rows. It does not test any predictions.

9. Run the API in Docker instead of step 6, if you prefer. The image installs only the packages the API needs, from `requirements-api.txt`. They are pinned to the same versions as `requirements.txt` except python-dateutil, which is 4.0.0 in the image because the API does not use MLflow. The model is not in the image, so train it first (step 5) and mount `models/` when you start the container.

   ```
   docker build -t churn-api .
   docker run --rm -p 8000:8000 -v "${PWD}/models:/app/models:ro" churn-api
   ```

   These are PowerShell commands. On Mac or Linux use `-v "$(pwd)/models:/app/models:ro"`. It worked if http://127.0.0.1:8000/health returns `{"status":"ok","model_loaded":true}`. Without the mount the container stops at startup with `Model file not found at /app/models/churn_model.joblib`. On my machine `docker image ls` reports the image at 701 MB.

## Project structure

```
telecom-churn-prediction/
    .github/workflows/tests.yml     Installs the requirements and runs pytest in CI
    .streamlit/config.toml          Serves the dashboard on localhost only
    .dockerignore                   Keeps everything except the API files out of the image
    data/                           The CSV goes here (not committed)
    docs/architecture.svg           C4 container diagram of the running system
    docs/dashboard_*.png            Screenshots of the dashboard used in this README
    docs/overview.png               One-page overview image at the top of this README
    mlruns/                         MLflow runs, created by python -m src.train (not committed)
    models/                         Created by python -m src.train (not committed)
    notebooks/
        01_explore_data.ipynb       Churn rates by contract and tenure, data quality fix
        02_prepare_data.ipynb       Cleaning, encoding, scaling and the train/test split
        03_baseline_model.ipynb     Logistic regression baseline in a scikit-learn Pipeline
        04_lightgbm_model.ipynb     LightGBM tuning, comparison with the baseline, calibration
        05_explainability.ipynb     SHAP drivers compared with notebook 01
        06_next_best_offer.ipynb    Customer value, best offer and the 500 call list (simulated)
        07_business_value.ipynb     Monte Carlo, sensitivity and break-even (simulated)
    sql/                            Churn breakdowns in SQL; run python sql/run_queries.py
    src/
        __init__.py
        data.py
        schema.py
        train.py
        offers.py
        simulation.py
        api.py
        dashboard.py
    tests/
        test_api.py
        test_schema.py
    Dockerfile                      Serves src/api.py with Uvicorn on port 8000
    pytest.ini
    requirements.txt
    requirements-api.txt            Only the packages the API image needs
    README.md
```

## Limits and assumptions

- The dataset describes postpaid subscribers. Markets like Jordan are mostly prepaid, where churn means a customer stops recharging. Using this approach there would need a new churn definition and new data.
- The customers are individual consumers (B2C). Business accounts (B2B) and partner channels (B2B2C) would need their own data and their own definition of churn, such as a company not renewing its contract.
- There is no real offer response data. The acceptance rates and costs in `src/offers.py` are my own guesses, and the offer mix (mostly the service bundle) follows directly from them. Only a campaign with a randomly held out control group can replace them.
- All values are revenue, measured as 12 months of the current monthly charge. The dataset has no cost data, so profit is unknown. A saved customer is assumed to stay the full 12 months at the same charge.
- The data is one snapshot. `Churn` records whether a customer left at one point in time, and the model cannot learn from changes in behavior.
- The test set is small: 1,409 customers with 374 churners. The gap between the two ranking methods comes from a few dozen customers and is inside test set noise. The Monte Carlo and bootstrap intervals each cover one source of uncertainty, and I did not combine them.
- Under the simulated assumptions the program can lose money. The ranked strategies break even at about 0.46 times the assumed acceptance, and random targeting at 0.85 times.
- The tuned LightGBM beats the baseline by a small margin (PR-AUC 0.665 against 0.634) and ties it in the top 10%. With default settings it was worse.
- Some churners look completely safe to the model. The lowest scored churner in the test set got a predicted probability of 1.8%, and nothing in the 19 features hinted that they would leave.

## Roadmap

- [x] Exploratory data analysis and the `TotalCharges` fix
- [x] Data preparation and a reusable scikit-learn pipeline
- [x] Logistic regression baseline
- [x] LightGBM with tuning and a calibration check
- [x] SHAP explainability
- [x] Next best offer engine with simulated offers
- [x] Business value simulation
- [x] FastAPI service with tests
- [x] Streamlit dashboard
- [x] Data validation with Pandera
- [x] Experiment tracking with MLflow
- [x] Docker image
- [x] CI that runs the tests on every push
- [ ] Prepaid extension, with churn defined as no recharge for 30 days or more

## Tech stack

Used: Python 3.12, pandas, NumPy, SciPy, scikit-learn, LightGBM, SHAP, matplotlib, joblib, FastAPI, Pydantic, Uvicorn, Streamlit, pytest, Jupyter, Docker, MLflow, Pandera, GitHub Actions.
