"""Rebuild the final churn model from notebook 04 and save it to models/churn_model.joblib.

Run from the project root:
    python -m src.train

The settings below are the best of the 50 tried by RandomizedSearchCV in notebook 04,
section 5, copied at full precision so the search does not have to run again.
"""

from pathlib import Path

import joblib
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data import RANDOM_STATE, load_split

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_model.joblib"
NOTEBOOK_04_TEST_PR_AUC = 0.665

BEST_PARAMS = {
    "n_estimators": 662,
    "learning_rate": 0.006559212385459777,
    "num_leaves": 13,
    "min_child_samples": 71,
    "subsample": 0.836965827544817,
    "subsample_freq": 1,
    "colsample_bytree": 0.6163856702151521,
    "reg_lambda": 0.34890188454913873,
}


def build_pipeline(X_train):
    categorical_cols = X_train.select_dtypes(include="str").columns.tolist()
    numeric_cols = X_train.select_dtypes(include="number").columns.tolist()
    preprocess = ColumnTransformer(transformers=[
        ("numeric", "passthrough", numeric_cols),
        ("categorical", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), categorical_cols),
    ])
    # n_jobs=1 keeps the trees identical from run to run.
    model = LGBMClassifier(random_state=RANDOM_STATE, n_jobs=1, verbose=-1, **BEST_PARAMS)
    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def main():
    X_train, X_test, y_train, y_test = load_split()
    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)

    pr_auc = average_precision_score(y_test, pipeline.predict_proba(X_test)[:, 1])
    print(f"Training customers: {len(X_train)}, test customers: {len(X_test)}")
    print(f"Test PR-AUC: {pr_auc:.3f} (notebook 04: {NOTEBOOK_04_TEST_PR_AUC:.3f})")
    if round(pr_auc, 3) != NOTEBOOK_04_TEST_PR_AUC:
        raise SystemExit("The rebuilt model does not reproduce notebook 04. Model not saved.")
    print("The rebuilt model reproduces notebook 04.")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved to {MODEL_PATH.relative_to(MODEL_PATH.parent.parent).as_posix()}")


if __name__ == "__main__":
    main()
