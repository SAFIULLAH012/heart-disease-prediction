
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_preprocessing import TARGET, load_data, add_engineered_features, split_data, preprocess

warnings.filterwarnings("ignore")

RANDOM_STATE = 42


def build_models() -> dict:
    """Returns a dict of {name: sklearn estimator/pipeline}."""
    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE
            )),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300,
            max_depth=4,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }
    return models


def cross_validate_models(X_train, y_train, models: dict) -> pd.DataFrame:
    """
    5-fold stratified CV on the TRAINING set only. This is how you should
    compare models BEFORE ever touching the test set. The test set gets
    used exactly once, at the end, on the single model you've chosen.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        row = {"model": name}
        for metric in scoring:
            row[metric] = scores[f"test_{metric}"].mean()
            row[f"{metric}_std"] = scores[f"test_{metric}"].std()
        rows.append(row)

    return pd.DataFrame(rows).set_index("model").sort_values("recall", ascending=False)


def fit_final_models(X_train, y_train, models: dict) -> dict:
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
    return fitted


if __name__ == "__main__":
    print("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, fill_values = preprocess("data/raw/framingham.csv")

    print("\nBuilding models...")
    models = build_models()

    print("Running 5-fold stratified cross-validation on TRAIN set...\n")
    cv_results = cross_validate_models(X_train, y_train, models)
    pd.set_option("display.width", 120)
    pd.set_option("display.max_columns", None)
    print(cv_results[["accuracy", "precision", "recall", "f1", "roc_auc"]].round(4))

    print("\nFitting final models on full training set...")
    fitted = fit_final_models(X_train, y_train, models)

    joblib.dump(fitted, "models/fitted_models.joblib")
    joblib.dump(fill_values, "models/fill_values.joblib")
    joblib.dump((X_train, X_test, y_train, y_test), "models/train_test_data.joblib")
    cv_results.to_csv("reports/cv_results.csv")

    # Deploy artifact: the single model that wins on CV recall/ROC-AUC.
    # Picked here, from CV results, NOT from test-set performance — the test
    # set is only touched once, in model_evaluation.py, after this choice
    # is already locked in.
    best_name = cv_results["recall"].idxmax()
    joblib.dump(fitted[best_name], "models/heart_disease_model.pkl")
    print(f"\nSaved fitted models dict to models/fitted_models.joblib")
    print(f"Saved deploy-ready best model ('{best_name}') to models/heart_disease_model.pkl")
    print("Saved CV results to reports/cv_results.csv")
