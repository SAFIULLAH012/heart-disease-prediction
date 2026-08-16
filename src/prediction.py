"""
prediction.py
-------------
Loads models/heart_disease_model.pkl (the single model selected in
model_training.py by cross-validated recall) and scores a new patient
record. This is the piece that turns a notebook experiment into
something you could actually put behind an API endpoint or the
Streamlit app in app/app.py.

Usage:
    python3 src/prediction.py

Edit the `new_patient` dict below to test different inputs, or import
`predict_risk()` into a Flask/FastAPI route or the Streamlit app.
"""

import joblib
import pandas as pd

from data_preprocessing import add_engineered_features


def predict_risk(patient: dict) -> dict:
    model = joblib.load("models/heart_disease_model.pkl")
    fill_values = joblib.load("models/fill_values.joblib")

    df = pd.DataFrame([patient])

    # apply the same imputation used at training time (for any missing fields)
    for col, val in fill_values.items():
        if col not in df.columns or pd.isna(df[col]).any():
            df[col] = df.get(col, pd.Series([val]))
            df[col] = df[col].fillna(val)

    df = add_engineered_features(df)

    # ensure column order matches training data
    _, X_test, _, _ = joblib.load("models/train_test_data.joblib")
    df = df[X_test.columns]

    proba = model.predict_proba(df)[0, 1]
    prediction = int(proba >= 0.5)

    return {
        "predicted_class": prediction,
        "chd_probability": round(float(proba), 4),
        "risk_band": (
            "high" if proba >= 0.3 else "moderate" if proba >= 0.15 else "low"
        ),
    }


if __name__ == "__main__":
    # Example: a 58-year-old male smoker with elevated blood pressure
    new_patient = {
        "male": 1,
        "age": 58,
        "education": 2,
        "currentSmoker": 1,
        "cigsPerDay": 15,
        "BPMeds": 0,
        "prevalentStroke": 0,
        "prevalentHyp": 1,
        "diabetes": 0,
        "totChol": 240,
        "sysBP": 148,
        "diaBP": 92,
        "BMI": 29.5,
        "heartRate": 78,
        "glucose": 90,
    }

    result = predict_risk(new_patient)
    print("Input patient record:")
    for k, v in new_patient.items():
        print(f"  {k}: {v}")
    print("\nPrediction:")
    for k, v in result.items():
        print(f"  {k}: {v}")
