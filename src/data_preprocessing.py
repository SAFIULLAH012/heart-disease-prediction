
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

TARGET = "TenYearCHD"
MEDIAN_IMPUTE_COLS = ["cigsPerDay", "totChol", "BMI", "heartRate", "glucose"]
MODE_IMPUTE_COLS = ["education", "BPMeds"]

def load_data(path):
    df = pd.read_csv(path)
    return df


def add_engineered_features(df):
    df = df.copy()
    df["pulse_pressure"] = df["sysBP"] - df["diaBP"]
    df["MAP"] = df["diaBP"] + (df["pulse_pressure"] / 3)
    return df


def split_data(df,test_size=0.2, random_state=42):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


def fit_imputers(X_train):
    fill_values = {}
    for col in MEDIAN_IMPUTE_COLS:
        fill_values[col] = X_train[col].median()
    for col in MODE_IMPUTE_COLS:
        fill_values[col] = X_train[col].mode()[0]
    return fill_values


def apply_imputation(X, fill_values):
    X = X.copy()
    for col, val in fill_values.items():
        X[col] = X[col].fillna(val)
    return X


def preprocess(path, test_size= 0.2, random_state= 42):
    df = load_data(path)
    df = add_engineered_features(df)

    X_train, X_test, y_train, y_test = split_data(df, test_size, random_state)

    fill_values = fit_imputers(X_train)
    X_train = apply_imputation(X_train, fill_values)
    X_test = apply_imputation(X_test, fill_values)

    return X_train, X_test, y_train, y_test, fill_values


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, fill_values = preprocess(
        "data/raw/framingham.csv"
    )
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)
    print("Train CHD rate: %.2f%%" % (y_train.mean() * 100))
    print("Test CHD rate:  %.2f%%" % (y_test.mean() * 100))
    print("\nImputation fill values (learned from train only):")
    for k, v in fill_values.items():
        print(f"  {k}: {v}")
