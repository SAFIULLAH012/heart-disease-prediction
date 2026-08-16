
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def load_artifacts():
    fitted = joblib.load("models/fitted_models.joblib")
    X_train, X_test, y_train, y_test = joblib.load("models/train_test_data.joblib")
    return fitted, X_train, X_test, y_train, y_test


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("=" * 60)
    print(f"TEST SET RESULTS — {name}")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=["No CHD", "CHD"]))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"\nConfusion matrix breakdown:")
    print(f"  True Negatives:  {tn}  (correctly flagged low-risk)")
    print(f"  False Positives: {fp}  (unnecessary follow-up)")
    print(f"  False Negatives: {fn}  (MISSED a real CHD case — the costly error)")
    print(f"  True Positives:  {tp}  (correctly caught CHD case)")

    return y_pred, y_proba, cm


def plot_confusion_matrix(cm, name, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No CHD", "CHD"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {name}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_roc_curves(fitted, X_test, y_test, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in fitted.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
    ax.set_title("ROC Curves — Model Comparison (Test Set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_precision_recall_tradeoff(model, X_test, y_test, name, path):
    y_proba = model.predict_proba(X_test)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, precision[:-1], label="Precision")
    ax.plot(thresholds, recall[:-1], label="Recall")
    ax.axvline(0.5, color="gray", linestyle="--", alpha=0.6, label="Default cutoff (0.5)")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Precision/Recall vs Threshold — {name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def logistic_regression_feature_importance(model, feature_names):
    """Odds ratios for the logistic regression model — directly interpretable."""
    clf = model.named_steps["clf"]
    coefs = clf.coef_[0]
    odds_ratios = np.exp(coefs)
    df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs,
        "odds_ratio": odds_ratios,
    }).sort_values("odds_ratio", ascending=False)
    return df


def tree_feature_importance(model, feature_names):
    importances = model.feature_importances_
    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False)
    return df


if __name__ == "__main__":
    fitted, X_train, X_test, y_train, y_test = load_artifacts()
    feature_names = list(X_test.columns)

    for name, model in fitted.items():
        y_pred, y_proba, cm = evaluate_model(name, model, X_test, y_test)
        plot_confusion_matrix(cm, name, f"reports/figures/confusion_matrix_{name}.png")
        print()

    plot_roc_curves(fitted, X_test, y_test, "reports/figures/roc_curves_comparison.png")

    # Deep-dive on the model that led CV (logistic regression, per train.py output)
    best_name = "logistic_regression"
    best_model = fitted[best_name]
    plot_precision_recall_tradeoff(
        best_model, X_test, y_test, best_name,
        f"reports/figures/precision_recall_tradeoff_{best_name}.png"
    )

    print("=" * 60)
    print(f"FEATURE IMPORTANCE — {best_name} (odds ratios)")
    print("=" * 60)
    lr_importance = logistic_regression_feature_importance(best_model, feature_names)
    print(lr_importance.round(3).to_string(index=False))
    lr_importance.to_csv("reports/logistic_regression_odds_ratios.csv", index=False)

    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE — random_forest")
    print("=" * 60)
    rf_importance = tree_feature_importance(fitted["random_forest"], feature_names)
    print(rf_importance.round(4).to_string(index=False))
    rf_importance.to_csv("reports/random_forest_feature_importance.csv", index=False)

    print("\nAll figures saved to reports/figures/")
