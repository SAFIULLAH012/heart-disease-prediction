# Framingham 10-Year CHD Risk Prediction

Binary classification project predicting 10-year coronary heart disease
(CHD) risk from the Framingham Heart Study dataset (4,238 patients, 15
clinical features).

## Project structure

```
heart-disease-prediction/
├── data/
│   └── raw/framingham.csv
├── notebooks/
│   └── 01_eda.ipynb                  # your existing EDA (missing values, outliers, correlations)
├── src/
│   ├── data_preprocessing.py         # leakage-safe cleaning, feature engineering, split
│   ├── model_training.py             # trains 3 models + 5-fold stratified CV, exports deploy model
│   ├── model_evaluation.py           # test-set metrics, ROC, confusion matrix, feature importance
│   └── prediction.py                 # single-record inference, used by both CLI and the app
├── app/
│   └── app.py                        # Streamlit UI over prediction.py — see note below
├── models/
│   ├── heart_disease_model.pkl       # the single deployed model (logistic regression — see README below for why)
│   ├── fitted_models.joblib          # all 3 fitted models, for comparison/evaluation
│   ├── fill_values.joblib            # train-only imputation values
│   └── train_test_data.joblib        # cached split, used by model_evaluation.py
├── reports/
│   ├── figures/                      # confusion matrices, ROC curves, PR-tradeoff plot
│   ├── EDA_report.md                 # condensed EDA findings
│   ├── cv_results.csv
│   ├── logistic_regression_odds_ratios.csv
│   └── random_forest_feature_importance.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run it

```bash
pip install -r requirements.txt
cd heart-disease-prediction
python3 src/model_training.py     # trains all 3 models, saves heart_disease_model.pkl
python3 src/model_evaluation.py   # final test-set evaluation + plots
python3 src/prediction.py         # scores one example patient record from the CLI
streamlit run app/app.py          # interactive form — the app calls the SAME predict_risk()
                                   # used by the CLI script, so there's no duplicated logic to drift
```

**Note on the Streamlit app:** it wasn't executable inside the sandbox that
built this project (no `streamlit` package, no network to install it) — but
it's standard Streamlit widget/form API, and it imports `predict_risk()`
from `src/prediction.py` rather than reimplementing prediction logic. Run
it locally and tell me what breaks; don't assume it's flawless just because
it looks complete.

## Results (test set, 848 held-out patients)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.67 | 0.25 | **0.58** | 0.35 | **0.70** |
| Random Forest | 0.70 | 0.24 | 0.46 | 0.32 | 0.68 |
| HistGradientBoosting | 0.70 | 0.23 | 0.41 | 0.29 | 0.65 |

**Logistic regression wins on recall and ROC-AUC despite being the
simplest model.** This is not a fluke — it's a real, teachable result:

- The strongest predictors (age, systolic BP, smoking) relate to CHD risk
  in a roughly monotonic, near-linear way over this feature range. There's
  no strong evidence of complex feature interactions in this dataset that
  trees are positioned to exploit.
- The dataset is small (4,238 rows) and the signal is weak (max feature
  correlation with target is 0.225 — see your EDA). Tree ensembles need
  more data or stronger nonlinear signal to beat a well-regularized linear
  model. This is *the* textbook case for "try logistic regression before
  you reach for gradient boosting."

## Honest limitations — read this before you present it anywhere

1. **This is a weak classifier by absolute standards.** 25% precision
   means 3 out of 4 people flagged as high-risk do not develop CHD in the
   next 10 years. That's expected: the strongest individual predictor
   (age) only correlates at r=0.225 with the target. No model can invent
   signal that isn't in the data. Don't oversell this in a portfolio —
   frame it as "matches the known ceiling of the Framingham feature set,"
   which is true and defensible, not "I built an accurate heart disease
   predictor."

2. **Class imbalance (~15% positive) makes accuracy meaningless here.**
   A model that always predicts "no CHD" gets ~85% accuracy while being
   useless. That's why this project reports precision/recall/F1/ROC-AUC
   instead of leading with accuracy — know why that choice matters if
   you're asked in an interview.

3. **Recall is the metric to optimize in a screening context**, because a
   false negative (telling someone they're low-risk when they're not)
   is more costly than a false positive (an unnecessary follow-up test).
   The default 0.5 classification threshold is not tuned for that
   asymmetry — see `precision_recall_tradeoff_logistic_regression.png`
   for how recall changes if you lower the cutoff to 0.3.

4. **This is not a diagnostic tool and the dataset has known dating.**
   Framingham cohort data reflects a specific US population; it does not
   generalize to other demographics without revalidation. Never present
   a student ML project as clinically deployable.

## What would make this genuinely stronger (next steps, not done here)

- Hyperparameter tuning (GridSearchCV/RandomizedSearchCV) on the CV
  results, not the test set.
- Calibration check (`CalibratedClassifierCV` or a reliability diagram) —
  a "0.7 probability" output should mean 7/10 similar patients actually
  have the event. This project reports raw predict_proba without checking
  calibration.
- A held-out validation set (train/val/test three-way split) if you start
  tuning hyperparameters, so the test set stays untouched until the very
  end.
- Cost-sensitive threshold selection (pick the cutoff that minimizes a
  defined cost function for false negatives vs false positives, instead
  of eyeballing the tradeoff plot).
