# EDA Report — Framingham CHD Dataset

Source: `notebooks/01_eda.ipynb`. Full detail lives there; this is the
condensed version for anyone (recruiter, teammate) who won't open the
notebook.

## Dataset

- 4,238 patients, 16 columns (15 features + `TenYearCHD` target)
- Target is imbalanced: **~15% positive** (CHD event within 10 years)

## Missing values

Present in `education`, `cigsPerDay`, `BPMeds`, `totChol`, `BMI`,
`heartRate`, `glucose` — handled via train-only median/mode imputation
in `src/data_preprocessing.py` (see that file's docstring for why rows
weren't dropped: with only 15% positive cases, dropping ~15% of rows to
missingness risks discarding positive cases you can't afford to lose).

## Outliers (IQR method)

Highest outlier rates: `sysBP` (12.7%), `diaBP` / `glucose` (11.2%),
`BMI` (10.7%), `heartRate` (10.5%). These are physiologically plausible
extreme readings (not data errors), which is why they were kept rather
than capped or removed — tree models (Random Forest, HistGB) are robust
to them by construction, and the logistic regression pipeline scales
features before fitting.

## Correlation with target (`TenYearCHD`)

| Feature | Correlation |
|---|---|
| age | 0.225 |
| sysBP | 0.216 |
| prevalentHyp | 0.178 |
| diaBP | 0.145 |
| glucose | 0.126 |
| diabetes | 0.097 |
| male | 0.088 |
| BPMeds | 0.087 |
| totChol | 0.082 |
| BMI | 0.075 |
| prevalentStroke | 0.062 |
| cigsPerDay | 0.058 |
| heartRate | 0.023 |
| currentSmoker | 0.019 |
| education | -0.054 |

**The takeaway that drives every modeling decision downstream:** the
single strongest predictor (age) correlates at only 0.225. There is no
feature here with a strong linear relationship to the target. That's why
the model comparison in `reports/cv_results.csv` shows logistic regression
beating both tree ensembles — there isn't enough nonlinear signal in this
feature set for a more complex model to exploit, so the extra complexity
just adds variance instead of accuracy. See the main `README.md` for the
full discussion.
