# Early prediction of at-risk students across prediction horizons

Code for an MSc Data Science dissertation (York St John University London),
*Student Performance Prediction: Accuracy Against Earliness*.

The project compares how well standard classifiers identify students at risk
of failing (final grade below 10/20) at three points in the school year: at
enrolment (A), after the first-period grade (B) and after the second-period
grade (C). Five classifiers and a majority baseline are compared at each
horizon with repeated nested cross-validation, using PR-AUC on the at-risk
class as the main measure. The project also evaluates imbalance treatments,
fairness across student groups and the quality of model explanations, and
confirms the results once on a held-out set of 130 students.

Data: UCI Machine Learning Repository, Student Performance (dataset 320),
Portuguese-language course, 649 students (Cortez and Silva, 2008). CC BY 4.0.

## Install

Python 3.12.

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements-lock.txt` records the exact versions used for the reported
results. scikit-learn, xgboost and pandas are pinned so results can be
reproduced exactly.

The raw data is in `data/raw/`. To download it again, get
https://archive.ics.uci.edu/static/public/320/student+performance.zip and copy
`student-por.csv` and `student-mat.csv` from the inner zip into `data/raw/`.

## Run

```
python code/run_all.py
```

This runs every script except `12_holdout.py`, which evaluates the held-out
students. That script was run once, by hand, after all methods were fixed,
and should not be run again. Set `QUICK = True` in `code/config.py` for a
one-repeat smoke test; quick results are not the reported ones.

| Script | Job |
|---|---|
| `01_check_data.py` | Data checks and fingerprint |
| `02_eda.py` | Exploratory figures and tables |
| `03_make_split.py` | Stratified 80/20 holdout split, created once |
| `04_e1_horizons.py`, `05_e1_report.py` | E1: models at each horizon, sensitivity checks S1 to S3 |
| `06_stat_tests.py` | E2: 5x2cv test, corrected resampled t-test, Friedman test |
| `07_e3_imbalance.py`, `08_e3_report.py` | E3: class weighting, SMOTE, threshold tuning, feature selection |
| `09_e4_fairness.py` | E4: fairness audit and group thresholds |
| `10_e5_explain.py`, `11_e5_report.py` | E5: SHAP and permutation importance, stability, deletion test |
| `12_holdout.py` | One-off evaluation on the 130 held-out students |
| `13_latex_tables.py` | Writes the result tables as LaTeX for the thesis |
| `14_lit_summary.py` | Counts and LaTeX tables from the literature matrix |

## Layout

```
code/             numbered scripts, config.py, utils.py, run_all.py
data/raw/         original CSV files
data/split/       saved row numbers of the 519 training and 130 holdout students
data/literature/  literature matrix and search log (read by 14_lit_summary.py)
data/october/     earlier E1 results used to check the rebuilt code (read by 05_e1_report.py)
results/          tables/ (CSV), figures/ (PDF and PNG), latex/ (generated tables),
                  predictions/ (per-student out-of-fold predictions)
```

The thesis itself is not in this repository.
