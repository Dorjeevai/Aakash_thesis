import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from config import MODELS, PREDICTIONS
from utils import load_data, load_split, log_run, run_nested_cv, save_table

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# (feature set, sample); "no_zero" drops the 15 students with G3 = 0 (S3)
RUNS = [
    ("A", "all"),
    ("B", "all"),
    ("C", "all"),
    ("A_noq", "all"),
    ("B_abs", "all"),
    ("C_abs", "all"),
    ("A", "no_zero"),
    ("B", "no_zero"),
    ("C", "no_zero"),
]

df = load_data()
train, _ = load_split()
train_df = df.loc[train]

scores, params, preds = [], [], []
for feature_set, sample in RUNS:
    data = train_df if sample == "all" else train_df[train_df["G3"] != 0]
    for model in MODELS:
        s, p, pr = run_nested_cv(data, feature_set, model)
        for frame in (s, p, pr):
            frame.insert(1, "sample", sample)
        scores.append(s)
        params.append(p)
        preds.append(pr)
        print(f"{feature_set:6} {sample:8} {model:7} PR-AUC "
              f"{s['pr_auc'].mean():.3f} ± {s['pr_auc'].std():.3f}")

save_table(pd.concat(scores), "e1_fold_scores")
save_table(pd.concat(params), "e1_params")
PREDICTIONS.mkdir(parents=True, exist_ok=True)
pd.concat(preds).to_csv(PREDICTIONS / "e1_predictions.csv", index=False)
log_run("04_e1_horizons.py")
