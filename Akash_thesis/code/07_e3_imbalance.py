import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from config import MODELS, PREDICTIONS
from utils import load_data, load_split, log_run, run_nested_cv, save_table

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# same outer folds as E1, so each condition is paired with E1's "none"
RUNS = []
for condition in ["weighted", "smote", "threshold"]:
    for feature_set in ["A", "B", "C"]:
        RUNS.append((feature_set, condition))
RUNS.append(("A", "select"))

df = load_data()
train, _ = load_split()
train_df = df.loc[train]

scores, params, preds = [], [], []
for feature_set, condition in RUNS:
    for model_name in MODELS[1:]:
        s, p, pr = run_nested_cv(train_df, feature_set, model_name, condition)
        scores.append(s)
        params.append(p)
        preds.append(pr)
        print(feature_set, condition, model_name, "PR-AUC",
              round(s["pr_auc"].mean(), 3), "recall",
              round(s["recall"].mean(), 3))

save_table(pd.concat(scores), "e3_fold_scores")
save_table(pd.concat(params), "e3_params")
PREDICTIONS.mkdir(parents=True, exist_ok=True)
pd.concat(preds).to_csv(PREDICTIONS / "e3_predictions.csv", index=False)
log_run("07_e3_imbalance.py")
