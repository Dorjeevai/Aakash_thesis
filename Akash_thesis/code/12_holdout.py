import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     TunedThresholdClassifierCV)

from config import (FEATURE_SETS, INNER_SPLITS, MODEL_COLOURS, MODEL_LABELS,
                    MODEL_MARKERS, MODELS, SEED, TABLES)
from utils import (build_pipeline, get_model, get_scores, load_data,
                   load_split, log_run, save_figure, save_table,
                   set_plot_style)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# the holdout is evaluated once; a second run needs the old results moved
if (TABLES / "holdout_results.csv").exists():
    print("Holdout results already exist; not running again.")
    raise SystemExit

set_plot_style()
df = load_data()
train, holdout = load_split()
e1 = pd.read_csv(TABLES / "e1_fold_scores.csv")
e1 = e1[e1["sample"] == "all"]
rng = np.random.default_rng(SEED)

results = []
for feature_set in ["A", "B", "C"]:
    features = FEATURE_SETS[feature_set]
    X_train, y_train = df.loc[train, features], df.loc[train, "at_risk"].values
    X_test = df.loc[holdout, features]
    y_test = df.loc[holdout, "at_risk"].values
    for model_name in MODELS:
        model, grid = get_model(model_name)
        pipe = build_pipeline(features, clone(model))
        inner = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True,
                                random_state=SEED)
        if grid:
            search = GridSearchCV(pipe, grid, scoring="average_precision",
                                  cv=inner, n_jobs=-1)
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
        else:
            pipe.fit(X_train, y_train)

        y_score = pipe.predict_proba(X_test)[:, 1]
        # bootstrap the holdout students; skip resamples with no at-risk case
        boot = []
        while len(boot) < 2000:
            pick = rng.integers(0, len(y_test), len(y_test))
            if y_test[pick].sum() > 0:
                boot.append(average_precision_score(y_test[pick],
                                                    y_score[pick]))
        cv_values = e1[(e1["feature_set"] == feature_set)
                       & (e1["model"] == model_name)]["pr_auc"]
        rules = [("default", pipe.predict(X_test))]
        # the baseline scores every student the same, so it has no threshold
        if model_name != "dummy":
            tuned = TunedThresholdClassifierCV(pipe, scoring="f1", cv=inner)
            tuned.fit(X_train, y_train)
            rules.append(("tuned", tuned.predict(X_test)))
        for rule, y_pred in rules:
            row = {"feature_set": feature_set, "model": model_name,
                   "threshold": rule,
                   **get_scores(y_test, y_pred, y_score),
                   "pr_auc_ci_low": np.percentile(boot, 2.5),
                   "pr_auc_ci_high": np.percentile(boot, 97.5),
                   "cv_pr_auc_mean": cv_values.mean(),
                   "cv_pr_auc_sd": cv_values.std()}
            if rule == "tuned":
                row["tuned_threshold"] = tuned.best_threshold_
            results.append(row)
        print(feature_set, model_name, "holdout PR-AUC",
              round(average_precision_score(y_test, y_score), 3), "CV",
              round(cv_values.mean(), 3))

results = pd.DataFrame(results)
save_table(results.round(4), "holdout_results")

fig, ax = plt.subplots(figsize=(7, 3.5))
default = results[results["threshold"] == "default"]
for i, model_name in enumerate(MODELS):
    rows = default[default["model"] == model_name]
    x = np.arange(3) + (i - 2.5) * 0.1
    ax.errorbar(x, rows["pr_auc"],
                yerr=[rows["pr_auc"] - rows["pr_auc_ci_low"],
                      rows["pr_auc_ci_high"] - rows["pr_auc"]],
                marker=MODEL_MARKERS[model_name], linestyle="none",
                color=MODEL_COLOURS[model_name], capsize=2,
                label=MODEL_LABELS[model_name])
    ax.scatter(x, rows["cv_pr_auc_mean"], marker="_", s=120, color="black",
               zorder=3)
ax.set_xticks(range(3), ["A (enrolment)", "B (+ G1)", "C (+ G1, G2)"])
ax.set_ylabel("Holdout PR-AUC (95% bootstrap CI)\nblack dash: CV mean")
ax.legend(fontsize=7, loc="lower right")
save_figure(fig, "holdout_pr_auc")

log_run("12_holdout.py")
