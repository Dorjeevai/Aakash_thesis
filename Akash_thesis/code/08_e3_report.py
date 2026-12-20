import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import MODEL_COLOURS, MODEL_LABELS, MODEL_MARKERS, MODELS, TABLES
from utils import mean_sd, save_figure, save_table, set_plot_style

METRICS = ["pr_auc", "recall", "precision", "f1", "mcc", "balanced_accuracy",
           "recall_top20"]
CONDITIONS = ["none", "weighted", "smote", "threshold", "select"]
LEARNERS = MODELS[1:]

set_plot_style()
e1 = pd.read_csv(TABLES / "e1_fold_scores.csv")
e1 = e1[e1["sample"] == "all"].drop(columns="sample")
e3 = pd.read_csv(TABLES / "e3_fold_scores.csv")
scores = pd.concat([e1, e3])


def folds(feature_set, model_name, condition, metric):
    rows = scores[(scores["feature_set"] == feature_set)
                  & (scores["model"] == model_name)
                  & (scores["condition"] == condition)]
    return rows.sort_values(["repeat", "fold"])[metric].values


# each condition against "none" on the same 25 outer folds (exploratory)
summary = []
for feature_set in ["A", "B", "C"]:
    for model_name in LEARNERS:
        for condition in CONDITIONS:
            if len(folds(feature_set, model_name, condition, "pr_auc")) == 0:
                continue
            row = {"feature_set": feature_set, "model": model_name,
                   "condition": condition}
            for metric in METRICS:
                values = folds(feature_set, model_name, condition, metric)
                base = folds(feature_set, model_name, "none", metric)
                row[metric] = mean_sd(values)
                row[metric + "_diff"] = round((values - base).mean(), 3)
                row[metric + "_folds_better"] = int((values > base).sum())
            summary.append(row)
summary = pd.DataFrame(summary)
save_table(summary, "e3_summary")

# how often feature selection chose each k
params = pd.read_csv(TABLES / "e3_params.csv")
chosen_k = []
for model_name in LEARNERS:
    rows = params[(params["condition"] == "select")
                  & (params["model"] == model_name)]
    ks = [str(json.loads(p)["select__k"]) for p in rows["params"]]
    for k in ["10", "20", "all"]:
        chosen_k.append({"model": model_name, "k": k,
                         "folds": ks.count(k)})
save_table(pd.DataFrame(chosen_k), "e3_select_k")

# recall and F1 by condition at A
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
x = np.arange(len(CONDITIONS))
for ax, metric, label in zip(axes, ["recall", "f1"], ["Recall", "F1"]):
    for i, model_name in enumerate(LEARNERS):
        means = [folds("A", model_name, c, metric).mean() for c in CONDITIONS]
        ax.plot(x + (i - 2) * 0.08, means, linestyle="none",
                marker=MODEL_MARKERS[model_name],
                color=MODEL_COLOURS[model_name],
                label=MODEL_LABELS[model_name])
    ax.set_xticks(x, ["None", "Class weights", "SMOTE", "Tuned threshold",
                      "Feature selection"], fontsize=8)
    ax.set_title(f"{label} at Horizon A (mean of 25 folds)")
axes[0].legend(fontsize=7)
save_figure(fig, "e3_conditions_A")

# ranking quality against decisions at the default and tuned thresholds
fig, ax = plt.subplots(figsize=(5.5, 4))
for model_name in LEARNERS:
    pr_auc = folds("A", model_name, "none", "pr_auc").mean()
    default = folds("A", model_name, "none", "recall").mean()
    tuned = folds("A", model_name, "threshold", "recall").mean()
    colour = MODEL_COLOURS[model_name]
    ax.annotate("", xy=(pr_auc, tuned), xytext=(pr_auc, default),
                arrowprops={"arrowstyle": "->", "color": colour})
    ax.scatter(pr_auc, default, color=colour, marker=MODEL_MARKERS[model_name],
               label=MODEL_LABELS[model_name])
    ax.scatter(pr_auc, tuned, edgecolors=colour, facecolors="none",
               marker=MODEL_MARKERS[model_name])
ax.set_xlabel("PR-AUC at Horizon A (ranking quality)")
ax.set_ylabel("Recall (filled: default threshold, open: tuned)")
ax.legend(fontsize=7, loc="lower right")
save_figure(fig, "e3_rank_vs_decide_A")

for feature_set in ["A", "B", "C"]:
    print(feature_set)
    rows = summary[summary["feature_set"] == feature_set]
    print(rows[["model", "condition", "pr_auc", "recall", "f1",
                "recall_diff"]].to_string(index=False))
