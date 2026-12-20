import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (MODEL_COLOURS, MODEL_LABELS, MODEL_MARKERS, MODELS, ROOT,
                    TABLES)
from utils import mean_sd, save_figure, save_table, set_plot_style

METRICS = ["pr_auc", "roc_auc", "recall", "precision", "f1",
           "balanced_accuracy", "mcc", "accuracy", "recall_top20"]
LEARNERS = MODELS[1:]

set_plot_style()
scores = pd.read_csv(TABLES / "e1_fold_scores.csv")
params = pd.read_csv(TABLES / "e1_params.csv")


def folds(feature_set, model_name, metric="pr_auc", sample="all"):
    rows = scores[(scores["feature_set"] == feature_set)
                  & (scores["model"] == model_name)
                  & (scores["sample"] == sample)]
    return rows[metric]


# mean and SD of every metric for every run
summary = []
for (feature_set, sample, model_name), rows in scores.groupby(
        ["feature_set", "sample", "model"]):
    row = {"feature_set": feature_set, "sample": sample, "model": model_name}
    for metric in METRICS:
        row[metric + "_mean"] = rows[metric].mean()
        row[metric + "_sd"] = rows[metric].std()
    summary.append(row)
save_table(pd.DataFrame(summary), "e1_summary")

# PR-AUC and recall by horizon
for metric in ["pr_auc", "recall"]:
    table = []
    for model_name in MODELS:
        row = {"model": MODEL_LABELS[model_name]}
        for feature_set in ["A", "B", "C"]:
            row[feature_set] = mean_sd(folds(feature_set, model_name, metric))
        if metric == "pr_auc":
            a = folds("A", model_name).mean()
            c = folds("C", model_name).mean()
            row["A_as_pct_of_C"] = round(100 * a / c, 1)
            row["A_over_baseline"] = round(a / folds("A", "dummy").mean(), 2)
        table.append(row)
    save_table(pd.DataFrame(table), f"e1_{metric}_by_horizon")

# all metrics at each horizon
for feature_set in ["A", "B", "C"]:
    table = []
    for model_name in MODELS:
        row = {"model": MODEL_LABELS[model_name]}
        for metric in METRICS:
            row[metric] = mean_sd(folds(feature_set, model_name, metric))
        table.append(row)
    save_table(pd.DataFrame(table), f"e1_all_metrics_{feature_set}")

# sensitivity analyses: each pair is (main run, comparison run)
pairs = [("S1", "A", "all", "A_noq", "all"),
         ("S2", "B", "all", "B_abs", "all"),
         ("S2", "C", "all", "C_abs", "all"),
         ("S3", "A", "all", "A", "no_zero"),
         ("S3", "B", "all", "B", "no_zero"),
         ("S3", "C", "all", "C", "no_zero")]
sensitivity = []
for analysis, set1, sample1, set2, sample2 in pairs:
    for model_name in LEARNERS:
        main = folds(set1, model_name, sample=sample1)
        other = folds(set2, model_name, sample=sample2)
        diff = other.mean() - main.mean()
        sensitivity.append({
            "analysis": analysis, "model": model_name,
            "main": f"{set1} ({sample1})", "comparison": f"{set2} ({sample2})",
            "main_mean": main.mean(), "comparison_mean": other.mean(),
            "difference": diff, "main_sd": main.std(),
            "exceeds_one_sd": abs(diff) > main.std()})
sensitivity = pd.DataFrame(sensitivity)
save_table(sensitivity, "e1_sensitivity")

# S1 and S3 decision rules, fixed before running
s1 = sensitivity[sensitivity["analysis"] == "S1"]
s3 = sensitivity[sensitivity["analysis"] == "S3"]
same_model_ranking = True
for feature_set in ["A", "B", "C"]:
    rank_all = sorted(LEARNERS, key=lambda m: -folds(feature_set, m).mean())
    rank_nz = sorted(LEARNERS, key=lambda m: -folds(feature_set, m,
                                                    sample="no_zero").mean())
    if rank_all != rank_nz:
        same_model_ranking = False
s1_holds = not s1["exceeds_one_sd"].any()
s3_holds = same_model_ranking and not s3["exceeds_one_sd"].any()
verdicts = pd.DataFrame([
    {"analysis": "S1",
     "rule": "every model's A_noq mean within one fold-SD of its A mean",
     "holds": s1_holds,
     "verdict": "questionnaire caveat immaterial" if s1_holds
     else "A_noq becomes the headline enrolment result"},
    {"analysis": "S3",
     "rule": "model ranking at each horizon unchanged and "
             "no mean moves by more than one fold-SD",
     "holds": s3_holds,
     "verdict": "zero-G3 decision immaterial" if s3_holds
     else "zero-G3 decision material"},
])
save_table(verdicts, "e1_sensitivity_verdicts")

# H2: PR-AUC falls from C to B to A for every model
h2 = []
for model_name in LEARNERS:
    a, b, c = [folds(fs, model_name).mean() for fs in "ABC"]
    h2.append({"model": model_name, "A": a, "B": b, "C": c,
               "monotonic": a < b < c, "gain_A_to_B": b - a,
               "gain_B_to_C": c - b, "A_to_B_smaller": b - a < c - b})
save_table(pd.DataFrame(h2), "e1_h2_check")

# hyperparameter stability at A
stability = []
for model_name in LEARNERS:
    rows = params[(params["sample"] == "all") & (params["feature_set"] == "A")
                  & (params["model"] == model_name)]
    chosen = pd.DataFrame([json.loads(p) for p in rows["params"]])
    for column in chosen.columns:
        counts = chosen[column].astype(str).value_counts()
        stability.append({"model": MODEL_LABELS[model_name],
                          "parameter": column.replace("clf__", ""),
                          "modal_value": counts.index[0],
                          "share_of_folds": round(counts.iloc[0]
                                                  / len(chosen), 2)})
save_table(pd.DataFrame(stability), "e1_hyperparameter_stability")

# confusion counts at A: summed over the five folds of a repeat, then averaged
# over repeats, so each matrix refers to the 519 train/validation students
at_a = scores[(scores["feature_set"] == "A") & (scores["sample"] == "all")]
confusion = []
for model_name in MODELS:
    rows = at_a[at_a["model"] == model_name]
    per_repeat = rows.groupby("repeat")[["tn", "fp", "fn", "tp"]].sum()
    confusion.append({"model": model_name, **per_repeat.mean().round(1)})
confusion = pd.DataFrame(confusion)
save_table(confusion, "e1_confusion_A")

fig, axes = plt.subplots(1, 6, figsize=(13, 2.6))
for ax, (_, row) in zip(axes, confusion.iterrows()):
    matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
    share = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks([0, 1], ["Not at risk", "At risk"], fontsize=8)
    ax.set_yticks([0, 1], ["Not at risk", "At risk"], fontsize=8)
    ax.set_title(MODEL_LABELS[row["model"]], fontsize=9)
axes[0].set_ylabel("Actual")
fig.supxlabel("Predicted (shading: share of the actual class)", fontsize=9)
save_figure(fig, "e1_confusion_A")

# PR-AUC and recall by horizon
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
for ax, metric, label in zip(axes, ["pr_auc", "recall"],
                             ["PR-AUC", "Recall (default threshold)"]):
    for i, model_name in enumerate(LEARNERS):
        means = [folds(fs, model_name, metric).mean() for fs in "ABC"]
        sds = [folds(fs, model_name, metric).std() for fs in "ABC"]
        x = np.arange(3) + (i - 2) * 0.06
        ax.errorbar(x, means, yerr=sds, marker=MODEL_MARKERS[model_name],
                    color=MODEL_COLOURS[model_name], capsize=2,
                    label=MODEL_LABELS[model_name])
    if metric == "pr_auc":
        ax.axhline(folds("A", "dummy").mean(), color="grey", linestyle="--",
                   linewidth=1, label="Majority baseline")
    ax.set_xticks(range(3), ["A (enrolment)", "B (+ G1)", "C (+ G1, G2)"])
    ax.set_ylabel(label)
axes[0].legend(fontsize=7, loc="upper left")
save_figure(fig, "e1_pr_auc_recall_by_horizon")

# PR-AUC per fold at A
fig, ax = plt.subplots(figsize=(7, 3.5))
values = [folds("A", m) for m in MODELS]
ax.boxplot(values, tick_labels=[MODEL_LABELS[m] for m in MODELS],
           showfliers=False)
rng = np.random.default_rng(0)
for i, model_name in enumerate(MODELS):
    jitter = rng.uniform(-0.12, 0.12, len(values[i]))
    ax.scatter(i + 1 + jitter, values[i], s=10, color=MODEL_COLOURS[model_name],
               zorder=3)
ax.set_ylabel("PR-AUC (25 outer folds)")
ax.tick_params(axis="x", labelsize=8)
save_figure(fig, "e1_boxplot_A")

# sensitivity differences, with one fold-SD of the main run as a reference
fig, ax = plt.subplots(figsize=(7, 4))
labels = []
for k, (_, row) in enumerate(sensitivity.iterrows()):
    ax.errorbar(row["difference"], k, xerr=row["main_sd"], color="lightgrey",
                capsize=0, zorder=1)
    ax.scatter(row["difference"], k, color=MODEL_COLOURS[row["model"]],
               marker=MODEL_MARKERS[row["model"]], zorder=2)
    labels.append(f"{row['analysis']} {row['comparison']}: "
                  f"{MODEL_LABELS[row['model']]}")
ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(range(len(labels)), labels, fontsize=6)
ax.invert_yaxis()
ax.set_xlabel("Difference in mean PR-AUC from the main run (bar: ± 1 fold-SD)")
save_figure(fig, "e1_sensitivity")

# parity with the October run (October's B and C are B_abs and C_abs here)
october = pd.read_csv(ROOT / "data" / "october" / "october_e1_results.csv")
parity = []
for _, row in october.iterrows():
    values = folds(row["feature_set"], row["model"], row["metric"])
    tolerance = 0.01
    if row["metric"] == "pr_auc" and row["feature_set"] == "A":
        tolerance = 0.005
    diff_mean = values.mean() - row["mean"]
    diff_sd = values.std() - row["sd"]
    parity.append({**row, "rebuilt_mean": values.mean(),
                   "rebuilt_sd": values.std(), "diff_mean": diff_mean,
                   "diff_sd": diff_sd,
                   "passed": abs(diff_mean) <= tolerance
                   and abs(diff_sd) <= 0.01})
parity = pd.DataFrame(parity)
save_table(parity.round(4), "e1_parity")

for row in h2:
    print(row["model"], "A B C", round(row["A"], 3), round(row["B"], 3),
          round(row["C"], 3), "monotonic", row["monotonic"])
print(verdicts[["analysis", "holds", "verdict"]].to_string(index=False))
print("Parity:", parity["passed"].sum(), "of", len(parity), "values pass")
