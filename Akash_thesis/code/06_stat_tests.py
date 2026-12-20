import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.evaluate import paired_ttest_5x2cv
from scipy import stats
from sklearn.exceptions import ConvergenceWarning

from config import FEATURE_SETS, MODEL_LABELS, MODELS, SEED, TABLES
from utils import (build_pipeline, get_model, load_data, load_split, log_run,
                   modal_params, save_figure, save_table, set_plot_style)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
LEARNERS = MODELS[1:]
PAIRS = [("logreg", "rf"), ("logreg", "xgb")]

set_plot_style()
df = load_data()
train, _ = load_split()
X = df.loc[train, FEATURE_SETS["A"]]
y = df.loc[train, "at_risk"].values
scores = pd.read_csv(TABLES / "e1_fold_scores.csv")
scores = scores[scores["sample"] == "all"]
params = pd.read_csv(TABLES / "e1_params.csv")
params = params[params["sample"] == "all"]


def tuned_pipeline(model_name):
    model, _ = get_model(model_name)
    pipe = build_pipeline(FEATURE_SETS["A"], model)
    pipe.set_params(**modal_params(params, "A", model_name))
    return pipe


def fold_pr_auc(feature_set, model_name):
    rows = scores[(scores["feature_set"] == feature_set)
                  & (scores["model"] == model_name)]
    return rows.sort_values(["repeat", "fold"])["pr_auc"].values


# H1: 5x2cv paired t-test at A, Holm-adjusted over the two comparisons
tests = []
for first, second in PAIRS:
    t, p = paired_ttest_5x2cv(tuned_pipeline(first), tuned_pipeline(second),
                              X, y, scoring="average_precision",
                              random_seed=SEED)
    tests.append({"test": "5x2cv paired t-test", "comparison":
                  f"{first} vs {second}", "statistic": t, "p": p})

# Holm: sort p-values, multiply the i-th smallest by (m - i), keep monotone
order = np.argsort([row["p"] for row in tests])
running_max = 0
for i, k in enumerate(order):
    adjusted = min(1, tests[k]["p"] * (len(tests) - i))
    running_max = max(running_max, adjusted)
    tests[k]["holm_p"] = running_max

# corrected resampled t-test (Nadeau and Bengio) on the 25 E1 folds at A
n_folds = 25
test_over_train = 1 / 4
for first, second in PAIRS:
    d = fold_pr_auc("A", first) - fold_pr_auc("A", second)
    t = d.mean() / np.sqrt((1 / n_folds + test_over_train) * d.var(ddof=1))
    p = 2 * stats.t.sf(abs(t), df=n_folds - 1)
    tests.append({"test": "corrected resampled t-test",
                  "comparison": f"{first} vs {second}", "statistic": t,
                  "p": p, "holm_p": np.nan})

save_table(pd.DataFrame(tests), "e2_tests")

# Friedman test and Nemenyi critical difference over the five learners
k = len(LEARNERS)
critical_difference = 2.728 * np.sqrt(k * (k + 1) / (6 * n_folds))
friedman = []
for feature_set in ["A", "B", "C"]:
    table = np.column_stack([fold_pr_auc(feature_set, m) for m in LEARNERS])
    chi2, p = stats.friedmanchisquare(*table.T)
    # rank 1 = highest PR-AUC within each fold
    ranks = stats.rankdata(-table, axis=1).mean(axis=0)
    row = {"feature_set": feature_set, "chi2": chi2, "p": p,
           "critical_difference": critical_difference}
    for model_name, rank in zip(LEARNERS, ranks):
        row["rank_" + model_name] = rank
    friedman.append(row)
friedman = pd.DataFrame(friedman)
save_table(friedman, "e2_friedman")

# critical difference diagram at A
ranks = {m: friedman.loc[0, "rank_" + m] for m in LEARNERS}
names = sorted(ranks, key=ranks.get)
fig, ax = plt.subplots(figsize=(6, 2.2))
ax.hlines(0, 1, k, color="black")
for i, name in enumerate(names):
    ax.plot(ranks[name], 0, "o", color="black")
    ax.annotate(MODEL_LABELS[name], (ranks[name], 0),
                xytext=(0, [10, 24, 38, 10, 10][i]),
                textcoords="offset points", ha="center", fontsize=8)
# join models whose average ranks differ by less than the critical difference
level = -0.35
last_joined = 0
for i in range(k):
    j = i
    while (j + 1 < k and ranks[names[j + 1]] - ranks[names[i]]
           < critical_difference):
        j += 1
    if j > i and j > last_joined:
        ax.hlines(level, ranks[names[i]], ranks[names[j]], linewidth=4,
                  color="grey")
        level -= 0.15
        last_joined = j
ax.plot([1, 1 + critical_difference], [0.6, 0.6], color="black")
ax.text(1 + critical_difference / 2, 0.68, f"CD = {critical_difference:.2f}",
        ha="center", fontsize=8)
ax.set_xlim(0.8, k + 0.2)
ax.set_ylim(level - 0.2, 1.0)
ax.set_xlabel("Average rank (1 = highest PR-AUC, 25 folds)")
ax.set_yticks([])
ax.spines["left"].set_visible(False)
save_figure(fig, "e2_cd_diagram_A")

for row in tests:
    print(row["test"], row["comparison"], "t", round(row["statistic"], 3),
          "p", round(row["p"], 3), "Holm p", round(row["holm_p"], 3))
print(friedman.round(3).to_string(index=False))
log_run("06_stat_tests.py")
