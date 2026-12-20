from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import ACTIONABILITY, MODEL_LABELS, TABLES
from utils import mean_sd, save_figure, save_table, set_plot_style

RUNS = [("logreg", "A"), ("rf", "A"), ("logreg", "B"), ("rf", "B")]

set_plot_style()
importance = pd.read_csv(TABLES / "e5_importance.csv")
deletion = pd.read_csv(TABLES / "e5_deletion.csv")


def fold_tables(model_name, horizon, method):
    rows = importance[(importance["model"] == model_name)
                      & (importance["horizon"] == horizon)]
    # one row per fold, one column per variable
    return rows.pivot_table(index=["repeat", "fold"], columns="variable",
                            values=method)


stability, agreement, frequency = [], [], []
for model_name, horizon in RUNS:
    for method in ["shap", "perm"]:
        table = fold_tables(model_name, horizon, method)
        rhos, jaccards = [], []
        top5 = [set(row.nlargest(5).index) for _, row in table.iterrows()]
        for a, b in combinations(range(len(table)), 2):
            rhos.append(spearmanr(table.iloc[a], table.iloc[b])[0])
            jaccards.append(len(top5[a] & top5[b]) / len(top5[a] | top5[b]))
        stability.append({"model": model_name, "horizon": horizon,
                          "method": method,
                          "mean_pairwise_spearman": round(np.mean(rhos), 3),
                          "mean_top5_jaccard": round(np.mean(jaccards), 3)})
        if method == "shap":
            for variable in table.columns:
                share = np.mean([variable in s for s in top5])
                frequency.append({"model": model_name, "horizon": horizon,
                                  "variable": variable,
                                  "top5_share": round(share, 2)})

    shap_table = fold_tables(model_name, horizon, "shap")
    perm_table = fold_tables(model_name, horizon, "perm")
    rhos = [spearmanr(shap_table.iloc[i], perm_table.iloc[i])[0]
            for i in range(len(shap_table))]
    agreement.append({"model": model_name, "horizon": horizon,
                      "shap_vs_perm_spearman": mean_sd(rhos)})

save_table(pd.DataFrame(stability), "e5_stability")
save_table(pd.DataFrame(agreement), "e5_agreement")
frequency = pd.DataFrame(frequency)
save_table(frequency, "e5_top5_frequency")

# deletion test: average the 20 draws within each fold first
per_fold = (deletion.groupby(["model", "horizon", "repeat", "fold", "k"])
            [["top_drop", "random_drop"]].mean().reset_index())
deletion_summary = []
for (model_name, horizon, k), rows in per_fold.groupby(["model", "horizon",
                                                         "k"]):
    deletion_summary.append({
        "model": model_name, "horizon": horizon, "k": k,
        "top_drop": mean_sd(rows["top_drop"]),
        "random_drop": mean_sd(rows["random_drop"]),
        "top_drop_mean": rows["top_drop"].mean(),
        "random_drop_mean": rows["random_drop"].mean(),
        "folds_top_larger": int((rows["top_drop"]
                                 > rows["random_drop"]).sum())})
deletion_summary = pd.DataFrame(deletion_summary)
save_table(deletion_summary, "e5_deletion_summary")

# actionability: share of total SHAP importance by class, and the top ten
actionability = []
for model_name, horizon in RUNS:
    mean_shap = fold_tables(model_name, horizon, "shap").mean()
    mean_shap = mean_shap.sort_values(ascending=False)
    classes = [ACTIONABILITY.get(v, "grade") for v in mean_shap.index]
    total = mean_shap.sum()
    for action_class in ["modifiable", "partly", "fixed", "grade"]:
        share = sum(s for s, c in zip(mean_shap, classes) if c == action_class)
        actionability.append({"model": model_name, "horizon": horizon,
                              "row": "share", "class": action_class,
                              "variable": "",
                              "value": round(share / total, 3)})
    for rank, variable in enumerate(mean_shap.index[:10], start=1):
        actionability.append({"model": model_name, "horizon": horizon,
                              "row": f"top{rank}",
                              "class": ACTIONABILITY.get(variable, "grade"),
                              "variable": variable,
                              "value": round(mean_shap[variable], 4)})
save_table(pd.DataFrame(actionability), "e5_actionability")

# heatmap of top-5 frequency
pivot = frequency.pivot_table(index="variable", columns=["model", "horizon"],
                              values="top5_share").fillna(0)
pivot = pivot[RUNS]
pivot = pivot[pivot.max(axis=1) > 0]
pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(5, 0.3 * len(pivot) + 1))
image = ax.imshow(pivot.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        value = pivot.values[i, j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                color="white" if value > 0.6 else "black")
ax.set_xticks(range(len(RUNS)),
              [f"{MODEL_LABELS[m]}, {h}" for m, h in RUNS], fontsize=8,
              rotation=30, ha="right")
ax.set_yticks(range(len(pivot)), pivot.index, fontsize=8)
fig.colorbar(image, ax=ax, label="Share of 25 folds in the SHAP top 5")
save_figure(fig, "e5_top5_frequency")

# deletion curves
fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
for ax, (model_name, horizon) in zip(axes, RUNS):
    rows = deletion_summary[(deletion_summary["model"] == model_name)
                            & (deletion_summary["horizon"] == horizon)]
    ax.plot(rows["k"], rows["top_drop_mean"], marker="o", color="#D55E00",
            label="Top-k by SHAP")
    ax.plot(rows["k"], rows["random_drop_mean"], marker="s", color="#0072B2",
            label="k random variables")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Variables shuffled (k)")
    ax.set_title(f"{MODEL_LABELS[model_name]}, Horizon {horizon}", fontsize=9)
axes[0].set_ylabel("Drop in PR-AUC (mean of 25 folds)")
axes[0].legend(fontsize=7)
save_figure(fig, "e5_deletion")

# mean |SHAP| per variable at A; the two models are on different scales
fig, axes = plt.subplots(1, 2, figsize=(10, 6))
for ax, model_name, unit in zip(axes, ["logreg", "rf"],
                                ["log-odds", "probability"]):
    mean_shap = fold_tables(model_name, "A", "shap").mean().sort_values()
    ax.barh(mean_shap.index, mean_shap.values, color="#0072B2")
    ax.set_title(f"{MODEL_LABELS[model_name]}, Horizon A", fontsize=9)
    ax.set_xlabel(f"Mean |SHAP| ({unit} scale, 25 folds)")
    ax.tick_params(axis="y", labelsize=7)
save_figure(fig, "e5_shap_bar_A")

print(pd.DataFrame(stability).to_string(index=False))
print(pd.DataFrame(agreement).to_string(index=False))
print(deletion_summary[["model", "horizon", "k", "top_drop", "random_drop",
                        "folds_top_larger"]].to_string(index=False))
print(pd.DataFrame(actionability).to_string(index=False))
