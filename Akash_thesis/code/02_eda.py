import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from config import (AT_RISK_COLOUR, DATA_RAW, NOT_AT_RISK_COLOUR, NUMERIC,
                    ORDINAL, PASS_MARK)
from utils import load_data, save_figure, save_table, set_plot_style

set_plot_style()
df = load_data()
cohort_rate = df["at_risk"].mean()

# 1. target distribution
counts = df["at_risk"].value_counts().sort_index()
target = pd.DataFrame({"class": ["Not at risk", "At risk"],
                       "n": counts.values,
                       "percent": (counts.values / len(df) * 100).round(2)})
save_table(target, "eda_01_target_distribution")
fig, ax = plt.subplots(figsize=(4, 3))
ax.bar(target["class"], target["n"],
       color=[NOT_AT_RISK_COLOUR, AT_RISK_COLOUR])
for i, row in target.iterrows():
    ax.text(i, row["n"] + 8, f"{row['n']} ({row['percent']:.1f}%)",
            ha="center")
ax.set_ylabel("Students")
ax.set_ylim(0, counts.max() * 1.15)
save_figure(fig, "eda_01_target_distribution")

# 2. grade distributions
summary = []
fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
for ax, grade in zip(axes, ["G1", "G2", "G3"]):
    values = df[grade]
    summary.append({"grade": grade, "mean": round(values.mean(), 2),
                    "median": values.median(), "sd": round(values.std(), 2),
                    "zeros": (values == 0).sum(),
                    "below_10": (values < PASS_MARK).sum()})
    freq = values.value_counts().reindex(range(20), fill_value=0)
    colours = [AT_RISK_COLOUR if g < PASS_MARK else NOT_AT_RISK_COLOUR
               for g in freq.index]
    ax.bar(freq.index, freq.values, color=colours, width=0.85)
    ax.axvline(PASS_MARK - 0.5, color="black", linestyle="--", linewidth=1)
    ax.set_title(grade)
    ax.set_xlabel("Grade (0-20 scale)")
axes[0].set_ylabel("Students")
save_table(pd.DataFrame(summary), "eda_02_grade_summary")
save_figure(fig, "eda_02_grade_distributions")

# 3. correlations with G3
variables = ORDINAL + NUMERIC
corr = pd.DataFrame({
    "variable": variables,
    "pearson": [df[v].corr(df["G3"]) for v in variables],
    "spearman": [df[v].corr(df["G3"], method="spearman") for v in variables],
}).round(3).sort_values("spearman", key=abs, ascending=False)
save_table(corr, "eda_03_correlations_with_g3")
fig, ax = plt.subplots(figsize=(6, 5))
plot = corr.iloc[::-1]
colours = ["#BBBBBB" if v in ["G1", "G2"] else NOT_AT_RISK_COLOUR
           for v in plot["variable"]]
ax.barh(plot["variable"], plot["spearman"], color=colours)
ax.scatter(plot["pearson"], plot["variable"], color="black", s=12,
           zorder=3, label="Pearson")
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Correlation with G3 (bars: Spearman)")
ax.legend(loc="lower right")
ax.text(0.98, 0.12, "grey: G1, G2 (not available at Horizon A)",
        transform=ax.transAxes, ha="right", fontsize=8)
save_figure(fig, "eda_03_correlations_with_g3")

# 4. at-risk rate by feature
features = ["failures", "studytime", "higher", "schoolsup", "Medu",
            "address", "internet", "goout", "Dalc"]
rates = []
fig, axes = plt.subplots(3, 3, figsize=(10, 8), sharey=True)
for ax, feature in zip(axes.flat, features):
    grouped = df.groupby(feature)["at_risk"].agg(["mean", "size"])
    for level, row in grouped.iterrows():
        rates.append({"feature": feature, "level": level, "n": int(row["size"]),
                      "at_risk_rate": round(row["mean"] * 100, 1)})
    ax.bar(grouped.index.astype(str), grouped["mean"] * 100,
           color=NOT_AT_RISK_COLOUR)
    ax.axhline(cohort_rate * 100, color="black", linestyle="--",
               linewidth=1)
    ax.set_title(feature)
for ax in axes[:, 0]:
    ax.set_ylabel("At risk (%)")
save_table(pd.DataFrame(rates), "eda_04_at_risk_rate_by_feature")
save_figure(fig, "eda_04_at_risk_rate_by_feature")

# 5. subgroup sizes
sizes = []
fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
for ax, attribute in zip(axes, ["sex", "address", "Medu", "Fedu"]):
    grouped = df.groupby(attribute)["at_risk"].agg(["size", "sum"])
    for level, row in grouped.iterrows():
        sizes.append({"attribute": attribute, "level": level,
                      "n": row["size"], "at_risk": row["sum"]})
    x = np.arange(len(grouped))
    ax.bar(x - 0.2, grouped["size"], 0.4, color=NOT_AT_RISK_COLOUR,
           label="All students")
    ax.bar(x + 0.2, grouped["sum"], 0.4, color=AT_RISK_COLOUR,
           label="At risk")
    ax.axhline(10, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(x, grouped.index.astype(str))
    ax.set_title(attribute)
axes[0].set_ylabel("Students")
axes[0].legend()
save_table(pd.DataFrame(sizes), "eda_05_subgroup_sizes")
save_figure(fig, "eda_05_subgroup_sizes")

# 6. Spearman heatmap
rho = df[ORDINAL + NUMERIC + ["G3"]].corr(method="spearman")
fig, ax = plt.subplots(figsize=(8, 7))
image = ax.imshow(rho, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(rho)), rho.columns, rotation=90)
ax.set_yticks(range(len(rho)), rho.columns)
for i in range(len(rho)):
    for j in range(len(rho)):
        if i != j and abs(rho.iloc[i, j]) >= 0.30:
            ax.text(j, i, f"{rho.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=6)
fig.colorbar(image, ax=ax, label="Spearman rho", shrink=0.8)
save_figure(fig, "eda_06_spearman_heatmap")

# 7. zero-G3 records
zero = df["G3"] == 0
table = pd.crosstab(zero, df["absences"] == 0)
_, p_value = fisher_exact(table)
zero_g3 = pd.DataFrame({
    "group": ["G3 = 0", "Rest"],
    "n": [zero.sum(), (~zero).sum()],
    "mean_G1": [df.loc[zero, "G1"].mean(), df.loc[~zero, "G1"].mean()],
    "mean_G2": [df.loc[zero, "G2"].mean(), df.loc[~zero, "G2"].mean()],
    "zero_absences_pct": [(df.loc[zero, "absences"] == 0).mean() * 100,
                          (df.loc[~zero, "absences"] == 0).mean() * 100],
    "G2_at_or_above_10": [(df.loc[zero, "G2"] >= 10).sum(),
                          (df.loc[~zero, "G2"] >= 10).sum()],
    "G2_zero": [(df.loc[zero, "G2"] == 0).sum(),
                (df.loc[~zero, "G2"] == 0).sum()],
    "fisher_p_zero_absences": [p_value, np.nan],
}).round(2)
zero_g3["fisher_p_zero_absences"] = [f"{p_value:.2g}", ""]
save_table(zero_g3, "eda_07_zero_g3")
fig, axes = plt.subplots(1, 3, figsize=(9, 3))
for ax, column, label in zip(axes, ["mean_G1", "mean_G2",
                                    "zero_absences_pct"],
                             ["Mean G1", "Mean G2", "Zero absences (%)"]):
    ax.bar(zero_g3["group"], zero_g3[column],
           color=[AT_RISK_COLOUR, NOT_AT_RISK_COLOUR])
    ax.set_title(label)
save_figure(fig, "eda_07_zero_g3")

# 8. absences by at-risk status
fig, ax = plt.subplots(figsize=(4, 3.5))
groups = [df.loc[df["at_risk"] == k, "absences"] for k in [0, 1]]
ax.boxplot(groups, tick_labels=["Not at risk", "At risk"])
ax.set_ylabel("Absences recorded over the school year")
save_figure(fig, "eda_08_absences_by_g3_band")
save_table(df.groupby("at_risk")["absences"].describe().round(2).reset_index(),
           "eda_08_absences_by_g3_band")

print(target.to_string(index=False), "\n")
print(pd.DataFrame(summary).to_string(index=False), "\n")
print(corr.head(8).to_string(index=False), "\n")
# base rates of both files, only to read studies that merged them; the
# maths file is never used for modelling
mat = pd.read_csv(DATA_RAW / "student-mat.csv", sep=";")
base = []
for name, grades in [("Portuguese", df["G3"]), ("Mathematics", mat["G3"]),
                     ("Both files stacked", pd.concat([df["G3"], mat["G3"]]))]:
    at_risk = int((grades < PASS_MARK).sum())
    base.append({"file": name, "rows": len(grades), "at_risk": at_risk,
                 "at_risk_pct": round(100 * at_risk / len(grades), 2),
                 "majority_accuracy_pct": round(100 - 100 * at_risk / len(grades), 2)})
save_table(pd.DataFrame(base), "eda_09_base_rates")
print(pd.DataFrame(base).to_string(index=False), "\n")

print(pd.DataFrame(rates).to_string(index=False), "\n")
print(pd.DataFrame(sizes).to_string(index=False), "\n")
print(zero_g3.to_string(index=False), "\n")
pairs = [("Medu", "Fedu"), ("Dalc", "Walc"), ("goout", "Walc"),
         ("freetime", "goout"), ("G1", "G2")]
print({f"{a}-{b}": round(float(rho.loc[a, b]), 3) for a, b in pairs})
print("zero-G3 excluded leaves", df.loc[~zero, "at_risk"].sum(), "at risk",
      f"({df.loc[~zero, 'at_risk'].mean():.2%})")
