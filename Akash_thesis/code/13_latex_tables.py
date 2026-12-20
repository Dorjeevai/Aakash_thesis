import pandas as pd

from config import TABLES, LATEX, MODEL_LABELS, MODELS

LATEX.mkdir(parents=True, exist_ok=True)


def tex(value, decimals=3):
    if isinstance(value, float):
        return "" if pd.isna(value) else f"{value:.{decimals}f}"
    text = str(value)
    text = text.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    return text.replace("±", r"$\pm$")


def mean_of(value):
    return float(str(value).split(" ")[0])


def bold_best(df, cols, skip_rows=()):
    # bold the highest mean in each column, ignoring rows such as the baseline
    df = df.copy()
    for col in cols:
        rows = [i for i in df.index if i not in skip_rows]
        best = max(rows, key=lambda i: mean_of(df.loc[i, col]))
        df[col] = df[col].astype(str)
        df.loc[best, col] = r"\textbf{" + df.loc[best, col] + "}"
    return df


def write_table(df, name, align, decimals=3):
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule"]
    lines.append(" & ".join(tex(c) for c in df.columns) + r" \\")
    lines.append(r"\midrule")
    for _, row in df.iterrows():
        lines.append(" & ".join(tex(value, decimals) for value in row) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    (LATEX / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print("wrote", name, len(df), "rows")


def label(model):
    return MODEL_LABELS.get(model, model)


def pm(mean, sd):
    return f"{mean:.3f} ± {sd:.3f}"


def ci(lows, highs):
    return [f"{low:.3f} to {high:.3f}" for low, high in zip(lows, highs)]


# E1: PR-AUC by horizon
df = pd.read_csv(TABLES / "e1_pr_auc_by_horizon.csv")
df = df.rename(columns={"model": "Model", "A_as_pct_of_C": "A as % of C",
                        "A_over_baseline": "A / baseline"})
write_table(bold_best(df, ["A", "B", "C"], skip_rows=[0]), "e1_pr_auc_by_horizon", "lccccc")

# E1: all metrics at each main horizon
summary = pd.read_csv(TABLES / "e1_summary.csv")
metrics = ["pr_auc", "roc_auc", "recall", "precision", "f1", "mcc", "accuracy"]
names = ["PR-AUC", "ROC-AUC", "Recall", "Precision", "F1", "MCC", "Accuracy"]
for feature_set in ["A", "B", "C"]:
    part = summary[(summary["feature_set"] == feature_set) & (summary["sample"] == "all")]
    rows = []
    for _, r in part.set_index("model").loc[MODELS].reset_index().iterrows():
        row = {"Model": label(r["model"])}
        for metric, name in zip(metrics, names):
            row[name] = pm(r[metric + "_mean"], r[metric + "_sd"])
        rows.append(row)
    df = pd.DataFrame(rows)
    baseline = df.index[df["Model"] == "Majority baseline"].tolist()
    df = bold_best(df, names[:-1], skip_rows=baseline)
    write_table(df, f"e1_metrics_{feature_set}", "l" + "c" * len(names))

# E1: sensitivity analyses
df = pd.read_csv(TABLES / "e1_sensitivity.csv")
df["model"] = df["model"].map(label)
df = df[["analysis", "model", "main", "comparison", "main_mean", "comparison_mean",
         "difference", "main_sd", "exceeds_one_sd"]]
df.columns = ["Check", "Model", "Main", "Comparison", "Main PR-AUC", "Comparison PR-AUC",
              "Difference", "Fold SD", "Beyond 1 SD"]
write_table(df, "e1_sensitivity", "lllllcccc")

# E1: H2 check
df = pd.read_csv(TABLES / "e1_h2_check.csv")
df["model"] = df["model"].map(label)
df = df[["model", "A", "B", "C", "gain_A_to_B", "gain_B_to_C", "monotonic"]]
df.columns = ["Model", "A", "B", "C", "Gain A to B", "Gain B to C", "A < B < C"]
write_table(df, "e1_h2_check", "lcccccc")

# E2: pairwise tests and Friedman ranks
df = pd.read_csv(TABLES / "e2_tests.csv")
df.columns = ["Test", "Comparison", "Statistic", "p", "Holm p"]
write_table(df, "e2_tests", "llccc")

df = pd.read_csv(TABLES / "e2_friedman.csv")
df.columns = ["Horizon", "Chi-squared", "p", "CD"] + [label(c[5:]) for c in df.columns[4:]]
write_table(df, "e2_friedman", "lccc" + "c" * (len(df.columns) - 4))

# E3: imbalance and selection treatments, one table per horizon
e3 = pd.read_csv(TABLES / "e3_summary.csv")
for feature_set in ["A", "B", "C"]:
    df = e3[e3["feature_set"] == feature_set].copy()
    df["model"] = df["model"].map(label)
    df = df[["model", "condition", "pr_auc", "pr_auc_folds_better", "recall", "f1", "mcc"]]
    df.columns = ["Model", "Treatment", "PR-AUC", "Folds better", "Recall", "F1", "MCC"]
    write_table(df, f"e3_summary_{feature_set}", "llccccc")

# E4: fairness gaps and the cost of group thresholds
df = pd.read_csv(TABLES / "e4_gaps.csv")
df["model"] = df["model"].map(label)
df["eod_ci"] = ci(df["eod_ci_low"], df["eod_ci_high"])
df = df[["model", "horizon", "attribute", "rule", "gap", "eod", "eod_ci", "dpd", "ppd"]]
df.columns = ["Model", "Horizon", "Attribute", "Threshold", "Gap", "EOD", "EOD 95% CI", "DPD", "PPD"]
write_table(df, "e4_gaps", "lllllcccc")

df = pd.read_csv(TABLES / "e4_cost.csv")
df["model"] = df["model"].map(label)
df.columns = ["Model", "Horizon", "Threshold", "Recall", "Precision", "F1", "MCC"]
write_table(df, "e4_cost", "lllcccc")

# E5: explanation quality
df = pd.read_csv(TABLES / "e5_stability.csv")
df["model"] = df["model"].map(label)
df.columns = ["Model", "Horizon", "Method", "Mean Spearman", "Mean top-5 Jaccard"]
write_table(df, "e5_stability", "lllcc")

df = pd.read_csv(TABLES / "e5_agreement.csv")
df["model"] = df["model"].map(label)
df.columns = ["Model", "Horizon", "SHAP vs permutation Spearman"]
write_table(df, "e5_agreement", "llc")

df = pd.read_csv(TABLES / "e5_deletion_summary.csv")
df["model"] = df["model"].map(label)
df = df[["model", "horizon", "k", "top_drop", "random_drop", "folds_top_larger"]]
df.columns = ["Model", "Horizon", "k", "Top-k drop", "Random-k drop", "Folds top larger"]
write_table(df, "e5_deletion", "llcccc")

df = pd.read_csv(TABLES / "e5_actionability.csv")
df = df[df["row"] == "share"].copy()
df["model"] = df["model"].map(label)
df = df.pivot_table(index=["model", "horizon"], columns="class", values="value").reset_index()
df.columns = ["Model", "Horizon"] + [str(c).capitalize() for c in df.columns[2:]]
write_table(df, "e5_actionability", "ll" + "c" * (len(df.columns) - 2))

df = pd.read_csv(TABLES / "e5_logreg_odds_ratios.csv").head(10)
df.columns = ["Feature", "Coefficient", "Odds ratio"]
write_table(df, "e5_odds_ratios", "lcc")

# Holdout
# the holdout file is rounded to 4 places, so the CV column and precision are
# recomputed from unrounded inputs to avoid rounding twice
folds = pd.read_csv(TABLES / "e1_fold_scores.csv")
folds = folds[folds["sample"] == "all"]
df = pd.read_csv(TABLES / "holdout_results.csv")
df["cv"] = ""
for i, r in df.iterrows():
    values = folds[(folds["feature_set"] == r["feature_set"]) & (folds["model"] == r["model"])]["pr_auc"]
    df.loc[i, "cv"] = pm(values.mean(), values.std())
flagged = df["tp"] + df["fp"]
df["precision"] = (df["tp"] / flagged.where(flagged > 0)).fillna(0.0)
df["model"] = df["model"].map(label)
df["ci"] = ci(df["pr_auc_ci_low"], df["pr_auc_ci_high"])
df["found"] = df["tp"].astype(str) + " of " + (df["tp"] + df["fn"]).astype(str)
df = df[["feature_set", "model", "threshold", "pr_auc", "ci", "cv", "recall", "precision", "found"]]
df.columns = ["Horizon", "Model", "Threshold", "Holdout PR-AUC", "95% CI", "CV PR-AUC",
              "Recall", "Precision", "At risk found"]
write_table(df, "holdout_results", "lllcccccc")

# Dataset description tables
df = pd.read_csv(TABLES / "eda_02_grade_summary.csv")
df.columns = ["Grade", "Mean", "Median", "SD", "Zeros", "Below 10"]
write_table(df, "eda_grades", "lccccc", decimals=2)

df = pd.read_csv(TABLES / "eda_03_correlations_with_g3.csv").head(8)
df.columns = ["Variable", "Pearson r", "Spearman rho"]
write_table(df, "eda_correlations", "lcc")

df = pd.read_csv(TABLES / "eda_07_zero_g3.csv")
df = df[["group", "n", "mean_G1", "mean_G2", "G2_at_or_above_10", "zero_absences_pct"]]
df.columns = ["Group", "n", "Mean G1", "Mean G2", "G2 of 10 or more", "Zero absences (%)"]
write_table(df, "eda_zero_g3", "lccccc", decimals=1)

df = pd.read_csv(TABLES / "eda_09_base_rates.csv")
df.columns = ["File", "Students", "At risk", "At risk (%)", "Majority accuracy (%)"]
write_table(df, "eda_base_rates", "lcccc", decimals=1)

df = pd.read_csv(TABLES / "e4_group_counts.csv")
df["evaluable"] = df["evaluable"].map({True: "yes", False: "no"})
df.columns = ["Attribute", "Group", "Students", "At risk", "Evaluable"]
write_table(df, "e4_group_counts", "llccc")

# Supplementary tables for the appendix
df = pd.read_csv(TABLES / "e1_hyperparameter_stability.csv", dtype={"modal_value": str})
df["share_of_folds"] = (100 * df["share_of_folds"]).round().astype(int)
df.columns = ["Model", "Parameter", "Most chosen value", "Share of folds (%)"]
write_table(df, "e1_hyperparameter_stability", "llcc", decimals=2)

df = pd.read_csv(TABLES / "e3_select_k.csv")
df["model"] = df["model"].map(label)
df = df.pivot(index="model", columns="k", values="folds").reset_index()
df.columns = ["Model"] + ["k = " + str(c) for c in df.columns[1:]]
write_table(df, "e3_select_k", "lccc")
