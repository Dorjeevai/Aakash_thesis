import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score,
                             recall_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict)

from config import (FEATURE_SETS, INNER_SPLITS, MIN_GROUP_POSITIVES,
                    MIN_GROUP_SIZE, MODEL_LABELS, N_REPEATS, OUTER_SPLITS,
                    PARENT_EDU_BANDS, PREDICTIONS, SEED, TABLES)
from utils import (build_pipeline, get_model, load_data, load_split, log_run,
                   mean_sd, modal_params, save_figure, save_table,
                   set_plot_style)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ATTRIBUTES = ["sex", "address", "Medu_band", "Fedu_band"]
MITIGATED = ["sex", "address"]

set_plot_style()
df = load_data()
df["Medu_band"] = df["Medu"].map(PARENT_EDU_BANDS)
df["Fedu_band"] = df["Fedu"].map(PARENT_EDU_BANDS)
train, _ = load_split()
df = df.loc[train]
y = df["at_risk"].values

# the ensemble with the higher mean PR-AUC at A in E1
e1 = pd.read_csv(TABLES / "e1_fold_scores.csv")
e1 = e1[(e1["sample"] == "all") & (e1["feature_set"] == "A")]
rf_mean = e1[e1["model"] == "rf"]["pr_auc"].mean()
xgb_mean = e1[e1["model"] == "xgb"]["pr_auc"].mean()
ensemble = "rf" if rf_mean >= xgb_mean else "xgb"
params = pd.read_csv(TABLES / "e1_params.csv")
params = params[params["sample"] == "all"]

# which groups have enough students to be evaluated
counts = []
for attribute in ATTRIBUTES:
    for group in sorted(df[attribute].unique()):
        in_group = df[attribute] == group
        n, positives = in_group.sum(), df.loc[in_group, "at_risk"].sum()
        counts.append({"attribute": attribute, "group": group, "n": n,
                       "at_risk": positives,
                       "evaluable": n >= MIN_GROUP_SIZE
                       and positives >= MIN_GROUP_POSITIVES})
counts = pd.DataFrame(counts)
save_table(counts, "e4_group_counts")


def group_threshold(scores, y_true, target_recall):
    # highest threshold at which this group's recall reaches the target
    positives = np.sort(scores[y_true == 1])[::-1]
    k = math.ceil(target_recall * len(positives))
    return positives[max(k, 1) - 1]


preds = []
for model_name in ["logreg", ensemble]:
    for horizon in ["A", "B"]:
        features = FEATURE_SETS[horizon]
        X = df[features]
        outer = RepeatedStratifiedKFold(n_splits=OUTER_SPLITS,
                                        n_repeats=N_REPEATS, random_state=SEED)
        for i, (tr, te) in enumerate(outer.split(X, y)):
            model, _ = get_model(model_name)
            pipe = build_pipeline(features, model)
            pipe.set_params(**modal_params(params, horizon, model_name))
            inner = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True,
                                    random_state=SEED)
            oof = cross_val_predict(pipe, X.iloc[tr], y[tr], cv=inner,
                                    method="predict_proba")[:, 1]
            precision, recall, thresholds = precision_recall_curve(y[tr], oof)
            f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
            best = np.argmax(f1[:-1])
            threshold, target_recall = thresholds[best], recall[best]

            pipe.fit(X.iloc[tr], y[tr])
            test_scores = pipe.predict_proba(X.iloc[te])[:, 1]
            test = df.iloc[te]
            rules = {"global": test_scores >= threshold}
            for attribute in MITIGATED:
                cut = np.zeros(len(te))
                for group in df[attribute].unique():
                    in_train = (df[attribute].values[tr] == group)
                    t = group_threshold(oof[in_train], y[tr][in_train],
                                        target_recall)
                    cut[test[attribute].values == group] = t
                rules["group_" + attribute] = test_scores >= cut
            for rule, y_pred in rules.items():
                for r, s, p in zip(test.index, test_scores, y_pred):
                    preds.append({"model": model_name, "horizon": horizon,
                                  "repeat": i // OUTER_SPLITS, "rule": rule,
                                  "row": r, "y_score": s, "y_pred": int(p)})
        print(model_name, horizon, "done")
preds = pd.DataFrame(preds)
preds["y_true"] = df.loc[preds["row"], "at_risk"].values
for attribute in ATTRIBUTES:
    preds[attribute] = df.loc[preds["row"], attribute].values
PREDICTIONS.mkdir(parents=True, exist_ok=True)
preds.to_csv(PREDICTIONS / "e4_predictions.csv", index=False)


def group_rates(y_true, y_pred):
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    return {"tpr": tp / max((y_true == 1).sum(), 1),
            "fpr": fp / max((y_true == 0).sum(), 1),
            "ppv": tp / (tp + fp) if tp + fp > 0 else np.nan,
            "selection_rate": y_pred.mean()}


def gaps(rows, attribute, groups):
    rates = [group_rates(rows.loc[rows[attribute] == g, "y_true"].values,
                         rows.loc[rows[attribute] == g, "y_pred"].values)
             for g in groups]
    # two groups: signed difference (first minus second), so an interval can
    # include zero; more groups: largest minus smallest
    gap = {}
    for name, key in [("eod", "tpr"), ("dpd", "selection_rate"),
                      ("ppd", "ppv")]:
        values = [r[key] for r in rates]
        if len(values) == 2:
            gap[name] = values[0] - values[1]
        else:
            gap[name] = np.nanmax(values) - np.nanmin(values)
    return gap


fairness, gap_rows, cost = [], [], []
rng = np.random.default_rng(SEED)
for (model_name, horizon, rule), rows in preds.groupby(["model", "horizon",
                                                         "rule"]):
    repeats = [r.sort_values("row") for _, r in rows.groupby("repeat")]
    overall = []
    for r in repeats:
        yt, yp = r["y_true"].values, r["y_pred"].values
        overall.append([recall_score(yt, yp), precision_score(yt, yp),
                        f1_score(yt, yp), matthews_corrcoef(yt, yp)])
    overall = np.array(overall)
    cost.append({"model": model_name, "horizon": horizon, "rule": rule,
                 "recall": mean_sd(overall[:, 0]),
                 "precision": mean_sd(overall[:, 1]),
                 "f1": mean_sd(overall[:, 2]), "mcc": mean_sd(overall[:, 3])})

    for attribute in ATTRIBUTES:
        if rule != "global" and rule != "group_" + attribute:
            continue
        evaluable = counts[(counts["attribute"] == attribute)
                           & counts["evaluable"]]["group"].tolist()
        for group in sorted(rows[attribute].unique()):
            per_repeat = []
            for r in repeats:
                in_group = r[attribute] == group
                y_true = r.loc[in_group, "y_true"].values
                y_pred = r.loc[in_group, "y_pred"].values
                per_repeat.append(group_rates(y_true, y_pred))
            row = {"model": model_name, "horizon": horizon,
                   "attribute": attribute, "group": group, "rule": rule,
                   "evaluable": group in evaluable}
            for key in ["tpr", "fpr", "ppv", "selection_rate"]:
                row[key] = mean_sd([p[key] for p in per_repeat])
                row[key + "_mean"] = np.nanmean([p[key] for p in per_repeat])
                row[key + "_sd"] = np.nanstd([p[key] for p in per_repeat],
                                             ddof=1)
            fairness.append(row)
        if len(evaluable) < 2:
            continue
        per_repeat = [gaps(r, attribute, evaluable) for r in repeats]
        # bootstrap students: the same resampled rows are used in every repeat
        boot = []
        for _ in range(1000):
            pick = rng.integers(0, len(repeats[0]), len(repeats[0]))
            boot.append(np.mean([gaps(r.iloc[pick], attribute,
                                      evaluable)["eod"] for r in repeats]))
        if len(evaluable) == 2:
            gap_type = f"{evaluable[0]} minus {evaluable[1]}"
        else:
            gap_type = "largest minus smallest"
        gap_rows.append({"model": model_name, "horizon": horizon,
                         "attribute": attribute, "rule": rule,
                         "gap": gap_type,
                         "eod": mean_sd([g["eod"] for g in per_repeat]),
                         "eod_ci_low": round(np.percentile(boot, 2.5), 3),
                         "eod_ci_high": round(np.percentile(boot, 97.5), 3),
                         "dpd": mean_sd([g["dpd"] for g in per_repeat]),
                         "ppd": mean_sd([g["ppd"] for g in per_repeat])})

fairness = pd.DataFrame(fairness)
save_table(fairness, "e4_fairness")
save_table(pd.DataFrame(gap_rows), "e4_gaps")
save_table(pd.DataFrame(cost), "e4_cost")

# TPR per group before and after group thresholds
fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharey=True)
for ax, (model_name, horizon) in zip(axes.flat, [("logreg", "A"),
                                                  (ensemble, "A"),
                                                  ("logreg", "B"),
                                                  (ensemble, "B")]):
    labels, x = [], 0
    for attribute in MITIGATED:
        for group in sorted(df[attribute].unique()):
            for k, rule in enumerate(["global", "group_" + attribute]):
                row = fairness[(fairness["model"] == model_name)
                               & (fairness["horizon"] == horizon)
                               & (fairness["attribute"] == attribute)
                               & (fairness["group"] == group)
                               & (fairness["rule"] == rule)].iloc[0]
                ax.errorbar(x + k * 0.25, row["tpr_mean"], yerr=row["tpr_sd"],
                            marker="o" if k == 0 else "s", capsize=2,
                            color="#0072B2" if k == 0 else "#D55E00",
                            label=["Global threshold", "Group thresholds"][k]
                            if x == 0 else None)
            labels.append(f"{attribute}={group}")
            x += 1
    ax.set_xticks(np.arange(x) + 0.125, labels, fontsize=8)
    ax.set_title(f"{MODEL_LABELS[model_name]}, Horizon {horizon}", fontsize=9)
for ax in axes[:, 0]:
    ax.set_ylabel("TPR (recall), mean ± SD over 5 repeats")
axes[0, 0].legend(fontsize=7)
save_figure(fig, "e4_tpr_by_group")

print(counts.to_string(index=False))
print(pd.DataFrame(gap_rows).to_string(index=False))
print(pd.DataFrame(cost).to_string(index=False))
log_run("09_e4_fairness.py")
