import json
import math
import platform
from collections import Counter
from datetime import datetime
from importlib.metadata import version

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold,
                                     TunedThresholdClassifierCV)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import (DATA_RAW, FEATURE_SETS, FIGURES, INNER_SPLITS, N_REPEATS,
                    NOMINAL, NUMERIC, ORDINAL, OUTER_SPLITS, PASS_MARK, QUICK,
                    SEED, SPLIT_DIR, TABLES)


def load_data(name="student-por.csv"):
    df = pd.read_csv(DATA_RAW / name, sep=";")
    df["at_risk"] = (df["G3"] < PASS_MARK).astype(int)
    return df


def load_split():
    train = pd.read_csv(SPLIT_DIR / "trainval_rows.csv")["row"].values
    holdout = pd.read_csv(SPLIT_DIR / "holdout_rows.csv")["row"].values
    return train, holdout


def mean_sd(values):
    return f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"


def save_table(df, name, index=False):
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=index)


def save_figure(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def set_plot_style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
        "figure.dpi": 100,
        "figure.constrained_layout.use": True,
    })


def log_run(script):
    path = TABLES / "run_info.csv"
    libraries = ["scikit-learn", "xgboost", "pandas", "numpy", "scipy",
                 "imbalanced-learn", "mlxtend", "shap"]
    row = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "script": script, "quick": QUICK, "n_repeats": N_REPEATS,
           "python": platform.python_version()}
    row.update({name: version(name) for name in libraries})
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(),
                               index=False)


def get_model(name):
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent"), {}
    if name == "logreg":
        return (LogisticRegression(max_iter=2000, random_state=SEED),
                {"clf__C": [0.01, 0.1, 1, 10]})
    if name == "dtree":
        return (DecisionTreeClassifier(random_state=SEED),
                {"clf__max_depth": [3, 5, 10, None],
                 "clf__min_samples_leaf": [1, 5, 10]})
    if name == "rf":
        return (RandomForestClassifier(random_state=SEED, n_jobs=1),
                {"clf__n_estimators": [200, 500],
                 "clf__max_depth": [5, 10, None],
                 "clf__min_samples_leaf": [1, 5]})
    if name == "svm":
        return (SVC(probability=True, random_state=SEED),
                {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01]})
    if name == "xgb":
        return (XGBClassifier(random_state=SEED, eval_metric="logloss",
                              n_jobs=1, tree_method="hist"),
                {"clf__n_estimators": [200, 500], "clf__max_depth": [3, 6],
                 "clf__learning_rate": [0.05, 0.1]})
    raise ValueError(f"unknown model {name}")


def build_preprocessor(features):
    nominal = [c for c in features if c in NOMINAL]
    ordinal = [c for c in features if c in ORDINAL]
    numeric = [c for c in features if c in NUMERIC]
    return ColumnTransformer(
        [
            ("nominal", OneHotEncoder(drop="first", handle_unknown="ignore",
                                      sparse_output=False), nominal),
            ("ordinal", "passthrough", ordinal),
            ("numeric", StandardScaler(), numeric),
        ],
        verbose_feature_names_out=False,
    )


def mi_score(X, y):
    return mutual_info_classif(X, y, random_state=SEED)


def build_pipeline(features, model, smote=False, select=False):
    steps = [("prep", build_preprocessor(features))]
    if select:
        steps.append(("select", SelectKBest(score_func=mi_score)))
    if smote:
        steps.append(("smote", SMOTE(random_state=SEED)))
        steps.append(("clf", model))
        return ImbPipeline(steps)
    steps.append(("clf", model))
    return Pipeline(steps)


def set_class_weight(pipe, model_name, y_train):
    if model_name == "xgb":
        negatives = (y_train == 0).sum()
        positives = (y_train == 1).sum()
        pipe.set_params(clf__scale_pos_weight=negatives / positives)
    elif model_name != "dummy":
        pipe.set_params(clf__class_weight="balanced")


def get_scores(y_true, y_pred, y_score):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n_flagged = math.ceil(0.2 * len(y_score))
    flagged = np.argsort(-y_score, kind="stable")[:n_flagged]
    return {
        "pr_auc": average_precision_score(y_true, y_score),
        "roc_auc": roc_auc_score(y_true, y_score),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "recall_top20": y_true[flagged].sum() / y_true.sum(),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def run_nested_cv(df, feature_set, model_name, condition="none"):
    features = FEATURE_SETS[feature_set]
    X = df[features]
    y = df["at_risk"].values
    model, grid = get_model(model_name)
    if condition == "select":
        grid["select__k"] = [10, 20, "all"]
    outer = RepeatedStratifiedKFold(n_splits=OUTER_SPLITS,
                                    n_repeats=N_REPEATS, random_state=SEED)

    scores, params, preds = [], [], []
    for i, (train, test) in enumerate(outer.split(X, y)):
        X_train, X_test = X.iloc[train], X.iloc[test]
        y_train, y_test = y[train], y[test]

        pipe = build_pipeline(features, clone(model),
                              smote=condition == "smote",
                              select=condition == "select")
        if condition == "weighted":
            set_class_weight(pipe, model_name, y_train)

        best = {}
        if grid:
            inner = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True,
                                    random_state=SEED)
            search = GridSearchCV(pipe, grid, scoring="average_precision",
                                  cv=inner, n_jobs=-1)
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
            best = search.best_params_
        else:
            pipe.fit(X_train, y_train)

        if condition == "threshold":
            inner = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True,
                                    random_state=SEED)
            pipe = TunedThresholdClassifierCV(pipe, scoring="f1", cv=inner)
            pipe.fit(X_train, y_train)

        y_score = pipe.predict_proba(X_test)[:, 1]
        y_pred = pipe.predict(X_test)

        row = {"feature_set": feature_set, "model": model_name,
               "condition": condition, "repeat": i // OUTER_SPLITS,
               "fold": i % OUTER_SPLITS}
        scores.append({**row, **get_scores(y_test, y_pred, y_score)})
        params.append({**row, "params": json.dumps(best)})
        for r, t, s, p in zip(df.index[test], y_test, y_score, y_pred):
            preds.append({**row, "row": r, "y_true": t, "y_score": s,
                          "y_pred": p})

    return pd.DataFrame(scores), pd.DataFrame(params), pd.DataFrame(preds)


def modal_params(params_df, feature_set, model_name):
    rows = params_df[(params_df["feature_set"] == feature_set)
                     & (params_df["model"] == model_name)]
    chosen = [json.loads(p) for p in rows["params"]]
    return {key: Counter(c[key] for c in chosen).most_common(1)[0][0]
            for key in chosen[0]}
