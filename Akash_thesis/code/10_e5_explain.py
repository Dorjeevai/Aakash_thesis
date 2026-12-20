import warnings

import numpy as np
import pandas as pd
import shap
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold

from config import FEATURE_SETS, N_REPEATS, OUTER_SPLITS, SEED, TABLES
from utils import (build_pipeline, get_model, load_data, load_split, log_run,
                   modal_params, save_table)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
MODELS = ["logreg", "rf"]
HORIZONS = ["A", "B"]

df = load_data()
train, _ = load_split()
df = df.loc[train]
y = df["at_risk"].values
params = pd.read_csv(TABLES / "e1_params.csv")
params = params[params["sample"] == "all"]
rng = np.random.default_rng(SEED)


def fitted_pipeline(features, model_name, horizon, X_train, y_train):
    model, _ = get_model(model_name)
    pipe = build_pipeline(features, model)
    pipe.set_params(**modal_params(params, horizon, model_name))
    return pipe.fit(X_train, y_train)


def shap_by_variable(pipe, model_name, X_train, X_test, features):
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xt_test = prep.transform(X_test)
    if model_name == "rf":
        values = shap.TreeExplainer(clf)(Xt_test).values[:, :, 1]
    else:
        # the whole training fold as background, so the values are exact
        Xt_train = prep.transform(X_train)
        masker = shap.maskers.Independent(Xt_train, max_samples=len(Xt_train))
        values = shap.LinearExplainer(clf, masker)(Xt_test).values
    importance = dict.fromkeys(features, 0.0)
    for name, column in zip(prep.get_feature_names_out(), values.T):
        # one-hot columns such as Mjob_health belong to Mjob
        importance[name.split("_")[0]] += np.abs(column).mean()
    return importance


def shuffled_pr_auc(pipe, X_test, y_test, columns):
    X_shuffled = X_test.copy()
    for column in columns:
        X_shuffled[column] = rng.permutation(X_shuffled[column].values)
    y_score = pipe.predict_proba(X_shuffled)[:, 1]
    return average_precision_score(y_test, y_score)


importance, deletion = [], []
for model_name in MODELS:
    for horizon in HORIZONS:
        features = FEATURE_SETS[horizon]
        X = df[features]
        outer = RepeatedStratifiedKFold(n_splits=OUTER_SPLITS,
                                        n_repeats=N_REPEATS, random_state=SEED)
        for i, (tr, te) in enumerate(outer.split(X, y)):
            X_train, X_test = X.iloc[tr], X.iloc[te]
            pipe = fitted_pipeline(features, model_name, horizon, X_train,
                                   y[tr])
            shap_values = shap_by_variable(pipe, model_name, X_train, X_test,
                                           features)
            perm = permutation_importance(pipe, X_test, y[te],
                                          scoring="average_precision",
                                          n_repeats=10, random_state=SEED)
            for variable, p in zip(features, perm.importances_mean):
                importance.append({"model": model_name, "horizon": horizon,
                                   "repeat": i // OUTER_SPLITS,
                                   "fold": i % OUTER_SPLITS,
                                   "variable": variable,
                                   "shap": shap_values[variable], "perm": p})

            # deletion test: shuffle the top-k SHAP variables or k random ones
            base = average_precision_score(y[te],
                                           pipe.predict_proba(X_test)[:, 1])
            ranked = sorted(features, key=lambda v: -shap_values[v])
            for k in range(1, 6):
                for draw in range(20):
                    random_columns = rng.choice(features, k, replace=False)
                    deletion.append({
                        "model": model_name, "horizon": horizon,
                        "repeat": i // OUTER_SPLITS, "fold": i % OUTER_SPLITS,
                        "k": k, "draw": draw,
                        "top_drop": base - shuffled_pr_auc(pipe, X_test, y[te],
                                                           ranked[:k]),
                        "random_drop": base - shuffled_pr_auc(
                            pipe, X_test, y[te], random_columns)})
        print(model_name, horizon, "done")

save_table(pd.DataFrame(importance), "e5_importance")
save_table(pd.DataFrame(deletion), "e5_deletion")

# logistic regression on all 519 rows at A, as the interpretable reference
features = FEATURE_SETS["A"]
pipe = fitted_pipeline(features, "logreg", "A", df[features], y)
odds = pd.DataFrame({
    "column": pipe.named_steps["prep"].get_feature_names_out(),
    "coefficient": pipe.named_steps["clf"].coef_[0],
})
odds["odds_ratio"] = np.exp(odds["coefficient"])
odds = odds.sort_values("coefficient", key=abs, ascending=False)
save_table(odds.round(4), "e5_logreg_odds_ratios")
print(odds.head(10).round(3).to_string(index=False))
log_run("10_e5_explain.py")
