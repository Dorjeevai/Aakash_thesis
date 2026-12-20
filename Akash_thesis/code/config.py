from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
SPLIT_DIR = ROOT / "data" / "split"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
LATEX = ROOT / "results" / "latex"
PREDICTIONS = ROOT / "results" / "predictions"

SEED = 42
PASS_MARK = 10
HOLDOUT_SIZE = 0.2
OUTER_SPLITS = 5
INNER_SPLITS = 3
QUICK = False                      # True = one repeat, for testing only
N_REPEATS = 1 if QUICK else 5

FINGERPRINT = "39c84f705e3a40af100a8cb4d580b2ff8831a1e4b49192dec0d841b05f4ef11d"

NOMINAL = ["school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
           "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
           "nursery", "higher", "internet", "romantic"]
ORDINAL = ["Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
           "freetime", "goout", "Dalc", "Walc", "health"]
NUMERIC = ["age", "absences", "G1", "G2"]

# collected by questionnaire during the school year, not at enrolment
IN_YEAR_ITEMS = ["paid", "activities", "romantic", "freetime", "goout",
                 "Dalc", "Walc", "health"]

HORIZON_A = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu",
             "Fedu", "Mjob", "Fjob", "reason", "guardian", "traveltime",
             "studytime", "failures", "schoolsup", "famsup", "paid",
             "activities", "nursery", "higher", "internet", "romantic",
             "famrel", "freetime", "goout", "Dalc", "Walc", "health"]

FEATURE_SETS = {
    "A": HORIZON_A,
    "B": HORIZON_A + ["G1"],
    "C": HORIZON_A + ["G1", "G2"],
    "A_noq": [c for c in HORIZON_A if c not in IN_YEAR_ITEMS],
    "B_abs": HORIZON_A + ["absences", "G1"],
    "C_abs": HORIZON_A + ["absences", "G1", "G2"],
}

MODELS = ["dummy", "logreg", "dtree", "rf", "svm", "xgb"]
MODEL_LABELS = {"dummy": "Majority baseline", "logreg": "Logistic regression",
                "dtree": "Decision tree", "rf": "Random forest",
                "svm": "SVM (RBF)", "xgb": "XGBoost"}

# Okabe-Ito colours and a marker per model, so figures survive greyscale
MODEL_COLOURS = {"dummy": "#999999", "logreg": "#0072B2", "dtree": "#E69F00",
                 "rf": "#009E73", "svm": "#CC79A7", "xgb": "#D55E00"}
MODEL_MARKERS = {"dummy": "x", "logreg": "o", "dtree": "s", "rf": "^",
                 "svm": "D", "xgb": "v"}
AT_RISK_COLOUR = "#D55E00"
NOT_AT_RISK_COLOUR = "#0072B2"

PARENT_EDU_BANDS = {0: "low", 1: "low", 2: "medium", 3: "high", 4: "high"}
MIN_GROUP_SIZE = 30
MIN_GROUP_POSITIVES = 10

ACTIONABILITY = {
    "school": "fixed", "sex": "fixed", "age": "fixed", "address": "fixed",
    "famsize": "fixed", "Pstatus": "fixed", "Medu": "fixed", "Fedu": "fixed",
    "Mjob": "fixed", "Fjob": "fixed", "reason": "fixed", "guardian": "fixed",
    "traveltime": "partly", "studytime": "modifiable", "failures": "fixed",
    "schoolsup": "modifiable", "famsup": "partly", "paid": "modifiable",
    "activities": "modifiable", "nursery": "fixed", "higher": "partly",
    "internet": "partly", "romantic": "fixed", "famrel": "fixed",
    "freetime": "partly", "goout": "partly", "Dalc": "partly",
    "Walc": "partly", "health": "partly", "absences": "modifiable",
}
