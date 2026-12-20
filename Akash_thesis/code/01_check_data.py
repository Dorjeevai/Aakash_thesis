import hashlib

import pandas as pd

from config import (FEATURE_SETS, FINGERPRINT, HORIZON_A, NOMINAL, NUMERIC,
                    ORDINAL)
from utils import load_data, save_table

OVERLAP_KEYS = ["school", "sex", "age", "address", "famsize", "Pstatus",
                "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery",
                "internet"]
MAIN_SETS = ["A", "B", "C", "A_noq"]

por = load_data("student-por.csv")
mat = load_data("student-mat.csv")
raw = por.drop(columns="at_risk")

canon = raw.reindex(sorted(raw.columns), axis=1)
canon = canon.sort_values(by=sorted(canon.columns)).reset_index(drop=True)
payload = canon.to_csv(index=False, lineterminator="\n").encode("utf-8")
fingerprint = hashlib.sha256(payload).hexdigest()

grades = por[["G1", "G2", "G3"]]
zero_g3 = por[por["G3"] == 0]
overlap = por.merge(mat, on=OVERLAP_KEYS)
sizes = {name: len(cols) for name, cols in FEATURE_SETS.items()}
typed = NOMINAL + ORDINAL + NUMERIC

checks = [
    ("shape is (649, 33)", raw.shape == (649, 33), raw.shape),
    ("no missing values", raw.isna().sum().sum() == 0,
     raw.isna().sum().sum()),
    ("no duplicate rows", raw.duplicated().sum() == 0, raw.duplicated().sum()),
    ("G1-G3 range is 0-19",
     grades.min().min() == 0 and grades.max().max() == 19,
     f"{grades.min().min()}-{grades.max().max()}"),
    ("100 at risk (15.41%)",
     por["at_risk"].sum() == 100 and round(por["at_risk"].mean() * 100, 2) == 15.41,
     f"{por['at_risk'].sum()} ({por['at_risk'].mean():.2%})"),
    ("382 students in both files", len(overlap) == 382, len(overlap)),
    ("15 rows with G3 = 0", len(zero_g3) == 15, len(zero_g3)),
    ("all G3 = 0 rows have absences = 0", (zero_g3["absences"] == 0).all(),
     (zero_g3["absences"] == 0).sum()),
    ("content fingerprint matches", fingerprint == FINGERPRINT, fingerprint),
    ("every predictor has a type", sorted(typed) == sorted(
        [c for c in raw.columns if c != "G3"]), len(typed)),
    ("Horizon A is in dataset column order",
     HORIZON_A == [c for c in raw.columns if c in HORIZON_A], ""),
    ("feature set sizes 29, 30, 31, 21, 31, 32",
     list(sizes.values()) == [29, 30, 31, 21, 31, 32], sizes),
    ("G3 in no feature set",
     all("G3" not in cols for cols in FEATURE_SETS.values()), ""),
    ("absences in no main set",
     all("absences" not in FEATURE_SETS[s] for s in MAIN_SETS), ""),
    ("G1 not in A or A_noq",
     "G1" not in FEATURE_SETS["A"] and "G1" not in FEATURE_SETS["A_noq"], ""),
    ("G2 not in A, A_noq, B or B_abs",
     all("G2" not in FEATURE_SETS[s] for s in ["A", "A_noq", "B", "B_abs"]),
     ""),
]

results = pd.DataFrame(checks, columns=["check", "passed", "value"])
results["value"] = results["value"].astype(str)
save_table(results, "data_checks")

for check, passed, value in checks:
    print(f"{'PASS' if passed else 'FAIL'}  {check}  {value}")
print(f"\n{results['passed'].sum()} of {len(results)} checks passed")
