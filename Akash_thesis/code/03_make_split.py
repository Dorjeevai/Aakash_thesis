import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import HOLDOUT_SIZE, SEED, SPLIT_DIR
from utils import load_data, load_split, save_table

df = load_data()

if (SPLIT_DIR / "holdout_rows.csv").exists():
    print("Split already exists; not changing it.")
else:
    train, holdout = train_test_split(np.arange(len(df)),
                                      test_size=HOLDOUT_SIZE,
                                      stratify=df["at_risk"],
                                      random_state=SEED, shuffle=True)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"row": np.sort(train)}).to_csv(
        SPLIT_DIR / "trainval_rows.csv", index=False)
    pd.DataFrame({"row": np.sort(holdout)}).to_csv(
        SPLIT_DIR / "holdout_rows.csv", index=False)
    print("Split created.")

train, holdout = load_split()
summary = pd.DataFrame({
    "subset": ["train_validation", "holdout"],
    "n": [len(train), len(holdout)],
    "at_risk": [df.loc[train, "at_risk"].sum(),
                df.loc[holdout, "at_risk"].sum()],
})
summary["at_risk_pct"] = (summary["at_risk"] / summary["n"] * 100).round(2)
save_table(summary, "holdout_split_summary")
print(summary.to_string(index=False))

checks = [
    ("train/validation 519 rows, 80 at risk",
     len(train) == 519 and summary["at_risk"][0] == 80),
    ("holdout 130 rows, 20 at risk",
     len(holdout) == 130 and summary["at_risk"][1] == 20),
    ("no overlap", len(np.intersect1d(train, holdout)) == 0),
    ("together all 649 rows",
     np.array_equal(np.sort(np.concatenate([train, holdout])),
                    np.arange(len(df)))),
]
for check, passed in checks:
    print(f"{'PASS' if passed else 'FAIL'}  {check}")
