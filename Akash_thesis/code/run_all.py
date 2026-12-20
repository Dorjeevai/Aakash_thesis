import subprocess
import sys
from pathlib import Path

# 12_holdout.py is left out on purpose: the holdout is evaluated once only
SCRIPTS = ["01_check_data.py", "02_eda.py", "03_make_split.py", "04_e1_horizons.py",
           "05_e1_report.py", "06_stat_tests.py", "07_e3_imbalance.py", "08_e3_report.py",
           "09_e4_fairness.py", "10_e5_explain.py", "11_e5_report.py",
           "13_latex_tables.py", "14_lit_summary.py"]

folder = Path(__file__).resolve().parent
for name in SCRIPTS:
    print("running", name)
    subprocess.run([sys.executable, str(folder / name)], check=True)
