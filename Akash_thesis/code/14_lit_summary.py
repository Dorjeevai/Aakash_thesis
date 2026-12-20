import pandas as pd

from config import ROOT, LATEX
from utils import save_table

df = pd.read_csv(ROOT / "data" / "literature" / "lit_matrix.csv", dtype=str, keep_default_na=False)
empirical = df[df["level"] != "review"]
recent = empirical[empirical["year"].astype(int) >= 2023]


def count_rows(studies):
    # one count per gap claim made in the literature review
    horizons = studies["n_horizons"].str.lower()
    single = horizons.str.startswith("1") | horizons.str.startswith("not") | (horizons == "n/a")
    metrics = (studies["primary_metric"] + " " + studies["other_metrics"]).str.lower()
    return {
        "studies": len(studies),
        "use_prior_grades": (studies["prior_grades_used"] == "y").sum(),
        "discuss_timing": (studies["timing_discussed"] == "y").sum(),
        "more_than_one_horizon": (~single).sum(),
        "report_pr_auc": (metrics.str.contains("pr-auc") | metrics.str.contains("average precision")).sum(),
        "report_accuracy": metrics.str.contains("accuracy").sum(),
        "statistical_test": studies["statistical_test"].str.startswith("y").sum(),
        "produce_explanations": studies["explainability"].str.startswith("produced").sum(),
        "evaluate_explanations": studies["explainability"].str.startswith("evaluated").sum(),
        "assess_fairness": (studies["fairness"] == "y").sum(),
        "use_uci_data": studies["dataset"].str.contains("UCI").sum(),
    }


rows = []
for name, studies in [("all empirical", empirical), ("empirical 2023-2026", recent)]:
    counts = count_rows(studies)
    for item, n in counts.items():
        rows.append({"group": name, "item": item, "n": int(n)})
rows.append({"group": "reviews", "item": "studies", "n": int((df["level"] == "review").sum())})
rows.append({"group": "all", "item": "studies", "n": len(df)})
counts = pd.DataFrame(rows)
save_table(counts, "lit_counts")
for _, r in counts.iterrows():
    print("lit", r["group"], r["item"], r["n"])


def tex(text):
    for a, b in [("\\", ""), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        text = text.replace(a, b)
    return text


# Appendix B: rows only; the longtable header and caption are in the thesis
columns = ["dataset", "n_horizons", "algorithms", "primary_metric", "key_result"]
lines = []
for _, r in df.sort_values(["year", "key"]).iterrows():
    cells = [r"\textcite{" + r["key"] + "}"] + [tex(r[c]) for c in columns]
    lines.append(" & ".join(cells) + r" \\")
LATEX.mkdir(parents=True, exist_ok=True)
(LATEX / "lit_matrix.tex").write_text("\n".join(lines) + "\n")
print("wrote lit_matrix", len(df), "rows")

# Appendix B: the search log
log = pd.read_csv(ROOT / "data" / "literature" / "search_log.csv", dtype=str, keep_default_na=False)
lines = []
for _, r in log.iterrows():
    source = "OpenAlex" if r["source"].startswith("OpenAlex API (title_and") else r["source"]
    cells = [tex(source), tex(r["query"]).replace('"', "''"), tex(r["years"]), tex(r["hits"]), tex(r["kept"])]
    lines.append(" & ".join(cells) + r" \\")
(LATEX / "search_log.tex").write_text("\n".join(lines) + "\n")
print("wrote search_log", len(log), "rows")
