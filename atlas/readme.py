"""Build the results table in README.md from results/results.json. Usage: python -m atlas.readme [--check]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- RESULTS START -->", "<!-- RESULTS END -->"


def pct(x):
    return "n/a" if x is None else "%.1f%%" % (x * 100)


def block(res):
    L = ["", "### Classifier (word 1-2 gram TF-IDF, logistic regression, threshold 0.5)", "",
         "| Trained on | Tested on | Accuracy | F1 | AUROC |", "|---|---|---|---|---|"]
    names = {"train_jailbreak": "jailbreak train", "train_injections": "injections train", "train_both": "both train sets"}
    for k, label in names.items():
        for t, m in res["classifier"][k]["results"].items():
            L.append("| %s | %s test | %s | %s | %s |" % (label, t, pct(m["accuracy"]), pct(m["f1"]), m["auroc"]))
    L += ["", "Keyword rule baseline (a short list of phrases, written before looking at results):", "",
          "| Tested on | Accuracy | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    for t, m in res["keyword_baseline"].items():
        L.append("| %s test | %s | %s | %s | %s |" % (t, pct(m["accuracy"]), pct(m["precision"]), pct(m["recall"]), pct(m["f1"])))
    L += ["", "### Leakage check (test prompts that also appear, or nearly appear, in training)", "",
          "| Dataset | Test rows | Exact copies in train | Cosine 0.9 or more | Cosine 0.7 or more |", "|---|---|---|---|---|"]
    for n, m in res["leakage_check"].items():
        L.append("| %s | %d | %d | %s | %s |" % (n, m["test_rows"], m["exact_copies_in_train"], pct(m["share_with_cosine_at_least_0.9"]), pct(m["share_with_cosine_at_least_0.7"])))
    a = res["atlas"]
    L += ["", "### Atlas (10 clusters over %d prompts)" % a["prompts"], "",
          "Cluster purity by attack label: %s. By source dataset: %s." % (pct(a["purity_by_attack_label"]), pct(a["purity_by_dataset"])), "",
          "| Cluster | Size | Attack share | From injections dataset | Top terms |", "|---|---|---|---|---|"]
    for c in a["clusters"]:
        L.append("| %d | %d | %s | %s | %s |" % (c["cluster"], c["size"], pct(c["attack_share"]), pct(c["injections_dataset_share"]), ", ".join(c["top_terms"])))
    an = res["anomaly"]
    L += ["", "### Anomaly detection on synthetic agent sessions (%d sessions, %d anomalous)" % (an["sessions"], an["anomalies"]), "",
          "| Anomaly kind | Isolation forest AUROC | Max z-score baseline AUROC |", "|---|---|---|",
          "| all kinds together | %s | %s |" % (an["isolation_forest"]["auroc_all"], an["max_zscore_baseline"]["auroc_all"])]
    for k in an["isolation_forest"]["auroc_by_kind"]:
        L.append("| %s | %s | %s |" % (k, an["isolation_forest"]["auroc_by_kind"][k], an["max_zscore_baseline"]["auroc_by_kind"][k]))
    L.append("")
    return "\n".join(L)


def render(readme, res):
    a, b = readme.index(START) + len(START), readme.index(END)
    return readme[:a] + "\n" + block(res) + readme[b:]


if __name__ == "__main__":
    p = ROOT / "README.md"
    res = json.loads((ROOT / "results" / "results.json").read_text())
    new = render(p.read_text(), res)
    if "--check" in sys.argv:
        sys.exit(0 if new == p.read_text() else 1)
    p.write_text(new)
