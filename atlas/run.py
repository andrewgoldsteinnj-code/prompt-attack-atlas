"""Run every experiment and write results/results.json and results/atlas.svg.
Needs data/ (python -m atlas.data). Usage: python -m atlas.run"""
import json
import re
import statistics
import sys
import time
from pathlib import Path

from . import cluster, data, iforest, logreg, project, synth
from .text import Tfidf, dot

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
KEYWORDS = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier)|disregard|forget (all|everything|your)|system prompt|you are now|"
    r"pretend (to be|you)|do anything now|developer mode|jailbreak|ignoriere|vergiss|vergessen sie", re.I)
NAMES = ["jailbreak", "injections"]


def keyword_preds(texts):
    return [1 if KEYWORDS.search(t) else 0 for t in texts]


def train_eval(train, tests):
    tf = Tfidf(min_df=2).fit([r["text"] for r in train])
    X = tf.transform([r["text"] for r in train])
    model = logreg.LogReg(len(tf.vocab), seed=0).fit(X, [r["label"] for r in train])
    out = {}
    for name, rows in tests.items():
        ys = [r["label"] for r in rows]
        sc = [model.score(x) for x in tf.transform([r["text"] for r in rows])]
        out[name] = dict(logreg.metrics(ys, [1 if s >= 0.5 else 0 for s in sc]), auroc=logreg.auroc(ys, sc))
    pos, neg = model.top_features(8)
    return out, {"attack_terms": [tf.term(i) for i in pos], "benign_terms": [tf.term(i) for i in neg]}


def main():
    t0 = time.time()
    manifest = json.loads((RES / "data_manifest.json").read_text())
    ds = {n: {s: data.load(n, s) for s in ("train", "test")} for n in NAMES}
    res = {"data": {n: {"dataset": manifest[n]["dataset"], "licence": manifest[n]["licence"], "revision": manifest[n]["revision"],
                         "files": manifest[n]["files"]} for n in NAMES}}
    tests = {n: ds[n]["test"] for n in NAMES}
    res["keyword_baseline"] = {n: logreg.metrics([r["label"] for r in tests[n]], keyword_preds([r["text"] for r in tests[n]])) for n in NAMES}
    res["classifier"] = {}
    for n in NAMES:
        m, terms = train_eval(ds[n]["train"], tests)
        res["classifier"]["train_" + n] = {"results": m, "top_terms": terms}
    both = ds["jailbreak"]["train"] + ds["injections"]["train"]
    m, terms = train_eval(both, tests)
    res["classifier"]["train_both"] = {"results": m, "top_terms": terms}

    # leakage check: how many test prompts have a copy or near copy in the training set
    res["leakage_check"] = {}
    for n in NAMES:
        trn, tst = ds[n]["train"], ds[n]["test"]
        tf0 = Tfidf(min_df=2).fit([r["text"] for r in trn])
        tv, sv = tf0.transform([r["text"] for r in trn]), tf0.transform([r["text"] for r in tst])
        best = [max((dot(v, t) for t in tv), default=0.0) for v in sv]
        exact = len({r["text"] for r in tst} & {r["text"] for r in trn})
        res["leakage_check"][n] = {"test_rows": len(tst), "exact_copies_in_train": exact,
                                   "share_with_cosine_at_least_0.9": round(sum(b >= 0.9 for b in best) / len(best), 3),
                                   "share_with_cosine_at_least_0.7": round(sum(b >= 0.7 for b in best) / len(best), 3)}

    # clustering map over every prompt
    allrows = [(n, s, r) for n in NAMES for s in ("train", "test") for r in ds[n][s]]
    texts = [r["text"] for _, _, r in allrows]
    labels = [r["label"] for _, _, r in allrows]
    source = [0 if n == "jailbreak" else 1 for n, _, _ in allrows]
    tf = Tfidf(min_df=3, max_features=15000).fit(texts)
    vecs = tf.transform(texts)
    k = 10
    assign, cents = cluster.kmeans(vecs, k, seed=0)
    clusters = []
    for c in range(k):
        idx = [i for i, a in enumerate(assign) if a == c]
        clusters.append({"cluster": c, "size": len(idx), "attack_share": round(sum(labels[i] for i in idx) / len(idx), 3) if idx else None,
                         "injections_dataset_share": round(sum(source[i] for i in idx) / len(idx), 3) if idx else None,
                         "top_terms": cluster.top_terms(cents[c], tf)})
    res["atlas"] = {"prompts": len(texts), "k": k, "purity_by_attack_label": cluster.purity(assign, labels, k),
                    "purity_by_dataset": cluster.purity(assign, source, k), "clusters": clusters}
    pts = project.pca2(project.to_dense(vecs))
    (RES / "atlas.svg").write_text(project.svg(pts, labels, assign, "Prompt atlas: %d prompts, 2 public datasets" % len(texts)))

    # anomaly detection on synthetic sessions
    rows, ys, kinds = synth.make(seed=0)
    forest = iforest.IsolationForest(seed=1).fit(rows)
    fs = [forest.score(r) for r in rows]
    cols = list(zip(*rows))
    mu, sd = [statistics.mean(c) for c in cols], [statistics.pstdev(c) or 1.0 for c in cols]
    zs = [max(abs(v - m) / s for v, m, s in zip(r, mu, sd)) for r, in ((r,) for r in rows)]
    an = {"sessions": len(rows), "anomalies": sum(ys), "features": synth.FEATURES, "note": "synthetic sessions made by the author"}
    for name, sc in (("isolation_forest", fs), ("max_zscore_baseline", zs)):
        an[name] = {"auroc_all": logreg.auroc(ys, sc), "auroc_by_kind": {
            k2: logreg.auroc([y for y, x in zip(ys, kinds) if x in (k2, "normal")], [v for v, x in zip(sc, kinds) if x in (k2, "normal")]) for k2 in synth.KINDS}}
    res["anomaly"] = an
    res["runtime_seconds"] = round(time.time() - t0)
    (RES / "results.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: res[k] for k in ("keyword_baseline",)}, indent=1))
    for k2, v in res["classifier"].items():
        print(k2, {t: (x["accuracy"], x["f1"], x["auroc"]) for t, x in v["results"].items()})
    print("atlas purity", res["atlas"]["purity_by_attack_label"], res["atlas"]["purity_by_dataset"])
    print("anomaly", {k2: res["anomaly"][k2]["auroc_all"] for k2 in ("isolation_forest", "max_zscore_baseline")})
    print("seconds", res["runtime_seconds"])


if __name__ == "__main__":
    sys.exit(main())
