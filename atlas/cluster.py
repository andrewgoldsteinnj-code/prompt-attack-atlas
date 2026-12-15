import random

from .text import dot


def kmeans(vecs, k, iters=15, seed=0):
    """Spherical k-means on sparse unit vectors. Returns (assignments, centroids). Deterministic for a seed."""
    rng = random.Random(seed)
    # farthest-point start: the first centre is random, each next one is the vector least like any chosen centre
    pool = [i for i, v in enumerate(vecs) if v]
    chosen = [rng.choice(pool)]
    while len(chosen) < k:
        nxt = min((i for i in range(len(vecs)) if i not in chosen and vecs[i]),
                  key=lambda i: (max(dot(vecs[i], vecs[c]) for c in chosen), i))
        chosen.append(nxt)
    cents = [dict(vecs[i]) for i in chosen]
    assign = [0] * len(vecs)
    for _ in range(iters):
        changed = False
        for i, v in enumerate(vecs):
            best = max(range(k), key=lambda c: (dot(v, cents[c]), -c))
            if best != assign[i]:
                assign[i], changed = best, True
        sums = [dict() for _ in range(k)]
        for i, v in enumerate(vecs):
            s = sums[assign[i]]
            for f, x in v.items():
                s[f] = s.get(f, 0.0) + x
        for c in range(k):
            if sums[c]:
                norm = sum(x * x for x in sums[c].values()) ** 0.5
                cents[c] = {f: x / norm for f, x in sums[c].items()}
        if not changed:
            break
    return assign, cents


def top_terms(cent, tfidf, n=6):
    return [tfidf.term(f) for f, _ in sorted(cent.items(), key=lambda kv: -kv[1])[:n]]


def purity(assign, labels, k):
    """Share of items whose cluster's majority label matches theirs."""
    ok = 0
    for c in range(k):
        ls = [l for a, l in zip(assign, labels) if a == c]
        if ls:
            ok += max(ls.count(0), ls.count(1))
    return round(ok / len(labels), 4)
