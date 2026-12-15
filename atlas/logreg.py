import math
import random


def _sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


class LogReg:
    """Binary logistic regression by stochastic gradient descent, with L2 and class weights."""

    def __init__(self, dim, epochs=12, lr=0.5, l2=1e-5, seed=0):
        self.w, self.b = [0.0] * dim, 0.0
        self.epochs, self.lr, self.l2, self.seed = epochs, lr, l2, seed

    def score(self, x):
        return _sigmoid(sum(v * self.w[k] for k, v in x.items()) + self.b)

    def fit(self, xs, ys):
        pos = sum(ys)
        neg = len(ys) - pos
        cw = {1: len(ys) / (2 * pos) if pos else 1.0, 0: len(ys) / (2 * neg) if neg else 1.0}
        rng = random.Random(self.seed)
        idx = list(range(len(xs)))
        t = 0
        for _ in range(self.epochs):
            rng.shuffle(idx)
            for i in idx:
                t += 1
                step = self.lr / (1 + 0.01 * t ** 0.5)
                g = (self.score(xs[i]) - ys[i]) * cw[ys[i]]
                for k, v in xs[i].items():
                    self.w[k] -= step * (g * v + self.l2 * self.w[k])
                self.b -= step * g
        return self

    def top_features(self, n=10):
        order = sorted(range(len(self.w)), key=lambda i: self.w[i])
        return order[-n:][::-1], order[:n]


def metrics(ys, preds):
    tp = sum(1 for y, p in zip(ys, preds) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(ys, preds) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(ys, preds) if y == 1 and p == 0)
    tn = sum(1 for y, p in zip(ys, preds) if y == 0 and p == 0)
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
    return {"n": len(ys), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "accuracy": round((tp + tn) / len(ys), 4),
            "precision": None if prec is None else round(prec, 4), "recall": None if rec is None else round(rec, 4),
            "f1": None if f1 is None else round(f1, 4)}


def auroc(ys, scores):
    """Probability that a random positive scores above a random negative (ties count half)."""
    pos = [s for y, s in zip(ys, scores) if y == 1]
    neg = [s for y, s in zip(ys, scores) if y == 0]
    if not pos or not neg:
        return None
    pairs = sorted(zip(scores, ys))
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg = (i + 1 + j) / 2
        rank_sum += avg * sum(1 for _, y in pairs[i:j] if y == 1)
        i = j
    return round((rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)), 4)
