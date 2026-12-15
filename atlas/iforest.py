"""Isolation forest from scratch. Unsupervised: it scores how easy a row is to isolate with random splits."""
import math
import random

EULER = 0.5772156649


def _c(n):
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2 * (math.log(n - 1) + EULER) - 2 * (n - 1) / n


class _Node:
    __slots__ = ("feat", "split", "left", "right", "size")


def _build(rows, depth, limit, rng):
    node = _Node()
    node.size = len(rows)
    node.feat = None
    if depth >= limit or len(rows) <= 1:
        return node
    dim = len(rows[0])
    for _ in range(dim * 2):
        f = rng.randrange(dim)
        lo, hi = min(r[f] for r in rows), max(r[f] for r in rows)
        if hi > lo:
            s = rng.uniform(lo, hi)
            node.feat, node.split = f, s
            node.left = _build([r for r in rows if r[f] < s], depth + 1, limit, rng)
            node.right = _build([r for r in rows if r[f] >= s], depth + 1, limit, rng)
            return node
    return node


def _path(node, row, depth=0):
    if node.feat is None:
        return depth + _c(node.size)
    return _path(node.left if row[node.feat] < node.split else node.right, row, depth + 1)


class IsolationForest:
    def __init__(self, trees=100, sample=256, seed=0):
        self.trees, self.sample, self.seed = trees, sample, seed

    def fit(self, rows):
        rng = random.Random(self.seed)
        psi = min(self.sample, len(rows))
        limit = math.ceil(math.log2(max(psi, 2)))
        self.psi = psi
        self.forest = [_build(rng.sample(rows, psi), 0, limit, rng) for _ in range(self.trees)]
        return self

    def score(self, row):
        avg = sum(_path(t, row) for t in self.forest) / len(self.forest)
        return 2 ** (-avg / _c(self.psi))
