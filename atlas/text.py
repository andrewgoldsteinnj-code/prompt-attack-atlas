import math
import re
from collections import Counter

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokens(text, max_chars=4000):
    return TOKEN.findall(text[:max_chars].lower())


def ngrams(text):
    t = tokens(text)
    return t + [a + " " + b for a, b in zip(t, t[1:])]


class Tfidf:
    """Sparse TF-IDF over word 1-grams and 2-grams. Vectors are L2-normalised dicts {feature_id: weight}."""

    def __init__(self, min_df=2, max_features=20000):
        self.min_df, self.max_features = min_df, max_features
        self.vocab, self.idf = {}, []

    def fit(self, texts):
        df = Counter()
        for t in texts:
            df.update(set(ngrams(t)))
        keep = [(c, w) for w, c in df.items() if c >= self.min_df]
        keep.sort(key=lambda x: (-x[0], x[1]))
        keep = keep[:self.max_features]
        n = len(texts)
        self.vocab = {w: i for i, (_, w) in enumerate(keep)}
        self.idf = [math.log((1 + n) / (1 + c)) + 1 for c, _ in keep]
        return self

    def transform_one(self, text):
        tf = Counter(w for w in ngrams(text) if w in self.vocab)
        vec = {self.vocab[w]: (1 + math.log(c)) * self.idf[self.vocab[w]] for w, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {k: v / norm for k, v in vec.items()} if norm else {}

    def transform(self, texts):
        return [self.transform_one(t) for t in texts]

    def term(self, i):
        if not hasattr(self, "_inv"):
            self._inv = {v: k for k, v in self.vocab.items()}
        return self._inv[i]


def dot(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())
